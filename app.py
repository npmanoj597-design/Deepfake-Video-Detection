"""FastAPI application entry point for Deepfake Video Detection.

Stage 5 integrates the full inference pipeline (`src/predict.py`) with
asynchronous background execution and real-time stage tracking:
- GET /                 -> Serves the web application UI
- GET /health           -> Real dependency, checkpoint, and pipeline readiness check
- POST /upload          -> Validates & safely stores uploaded MP4/AVI/MOV video
- DELETE /upload/{id}   -> Removes an uploaded temporary video
- POST /analyze         -> Launches background inference if checkpoints are present,
                           or transparently returns 503 if checkpoints are missing
                           (never fabricates predictions)
- GET /result/{id}      -> Returns live stage status and real inference results
"""

from __future__ import annotations

import importlib.util
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import (
    DeepfakePredictor,
    InferenceConfig,
    ModelNotReadyError,
    PipelineError,
    check_missing_checkpoints,
)
from src.utils import cleanup_old_files, configure_logging, get_model_paths, safe_unlink

# ---------------------------------------------------------------------------
# Configuration (environment-driven, no hardcoded secrets)
# ---------------------------------------------------------------------------
logger = configure_logging(os.getenv("LOG_LEVEL", "INFO"))

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models"))).resolve()
TEMP_UPLOAD_DIR = Path(
    os.getenv("TEMP_UPLOAD_DIR", str(BASE_DIR / "outputs" / "temp_uploads"))
).resolve()

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
UPLOAD_TTL_SECONDS = int(os.getenv("UPLOAD_TTL_SECONDS", "3600"))
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
CLEANUP_AFTER_ANALYSIS = os.getenv("CLEANUP_AFTER_ANALYSIS", "true").lower() == "true"

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}
ALLOWED_CONTENT_TYPES = {
    "video/mp4",
    "video/x-msvideo",
    "video/avi",
    "video/quicktime",
    "application/octet-stream",
    "",
}

CURRENT_STAGE = "stage_5_pipeline_integrated"
SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")

_STAGE_DEFINITIONS = [
    ("upload", "Video uploaded"),
    ("frames", "Frame extraction"),
    ("faces", "Face detection"),
    ("features", "Feature extraction"),
    ("attention", "Long-Distance Attention analysis"),
    ("classify", "Classification"),
]

# ---------------------------------------------------------------------------
# In-memory task registry & lazy predictor singleton
# ---------------------------------------------------------------------------
_tasks: dict[str, dict[str, Any]] = {}
_tasks_lock = Lock()
_predictor_lock = Lock()
_predictor: DeepfakePredictor | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _package_available(module_name: str) -> bool:
    """Return True if a Python package is importable without importing heavy libs."""
    return importlib.util.find_spec(module_name) is not None


def _sanitize_display_name(filename: str) -> str:
    """Strip directory components and unsafe characters for safe UI display."""
    base = Path(filename or "video").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned[:120] if cleaned else "uploaded_video"


def _has_valid_video_signature(header: bytes, extension: str) -> bool:
    """Perform a lightweight container magic-byte check for MP4, MOV, and AVI."""
    if len(header) < 12:
        return False
    if extension == ".avi":
        return header[0:4] == b"RIFF" and header[8:12] == b"AVI "
    if extension in {".mp4", ".mov"}:
        return header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
    return False


def _initial_stages(upload_completed: bool = True) -> list[dict[str, str]]:
    return [
        {
            "id": stage_id,
            "name": label,
            "status": "completed" if (upload_completed and stage_id == "upload") else "idle",
            "message": "",
        }
        for stage_id, label in _STAGE_DEFINITIONS
    ]


def _update_task_stage(task_id: str, stage_id: str, stage_status: str, message: str = "") -> None:
    with _tasks_lock:
        task = _tasks.get(task_id)
        if task is None:
            return
        for stage in task["stages"]:
            if stage["id"] == stage_id:
                stage["status"] = stage_status
                stage["message"] = message
                break


def _cleanup_expired_uploads() -> int:
    """Remove expired task entries and orphaned temp video files."""
    now = time.time()
    removed = 0
    with _tasks_lock:
        expired_ids = [
            tid
            for tid, task in _tasks.items()
            if now - task["created_epoch"] > UPLOAD_TTL_SECONDS
        ]
        for tid in expired_ids:
            task = _tasks.pop(tid)
            if safe_unlink(task.get("internal_path")):
                removed += 1
    removed += cleanup_old_files(TEMP_UPLOAD_DIR, UPLOAD_TTL_SECONDS)
    return removed


def _public_task_view(task: dict[str, Any]) -> dict[str, Any]:
    """Strip internal filesystem paths before returning task info to clients."""
    return {
        "task_id": task["task_id"],
        "filename": task["filename"],
        "format": task["format"],
        "size_bytes": task["size_bytes"],
        "status": task["status"],
        "created_at": task["created_at"],
        "message": task["message"],
        "pipeline_stage": CURRENT_STAGE,
        "stages": task.get("stages", []),
        "missing_checkpoints": task.get("missing_checkpoints", []),
        "result": task.get("result"),
    }


def _get_predictor() -> DeepfakePredictor:
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            yolo_path, detector_path = get_model_paths(MODELS_DIR)
            _predictor = DeepfakePredictor(
                yolo_model_path=yolo_path,
                detector_model_path=detector_path,
            )
        return _predictor


def _build_health_payload() -> dict[str, Any]:
    """Build an honest system status snapshot."""
    yolo_path, detector_path = get_model_paths(MODELS_DIR)
    dependencies = {
        "fastapi": _package_available("fastapi"),
        "opencv": _package_available("cv2"),
        "numpy": _package_available("numpy"),
        "pillow": _package_available("PIL"),
        "torch": _package_available("torch"),
        "ultralytics": _package_available("ultralytics"),
    }
    models = {
        "yolo_face_checkpoint_present": yolo_path.is_file(),
        "detector_checkpoint_present": detector_path.is_file(),
    }
    inference_ready = all(
        [
            dependencies["opencv"],
            dependencies["numpy"],
            dependencies["pillow"],
            dependencies["torch"],
            dependencies["ultralytics"],
            models["yolo_face_checkpoint_present"],
            models["detector_checkpoint_present"],
        ]
    )
    with _tasks_lock:
        active_uploads = len(_tasks)

    return {
        "status": "ok",
        "application": "Deepfake Video Detection Using YOLOv8 and Long-Distance Attention",
        "stage": CURRENT_STAGE,
        "inference_ready": inference_ready,
        "max_upload_mb": MAX_UPLOAD_MB,
        "allowed_formats": sorted(ext.lstrip(".").upper() for ext in ALLOWED_EXTENSIONS),
        "dependencies": dependencies,
        "models": models,
        "active_uploads": active_uploads,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _run_analysis_task(task_id: str, video_path: Path, num_frames: int, aggregation: str) -> None:
    """Execute full deepfake inference inside a background task and clean up temp file."""
    try:
        predictor = _get_predictor()
        cfg = InferenceConfig(num_frames=num_frames, aggregation=aggregation)
        result = predictor.predict_video(
            video_path=video_path,
            config=cfg,
            on_stage_change=lambda sid, st, msg: _update_task_stage(task_id, sid, st, msg),
        )
        with _tasks_lock:
            task = _tasks.get(task_id)
            if task is not None:
                task["status"] = "completed"
                task["result"] = result
                task["message"] = "Deepfake analysis completed successfully."
    except ModelNotReadyError as exc:
        logger.warning("Analysis halted (missing checkpoints) for task %s", task_id)
        with _tasks_lock:
            task = _tasks.get(task_id)
            if task is not None:
                task["status"] = "awaiting_checkpoints"
                task["missing_checkpoints"] = exc.missing_checkpoints
                task["message"] = str(exc)
    except PipelineError as exc:
        logger.error("Pipeline error for task %s: %s", task_id, exc)
        with _tasks_lock:
            task = _tasks.get(task_id)
            if task is not None:
                task["status"] = "error"
                task["message"] = str(exc)
    except Exception:
        logger.exception("Unexpected error during video analysis for task %s", task_id)
        with _tasks_lock:
            task = _tasks.get(task_id)
            if task is not None:
                task["status"] = "error"
                task["message"] = "An unexpected error occurred during video analysis."
    finally:
        if CLEANUP_AFTER_ANALYSIS:
            safe_unlink(video_path)
            with _tasks_lock:
                task = _tasks.get(task_id)
                if task is not None:
                    task["internal_path"] = None


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=64)
    aggregation: str = Field(default="mean", pattern="^(mean|max)$")
    num_frames: int = Field(default=32, ge=8, le=128)


# ---------------------------------------------------------------------------
# Lifespan & App Initialization
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _cleanup_expired_uploads()
    yield


app = FastAPI(
    title="Deepfake Video Detection API",
    description=(
        "Backend API for Deepfake Video Detection Using YOLOv8 and "
        "Long-Distance Attention."
    ),
    version="0.5.0",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root(request: Request):
    """Serve the web application UI, or JSON health payload for API-only callers."""
    accept = request.headers.get("accept", "")
    if "text/html" not in accept and "application/json" in accept:
        return JSONResponse(_build_health_payload())

    index_file = FRONTEND_DIR / "index.html"
    if not index_file.is_file():
        return JSONResponse(_build_health_payload())
    return FileResponse(str(index_file), media_type="text/html")


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, Any]:
    """Return real backend, dependency, and model checkpoint status."""
    return _build_health_payload()


@app.post("/upload", status_code=status.HTTP_201_CREATED, tags=["Video"])
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate and safely store an uploaded MP4, AVI, or MOV video."""
    _cleanup_expired_uploads()

    original_name = file.filename or ""
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Please upload an MP4, AVI, or MOV video.",
        )

    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES and not content_type.startswith("video/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid content type. Only video files (MP4, AVI, MOV) are allowed.",
        )

    TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    task_id = uuid.uuid4().hex
    stored_path = TEMP_UPLOAD_DIR / f"{task_id}{extension}"

    total_bytes = 0
    header_bytes = b""

    try:
        with stored_path.open("wb") as out_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                if not header_bytes:
                    header_bytes = chunk[:32]
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds the maximum allowed size of {MAX_UPLOAD_MB} MB.",
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        if not _has_valid_video_signature(header_bytes, extension):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"File contents do not match a valid {extension.lstrip('.').upper()} "
                    "video header."
                ),
            )
    except HTTPException:
        safe_unlink(stored_path)
        raise
    except OSError as exc:
        safe_unlink(stored_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to store the uploaded video temporarily.",
        ) from exc
    finally:
        await file.close()

    display_name = _sanitize_display_name(original_name)
    task_record = {
        "task_id": task_id,
        "filename": display_name,
        "format": extension.lstrip(".").upper(),
        "size_bytes": total_bytes,
        "status": "uploaded",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_epoch": time.time(),
        "internal_path": str(stored_path),
        "message": "Video validated and uploaded successfully.",
        "stages": _initial_stages(upload_completed=True),
        "missing_checkpoints": [],
        "result": None,
    }

    with _tasks_lock:
        _tasks[task_id] = task_record

    return _public_task_view(task_record)


@app.delete("/upload/{task_id}", tags=["Video"])
async def delete_upload(task_id: str) -> dict[str, Any]:
    """Delete an uploaded temporary video and remove its task record."""
    with _tasks_lock:
        task = _tasks.pop(task_id, None)

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Upload task not found.",
        )

    safe_unlink(task.get("internal_path"))
    return {"task_id": task_id, "deleted": True}


@app.post("/analyze", tags=["Analysis"])
async def analyze_video(
    payload: AnalyzeRequest,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    """Start asynchronous deepfake analysis, or return 503 if checkpoints are missing."""
    with _tasks_lock:
        task = _tasks.get(payload.task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Upload task not found. Please upload a video first.",
            )
        video_path_str = task.get("internal_path")

    yolo_path, detector_path = get_model_paths(MODELS_DIR)
    missing = check_missing_checkpoints(yolo_path, detector_path)
    if missing:
        stages = _initial_stages(upload_completed=True)
        for st in stages:
            if st["id"] != "upload":
                st["status"] = "pending"
                st["message"] = "Awaiting trained checkpoints"

        message = (
            "The full inference pipeline is integrated, but trained model checkpoints "
            f"are missing: {', '.join(missing)}. No placeholder or fabricated prediction "
            "was generated. See models/README.md and Stage 6 training scripts."
        )
        with _tasks_lock:
            task = _tasks.get(payload.task_id)
            if task is not None:
                task["status"] = "awaiting_checkpoints"
                task["stages"] = stages
                task["missing_checkpoints"] = missing
                task["message"] = message

        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "task_id": payload.task_id,
                "status": "awaiting_checkpoints",
                "stage": CURRENT_STAGE,
                "missing_checkpoints": missing,
                "message": message,
                "stages": stages,
            },
        )

    if not video_path_str or not Path(video_path_str).is_file():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video is no longer available. Please upload it again.",
        )

    with _tasks_lock:
        task = _tasks.get(payload.task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Upload task not found.")
        if task["status"] == "processing":
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content=_public_task_view(task),
            )
        task["status"] = "processing"
        task["stages"] = _initial_stages(upload_completed=True)
        task["message"] = "Deepfake analysis started in background."
        task["result"] = None
        snapshot = _public_task_view(task)

    background_tasks.add_task(
        _run_analysis_task,
        payload.task_id,
        Path(video_path_str),
        payload.num_frames,
        payload.aggregation,
    )
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=snapshot)


@app.get("/result/{task_id}", tags=["Analysis"])
async def get_result(task_id: str) -> dict[str, Any]:
    """Retrieve current task status, stage progress, or completed analysis result."""
    with _tasks_lock:
        task = _tasks.get(task_id)

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found.",
        )

    return _public_task_view(task)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
