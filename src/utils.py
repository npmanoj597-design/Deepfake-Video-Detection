"""Shared utility functions for logging, timing, file cleanup, and checkpoints."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the project logger cleanly."""
    logger = logging.getLogger("deepfake_detector")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def get_model_paths(models_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Return resolved `(yolo_face_model_path, detector_model_path)` from env or defaults."""
    root_models = (
        Path(models_dir).resolve()
        if models_dir is not None
        else Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models"))).resolve()
    )
    yolo_path = Path(
        os.getenv("YOLO_FACE_MODEL_PATH", str(root_models / "yolov8_face.pt"))
    )
    detector_path = Path(
        os.getenv("DETECTOR_MODEL_PATH", str(root_models / "deepfake_detector.pth"))
    )
    return yolo_path, detector_path


def safe_unlink(path: str | Path | None) -> bool:
    """Delete a file safely if it exists. Returns True if deleted."""
    if not path:
        return False
    target = Path(path)
    try:
        if target.is_file():
            target.unlink()
            return True
    except OSError:
        return False
    return False


def cleanup_old_files(directory: str | Path, max_age_seconds: int) -> int:
    """Remove files inside `directory` older than `max_age_seconds`."""
    target_dir = Path(directory)
    if not target_dir.is_dir():
        return 0
    now = time.time()
    removed = 0
    for entry in target_dir.iterdir():
        if not entry.is_file():
            continue
        try:
            if now - entry.stat().st_mtime > max_age_seconds:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    return removed


class Timer:
    """Simple context manager measuring elapsed wall time in seconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed = time.perf_counter() - self._start


def save_checkpoint_bundle(
    output_path: str | Path,
    model_state_dict: dict[str, Any],
    transformer_config: dict[str, Any],
    feature_backbone: str = "resnet18",
    hidden_dim: int = 256,
    head_dropout: float = 0.3,
    feature_extractor_state_dict: dict[str, Any] | None = None,
    pretrained_backbone: bool = True,
    metrics: dict[str, Any] | None = None,
    epoch: int | None = None,
) -> Path:
    """Save a structured PyTorch checkpoint bundle shared by training and inference."""
    import torch

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "format_version": 1,
        "class_names": ["REAL", "DEEPFAKE"],
        "feature_backbone": feature_backbone,
        "pretrained_backbone": pretrained_backbone,
        "hidden_dim": hidden_dim,
        "head_dropout": head_dropout,
        "transformer_config": transformer_config,
        "model_state_dict": model_state_dict,
    }
    if feature_extractor_state_dict is not None:
        bundle["feature_extractor_state_dict"] = feature_extractor_state_dict
    if metrics is not None:
        bundle["metrics"] = metrics
    if epoch is not None:
        bundle["epoch"] = epoch

    torch.save(bundle, str(target))
    return target


def load_checkpoint_bundle(
    checkpoint_path: str | Path,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load and validate a checkpoint bundle saved by `save_checkpoint_bundle`."""
    import torch

    target = Path(checkpoint_path)
    if not target.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {target.name}")

    bundle = torch.load(str(target), map_location=map_location, weights_only=True)
    if not isinstance(bundle, dict) or "model_state_dict" not in bundle:
        raise ValueError(
            "Invalid checkpoint format: expected a dictionary containing 'model_state_dict'."
        )
    return bundle
