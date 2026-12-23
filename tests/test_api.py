"""Automated API tests for app.py (updated for Stage 5 pipeline integration)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app  # noqa: E402

client = TestClient(app)


def _minimal_mp4_bytes() -> bytes:
    """Return a minimal synthetic MP4 ftyp header for upload validation tests."""
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41"


def _minimal_avi_bytes() -> bytes:
    """Return a minimal synthetic AVI RIFF header for upload validation tests."""
    return b"RIFF\x24\x00\x00\x00AVI LIST\x18\x00\x00\x00hdrl"


def test_root_serves_html():
    res = client.get("/", headers={"Accept": "text/html"})
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Deepfake Video Detection" in res.text


def test_health_endpoint_reports_honest_pipeline_status():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["stage"] == "stage_5_pipeline_integrated"
    assert "dependencies" in data
    assert "models" in data
    assert "MP4" in data["allowed_formats"]
    assert "AVI" in data["allowed_formats"]
    assert "MOV" in data["allowed_formats"]


def test_static_assets_served():
    css = client.get("/static/style.css")
    js = client.get("/static/script.js")
    assert css.status_code == 200
    assert js.status_code == 200


def test_upload_rejects_unsupported_extension():
    res = client.post(
        "/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_upload_rejects_empty_file():
    res = client.post(
        "/upload",
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_upload_rejects_fake_mp4_header():
    res = client.post(
        "/upload",
        files={"file": ("fake.mp4", io.BytesIO(b"NOT_A_REAL_VIDEO_123456"), "video/mp4")},
    )
    assert res.status_code == 400
    assert "header" in res.json()["detail"].lower()


def test_upload_analyze_result_and_cleanup_flow():
    upload_res = client.post(
        "/upload",
        files={"file": ("sample clip.mp4", io.BytesIO(_minimal_mp4_bytes()), "video/mp4")},
    )
    assert upload_res.status_code == 201
    uploaded = upload_res.json()
    task_id = uploaded["task_id"]
    assert uploaded["format"] == "MP4"
    assert uploaded["status"] == "uploaded"
    assert "internal_path" not in uploaded

    # Without trained checkpoints on disk, /analyze must return 503 honestly
    analyze_res = client.post(
        "/analyze",
        json={"task_id": task_id, "num_frames": 32, "aggregation": "mean"},
    )
    assert analyze_res.status_code == 503
    analyze_data = analyze_res.json()
    assert analyze_data["status"] == "awaiting_checkpoints"
    assert len(analyze_data["missing_checkpoints"]) >= 1
    assert "prediction" not in analyze_data

    # Result reflects real status without server paths
    result_res = client.get(f"/result/{task_id}")
    assert result_res.status_code == 200
    result_data = result_res.json()
    assert result_data["task_id"] == task_id
    assert result_data["status"] == "awaiting_checkpoints"
    assert result_data["result"] is None
    assert "internal_path" not in result_data

    # Cleanup removes temporary upload and task
    del_res = client.delete(f"/upload/{task_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    missing_res = client.get(f"/result/{task_id}")
    assert missing_res.status_code == 404


def test_upload_accepts_avi_and_cleans_up():
    upload_res = client.post(
        "/upload",
        files={"file": ("clip.avi", io.BytesIO(_minimal_avi_bytes()), "video/x-msvideo")},
    )
    assert upload_res.status_code == 201
    task_id = upload_res.json()["task_id"]
    assert client.delete(f"/upload/{task_id}").status_code == 200
