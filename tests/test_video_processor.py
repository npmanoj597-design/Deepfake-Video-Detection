"""Unit tests for src/video_processor.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.video_processor import (  # noqa: E402
    VideoProcessingConfig,
    VideoProcessingError,
    compute_frame_indices,
    extract_frames,
    preprocess_frame,
    save_frames,
    validate_video_file,
)


def test_compute_frame_indices_preserves_temporal_order():
    indices = compute_frame_indices(total_frames=120, num_frames=16)
    assert len(indices) == 16
    assert indices[0] == 0
    assert indices[-1] == 119
    assert indices == sorted(indices)
    assert len(set(indices)) == len(indices)


def test_compute_frame_indices_handles_short_video_without_duplication():
    indices = compute_frame_indices(total_frames=5, num_frames=32)
    assert indices == [0, 1, 2, 3, 4]


def test_compute_frame_indices_single_frame():
    assert compute_frame_indices(total_frames=10, num_frames=1) == [5]


def test_compute_frame_indices_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        compute_frame_indices(total_frames=0, num_frames=8)
    with pytest.raises(ValueError):
        compute_frame_indices(total_frames=10, num_frames=0)


def test_video_processing_config_validation():
    cfg = VideoProcessingConfig(target_size=(640, 640), num_frames=32, normalize=True)
    assert cfg.target_size == (640, 640)
    with pytest.raises(ValueError):
        VideoProcessingConfig(target_size=(0, 640))
    with pytest.raises(ValueError):
        VideoProcessingConfig(num_frames=0)


def _create_synthetic_avi(path: Path, frame_count: int = 24, size: tuple[int, int] = (320, 240)) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 12.0, size)
    assert writer.isOpened(), "OpenCV VideoWriter failed to open synthetic AVI"
    try:
        for i in range(frame_count):
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 10) % 256  # Encode temporal progression in Blue channel
            frame[:, :, 2] = 180
            writer.write(frame)
    finally:
        writer.release()


def test_preprocess_frame_resizes_and_normalizes():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    fake_bgr = np.full((120, 160, 3), fill_value=127, dtype=np.uint8)
    u8, norm = preprocess_frame(fake_bgr, target_size=(640, 640), normalize=True, to_rgb=True)
    assert u8.shape == (640, 640, 3)
    assert u8.dtype == np.uint8
    assert norm is not None
    assert norm.shape == (640, 640, 3)
    assert norm.dtype == np.float32
    assert 0.0 <= float(norm.min()) <= float(norm.max()) <= 1.0


def test_validate_and_extract_synthetic_video(tmp_path: Path):
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    video_file = tmp_path / "synthetic.avi"
    _create_synthetic_avi(video_file, frame_count=20, size=(320, 240))

    meta = validate_video_file(video_file)
    assert meta.extension == "AVI"
    assert meta.total_frames >= 1
    assert meta.width == 320
    assert meta.height == 240

    processed = extract_frames(video_file, num_frames=8, target_size=(640, 640), normalize=True)
    assert processed.num_extracted_frames == 8
    assert processed.frames_uint8.shape == (8, 640, 640, 3)
    assert processed.frames_normalized is not None
    assert processed.frames_normalized.shape == (8, 640, 640, 3)
    assert processed.frames_normalized.dtype == np.float32
    assert processed.frame_indices == sorted(processed.frame_indices)
    assert 0.0 <= float(processed.frames_normalized.min())
    assert float(processed.frames_normalized.max()) <= 1.0

    # Ensure save_frames writes all 8 images cleanly
    saved = save_frames(processed.frames_uint8, tmp_path / "frames_out")
    assert len(saved) == 8
    assert all(p.is_file() for p in saved)


def test_validate_rejects_missing_or_corrupt_video(tmp_path: Path):
    pytest.importorskip("cv2")

    with pytest.raises(VideoProcessingError):
        validate_video_file(tmp_path / "does_not_exist.mp4")

    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not valid video bytes")
    with pytest.raises(VideoProcessingError):
        validate_video_file(bad_file)
