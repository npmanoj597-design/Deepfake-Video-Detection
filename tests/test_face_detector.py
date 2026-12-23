"""Unit tests for src/face_detector.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.face_detector import (  # noqa: E402
    BaseFaceDetector,
    BoundingBox,
    FaceDetectionResult,
    FaceDetectorModelError,
    YOLOv8FaceDetector,
    crop_face,
    draw_face_boxes,
    is_face_class_map,
    select_primary_face,
)


def test_is_face_class_map_rejects_coco_and_accepts_face_models():
    coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}
    assert is_face_class_map(coco_names) is False

    face_names = {0: "face"}
    assert is_face_class_map(face_names) is True
    assert is_face_class_map({0: "human_face"}) is True
    assert is_face_class_map(["background", "Face"]) is True
    assert is_face_class_map({}) is False


def test_bounding_box_geometry_and_clamping():
    box = BoundingBox(x1=-20, y1=10, x2=700, y2=210, confidence=0.92)
    clamped = box.clamp(image_width=640, image_height=640)
    assert clamped.x1 == 0
    assert clamped.x2 == 640
    assert clamped.width == 640
    assert clamped.height == 200
    assert clamped.area == 128000
    assert clamped.to_dict()["confidence"] == 0.92


def test_select_primary_face_strategies():
    small_high_conf = BoundingBox(x1=0, y1=0, x2=40, y2=40, confidence=0.99)
    large_med_conf = BoundingBox(x1=100, y1=100, x2=300, y2=300, confidence=0.81)

    assert select_primary_face([]) is None
    assert select_primary_face([small_high_conf, large_med_conf], strategy="largest") == large_med_conf
    assert select_primary_face([small_high_conf, large_med_conf], strategy="confidence") == small_high_conf

    with pytest.raises(ValueError):
        select_primary_face([small_high_conf], strategy="invalid")


def test_missing_checkpoint_raises_clear_model_error(tmp_path: Path):
    detector = YOLOv8FaceDetector(model_path=tmp_path / "missing_face_model.pt")
    with pytest.raises(FaceDetectorModelError, match="checkpoint not found"):
        detector.load()


def test_crop_face_and_visualization_when_cv2_available():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    frame[150:350, 200:400] = (120, 180, 240)
    box = BoundingBox(x1=200, y1=150, x2=400, y2=350, confidence=0.95)

    crop = crop_face(frame, box, crop_size=(224, 224), margin=0.1)
    assert crop is not None
    assert crop.shape == (224, 224, 3)

    annotated = draw_face_boxes(frame, [box], primary_box=box)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)
    assert cv2 is not None


def test_batch_detect_handles_no_face_frames_cleanly():
    class _StubDetector(BaseFaceDetector):
        def detect_frame(self, frame_rgb, frame_index=0, save_vis_path=None):
            if frame_index == 1:
                return FaceDetectionResult(frame_index=frame_index, boxes=[])
            box = BoundingBox(x1=10, y1=10, x2=50, y2=50, confidence=0.9)
            return FaceDetectionResult(
                frame_index=frame_index,
                boxes=[box],
                primary_box=box,
                face_crop="mock_crop",
            )

    detector = _StubDetector()
    summary = detector.detect_frames([0, 1, 2], frame_indices=[0, 1, 2])
    assert summary.frames_processed == 3
    assert summary.frames_with_face == 2
    assert summary.frames_without_face == 1
    assert summary.total_faces_detected == 2
    assert summary.to_dict()["face_detection_rate"] == pytest.approx(0.6667, abs=1e-4)
