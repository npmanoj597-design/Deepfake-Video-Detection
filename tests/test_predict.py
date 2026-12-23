"""End-to-end integration tests for src/predict.py and src/utils.py."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.attention_transformer import TransformerConfig  # noqa: E402
from src.classifier import DeepfakeTemporalClassifier  # noqa: E402
from src.face_detector import BaseFaceDetector, BoundingBox, FaceDetectionResult  # noqa: E402
from src.feature_extractor import (  # noqa: E402
    FaceFeatureExtractor,
    FeatureExtractorConfig,
    build_cnn_feature_extractor,
)
from src.predict import (  # noqa: E402
    DeepfakePredictor,
    InferenceConfig,
    ModelNotReadyError,
    PipelineError,
    check_missing_checkpoints,
)
from src.utils import load_checkpoint_bundle, save_checkpoint_bundle  # noqa: E402


def _write_synthetic_video(path: Path, frames: int = 12) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((240, 320, 3), fill_value=(i * 15) % 255, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


def test_missing_checkpoints_raises_model_not_ready(tmp_path: Path):
    yolo_missing = tmp_path / "yolov8_face.pt"
    det_missing = tmp_path / "deepfake_detector.pth"

    missing = check_missing_checkpoints(yolo_missing, det_missing)
    assert len(missing) == 2

    predictor = DeepfakePredictor(
        yolo_model_path=yolo_missing,
        detector_model_path=det_missing,
    )
    with pytest.raises(ModelNotReadyError):
        predictor.predict_video(tmp_path / "video.mp4")


def test_checkpoint_bundle_save_and_load_roundtrip(tmp_path: Path):
    t_cfg = TransformerConfig(embed_dim=512, num_heads=8, num_layers=1)
    model = DeepfakeTemporalClassifier(transformer_config=t_cfg)

    ckpt_path = save_checkpoint_bundle(
        tmp_path / "detector.pth",
        model_state_dict=model.state_dict(),
        transformer_config=t_cfg.__dict__,
        feature_backbone="custom_cnn",
        epoch=3,
        metrics={"val_f1": 0.0},
    )
    loaded = load_checkpoint_bundle(ckpt_path)
    assert loaded["class_names"] == ["REAL", "DEEPFAKE"]
    assert loaded["feature_backbone"] == "custom_cnn"
    assert loaded["epoch"] == 3
    assert "model_state_dict" in loaded


def test_end_to_end_pipeline_with_synthetic_video_and_stub_detector(tmp_path: Path):
    """Verify full data flow (OpenCV -> FaceCrop -> CNN -> Transformer -> Softmax)."""
    video_path = tmp_path / "test_clip.avi"
    _write_synthetic_video(video_path, frames=10)

    class _MockFaceDetector(BaseFaceDetector):
        def detect_frame(self, frame_rgb, frame_index=0, save_vis_path=None):
            # Simulate a missing face on the first sampled frame (index 0) to test masking
            if frame_index == 0:
                return FaceDetectionResult(frame_index=frame_index, boxes=[])
            box = BoundingBox(x1=80, y1=80, x2=240, y2=240, confidence=0.9)
            crop = frame_rgb[80:240, 80:240]
            return FaceDetectionResult(
                frame_index=frame_index,
                boxes=[box],
                primary_box=box,
                face_crop=crop,
            )

    fe_cfg = FeatureExtractorConfig(
        backbone="custom_cnn",
        embedding_dim=512,
        input_size=(112, 112),
    )
    extractor = FaceFeatureExtractor(
        config=fe_cfg,
        device="cpu",
        model=build_cnn_feature_extractor(fe_cfg),
    )
    temporal_model = DeepfakeTemporalClassifier(
        transformer_config=TransformerConfig(embed_dim=512, num_heads=8, num_layers=1)
    )

    stage_events: list[tuple[str, str]] = []
    predictor = DeepfakePredictor(
        face_detector=_MockFaceDetector(),
        feature_extractor=extractor,
        temporal_model=temporal_model,
        device="cpu",
    )
    result = predictor.predict_video(
        video_path,
        config=InferenceConfig(num_frames=6, aggregation="mean"),
        on_stage_change=lambda sid, st, _msg: stage_events.append((sid, st)),
    )

    assert result["prediction"] in {"REAL", "DEEPFAKE"}
    assert result["real_probability"] + result["deepfake_probability"] == pytest.approx(1.0, abs=1e-3)
    assert result["frames_analyzed"] == 6
    assert result["frames_with_face"] == 5
    assert result["frames_without_face"] == 1
    assert result["aggregation"] == "mean"
    assert "mean" in result["aggregation_comparison"]
    assert "max" in result["aggregation_comparison"]
    assert result["processing_time_seconds"] >= 0.0
    assert ("classify", "completed") in stage_events


def test_end_to_end_pipeline_raises_when_no_faces_detected(tmp_path: Path):
    video_path = tmp_path / "empty_faces.avi"
    _write_synthetic_video(video_path, frames=6)

    class _NoFaceDetector(BaseFaceDetector):
        def detect_frame(self, frame_rgb, frame_index=0, save_vis_path=None):
            return FaceDetectionResult(frame_index=frame_index, boxes=[])

    fe_cfg = FeatureExtractorConfig(backbone="custom_cnn", embedding_dim=512, input_size=(64, 64))
    predictor = DeepfakePredictor(
        face_detector=_NoFaceDetector(),
        feature_extractor=FaceFeatureExtractor(
            config=fe_cfg,
            device="cpu",
            model=build_cnn_feature_extractor(fe_cfg),
        ),
        temporal_model=DeepfakeTemporalClassifier(
            transformer_config=TransformerConfig(embed_dim=512, num_heads=8, num_layers=1)
        ),
        device="cpu",
    )
    with pytest.raises(PipelineError, match="No human faces"):
        predictor.predict_video(video_path, config=InferenceConfig(num_frames=4))
