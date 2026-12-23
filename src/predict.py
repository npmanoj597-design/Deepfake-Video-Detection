"""End-to-end Deepfake Video Detection inference pipeline.

Connects all AI stages in sequence:
1. OpenCV frame extraction (`src/video_processor.py`)
2. Face-specific YOLOv8 detection & cropping (`src/face_detector.py`)
3. CNN 512-d feature extraction (`src/feature_extractor.py`)
4. Long-Distance Attention Transformer (`src/attention_transformer.py`)
5. Fully Connected Softmax classification + video-level aggregation (`src/classifier.py`)

Important safety rule:
- If either required trained checkpoint is missing, raises `ModelNotReadyError`.
  Never runs random/untrained weights or returns fabricated predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.face_detector import BaseFaceDetector, YOLOv8FaceDetector
from src.feature_extractor import (
    FaceFeatureExtractor,
    FeatureExtractorConfig,
    build_cnn_feature_extractor,
    resolve_device,
)
from src.utils import Timer, configure_logging, get_model_paths, load_checkpoint_bundle
from src.video_processor import extract_frames

logger = configure_logging()

StageCallback = Callable[[str, str, str], None]


class PipelineError(Exception):
    """Raised when video inference fails at any processing stage."""


class ModelNotReadyError(PipelineError):
    """Raised when required trained checkpoints are missing on disk."""

    def __init__(self, message: str, missing_checkpoints: list[str] | None = None) -> None:
        super().__init__(message)
        self.missing_checkpoints = missing_checkpoints or []


@dataclass(frozen=True)
class InferenceConfig:
    """Runtime settings for end-to-end deepfake video prediction."""

    num_frames: int = 32
    frame_size: tuple[int, int] = (640, 640)
    aggregation: str = "mean"
    face_confidence: float = 0.35
    visualize_dir: Path | None = None
    device: str | None = None


def check_missing_checkpoints(
    yolo_model_path: str | Path | None = None,
    detector_model_path: str | Path | None = None,
) -> list[str]:
    """Return human-readable identifiers for any missing required checkpoints."""
    default_yolo, default_detector = get_model_paths()
    yolo_path = Path(yolo_model_path) if yolo_model_path is not None else default_yolo
    detector_path = (
        Path(detector_model_path) if detector_model_path is not None else default_detector
    )

    missing: list[str] = []
    if not yolo_path.is_file():
        missing.append(f"yolov8_face.pt (expected at {yolo_path.name})")
    if not detector_path.is_file():
        missing.append(f"deepfake_detector.pth (expected at {detector_path.name})")
    return missing


def _build_summary_text(
    prediction: str,
    confidence: float,
    frames_analyzed: int,
    frames_with_face: int,
    aggregation: str,
) -> str:
    pct = confidence * 100.0
    if prediction == "DEEPFAKE":
        return (
            f"The temporal attention model classified this video as DEEPFAKE "
            f"({pct:.1f}% confidence) using {aggregation.upper()} aggregation "
            f"across {frames_with_face} face-detected frame(s) out of {frames_analyzed} extracted."
        )
    return (
        f"The temporal attention model classified this video as REAL "
        f"({pct:.1f}% confidence) using {aggregation.upper()} aggregation "
        f"across {frames_with_face} face-detected frame(s) out of {frames_analyzed} extracted."
    )


class DeepfakePredictor:
    """Modular orchestrator executing real video-to-prediction inference."""

    def __init__(
        self,
        yolo_model_path: str | Path | None = None,
        detector_model_path: str | Path | None = None,
        face_detector: BaseFaceDetector | None = None,
        feature_extractor: FaceFeatureExtractor | None = None,
        temporal_model: Any | None = None,
        device: str | None = None,
    ) -> None:
        default_yolo, default_detector = get_model_paths()
        self.yolo_model_path = Path(yolo_model_path) if yolo_model_path else default_yolo
        self.detector_model_path = (
            Path(detector_model_path) if detector_model_path else default_detector
        )
        self._preferred_device = device
        self._device: str | None = None
        self.face_detector = face_detector
        self.feature_extractor = feature_extractor
        self.temporal_model = temporal_model
        self._injected = any(
            obj is not None
            for obj in (face_detector, feature_extractor, temporal_model)
        )

    def _ensure_models_loaded(self) -> None:
        """Load trained checkpoints lazily; refuse if required files are missing."""
        if (
            self.face_detector is not None
            and self.feature_extractor is not None
            and self.temporal_model is not None
        ):
            if self._device is None:
                self._device = resolve_device(self._preferred_device)
            return

        if not self._injected:
            missing = check_missing_checkpoints(
                self.yolo_model_path, self.detector_model_path
            )
            if missing:
                raise ModelNotReadyError(
                    "Trained model checkpoints are missing. Cannot run real inference "
                    "without both a face-specific YOLOv8 checkpoint and a trained "
                    "deepfake temporal detector checkpoint.",
                    missing_checkpoints=missing,
                )

        import torch

        from src.attention_transformer import TransformerConfig
        from src.classifier import DeepfakeTemporalClassifier

        self._device = resolve_device(self._preferred_device)
        bundle = load_checkpoint_bundle(self.detector_model_path, map_location="cpu")

        if self.face_detector is None:
            detector = YOLOv8FaceDetector(
                model_path=self.yolo_model_path,
                device=self._device,
            )
            detector.load()
            self.face_detector = detector

        if self.feature_extractor is None:
            backbone = str(bundle.get("feature_backbone", "resnet18"))
            fe_state = bundle.get("feature_extractor_state_dict")
            use_pretrained = (
                False
                if fe_state is not None
                else bool(bundle.get("pretrained_backbone", True))
            )
            fe_cfg = FeatureExtractorConfig(
                backbone=backbone,
                embedding_dim=int(
                    bundle.get("transformer_config", {}).get("embed_dim", 512)
                ),
                pretrained=use_pretrained,
            )
            cnn_model = None
            if fe_state is not None:
                cnn_model = build_cnn_feature_extractor(fe_cfg)
                cnn_model.load_state_dict(fe_state)
            self.feature_extractor = FaceFeatureExtractor(
                config=fe_cfg,
                device=self._device,
                model=cnn_model,
            )
            self.feature_extractor.load()

        if self.temporal_model is None:
            t_cfg = TransformerConfig(**bundle.get("transformer_config", {}))
            model = DeepfakeTemporalClassifier(
                transformer_config=t_cfg,
                hidden_dim=int(bundle.get("hidden_dim", 256)),
                head_dropout=float(bundle.get("head_dropout", 0.3)),
            )
            model.load_state_dict(bundle["model_state_dict"])
            model.to(self._device)
            model.eval()
            self.temporal_model = model

    def predict_video(
        self,
        video_path: str | Path,
        config: InferenceConfig | None = None,
        on_stage_change: StageCallback | None = None,
    ) -> dict[str, Any]:
        """Execute full video-level deepfake detection and return structured results."""
        import torch

        from src.classifier import compare_aggregation_strategies

        cfg = config or InferenceConfig()

        def notify(stage_id: str, status: str, message: str = "") -> None:
            if on_stage_change is not None:
                on_stage_change(stage_id, status, message)

        self._ensure_models_loaded()
        assert self.face_detector is not None
        assert self.feature_extractor is not None
        assert self.temporal_model is not None

        with Timer() as total_timer:
            # Stage 2A: Frame Extraction (OpenCV)
            notify("frames", "active", "Extracting and preprocessing frames…")
            processed = extract_frames(
                video_path=video_path,
                num_frames=cfg.num_frames,
                target_size=cfg.frame_size,
                normalize=True,
                to_rgb=True,
            )
            notify(
                "frames",
                "completed",
                f"Extracted {processed.num_extracted_frames} ordered frames.",
            )

            # Stage 2B: Face Detection (Face-Specific YOLOv8)
            notify("faces", "active", "Detecting and cropping faces…")
            face_summary = self.face_detector.detect_frames(
                processed.frames_uint8,
                visualize_dir=cfg.visualize_dir,
                frame_indices=processed.frame_indices,
            )
            if face_summary.frames_with_face == 0:
                raise PipelineError(
                    "No human faces were detected in the extracted video frames."
                )
            notify(
                "faces",
                "completed",
                f"Detected faces in {face_summary.frames_with_face}/{face_summary.frames_processed} frames.",
            )

            # Stage 3: CNN Feature Extraction (512-d embeddings)
            notify("features", "active", "Extracting 512-d facial feature vectors…")
            face_crops = [r.face_crop for r in face_summary.results]
            embeddings, padding_mask = self.feature_extractor.extract_sequence(
                face_crops,
                require_at_least_one_face=True,
            )
            notify("features", "completed", "Generated ordered 512-d embeddings.")

            # Stage 4: Long-Distance Attention Transformer
            notify("attention", "active", "Analyzing temporal frame relationships…")
            device = self._device or "cpu"
            seq_batch = embeddings.unsqueeze(0).to(device)
            mask_batch = padding_mask.unsqueeze(0).to(device)

            self.temporal_model.eval()
            with torch.no_grad():
                outputs = self.temporal_model(
                    seq_batch,
                    padding_mask=mask_batch,
                    return_frame_logits=True,
                )
            notify("attention", "completed", "Temporal attention analysis complete.")

            # Stage 5: Classification & Video-Level Aggregation
            notify("classify", "active", "Computing Softmax probabilities…")
            frame_logits = outputs["frame_logits"][0].detach().cpu()
            frame_probs = torch.softmax(frame_logits, dim=-1)
            mask_cpu = padding_mask.detach().cpu()

            comparison = compare_aggregation_strategies(frame_probs, padding_mask=mask_cpu)
            selected = comparison[cfg.aggregation]
            notify("classify", "completed", f"Final verdict: {selected.prediction}")

        summary_text = _build_summary_text(
            prediction=selected.prediction,
            confidence=selected.confidence,
            frames_analyzed=processed.num_extracted_frames,
            frames_with_face=face_summary.frames_with_face,
            aggregation=cfg.aggregation,
        )

        return {
            "prediction": selected.prediction,
            "confidence": round(selected.confidence, 4),
            "real_probability": round(selected.real_probability, 4),
            "deepfake_probability": round(selected.deepfake_probability, 4),
            "frames_analyzed": processed.num_extracted_frames,
            "faces_detected": face_summary.total_faces_detected,
            "frames_with_face": face_summary.frames_with_face,
            "frames_without_face": face_summary.frames_without_face,
            "processing_time_seconds": round(total_timer.elapsed, 3),
            "aggregation": cfg.aggregation,
            "summary": summary_text,
            "aggregation_comparison": {
                "mean": comparison["mean"].to_dict(),
                "max": comparison["max"].to_dict(),
            },
            "video_metadata": processed.metadata.to_dict(),
        }
