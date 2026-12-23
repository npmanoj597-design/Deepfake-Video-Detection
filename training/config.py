"""Centralized configuration for DFD dataset preparation, training, and evaluation.

Dataset reference (Section 9):
- Deep Fake Detection (DFD) Entire Original Dataset
  - Real videos: 363
  - Fake videos: 3,068
  - Total videos: 3,431
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class TrainingConfig:
    # Paths
    dataset_root: Path = field(default_factory=lambda: BASE_DIR / "data" / "DFD")
    real_subdir: str = "DFD_original sequences"
    fake_subdir: str = "DFD_manipulated_sequences"
    processed_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "processed")
    manifest_path: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "processed" / "manifest.json"
    )
    features_dir: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "processed" / "features"
    )
    yolo_face_model_path: Path = field(
        default_factory=lambda: BASE_DIR / "models" / "yolov8_face.pt"
    )
    detector_checkpoint_path: Path = field(
        default_factory=lambda: BASE_DIR / "models" / "deepfake_detector.pth"
    )
    training_output_dir: Path = field(
        default_factory=lambda: BASE_DIR / "outputs" / "training"
    )
    eval_output_dir: Path = field(
        default_factory=lambda: BASE_DIR / "outputs" / "evaluation"
    )

    # Frame & Face extraction
    num_frames: int = 32
    frame_size: tuple[int, int] = (640, 640)
    face_crop_size: tuple[int, int] = (224, 224)
    face_confidence: float = 0.35

    # Feature extractor
    feature_backbone: str = "resnet18"
    embedding_dim: int = 512
    pretrained_backbone: bool = True

    # Long-Distance Attention Transformer
    num_heads: int = 8
    num_layers: int = 2
    ffn_dim: int = 1024
    transformer_dropout: float = 0.1
    max_seq_len: int = 256

    # Classification head
    hidden_dim: int = 256
    head_dropout: float = 0.3

    # Video-level split ratios (must sum to 1.0)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Training hyperparameters
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 7
    imbalance_strategy: str = "class_weights"  # "class_weights" or "weighted_sampler"
    device: str | None = None

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if self.imbalance_strategy not in {"class_weights", "weighted_sampler"}:
            raise ValueError(
                "imbalance_strategy must be 'class_weights' or 'weighted_sampler'."
            )
