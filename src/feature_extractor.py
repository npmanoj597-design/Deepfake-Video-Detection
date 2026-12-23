"""CNN-based facial feature extraction module (PyTorch).

Workflow implemented (Section 5):
- Converts detected face crops (NumPy RGB arrays, PIL Images, or tensors) into
  normalized PyTorch tensors suitable for CNN backbones.
- Uses a configurable CNN backbone (`resnet18`, `resnet50`, `efficientnet_b0`,
  or lightweight built-in `custom_cnn`).
- Outputs consistent 512-dimensional embeddings (`embedding_dim=512`) compatible
  with the Long-Distance Attention Transformer (Stage 4).
- Supports missing-face frames (`None`) cleanly by producing a zero placeholder
  embedding alongside a boolean `padding_mask` for Transformer attention masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_EMBEDDING_DIM = 512
DEFAULT_INPUT_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_BACKBONES = ("resnet18", "resnet50", "efficientnet_b0", "custom_cnn")


class FeatureExtractionError(Exception):
    """Raised when face crops cannot be converted or encoded into embeddings."""


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise FeatureExtractionError(
            "PyTorch is required for feature extraction. "
            "Install it with: pip install torch torchvision"
        ) from exc
    return torch


def _import_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise FeatureExtractionError(
            "NumPy is required for feature preprocessing. "
            "Install it with: pip install numpy"
        ) from exc
    return np


@dataclass(frozen=True)
class FeatureExtractorConfig:
    """Configuration for CNN face feature extraction."""

    backbone: str = "resnet18"
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE  # (height, width)
    pretrained: bool = False
    normalize_embeddings: bool = True
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    batch_size: int = 16

    def __post_init__(self) -> None:
        if self.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{self.backbone}'. "
                f"Choose one of: {', '.join(SUPPORTED_BACKBONES)}."
            )
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")
        h, w = self.input_size
        if h <= 0 or w <= 0:
            raise ValueError("input_size dimensions must be positive integers.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each have 3 channel values (RGB).")


def resolve_device(preferred: str | None = None) -> str:
    """Select an execution device ('cuda', 'mps', or 'cpu')."""
    torch = _import_torch()
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def preprocess_face_crop(
    crop: Any,
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> Any:
    """Convert a single RGB face crop into a normalized `(3, H, W)` float32 tensor.

    Accepts:
    - NumPy ndarray of shape `(H, W, 3)` in uint8 `[0, 255]` or float `[0, 1]`
    - PIL Image (converted to RGB)
    - PyTorch Tensor of shape `(3, H, W)` or `(H, W, 3)`
    """
    torch = _import_torch()
    import torch.nn.functional as F

    if crop is None:
        raise FeatureExtractionError("Cannot preprocess a None face crop.")

    if isinstance(crop, torch.Tensor):
        tensor = crop.detach().float()
        if tensor.ndim != 3:
            raise FeatureExtractionError(f"Expected 3D crop tensor, got shape {tuple(tensor.shape)}.")
        if tensor.shape[0] != 3 and tensor.shape[2] == 3:
            tensor = tensor.permute(2, 0, 1)
        if tensor.shape[0] != 3:
            raise FeatureExtractionError(f"Expected 3 RGB channels, got tensor shape {tuple(tensor.shape)}.")
        if float(tensor.max()) > 1.0:
            tensor = tensor / 255.0
    else:
        np = _import_numpy()
        # Support PIL.Image transparently via numpy conversion
        if hasattr(crop, "convert"):
            arr = np.asarray(crop.convert("RGB"))
        else:
            arr = np.asarray(crop)

        if arr.ndim != 3 or arr.shape[2] != 3:
            raise FeatureExtractionError(
                f"Expected HxWx3 RGB face crop array, got shape {getattr(arr, 'shape', None)}."
            )
        if np.issubdtype(arr.dtype, np.floating):
            arr_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
        else:
            arr_f = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)

        tensor = torch.from_numpy(arr_f).permute(2, 0, 1).contiguous()

    # Resize to target (H, W) with bilinear interpolation if needed
    target_h, target_w = input_size
    if tensor.shape[1] != target_h or tensor.shape[2] != target_w:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


def build_cnn_feature_extractor(config: FeatureExtractorConfig | None = None) -> Any:
    """Build a PyTorch `nn.Module` mapping `(B, 3, H, W)` face crops -> `(B, embedding_dim)`."""
    torch = _import_torch()
    import torch.nn as nn

    cfg = config or FeatureExtractorConfig()

    class _CustomFaceCNN(nn.Module):
        """Lightweight built-in CNN backbone (no torchvision download required)."""

        def __init__(self, embedding_dim: int) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.projector = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256, embedding_dim),
                nn.LayerNorm(embedding_dim),
            )

        def forward(self, x: Any) -> Any:
            return self.projector(self.features(x))

    class _CNNFeatureExtractor(nn.Module):
        """Unified CNN wrapper enforcing consistent `embedding_dim` output."""

        def __init__(self, cfg_inner: FeatureExtractorConfig) -> None:
            super().__init__()
            self.config = cfg_inner
            self.embedding_dim = cfg_inner.embedding_dim
            self.normalize_embeddings = cfg_inner.normalize_embeddings

            if cfg_inner.backbone == "custom_cnn":
                self.backbone = _CustomFaceCNN(cfg_inner.embedding_dim)
                self.projection: Any = nn.Identity()
            else:
                try:
                    import torchvision.models as tv_models
                except ImportError as exc:
                    raise FeatureExtractionError(
                        "torchvision is required for ResNet/EfficientNet backbones. "
                        "Install it with: pip install torchvision"
                    ) from exc

                if cfg_inner.backbone == "resnet18":
                    weights = (
                        tv_models.ResNet18_Weights.DEFAULT
                        if cfg_inner.pretrained
                        else None
                    )
                    net = tv_models.resnet18(weights=weights)
                    raw_dim = net.fc.in_features
                    net.fc = nn.Identity()
                    self.backbone = net
                elif cfg_inner.backbone == "resnet50":
                    weights = (
                        tv_models.ResNet50_Weights.DEFAULT
                        if cfg_inner.pretrained
                        else None
                    )
                    net = tv_models.resnet50(weights=weights)
                    raw_dim = net.fc.in_features
                    net.fc = nn.Identity()
                    self.backbone = net
                elif cfg_inner.backbone == "efficientnet_b0":
                    weights = (
                        tv_models.EfficientNet_B0_Weights.DEFAULT
                        if cfg_inner.pretrained
                        else None
                    )
                    net = tv_models.efficientnet_b0(weights=weights)
                    raw_dim = net.classifier[1].in_features
                    net.classifier = nn.Identity()
                    self.backbone = net
                else:
                    raise ValueError(f"Unsupported backbone: {cfg_inner.backbone}")

                if raw_dim == cfg_inner.embedding_dim:
                    self.projection = nn.Identity()
                else:
                    self.projection = nn.Sequential(
                        nn.Linear(raw_dim, cfg_inner.embedding_dim),
                        nn.LayerNorm(cfg_inner.embedding_dim),
                    )

        def forward(self, x: Any) -> Any:
            feats = self.backbone(x)
            feats = self.projection(feats)
            if self.normalize_embeddings:
                feats = nn.functional.normalize(feats, p=2, dim=-1)
            return feats

    return _CNNFeatureExtractor(cfg)


class FaceFeatureExtractor:
    """High-level wrapper for extracting ordered 512-d face embeddings."""

    def __init__(
        self,
        config: FeatureExtractorConfig | None = None,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.config = config or FeatureExtractorConfig()
        self._preferred_device = device
        self._device: str | None = None
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Lazily initialize the CNN backbone on the target device."""
        torch = _import_torch()
        if self._device is None:
            self._device = resolve_device(self._preferred_device)
        if self._model is None:
            self._model = build_cnn_feature_extractor(self.config)
        self._model.to(self._device)
        self._model.eval()
        # Confirm model resides in inference mode
        assert not torch.is_grad_enabled() or not self._model.training

    def extract_batch(self, face_crops: Sequence[Any]) -> Any:
        """Extract `(N, embedding_dim)` float32 tensor for valid (non-None) face crops."""
        torch = _import_torch()
        if not face_crops:
            raise FeatureExtractionError("No face crops supplied for feature extraction.")

        self.load()
        preprocessed = [
            preprocess_face_crop(
                crop,
                input_size=self.config.input_size,
                mean=self.config.mean,
                std=self.config.std,
            )
            for crop in face_crops
        ]

        embeddings: list[Any] = []
        bs = self.config.batch_size
        with torch.no_grad():
            for start in range(0, len(preprocessed), bs):
                batch_tensor = torch.stack(preprocessed[start : start + bs], dim=0).to(
                    self._device
                )
                out = self._model(batch_tensor)
                embeddings.append(out.detach().cpu())

        return torch.cat(embeddings, dim=0)

    def extract_sequence(
        self,
        face_crops: Sequence[Any | None],
        require_at_least_one_face: bool = True,
    ) -> tuple[Any, Any]:
        """Extract `(T, embedding_dim)` sequence tensor and `(T,)` boolean `padding_mask`.

        Positions where `face_crops[t]` is `None` (no face detected by YOLOv8)
        receive a zero vector and `padding_mask[t] = True` so PyTorch's
        `TransformerEncoder(src_key_padding_mask=...)` ignores missing frames
        while preserving temporal indices for detected frames.
        """
        torch = _import_torch()
        seq_len = len(face_crops)
        if seq_len == 0:
            raise FeatureExtractionError("Cannot extract features from an empty frame sequence.")

        valid_positions: list[int] = []
        valid_crops: list[Any] = []
        for idx, crop in enumerate(face_crops):
            if crop is not None:
                valid_positions.append(idx)
                valid_crops.append(crop)

        if not valid_crops:
            if require_at_least_one_face:
                raise FeatureExtractionError(
                    "No faces were detected in any extracted frame."
                )
            zeros = torch.zeros((seq_len, self.config.embedding_dim), dtype=torch.float32)
            mask = torch.ones((seq_len,), dtype=torch.bool)
            return zeros, mask

        valid_embeddings = self.extract_batch(valid_crops)
        sequence = torch.zeros((seq_len, self.config.embedding_dim), dtype=torch.float32)
        padding_mask = torch.ones((seq_len,), dtype=torch.bool)

        for emb_row, pos in zip(valid_embeddings, valid_positions):
            sequence[pos] = emb_row
            padding_mask[pos] = False

        return sequence, padding_mask


def save_features(
    features: Any,
    output_path: str | Path,
    padding_mask: Any | None = None,
) -> Path:
    """Persist extracted sequence embeddings (and optional mask) using `torch.save`."""
    torch = _import_torch()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"features": features.detach().cpu()}
    if padding_mask is not None:
        payload["padding_mask"] = padding_mask.detach().cpu()
    torch.save(payload, str(target))
    return target


def load_features(input_path: str | Path) -> dict[str, Any]:
    """Load cached embeddings saved by `save_features`."""
    torch = _import_torch()
    target = Path(input_path)
    if not target.is_file():
        raise FeatureExtractionError(f"Feature cache file not found: {target.name}")
    return torch.load(str(target), map_location="cpu", weights_only=True)
