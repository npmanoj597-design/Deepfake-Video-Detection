"""Classification head, combined temporal model, and video-level aggregation.

Consistent two-class indexing across training & inference (Sections 7 & 8):
- Index 0 -> REAL
- Index 1 -> DEEPFAKE
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.attention_transformer import (
    LongDistanceAttentionTransformer,
    TransformerConfig,
)

CLASS_REAL = 0
CLASS_DEEPFAKE = 1
CLASS_NAMES = ("REAL", "DEEPFAKE")
SUPPORTED_AGGREGATIONS = ("mean", "max")


@dataclass(frozen=True)
class PredictionResult:
    """Structured two-class video-level prediction."""

    prediction: str
    real_probability: float
    deepfake_probability: float
    confidence: float
    aggregation: str
    valid_frames: int

    def format_probabilities(self) -> str:
        """Format probabilities exactly as specified in Section 7."""
        return (
            f"REAL: {self.real_probability:.2f}\n"
            f"DEEPFAKE: {self.deepfake_probability:.2f}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "real_probability": round(self.real_probability, 4),
            "deepfake_probability": round(self.deepfake_probability, 4),
            "confidence": round(self.confidence, 4),
            "aggregation": self.aggregation,
            "valid_frames": self.valid_frames,
        }


class ClassificationHead(nn.Module):
    """Fully Connected -> ReLU -> Dropout -> 2-class output layer (+ Softmax helper)."""

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError("Deepfake classifier requires exactly 2 classes (REAL, DEEPFAKE).")
        self.network = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits `(..., 2)` for `CrossEntropyLoss`."""
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return Softmax probabilities `[P(REAL), P(DEEPFAKE)]` summing to 1.0."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


class DeepfakeTemporalClassifier(nn.Module):
    """End-to-end temporal model: Long-Distance Attention Transformer + FC Head.

    Takes sequence embeddings `(B, T, embed_dim)` from the CNN feature extractor
    and produces both frame-level logits `(B, T, 2)` and pooled video-level
    logits `(B, 2)`.
    """

    def __init__(
        self,
        transformer_config: TransformerConfig | None = None,
        hidden_dim: int = 256,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.transformer = LongDistanceAttentionTransformer(transformer_config)
        embed_dim = self.transformer.config.embed_dim
        self.head = ClassificationHead(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=head_dropout,
            num_classes=2,
        )

    def _masked_mean_pool(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Average valid temporal embeddings across non-masked frames."""
        if padding_mask is None:
            return features.mean(dim=1)
        valid_mask = (~padding_mask).unsqueeze(-1).to(features.dtype)
        summed = (features * valid_mask).sum(dim=1)
        counts = valid_mask.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def forward(
        self,
        embeddings: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_frame_logits: bool = False,
        return_attention: bool = False,
    ) -> dict[str, Any]:
        """Run temporal Transformer encoding and classification.

        Returns a dict containing:
        - `logits`: video-level logits `(B, 2)`
        - `frame_logits`: optional per-frame logits `(B, T, 2)`
        - `attention_maps`: optional list of attention tensors from each layer
        """
        if return_attention:
            contextual, attn_maps = self.transformer(
                embeddings,
                padding_mask=padding_mask,
                return_attention=True,
            )
        else:
            contextual = self.transformer(
                embeddings,
                padding_mask=padding_mask,
                return_attention=False,
            )
            attn_maps = None

        pooled = self._masked_mean_pool(contextual, padding_mask=padding_mask)
        video_logits = self.head(pooled)

        output: dict[str, Any] = {"logits": video_logits}
        if return_frame_logits:
            output["frame_logits"] = self.head(contextual)
        if return_attention:
            output["attention_maps"] = attn_maps
        return output


def aggregate_video_probabilities(
    frame_probs: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
    strategy: str = "mean",
) -> PredictionResult:
    """Aggregate per-frame Softmax probabilities `(T, 2)` into a video prediction.

    Args:
        frame_probs: Tensor of shape `(T, 2)` with `[P(REAL), P(DEEPFAKE)]` per frame.
        padding_mask: Optional boolean tensor `(T,)` where `True` marks missing-face frames.
        strategy: `"mean"` (default, reduces false positives) or `"max"` (takes peak
                  deepfake probability across valid frames).
    """
    if strategy not in SUPPORTED_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation strategy '{strategy}'. "
            f"Choose one of: {', '.join(SUPPORTED_AGGREGATIONS)}."
        )

    if frame_probs.ndim != 2 or frame_probs.size(1) != 2:
        raise ValueError(
            f"Expected frame_probs of shape (T, 2), got {tuple(frame_probs.shape)}."
        )

    if padding_mask is not None:
        if padding_mask.shape != (frame_probs.size(0),):
            raise ValueError("padding_mask shape must match frame_probs length (T,).")
        valid_probs = frame_probs[~padding_mask]
    else:
        valid_probs = frame_probs

    valid_count = int(valid_probs.size(0))
    if valid_count == 0:
        raise ValueError("Cannot aggregate video probabilities when zero valid frames exist.")

    if strategy == "mean":
        agg = valid_probs.mean(dim=0)
        real_prob = float(agg[CLASS_REAL].item())
        fake_prob = float(agg[CLASS_DEEPFAKE].item())
        # Normalize minor floating-point drift
        total = real_prob + fake_prob
        if total > 0.0:
            real_prob /= total
            fake_prob /= total
    else:  # strategy == "max"
        fake_prob = float(valid_probs[:, CLASS_DEEPFAKE].max().item())
        fake_prob = max(0.0, min(1.0, fake_prob))
        real_prob = 1.0 - fake_prob

    if fake_prob >= real_prob:
        label = CLASS_NAMES[CLASS_DEEPFAKE]
        confidence = fake_prob
    else:
        label = CLASS_NAMES[CLASS_REAL]
        confidence = real_prob

    return PredictionResult(
        prediction=label,
        real_probability=real_prob,
        deepfake_probability=fake_prob,
        confidence=confidence,
        aggregation=strategy,
        valid_frames=valid_count,
    )


def compare_aggregation_strategies(
    frame_probs: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
) -> dict[str, PredictionResult]:
    """Compare mean vs. max probability aggregation on the same frame predictions."""
    return {
        "mean": aggregate_video_probabilities(frame_probs, padding_mask, strategy="mean"),
        "max": aggregate_video_probabilities(frame_probs, padding_mask, strategy="max"),
    }
