"""Long-Distance Attention Transformer for temporal deepfake analysis (PyTorch).

Implements (Section 6):
- Sinusoidal Positional Encoding to preserve frame order.
- Multi-Head Self-Attention (`nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)`).
- Explicit scaled dot-product attention utility:
      Attention(Q, K, V) = Softmax((Q K^T) / sqrt(d_k)) V
- Configurable Transformer Encoder stack with Feed Forward Network, LayerNorm,
  residual connections, and Dropout.
- Safe handling of `padding_mask` (`True` = missing-face frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TransformerConfig:
    """Configuration for the Long-Distance Attention Transformer."""

    embed_dim: int = 512
    num_heads: int = 8
    num_layers: int = 2
    ffn_dim: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 256

    def __post_init__(self) -> None:
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be a positive integer.")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.num_layers <= 0:
            raise ValueError("num_layers must be a positive integer.")
        if self.ffn_dim <= 0:
            raise ValueError("ffn_dim must be a positive integer.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be a positive integer.")


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact scaled dot-product attention:

        Attention(Q, K, V) = Softmax((Q K^T) / sqrt(d_k)) V

    Args:
        query: Tensor of shape `(..., T_q, d_k)`
        key: Tensor of shape `(..., T_k, d_k)`
        value: Tensor of shape `(..., T_k, d_v)`
        mask: Optional boolean mask broadcastable to `(..., T_q, T_k)` where
              `True` masks out (ignores) that key position.

    Returns:
        (context, attention_weights)
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    # Guard against rows that are completely masked (avoid NaN propagation)
    weights = torch.nan_to_num(weights, nan=0.0)
    context = torch.matmul(weights, value)
    return context, weights


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding preserving temporal frame order."""

    def __init__(
        self,
        embed_dim: int = 512,
        max_seq_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_seq_len, embed_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        # Handle odd embed_dim safely if a caller ever overrides default 512
        if embed_dim % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.pe.size(1)}."
            )
        # Scale L2-normalized embeddings (std ~1/sqrt(D)) so face features are
        # not drowned out by sinusoidal positional encodings (std ~0.7).
        scaled_x = x * math.sqrt(x.size(-1))
        return self.dropout(scaled_x + self.pe[:, :seq_len, :])


class LongDistanceAttentionBlock(nn.Module):
    """Single Transformer Encoder layer with Multi-Head Self-Attention and FFN."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Pre-LayerNorm improves gradient stability on video sequences
        normed = self.norm1(x)
        attn_out, attn_weights = self.self_attn(
            query=normed,
            key=normed,
            value=normed,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        x = x + self.dropout1(attn_out)

        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_out)

        # Ensure fully masked rows don't propagate NaNs when every key is padded
        if key_padding_mask is not None:
            attn_weights = (
                torch.nan_to_num(attn_weights, nan=0.0)
                if attn_weights is not None
                else None
            )
            x = torch.nan_to_num(x, nan=0.0)

        return x, attn_weights


class LongDistanceAttentionTransformer(nn.Module):
    """Multi-layer Transformer Encoder analyzing cross-frame facial relationships."""

    def __init__(self, config: TransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or TransformerConfig()
        self.positional_encoding = PositionalEncoding(
            embed_dim=self.config.embed_dim,
            max_seq_len=self.config.max_seq_len,
            dropout=self.config.dropout,
        )
        self.layers = nn.ModuleList(
            [
                LongDistanceAttentionBlock(
                    embed_dim=self.config.embed_dim,
                    num_heads=self.config.num_heads,
                    ffn_dim=self.config.ffn_dim,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.config.embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode `(B, T, D)` ordered frame embeddings into contextualized `(B, T, D)` outputs.

        Args:
            x: Tensor of shape `(batch_size, seq_len, embed_dim)`.
            padding_mask: Optional bool tensor `(batch_size, seq_len)` where `True`
                          marks frames without a detected face.
            return_attention: When True, also returns a list of attention weight
                              matrices `(B, T, T)` from each Transformer layer.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input tensor (batch, seq_len, embed_dim), got shape {tuple(x.shape)}."
            )
        if x.size(-1) != self.config.embed_dim:
            raise ValueError(
                f"Expected embedding dim {self.config.embed_dim}, got {x.size(-1)}."
            )

        out = self.positional_encoding(x)
        attention_maps: list[torch.Tensor] = []

        for layer in self.layers:
            out, weights = layer(
                out,
                key_padding_mask=padding_mask,
                return_attention=return_attention,
            )
            if return_attention and weights is not None:
                attention_maps.append(weights)

        out = self.final_norm(out)

        if padding_mask is not None:
            valid_float = (~padding_mask).unsqueeze(-1).to(out.dtype)
            out = out * valid_float

        if return_attention:
            return out, attention_maps
        return out

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of Transformer hyperparameters."""
        return {
            "embed_dim": self.config.embed_dim,
            "num_heads": self.config.num_heads,
            "num_layers": self.config.num_layers,
            "ffn_dim": self.config.ffn_dim,
            "dropout": self.config.dropout,
            "max_seq_len": self.config.max_seq_len,
        }
