"""Unit tests for src/attention_transformer.py and src/classifier.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.attention_transformer import (  # noqa: E402
    LongDistanceAttentionTransformer,
    PositionalEncoding,
    TransformerConfig,
    scaled_dot_product_attention,
)
from src.classifier import (  # noqa: E402
    CLASS_DEEPFAKE,
    CLASS_NAMES,
    CLASS_REAL,
    ClassificationHead,
    DeepfakeTemporalClassifier,
    aggregate_video_probabilities,
    compare_aggregation_strategies,
)


def test_transformer_config_validation():
    cfg = TransformerConfig(embed_dim=512, num_heads=8, num_layers=2)
    assert cfg.embed_dim == 512
    assert cfg.num_heads == 8

    with pytest.raises(ValueError, match="divisible"):
        TransformerConfig(embed_dim=512, num_heads=6)
    with pytest.raises(ValueError):
        TransformerConfig(num_layers=0)
    with pytest.raises(ValueError):
        TransformerConfig(dropout=1.0)


def test_scaled_dot_product_attention_properties():
    q = torch.randn(2, 5, 64)
    k = torch.randn(2, 5, 64)
    v = torch.randn(2, 5, 64)
    ctx, weights = scaled_dot_product_attention(q, k, v)

    assert ctx.shape == (2, 5, 64)
    assert weights.shape == (2, 5, 5)
    # Each row of Softmax attention weights must sum to 1
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-5)

    # Masked position should receive zero weight
    mask = torch.tensor([False, False, False, False, True]).view(1, 1, 5)
    _, masked_weights = scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.allclose(masked_weights[:, :, 4], torch.zeros(2, 5), atol=1e-6)


def test_positional_encoding_preserves_shape_and_bounds():
    pe = PositionalEncoding(embed_dim=512, max_seq_len=64, dropout=0.0)
    zeros = torch.zeros(2, 16, 512)
    encoded = pe(zeros)
    assert encoded.shape == (2, 16, 512)
    # Distinct frame positions must produce distinct positional vectors
    assert not torch.allclose(encoded[0, 0], encoded[0, 1])

    with pytest.raises(ValueError, match="max_seq_len"):
        pe(torch.zeros(1, 65, 512))


def test_long_distance_attention_transformer_forward_and_mask():
    cfg = TransformerConfig(embed_dim=512, num_heads=8, num_layers=3, dropout=0.0)
    model = LongDistanceAttentionTransformer(cfg)
    model.eval()

    x = torch.randn(2, 10, 512)
    padding_mask = torch.zeros(2, 10, dtype=torch.bool)
    padding_mask[0, 8:] = True

    with torch.no_grad():
        out, attn_maps = model(x, padding_mask=padding_mask, return_attention=True)

    assert out.shape == (2, 10, 512)
    assert len(attn_maps) == 3
    assert attn_maps[0].shape == (2, 10, 10)
    assert torch.isfinite(out).all()
    # Masked timesteps must be zeroed out cleanly
    assert torch.allclose(out[0, 8:], torch.zeros(2, 512))


def test_classification_head_outputs_two_class_probabilities():
    assert CLASS_REAL == 0
    assert CLASS_DEEPFAKE == 1
    assert CLASS_NAMES == ("REAL", "DEEPFAKE")

    head = ClassificationHead(embed_dim=512, hidden_dim=128, dropout=0.0)
    head.eval()
    x = torch.randn(4, 512)

    with torch.no_grad():
        logits = head(x)
        probs = head.predict_proba(x)

    assert logits.shape == (4, 2)
    assert probs.shape == (4, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_end_to_end_temporal_classifier_backward_and_forward():
    model = DeepfakeTemporalClassifier(
        transformer_config=TransformerConfig(embed_dim=512, num_heads=8, num_layers=2),
        hidden_dim=256,
        head_dropout=0.2,
    )
    embeddings = torch.randn(3, 12, 512)
    mask = torch.zeros(3, 12, dtype=torch.bool)
    mask[1, 10:] = True
    labels = torch.tensor([0, 1, 0], dtype=torch.long)

    outputs = model(
        embeddings,
        padding_mask=mask,
        return_frame_logits=True,
        return_attention=True,
    )
    assert outputs["logits"].shape == (3, 2)
    assert outputs["frame_logits"].shape == (3, 12, 2)
    assert len(outputs["attention_maps"]) == 2

    # Ensure gradients flow cleanly through Transformer + Classification head
    loss = torch.nn.CrossEntropyLoss()(outputs["logits"], labels)
    loss.backward()
    assert torch.isfinite(loss)


def test_aggregation_mean_vs_max_false_positive_behavior():
    # Simulate 4 valid frames: 3 strongly REAL, 1 noisy spike slightly DEEPFAKE
    probs = torch.tensor(
        [
            [0.95, 0.05],
            [0.92, 0.08],
            [0.90, 0.10],
            [0.25, 0.75],
            [0.01, 0.99],  # Masked (no face) frame must be ignored!
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([False, False, False, False, True], dtype=torch.bool)

    comparison = compare_aggregation_strategies(probs, padding_mask=mask)
    mean_res = comparison["mean"]
    max_res = comparison["max"]

    # Mean rejects the single noisy frame and ignores the masked frame
    assert mean_res.prediction == "REAL"
    assert mean_res.valid_frames == 4
    assert mean_res.real_probability == pytest.approx(0.755, abs=1e-4)
    assert mean_res.deepfake_probability == pytest.approx(0.245, abs=1e-4)

    # Max picks 0.75 (not 0.99 from the masked frame!)
    assert max_res.prediction == "DEEPFAKE"
    assert max_res.deepfake_probability == pytest.approx(0.75, abs=1e-4)
    assert max_res.real_probability == pytest.approx(0.25, abs=1e-4)
    assert "REAL:" in mean_res.format_probabilities()
    assert "DEEPFAKE:" in mean_res.format_probabilities()


def test_aggregation_rejects_all_masked_or_invalid_strategy():
    probs = torch.tensor([[0.5, 0.5]])
    with pytest.raises(ValueError, match="Unsupported aggregation"):
        aggregate_video_probabilities(probs, strategy="median")
    with pytest.raises(ValueError, match="zero valid frames"):
        aggregate_video_probabilities(probs, padding_mask=torch.tensor([True]))
