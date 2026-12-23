"""Unit tests for Stage 6 DFD dataset prep, training, and evaluation modules."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classifier import CLASS_DEEPFAKE, CLASS_REAL  # noqa: E402
from src.feature_extractor import save_features  # noqa: E402
from training.config import TrainingConfig  # noqa: E402
from training.evaluate import compute_binary_classification_metrics  # noqa: E402
from training.prepare_dataset import (  # noqa: E402
    apply_class_caps,
    save_manifest,
    stratified_video_split,
    summarize_manifest,
)
from training.train_detector import (  # noqa: E402
    FeatureSequenceDataset,
    collate_variable_sequences,
    compute_class_weights,
)


def test_training_config_defaults_and_validation():
    cfg = TrainingConfig()
    cfg.validate()
    assert cfg.embedding_dim == 512
    assert cfg.num_heads == 8

    bad = TrainingConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.2)
    with pytest.raises(ValueError, match="sum to 1.0"):
        bad.validate()


def test_stratified_video_split_has_zero_leakage(tmp_path: Path):
    items = []
    # Simulate imbalanced dataset (10 real, 50 fake)
    for i in range(10):
        items.append((tmp_path / "real" / f"r_{i}.mp4", CLASS_REAL, "REAL"))
    for i in range(50):
        items.append((tmp_path / "fake" / f"f_{i}.mp4", CLASS_DEEPFAKE, "DEEPFAKE"))

    records = stratified_video_split(
        items, dataset_root=tmp_path, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    summary = summarize_manifest(records)
    assert summary["total_videos"] == 60
    assert summary["overlap_count"] == 0
    # Every split must contain both REAL and DEEPFAKE videos
    for split_name in ("train", "val", "test"):
        assert summary["splits"][split_name]["REAL"] >= 1
        assert summary["splits"][split_name]["DEEPFAKE"] >= 1

    manifest_file = save_manifest(records, tmp_path / "manifest.json")
    assert manifest_file.is_file()


def test_compute_class_weights_balances_imbalanced_dfd_ratio():
    labels = [0] * 363 + [1] * 3068  # Exact DFD ratio
    weights = compute_class_weights(labels)
    # REAL weight must be ~8.45x higher than DEEPFAKE weight
    assert weights[0] > weights[1]
    expected_ratio = 3068 / 363
    assert (weights[0] / weights[1]).item() == pytest.approx(expected_ratio, rel=1e-3)


def test_feature_sequence_dataset_and_collate(tmp_path: Path):
    f1 = save_features(torch.randn(5, 512), tmp_path / "v1.pt", padding_mask=torch.zeros(5, dtype=torch.bool))
    f2 = save_features(torch.randn(8, 512), tmp_path / "v2.pt", padding_mask=torch.zeros(8, dtype=torch.bool))

    records = [
        {"video_id": "v1", "label": 0, "feature_path": str(f1)},
        {"video_id": "v2", "label": 1, "feature_path": str(f2)},
    ]
    ds = FeatureSequenceDataset(records)
    feats, mask, labels = collate_variable_sequences([ds[0], ds[1]])
    assert feats.shape == (2, 8, 512)
    assert mask.shape == (2, 8)
    # Shorter sequence v1 must have positions 5..7 masked out
    assert mask[0, 5:].all()
    assert not mask[0, :5].any()
    assert labels.tolist() == [0, 1]


def test_compute_binary_classification_metrics_exact_values():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    y_scores = [0.1, 0.6, 0.8, 0.9]

    metrics = compute_binary_classification_metrics(y_true, y_pred, y_scores)
    assert metrics["accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["recall"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["roc_auc"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["false_positive_rate"] == pytest.approx(0.5, abs=1e-4)


def test_apply_class_caps_creates_balanced_subset_deterministically(tmp_path: Path):
    items = [
        (tmp_path / "real" / f"r_{i}.mp4", CLASS_REAL, "REAL") for i in range(20)
    ] + [
        (tmp_path / "fake" / f"f_{i}.mp4", CLASS_DEEPFAKE, "DEEPFAKE") for i in range(100)
    ]
    sub1 = apply_class_caps(items, max_real=15, max_fake=15, seed=42)
    sub2 = apply_class_caps(items, max_real=15, max_fake=15, seed=42)
    assert len(sub1) == 30
    assert sub1 == sub2
    assert sum(1 for _, lbl, _ in sub1 if lbl == CLASS_REAL) == 15
    assert sum(1 for _, lbl, _ in sub1 if lbl == CLASS_DEEPFAKE) == 15
    with pytest.raises(ValueError):
        apply_class_caps(items, max_fake=0)
