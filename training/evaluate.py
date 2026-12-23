"""Evaluation script for the trained Deepfake Temporal Attention model (Stage 6).

Computes all metrics specified in Section 9:
- Accuracy
- Precision
- Recall
- F1-score (binary & macro)
- Confusion matrix
- ROC-AUC

Also compares video-level probability aggregation strategies (`mean` vs `max`)
as required by Section 8, and saves JSON results (plus optional PNG plots when
`matplotlib` is installed).

Usage:
    python -m training.evaluate --manifest data/processed/manifest.json --checkpoint models/deepfake_detector.pth --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.attention_transformer import TransformerConfig  # noqa: E402
from src.classifier import (  # noqa: E402
    DeepfakeTemporalClassifier,
    compare_aggregation_strategies,
)
from src.feature_extractor import resolve_device  # noqa: E402
from src.utils import load_checkpoint_bundle  # noqa: E402
from training.config import TrainingConfig  # noqa: E402
from training.train_detector import (  # noqa: E402
    FeatureSequenceDataset,
    collate_variable_sequences,
)


def compute_binary_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_scores: list[float],
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, Confusion Matrix, and ROC-AUC."""
    if not y_true or len(y_true) != len(y_pred) or len(y_true) != len(y_scores):
        raise ValueError("y_true, y_pred, and y_scores must be non-empty and equal length.")

    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)

    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # REAL-class F1 for macro average
    real_p = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    real_r = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    real_f1 = (2 * real_p * real_r / (real_p + real_r)) if (real_p + real_r) > 0 else 0.0
    macro_f1 = (f1 + real_f1) / 2.0

    # Use scikit-learn for ROC-AUC when available, otherwise exact Mann-Whitney U fallback
    roc_auc: float | None = None
    if len(set(y_true)) == 2:
        try:
            from sklearn.metrics import roc_auc_score

            roc_auc = float(roc_auc_score(y_true, y_scores))
        except ImportError:
            pos = [s for t, s in zip(y_true, y_scores) if t == 1]
            neg = [s for t, s in zip(y_true, y_scores) if t == 0]
            wins = 0.0
            for ps in pos:
                for ns in neg:
                    if ps > ns:
                        wins += 1.0
                    elif ps == ns:
                        wins += 0.5
            roc_auc = wins / (len(pos) * len(neg))

    return {
        "samples": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
    }


def _try_save_plots(
    eval_dir: Path,
    metrics: dict[str, Any],
    split: str,
) -> list[str]:
    """Generate confusion matrix plot if matplotlib is installed."""
    saved: list[str] = []
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return saved

    eval_dir.mkdir(parents=True, exist_ok=True)
    cm = metrics["mean_aggregation"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["REAL", "DEEPFAKE"])
    ax.set_yticks([0, 1], labels=["REAL", "DEEPFAKE"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix ({split} - Mean Aggregation)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    cm_path = eval_dir / f"confusion_matrix_{split}.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved.append(str(cm_path))
    return saved


def evaluate(
    manifest_path: Path,
    checkpoint_path: Path,
    split: str = "test",
    batch_size: int = 16,
    output_dir: Path = ROOT_DIR / "outputs" / "evaluation",
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate a trained checkpoint on `split` comparing mean vs. max aggregation."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: '{manifest_path}'.")
    bundle = load_checkpoint_bundle(checkpoint_path, map_location="cpu")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_records = [
        r for r in manifest.get("records", []) if r["split"] == split and r.get("feature_path")
    ]
    dataset = FeatureSequenceDataset(split_records)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_variable_sequences,
    )

    resolved_device = resolve_device(device)
    t_cfg = TransformerConfig(**bundle.get("transformer_config", {}))
    model = DeepfakeTemporalClassifier(
        transformer_config=t_cfg,
        hidden_dim=int(bundle.get("hidden_dim", 256)),
        head_dropout=float(bundle.get("head_dropout", 0.3)),
    ).to(resolved_device)
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()

    y_true: list[int] = []
    mean_preds: list[int] = []
    mean_scores: list[float] = []
    max_preds: list[int] = []
    max_scores: list[float] = []

    with torch.no_grad():
        for feats, mask, labels in loader:
            feats, mask = feats.to(resolved_device), mask.to(resolved_device)
            out = model(feats, padding_mask=mask, return_frame_logits=True)
            frame_logits = out["frame_logits"].cpu()
            mask_cpu = mask.cpu()

            for i in range(labels.size(0)):
                probs = torch.softmax(frame_logits[i], dim=-1)
                comp = compare_aggregation_strategies(probs, padding_mask=mask_cpu[i])
                y_true.append(int(labels[i].item()))
                mean_scores.append(comp["mean"].deepfake_probability)
                mean_preds.append(1 if comp["mean"].prediction == "DEEPFAKE" else 0)
                max_scores.append(comp["max"].deepfake_probability)
                max_preds.append(1 if comp["max"].prediction == "DEEPFAKE" else 0)

    report: dict[str, Any] = {
        "split": split,
        "checkpoint": str(checkpoint_path.name),
        "mean_aggregation": compute_binary_classification_metrics(
            y_true, mean_preds, mean_scores
        ),
        "max_aggregation": compute_binary_classification_metrics(
            y_true, max_preds, max_scores
        ),
    }
    report["plots"] = _try_save_plots(output_dir, report, split)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"metrics_{split}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation report saved to {report_path}")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    cfg = TrainingConfig()
    parser = argparse.ArgumentParser(description="Evaluate trained deepfake detector.")
    parser.add_argument("--manifest", type=Path, default=cfg.manifest_path)
    parser.add_argument("--checkpoint", type=Path, default=cfg.detector_checkpoint_path)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--output-dir", type=Path, default=cfg.eval_output_dir)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    evaluate(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        split=args.split,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
