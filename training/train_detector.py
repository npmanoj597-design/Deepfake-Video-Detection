"""Train the Long-Distance Attention Transformer deepfake classifier (Stage 6).

Handles DFD class imbalance (363 REAL vs 3,068 DEEPFAKE) via either:
- Inverse-frequency class weights in CrossEntropyLoss (default)
- WeightedRandomSampler balanced mini-batch sampling

Usage:
    python -m training.train_detector --manifest data/processed/manifest.json --epochs 30
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.attention_transformer import TransformerConfig  # noqa: E402
from src.classifier import DeepfakeTemporalClassifier  # noqa: E402
from src.feature_extractor import load_features, resolve_device  # noqa: E402
from src.utils import save_checkpoint_bundle  # noqa: E402
from training.config import TrainingConfig  # noqa: E402


class FeatureSequenceDataset(Dataset):
    """Loads cached `(T, embed_dim)` sequence tensors and padding masks per video."""

    def __init__(self, records: list[dict[str, Any]], max_seq_len: int | None = None) -> None:
        self.records = [r for r in records if r.get("feature_path")]
        if not self.records:
            raise ValueError(
                "No cached feature records found for this split. "
                "Run `python -m training.prepare_dataset` first."
            )
        self.max_seq_len = max_seq_len
        self.labels = [int(r["label"]) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        payload = load_features(rec["feature_path"])
        features: torch.Tensor = payload["features"].float()
        padding_mask: torch.Tensor = payload.get(
            "padding_mask",
            torch.zeros(features.size(0), dtype=torch.bool),
        ).bool()

        if self.max_seq_len is not None and features.size(0) > self.max_seq_len:
            features = features[: self.max_seq_len]
            padding_mask = padding_mask[: self.max_seq_len]

        label = torch.tensor(int(rec["label"]), dtype=torch.long)
        return features, padding_mask, label


def collate_variable_sequences(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length video feature sequences cleanly inside a batch."""
    max_len = max(item[0].size(0) for item in batch)
    embed_dim = batch[0][0].size(1)

    feats_out = torch.zeros((len(batch), max_len, embed_dim), dtype=torch.float32)
    mask_out = torch.ones((len(batch), max_len), dtype=torch.bool)
    labels_out = torch.zeros((len(batch),), dtype=torch.long)

    for i, (feats, mask, label) in enumerate(batch):
        length = feats.size(0)
        feats_out[i, :length] = feats
        mask_out[i, :length] = mask
        labels_out[i] = label

    return feats_out, mask_out, labels_out


def compute_class_weights(labels: list[int], num_classes: int = 2) -> torch.Tensor:
    """Compute balanced inverse-frequency weights: N / (C * count_c)."""
    counts = Counter(labels)
    total = len(labels)
    if total == 0:
        raise ValueError("Cannot compute class weights from an empty label list.")
    weights = []
    for cls_idx in range(num_classes):
        cls_count = counts.get(cls_idx, 0)
        if cls_count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (num_classes * cls_count))
    return torch.tensor(weights, dtype=torch.float32)


def _compute_epoch_metrics(
    loss_sum: float,
    num_samples: int,
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, float]:
    avg_loss = loss_sum / max(1, num_samples)
    correct = sum(int(t == p) for t, p in zip(y_true, y_pred))
    acc = correct / max(1, len(y_true))

    # Macro F1 computed without requiring external libs during training
    f1s: list[float] = []
    for cls_idx in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls_idx and p == cls_idx)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls_idx and p == cls_idx)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls_idx and p != cls_idx)
        denom = (2 * tp) + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = sum(f1s) / len(f1s)

    return {"loss": round(avg_loss, 5), "accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}


def train(config: TrainingConfig) -> dict[str, Any]:
    """Run training, validate each epoch, and save the best checkpoint bundle."""
    config.validate()
    if not config.manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found at '{config.manifest_path}'. "
            "Run `python -m training.prepare_dataset` with the DFD dataset first."
        )

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records", [])
    train_records = [r for r in records if r["split"] == "train" and r.get("feature_path")]
    val_records = [r for r in records if r["split"] == "val" and r.get("feature_path")]

    train_ds = FeatureSequenceDataset(train_records, max_seq_len=config.max_seq_len)
    val_ds = FeatureSequenceDataset(val_records, max_seq_len=config.max_seq_len)

    class_weights = compute_class_weights(train_ds.labels)
    device = resolve_device(config.device)

    if config.imbalance_strategy == "weighted_sampler":
        sample_weights = [class_weights[lbl].item() for lbl in train_ds.labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            sampler=sampler,
            collate_fn=collate_variable_sequences,
        )
        criterion = nn.CrossEntropyLoss()
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_variable_sequences,
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_variable_sequences,
    )

    t_cfg = TransformerConfig(
        embed_dim=config.embedding_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        ffn_dim=config.ffn_dim,
        dropout=config.transformer_dropout,
        max_seq_len=config.max_seq_len,
    )
    model = DeepfakeTemporalClassifier(
        transformer_config=t_cfg,
        hidden_dim=config.hidden_dim,
        head_dropout=config.head_dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    epochs_without_improve = 0

    print(
        f"Training on device={device} | train={len(train_ds)} | val={len(val_ds)} "
        f"| imbalance={config.imbalance_strategy} | class_weights={class_weights.tolist()}"
    )

    for epoch in range(1, config.epochs + 1):
        # Train epoch
        model.train()
        tr_loss_sum = 0.0
        tr_true: list[int] = []
        tr_pred: list[int] = []

        for feats, mask, labels in train_loader:
            feats, mask, labels = feats.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(feats, padding_mask=mask)
            loss = criterion(out["logits"], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * labels.size(0)
            tr_true.extend(labels.cpu().tolist())
            tr_pred.extend(out["logits"].argmax(dim=-1).cpu().tolist())

        scheduler.step()
        train_metrics = _compute_epoch_metrics(tr_loss_sum, len(train_ds), tr_true, tr_pred)

        # Validation epoch
        model.eval()
        val_loss_sum = 0.0
        val_true: list[int] = []
        val_pred: list[int] = []

        with torch.no_grad():
            for feats, mask, labels in val_loader:
                feats, mask, labels = feats.to(device), mask.to(device), labels.to(device)
                out = model(feats, padding_mask=mask)
                loss = criterion(out["logits"], labels)
                val_loss_sum += float(loss.item()) * labels.size(0)
                val_true.extend(labels.cpu().tolist())
                val_pred.extend(out["logits"].argmax(dim=-1).cpu().tolist())

        val_metrics = _compute_epoch_metrics(val_loss_sum, len(val_ds), val_true, val_pred)
        epoch_entry = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(epoch_entry)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} train_f1={train_metrics['macro_f1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improve = 0
            save_checkpoint_bundle(
                output_path=config.detector_checkpoint_path,
                model_state_dict=model.state_dict(),
                transformer_config=t_cfg.__dict__,
                feature_backbone=config.feature_backbone,
                hidden_dim=config.hidden_dim,
                head_dropout=config.head_dropout,
                metrics=val_metrics,
                epoch=epoch,
            )
            print(f"  -> Saved new best checkpoint to {config.detector_checkpoint_path}")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= config.early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    config.training_output_dir.mkdir(parents=True, exist_ok=True)
    history_path = config.training_output_dir / "history.json"
    summary = {
        "best_val_macro_f1": best_val_f1,
        "epochs_completed": len(history),
        "imbalance_strategy": config.imbalance_strategy,
        "class_weights": [round(w, 4) for w in class_weights.tolist()],
        "history": history,
    }
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training history saved to {history_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Deepfake Temporal Attention Classifier.")
    cfg = TrainingConfig()
    parser.add_argument("--manifest", type=Path, default=cfg.manifest_path)
    parser.add_argument("--checkpoint-out", type=Path, default=cfg.detector_checkpoint_path)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.learning_rate)
    parser.add_argument(
        "--imbalance-strategy",
        type=str,
        default=cfg.imbalance_strategy,
        choices=["class_weights", "weighted_sampler"],
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg.manifest_path = args.manifest
    cfg.detector_checkpoint_path = args.checkpoint_out
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.learning_rate = args.lr
    cfg.imbalance_strategy = args.imbalance_strategy
    cfg.device = args.device
    train(cfg)


if __name__ == "__main__":
    main()
