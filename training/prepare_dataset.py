"""DFD Dataset Preparation Pipeline (Stage 6).

Performs:
1. Video discovery across REAL and DEEPFAKE directories.
2. Strict video-level stratified splitting (train / val / test) so NO frames or
   clips from the same source video can ever leak across splits.
3. Optional OpenCV frame extraction, face-specific YOLOv8 detection & cropping,
   and 512-d CNN feature extraction cached to `.pt` files for fast training.

Usage:
    # Step A: Build strict video-level split manifest only
    python -m training.prepare_dataset --dataset-root data/DFD --split-only

    # Step B: Validate videos, detect faces, and cache 512-d sequences
    python -m training.prepare_dataset --dataset-root data/DFD --num-frames 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classifier import CLASS_DEEPFAKE, CLASS_REAL  # noqa: E402
from src.video_processor import SUPPORTED_VIDEO_EXTENSIONS, extract_frames  # noqa: E402
from training.config import TrainingConfig  # noqa: E402


@dataclass(frozen=True)
class VideoRecord:
    """Single source video entry in the dataset manifest."""

    video_id: str
    path: str
    label: int  # 0 = REAL, 1 = DEEPFAKE
    class_name: str
    split: str  # "train", "val", or "test"
    feature_path: str | None = None
    frames_extracted: int = 0
    frames_with_face: int = 0


def _stable_video_id(video_path: Path, root: Path) -> str:
    rel = video_path.relative_to(root).as_posix()
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in video_path.stem)
    return f"{safe_stem[:48]}_{digest}"


def discover_videos(
    dataset_root: Path,
    real_subdir: str = "DFD_original sequences",
    fake_subdir: str = "DFD_manipulated_sequences",
) -> list[tuple[Path, int, str]]:
    """Discover supported video files under real and fake dataset folders."""
    real_dir = dataset_root / real_subdir
    fake_dir = dataset_root / fake_subdir

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"DFD dataset root not found at '{dataset_root}'. "
            "Download the Deep Fake Detection (DFD) dataset and place videos under "
            f"'{real_subdir}' (REAL) and '{fake_subdir}' (DEEPFAKE), or pass --real-dir/--fake-dir."
        )

    found: list[tuple[Path, int, str]] = []
    for folder, label, name in (
        (real_dir, CLASS_REAL, "REAL"),
        (fake_dir, CLASS_DEEPFAKE, "DEEPFAKE"),
    ):
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected class directory not found: '{folder}'.")
        for entry in sorted(folder.rglob("*")):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                found.append((entry, label, name))

    if not found:
        raise ValueError(
            f"No supported video files ({sorted(SUPPORTED_VIDEO_EXTENSIONS)}) found under '{dataset_root}'."
        )
    return found


def apply_class_caps(
    items: list[tuple[Path, int, str]],
    max_real: int | None = None,
    max_fake: int | None = None,
    seed: int = 42,
) -> list[tuple[Path, int, str]]:
    """Optionally cap REAL/DEEPFAKE video counts deterministically (e.g., balanced subset)."""
    if max_real is None and max_fake is None:
        return items

    rng = random.Random(seed)
    real_items = [x for x in items if x[1] == CLASS_REAL]
    fake_items = [x for x in items if x[1] == CLASS_DEEPFAKE]
    rng.shuffle(real_items)
    rng.shuffle(fake_items)

    if max_real is not None:
        if max_real <= 0:
            raise ValueError("max_real must be a positive integer.")
        real_items = real_items[:max_real]
    if max_fake is not None:
        if max_fake <= 0:
            raise ValueError("max_fake must be a positive integer.")
        fake_items = fake_items[:max_fake]

    return real_items + fake_items


def stratified_video_split(
    items: list[tuple[Path, int, str]],
    dataset_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[VideoRecord]:
    """Perform strict video-level stratified splitting with zero cross-split leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}.")

    by_class: dict[int, list[tuple[Path, int, str]]] = {}
    for entry in items:
        by_class.setdefault(entry[1], []).append(entry)

    rng = random.Random(seed)
    records: list[VideoRecord] = []

    for label, group in sorted(by_class.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        # Ensure every class with >=3 items contributes to all splits when possible
        if n >= 3:
            n_val = max(1, n_val)
            n_train = min(max(1, n_train), n - n_val - 1)
        elif n == 2:
            n_train, n_val = 1, 1

        for idx, (path, lbl, cls_name) in enumerate(shuffled):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
            records.append(
                VideoRecord(
                    video_id=_stable_video_id(path, dataset_root),
                    path=str(path.resolve()),
                    label=lbl,
                    class_name=cls_name,
                    split=split,
                )
            )

    return records


def summarize_manifest(records: list[VideoRecord]) -> dict[str, Any]:
    """Compute per-split real/fake video counts and verify zero ID overlap."""
    splits: dict[str, dict[str, int]] = {
        "train": {"REAL": 0, "DEEPFAKE": 0, "total": 0},
        "val": {"REAL": 0, "DEEPFAKE": 0, "total": 0},
        "test": {"REAL": 0, "DEEPFAKE": 0, "total": 0},
    }
    ids_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for rec in records:
        splits[rec.split][rec.class_name] += 1
        splits[rec.split]["total"] += 1
        ids_by_split[rec.split].add(rec.video_id)

    overlap = (
        (ids_by_split["train"] & ids_by_split["val"])
        | (ids_by_split["train"] & ids_by_split["test"])
        | (ids_by_split["val"] & ids_by_split["test"])
    )
    if overlap:
        raise RuntimeError(f"Data leakage detected! Overlapping video IDs: {overlap}")

    return {"total_videos": len(records), "splits": splits, "overlap_count": 0}


def save_manifest(records: list[VideoRecord], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summarize_manifest(records),
        "records": [asdict(r) for r in records],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def extract_and_cache_features(
    records: list[VideoRecord],
    config: TrainingConfig,
    resume: bool = True,
) -> list[VideoRecord]:
    """Extract frames, detect faces, and cache `(T, 512)` sequence tensors per video.

    When `resume=True`, videos whose cached `.pt` file already exists are reused
    immediately without re-decoding the video (so interrupted Colab runs keep progress).
    """
    from src.face_detector import YOLOv8FaceDetector
    from src.feature_extractor import (
        FaceFeatureExtractor,
        FeatureExtractorConfig,
        load_features,
        save_features,
    )

    detector = YOLOv8FaceDetector(
        model_path=config.yolo_face_model_path,
        confidence_threshold=config.face_confidence,
        crop_size=config.face_crop_size,
        device=config.device,
    )
    detector.load()

    fe_cfg = FeatureExtractorConfig(
        backbone=config.feature_backbone,
        embedding_dim=config.embedding_dim,
        input_size=config.face_crop_size,
        pretrained=config.pretrained_backbone,
    )
    extractor = FaceFeatureExtractor(config=fe_cfg, device=config.device)
    extractor.load()

    updated: list[VideoRecord] = []
    skipped = 0
    reused = 0

    for idx, rec in enumerate(records, start=1):
        out_file = config.features_dir / rec.split / f"{rec.video_id}.pt"

        # Fast resume: reuse already-cached .pt feature sequences
        if resume and out_file.is_file():
            try:
                cached = load_features(out_file)
                feats = cached["features"]
                mask = cached.get("padding_mask")
                frames_extracted = int(feats.shape[0])
                frames_with_face = (
                    int((~mask).sum().item()) if mask is not None else frames_extracted
                )
                updated.append(
                    VideoRecord(
                        video_id=rec.video_id,
                        path=rec.path,
                        label=rec.label,
                        class_name=rec.class_name,
                        split=rec.split,
                        feature_path=str(out_file.resolve()),
                        frames_extracted=frames_extracted,
                        frames_with_face=frames_with_face,
                    )
                )
                reused += 1
                continue
            except Exception:
                # Corrupt cache file; fall through and re-extract cleanly
                pass

        try:
            processed = extract_frames(
                rec.path,
                num_frames=config.num_frames,
                target_size=config.frame_size,
                normalize=True,
                to_rgb=True,
            )
            face_summary = detector.detect_frames(
                processed.frames_uint8,
                frame_indices=processed.frame_indices,
            )
            if face_summary.frames_with_face == 0:
                print(f"[{idx}/{len(records)}] SKIP (no faces): {rec.video_id}", flush=True)
                skipped += 1
                continue

            crops = [r.face_crop for r in face_summary.results]
            features, padding_mask = extractor.extract_sequence(
                crops, require_at_least_one_face=True
            )
            save_features(features, out_file, padding_mask=padding_mask)

            updated.append(
                VideoRecord(
                    video_id=rec.video_id,
                    path=rec.path,
                    label=rec.label,
                    class_name=rec.class_name,
                    split=rec.split,
                    feature_path=str(out_file.resolve()),
                    frames_extracted=processed.num_extracted_frames,
                    frames_with_face=face_summary.frames_with_face,
                )
            )
            if idx % 10 == 0 or idx == len(records):
                print(
                    f"[{idx}/{len(records)}] Cached {len(updated)} videos "
                    f"(reused={reused}, skipped={skipped})",
                    flush=True,
                )
            if idx % 25 == 0:
                save_manifest(updated, config.manifest_path)
        except Exception as exc:
            print(f"[{idx}/{len(records)}] ERROR ({rec.video_id}): {exc}", flush=True)
            skipped += 1

    print(
        f"Feature extraction complete: {len(updated)} cached "
        f"(reused={reused}, skipped={skipped}).",
        flush=True,
    )
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DFD dataset splits and feature cache.")
    cfg = TrainingConfig()
    parser.add_argument("--dataset-root", type=Path, default=cfg.dataset_root)
    parser.add_argument("--real-dir", type=str, default=cfg.real_subdir)
    parser.add_argument("--fake-dir", type=str, default=cfg.fake_subdir)
    parser.add_argument("--output-manifest", type=Path, default=cfg.manifest_path)
    parser.add_argument("--features-dir", type=Path, default=cfg.features_dir)
    parser.add_argument("--yolo-model", type=Path, default=cfg.yolo_face_model_path)
    parser.add_argument("--backbone", type=str, default=cfg.feature_backbone)
    parser.add_argument("--num-frames", type=int, default=cfg.num_frames)
    parser.add_argument("--seed", type=int, default=cfg.random_seed)
    parser.add_argument(
        "--max-real",
        type=int,
        default=None,
        help="Optional cap on REAL videos (e.g., 363 for balanced Option 2 subset).",
    )
    parser.add_argument(
        "--max-fake",
        type=int,
        default=None,
        help="Optional cap on DEEPFAKE videos (e.g., 363 or 726 for balanced Option 2 subset).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-extract all videos even if cached .pt feature files already exist.",
    )
    parser.add_argument(
        "--split-only",
        action="store_true",
        help="Only create the video-level train/val/test manifest without extracting features.",
    )
    args = parser.parse_args()

    cfg.dataset_root = args.dataset_root
    cfg.real_subdir = args.real_dir
    cfg.fake_subdir = args.fake_dir
    cfg.manifest_path = args.output_manifest
    cfg.features_dir = args.features_dir
    cfg.yolo_face_model_path = args.yolo_model
    cfg.feature_backbone = args.backbone
    cfg.num_frames = args.num_frames
    cfg.random_seed = args.seed
    cfg.validate()

    items = discover_videos(cfg.dataset_root, cfg.real_subdir, cfg.fake_subdir)
    items = apply_class_caps(
        items,
        max_real=args.max_real,
        max_fake=args.max_fake,
        seed=cfg.random_seed,
    )
    records = stratified_video_split(
        items,
        dataset_root=cfg.dataset_root,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.random_seed,
    )

    if not args.split_only:
        records = extract_and_cache_features(records, cfg, resume=not args.no_resume)

    saved = save_manifest(records, cfg.manifest_path)
    summary = summarize_manifest(records)
    print(f"Manifest saved to {saved}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
