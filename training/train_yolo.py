"""Train / fine-tune a face-specific YOLOv8 detector checkpoint (Stage 6).

Why this script exists (Section 4):
- Generic COCO `yolov8n.pt` detects `person`, NOT `face`.
- Fine-tune YOLOv8 on an annotated face-detection dataset (e.g., WIDER FACE
  converted into YOLO format) with a `data.yaml` containing a `face` class.
- Copies the best trained weights to `models/yolov8_face.pt`.

Usage:
    python -m training.train_yolo --data data/widerface/data.yaml --epochs 50 --imgsz 640
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.face_detector import is_face_class_map  # noqa: E402


def _validate_face_data_yaml(yaml_path: Path) -> None:
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"Face dataset YAML not found: '{yaml_path}'. "
            "Prepare an annotated face dataset (such as WIDER FACE in YOLO format) first."
        )
    text = yaml_path.read_text(encoding="utf-8")
    if "face" not in text.lower():
        raise ValueError(
            f"Dataset config '{yaml_path}' does not appear to define a 'face' class. "
            "Ensure `names: {0: face}` is specified."
        )


def train_face_yolo(
    data_yaml: Path,
    base_weights: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str | None = None,
    project: Path = ROOT_DIR / "outputs" / "yolo_training",
    output_checkpoint: Path = ROOT_DIR / "models" / "yolov8_face.pt",
) -> Path:
    """Fine-tune YOLOv8 on a face dataset and export `models/yolov8_face.pt`."""
    _validate_face_data_yaml(data_yaml)

    from ultralytics import YOLO

    model = YOLO(base_weights)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": str(project),
        "name": "yolov8_face",
        "exist_ok": True,
    }
    if device:
        train_kwargs["device"] = device

    results = model.train(**train_kwargs)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Training finished but best checkpoint not found at '{best_pt}'.")

    # Verify the exported checkpoint really contains a face-specific class label
    trained_model = YOLO(str(best_pt))
    if not is_face_class_map(getattr(trained_model, "names", {})):
        raise RuntimeError(
            f"Exported checkpoint classes {trained_model.names} do not include a face label."
        )

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, output_checkpoint)
    print(f"Face-specific YOLOv8 checkpoint saved to: {output_checkpoint}")
    return output_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for face detection.")
    parser.add_argument("--data", type=Path, required=True, help="Path to face dataset data.yaml")
    parser.add_argument("--base-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "models" / "yolov8_face.pt")
    args = parser.parse_args()

    train_face_yolo(
        data_yaml=args.data,
        base_weights=args.base_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        output_checkpoint=args.output,
    )


if __name__ == "__main__":
    main()
