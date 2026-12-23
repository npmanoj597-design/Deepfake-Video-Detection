"""Modular face-specific YOLOv8 detection and face-cropping module.

Design principles (Section 4):
- Uses Ultralytics YOLOv8 with a **face-specific** checkpoint (e.g., yolov8_face.pt).
- Explicitly rejects standard COCO checkpoints (such as generic `yolov8n.pt`)
  so person/object boxes are never mistaken for face detections.
- Handles frames where no face is detected without crashing.
- Supports optional bounding-box visualization saving.
- Uses an abstract `BaseFaceDetector` interface so the detector checkpoint or
  implementation can be swapped easily (and cleanly unit-tested).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CROP_SIZE = (224, 224)
DEFAULT_CONFIDENCE_THRESHOLD = 0.35
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_FACE_MARGIN = 0.15

# Known class label tokens that indicate a face-specific YOLO checkpoint
_FACE_LABEL_KEYWORDS = ("face", "human_face", "faces", "head_face")


class FaceDetectorError(Exception):
    """Base exception for face detection errors."""


class FaceDetectorModelError(FaceDetectorError):
    """Raised when the YOLOv8 face checkpoint is missing, invalid, or non-face."""


def _import_cv2_and_numpy() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise FaceDetectorError(
            "OpenCV and NumPy are required for face cropping and visualization. "
            "Install them with: pip install opencv-python-headless numpy"
        ) from exc
    return cv2, np


def _to_uint8_rgb(frame: Any) -> Any:
    """Convert an RGB image in either uint8 [0, 255] or float [0, 1] to uint8."""
    _, np = _import_cv2_and_numpy()
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise FaceDetectorError("Expected an HxWx3 RGB frame array.")
    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr.astype(np.uint8, copy=False)


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned face bounding box in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int = 0
    class_name: str = "face"

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def clamp(self, image_width: int, image_height: int) -> "BoundingBox":
        """Clamp box coordinates safely inside image boundaries."""
        return BoundingBox(
            x1=max(0, min(self.x1, image_width)),
            y1=max(0, min(self.y1, image_height)),
            x2=max(0, min(self.x2, image_width)),
            y2=max(0, min(self.y2, image_height)),
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


@dataclass
class FaceDetectionResult:
    """Face detection output for a single frame."""

    frame_index: int
    boxes: list[BoundingBox] = field(default_factory=list)
    primary_box: BoundingBox | None = None
    face_crop: Any | None = None  # np.ndarray RGB uint8 of shape (crop_h, crop_w, 3)

    @property
    def face_detected(self) -> bool:
        return self.primary_box is not None and self.face_crop is not None


@dataclass
class BatchFaceDetectionSummary:
    """Aggregated detection results across an ordered sequence of frames."""

    results: list[FaceDetectionResult]
    frames_processed: int
    frames_with_face: int
    total_faces_detected: int
    frames_without_face: int
    visualized_paths: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_processed": self.frames_processed,
            "frames_with_face": self.frames_with_face,
            "total_faces_detected": self.total_faces_detected,
            "frames_without_face": self.frames_without_face,
            "face_detection_rate": (
                round(self.frames_with_face / self.frames_processed, 4)
                if self.frames_processed > 0
                else 0.0
            ),
        }


def is_face_class_map(class_names: dict[int, str] | list[str]) -> bool:
    """Return True if a YOLO model's class map contains a face-specific label.

    Standard COCO checkpoints (80 classes such as 'person', 'car', 'dog') return
    False so they are never misused as face detectors.
    """
    if isinstance(class_names, dict):
        labels = [str(v).strip().lower() for v in class_names.values()]
    else:
        labels = [str(v).strip().lower() for v in class_names]

    if not labels:
        return False

    return any(
        any(keyword in label for keyword in _FACE_LABEL_KEYWORDS)
        for label in labels
    )


def select_primary_face(
    boxes: list[BoundingBox],
    strategy: str = "largest",
) -> BoundingBox | None:
    """Select the primary face box when zero, one, or multiple faces are found."""
    if not boxes:
        return None
    if strategy == "confidence":
        return max(boxes, key=lambda b: (b.confidence, b.area))
    if strategy == "largest":
        return max(boxes, key=lambda b: (b.area, b.confidence))
    raise ValueError(f"Unsupported primary face strategy: '{strategy}'. Use 'largest' or 'confidence'.")


def crop_face(
    frame_rgb: Any,
    box: BoundingBox,
    crop_size: tuple[int, int] = DEFAULT_CROP_SIZE,
    margin: float = DEFAULT_FACE_MARGIN,
) -> Any | None:
    """Crop the facial region with optional context margin and resize to `crop_size`."""
    cv2, _ = _import_cv2_and_numpy()

    img = _to_uint8_rgb(frame_rgb)
    img_h, img_w = img.shape[:2]

    clamped = box.clamp(img_w, img_h)
    if clamped.width < 2 or clamped.height < 2:
        return None

    pad_x = int(round(clamped.width * max(0.0, margin)))
    pad_y = int(round(clamped.height * max(0.0, margin)))

    x1 = max(0, clamped.x1 - pad_x)
    y1 = max(0, clamped.y1 - pad_y)
    x2 = min(img_w, clamped.x2 + pad_x)
    y2 = min(img_h, clamped.y2 + pad_y)

    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    crop = img[y1:y2, x1:x2]
    dst_w, dst_h = crop_size
    if dst_w <= 0 or dst_h <= 0:
        raise ValueError("crop_size dimensions must be positive integers.")

    interpolation = (
        cv2.INTER_AREA
        if (dst_w < crop.shape[1] or dst_h < crop.shape[0])
        else cv2.INTER_LINEAR
    )
    return cv2.resize(crop, (dst_w, dst_h), interpolation=interpolation)


def draw_face_boxes(
    frame_rgb: Any,
    boxes: list[BoundingBox],
    primary_box: BoundingBox | None = None,
) -> Any:
    """Return a copy of `frame_rgb` annotated with detected face bounding boxes."""
    cv2, _ = _import_cv2_and_numpy()

    canvas = _to_uint8_rgb(frame_rgb).copy()
    for box in boxes:
        is_primary = primary_box is not None and box == primary_box
        # Cyan/green highlight for primary face, blue for secondary faces (RGB colors)
        color = (16, 185, 129) if is_primary else (56, 189, 248)
        thickness = 2 if is_primary else 1
        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, thickness)

        label = f"{box.class_name} {box.confidence:.2f}"
        label_y = max(18, box.y1 - 6)
        cv2.putText(
            canvas,
            label,
            (box.x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def save_visualized_frame(frame_rgb: Any, output_path: str | Path) -> Path:
    """Save an annotated RGB image as JPEG/PNG to `output_path`."""
    cv2, _ = _import_cv2_and_numpy()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(_to_uint8_rgb(frame_rgb), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(target), bgr):
        raise FaceDetectorError(f"Failed to save visualized frame to {target.name}")
    return target


class BaseFaceDetector(ABC):
    """Abstract interface for modular face detectors."""

    @abstractmethod
    def detect_frame(
        self,
        frame_rgb: Any,
        frame_index: int = 0,
        save_vis_path: str | Path | None = None,
    ) -> FaceDetectionResult:
        """Detect faces in a single frame and optionally save visualization."""

    def detect_frames(
        self,
        frames: Any,
        visualize_dir: str | Path | None = None,
        frame_indices: list[int] | None = None,
    ) -> BatchFaceDetectionSummary:
        """Run face detection across an ordered sequence of frames."""
        results: list[FaceDetectionResult] = []
        vis_paths: list[Path] = []
        vis_dir_path = Path(visualize_dir) if visualize_dir is not None else None

        frames_with_face = 0
        total_faces = 0

        for pos, frame in enumerate(frames):
            f_idx = frame_indices[pos] if frame_indices is not None else pos
            save_path = (
                vis_dir_path / f"vis_frame_{f_idx:04d}.jpg"
                if vis_dir_path is not None
                else None
            )
            res = self.detect_frame(frame, frame_index=f_idx, save_vis_path=save_path)
            results.append(res)
            total_faces += len(res.boxes)
            if res.face_detected:
                frames_with_face += 1
            if save_path is not None and save_path.is_file():
                vis_paths.append(save_path)

        processed = len(results)
        return BatchFaceDetectionSummary(
            results=results,
            frames_processed=processed,
            frames_with_face=frames_with_face,
            total_faces_detected=total_faces,
            frames_without_face=processed - frames_with_face,
            visualized_paths=vis_paths,
        )


class YOLOv8FaceDetector(BaseFaceDetector):
    """Ultralytics YOLOv8 face-specific detector with strict checkpoint verification."""

    def __init__(
        self,
        model_path: str | Path = "models/yolov8_face.pt",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        crop_size: tuple[int, int] = DEFAULT_CROP_SIZE,
        margin: float = DEFAULT_FACE_MARGIN,
        primary_strategy: str = "largest",
        device: str | None = None,
        verify_face_classes: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.crop_size = crop_size
        self.margin = margin
        self.primary_strategy = primary_strategy
        self.device = device
        self.verify_face_classes = verify_face_classes
        self._model: Any | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the YOLOv8 face-specific checkpoint and validate its class labels."""
        if self._model is not None:
            return

        if not self.model_path.is_file():
            raise FaceDetectorModelError(
                f"Face-specific YOLOv8 checkpoint not found at '{self.model_path}'. "
                "Provide a trained face-detection checkpoint (do NOT substitute generic "
                "COCO yolov8n.pt). See models/README.md and training/train_yolo.py."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise FaceDetectorError(
                "Ultralytics is required for YOLOv8 face detection. "
                "Install it with: pip install ultralytics"
            ) from exc

        model = YOLO(str(self.model_path))
        model_names = getattr(model, "names", {})

        if self.verify_face_classes and not is_face_class_map(model_names):
            raise FaceDetectorModelError(
                f"Checkpoint '{self.model_path.name}' does not appear to be a "
                f"face-specific detector (detected classes: {model_names}). "
                "Generic COCO models like yolov8n.pt detect 'person' instead of faces. "
                "Please supply or train a face-specific YOLOv8 checkpoint."
            )

        self._model = model

    def _run_raw_inference(self, frame_bgr: Any) -> list[BoundingBox]:
        """Run YOLO prediction on a BGR uint8 frame and parse bounding boxes."""
        self.load()
        kwargs: dict[str, Any] = {
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        predictions = self._model.predict(source=frame_bgr, **kwargs)
        if not predictions:
            return []

        result = predictions[0]
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return []

        names = getattr(self._model, "names", {})
        img_h, img_w = frame_bgr.shape[:2]
        parsed: list[BoundingBox] = []

        xyxy_list = boxes_obj.xyxy.tolist()
        conf_list = boxes_obj.conf.tolist()
        cls_list = boxes_obj.cls.tolist()

        for coords, conf, cls_id_raw in zip(xyxy_list, conf_list, cls_list):
            cls_id = int(cls_id_raw)
            label = str(names.get(cls_id, "face"))
            box = BoundingBox(
                x1=int(round(coords[0])),
                y1=int(round(coords[1])),
                x2=int(round(coords[2])),
                y2=int(round(coords[3])),
                confidence=float(conf),
                class_id=cls_id,
                class_name=label,
            ).clamp(img_w, img_h)
            if box.width >= 2 and box.height >= 2:
                parsed.append(box)

        return parsed

    def _parse_prediction_boxes(
        self,
        result: Any,
        img_w: int,
        img_h: int,
    ) -> list[BoundingBox]:
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return []

        names = getattr(self._model, "names", {})
        parsed: list[BoundingBox] = []

        xyxy_list = boxes_obj.xyxy.tolist()
        conf_list = boxes_obj.conf.tolist()
        cls_list = boxes_obj.cls.tolist()

        for coords, conf, cls_id_raw in zip(xyxy_list, conf_list, cls_list):
            cls_id = int(cls_id_raw)
            label = str(names.get(cls_id, "face"))
            box = BoundingBox(
                x1=int(round(coords[0])),
                y1=int(round(coords[1])),
                x2=int(round(coords[2])),
                y2=int(round(coords[3])),
                confidence=float(conf),
                class_id=cls_id,
                class_name=label,
            ).clamp(img_w, img_h)
            if box.width >= 2 and box.height >= 2:
                parsed.append(box)
        return parsed

    def detect_frames(
        self,
        frames: Any,
        visualize_dir: str | Path | None = None,
        frame_indices: list[int] | None = None,
    ) -> BatchFaceDetectionSummary:
        """Run batched YOLOv8 face detection across all frames in one GPU call."""
        cv2, _ = _import_cv2_and_numpy()
        self.load()

        rgb_frames = [_to_uint8_rgb(f) for f in frames]
        if not rgb_frames:
            return BatchFaceDetectionSummary(
                results=[],
                frames_processed=0,
                frames_with_face=0,
                total_faces_detected=0,
                frames_without_face=0,
            )

        bgr_frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in rgb_frames]
        kwargs: dict[str, Any] = {
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        predictions = self._model.predict(source=bgr_frames, **kwargs)
        vis_dir_path = Path(visualize_dir) if visualize_dir is not None else None
        results: list[FaceDetectionResult] = []
        vis_paths: list[Path] = []
        frames_with_face = 0
        total_faces = 0

        for pos, (img_rgb, pred) in enumerate(zip(rgb_frames, predictions)):
            f_idx = frame_indices[pos] if frame_indices is not None else pos
            img_h, img_w = img_rgb.shape[:2]
            boxes = self._parse_prediction_boxes(pred, img_w, img_h)
            primary = select_primary_face(boxes, strategy=self.primary_strategy)
            crop = (
                crop_face(
                    img_rgb,
                    primary,
                    crop_size=self.crop_size,
                    margin=self.margin,
                )
                if primary is not None
                else None
            )
            if vis_dir_path is not None:
                save_path = vis_dir_path / f"vis_frame_{f_idx:04d}.jpg"
                annotated = draw_face_boxes(img_rgb, boxes, primary_box=primary)
                save_visualized_frame(annotated, save_path)
                if save_path.is_file():
                    vis_paths.append(save_path)

            results.append(
                FaceDetectionResult(
                    frame_index=f_idx,
                    boxes=boxes,
                    primary_box=primary,
                    face_crop=crop,
                )
            )
            total_faces += len(boxes)
            if crop is not None and primary is not None:
                frames_with_face += 1

        processed = len(results)
        return BatchFaceDetectionSummary(
            results=results,
            frames_processed=processed,
            frames_with_face=frames_with_face,
            total_faces_detected=total_faces,
            frames_without_face=processed - frames_with_face,
            visualized_paths=vis_paths,
        )

    def detect_frame(
        self,
        frame_rgb: Any,
        frame_index: int = 0,
        save_vis_path: str | Path | None = None,
    ) -> FaceDetectionResult:
        """Detect faces in an RGB frame, crop the primary face, and optionally save vis."""
        cv2, _ = _import_cv2_and_numpy()

        img_rgb = _to_uint8_rgb(frame_rgb)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        boxes = self._run_raw_inference(img_bgr)
        primary = select_primary_face(boxes, strategy=self.primary_strategy)
        crop = (
            crop_face(
                img_rgb,
                primary,
                crop_size=self.crop_size,
                margin=self.margin,
            )
            if primary is not None
            else None
        )

        if save_vis_path is not None:
            annotated = draw_face_boxes(img_rgb, boxes, primary_box=primary)
            save_visualized_frame(annotated, save_vis_path)

        return FaceDetectionResult(
            frame_index=frame_index,
            boxes=boxes,
            primary_box=primary,
            face_crop=crop,
        )
