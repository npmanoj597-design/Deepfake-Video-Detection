"""OpenCV-based video validation, frame extraction, and preprocessing module.

Workflow implemented (Section 3, Steps 4–5):
- Validate uploaded video path, extension, file size, and OpenCV readability.
- Sample a configurable number of frames while preserving original temporal order.
- Resize every extracted frame to 640 x 640 (configurable).
- Normalize pixel values to float32 in [0.0, 1.0].
- Convert frames cleanly to RGB for downstream CNN/Transformer stages while also
  exposing uint8 RGB copies for face detection and visualization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
DEFAULT_TARGET_SIZE = (640, 640)
DEFAULT_NUM_FRAMES = 32


class VideoProcessingError(Exception):
    """Raised when a video cannot be validated, decoded, or processed."""


def _import_cv2_and_numpy() -> tuple[Any, Any]:
    """Import OpenCV and NumPy lazily with a clear installation error message."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise VideoProcessingError(
            "OpenCV and NumPy are required for video processing. "
            "Install them with: pip install opencv-python-headless numpy"
        ) from exc
    return cv2, np


@dataclass(frozen=True)
class VideoProcessingConfig:
    """Configuration for frame extraction and preprocessing."""

    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE  # (width, height)
    num_frames: int = DEFAULT_NUM_FRAMES
    normalize: bool = True
    to_rgb: bool = True

    def __post_init__(self) -> None:
        w, h = self.target_size
        if w <= 0 or h <= 0:
            raise ValueError("target_size dimensions must be positive integers.")
        if self.num_frames <= 0:
            raise ValueError("num_frames must be a positive integer.")


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from a validated video file."""

    filename: str
    extension: str
    size_bytes: int
    total_frames: int
    fps: float
    width: int
    height: int
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "total_frames": self.total_frames,
            "fps": round(self.fps, 3),
            "width": self.width,
            "height": self.height,
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass
class ProcessedVideo:
    """Output container holding ordered frames and metadata."""

    metadata: VideoMetadata
    frame_indices: list[int]
    timestamps_seconds: list[float]
    frames_uint8: Any  # np.ndarray of shape (T, H, W, 3), dtype=uint8
    frames_normalized: Any | None = None  # np.ndarray float32 in [0.0, 1.0]
    config: VideoProcessingConfig = field(default_factory=VideoProcessingConfig)

    @property
    def num_extracted_frames(self) -> int:
        return len(self.frame_indices)


def compute_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Select up to `num_frames` uniformly spaced indices in ascending temporal order.

    If `total_frames <= num_frames`, every unique frame index is returned once
    without fabricating duplicate frames.
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be greater than zero.")
    if num_frames <= 0:
        raise ValueError("num_frames must be greater than zero.")

    if total_frames <= num_frames:
        return list(range(total_frames))

    if num_frames == 1:
        return [total_frames // 2]

    # Uniform integer spacing spanning [0, total_frames - 1], strictly increasing
    step = (total_frames - 1) / (num_frames - 1)
    indices = [round(i * step) for i in range(num_frames)]

    # Deduplicate defensively while preserving ascending temporal order
    ordered_unique: list[int] = []
    for idx in indices:
        clamped = max(0, min(total_frames - 1, int(idx)))
        if not ordered_unique or clamped > ordered_unique[-1]:
            ordered_unique.append(clamped)
    return ordered_unique


def preprocess_frame(
    frame_bgr: Any,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    normalize: bool = True,
    to_rgb: bool = True,
) -> tuple[Any, Any | None]:
    """Resize a BGR frame to `target_size`, convert color, and optionally normalize.

    Returns:
        (frame_uint8, frame_normalized)
        - `frame_uint8`: shape (H, W, 3), dtype uint8, range [0, 255]
        - `frame_normalized`: shape (H, W, 3), dtype float32, range [0.0, 1.0],
          or None if `normalize` is False.
    """
    cv2, np = _import_cv2_and_numpy()

    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        raise VideoProcessingError("Cannot preprocess an empty frame.")

    src_h, src_w = frame_bgr.shape[:2]
    dst_w, dst_h = target_size
    if dst_w <= 0 or dst_h <= 0:
        raise ValueError("target_size dimensions must be positive integers.")

    interpolation = (
        cv2.INTER_AREA if (dst_w < src_w or dst_h < src_h) else cv2.INTER_LINEAR
    )
    resized = cv2.resize(frame_bgr, (dst_w, dst_h), interpolation=interpolation)

    if to_rgb:
        frame_uint8 = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    else:
        frame_uint8 = resized.copy()

    frame_normalized = None
    if normalize:
        frame_normalized = np.clip(frame_uint8.astype(np.float32) / 255.0, 0.0, 1.0)

    return frame_uint8, frame_normalized


def _count_frames_sequentially(capture: Any) -> int:
    """Fallback frame counter for video codecs with unreliable header counts."""
    capture.set(0, 0)  # Reset position to start (CAP_PROP_POS_MSEC = 0)
    count = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        count += 1
    return count


def validate_video_file(video_path: str | Path) -> VideoMetadata:
    """Validate that `video_path` exists, has an allowed extension, and is readable."""
    cv2, _ = _import_cv2_and_numpy()

    path = Path(video_path)
    if not path.is_file():
        raise VideoProcessingError(f"Video file not found: {path.name}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoProcessingError(
            f"Unsupported video extension '{ext}'. Allowed: MP4, AVI, MOV."
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise VideoProcessingError("Video file is empty.")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoProcessingError(
                "OpenCV could not open the video file. It may be corrupted or use an unsupported codec."
            )

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Verify at least one frame is genuinely decodable
        ok, first_frame = capture.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoProcessingError("Video contains no decodable frames.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        total_frames = reported_frames
        if total_frames <= 0:
            total_frames = _count_frames_sequentially(capture)

        if total_frames <= 0:
            raise VideoProcessingError("Could not determine valid frame count for video.")

        duration = (total_frames / fps) if fps > 0.0 else 0.0

        return VideoMetadata(
            filename=path.name,
            extension=ext.lstrip(".").upper(),
            size_bytes=size_bytes,
            total_frames=total_frames,
            fps=fps,
            width=width,
            height=height,
            duration_seconds=duration,
        )
    finally:
        capture.release()


def extract_frames(
    video_path: str | Path,
    num_frames: int = DEFAULT_NUM_FRAMES,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    normalize: bool = True,
    to_rgb: bool = True,
) -> ProcessedVideo:
    """Validate a video, extract temporally ordered frames, resize, and normalize.

    Reads frames sequentially in one pass so codecs with imprecise random-access
    seeking still maintain exact temporal order.
    """
    cv2, np = _import_cv2_and_numpy()

    config = VideoProcessingConfig(
        target_size=target_size,
        num_frames=num_frames,
        normalize=normalize,
        to_rgb=to_rgb,
    )
    metadata = validate_video_file(video_path)
    target_indices = compute_frame_indices(metadata.total_frames, config.num_frames)
    target_set = set(target_indices)
    max_needed_index = target_indices[-1]

    extracted_uint8: list[Any] = []
    extracted_norm: list[Any] = []
    actual_indices: list[int] = []
    timestamps: list[float] = []

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise VideoProcessingError("Failed to open video for frame extraction.")

        current_index = 0
        while current_index <= max_needed_index:
            if not capture.grab():
                break

            if current_index in target_set:
                ok, frame_bgr = capture.retrieve()
                if not ok or frame_bgr is None:
                    break
                frame_u8, frame_norm = preprocess_frame(
                    frame_bgr,
                    target_size=config.target_size,
                    normalize=config.normalize,
                    to_rgb=config.to_rgb,
                )
                extracted_uint8.append(frame_u8)
                if config.normalize and frame_norm is not None:
                    extracted_norm.append(frame_norm)
                actual_indices.append(current_index)
                ts = (current_index / metadata.fps) if metadata.fps > 0.0 else 0.0
                timestamps.append(round(ts, 4))

            current_index += 1
    finally:
        capture.release()

    if not extracted_uint8:
        raise VideoProcessingError("No frames could be extracted from the video.")

    frames_uint8_arr = np.stack(extracted_uint8, axis=0)
    frames_norm_arr = np.stack(extracted_norm, axis=0) if config.normalize else None

    return ProcessedVideo(
        metadata=metadata,
        frame_indices=actual_indices,
        timestamps_seconds=timestamps,
        frames_uint8=frames_uint8_arr,
        frames_normalized=frames_norm_arr,
        config=config,
    )


def save_frames(
    frames: Any,
    output_dir: str | Path,
    prefix: str = "frame",
    is_rgb: bool = True,
) -> list[Path]:
    """Save extracted frames to disk as JPEG images (useful for dataset prep & debug)."""
    cv2, np = _import_cv2_and_numpy()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for idx, frame in enumerate(frames):
        img = frame
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        if is_rgb:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        file_path = out_path / f"{prefix}_{idx:04d}.jpg"
        ok = cv2.imwrite(str(file_path), img)
        if not ok:
            raise VideoProcessingError(f"Failed to save frame image: {file_path.name}")
        saved_paths.append(file_path)

    return saved_paths
