# Model Checkpoints Directory

Do **not** commit `.pt`, `.pth`, `.ckpt`, or `.onnx` model weight files to GitHub.

This project uses two separate model checkpoints:

1. **Face-Specific YOLOv8 Detector** (`models/yolov8_face.pt`)
   - Must be trained/fine-tuned specifically for **face detection** (not standard COCO `yolov8n.pt`, which only detects generic `person` boxes and does not detect faces).
   - A training/fine-tuning script will be provided in `training/train_yolo.py` (Stage 6).
   - Configurable via the `YOLO_FACE_MODEL_PATH` environment variable.

2. **Deepfake Temporal Attention Classifier** (`models/deepfake_detector.pth`)
   - Contains trained weights for the CNN feature extractor projection + Long-Distance Attention Transformer + 2-class (`REAL`, `DEEPFAKE`) Softmax classification head.
   - Trained using the Deep Fake Detection (DFD) dataset via `training/train_detector.py` (Stage 6).
   - Configurable via the `DETECTOR_MODEL_PATH` environment variable.

## Missing Checkpoint Behavior

When either checkpoint is absent, the backend reports it transparently through `GET /health` and refuses to fabricate predictions.
