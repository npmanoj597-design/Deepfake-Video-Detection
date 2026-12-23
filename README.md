# Deepfake Video Detection Using YOLOv8 and Long-Distance Attention

A full-stack academic AI/ML web application that detects whether an uploaded video is **REAL** or **DEEPFAKE** using:

1. **OpenCV** — video validation, temporally ordered frame extraction (`640 × 640`), and `[0, 1]` normalization.
2. **YOLOv8 (Face-Specific)** — modular facial bounding-box detection and face cropping (explicitly rejects generic COCO `yolov8n.pt` checkpoints).
3. **CNN Feature Extractor (PyTorch)** — converts cropped faces into consistent **512-dimensional** embeddings (`resnet18`, `resnet50`, `efficientnet_b0`, or built-in `custom_cnn`).
4. **Long-Distance Attention Transformer (PyTorch)** — sinusoidal positional encoding + Multi-Head Self-Attention (`nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)`) + Feed Forward Network + LayerNorm + Dropout:
   $$\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
5. **Fully Connected Classification Head + Softmax** — consistent two-class probabilities (`0 = REAL`, `1 = DEEPFAKE`) with configurable video-level aggregation (**Mean** default vs. **Max**).

> **Honest Status Notice**
>
> All application code, frontend UI, FastAPI backend, inference pipeline, DFD training/evaluation scripts, Docker configuration, and **46 automated tests** are complete and verified. **No pre-trained model weights or claimed accuracy numbers are included**, because the DFD dataset (`363` real / `3,068` fake videos) and face-detection training dataset must be supplied and trained separately. When checkpoints are absent, the app transparently reports `503 Service Unavailable` and never fabricates predictions.

---

## Project Structure

```text
Deepfake-Video-Detection/
├── app.py                      # FastAPI server, validation, background tasks & API
├── requirements.txt            # Compatible Python dependencies
├── Dockerfile                  # Hugging Face Spaces (Docker SDK, port 7860)
├── .dockerignore               # Excludes datasets, caches, secrets & temp media
├── .gitignore                  # Excludes weights, datasets, outputs & secrets
├── README.md
│
├── frontend/
│   ├── index.html              # 5-section dashboard (Home, Detect, Analysis, Results, About)
│   ├── style.css               # Dark futuristic theme (responsive desktop/tablet/mobile)
│   └── script.js               # Upload progress, health checks, async polling & results UI
│
├── src/
│   ├── video_processor.py      # OpenCV validation, temporal sampling, 640×640, [0, 1]
│   ├── face_detector.py        # Modular face-specific YOLOv8 detector & cropping
│   ├── feature_extractor.py    # PyTorch CNN backbone -> 512-d embeddings + padding mask
│   ├── attention_transformer.py# Positional encoding + 8-head Long-Distance Attention
│   ├── classifier.py           # FC + ReLU + Dropout + Softmax + Mean/Max aggregation
│   ├── predict.py              # End-to-end DeepfakePredictor orchestrator
│   └── utils.py                # Logging, timing, cleanup & checkpoint bundle helpers
│
├── training/
│   ├── config.py               # Centralized DFD & model hyperparameters
│   ├── prepare_dataset.py      # Strict video-level stratified split + feature caching
│   ├── train_yolo.py           # Fine-tune face-specific YOLOv8 -> models/yolov8_face.pt
│   ├── train_detector.py       # Train temporal classifier with class-imbalance handling
│   └── evaluate.py             # Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
│
├── models/
│   └── README.md               # Instructions for checkpoints (weights excluded from Git)
│
├── tests/
│   ├── test_api.py
│   ├── test_video_processor.py
│   ├── test_face_detector.py
│   ├── test_feature_extractor.py
│   ├── test_attention_and_classifier.py
│   ├── test_predict.py
│   └── test_training_pipeline.py
│
└── outputs/                    # Runtime temp uploads, logs & evaluation artifacts
```

---

## Local Setup & Run

```powershell
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the web application
uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Interactive API docs are available at **http://127.0.0.1:8000/docs**.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web dashboard (or JSON health summary for API-only callers). |
| `GET` | `/health` | Real backend status, installed dependencies, and checkpoint presence. |
| `POST` | `/upload` | Validates extension (`.mp4`, `.avi`, `.mov`), MIME type, size limit, and container magic-byte header; stores safely under a UUID filename. |
| `DELETE` | `/upload/{task_id}` | Deletes an uploaded temporary video and its task entry. |
| `POST` | `/analyze` | Starts background inference (`202 Accepted`) if both checkpoints exist, or honestly returns `503 Service Unavailable` listing missing checkpoints. |
| `GET` | `/result/{task_id}` | Returns live 6-stage progress and real prediction payload (never exposes server paths). |

---

## Dataset & Training Pipeline (DFD Dataset)

Designed for the **Deep Fake Detection (DFD) Entire Original Dataset**:
- **Real videos:** 363
- **Fake videos:** 3,068
- **Total videos:** 3,431

Place your dataset locally (never commit `data/` to GitHub):

```text
data/
└── DFD/
    ├── DFD_original sequences/       # REAL videos (label 0)
    └── DFD_manipulated_sequences/    # DEEPFAKE videos (label 1)
```

### Step-by-Step Training Commands

```powershell
# 1. (Optional) Fine-tune a face-specific YOLOv8 checkpoint using an annotated
#    face dataset (e.g., WIDER FACE in YOLO format with class 0 = face)
python -m training.train_yolo --data data/widerface/data.yaml --epochs 50 --imgsz 640

# 2. Build strict video-level stratified splits (70/15/15) & cache 512-d sequences
python -m training.prepare_dataset --dataset-root data/DFD --num-frames 32

# 3. Train the Long-Distance Attention Transformer classifier
#    (handles DFD ~1:8.45 imbalance via inverse-frequency class weights)
python -m training.train_detector --manifest data/processed/manifest.json --epochs 30 --imbalance-strategy class_weights

# 4. Evaluate on the held-out test set (compares Mean vs Max aggregation)
python -m training.evaluate --manifest data/processed/manifest.json --checkpoint models/deepfake_detector.pth --split test
```

> **Tip:** To use oversampling instead of loss weighting, pass `--imbalance-strategy weighted_sampler` in Step 3.

### Saved Model Checkpoints

| Checkpoint | Default Path | Environment Variable |
| :--- | :--- | :--- |
| Face-specific YOLOv8 | `models/yolov8_face.pt` | `YOLO_FACE_MODEL_PATH` |
| Temporal Attention Classifier | `models/deepfake_detector.pth` | `DETECTOR_MODEL_PATH` |

---

## Running Automated Tests

```powershell
pytest -v
```

All **46 tests** cover:
- FastAPI routing, upload validation, magic-byte checks, honest `503` missing-checkpoint responses, and cleanup.
- OpenCV video metadata, temporal sampling, `640×640` resizing, `[0, 1]` normalization, and corrupt-video rejection.
- Modular YOLOv8 face detector rejecting generic COCO classes, bounding-box clamping, cropping, and zero-face batch handling.
- CNN feature extraction (`custom_cnn` and `resnet18`), 512-d L2-normalized sequences, missing-face masking, and `.pt` caching.
- Scaled dot-product attention math, sinusoidal positional encoding, 8-head Transformer masking, backward gradient flow, and Mean vs. Max aggregation.
- End-to-end `DeepfakePredictor` flow on synthetic videos and checkpoint roundtrips.
- Zero-leakage stratified video splitting, DFD class-weight math, variable-length batch collation, and binary evaluation metrics (including ROC-AUC).

---

## Cloud Deployment (Hugging Face Spaces — Docker SDK)

Users opening the deployed public URL only need a **web browser and internet connection**—no local Python, OpenCV, PyTorch, or YOLOv8 installation is required.

### 1. Push Code to GitHub
Make sure `.gitignore` excludes `data/`, `models/*.pt`, `models/*.pth`, and `outputs/*`.

### 2. Create a Hugging Face Space
1. Sign in at [huggingface.co/spaces](https://huggingface.co/spaces) and click **New Space**.
2. Choose **Docker** as the Space SDK (Blank template).
3. Add the following YAML frontmatter at the very top of your Space's `README.md`:
   ```yaml
   ---
   title: Deepfake Video Detection
   emoji: 🛡️
   colorFrom: blue
   colorTo: purple
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```
4. Upload/push the repository files (`app.py`, `Dockerfile`, `.dockerignore`, `requirements.txt`, `frontend/`, `src/`, `training/`, `models/`).
5. **Supply your trained checkpoints** (`yolov8_face.pt` and `deepfake_detector.pth`) either via **Git LFS** in `models/`, or by downloading them securely at container startup from private Hugging Face Hub storage using a Space Secret (`HF_TOKEN`).
6. Wait for the Docker build to finish—your Space will be live at `https://huggingface.co/spaces/<username>/<space-name>`.

### Configurable Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PORT` | `7860` (Docker) / `8000` (local) | Server listening port. |
| `MODELS_DIR` | `./models` | Directory containing model checkpoints. |
| `YOLO_FACE_MODEL_PATH` | `<MODELS_DIR>/yolov8_face.pt` | Path to face-specific YOLOv8 weights. |
| `DETECTOR_MODEL_PATH` | `<MODELS_DIR>/deepfake_detector.pth` | Path to trained temporal classifier. |
| `TEMP_UPLOAD_DIR` | `./outputs/temp_uploads` (`/tmp/deepfake_uploads` in Docker) | Temporary upload location. |
| `MAX_UPLOAD_MB` | `100` | Maximum allowed upload size per video. |
| `UPLOAD_TTL_SECONDS` | `3600` (`1800` in Docker) | Auto-cleanup expiration window. |
| `CLEANUP_AFTER_ANALYSIS` | `true` | Delete uploaded video immediately after analysis. |
| `ALLOWED_ORIGINS` | *(same-origin)* | Optional comma-separated CORS origins. |

---

## Hardware Requirements & Estimated Hosting Costs

| Tier | Hardware | Inference Speed (32 frames) | Best For | Typical Cost |
| :--- | :--- | :--- | :--- | :--- |
| **HF Spaces CPU Basic** | 2 vCPU, 16 GB RAM | ~10–30 sec / video | Academic demos, low traffic | **Free** |
| **HF Spaces CPU Upgrade** | 8 vCPU, 32 GB RAM | ~4–12 sec / video | Smooth classroom / viva demos | Paid hourly (check HF pricing) |
| **HF Spaces GPU (T4 Small)** | 1× NVIDIA T4 (16 GB VRAM) | ~1–3 sec / video | Fast real-time demos & batch inference | Paid hourly (check HF pricing) |
| **Training (Local / Colab / Cloud GPU)** | 1× T4 / A10G / RTX 3060+ (8–24 GB VRAM) | Depends on dataset I/O & epochs | DFD feature extraction & model training | Free tier (Colab) or paid GPU |

*Tip:* For **Hugging Face Spaces Docker CPU** builds, you can optionally install the smaller CPU-only PyTorch wheel in the `Dockerfile` to reduce image size and build time significantly.

---

## Security & Reliability Features

- File extension, MIME-type, size limit (streaming chunk read), and container magic-byte validation.
- UUID-based temporary filenames; original filenames sanitized for display only.
- Automatic temporary video cleanup after analysis and on TTL expiration.
- Security response headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
- Never exposes internal server paths, stack traces, or hardcoded secrets.
- Non-root Docker user (`appuser`, UID `1000`).
