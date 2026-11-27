# Classroom Behaviour Detection with Computer Vision

A classroom-vision research application with a **React/Vite frontend**, **FastAPI inference backend**, and a legacy **Streamlit dashboard**, using **Ultralytics YOLO**, **PyTorch**, **OpenCV**, **ByteTrack**, **SQLite**, and **Plotly**.

---

## 1. Project Overview

The application detects classroom activity with the downloaded YOLOv9e checkpoint when `models/hf_candidate_best.pt` is present; otherwise it falls back to `models/best.pt`. The downloaded checkpoint recognizes `reading`, `writing`, and `hand-raising`. Only `READING` and `WRITING` are in this app's behavior taxonomy; `hand-raising` is displayed as `UNKNOWN`, as are unsupported or uncertain activities. It also supports uploaded stills and recorded-video workflows.

The public checkpoint is 117 MB and its training arguments report YOLOv9e with 100 epochs. The downloaded artifact does not include matching validation metrics, so its classroom accuracy is unverified. It cannot recognize sleeping, attentive, mobile use, standing, talking, bowed down, or looking away. The older `models/best.pt` fallback has eight classes but only one recorded training epoch and weak validation scores (precision 0.1557, recall 0.3125, mAP50 0.2077). Confidence values are raw detector scores, not calibrated probabilities. There is no trained temporal action or pose-fusion activity model in the current pipeline; tracking and label smoothing do not replace one.

The downloaded checkpoint is from the [Student Behavior Detector Hugging Face Space](https://huggingface.co/spaces/nontaphat/Student-Behavior-Detector). The supplied upstream project carries an MIT license; see [models/CLASSROOM-BEHAVIOR-DETECTOR-LICENSE.txt](./models/CLASSROOM-BEHAVIOR-DETECTOR-LICENSE.txt).

The React client communicates with the Python API for live frames; the Streamlit interface remains available for the existing dashboard workflow. Activity labels are research estimates only and must not be used to assess, grade, or discipline students.

> **Responsible AI & Privacy Notice**:
> This system estimates *visible physical posture and desk interaction only*. It does **not** perform facial recognition, does not identify individuals, and cannot measure cognitive attention, comprehension, learning outcomes, or student intent. Predictions must never be used for automated punishment, grading, or disciplinary actions. Classroom footage must only be collected with institutional approval and informed consent.

---

## 2. Key Features

- **Live Detection & Multi-Student Tracking**: Draws high-contrast activity boxes, labels and temporary ByteTrack IDs for each processed camera frame. Throughput depends on the device; CPU inference is not guaranteed to be real time.
- **Target Behaviour Taxonomy** (the active checkpoint only supports `Reading` and `Writing`):
  1. `Attentive`
  2. `Watching Phone`
  3. `Writing`
  4. `Standing`
  5. `Bowed Down`
  6. `Sleeping`
  7. `Talking`
  8. `Reading`
- **Dual Video Input Modes**:
  - **Live Webcam Monitoring**: Multi-threaded camera streaming with instant start/stop controls.
  - **Video Upload Processing**: Full support for `.mp4`, `.avi`, `.mov`, `.mkv`, and `.webm` files with frame sampling, annotated playback, and downloadable video exports.
- **AI Analytics & Executive Dashboard**:
  - Live KPI metric cards for Attentive, Phone Use, Writing, Standing, Sleeping, and Other activities.
  - Interactive Plotly distribution pie charts, activity bar graphs, and temporal time-series curves.
- **SQLite Database Integration**:
  - Automatically initializes relational schema (`sessions`, `detections`, `session_summaries`, `model_runs`).
  - Stores technical event metadata (session ID, timestamp, frame number, track ID, class, confidence, bounding coordinates).
  - Configurable data retention policies and single-click session deletion.
- **Transparent Model Governance**:
  - Real model inspection reading actual weights, classes, and training logs from disk.
  - Clear setup prompts if custom weights are missing instead of fabricating detections.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph Input_Layer ["1. Input Layer"]
        A1[Live Webcam Stream]
        A2[Uploaded Video MP4/AVI]
    end

    subgraph Processing_Layer ["2. Computer Vision & Preprocessing"]
        B1[OpenCV VideoCapture / Threaded Camera]
        B2[Frame Resizing & Normalization 640x640]
    end

    subgraph AI_Inference_Layer ["3. Deep Learning & Tracking"]
        C1["Person detector + optional pose checkpoint"]
        C2["Trained activity checkpoint on each tracked crop"]
        C3[ByteTrack Multi-Object Tracker]
        C4[Temporal Behaviour Smoother]
    end

    subgraph Storage_Layer ["4. Persistence & Governance"]
        D1[SQLite Database: classroom.db]
        D2[Session Summaries & Event Metadata]
        D3[Configurable Retention & Deletion]
    end

    subgraph Presentation_Layer ["5. React / FastAPI and Streamlit dashboards"]
        E1[Home Dashboard & KPI Cards]
        E2[Live Camera Detection View]
        E3[Video Upload & Export Center]
        E4[Plotly Behaviour Analytics]
        E5[Detection History & Inspection]
        E6[Model Performance & Confusion Matrix]
        E7[Settings & Threshold Tuning]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2
    B2 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
    C4 --> D1
    C4 --> E1
    D1 --> D2
    D2 --> E4
    D2 --> E5
```

---

## 4. Behaviour Classes & Visual Definitions

| Class ID | Behaviour Label | Visual Annotation Criteria | Limitations & Distinctions |
| :---: | :--- | :--- | :--- |
| **0** | `Attentive` | Head and upper torso visibly oriented forward toward board/lecturer. | Does not guarantee mental engagement or comprehension. |
| **1** | `Watching Phone` | A smartphone or handheld screen is held or viewed in hands/lap. | Screen may be obscured under desks or shared books. |
| **2** | `Writing` | Hand/arm posture and pen interaction actively touching paper/notebook. | Can visually overlap with drawing or resting hand. |
| **3** | `Standing` | Student is upright and not seated in chair. | Partial body occlusions may cause false positives. |
| **4** | `Bowed Down` | Head or upper body tilted low toward the desk surface. | May overlap with reading small print or searching bag. |
| **5** | `Sleeping` | Sustained head-down resting posture (e.g. head on arms/desk). | Should never be treated as formal proof of sleep. |
| **6** | `Talking` | Head turned sideways toward neighbor with visible verbal interaction. | Silence cannot be confirmed from video alone. |
| **7** | `Reading` | Looking down at an open textbook, printed handout, or flat tablet. | Hand position distinguishes reading from active writing. |

---

## 5. Project Folder Structure

```
classroom_behaviour_detection/
├── app.py                      # Main Streamlit web application & navigation
├── config.py                   # Central system configuration, paths & hyperparameters
├── requirements.txt            # Python dependencies (Ultralytics, OpenCV, Streamlit, etc.)
├── README.md                   # Complete academic project documentation & guide
│
├── models/
│   ├── hf_candidate_best.pt    # Preferred YOLOv9e checkpoint (Reading, Writing, Hand-raising)
│   ├── best.pt                 # Fallback trained checkpoint (8 classes; weak recorded validation)
│   └── training_summary.json   # Exported metrics from training runs
│
├── detection/
│   ├── __init__.py
│   ├── detector.py             # BehaviourDetector inference engine & model loader
│   ├── tracker.py              # TrackManager & ByteTrack integration
│   ├── behaviour.py            # Taxonomy definitions, colour mappings & smoothing
│   └── bytetrack.yaml          # ByteTrack tracking hyperparameters
│
├── training/
│   ├── __init__.py
│   ├── data.yaml               # YOLO dataset configuration file
│   ├── train.py                # Configurable YOLO training pipeline with CPU/GPU auto-fallback
│   └── evaluate.py             # Validation script calculating precision, recall & mAP
│
├── database/
│   ├── __init__.py
│   ├── schema.py               # SQLite relational table schemas & indexes
│   ├── db.py                   # Thread-safe database access layer
│   └── classroom.db            # Local SQLite database file
│
├── dashboard/
│   ├── __init__.py
│   ├── analytics.py            # Analytics queries & DataFrame aggregations
│   └── charts.py               # Plotly interactive visualization builders
│
├── utils/
│   ├── __init__.py
│   ├── camera.py               # Multi-threaded low-latency camera stream
│   ├── video_processing.py     # Video I/O, validation, annotation & encoding
│   ├── generate_sample_dataset.py # Synthetic sample classroom dataset generator
│   └── generate_sample_video.py   # Benchmark test video generator (sample_classroom.mp4)
│
├── dataset/
│   ├── VERSION                 # Dataset release tag
│   ├── images/
│   │   ├── train/              # Training images
│   │   ├── val/                # Validation images
│   │   └── test/               # Test images
│   └── labels/
│       ├── train/              # YOLO normalized text labels (.txt)
│       ├── val/
│       └── test/
│
├── outputs/
│   └── processed_videos/       # Annotated exported video files
│
└── assets/
    ├── logo.png                # Application brand mark
    └── style.css               # Professional custom styling for dark/light themes
```

---

## 6. Installation & Quickstart

### Prerequisites
- Python 3.10, 3.11, or 3.12 (64-bit recommended)
- Git
- Webcam (optional, for live monitoring)
- CUDA-compatible NVIDIA GPU with PyTorch (recommended for fast training, optional for inference)

### Step 1: Clone or Navigate to the Workspace
```bash
cd classroom_behaviour_detection
```

### Step 2: Create and Activate a Virtual Environment
- **On Windows (PowerShell)**:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **On Linux / macOS**:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Step 3: Install Core Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU Acceleration (Optional)**: If you have an NVIDIA GPU, install the CUDA-enabled PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) before running training.

### Step 4: Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 7. Model Training Pipeline (Google Colab & Local GPU)

### Dataset Format (YOLO Annotation Specification)
Images are paired with text files with identical basenames (`.jpg` and `.txt`). Each line represents one object annotation:
```
<class_id> <x_center> <y_center> <width> <height>
```
*Coordinates are normalized between `0.0` and `1.0` relative to image dimensions.*

Example (`classroom_001.txt`):
```
0 0.452300 0.384200 0.162400 0.412000
2 0.781200 0.521000 0.184000 0.395000
```

### Dataset Configuration (`training/data.yaml`)
```yaml
path: ../dataset
train: images/train
val: images/val
test: images/test

names:
  0: Attentive
  1: Watching Phone
  2: Writing
  3: Standing
  4: Bowed Down
  5: Sleeping
  6: Talking
  7: Reading
```

### Running Model Training Locally
```bash
python training/train.py --model yolo12m.pt --epochs 100 --batch 8 --imgsz 640 --device 0
```
*Arguments:*
- `--model`: Base checkpoint (`yolo12m.pt`, `yolo11n.pt`, etc.).
- `--epochs`: Number of passes over dataset (default: 100).
- `--batch`: Batch size (reduce to 4 or 2 if out of memory).
- `--imgsz`: Input image resolution (default: 640).
- `--device`: `0` for GPU, `cpu` for CPU fallback.

### Google Colab Training Guide

1. Open a new notebook on [Google Colab](https://colab.research.google.com/) and set runtime to **T4 GPU** (`Runtime > Change runtime type > T4 GPU`).
2. Run the following cells:

```python
# Cell 1: Environment Setup
!pip install ultralytics roboflow opencv-python

# Cell 2: Check GPU
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# Cell 3: Mount Google Drive or Download Dataset
from google.colab import drive
drive.mount('/content/drive')

# Cell 4: Train YOLO12m
from ultralytics import YOLO

# Initialize YOLO12m
model = YOLO('yolo12m.pt')

# Train on custom classroom dataset
results = model.train(
    data='/content/classroom_behaviour_detection/training/data.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    device=0,
    patience=20,
    project='runs/classroom',
    name='yolo12m_experiment',
    plots=True,
    save=True
)

# Cell 5: Evaluate on Test Set
metrics = model.val(split='test')
print(f"Test mAP50: {metrics.box.map50:.4f}")
print(f"Test mAP50-95: {metrics.box.map:.4f}")

# Cell 6: Download Best Weights
from google.colab import files
files.download('runs/classroom/yolo12m_experiment/weights/best.pt')
```

3. Place the downloaded `best.pt` into `classroom_behaviour_detection/models/best.pt`.

---

## 8. Model Validation & Evaluation

Run the evaluation script to calculate Precision, Recall, mAP@0.50, and mAP@0.50:0.95 across validation or test splits:
```bash
python training/evaluate.py --split val --imgsz 640
```
This generates:
- Per-class precision, recall, and Average Precision.
- Confusion matrix (`confusion_matrix.png`).
- Precision-Recall curves (`PR_curve.png`).
- Structured JSON report (`runs/detect/eval_classroom/evaluation_results.json`).

---

## 9. Dashboard Pages & Workflow

1. **Home Dashboard**:
   - Executive overview showing active model checkpoint, device status, and real-time KPI tiles.
   - Session breakdown, class distribution charts, and rapid guidance.
2. **Live Detection**:
   - Live multi-threaded camera feed.
   - Interactive threshold sliders for Confidence and IoU.
   - Start / Stop session controls with continuous database logging.
3. **Upload Video**:
   - Upload MP4, AVI, MOV, MKV, or WEBM recordings.
   - Frame sampling control (e.g. process every Nth frame for high speed).
   - Video player displaying detection bounding boxes and downloadable annotated MP4 file.
4. **Behaviour Analytics**:
   - Interactive Plotly Donut and Pie charts showing behaviour breakdown.
   - Class-specific observation counts and unique student tracking counts.
   - Timeline analysis showing behaviour frequency over time.
5. **Detection History**:
   - Searchable, sortable log of all past monitoring sessions.
   - Detailed event inspection and one-click data deletion complying with privacy standards.
6. **Model Performance**:
   - Inspects PyTorch, CUDA, and Ultralytics environment.
   - Displays real validation metrics, confusion matrices, and training curves read directly from disk.
7. **Settings**:
   - Hyperparameter tuning: default confidence, IoU, input resolution, and smoothing window.
   - Privacy controls: automated data retention window (in days) and database purge options.

---

## 10. Database Architecture (SQLite)

The system stores only structured event metadata in `database/classroom.db`.

```mermaid
erDiagram
    SESSIONS ||--o{ DETECTIONS : contains
    SESSIONS ||--o{ SESSION_SUMMARIES : aggregates
    SESSIONS ||--o{ MODEL_RUNS : links

    SESSIONS {
        text session_id PK
        text started_at
        text ended_at
        text source_type
        text source_label
        text model_version
        text status
    }

    DETECTIONS {
        integer detection_id PK
        text session_id FK
        text timestamp
        integer frame_number
        integer track_id
        text class_name
        real confidence
        real x1
        real y1
        real x2
        real y2
    }

    SESSION_SUMMARIES {
        integer summary_id PK
        text session_id FK
        text class_name
        integer observation_count
        integer unique_tracks
        real duration_seconds
    }

    MODEL_RUNS {
        integer model_run_id PK
        text session_id FK
        text model_name
        text weights_version
        text dataset_version
        real confidence_threshold
        integer image_size
        text device
        text created_at
    }
```

---

## 11. Object Tracking & Temporal Smoothing (ByteTrack)

1. **ByteTrack Association**:
   Instead of discarding low-confidence bounding boxes, ByteTrack associates both high-confidence and low-confidence boxes across consecutive frames using motion predictions (Kalman filtering) and Hungarian matching (`lapx`).
2. **De-duplicated Student Counting**:
   Each detected individual receives a temporary numerical ID (`ID 1`, `ID 2`, etc.). The system aggregates unique tracks per session rather than incrementing a new counter on every frame.
3. **Temporal Majority Smoothing (`BehaviourSmoother`)**:
   Prevents single-frame label flickering (e.g. rapid switching between "Writing" and "Reading") by maintaining a rolling FIFO window of the last $N$ predictions for each track ID and displaying the mode label.

---

## 12. Privacy, Ethics & Governance

1. **Informed Consent**: Video capture must only take place in designated learning areas with explicit administrative authorization and subject consent.
2. **No Facial Recognition**: The model is trained exclusively on bounding boxes of body posture and desk interaction. Facial features are never extracted, compared, or stored.
3. **Data Minimization**: Raw video footage is processed in memory and immediately discarded unless the user explicitly requests an annotated export.
4. **No Automated Decisions**: Behaviour estimates should never be used to penalize students, automate attendance scoring, or assess intellectual effort.

---

## 13. Academic Viva & Defense Q&A

### Q1: Which checkpoint is active, and how should its metrics be interpreted?
**Answer**: The checked-in training metadata describes an eight-class checkpoint trained for one epoch. Its recorded precision, recall and mAP50 are weak, and the current dataset split is small. These numbers must not be treated as proof of accurate activity recognition; collect a representative, consented, independently labeled dataset and re-evaluate before relying on predictions.

### Q2: Why is ByteTrack preferred over SORT or DeepSORT?
**Answer**: Standard SORT drops detections below a rigid confidence threshold, losing track of students during brief occlusions or slight posture shifts. DeepSORT uses computationally expensive Re-ID feature extraction networks. ByteTrack retains low-confidence detections and matches them with existing tracks using motion association, maintaining stable tracking without the overhead of heavy appearance embeddings.

### Q3: Why is temporal smoothing necessary?
**Answer**: Object detectors operate on single static frames without temporal context. A student writing a sentence may raise their hand for 100 milliseconds, causing a raw detector to flicker between "Writing" and "Attentive". Temporal smoothing applies a rolling majority window over recent frames, stabilizing the visual label and filtering noise.

### Q4: Can this system prove whether a student is truly paying attention?
**Answer**: No. An AI computer vision model detects surface visual features (head angle, gaze direction, desk interaction). A student looking at the board may be daydreaming, while a student looking downward may be taking detailed lecture notes. The system provides approximate visual observations for educational research, not proof of cognitive state.

### Q5: How does the application avoid storing personally identifiable data?
**Answer**: The database schema explicitly excludes names, student roll numbers, biometric embeddings, and raw video files. Only anonymized technical track IDs, timestamps, bounding box coordinates, and predicted behaviour classes are persisted in SQLite.

---

## 14. License & Attribution

This project is developed for educational and academic research purposes under the **MIT License**.
- **Ultralytics YOLO**: [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **ByteTrack**: Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- **Streamlit**: [https://streamlit.io](https://streamlit.io)
- **OpenCV**: [https://opencv.org](https://opencv.org)
