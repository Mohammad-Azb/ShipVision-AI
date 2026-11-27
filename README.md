# 🚢 ShipVision AI
### Multi-Class Ship Detection Using Fine-Tuned YOLO11

ShipVision AI is a computer vision project designed to detect and classify different types of ships in maritime images using fine-tuned YOLO11 object detection models.

The project compares two model variants, **YOLO11s** and **YOLO11m**, and provides an interactive Streamlit application for image detection, model comparison, and prediction analytics.

---

## 📸 Application Preview

Live deployment:https://shipvision-ai-nrvz8pudwgkk8j6qq7ubmh.streamlit.app/

### Main Dashboard
<!-- ![ShipVision Dashboard](screenshots/dashboard.png) -->
![ShipVision Dashboard](screenshots/dashboard.png)

### Model Comparison & Ship detection
<!-- ![Model Comparison](screenshots/comparison.png) -->
![Model Comparison](screenshots/Comparisson.png)

![Ship detection](screenshots/test_case.png)

---

## 🎯 Project Objectives

- Fine-tune pretrained YOLO11 models for multi-class ship detection.
- Compare small and medium YOLO11 architectures.
- Evaluate detection performance using standard object detection metrics.
- Build an interactive interface for running and visualizing predictions.
- Explore differences in model accuracy, localization, and inference speed.

## 🚢 Ship Categories

The models are trained to detect five ship categories:

| Class | Description |
|---|---|
| Container Ship | Ships designed to transport containerized cargo |
| Cruise Ship | Passenger vessels designed for leisure travel |
| Military Ship | Naval and military vessels |
| RORO | Roll-on/Roll-off cargo vessels |
| Tanker | Ships designed to transport liquid or gas cargo |

## 🧠 Models

Two pretrained YOLO11 variants were fine-tuned and evaluated.

| Model | Architecture | Parameters |
|---|---|---:|
| YOLO11s | Small | 9.4M |
| YOLO11m | Medium | 20.1M |

Both models were initialized using pretrained COCO weights and fine-tuned on the same ship detection dataset.

### Model Performance

Test-set results:

| Metric | YOLO11s | YOLO11m |
|---|---:|---:|
| Precision | 0.7933 | 0.7749 |
| Recall | 0.8425 | 0.8491 |
| mAP50 | 0.8659 | 0.8662 |
| mAP50-95 | 0.5251 | 0.5174 |
| Inference Time (ms) | 9.81 | 28.51 |

**Initial conclusion:** YOLO11s achieved better precision, mAP50-95, and reported inference speed, while YOLO11m achieved marginally higher recall and mAP50.

YOLO11s was selected as the preferred model based on the overall balance between detection performance and computational efficiency.

*Note: Inference timings are hardware- and environment-dependent.*

## 🛠️ Technologies Used

- Python
- PyTorch
- Ultralytics YOLO11
- Roboflow
- OpenCV
- Streamlit
- Matplotlib
- NumPy
- Pillow

## 📁 Project Structure

```text
ShipVision-AI/
│
├── app.py
├── config.py
│
├── core/
│   ├── __init__.py
│   ├── inference.py
│   ├── preprocessing.py
│   ├── visualization.py
│   └── utils.py
│
├── models/
│   └── README.md
│
├── assets/
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ShipVision-AI.git

cd ShipVision-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add model weights

Download or copy the trained model checkpoints into the `models/` directory.

The expected filenames are:

```text
models/
├── yolo11s_best.pt
└── yolo11m_best.pt
```

Model weights are not included in this repository.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 🖥️ Application Features

### Image Detection
- Upload maritime images.
- Select between YOLO11s and YOLO11m.
- Adjust confidence and IoU thresholds.
- Visualize detected ships with bounding boxes.
- View ship counts and class distribution.
- Download annotated images.

### Model Comparison
- Run both models on the same image.
- Compare their detection results side by side.
- Compare detected ship counts and inference times.

### Detection Analytics
- View recent prediction history.
- Monitor detection counts.
- Inspect model usage statistics.

## 📊 Evaluation

The models were evaluated using:

- Precision
- Recall
- mAP50
- mAP50-95
- Per-class performance
- Confusion matrices
- Inference time

The evaluation was performed on the held-out test split.

## 📚 Dataset

**Source:** [Roboflow Universe – ShipClassification](https://universe.roboflow.com/shipclassification/shipclassification/dataset/4)

- Dataset Version: 4
- Task: Object Detection
- Annotation Format: YOLO
- Classes: 5

Dataset attribution and licensing should follow the original dataset's terms.

## ⚠️ Limitations

- Performance depends on image quality, lighting, object scale, and viewing angle.
- Small or distant vessels may be difficult to detect.
- Visually similar ship categories can be confused.
- Model inference speed depends on the available hardware.
- Predictions should not be treated as authoritative maritime navigation information.

## 🚀 Future Improvements

- Video-based ship detection.
- Real-time webcam or video-stream inference.
- Object tracking across consecutive frames.
- Detection confidence and performance analytics.
- Further dataset balancing and augmentation.
- Experimentation with higher input resolutions.

## 📄 License

This project uses the MIT License for its original project code.

The dataset and third-party components remain subject to their respective licenses and terms.

---

**Developed as a Computer Vision / Deep Learning project.**

If you find this project interesting, feel free to explore, experiment, and build upon it!
