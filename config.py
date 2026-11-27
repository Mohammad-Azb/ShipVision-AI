from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"

APP_TITLE = "ShipVision AI"
APP_SUBTITLE = "A twilight-inspired workspace for multi-class ship detection."

# These labels should match the class order in the Roboflow data.yaml.
CLASS_NAMES = [
    "Container Ship",
    "Cruise Ship",
    "Military Ship",
    "RORO",
    "Tanker",
]

MODEL_CONFIG = {
    "yolo11s": {
        "label": "YOLO11 Small",
        "path": MODEL_DIR / "yolo11s_best.pt",
    },
    "yolo11m": {
        "label": "YOLO11 Medium",
        "path": MODEL_DIR / "yolo11m_best.pt",
    },
}

IMAGE_SIZE = 640

CONFIDENCE_MIN = 0.05
CONFIDENCE_MAX = 0.95
CONFIDENCE_DEFAULT = 0.25

IOU_MIN = 0.10
IOU_MAX = 0.90
IOU_DEFAULT = 0.45

MAX_UPLOAD_MB = 20
