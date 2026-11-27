from pathlib import Path

import torch
from ultralytics import YOLO

from config import IMAGE_SIZE, MODEL_CONFIG


def load_model(model_key: str) -> YOLO:
    """Load one trained YOLO checkpoint. Cache this function in the Streamlit app."""
    if model_key not in MODEL_CONFIG:
        raise KeyError(f"Unknown model key: {model_key}")

    weights_path = Path(MODEL_CONFIG[model_key]["path"])
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}\n"
            "Place the trained checkpoint in the project's models/ directory."
        )

    return YOLO(str(weights_path))


def get_device():
    """Use CUDA when available; otherwise fall back to CPU."""
    return 0 if torch.cuda.is_available() else "cpu"


def predict_image(
    model: YOLO,
    image,
    confidence: float = 0.25,
    iou: float = 0.45,
    image_size: int = IMAGE_SIZE,
):
    """Run object detection on a PIL image and return Ultralytics' Results object."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    if not 0.0 <= iou <= 1.0:
        raise ValueError("IoU must be between 0 and 1.")

    results = model.predict(
        source=image,
        imgsz=image_size,
        conf=confidence,
        iou=iou,
        device=get_device(),
        verbose=False,
    )

    if not results:
        raise RuntimeError("The model did not return a prediction result.")

    return results[0]
