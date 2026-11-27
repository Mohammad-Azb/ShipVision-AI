from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def render_detection_image(result) -> bytes:
    """Render Ultralytics' annotated BGR image as downloadable JPEG bytes."""
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    output = BytesIO()
    Image.fromarray(annotated_rgb).save(output, format="JPEG", quality=92)
    return output.getvalue()


def render_class_chart(counts: dict):
    """Create a compact class-count chart and return its Matplotlib figure."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor("#171a32")
    ax.set_facecolor("#171a32")

    labels = list(counts.keys())
    values = list(counts.values())

    bars = ax.barh(labels, values, color="#9b87e8", edgecolor="#75e5ef", linewidth=0.7)
    ax.invert_yaxis()
    ax.set_xlabel("Detections", color="#d8d9ef")
    ax.tick_params(colors="#c7c9df")
    ax.spines["bottom"].set_color("#555875")
    ax.spines["left"].set_color("#555875")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.16, color="white")
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + 0.04,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
            color="#f0edff",
            fontsize=9,
        )

    fig.tight_layout()
    return fig
