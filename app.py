from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    CONFIDENCE_DEFAULT,
    CONFIDENCE_MAX,
    CONFIDENCE_MIN,
    IMAGE_SIZE,
    IOU_DEFAULT,
    IOU_MAX,
    IOU_MIN,
    MODEL_CONFIG,
)
from core.inference import load_model, predict_image
from core.preprocessing import prepare_uploaded_image
from core.utils import summarize_detections
from core.visualization import render_detection_image, render_class_chart

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --sv-bg: #0b1020;
        --sv-panel: rgba(24, 31, 56, 0.78);
        --sv-border: rgba(167, 139, 250, 0.20);
        --sv-lavender: #b9a4ff;
        --sv-cyan: #75e5ef;
        --sv-muted: #a7aec8;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(105, 79, 170, .25), transparent 38%),
            radial-gradient(ellipse at 90% 18%, rgba(49, 111, 155, .18), transparent 34%),
            linear-gradient(145deg, #0b1020 0%, #11152b 52%, #17152f 100%);
        color: #eef0ff;
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: rgba(11, 16, 32, .45); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(20, 24, 47, .98), rgba(14, 22, 42, .98));
        border-right: 1px solid var(--sv-border);
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.035em;
        color: #f0edff;
    }

    .hero {
        padding: 1.35rem 1.5rem;
        border: 1px solid rgba(185, 164, 255, .23);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(91, 72, 143, .25), rgba(29, 92, 119, .16));
        box-shadow: 0 16px 50px rgba(0,0,0,.18);
        margin-bottom: 1.2rem;
    }
    .eyebrow {
        color: var(--sv-cyan);
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 700;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.05;
        font-weight: 700;
        margin: .35rem 0;
        color: #f5f2ff;
    }
    .hero-subtitle { color: #b9c2dc; font-size: 1rem; margin-top: .45rem; }

    div[data-testid="stMetric"] {
        background: rgba(28, 34, 61, .72);
        border: 1px solid var(--sv-border);
        padding: 14px 16px;
        border-radius: 16px;
    }
    div[data-testid="stMetricLabel"] { color: #b6bdd5; }
    div[data-testid="stMetricValue"] { color: #e9e3ff; }

    .section-kicker {
        color: #8fe6ed;
        font-size: .74rem;
        letter-spacing: .14em;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: -.35rem;
    }
    .soft-card {
        border: 1px solid var(--sv-border);
        border-radius: 16px;
        padding: 1rem;
        background: var(--sv-panel);
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        border: 1px solid rgba(185,164,255,.4);
        background: linear-gradient(110deg, #6554a4, #397f98);
        color: white;
        font-weight: 600;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #a9f2f5;
        color: white;
    }
    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(185,164,255,.42);
        border-radius: 16px;
        background: rgba(25, 31, 56, .42);
        padding: .5rem;
    }
    .muted { color: var(--sv-muted); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cached_model(model_key: str):
    """Cache each loaded YOLO model for the lifetime of the Streamlit process."""
    return load_model(model_key)


def model_is_available(model_key: str) -> bool:
    return MODEL_CONFIG[model_key]["path"].is_file()


def add_history(filename, model_name, summary):
    entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "model": model_name,
        "detections": summary["total"],
        "classes": ", ".join(
            f"{name}: {count}" for name, count in summary["counts"].items()
        ) or "No ships detected",
    }
    st.session_state.setdefault("history", [])
    st.session_state.history.insert(0, entry)
    st.session_state.history = st.session_state.history[:30]


def show_hero():
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">Maritime intelligence · Computer vision</div>
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">{APP_SUBTITLE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_model_status():
    missing = [
        f"{MODEL_CONFIG[key]['label']}: {MODEL_CONFIG[key]['path']}"
        for key in MODEL_CONFIG
        if not model_is_available(key)
    ]
    if missing:
        st.warning(
            "One or more model files are missing. Place the trained weights in "
            "the `models/` folder using these filenames:\n\n"
            + "\n".join(f"- `{item}`" for item in missing)
        )


def run_single_detection(image, model_key, confidence, iou):
    model = cached_model(model_key)
    result = predict_image(
        model=model,
        image=image,
        confidence=confidence,
        iou=iou,
        image_size=IMAGE_SIZE,
    )
    return result


def image_detection_page():
    st.markdown('<div class="section-kicker">01 / Image analysis</div>', unsafe_allow_html=True)
    st.header("Detect ships in an image")
    st.write("Upload a maritime image, choose a trained model, and inspect its detections.")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            help="Supported formats: JPG, JPEG, PNG, WEBP and BMP.",
            key="single_upload",
        )
        model_key = st.selectbox(
            "Detection model",
            options=list(MODEL_CONFIG.keys()),
            format_func=lambda key: MODEL_CONFIG[key]["label"],
        )
        confidence = st.slider(
            "Confidence threshold",
            min_value=CONFIDENCE_MIN,
            max_value=CONFIDENCE_MAX,
            value=CONFIDENCE_DEFAULT,
            step=0.01,
        )
        iou = st.slider(
            "NMS IoU threshold",
            min_value=IOU_MIN,
            max_value=IOU_MAX,
            value=IOU_DEFAULT,
            step=0.01,
        )
        run = st.button("Run detection", type="primary", use_container_width=True)

    if uploaded is None:
        with right:
            st.info("Your annotated image and detection summary will appear here.")
        return

    try:
        image = prepare_uploaded_image(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        return

    with right:
        st.image(image, caption="Uploaded image", use_container_width=True)

    if run:
        if not model_is_available(model_key):
            st.error(
                f"Missing model weights: `{MODEL_CONFIG[model_key]['path']}`. "
                "Add the checkpoint to the models folder and restart the app."
            )
            return

        with st.spinner(f"Running {MODEL_CONFIG[model_key]['label']}..."):
            try:
                result = run_single_detection(image, model_key, confidence, iou)
                summary = summarize_detections(result)
                annotated = render_detection_image(result)

                st.session_state["last_single"] = {
                    "image": annotated,
                    "summary": summary,
                    "model": model_key,
                    "filename": uploaded.name,
                    "speed": result.speed,
                }
                add_history(uploaded.name, MODEL_CONFIG[model_key]["label"], summary)
            except Exception as exc:
                st.exception(exc)
                return

    output = st.session_state.get("last_single")
    if output and output["filename"] == uploaded.name and output["model"] == model_key:
        st.divider()
        st.subheader("Detection result")
        result_col, stats_col = st.columns([1.35, 1], gap="large")
        with result_col:
            st.image(output["image"], caption="YOLO annotated output", use_container_width=True)
            st.download_button(
                "Download annotated image",
                data=output["image"],
                file_name=f"shipvision_{Path(uploaded.name).stem}.jpg",
                mime="image/jpeg",
            )
        with stats_col:
            summary = output["summary"]
            m1, m2 = st.columns(2)
            m1.metric("Ships detected", summary["total"])
            m2.metric("Ship categories", summary["unique_classes"])
            st.markdown("**Detected ships by class**")
            if summary["counts"]:
                st.dataframe(
                    [{"Ship class": k, "Count": v} for k, v in summary["counts"].items()],
                    hide_index=True,
                    use_container_width=True,
                )
                st.pyplot(render_class_chart(summary["counts"]), clear_figure=True)
            else:
                st.info("No ships were detected at the selected confidence threshold.")
            speed = output["speed"]
            st.caption(
                "Reported model timing — "
                f"inference: {speed.get('inference', 0):.2f} ms/image"
            )


def comparison_page():
    st.markdown('<div class="section-kicker">02 / Model benchmark</div>', unsafe_allow_html=True)
    st.header("Compare YOLO11s and YOLO11m")
    st.write("Run both checkpoints on the same image with identical thresholds.")

    uploaded = st.file_uploader(
        "Upload an image for comparison",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="compare_upload",
    )
    c1, c2 = st.columns(2)
    with c1:
        confidence = st.slider(
            "Confidence threshold",
            CONFIDENCE_MIN, CONFIDENCE_MAX, CONFIDENCE_DEFAULT, 0.01,
            key="compare_conf",
        )
    with c2:
        iou = st.slider(
            "NMS IoU threshold",
            IOU_MIN, IOU_MAX, IOU_DEFAULT, 0.01,
            key="compare_iou",
        )

    if uploaded is None:
        st.info("Upload an image to compare the two models.")
        return

    try:
        image = prepare_uploaded_image(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.image(image, caption="Input image", use_container_width=True)

    run = st.button("Compare models", type="primary", use_container_width=True)
    if run:
        missing = [key for key in MODEL_CONFIG if not model_is_available(key)]
        if missing:
            st.error("Missing model weights for: " + ", ".join(MODEL_CONFIG[k]["label"] for k in missing))
            return

        comparison = {}
        progress = st.progress(0, text="Preparing comparison...")
        try:
            for index, key in enumerate(MODEL_CONFIG):
                progress.progress(index / len(MODEL_CONFIG), text=f"Running {MODEL_CONFIG[key]['label']}...")
                model = cached_model(key)
                result = predict_image(model, image, confidence, iou, IMAGE_SIZE)
                comparison[key] = {
                    "image": render_detection_image(result),
                    "summary": summarize_detections(result),
                    "speed": result.speed,
                }
            progress.progress(1.0, text="Comparison complete.")
            st.session_state["last_comparison"] = {
                "filename": uploaded.name,
                "results": comparison,
            }
            for key, item in comparison.items():
                add_history(uploaded.name, MODEL_CONFIG[key]["label"], item["summary"])
        except Exception as exc:
            st.exception(exc)
            return

    stored = st.session_state.get("last_comparison")
    if stored and stored["filename"] == uploaded.name:
        st.divider()
        columns = st.columns(2, gap="large")
        for col, key in zip(columns, MODEL_CONFIG):
            item = stored["results"][key]
            with col:
                st.subheader(MODEL_CONFIG[key]["label"])
                st.image(item["image"], use_container_width=True)
                st.metric("Ships detected", item["summary"]["total"])
                st.metric("Inference time", f"{item['speed'].get('inference', 0):.2f} ms")
                if item["summary"]["counts"]:
                    st.dataframe(
                        [{"Ship class": k, "Count": v} for k, v in item["summary"]["counts"].items()],
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No ships detected.")


def analytics_page():
    st.markdown('<div class="section-kicker">03 / Session insights</div>', unsafe_allow_html=True)
    st.header("Detection analytics")
    st.write("A lightweight summary of the predictions made during this app session.")

    history = st.session_state.get("history", [])
    if not history:
        st.info("No detection history yet. Run an image detection or model comparison first.")
        return

    total_runs = len(history)
    total_detections = sum(item["detections"] for item in history)
    a, b, c = st.columns(3)
    a.metric("Prediction runs", total_runs)
    b.metric("Ships detected", total_detections)
    c.metric("Models used", len(set(item["model"] for item in history)))

    st.subheader("Recent predictions")
    st.dataframe(history, use_container_width=True, hide_index=True)

    if st.button("Clear session history"):
        st.session_state["history"] = []
        st.rerun()


def main():
    show_hero()
    show_model_status()

    with st.sidebar:
        st.markdown("## 🚢 ShipVision")
        st.caption("TWILIGHT MARITIME LAB")
        page = st.radio(
            "Navigation",
            ["Image Detection", "Model Comparison", "Analytics"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Available models**")
        for key, info in MODEL_CONFIG.items():
            status = "Ready" if model_is_available(key) else "Weights missing"
            st.caption(f"{info['label']} · {status}")
        st.divider()
        st.caption("YOLO11 · Multi-class ship detection")

    if page == "Image Detection":
        image_detection_page()
    elif page == "Model Comparison":
        comparison_page()
    else:
        analytics_page()

    st.divider()
    st.caption("ShipVision AI · Local inference · Model outputs are estimates, not maritime navigation advice.")


if __name__ == "__main__":
    main()
