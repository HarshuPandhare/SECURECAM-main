
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# Configuration
st.set_page_config(
    page_title="SixRay - SecureCam",
    page_icon="🛡️",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent

WEIGHTS = (
    PROJECT_DIR / "runs" / "detect" /
    "sixray_model" / "weights" / "best.pt"
)

RESULTS_CSV = (
    PROJECT_DIR / "runs" / "detect" /
    "sixray_model" / "results.csv"
)

CONFIDENCE = 0.25

# Load YOLO model once
@st.cache_resource
def load_model():
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"Model not found: {WEIGHTS}"
        )
    return YOLO(str(WEIGHTS))

# Header
st.title("🛡️ SIXRAY")
st.subheader("AI-Powered Security Detection System")

st.write(
    "Upload an image to detect weapons and other "
    "objects supported by your trained YOLO model."
)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Sidebar
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.05, 0.95, CONFIDENCE, 0.05
)

# Image upload
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    frame = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(frame, use_container_width=True)

    if st.button("Run Detection", type="primary"):

        # Original application used grayscale preprocessing
        gray = cv2.cvtColor(
            frame, cv2.COLOR_RGB2GRAY
        )

        processed = cv2.cvtColor(
            gray, cv2.COLOR_GRAY2RGB
        )

        with st.spinner("Running YOLO detection..."):
            results = model(
                processed,
                conf=confidence,
                verbose=False
            )

        detections = []
        annotated = processed.copy()

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                label = model.names[cls_id]

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    f"{label} {conf:.0%}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                detections.append({
                    "Class": label,
                    "Confidence": round(conf, 4),
                    "Bounding Box": [x1, y1, x2, y2]
                })

        with col2:
            st.subheader("Detection Results")
            st.image(
                annotated,
                use_container_width=True
            )

        st.divider()

        st.subheader("Detection Summary")

        m1, m2 = st.columns(2)

        m1.metric("Total Objects Detected", len(detections))
        m2.metric(
            "Unique Classes",
            len(set(d["Class"] for d in detections))
        )

        if detections:
            st.dataframe(
                pd.DataFrame(detections),
                use_container_width=True
            )
        else:
            st.info("No objects detected.")

# Training Metrics
st.divider()
st.header("Model Training Metrics")

if RESULTS_CSV.exists():

    df = pd.read_csv(RESULTS_CSV)
    df.columns = df.columns.str.strip()

    metrics = [
        ("metrics/mAP50(B)", "mAP50"),
        ("metrics/mAP50-95(B)", "mAP50-95"),
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall")
    ]

    available = [
        (column, label)
        for column, label in metrics
        if column in df.columns
    ]

    if available:
        cols = st.columns(len(available))

        for col, (column, label) in zip(cols, available):
            col.metric(
                label,
                f"{df[column].iloc[-1]:.4f}"
            )

        for column, label in available:
            st.line_chart(
                df[column].reset_index(drop=True),
                x_label="Epoch",
                y_label=label
            )
else:
    st.info("Training metrics file not found.")
