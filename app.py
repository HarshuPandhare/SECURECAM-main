
import streamlit as st
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SIXRAY | SecureCam",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent

WEIGHTS = (
    PROJECT_DIR
    / "runs"
    / "detect"
    / "sixray_model"
    / "weights"
    / "best.pt"
)

RESULTS_CSV = (
    PROJECT_DIR
    / "runs"
    / "detect"
    / "sixray_model"
    / "results.csv"
)

DEFAULT_CONFIDENCE = 0.25


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        letter-spacing: 2px;
        color: #ffffff;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 15px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 700;
        color: #ffffff;
    }

    div[data-testid="stMetric"] {
        background-color: #171b24;
        padding: 15px;
        border: 1px solid #303744;
        border-radius: 8px;
    }

    div.stButton > button {
        width: 100%;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model(model_path):

    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {model_path}"
        )

    return YOLO(model_path)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ SIXRAY</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-POWERED SECURITY MONITORING AND OBJECT DETECTION SYSTEM'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("SIXRAY CONTROL PANEL")

st.sidebar.subheader("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=DEFAULT_CONFIDENCE,
    step=0.05
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("Model: YOLO")
st.sidebar.write("Task: Object Detection")
st.sidebar.write("Inference: CPU / Available Hardware")

if WEIGHTS.exists():
    st.sidebar.success("Model weights available")
else:
    st.sidebar.error("Model weights not found")


# ============================================================
# MAIN TABS
# ============================================================

detection_tab, metrics_tab, about_tab = st.tabs([
    "🔍 Image Detection",
    "📊 Training Metrics",
    "ℹ️ About"
])


# ============================================================
# IMAGE DETECTION
# ============================================================

with detection_tab:

    st.markdown(
        '<div class="section-title">Security Image Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload an image to identify objects supported by "
        "your trained YOLO detection model."
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Supported formats: JPG, JPEG, PNG, BMP and WEBP"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")
            original_rgb = np.array(image)

            st.subheader("Uploaded Image")

            st.image(
                original_rgb,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: "
                f"{image.width} × {image.height}"
            )

            run_detection = st.button(
                "🚀 Run Security Detection",
                type="primary",
                use_container_width=True
            )

            if run_detection:

                if not WEIGHTS.is_file():
                    st.error(
                        "YOLO model weights are missing. "
                        "Please upload best.pt to the configured model path."
                    )
                    st.stop()

                try:
                    with st.spinner(
                        "Loading model and analyzing image..."
                    ):

                        # Load cached YOLO model
                        model = load_model(str(WEIGHTS))

                        # Convert RGB image to OpenCV BGR
                        frame = cv2.cvtColor(
                            original_rgb,
                            cv2.COLOR_RGB2BGR
                        )

                        # Grayscale preprocessing
                        gray = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2GRAY
                        )

                        processed = cv2.cvtColor(
                            gray,
                            cv2.COLOR_GRAY2BGR
                        )

                        # YOLO inference
                        results = model(
                            processed,
                            conf=confidence,
                            verbose=False
                        )

                        result = results[0]

                        # Annotated image
                        annotated_bgr = result.plot()

                        annotated_rgb = cv2.cvtColor(
                            annotated_bgr,
                            cv2.COLOR_BGR2RGB
                        )

                    # ------------------------------------------------
                    # IMAGE COMPARISON
                    # ------------------------------------------------

                    st.divider()
                    st.subheader("Detection Visualization")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Original Image**")
                        st.image(
                            original_rgb,
                            use_container_width=True
                        )

                    with col2:
                        st.markdown("**Detected Objects**")
                        st.image(
                            annotated_rgb,
                            use_container_width=True
                        )

                    # ------------------------------------------------
                    # DETECTION DETAILS
                    # ------------------------------------------------

                    boxes = result.boxes

                    detections = []

                    if boxes is not None:

                        for box in boxes:

                            class_id = int(box.cls[0])
                            score = float(box.conf[0])

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0].tolist()
                            )

                            detections.append({
                                "Class": model.names[class_id],
                                "Confidence": round(score, 4),
                                "Bounding Box": (
                                    f"{x1}, {y1}, {x2}, {y2}"
                                )
                            })

                    total_objects = len(detections)

                    unique_classes = len(
                        set(
                            item["Class"]
                            for item in detections
                        )
                    )

                    average_confidence = (
                        np.mean([
                            item["Confidence"]
                            for item in detections
                        ])
                        if detections else 0
                    )

                    # ------------------------------------------------
                    # SUMMARY
                    # ------------------------------------------------

                    st.divider()
                    st.subheader("Detection Summary")

                    m1, m2, m3 = st.columns(3)

                    m1.metric(
                        "Total Objects",
                        total_objects
                    )

                    m2.metric(
                        "Unique Classes",
                        unique_classes
                    )

                    m3.metric(
                        "Average Confidence",
                        f"{average_confidence:.2%}"
                    )

                    # ------------------------------------------------
                    # DETECTION TABLE
                    # ------------------------------------------------

                    st.subheader("Detection Details")

                    if detections:

                        detection_df = pd.DataFrame(
                            detections
                        )

                        st.dataframe(
                            detection_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        # Download detection report
                        csv_data = detection_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "📥 Download Detection Report",
                            data=csv_data,
                            file_name="sixray_detection_report.csv",
                            mime="text/csv"
                        )

                    else:

                        st.info(
                            "No objects detected above the "
                            "selected confidence threshold."
                        )

                except Exception as error:

                    st.error(
                        f"Detection failed: {error}"
                    )

        except Exception as error:

            st.error(
                f"Unable to process uploaded image: {error}"
            )


# ============================================================
# TRAINING METRICS
# ============================================================

with metrics_tab:

    st.subheader("Model Training Performance")

    if not RESULTS_CSV.is_file():

        st.warning(
            "Training results.csv was not found. "
            "Upload the training metrics file to display results."
        )

    else:

        try:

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

            if not df.empty and available:

                st.markdown("### Performance Overview")

                cols = st.columns(len(available))

                for col, (column, label) in zip(
                    cols,
                    available
                ):

                    values = pd.to_numeric(
                        df[column],
                        errors="coerce"
                    ).dropna()

                    if not values.empty:

                        col.metric(
                            label,
                            f"{values.iloc[-1]:.4f}"
                        )

                st.divider()

                st.markdown("### Training Performance Graphs")

                for column, label in available:

                    values = pd.to_numeric(
                        df[column],
                        errors="coerce"
                    )

                    chart_df = pd.DataFrame({
                        "Epoch": range(1, len(values) + 1),
                        label: values
                    }).dropna()

                    if not chart_df.empty:

                        st.markdown(f"**{label}**")

                        st.line_chart(
                            chart_df.set_index("Epoch")
                        )

                st.divider()

                st.markdown("### Complete Training Data")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning(
                    "No valid training metrics were found."
                )

        except Exception as error:

            st.error(
                f"Unable to read training metrics: {error}"
            )


# ============================================================
# ABOUT
# ============================================================

with about_tab:

    st.subheader("About SIXRAY")

    st.write(
        """
        SIXRAY is an AI-powered security monitoring system
        built using computer vision and YOLO-based object detection.

        The application analyzes uploaded images and identifies
        objects belonging to the classes learned by the trained model.
        """
    )

    st.markdown("### Technologies Used")

    st.write(
        """
        - Python
        - Streamlit
        - OpenCV
        - NumPy
        - Pandas
        - Ultralytics YOLO
        """
    )

    st.markdown("### Model Configuration")

    st.write("Model architecture: YOLO")
    st.write("Confidence threshold: Adjustable")
    st.write("Input: Uploaded images")
    st.write("Output: Annotated images and detection reports")

st.divider()

st.caption(
    "SIXRAY | AI-Powered Security Monitoring System"
)
