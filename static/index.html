
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import hashlib

from pathlib import Path
from PIL import Image
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SECURE CAM | SixRay",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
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

DEFAULT_CONFIDENCE = 0.25


# ============================================================
# LIGHT UI THEME - BASED ON YOUR HTML DESIGN
# ============================================================

st.markdown("""
<style>

/* Global */
:root {
    --bg: #f3f6fb;
    --white: #ffffff;
    --bg-light: #eaf0fa;
    --border: #c9d3e3;
    --blue: #1d4ed8;
    --text: #0a0a0a;
    --muted: #55627a;
}

.stApp {
    background: #f3f6fb;
    color: #0a0a0a;
    font-family: Inter, sans-serif;
}

.block-container {
    max-width: 1400px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}

/* Hide Streamlit default decoration */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Header */
.top-header {
    background: #0a0a0a;
    border-bottom: 3px solid #1d4ed8;
    padding: 17px 25px;
    margin-bottom: 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.brand {
    color: #ffffff;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: 1px;
}

.brand-badge {
    background: #1d4ed8;
    color: white;
    font-size: 10px;
    padding: 5px 10px;
    margin-left: 10px;
    letter-spacing: 1px;
}

/* Headings */
.section-heading {
    color: #0a0a0a;
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-description {
    color: #55627a;
    font-size: 13px;
    margin-bottom: 20px;
}

h1, h2, h3 {
    color: #0a0a0a !important;
}

/* Panels */
.panel {
    background: #ffffff;
    border: 1px solid #c9d3e3;
    padding: 20px;
    margin-bottom: 18px;
}

.panel-heading {
    font-size: 15px;
    font-weight: 750;
    margin-bottom: 14px;
    color: #0a0a0a;
}

/* Upload area */
div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 2px dashed #c9d3e3;
    padding: 15px;
}

div[data-testid="stFileUploader"]:hover {
    border-color: #1d4ed8;
}

/* Buttons */
.stButton > button {
    border-radius: 2px !important;
    font-weight: 700 !important;
    min-height: 43px;
    transition: 0.2s;
}

.stButton > button[kind="primary"] {
    background: #1d4ed8 !important;
    border: 1px solid #1d4ed8 !important;
    color: #ffffff !important;
}

.stButton > button[kind="primary"]:hover {
    background: #0a0a0a !important;
    border-color: #0a0a0a !important;
}

.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    color: #0a0a0a !important;
    border: 1px solid #0a0a0a !important;
}

/* Slider */
.stSlider [data-baseweb="slider"] div {
    background-color: #1d4ed8;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #c9d3e3;
    border-top: 3px solid #1d4ed8;
    border-radius: 3px;
    padding: 19px;
}

div[data-testid="stMetricLabel"] {
    color: #55627a !important;
    font-size: 12px;
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: #1d4ed8 !important;
    font-weight: 800;
}

/* Images */
div[data-testid="stImage"] img {
    border: 1px solid #c9d3e3;
}

/* Tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #c9d3e3;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 700;
    color: #55627a;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #1d4ed8 !important;
}

div[data-baseweb="tab-highlight"] {
    background-color: #1d4ed8 !important;
}

/* Status */
.status {
    display: inline-block;
    padding: 6px 13px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    border: 1px solid;
}

.status-idle {
    background: white;
    color: #55627a;
    border-color: #c9d3e3;
}

.status-running {
    background: #e6eeff;
    color: #1d4ed8;
    border-color: #1d4ed8;
}

.status-done {
    background: #1d4ed8;
    color: white;
    border-color: #1d4ed8;
}

.status-error {
    background: white;
    color: #b91c1c;
    border-color: #b91c1c;
}

/* Detection chips */
.det-chip {
    display: inline-block;
    padding: 7px 12px;
    margin: 4px;
    background: #e6eeff;
    border: 1px solid #1d4ed8;
    color: #1d4ed8;
    font-size: 12px;
    font-weight: 700;
}

.det-chip.gun {
    background: #0a0a0a;
    color: white;
    border-color: #0a0a0a;
}

.det-chip.knife {
    background: #1e3a8a;
    color: white;
    border-color: #1e3a8a;
}

.det-chip.pliers {
    background: #1d4ed8;
    color: white;
}

.det-chip.scissors {
    background: #e6eeff;
    color: #1d4ed8;
}

.det-chip.wrench {
    background: white;
    color: #0a0a0a;
    border-color: #0a0a0a;
}

/* Footer */
.footer {
    text-align: center;
    padding: 22px;
    border-top: 1px solid #c9d3e3;
    color: #55627a;
    font-size: 12px;
    margin-top: 35px;
}

/* Responsive */
@media (max-width: 768px) {
    .block-container {
        padding-left: 12px;
        padding-right: 12px;
    }

    .brand {
        font-size: 19px;
    }

    .panel {
        padding: 13px;
    }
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
            f"Model weights not found: {model_path}"
        )

    return YOLO(model_path)


# ============================================================
# SESSION STATE
# ============================================================

if "detection_result" not in st.session_state:
    st.session_state.detection_result = None

if "uploaded_hash" not in st.session_state:
    st.session_state.uploaded_hash = None


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="top-header">
    <div>
        <span class="brand">🛡 SECURE CAM</span>
        <span class="brand-badge">SIXRAY V3</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# NAVIGATION
# ============================================================

detect_tab, metrics_tab, about_tab = st.tabs([
    "DETECT",
    "METRICS",
    "ABOUT"
])


# ============================================================
# DETECTION TAB
# ============================================================

with detect_tab:

    st.markdown(
        '<div class="section-heading">Security Scanner</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Upload an X-ray image to identify objects using the trained YOLO model.'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(
        [0.85, 1.5],
        gap="large"
    )

    # --------------------------------------------------------
    # LEFT PANEL - UPLOAD AND SETTINGS
    # --------------------------------------------------------

    with left:

        st.markdown(
            '<div class="panel-heading">UPLOAD IMAGE</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Drop an X-ray image or browse",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported formats: JPG, PNG, BMP and WEBP",
            key="image_upload"
        )

        if uploaded_file is not None:

            file_bytes = uploaded_file.getvalue()

            current_hash = hashlib.md5(file_bytes).hexdigest()

            if current_hash != st.session_state.uploaded_hash:

                st.session_state.uploaded_hash = current_hash
                st.session_state.detection_result = None

            try:

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                original_rgb = np.array(image)

                st.markdown("**Image Preview**")

                st.image(
                    original_rgb,
                    use_container_width=True
                )

                st.caption(
                    f"{image.width} × {image.height} pixels"
                )

            except Exception as error:

                st.error(f"Invalid image: {error}")
                original_rgb = None

        else:
            original_rgb = None
            st.session_state.detection_result = None
            st.session_state.uploaded_hash = None

        st.divider()

        st.markdown("**CONFIDENCE THRESHOLD**")

        confidence = st.slider(
            "Confidence",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_CONFIDENCE,
            step=0.05,
            label_visibility="collapsed"
        )

        st.caption(
            f"Current threshold: {confidence:.2f}"
        )

        scan_button = st.button(
            "⌕  SCAN IMAGE",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None or original_rgb is None
        )

        clear_button = st.button(
            "CLEAR",
            use_container_width=True
        )

        if clear_button:

            st.session_state.detection_result = None
            st.session_state.uploaded_hash = None

            st.rerun()

    # --------------------------------------------------------
    # DETECTION PROCESSING
    # --------------------------------------------------------

    if scan_button and original_rgb is not None:

        if not WEIGHTS.is_file():

            st.error(
                f"Model weights not found at: {WEIGHTS}"
            )

        else:

            try:

                with st.spinner(
                    "Loading model and scanning image..."
                ):

                    model = load_model(str(WEIGHTS))

                    # RGB to BGR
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

                    # Extract detections
                    detections = []

                    if result.boxes is not None:

                        for box in result.boxes:

                            class_id = int(box.cls[0])

                            score = float(box.conf[0])

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0].tolist()
                            )

                            detections.append({

                                "Class": model.names[class_id],

                                "Confidence": round(
                                    score, 4
                                ),

                                "Bounding Box": [
                                    x1, y1, x2, y2
                                ]
                            })

                    st.session_state.detection_result = {

                        "image": annotated_rgb,

                        "detections": detections,

                        "confidence": confidence

                    }

            except Exception as error:

                st.error(
                    f"Detection failed: {error}"
                )

    # --------------------------------------------------------
    # RIGHT PANEL - RESULTS
    # --------------------------------------------------------

    with right:

        st.markdown(
            '<div class="panel-heading">DETECTION RESULT</div>',
            unsafe_allow_html=True
        )

        detection_data = st.session_state.detection_result

        if detection_data is None:

            st.markdown(
                """
                <div style="
                    background:#0a0a0a;
                    min-height:400px;
                    display:flex;
                    flex-direction:column;
                    justify-content:center;
                    align-items:center;
                    color:#aab4c8;
                    text-align:center;
                    padding:30px;
                ">
                    <div style="font-size:55px;">▧</div>
                    <h3 style="color:white !important;">
                        Awaiting Image Analysis
                    </h3>
                    <p>
                        Upload an image and click<br>
                        <b>SCAN IMAGE</b> to detect objects.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                '<span class="status status-idle">IDLE</span>',
                unsafe_allow_html=True
            )

        else:

            detections = detection_data["detections"]

            annotated_rgb = detection_data["image"]

            st.markdown(
                '<span class="status status-done">'
                'SCAN COMPLETED'
                '</span>',
                unsafe_allow_html=True
            )

            st.image(
                annotated_rgb,
                use_container_width=True
            )

            st.divider()

            total = len(detections)

            unique_classes = len(
                set(d["Class"] for d in detections)
            )

            avg_conf = (
                np.mean([
                    d["Confidence"] for d in detections
                ])
                if detections else 0
            )

            st.markdown("**DETECTION SUMMARY**")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Detected",
                total
            )

            c2.metric(
                "Unique Classes",
                unique_classes
            )

            c3.metric(
                "Avg Confidence",
                f"{avg_conf:.1%}"
            )

            st.divider()

            st.markdown("**DETECTED OBJECTS**")

            if detections:

                chips = ""

                for detection in detections:

                    class_name = detection["Class"]

                    css_class = class_name.lower()

                    score = detection["Confidence"]

                    chips += (
                        f'<span class="det-chip {css_class}">'
                        f'{class_name} '
                        f'<small>{score:.0%}</small>'
                        f'</span>'
                    )

                st.markdown(
                    chips,
                    unsafe_allow_html=True
                )

                st.dataframe(
                    pd.DataFrame(detections),
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = pd.DataFrame(
                    detections
                ).to_csv(index=False).encode("utf-8")

                st.download_button(
                    "DOWNLOAD DETECTION REPORT",
                    data=csv_data,
                    file_name="sixray_detection_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.info(
                    "No objects detected above the selected confidence threshold."
                )

            # Download annotated image
            image_download = Image.fromarray(
                annotated_rgb
            )

            import io

            image_buffer = io.BytesIO()

            image_download.save(
                image_buffer,
                format="JPEG"
            )

            st.download_button(
                "DOWNLOAD ANNOTATED IMAGE",
                data=image_buffer.getvalue(),
                file_name="sixray_result.jpg",
                mime="image/jpeg",
                use_container_width=True
            )


# ============================================================
# METRICS TAB
# ============================================================

with metrics_tab:

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Training performance and evaluation metrics from the YOLO training run.'
        '</div>',
        unsafe_allow_html=True
    )

    if not RESULTS_CSV.is_file():

        st.warning(
            "Training results.csv was not found."
        )

    else:

        try:

            df = pd.read_csv(
                RESULTS_CSV
            )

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

            if df.empty:

                st.warning(
                    "Training metrics file is empty."
                )

            elif available:

                # ------------------------------------------------
                # METRIC CARDS
                # ------------------------------------------------

                st.markdown("**MODEL EVALUATION**")

                metric_values = {}

                for column, label in available:

                    values = pd.to_numeric(
                        df[column],
                        errors="coerce"
                    ).dropna()

                    if not values.empty:

                        if label in ["mAP50", "mAP50-95"]:
                            metric_values[label] = values.max()
                        else:
                            metric_values[label] = values.iloc[-1]

                cards = st.columns(4)

                card_names = [
                    "mAP50",
                    "mAP50-95",
                    "Precision",
                    "Recall"
                ]

                card_descriptions = [
                    "Best mAP @ IoU 0.5",
                    "Best COCO-style mAP",
                    "Final precision",
                    "Final recall"
                ]

                for i, name in enumerate(card_names):

                    value = metric_values.get(name)

                    with cards[i]:

                        if value is not None:

                            st.metric(
                                name,
                                f"{value:.2%}"
                            )

                        else:

                            st.metric(
                                name,
                                "N/A"
                            )

                        st.caption(
                            card_descriptions[i]
                        )

                st.divider()

                # ------------------------------------------------
                # CHART DATA
                # ------------------------------------------------

                st.markdown("**TRAINING PERFORMANCE GRAPHS**")

                chart_col1, chart_col2 = st.columns(2)

                if "metrics/mAP50(B)" in df.columns:

                    with chart_col1:

                        st.markdown("**mAP50 OVER EPOCHS**")

                        map_df = pd.DataFrame({

                            "mAP50": pd.to_numeric(
                                df["metrics/mAP50(B)"],
                                errors="coerce"
                            ).values,

                            "mAP50-95": pd.to_numeric(
                                df["metrics/mAP50-95(B)"],
                                errors="coerce"
                            ).values
                            if "metrics/mAP50-95(B)" in df.columns
                            else np.nan

                        })

                        map_df.index = range(
                            1, len(map_df) + 1
                        )

                        st.line_chart(
                            map_df,
                            color=["#1d4ed8", "#0a0a0a"]
                        )

                if "val/box_loss" in df.columns:

                    with chart_col2:

                        st.markdown("**BOX LOSS OVER EPOCHS**")

                        loss_df = pd.DataFrame({

                            "Validation Loss": pd.to_numeric(
                                df["val/box_loss"],
                                errors="coerce"
                            ).values

                        })

                        loss_df.index = range(
                            1, len(loss_df) + 1
                        )

                        st.line_chart(
                            loss_df,
                            color=["#1d4ed8"]
                        )

                # ------------------------------------------------
                # PRECISION AND RECALL
                # ------------------------------------------------

                chart_col3, chart_col4 = st.columns(2)

                if (
                    "metrics/precision(B)" in df.columns
                    and "metrics/recall(B)" in df.columns
                ):

                    with chart_col3:

                        st.markdown("**PRECISION & RECALL**")

                        pr_df = pd.DataFrame({

                            "Precision": pd.to_numeric(
                                df["metrics/precision(B)"],
                                errors="coerce"
                            ).values,

                            "Recall": pd.to_numeric(
                                df["metrics/recall(B)"],
                                errors="coerce"
                            ).values

                        })

                        pr_df.index = range(
                            1, len(pr_df) + 1
                        )

                        st.line_chart(
                            pr_df,
                            color=["#1d4ed8", "#0a0a0a"]
                        )

                # ------------------------------------------------
                # TRAINING VS VALIDATION LOSS
                # ------------------------------------------------

                if (
                    "train/box_loss" in df.columns
                    and "val/box_loss" in df.columns
                ):

                    with chart_col4:

                        st.markdown("**TRAINING VS VALIDATION LOSS**")

                        tv_df = pd.DataFrame({

                            "Training Loss": pd.to_numeric(
                                df["train/box_loss"],
                                errors="coerce"
                            ).values,

                            "Validation Loss": pd.to_numeric(
                                df["val/box_loss"],
                                errors="coerce"
                            ).values

                        })

                        tv_df.index = range(
                            1, len(tv_df) + 1
                        )

                        st.line_chart(
                            tv_df,
                            color=["#1d4ed8", "#0a0a0a"]
                        )

                st.divider()

                st.markdown("**COMPLETE TRAINING DATA**")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning(
                    "Required evaluation columns were not found in results.csv."
                )

        except Exception as error:

            st.error(
                f"Could not read training metrics: {error}"
            )


# ============================================================
# ABOUT TAB
# ============================================================

with about_tab:

    st.markdown(
        '<div class="section-heading">About SECURE CAM</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'SIXRAY V3 - AI-powered security object detection system.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">
        <h3>System Overview</h3>
        <p>
            SECURE CAM is an AI-powered security monitoring system
            using computer vision and a trained YOLO object detection model.
        </p>
        <br>
        <h3>Technologies</h3>
        <p>
            Python · Streamlit · OpenCV · NumPy · Pandas · Ultralytics YOLO
        </p>
        <br>
        <h3>Capabilities</h3>
        <p>
            • Image-based object detection<br>
            • Confidence threshold adjustment<br>
            • Bounding box visualization<br>
            • Detection report generation<br>
            • Model training performance visualization
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    <b>SECURE CAM</b> · SIXRAY V3 · AI-POWERED SECURITY MONITORING
    <br><br>
    Powered by YOLO and Computer Vision
</div>
""", unsafe_allow_html=True)
