"""Streamlit interface for the SECURECAM YOLO detector."""

import csv
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
WEIGHTS = PROJECT_DIR / "runs" / "detect" / "sixray_model" / "weights" / "best.pt"
RESULTS_CSV = PROJECT_DIR / "runs" / "detect" / "sixray_model" / "results.csv"

st.set_page_config(page_title="SECURECAM", page_icon="📷", layout="wide")
st.title("SECURECAM")
st.caption("Upload an image to detect objects with the trained YOLO model.")


@st.cache_resource
def load_model():
    return YOLO(str(WEIGHTS))


detect_tab, metrics_tab = st.tabs(["Image detection", "Training metrics"])

with detect_tab:
    if not WEIGHTS.is_file():
        st.error(f"Model weights not found: {WEIGHTS}")
        st.info("Add the trained best.pt file at the path above and commit it to GitHub.")
    else:
        confidence = st.sidebar.slider(
            "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
        )
        uploaded_file = st.file_uploader(
            "Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"]
        )

        if uploaded_file is not None:
            image_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

            if frame is None:
                st.error("Could not decode this image. Try another image file.")
            else:
                original_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                model_input = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                with st.spinner("Running object detection..."):
                    model = load_model()
                    result = model(model_input, conf=confidence, verbose=False)[0]

                annotated_rgb = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
                image_column, result_column = st.columns(2)
                with image_column:
                    st.subheader("Original image")
                    st.image(original_rgb, width="stretch")
                with result_column:
                    st.subheader("Detection results")
                    st.image(annotated_rgb, width="stretch")

                boxes = result.boxes
                detection_count = len(boxes) if boxes is not None else 0
                st.metric("Objects detected", detection_count)

                if detection_count:
                    detections = []
                    for box in boxes:
                        class_id = int(box.cls[0])
                        detections.append(
                            {
                                "Class": model.names[class_id],
                                "Confidence": round(float(box.conf[0]), 4),
                                "Bounding box (x1, y1, x2, y2)": [
                                    int(value) for value in box.xyxy[0]
                                ],
                            }
                        )
                    st.dataframe(detections, hide_index=True, width="stretch")
                else:
                    st.info("No objects were detected above the selected confidence threshold.")

with metrics_tab:
    if not RESULTS_CSV.is_file():
        st.warning(f"Training metrics file not found: {RESULTS_CSV}")
    else:
        with RESULTS_CSV.open(newline="", encoding="utf-8") as metrics_file:
            reader = csv.DictReader(metrics_file)
            rows = []
            for row in reader:
                try:
                    rows.append(
                        {
                            "Epoch": int(float(row["epoch"])),
                            "mAP50": float(row["metrics/mAP50(B)"]),
                            "mAP50-95": float(row["metrics/mAP50-95(B)"]),
                            "Precision": float(row["metrics/precision(B)"]),
                            "Recall": float(row["metrics/recall(B)"]),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    continue

        if rows:
            latest = rows[-1]
            metric_columns = st.columns(4)
            metric_columns[0].metric("Best mAP50", f"{max(row['mAP50'] for row in rows):.3f}")
            metric_columns[1].metric(
                "Best mAP50-95", f"{max(row['mAP50-95'] for row in rows):.3f}"
            )
            metric_columns[2].metric("Final precision", f"{latest['Precision']:.3f}")
            metric_columns[3].metric("Final recall", f"{latest['Recall']:.3f}")
            st.line_chart(
                {
                    "mAP50": [row["mAP50"] for row in rows],
                    "mAP50-95": [row["mAP50-95"] for row in rows],
                }
            )
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.warning("No valid training metrics were found in results.csv.")
