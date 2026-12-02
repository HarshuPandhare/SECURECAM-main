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
# ANIMATED LIGHT GLASS THEME (single-file, no config needed)
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ============================================================
   TOKENS
   ============================================================ */
:root {
    color-scheme: light;

    --ink: #0f172a;
    --muted: #4b5a75;
    --accent: #2563eb;
    --accent-dark: #1d4ed8;
    --accent-deep: #1e3a8a;
    --accent-soft: rgba(37, 99, 235, 0.10);
    --ok: #16a34a;
    --danger: #b91c1c;

    --glass: rgba(255, 255, 255, 0.60);
    --glass-strong: rgba(255, 255, 255, 0.82);
    --glass-border: rgba(255, 255, 255, 0.90);
    --line: rgba(100, 116, 139, 0.30);

    --blur: blur(20px) saturate(170%);
    --shadow: 0 10px 34px rgba(30, 64, 140, 0.12);
    --shadow-hover: 0 16px 40px rgba(30, 64, 140, 0.20);
    --radius: 18px;
    --radius-sm: 12px;
}

/* ============================================================
   BASE
   ============================================================ */
html, body, .stApp {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
    color: var(--ink);
    color-scheme: light;
}

.stApp {
    background: linear-gradient(180deg, #f5f8fe 0%, #e6eefa 100%);
    position: relative;
}

/* Moving colour blobs behind the glass */
.stApp::before {
    content: "";
    position: fixed;
    inset: -25%;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(520px 520px at 18% 22%, rgba(96, 165, 250, 0.50), transparent 65%),
        radial-gradient(480px 480px at 82% 18%, rgba(167, 139, 250, 0.40), transparent 65%),
