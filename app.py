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
        radial-gradient(560px 560px at 70% 85%, rgba(56, 189, 248, 0.40), transparent 65%),
        radial-gradient(420px 420px at 15% 85%, rgba(129, 140, 248, 0.32), transparent 65%);
    animation: blob-drift 26s ease-in-out infinite alternate;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    position: relative;
    z-index: 1;
    background: transparent !important;
}

.block-container {
    max-width: 1400px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, h4 {
    color: var(--ink) !important;
    letter-spacing: -0.01em;
}

[data-testid="stMarkdownContainer"] {
    color: var(--ink);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

hr {
    border-color: var(--line) !important;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

header[data-testid="stHeader"] {
    background: transparent;
}

/* ============================================================
   KEYFRAMES
   ============================================================ */
@keyframes blob-drift {
    0%   { transform: translate3d(0, 0, 0) rotate(0deg) scale(1); }
    50%  { transform: translate3d(4%, -3%, 0) rotate(8deg) scale(1.08); }
    100% { transform: translate3d(-4%, 4%, 0) rotate(-6deg) scale(1.02); }
}

@keyframes rise-in {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}

@keyframes pop-in {
    from { opacity: 0; transform: scale(0.85) translateY(6px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}

@keyframes pulse-dot {
    0%   { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.55); }
    70%  { box-shadow: 0 0 0 9px rgba(22, 163, 74, 0); }
    100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
}

@keyframes accent-flow {
    0%   { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}

@keyframes btn-flow {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes scan-sweep {
    0%   { top: 6%;  opacity: 0; }
    10%  { opacity: 1; }
    90%  { opacity: 1; }
    100% { top: 92%; opacity: 0; }
}

@keyframes ring-expand {
    0%   { transform: scale(0.85); opacity: 0.55; }
    100% { transform: scale(1.5);  opacity: 0; }
}

@keyframes float-y {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-8px); }
}

@keyframes status-blink {
    0%, 100% { opacity: 1; }
    50%      { opacity: 0.55; }
}

/* ============================================================
   HEADER
   ============================================================ */
.top-header {
    position: relative;
    overflow: hidden;
    background: var(--glass);
    -webkit-backdrop-filter: var(--blur);
    backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 18px 26px;
    margin-bottom: 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    animation: rise-in 0.7s ease-out both;
}

/* Flowing accent line along the bottom of the header */
.top-header::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 3px;
    background: linear-gradient(90deg, #2563eb, #38bdf8, #8b5cf6, #2563eb);
    background-size: 200% 100%;
    animation: accent-flow 5s linear infinite;
}

.brand {
    color: var(--ink);
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 0.05em;
}

.brand-badge {
    background: var(--accent);
    color: #ffffff;
    font-size: 11px;
    font-weight: 700;
    padding: 5px 12px;
    margin-left: 12px;
    letter-spacing: 0.06em;
    border-radius: 999px;
    vertical-align: middle;
}

.header-note {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--muted);
    font-size: 13px;
    font-weight: 600;
}

.live-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--ok);
    animation: pulse-dot 2s infinite;
}

/* ============================================================
   HEADINGS
   ============================================================ */
.section-heading {
    color: var(--ink);
    font-size: 24px;
    font-weight: 800;
    margin-bottom: 4px;
    animation: rise-in 0.6s ease-out both;
}

.section-description {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 18px;
    animation: rise-in 0.6s 0.08s ease-out both;
}

.panel-heading {
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 14px;
    color: var(--ink);
}

/* ============================================================
   GLASS PANELS
   ============================================================ */
.panel,
.st-key-panel_left,
.st-key-panel_right {
    background: var(--glass);
    -webkit-backdrop-filter: var(--blur);
    backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 24px;
    animation: rise-in 0.7s 0.1s ease-out both;
}

.st-key-panel_right {
    animation-delay: 0.2s;
}

.panel {
    margin-bottom: 18px;
    line-height: 1.6;
}

.panel h3 {
    font-size: 16px;
    margin: 0 0 6px 0;
}

.panel p {
    color: var(--muted);
    margin: 0 0 16px 0;
}

.panel p:last-child {
    margin-bottom: 0;
}

/* ============================================================
   TABS
   ============================================================ */
div[data-baseweb="tab-list"] {
    background: var(--glass);
    -webkit-backdrop-filter: var(--blur);
    backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-radius: 999px;
    padding: 5px;
    gap: 4px;
    width: fit-content;
    max-width: 100%;
    margin-bottom: 18px;
    box-shadow: var(--shadow);
}

button[data-baseweb="tab"] {
    font-weight: 700;
    border-radius: 999px;
    padding: 6px 24px;
    height: auto;
    background: transparent;
    transition: background 0.25s ease, color 0.25s ease, transform 0.2s ease;
}

button[data-baseweb="tab"] p {
    color: var(--muted) !important;
    font-weight: 700;
}

button[data-baseweb="tab"]:hover {
    background: var(--accent-soft);
    transform: translateY(-1px);
}

button[data-baseweb="tab"]:hover p {
    color: var(--accent-dark) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #3b82f6, #1d4ed8);
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.30);
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: #ffffff !important;
}

div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* ============================================================
   FILE UPLOADER
   ============================================================ */
div[data-testid="stFileUploaderDropzone"] {
    background: var(--glass-strong) !important;
    border: 2px dashed rgba(37, 99, 235, 0.50) !important;
    border-radius: var(--radius-sm) !important;
    transition: border-color 0.25s ease, background 0.25s ease, transform 0.25s ease;
}

div[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent) !important;
    background: #ffffff !important;
    transform: translateY(-2px);
}

div[data-testid="stFileUploaderDropzone"],
div[data-testid="stFileUploaderDropzone"] span,
div[data-testid="stFileUploaderDropzone"] small,
div[data-testid="stFileUploaderDropzone"] div {
    color: var(--muted) !important;
}

/* "Browse files" button inside the uploader */
div[data-testid="stFileUploader"] button,
div[data-testid="stFileUploaderDropzone"] button {
    background: #ffffff !important;
    color: var(--ink) !important;
    border: 1px solid var(--accent) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 700 !important;
}

div[data-testid="stFileUploader"] button *,
div[data-testid="stFileUploaderDropzone"] button * {
    color: var(--ink) !important;
}

div[data-testid="stFileUploader"] button:hover,
div[data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--accent) !important;
}

div[data-testid="stFileUploader"] button:hover *,
div[data-testid="stFileUploaderDropzone"] button:hover * {
    color: #ffffff !important;
}

/* Uploaded file name row */
div[data-testid="stFileUploaderFile"],
div[data-testid="stFileUploaderFile"] * {
    color: var(--ink) !important;
}

/* ============================================================
   BUTTONS  (high-contrast in every state)
   ============================================================ */
.stButton > button,
.stDownloadButton > button {
    border-radius: var(--radius-sm) !important;
    font-weight: 700 !important;
    min-height: 46px;
    background: var(--glass-strong) !important;
    color: var(--ink) !important;
    border: 1px solid rgba(15, 23, 42, 0.35) !important;
    box-shadow: 0 2px 10px rgba(30, 64, 140, 0.08);
    transition: transform 0.2s ease, box-shadow 0.2s ease,
                background 0.2s ease, border-color 0.2s ease;
}

.stButton > button *,
.stDownloadButton > button * {
    color: var(--ink) !important;
    font-weight: 700 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #ffffff !important;
    border-color: var(--accent) !important;
    transform: translateY(-2px);
    box-shadow: var(--shadow-hover);
}

.stButton > button:hover *,
.stDownloadButton > button:hover * {
    color: var(--accent-dark) !important;
}

.stButton > button:active,
.stDownloadButton > button:active {
    transform: translateY(0) scale(0.99);
}

/* Primary: solid blue with white text, slowly flowing gradient */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(110deg, #1d4ed8, #3b82f6, #2563eb, #1e3a8a) !important;
    background-size: 300% 100% !important;
    animation: btn-flow 6s ease infinite;
    border: 1px solid var(--accent-deep) !important;
    box-shadow: 0 8px 22px rgba(37, 99, 235, 0.35);
}

.stButton > button[kind="primary"],
.stButton > button[kind="primary"] *,
.stButton > button[data-testid="stBaseButton-primary"],
.stButton > button[data-testid="stBaseButton-primary"] * {
    color: #ffffff !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    border-color: var(--accent-deep) !important;
    box-shadow: 0 14px 30px rgba(37, 99, 235, 0.45);
}

.stButton > button[kind="primary"]:hover *,
.stButton > button[data-testid="stBaseButton-primary"]:hover * {
    color: #ffffff !important;
}

/* Disabled: clearly readable grey, not faded white-on-white */
.stButton > button:disabled,
.stButton > button[kind="primary"]:disabled,
.stButton > button[data-testid="stBaseButton-primary"]:disabled {
    background: #dbe3f0 !important;
    background-size: 100% 100% !important;
    animation: none;
    border: 1px solid #b6c2d6 !important;
    box-shadow: none;
    cursor: not-allowed;
    transform: none;
}

.stButton > button:disabled,
.stButton > button:disabled * {
    color: #475569 !important;
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
    outline: 3px solid rgba(37, 99, 235, 0.50) !important;
    outline-offset: 2px;
}

/* ============================================================
   SLIDER
   ============================================================ */
div[data-testid="stSlider"] [role="slider"] {
    background-color: var(--accent) !important;
    box-shadow: 0 0 0 5px var(--accent-soft);
    transition: box-shadow 0.2s ease;
}

div[data-testid="stSlider"] [role="slider"]:hover {
    box-shadow: 0 0 0 8px var(--accent-soft);
}

div[data-testid="stSliderThumbValue"],
div[data-testid="stSliderThumbValue"] *,
div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] {
    color: var(--accent-dark) !important;
    font-weight: 700;
}

/* ============================================================
   METRIC CARDS
   ============================================================ */
div[data-testid="stMetric"] {
    background: var(--glass);
    -webkit-backdrop-filter: var(--blur);
    backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-top: 3px solid var(--accent);
    border-radius: var(--radius-sm);
    box-shadow: var(--shadow);
    padding: 16px 18px;
    animation: pop-in 0.5s ease-out both;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow-hover);
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] * {
    color: var(--muted) !important;
    font-size: 12px;
    font-weight: 700;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: var(--accent-dark) !important;
    font-weight: 800;
}

/* ============================================================
   IMAGES, TABLES, CHARTS
   ============================================================ */
div[data-testid="stImage"] img {
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-sm);
    box-shadow: var(--shadow);
    animation: pop-in 0.6s ease-out both;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-sm);
    overflow: hidden;
    background: var(--glass-strong);
}

div[data-testid="stVegaLiteChart"],
div[data-testid="stArrowVegaLiteChart"] {
    background: var(--glass);
    -webkit-backdrop-filter: var(--blur);
    backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-sm);
    padding: 12px;
    box-shadow: var(--shadow);
    animation: rise-in 0.6s ease-out both;
}

/* ============================================================
   SHARP OBJECT WARNING
   ============================================================ */
.sharp-object-alert {
    display: flex;
    align-items: center;
    gap: 13px;
    width: 100%;
    box-sizing: border-box;
    padding: 15px 18px;
    margin: 4px 0 18px 0;
    background: linear-gradient(110deg, #fff1f2, #ffe4e6);
    border: 1px solid #fda4af;
    border-left: 5px solid #dc2626;
    border-radius: var(--radius-sm);
    box-shadow: 0 7px 20px rgba(185, 28, 28, 0.10);
    color: #991b1b;
    animation: rise-in 0.4s ease-out both;
}

.sharp-alert-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 38px;
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: #dc2626;
    color: #ffffff;
    font-size: 21px;
    font-weight: 800;
}

.sharp-alert-title {
    color: #991b1b;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 3px;
}

.sharp-alert-detail {
    color: #7f1d1d;
    font-size: 12px;
    line-height: 1.5;
}

/* ============================================================
   ALERTS
   ============================================================ */
div[data-testid="stAlert"] {
    background: var(--glass-strong);
    -webkit-backdrop-filter: var(--blur);
    backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-sm);
    animation: rise-in 0.4s ease-out both;
}

div[data-testid="stAlert"] * {
    color: var(--ink) !important;
}

/* ============================================================
   STATUS PILLS
   ============================================================ */
.status {
    display: inline-block;
    padding: 6px 15px;
    margin: 6px 0 14px 0;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    border: 1px solid;
    border-radius: 999px;
}

.status-idle {
    background: rgba(255, 255, 255, 0.85);
    color: var(--muted);
    border-color: var(--line);
    animation: status-blink 2.4s ease-in-out infinite;
}

.status-running {
    background: var(--accent-soft);
    color: var(--accent-dark);
    border-color: var(--accent);
    animation: status-blink 1s ease-in-out infinite;
}

.status-done {
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
    animation: pop-in 0.4s ease-out both;
}

.status-error {
    background: rgba(255, 255, 255, 0.85);
    color: var(--danger);
    border-color: var(--danger);
}

/* ============================================================
   EMPTY RESULT STATE  (animated scanner)
   ============================================================ */
.empty-state {
    background: var(--glass-strong);
    border: 1px dashed rgba(37, 99, 235, 0.40);
    border-radius: var(--radius);
    min-height: 380px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    color: var(--muted);
    text-align: center;
    padding: 30px;
}

.empty-state h3 {
    color: var(--ink) !important;
    margin: 26px 0 6px 0;
    font-size: 18px;
}

.empty-state p {
    color: var(--muted);
    margin: 0;
    line-height: 1.6;
}

.scanner {
    position: relative;
    width: 150px;
    height: 110px;
    animation: float-y 4s ease-in-out infinite;
}

.scanner-box {
    position: absolute;
    inset: 0;
    border-radius: 14px;
    border: 2px solid var(--accent);
    background: rgba(37, 99, 235, 0.06);
    overflow: hidden;
}

.scanner-line {
    position: absolute;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent, #2563eb, transparent);
    box-shadow: 0 0 14px 3px rgba(37, 99, 235, 0.55);
    animation: scan-sweep 2.6s ease-in-out infinite;
}

.scanner-ring {
    position: absolute;
    inset: 0;
    border-radius: 14px;
    border: 2px solid var(--accent);
    animation: ring-expand 2.6s ease-out infinite;
}

.scanner-ring.second {
    animation-delay: 1.3s;
}

/* ============================================================
   DETECTION CHIPS
   ============================================================ */
.det-chip {
    display: inline-block;
    padding: 7px 14px;
    margin: 4px 6px 4px 0;
    background: var(--accent-soft);
    border: 1px solid rgba(37, 99, 235, 0.55);
    color: var(--accent-dark);
    font-size: 12px;
    font-weight: 700;
    border-radius: 999px;
    animation: pop-in 0.45s ease-out both;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.det-chip:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 18px rgba(30, 64, 140, 0.20);
}

.det-chip:nth-of-type(2) { animation-delay: 0.05s; }
.det-chip:nth-of-type(3) { animation-delay: 0.10s; }
.det-chip:nth-of-type(4) { animation-delay: 0.15s; }
.det-chip:nth-of-type(5) { animation-delay: 0.20s; }
.det-chip:nth-of-type(6) { animation-delay: 0.25s; }
.det-chip:nth-of-type(7) { animation-delay: 0.30s; }
.det-chip:nth-of-type(8) { animation-delay: 0.35s; }

.det-chip.gun {
    background: #0f172a;
    color: #ffffff;
    border-color: #0f172a;
}

.det-chip.knife {
    background: #1e3a8a;
    color: #ffffff;
    border-color: #1e3a8a;
}

.det-chip.pliers {
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
}

.det-chip.scissors {
    background: rgba(255, 255, 255, 0.9);
    color: var(--accent-dark);
    border-color: var(--accent);
}

.det-chip.wrench {
    background: rgba(255, 255, 255, 0.9);
    color: var(--ink);
    border-color: var(--ink);
}

/* ============================================================
   FOOTER
   ============================================================ */
.footer {
    text-align: center;
    padding: 20px;
    border-top: 1px solid var(--line);
    color: var(--muted);
    font-size: 12px;
    margin-top: 35px;
    line-height: 1.7;
}

/* ============================================================
   RESPONSIVE
   ============================================================ */
@media (max-width: 768px) {
    .block-container {
        padding-left: 12px;
        padding-right: 12px;
    }

    .brand {
        font-size: 18px;
    }

    .panel,
    .st-key-panel_left,
    .st-key-panel_right {
        padding: 14px;
    }

    .top-header {
        padding: 14px 16px;
    }

    .empty-state {
        min-height: 300px;
    }
}

/* ============================================================
   REDUCED MOTION
   ============================================================ */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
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
        <span class="brand">SECURE CAM</span>
        <span class="brand-badge">SIXRAY V3</span>
    </div>
    <div class="header-note">
        <span class="live-dot"></span>
        Scanner online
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

        with st.container(key="panel_left"):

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
                "SCAN IMAGE",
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

        with st.container(key="panel_right"):

            st.markdown(
                '<div class="panel-heading">DETECTION RESULT</div>',
                unsafe_allow_html=True
            )

            detection_data = st.session_state.detection_result

            # Show a prominent warning whenever the model detects a knife.
            if detection_data is not None:

                detections = detection_data["detections"]

                knife_detections = [
                    detection
                    for detection in detections
                    if "knife" in str(detection["Class"]).strip().lower()
                ]

                if knife_detections:

                    knife_count = len(knife_detections)
                    highest_knife_confidence = max(
                        detection["Confidence"]
                        for detection in knife_detections
                    )

                    st.markdown(
                        f"""
                        <div class="sharp-object-alert" role="alert">
                            <div class="sharp-alert-icon">!</div>
                            <div>
                                <div class="sharp-alert-title">
                                    SHARP OBJECT DETECTED
                                </div>
                                <div class="sharp-alert-detail">
                                    Knife detected in the X-ray image ·
                                    {knife_count} detection(s) ·
                                    Highest confidence: {highest_knife_confidence:.0%}
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            if detection_data is None:

                st.markdown(
                    """
                    <div class="empty-state">
                        <div class="scanner">
                            <div class="scanner-ring"></div>
                            <div class="scanner-ring second"></div>
                            <div class="scanner-box">
                                <div class="scanner-line"></div>
                            </div>
                        </div>
                        <h3>Awaiting Image Analysis</h3>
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
                            color=["#2563eb", "#334155"]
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
                            color=["#2563eb"]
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
                            color=["#2563eb", "#334155"]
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
                            color=["#2563eb", "#334155"]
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
        <h3>Technologies</h3>
        <p>
            Python · Streamlit · OpenCV · NumPy · Pandas · Ultralytics YOLO
        </p>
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
    <br>
    Powered by YOLO and Computer Vision
</div>
""", unsafe_allow_html=True)
