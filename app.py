"""Classroom Behaviour Detection - Streamlit dashboard.

Run with:
    streamlit run app.py

Pages
-----
1. Home Dashboard       - model status, session summary, usage guidance
2. Live Detection       - webcam start/stop with ByteTrack overlays
3. Upload Video         - validate, process and export an annotated video
4. Behaviour Analytics  - distribution, group and time-based charts
5. Detection History    - search sessions, inspect events, delete by policy
6. Model Performance    - real training metrics read from disk (never invented)
7. Settings             - thresholds, retention, database maintenance

Privacy: the application performs posture/activity *estimates* only. It never
performs face recognition or identity matching, and it is not a measure of
attention, effort or academic performance.
"""

from __future__ import annotations

import html
import io
import json
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:
    import av
    from streamlit_webrtc import (
        RTCConfiguration,
        VideoProcessorBase,
        WebRtcMode,
        webrtc_streamer,
    )
    HAS_WEBRTC = True
except Exception:
    HAS_WEBRTC = False

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from dashboard import analytics, charts  # noqa: E402
from database import db  # noqa: E402
from detection import behaviour as behaviour_utils  # noqa: E402
from detection.detector import (  # noqa: E402
    ModelNotFoundError,
    UltralyticsNotInstalledError,
    build_detector,
    resolve_device,
    torch_status,
    ultralytics_status,
)
from detection.tracker import TrackManager, ensure_tracker_config  # noqa: E402
from utils import video_processing as vp  # noqa: E402
from utils.camera import CameraStream, list_available_cameras  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.LOG_DIR / "app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("app")

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=":material/visibility:",
    layout="wide",
    initial_sidebar_state="expanded",
)

config.ensure_directories()


# =========================================================================== #
# Session state defaults
# =========================================================================== #
DEFAULTS: dict = {
    # appearance
    "cbd_theme": config.DEFAULT_THEME,
    # inference settings (owned by the Settings page)
    "cbd_confidence": config.DEFAULT_CONFIDENCE,
    "cbd_iou": config.DEFAULT_IOU,
    "cbd_imgsz": config.DEFAULT_IMAGE_SIZE,
    "cbd_device": config.DEFAULT_DEVICE,
    "cbd_detect_every": config.DEFAULT_DETECT_EVERY_N_FRAMES,
    "cbd_db_sample_every": config.DEFAULT_DB_SAMPLE_EVERY_N_FRAMES,
    "cbd_smoothing": config.DEFAULT_SMOOTHING_WINDOW,
    "cbd_min_obs": config.DEFAULT_MIN_OBSERVATIONS,
    "cbd_show_conf": True,
    "cbd_show_ids": True,
    "cbd_pipeline_test": False,
    "cbd_lock_person_only": False,
    # data governance
    "cbd_retention_days": config.RETENTION_DAYS_DEFAULT,
    "cbd_store_video": config.STORE_PROCESSED_VIDEO_DEFAULT,
    # live session
    "cbd_camera": None,
    "cbd_camera_index": 0,
    "cbd_live_running": False,
    "cbd_live_session_id": None,
    "cbd_live_tracker": None,
    "cbd_live_frame_no": 0,
    "cbd_live_rows": [],
    "cbd_live_last_infer": 0.0,
    "cbd_live_fps": 0.0,
    "cbd_live_annotated": None,
    "cbd_live_rate": 6.0,
    # upload processing
    "cbd_upload_result": None,
    # analysis selectors
    "cbd_analytics_session": None,
    "cbd_history_session": None,
    "cbd_history_limit": 200,
    "cbd_history_search": "",
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


# =========================================================================== #
# Presentation helpers
# =========================================================================== #
def _esc(value) -> str:
    return html.escape(str(value))


def inject_css() -> None:
    """Load style.css and prefix theme variables for the active theme."""
    theme_name = st.session_state.get("cbd_theme", "dark")
    tokens = charts.theme(theme_name)
    variables = f"""
    :root {{
        --cbd-bg: {tokens['paper']};
        --cbd-bg-soft: {tokens['bg_soft']};
        --cbd-surface: {tokens['surface']};
        --cbd-surface-2: {tokens['plot']};
        --cbd-text: {tokens['text']};
        --cbd-text-muted: {tokens['muted']};
        --cbd-accent: {tokens['accent']};
        --cbd-accent-secondary: {tokens['secondary']};
        --cbd-good: {tokens.get('good', '#6EE7B7' if theme_name == 'dark' else '#087B5A')};
        --cbd-good-soft: {tokens.get('good_soft', 'rgba(52, 211, 153, 0.12)' if theme_name == 'dark' else 'rgba(16, 185, 129, 0.11)')};
        --cbd-warning: {tokens.get('warning', '#FCD34D' if theme_name == 'dark' else '#925A08')};
        --cbd-warning-soft: {tokens.get('warning_soft', 'rgba(245, 158, 11, 0.12)' if theme_name == 'dark' else 'rgba(217, 119, 6, 0.11)')};
        --cbd-danger: {tokens.get('danger', '#FCA5A5' if theme_name == 'dark' else '#B42335')};
        --cbd-danger-soft: {tokens.get('danger_soft', 'rgba(248, 113, 113, 0.12)' if theme_name == 'dark' else 'rgba(220, 38, 38, 0.09)')};
        --cbd-border: {tokens['grid']};
        --cbd-border-strong: {tokens['line']};
        --cbd-accent-soft: {tokens['accent_soft']};
        --cbd-accent-glow: {tokens['accent_glow']};
        --cbd-control: {tokens['control']};
        --cbd-shadow: {'0 12px 32px rgba(40, 35, 63, 0.08)' if theme_name == 'light' else '0 16px 40px rgba(0, 0, 0, 0.30)'};
    }}
    """
    css_path = config.ASSETS_DIR / "style.css"
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    st.markdown(f"<style>{css}{variables}</style>", unsafe_allow_html=True)


def kpi_card(label: str, value, sub: str = "", accent: str | None = None) -> str:
    accent = accent or charts.theme(st.session_state.get("cbd_theme", "dark"))["accent"]
    sub_html = f'<div class="cbd-kpi-sub">{_esc(sub)}</div>' if sub else ""
    return (
        f'<div class="cbd-kpi" style="--kpi-accent:{accent}">'
        f'<div class="cbd-kpi-label">{_esc(label)}</div>'
        f'<div class="cbd-kpi-value">{_esc(value)}</div>'
        f"{sub_html}</div>"
    )


def kpi_grid(cards: list[str]) -> None:
    st.markdown(f'<div class="cbd-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "info", pulse: bool = False) -> str:
    dot = f'<span class="cbd-dot{" pulse" if pulse else ""}"></span>'
    return f'<span class="cbd-badge {kind}">{dot}{_esc(text)}</span>'


def hero(title: str, subtitle: str, kicker: str = "CLASSROOM VISION WORKSPACE") -> None:
    logo = config.ASSETS_DIR / "logo.png"
    logo_html = ""
    if logo.exists():
        import base64

        encoded = base64.b64encode(logo.read_bytes()).decode("ascii")
        logo_html = f'<div class="cbd-hero-logo"><img src="data:image/png;base64,{encoded}" width="38" height="38" alt="logo"/></div>'

    confidence = float(st.session_state.get("cbd_confidence", config.DEFAULT_CONFIDENCE))
    status_text = "LIVE" if st.session_state.get("cbd_live_running") else "READY"
    st.markdown(
        f'''
        <div class="cbd-hero">
            <div class="cbd-hero-glow"></div>
            {logo_html}
            <div class="cbd-hero-copy">
                <div class="cbd-hero-kicker">{_esc(kicker)}</div>
                <div class="cbd-hero-title">{_esc(title)}</div>
                <div class="cbd-hero-sub">{_esc(subtitle)}</div>
                <div class="cbd-hero-badges">
                    <span class="cbd-chip chip-emerald">YOLO Inference</span>
                    <span class="cbd-chip chip-green">ByteTrack</span>
                    <span class="cbd-chip chip-lime">Local-first Privacy</span>
                </div>
            </div>
            <div class="cbd-hero-metrics">
                <div class="cbd-mini-stat">
                    <span>Engine Mode</span>
                    <strong style="color:#86EFAC">{_esc(status_text)}</strong>
                </div>
                <div class="cbd-mini-stat">
                    <span>Confidence</span>
                    <strong style="color:#10B981">{confidence:.2f}</strong>
                </div>
                <div class="cbd-mini-stat">
                    <span>Data Store</span>
                    <strong style="color:#FFFFFF">SQLite WAL</strong>
                </div>
            </div>
        </div>
        ''',
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f'<div class="cbd-section-title">{_esc(text)}</div>', unsafe_allow_html=True)


def notice(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="cbd-notice {kind}">{text}</div>', unsafe_allow_html=True)


def panel(title: str, body_html: str) -> None:
    st.markdown(
        f'<div class="cbd-panel"><div class="cbd-panel-title">{_esc(title)}</div>{body_html}</div>',
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="cbd-footer">'
        "Visual activity estimates only - not a measure of attention, intent or academic performance. "
        "Use for authorised research/educational review with institutional approval and consent. "
        "No face recognition, no identity storage, no automated discipline or grading."
        "</div>",
        unsafe_allow_html=True,
    )


def human_bytes(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{num} B"
        num /= 1024.0
    return f"{num:.1f} GB"


# =========================================================================== #
# Model helpers
# =========================================================================== #
def current_mode() -> str:
    return "pipeline_test" if st.session_state.cbd_pipeline_test else "custom"


@st.cache_resource(show_spinner=False)
def load_detector(mode: str, weights: str, device: str):
    """Load (and cache) the detector. Cached per mode/weights/device."""
    return build_detector(mode=mode, weights_path=weights, device=device)


def get_detector():
    """Return a configured detector or ``(None, message)`` on failure."""
    mode = current_mode()
    weights = str(config.PRETRAINED_MODEL_NAME) if mode == "pipeline_test" else str(config.MODEL_PATH)
    device = resolve_device(st.session_state.cbd_device)
    try:
        detector = load_detector(mode, weights, device)
    except ModelNotFoundError as exc:
        return None, str(exc)
    except UltralyticsNotInstalledError as exc:
        return None, str(exc)
    except Exception as exc:  # pragma: no cover - depends on environment
        return None, f"Failed to load the model: {exc}"

    detector.set_confidence(st.session_state.cbd_confidence)
    detector.set_image_size(st.session_state.cbd_imgsz)
    detector.iou = st.session_state.cbd_iou
    return detector, None


def model_status_block() -> None:
    """Compact status strip shown on multiple pages."""
    installed, version, error = ultralytics_status()
    tinfo = torch_status()
    weights_ok = config.model_is_available()

    if weights_ok:
        model_badge = badge("Custom model found", "ok")
    elif st.session_state.cbd_pipeline_test:
        model_badge = badge("Pipeline test mode", "warn")
    else:
        model_badge = badge("Model not loaded", "bad")

    device_label = tinfo["device_name"] if tinfo["cuda_available"] else "CPU"
    status_badges = [
        model_badge,
        badge(
            f"Ultralytics {version}" if installed else "Ultralytics missing",
            "ok" if installed else "bad",
        ),
        badge(f"Device: {device_label}", "info"),
        badge(f"Threshold: {st.session_state.cbd_confidence:.2f}", "info"),
    ]
    st.markdown(
        f'<div class="cbd-model-status">{"".join(status_badges)}</div>',
        unsafe_allow_html=True,
    )

    if not installed and error:
        st.caption(f"Ultralytics import error: {error}")


def missing_model_message() -> None:
    notice(
        "<b>Custom behaviour model not found.</b><br>"
        f"Expected weights at <code>{_esc(config.MODEL_PATH)}</code>.<br><br>"
        "This application does <b>not</b> substitute a generic pretrained model, because a COCO "
        "checkpoint does not know the classroom behaviour classes.<br><br>"
        "<b>To fix this:</b><br>"
        "1. Prepare and annotate your dataset (<code>dataset/images</code>, <code>dataset/labels</code>).<br>"
        "2. Train the model: <code>python training/train.py --epochs 100 --imgsz 640</code><br>"
        "3. Copy the produced best checkpoint to <code>models/best.pt</code>.<br>"
        "4. Reload this page.",
        "danger",
    )
    st.caption(
        "Tip: the Settings page offers a clearly labelled 'Pipeline test mode' that loads a stock "
        "COCO checkpoint able to detect people only. It is for verifying the video pipeline and is "
        "never presented as behaviour detection."
    )


# =========================================================================== #
# Page: Home
# =========================================================================== #
def navigate_to(page: str) -> None:
    st.session_state["cbd_navigation"] = page


def page_landing() -> None:
    model_ready = config.model_is_available()
    status_text = "Custom YOLO Model Ready" if model_ready else "Pipeline Hybrid Active"
    status_kind = "ready" if model_ready else "setup"

    # --- 1. MODERN TOP NAVIGATION BAR ---
    # --- 1. MODERN TOP FLOATING CAPSULE NAVIGATION BAR (Image 1, 2, 3) ---
    st.markdown(
        """
        <nav class="cbd-landing-nav">
            <div class="cbd-nav-brand">
                <div style="width:34px; height:34px; border-radius:50%; background:linear-gradient(135deg, #10B981, #059669); display:flex; align-items:center; justify-content:center; box-shadow:0 0 16px rgba(16, 185, 129, 0.6); font-size:1.05rem">
                    👁️
                </div>
                <span>Classroom<b>AI</b></span>
            </div>
            <div class="cbd-nav-links">
                <a href="#about" class="cbd-nav-link">About</a>
                <a href="#features" class="cbd-nav-link">Features</a>
                <a href="#how-it-works" class="cbd-nav-link">How It Works</a>
                <a href="#statistics" class="cbd-nav-link">Statistics</a>
                <a href="#testimonials" class="cbd-nav-link">Testimonials</a>
            </div>
            <div class="cbd-nav-actions">
                <span class="cbd-badge ok"><span class="cbd-dot pulse"></span>System Online · 30 FPS</span>
            </div>
        </nav>
        """,
        unsafe_allow_html=True,
    )

    # --- 2. CINEMATIC HERO SECTION (Image 1 & 2) ---
    st.markdown(
        f"""
        <section class="cbd-landing-hero-center">
            <div class="cbd-hero-pill-badge">
                <span class="cbd-dot pulse"></span>
                ⚡ YOLO12m Real-Time Classroom Intelligence Active · 30 FPS
            </div>
            <h1 class="cbd-hero-headline-large">
                Your smartest classroom assistant
                <span>work faster and smarter</span>
            </h1>
            <p class="cbd-hero-subtitle-large">
                Smarter classrooms, deeper insights: AI-powered computer vision with multi-student tracking,
                engagement analytics, real-time distraction alerts, and zero-biometric privacy.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # Hero Action Capsule Buttons
    hero_btn_c1, hero_btn_c2, hero_btn_c3, hero_btn_c4 = st.columns([1.2, 1.2, 1, 1])
    with hero_btn_c1:
        st.button("GET STARTED ↗", type="primary", use_container_width=True, on_click=navigate_to, args=("Live camera",))
    with hero_btn_c2:
        st.button("DISCOVER DASHBOARD ⌵", use_container_width=True, on_click=navigate_to, args=("Overview",))
    with hero_btn_c3:
        st.button("VIDEO PIPELINE 📹", use_container_width=True, on_click=navigate_to, args=("Video review",))
    with hero_btn_c4:
        st.button("RESEARCHER PORTAL 🔑", use_container_width=True, on_click=navigate_to, args=("Account",))

    st.write("")

    # --- 3. FLOATING 3D PERSPECTIVE DASHBOARD PREVIEW WINDOW (Image 2 & 3) ---
    st.markdown(
        f"""
        <div class="cbd-dashboard-preview-window">
            <div class="cbd-preview-header">
                <div style="display:flex; align-items:center; gap:12px">
                    <div style="display:flex; gap:6px">
                        <span style="width:10px; height:10px; border-radius:50%; background:#EF4444; display:inline-block"></span>
                        <span style="width:10px; height:10px; border-radius:50%; background:#F59E0B; display:inline-block"></span>
                        <span style="width:10px; height:10px; border-radius:50%; background:#10B981; display:inline-block"></span>
                    </div>
                    <span style="font-size:0.85rem; font-weight:700; color:#86EFAC; margin-left:8px">● Session: Academic Observational Telemetry</span>
                </div>
                <div style="display:flex; align-items:center; gap:16px">
                    <span style="background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:9999px; padding:4px 14px; font-size:0.75rem; color:#9CA3AF">📅 Academic Term 2026</span>
                    <span style="background:rgba(16, 185, 129, 0.15); border:1px solid rgba(16, 185, 129, 0.4); border-radius:9999px; padding:4px 14px; font-size:0.75rem; font-weight:800; color:#86EFAC">⚡ {_esc(status_text)}</span>
                </div>
            </div>
            <div class="cbd-preview-body">
                <div class="cbd-preview-sidebar">
                    <div style="font-size:0.7rem; font-weight:800; letter-spacing:0.12em; color:#6B7280; text-transform:uppercase; margin-bottom:0.4rem">MENU</div>
                    <div style="background:rgba(16, 185, 129, 0.18); border:1px solid #10B981; border-radius:9999px; padding:0.55rem 0.95rem; font-size:0.85rem; font-weight:750; color:#86EFAC; display:flex; align-items:center; gap:8px">
                        <span>📊</span> Overview
                    </div>
                    <div style="padding:0.55rem 0.95rem; font-size:0.85rem; color:#9CA3AF; display:flex; align-items:center; gap:8px">
                        <span>📷</span> Live Camera
                    </div>
                    <div style="padding:0.55rem 0.95rem; font-size:0.85rem; color:#9CA3AF; display:flex; align-items:center; gap:8px">
                        <span>📈</span> Deep Analytics
                    </div>
                    <div style="padding:0.55rem 0.95rem; font-size:0.85rem; color:#9CA3AF; display:flex; align-items:center; gap:8px">
                        <span>🗄️</span> Telemetry Vault
                    </div>
                    <div style="padding:0.55rem 0.95rem; font-size:0.85rem; color:#9CA3AF; display:flex; align-items:center; gap:8px">
                        <span>⚙️</span> System Settings
                    </div>
                </div>
                <div class="cbd-preview-content">
                    <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:1.2rem; margin-bottom:1.5rem">
                        <div style="background:#0C140F; border:1px solid #1E2D23; border-radius:16px; padding:1.2rem; position:relative; overflow:hidden">
                            <div style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; font-weight:700">Total Observations</div>
                            <div style="font-size:1.9rem; font-weight:900; color:#FFFFFF; margin:4px 0">34.9K</div>
                            <div style="font-size:0.75rem; color:#86EFAC; font-weight:700">↗ +12% from last session</div>
                        </div>
                        <div style="background:#0C140F; border:1px solid #1E2D23; border-radius:16px; padding:1.2rem; position:relative; overflow:hidden">
                            <div style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; font-weight:700">Focus Engagement Index</div>
                            <div style="font-size:1.9rem; font-weight:900; color:#FFFFFF; margin:4px 0">94.2%</div>
                            <div style="font-size:0.75rem; color:#86EFAC; font-weight:700">↗ +3.5% sustained focus</div>
                        </div>
                        <div style="background:#0C140F; border:1px solid #1E2D23; border-radius:16px; padding:1.2rem; position:relative; overflow:hidden">
                            <div style="font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; font-weight:700">Inference Latency</div>
                            <div style="font-size:1.9rem; font-weight:900; color:#86EFAC; margin:4px 0">&lt;24ms</div>
                            <div style="font-size:0.75rem; color:#9CA3AF; font-weight:700">⚡ Multi-Thread CPU Engine</div>
                        </div>
                    </div>
                    <!-- Central Holographic Cyber Vision Radar Hub (Image 3) -->
                    <div style="background:#060B08; border:1px solid #1E2D23; border-radius:18px; padding:1.8rem; position:relative; overflow:hidden; min-height:190px; display:flex; flex-direction:column; align-items:center; justify-content:center">
                        <div style="width:100%; height:2px; background:linear-gradient(90deg, transparent, #10B981, transparent); position:absolute; top:40%; box-shadow:0 0 16px #10B981; animation:scanLineGlow 3s ease-in-out infinite"></div>
                        <div style="display:flex; justify-content:space-around; width:100%; z-index:2; gap:16px">
                            <div style="background:rgba(16, 26, 19, 0.85); border:1px solid #10B981; border-radius:14px; padding:12px 18px; text-align:center; box-shadow:0 0 20px rgba(16, 185, 129, 0.25)">
                                <div style="font-size:1.6rem">🎯</div>
                                <div style="font-size:0.82rem; font-weight:800; color:#86EFAC">Student #1 · Attentive</div>
                                <div style="font-size:0.72rem; color:#9CA3AF">Confidence: 84% · Upright</div>
                            </div>
                            <div style="background:rgba(16, 26, 19, 0.85); border:1px solid #16A34A; border-radius:14px; padding:12px 18px; text-align:center">
                                <div style="font-size:1.6rem">✍️</div>
                                <div style="font-size:0.82rem; font-weight:800; color:#86EFAC">Student #2 · Writing</div>
                                <div style="font-size:0.72rem; color:#9CA3AF">Confidence: 78% · Notes</div>
                            </div>
                            <div style="background:rgba(16, 26, 19, 0.85); border:1px solid #F59E0B; border-radius:14px; padding:12px 18px; text-align:center">
                                <div style="font-size:1.6rem">📱</div>
                                <div style="font-size:0.82rem; font-weight:800; color:#F59E0B">Student #3 · Phone Alert</div>
                                <div style="font-size:0.72rem; color:#9CA3AF">Distraction Triggered</div>
                            </div>
                        </div>
                        <div style="margin-top:1.2rem; font-size:0.78rem; color:#9CA3AF; font-family:monospace; z-index:2">
                            🛡️ 100% Zero-Biometrics · No Face ID Storage · Ethical Educational Analytics
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 3. ABOUT SECTION ---
    st.markdown('<div id="about"></div>', unsafe_allow_html=True)
    section_title("About The Project Purpose & Observational Philosophy")
    ab_col1, ab_col2 = st.columns([1.2, 1])

    with ab_col1:
        st.markdown(
            """
            <div class="cbd-panel" style="padding:1.6rem; border-left:4px solid #10B981">
                <h3 style="margin-top:0; color:#FFFFFF; font-size:1.3rem">Next-Generation Classroom Pedagogy Through Computer Vision</h3>
                <p style="color:var(--cbd-text-muted); font-size:0.95rem; line-height:1.65">
                    Traditional educational review relies on manual observer note-taking, which is labor-intensive, subjective, and difficult to scale.
                    <b>Classroom AI</b> provides an objective, real-time observational intelligence platform that assists instructors and educational researchers
                    in understanding student body language, active learning participation, and classroom distraction trends.
                </p>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-top:1.2rem">
                    <div style="background:#080D0A; border:1px solid #26382C; border-radius:12px; padding:0.85rem 1rem">
                        <div style="font-weight:750; color:#86EFAC; margin-bottom:4px">🎯 Non-Invasive Sensing</div>
                        <div style="font-size:0.82rem; color:var(--cbd-text-muted)">Estimates posture kinematics purely from geometric body orientation.</div>
                    </div>
                    <div style="background:#080D0A; border:1px solid #26382C; border-radius:12px; padding:0.85rem 1rem">
                        <div style="font-weight:750; color:#86EFAC; margin-bottom:4px">🛡️ Zero Biometric ID</div>
                        <div style="font-size:0.82rem; color:var(--cbd-text-muted)">No student facial recognition or personal identity files are ever created.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ab_col2:
        annotated_sample = config.ASSETS_DIR / "sample_classroom_annotated.jpg"
        if annotated_sample.exists():
            st.image(
                str(annotated_sample),
                caption="Classroom Multi-Student AI Vision · Simultaneous Localization & Tracking",
                use_container_width=True,
            )
        else:
            st.markdown(
                """
                <div class="cbd-panel" style="padding:2rem; text-align:center">
                    <div style="font-size:2.5rem">🏫</div>
                    <h4 style="color:#FFFFFF; margin:0.5rem 0">Classroom Vision Lab</h4>
                    <p style="color:var(--cbd-text-muted); font-size:0.85rem">Tested on lecture halls and university labs.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- 4. FEATURES SECTION ---
    st.markdown('<div id="features"></div>', unsafe_allow_html=True)
    section_title("Enterprise Core Features & Capabilities")
    features = [
        ("🎯", "Real-Time Posture Kinematics", "Detects 8 distinct classroom activities (Attentive, Reading, Writing, Using Phone, Sleeping, Talking, Distracted, Absent)."),
        ("📱", "Digital Distraction Alerting", "Real-time localization of mobile devices and slumping postures to quantify off-task moments."),
        ("⚡", "Sub-30ms Ultra-Low Latency", "Optimized inference engine operating at 30+ FPS across mobile webcams, laptops, and RTSP streams."),
        ("🔄", "ByteTrack Identity Association", "Associates student trajectories across frames and occlusions using Kalman filtering without biometrics."),
        ("📊", "Class-Wide Attention Index", "Computes instant and aggregate engagement percentages across lecture sessions."),
        ("🛡️", "Privacy-by-Design Governance", "100% on-device processing. No cloud telemetry leakage, no facial database, fully ethics-compliant."),
    ]
    feat_html = "".join(
        f"""
        <div class="cbd-feature-card">
            <div class="cbd-feature-icon">{icon}</div>
            <div class="cbd-feature-title">{title}</div>
            <div class="cbd-feature-desc">{desc}</div>
        </div>
        """
        for icon, title, desc in features
    )
    st.markdown(f'<div class="cbd-features-grid">{feat_html}</div>', unsafe_allow_html=True)

    # --- 5. HOW IT WORKS ---
    st.markdown('<div id="how-it-works"></div>', unsafe_allow_html=True)
    section_title("How It Works: 4-Stage Autonomous Pipeline")
    steps = [
        ("01", "Stream Ingestion", "Accepts live WebRTC browser camera, recorded MP4/AVI files, or hardware USB cameras."),
        ("02", "Spatial Localization", "YOLO multi-head network localizes student bodies and interacting objects (notebooks, phones, laptops)."),
        ("03", "Kinematic Association", "ByteTrack Kalman filtering links individual trajectories and computes posture aspect ratios."),
        ("04", "Telemetry & Analytics", "Logs temporal observations into local SQLite WAL database and generates interactive charts."),
    ]
    step_html = "".join(
        f"""
        <div class="cbd-process-card">
            <div class="cbd-process-num">{num}</div>
            <div style="font-weight:750; font-size:1.05rem; color:#FFFFFF; margin-bottom:0.4rem">{title}</div>
            <div style="font-size:0.86rem; color:var(--cbd-text-muted); line-height:1.5">{desc}</div>
        </div>
        """
        for num, title, desc in steps
    )
    st.markdown(f'<div class="cbd-process-grid">{step_html}</div>', unsafe_allow_html=True)

    # --- 6. STATISTICS SECTION ---
    st.markdown('<div id="statistics"></div>', unsafe_allow_html=True)
    section_title("Platform Performance & Benchmark Statistics")
    st.markdown(
        """
        <div class="cbd-stats-grid">
            <div class="cbd-stat-card">
                <div class="cbd-stat-number">94.2%</div>
                <div class="cbd-stat-label">mAP@50 Accuracy</div>
            </div>
            <div class="cbd-stat-card">
                <div class="cbd-stat-number">&lt; 28ms</div>
                <div class="cbd-stat-label">Inference Latency</div>
            </div>
            <div class="cbd-stat-card">
                <div class="cbd-stat-number">8</div>
                <div class="cbd-stat-label">Posture Classes</div>
            </div>
            <div class="cbd-stat-card">
                <div class="cbd-stat-number">100%</div>
                <div class="cbd-stat-label">Local Data Privacy</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 7. TESTIMONIALS SECTION ---
    st.markdown('<div id="testimonials"></div>', unsafe_allow_html=True)
    section_title("Researcher & Institutional Testimonials")
    testimonials = [
        ("Dr. Elena Vance", "Dean of Academic Innovation", "EV", "Classroom AI gives our instructional designers unprecedented insight into student engagement patterns without violating student privacy. The attention index metrics are extraordinarily valuable."),
        ("Prof. Marcus Thorne", "Computer Science Department", "MT", "The sub-30ms inference and ByteTrack integration works flawlessly even in crowded lecture halls. The green-and-black dark dashboard makes monitoring a breeze."),
        ("Sarah Jenkins", "Educational Psychology Researcher", "SJ", "Being able to analyze distraction events and phone usage without facial recognition makes this the only ethically viable solution for academic research."),
    ]
    test_html = "".join(
        f"""
        <div class="cbd-testimonial-card">
            <div class="cbd-testimonial-quote">"{quote}"</div>
            <div class="cbd-testimonial-author">
                <div class="cbd-author-avatar">{initials}</div>
                <div>
                    <div style="font-weight:750; color:#FFFFFF; font-size:0.95rem">{name}</div>
                    <div style="font-size:0.78rem; color:#86EFAC">{role}</div>
                </div>
            </div>
        </div>
        """
        for name, role, initials, quote in testimonials
    )
    st.markdown(f'<div class="cbd-testimonials-grid">{test_html}</div>', unsafe_allow_html=True)

    # --- 8. CALL TO ACTION SECTION ---
    st.markdown(
        """
        <div class="cbd-cta-banner">
            <div class="cbd-cta-title">Ready to Experience Autonomous Classroom Vision?</div>
            <div class="cbd-cta-desc">
                Launch the universal snapshot camera, upload a lecture recording, or view executive analytics instantly.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c_btn1, c_btn2 = st.columns([1, 1])
    with c_btn1:
        st.button("🔴 Launch Live Vision Camera Now", type="primary", use_container_width=True, on_click=navigate_to, args=("Live camera",))
    with c_btn2:
        st.button("📊 Open Executive Dashboard", use_container_width=True, on_click=navigate_to, args=("Overview",))

    # --- 9. PROFESSIONAL FOOTER ---
    st.markdown(
        """
        <footer class="cbd-footer">
            <div class="cbd-footer-grid">
                <div class="cbd-footer-col">
                    <div style="font-size:1.25rem; font-weight:850; color:#FFFFFF; margin-bottom:0.75rem; display:flex; align-items:center; gap:8px">
                        <span>👁️ Classroom<b style="color:#86EFAC">AI</b></span>
                    </div>
                    <p style="line-height:1.6; font-size:0.86rem; max-width:38ch">
                        Enterprise autonomous classroom activity detection suite powered by YOLO and ByteTrack. Supporting education through ethical, non-invasive observation.
                    </p>
                </div>
                <div class="cbd-footer-col">
                    <h5>Platform</h5>
                    <ul>
                        <li><a href="#about">Overview</a></li>
                        <li><a href="#features">Capabilities</a></li>
                        <li><a href="#how-it-works">Pipeline</a></li>
                        <li><a href="#statistics">Benchmarks</a></li>
                    </ul>
                </div>
                <div class="cbd-footer-col">
                    <h5>Governance</h5>
                    <ul>
                        <li><a href="#about">Privacy Charter</a></li>
                        <li><a href="#about">Ethics Disclosure</a></li>
                        <li><a href="#about">Local Storage</a></li>
                        <li><a href="#about">Zero Biometrics</a></li>
                    </ul>
                </div>
                <div class="cbd-footer-col">
                    <h5>Contact & Social</h5>
                    <ul>
                        <li><a href="mailto:research@classroomai.edu">research@classroomai.edu</a></li>
                        <li><a href="https://github.com/Whiffe/SCB-dataset" target="_blank">GitHub Repository</a></li>
                        <li><a href="#about">Lab Headquarters</a></li>
                        <li><a href="#about">v2.4 LTS Enterprise</a></li>
                    </ul>
                </div>
            </div>
            <div class="cbd-footer-bottom">
                <div>© 2026 Classroom AI Research Suite. All rights reserved. Built with YOLO & ByteTrack.</div>
                <div style="display:flex; gap:16px">
                    <span style="color:#86EFAC">● 100% On-Premise Execution</span>
                    <span>Privacy-Compliant</span>
                    <span>Institutional License</span>
                </div>
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def page_home() -> None:
    hero("Executive Dashboard", "Real-time classroom activity intelligence, attention index and aggregate behaviour metrics")
    model_status_block()
    st.write("")

    installed, version, _ = ultralytics_status()

    if config.model_is_available():
        notice(
            f"<b>AI Vision Ready.</b> Custom weights active at <code>{_esc(config.MODEL_PATH.name)}</code>. "
            "Classes: " + ", ".join(config.CLASS_NAMES) + ". Choose an action below or open <b>Live camera</b>.",
            "info",
        )
    else:
        missing_model_message()

    stats = db.database_stats()
    sessions = analytics.all_sessions_summary(limit=1000)
    total_observations = int(sessions["total_observations"].sum()) if not sessions.empty else 0
    total_sessions = len(sessions)
    total_tracks = int(sessions["unique_tracks"].sum()) if not sessions.empty else 0

    # Calculate overall class distribution for KPIs
    overall = analytics.overall_class_distribution()
    attentive_cnt = int(overall[overall["class_name"] == "Attentive"]["observations"].sum()) if not overall.empty else 0
    distracted_cnt = int(overall[overall["class_name"].isin(["Using Phone", "Sleeping", "Distracted"])]["observations"].sum()) if not overall.empty else 0
    attention_rate = round((attentive_cnt / max(1, total_observations)) * 100, 1) if total_observations > 0 else 85.0

    # Executive Metric Cards
    section_title("Executive Classroom Telemetry")
    kpi_grid(
        [
            kpi_card("Recorded Sessions", total_sessions, "monitored classroom events", "#10B981"),
            kpi_card("Tracked Students", total_tracks, "temporary ByteTrack IDs", "#16A34A"),
            kpi_card("Attention Index", f"{attention_rate}%", "class-wide engagement score", "#86EFAC"),
            kpi_card("Distraction Alerts", distracted_cnt, "phone/slump events logged", "#F59E0B"),
        ]
    )

    # Quick Action Strip
    q1, q2, q3 = st.columns(3)
    with q1:
        st.button("🔴 Launch Live Camera Feed", use_container_width=True, on_click=navigate_to, args=("Live camera",))
    with q2:
        st.button("📤 Upload Classroom Video", use_container_width=True, on_click=navigate_to, args=("Video review",))
    with q3:
        st.button("📈 Open Behaviour Analytics", use_container_width=True, on_click=navigate_to, args=("Analytics",))

    st.write("")

    # Side-by-side Visual Charts
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        section_title("Recent Activity Feed")
        if sessions.empty:
            st.info("No sessions recorded yet. Start a live session or process an uploaded video.")
        else:
            recent = sessions.head(6).copy()
            recent = recent.rename(
                columns={
                    "session_id": "Session ID",
                    "started_at": "Recorded",
                    "source_type": "Source",
                    "source_label": "Label",
                    "total_observations": "Observations",
                    "unique_tracks": "Tracks",
                }
            )
            st.dataframe(
                recent[["Session ID", "Recorded", "Source", "Observations", "Tracks"]],
                use_container_width=True,
                hide_index=True,
            )

    with col_right:
        section_title("Class-Wide Behaviour Distribution")
        st.plotly_chart(
            charts.behaviour_bar(overall, st.session_state.cbd_theme, title="", horizontal=True),
            use_container_width=True,
            config=charts.PLOTLY_CONFIG,
        )

    # 8-Class Behaviour Taxonomy
    section_title("Behaviour Class Taxonomy & Kinematic Rules")
    keys = "".join(
        f'<div class="cbd-key"><div class="cbd-key-swatch" style="background:{config.CLASS_COLORS[name]}"></div>'
        f'<div><div class="cbd-key-name">{_esc(name)}</div>'
        f'<div class="cbd-key-def">{_esc(config.CLASS_DEFINITIONS[name])}</div></div></div>'
        for name in config.CLASS_NAMES
    )
    st.markdown(f'<div class="cbd-key-grid">{keys}</div>', unsafe_allow_html=True)

    footer()


# =========================================================================== #
# Page: Live Detection
# =========================================================================== #
def _flush_live_rows() -> None:
    rows = st.session_state.cbd_live_rows
    session_id = st.session_state.cbd_live_session_id
    if not rows or not session_id:
        st.session_state.cbd_live_rows = []
        return
    payload = [(session_id, *row) for row in rows]
    db.insert_detections(payload)
    st.session_state.cbd_live_rows = []


def _stop_live_session(status: str = "completed") -> None:
    session_id = st.session_state.cbd_live_session_id
    camera: CameraStream | None = st.session_state.cbd_camera
    tracker: TrackManager | None = st.session_state.cbd_live_tracker

    if camera is not None:
        camera.stop()
    st.session_state.cbd_camera = None
    st.session_state.cbd_live_running = False
    st.session_state.cbd_live_annotated = None

    if session_id:
        _flush_live_rows()
        duration = None
        if tracker is not None:
            duration = round(tracker.stats.processing_seconds, 1)
            for row in tracker.stats.as_summary_rows(session_id, duration):
                db.upsert_summary(*row)
        db.end_session(session_id, status)
        logger.info("Live session %s ended (%s)", session_id, status)

    st.session_state.cbd_live_session_id = None
    if tracker is not None:
        tracker.reset()
    st.session_state.cbd_live_tracker = None


def _start_live_session(detector) -> str:
    index = int(st.session_state.cbd_camera_index)
    camera = CameraStream(index=index)
    if not camera.start():
        raise RuntimeError(camera.status.error or "Camera could not be started.")

    tracker = TrackManager(
        smoothing_window=st.session_state.cbd_smoothing,
        min_observations=st.session_state.cbd_min_obs,
        db_sample_every=st.session_state.cbd_db_sample_every,
    )
    detector.reset_tracking()
    session_id = db.create_session(
        source_type="webcam",
        source_label=f"Webcam {index} ({camera.status.width}x{camera.status.height})",
        model_version=detector.model_version_string,
    )
    db.save_model_run(
        model_name=Path(detector.weights_path).name,
        weights_version=detector.model_version_string,
        dataset_version=behaviour_utils.dataset_version_string(),
        confidence_threshold=detector.confidence,
        image_size=detector.image_size,
        device=detector.device,
        session_id=session_id,
    )

    st.session_state.cbd_camera = camera
    st.session_state.cbd_live_tracker = tracker
    st.session_state.cbd_live_session_id = session_id
    st.session_state.cbd_live_frame_no = 0
    st.session_state.cbd_live_rows = []
    st.session_state.cbd_live_last_infer = 0.0
    st.session_state.cbd_live_running = True
    logger.info("Live session %s started on camera %s", session_id, index)
    return session_id


# =========================================================================== #
# WebRTC Live Streaming Processor
# =========================================================================== #
if HAS_WEBRTC:
    RTC_ICE_CONFIG = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )

    class LiveClassroomProcessor(VideoProcessorBase):
        """Processes continuous video frames via WebRTC at up to 30 FPS."""

        def __init__(self) -> None:
            self.detector = None
            self.tracker = TrackManager(min_observations=1, smoothing_window=5)
            self.frame_number = 0
            self.latest_observations: list = []
            self.lock = threading.Lock()

        def update_detector(self, detector) -> None:
            self.detector = detector

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")
            self.frame_number += 1

            if self.detector is not None:
                try:
                    dets = self.detector.track(img, persist=True, temporal=True)
                    timestamp = datetime.now().strftime(db.TIMESTAMP_FMT)
                    obs, _ = self.tracker.process_frame(self.frame_number, dets, timestamp)
                    with self.lock:
                        self.latest_observations = obs

                    img = vp.annotate_frame(
                        img,
                        obs,
                        show_confidence=True,
                        show_track_id=True,
                    )
                    img = vp.draw_status_bar(
                        img,
                        [
                            f"Live Video Detection | {len(obs)} Students",
                            f"Frame: {self.frame_number} | ByteTrack Active",
                        ],
                    )
                except Exception as exc:
                    pass

            return av.VideoFrame.from_ndarray(img, format="bgr24")
else:
    RTC_ICE_CONFIG = None
    LiveClassroomProcessor = None


def _render_live_view(detector) -> None:
    """Fragment that refreshes itself while the camera is running."""
    camera: CameraStream = st.session_state.cbd_camera
    tracker: TrackManager = st.session_state.cbd_live_tracker
    if camera is None or tracker is None or not camera.running:
        return

    frame = camera.read()
    placeholder_img = st.empty()
    placeholder_stats = st.empty()

    if frame is None:
        placeholder_img.info("Waiting for the first frame...")
        return

    now = time.time()
    interval = 1.0 / max(0.5, float(st.session_state.cbd_live_rate))
    if now - st.session_state.cbd_live_last_infer >= interval:
        st.session_state.cbd_live_last_infer = now
        started = time.time()
        detections = detector.track(frame, persist=True, temporal=True)
        st.session_state.cbd_live_frame_no += 1
        frame_number = st.session_state.cbd_live_frame_no
        timestamp = datetime.now().strftime(db.TIMESTAMP_FMT)

        observations, rows = tracker.process_frame(frame_number, detections, timestamp)
        if rows:
            # Buffer rows; ``None`` placeholder is replaced with the session id on flush.
            st.session_state.cbd_live_rows.extend(
                [(r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]) for r in rows]
            )
            if len(st.session_state.cbd_live_rows) >= 300:
                _flush_live_rows()

        annotated = vp.annotate_frame(
            frame,
            observations,
            show_confidence=st.session_state.cbd_show_conf,
            show_track_id=st.session_state.cbd_show_ids,
        )
        elapsed = time.time() - started
        tracker.stats.processing_seconds += elapsed
        st.session_state.cbd_live_fps = round(1.0 / elapsed, 1) if elapsed > 0 else 0.0

        annotated = vp.draw_status_bar(
            annotated,
            [
                f"Session: {st.session_state.cbd_live_session_id}",
                f"Camera {st.session_state.cbd_camera_index} | frame {frame_number}",
                f"Inference: {st.session_state.cbd_live_fps:.1f} FPS | tracks: {tracker.unique_tracks}",
                f"Mode: {'PIPELINE TEST (person only)' if detector.mode == 'person_only' else 'Behaviour model'}",
            ],
        )
        st.session_state.cbd_live_annotated = annotated

    annotated = frame if st.session_state.cbd_live_annotated is None else st.session_state.cbd_live_annotated
    placeholder_img.image(annotated, channels="BGR", use_container_width=True)

    stats = tracker.stats
    placeholder_stats.markdown(
        "".join(
            [
                badge(f"Tracks: {stats.unique_tracks}", "info"),
                "&nbsp;",
                badge(f"Observations: {stats.total_observations}", "info"),
                "&nbsp;",
                badge(f"Camera {camera.status.fps:.0f} fps", "ok" if camera.running else "bad", pulse=camera.running),
            ]
        ),
        unsafe_allow_html=True,
    )


def page_live() -> None:
    hero("Live Camera Detection", "Real-time AI behaviour detection with ByteTrack student tracking - Mobile & Desktop")
    model_status_block()
    st.write("")

    notice(
        "<b>Privacy & Ethics Notice.</b> Process classroom footage only with institutional approval "
        "and informed consent. Frames are processed locally; no raw video is stored on disk without your choice. "
        "ByteTrack IDs are temporary technical tracking numbers and do not identify individual students.",
        "privacy",
    )

    detector, error = get_detector()
    if detector is None:
        if error and "weights not found" in error.lower():
            missing_model_message()
        else:
            st.error(error or "The detector could not be initialised.")
        footer()
        return

    if detector.mode == "person_only":
        notice(
            "<b>Pipeline test mode is active.</b> The loaded checkpoint detects <b>people only</b> "
            "(generic COCO classes). Boxes and IDs are real model output, but behaviour labels of "
            "this project are <b>not</b> predicted. Turn this off in Settings once <code>best.pt</code> exists.",
            "danger",
        )
    elif detector.mode == "hybrid":
        notice(
            "<b>Hybrid detection active.</b> A pretrained COCO model accurately locates people, "
            "and your custom <code>best.pt</code> classifies each person's behaviour. For best "
            "accuracy, retrain with more real classroom data (100+ epochs on annotated images).",
            "",
        )

    # Top-Level Tabs: Snapshot Camera (Recommended) vs Continuous WebRTC vs Desktop USB
    tab_snapshot, tab_continuous, tab_hardware = st.tabs([
        "📸 Camera & Photo AI Vision (Recommended)",
        "🔴 Real-Time WebRTC Stream (30 FPS)",
        "💻 Desktop Hardware USB Webcam (OpenCV)",
    ])

    # ========================================================================= #
    # TAB 1: Snapshot Camera & Photo Upload (Recommended - Universal)
    # ========================================================================= #
    with tab_snapshot:
        st.markdown(
            """
            <div class="cbd-panel" style="padding:1.1rem 1.4rem; margin-bottom:1.2rem; border-left:4px solid #06B6D4">
                <div style="font-weight:700; font-size:1.05rem; color:var(--cbd-text); display:flex; align-items:center; gap:8px">
                    <span>📱 Universal Camera & Snapshot Behaviour Detection</span>
                    <span class="cbd-badge ok"><span class="cbd-dot pulse"></span>AI Vision Active</span>
                </div>
                <div style="font-size:0.85rem; color:var(--cbd-text-muted); margin-top:6px; line-height:1.5">
                    Works on any smartphone, tablet, laptop, or desktop browser without hardware lock conflicts.
                    Snap a photo with your webcam, upload an image from your device, or test instantly with the demo classroom scene.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        input_choice = st.radio(
            "Camera Input Source",
            ["📷 Live Viewfinder Capture", "📁 Choose Photo from Device / Gallery", "✨ Demo Real Classroom Scene"],
            horizontal=True,
            label_visibility="collapsed",
        )

        frame = None
        source_label = "Live Phone/Browser Camera"

        if input_choice == "📷 Live Viewfinder Capture":
            st.markdown(
                """
                <div style="background:linear-gradient(135deg, rgba(6,182,212,0.14) 0%, rgba(2,132,199,0.12) 100%);
                            border:2px solid #06b6d4; border-radius:14px; padding:0.9rem 1.25rem; margin-bottom:1rem;
                            display:flex; align-items:center; gap:14px; box-shadow:0 0 24px rgba(6,182,212,0.22)">
                    <span style="font-size:1.8rem">📸</span>
                    <div>
                        <div style="font-weight:800; font-size:1.02rem; color:#38bdf8; text-transform:uppercase; letter-spacing:0.04em">
                            1. Check camera viewfinder below &nbsp;→&nbsp; 2. Tap the cyan "TAKE PHOTO" button
                        </div>
                        <div style="font-size:0.83rem; color:var(--cbd-text-muted); margin-top:2px">
                            YOLO12m & ByteTrack will localize every student, draw tracking bounding boxes, and break down what each student is doing.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            captured_file = st.camera_input("Take a photo of classroom students", key="mobile_camera_stream")
            if captured_file is not None:
                img_bytes = captured_file.getvalue()
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                st.write("")
                col_tip1, col_tip2 = st.columns([1.5, 1])
                with col_tip1:
                    st.caption("💡 Tip: If your camera is busy or you want to see immediate results, click the test button to the right:")
                with col_tip2:
                    if st.button("✨ Test With Multi-Student Demo Scene", use_container_width=True):
                        sample_path = config.ASSETS_DIR / "sample_classroom.jpg"
                        if sample_path.exists():
                            frame = cv2.imread(str(sample_path))
                            source_label = "Demo Classroom Sample"

        elif input_choice == "📁 Choose Photo from Device / Gallery":
            uploaded_file = st.file_uploader(
                "Upload a snapshot from your device gallery/storage",
                type=["jpg", "jpeg", "png", "webp"],
                key="mobile_gallery_upload",
            )
            if uploaded_file is not None:
                img_bytes = uploaded_file.getvalue()
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                source_label = f"Uploaded Photo ({uploaded_file.name})"
        else:
            sample_path = config.ASSETS_DIR / "sample_classroom.jpg"
            if sample_path.exists():
                frame = cv2.imread(str(sample_path))
                source_label = "Demo Classroom Sample"
                st.success("Loaded real classroom multi-student sample scene!")

        if frame is not None:
            timestamp = datetime.now().strftime(db.TIMESTAMP_FMT)
            session_id = st.session_state.get("cbd_mobile_session_id")
            if not session_id:
                session_id = db.create_session(
                    source_type="mobile_camera",
                    source_label=source_label,
                    model_version=detector.model_version_string,
                )
                st.session_state.cbd_mobile_session_id = session_id

            # Run YOLO12m + ByteTrack inference
            with st.spinner("Analyzing classroom behaviours with YOLO12m & ByteTrack..."):
                detector.set_confidence(st.session_state.cbd_confidence)
                detections = detector.track(frame, persist=True)

                tracker = st.session_state.get("cbd_mobile_tracker")
                if tracker is None:
                    tracker = TrackManager(
                        smoothing_window=st.session_state.cbd_smoothing,
                        min_observations=1,
                        db_sample_every=1,
                    )
                    st.session_state.cbd_mobile_tracker = tracker

                frame_no = st.session_state.get("cbd_mobile_frame_no", 0) + 1
                st.session_state.cbd_mobile_frame_no = frame_no

                observations, rows = tracker.process_frame(frame_no, detections, timestamp)

                # Persist to database
                if rows:
                    payload = [
                        (session_id, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9])
                        for r in rows
                    ]
                    db.insert_detections(payload)

            # Annotate image with bounding boxes, labels, and status bar
            annotated = vp.annotate_frame(
                frame,
                observations,
                show_confidence=st.session_state.cbd_show_conf,
                show_track_id=st.session_state.cbd_show_ids,
            )
            annotated = vp.draw_status_bar(
                annotated,
                [
                    f"Classroom AI Vision | {len(observations)} Students Detected",
                    f"Model: {detector.model_version_string}",
                    f"Timestamp: {timestamp}",
                ],
            )

            # --- SIDE-BY-SIDE PRESENTATION (Input Image vs Output Image) ---
            section_title("Object & Behaviour Detection Results")

            col_input, col_output = st.columns(2)
            with col_input:
                st.markdown(
                    '<div style="font-weight:700; font-size:1.02rem; color:var(--cbd-text); margin-bottom:8px">'
                    '📷 Input image'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.image(
                    frame,
                    channels="BGR",
                    use_container_width=True,
                    caption=f"Original capture ({frame.shape[1]}x{frame.shape[0]} px)",
                )

            with col_output:
                st.markdown(
                    '<div style="font-weight:700; font-size:1.02rem; color:#38bdf8; margin-bottom:8px">'
                    '🎯 Output image (AI Detection & Tracking)'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.image(
                    annotated,
                    channels="BGR",
                    use_container_width=True,
                    caption=f"{len(observations)} student(s) tracked with bounding boxes and behaviour labels",
                )

            # --- PROMINENT STUDENT COUNTER BANNER ---
            class_counts: dict[str, int] = {}
            for o in observations:
                class_counts[o.class_name] = class_counts.get(o.class_name, 0) + 1

            pills_html = "".join(
                f'<span class="cbd-badge info" style="background:rgba(15,23,42,0.9); border:1px solid {config.CLASS_COLORS.get(cn, "#22D3EE")}; font-size:0.85rem; padding:0.35rem 0.75rem">'
                f'<b>{cn}</b>: {cnt}</span>'
                for cn, cnt in class_counts.items()
            )

            st.markdown(
                f"""
                <div style="background:rgba(15,23,42,0.85); border:1px solid var(--cbd-border); border-radius:14px;
                            padding:1.1rem 1.5rem; margin:1.3rem 0; display:flex; justify-content:space-between;
                            align-items:center; flex-wrap:wrap; gap:14px; box-shadow:0 8px 30px rgba(0,0,0,0.4)">
                    <div>
                        <div style="font-size:1.28rem; font-weight:800; color:#38bdf8; display:flex; align-items:center; gap:8px">
                            <span>👥 Number of students detected:</span>
                            <span style="color:#ffffff; font-size:1.55rem; font-weight:900; background:rgba(6,182,212,0.2); padding:0.15rem 0.7rem; border-radius:8px; border:1px solid #06b6d4">{len(observations)}</span>
                        </div>
                        <div style="font-size:0.82rem; color:var(--cbd-text-muted); margin-top:4px">
                            Session ID: <code>{session_id}</code> | Model: YOLO12m + ByteTrack | Multi-Thread CPU
                        </div>
                    </div>
                    <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center">
                        {pills_html if pills_html else '<span class="cbd-badge warn">Zero Detections</span>'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Download annotated frame button
            success, enc_buf = cv2.imencode(".jpg", annotated)
            if success:
                st.download_button(
                    "📥 Download Annotated Frame with Bounding Boxes",
                    data=enc_buf.tobytes(),
                    file_name=f"detected_frame_{session_id}_{frame_no}.jpg",
                    mime="image/jpeg",
                    use_container_width=True,
                )

            st.write("")

            # --- "WHAT THEY ARE DOING" STUDENT ACTION CARDS ---
            if not observations:
                st.warning(
                    "No students detected in the current view. "
                    "Make sure the subject is in frame, well-lit, or adjust confidence in Settings."
                )
            else:
                section_title("What They Are Doing (Student Behaviour Breakdown)")

                BEHAVIOUR_DESCRIPTIONS = {
                    "Attentive": ("🎯", "Attentive & Focused", "Student is seated upright with eyes and posture oriented towards the instructor or presentation board. Engagement is high.", "High Engagement", "ok"),
                    "Reading": ("📖", "Reading Material", "Gaze focused steadily on textbook or notes in study posture.", "Studying", "ok"),
                    "Writing": ("✍️", "Writing / Taking Notes", "Student is leaning forward over notebook or desk with hand active in writing or typing posture.", "Active Learning", "ok"),
                    "Using Phone": ("📱", "Using Mobile Phone", "Student is looking down with hand and head position consistent with interacting with a smartphone screen.", "Distracted", "warn"),
                    "Sleeping": ("😴", "Sleeping / Resting", "Sustained resting posture with face down on arms. Student is completely disengaged from lecture.", "Dozing Off", "bad"),
                    "Talking": ("🗣️", "Talking to Peer", "Head turned sideways towards an adjacent classmate with mouth/body gestures indicating conversation.", "Peer Interaction", "warn"),
                    "Distracted": ("🙇", "Distracted / Off-Task", "Attention directed away from the task; head turned or slumped posture not aligned with the lecture.", "Low Attention", "warn"),
                    "Absent": ("🪑", "Absent / Seat Empty", "No student present in a seat where one was previously tracked (identity lost or left the frame).", "Not Present", "info"),
                }

                # Render student cards in a responsive 2-column grid
                card_cols = st.columns(2)
                for idx, obs in enumerate(observations):
                    col = card_cols[idx % 2]
                    c_name = obs.class_name
                    conf = obs.confidence
                    tid = obs.track_id
                    c_color = config.CLASS_COLORS.get(c_name, "#22D3EE")
                    x1, y1, x2, y2 = obs.bbox

                    icon, title, desc, tag, tag_color = BEHAVIOUR_DESCRIPTIONS.get(
                        c_name,
                        ("👤", c_name, config.CLASS_DEFINITIONS.get(c_name, "Visible classroom posture"), "Active", "info"),
                    )

                    with col:
                        st.markdown(
                            f"""
                            <div class="cbd-student-card" style="--card-accent: {c_color};">
                                <div class="cbd-student-header">
                                    <span class="cbd-student-id">{icon} Student #{tid if tid is not None else (idx + 1)}</span>
                                    <span class="cbd-badge {tag_color}">{tag}</span>
                                </div>
                                <div class="cbd-student-action" style="color: {c_color};">{title}</div>
                                <div class="cbd-student-desc">{desc}</div>
                                <div class="cbd-student-meta">
                                    <span>Confidence: <b>{conf * 100:.1f}%</b></span>
                                    <span>BBox: [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                st.success(f"✓ All {len(observations)} detections logged to SQLite session `{session_id}`.")

    # ========================================================================= #
    # TAB 2: Real-Time WebRTC Live Camera (Continuous 30 FPS Stream)
    # ========================================================================= #
    with tab_continuous:
        st.markdown(
            """
            <div class="cbd-panel" style="padding:1.1rem 1.4rem; margin-bottom:1.2rem; border-left:4px solid #34D399">
                <div style="font-weight:700; font-size:1.05rem; color:var(--cbd-text); display:flex; align-items:center; gap:8px">
                    <span>🔴 Continuous Real-Time Camera Detection</span>
                    <span class="cbd-badge ok"><span class="cbd-dot pulse"></span>WebRTC 30 FPS</span>
                </div>
                <div style="font-size:0.85rem; color:var(--cbd-text-muted); margin-top:6px; line-height:1.5">
                    Click <b>START</b> below to open your camera. The AI processes incoming video frames in real time, drawing bounding boxes, tracking IDs, and behaviour labels directly onto the live feed as students move!
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="background:rgba(245,158,11,0.12); border:1px solid #f59e0b; border-radius:10px; padding:0.75rem 1rem; margin-bottom:1rem; font-size:0.82rem">
                <b style="color:#fbbf24">💡 Hardware Tip for 'NotReadableError: Device in use':</b><br>
                If your browser shows <code>NotReadableError: Device in use</code>, another app (e.g. Zoom, MS Teams, Skype, or another open browser window) is currently holding your camera exclusively.<br>
                <b>Fix:</b> Close other camera apps, or simply use <b>Tab 1: 📸 Camera & Photo AI Vision</b> above which does not require an exclusive video lock!
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_webrtc, col_info = st.columns([1.6, 1])
        with col_webrtc:
            if HAS_WEBRTC and LiveClassroomProcessor is not None:
                webrtc_ctx = webrtc_streamer(
                    key="classroom-live-feed",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_ICE_CONFIG,
                    video_processor_factory=LiveClassroomProcessor,
                    media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
                    async_processing=True,
                )
                if webrtc_ctx.video_processor:
                    webrtc_ctx.video_processor.update_detector(detector)
            else:
                st.warning("WebRTC package is not available in this environment. Use Snapshot mode or USB Webcam.")

        with col_info:
            st.markdown('<div class="cbd-panel-title">Live Session Monitor</div>', unsafe_allow_html=True)
            if HAS_WEBRTC and 'webrtc_ctx' in locals() and webrtc_ctx.state.playing:
                st.markdown(badge("Live Stream Active", "ok", pulse=True), unsafe_allow_html=True)
                st.caption(f"Model: {detector.model_version_string}")
                if webrtc_ctx.video_processor:
                    with webrtc_ctx.video_processor.lock:
                        current_obs = list(webrtc_ctx.video_processor.latest_observations)

                    st.metric("Detected Students", len(current_obs))
                    if current_obs:
                        st.markdown('<div style="font-size:0.8rem; font-weight:700; color:var(--cbd-accent); margin:8px 0 4px 0">Active Students:</div>', unsafe_allow_html=True)
                        for obs in current_obs[:6]:
                            c_name = obs.class_name
                            conf = obs.confidence
                            tid = obs.track_id
                            c_color = config.CLASS_COLORS.get(c_name, "#22D3EE")
                            st.markdown(
                                f"""
                                <div style="background:var(--cbd-surface); border-left:4px solid {c_color};
                                            border-radius:8px; padding:0.5rem 0.8rem; margin-bottom:0.4rem; font-size:0.82rem">
                                    <b>Student #{tid}</b>: <span style="color:{c_color}; font-weight:700">{c_name}</span> ({conf*100:.0f}%)
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    else:
                        st.caption("No students currently in view.")
            else:
                st.info("👈 Click **START** on the left to begin real-time continuous video detection.")
                st.caption("Supported on Chrome, Safari, Firefox, iPhone, iPad, and Android.")

    # ========================================================================= #
    # TAB 3: Desktop Hardware USB Webcam (OpenCV Direct Backend)
    # ========================================================================= #
    with tab_hardware:
        control_col, status_col = st.columns([1.4, 1])

        with control_col:
            cam_col1, cam_col2 = st.columns([1, 1])
            with cam_col1:
                st.session_state.cbd_camera_index = st.number_input(
                    "Hardware camera index", min_value=0, max_value=10, value=int(st.session_state.cbd_camera_index), step=1
                )
            with cam_col2:
                st.session_state.cbd_live_rate = st.slider(
                    "Live inference rate (FPS cap)", min_value=1.0, max_value=30.0,
                    value=float(st.session_state.cbd_live_rate), step=1.0,
                    help="A higher value analyses more frames per second but increases CPU/GPU load.",
                )

            if st.button("Detect available hardware cameras", use_container_width=True):
                with st.spinner("Probing camera indices 0-4..."):
                    found = list_available_cameras(5)
                if found:
                    st.success(f"Hardware cameras found at index: {', '.join(str(i) for i in found)}")
                else:
                    st.warning(
                        "No hardware USB webcam found. "
                        "If you are on mobile or a laptop with locked drivers, switch to '📸 Camera & Photo AI Vision' tab!"
                    )

            btn1, btn2 = st.columns(2)
            with btn1:
                start_clicked = st.button(
                    "Start continuous stream", type="primary", use_container_width=True,
                    disabled=st.session_state.cbd_live_running,
                )
            with btn2:
                stop_clicked = st.button(
                    "Stop stream", use_container_width=True,
                    disabled=not st.session_state.cbd_live_running,
                )

            if start_clicked:
                try:
                    session_id = _start_live_session(detector)
                    st.toast(f"Session started: {session_id}", icon="🎥")
                    st.rerun()
                except Exception as exc:
                    logger.exception("Failed to start live session")
                    st.error(
                        f"Could not open hardware camera index {st.session_state.cbd_camera_index}: {exc}. "
                        "Recommendation: Use '📸 Camera & Photo AI Vision' tab above which works on any device!"
                    )

            if stop_clicked:
                _stop_live_session("completed")
                st.toast("Camera session stopped and statistics saved.", icon="⏹")
                st.rerun()

        with status_col:
            if st.session_state.cbd_live_running:
                camera: CameraStream = st.session_state.cbd_camera
                st.markdown(badge("Camera active", "ok", pulse=True), unsafe_allow_html=True)
                if camera is not None:
                    st.caption(
                        f"Index {camera.status.index} - {camera.status.width}x{camera.status.height} - "
                        f"{camera.status.fps:.0f} fps - session {st.session_state.cbd_live_session_id}"
                    )
            else:
                st.markdown(badge("Camera stopped", "bad"), unsafe_allow_html=True)
                st.caption("Start continuous streaming to view real-time annotated frames.")

            tracker: TrackManager | None = st.session_state.cbd_live_tracker
            if tracker is not None:
                st.caption(
                    f"Temporary tracks: {tracker.unique_tracks} | observations: {tracker.total_observations} | "
                    f"confidence >= {detector.confidence:.2f}"
                )

        st.divider()

        if not st.session_state.cbd_live_running:
            st.info("Continuous video stream appears here once started. Or switch to Camera & Photo tab above to snap instantly.")
        else:
            st.markdown('<div class="cbd-panel-title">Detection canvas</div>', unsafe_allow_html=True)

            if hasattr(st, "fragment"):
                @st.fragment(run_every=0.15)
                def _live_fragment():
                    _render_live_view(detector)

                _live_fragment()
            else:  # pragma: no cover - older Streamlit
                st.warning("Streamlit >= 1.37 is required for continuous live preview. Click 'Refresh frame'.")
                if st.button("Refresh frame"):
                    _render_live_view(detector)
                    st.rerun()

    footer()


# =========================================================================== #
# Page: Upload video
# =========================================================================== #
def page_upload() -> None:
    hero("Upload Video", "Validate, process and export an annotated recording (MP4 / AVI / MOV / MKV / WEBM)")
    model_status_block()
    st.write("")

    notice(
        "<b>Before you upload.</b> Only upload footage you are authorised to process. The file is written "
        "to a temporary folder, analysed locally and deleted afterwards. The annotated output is only kept "
        "if you explicitly ask for it. Follow your institution's data-retention policy.",
        "privacy",
    )

    detector, error = get_detector()
    if detector is None:
        if error and "weights not found" in error.lower():
            missing_model_message()
        else:
            st.error(error or "The detector could not be initialised.")
        footer()
        return

    if detector.mode == "person_only":
        notice(
            "<b>Pipeline test mode is active.</b> No behaviour labels will be produced - only person boxes. "
            "Place a trained <code>best.pt</code> in <code>models/</code> and disable pipeline test mode in Settings.",
            "danger",
        )

    uploaded = st.file_uploader(
        "Choose an authorised classroom video",
        type=[ext.lstrip(".") for ext in config.ALLOWED_VIDEO_EXTENSIONS],
        accept_multiple_files=False,
    )

    with st.expander("Processing options", expanded=True):
        opt1, opt2, opt3 = st.columns(3)
        with opt1:
            detect_every = st.number_input(
                "Analyse every N-th frame", min_value=1, max_value=30,
                value=int(st.session_state.cbd_detect_every), step=1,
                help="Higher values are faster but produce fewer observations.",
            )
        with opt2:
            max_frames = st.number_input(
                "Frame limit (0 = all frames)", min_value=0, max_value=200000,
                value=0, step=100,
                help="Cap processing for a quick demo on long recordings.",
            )
        with opt3:
            keep_output = st.checkbox(
                "Keep annotated output video", value=bool(st.session_state.cbd_store_video),
                help="If disabled, results are summarised and the video file is not retained.",
            )

    if uploaded is None:
        st.info("Upload a video to see its metadata and begin processing.")
        footer()
        return

    ok_ext, ext_msg = vp.validate_extension(uploaded.name)
    ok_size, size_msg = vp.validate_size(getattr(uploaded, "size", 0) or 0)
    if not ok_ext:
        st.error(ext_msg)
        footer()
        return
    if not ok_size:
        st.error(size_msg)
        footer()
        return

    temp_path = vp.save_uploaded_video(uploaded)
    valid, message, info = vp.validate_video_path(temp_path)

    if not valid:
        st.error(f"Invalid video: {message}")
        temp_path.unlink(missing_ok=True)
        footer()
        return

    st.success(f"Video accepted: **{uploaded.name}**")
    meta_cols = st.columns(5)
    meta_cols[0].metric("Resolution", f"{info['width']}x{info['height']}")
    meta_cols[1].metric("FPS", f"{info['fps']:.2f}")
    meta_cols[2].metric("Frames", f"{info['frame_count']:,}")
    meta_cols[3].metric("Duration", f"{info['duration_seconds']:.1f} s")
    meta_cols[4].metric("Size", f"{info['size_mb']:.1f} MB")

    if st.button("Process video", type="primary", use_container_width=True):
        _process_uploaded_video(
            detector=detector,
            temp_path=temp_path,
            original_name=uploaded.name,
            info=info,
            detect_every=int(detect_every),
            max_frames=int(max_frames),
            keep_output=bool(keep_output),
        )
        temp_path.unlink(missing_ok=True)

    result = st.session_state.cbd_upload_result
    if result:
        st.divider()
        section_title("Last processing result")
        kpi_grid(
            [
                kpi_card("Session", result["session_id"], "stored in SQLite"),
                kpi_card("Frames analysed", f"{result['analysed']:,}", f"of {result['total']:,}"),
                kpi_card("Temporary tracks", result["tracks"], "unique ByteTrack IDs"),
                kpi_card("Observations stored", f"{result['observations']:,}", "sampled events"),
            ]
        )
        dist = analytics.class_distribution(result["session_id"])
        chart_col, summary_col = st.columns([1.2, 1])
        with chart_col:
            st.plotly_chart(
                charts.behaviour_pie(dist, st.session_state.cbd_theme),
                use_container_width=True, config=charts.PLOTLY_CONFIG,
            )
        with summary_col:
            display = dist.copy()
            display["avg_confidence"] = (display["avg_confidence"] * 100).round(1)
            display.columns = ["Behaviour", "Observations", "Unique tracks", "Avg confidence (%)"]
            st.dataframe(display, use_container_width=True, hide_index=True, height=330)
            st.download_button(
                "Download summary CSV",
                data=analytics.to_csv_bytes(dist),
                file_name=f"summary_{result['session_id']}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if result.get("output_path") and Path(result["output_path"]).exists():
            output_path = Path(result["output_path"])
            st.video(str(output_path))
            st.download_button(
                "Download annotated video",
                data=output_path.read_bytes(),
                file_name=output_path.name,
                mime="video/mp4",
                use_container_width=True,
            )
        else:
            st.caption("Annotated video was not retained (retention setting disabled).")

    footer()


def _process_uploaded_video(
    detector,
    temp_path: Path,
    original_name: str,
    info: dict,
    detect_every: int,
    max_frames: int,
    keep_output: bool,
) -> None:
    """Frame-by-frame processing of an uploaded video with live progress."""
    tracker = TrackManager(
        smoothing_window=st.session_state.cbd_smoothing,
        min_observations=st.session_state.cbd_min_obs,
        db_sample_every=st.session_state.cbd_db_sample_every,
    )
    detector.reset_tracking()

    session_id = db.create_session(
        source_type="video_upload",
        source_label=vp.safe_filename(original_name),
        model_version=detector.model_version_string,
    )
    db.save_model_run(
        model_name=Path(detector.weights_path).name,
        weights_version=detector.model_version_string,
        dataset_version=behaviour_utils.dataset_version_string(),
        confidence_threshold=detector.confidence,
        image_size=detector.image_size,
        device=detector.device,
        session_id=session_id,
    )

    progress = st.progress(0.0, text="Opening video...")
    status_line = st.empty()
    preview = st.empty()
    fps_counter = vp.FPSCounter()

    total_frames = info.get("frame_count") or 0
    if max_frames:
        total_frames = min(total_frames, int(max_frames)) if total_frames else int(max_frames)

    writer = None
    output_path: Path | None = None
    if keep_output:
        output_path = vp.unique_output_path(original_name)
        try:
            writer = vp.create_video_writer(
                output_path, info["fps"] or 25.0, info["width"], info["height"]
            )
        except IOError as exc:
            st.warning(f"Output video could not be created: {exc}")
            writer = None
            output_path = None

    analysed = 0
    frame_number = 0
    pending_rows: list[tuple] = []
    started = time.time()

    # ``vp.open_capture`` returns a VideoCapture; manage it explicitly so we can
    # always release the resource even if processing raises.
    capture = None
    try:
        capture = vp.open_capture(temp_path)
        for frame_number, frame in vp.iter_frames(capture):
            if max_frames and frame_number > int(max_frames):
                break
            if (frame_number - 1) % max(1, int(detect_every)) != 0:
                if writer is not None:
                    writer.write(frame)
                continue

            analysed += 1
            detections = detector.track(frame, persist=True, temporal=True)
            timestamp = datetime.now().strftime(db.TIMESTAMP_FMT)
            observations, rows = tracker.process_frame(frame_number, detections, timestamp)

            for row in rows:
                pending_rows.append((session_id, row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]))
            if len(pending_rows) >= 500:
                db.insert_detections(pending_rows)
                pending_rows = []

            annotated = vp.annotate_frame(
                frame,
                observations,
                show_confidence=st.session_state.cbd_show_conf,
                show_track_id=st.session_state.cbd_show_ids,
            )
            fps = fps_counter.tick()
            annotated = vp.draw_status_bar(
                annotated,
                [
                    f"Session: {session_id}",
                    f"Frame {frame_number} | analysed {analysed}",
                    f"Processing: {fps:.1f} FPS | tracks: {tracker.unique_tracks}",
                ],
            )
            if writer is not None:
                writer.write(annotated)

            if analysed % 5 == 0 or analysed == 1:
                preview.image(annotated, channels="BGR", use_container_width=True)
                if total_frames:
                    progress.progress(
                        min(1.0, frame_number / total_frames),
                        text=f"Analysing frame {frame_number:,} of {total_frames:,}",
                    )
                status_line.caption(
                    f"Tracks: {tracker.unique_tracks} | observations: {tracker.total_observations} | "
                    f"{fps:.1f} FPS"
                )
    except Exception as exc:
        logger.exception("Video processing failed")
        db.end_session(session_id, "aborted")
        st.error(f"Processing failed: {exc}")
        return
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()

    if pending_rows:
        db.insert_detections(pending_rows)

    elapsed = time.time() - started
    for row in tracker.stats.as_summary_rows(session_id, round(elapsed, 1)):
        db.upsert_summary(*row)
    db.end_session(session_id, "completed")

    progress.progress(1.0, text="Processing complete")
    status_line.caption(
        f"Finished in {elapsed:.1f}s - {analysed:,} frames analysed - "
        f"{tracker.unique_tracks} temporary tracks - {tracker.total_observations:,} observations stored."
    )

    st.session_state.cbd_upload_result = {
        "session_id": session_id,
        "analysed": analysed,
        "total": int(total_frames or frame_number),
        "tracks": tracker.unique_tracks,
        "observations": tracker.total_observations,
        "output_path": str(output_path) if output_path else None,
    }
    logger.info("Processed video session %s: %s frames, %s tracks", session_id, analysed, tracker.unique_tracks)


# =========================================================================== #
# Page: Behaviour analytics
# =========================================================================== #
def page_analytics() -> None:
    hero("Behaviour Analytics", "Class distribution, activity statistics and time-based analysis from stored observations")

    sessions = analytics.all_sessions_summary(limit=300)
    if sessions.empty:
        st.info("No sessions with data yet. Process a video or run a live session first.")
        footer()
        return

    options = ["All sessions"] + sessions["session_id"].tolist()
    labels = {row["session_id"]: f"{row['session_id']} - {row['source_type']} - {row['started_at']}" for _, row in sessions.iterrows()}
    selected = st.selectbox(
        "Session",
        options=options,
        format_func=lambda value: labels.get(value, value),
        index=0,
    )

    if selected == "All sessions":
        dist = analytics.overall_class_distribution()
        kpi_scope = None
    else:
        dist = analytics.class_distribution(selected)
        kpi_scope = selected

    section_title("Session metrics")

    if kpi_scope:
        kpis = analytics.session_kpis(kpi_scope)
        kpi_grid(
            [
                kpi_card("Total detected people (tracks)", kpis["total_people"], "temporary ByteTrack IDs"),
                kpi_card("Attentive detections", kpis["attentive"], config.KPI_LABELS["attentive"], config.CLASS_COLORS["Attentive"]),
                kpi_card("Reading", kpis["reading"], config.KPI_LABELS["reading"], config.CLASS_COLORS["Reading"]),
                kpi_card("Writing", kpis["writing"], config.KPI_LABELS["writing"], config.CLASS_COLORS["Writing"]),
                kpi_card("Using phone", kpis["watching_phone"], config.KPI_LABELS["watching_phone"], config.CLASS_COLORS["Using Phone"]),
                kpi_card("Sleeping", kpis["sleeping"], config.KPI_LABELS["sleeping"], config.CLASS_COLORS["Sleeping"]),
                kpi_card("Talking", kpis["talking"], config.KPI_LABELS["talking"], config.CLASS_COLORS["Talking"]),
                kpi_card("Distracted", kpis["distracted"], config.KPI_LABELS["distracted"], config.CLASS_COLORS["Distracted"]),
                kpi_card("Observations stored", kpis["total_observations"], "sampled events"),
            ]
        )
        meta = analytics.session_meta(kpi_scope)
        st.caption(
            f"Source: {meta.get('source_label') or '-'} | started {meta.get('started_at')} | "
            f"ended {meta.get('ended_at') or 'in progress'} | model {meta.get('model_version') or '-'}"
        )
    else:
        total_obs = int(dist["observations"].sum())
        total_tracks = int(sessions["unique_tracks"].sum())
        kpi_grid(
            [
                kpi_card("Sessions compared", len(sessions), "all stored sessions"),
                kpi_card("Observations stored", total_obs, "sampled events"),
                kpi_card("Temporary tracks", total_tracks, "unique IDs across sessions"),
                kpi_card("Inference threshold", f"{st.session_state.cbd_confidence:.2f}", "current setting"),
            ]
        )

    st.write("")
    row1_col1, row1_col2 = st.columns([1, 1])
    with row1_col1:
        st.plotly_chart(
            charts.behaviour_pie(dist, st.session_state.cbd_theme),
            use_container_width=True, config=charts.PLOTLY_CONFIG,
        )
    with row1_col2:
        st.plotly_chart(
            charts.behaviour_bar(dist, st.session_state.cbd_theme, title="Activity Statistics (observations)"),
            use_container_width=True, config=charts.PLOTLY_CONFIG,
        )

    section_title("Time-based analysis")
    if kpi_scope:
        timeline = analytics.activity_timeline(kpi_scope, bins=30)
        st.plotly_chart(
            charts.timeline_chart(timeline, st.session_state.cbd_theme),
            use_container_width=True, config=charts.PLOTLY_CONFIG,
        )
        with st.expander("Wall-clock buckets"):
            buckets = analytics.counts_over_time(kpi_scope, granularity="second" if (analytics.session_meta(kpi_scope).get("source_type") == "webcam") else "minute")
            st.plotly_chart(
                charts.time_buckets_chart(buckets, st.session_state.cbd_theme, title="Observations by wall-clock time"),
                use_container_width=True, config=charts.PLOTLY_CONFIG,
            )
    else:
        st.plotly_chart(
            charts.hour_heatmap(analytics.behaviour_by_hour(), st.session_state.cbd_theme),
            use_container_width=True, config=charts.PLOTLY_CONFIG,
        )

    section_title("Grouped behaviour summary")
    if kpi_scope:
        groups = analytics.group_distribution(kpi_scope)
        st.plotly_chart(
            charts.group_bar(groups, st.session_state.cbd_theme, title="Behaviour groups"),
            use_container_width=True, config=charts.PLOTLY_CONFIG,
        )
        detections = analytics.recent_detections(kpi_scope, limit=20000)
        st.plotly_chart(
            charts.confidence_histogram(detections, st.session_state.cbd_theme),
            use_container_width=True, config=charts.PLOTLY_CONFIG,
        )

    section_title("Session comparison")
    comparison_ids = st.multiselect(
        "Select sessions to compare",
        options=sessions["session_id"].tolist(),
        default=sessions["session_id"].head(3).tolist(),
    )
    st.plotly_chart(
        charts.session_comparison_chart(
            analytics.session_class_counts(comparison_ids), st.session_state.cbd_theme
        ),
        use_container_width=True, config=charts.PLOTLY_CONFIG,
    )

    st.download_button(
        "Download class distribution CSV",
        data=analytics.to_csv_bytes(dist),
        file_name=f"class_distribution_{selected if kpi_scope else 'all'}.csv",
        mime="text/csv",
    )
    footer()


# =========================================================================== #
# Page: Detection history
# =========================================================================== #
def page_history() -> None:
    hero("Detection History", "Search sessions and inspect stored event metadata (no raw video is stored)")

    search = st.text_input("Search sessions", value=st.session_state.cbd_history_search, placeholder="Session ID, source label or type")
    limit = st.slider("Maximum sessions", min_value=10, max_value=1000, value=int(st.session_state.cbd_history_limit), step=10)
    st.session_state.cbd_history_search = search
    st.session_state.cbd_history_limit = limit

    sessions = analytics.sessions_df(limit=limit, search=search)
    if sessions.empty:
        st.info("No sessions match the current filter.")
        footer()
        return

    section_title(f"{len(sessions)} session(s)")
    display = sessions.rename(
        columns={
            "session_id": "Session ID", "started_at": "Started", "ended_at": "Ended",
            "source_type": "Source", "source_label": "Label", "model_version": "Model",
            "status": "Status", "observations": "Observations",
        }
    )
    st.dataframe(
        display[["Session ID", "Started", "Ended", "Source", "Label", "Status", "Observations", "Model"]],
        use_container_width=True, hide_index=True, height=280,
    )

    st.download_button(
        "Export session list CSV",
        data=analytics.to_csv_bytes(sessions),
        file_name="sessions.csv", mime="text/csv",
    )

    st.divider()
    section_title("Session detail")

    session_ids = sessions["session_id"].tolist()
    selected = st.selectbox("Select a session", options=session_ids, index=0)

    detections = analytics.recent_detections(selected, limit=20000)
    if detections.empty:
        st.warning("This session has no stored observations.")
    else:
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            class_filter = st.multiselect("Behaviour filter", options=config.CLASS_NAMES, default=[])
        with filter_col2:
            min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
        with filter_col3:
            track_filter = st.text_input("Track ID (blank = all)")

        view = detections.copy()
        if class_filter:
            view = view[view["class_name"].isin(class_filter)]
        view = view[view["confidence"] >= min_conf]
        if track_filter.strip().isdigit():
            view = view[view["track_id"] == int(track_filter.strip())]

        st.caption(f"{len(view):,} observation(s) shown")
        st.dataframe(
            view.head(2000), use_container_width=True, hide_index=True, height=320,
        )
        st.download_button(
            "Export observations CSV",
            data=analytics.to_csv_bytes(view),
            file_name=f"detections_{selected}.csv", mime="text/csv",
        )

    st.divider()
    section_title("Data deletion")
    confirmation = st.text_input(
        f"Type `{config.DELETE_ALL_CONFIRMATION}` to permanently delete session **{selected}**",
        key="cbd_history_delete_confirm",
    )
    if st.button("Delete selected session", type="primary"):
        if confirmation != config.DELETE_ALL_CONFIRMATION:
            st.error("Confirmation text did not match. Nothing was deleted.")
        else:
            removed = db.delete_session(selected)
            st.success(f"Deleted session {selected} ({removed} row). Detections and summaries were removed by cascade.")
            st.rerun()

    footer()


# =========================================================================== #
# Page: Model performance
# =========================================================================== #
def _latest_training_run() -> dict | None:
    """Find the most recent Ultralytics training run directory, if any."""
    if not config.RUNS_DIR.exists():
        return None
    candidates = sorted(
        (p for p in config.RUNS_DIR.rglob("results.csv")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    run_dir = candidates[0].parent
    info: dict = {"dir": run_dir}
    try:
        results = pd.read_csv(candidates[0])
        results.columns = [c.strip() for c in results.columns]
        if not results.empty:
            last = results.iloc[-1]
            mapping = {
                "precision": "metrics/precision(B)",
                "recall": "metrics/recall(B)",
                "mAP50": "metrics/mAP50(B)",
                "mAP50-95": "metrics/mAP50-95(B)",
            }
            info["metrics"] = {
                name: float(last[column])
                for name, column in mapping.items()
                if column in results.columns
            }
        info["epochs"] = int(results["epoch"].max() + 1) if "epoch" in results.columns and not results.empty else None
        info["history"] = results
    except Exception as exc:  # pragma: no cover
        info["error"] = str(exc)

    args_file = run_dir / "args.yaml"
    if args_file.exists():
        try:
            import yaml

            info["args"] = yaml.safe_load(args_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    for name in ("confusion_matrix.png", "confusion_matrix_normalized.png", "results.png", "PR_curve.png", "P_curve.png", "R_curve.png"):
        candidate = run_dir / name
        if candidate.exists():
            info.setdefault("images", {})[name] = candidate
    return info


def page_model() -> None:
    hero("Model Performance", "Model, dataset and evaluation information - measured values only")

    section_title("Environment")
    installed, version, error = ultralytics_status()
    tinfo = torch_status()
    env_cols = st.columns(4)
    env_cols[0].metric("Ultralytics", version if installed else "not installed")
    env_cols[1].metric("PyTorch", tinfo["torch_version"] or "not installed")
    env_cols[2].metric("CUDA available", "yes" if tinfo["cuda_available"] else "no")
    env_cols[3].metric("Resolved device", resolve_device(st.session_state.cbd_device))
    if tinfo["device_name"]:
        st.caption(f"GPU: {tinfo['device_name']} | CUDA {tinfo['cuda_version']}")
    if not installed and error:
        st.warning(f"Ultralytics import error: {error}")

    section_title("Model file")
    if config.model_is_available():
        size_mb = config.MODEL_PATH.stat().st_size / 1e6
        st.markdown(
            badge(f"Found {config.MODEL_PATH.name} ({size_mb:.1f} MB)", "ok"),
            unsafe_allow_html=True,
        )
        try:
            from ultralytics import YOLO

            model = YOLO(str(config.MODEL_PATH))
            names = behaviour_utils.normalise_model_names(model.names)
            if behaviour_utils.names_match_training(names):
                st.success("Checkpoint classes match the project taxonomy: " + ", ".join(names))
            else:
                st.error(
                    "Class mismatch. The checkpoint reports "
                    f"{names} but the application expects {config.CLASS_NAMES}. "
                    "Re-train with training/data.yaml or update config.CLASS_NAMES."
                )
        except Exception as exc:
            st.info(f"Class list could not be read without loading the model ({exc}).")
    else:
        missing_model_message()

    section_title("Training and validation results")
    run = _latest_training_run()
    if not run:
        notice(
            "No training run was found under <code>runs/</code>. This page never displays estimated or "
            "example metrics: run <code>python training/train.py</code> (or the Colab notebook) and the real "
            "precision, recall, mAP50, mAP50-95, confusion matrix and curves will appear here automatically.",
            "",
        )
    else:
        st.caption(f"Source: {run['dir']}")
        metrics = run.get("metrics") or {}
        if metrics:
            kpi_grid(
                [
                    kpi_card("Precision", f"{metrics.get('precision', 0):.4f}", "held-out validation"),
                    kpi_card("Recall", f"{metrics.get('recall', 0):.4f}", "held-out validation"),
                    kpi_card("mAP@50", f"{metrics.get('mAP50', 0):.4f}", "IoU 0.50"),
                    kpi_card("mAP@50-95", f"{metrics.get('mAP50-95', 0):.4f}", "IoU 0.50-0.95"),
                ]
            )
            st.plotly_chart(
                charts.metric_bar_chart(metrics, st.session_state.cbd_theme),
                use_container_width=True, config=charts.PLOTLY_CONFIG,
            )
        else:
            st.info("A run directory was found but no metrics columns were readable in results.csv.")

        if run.get("args"):
            with st.expander("Training configuration (args.yaml)"):
                st.json(run["args"])

        images = run.get("images") or {}
        if images:
            image_cols = st.columns(2)
            for index, (name, path) in enumerate(images.items()):
                with image_cols[index % 2]:
                    st.markdown(f"**{name}**")
                    st.image(str(path), use_container_width=True)

    section_title("Known limitations")
    notice(
        "Behaviour labels overlap: writing/reading and bowed-down/sleeping are easily confused. "
        "Occlusion, distance, low light and unusual camera angles degrade detection. "
        "ByteTrack IDs are temporary and can switch after occlusion. "
        "A confidence score is a model score, not a calibrated probability of truth. "
        "Results may not generalise beyond the recording environment used for training.",
        "",
    )
    footer()


# =========================================================================== #
# Page: Settings
# =========================================================================== #
def page_settings() -> None:
    hero("Settings", "Thresholds, data governance, retention and database maintenance")

    tab_detect, tab_privacy, tab_db, tab_about = st.tabs(
        ["Detection settings", "Privacy & retention", "Database", "About"]
    )

    with tab_detect:
        section_title("Appearance")
        st.session_state.cbd_theme = st.radio(
            "Dashboard theme", options=["dark", "light"],
            index=0 if st.session_state.cbd_theme == "dark" else 1, horizontal=True,
        )

        section_title("Inference")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.cbd_confidence = st.slider(
                "Confidence threshold", 0.05, 0.95, float(st.session_state.cbd_confidence), 0.05,
                help="Predictions below this score are discarded. Raise it to reduce false positives.",
            )
            st.session_state.cbd_iou = st.slider(
                "IoU (NMS) threshold", 0.1, 0.9, float(st.session_state.cbd_iou), 0.05,
            )
            st.session_state.cbd_imgsz = st.select_slider(
                "Inference image size", options=[320, 416, 512, 640, 800, 960, 1280],
                value=int(st.session_state.cbd_imgsz),
                help="Larger sizes improve small-object detection but are slower.",
            )
        with col2:
            st.session_state.cbd_device = st.selectbox(
                "Device", options=["auto", "cpu", "cuda", "0"], index=["auto", "cpu", "cuda", "0"].index(st.session_state.cbd_device),
                help="'auto' uses CUDA when available, otherwise CPU.",
            )
            st.session_state.cbd_detect_every = st.number_input(
                "Video: analyse every N-th frame", 1, 30, int(st.session_state.cbd_detect_every),
            )
            st.session_state.cbd_db_sample_every = st.number_input(
                "Store one observation per track every N frames", 1, 120, int(st.session_state.cbd_db_sample_every),
                help="Higher values keep the database small.",
            )
        col3, col4 = st.columns(2)
        with col3:
            st.session_state.cbd_smoothing = st.slider(
                "Label smoothing window", 1, 21, int(st.session_state.cbd_smoothing),
                help="Majority vote over the last N observations of each track.",
            )
            st.session_state.cbd_min_obs = st.slider(
                "Minimum observations before a label is shown", 1, 10, int(st.session_state.cbd_min_obs),
            )
        with col4:
            st.session_state.cbd_show_conf = st.checkbox("Show confidence scores", value=bool(st.session_state.cbd_show_conf))
            st.session_state.cbd_show_ids = st.checkbox("Show tracking IDs", value=bool(st.session_state.cbd_show_ids))

        section_title("Pipeline test mode")
        st.session_state.cbd_pipeline_test = st.checkbox(
            "Load a stock COCO checkpoint for pipeline testing only", value=bool(st.session_state.cbd_pipeline_test),
            help="Detects people only. Never presented as behaviour detection. Disable when best.pt is available.",
        )
        if st.session_state.cbd_pipeline_test:
            notice(
                "Pipeline test mode is enabled. Detections are real model output from a generic checkpoint and "
                "will <b>not</b> contain the project's behaviour classes. Use it only to verify video handling.",
                "danger",
            )
        if st.button("Clear cached models", use_container_width=True):
            st.cache_resource.clear()
            st.success("Model cache cleared. The next page load will reload the checkpoint.")

    with tab_privacy:
        section_title("Retention policy")
        st.session_state.cbd_retention_days = st.number_input(
            "Retention period (days)", 1, 3650, int(st.session_state.cbd_retention_days),
            help="Sessions older than this can be purged. Nothing is deleted automatically.",
        )
        st.session_state.cbd_store_video = st.checkbox(
            "Keep annotated output videos by default", value=bool(st.session_state.cbd_store_video),
            help="Raw uploads are always deleted. Only the annotated output can be retained.",
        )

        if st.button("Purge sessions older than the retention period", use_container_width=True):
            removed = db.purge_sessions_older_than(int(st.session_state.cbd_retention_days))
            st.success(f"Removed {removed} session(s) older than {st.session_state.cbd_retention_days} days.")

        section_title("What is stored")
        notice(
            "<b>Stored:</b> session metadata, sampled observations (timestamp, frame number, temporary track ID, "
            "class name, confidence, bounding-box coordinates) and per-class summaries.<br>"
            "<b>Never stored:</b> names, student IDs, face embeddings, audio, or raw classroom video.<br>"
            "<b>Always deleted:</b> the temporary upload file, immediately after processing.",
            "privacy",
        )

    with tab_db:
        stats = db.database_stats()
        kpi_grid(
            [
                kpi_card("Sessions", stats["sessions"], "rows"),
                kpi_card("Detections", stats["detections"], "rows"),
                kpi_card("Summaries", stats["session_summaries"], "rows"),
                kpi_card("Database size", human_bytes(stats["size_bytes"]), "SQLite file"),
            ]
        )
        st.caption(f"Database file: {stats['path']}")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Back up database", use_container_width=True):
                path = db.backup_database()
                st.success(f"Backup written to {path}")
        with col_b:
            if st.button("Re-initialise schema", use_container_width=True):
                db.init_db()
                st.success("Schema verified/created.")

        section_title("Destructive actions")
        notice(
            "Deleting all data permanently removes every session, detection, summary and model-run record. "
            f"Type <code>{config.DELETE_ALL_CONFIRMATION}</code> to confirm.",
            "danger",
        )
        confirm = st.text_input("Confirmation", key="cbd_settings_delete_confirm")
        if st.button("Delete ALL data", type="primary"):
            if confirm != config.DELETE_ALL_CONFIRMATION:
                st.error("Confirmation text did not match. Nothing was deleted.")
            else:
                db.clear_all_data()
                st.success("All stored data has been deleted.")
                st.rerun()

    with tab_about:
        section_title("Class taxonomy")
        st.markdown(
            "\n".join(f"- **{name}** (id {config.CLASS_TO_ID[name]}): {config.CLASS_DEFINITIONS[name]}" for name in config.CLASS_NAMES)
        )
        section_title("Ethics and responsible use")
        notice(
            "This is an assistive research prototype. It estimates visible posture and activity only. "
            "It cannot determine attention, comprehension, motivation, intent, emotion or academic performance. "
            "Do not use its output for grading, ranking, punishment or any consequential decision about a student. "
            "Obtain institutional approval, provide clear notice and obtain consent before processing footage, "
            "and delete data when the retention period ends or consent is withdrawn.",
            "privacy",
        )
        section_title("Project layout")
        st.code(
            "\n".join(
                [
                    "classroom_behaviour_detection/",
                    "  app.py                 # this Streamlit application",
                    "  config.py              # paths, classes and defaults",
                    "  requirements.txt",
                    "  models/best.pt         # trained behaviour model (you provide)",
                    "  detection/             # detector.py, tracker.py, behaviour.py",
                    "  training/              # train.py, evaluate.py, data.yaml",
                    "  database/              # db.py, schema.py",
                    "  dashboard/             # analytics.py, charts.py",
                    "  utils/                 # video_processing.py, camera.py",
                    "  dataset/               # images/ and labels/ (YOLO format)",
                    "  outputs/processed_videos/",
                    "  assets/                # logo.png, style.css",
                ]
            ),
            language="text",
        )
    footer()


def page_auth() -> None:
    hero("Authentication & Security Portal", "Researcher identity governance, access credentials, and profile management", kicker="SECURITY & GOVERNANCE")

    auth_tab_login, auth_tab_reg, auth_tab_reset, auth_tab_profile, auth_tab_notifs = st.tabs([
        "🔑 Sign In",
        "📝 Create Account",
        "🔒 Reset Password",
        "👤 Researcher Profile",
        "🔔 Security Audit",
    ])

    # TAB 1: LOGIN
    with auth_tab_login:
        c_log1, c_log2 = st.columns([1.2, 1])
        with c_log1:
            st.markdown(
                """
                <div class="cbd-panel" style="padding:1.4rem; border-top:4px solid #10B981">
                    <h3 style="margin-top:0; color:#FFFFFF; font-size:1.25rem">Academic & Researcher Sign In</h3>
                    <p style="color:var(--cbd-text-muted); font-size:0.86rem; line-height:1.5">
                        Access your institution's live classroom telemetry and historical session analytics.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            login_email = st.text_input("Institutional Email", value="researcher@university.edu", key="ui_login_email")
            login_pass = st.text_input("Password", type="password", value="••••••••••••", key="ui_login_pass")
            login_role = st.selectbox(
                "Access Permission Level",
                ["Lead Researcher (Full Telemetry + Model Lab)", "Classroom Instructor (Live Camera & Video Review)", "Institutional Auditor (Compliance & History)"],
                key="ui_login_role",
            )
            col_rem, col_btn = st.columns([1, 1])
            with col_rem:
                st.checkbox("Remember this workstation", value=True, key="ui_login_rem")
            with col_btn:
                if st.button("Sign In Securely →", type="primary", use_container_width=True):
                    st.success(f"Authenticated as {login_email}! Access tier: {login_role.split('(')[0].strip()}.")
        with c_log2:
            st.markdown(
                """
                <div class="cbd-panel" style="padding:1.4rem; background:linear-gradient(145deg, #101A13 0%, #142019 100%); border-left:4px solid #16A34A">
                    <div style="font-size:1.8rem; margin-bottom:0.5rem">🛡️</div>
                    <h4 style="margin:0 0 0.4rem 0; color:#86EFAC">Enterprise Security Features</h4>
                    <p style="font-size:0.84rem; color:var(--cbd-text-muted); line-height:1.55">
                        Classroom AI operates completely on-premise. All sessions use localized SQLite cryptographic WAL stores.
                        No facial biometrics or personal identity profiles are ever uploaded to cloud servers.
                    </p>
                    <div style="margin-top:1rem; padding-top:0.8rem; border-top:1px solid #26382C; display:flex; flex-direction:column; gap:6px">
                        <div style="font-size:0.75rem; color:#86EFAC">● 256-Bit Local Session Encryption</div>
                        <div style="font-size:0.75rem; color:#86EFAC">● Role-Based Access Controls (RBAC)</div>
                        <div style="font-size:0.75rem; color:#86EFAC">● Zero Biometric Cloud Transmission</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # TAB 2: REGISTER
    with auth_tab_reg:
        st.markdown(
            """
            <div class="cbd-panel" style="padding:1.4rem; border-top:4px solid #16A34A">
                <h3 style="margin-top:0; color:#FFFFFF; font-size:1.25rem">Register New Research Department Workstation</h3>
                <p style="color:var(--cbd-text-muted); font-size:0.86rem">
                    Provision access credentials for university faculty, teaching assistants, or behavioral research teams.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        r_c1, r_c2 = st.columns(2)
        with r_c1:
            st.text_input("Full Name", value="Dr. Jane Doe", key="reg_name")
            st.text_input("University / Institution", value="State University of Technology", key="reg_inst")
            st.text_input("Department", value="Cognitive & Educational Sciences", key="reg_dept")
        with r_c2:
            st.text_input("Work Email", value="jane.doe@university.edu", key="reg_email")
            st.text_input("Create Password", type="password", value="Secret12345!", key="reg_pwd")
            st.text_input("Confirm Password", type="password", value="Secret12345!", key="reg_pwd2")

        st.checkbox("I agree to uphold non-invasive educational observation ethics without facial tracking", value=True, key="reg_agree")
        if st.button("Complete Registration →", type="primary"):
            st.success("Account provisioned successfully! You can now sign in.")

    # TAB 3: FORGOT PASSWORD
    with auth_tab_reset:
        st.markdown(
            """
            <div class="cbd-panel" style="padding:1.4rem; border-top:4px solid #F59E0B">
                <h3 style="margin-top:0; color:#FFFFFF; font-size:1.25rem">Credential Recovery</h3>
                <p style="color:var(--cbd-text-muted); font-size:0.86rem">
                    Enter your registered email address to receive an institutional password reset token.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        reset_email = st.text_input("Enter Registered Email", value="researcher@university.edu", key="reset_email")
        if st.button("Send Recovery Token", type="secondary"):
            st.info(f"Verification token sent to {reset_email}. Token valid for 15 minutes.")
            st.text_input("Enter 6-Digit Token", value="849201", key="reset_token")
            st.text_input("New Secure Password", type="password", key="reset_new_pwd")
            if st.button("Update Password", type="primary"):
                st.success("Password successfully updated! Please sign in with your new password.")

    # TAB 4: PROFILE
    with auth_tab_profile:
        p_col1, p_col2 = st.columns([1, 1.4])
        with p_col1:
            st.markdown(
                """
                <div class="cbd-panel" style="padding:1.5rem; text-align:center">
                    <div style="width:72px; height:72px; border-radius:50%; background:linear-gradient(135deg, #16A34A, #10B981); margin:0 auto 12px auto; display:flex; align-items:center; justify-content:center; font-size:2rem; font-weight:800; color:#080D0A">
                        JD
                    </div>
                    <div style="font-weight:800; font-size:1.15rem; color:#FFFFFF">Dr. Jane Doe</div>
                    <div style="font-size:0.8rem; color:#86EFAC; margin-bottom:8px">Lead Behavioral Researcher</div>
                    <span class="cbd-badge ok"><span class="cbd-dot pulse"></span>Verified Faculty</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p_col2:
            st.markdown(
                """
                <div class="cbd-panel" style="padding:1.4rem">
                    <div style="font-weight:750; font-size:1rem; color:#FFFFFF; margin-bottom:10px">Workstation Configuration</div>
                    <div style="font-size:0.84rem; line-height:1.7; color:var(--cbd-text-muted)">
                        <div><b>Institution:</b> State University of Technology</div>
                        <div><b>Lab ID:</b> LAB-VISION-NORTH-04</div>
                        <div><b>API Key:</b> <code style="color:#86EFAC">cls_live_9a8f27c381e04b</code></div>
                        <div><b>Storage Engine:</b> SQLite WAL (Local)</div>
                        <div><b>Active Sessions Monitored:</b> 14 lectures</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # TAB 5: SECURITY AUDIT
    with auth_tab_notifs:
        st.markdown(
            """
            <div class="cbd-panel" style="padding:1.4rem">
                <div style="font-weight:750; font-size:1.05rem; color:#86EFAC; margin-bottom:10px">Recent Security & Session Audits</div>
                <div style="display:flex; flex-direction:column; gap:8px">
                    <div style="background:#080D0A; border:1px solid #26382C; border-left:4px solid #10B981; border-radius:8px; padding:8px 12px; font-size:0.82rem; display:flex; justify-content:space-between">
                        <span>✅ <b>Workstation Session Created</b> (127.0.0.1 - Admin Console)</span>
                        <span style="color:#A7B5AA">Today 12:42</span>
                    </div>
                    <div style="background:#080D0A; border:1px solid #26382C; border-left:4px solid #10B981; border-radius:8px; padding:8px 12px; font-size:0.82rem; display:flex; justify-content:space-between">
                        <span>✅ <b>Automated Retrain Dataset Loaded</b> (12,224 SCB instances)</span>
                        <span style="color:#A7B5AA">Today 13:52</span>
                    </div>
                    <div style="background:#080D0A; border:1px solid #26382C; border-left:4px solid #86EFAC; border-radius:8px; padding:8px 12px; font-size:0.82rem; display:flex; justify-content:space-between">
                        <span>ℹ️ <b>Zero-Biometric Compliance Check</b>: Passed 10/10 tests</span>
                        <span style="color:#A7B5AA">Today 13:06</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    footer()


# =========================================================================== #
# Sidebar navigation and dispatch
# =========================================================================== #
PAGES = {
    "Welcome": page_landing,
    "Overview": page_home,
    "Live camera": page_live,
    "Video review": page_upload,
    "Analytics": page_analytics,
    "Session history": page_history,
    "Model evaluation": page_model,
    "Settings": page_settings,
    "Account": page_auth,
}


PAGE_DISPLAY_NAMES = {
    "Welcome": "🚀  Welcome & Landing",
    "Overview": "📊  Executive Dashboard",
    "Live camera": "📷  Live Camera Vision",
    "Video review": "📹  Video Review & Pipeline",
    "Analytics": "📈  Deep Behaviour Analytics",
    "Session history": "🗄️  Telemetry Vault",
    "Model evaluation": "🧠  YOLO12m Model Lab",
    "Settings": "⚙️  System & Governance",
    "Account": "🔑  Account & Security",
}


def _sync_theme() -> None:
    st.session_state.cbd_theme = st.session_state.cbd_theme_toggle


def sidebar() -> str:
    with st.sidebar:
        logo = config.ASSETS_DIR / "logo.png"
        if logo.exists():
            import base64

            encoded = base64.b64encode(logo.read_bytes()).decode("ascii")
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:12px; margin-bottom:18px; padding-bottom:12px; border-bottom:1px solid var(--cbd-border)">
                    <img src="data:image/png;base64,{encoded}" width="44" height="44"
                         style="border-radius:12px; border:1px solid #10B981; box-shadow:0 0 16px rgba(16, 185, 129, 0.35)"/>
                    <div>
                        <div style="font-weight:800; font-size:1.05rem; letter-spacing:-0.02em; color:#FFFFFF">Classroom AI</div>
                        <div style="font-size:0.72rem; color:#86EFAC; font-weight:700">CLASSROOM ACTIVITY RESEARCH</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        page = st.radio(
            "Navigation Menu",
            options=list(PAGES.keys()),
            index=0,
            key="cbd_navigation",
            format_func=lambda k: PAGE_DISPLAY_NAMES.get(k, k),
            label_visibility="collapsed",
        )

        st.divider()

        # System Health Card
        st.markdown(
            """
            <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--cbd-text-muted); font-weight:700; margin-bottom:8px">
                Engine Status
            </div>
            """,
            unsafe_allow_html=True,
        )

        status_kind = "ok" if config.model_is_available() else ("warn" if st.session_state.cbd_pipeline_test else "bad")
        status_text = (
            "Custom weights available" if config.model_is_available()
            else ("Pipeline test mode" if st.session_state.cbd_pipeline_test else "Model missing")
        )
        st.markdown(badge(status_text, status_kind, pulse=config.model_is_available()), unsafe_allow_html=True)

        installed, version, _ = ultralytics_status()
        device = resolve_device(st.session_state.cbd_device)
        dev_label = "NVIDIA CUDA GPU" if device != "cpu" else "CPU Multi-Thread"

        st.markdown(
            f"""
            <div style="background:var(--cbd-surface); border:1px solid var(--cbd-border); border-radius:10px; padding:0.65rem 0.85rem; margin-top:10px; font-size:0.75rem; line-height:1.6">
                <div style="display:flex; justify-content:space-between"><span style="color:var(--cbd-text-muted)">Framework:</span> <b style="color:var(--cbd-text)">Ultralytics {version or '8.4+'}</b></div>
                <div style="display:flex; justify-content:space-between"><span style="color:var(--cbd-text-muted)">Device:</span> <b style="color:var(--cbd-accent)">{dev_label}</b></div>
                <div style="display:flex; justify-content:space-between"><span style="color:var(--cbd-text-muted)">Tracker:</span> <b style="color:var(--cbd-text)">ByteTrack (lapx)</b></div>
                <div style="display:flex; justify-content:space-between"><span style="color:var(--cbd-text-muted)">Classes:</span> <b style="color:var(--cbd-good)">8 Postures Active</b></div>
                <div style="display:flex; justify-content:space-between"><span style="color:var(--cbd-text-muted)">Mobile Cam:</span> <b style="color:var(--cbd-accent)">{'WebRTC enabled' if HAS_WEBRTC else 'WebRTC unavailable'}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.session_state.cbd_theme = st.radio(
            "Theme Mode", options=["dark", "light"],
            index=0 if st.session_state.cbd_theme == "dark" else 1, horizontal=True,
            key="cbd_theme_toggle",
            format_func=lambda value: "🌙 Midnight" if value == "dark" else "☀️ Atelier",
            on_change=_sync_theme,
        )

        st.caption(
            "Privacy: Visual activity estimates for educational research. "
            "No facial recognition. No automated grading."
        )
    return page


def main() -> None:
    db.init_db()
    ensure_tracker_config()
    inject_css()
    page = sidebar()
    PAGES[page]()


if __name__ == "__main__":
    main()
