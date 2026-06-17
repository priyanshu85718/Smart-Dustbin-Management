"""
Smart Waste Management — Streamlit Monitoring Dashboard

Run with:  streamlit run dashboard/app.py
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import cv2

import config
from detector.waste_detector import WasteDetector
from detector.video_processor import VideoProcessor
from alerts.alert_manager import AlertManager


# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="🗑️ Smart Waste Monitor",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 25px 30px;
        border-radius: 16px;
        margin-bottom: 25px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #e94560;
        font-size: 2rem;
        margin: 0;
        font-weight: 700;
    }
    .main-header p {
        color: #a8b2c1;
        margin: 5px 0 0 0;
        font-size: 0.95rem;
    }

    .status-card {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
        transition: transform 0.2s;
    }
    .status-card:hover {
        transform: translateY(-2px);
    }
    .status-ok {
        background: linear-gradient(135deg, #0d7a3e, #14a052);
        color: white;
    }
    .status-warning {
        background: linear-gradient(135deg, #d4850a, #e8960d);
        color: white;
    }
    .status-danger {
        background: linear-gradient(135deg, #c0392b, #e74c3c);
        color: white;
    }
    .status-card h2 {
        font-size: 2.5rem;
        margin: 0;
        font-weight: 700;
    }
    .status-card p {
        margin: 5px 0 0;
        font-size: 1rem;
        opacity: 0.9;
    }

    .alert-item {
        padding: 12px 16px;
        margin: 8px 0;
        border-radius: 8px;
        border-left: 4px solid #e74c3c;
        background: rgba(231, 76, 60, 0.08);
        font-size: 0.9rem;
    }

    .metric-box {
        background: #1e1e2e;
        border: 1px solid #333;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .metric-box h3 {
        color: #888;
        font-size: 0.8rem;
        text-transform: uppercase;
        margin: 0 0 5px;
    }
    .metric-box .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #e0e0e0;
    }

    @keyframes pulse-alert {
        0% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.85; transform: scale(1.01); }
        100% { opacity: 1; transform: scale(1); }
    }
    .overflow-banner {
        background: linear-gradient(135deg, #c0392b, #e74c3c, #c0392b);
        color: white;
        padding: 20px 30px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 15px;
        box-shadow: 0 4px 20px rgba(231, 76, 60, 0.5);
        animation: pulse-alert 1.5s ease-in-out infinite;
    }
    .overflow-banner h2 {
        margin: 0 0 5px;
        font-size: 1.5rem;
    }
    .overflow-banner p {
        margin: 0;
        font-size: 1rem;
        opacity: 0.95;
    }
    .ok-banner {
        background: linear-gradient(135deg, #0d7a3e, #14a052);
        color: white;
        padding: 15px 25px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 15px;
        box-shadow: 0 4px 15px rgba(20, 160, 82, 0.3);
    }
    .ok-banner h2 {
        margin: 0 0 3px;
        font-size: 1.2rem;
    }
    .ok-banner p {
        margin: 0;
        font-size: 0.9rem;
        opacity: 0.9;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialization ─────────────────────────────
def init_session_state():
    if "detector_model" not in st.session_state:
        st.session_state.detector_model = config.YOLO_MODEL
    if "detector" not in st.session_state:
        st.session_state.detector = WasteDetector(
            model_path=st.session_state.detector_model,
        )
    if "alert_manager" not in st.session_state:
        st.session_state.alert_manager = AlertManager(
            cooldown_seconds=config.ALERT_COOLDOWN_SECONDS,
        )
    if "processor" not in st.session_state:
        st.session_state.processor = None
    if "is_monitoring" not in st.session_state:
        st.session_state.is_monitoring = False
    if "current_fill" not in st.session_state:
        st.session_state.current_fill = 0.0
    if "is_overflow" not in st.session_state:
        st.session_state.is_overflow = False
    if "frame_count" not in st.session_state:
        st.session_state.frame_count = 0
    if "total_alerts" not in st.session_state:
        st.session_state.total_alerts = 0


init_session_state()


# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🗑️ Smart Waste Monitor</h1>
    <p>Real-time dustbin overflow detection for restaurants</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown("### 📹 Video Source")
    source_type = st.radio(
        "Source type",
        ["Upload Video", "File Path", "Webcam"],
        index=0,
        help="Select how to provide the video feed",
    )

    video_source = None

    if source_type == "Upload Video":
        uploaded = st.file_uploader(
            "Upload a video file",
            type=["mp4", "avi", "mov", "mkv"],
            help="Upload a sample video to test the detection system",
        )
        if uploaded:
            # Save uploaded file temporarily
            os.makedirs("temp_uploads", exist_ok=True)
            temp_path = os.path.join("temp_uploads", uploaded.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded.read())
            video_source = temp_path
            st.success(f"✅ Loaded: {uploaded.name}")

    elif source_type == "File Path":
        video_source = st.text_input(
            "Video file path",
            value="assets/v1.mp4",
            help="Path to a video file on disk",
        )

    elif source_type == "Webcam":
        cam_index = st.number_input("Camera index", value=0, min_value=0, max_value=10)
        video_source = int(cam_index)

    st.markdown("---")
    st.markdown("### 🎛️ Detection")

    fill_threshold = st.slider(
        "Fill threshold (%)", 10, 100, config.FILL_THRESHOLD,
        help="Alert triggers when fill level exceeds this",
    )

    frame_skip = st.slider(
        "Frame skip", 1, 30, config.FRAME_SKIP,
        help="Process every Nth frame (higher = faster, less accurate)",
    )

    confidence = st.slider(
        "Bin detection confidence", 0.05, 0.9, 0.12,
        step=0.01,
        help="How strict bin acceptance is. The model's internal floor is set "
             "automatically per backend (YOLO-World needs a low floor).",
    )

    st.markdown("---")
    st.markdown("### 📏 Rim Calibration")
    lock_roi = st.checkbox(
        "Lock Dustbin ROI",
        value=True,
        help="Freeze the dustbin position once detected to keep the boundary line completely stable",
    )
    rim_offset = st.slider(
        "Rim Line Offset (px)",
        min_value=-80,
        max_value=80,
        value=0,
        step=2,
        help="Nudge the boundary line up (-) or down (+) to align it perfectly with the dustbin rim",
    )
    roi_width_pct = st.slider(
        "ROI Width (%)",
        min_value=40,
        max_value=100,
        value=100,
        step=5,
        help="Shrink the ROI width to hug the dustbin body. 100% = full detected "
             "width; lower values trim both sides evenly and re-centre on the bin.",
    )
    # Slider is total kept-width %; processor wants the fraction trimmed per side.
    roi_shrink = (100 - roi_width_pct) / 200.0

    st.markdown("---")
    st.markdown("### 🧠 Detection Model")
    backend_label = st.selectbox(
        "Model backend",
        ["YOLO-World (zero-shot)", "Open Images V7"],
        index=1 if st.session_state.detector_model == config.OIV7_MODEL else 0,
        key="model_select",
        help="Switch models to compare detection accuracy on the same footage.",
    )
    selected_model = config.OIV7_MODEL if backend_label.startswith("Open Images") else config.WORLD_MODEL

    # Reflect the selection live while idle (the Start button also enforces this,
    # so the running model can never lag behind the dropdown).
    if selected_model != st.session_state.detector_model and not st.session_state.is_monitoring:
        with st.spinner(f"Loading {backend_label}…"):
            st.session_state.detector = WasteDetector(model_path=selected_model)
            st.session_state.detector_model = selected_model
        st.success(f"Loaded: {backend_label}")

    loaded_name = os.path.basename(st.session_state.detector_model)
    if loaded_name == os.path.basename(selected_model):
        st.caption(f"Active model: `{loaded_name}`")
    else:
        st.caption(f"Selected `{os.path.basename(selected_model)}` — loads on ▶️ Start")




# ── Main Content ─────────────────────────────────────────────
col_video, col_status = st.columns([3, 1])

with col_status:
    # Binary overflow status display
    if st.session_state.is_overflow:
        card_class = "status-danger"
        status_emoji = "🔴"
        status_text = "OVERFLOW!"
    else:
        card_class = "status-ok"
        status_emoji = "🟢"
        status_text = "OK"

    st.markdown(f"""
    <div class="status-card {card_class}">
        <h2>{status_emoji}</h2>
        <p>{status_text}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Metrics
    c1, c2 = st.columns(2)
    c1.metric("Frames", st.session_state.frame_count)
    c2.metric("Alerts", st.session_state.total_alerts)

    # Alert history
    st.markdown("### 📋 Alert History")
    history = st.session_state.alert_manager.alert_history
    if history:
        for alert in reversed(history[-10:]):
            st.markdown(f"""
            <div class="alert-item">
                <strong>{alert['timestamp']}</strong><br>
                📍 {alert['source_name']}<br>
                🚨 Overflow Detected │ {alert['channel']} │
                {'✅' if alert['success'] else '❌'}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No alerts yet")


with col_video:
    st.markdown("### 📹 Live Feed")

    # Start/Stop buttons
    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        start_btn = st.button("▶️ Start Monitoring", type="primary", use_container_width=True)
    with btn_col2:
        stop_btn = st.button("⏹️ Stop", use_container_width=True)
    with btn_col3:
        reset_btn = st.button("🔄 Reset", use_container_width=True)

    if reset_btn:
        st.session_state.is_monitoring = False
        st.session_state.current_fill = 0.0
        st.session_state.is_overflow = False
        st.session_state.frame_count = 0
        st.session_state.total_alerts = 0
        if st.session_state.processor:
            st.session_state.processor.close()
            st.session_state.processor = None
        st.session_state.detector = WasteDetector(
            model_path=st.session_state.detector_model,
        )
        st.session_state.alert_manager = AlertManager(
            cooldown_seconds=config.ALERT_COOLDOWN_SECONDS,
        )
        st.rerun()

    if stop_btn:
        st.session_state.is_monitoring = False
        if st.session_state.processor:
            st.session_state.processor.close()
            st.session_state.processor = None

    # Alert banner area (above video)
    alert_placeholder = st.empty()

    # Video display area
    video_placeholder = st.empty()
    info_placeholder = st.empty()

    if start_btn and video_source:
        # Authoritative model selection: guarantee the detector matches the dropdown
        # for THIS run, regardless of any earlier reload timing.
        if st.session_state.detector_model != selected_model:
            with st.spinner(f"Loading {backend_label}…"):
                st.session_state.detector = WasteDetector(model_path=selected_model)
                st.session_state.detector_model = selected_model

        st.session_state.is_monitoring = True
        # Slider tunes bin acceptance; the model floor stays at the backend default.
        st.session_state.detector.bin_conf = confidence
        # Fresh background per run so a previous video never leaks in.
        st.session_state.detector.reset_reference()

        # Create video processor
        processor = VideoProcessor(
            source=video_source,
            detector=st.session_state.detector,
            source_id="dashboard_feed",
            source_name="Dashboard Feed",
            frame_skip=frame_skip,
            lock_roi=lock_roi,
            rim_offset=rim_offset,
            roi_shrink=roi_shrink,
        )

        if processor.open():
            st.session_state.processor = processor

            # Processing loop — updates placeholders in place (no st.rerun → no flicker)
            for result in processor.run():
                if not st.session_state.is_monitoring:
                    break

                fill = result["fill_info"]["fill_level"]
                is_overflow = result["fill_info"].get("boundary_crossing_detected", False)

                st.session_state.current_fill = fill
                st.session_state.is_overflow = is_overflow
                st.session_state.frame_count = result["frame_number"]

                # Show alert banner above video — binary: OVERFLOW or OK
                if is_overflow:
                    alert_placeholder.markdown("""
                    <div class="overflow-banner">
                        <h2>🚨 DUSTBIN OVERFLOW DETECTED!</h2>
                        <p>Garbage has crossed the dustbin boundary — Immediate attention required! Empty the dustbin now.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    alert_placeholder.markdown("""
                    <div class="ok-banner">
                        <h2>✅ Dustbin OK</h2>
                        <p>No garbage crossing the boundary — No action needed</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Display annotated frame
                frame_rgb = cv2.cvtColor(result["frame"], cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                # Info bar
                bin_seen = "✅" if result.get("bin_count", 0) > 0 else "—"
                info_placeholder.markdown(
                    f"**Model:** `{result.get('backend', '?')}` │ "
                    f"**Bin:** {bin_seen} (conf {result.get('top_bin_conf', 0):.2f}) │ "
                    f"**Frame:** {result['frame_number']} │ "
                    f"**Objects:** {result['total_objects']} │ "
                    f"**Waste:** {result['waste_objects']} │ "
                    f"**Status:** {'🔴 OVERFLOW' if is_overflow else '🟢 OK'}"
                )

                # Record alert when boundary is breached
                if is_overflow:
                    st.session_state.total_alerts += 1
                    st.session_state.alert_manager.trigger_alert(
                        source_id="dashboard_feed",
                        source_name="Dashboard Feed",
                        fill_level=fill,
                        frame=result.get("frame"),
                    )

            processor.close()
            # Clear monitoring state so the model selector / idle view work again.
            st.session_state.is_monitoring = False
            st.session_state.processor = None
            st.info("✅ Video processing complete. You can switch the model and re-run.")
        else:
            st.session_state.is_monitoring = False
            st.error(f"❌ Could not open video source: {video_source}")

    elif start_btn and not video_source:
        st.warning("⚠️ Please select a video source in the sidebar first.")

    elif not st.session_state.is_monitoring:
        # Show placeholder
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            border: 2px dashed #333;
            border-radius: 16px;
            padding: 80px 40px;
            text-align: center;
            color: #666;
        ">
            <h2 style="color: #e94560; margin-bottom: 10px;">📹 No Active Feed</h2>
            <p style="font-size: 1.1rem;">
                Upload a video or select a source from the sidebar,<br>
                then click <strong>▶️ Start Monitoring</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)


# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; font-size: 0.85rem;'>"
    "🗑️ Smart Waste Management System — Prototype v1.0"
    "</div>",
    unsafe_allow_html=True,
)
