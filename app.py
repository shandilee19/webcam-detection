import base64
import threading
import time
from datetime import datetime
from pathlib import Path

import av
import cv2
import streamlit as st
import torch
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "person_yolov8n.pt"
SNAPSHOT_DIR = PROJECT_DIR / "assets" / "snapshots"
CSS_PATH = PROJECT_DIR / "assets" / "style.css"
INFERENCE_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PINK_BGR = (174, 105, 244)
INK_BGR = (66, 59, 74)


class LiveStats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.people_count = 0
        self.fps = 0.0
        self.snapshot_requested = False


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def render_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_stat(label: str, value: str) -> None:
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def make_video_callback(model: YOLO, stats: LiveStats):
    last_frame_time = time.perf_counter()

    def process_frame(frame: av.VideoFrame) -> av.VideoFrame:
        nonlocal last_frame_time
        image = frame.to_ndarray(format="bgr24")

        # Serialize model calls because WebRTC may invoke callbacks concurrently.
        with stats.model_lock:
            result = model.predict(image, device=INFERENCE_DEVICE, verbose=False)[0]

        people_count = len(result.boxes)
        annotated = image.copy()
        for box in result.boxes:
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), PINK_BGR, 3)
            cv2.putText(
                annotated,
                f"Person {confidence:.2f}",
                (x1, max(y1 - 10, 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                PINK_BGR,
                2,
            )

        current_time = time.perf_counter()
        fps = 1 / max(current_time - last_frame_time, 1e-6)
        last_frame_time = current_time
        cv2.putText(
            annotated,
            f"People: {people_count}",
            (18, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            INK_BGR,
            3,
        )

        with stats.lock:
            stats.people_count = people_count
            stats.fps = fps
            save_snapshot = stats.snapshot_requested
            stats.snapshot_requested = False

        if save_snapshot:
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            filename = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S_%f.jpg")
            if not cv2.imwrite(str(SNAPSHOT_DIR / filename), annotated):
                raise OSError(f"Could not save snapshot: {SNAPSHOT_DIR / filename}")

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    return process_frame


@st.fragment(run_every="2s")
def render_gallery() -> None:
    st.markdown('<h2 class="section-title">Snapshot gallery</h2>', unsafe_allow_html=True)
    images = sorted(SNAPSHOT_DIR.glob("snapshot_*.jpg"), reverse=True)
    if not images:
        st.caption("Your saved detection snapshots will appear here.")
        return

    cards = []
    for image_path in images[:18]:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        caption = datetime.fromtimestamp(image_path.stat().st_mtime).strftime("%b %d, %I:%M %p")
        cards.append(
            f'<div class="gallery-item"><img src="data:image/jpeg;base64,{encoded}" '
            f'alt="Saved person detection snapshot"><div class="gallery-caption">{caption}</div></div>'
        )
    st.markdown(f'<div class="gallery">{"".join(cards)}</div>', unsafe_allow_html=True)


st.set_page_config(page_title="People Count Studio", page_icon="🌸", layout="wide")
render_css()
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

st.markdown(
    '<section class="hero"><h1>People Count Studio 🌸</h1>'
    '<p>A little pink, a little clever — live people detection, made simple.</p></section>',
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error(f"Custom model not found: {MODEL_PATH}")
    st.stop()

if INFERENCE_DEVICE == "cpu":
    st.info(
        "Hosted inference runs on CPU. Webcam video is sent to this app server "
        "for detection; only use the live demo with consenting participants."
    )

model = load_model(str(MODEL_PATH))
if "live_stats" not in st.session_state:
    st.session_state.live_stats = LiveStats()
stats: LiveStats = st.session_state.live_stats

st.markdown('<h2 class="section-title">Live webcam</h2>', unsafe_allow_html=True)
st.markdown('<div class="live-card">', unsafe_allow_html=True)
webrtc_streamer(
    key="people-count-webcam",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=make_video_callback(model, stats),
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
    },
    async_processing=True,
)
if st.button("Save a snapshot ✨"):
    with stats.lock:
        stats.snapshot_requested = True
    st.toast("Snapshot queued — keep the webcam running for a moment.")
st.markdown("</div>", unsafe_allow_html=True)


@st.fragment(run_every="1s")
def live_statistics() -> None:
    with stats.lock:
        count = stats.people_count
        fps = stats.fps
    columns = st.columns(3)
    with columns[0]:
        render_stat("People in frame", str(count))
    with columns[1]:
        render_stat("Live FPS", f"{fps:.1f}")
    with columns[2]:
        render_stat("Alerts", "Off · counter only")


live_statistics()
render_gallery()

st.markdown('<h2 class="section-title">About this model</h2>', unsafe_allow_html=True)
st.markdown(
    '<div class="info-card"><b>YOLOv8n · custom Person detector</b><br>'
    'Validation results: mAP@0.5 <b>0.912</b> · Precision <b>0.905</b> · '
    'Recall <b>0.838</b><br><span style="color:#866F79">'
    'Measured on 110 validation images. Live count is the number of people detected in the current frame.'
    '</span></div>',
    unsafe_allow_html=True,
)
