import gc
import io
import librosa
import matplotlib.pyplot as plt
import numpy as np
from pydub import AudioSegment
import streamlit as st

MAX_FILE_MB = 15
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
ALLOWED_EXTS = ("mp3", "wav", "ogg", "m4a")

st.set_page_config(
    page_title="SurAI Studio", page_icon="🎙️", layout="wide"
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 15%, rgba(124, 58, 237, 0.24), transparent 35%),
            radial-gradient(circle at 85% 20%, rgba(6, 182, 212, 0.20), transparent 38%),
            linear-gradient(180deg, #050811 0%, #0b1021 55%, #070b16 100%);
        color: #f8fafc;
    }

    .hero-box {
        position: relative;
        padding: 32px 28px;
        border-radius: 24px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255,255,255,0.08);
        backdrop-filter: blur(14px);
        margin-bottom: 22px;
        overflow: hidden;
    }
    .hero-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.6px;
        color: #67e8f9;
        background: rgba(6, 182, 212, 0.14);
        border: 1px solid rgba(103, 232, 249, 0.35);
        margin-bottom: 12px;
    }
    .hero-title {
        font-size: clamp(2.1rem, 4vw, 3.2rem);
        font-weight: 800;
        line-height: 1.08;
        margin: 0;
        background: linear-gradient(90deg, #ffffff 0%, #c4b5fd 45%, #67e8f9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin-top: 10px;
        max-width: 720px;
    }

    .eq-wrap {
        display: flex;
        align-items: flex-end;
        gap: 5px;
        height: 46px;
        margin-top: 18px;
    }
    .eq-bar {
        width: 6px;
        height: 14px;
        border-radius: 999px;
        background: linear-gradient(180deg, #22d3ee, #a855f7);
        animation: bounceEq 1.1s ease-in-out infinite;
    }
    @keyframes bounceEq {
        0%, 100% { height: 10px; opacity: 0.55; }
        50% { height: 44px; opacity: 1; }
    }

    .studio-card {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        margin-bottom: 14px;
    }
    .card-tag {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #a78bfa;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .coach-box {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.18), rgba(6, 182, 212, 0.14));
        border: 1px solid rgba(167, 139, 250, 0.35);
        border-radius: 18px;
        padding: 18px;
        color: #f1f5f9;
    }
    .stat-pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 12px;
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-right: 8px;
        margin-top: 8px;
        font-size: 0.88rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


def is_safe_audio(file_obj) -> tuple[bool, bytes, str]:
  if file_obj is None:
    return False, b"", "No file provided."
  name = (getattr(file_obj, "name", "") or "").lower()
  if name and not name.endswith(ALLOWED_EXTS):
    return False, b"", "Unsupported format. Use MP3, WAV, OGG, or M4A."
  data = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()
  if not data:
    return False, b"", "Empty audio buffer."
  if len(data) > MAX_FILE_BYTES:
    return (
        False,
        b"",
        f"File exceeds {MAX_FILE_MB} MB limit (lightweight RAM guard).",
    )
  return True, data, ""


delays = [
    0.0,
    0.2,
    0.4,
    0.1,
    0.5,
    0.3,
    0.15,
    0.45,
    0.25,
    0.35,
    0.05,
    0.55,
    0.2,
    0.4,
]
bars_html = "".join(
    [
        f'<div class="eq-bar" style="animation-delay:{d}s;"></div>'
        for d in delays
    ]
)

top_left, top_right = st.columns([5, 1])
with top_left:
  st.markdown(
      f"""
    <div class="hero-box">
        <div class="hero-badge">🛡️ ZERO-DB RAM PROCESSING • {MAX_FILE_MB}MB GUARD • NO LOGIN</div>
        <h1 class="hero-title">SurAI Studio</h1>
        <p class="hero-sub">Kisi bhi music ke saath live gaayein, AI se sur-taal ka mistake heatmap dekhein, aur lightweight studio MP3 download karein—bina server storage ke.</p>
        <div class="eq-wrap">{bars_html}</div>
    </div>
    """,
      unsafe_allow_html=True,
  )
with top_right:
  if st.button("🧹 Wipe RAM", use_container_width=True):
    st.session_state.clear()
    gc.collect()
    st.rerun()

col1, col2 = st.columns([1.05, 1.15], gap="large")
with col1:
    st.markdown(
        '<div class="studio-card"><div class="card-tag">Step 01 • Backing'
        ' Track</div><b>Music Deck</b></div>',
        unsafe_allow_html=True,
    )
    bg_file = st.file_uploader(
        f"Karaoke / piano / beat (Max {MAX_FILE_MB}MB)",
        type=["wav", "mp3", "m4a", "ogg"],
    )
