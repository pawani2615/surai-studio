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
    page_title="SurAI Studio",
    page_icon="🎤",
    layout="wide",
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
        padding: 28px 26px;
        border-radius: 22px;
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.55);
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
        height: 44px;
        margin-top: 16px;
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
        50% { height: 42px; opacity: 1; }
    }
    .studio-card {
        padding: 14px 16px;
        border-radius: 16px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(168, 85, 247, 0.28);
        margin-bottom: 10px;
    }
    .card-tag {
        font-size: 11px;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        color: #c4b5fd;
        margin-bottom: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

delays = [0.05, 0.55, 0.2, 0.4, 0.1, 0.65, 0.3, 0.5, 0.15, 0.35]
bars_html = "".join(
    f'<div class="eq-bar" style="animation-delay:{d}s;"></div>' for d in delays
)

top_left, top_right = st.columns([5, 1])
with top_left:
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-badge">ZERO-DB RAM PROCESSING • {MAX_FILE_MB}MB GUARD • NO LOGIN</div>
            <h1 class="hero-title">SurAI Studio</h1>
            <p class="hero-sub">Kisi bhi music ke saath live gaayein, AI se sur-taal ka mistake heatmap dekhein, aur lightweight studio MP3 download karein—bina server storage ke.</p>
            <div class="eq-wrap">{bars_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_right:
    st.write("")
    if st.button("🧹 Wipe RAM", use_container_width=True):
        st.session_state.clear()
        gc.collect()
        st.rerun()

st.write("")
col1, col2 = st.columns([1.05, 1.15], gap="large")

with col1:
    st.markdown(
        '<div class="studio-card"><div class="card-tag">Step 01 • Backing Track</div><b>Music Deck</b></div>',
        unsafe_allow_html=True,
    )
    bg_file = st.file_uploader(
        f"Karaoke / piano / beat (Max {MAX_FILE_MB}MB)",
        type=list(ALLOWED_EXTS),
    )

with col2:
    st.markdown(
        '<div class="studio-card"><div class="card-tag">Step 02 • Live Vocal</div><b>Mic & Vocal Deck</b></div>',
        unsafe_allow_html=True,
    )
    vocal_mode = st.radio(
        "Vocal input kaise dena hai?",
        ["Live Mic Record", "Upload Vocal File"],
        horizontal=True,
    )
    if vocal_mode == "Live Mic Record":
        vocal_file = st.audio_input("Apni awaaz record karein")
    else:
        vocal_file = st.file_uploader(
            f"Vocal file (Max {MAX_FILE_MB}MB)",
            type=list(ALLOWED_EXTS),
        )

vocal_gain_db = st.slider("Vocal Volume Boost (dB)", -6, 12, 3)
bg_gain_db = st.slider("Backing Track Volume (dB)", -18, 0, -4)

analyze_clicked = st.button(
    "✨ Analyze Sur-Taal, Heatmap & Mix MP3",
    type="primary",
    use_container_width=True,
)


def compute_sur_taal_analysis(vocal_bytes: bytes):
    y, sr = librosa.load(io.BytesIO(vocal_bytes), sr=22050, mono=True)
    # Trim leading/trailing silence for fairer pitch scoring
    y_trimmed, _ = librosa.effects.trim(y, top_db=28)
    if len(y_trimmed) < sr * 0.5:
        y_trimmed = y

    f0 = librosa.yin(y_trimmed, fmin=75, fmax=850, sr=sr)
    voiced = f0[(f0 > 75) & (f0 < 850)]

    if len(voiced) < 10:
        return 0.0, np.zeros((1, 10)), np.array([]), sr

    # Convert Hz to MIDI / cents relative to median pitch (sur stability proxy)
    midi = librosa.hz_to_midi(voiced)
    median_midi = np.median(midi)
    cents_err = np.abs(midi - median_midi) * 100.0

    # Score: <= 50 cents = strong, > 150 cents = off-key
    accuracy = np.clip(1.0 - (cents_err / 150.0), 0.0, 1.0)
    score = float(np.mean(accuracy) * 100.0)

    # Build 2D mistake heatmap (time bins x pitch-deviation bands)
    n_bins = 24
    chunks = np.array_split(cents_err, n_bins)
    heatmap = np.zeros((5, n_bins), dtype=float)
    for i, c in enumerate(chunks):
        mean_c = float(np.mean(c)) if len(c) else 0.0
        severity = np.clip(mean_c / 150.0, 0.0, 1.0)
        row = int(np.clip(severity * 4, 0, 4))
        heatmap[row, i] = 0.35 + 0.65 * severity

    return score, heatmap, midi, sr


if analyze_clicked:
    if bg_file is None or vocal_file is None:
        st.warning("Pehle Step 01 mein backing track aur Step 02 mein vocal (mic ya file) dono do.")
    else:
        bg_bytes = bg_file.getvalue()
        vocal_bytes = vocal_file.getvalue()

        if len(bg_bytes) > MAX_FILE_BYTES or len(vocal_bytes) > MAX_FILE_BYTES:
            st.error(f"Donon files {MAX_FILE_MB}MB ya usse kam honi chahiye.")
        else:
            with st.spinner("AI sur-taal analysis, heatmap aur MP3 mixing chal rahi hai..."):
                score, heatmap, midi_vals, _ = compute_sur_taal_analysis(vocal_bytes)

                bg_ext = bg_file.name.split(".")[-1].lower() if "." in bg_file.name else "mp3"
                bg_seg = AudioSegment.from_file(io.BytesIO(bg_bytes), format=bg_ext) + bg_gain_db

                if vocal_mode == "Live Mic Record":
                    vocal_seg = AudioSegment.from_file(io.BytesIO(vocal_bytes)) + vocal_gain_db
                else:
                    v_ext = vocal_file.name.split(".")[-1].lower() if "." in vocal_file.name else "wav"
                    vocal_seg = AudioSegment.from_file(io.BytesIO(vocal_bytes), format=v_ext) + vocal_gain_db

                # Match lengths cleanly without blowing up RAM
                target_len = min(len(bg_seg), max(len(vocal_seg), 1000))
                bg_cut = bg_seg[:target_len]
                vocal_cut = vocal_seg[:target_len]
                mixed = bg_cut.overlay(vocal_cut)

                mp3_buf = io.BytesIO()
                mixed.export(mp3_buf, format="mp3", bitrate="128k")
                mp3_bytes = mp3_buf.getvalue()

                st.session_state["surai_result"] = {
                    "score": score,
                    "heatmap": heatmap,
                    "midi_vals": midi_vals,
                    "mp3_bytes": mp3_bytes,
                }
                del bg_bytes, vocal_bytes, bg_seg, vocal_seg, mixed, mp3_buf
                gc.collect()

result = st.session_state.get("surai_result")
if result:
    st.divider()
    m1, m2 = st.columns([1, 2], gap="large")
    with m1:
        st.metric("Sur-Taal Stability Score", f"{result['score']:.1f} / 100")
        st.audio(result["mp3_bytes"], format="audio/mp3")
        st.download_button(
            "⬇️ Download Studio Mix (MP3)",
            data=result["mp3_bytes"],
            file_name="surai_studio_mix.mp3",
            mime="audio/mpeg",
            use_container_width=True,
        )

    with m2:
        fig, ax = plt.subplots(figsize=(8, 2.8))
        im = ax.imshow(result["heatmap"], aspect="auto", cmap="magma", origin="lower")
        ax.set_title("Sur-Taal Mistake Heatmap (Time vs Deviation Level)")
        ax.set_xlabel("Time Segments")
        ax.set_ylabel("Deviation Band")
        fig.colorbar(im, ax=ax, label="Intensity")
        st.pyplot(fig)
        plt.close(fig)
