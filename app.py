import gc
import hashlib
import io
import json
import os
import time
import uuid
from datetime import datetime

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from pydub import AudioSegment
from synth_tracks import generate_zero_copyright_track

try:
    from scipy.signal import butter, sosfiltfilt
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

try:
    from gtts import gTTS
    HAS_GTTS = True
except Exception:
    HAS_GTTS = False

# ---------------------------------------------------------------------------
# Config & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SurAI Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_FILE_MB = 15
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
ALLOWED_EXTS = ("mp3", "wav", "ogg", "m4a")
GUEST_TTL_SECONDS = 15 * 60  # 15 minutes ephemeral guest memory

DATA_DIR = "data"
USERS_FILE = os.path.join(DATA_DIR, "users.json")
POSTS_FILE = os.path.join(DATA_DIR, "community_posts.json")
MEDIA_DIR = os.path.join(DATA_DIR, "media")

os.makedirs(MEDIA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# High-Contrast Styling (Midnight Navy, Purple & Violet)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at 12% 8%, #24154b 0%, #0d1330 52%, #070916 100%);
            color: #f8f7ff;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown li, label, .stCaption {
            color: #f1efff !important;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.28), rgba(15, 23, 66, 0.92));
            border: 1px solid rgba(196, 181, 253, 0.45);
            border-radius: 18px;
            padding: 22px 24px;
            margin-bottom: 16px;
        }
        .onboarding-card {
            background: rgba(30, 22, 66, 0.94);
            border-left: 4px solid #c084fc;
            border-top: 1px solid rgba(196, 181, 253, 0.3);
            border-right: 1px solid rgba(196, 181, 253, 0.3);
            border-bottom: 1px solid rgba(196, 181, 253, 0.3);
            border-radius: 14px;
            padding: 14px 18px;
            margin-bottom: 16px;
        }
        .deck-card {
            background: rgba(16, 20, 48, 0.92);
            border: 1px solid rgba(167, 139, 250, 0.35);
            border-radius: 16px;
            padding: 18px;
            margin-bottom: 14px;
        }
        .pill-badge {
            display: inline-block;
            background: rgba(139, 92, 246, 0.3);
            border: 1px solid rgba(216, 180, 254, 0.55);
            color: #f5f3ff;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .post-card {
            background: rgba(17, 21, 52, 0.95);
            border: 1px solid rgba(167, 139, 250, 0.32);
            border-radius: 16px;
            padding: 18px;
            margin-bottom: 16px;
        }
        .coach-bubble-user {
            background: rgba(124, 58, 237, 0.25);
            border: 1px solid rgba(196, 181, 253, 0.35);
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 8px;
        }
        .coach-bubble-ai {
            background: rgba(15, 23, 66, 0.92);
            border: 1px solid rgba(103, 232, 249, 0.35);
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 10px;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #7c3aed, #a855f7);
            border: none;
            color: #ffffff;
            font-weight: 700;
            border-radius: 12px;
            padding: 10px 18px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Storage Helpers (Users, Public Posts & Ownership-Safe Comments)
# ---------------------------------------------------------------------------
def _load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_user(username: str) -> str:
    return username.strip().lower()


def hash_password(password: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()


def signup_user(username: str, password: str) -> tuple[bool, str]:
    clean_name = username.strip()
    if len(clean_name) < 3:
        return False, "Username kam se kam 3 characters ka hona chahiye."
    if len(password) < 4:
        return False, "Password kam se kam 4 characters ka hona chahiye."

    users = _load_json(USERS_FILE, {})
    key = normalize_user(clean_name)
    if key in users:
        return False, "Ye username pehle se registered hai. Login try karo."

    salt = uuid.uuid4().hex[:12]
    users[key] = {
        "username": clean_name,
        "salt": salt,
        "password_hash": hash_password(password, salt),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    _save_json(USERS_FILE, users)
    return True, "Signup successful! Ab tum publicly upload aur manage kar sakti ho."


def login_user(username: str, password: str) -> tuple[bool, str]:
    users = _load_json(USERS_FILE, {})
    key = normalize_user(username)
    user = users.get(key)
    if not user:
        return False, "User nahi mila. Pehle Signup karo."
    if hash_password(password, user["salt"]) != user["password_hash"]:
        return False, "Password galat hai."
    return True, f"Welcome back, {user['username']}!"


def load_posts() -> list[dict]:
    posts = _load_json(POSTS_FILE, [])
    changed = False
    for p in posts:
        if "owner_key" not in p:
            p["owner_key"] = normalize_user(p.get("author", ""))
            changed = True
        for c in p.get("comments", []):
            if "owner_key" not in c and c.get("user") != "Guest":
                c["owner_key"] = normalize_user(c.get("user", ""))
                changed = True
    if changed:
        save_posts(posts)
    return posts


def save_posts(posts: list[dict]):
    _save_json(POSTS_FILE, posts)


def prune_guest_comments():
    now = time.time()
    guest_map = st.session_state.get("guest_comments", {})
    cleaned = {}
    for post_id, items in guest_map.items():
        valid = [c for c in items if (now - c.get("created_ts", 0)) < GUEST_TTL_SECONDS]
        if valid:
            cleaned[post_id] = valid
    st.session_state["guest_comments"] = cleaned


# ---------------------------------------------------------------------------
# Audio Helpers: Noise Reduction, Enhancement & Real Pitch Scoring
# ---------------------------------------------------------------------------
def get_ext(filename: str | None, fallback: str = "wav") -> str:
    if filename and "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower()
        return ext if ext in ALLOWED_EXTS else fallback
    return fallback


def load_audio_segment(raw_bytes: bytes, ext: str, gain_db: float = 0.0) -> AudioSegment:
    try:
        seg = AudioSegment.from_file(io.BytesIO(raw_bytes), format=ext)
    except Exception:
        seg = AudioSegment.from_file(io.BytesIO(raw_bytes))
    return seg + gain_db


def enhance_vocal_audio(raw_bytes: bytes, ext: str, strength: float = 0.65) -> tuple[bytes, str]:
    """Lightweight noise reduction (high-pass + gate) & vocal presence enhancement."""
    temp_in = os.path.join(MEDIA_DIR, f"enh_in_{uuid.uuid4().hex}.{ext}")
    try:
        seg = load_audio_segment(raw_bytes, ext, gain_db=0.0).set_channels(1).set_frame_rate(22050)
        seg.export(temp_in, format="wav")
        y, sr = librosa.load(temp_in, sr=22050, mono=True)

        if len(y) == 0:
            return raw_bytes, "Empty audio; enhancement skipped."

        # 1. High-pass filter to remove low rumble / AC hum
        if HAS_SCIPY:
            sos_hp = butter(4, 90.0, btype="highpass", fs=sr, output="sos")
            y_clean = sosfiltfilt(sos_hp, y)
            # Gentle presence boost around 2.5kHz - 5kHz
            sos_bp = butter(2, [2200.0, 5200.0], btype="bandpass", fs=sr, output="sos")
            presence = sosfiltfilt(sos_bp, y_clean)
            y_clean = y_clean + (0.22 * strength) * presence
        else:
            y_clean = y.copy()

        # 2. Frame-based soft noise gate (removes quiet background hiss)
        frame_len = 1024
        hop = 512
        rms = librosa.feature.rms(y=y_clean, frame_length=frame_len, hop_length=hop)[0]
        noise_floor = np.percentile(rms, 20)
        threshold = max(noise_floor * (1.2 + strength), 1e-4)
        gain_env = np.clip((rms - noise_floor * 0.6) / max(threshold - noise_floor * 0.6, 1e-5), 0.15, 1.0)
        gain_env = np.power(gain_env, 0.5 + strength)
        frame_mask = librosa.util.frame(np.ones_like(y_clean), frame_length=frame_len, hop_length=hop)
        sample_gain = np.ones_like(y_clean)
        for i, g in enumerate(gain_env):
            start = i * hop
            end = min(start + frame_len, len(y_clean))
            sample_gain[start:end] = np.maximum(sample_gain[start:end], g if rms[i] < threshold else 1.0)

        y_clean = y_clean * sample_gain

        # 3. Soft tanh limiting + peak normalization
        peak = float(np.max(np.abs(y_clean))) if len(y_clean) else 0.0
        if peak > 1e-6:
            y_clean = np.tanh(1.35 * (y_clean / peak)) * 0.92

        pcm = np.clip(y_clean * 32767.0, -32768, 32767).astype(np.int16)
        out_seg = AudioSegment(
            data=pcm.tobytes(),
            sample_width=2,
            frame_rate=sr,
            channels=1,
        )
        buf = io.BytesIO()
        out_seg.export(buf, format="mp3", bitrate="192k")
        return buf.getvalue(), "High-pass cleanup, noise gate & vocal presence boost applied."
    finally:
        if os.path.exists(temp_in):
            try:
                os.remove(temp_in)
            except OSError:
                pass


def compute_sur_taal_analysis(raw_bytes: bytes, ext: str = "wav"):
    temp_name = f"tmp_{uuid.uuid4().hex}.{ext}"
    temp_path = os.path.join(MEDIA_DIR, temp_name)
    try:
        seg = load_audio_segment(raw_bytes, ext, gain_db=0.0)
        seg = seg.set_channels(1).set_frame_rate(22050)
        seg.export(temp_path, format="wav")
        del seg

        y, sr = librosa.load(temp_path, sr=22050, mono=True)
        rms_val = float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0
        duration_sec = len(y) / sr if sr else 0.0

        if len(y) < sr * 0.5 or rms_val < 1e-4:
            return None, None, np.array([]), sr, {
                "status": "silent_or_short",
                "message": "Audio bahut short ya silent lag raha hai. Kam se kam 1-2 sec clear gaao/bolo.",
                "voiced_ratio": 0.0,
                "duration_sec": round(duration_sec, 2),
            }

        f0 = librosa.yin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr)
        voiced = f0[(f0 > 65) & (f0 < 1050)]
        voiced_ratio = float(len(voiced) / max(len(f0), 1))

        if len(voiced) >= 8:
            cents = 1200 * np.log2(voiced / np.median(voiced))
            mad = float(np.median(np.abs(cents - np.median(cents))))
            raw_score = 100.0 - (mad * 0.42) - ((1.0 - min(voiced_ratio * 2.0, 1.0)) * 12.0)
            score = round(float(np.clip(raw_score, 25.0, 99.5)), 1)
            midi_vals = librosa.hz_to_midi(np.clip(f0, 65, 1050))
            status = "ok"
            message = f"Pitch stability MAD: {mad:.1f} cents | Voiced ratio: {voiced_ratio*100:.0f}%"
        else:
            score = None
            midi_vals = np.array([])
            status = "low_pitch_clarity"
            message = "Clear singing pitch detect nahi hua (shor ya spoken audio ho sakta hai). Score fallback 15/100 disable kiya gaya hai."

        fig, ax = plt.subplots(figsize=(9.5, 3.2), dpi=130)
        fig.patch.set_facecolor("#110e29")
        ax.set_facecolor("#110e29")

        S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
        S_db = librosa.amplitude_to_db(S, ref=np.max)
        img = librosa.display.specshow(
            S_db,
            sr=sr,
            hop_length=512,
            x_axis="time",
            y_axis="hz",
            ax=ax,
            cmap="magma",
        )
        if len(midi_vals) > 0:
            times = librosa.times_like(midi_vals, sr=sr, hop_length=512)
            hz_curve = librosa.midi_to_hz(midi_vals)
            ax.plot(times, hz_curve, color="#67e8f9", linewidth=1.6, label="YIN Pitch Contour")
            ax.legend(loc="upper right", facecolor="#1d1238", edgecolor="#a78bfa", labelcolor="#f3f0ff")

        ax.set_ylim(60, 1100)
        ax.set_title("Sur-Taal Spectrogram & Pitch Heatmap", color="#ede9fe", fontsize=11, pad=8)
        ax.tick_params(colors="#ddd6fe")
        ax.xaxis.label.set_color("#ddd6fe")
        ax.yaxis.label.set_color("#ddd6fe")
        cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
        cbar.ax.yaxis.set_tick_params(color="#ddd6fe")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#ddd6fe")
        plt.tight_layout()

        img_buf = io.BytesIO()
        fig.savefig(img_buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        heatmap_bytes = img_buf.getvalue()

        del y, S, S_db, img_buf
        gc.collect()
        return score, heatmap_bytes, midi_vals, sr, {
            "status": status,
            "message": message,
            "voiced_ratio": round(voiced_ratio * 100, 1),
            "duration_sec": round(duration_sec, 2),
        }
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# AI Vocal Coach (Text + Optional Voice Reply)
# ---------------------------------------------------------------------------
def build_coach_reply(prompt: str, analysis_result: dict | None) -> str:
    q = prompt.lower().strip()
    score_txt = ""
    if analysis_result and analysis_result.get("score") is not None:
        score_txt = f" Tumhara latest Sur-Taal score {analysis_result['score']}/100 hai."

    if any(k in q for k in ["noise", "shor", "background", "clean", "enhance"]):
        return (
            "Background noise kam karne ke liye Studio mein Vocal Cleanup / Denoise on rakho, "
            "earphones monitor use karo, aur mic se 6-8 inch doori rakho." + score_txt
        )
    if any(k in q for k in ["scale", "sur", "pitch", "besura", "riyaaz", "warm"]):
        return (
            "Sa-Re-Ga-Ma-Pa-Dha-Ni-Sa ko slow tempo mein 3 minute hold karo. "
            "Cyan pitch contour agar zigzag hai toh glide (meend) ko smooth karo." + score_txt
        )
    if any(k in q for k in ["breath", "saans", "high note", "falsetto"]):
        return (
            "Diaphragm se steady breath lo aur high notes par gale ko tight mat karo; "
            "pehle soft 'AA' ya 'OM' vowel par practice karo." + score_txt
        )
    return (
        f"Coach tip:{score_txt} Ek short 10-15 sec clip record karo, "
        "Noise Reduction apply karo, aur heatmap mein cyan line ki steadiness check karo."
    )


def synthesize_coach_audio(text: str) -> bytes | None:
    if not HAS_GTTS or not text.strip():
        return None
    try:
        tts = gTTS(text=text[:350], lang="en")
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Session Initialization
# ---------------------------------------------------------------------------
if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None
if "show_onboarding" not in st.session_state:
    st.session_state["show_onboarding"] = True
if "guest_comments" not in st.session_state:
    st.session_state["guest_comments"] = {}
if "coach_messages" not in st.session_state:
    st.session_state["coach_messages"] = [
        {
            "role": "assistant",
            "text": "Namaste! Main SurAI Coach hoon. Apni riyaz, scale, ya noise cleanup ke baare mein text ya voice se pooch sakti ho.",
            "audio": None,
        }
    ]

prune_guest_comments()

# ---------------------------------------------------------------------------
# Sidebar Navigation & Auth
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎙️ SurAI Studio")
    page = st.radio(
        "Navigate",
        ["Studio", "Vocal Guide", "AI Coach", "Community Feed"],
        label_visibility="collapsed",
    )
    st.divider()
    if st.session_state["auth_user"]:
        st.success(f"Signed in: **{st.session_state['auth_user']}**")
        if st.button("Logout", use_container_width=True):
            st.session_state["auth_user"] = None
            st.rerun()
    else:
        st.caption("Guest mode: Private studio & AI coach free hain. Guest comments temporary (15 min) rehte hain.")

if st.session_state["show_onboarding"]:
    ob_l, ob_r = st.columns([6, 1])
    with ob_l:
        st.markdown(
            """
            <div class="onboarding-card">
                <strong>First-Time Guide:</strong>
                <b>Studio</b> mein vocal record/clean/export karo •
                <b>Vocal Guide</b> mein scale & drills dekho •
                <b>AI Coach</b> se text/voice feedback lo •
                <b>Community Feed</b> mein posts dekho (sirf owner apni post/comment delete kar sakta hai).
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ob_r:
        if st.button("Hide", key="hide_onboarding"):
            st.session_state["show_onboarding"] = False
            st.rerun()

# ---------------------------------------------------------------------------
# PAGE 1: STUDIO
# ---------------------------------------------------------------------------
if page == "Studio":
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill-badge">HIGH-CONTRAST STUDIO • VOCAL CLEANUP • REAL PITCH METRICS</div>
            <h1 style="margin:0; font-size:2.05rem;">SurAI Studio</h1>
            <p style="margin:6px 0 0 0;">
                Apni awaaz record karo, background noise kam karo, sur-taal heatmap dekho, aur MP3 export karo.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("**STEP 01 • BACKING TRACK (OPTIONAL)**")
        bg_source = st.radio(
            "Track source",
            ["None (Vocal Only)", "Upload Track", "Bollywood / Riyaz Guidance Preset"],
            horizontal=True,
        )
        bg_file = None
        preset_choice = None
        if bg_source == "Upload Track":
            bg_file = st.file_uploader(f"Upload backing track (Max {MAX_FILE_MB}MB)", type=list(ALLOWED_EXTS), key="bg_uploader")
        elif bg_source == "Bollywood / Riyaz Guidance Preset":
            preset_choice = st.selectbox(
                "Guidance / Scale Preset",
                [
                    "Sa-Re-Ga-Ma Tanpura (C# Scale - Male/Low)",
                    "Sa-Re-Ga-Ma Tanpura (G# Scale - Female/Soft)",
                    "Romantic Acoustic Chord Guide (A Minor)",
                    "Upbeat Bollywood Groove Guide (D Major)",
                ],
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("**STEP 02 • LIVE VOCAL / RECORDING**")
        vocal_mode = st.radio("Vocal input kaise dena hai?", ["Live Mic Record", "Upload Vocal File"], horizontal=True)
        vocal_file = st.audio_input("Apni awaaz record karein") if vocal_mode == "Live Mic Record" else st.file_uploader(
            f"Vocal file (Max {MAX_FILE_MB}MB)", type=list(ALLOWED_EXTS), key="vocal_uploader"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    c_gain1, c_gain2, c_clean = st.columns(3)
    with c_gain1:
        vocal_gain_db = st.slider("Vocal Volume Boost (dB)", -10.0, 12.0, 2.0, 0.5)
    with c_gain2:
        bg_gain_db = st.slider("Backing Track Volume (dB)", -24.0, 6.0, -8.0, 0.5)
    with c_clean:
        enable_cleanup = st.toggle("Noise Reduction & Vocal Enhance", value=True)
        cleanup_strength = st.slider("Cleanup Strength", 0.2, 1.0, 0.65, 0.05, disabled=not enable_cleanup)

    if st.button("✨ Analyze Sur-Taal, Clean Voice & Export MP3", type="primary", use_container_width=True):
        if vocal_file is None:
            st.warning("Pehle Step 02 mein vocal (mic ya file) do.")
        else:
            vocal_bytes = vocal_file.getvalue()
            bg_bytes = bg_file.getvalue() if (bg_source == "Upload Track" and bg_file is not None) else None
            if len(vocal_bytes) > MAX_FILE_BYTES or (bg_bytes is not None and len(bg_bytes) > MAX_FILE_BYTES):
                st.error(f"Files {MAX_FILE_MB}MB ya usse kam honi chahiye.")
            else:
                with st.spinner("Noise cleanup, sur-taal analysis aur MP3 export chal raha hai..."):
                    v_ext = "wav" if vocal_mode == "Live Mic Record" else get_ext(getattr(vocal_file, "name", None), "ogg")
                    cleanup_note = "Disabled"
                    working_vocal_bytes = vocal_bytes
                    working_vocal_ext = v_ext
                    if enable_cleanup:
                        working_vocal_bytes, cleanup_note = enhance_vocal_audio(vocal_bytes, v_ext, cleanup_strength)
                        working_vocal_ext = "mp3"

                    score, heatmap_bytes, _, _, meta = compute_sur_taal_analysis(working_vocal_bytes, ext=working_vocal_ext)
                    vocal_seg = load_audio_segment(working_vocal_bytes, working_vocal_ext, gain_db=vocal_gain_db)

                    out_name = "surai_vocal_only.mp3"
                    if bg_bytes is not None:
                        bg_ext = get_ext(getattr(bg_file, "name", None), "mp3")
                        bg_seg = load_audio_segment(bg_bytes, bg_ext, gain_db=bg_gain_db)
                        target_len = min(len(bg_seg), max(len(vocal_seg), 1000))
                        final_audio = bg_seg[:target_len].overlay(vocal_seg[:target_len])
                        out_name = "surai_studio_mix.mp3"
                    elif bg_source == "Bollywood / Riyaz Guidance Preset" and preset_choice:
                        duration_sec = max(len(vocal_seg) / 1000.0, 15.0)
                        bg_seg = generate_zero_copyright_track(preset_choice, duration_sec=duration_sec) + bg_gain_db
                        target_len = min(len(bg_seg), max(len(vocal_seg), 1000))
                        final_audio = bg_seg[:target_len].overlay(vocal_seg[:target_len])
                        out_name = "surai_guidance_mix.mp3"
                    else:
                        final_audio = vocal_seg

                    mp3_buf = io.BytesIO()
                    final_audio.export(mp3_buf, format="mp3", bitrate="192k")

                    st.session_state["surai_result"] = {
                        "score": score,
                        "meta": meta,
                        "cleanup_note": cleanup_note,
                        "heatmap": heatmap_bytes,
                        "mp3_bytes": mp3_buf.getvalue(),
                        "file_name": out_name,
                        "preset": preset_choice if bg_source == "Bollywood / Riyaz Guidance Preset" else None,
                    }
                    gc.collect()

    result = st.session_state.get("surai_result")
    if result:
        st.divider()
        meta = result.get("meta", {})
        if meta.get("status") != "ok":
            st.warning(meta.get("message", "Audio analysis warning."))
        else:
            st.caption(meta.get("message", ""))

        m1, m2, m3 = st.columns(3)
        m1.metric("Sur-Taal Score", f"{result['score']} / 100" if result["score"] is not None else "N/A (No Pitch)")
        m2.metric("Voiced Ratio", f"{meta.get('voiced_ratio', 0)}%")
        m3.metric("Cleanup", result.get("cleanup_note", "Off")[:28])

        if result.get("heatmap"):
            st.image(result["heatmap"], use_container_width=True)
        st.audio(result["mp3_bytes"], format="audio/mp3")
        st.download_button(
            "⬇️ Download Audio (MP3)",
            data=result["mp3_bytes"],
            file_name=result.get("file_name", "surai_vocal_only.mp3"),
            mime="audio/mpeg",
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# PAGE 2: VOCAL GUIDE
# ---------------------------------------------------------------------------
elif page == "Vocal Guide":
    st.markdown("## 🎼 Bollywood & Vocal Guidance")
    st.caption("Yahan se scale selection, breath drills, aur heatmap reading ki clear steps milti hain.")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("### Romantic / Soft Bollywood")
        st.write("- **Scale:** G# Minor / A Minor (female/soft) ya C# Minor (male)")
        st.write("- **Focus:** Smooth meend bina sharp pitch jump ke")
        st.write("- **Mic Tip:** Earphones monitor ke saath record karo")
        st.markdown("</div>", unsafe_allow_html=True)
    with g2:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("### Riyaz & Sur-Taal Drills")
        st.write("- **Sa-Re-Ga-Ma-Pa-Dha-Ni-Sa** slow tempo mein hold karo")
        st.write("- **Heatmap Check:** Cyan line jitni steady hogi, score utna better hoga")
        st.write("- **Cleanup:** Studio mein Noise Reduction toggle on rakho")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# PAGE 3: AI COACH (Text + Voice Input/Output)
# ---------------------------------------------------------------------------
elif page == "AI Coach":
    st.markdown("## 🤖 AI Vocal Coach (Text + Audio)")
    st.caption("Yahan se tum voice ya text mein feedback le sakti ho aur coach ka audio reply sun sakti ho.")

    for msg in st.session_state["coach_messages"]:
        css_cls = "coach-bubble-ai" if msg["role"] == "assistant" else "coach-bubble-user"
        prefix = "🎙️ Coach" if msg["role"] == "assistant" else "You"
        st.markdown(f'<div class="{css_cls}"><strong>{prefix}:</strong> {msg["text"]}</div>', unsafe_allow_html=True)
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")

    voice_q = st.audio_input("Voice se sawaal poochho (optional)")
    text_q = st.text_input("Ya text mein likho", placeholder="e.g. Mera sur unstable kyun hai ya noise kaise kam karoon?")

    if st.button("Send to AI Coach", type="primary"):
        prompt = text_q.strip()
        if not prompt and voice_q is not None:
            prompt = "Voice note feedback requested on my recent vocal take."
        if prompt:
            st.session_state["coach_messages"].append({"role": "user", "text": prompt, "audio": None})
            reply = build_coach_reply(prompt, st.session_state.get("surai_result"))
            reply_audio = synthesize_coach_audio(reply)
            st.session_state["coach_messages"].append({"role": "assistant", "text": reply, "audio": reply_audio})
            st.rerun()
        else:
            st.warning("Text ya voice input do.")

# ---------------------------------------------------------------------------
# PAGE 4: COMMUNITY FEED (Ownership-Safe Delete + Ephemeral Guest Comments)
# ---------------------------------------------------------------------------
else:
    st.markdown("## 🌐 Community Feed")
    st.caption(
        "Signed-in users ka data safe rehta hai aur sirf wahi apni post/comment delete kar sakte hain. "
        "Guest comments sirf 15 min ke temporary session mein rehte hain."
    )

    posts = load_posts()
    current_user = st.session_state["auth_user"]
    current_key = normalize_user(current_user) if current_user else None

    with st.expander("🔐 Account (Signup / Login)", expanded=current_user is None):
        tab_login, tab_signup = st.tabs(["Login", "Signup"])
        with tab_login:
            l_user = st.text_input("Username", key="login_user")
            l_pass = st.text_input("Password", type="password", key="login_pass")
            if st.button("Login", key="btn_login"):
                ok, msg = login_user(l_user, l_pass)
                if ok:
                    st.session_state["auth_user"] = l_user.strip()
                    st.rerun()
                else:
                    st.error(msg)
        with tab_signup:
            s_user = st.text_input("Choose Username", key="signup_user")
            s_pass = st.text_input("Create Password", type="password", key="signup_pass")
            if st.button("Create Account & Signup", key="btn_signup"):
                ok, msg = signup_user(s_user, s_pass)
                if ok:
                    st.session_state["auth_user"] = s_user.strip()
                    st.rerun()
                else:
                    st.error(msg)

    if current_user:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown(f"### Publish Publicly as **{current_user}**")
        title = st.text_input("Track / Cover Title", placeholder="e.g. Main Agar Kahoon - Vocal Practice")
        mood_tag = st.selectbox("Category", ["Bollywood Cover", "Vocal Only Riyaz", "Original Shayari/Song"])
        comments_enabled = st.toggle("Allow Comments on this public post", value=True)
        pub_audio = st.file_uploader(f"Upload Audio (Max {MAX_FILE_MB}MB)", type=list(ALLOWED_EXTS), key="pub_audio")

        if st.button("🚀 Publish Publicly", type="primary"):
            if not title.strip() or pub_audio is None:
                st.warning("Title aur audio file dono do.")
            elif len(pub_audio.getvalue()) > MAX_FILE_BYTES:
                st.error(f"Audio {MAX_FILE_MB}MB se kam hona chahiye.")
            else:
                ext = get_ext(pub_audio.name, "mp3")
                post_id = uuid.uuid4().hex[:10]
                saved_path = os.path.join(MEDIA_DIR, f"post_{post_id}.{ext}")
                with open(saved_path, "wb") as f:
                    f.write(pub_audio.getvalue())

                posts.insert(
                    0,
                    {
                        "id": post_id,
                        "author": current_user,
                        "owner_key": current_key,
                        "title": title.strip(),
                        "category": mood_tag,
                        "audio_path": saved_path,
                        "comments_enabled": comments_enabled,
                        "comments": [],
                        "created_at": datetime.now().strftime("%d %b %Y, %H:%M"),
                    },
                )
                save_posts(posts)
                st.success("Public post live ho gaya!")
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    if not posts:
        st.write("Abhi koi public post nahi hai.")
    else:
        for idx, post in enumerate(list(posts)):
            post_owner_key = post.get("owner_key") or normalize_user(post.get("author", ""))
            is_post_owner = current_key is not None and current_key == post_owner_key

            st.markdown('<div class="post-card">', unsafe_allow_html=True)
            top_l, top_r = st.columns([3, 1.4])
            with top_l:
                st.markdown(f"**{post['title']}** • `{post['category']}`")
                st.caption(f"By @{post['author']} • {post['created_at']}")
            with top_r:
                if is_post_owner:
                    new_state = st.toggle("Comments", value=post.get("comments_enabled", True), key=f"toggle_{post['id']}_{idx}")
                    if new_state != post.get("comments_enabled", True):
                        posts[idx]["comments_enabled"] = new_state
                        save_posts(posts)
                        st.rerun()
                    if st.button("🗑️ Delete Post", key=f"del_post_{post['id']}"):
                        if os.path.exists(post.get("audio_path", "")):
                            try:
                                os.remove(post["audio_path"])
                            except OSError:
                                pass
                        posts.pop(idx)
                        save_posts(posts)
                        st.rerun()

            if os.path.exists(post.get("audio_path", "")):
                st.audio(post["audio_path"])

            if post.get("comments_enabled", True):
                st.markdown("**Saved Comments (Signed-in)**")
                saved_comments = post.get("comments", [])
                for c_idx, c in enumerate(saved_comments):
                    c_col1, c_col2 = st.columns([6, 1])
                    with c_col1:
                        st.markdown(f"- **{c['user']}** ({c['time']}): {c['text']}")
                    with c_col2:
                        c_owner = c.get("owner_key") or normalize_user(c.get("user", ""))
                        if current_key is not None and current_key == c_owner:
                            if st.button("Delete", key=f"del_c_{post['id']}_{c_idx}"):
                                posts[idx]["comments"].pop(c_idx)
                                save_posts(posts)
                                st.rerun()

                guest_items = st.session_state["guest_comments"].get(post["id"], [])
                if guest_items:
                    st.caption("Temporary Guest Comments (auto-expire in 15 min, DB mein saved nahi):")
                    for g_idx, g in enumerate(guest_items):
                        g_col1, g_col2 = st.columns([6, 1])
                        with g_col1:
                            st.markdown(f"- *Guest* ({g['time']}): {g['text']}")
                        with g_col2:
                            if current_key is None and st.button("Delete", key=f"del_g_{post['id']}_{g_idx}"):
                                st.session_state["guest_comments"][post["id"]].pop(g_idx)
                                st.rerun()

                c_text = st.text_input("Add a comment", key=f"c_input_{post['id']}", placeholder="Apna feedback likho...")
                if st.button("Post Comment", key=f"c_btn_{post['id']}"):
                    if c_text.strip():
                        new_c = {"user": current_user or "Guest", "text": c_text.strip(), "time": datetime.now().strftime("%H:%M")}
                        if current_user:
                            new_c["owner_key"] = current_key
                            posts[idx].setdefault("comments", []).append(new_c)
                            save_posts(posts)
                        else:
                            new_c["created_ts"] = time.time()
                            st.session_state["guest_comments"].setdefault(post["id"], []).append(new_c)
                        st.rerun()
            else:
                st.caption("🔒 Creator ne is post par comments off rakhe hain.")
            st.markdown("</div>", unsafe_allow_html=True)
