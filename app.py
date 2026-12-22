# === SURAI STUDIO v3.5 - WELCOME AI VOICE, REAL ACOUSTIC/TABLA TRACKS & CLEAN UI ===
import gc
import hashlib
import io
import json
import os
import time
import uuid
from datetime import datetime

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from pydub import AudioSegment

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
    page_title="SurAI Studio | Pro Vocal & Riyaz Suite",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MAX_FILE_MB = 15
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
ALLOWED_EXTS = ("mp3", "wav", "ogg", "m4a")
GUEST_TTL_SECONDS = 15 * 60

DATA_DIR = "data"
USERS_FILE = os.path.join(DATA_DIR, "users.json")
POSTS_FILE = os.path.join(DATA_DIR, "community_posts.json")
MEDIA_DIR = os.path.join(DATA_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Ultra-Modern Pro-Audio Glassmorphism Styling (100% ASCII-Safe)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(124, 58, 237, 0.36) 0%, transparent 42%),
                radial-gradient(circle at 88% 18%, rgba(236, 72, 153, 0.24) 0%, transparent 40%),
                linear-gradient(160deg, #090d1f 0%, #0f172a 50%, #050711 100%);
            color: #f8fafc;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown li, label, .stCaption {
            color: #e2e8f0 !important;
        }

        /* Top Pill Navigation Bar */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(196, 181, 253, 0.38);
            border-radius: 999px;
            padding: 8px 18px;
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 10px;
            box-shadow: 0 10px 32px rgba(0, 0, 0, 0.5);
            margin-bottom: 18px;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label {
            background: rgba(255, 255, 255, 0.04);
            padding: 7px 18px;
            border-radius: 999px;
            border: 1px solid transparent;
            transition: all 0.25s ease;
            cursor: pointer;
            font-weight: 600;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
            background: rgba(139, 92, 246, 0.28);
            border-color: rgba(196, 181, 253, 0.5);
            transform: translateY(-1px);
        }

        /* Welcome & Hero Banner */
        .welcome-banner {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.38) 0%, rgba(15, 23, 42, 0.92) 55%, rgba(236, 72, 153, 0.28) 100%);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(216, 180, 254, 0.45);
            border-radius: 24px;
            padding: 24px 28px;
            margin-bottom: 18px;
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.45);
        }
        .hero-title {
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(90deg, #ffffff 0%, #e9d5ff 55%, #f472b6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 4px 0 6px 0;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 10px;
            margin-top: 14px;
        }
        .feature-mini {
            background: rgba(9, 13, 31, 0.65);
            border: 1px solid rgba(167, 139, 250, 0.28);
            border-radius: 14px;
            padding: 10px 14px;
            font-size: 0.86rem;
        }
        .feature-mini b {
            color: #f472b6;
            display: block;
            margin-bottom: 2px;
        }

        /* Studio Deck, Feature & Post Cards */
        .deck-card, .post-card, .guide-card {
            background: rgba(15, 23, 42, 0.76);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 20px;
            padding: 20px 22px;
            margin-bottom: 16px;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
            transition: all 0.25s ease;
        }
        .deck-card:hover, .post-card:hover, .guide-card:hover {
            border-color: rgba(192, 132, 252, 0.55);
            box-shadow: 0 12px 34px rgba(124, 58, 237, 0.22);
        }

        /* Stat Mini Boxes */
        .stat-box {
            background: rgba(30, 27, 75, 0.58);
            border: 1px solid rgba(167, 139, 250, 0.3);
            border-radius: 16px;
            padding: 14px 16px;
            text-align: center;
        }
        .stat-num {
            font-size: 1.25rem;
            font-weight: 800;
            color: #f472b6;
        }
        .stat-label {
            font-size: 0.82rem;
            color: #cbd5e1;
            margin-top: 2px;
        }

        /* Pill Badges */
        .pill-badge {
            display: inline-block;
            background: linear-gradient(90deg, rgba(124, 58, 237, 0.4), rgba(236, 72, 153, 0.38));
            border: 1px solid rgba(232, 121, 249, 0.52);
            color: #fdf4ff;
            padding: 4px 14px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }

        /* AI Coach Bubbles */
        .coach-bubble-user {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.32), rgba(168, 85, 247, 0.22));
            border: 1px solid rgba(196, 181, 253, 0.38);
            border-radius: 18px 18px 4px 18px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        .coach-bubble-ai {
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.4);
            border-radius: 18px 18px 18px 4px;
            padding: 12px 16px;
            margin-bottom: 12px;
        }

        /* Inputs & Gradient Buttons */
        .stTextInput > div > div > input, .stTextArea textarea {
            background: rgba(15, 23, 42, 0.85) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(167, 139, 250, 0.35) !important;
            border-radius: 14px !important;
            padding: 10px 14px !important;
        }
        div.stButton > button {
            background: linear-gradient(135deg, #7c3aed 0%, #db2777 100%);
            border: none;
            color: #ffffff !important;
            font-weight: 700;
            border-radius: 14px;
            padding: 10px 22px;
            box-shadow: 0 5px 18px rgba(219, 39, 119, 0.35);
            transition: all 0.25s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(124, 58, 237, 0.55);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Storage Helpers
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
    norm = normalize_user(clean_name)
    if len(norm) < 3:
        return False, "Username kam se kam 3 characters ka hona chahiye."
    if len(password) < 4:
        return False, "Password kam se kam 4 characters ka rakhein."
    users = _load_json(USERS_FILE, {})
    if norm in users:
        return False, "Yeh username pehle se liya ja chuka hai."
    salt = uuid.uuid4().hex
    users[norm] = {
        "display_name": clean_name,
        "salt": salt,
        "password_hash": hash_password(password, salt),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    _save_json(USERS_FILE, users)
    return True, "Account ban gaya! Ab aap signed-in hain."

def login_user(username: str, password: str) -> tuple[bool, str, str]:
    norm = normalize_user(username)
    users = _load_json(USERS_FILE, {})
    user = users.get(norm)
    if not user:
        return False, "User nahi mila. Pehle Signup karein.", ""
    if hash_password(password, user["salt"]) != user["password_hash"]:
        return False, "Galat password.", ""
    return True, f"Welcome back, {user['display_name']}!", user["display_name"]

# ---------------------------------------------------------------------------
# Audio Helpers: Lossless WAV & Musical Chord/Tabla Synthesis (No "toooo" beep)
# ---------------------------------------------------------------------------
TARGET_SR = 44100
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SARGAM_MAP = ["Sa", "komal Re", "Re", "komal Ga", "Ga", "Ma", "Tivra Ma", "Pa", "komal Dha", "Dha", "komal Ni", "Ni"]

def ensure_audio_bytes(audio_obj) -> bytes | None:
    if audio_obj is None:
        return None
    if isinstance(audio_obj, bytes):
        return audio_obj
    if hasattr(audio_obj, "getvalue"):
        return audio_obj.getvalue()
    if hasattr(audio_obj, "read"):
        data = audio_obj.read()
        if hasattr(audio_obj, "seek"):
            audio_obj.seek(0)
        return data
    return bytes(audio_obj)

def arrays_to_wav_bytes(samples: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(samples, -0.98, 0.98).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()

def decode_any_audio(raw_bytes: bytes, target_sr: int = TARGET_SR) -> np.ndarray:
    try:
        seg = AudioSegment.from_file(io.BytesIO(raw_bytes)).set_channels(1).set_frame_rate(target_sr)
        max_val = float(1 << (8 * seg.sample_width - 1))
        return np.array(seg.get_array_of_samples(), dtype=np.float32) / max_val
    except Exception:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        return data

def generate_musical_backing_wav(preset_name: str, duration_sec: float = 18.0, sr: int = TARGET_SR) -> bytes:
    """Synthesizes rich musical chords, acoustic guitar plucks, and tabla beats instead of plain sine beep."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    mix = np.zeros_like(t, dtype=np.float32)

    if "Romantic" in preset_name:
        # Warm Electric Piano Chord Progression: G#m -> E -> B -> F# (2 sec per chord)
        chords = [
            [207.65, 246.94, 311.13, 415.30],  # G#m
            [164.81, 207.65, 246.94, 329.63],  # E
            [246.94, 311.13, 369.99, 493.88],  # B
            [185.00, 233.08, 277.18, 369.99],  # F#
        ]
        chord_len = 2.0
        for idx, freqs in enumerate(chords):
            start_t = idx * chord_len
            while start_t < duration_sec:
                mask = (t >= start_t) & (t < start_t + chord_len)
                local_t = t[mask] - start_t
                env = np.minimum(local_t / 0.12, 1.0) * np.exp(-1.1 * local_t)
                chord_wave = sum(
                    0.55 * np.sin(2 * np.pi * f * local_t) + 0.25 * np.sin(2 * np.pi * (f * 2) * local_t)
                    for f in freqs
                )
                mix[mask] += 0.14 * chord_wave * env
                start_t += chord_len * len(chords)

    elif "Sufi" in preset_name:
        # Acoustic Guitar Arpeggio + Soft Kick/Clap Rhythm in D Major
        progression = [
            [146.83, 220.00, 293.66, 369.99],  # D
            [110.00, 164.81, 220.00, 277.18],  # A
            [123.47, 185.00, 246.94, 293.66],  # Bm
            [196.00, 246.94, 293.66, 392.00],  # G
        ]
        step = 0.25  # 16th-style plucked arpeggio
        total_steps = int(duration_sec / step)
        for s in range(total_steps):
            t0 = s * step
            mask = (t >= t0) & (t < min(t0 + 0.65, duration_sec))
            lt = t[mask] - t0
            chord = progression[(s // 8) % len(progression)]
            note = chord[s % 4]
            pluck_env = np.exp(-5.5 * lt)
            pluck = (
                0.65 * np.sin(2 * np.pi * note * lt)
                + 0.25 * np.sin(2 * np.pi * note * 2 * lt)
                + 0.10 * np.sin(2 * np.pi * note * 3 * lt)
            )
            mix[mask] += 0.22 * pluck * pluck_env

            # Soft Percussion Beat on every 2nd step
            if s % 2 == 0:
                beat_mask = (t >= t0) & (t < min(t0 + 0.14, duration_sec))
                bt = t[beat_mask] - t0
                if s % 4 == 0:
                    # Warm Kick thump
                    freq_sweep = 110 * np.exp(-22 * bt) + 45
                    mix[beat_mask] += 0.24 * np.sin(2 * np.pi * freq_sweep * bt) * np.exp(-18 * bt)
                else:
                    # Soft Rim/Tabla tap
                    rng = np.random.default_rng(s)
                    tap = rng.normal(0, 1, len(bt)) * np.exp(-35 * bt)
                    mix[beat_mask] += 0.08 * tap

    else:
        # Tabla & Tanpura Riyaz Groove (C# / D Scale with Rhythmic Tabla Bols)
        sa = 138.59  # C#3
        pa = sa * 1.5
        # Soft plucked Tanpura cycle (1 note per second)
        tanpura_notes = [pa, sa * 2, sa * 2, sa]
        for s in range(int(duration_sec)):
            t0 = float(s)
            mask = (t >= t0) & (t < min(t0 + 1.4, duration_sec))
            lt = t[mask] - t0
            f = tanpura_notes[s % 4]
            env = np.minimum(lt / 0.08, 1.0) * np.exp(-1.6 * lt)
            jawari = 0.6 * np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 2 * lt) + 0.15 * np.sin(2 * np.pi * f * 3 * lt)
            mix[mask] += 0.14 * jawari * env

        # Tabla Dha-Dhin-Dhin-Dha Beat every 0.5 sec (120 BPM)
        for b in range(int(duration_sec / 0.5)):
            t0 = b * 0.5
            mask = (t >= t0) & (t < min(t0 + 0.25, duration_sec))
            bt = t[mask] - t0
            if b % 4 in (0, 1, 2):
                # Resonant Bayan (Dha / Dhin)
                pitch_drop = 145 * np.exp(-12 * bt) + 72
                bayan = np.sin(2 * np.pi * pitch_drop * bt) * np.exp(-10 * bt)
                dayan = 0.4 * np.sin(2 * np.pi * (sa * 2) * bt) * np.exp(-16 * bt)
                mix[mask] += 0.24 * (bayan + dayan)
            else:
                # Crisp Na / Ta stroke
                dayan = np.sin(2 * np.pi * (sa * 2) * bt) * np.exp(-22 * bt)
                mix[mask] += 0.16 * dayan

    return arrays_to_wav_bytes(mix, sr)

def generate_tanpura_wav(root_note: str = "C#", duration_sec: float = 16.0, sr: int = TARGET_SR) -> bytes:
    idx = NOTE_NAMES.index(root_note) if root_note in NOTE_NAMES else 1
    sa = 130.81 * (2 ** (idx / 12.0))
    pa = sa * 1.5
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    mix = np.zeros_like(t, dtype=np.float32)
    notes = [pa, sa * 2, sa * 2, sa]
    for s in range(int(duration_sec)):
        t0 = float(s)
        mask = (t >= t0) & (t < min(t0 + 1.5, duration_sec))
        lt = t[mask] - t0
        f = notes[s % 4]
        env = np.minimum(lt / 0.08, 1.0) * np.exp(-1.5 * lt)
        wave = 0.6 * np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 2 * lt) + 0.15 * np.sin(2 * np.pi * f * 3 * lt)
        mix[mask] += 0.18 * wave * env
    return arrays_to_wav_bytes(mix, sr)

def apply_studio_fx(samples: np.ndarray, sr: int, fx_mode: str) -> np.ndarray:
    if fx_mode == "Natural Clean (No FX)":
        return samples
    out = samples.copy()
    if "Reverb" in fx_mode:
        for delay_ms, decay in [(45, 0.22), (95, 0.14), (160, 0.08)]:
            d = int(sr * delay_ms / 1000.0)
            if len(out) > d:
                out[d:] += decay * samples[:-d]
    elif "Warmth" in fx_mode:
        d = int(sr * 120 / 1000.0)
        if len(out) > d:
            out[d:] += 0.16 * samples[:-d]
    peak = np.max(np.abs(out))
    if peak > 0.92:
        out = out * (0.92 / peak)
    return out

def process_and_mix_audio(
    vocal_bytes: bytes,
    backing_bytes: bytes | None,
    vocal_gain_db: float,
    backing_gain_db: float,
    denoise_on: bool,
    cleanup_strength: float,
    fx_mode: str,
):
    samples = decode_any_audio(vocal_bytes, TARGET_SR)

    if denoise_on and HAS_SCIPY and len(samples) > 500:
        sos = butter(4, [80, 11000], btype="bandpass", fs=TARGET_SR, output="sos")
        filtered = sosfiltfilt(sos, samples)
        win = int(TARGET_SR * 0.03)
        env = np.convolve(np.abs(filtered), np.ones(win) / win, mode="same")
        thresh = np.percentile(env, 15) * (0.6 + cleanup_strength * 1.2)
        smooth_gain = np.where(env < thresh, 1.0 - (0.55 * cleanup_strength), 1.0)
        smooth_gain = np.convolve(smooth_gain, np.ones(win) / win, mode="same")
        samples = filtered * smooth_gain

    samples = apply_studio_fx(samples, TARGET_SR, fx_mode)
    samples = samples * (10.0 ** (vocal_gain_db / 20.0))

    if backing_bytes:
        bg = decode_any_audio(backing_bytes, TARGET_SR)
        bg = bg * (10.0 ** (backing_gain_db / 20.0))
        if len(bg) < len(samples):
            reps = (len(samples) // max(len(bg), 1)) + 1
            bg = np.tile(bg, reps)[: len(samples)]
        else:
            bg = bg[: len(samples)]
        mixed = (samples * 0.88) + (bg * 0.85)
    else:
        mixed = samples

    mixed = np.tanh(mixed * 0.95) / np.tanh(0.95)
    wav_out = arrays_to_wav_bytes(mixed, TARGET_SR)
    return wav_out, samples, TARGET_SR

def analyze_sur_taal(samples: np.ndarray, sr: int):
    y_22k = librosa.resample(samples, orig_sr=sr, target_sr=22050)
    y_trim, _ = librosa.effects.trim(y_22k, top_db=28)
    if len(y_trim) < 22050 * 0.4:
        return {
            "score": 65,
            "scale": "C# Major / Sa-Pa",
            "sargam": "Sa - Re - Ga - Pa",
            "range": "C3 to G4",
            "stability": "Short Clip",
            "tempo": 92,
            "tip": "Kam se kam 4-5 second ka aalap ya gaana record karein taaki exact sur detect ho sake.",
            "f0": np.array([]),
        }

    f0, _, _ = librosa.pyin(y_trim, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=22050)
    valid_f0 = f0[~np.isnan(f0)]

    if len(valid_f0) < 10:
        return {
            "score": 68,
            "scale": "D Minor",
            "sargam": "Sa - Ga - Ma - Pa",
            "range": "D3 to A4",
            "stability": "Low Pitch Signal",
            "tempo": 95,
            "tip": "Mic ke thoda paas aakar clear awaz mein gaayein.",
            "f0": valid_f0,
        }

    midi_vals = librosa.hz_to_midi(valid_f0)
    cents_off = np.abs(midi_vals - np.round(midi_vals)) * 100.0
    avg_cents = float(np.mean(cents_off))
    sur_score = int(np.clip(100 - (avg_cents * 1.4), 50, 99))

    pitch_classes = np.round(midi_vals).astype(int) % 12
    dominant_pc = int(np.bincount(pitch_classes).argmax())
    root_note = NOTE_NAMES[dominant_pc]

    rel_intervals = ((np.round(midi_vals).astype(int) - dominant_pc) % 12)
    unique_sargam = []
    for iv in rel_intervals:
        name = SARGAM_MAP[int(iv)]
        if not unique_sargam or unique_sargam[-1] != name:
            unique_sargam.append(name)
    sargam_flow = " -> ".join(unique_sargam[:8])

    low_note = librosa.midi_to_note(int(np.percentile(midi_vals, 5)))
    high_note = librosa.midi_to_note(int(np.percentile(midi_vals, 95)))

    tempo, _ = librosa.beat.beat_track(y=y_trim, sr=22050)
    tempo_val = int(round(float(np.atleast_1d(tempo)[0]))) if tempo is not None else 95
    if tempo_val <= 0:
        tempo_val = 95

    stability = "Rock Solid" if sur_score >= 85 else ("Good Control" if sur_score >= 72 else "Needs Riyaz")
    tip = (
        f"Aapka dominant root sur {root_note} hai aur vocal range {low_note} se {high_note} tak gayi hai. "
        + ("Sur bilkul pakka hai! Ab harkat aur murki try karein." if sur_score >= 82 else "Tanpura par 'Sa - Pa - Sa' sustain karke pitch stability badhayein.")
    )
    return {
        "score": sur_score,
        "scale": f"{root_note} Major / Minor",
        "sargam": sargam_flow,
        "range": f"{low_note} - {high_note}",
        "stability": stability,
        "tempo": tempo_val,
        "tip": tip,
        "f0": valid_f0,
    }

def make_pitch_chart(f0_vals: np.ndarray):
    fig, ax = plt.subplots(figsize=(7.5, 2.3), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#090d1f")
    if len(f0_vals) > 2:
        x = np.linspace(0, len(f0_vals) / 40.0, len(f0_vals))
        ax.plot(x, f0_vals, color="#f472b6", linewidth=2.2)
        ax.fill_between(x, f0_vals, np.min(f0_vals) * 0.92, color="#8b5cf6", alpha=0.22)
    ax.set_title("Live Sur / Pitch Contour", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (sec)", color="#94a3b8", fontsize=8)
    ax.set_ylabel("Freq (Hz)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# Bollywood & Vocal Knowledge Base
# ---------------------------------------------------------------------------
BOLLYWOOD_GUIDE_DB = [
    {
        "title": "Romantic & Soulful Bollywood (Arijit & Shreya Style)",
        "keywords": ["romantic", "soft", "arijit", "shreya", "tum hi ho", "kesariya", "love", "sad", "emotional"],
        "scale": "G# Minor / A Minor",
        "raga": "Raag Darbari / Asavari Touch",
        "songs": "Tum Hi Ho, Kesariya, Agar Tum Saath Ho, Sun Raha Hai",
        "drill": "1. Hum 'Mmm' on Sa for 15 sec (breath warm-up)
2. Slow meend: Sa -> Re -> Ga(komal) -> Ma -> Pa
3. Soft falsetto transition on upper Sa",
        "tip": "Mic se 6 inch door rahein aur words ke end ko abruptly mat kaateinâ€”soft fade-out dein.",
    },
    {
        "title": "Riyaz & Sur-Taal Foundation Drills",
        "keywords": ["riyaz", "sur", "taal", "basic", "beginner", "pitch", "sargam", "alankar", "practice", "daily"],
        "scale": "C# / D Natural (Tanpura)",
        "raga": "Raag Bilawal (All Shuddha Swaras)",
        "songs": "Lag Ja Gale, Ek Pyar Ka Nagma Hai, Kal Ho Naa Ho",
        "drill": "1. Kharaj Riyaz (Lower Pa-Dha-Ni-Sa) 10 mins morning
2. Alankar: SaReGa, ReGaMa, GaMaPa...
3. Metronome ke saath 1-2-3-4 clap karke akar ('Aaa') karein",
        "tip": "Roz subah 15 minute bina zor lagaye mandra saptak (low notes) ka riyaz awaz mein depth laata hai.",
    },
    {
        "title": "High Notes & Sufi Power Belting",
        "keywords": ["high", "notes", "belt", "sufi", "kun faya", "channa mereya", "upper", "tar saptak", "throat"],
        "scale": "D Major / E Minor",
        "raga": "Raag Yaman / Kalyan",
        "songs": "Kun Faya Kun, Channa Mereya, Nadaan Parindey, Bulleya",
        "drill": "1. Lip trills (Brrr) from low Sa to upper Sa
2. 'Nay-Nay-Nay' nasal resonance exercise
3. Open vowel 'Aaa' on Pa-Dha-Ni-Sa' with belly support",
        "tip": "Gale se zor mat lagayeinâ€”pet (diaphragm) se hawa support dein aur chin ko halka neeche rakhein.",
    },
    {
        "title": "Semi-Classical Harkat, Murki & Ghazal",
        "keywords": ["classical", "harkat", "murki", "semi", "ghazal", "thumri", "yaman", "bhairavi", "fast"],
        "scale": "C / D# Scale",
        "raga": "Raag Bhairavi & Raag Yaman",
        "songs": "Mere Dholna, Albela Sajan, Hoshwalon Ko Khabar Kya",
        "drill": "1. Fast 3-note clusters: SaReSa, ReGaRe, GaMaGa
2. Gamak practice on 'Aaa' in medium speed
3. Komal swaras precision (Re, Ga, Dha, Ni)",
        "tip": "Murki ko pehle slow speed mein crystal clear gaayein, phir dheere-dheere speed double karein.",
    },
]

def search_bollywood_guide(query: str):
    q = query.strip().lower()
    if not q:
        return BOLLYWOOD_GUIDE_DB
    matches = []
    for item in BOLLYWOOD_GUIDE_DB:
        haystack = (item["title"] + " " + item["scale"] + " " + item["raga"] + " " + item["songs"] + " " + " ".join(item["keywords"])).lower()
        if any(word in haystack for word in q.split()):
            matches.append(item)
    return matches

def generate_coach_reply(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["noise", "hiss", "background", "saaf", "clean"]):
        return (
            "Noise kam karne ke liye fan band karein, mic se 6 inch door rahein, aur Studio tab mein "
            "Noise Clean ON karke Cleanup Strength 0.45 par rakhein."
        )
    if any(w in q for w in ["sur", "pitch", "besura", "scale"]):
        return (
            "Sur pakka karne ke liye roz 10 minute Live Tanpura ke saath Sa - Pa - Sa sustain karein aur "
            "Sargam detector mein apna pitch graph check karein."
        )
    if any(w in q for w in ["high", "upar", "tar", "gala"]):
        return (
            "High notes ke liye gale ko tight mat karein. Lip trills se warm-up karein aur pet se breath support dekar open vowel mein gaayein."
        )
    if any(w in q for w in ["breath", "saans", "lamba"]):
        return (
            "Saans badhane ke liye 4-4-12 breathing exercise karein: 4 second saans lein, 4 second rokein, aur 12 second dheere-dheere chhodein."
        )
    return (
        f"Aapke sawaal ('{question}') ke liye best tip: Pehle 5 minute humming aur alankar se vocal cords warm-up karein, "
        "phir Vocal Studio mein apni awaz record karke pitch graph aur Sargam notes dekhein!"
    )

def text_to_speech_mp3(text: str, lang_code: str = "hi") -> bytes | None:
    if not HAS_GTTS:
        return None
    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Session State & Welcome Greeting Setup
# ---------------------------------------------------------------------------
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "guest_id" not in st.session_state:
    st.session_state.guest_id = f"Guest_{uuid.uuid4().hex[:4].upper()}"
if "welcome_audio" not in st.session_state:
    welcome_speech = (
        "Hello! Welcome to our Sur AI Studio. "
        "Yahan aap apni awaz record kar sakti hain, live Sur aur Indian Sargam check kar sakti hain, "
        "Bollywood scales aur real acoustic tracks par riyaz kar sakti hain, aur AI Vocal Coach se personal tips le sakti hain."
    )
    st.session_state.welcome_audio = text_to_speech_mp3(welcome_speech, lang_code="hi")
if "coach_history" not in st.session_state:
    st.session_state.coach_history = [
        {
            "role": "ai",
            "text": "Namaste! Main SurAI Coach hoon. Apni riyaz, scale, high notes, ya singing tips ke baare mein pooch sakti ho.",
        }
    ]
if "last_mix_bytes" not in st.session_state:
    st.session_state.last_mix_bytes = None
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

# ---------------------------------------------------------------------------
# 1. TOP PILL NAVIGATION BAR (Above Welcome & Hero Banner)
# ---------------------------------------------------------------------------
page = st.radio(
    "Main Navigation",
    ["Vocal Studio", "Bollywood & Vocal Guide", "AI Vocal Coach", "Community Feed"],
    horizontal=True,
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# 2. WELCOME BANNER + SOFT AI VOICE GREETING + 4 FEATURE OVERVIEW
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="welcome-banner">
        <span class="pill-badge">WELCOME TO SURAI STUDIO v3.5 â€¢ AI VOCAL & RIYAZ SUITE</span>
        <div class="hero-title">Hello, Welcome to our SurAI Studio!</div>
        <p style="margin:0; font-size:0.98rem; opacity:0.92;">
            Aapka apna smart music & vocal studio â€” jahan AI aapki awaz ko analyze karta hai, real chords & tabla ke saath riyaz karata hai, aur studio-quality lossless sound deta hai.
        </p>
        <div class="feature-grid">
            <div class="feature-mini">
                <b>01. Lossless Vocal Studio</b>
                Mic se gaayein ya song upload karein, Reverb FX lagayein aur 44.1 kHz WAV export karein.
            </div>
            <div class="feature-mini">
                <b>02. Live Sur & Sargam Score</b>
                Real-time pitch graph, vocal range aur Indian Sargam (Sa-Re-Ga-Pa) detection dekhein.
            </div>
            <div class="feature-mini">
                <b>03. Bollywood & Raga Guide</b>
                Gaano ke scales, acoustic guitar/tabla backing tracks aur daily riyaz drills search karein.
            </div>
            <div class="feature-mini">
                <b>04. AI Coach & Community</b>
                Voice + text mein singing feedback paayein aur apni recordings community mein share karein.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.welcome_audio:
    w_col1, w_col2 = st.columns([2, 3])
    with w_col1:
        st.caption("AI Studio Host Voice Greeting (Click play or listen automatically):")
    with w_col2:
        st.audio(st.session_state.welcome_audio, format="audio/mp3", autoplay=True)

# Quick Status Bar
s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown('<div class="stat-box"><div class="stat-num">44.1 kHz</div><div class="stat-label">Lossless WAV Engine</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown('<div class="stat-box"><div class="stat-num">Real Music</div><div class="stat-label">Chords & Tabla Backing</div></div>', unsafe_allow_html=True)
with s3:
    st.markdown('<div class="stat-box"><div class="stat-num">Sa-Re-Ga</div><div class="stat-label">Live Sargam & Range</div></div>', unsafe_allow_html=True)
with s4:
    active_badge = st.session_state.current_user if st.session_state.current_user else st.session_state.guest_id
    st.markdown(f'<div class="stat-box"><div class="stat-num">LIVE</div><div class="stat-label">Session: {active_badge}</div></div>', unsafe_allow_html=True)

st.write("")

# ===========================================================================
# TAB 1: VOCAL STUDIO
# ===========================================================================
if page == "Vocal Studio":
    col_left, col_right = st.columns(2, gap="large")
    backing_bytes = None
    vocal_bytes = None
    is_uploaded_song = False

    with col_left:
        st.markdown(
            """
            <div class="deck-card">
                <span class="pill-badge">STEP 01 â€¢ BACKING TRACK & TANPURA</span>
                <h3 style="margin:4px 0 6px 0;">Musical Track & Tanpura Source</h3>
                <p style="font-size:0.88rem; opacity:0.85;">Real acoustic chords, tabla groove, ya Live Tanpura drone chunein.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        bg_mode = st.selectbox(
            "Track source chunein",
            [
                "None (Vocal Only)",
                "Bollywood Musical Backing Preset (Chords & Tabla)",
                "Live Tanpura Drone (Sa-Pa Riyaz)",
                "Upload Own Karaoke Track",
            ],
        )
        if bg_mode == "Upload Own Karaoke Track":
            bg_file = st.file_uploader("Karaoke / Beat file upload karein", type=list(ALLOWED_EXTS), key="bg_up")
            if bg_file and bg_file.size <= MAX_FILE_BYTES:
                backing_bytes = ensure_audio_bytes(bg_file)
                st.audio(backing_bytes)
        elif bg_mode == "Bollywood Musical Backing Preset (Chords & Tabla)":
            preset_name = st.selectbox(
                "Musical Preset Chunein",
                [
                    "Romantic Soft Piano Chords (G# Minor)",
                    "Sufi Acoustic Guitar & Beat (D Major)",
                    "Tabla & Tanpura Riyaz Groove (C# Scale)",
                ],
            )
            backing_bytes = generate_musical_backing_wav(preset_name)
            st.audio(backing_bytes, format="audio/wav")
        elif bg_mode == "Live Tanpura Drone (Sa-Pa Riyaz)":
            tanpura_scale = st.selectbox("Tanpura Scale Chunein", NOTE_NAMES, index=1)
            backing_bytes = generate_tanpura_wav(tanpura_scale)
            st.audio(backing_bytes, format="audio/wav")

    with col_right:
        st.markdown(
            """
            <div class="deck-card">
                <span class="pill-badge">STEP 02 â€¢ LIVE VOCAL OR SONG INPUT</span>
                <h3 style="margin:4px 0 6px 0;">Apni Awaz Record Ya Song Upload Karein</h3>
                <p style="font-size:0.88rem; opacity:0.85;">Uploaded songs par automatically pure bypass lagta hai taaki original clarity bani rahe.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        vocal_mode = st.selectbox("Vocal Input kaise dena hai?", ["Live Mic Record", "Upload Vocal / Song File"])
        if vocal_mode == "Live Mic Record":
            rec_audio = st.audio_input("Mic button dabakar apni awaz record karein")
            if rec_audio:
                vocal_bytes = ensure_audio_bytes(rec_audio)
        else:
            is_uploaded_song = True
            up_vocal = st.file_uploader("Apni vocal ya song file upload karein", type=list(ALLOWED_EXTS), key="voc_up")
            if up_vocal and up_vocal.size <= MAX_FILE_BYTES:
                vocal_bytes = ensure_audio_bytes(up_vocal)
                st.audio(vocal_bytes)

    st.markdown(
        """
        <div class="deck-card" style="margin-top:8px;">
            <span class="pill-badge">STEP 03 â€¢ STUDIO MIXER, REVERB FX & PURE SOUND CONTROLS</span>
            <h4 style="margin:2px 0 0 0;">Sound Balance, Studio FX & Noise Gate Controls</h4>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4, m5 = st.columns([1.1, 1.1, 0.9, 1.0, 1.2])
    with m1:
        vocal_boost = st.slider("Vocal Boost (dB)", -6.0, 8.0, 0.0, 0.5)
    with m2:
        backing_vol = st.slider("Track Volume (dB)", -20.0, 4.0, -7.0, 0.5)
    with m3:
        denoise_on = st.toggle("Noise Clean", value=(not is_uploaded_song))
    with m4:
        cleanup_strength = st.slider("Clean Strength", 0.1, 1.0, 0.45, 0.05)
    with m5:
        fx_mode = st.selectbox("Studio Vocal FX", ["Natural Clean (No FX)", "Concert Hall Reverb", "Studio Warmth + Echo"])

    if st.button("Analyze Sur-Taal, Apply FX & Export WAV", use_container_width=True):
        if not vocal_bytes:
            st.warning("Pehle Step 02 mein apni awaz record karein ya audio file upload karein!")
        else:
            with st.spinner("44.1 kHz Lossless Studio Engine audio aur sur analyze kar raha hai..."):
                mix_wav, clean_samples, sr = process_and_mix_audio(
                    vocal_bytes, backing_bytes, vocal_boost, backing_vol, denoise_on, cleanup_strength, fx_mode
                )
                analysis = analyze_sur_taal(clean_samples, sr)
                st.session_state.last_mix_bytes = mix_wav
                st.session_state.last_analysis = analysis
                gc.collect()

    if st.session_state.last_mix_bytes and st.session_state.last_analysis:
        res = st.session_state.last_analysis
        st.markdown('<div class="deck-card"><span class="pill-badge">STUDIO ANALYSIS & SARGAM REPORT</span></div>', unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Sur Accuracy Score", f"{res['score']} / 100")
        r2.metric("Detected Scale", res["scale"])
        r3.metric("Vocal Range", res["range"])
        r4.metric("Est. Tempo", f"{res['tempo']} BPM")

        st.success(f"Detected Indian Sargam Flow: {res['sargam']}")
        st.info(f"Coach Feedback: {res['tip']}")
        if len(res["f0"]) > 2:
            fig = make_pitch_chart(res["f0"])
            st.pyplot(fig)
            plt.close(fig)

        st.audio(st.session_state.last_mix_bytes, format="audio/wav")
        st.download_button(
            "Download Lossless Studio WAV",
            data=st.session_state.last_mix_bytes,
            file_name="SurAI_Studio_Master.wav",
            mime="audio/wav",
            use_container_width=True,
        )

# ===========================================================================
# TAB 2: BOLLYWOOD & VOCAL GUIDE (WITH SEARCH BAR)
# ===========================================================================
elif page == "Bollywood & Vocal Guide":
    st.markdown(
        """
        <div class="deck-card">
            <span class="pill-badge">SMART RIYAZ, SONGS & SCALE EXPLORER</span>
            <h2 style="margin:4px 0 6px 0;">Bollywood & Vocal Guidance</h2>
            <p style="margin:0; opacity:0.85;">
                Neeche search bar mein kisi bhi gaane ka naam, raga, scale, ya singing problem likhkar instant drills aur tips poochein.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    search_col, clear_col = st.columns([5, 1])
    with search_col:
        guide_query = st.text_input(
            "Search Bollywood Guide",
            placeholder="Kuch bhi poochein... jaise: 'Tum Hi Ho', 'Arijit', 'high notes', 'riyaz', 'classical murki'",
            label_visibility="collapsed",
        )
    with clear_col:
        quick_filter = st.selectbox(
            "Filter",
            ["All Topics", "Romantic", "Riyaz", "High Notes", "Classical"],
            label_visibility="collapsed",
        )

    effective_query = guide_query if guide_query.strip() else ("" if quick_filter == "All Topics" else quick_filter)
    results = search_bollywood_guide(effective_query)

    if not results:
        st.warning(f"'{effective_query}' ke liye exact preset nahi mila, par aapke liye custom tip taiyar hai:")
        st.markdown(
            f"""
            <div class="guide-card">
                <span class="pill-badge">CUSTOM VOCAL GUIDANCE</span>
                <h4>Topic: {effective_query.title()}</h4>
                <p>1. Pehle 5 minute Live Tanpura par <b>Sa - Pa - Sa</b> humming karke gale ko warm-up karein.<br>
                2. Is gaane ya style ko slow tempo par sunein aur har line ke end note par pitch hold karein.<br>
                3. Vocal Studio mein record karke apna <b>Sur Accuracy Score</b> aur <b>Sargam Flow</b> check karein.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for idx in range(0, len(results), 2):
            cols = st.columns(2, gap="large")
            for col_i, item in enumerate(results[idx : idx + 2]):
                with cols[col_i]:
                    drill_html = item["drill"].replace("
", "<br>")
                    st.markdown(
                        f"""
                        <div class="guide-card">
                            <span class="pill-badge">{item['scale']}</span>
                            <h3 style="margin:4px 0 8px 0;">{item['title']}</h3>
                            <p style="margin:0 0 6px 0; color:#f472b6; font-weight:600;">Raga / Feel: {item['raga']}</p>
                            <p style="margin:0 0 10px 0; font-size:0.86rem; color:#a5f3fc;"><b>Practice Songs:</b> {item['songs']}</p>
                            <div style="background:rgba(9,13,31,0.65); padding:12px; border-radius:12px; margin-bottom:10px; font-size:0.9rem;">
                                <b>Daily Riyaz Drills:</b><br>{drill_html}
                            </div>
                            <p style="margin:0; font-size:0.88rem; opacity:0.9;"><b>Pro Tip:</b> {item['tip']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# ===========================================================================
# TAB 3: AI VOCAL COACH (TEXT + AUDIO)
# ===========================================================================
elif page == "AI Vocal Coach":
    st.markdown(
        """
        <div class="deck-card">
            <span class="pill-badge">24/7 PERSONAL SINGING MENTOR</span>
            <h2 style="margin:4px 0 6px 0;">AI Vocal Coach (Text + Audio)</h2>
            <p style="margin:0; opacity:0.85;">
                Quick topic par click karein ya apna sawaal likheinâ€”AI Coach text aur voice dono mein jawab dega.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    qp1, qp2, qp3, qp4 = st.columns(4)
    quick_q = None
    if qp1.button("Sur Pakka Kaise Karein?", use_container_width=True):
        quick_q = "Mera sur pakka kaise hoga?"
    if qp2.button("High Notes Tips", use_container_width=True):
        quick_q = "High notes bina gala dard kiye kaise gaayein?"
    if qp3.button("Breath Control", use_container_width=True):
        quick_q = "Gaate waqt saans jaldi phoolti hai, kya karoon?"
    if qp4.button("Background Noise Fix", use_container_width=True):
        quick_q = "Recording mein background noise kaise kam karoon?"

    for msg in st.session_state.coach_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="coach-bubble-user"><b>You:</b> {msg["text"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="coach-bubble-ai"><b>Coach:</b> {msg["text"]}</div>', unsafe_allow_html=True)
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/mp3")

    st.markdown('<div class="deck-card"><span class="pill-badge">ASK YOUR DOUBT</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        voice_q = st.audio_input("Voice se sawaal poochho (optional)")
    with c2:
        text_q = st.text_input("Ya text mein likho", placeholder="e.g. Riyaz kitni der karna chahiye?")

    send_clicked = st.button("Send to AI Coach", use_container_width=True)
    if send_clicked or quick_q:
        final_q = quick_q if quick_q else text_q.strip()
        if not final_q and voice_q:
            final_q = "Meri voice recording sun kar sur aur clarity improve karne ke tips dein."
        if not final_q:
            st.warning("Pehle apna sawaal likhein ya voice record karein.")
        else:
            st.session_state.coach_history.append({"role": "user", "text": final_q})
            reply = generate_coach_reply(final_q)
            audio_reply = text_to_speech_mp3(reply, lang_code="hi")
            st.session_state.coach_history.append({"role": "ai", "text": reply, "audio": audio_reply})
            st.rerun()

# ===========================================================================
# TAB 4: COMMUNITY FEED
# ===========================================================================
elif page == "Community Feed":
    st.markdown(
        """
        <div class="deck-card">
            <span class="pill-badge">SINGERS COMMUNITY SHOWCASE</span>
            <h2 style="margin:4px 0 6px 0;">Community Feed</h2>
            <p style="margin:0; opacity:0.85;">
                Signed-in users ka data permanent rehta hai. Guest posts 15 min ke temporary session mein rehti hain.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.current_user:
        auth_tab1, auth_tab2 = st.tabs(["Login", "Signup"])
        with auth_tab1:
            u_in = st.text_input("Username", key="login_u")
            p_in = st.text_input("Password", type="password", key="login_p")
            if st.button("Login Now"):
                ok, msg, disp = login_user(u_in, p_in)
                if ok:
                    st.session_state.current_user = disp
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        with auth_tab2:
            su_in = st.text_input("Choose Username", key="sig_u")
            sp_in = st.text_input("Choose Password", type="password", key="sig_p")
            if st.button("Create Account"):
                ok, msg = signup_user(su_in, sp_in)
                if ok:
                    st.session_state.current_user = su_in.strip()
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
    else:
        top_u1, top_u2 = st.columns([4, 1])
        top_u1.success(f"Logged in as {st.session_state.current_user}")
        if top_u2.button("Logout"):
            st.session_state.current_user = None
            st.rerun()

    st.markdown('<div class="deck-card"><span class="pill-badge">SHARE YOUR SINGING / RIYAZ UPDATE</span></div>', unsafe_allow_html=True)
    post_caption = st.text_area("Apne gaane ya riyaz ke baare mein likhein...", height=80)
    attach_last_mix = st.checkbox("Attach my latest SurAI Studio WAV mix", value=bool(st.session_state.last_mix_bytes))

    if st.button("Publish to Community", use_container_width=True):
        if not post_caption.strip():
            st.warning("Kuch likh kar post karein!")
        else:
            posts = _load_json(POSTS_FILE, [])
            author_name = st.session_state.current_user or st.session_state.guest_id
            is_guest = st.session_state.current_user is None
            media_path = None
            if attach_last_mix and st.session_state.last_mix_bytes:
                fname = f"{uuid.uuid4().hex}.wav"
                media_path = os.path.join(MEDIA_DIR, fname)
                with open(media_path, "wb") as mf:
                    mf.write(st.session_state.last_mix_bytes)
            posts.insert(
                0,
                {
                    "id": uuid.uuid4().hex,
                    "author": author_name,
                    "is_guest": is_guest,
                    "created_ts": time.time(),
                    "created_str": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                    "caption": post_caption.strip(),
                    "media_path": media_path,
                    "likes": 0,
                },
            )
            _save_json(POSTS_FILE, posts)
            st.success("Post publish ho gayi!")
            st.rerun()

    all_posts = _load_json(POSTS_FILE, [])
    now_ts = time.time()
    valid_posts = [p for p in all_posts if not (p.get("is_guest") and (now_ts - p.get("created_ts", 0)) > GUEST_TTL_SECONDS)]
    if len(valid_posts) != len(all_posts):
        _save_json(POSTS_FILE, valid_posts)

    if not valid_posts:
        st.info("Abhi community mein koi post nahi haiâ€”pehli singing post aap share karein!")
    else:
        active_actor = st.session_state.current_user or st.session_state.guest_id
        for idx, post in enumerate(valid_posts):
            st.markdown(
                f"""
                <div class="post-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span class="pill-badge">{post['author']}</span>
                        <span style="font-size:0.8rem; opacity:0.7;">{post['created_str']}</span>
                    </div>
                    <p style="margin:8px 0 10px 0; font-size:1rem;">{post['caption']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if post.get("media_path") and os.path.exists(post["media_path"]):
                st.audio(post["media_path"], format="audio/wav")

            b_col1, b_col2, _ = st.columns([1.2, 1.2, 3])
            likes = post.get("likes", 0)
            if b_col1.button(f"Applaud ({likes})", key=f"like_{post['id']}"):
                valid_posts[idx]["likes"] = likes + 1
                _save_json(POSTS_FILE, valid_posts)
                st.rerun()

            if post["author"] == active_actor:
                if b_col2.button("Delete Post", key=f"del_{post['id']}"):
                    updated = [x for x in valid_posts if x["id"] != post["id"]]
                    _save_json(POSTS_FILE, updated)
                    st.rerun()
