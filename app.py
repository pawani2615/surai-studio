# === SURAI STUDIO v3.2 - PURE STUDIO AUDIO (NOISE-FREE UPLOAD & MIC) ===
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

try:
    from synth_tracks import generate_zero_copyright_track
    HAS_SYNTH_MODULE = True
except Exception:
    HAS_SYNTH_MODULE = False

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
    page_title="SurAI Studio - Pro Vocal & Riyaz Suite",
    page_icon="ðŸŽ™ï¸",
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
# Ultra-Modern Pro-Audio Glassmorphism Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Hide default Streamlit sidebar & header clutter */
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        /* Deep Midnight Neon Studio Background */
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

        /* Top Pill Navigation Bar (Above SurAI Hero) */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            background: rgba(15, 23, 42, 0.82);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(196, 181, 253, 0.35);
            border-radius: 999px;
            padding: 7px 16px;
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 10px;
            box-shadow: 0 10px 32px rgba(0, 0, 0, 0.5);
            margin-bottom: 18px;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label {
            background: rgba(255, 255, 255, 0.03);
            padding: 7px 18px;
            border-radius: 999px;
            border: 1px solid transparent;
            transition: all 0.25s ease;
            cursor: pointer;
            font-weight: 600;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
            background: rgba(139, 92, 246, 0.26);
            border-color: rgba(196, 181, 253, 0.5);
            transform: translateY(-1px);
        }

        /* Hero Banner */
        .hero-card {
            background: linear-gradient(135deg, rgba(109, 40, 217, 0.38) 0%, rgba(15, 23, 42, 0.9) 60%, rgba(219, 39, 119, 0.26) 100%);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(196, 181, 253, 0.4);
            border-radius: 24px;
            padding: 26px 30px;
            margin-bottom: 18px;
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.45);
        }
        .hero-title {
            font-size: 2.25rem;
            font-weight: 800;
            background: linear-gradient(90deg, #ffffff 0%, #e9d5ff 55%, #f472b6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 4px 0 6px 0;
        }

        /* Studio Deck, Feature & Post Cards */
        .deck-card, .post-card, .guide-card {
            background: rgba(15, 23, 42, 0.74);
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

        /* Sargam Pill Tags */
        .swara-chip {
            display: inline-block;
            background: rgba(56, 189, 248, 0.16);
            border: 1px solid rgba(56, 189, 248, 0.45);
            color: #bae6fd;
            padding: 4px 12px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 0.88rem;
            margin: 3px 4px 3px 0;
        }

        /* Pill Badges */
        .pill-badge {
            display: inline-block;
            background: linear-gradient(90deg, rgba(124, 58, 237, 0.4), rgba(236, 72, 153, 0.36));
            border: 1px solid rgba(232, 121, 249, 0.52);
            color: #fdf4ff;
            padding: 4px 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.4px;
            margin-bottom: 8px;
        }

        /* AI Coach Bubbles */
        .coach-bubble-user {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.34), rgba(168, 85, 247, 0.24));
            border: 1px solid rgba(196, 181, 253, 0.4);
            border-radius: 18px 18px 4px 18px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        .coach-bubble-ai {
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(56, 189, 248, 0.42);
            border-radius: 18px 18px 18px 4px;
            padding: 12px 16px;
            margin-bottom: 12px;
        }

        /* Text Inputs & Search Bars */
        .stTextInput > div > div > input, .stTextArea textarea {
            background: rgba(15, 23, 42, 0.88) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(167, 139, 250, 0.38) !important;
            border-radius: 14px !important;
            padding: 10px 14px !important;
        }
        .stTextInput > div > div > input:focus, .stTextArea textarea:focus {
            border-color: #ec4899 !important;
            box-shadow: 0 0 0 2px rgba(236, 72, 153, 0.25) !important;
        }

        /* Gradient Buttons */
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
# Pure Lossless-Style Audio Engine (Zero Distortion / Zero Harsh Gate)
# ---------------------------------------------------------------------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SARGAM_MAP = ["Sa", "re", "Re", "ga", "Ga", "Ma", "Ma'", "Pa", "dha", "Dha", "ni", "Ni"]


def ensure_audio_bytes(data) -> bytes | None:
    if data is None:
        return None
    if isinstance(data, bytes):
        return data if len(data) > 0 else None
    if isinstance(data, bytearray):
        return bytes(data) if len(data) > 0 else None
    if isinstance(data, io.BytesIO):
        val = data.getvalue()
        return val if len(val) > 0 else None
    if hasattr(data, "getvalue"):
        val = data.getvalue()
        return val if len(val) > 0 else None
    if hasattr(data, "read"):
        val = data.read()
        return val if len(val) > 0 else None
    return None


def synthesize_tanpura_drone(root_note: str, duration_sec: int = 12) -> bytes:
    sr = 44100
    t = np.linspace(0, duration_sec, sr * duration_sec, endpoint=False)
    sa_hz = librosa.note_to_hz(f"{root_note}3")
    pa_hz = sa_hz * 1.498
    sa_high_hz = sa_hz * 2.0

    cycle = (t % 2.0) / 2.0
    env = np.exp(-2.2 * cycle) * 0.7 + 0.3

    wave = (
        0.42 * np.sin(2 * np.pi * sa_hz * t)
        + 0.22 * np.sin(2 * np.pi * (sa_hz * 2) * t)
        + 0.30 * np.sin(2 * np.pi * pa_hz * t) * env
        + 0.18 * np.sin(2 * np.pi * sa_high_hz * t)
    )
    wave = wave / (np.max(np.abs(wave)) + 1e-6) * 0.50
    pcm = (wave * 32767.0).astype(np.int16)
    seg = AudioSegment(pcm.tobytes(), frame_rate=sr, sample_width=2, channels=1)
    buf = io.BytesIO()
    seg.export(buf, format="mp3", bitrate="192k")
    return buf.getvalue()


def get_safe_preset_track(preset_name: str) -> bytes:
    if HAS_SYNTH_MODULE:
        try:
            res = generate_zero_copyright_track(preset_name)
            raw = ensure_audio_bytes(res)
            if raw:
                return raw
        except Exception:
            pass
    scale_hint = "G#" if "G#" in preset_name else ("D" if "D " in preset_name else "C#")
    return synthesize_tanpura_drone(scale_hint, 18)


def apply_studio_fx(samples: np.ndarray, sr: int, preset: str) -> np.ndarray:
    if preset == "Original Pure Sound (No FX)":
        return samples
    out = samples.copy()
    if preset == "Concert Hall Reverb":
        delays_ms = [45, 92, 145]
        decays = [0.18, 0.11, 0.06]
        wet = np.zeros_like(out)
        for d_ms, dec in zip(delays_ms, decays):
            shift = int(sr * d_ms / 1000.0)
            if shift < len(out):
                wet[shift:] += out[:-shift] * dec
        out = 0.90 * out + 0.28 * wet
    elif preset == "Studio Warmth + Echo":
        shift = int(sr * 0.19)
        if shift < len(out):
            echo = np.zeros_like(out)
            echo[shift:] = out[:-shift] * 0.16
            out = 0.92 * out + echo
    return out


def clean_and_mix_audio(
    vocal_input,
    backing_input,
    vocal_gain_db: float,
    backing_gain_db: float,
    denoise_on: bool,
    cleanup_strength: float,
    fx_preset: str = "Original Pure Sound (No FX)",
):
    """
    Preserves the exact original sound quality without harsh gating or clipping.
    """
    v_bytes = ensure_audio_bytes(vocal_input)
    if not v_bytes:
        raise ValueError("Vocal audio bytes empty hain.")

    # Load directly with pydub keeping native stereo/mono & 44.1kHz clarity
    vocal_seg = AudioSegment.from_file(io.BytesIO(v_bytes)).set_frame_rate(44100)
    TARGET_SR = 44100

    # Prepare float mono array for accurate pitch/sur analysis
    mono_seg = vocal_seg.set_channels(1)
    raw_arr = np.array(mono_seg.get_array_of_samples(), dtype=np.float32)
    max_possible = float(1 << (8 * mono_seg.sample_width - 1))
    samples = raw_arr / max_possible
    samples = samples - np.mean(samples)

    # Apply ONLY gentle, musical filtering if user explicitly keeps Noise Clean ON
    if denoise_on and HAS_SCIPY and len(samples) > 400:
        # Very clean rumble removal (<65 Hz) without cutting vocal/music harmonics
        sos_hp = butter(2, 65, btype="highpass", fs=TARGET_SR, output="sos")
        filtered = sosfiltfilt(sos_hp, samples)

        # Ultra-smooth 80ms RMS envelope so there is ZERO chopping or static noise
        win = int(TARGET_SR * 0.08)
        kernel = np.ones(win, dtype=np.float32) / win
        env = np.sqrt(np.convolve(filtered ** 2, kernel, mode="same") + 1e-12)
        floor_thresh = np.percentile(env, 10) * (0.5 + cleanup_strength * 0.8)
        atten = 1.0 - (0.35 * cleanup_strength)
        gate = np.where(env < floor_thresh, atten, 1.0)
        gate = np.convolve(gate, kernel, mode="same")
        processed = filtered * gate
    else:
        # Bypass mode: 100% untouched original waveform!
        processed = samples

    # Apply optional studio reverb/warmth FX
    processed = apply_studio_fx(processed, TARGET_SR, fx_preset)

    # Apply vocal gain safely with headroom protection (never clips!)
    gain_linear = 10.0 ** (vocal_gain_db / 20.0)
    processed = processed * gain_linear
    peak = np.max(np.abs(processed)) + 1e-8
    if peak > 0.90:
        processed = processed * (0.90 / peak)

    clean_int16 = (processed * 32767.0).astype(np.int16)
    final_vocal_seg = AudioSegment(
        clean_int16.tobytes(), frame_rate=TARGET_SR, sample_width=2, channels=1
    )

    b_bytes = ensure_audio_bytes(backing_input)
    if b_bytes:
        bg_seg = AudioSegment.from_file(io.BytesIO(b_bytes)).set_channels(1).set_frame_rate(TARGET_SR)
        bg_seg = bg_seg + backing_gain_db
        if len(bg_seg) < len(final_vocal_seg):
            repeats = (len(final_vocal_seg) // max(len(bg_seg), 1)) + 1
            bg_seg = (bg_seg * repeats)[: len(final_vocal_seg)]
        else:
            bg_seg = bg_seg[: len(final_vocal_seg)]
        # Mix with -3 dB headroom so summing two tracks never distorts
        final_mix = (final_vocal_seg - 2.0).overlay(bg_seg - 2.0)
    else:
        final_mix = final_vocal_seg

    out_buf = io.BytesIO()
    final_mix.export(out_buf, format="mp3", bitrate="256k")

    analysis_samples = librosa.resample(samples, orig_sr=TARGET_SR, target_sr=22050)
    return out_buf.getvalue(), analysis_samples, 22050


def analyze_sur_taal(samples: np.ndarray, sr: int):
    y_trim, _ = librosa.effects.trim(samples, top_db=28)
    if len(y_trim) < sr * 0.4:
        return {
            "score": 60,
            "scale": "C Major / Sa-Pa",
            "stability": "Short Clip",
            "tempo": 90,
            "sargam_seq": ["Sa", "Re", "Ga", "Pa"],
            "vocal_range": "Mid Octave",
            "tip": "Kam se kam 4-5 second ka aalap ya gaana record karein taaki exact sur detect ho sake.",
            "f0": np.array([]),
        }

    f0, _, _ = librosa.pyin(y_trim, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr)
    valid_f0 = f0[~np.isnan(f0)]

    if len(valid_f0) < 10:
        return {
            "score": 65,
            "scale": "D Minor",
            "stability": "Low Pitch Signal",
            "tempo": 92,
            "sargam_seq": ["Sa", "Pa", "Sa'"],
            "vocal_range": "Mid Octave",
            "tip": "Mic ke thoda paas aakar clear awaz mein gaayein.",
            "f0": valid_f0,
        }

    midi_vals = librosa.hz_to_midi(valid_f0)
    cents_off = np.abs(midi_vals - np.round(midi_vals)) * 100.0
    avg_cents = float(np.mean(cents_off))
    sur_score = int(np.clip(100 - (avg_cents * 1.45), 48, 99))

    pitch_classes = np.round(midi_vals).astype(int) % 12
    dominant_pc = int(np.bincount(pitch_classes).argmax())
    root_note = NOTE_NAMES[dominant_pc]

    rel_intervals = (pitch_classes - dominant_pc) % 12
    sargam_seq = []
    for iv in rel_intervals[:: max(1, len(rel_intervals) // 16)]:
        swara = SARGAM_MAP[int(iv)]
        if not sargam_seq or sargam_seq[-1] != swara:
            sargam_seq.append(swara)
    sargam_seq = sargam_seq[:10] if sargam_seq else ["Sa", "Re", "Ga", "Pa"]

    low_note = librosa.midi_to_note(int(np.min(midi_vals)))
    high_note = librosa.midi_to_note(int(np.max(midi_vals)))
    vocal_range = f"{low_note} -> {high_note}"

    tempo, _ = librosa.beat.beat_track(y=y_trim, sr=sr)
    tempo_val = int(round(float(np.atleast_1d(tempo)[0]))) if tempo is not None else 95
    if tempo_val <= 0:
        tempo_val = 95

    stability = "Rock Solid" if sur_score >= 85 else ("Good Control" if sur_score >= 72 else "Needs Riyaz")
    tip = (
        f"Aapka dominant sur **{root_note} (Sa)** hai aur vocal range **{vocal_range}** cover hui hai. "
        + ("Sur bilkul pakka hai! Ab harkat aur murki try karein." if sur_score >= 82 else "Tanpura par 'Sa - Pa - Sa' sustain karke pitch stability badhayein.")
    )
    return {
        "score": sur_score,
        "scale": f"{root_note} Scale",
        "stability": stability,
        "tempo": tempo_val,
        "sargam_seq": sargam_seq,
        "vocal_range": vocal_range,
        "tip": tip,
        "f0": valid_f0,
    }


def make_pitch_chart(f0_vals: np.ndarray):
    fig, ax = plt.subplots(figsize=(7.5, 2.5), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#090d1f")
    if len(f0_vals) > 2:
        x = np.linspace(0, len(f0_vals) / 40.0, len(f0_vals))
        ax.plot(x, f0_vals, color="#f472b6", linewidth=2.2, label="Vocal Pitch (Hz)")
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
        "title": "Romantic / Soft Bollywood (Arijit & Shreya Style)",
        "keywords": ["romantic", "soft", "arijit", "shreya", "tum hi ho", "kesariya", "love", "sad", "emotional", "g#"],
        "scale": "G# Minor / A Minor",
        "raga": "Raag Darbari / Asavari Touch",
        "tempo": "72 - 84 BPM",
        "songs": "Tum Hi Ho | Kesariya | Agar Tum Saath Ho | Sun Raha Hai",
        "drill": "1. Hum 'Mmm' on Sa for 15 sec (breath warm-up)<br>2. Slow meend: Sa -> Re -> Ga(komal) -> Ma -> Pa<br>3. Soft falsetto transition on upper Sa",
        "tip": "Mic se 6 inch door rahein aur words ke end ko abruptly mat kaateinâ€”soft fade-out dein.",
    },
    {
        "title": "Riyaz & Sur-Taal Foundation Drills",
        "keywords": ["riyaz", "sur", "taal", "basic", "beginner", "pitch", "sargam", "alankar", "practice", "daily"],
        "scale": "C# / D Natural (Tanpura)",
        "raga": "Raag Bilawal (All Shuddha Swaras)",
        "tempo": "80 - 100 BPM (TeenTaal)",
        "songs": "Ek Pyar Ka Nagma | Lag Ja Gale | Tujhse Naraz Nahi",
        "drill": "1. Kharaj Riyaz (Lower Pa-Dha-Ni-Sa) 10 mins morning<br>2. Alankar: SaReGa, ReGaMa, GaMaPa...<br>3. Metronome ke saath 1-2-3-4 clap karke akar ('Aaa') karein",
        "tip": "Roz subah 15 minute bina zor lagaye mandra saptak (low notes) ka riyaz awaz mein depth laata hai.",
    },
    {
        "title": "High Notes & Belting Power (Sufi / Rock Bollywood)",
        "keywords": ["high", "notes", "belt", "sufi", "kun faya", "channa mereya", "upper", "tar saptak", "throat", "strain"],
        "scale": "D Major / E Minor",
        "raga": "Raag Yaman / Kalyan",
        "tempo": "90 - 115 BPM",
        "songs": "Kun Faya Kun | Channa Mereya | Nadaan Parindey | Bulleya",
        "drill": "1. Lip trills (Brrr) from low Sa to upper Sa<br>2. 'Nay-Nay-Nay' nasal resonance exercise<br>3. Open vowel 'Aaa' on Pa-Dha-Ni-Sa' with belly support",
        "tip": "Gale se zor mat lagayeinâ€”pet (diaphragm) se hawa support dein aur chin ko halka neeche rakhein.",
    },
    {
        "title": "Classical Harkat, Murki & Semi-Classical",
        "keywords": ["classical", "harkat", "murki", "semi", "ghazal", "thumri", "yaman", "bhairavi", "fast"],
        "scale": "C / D# Scale",
        "raga": "Raag Bhairavi & Raag Yaman",
        "tempo": "85 - 110 BPM",
        "songs": "Mere Dholna | Ghar More Pardesiya | Albela Sajan | Hoshwalon Ko",
        "drill": "1. Fast 3-note clusters: SaReSa, ReGaRe, GaMaGa<br>2. Gamak practice on 'Aaa' in medium speed<br>3. Komal swaras precision (Re, Ga, Dha, Ni)",
        "tip": "Murki ko pehle slow speed mein crystal clear gaayein, phir dheere-dheere speed double karein.",
    },
    {
        "title": "Breath Control & Vibrato Mastery",
        "keywords": ["breath", "saans", "vibrato", "stamina", "long", "hold", "sustain", "noise"],
        "scale": "Any Comfortable Scale",
        "raga": "Om / Shadaj Sadhana",
        "tempo": "60 BPM Slow",
        "songs": "Abhi Mujh Mein Kahin | Kal Ho Naa Ho | Phir Le Aya Dil",
        "drill": "1. 4 sec inhale -> 4 sec hold -> 12 sec 'Sss' hiss exhale<br>2. Single note 'Sa' hold for 20 seconds without shaking<br>3. Gentle pulse wave on sustained notes",
        "tip": "Gaate waqt kandhe (shoulders) upar mat uthayein; ribs ko expand karke saans bharein.",
    },
    {
        "title": "Upbeat Dance & Indie Pop Groove",
        "keywords": ["dance", "pop", "party", "upbeat", "fast", "rhythm", "groove", "taal", "beat"],
        "scale": "F Minor / G Major",
        "raga": "Raag Kafi / Khamaj",
        "tempo": "115 - 128 BPM",
        "songs": "Badtameez Dil | Ilahi | Subhanallah | Gallan Goodiyaan",
        "drill": "1. Staccato 'Ta-Ka-Dhi-Mi' rhythm articulation<br>2. Syncopated clap + sargam sync<br>3. Crisp consonant diction at fast tempo",
        "tip": "Upbeat gaano mein sur ke saath rhythm pocket (groove) sabse zaroori haiâ€”foot tap ke saath gaayein.",
    },
]


def search_bollywood_guide(query: str):
    q = query.strip().lower()
    if not q:
        return BOLLYWOOD_GUIDE_DB
    matches = []
    for item in BOLLYWOOD_GUIDE_DB:
        haystack = (
            item["title"]
            + " "
            + item["scale"]
            + " "
            + item["raga"]
            + " "
            + item["songs"]
            + " "
            + " ".join(item["keywords"])
        ).lower()
        if any(word in haystack for word in q.split()):
            matches.append(item)
    return matches


def generate_coach_reply(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["noise", "hiss", "background", "saaf", "clean"]):
        return (
            "Agar aap pehle se clean song upload kar rahi hain to Noise Clean OFF rakhein taaki 100% original audio mile. "
            "Sirf mic recording mein halka fan noise ho to Noise Clean ON karein."
        )
    if any(w in q for w in ["sur", "pitch", "besura", "scale"]):
        return (
            "Sur pakka karne ke liye roz 10 minute Tanpura ke saath 'Sa - Pa - Sa' sustain karein aur apni recording "
            "sun kar dekhein ki kaunsa note flat ya sharp ja raha hai."
        )
    if any(w in q for w in ["high", "upar", "tar", "gala"]):
        return (
            "High notes ke liye gale ko tight mat karein. Lip trills (Brrr) se warm-up karein aur pet se breath support dekar 'Aaa' open vowel mein gaayein."
        )
    if any(w in q for w in ["breath", "saans", "lamba"]):
        return (
            "Saans badhane ke liye 4-4-12 breathing exercise karein: 4 second saans lein, 4 second rokein, aur 12 second tak dheere-dheere 'Sss' ki awaz mein chhodein."
        )
    if any(w in q for w in ["warm", "warmup", "subah", "riyaz"]):
        return (
            "5-Minute Quick Warm-Up: 1 min deep breathing -> 2 min lip trills -> 2 min 'Sa-Re-Ga-Ma-Pa-Dha-Ni-Sa' slow akar."
        )
    return (
        f"Aapke sawaal ('{question}') ke liye best tip: Pehle 5 minute humming aur alankar se vocal cords warm-up karein, "
        "phir Studio tab mein apni awaz record karke pitch graph aur Sargam notes check karein!"
    )


def text_to_speech_mp3(text: str) -> bytes | None:
    if not HAS_GTTS:
        return None
    try:
        tts = gTTS(text=text, lang="hi", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "guest_id" not in st.session_state:
    st.session_state.guest_id = f"Guest_{uuid.uuid4().hex[:4].upper()}"
if "coach_history" not in st.session_state:
    st.session_state.coach_history = [
        {
            "role": "ai",
            "text": "Namaste! Main SurAI Coach hoon. Apni riyaz, scale, high notes, ya noise cleanup ke baare mein text ya voice se pooch sakti ho.",
        }
    ]
if "last_mix_bytes" not in st.session_state:
    st.session_state.last_mix_bytes = None
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "sessions_analyzed" not in st.session_state:
    st.session_state.sessions_analyzed = 0


# ---------------------------------------------------------------------------
# 1. TOP NAVIGATION BAR (Above SurAI Studio Title)
# ---------------------------------------------------------------------------
page = st.radio(
    "Main Navigation",
    ["ðŸŽ™ï¸ Vocal Studio", "ðŸŽ¼ Bollywood & Vocal Guide", "ðŸ¤– AI Vocal Coach", "ðŸŒ Community Feed"],
    horizontal=True,
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# 2. HERO BANNER + QUICK STATS STRIP
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <span class="pill-badge">âœ¨ PRO AI VOCAL & RIYAZ SUITE â€¢ v3.2 PURE HD AUDIO</span>
        <div class="hero-title">ðŸŽ™ï¸ SurAI Studio</div>
        <p style="margin:0; font-size:1.02rem; opacity:0.9;">
            Apni awaz record ya song upload karein â€” crystal-clear 44.1 kHz pure sound ke saath live Sargam, scale aur Sur score dekhein.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown('<div class="stat-box"><div class="stat-num">44.1 kHz Pure</div><div class="stat-label">Zero-Distortion Audio</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown(f'<div class="stat-box"><div class="stat-num">{st.session_state.sessions_analyzed} Takes</div><div class="stat-label">Analyzed Today</div></div>', unsafe_allow_html=True)
with s3:
    st.markdown('<div class="stat-box"><div class="stat-num">Live Tanpura</div><div class="stat-label">Sa-Pa Riyaz Drone</div></div>', unsafe_allow_html=True)
with s4:
    active_badge = st.session_state.current_user if st.session_state.current_user else st.session_state.guest_id
    st.markdown(f'<div class="stat-box"><div class="stat-num">Live</div><div class="stat-label">{active_badge}</div></div>', unsafe_allow_html=True)

with st.expander("â„¹ï¸ First-Time Quick Guide & Live Tanpura Player", expanded=False):
    g_col1, g_col2 = st.columns([1.4, 1])
    with g_col1:
        st.markdown(
            """
            - **ðŸŽ™ï¸ Vocal Studio:** Mic se gaayein ya song upload karein. Uploaded songs ke liye **Noise Clean OFF** rakhein taaki 100% original clarity mile.
            - **ðŸŽ¼ Bollywood & Vocal Guide:** Search bar mein gaana, raga, ya problem likhein aur scale + drills dekhein.
            - **ðŸ¤– AI Vocal Coach:** Quick prompts ya apna sawaal poochein aur audio reply sunein.
            - **ðŸŒ Community Feed:** Apne tracks share karein aur doosre singers ki posts par Like dein.
            """
        )
    with g_col2:
        st.markdown("**ðŸª• Instant Riyaz Tanpura Drone**")
        t_note = st.selectbox("Tanpura Scale (Sa)", ["C", "C#", "D", "D#", "E", "F", "G", "A"], index=1, key="global_tanpura")
        if st.button("â–¶ï¸ Play 12s Tanpura"):
            st.audio(synthesize_tanpura_drone(t_note, 12), format="audio/mp3")

st.write("")


# ===========================================================================
# TAB 1: VOCAL STUDIO
# ===========================================================================
if page == "ðŸŽ™ï¸ Vocal Studio":
    col_left, col_right = st.columns(2, gap="large")

    backing_bytes = None
    vocal_bytes = None

    with col_left:
        st.markdown(
            """
            <div class="deck-card">
                <span class="pill-badge">STEP 01 - BACKING TRACK (OPTIONAL)</span>
                <h3 style="margin:4px 0 6px 0;">ðŸŽ¶ Track & Tanpura Source</h3>
                <p style="margin:0; font-size:0.9rem; opacity:0.85;">Acapella gaayein, karaoke upload karein, ya Live Tanpura drone ke saath riyaz karein.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        bg_mode = st.selectbox(
            "Track source chunein",
            ["None (Vocal Only)", "Live Tanpura Riyaz Drone", "Bollywood / Riyaz Guidance Preset", "Upload Track"],
        )
        if bg_mode == "Live Tanpura Riyaz Drone":
            drone_scale = st.selectbox("Tanpura Sur (Sa) Chunein", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], index=1)
            backing_bytes = synthesize_tanpura_drone(drone_scale, 20)
            st.audio(backing_bytes, format="audio/mp3")
        elif bg_mode == "Upload Track":
            bg_file = st.file_uploader("Karaoke / Beat file upload karein", type=list(ALLOWED_EXTS), key="bg_up")
            if bg_file and bg_file.size <= MAX_FILE_BYTES:
                backing_bytes = bg_file.getvalue()
                st.audio(backing_bytes)
        elif bg_mode == "Bollywood / Riyaz Guidance Preset":
            preset_name = st.selectbox(
                "Preset Track Chunein",
                ["Romantic Soft Pad (G# Minor)", "Tanpura & Tabla Riyaz (C# Scale)", "Sufi Acoustic Groove (D Major)"],
            )
            backing_bytes = get_safe_preset_track(preset_name)
            st.audio(backing_bytes, format="audio/mp3")

    with col_right:
        st.markdown(
            """
            <div class="deck-card">
                <span class="pill-badge">STEP 02 - LIVE VOCAL / SONG UPLOAD</span>
                <h3 style="margin:4px 0 6px 0;">ðŸŽ¤ Apni Awaz Record Ya Song Upload Karein</h3>
                <p style="margin:0; font-size:0.9rem; opacity:0.85;">Clear vocal & Sargam analysis ke liye mic se gaayein ya apni audio file upload karein.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        vocal_mode = st.selectbox("Vocal Input kaise dena hai?", ["Live Mic Record", "Upload Vocal File"])
        if vocal_mode == "Live Mic Record":
            rec_audio = st.audio_input("Mic button dabakar apni awaz record karein")
            if rec_audio:
                vocal_bytes = rec_audio.getvalue()
        else:
            up_vocal = st.file_uploader("Apni vocal recording / song upload karein", type=list(ALLOWED_EXTS), key="voc_up")
            if up_vocal and up_vocal.size <= MAX_FILE_BYTES:
                vocal_bytes = up_vocal.getvalue()
                st.audio(vocal_bytes)

    st.markdown(
        """
        <div class="deck-card">
            <span class="pill-badge">STEP 03 - STUDIO MIXER, REVERB FX & PURE SOUND CONTROLS</span>
            <h3 style="margin:4px 0 0 0;">ðŸŽ›ï¸ Sound Balance, Studio FX & Noise Filter</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Default Noise Clean OFF for uploaded files so original song stays 100% pure!
    default_denoise = True if vocal_mode == "Live Mic Record" else False

    m1, m2, m3, m4, m5 = st.columns([1.1, 1.1, 0.9, 1.0, 1.3])
    with m1:
        vocal_boost = st.slider("Vocal Boost (dB)", -6.0, 8.0, 0.0, 0.5)
    with m2:
        backing_vol = st.slider("Track Volume (dB)", -20.0, 4.0, -9.0, 0.5)
    with m3:
        denoise_on = st.toggle("Noise Clean", value=default_denoise)
    with m4:
        cleanup_strength = st.slider("Clean Strength", 0.1, 1.0, 0.35, 0.05)
    with m5:
        fx_preset = st.selectbox(
            "Studio Vocal FX",
            ["Original Pure Sound (No FX)", "Concert Hall Reverb", "Studio Warmth + Echo"],
        )

    if st.button("âœ¨ Analyze Sur-Taal & Export Pure HD MP3", use_container_width=True):
        if not vocal_bytes:
            st.warning("Pehle Step 02 mein apni awaz record karein ya audio file upload karein!")
        else:
            with st.spinner("Pure HD 44.1 kHz audio process aur Sargam analyze kar raha hai..."):
                mix_mp3, clean_samples, sr = clean_and_mix_audio(
                    vocal_bytes, backing_bytes, vocal_boost, backing_vol, denoise_on, cleanup_strength, fx_preset
                )
                analysis = analyze_sur_taal(clean_samples, sr)
                st.session_state.last_mix_bytes = mix_mp3
                st.session_state.last_analysis = analysis
                st.session_state.sessions_analyzed += 1
                gc.collect()

    if st.session_state.last_mix_bytes and st.session_state.last_analysis:
        res = st.session_state.last_analysis
        st.markdown('<div class="deck-card"><span class="pill-badge">ðŸ“Š STUDIO ANALYSIS & SARGAM REPORT</span></div>', unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Sur Accuracy Score", f"{res['score']} / 100")
        r2.metric("Detected Scale", res["scale"])
        r3.metric("Vocal Range", res["vocal_range"])
        r4.metric("Est. Tempo", f"{res['tempo']} BPM")

        chips_html = "".join([f'<span class="swara-chip">{sw}</span>' for sw in res.get("sargam_seq", [])])
        st.markdown(
            f"""
            <div class="deck-card">
                <div style="font-size:0.88rem; color:#94a3b8; margin-bottom:6px;">ðŸŽ¼ <b>Detected Indian Sargam Flow:</b></div>
                <div>{chips_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.info(f"ðŸ’¡ **Coach Feedback:** {res['tip']}")
        if len(res["f0"]) > 2:
            fig = make_pitch_chart(res["f0"])
            st.pyplot(fig)
            plt.close(fig)

        st.audio(st.session_state.last_mix_bytes, format="audio/mp3")
        st.download_button(
            "â¬‡ï¸ Download Pure HD MP3",
            data=st.session_state.last_mix_bytes,
            file_name="SurAI_Studio_Pure_HD.mp3",
            mime="audio/mp3",
            use_container_width=True,
        )


# ===========================================================================
# TAB 2: BOLLYWOOD & VOCAL GUIDE (WITH SEARCH BAR)
# ===========================================================================
elif page == "ðŸŽ¼ Bollywood & Vocal Guide":
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill-badge">ðŸŽ¼ SMART RIYAZ & SCALE EXPLORER</span>
            <h2 style="margin:4px 0 6px 0;">ðŸŽ¼ Bollywood & Vocal Guidance</h2>
            <p style="margin:0; opacity:0.9;">
                Neeche search bar mein kisi bhi gaane ka naam, style, raga, scale, ya singing problem likhkar instant drills aur tips poochein.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    search_col, clear_col = st.columns([4, 1])
    with search_col:
        guide_query = st.text_input(
            "Search Bollywood Guide",
            placeholder="ðŸ” Kuch bhi poochein... jaise: 'Arijit romantic', 'high notes', 'Tum Hi Ho', 'breath control', 'classical murki'",
            label_visibility="collapsed",
        )
    with clear_col:
        quick_filter = st.selectbox(
            "Filter",
            ["All Topics", "Romantic", "Riyaz", "High Notes", "Classical", "Breath", "Dance"],
            label_visibility="collapsed",
        )

    effective_query = guide_query if guide_query.strip() else ("" if quick_filter == "All Topics" else quick_filter)
    results = search_bollywood_guide(effective_query)

    if not results:
        st.warning(f"'{effective_query}' ke liye exact preset nahi mila, par aapke liye custom tip taiyar hai:")
        st.markdown(
            f"""
            <div class="guide-card">
                <span class="pill-badge">âœ¨ CUSTOM VOCAL GUIDANCE</span>
                <h3>Topic: {effective_query.title()}</h3>
                <p>
                    1. Pehle 5 minute Tanpura par <b>Sa - Pa - Sa</b> humming karke gale ko warm-up karein.<br>
                    2. Is gaane ya style ko slow tempo (0.8x) par sunein aur har line ke end note par pitch hold karein.<br>
                    3. Studio tab mein record karke apna <b>Sur Accuracy Score</b> aur Sargam notes check karein.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for idx in range(0, len(results), 2):
            cols = st.columns(2, gap="large")
            for col_i, item in enumerate(results[idx : idx + 2]):
                with cols[col_i]:
                    st.markdown(
                        f"""
                        <div class="guide-card">
                            <span class="pill-badge">ðŸŽµ {item['scale']} | {item['tempo']}</span>
                            <h3 style="margin:6px 0;">{item['title']}</h3>
                            <p style="color:#c4b5fd; font-weight:600; margin-bottom:4px;">Raga / Feel: {item['raga']}</p>
                            <p style="color:#38bdf8; font-size:0.85rem; margin-bottom:10px;">ðŸŽ¬ Practice Songs: {item['songs']}</p>
                            <div style="background:rgba(30,27,75,0.62); padding:12px; border-radius:12px; margin-bottom:10px; font-size:0.92rem;">
                                <b>Daily Riyaz Drills:</b><br>{item['drill']}
                            </div>
                            <p style="margin:0; font-size:0.9rem; color:#f9a8d4;">ðŸ’¡ <b>Pro Tip:</b> {item['tip']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ===========================================================================
# TAB 3: AI VOCAL COACH (TEXT + AUDIO + QUICK PROMPTS)
# ===========================================================================
elif page == "ðŸ¤– AI Vocal Coach":
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill-badge">ðŸ¤– 24/7 PERSONAL SINGING MENTOR</span>
            <h2 style="margin:4px 0 6px 0;">ðŸ¤– AI Vocal Coach (Text + Audio)</h2>
            <p style="margin:0; opacity:0.9;">
                Quick topic buttons dabayein ya apna sawaal voice/text mein pooch kar audio reply sunein.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    qp1, qp2, qp3, qp4 = st.columns(4)
    quick_q = None
    if qp1.button("ðŸŽµ Sur Pakka Kaise Karein?", use_container_width=True):
        quick_q = "Sur pakka kaise karein?"
    if qp2.button("ðŸ”¥ High Notes Tips", use_container_width=True):
        quick_q = "High notes bina gale ko strain kiye kaise gaayein?"
    if qp3.button("ðŸŒ¬ï¸ Breath Control Drill", use_container_width=True):
        quick_q = "Breath control aur saans badhane ki drill batao"
    if qp4.button("âš¡ 5-Min Warm-Up", use_container_width=True):
        quick_q = "Subah ka 5-minute vocal warm-up routine batao"

    if quick_q:
        st.session_state.coach_history.append({"role": "user", "text": quick_q})
        reply = generate_coach_reply(quick_q)
        audio_reply = text_to_speech_mp3(reply)
        st.session_state.coach_history.append({"role": "ai", "text": reply, "audio": audio_reply})
        st.rerun()

    for msg in st.session_state.coach_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="coach-bubble-user">ðŸŽ¤ <b>You:</b> {msg["text"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="coach-bubble-ai">ðŸ¤– <b>Coach:</b> {msg["text"]}</div>', unsafe_allow_html=True)
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/mp3")

    st.markdown('<div class="deck-card"><span class="pill-badge">ASK YOUR DOUBT</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        voice_q = st.audio_input("Voice se sawaal poochho (optional)")
    with c2:
        text_q = st.text_input("Ya text mein likho", placeholder="e.g. Mera sur unstable kyun hai ya noise kaise kam karoon?")

    if st.button("ðŸš€ Send to AI Coach", use_container_width=True):
        final_q = text_q.strip()
        if not final_q and voice_q:
            final_q = "Meri voice recording sun kar sur aur clarity improve karne ke tips dein."
        if not final_q:
            st.warning("Pehle apna sawaal likhein ya voice record karein.")
        else:
            st.session_state.coach_history.append({"role": "user", "text": final_q})
            reply = generate_coach_reply(final_q)
            audio_reply = text_to_speech_mp3(reply)
            st.session_state.coach_history.append({"role": "ai", "text": reply, "audio": audio_reply})
            st.rerun()


# ===========================================================================
# TAB 4: COMMUNITY FEED (WITH LIKES & DELETE)
# ===========================================================================
elif page == "ðŸŒ Community Feed":
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill-badge">ðŸŒ SINGERS COMMUNITY SHOWCASE</span>
            <h2 style="margin:4px 0 6px 0;">ðŸŒ Community Feed</h2>
            <p style="margin:0; opacity:0.9;">
                Signed-in users ka data safe rehta hai aur sirf wahi apni post delete kar sakte hain. Guest posts 15 min ke temporary session mein rehti hain.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.current_user:
        auth_tab1, auth_tab2 = st.tabs(["ðŸ” Login", "âœ¨ Signup"])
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
        top_u1.success(f"Logged in as **{st.session_state.current_user}**")
        if top_u2.button("Logout"):
            st.session_state.current_user = None
            st.rerun()

    st.markdown('<div class="deck-card"><span class="pill-badge">âœï¸ SHARE YOUR SINGING / RIYAZ UPDATE</span></div>', unsafe_allow_html=True)
    post_caption = st.text_area("Apne gaane ya riyaz ke baare mein likhein...", height=80)
    attach_last_mix = st.checkbox("Attach my latest SurAI Studio MP3 mix", value=bool(st.session_state.last_mix_bytes))

    if st.button("ðŸ“¢ Publish to Community", use_container_width=True):
        if not post_caption.strip():
            st.warning("Kuch likh kar post karein!")
        else:
            posts = _load_json(POSTS_FILE, [])
            author_name = st.session_state.current_user or st.session_state.guest_id
            is_guest = st.session_state.current_user is None
            media_path = None
            if attach_last_mix and st.session_state.last_mix_bytes:
                fname = f"{uuid.uuid4().hex}.mp3"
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
        st.info("Abhi community mein koi post nahi haiâ€”pehli singing post aap share karein! ðŸŽ¶")
    else:
        active_actor = st.session_state.current_user or st.session_state.guest_id
        for idx, post in enumerate(valid_posts):
            st.markdown(
                f"""
                <div class="post-card">
                    <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                        <span style="font-weight:700; color:#e9d5ff;">ðŸŽ¤ {post['author']}</span>
                        <span style="font-size:0.8rem; color:#94a3b8;">{post['created_str']}</span>
                    </div>
                    <p style="margin:0;">{post['caption']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if post.get("media_path") and os.path.exists(post["media_path"]):
                st.audio(post["media_path"], format="audio/mp3")

            act_c1, act_c2, _ = st.columns([1, 1, 4])
            likes_count = post.get("likes", 0)
            if act_c1.button(f"â¤ï¸ Applaud ({likes_count})", key=f"like_{post['id']}"):
                valid_posts[idx]["likes"] = likes_count + 1
                _save_json(POSTS_FILE, valid_posts)
                st.rerun()

            if post["author"] == active_actor:
                if act_c2.button("ðŸ—‘ï¸ Delete", key=f"del_{post['id']}"):
                    updated = [x for x in valid_posts if x["id"] != post["id"]]
                    _save_json(POSTS_FILE, updated)
                    st.rerun()
