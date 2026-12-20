import gc
import hashlib
import io
import json
import os
import uuid
from datetime import datetime

import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from pydub import AudioSegment
from synth_tracks import generate_zero_copyright_track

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

DATA_DIR = "data"
USERS_FILE = os.path.join(DATA_DIR, "users.json")
POSTS_FILE = os.path.join(DATA_DIR, "community_posts.json")
MEDIA_DIR = os.path.join(DATA_DIR, "media")

os.makedirs(MEDIA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Styling (Midnight Navy, Purple & Violet Dark Theme)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #1d1238 0%, #0b0d1e 55%, #070813 100%);
            color: #f3f0ff;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.22), rgba(30, 27, 75, 0.65));
            border: 1px solid rgba(167, 139, 250, 0.35);
            border-radius: 18px;
            padding: 22px 24px;
            margin-bottom: 18px;
        }
        .deck-card {
            background: rgba(19, 17, 45, 0.85);
            border: 1px solid rgba(139, 92, 246, 0.28);
            border-radius: 16px;
            padding: 18px;
            margin-bottom: 14px;
        }
        .pill-badge {
            display: inline-block;
            background: rgba(139, 92, 246, 0.22);
            border: 1px solid rgba(196, 181, 253, 0.4);
            color: #ddd6fe;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .post-card {
            background: rgba(20, 17, 46, 0.9);
            border: 1px solid rgba(167, 139, 250, 0.25);
            border-radius: 16px;
            padding: 18px;
            margin-bottom: 16px;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #7c3aed, #a855f7);
            border: none;
            color: white;
            font-weight: 600;
            border-radius: 12px;
            padding: 10px 18px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Lightweight Storage Helpers (Users, Public Posts & Comments)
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


def hash_password(password: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()


def signup_user(username: str, password: str) -> tuple[bool, str]:
    clean_name = username.strip()
    if len(clean_name) < 3:
        return False, "Username kam se kam 3 characters ka hona chahiye."
    if len(password) < 4:
        return False, "Password kam se kam 4 characters ka hona chahiye."

    users = _load_json(USERS_FILE, {})
    key = clean_name.lower()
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
    return True, "Signup successful! Ab tum publicly upload kar sakti ho."


def login_user(username: str, password: str) -> tuple[bool, str]:
    users = _load_json(USERS_FILE, {})
    key = username.strip().lower()
    user = users.get(key)
    if not user:
        return False, "User nahi mila. Pehle Signup karo."
    if hash_password(password, user["salt"]) != user["password_hash"]:
        return False, "Password galat hai."
    return True, f"Welcome back, {user['username']}!"


def load_posts() -> list[dict]:
    return _load_json(POSTS_FILE, [])


def save_posts(posts: list[dict]):
    _save_json(POSTS_FILE, posts)


# ---------------------------------------------------------------------------
# Audio & Pitch Analysis (Librosa YIN + Matplotlib Heatmap)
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


def compute_sur_taal_analysis(raw_bytes: bytes, ext: str = "wav"):
    temp_name = f"tmp_{uuid.uuid4().hex}.{ext}"
    temp_path = os.path.join(MEDIA_DIR, temp_name)
    try:
        seg = load_audio_segment(raw_bytes, ext, gain_db=0.0)
        seg = seg.set_channels(1).set_frame_rate(22050)
        seg.export(temp_path, format="wav")
        del seg

        y, sr = librosa.load(temp_path, sr=22050, mono=True)
        f0 = librosa.yin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr)

        voiced = f0[(f0 > 65) & (f0 < 1050)]
        if len(voiced) > 5:
            cents = 1200 * np.log2(voiced / np.median(voiced))
            mad = float(np.median(np.abs(cents - np.median(cents))))
            score = float(np.clip(100.0 - (mad * 0.45), 15.0, 99.5))
            midi_vals = librosa.hz_to_midi(np.clip(f0, 65, 1050))
        else:
            score = 40.0
            midi_vals = np.array([])

        # Heatmap / Pitch Contour Visualization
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
        return round(score, 1), heatmap_bytes, midi_vals, sr
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Sidebar Navigation & Auth State
# ---------------------------------------------------------------------------
if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None

with st.sidebar:
    st.markdown("### 🎙️ SurAI Studio")
    page = st.radio(
        "Navigate",
        ["Studio", "Vocal Guide", "Community Feed"],
        label_visibility="collapsed",
    )
    st.divider()
    if st.session_state["auth_user"]:
        st.success(f"Logged in: **{st.session_state['auth_user']}**")
        if st.button("Logout", use_container_width=True):
            st.session_state["auth_user"] = None
            st.rerun()
    else:
        st.caption("Private analysis ke liye login zaroori nahi hai. Public upload ke liye Signup/Login chahiye.")


# ---------------------------------------------------------------------------
# PAGE 1: STUDIO (Vocal-Only + Optional Backing Track + Heatmap)
# ---------------------------------------------------------------------------
if page == "Studio":
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill-badge">ZERO-DB RAM PROCESSING • 15MB GUARD • NO LOGIN FOR PRIVATE USE</div>
            <h1 style="margin:0; font-size:2.1rem;">SurAI Studio</h1>
            <p style="margin:6px 0 0 0; color:#ddd6fe;">
                Sirf apni awaaz ya Bollywood/guidance track ke saath gaayein, AI sur-taal heatmap dekhein, aur MP3 download karein.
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
            bg_file = st.file_uploader(
                f"Upload backing track (Max {MAX_FILE_MB}MB)",
                type=list(ALLOWED_EXTS),
                key="bg_uploader",
            )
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
            st.caption("Note: Ye built-in scale/guidance notes hain. Apna karaoke/Bollywood MP3 chahiye to Upload Track use karo.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("**STEP 02 • LIVE VOCAL / RECORDING**")
        vocal_mode = st.radio("Vocal input kaise dena hai?", ["Live Mic Record", "Upload Vocal File"], horizontal=True)
        vocal_file = None
        if vocal_mode == "Live Mic Record":
            vocal_file = st.audio_input("Apni awaaz record karein")
        else:
            vocal_file = st.file_uploader(
                f"Vocal file (Max {MAX_FILE_MB}MB)",
                type=list(ALLOWED_EXTS),
                key="vocal_uploader",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    c_gain1, c_gain2 = st.columns(2)
    with c_gain1:
        vocal_gain_db = st.slider("Vocal Volume Boost (dB)", -10.0, 12.0, 2.0, 0.5)
    with c_gain2:
        bg_gain_db = st.slider("Backing Track Volume (dB)", -24.0, 6.0, -8.0, 0.5)

    analyze_clicked = st.button("✨ Analyze Sur-Taal, Heatmap & Export MP3", type="primary", use_container_width=True)

    if analyze_clicked:
        if vocal_file is None:
            st.warning("Pehle Step 02 mein vocal (mic ya file) do.")
        else:
            vocal_bytes = vocal_file.getvalue()
            bg_bytes = bg_file.getvalue() if (bg_source == "Upload Track" and bg_file is not None) else None

            if len(vocal_bytes) > MAX_FILE_BYTES or (bg_bytes is not None and len(bg_bytes) > MAX_FILE_BYTES):
                st.error(f"Files {MAX_FILE_MB}MB ya usse kam honi chahiye.")
            else:
                with st.spinner("AI sur-taal analysis, heatmap aur MP3 export chal raha hai..."):
                    v_ext = "wav" if vocal_mode == "Live Mic Record" else get_ext(getattr(vocal_file, "name", None), "ogg")
                    score, heatmap_bytes, _, _ = compute_sur_taal_analysis(vocal_bytes, ext=v_ext)
                    vocal_seg = load_audio_segment(vocal_bytes, v_ext, gain_db=vocal_gain_db)

                    bg_seg = None
                    out_name = "surai_vocal_only.mp3"

                    if bg_bytes is not None:
                        bg_ext = get_ext(getattr(bg_file, "name", None), "mp3")
                        bg_seg = load_audio_segment(bg_bytes, bg_ext, gain_db=bg_gain_db)
                        out_name = "surai_studio_mix.mp3"
                    elif bg_source == "Bollywood / Riyaz Guidance Preset" and preset_choice:
                        duration_sec = max(len(vocal_seg) / 1000.0, 15.0)
                        bg_seg = generate_zero_copyright_track(preset_choice, duration_sec=duration_sec) + bg_gain_db
                        out_name = "surai_guidance_mix.mp3"

                    if bg_seg is not None:
                        target_len = min(len(bg_seg), max(len(vocal_seg), 1000))
                        final_audio = bg_seg[:target_len].overlay(vocal_seg[:target_len])
                        del bg_seg
                    else:
                        final_audio = vocal_seg
                        out_name = "surai_vocal_only.mp3"

                    mp3_buf = io.BytesIO()
                    final_audio.export(mp3_buf, format="mp3", bitrate="192k")
                    mp3_bytes = mp3_buf.getvalue()

                    st.session_state["surai_result"] = {
                        "score": score,
                        "heatmap": heatmap_bytes,
                        "mp3_bytes": mp3_bytes,
                        "file_name": out_name,
                        "preset": preset_choice if bg_source == "Bollywood / Riyaz Guidance Preset" else None,
                    }

                    del vocal_bytes, vocal_seg, final_audio, mp3_buf
                    if bg_bytes is not None:
                        del bg_bytes
                    gc.collect()

    result = st.session_state.get("surai_result")
    if result:
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Sur-Taal Stability Score", f"{result['score']} / 100")
        m2.metric("Export Format", result["file_name"])
        m3.metric("Guidance Mode", result.get("preset") or "Custom / Vocal Only")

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
# PAGE 2: VOCAL GUIDE (Bollywood & Riyaz Guidance)
# ---------------------------------------------------------------------------
elif page == "Vocal Guide":
    st.markdown("## 🎼 Bollywood & Vocal Guidance")
    st.write("Gaane se pehle scale, breath control, aur sur-taal alignment ke liye quick reference:")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("### Romantic / Soft Bollywood")
        st.write("- **Recommended Scale:** G# Minor / A Minor (female) ya C# Minor (male)")
        st.write("- **Focus:** Smooth glide (meend) bina sharp pitch jump ke")
        st.write("- **Mic Tip:** Earphones monitor ke saath gaao taaki echo na aaye")
        st.markdown("</div>", unsafe_allow_html=True)
    with g2:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown("### Riyaz & Sur-Taal Drills")
        st.write("- **Sa-Re-Ga-Ma-Pa-Dha-Ni-Sa** slow tempo mein hold karo")
        st.write("- **Heatmap Check:** Cyan pitch line jitni steady hogi, score utna better hoga")
        st.write("- **File Limit:** 15MB se kam WAV/MP3/OGG rakho")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 3: COMMUNITY FEED (Signup Required ONLY for Public Upload + Comments Toggle)
# ---------------------------------------------------------------------------
else:
    st.markdown("## 🌐 Community Feed")
    st.caption("Feed dekhne aur private studio use ke liye signup zaroori nahi hai. Public upload ke liye Signup/Login mandatory hai.")

    posts = load_posts()

    # Auth Box ONLY when user wants to publish publicly
    with st.expander("🔐 Public Upload Account (Signup / Login)", expanded=st.session_state["auth_user"] is None):
        tab_login, tab_signup = st.tabs(["Login", "Signup"])
        with tab_login:
            l_user = st.text_input("Username", key="login_user")
            l_pass = st.text_input("Password", type="password", key="login_pass")
            if st.button("Login", key="btn_login"):
                ok, msg = login_user(l_user, l_pass)
                if ok:
                    st.session_state["auth_user"] = l_user.strip()
                    st.success(msg)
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
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    # Public Upload Form (Gated by Signup/Login)
    if st.session_state["auth_user"]:
        st.markdown('<div class="deck-card">', unsafe_allow_html=True)
        st.markdown(f"### Publish Publicly as **{st.session_state['auth_user']}**")
        title = st.text_input("Track / Cover Title", placeholder="e.g. Raatan Lambiyan - Vocal Practice")
        mood_tag = st.selectbox("Category", ["Bollywood Cover", "Vocal Only Riyaz", "Original Shayari/Song"])
        comments_enabled = st.toggle("Allow Comments on this public post", value=True)
        pub_audio = st.file_uploader(f"Upload Audio to Publish (Max {MAX_FILE_MB}MB)", type=list(ALLOWED_EXTS), key="pub_audio")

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
                        "author": st.session_state["auth_user"],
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
    else:
        st.info("Publicly upload karne ke liye upar **Signup** ya **Login** karo.")

    st.divider()

    # Render Public Posts + Comment Toggle + Comments
    if not posts:
        st.write("Abhi koi public post nahi hai. Pehla vocal clip share karo!")
    else:
        for idx, post in enumerate(posts):
            st.markdown('<div class="post-card">', unsafe_allow_html=True)
            top_l, top_r = st.columns([3, 1])
            with top_l:
                st.markdown(f"**{post['title']}** • `{post['category']}`")
                st.caption(f"By @{post['author']} • {post['created_at']}")
            with top_r:
                # Author can toggle comments ON/OFF anytime
                if st.session_state["auth_user"] == post["author"]:
                    new_state = st.toggle(
                        "Comments",
                        value=post.get("comments_enabled", True),
                        key=f"toggle_{post['id']}_{idx}",
                    )
                    if new_state != post.get("comments_enabled", True):
                        posts[idx]["comments_enabled"] = new_state
                        save_posts(posts)
                        st.rerun()

            if os.path.exists(post["audio_path"]):
                st.audio(post["audio_path"])

            if post.get("comments_enabled", True):
                st.markdown("**Comments**")
                for c in post.get("comments", []):
                    st.markdown(f"- **{c['user']}** ({c['time']}): {c['text']}")

                c_user_default = st.session_state["auth_user"] or "Guest"
                c_text = st.text_input("Add a comment", key=f"c_input_{post['id']}", placeholder="Apna feedback likho...")
                if st.button("Post Comment", key=f"c_btn_{post['id']}"):
                    if c_text.strip():
                        posts[idx].setdefault("comments", []).append(
                            {
                                "user": c_user_default,
                                "text": c_text.strip(),
                                "time": datetime.now().strftime("%H:%M"),
                            }
                        )
                        save_posts(posts)
                        st.rerun()
            else:
                st.caption("🔒 Creator ne is post par comments off rakhe hain.")
            st.markdown("</div>", unsafe_allow_html=True)
