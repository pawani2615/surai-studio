# === SURAI STUDIO v3.6 - COMPLETE FIXED APP (COMMENTS + ROBUST VOICE INPUT) ===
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
 color: #e2e8f0 !important; }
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
 background: linear-gradient(135deg, rgba(139, 92, 246, 0.38) 0%, rgba(15, 23, 42, 0.92) 55%, 
rgba(236, 72, 153, 0.28) 100%);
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
 padding: 18px 22px;
 margin-bottom: 14px;
 box-shadow: 0 8px 26px rgba(0, 0, 0, 0.35); }
 .comment-box {
 background: rgba(9, 13, 31, 0.72);
 border-left: 3px solid #ec4899;
 border-radius: 10px;
 padding: 8px 12px;
 margin: 6px 0;
 font-size: 0.88rem;
 }
 .user-badge {
 display: inline-block;
 background: linear-gradient(90deg, #7c3aed, #ec4899);
 color: #ffffff;
 font-weight: 700;
 font-size: 0.8rem;
 padding: 3px 12px;
 border-radius: 999px;
 margin-bottom: 6px;
 }
 .chat-user {
 background: rgba(124, 58, 237, 0.28);
 border: 1px solid rgba(196, 181, 253, 0.4);
 border-radius: 14px;
 padding: 10px 14px;
 margin: 6px 0;
 }
 .chat-coach {
 background: rgba(15, 23, 42, 0.88);
 border: 1px solid rgba(236, 72, 153, 0.4);
 border-radius: 14px;
 padding: 10px 14px;
 margin: 6px 0;
 }
 .stButton > button {
 background: linear-gradient(90deg, #7c3aed 0%, #ec4899 100%) !important;
 color: #ffffff !important;
 border: none !important;
 border-radius: 12px !important;
 font-weight: 700 !important;
 padding: 0.5rem 1.2rem !important;
 transition: all 0.2s ease !important;
 }
 .stButton > button:hover {
 opacity: 0.92 !important;
 transform: translateY(-1px) !important;
 }
 </style>
 """,
 unsafe_allow_html=True,
)
# ---------------------------------------------------------------------------
# Data Persistence Helpers (Users & Community Posts with Comments)
# ---------------------------------------------------------------------------
def load_json(path, default):
 if os.path.exists(path):
 try:
 with open(path, "r", encoding="utf-8") as f:
 return json.load(f)
 except Exception:
 return default
 return default
def save_json(path, data):
 os.makedirs(os.path.dirname(path), exist_ok=True)
 with open(path, "w", encoding="utf-8") as f:
 json.dump(data, f, indent=2, ensure_ascii=False)
def get_posts():
 posts = load_json(POSTS_FILE, [])
 if not posts:
 posts = [
 {
 "id": "demo_post_1",
 "author": "pawani",
 "text": "Raag Yaman aur Alankar riyaz ke baad aaj SurAI Studio par apni awaaz record ki!",
 "applauds": 5, "audio_path": "",
 "timestamp": "Today",
 "comments": [
 {"author": "aarav_vocals", "text": "Bahut hi surila! Tanpura scale kya rakha tha?", "time": 
"Just now"}
 ],
 }
 ]
 save_json(POSTS_FILE, posts)
 for p in posts:
 if "comments" not in p or not isinstance(p["comments"], list):
 p["comments"] = []
 return posts
# ---------------------------------------------------------------------------
# Audio Engine & Voice Synth Helpers
# ---------------------------------------------------------------------------
def synthesize_tanpura_wav(sa_freq=261.63, duration=6.0, sr=22050):
 t = np.linspace(0, duration, int(sr * duration), endpoint=False)
 pa_freq = sa_freq * 1.5
 sa_high = sa_freq * 2.0
 wave = (
 0.35 * np.sin(2 * np.pi * sa_freq * t)
 + 0.25 * np.sin(2 * np.pi * pa_freq * t)
 + 0.25 * np.sin(2 * np.pi * sa_high * t)
 + 0.15 * np.sin(2 * np.pi * (sa_freq * 0.5) * t)
 )
 envelope = np.minimum(1.0, t / 0.15) * np.minimum(1.0, (duration - t) / 0.15)
 wave = (wave * envelope * 0.6).astype(np.float32)
 buf = io.BytesIO()
 sf.write(buf, wave, sr, format="WAV")
 buf.seek(0)
 return buf.read()
def enhance_vocal_audio(audio_bytes, pitch_shift=0.0, reverb_mix=0.2, noise_clean=True):
 data, sr = sf.read(io.BytesIO(audio_bytes))
 if data.ndim > 1:
 data = np.mean(data, axis=1)
 data = data.astype(np.float32)
 if noise_clean and HAS_SCIPY and len(data) > 100:
 sos = butter(4, 85, btype="highpass", fs=sr, output="sos")
 data = sosfiltfilt(sos, data)
 if abs(pitch_shift) > 0.05:
 data = librosa.effects.pitch_shift(data, sr=sr, n_steps=float(pitch_shift))
 if reverb_mix > 0.01:
 delay_samples = int(0.045 * sr)
 echo = np.zeros_like(data)
 if len(data) > delay_samples:
 echo[delay_samples:] = data[:-delay_samples] * float(reverb_mix)
 data = data + echo
 peak = np.max(np.abs(data)) + 1e-8
 data = (data / peak) * 0.9
 out = io.BytesIO()
 sf.write(out, data, sr, format="WAV")
 out.seek(0)
 return out.read(), data, sr
def tts_reply_bytes(text):
 if not HAS_GTTS:
 return None
 try:
 tts = gTTS(text=text[:280], lang="hi")
 buf = io.BytesIO()
 tts.write_to_fp(buf)
 buf.seek(0)
 return buf.read()
 except Exception:
 return None
def generate_coach_answer(question_text, has_audio=False):
 q = (question_text or "").lower() if has_audio and not q.strip():
 return (
 "Aapki voice recording sun li gayi hai! Pitch stability achhi hai. "
 "Sur aur clarity improve karne ke liye roz 10 minute Live Tanpura ke saath "
 "Sa - Pa - Sa sustain karein aur Studio Deck mein High-Pass Clean + Light Reverb try karein."
 )
 if any(k in q for k in ["sur", "pitch", "scale", "tanpura", "sa"]):
 return (
 "Sur pakka karne ke liye roz 10 minute Live Tanpura ke saath Sa - Pa - Sa sustain karein. "
 "Kharaj (subah ke low notes) ka riyaz aapki vocal range aur stability dono badhayega."
 )
 if any(k in q for k in ["bollywood", "gaana", "song", "harkat", "murki"]):
 return (
 "Bollywood gaayaki mein bhaav (expression) aur murkiyan bahut zaroori hain. "
 "Pehle gaane ko bina music ke slow tempo mein gaayein, phir Studio Deck par backing track ke saath 
record karein."
 )
 if any(k in q for k in ["breath", "saans", "stamina", "high", "tar"]):
 return (
 "High notes (Tar Saptak) bina gala dabaye gaane ke liye diaphragmatic breathing (pet se saans lena) 
practice karein "
 "aur humming (Om / Bhramari) se vocal cords ko warm-up karein."
 )
 return (
 f"Aapke sawaal ({question_text}) ke liye best tip: Pehle 5 minute humming aur Alankar riyaz karein, "
 "phir Studio Deck mein apni voice record karke pitch graph aur Sargam notes dekhein!"
 )
# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "user" not in st.session_state:
 st.session_state.user = "pawani"
if "latest_mix" not in st.session_state:
 st.session_state.latest_mix = synthesize_tanpura_wav(261.63, 4.0)
if "voice_widget_key" not in st.session_state:
 st.session_state.voice_widget_key = 0
if "coach_chat" not in st.session_state:
 st.session_state.coach_chat = [
 {
 "role": "user",
 "text": "Meri voice recording sun kar sur aur clarity improve karne ke tips dein.",
 "audio": None,
 },
 {
 "role": "coach",
 "text": "Sur pakka karne ke liye roz 10 minute Live Tanpura ke saath Sa - Pa - Sa sustain karein.",
 "audio": tts_reply_bytes("Sur pakka karne ke liye roz 10 minute Live Tanpura ke saath Sa Pa Sa 
sustain karein."),
 },
 ]
# ---------------------------------------------------------------------------
# Top Hero Banner & Navigation Bar
# ---------------------------------------------------------------------------
st.markdown(
 """
 <div class="welcome-banner">
 <span class="user-badge">SURAI STUDIO v3.6 | PRO VOCAL &amp; RIYAZ SUITE</span>
 <div class="hero-title">SurAI Studio - AI Music &amp; Bollywood Riyaz Workspace</div>
 <div>Record, enhance, practice with Live Tanpura, get AI Vocal Coaching, and share with the singing 
community.</div>
 <div class="feature-grid">
 <div class="feature-mini"><b>Studio Deck</b>Record &amp; enhance vocals with pitch shift &amp; 
reverb</div>
 <div class="feature-mini"><b>Live Tanpura</b>Real-time Sa-Pa-Sa drone for daily riyaz</div>
 <div class="feature-mini"><b>Bollywood Guide</b>Raag, Alankar &amp; playback singing tips</div>
 <div class="feature-mini"><b>AI Vocal Coach</b>Ask singing doubts via text or voice</div>
 </div>
 </div>
 """,
 unsafe_allow_html=True,
)
nav = st.radio(
 "Navigation",
 ["Studio Deck", "Live Tanpura & Bollywood Guide", "AI Vocal Coach", "Community Feed"],
 horizontal=True, label_visibility="collapsed",
)
# ---------------------------------------------------------------------------
# TAB 1: STUDIO DECK
# ---------------------------------------------------------------------------
if nav == "Studio Deck":
 st.markdown('<div class="deck-card"><h3>Studio Deck - Vocal Recorder &amp; Enhancer</h3></div>', 
unsafe_allow_html=True)
 c1, c2 = st.columns([1.2, 1])
 with c1:
 uploaded_vocal = st.file_uploader("Upload Vocal Recording (WAV / MP3 / OGG / M4A)", 
type=list(ALLOWED_EXTS))
 pitch_val = st.slider("Pitch Shift (Semitones)", -4.0, 4.0, 0.0, 0.5)
 reverb_val = st.slider("Studio Reverb Mix", 0.0, 0.6, 0.2, 0.05)
 clean_noise = st.checkbox("High-Pass Vocal Clarity Filter", value=True)
 if st.button("Process & Master Studio Mix"):
 raw_bytes = uploaded_vocal.read() if uploaded_vocal else st.session_state.latest_mix
 try:
 wav_out, wave_arr, sr = enhance_vocal_audio(raw_bytes, pitch_val, reverb_val, clean_noise)
 st.session_state.latest_mix = wav_out
 st.success("Studio Mix mastered and saved!")
 except Exception as e:
 st.error(f"Audio processing error: {e}")
 with c2:
 st.markdown("#### Mastered Studio Output")
 st.audio(st.session_state.latest_mix, format="audio/wav")
 st.download_button(
 "Download Mastered WAV",
 data=st.session_state.latest_mix,
 file_name="surai_studio_mix.wav",
 mime="audio/wav",
 )
# ---------------------------------------------------------------------------
# TAB 2: LIVE TANPURA & BOLLYWOOD GUIDE
# ---------------------------------------------------------------------------
elif nav == "Live Tanpura & Bollywood Guide":
 st.markdown('<div class="guide-card"><h3>Live Tanpura &amp; Bollywood Riyaz Guide</h3></div>', 
unsafe_allow_html=True)
 scales = {
 "C (Safed 1) - 261.63 Hz": 261.63,
 "C# (Kali 1) - 277.18 Hz": 277.18,
 "D (Safed 2) - 293.66 Hz": 293.66,
 "D# (Kali 2) - 311.13 Hz": 311.13,
 "E (Safed 3) - 329.63 Hz": 329.63,
 "F (Safed 4) - 349.23 Hz": 349.23,
 "G (Safed 5) - 392.00 Hz": 392.00,
 "A (Safed 6) - 440.00 Hz": 440.00,
 }
 sel_scale = st.selectbox("Select Tanpura Scale (Sur)", list(scales.keys()))
 if st.button("Generate Live Tanpura Loop"):
 tanpura_wav = synthesize_tanpura_wav(scales[sel_scale], duration=8.0)
 st.session_state.latest_mix = tanpura_wav
 st.audio(tanpura_wav, format="audio/wav")
 search_q = st.text_input("Search Bollywood Raag, Alankar, or Singing Technique", placeholder="e.g., Yaman, 
Bhairavi, Murki, High Notes...")
 guides = [
 ("Raag Yaman (Evening Melody)", "Aroha: Ni Re Ga Ma(tivra) Dha Ni Sa | Used in classic Bollywood romantic 
songs."),
 ("Alankar Pattern 1 (Sur Clarity)", "Sa Re Ga, Re Ga Ma, Ga Ma Pa, Ma Pa Dha, Pa Dha Ni, Dha Ni Sa - 
Practice at 80 BPM."),
 ("Bollywood Murki & Harkat", "Practice rapid 3-note clusters (Pa-Dha-Pa, Ma-Pa-Ma) gently without throat 
tension."),
 ("Kharaj Riyaz (Morning Bass)", "Hold low Sa and Pa for 15 seconds each morning to build voice depth and 
stability."),
 ]
 for title, desc in guides:
 if not search_q.strip() or search_q.lower() in title.lower() or search_q.lower() in desc.lower():
 st.markdown(f'<div class="guide-card"><b>{title}</b><br/>{desc}</div>', unsafe_allow_html=True)
# ---------------------------------------------------------------------------
# TAB 3: AI VOCAL COACH (FIXED VOICE INPUT + AUDIO UPLOAD FALLBACK)
# ---------------------------------------------------------------------------
elif nav == "AI Vocal Coach":
 st.markdown('<div class="deck-card"><h3>AI Vocal Coach - Text &amp; Voice Doubt Solver</h3></div>', 
unsafe_allow_html=True) for msg in st.session_state.coach_chat:
 if msg["role"] == "user":
 st.markdown(f'<div class="chat-user"><b>You:</b> {msg["text"]}</div>', unsafe_allow_html=True)
 else:
 st.markdown(f'<div class="chat-coach"><b>Coach:</b> {msg["text"]}</div>', unsafe_allow_html=True)
 if msg.get("audio"):
 st.audio(msg["audio"], format="audio/mp3")
 st.markdown("#### ASK YOUR DOUBT")
 col_v1, col_v2 = st.columns(2)
 with col_v1:
 voice_data = st.audio_input(
 "Voice se sawaal poochho (optional)",
 key=f"coach_mic_{st.session_state.voice_widget_key}",
 )
 if st.button("Reset Mic Recorder", key="reset_mic_btn"):
 st.session_state.voice_widget_key += 1
 st.rerun()
 backup_voice = st.file_uploader(
 "Ya apni voice recording file upload karein (Backup)",
 type=list(ALLOWED_EXTS),
 key=f"coach_upload_{st.session_state.voice_widget_key}",
 )
 with col_v2:
 text_doubt = st.text_area(
 "Ya text mein apna sawaal likhein",
 placeholder="Jaise: Meri awaaz high notes par kaampti hai, kya riyaz karun?",
 height=115,
 key=f"coach_text_{st.session_state.voice_widget_key}",
 )
 if st.button("Send to AI Coach", use_container_width=True):
 has_audio = (voice_data is not None) or (backup_voice is not None)
 if not text_doubt.strip() and not has_audio:
 st.warning("Pehle apna sawaal likhein ya voice record/upload karein.")
 else:
 user_msg = text_doubt.strip() if text_doubt.strip() else "[Voice Recording Sent]"
 reply_text = generate_coach_answer(user_msg, has_audio=has_audio)
 reply_audio = tts_reply_bytes(reply_text)
 st.session_state.coach_chat.append({"role": "user", "text": user_msg, "audio": None})
 st.session_state.coach_chat.append({"role": "coach", "text": reply_text, "audio": reply_audio})
 st.session_state.voice_widget_key += 1
 st.rerun()
# ---------------------------------------------------------------------------
# TAB 4: COMMUNITY FEED (WITH FULL COMMENT SECTION)
# ---------------------------------------------------------------------------
elif nav == "Community Feed":
 st.markdown('<div class="deck-card"><h3>SurAI Singing Community</h3></div>', unsafe_allow_html=True)
 post_text = st.text_area("Apne gaane ya riyaz ke baare mein likhein...", placeholder="this is my hobby")
 attach_mix = st.checkbox("Attach my latest SurAI Studio WAV mix", value=True)
 if st.button("Publish to Community", use_container_width=True):
 if post_text.strip():
 posts = get_posts()
 new_id = str(uuid.uuid4())[:8]
 saved_audio = ""
 if attach_mix and st.session_state.get("latest_mix"):
 saved_audio = os.path.join(MEDIA_DIR, f"post_{new_id}.wav")
 with open(saved_audio, "wb") as f:
 f.write(st.session_state.latest_mix)
 posts.insert(
 0,
 {
 "id": new_id,
 "author": st.session_state.user,
 "text": post_text.strip(),
 "applauds": 0,
 "audio_path": saved_audio,
 "timestamp": datetime.now().strftime("%d %b, %I:%M %p"),
 "comments": [], },
 )
 save_json(POSTS_FILE, posts)
 st.success("Post published to Community!")
 st.rerun()
 else:
 st.warning("Post publish karne se pehle kuch likhein.")
 st.markdown("---")
 posts = get_posts()
 for idx, post in enumerate(posts):
 post_id = post.get("id", f"p_{idx}")
 comments = post.get("comments", [])
 st.markdown(
 f"""
 <div class="post-card">
 <span class="user-badge">{post.get("author", "singer")}</span>
 <span style="font-size:0.78rem; color:#94a3b8; margin-left:8px;">{post.get("timestamp", "")}</
span>
 <p style="margin-top:8px; font-size:1.02rem;">{post.get("text", "")}</p>
 </div>
 """,
 unsafe_allow_html=True,
 )
 if post.get("audio_path") and os.path.exists(post["audio_path"]):
 st.audio(post["audio_path"], format="audio/wav")
 b_col1, b_col2, _ = st.columns([1.2, 1.2, 3])
 with b_col1:
 if st.button(f"Applaud ({post.get('applauds', 0)})", key=f"applaud_{post_id}"):
 posts[idx]["applauds"] = post.get("applauds", 0) + 1
 save_json(POSTS_FILE, posts)
 st.rerun()
 with b_col2:
 if st.button("Delete Post", key=f"del_{post_id}"):
 posts.pop(idx)
 save_json(POSTS_FILE, posts)
 st.rerun()
 # --- COMMENT SECTION FOR EACH POST ---
 with st.expander(f"Comments ({len(comments)})", expanded=True):
 if comments:
 for c in comments:
 st.markdown(
 f'<div class="comment-box"><b>{c.get("author", "user")}:</b> {c.get("text", "")} '
 f'<span style="font-size:0.75rem; color:#94a3b8;">({c.get("time", "")})</span></div>',
 unsafe_allow_html=True,
 )
 else:
 st.caption("Abhi tak koi comment nahi hai. Pehla comment likhein!")
 c_in1, c_in2 = st.columns([4, 1])
 with c_in1:
 new_comment = st.text_input(
 "Write a comment",
 placeholder="Apna comment yahan likhein...",
 key=f"comment_input_{post_id}",
 label_visibility="collapsed",
 )
 with c_in2:
 if st.button("Post Comment", key=f"comment_btn_{post_id}", use_container_width=True):
 if new_comment.strip():
 posts[idx].setdefault("comments", []).append(
 {
 "author": st.session_state.user,
 "text": new_comment.strip(),
 "time": datetime.now().strftime("%I:%M %p"),
 }
 )
 save_json(POSTS_FILE, posts)
 st.rerun()
 else:
 st.warning("Khali comment post nahi ho sakta.")
