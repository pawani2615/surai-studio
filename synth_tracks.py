import numpy as np
from pydub import AudioSegment


def _tone(freq: float, duration_sec: float, sr: int = 22050, amp: float = 0.25) -> np.ndarray:
    n_samples = max(int(sr * duration_sec), 1)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    wave = (
        0.70 * np.sin(2.0 * np.pi * freq * t)
        + 0.20 * np.sin(2.0 * np.pi * (2.0 * freq) * t)
        + 0.10 * np.sin(2.0 * np.pi * (3.0 * freq) * t)
    )
    fade = min(int(0.05 * sr), len(wave) // 4)
    if fade > 0:
        env = np.ones_like(wave)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        wave = wave * env
    return (wave * amp).astype(np.float32)


def generate_zero_copyright_track(preset: str, duration_sec: float = 30.0) -> AudioSegment:
    sr = 22050
    duration_sec = max(float(duration_sec), 5.0)
    n_samples = int(sr * duration_sec)
    mix = np.zeros(n_samples, dtype=np.float32)

    presets = {
        "Sa-Re-Ga-Ma Tanpura (C# Scale - Male/Low)": [277.18, 415.30],
        "Sa-Re-Ga-Ma Tanpura (G# Scale - Female/Soft)": [207.65, 311.13],
        "Romantic Acoustic Chord Guide (A Minor)": [220.00, 261.63, 329.63],
        "Upbeat Bollywood Groove Guide (D Major)": [293.66, 369.99, 440.00],
        "Tanpura Drone (C# - Sa/Pa)": [277.18, 415.30],
        "Tanpura Drone (G# - Sa/Pa)": [207.65, 311.13],
        "Ambient Chord Pad (A Minor)": [220.00, 261.63, 329.63],
        "Warm Groove Pad (D Major)": [293.66, 369.99, 440.00],
    }
    freqs = presets.get(preset, [277.18, 415.30])

    for f in freqs:
        tone = _tone(f, duration_sec, sr=sr, amp=0.22 / max(len(freqs), 1))
        mix += tone[:n_samples]

    beat_len = sr
    click = _tone(110.0, 0.08, sr=sr, amp=0.14)
    for start in range(0, n_samples, beat_len):
        end = min(start + len(click), n_samples)
        mix[start:end] += click[: end - start]

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.0:
        mix = np.clip(mix / max(peak, 1.0) * 0.85, -1.0, 1.0)

    pcm16 = (mix * 32767.0).astype(np.int16)
    return AudioSegment(
        data=pcm16.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=1,
    )
