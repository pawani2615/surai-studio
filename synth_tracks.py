import numpy as np
from pydub import AudioSegment


def _smooth_lowpass(x: np.ndarray, kernel_size: int = 9) -> np.ndarray:
    if kernel_size <= 1 or x.size < kernel_size:
        return x.astype(np.float32)
    kernel = np.hanning(kernel_size)
    kernel = kernel / max(float(np.sum(kernel)), 1e-8)
    return np.convolve(x, kernel, mode="same").astype(np.float32)


def _plucked_note(
    freq: float,
    start_sec: float,
    dur_sec: float,
    sr: int,
    n_samples: int,
    amp: float,
    decay: float = 1.6,
) -> np.ndarray:
    out = np.zeros(n_samples, dtype=np.float32)
    i0 = max(int(start_sec * sr), 0)
    length = min(int(dur_sec * sr), n_samples - i0)
    if length <= 0:
        return out

    t = np.arange(length, dtype=np.float32) / float(sr)
    # Soft tanpura/string-like harmonics (subtle upper partials)
    wave = (
        0.78 * np.sin(2.0 * np.pi * freq * t)
        + 0.16 * np.sin(2.0 * np.pi * (2.0 * freq) * t + 0.3)
        + 0.06 * np.sin(2.0 * np.pi * (1.5 * freq) * t + 0.7)
    )
    env = np.exp(-decay * t)
    att = min(int(0.03 * sr), length // 3)
    if att > 0:
        env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    rel = min(int(0.08 * sr), length // 3)
    if rel > 0:
        env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)

    out[i0 : i0 + length] = (wave * env * amp).astype(np.float32)
    return out


def _soft_pulse(beat_sec: float, sr: int, n_samples: int, amp: float = 0.08) -> np.ndarray:
    out = np.zeros(n_samples, dtype=np.float32)
    step = max(int(beat_sec * sr), 1)
    pulse_len = min(int(0.14 * sr), step)
    t = np.arange(pulse_len, dtype=np.float32) / float(sr)
    # Pitch-drop thump instead of harsh beep
    freq = 95.0 * np.exp(-18.0 * t) + 42.0
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    pulse = np.sin(phase) * np.exp(-22.0 * t)

    for start in range(0, n_samples, step):
        end = min(start + pulse_len, n_samples)
        out[start:end] += (pulse[: end - start] * amp).astype(np.float32)
    return out


def generate_zero_copyright_track(preset: str, duration_sec: float = 30.0) -> AudioSegment:
    sr = 22050
    duration_sec = max(float(duration_sec), 5.0)
    n_samples = int(sr * duration_sec)
    mix = np.zeros(n_samples, dtype=np.float32)

    patterns = {
        "Sa-Re-Ga-Ma Tanpura (C# Scale - Male/Low)": ([277.18, 415.30, 554.37, 415.30], 1.25, 1.1, 0.06),
        "Sa-Re-Ga-Ma Tanpura (G# Scale - Female/Soft)": ([207.65, 311.13, 415.30, 311.13], 1.25, 1.1, 0.06),
        "Romantic Acoustic Chord Guide (A Minor)": ([220.00, 261.63, 329.63, 440.00, 329.63, 261.63], 0.55, 2.2, 0.07),
        "Upbeat Bollywood Groove Guide (D Major)": ([293.66, 369.99, 440.00, 587.33, 440.00, 369.99], 0.42, 2.6, 0.11),
        "Tanpura Drone (C# - Sa/Pa)": ([277.18, 415.30, 554.37], 1.5, 1.0, 0.05),
        "Tanpura Drone (G# - Sa/Pa)": ([207.65, 311.13, 415.30], 1.5, 1.0, 0.05),
        "Ambient Chord Pad (A Minor)": ([220.00, 261.63, 329.63, 392.00], 0.9, 1.4, 0.05),
        "Warm Groove Pad (D Major)": ([293.66, 369.99, 440.00, 587.33], 0.5, 2.1, 0.10),
    }
    notes, step_sec, decay, pulse_amp = patterns.get(
        preset, ([277.18, 415.30, 554.37, 415.30], 1.25, 1.1, 0.06)
    )

    t_cur = 0.0
    idx = 0
    while t_cur < duration_sec:
        freq = notes[idx % len(notes)]
        dur = max(step_sec * 1.45, 0.6)
        mix += _plucked_note(freq, t_cur, dur, sr, n_samples, amp=0.28, decay=decay)
        t_cur += step_sec
        idx += 1

    mix += _soft_pulse(beat_sec=max(step_sec, 0.5), sr=sr, n_samples=n_samples, amp=pulse_amp)
    mix = _smooth_lowpass(mix, kernel_size=7)

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.0:
        mix = np.clip(mix / max(peak, 1.0) * 0.80, -1.0, 1.0)

    pcm16 = (mix * 32767.0).astype(np.int16)
    return AudioSegment(
        data=pcm16.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=1,
    )
