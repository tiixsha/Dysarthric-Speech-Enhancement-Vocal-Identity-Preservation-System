"""Shared audio I/O, resampling, and PCM conversion utilities."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


def ensure_float32_audio(y: np.ndarray) -> np.ndarray:
    """Normalize integer PCM (e.g. int16) to float32 in [-1.0, 1.0]."""
    arr = np.asarray(y)
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    return arr.astype(np.float32, copy=False)


def float32_to_int16(y: np.ndarray) -> np.ndarray:
    """Convert float32 waveform in [-1.0, 1.0] to 16-bit signed PCM."""
    clipped = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def to_mono(y: np.ndarray) -> np.ndarray:
    """Collapse multi-channel audio [samples, channels] or [channels, samples] to 1D."""
    arr = np.asarray(y)
    if arr.ndim == 1:
        return arr
    if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
        return np.mean(arr, axis=0)
    return np.mean(arr, axis=1)


def resample_16k(
    y: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE
) -> np.ndarray:
    """Resample 1D float32 audio to target_sr using polyphase filtering."""
    if orig_sr == target_sr:
        return ensure_float32_audio(y)
    from math import gcd

    g = gcd(orig_sr, target_sr)
    return resample_poly(ensure_float32_audio(y), target_sr // g, orig_sr // g).astype(
        np.float32
    )


def load_audio_16k(path: str | Path) -> np.ndarray:
    """Load any WAV/audio file as mono 16 kHz float32 in [-1.0, 1.0]."""
    audio, sr = sf.read(str(path), dtype="float32")
    mono = to_mono(audio)
    return resample_16k(mono, sr, TARGET_SAMPLE_RATE)


def save_audio_16k(path: str | Path, audio: np.ndarray) -> Path:
    """Save mono audio at 16 kHz PCM_16."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = float32_to_int16(ensure_float32_audio(audio))
    sf.write(str(out_path), pcm16, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return out_path
