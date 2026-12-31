"""Shared audio I/O, resampling, and PCM conversion utilities."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000

# How much of a person's speech YourTTS copies the voice from.
VOICE_SECONDS = 30.0
MIN_VOICE_SECONDS = 5.0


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


TRIM_TOP_DB = 35.0  # speech is within this many dB of the clip's peak ...
FLOOR_MARGIN_DB = 8.0  # ... and this many dB above its noise floor
TRIM_MARGIN_S = 0.1


def speech_interval(audio: np.ndarray, sr: int = 16000) -> tuple[int, int]:
    """[start, end) samples of the speech region, with a small margin.

    A frame (32 ms window, 10 ms hop) counts as speech when its level is both
    `FLOOR_MARGIN_DB` above the clip's own noise floor (10th-percentile frame
    level) and within `TRIM_TOP_DB` of the peak. Using the floor matters: some
    TORGO clips have a noise floor only ~20 dB below the word, where a pure
    "x dB below peak" rule keeps the whole clip. Runs shorter than 3 frames
    (clicks) are ignored.
    """
    hop, win = sr // 100, 512
    if len(audio) < win:
        return 0, len(audio)
    import librosa

    rms = librosa.feature.rms(y=audio, frame_length=win, hop_length=hop, center=False)[
        0
    ]
    db = 20.0 * np.log10(rms + 1e-9)
    thresh = max(np.percentile(db, 10) + FLOOR_MARGIN_DB, db.max() - TRIM_TOP_DB)
    speech = db > thresh
    # Drop isolated clicks: keep frames whose 3-frame neighbourhood is all speech.
    solid = speech & np.roll(speech, 1) & np.roll(speech, -1)
    idx = np.flatnonzero(solid if solid.any() else speech)
    if len(idx) == 0:
        return 0, len(audio)
    m = int(TRIM_MARGIN_S * sr)
    a = int(idx[0]) * hop
    b = int(idx[-1]) * hop + win
    return max(0, a - m), min(len(audio), b + m)


def trim_silence(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Cut leading/trailing silence (see `speech_interval`)."""
    a, b = speech_interval(audio, sr)
    return audio[a:b]


def join_speech(
    clips: Iterable[np.ndarray], seconds: float = VOICE_SECONDS
) -> np.ndarray:
    """Join 16 kHz clips, silence trimmed, into one voice sample of up to `seconds`."""
    limit = int(seconds * TARGET_SAMPLE_RATE)
    chunks, total = [], 0
    for clip in clips:
        chunks.append(trim_silence(clip))
        total += len(chunks[-1])
        if total >= limit:
            break
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)[:limit]
