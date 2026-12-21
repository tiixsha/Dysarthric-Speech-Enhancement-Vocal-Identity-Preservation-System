"""Shared HiFi-GAN-compatible 16 kHz Log-Mel spectrogram extractor."""

from dataclasses import dataclass

import librosa
import numpy as np

from common.audio import TARGET_SAMPLE_RATE, ensure_float32_audio


@dataclass(frozen=True)
class MelConfig:
    """Mel parameters matching SpeechBrain's pretrained 16 kHz LibriTTS HiFi-GAN."""

    sample_rate: int = TARGET_SAMPLE_RATE
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0
    power: float = 1.0
    norm: str = "slaney"
    htk: bool = False
    min_clamp: float = 1e-5


MEL_CONFIG = MelConfig()
HOP_SECONDS = MEL_CONFIG.hop_length / MEL_CONFIG.sample_rate


def compute_log_mel(
    y: np.ndarray,
    sr: int = MEL_CONFIG.sample_rate,
    cfg: MelConfig = MEL_CONFIG,
) -> np.ndarray:
    """Compute [80, T] natural-log Mel spectrogram compatible with 16 kHz HiFi-GAN."""
    if sr != cfg.sample_rate:
        raise ValueError(f"Expected {cfg.sample_rate} Hz audio, got {sr} Hz.")

    audio = ensure_float32_audio(y)
    stft = librosa.stft(
        audio,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window="hann",
    )
    magnitude = np.abs(stft) ** cfg.power
    mel_basis = librosa.filters.mel(
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        htk=cfg.htk,
        norm=cfg.norm,
    )
    mel_spec = mel_basis @ magnitude
    return np.log(np.clip(mel_spec, cfg.min_clamp, None)).astype(np.float32)
