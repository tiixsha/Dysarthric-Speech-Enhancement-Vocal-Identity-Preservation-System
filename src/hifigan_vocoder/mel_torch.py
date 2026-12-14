"""Differentiable torch Log-Mel that reproduces ``common.mel.compute_log_mel``.

The vocoder training loss needs a mel computed on the generated waveform *with
gradients*, so the numpy/librosa extractor cannot be used directly. This module
mirrors it exactly (same window, padding, Slaney filterbank, power and clamp);
``tests/test_hifigan_vocoder.py`` asserts numerical parity.
"""

from __future__ import annotations

import librosa
import torch

from common.mel import MEL_CONFIG, MelConfig

_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _basis_and_window(
    cfg: MelConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (cfg, str(device))
    if key not in _cache:
        basis = librosa.filters.mel(
            sr=cfg.sample_rate,
            n_fft=cfg.n_fft,
            n_mels=cfg.n_mels,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
            htk=cfg.htk,
            norm=cfg.norm,
        )
        _cache[key] = (
            torch.from_numpy(basis).float().to(device),
            torch.hann_window(cfg.win_length).to(device),
        )
    return _cache[key]


def log_mel_torch(y: torch.Tensor, cfg: MelConfig = MEL_CONFIG) -> torch.Tensor:
    """``y``: (B, T) float waveform in [-1, 1]  ->  (B, n_mels, T // hop + 1)."""
    basis, window = _basis_and_window(cfg, y.device)
    spec = torch.stft(
        y,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=True,
        pad_mode="constant",  # librosa >= 0.10 default (zero padding)
        return_complex=True,
    )
    # sqrt of a clamped power instead of .abs(): finite gradient at exact zeros.
    mag = torch.sqrt(torch.clamp(spec.real**2 + spec.imag**2, min=1e-14))
    if cfg.power != 1.0:
        mag = mag**cfg.power
    mel = torch.matmul(basis, mag)
    return torch.log(torch.clamp(mel, min=cfg.min_clamp))
