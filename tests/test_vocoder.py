"""Unit tests for HiFiGANVocoder interface and output normalization."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vocoder.hifigan import HiFiGANVocoder


def test_hifigan_vocode_shape_and_normalization():
    # Construct instance without downloading pretrained weights
    voc = HiFiGANVocoder.__new__(HiFiGANVocoder)
    voc.device = "cpu"

    class _FakeHiFiGAN:
        def decode_batch(self, mel_tensor: torch.Tensor) -> torch.Tensor:
            # 256x upsampling along time axis
            t_out = mel_tensor.shape[-1] * 256
            return torch.full((mel_tensor.shape[0], 1, t_out), 2.0, dtype=torch.float32)

    voc.hifigan = SimpleNamespace(
        mods=SimpleNamespace(), decode_batch=_FakeHiFiGAN().decode_batch
    )

    mel = np.zeros((80, 20), dtype=np.float32)
    audio = voc.vocode(mel)
    assert audio.dtype == np.float32
    assert audio.shape == (20 * 256,)
    assert float(np.max(np.abs(audio))) <= 1.0 + 1e-6


def test_hifigan_vocode_rejects_bad_dims():
    voc = HiFiGANVocoder.__new__(HiFiGANVocoder)
    voc.device = "cpu"
    voc.hifigan = SimpleNamespace()
    with pytest.raises(ValueError, match="Expected 2D"):
        voc.vocode(np.zeros((80,), dtype=np.float32))
