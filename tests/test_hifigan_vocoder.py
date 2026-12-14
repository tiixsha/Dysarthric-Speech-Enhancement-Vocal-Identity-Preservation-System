"""Tests for the HiFi-GAN vocoder (mel parity, shapes, streaming, training smoke)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from common.interfaces import NeuralVocoder
from common.mel import MEL_CONFIG, compute_log_mel
from hifigan_vocoder.config import ModelConfig, TrainConfig
from hifigan_vocoder.inference import HiFiGANVocoder
from hifigan_vocoder.mel_torch import log_mel_torch
from hifigan_vocoder.models import Generator

HOP = MEL_CONFIG.hop_length


def _tone(seconds: float = 1.0, f0: float = 180.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(MEL_CONFIG.sample_rate * seconds)
    t = np.arange(n) / MEL_CONFIG.sample_rate
    y = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.02 * rng.normal(size=n)
    return y.astype(np.float32)


def _unit(dim: int = 192, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _save_untrained_generator(path: Path, variant: str = "mobile") -> None:
    torch.manual_seed(0)
    cfg = ModelConfig.from_variant(variant)
    gen = Generator(cfg)
    torch.save(
        {"generator": gen.state_dict(), "model_cfg": cfg.to_dict(), "step": 0}, path
    )


def test_torch_mel_matches_shared_numpy_mel():
    y = _tone(2.0)
    y[8000:9000] = 0.0  # exact digital silence exercises the clamp floor
    expected = compute_log_mel(y)
    got = log_mel_torch(torch.from_numpy(y).unsqueeze(0)).squeeze(0).numpy()
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_upsampling_factor_matches_mel_hop():
    with pytest.raises(ValueError):
        ModelConfig(upsample_rates=(8, 8, 2, 4))


def test_generator_output_length_and_range():
    cfg = ModelConfig.mobile()
    gen = Generator(cfg).eval()
    mel = torch.randn(2, cfg.num_mels, 20)
    emb = torch.nn.functional.normalize(torch.randn(2, 192), dim=-1)
    with torch.no_grad():
        wav = gen(mel, emb)
    assert wav.shape == (2, 1, 20 * HOP)
    assert float(wav.abs().max()) <= 1.0


def test_mobile_variant_is_small():
    n = sum(p.numel() for p in Generator(ModelConfig.mobile()).parameters())
    assert n < 2_000_000


def test_vocoder_matches_neuralvocoder_protocol(tmp_path: Path):
    ckpt = tmp_path / "g.pt"
    _save_untrained_generator(ckpt)
    voc = HiFiGANVocoder(ckpt, device="cpu")
    typed: NeuralVocoder = voc  # structural check: signature matches the protocol
    assert callable(typed.vocode)

    mel = compute_log_mel(_tone(1.0))
    wav = voc.vocode(mel, _unit())
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert len(wav) == mel.shape[1] * HOP
    assert np.isfinite(wav).all()

    # embedding is optional (the interface allows None)
    assert len(voc.vocode(mel, None)) == len(wav)


def test_streaming_matches_full_synthesis(tmp_path: Path):
    ckpt = tmp_path / "g.pt"
    _save_untrained_generator(ckpt)
    voc = HiFiGANVocoder(ckpt, device="cpu")
    mel = compute_log_mel(_tone(1.5))
    emb = _unit()
    full = voc.vocode(mel, emb)
    streamed = voc.vocode_stream(mel, emb, chunk=16, context=8)
    assert full.shape == streamed.shape
    # untrained weights have a tiny receptive-field tail; border error stays small
    assert float(np.abs(full - streamed).max()) < 1e-3


def test_missing_checkpoint_gives_helpful_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="hifigan_vocoder.train"):
        HiFiGANVocoder(tmp_path / "nope.pt")


def test_training_smoke(tmp_path: Path):
    """A few real optimisation steps on synthetic data: loop, checkpoint, resume."""
    from hifigan_vocoder.train import train

    data = tmp_path / "vocoder"
    for d in ("wavs", "embeddings", "filelists"):
        (data / d).mkdir(parents=True)
    train_lines, val_lines = [], []
    for spk_i, spk in enumerate(("s1", "s2")):
        np.save(data / "embeddings" / f"{spk}.npy", _unit(seed=spk_i))
        for i in range(3):
            utt = f"{spk}_{i}"
            sf.write(
                str(data / "wavs" / f"{utt}.wav"),
                _tone(1.0, 150 + 40 * spk_i + 10 * i, seed=i),
                MEL_CONFIG.sample_rate,
            )
            (val_lines if i == 0 else train_lines).append(f"{utt}|{spk}")
    (data / "filelists" / "train.txt").write_text("\n".join(train_lines) + "\n")
    (data / "filelists" / "val.txt").write_text("\n".join(val_lines) + "\n")

    cfg = TrainConfig(
        batch_size=2,
        segment_size=4096,
        num_workers=0,
        max_steps=3,
        log_interval=1,
        validation_interval=3,
        checkpoint_interval=3,
    )
    out = tmp_path / "ckpt"
    train(data, out, ModelConfig.mobile(), cfg, torch.device("cpu"))

    assert (out / "generator_latest.pt").is_file()
    assert (out / "train_state.pt").is_file()
    assert list((out / "samples").glob("*_pred.wav"))

    # the saved generator is directly loadable for inference
    voc = HiFiGANVocoder(out / "generator_latest.pt", device="cpu")
    assert len(voc.vocode(compute_log_mel(_tone(0.5)), _unit())) > 0

    # resuming continues from the saved step instead of restarting
    cfg.max_steps = 5
    train(data, out, ModelConfig.mobile(), cfg, torch.device("cpu"), resume=True)
    ckpt = torch.load(out / "generator_latest.pt", weights_only=False)
    assert ckpt["step"] == 5
