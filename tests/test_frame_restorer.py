"""Tests for HuBERT/DTW alignment and the frame-level restorer."""

import numpy as np
import pandas as pd
import torch

from restoration.align import align_to_source, warp
from restoration.frame_data import AlignedDataset, collate_aligned, hubert_to_mel_rate
from restoration.frame_model import FrameRestorer, FrameRestorerConfig


def test_alignment_recovers_an_uneven_stretch():
    rng = np.random.default_rng(0)
    target = np.repeat(rng.standard_normal((20, 64)), 5, axis=0)  # 20 "sounds"
    repeats = rng.integers(3, 15, size=20)  # source draws each out differently
    source = np.repeat(target[::5], repeats, axis=0)
    noisy = source + 0.3 * rng.standard_normal(source.shape)
    frames = int(len(source) * 62.5 / 50)
    pos, sim = align_to_source(noisy, target, frames, 125)
    assert len(pos) == frames and sim > 0.8
    assert np.all(np.diff(pos) >= -1e-6)
    true_sound = np.repeat(np.arange(20), repeats)
    got = (pos * 50 / 62.5 / 5).astype(int)
    want = np.interp(np.arange(frames) * 50 / 62.5, np.arange(len(source)), true_sound)
    assert np.mean(np.abs(got - want) <= 1) > 0.95


def test_warp_identity_and_hubert_rate():
    mel = np.random.default_rng(0).standard_normal((80, 30)).astype(np.float32)
    assert np.allclose(warp(mel, np.arange(30.0)), mel)
    assert hubert_to_mel_rate(np.zeros((40, 768)), 50).shape == (50, 768)


def _small(**kw) -> FrameRestorer:
    torch.manual_seed(0)
    return FrameRestorer(FrameRestorerConfig(d_model=64, layers=2, **kw))


def test_untrained_model_returns_its_input():
    model = _small(use_hubert=False).eval()
    mel = torch.randn(80, 37) - 4
    out = model.restore(mel, torch.zeros(192))
    assert torch.allclose(out, mel, atol=1e-5)


def test_padding_does_not_change_the_result():
    model = _small().eval()
    for p in model.parameters():
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)
    src, hub, spk = torch.randn(2, 40, 80), torch.randn(2, 40, 768), torch.randn(2, 192)
    _, both = model(src, torch.tensor([40, 25]), spk, hub)
    _, alone = model(src[1:, :25], torch.tensor([25]), spk[1:], hub[1:, :25])
    assert torch.allclose(both[1, :25], alone[0], atol=1e-4)


def test_training_reduces_loss_on_an_aligned_cache(tmp_path):
    from restoration.train_frame import build_parser, train

    rng = np.random.default_rng(0)
    (tmp_path / "aligned").mkdir()
    rows = []
    for k in range(12):
        n = 30 + k
        src = rng.standard_normal((80, n)).astype(np.float32) - 4
        np.savez(
            tmp_path / "aligned" / f"u{k}.npz",
            src=src,
            tgt=0.5 * src + 1,
            hubert=rng.standard_normal((n, 768)).astype(np.float16),
        )
        rows.append(
            {
                "uid": f"u{k}",
                "speaker": "s",
                "split": "val" if k > 9 else "train",
                "text": "a",
                "src_frames": n,
                "similarity": 0.05 if k == 0 else 0.9,
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "aligned.csv", index=False)
    np.savez(tmp_path / "speakers.npz", s=np.ones(192, dtype=np.float32) / 192**0.5)
    ds = AlignedDataset(tmp_path, "train")
    assert len(ds) == 9  # the badly aligned pair is dropped
    assert collate_aligned([ds[0], ds[1]])["hubert"].shape[-1] == 768
    args = build_parser().parse_args(
        ["--caches", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--epochs", "2"]
        + ["--probe-clips", "0", "--device", "cpu", "--batch-frames", "200"]
    )
    assert train(args).exists()
    log = pd.read_csv(tmp_path / "o" / "log.csv")
    assert log["val"].iloc[-1] < 2.0


def test_detail_calibration_restores_the_targets_spread():
    from restoration.frame_model import calibrate_detail

    model = _small(use_hubert=False).eval()
    torch.manual_seed(1)
    items = []
    for _ in range(5):
        src = torch.randn(50, 80) * 0.5 - 3  # output = input: 1.5x too flat
        tgt = (src - src.mean(0)) * 1.5 + src.mean(0)
        items.append((src, tgt, torch.zeros(50, 768), torch.zeros(192)))
    gain = calibrate_detail(model, items)
    assert torch.allclose(gain, torch.full((80,), 1.5), atol=1e-3)
    out = model.restore(items[0][0].T, items[0][3])
    assert torch.allclose(out.T, items[0][1], atol=1e-2)
