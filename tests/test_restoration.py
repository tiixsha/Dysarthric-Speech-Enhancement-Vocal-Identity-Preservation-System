"""Tests for the Step 6 restoration network, losses, data cache and training loop."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

from restoration.data import (
    ParallelMelDataset,
    collate,
    prepare_cache,
    resolve_data_path,
)
from restoration.inference import ConformerRestorer, load_model
from restoration.losses import guided_attention_loss, restoration_loss
from restoration.model import LOG_MEL_FLOOR, RestorationConfig, RestorationNet
from restoration.train import build_parser, train

TINY = {
    "d_model": 64,
    "n_heads": 2,
    "enc_layers": 2,
    "dec_layers": 2,
    "postnet_layers": 2,
    "postnet_channels": 32,
    "conv_kernel": 7,
    "dropout": 0.0,
}


def _tiny(**kw) -> RestorationNet:
    torch.manual_seed(0)
    return RestorationNet(RestorationConfig(**{**TINY, **kw})).eval()


def _spk(b: int = 1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(b, 192, generator=g), dim=-1)


def test_forward_shapes_and_padding_invariance():
    model = _tiny()
    src = torch.randn(2, 50, 80)
    src_len = torch.tensor([50, 30])
    tgt_len = torch.tensor([40, 25])
    out = model(src, src_len, _spk(2), tgt_len=tgt_len)
    assert out["mel_after"].shape == (2, 40, 80)
    assert out["attns"][0].shape == (2, 40, 50)
    assert torch.all(out["mel_after"][1, 25:] == 0)
    # The short item gives the same result alone as when padded in a batch.
    alone = model(src[1:, :30], src_len[1:], _spk(2)[1:], tgt_len=tgt_len[1:])
    assert torch.allclose(alone["mel_after"][0], out["mel_after"][1, :25], atol=1e-4)


def test_predicted_length_used_without_target_length():
    model = _tiny()
    out = model(torch.randn(1, 60, 80), torch.tensor([60]), _spk())
    assert out["mel_after"].shape[1] == int(out["tgt_len"][0])


def test_film_conditioning():
    model = _tiny()
    src, sl, tl = torch.randn(1, 30, 80), torch.tensor([30]), torch.tensor([30])
    # Zero-initialised FiLM: speaker has no effect until trained.
    a = model(src, sl, _spk(1, 0), tgt_len=tl)["mel_after"]
    b = model(src, sl, _spk(1, 1), tgt_len=tl)["mel_after"]
    assert torch.allclose(a, b)
    for m in model.modules():
        if m.__class__.__name__ == "FiLM":
            torch.nn.init.normal_(m.proj.weight, std=0.1)
    a = model(src, sl, _spk(1, 0), tgt_len=tl)["mel_after"]
    b = model(src, sl, _spk(1, 1), tgt_len=tl)["mel_after"]
    assert not torch.allclose(a, b)
    # The ablation switch ignores the speaker entirely.
    off = _tiny(use_film=False)
    for m in off.modules():
        if m.__class__.__name__ == "FiLM":
            torch.nn.init.normal_(m.proj.weight, std=0.1)
    a = off(src, sl, _spk(1, 0), tgt_len=tl)["mel_after"]
    b = off(src, sl, _spk(1, 1), tgt_len=tl)["mel_after"]
    assert torch.allclose(a, b)


def test_guided_attention_prefers_diagonal():
    t_out, t_in = 20, 30
    diag = torch.zeros(1, t_out, t_in)
    anti = torch.zeros(1, t_out, t_in)
    for t in range(t_out):
        n = round(t * (t_in - 1) / (t_out - 1))
        diag[0, t, n] = 1.0
        anti[0, t, t_in - 1 - n] = 1.0
    sl, tl = torch.tensor([t_in]), torch.tensor([t_out])
    assert guided_attention_loss(diag, sl, tl) < 0.01
    assert guided_attention_loss(anti, sl, tl) > 0.5


def test_restore_returns_raw_log_mel_above_floor():
    model = _tiny()
    mel = torch.full((80, 40), -5.0)
    out = model.restore(mel, _spk()[0])
    assert out.shape[0] == 80 and out.shape[1] >= 1
    assert float(out.min()) >= LOG_MEL_FLOOR


def _stretch(x: torch.Tensor, ratio: float) -> torch.Tensor:
    """[T, 80] -> [round(T * ratio), 80] by linear interpolation in time."""
    n = max(2, round(x.shape[0] * ratio))
    return F.interpolate(x.T[None], size=n, mode="linear", align_corners=True)[0].T


def test_learns_a_time_stretch_mapping():
    """Target = source sped up by 0.8x: needs a length change and diagonal alignment."""
    torch.manual_seed(0)
    model = RestorationNet(RestorationConfig(**TINY)).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(0)
    srcs = [
        F.avg_pool1d(torch.randn(1, 80, n + 4, generator=g), 5, 1)[0].T * 2
        for n in (40, 48, 56, 64)
    ]
    tgts = [_stretch(s, 0.8) for s in srcs]
    batch = collate([(s, t, _spk()[0]) for s, t in zip(srcs, tgts, strict=True)])
    losses = []
    for _ in range(150):
        out = model(
            batch["src"], batch["src_len"], batch["spk"], tgt_len=batch["tgt_len"]
        )
        loss, parts = restoration_loss(
            out, batch["tgt"], batch["src_len"], batch["tgt_len"]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(parts["l1_after"])
    assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])
    model.eval()
    with torch.no_grad():
        out = model(batch["src"], batch["src_len"], batch["spk"])
    ratio = (out["tgt_len"].float() / batch["src_len"].float()).mean().item()
    assert abs(ratio - 0.8) < 0.1, ratio


def _write_fake_corpus(root):
    """Two speakers x 3 utterances of harmonic 'speech'; targets are 0.8x shorter."""
    rng = np.random.default_rng(0)
    rows = []
    for spk, f0, split in (("S1", 120.0, "train"), ("S2", 210.0, "val")):
        for k in range(3):
            dur = 0.8 + 0.2 * k
            for kind, d in (("dys", dur), ("vc", 0.8 * dur)):
                t = np.arange(int(16000 * d)) / 16000
                x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 20))
                x = 0.1 * x / np.abs(x).max() + 1e-3 * rng.standard_normal(len(t))
                path = root / spk / f"{spk}_{k}_{kind}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, x.astype(np.float32), 16000)
            rows.append(
                {
                    "global_speaker_id": spk,
                    "split": split,
                    "dysarthric_wav_path": str(root / spk / f"{spk}_{k}_dys.wav"),
                    "clean_target_wav_path": str(root / spk / f"{spk}_{k}_vc.wav"),
                    "secs_score": 0.5,
                }
            )
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def _fake_embed(audio: np.ndarray) -> np.ndarray:
    v = np.ones(192, dtype=np.float32) * float(
        np.abs(np.fft.rfft(audio)).argmax() % 7 + 1
    )
    v[:96] *= -1
    return v / np.linalg.norm(v)


def test_cache_train_and_restore_end_to_end(tmp_path):
    manifest = _write_fake_corpus(tmp_path / "corpus")
    cache = tmp_path / "cache"
    index_path = prepare_cache(manifest, cache, embed_fn=_fake_embed, preprocess=False)
    index = pd.read_csv(index_path)
    assert len(index) == 6
    assert (index["tgt_frames"] < index["src_frames"]).all()

    ds = ParallelMelDataset(cache, "train")
    src, tgt, spk = ds[0]
    assert src.shape[1] == 80 and tgt.shape[1] == 80 and spk.shape == (192,)
    assert abs(float(torch.linalg.norm(spk)) - 1.0) < 1e-4

    args: argparse.Namespace = build_parser().parse_args(
        [
            "--cache-dir",
            str(cache),
            "--out-dir",
            str(tmp_path / "ckpt"),
            "--epochs",
            "2",
            "--batch-frames",
            "400",
            "--warmup",
            "2",
            "--d-model",
            "64",
            "--enc-layers",
            "1",
            "--dec-layers",
            "1",
            "--device",
            "cpu",
        ]
    )
    best = train(args)
    assert best.exists()
    assert (tmp_path / "ckpt" / "log.csv").exists()

    model = load_model(best)
    assert torch.allclose(model.mel_mean, torch.from_numpy(ds.mean))
    restorer = ConformerRestorer.from_model(model)
    mel = np.full((80, 50), -6.0, dtype=np.float32)
    out = restorer.restore(mel, spk.numpy())
    assert out.dtype == np.float32 and out.shape[0] == 80

    # Resume continues from the last checkpoint instead of restarting.
    args.resume = True
    args.epochs = 3
    train(args)
    log = pd.read_csv(tmp_path / "ckpt" / "log.csv")
    assert list(log["epoch"]) == [0, 1, 2]


def test_restorer_runs_in_the_pipeline(tmp_path):
    from pipeline.orchestrator import SpeechEnhancementPipeline

    restorer = ConformerRestorer.from_model(_tiny())
    pipe = SpeechEnhancementPipeline(restorer=restorer)
    t = np.arange(16000) / 16000
    audio = (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    res = pipe.run(audio)
    assert res.enhanced_mel.shape[0] == 80
    assert len(res.enhanced_audio) > 0
    assert "restore" in res.timings_ms


def test_resolve_data_path_reroots_foreign_paths(tmp_path):
    target = tmp_path / "vits_targets" / "vc_wav" / "torgo_F01" / "a_vc.wav"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    foreign = (
        r"D:\Work\Projects\Major Project\data\vits_targets\vc_wav\torgo_F01\a_vc.wav"
    )
    assert resolve_data_path(foreign, tmp_path) == target
    assert resolve_data_path(target, tmp_path / "elsewhere") == target


def test_target_is_trimmed_at_the_control_speech_region():
    from restoration.data import _trim_target

    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(sr) / sr
    word = 0.3 * np.sin(2 * np.pi * 200 * t[: sr // 2])
    control = np.concatenate([np.zeros(sr), word, np.zeros(sr)])
    control += 1e-4 * rng.standard_normal(len(control))
    # Target: same timing, but the "silence" is loud babble (FreeVC artefacts).
    target = control + 0.02 * rng.standard_normal(len(control))
    out = _trim_target(target.astype(np.float32), control.astype(np.float32))
    assert 0.5 * sr <= len(out) <= 0.8 * sr  # word + 2 x 0.1 s margin + framing


def test_heldout_prompts_are_stable_and_text_based():
    from restoration.data import is_heldout_prompt

    prompts = [f"prompt number {k}" for k in range(2000)]
    held = [is_heldout_prompt(p) for p in prompts]
    assert 0.08 < np.mean(held) < 0.16
    # Same text -> same side, whatever the casing or spacing.
    assert held == [is_heldout_prompt(f"  {p.upper()} ") for p in prompts]


def test_real_pairs_use_the_target_speakers_voiceprint(tmp_path):
    """`target_speaker_id` conditions on the target voice; source Mels can be reused."""
    manifest = _write_fake_corpus(tmp_path / "corpus")
    df = pd.read_csv(manifest)
    df["target_speaker_id"] = "healthy"
    df["transcription"] = [f"w{k}" for k in range(len(df))]
    df.to_csv(manifest, index=False)
    seen = []

    def embed(audio):
        seen.append(len(audio))
        return _fake_embed(audio)

    first = tmp_path / "a"
    index = pd.read_csv(
        prepare_cache(manifest, first, embed, preprocess=False, holdout_fraction=0.5)
    )
    assert set(index["speaker"]) == {"healthy"}
    assert np.load(first / "speakers.npz").files == ["healthy"]
    # Targets are 0.8x the sources, so every embedded clip is a target.
    assert max(seen) <= 0.8 * 1.2 * 16000 + 1

    with np.load(first / "mels" / f"{index['uid'][0]}.npz") as z:
        src = z["src"]
    again = tmp_path / "b"
    prepare_cache(manifest, again, embed, reuse_src_from=first)
    with np.load(again / "mels" / f"{index['uid'][0]}.npz") as z:
        assert np.array_equal(z["src"], src)
