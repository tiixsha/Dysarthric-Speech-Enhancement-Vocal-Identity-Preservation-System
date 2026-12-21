"""Train the frame-level restorer on aligned pairs (see `restoration.frame_data`).

    python -m restoration.train_frame --caches <torgo> <uaspeech> --out-dir <dir>
    python -m restoration.train_frame ... --no-hubert      # Mel-only, as proposed

Every `--probe-every` epochs it vocodes held-out sentences from the first cache and
logs Whisper's WER. Val L1 alone is misleading: a blurred, unintelligible output
can have a low L1. `restoration_best.pt` is therefore the lowest-WER checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from common.config import PATHS
from evaluation.metrics import normalize_text, word_error_rate
from restoration.data import FrameBudgetSampler
from restoration.frame_data import AlignedDataset, collate_aligned, mel_stats
from restoration.frame_model import FrameRestorer, FrameRestorerConfig
from restoration.model import lengths_to_mask
from restoration.train import lr_at


def frame_loss(
    before: torch.Tensor, after: torch.Tensor, tgt: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """L1 on the Mel plus L1 on its frame-to-frame change (fights over-smoothing)."""
    m = lengths_to_mask(lengths, tgt.shape[1]).unsqueeze(-1).to(tgt.dtype)
    n = m.sum() * tgt.shape[-1]
    l1 = ((before - tgt).abs() * m).sum() / n + ((after - tgt).abs() * m).sum() / n
    change = (after.diff(dim=1) - tgt.diff(dim=1)).abs() * m[:, 1:]
    return l1 + change.sum() / n


class WerProbe:
    """Whisper WER (capped per clip) on a fixed set of held-out sentences."""

    def __init__(self, ds: AlignedDataset, n: int, device: str) -> None:
        from evaluation.metrics import WhisperASR
        from vocoder.hifigan import HiFiGANVocoder

        words = ds.index["text"].map(lambda t: len(normalize_text(t)))
        picks = ds.index[words >= 4].sample(frac=1.0, random_state=0)
        self.items = list(picks.index[:n])
        self.ds, self.device = ds, device
        self.vocoder = HiFiGANVocoder(pretrained_dir=PATHS.vocoder_pretrained_dir)
        self.asr = WhisperASR("openai/whisper-base.en", max_new_tokens=48)

    def wer(self, mel_fn) -> float:
        errors = total = 0.0
        for i in self.items:
            text = self.ds.index.at[i, "text"]
            n = len(normalize_text(text))
            hyp = self.asr.transcribe(self.vocoder.vocode(mel_fn(self.ds[i])))
            errors += min(n, word_error_rate(text, hyp) * n)
            total += n
        return errors / max(1.0, total)

    def model_wer(self, model: FrameRestorer) -> float:
        def run(item) -> np.ndarray:
            src, _tgt, hub, spk = (x.to(self.device) for x in item)
            use = model.cfg.use_hubert
            return model.restore(src.T, spk, hub if use else None).cpu().numpy()

        return self.wer(run)


def train(a: argparse.Namespace) -> Path:
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.startswith("cuda")
    torch.manual_seed(a.seed)
    sets = [AlignedDataset(c, "train") for c in a.caches]
    val_ds = AlignedDataset(a.caches[0], "val")
    lengths = [n for d in sets for n in d.lengths()]
    loader = DataLoader(
        ConcatDataset(sets),
        batch_sampler=FrameBudgetSampler(lengths, a.batch_frames, True, a.seed),
        collate_fn=collate_aligned,
        num_workers=a.workers,
        persistent_workers=a.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=FrameBudgetSampler(val_ds.lengths(), a.batch_frames, False),
        collate_fn=collate_aligned,
    )
    cfg = FrameRestorerConfig(
        dropout=a.dropout, use_film=not a.no_film, use_hubert=not a.no_hubert
    )
    model = FrameRestorer(cfg).to(device)
    model.set_stats(mel_stats(sets))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(enabled=amp)
    total = a.epochs * len(loader)
    print(f"{cfg} pairs={len(lengths)} batches={len(loader)} val={len(val_ds)}")

    probe = WerProbe(val_ds, a.probe_clips, device) if a.probe_clips else None
    if probe:
        print(f"probe WER: input {probe.wer(lambda x: x[0].T.numpy()):.3f}", end=" ")
        print(f"aligned target {probe.wer(lambda x: x[1].T.numpy()):.3f}", flush=True)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def forward(batch: dict) -> torch.Tensor:
        b = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.split(":")[0], enabled=amp):
            before, after = model(b["src"], b["lengths"], b["spk"], b["hubert"])
            tgt = model.normalize_target(b["tgt"])
            return frame_loss(before, after, tgt, b["lengths"])

    def save(path: Path, epoch: int, wer: float) -> None:
        torch.save(
            {
                "kind": "frame",
                "config": cfg.to_dict(),
                "model_state": model.state_dict(),
                "epoch": epoch,
                "probe_wer": wer,
            },
            path,
        )

    step, best, start = 0, float("inf"), time.time()
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "step", "train", "val", "probe_wer", "seconds"])
        for epoch in range(a.epochs):
            model.train()
            running = 0.0
            for batch in loader:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, a.lr, a.warmup, total)
                loss = forward(batch)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if torch.isfinite(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ):
                    scaler.step(opt)
                scaler.update()
                running += float(loss.detach())
                step += 1
            model.eval()
            with torch.no_grad():
                val = float(np.mean([float(forward(b)) for b in val_loader]))
            wer = float("nan")
            last = epoch == a.epochs - 1
            if probe and ((epoch + 1) % a.probe_every == 0 or last):
                wer = probe.model_wer(model)
            score = wer if probe else val
            row = [epoch, step, running / len(loader), val, wer, time.time() - start]
            log.writerow([round(x, 4) for x in row])
            f.flush()
            print(
                f"epoch {epoch} train {row[2]:.4f} val {val:.4f} wer {wer:.3f} ({row[5]:.0f}s)",
                flush=True,
            )
            save(out / "restoration_last.pt", epoch, wer)
            if score < best:
                best = score
                save(out / "restoration_best.pt", epoch, wer)
    return out / "restoration_best.pt"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the frame-level restorer")
    r = PATHS.restoration_dir
    p.add_argument(
        "--caches", type=Path, nargs="+", default=[r / "cache", r / "cache_uaspeech"]
    )
    p.add_argument("--out-dir", type=Path, default=r / "checkpoints")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-frames", type=int, default=6000)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--no-film", action="store_true")
    p.add_argument("--no-hubert", action="store_true")
    p.add_argument("--probe-every", type=int, default=3)
    p.add_argument("--probe-clips", type=int, default=48)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
