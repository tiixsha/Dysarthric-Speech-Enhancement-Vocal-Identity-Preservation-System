"""Train the restoration network on the cached parallel Mels.

    python -m restoration.train                      # defaults from PATHS
    python -m restoration.train --resume             # continue from last.pt
    python -m restoration.train --no-film            # ablation
    python -m restoration.train --enc-layers 8       # ablation

Writes `<out>/restoration_best.pt` (lowest val L1), `<out>/restoration_last.pt`
and `<out>/log.csv`. Sized for a 4 GB GPU: fp16 autocast, frame-budget batches.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from common.config import PATHS
from restoration.data import (
    FrameBudgetSampler,
    ParallelMelDataset,
    collate,
    load_stats,
)
from restoration.losses import restoration_loss
from restoration.model import RestorationConfig, RestorationNet


def lr_at(step: int, base_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: RestorationNet, loader: DataLoader, device: str, amp: bool) -> dict:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        b = _to(batch, device)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            out = model(b["src"], b["src_len"], b["spk"], tgt_len=b["tgt_len"])
            _, parts = restoration_loss(out, b["tgt"], b["src_len"], b["tgt_len"])
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    model.train()
    return {k: v / max(1, n) for k, v in sums.items()}


def save_checkpoint(path: Path, model, opt, scaler, step, epoch, best) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "scaler_state": scaler.state_dict(),
            "step": step,
            "epoch": epoch,
            "best_val": best,
        },
        path,
    )


def train(args: argparse.Namespace) -> Path:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.startswith("cuda") and not args.no_amp
    torch.manual_seed(args.seed)

    train_ds = ParallelMelDataset(args.cache_dir, "train", args.max_frames)
    val_ds = ParallelMelDataset(args.cache_dir, args.val_split, args.max_frames)
    if len(train_ds) == 0:
        raise SystemExit(f"No training pairs in {args.cache_dir}/index.csv")
    train_lengths = train_ds.lengths()
    if args.extra_cache:
        # Extra pairs share the main cache's normalisation; val stays unchanged.
        extra = ParallelMelDataset(
            args.extra_cache, "train", args.max_frames, stats_dir=args.cache_dir
        )
        train_lengths = train_lengths + extra.lengths()
        train_ds = ConcatDataset([train_ds, extra])
    train_loader = DataLoader(
        train_ds,
        batch_sampler=FrameBudgetSampler(
            train_lengths, args.batch_frames, True, args.seed
        ),
        collate_fn=collate,
        num_workers=args.workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=FrameBudgetSampler(val_ds.lengths(), args.batch_frames, False),
        collate_fn=collate,
        num_workers=args.workers,
    )

    cfg = RestorationConfig(
        d_model=args.d_model,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        use_film=not args.no_film,
        dropout=args.dropout,
    )
    model = RestorationNet(cfg).to(device)
    mean, std = load_stats(args.cache_dir)
    model.set_mel_stats(torch.from_numpy(mean), torch.from_numpy(std))
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])  # brings its Mel stats along
        if not torch.allclose(model.mel_mean.cpu(), torch.from_numpy(mean), atol=1e-4):
            raise SystemExit("--init-from was trained with other Mel statistics")
        print(f"Initialised from {args.init_from}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(enabled=amp)

    out_dir = Path(args.out_dir)
    last_path = out_dir / "restoration_last.pt"
    best_path = out_dir / "restoration_best.pt"
    step, start_epoch, best = 0, 0, float("inf")
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["opt_state"])
        scaler.load_state_dict(ck["scaler_state"])
        step, start_epoch, best = ck["step"], ck["epoch"] + 1, ck["best_val"]
        print(f"Resumed at epoch {start_epoch}, step {step}, best val {best:.4f}")

    total_steps = args.epochs * len(train_loader)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"device={device} amp={amp} params={n_params:.2f}M "
        f"train={len(train_ds)} ({len(train_loader)} batches) val={len(val_ds)}"
    )
    log_path = out_dir / "log.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists() or not args.resume

    with open(log_path, "w" if new_log else "a", newline="") as f:
        writer = csv.writer(f)
        if new_log:
            writer.writerow(
                [
                    "epoch",
                    "step",
                    "train_total",
                    "val_l1_after",
                    "val_guide",
                    "val_length",
                    "epoch_seconds",
                ]
            )
        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            running = 0.0
            for batch in train_loader:
                b = _to(batch, device)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, args.lr, args.warmup, total_steps)
                guide_w = args.guide_weight * max(
                    0.1, 1.0 - step / max(1, args.guide_decay_steps)
                )
                with torch.autocast(device_type=device.split(":")[0], enabled=amp):
                    out = model(b["src"], b["src_len"], b["spk"], tgt_len=b["tgt_len"])
                    loss, parts = restoration_loss(
                        out, b["tgt"], b["src_len"], b["tgt_len"], guide_weight=guide_w
                    )
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(grad):
                    scaler.step(opt)
                scaler.update()
                running += parts["total"]
                step += 1
                if args.max_steps and step >= args.max_steps:
                    break

            val = evaluate(model, val_loader, device, amp) if len(val_ds) else {}
            train_avg = running / max(1, len(train_loader))
            score = val.get("l1_after", train_avg)
            writer.writerow(
                [
                    epoch,
                    step,
                    f"{train_avg:.4f}",
                    f"{val.get('l1_after', float('nan')):.4f}",
                    f"{val.get('guide', float('nan')):.4f}",
                    f"{val.get('length', float('nan')):.4f}",
                    f"{time.time() - t0:.0f}",
                ]
            )
            f.flush()
            print(
                f"epoch {epoch} step {step} train {train_avg:.4f} "
                f"val_l1 {val.get('l1_after', float('nan')):.4f} "
                f"val_guide {val.get('guide', float('nan')):.4f} ({time.time() - t0:.0f}s)"
            )
            save_checkpoint(
                last_path, model, opt, scaler, step, epoch, min(best, score)
            )
            if score < best:
                best = score
                save_checkpoint(best_path, model, opt, scaler, step, epoch, best)
            if args.max_steps and step >= args.max_steps:
                break
    return best_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the restoration network")
    p.add_argument("--cache-dir", type=Path, default=PATHS.restoration_cache_dir)
    p.add_argument(
        "--out-dir", type=Path, default=PATHS.restoration_checkpoint_path.parent
    )
    p.add_argument("--val-split", default="val")
    p.add_argument("--extra-cache", type=Path, default=None, help="more train pairs")
    p.add_argument("--init-from", type=Path, default=None, help="start from weights")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    p.add_argument(
        "--batch-frames", type=int, default=6000, help="padded src frames per batch"
    )
    p.add_argument("--max-frames", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--guide-weight", type=float, default=1.0)
    p.add_argument("--guide-decay-steps", type=int, default=20000)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--enc-layers", type=int, default=6)
    p.add_argument("--dec-layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-film", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    return p


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
