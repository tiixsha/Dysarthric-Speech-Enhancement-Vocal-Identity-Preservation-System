"""Train the speaker-conditioned HiFi-GAN.

Stage 1 (clean speech, ground-truth mels):
    python -m hifigan_vocoder.train --variant mobile
    python -m hifigan_vocoder.train --resume                      # continue after a crash

Stage 2 (after the Conformer exists; predicted mels -> clean wav):
    python -m hifigan_vocoder.train --fine-tune --init data/vocoder/checkpoints/generator_latest.pt \
        --out data/vocoder/checkpoints_ft

Everything defaults to the paths in ``common.config.PATHS``.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, replace
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.config import PATHS
from common.mel import MEL_CONFIG
from hifigan_vocoder.config import ModelConfig, TrainConfig
from hifigan_vocoder.dataset import VocoderDataset
from hifigan_vocoder.losses import discriminator_loss, feature_loss, generator_loss
from hifigan_vocoder.mel_torch import log_mel_torch
from hifigan_vocoder.models import (
    Generator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
)


def _save_generator(path: Path, gen: Generator, cfg: ModelConfig, step: int) -> None:
    torch.save(
        {"generator": gen.state_dict(), "model_cfg": cfg.to_dict(), "step": step}, path
    )


@torch.no_grad()
def validate(gen, loader, device, out_dir: Path, step: int, max_items: int = 50):
    gen.eval()
    total, n = 0.0, 0
    for mel, y, emb in loader:
        mel, y, emb = mel.to(device), y.to(device), emb.to(device)
        y_g = gen(mel, emb)
        m = min(y_g.shape[-1], y.shape[-1])
        mel_t = log_mel_torch(y.squeeze(1)[..., :m])
        mel_g = log_mel_torch(y_g.squeeze(1)[..., :m])
        total += F.l1_loss(mel_g, mel_t).item()
        if n == 0:
            samples = out_dir / "samples"
            samples.mkdir(parents=True, exist_ok=True)
            sf.write(
                str(samples / f"step{step:07d}_pred.wav"),
                y_g[0, 0].cpu().numpy(),
                MEL_CONFIG.sample_rate,
            )
            sf.write(
                str(samples / f"step{step:07d}_target.wav"),
                y[0, 0].cpu().numpy(),
                MEL_CONFIG.sample_rate,
            )
        n += 1
        if n >= max_items:
            break
    gen.train()
    return total / max(n, 1)


def train(
    data_dir: Path,
    out_dir: Path,
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    device: torch.device,
    resume: bool = False,
    init: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    gen = Generator(model_cfg).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    betas = (cfg.adam_b1, cfg.adam_b2)
    opt_g = torch.optim.AdamW(gen.parameters(), cfg.learning_rate, betas=betas)
    opt_d = torch.optim.AdamW(
        [*mpd.parameters(), *msd.parameters()], cfg.learning_rate, betas=betas
    )
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, cfg.lr_decay)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, cfg.lr_decay)

    step = 0
    state_path = out_dir / "train_state.pt"
    if resume and state_path.exists():
        s = torch.load(state_path, map_location=device, weights_only=False)
        gen.load_state_dict(s["generator"])
        mpd.load_state_dict(s["mpd"])
        msd.load_state_dict(s["msd"])
        opt_g.load_state_dict(s["opt_g"])
        opt_d.load_state_dict(s["opt_d"])
        sch_g.load_state_dict(s["sch_g"])
        sch_d.load_state_dict(s["sch_d"])
        step = s["step"]
        print(f"Resumed from step {step}")
    elif init is not None:
        gen.load_state_dict(
            torch.load(init, map_location=device, weights_only=False)["generator"]
        )
        print(f"Initialised generator from {init}")

    n_params = sum(p.numel() for p in gen.parameters())
    print(f"Generator: {n_params / 1e6:.2f} M params | device: {device}")

    train_ds = VocoderDataset(data_dir, "train", cfg.segment_size, cfg.fine_tune)
    val_ds = VocoderDataset(data_dir, "val", None, cfg.fine_tune)
    loader = DataLoader(
        train_ds,
        cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    log_file = out_dir / "train_log.csv"
    new_log = not log_file.exists()
    log_fh = open(log_file, "a", newline="", encoding="utf-8")  # noqa: SIM115
    log = csv.writer(log_fh)
    if new_log:
        log.writerow(
            ["step", "loss_d", "loss_g", "mel_l1_x45", "fm", "adv", "val_mel_l1"]
        )

    gen.train()
    mpd.train()
    msd.train()
    t_start = time.time()
    while step < cfg.max_steps:
        for mel, y, emb in loader:
            mel, y, emb = mel.to(device), y.to(device), emb.to(device)
            y_g = gen(mel, emb)
            m = min(y_g.shape[-1], y.shape[-1])
            y, y_g = y[..., :m], y_g[..., :m]

            # ---- discriminators
            opt_d.zero_grad()
            r, g, _, _ = mpd(y, y_g.detach())
            loss_d = discriminator_loss(r, g)
            r, g, _, _ = msd(y, y_g.detach())
            loss_d = loss_d + discriminator_loss(r, g)
            loss_d.backward()
            opt_d.step()

            # ---- generator
            opt_g.zero_grad()
            mel_t = log_mel_torch(y.squeeze(1))
            mel_g = log_mel_torch(y_g.squeeze(1))
            loss_mel = F.l1_loss(mel_g, mel_t) * cfg.lambda_mel
            _, g1, fr1, fg1 = mpd(y, y_g)
            _, g2, fr2, fg2 = msd(y, y_g)
            loss_fm = (feature_loss(fr1, fg1) + feature_loss(fr2, fg2)) * (
                cfg.lambda_fm / 2
            )
            loss_adv = generator_loss(g1) + generator_loss(g2)
            loss_g = loss_adv + loss_fm + loss_mel
            loss_g.backward()
            opt_g.step()
            step += 1

            val = ""
            if step % cfg.validation_interval == 0:
                val = validate(gen, val_loader, device, out_dir, step)
                print(f"  [val] step {step}: mel L1 = {val:.4f}")

            if step % cfg.log_interval == 0 or val != "":
                el = time.time() - t_start
                print(
                    f"step {step} | D {loss_d.item():.3f} | G {loss_g.item():.3f} | "
                    f"mel {loss_mel.item():.2f} | {el / 60:.1f} min"
                )
                log.writerow(
                    [
                        step,
                        f"{loss_d.item():.4f}",
                        f"{loss_g.item():.4f}",
                        f"{loss_mel.item():.4f}",
                        f"{loss_fm.item():.4f}",
                        f"{loss_adv.item():.4f}",
                        val if val == "" else f"{val:.4f}",
                    ]
                )
                log_fh.flush()

            if step % cfg.checkpoint_interval == 0 or step >= cfg.max_steps:
                torch.save(
                    {
                        "generator": gen.state_dict(),
                        "mpd": mpd.state_dict(),
                        "msd": msd.state_dict(),
                        "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(),
                        "sch_g": sch_g.state_dict(),
                        "sch_d": sch_d.state_dict(),
                        "step": step,
                        "model_cfg": model_cfg.to_dict(),
                    },
                    state_path,
                )
                _save_generator(out_dir / "generator_latest.pt", gen, model_cfg, step)
                print(f"  saved checkpoint at step {step}")

            if step >= cfg.max_steps:
                break
        sch_g.step()
        sch_d.step()
    log_fh.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train HiFi-GAN vocoder")
    ap.add_argument("--data-dir", type=Path, default=PATHS.vocoder_dir)
    ap.add_argument("--out", type=Path, default=PATHS.vocoder_checkpoints_dir)
    ap.add_argument("--variant", choices=["mobile", "v1"], default="mobile")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, default=None, help="generator to start from")
    ap.add_argument("--fine-tune", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = TrainConfig(fine_tune=args.fine_tune)
    overrides = {
        k: v
        for k, v in {
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "num_workers": args.num_workers,
        }.items()
        if v is not None
    }
    cfg = replace(cfg, **overrides)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print("Train config:", asdict(cfg))
    train(
        args.data_dir,
        args.out,
        ModelConfig.from_variant(args.variant),
        cfg,
        device,
        resume=args.resume,
        init=args.init,
    )


if __name__ == "__main__":
    main()
