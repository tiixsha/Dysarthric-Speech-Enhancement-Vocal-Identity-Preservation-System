"""Frame-level speaker-conditioned Conformer restorer (Step 6, second design).

The first design (`model.RestorationNet`) predicted the output length and aligned
with position-only cross-attention. It produced an unintelligible blur (WER ~100%
even on training prompts), because dysarthric timing is not a uniform stretch.

Here targets are aligned to the source beforehand (`restoration.align`), so the
network keeps the source timing and needs no attention across sequences:

    norm(log-Mel) [+ HuBERT states] -> Conformer blocks, FiLM(voiceprint) each
        -> correction added to norm(log-Mel) -> postnet -> clean log-Mel

The output layer starts at zero: an untrained model returns its input (re-equalised
to the targets' average spectrum), so speech that is already clear starts clear.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from restoration.model import (
    LOG_MEL_FLOOR,
    ConformerBlock,
    Postnet,
    RestorationConfig,
    lengths_to_mask,
    sinusoid,
)


@dataclass
class FrameRestorerConfig:
    d_model: int = 256
    layers: int = 6
    dropout: float = 0.1
    use_film: bool = True
    use_hubert: bool = True
    hubert_dim: int = 768

    def to_dict(self) -> dict:
        return asdict(self)


class FrameRestorer(nn.Module):
    def __init__(self, cfg: FrameRestorerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or FrameRestorerConfig()
        block = RestorationConfig(
            d_model=cfg.d_model, dropout=cfg.dropout, use_film=cfg.use_film
        )
        for name, value in (("mean", 0.0), ("std", 1.0)):
            for side in ("src", "tgt"):
                self.register_buffer(f"{side}_{name}", torch.full((80,), value))
        self.mel_in = nn.Linear(80, cfg.d_model)
        if cfg.use_hubert:
            self.hubert_in = nn.Sequential(
                nn.LayerNorm(cfg.hubert_dim), nn.Linear(cfg.hubert_dim, cfg.d_model)
            )
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(ConformerBlock(block) for _ in range(cfg.layers))
        self.out = nn.Linear(cfg.d_model, 80)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # L1 training flattens the Mel over time; `calibrate_detail` measures how
        # much on training data and stores a per-bin gain. Not a weight: ones = off.
        self.register_buffer("detail_gain", torch.ones(80), persistent=False)
        self.postnet = Postnet(80, 256, 5, cfg.dropout)
        nn.init.zeros_(self.postnet.norms[-1].weight)

    def set_stats(self, stats: dict[str, Tensor]) -> None:
        for name, value in stats.items():
            getattr(self, name).copy_(value)

    def forward(
        self, src: Tensor, lengths: Tensor, spk: Tensor, hubert: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Raw log-Mel [B, T, 80] -> normalised targets (before, after postnet)."""
        valid = lengths_to_mask(lengths, src.shape[1])
        mel = (src - self.src_mean) / self.src_std
        x = self.mel_in(mel)
        if self.cfg.use_hubert:
            if hubert is None:
                raise ValueError("This checkpoint needs HuBERT features")
            x = x + self.hubert_in(hubert)
        pos = torch.arange(src.shape[1], device=src.device)
        x = self.drop(x + sinusoid(pos, self.cfg.d_model)[None])
        for block in self.blocks:
            x = block(x, valid, spk)
        before = (mel + self.out(x)).masked_fill(~valid.unsqueeze(-1), 0.0)
        return before, before + self.postnet(before, valid)

    def normalize_target(self, tgt: Tensor) -> Tensor:
        return (tgt - self.tgt_mean) / self.tgt_std

    @torch.no_grad()
    def restore(
        self, log_mel: Tensor, spk: Tensor, hubert: Tensor | None = None
    ) -> Tensor:
        """Raw log-Mel [80, T] -> raw log-Mel [80, T]."""
        src = log_mel.T[None]
        lengths = torch.tensor([src.shape[1]], device=src.device)
        _, after = self.forward(
            src, lengths, spk[None], None if hubert is None else hubert[None]
        )
        mean = after[0].mean(0, keepdim=True)
        mel = mean + (after[0] - mean) * self.detail_gain
        mel = mel * self.tgt_std + self.tgt_mean
        return mel.clamp_min(LOG_MEL_FLOOR).T


@torch.no_grad()
def calibrate_detail(model: FrameRestorer, dataset, clips: int = 200) -> Tensor:
    """Set `detail_gain` to the mean target/output spread ratio over training clips."""
    device = model.tgt_mean.device
    model.detail_gain.fill_(1.0)
    step = max(1, len(dataset) // clips)
    ratios = []
    for i in range(0, len(dataset), step):
        src, tgt, hub, spk = (x.to(device) for x in dataset[i])
        out = model.restore(src.T, spk, hub if model.cfg.use_hubert else None).T
        ratios.append(tgt.std(0) / out.std(0).clamp_min(1e-3))
    gain = torch.stack(ratios).median(0).values.clamp(1.0, 2.0)
    model.detail_gain.copy_(gain)
    return gain
