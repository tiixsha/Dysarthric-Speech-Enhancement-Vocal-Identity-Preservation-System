"""Training losses for the restoration network."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from restoration.model import lengths_to_mask


def masked_l1(pred: Tensor, target: Tensor, tgt_len: Tensor) -> Tensor:
    """Mean L1 over valid frames of [B, T, 80] tensors."""
    mask = lengths_to_mask(tgt_len, pred.shape[1]).unsqueeze(-1).to(pred.dtype)
    return (torch.abs(pred - target) * mask).sum() / (mask.sum() * pred.shape[-1])


def guided_attention_loss(
    attn: Tensor, src_len: Tensor, tgt_len: Tensor, sigma: float = 0.2
) -> Tensor:
    """Penalise attention far from the diagonal (Tachibana et al., 2018).

    attn: [B, T_out, T_in]. W[t, n] = 1 - exp(-(n/N - t/T)^2 / (2 sigma^2)).
    """
    b, t_out, t_in = attn.shape
    t = torch.arange(t_out, device=attn.device, dtype=torch.float32)[None, :, None]
    n = torch.arange(t_in, device=attn.device, dtype=torch.float32)[None, None, :]
    tl = tgt_len.float()[:, None, None]
    sl = src_len.float()[:, None, None]
    w = 1.0 - torch.exp(-((n / sl - t / tl) ** 2) / (2.0 * sigma**2))
    mask = (
        lengths_to_mask(tgt_len, t_out)[:, :, None]
        & lengths_to_mask(src_len, t_in)[:, None, :]
    ).to(attn.dtype)
    return (attn * w * mask).sum() / mask[:, :, 0].sum()


def restoration_loss(
    out: dict,
    tgt: Tensor,
    src_len: Tensor,
    tgt_len: Tensor,
    guide_weight: float = 1.0,
    length_weight: float = 0.1,
) -> tuple[Tensor, dict[str, float]]:
    """Total loss and its parts. `tgt` is the normalised target [B, T_out, 80]."""
    l_before = masked_l1(out["mel_before"], tgt, tgt_len)
    l_after = masked_l1(out["mel_after"], tgt, tgt_len)
    l_guide = torch.stack(
        [guided_attention_loss(a, src_len, tgt_len) for a in out["attns"]]
    ).mean()
    true_ratio = torch.log(tgt_len.float() / src_len.float())
    l_len = F.mse_loss(out["log_ratio"], true_ratio)
    total = l_before + l_after + guide_weight * l_guide + length_weight * l_len
    parts = {
        "l1_before": float(l_before.detach()),
        "l1_after": float(l_after.detach()),
        "guide": float(l_guide.detach()),
        "length": float(l_len.detach()),
        "total": float(total.detach()),
    }
    return total, parts
