"""Speaker-conditioned Conformer restoration network (Step 6).

Maps a dysarthric log-Mel [80, T_in] plus a 192-dim ECAPA embedding to a clean
log-Mel [80, T_out] in the shared HiFi-GAN format (`common.mel`). T_out differs
from T_in, so the model is non-autoregressive with a learned length:

    log-Mel --Linear--> Conformer encoder (FiLM from the embedding in every block)
            --> length predictor: log(T_out / T_in)
    position queries for T_out frames --> decoder (self-attn, cross-attn to the
            encoder, FFN; FiLM in every block) --> Linear --> mel  --> postnet

Cross-attention is pushed towards a monotonic, roughly diagonal alignment with
the guided-attention loss (Tachibana et al., 2018); see `restoration.losses`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from common.mel import MEL_CONFIG

LOG_MEL_FLOOR = math.log(MEL_CONFIG.min_clamp)


@dataclass
class RestorationConfig:
    n_mels: int = MEL_CONFIG.n_mels
    spk_dim: int = 192
    d_model: int = 256
    n_heads: int = 4
    enc_layers: int = 6
    dec_layers: int = 4
    ff_mult: int = 4
    conv_kernel: int = 31
    postnet_layers: int = 5
    postnet_channels: int = 256
    dropout: float = 0.1
    use_film: bool = True  # ablation switch: False = no speaker conditioning

    def to_dict(self) -> dict:
        return asdict(self)


def sinusoid(positions: Tensor, dim: int) -> Tensor:
    """positions [..., T] (float) -> [..., T, dim] sinusoidal encoding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=positions.device, dtype=torch.float32)
        / half
    )
    angles = positions.float().unsqueeze(-1) * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def lengths_to_mask(lengths: Tensor, max_len: int | None = None) -> Tensor:
    """[B] lengths -> [B, T] bool mask, True on *valid* frames."""
    max_len = int(max_len if max_len is not None else lengths.max().item())
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class FiLM(nn.Module):
    """x * (1 + gamma(e)) + beta(e). Zero-initialised, so it starts as identity."""

    def __init__(self, spk_dim: int, d_model: int, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        self.proj = nn.Linear(spk_dim, 2 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, spk: Tensor) -> Tensor:
        if not self.enabled:
            return x
        gamma, beta = self.proj(spk).unsqueeze(1).chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d * mult, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ChannelNorm(nn.LayerNorm):
    """LayerNorm over channels of a [B, C, T] tensor: per frame, so padding-safe."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class ConvModule(nn.Module):
    """Conformer convolution module; padded frames are zeroed before the conv."""

    def __init__(self, d: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.norm2 = ChannelNorm(d)  # not BatchNorm/GroupNorm: those mix in padding
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        y = self.norm(x).masked_fill(~valid.unsqueeze(-1), 0.0).transpose(1, 2)
        y = F.glu(self.pw1(y), dim=1)
        y = y.masked_fill(~valid.unsqueeze(1), 0.0)
        y = self.pw2(F.silu(self.norm2(self.dw(y))))
        return self.drop(y.transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, cfg: RestorationConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.ff1 = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(
            d, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.conv = ConvModule(d, cfg.conv_kernel, cfg.dropout)
        self.ff2 = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.out_norm = nn.LayerNorm(d)
        self.film = FiLM(cfg.spk_dim, d, cfg.use_film)

    def forward(self, x: Tensor, valid: Tensor, spk: Tensor) -> Tensor:
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        h, _ = self.attn(h, h, h, key_padding_mask=~valid, need_weights=False)
        x = x + self.attn_drop(h)
        x = x + self.conv(x, valid)
        x = x + 0.5 * self.ff2(x)
        return self.film(self.out_norm(x), spk)


class DecoderBlock(nn.Module):
    """Pre-norm self-attn -> cross-attn (weights returned) -> FFN, then FiLM."""

    def __init__(self, cfg: RestorationConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.self_norm = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(
            d, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(
            d, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.ff = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)
        self.film = FiLM(cfg.spk_dim, d, cfg.use_film)

    def forward(
        self,
        q: Tensor,
        q_valid: Tensor,
        memory: Tensor,
        mem_valid: Tensor,
        spk: Tensor,
    ) -> tuple[Tensor, Tensor]:
        h = self.self_norm(q)
        h, _ = self.self_attn(h, h, h, key_padding_mask=~q_valid, need_weights=False)
        q = q + self.drop(h)
        h, w = self.cross_attn(
            self.cross_norm(q),
            memory,
            memory,
            key_padding_mask=~mem_valid,
            need_weights=True,
            average_attn_weights=True,
        )
        q = q + self.drop(h)
        q = q + self.ff(q)
        return self.film(q, spk), w


class Postnet(nn.Module):
    """Tacotron-2 style residual conv postnet (padded frames re-zeroed per layer)."""

    def __init__(self, n_mels: int, ch: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(layers):
            c_in = n_mels if i == 0 else ch
            c_out = n_mels if i == layers - 1 else ch
            self.convs.append(nn.Conv1d(c_in, c_out, 5, padding=2))
            self.norms.append(ChannelNorm(c_out))
        self.drop = nn.Dropout(dropout)

    def forward(self, mel: Tensor, valid: Tensor) -> Tensor:  # [B, T, 80], [B, T]
        keep = valid.unsqueeze(1)
        x = mel.transpose(1, 2)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            x = norm(conv(x.masked_fill(~keep, 0.0)))
            if i < len(self.convs) - 1:
                x = torch.tanh(x)
            x = self.drop(x)
        return x.masked_fill(~keep, 0.0).transpose(1, 2)


class RestorationNet(nn.Module):
    """Dysarthric log-Mel + speaker embedding -> restored log-Mel.

    Works on *normalised* Mels (per-bin mean/std buffers, set from training data
    via `set_mel_stats`). `forward` takes and returns normalised [B, T, 80];
    `restore` takes and returns raw log-Mel [80, T] like `common.mel`.
    """

    def __init__(self, cfg: RestorationConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or RestorationConfig()
        d = cfg.d_model
        self.register_buffer("mel_mean", torch.zeros(cfg.n_mels))
        self.register_buffer("mel_std", torch.ones(cfg.n_mels))

        self.in_proj = nn.Sequential(
            nn.Linear(cfg.n_mels, d), nn.LayerNorm(d), nn.Dropout(cfg.dropout)
        )
        self.encoder = nn.ModuleList(ConformerBlock(cfg) for _ in range(cfg.enc_layers))

        self.len_head = nn.Sequential(
            nn.Linear(d + cfg.spk_dim, d), nn.SiLU(), nn.Linear(d, 1)
        )

        # Queries know both the absolute frame index and the relative position
        # i / T_out; the relative one is what lines up with the input diagonally.
        self.query_proj = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.mem_pos_proj = nn.Linear(d, d)
        self.decoder = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.dec_layers))
        self.out_norm = nn.LayerNorm(d)
        self.mel_out = nn.Linear(d, cfg.n_mels)
        self.postnet = Postnet(
            cfg.n_mels, cfg.postnet_channels, cfg.postnet_layers, cfg.dropout
        )

    # ------------------------------------------------------------------ stats
    def set_mel_stats(self, mean: Tensor, std: Tensor) -> None:
        self.mel_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.mel_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def normalize(self, mel: Tensor) -> Tensor:  # [..., 80]
        return (mel - self.mel_mean) / self.mel_std

    def denormalize(self, mel: Tensor) -> Tensor:
        return mel * self.mel_std + self.mel_mean

    # ------------------------------------------------------------------ parts
    def _relative_positions(self, lengths: Tensor, max_len: int) -> Tensor:
        """[B, T] positions rescaled so the last valid frame maps to 1000."""
        idx = torch.arange(max_len, device=lengths.device, dtype=torch.float32)
        return idx[None, :] / (lengths[:, None].float() - 1).clamp_min(1) * 1000.0

    def encode(
        self, src: Tensor, src_len: Tensor, spk: Tensor
    ) -> tuple[Tensor, Tensor]:
        valid = lengths_to_mask(src_len, src.shape[1])
        d = self.cfg.d_model
        x = self.in_proj(src)
        x = x + sinusoid(torch.arange(src.shape[1], device=src.device), d)[None]
        for block in self.encoder:
            x = block(x, valid, spk)
        return x.masked_fill(~valid.unsqueeze(-1), 0.0), valid

    def predict_log_ratio(self, memory: Tensor, valid: Tensor, spk: Tensor) -> Tensor:
        pooled = (memory * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        return self.len_head(torch.cat([pooled, spk], dim=-1)).squeeze(-1)

    def decode(
        self,
        memory: Tensor,
        mem_valid: Tensor,
        src_len: Tensor,
        tgt_len: Tensor,
        spk: Tensor,
    ) -> tuple[Tensor, Tensor, list[Tensor]]:
        d = self.cfg.d_model
        t_out = int(tgt_len.max().item())
        q_valid = lengths_to_mask(tgt_len, t_out)
        abs_pos = sinusoid(torch.arange(t_out, device=memory.device), d)[None]
        abs_pos = abs_pos.expand(len(tgt_len), -1, -1)
        rel_q = sinusoid(self._relative_positions(tgt_len, t_out), d)
        q = self.query_proj(torch.cat([abs_pos, rel_q], dim=-1))
        rel_m = sinusoid(self._relative_positions(src_len, memory.shape[1]), d)
        memory = memory + self.mem_pos_proj(rel_m)

        attns = []
        for block in self.decoder:
            q, w = block(q, q_valid, memory, mem_valid, spk)
            attns.append(w)
        mask = q_valid.unsqueeze(-1)
        before = self.mel_out(self.out_norm(q)).masked_fill(~mask, 0.0)
        after = before + self.postnet(before, q_valid)
        return before, after, attns

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        src: Tensor,
        src_len: Tensor,
        spk: Tensor,
        tgt_len: Tensor | None = None,
    ) -> dict[str, Tensor | list[Tensor]]:
        """src [B, T_in, 80] normalised; tgt_len given in training (teacher lengths)."""
        memory, mem_valid = self.encode(src, src_len, spk)
        log_ratio = self.predict_log_ratio(memory, mem_valid, spk)
        if tgt_len is None:
            tgt_len = (src_len.float() * log_ratio.exp()).round().long().clamp_min(1)
        before, after, attns = self.decode(memory, mem_valid, src_len, tgt_len, spk)
        return {
            "mel_before": before,
            "mel_after": after,
            "attns": attns,
            "log_ratio": log_ratio,
            "tgt_len": tgt_len,
        }

    @torch.no_grad()
    def restore(self, log_mel: Tensor, spk: Tensor) -> Tensor:
        """Raw log-Mel [80, T_in] + [192] embedding -> raw log-Mel [80, T_out]."""
        src = self.normalize(log_mel.T.unsqueeze(0))
        src_len = torch.tensor([src.shape[1]], device=src.device)
        out = self.forward(src, src_len, spk.unsqueeze(0))
        mel = self.denormalize(out["mel_after"][0])
        return mel.clamp_min(LOG_MEL_FLOOR).T
