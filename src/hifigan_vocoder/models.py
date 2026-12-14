"""HiFi-GAN (Kong et al., 2020) with FiLM speaker conditioning.

Generator:      Log-Mel (B, 80, T) + speaker embedding (B, 192) -> wav (B, 1, T * 256).
                The embedding is injected by FiLM in the input stem and in every
                residual block (Proposal Sec. 3.6.3 / 4.1.8).
Discriminators: Multi-Period (MPD) + Multi-Scale (MSD), unchanged from the paper.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import remove_weight_norm, spectral_norm, weight_norm

from hifigan_vocoder.config import ModelConfig

LRELU_SLOPE = 0.1


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size * dilation - dilation) // 2


def init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    if m.__class__.__name__.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


class FiLM(nn.Module):
    """y = (1 + gamma(e)) * x + beta(e). Zero-init => identity at the start."""

    def __init__(self, emb_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(emb_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(e).unsqueeze(-1).chunk(2, dim=1)
        return x * (1.0 + gamma) + beta


class ResBlock(nn.Module):
    """HiFi-GAN ResBlock1 followed by FiLM."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: tuple[int, ...],
        emb_dim: int,
    ) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=d,
                    padding=get_padding(kernel_size, d),
                )
            )
            for d in dilation
        )
        self.convs2 = nn.ModuleList(
            weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=get_padding(kernel_size, 1),
                )
            )
            for _ in dilation
        )
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)
        self.film = FiLM(emb_dim, channels)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2, strict=True):
            xt = c2(F.leaky_relu(c1(F.leaky_relu(x, LRELU_SLOPE)), LRELU_SLOPE))
            x = x + xt
        return self.film(x, e)

    def remove_weight_norm(self) -> None:
        for layer in [*self.convs1, *self.convs2]:
            remove_weight_norm(layer)


class Generator(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_kernels = len(cfg.resblock_kernel_sizes)
        ch0 = cfg.upsample_initial_channel

        self.conv_pre = weight_norm(nn.Conv1d(cfg.num_mels, ch0, 7, 1, padding=3))
        self.film_pre = FiLM(cfg.speaker_emb_dim, ch0)

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(
            zip(cfg.upsample_rates, cfg.upsample_kernel_sizes, strict=True)
        ):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        ch0 // (2**i), ch0 // (2 ** (i + 1)), k, u, padding=(k - u) // 2
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = ch0 // (2 ** (i + 1))
            for k, d in zip(
                cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes, strict=True
            ):
                self.resblocks.append(ResBlock(ch, k, d, cfg.speaker_emb_dim))

        ch = ch0 // (2 ** len(self.ups))
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, mel: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        x = self.film_pre(self.conv_pre(mel), spk_emb)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU_SLOPE))
            xs = None
            for j in range(self.num_kernels):
                y = self.resblocks[i * self.num_kernels + j](x, spk_emb)
                xs = y if xs is None else xs + y
            x = xs / self.num_kernels
        x = self.conv_post(F.leaky_relu(x))
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)
        for layer in self.ups:
            remove_weight_norm(layer)
        for block in self.resblocks:
            block.remove_weight_norm()


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3) -> None:
        super().__init__()
        self.period = period
        chans = [1, 32, 128, 512, 1024]
        convs = [
            weight_norm(
                nn.Conv2d(
                    chans[i],
                    chans[i + 1],
                    (kernel_size, 1),
                    (stride, 1),
                    padding=(get_padding(kernel_size, 1), 0),
                )
            )
            for i in range(4)
        ]
        convs.append(
            weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(2, 0)))
        )
        self.convs = nn.ModuleList(convs)
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            x = F.pad(x, (0, self.period - (t % self.period)), "reflect")
            t = x.shape[-1]
        x = x.view(b, c, t // self.period, self.period)
        for layer in self.convs:
            x = F.leaky_relu(layer(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(PeriodDiscriminator(p) for p in periods)

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        r, g, fr, fg = [], [], [], []
        for d in self.discriminators:
            yr, f1 = d(y)
            yg, f2 = d(y_hat)
            r.append(yr)
            g.append(yg)
            fr.append(f1)
            fg.append(f2)
        return r, g, fr, fg


class ScaleDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm: bool = False) -> None:
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm(nn.Conv1d(1, 128, 15, 1, padding=7)),
                norm(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20)),
                norm(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)),
                norm(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)),
                norm(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
                norm(nn.Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
                norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor):
        fmap = []
        for layer in self.convs:
            x = F.leaky_relu(layer(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(use_spectral_norm=True),
                ScaleDiscriminator(),
                ScaleDiscriminator(),
            ]
        )
        self.pools = nn.ModuleList(
            [nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)]
        )

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        r, g, fr, fg = [], [], [], []
        for i, d in enumerate(self.discriminators):
            if i > 0:
                y, y_hat = self.pools[i - 1](y), self.pools[i - 1](y_hat)
            yr, f1 = d(y)
            yg, f2 = d(y_hat)
            r.append(yr)
            g.append(yg)
            fr.append(f1)
            fg.append(f2)
        return r, g, fr, fg
