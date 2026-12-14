"""LSGAN adversarial losses and feature-matching loss for HiFi-GAN."""

from __future__ import annotations

import torch


def feature_loss(fmap_r, fmap_g) -> torch.Tensor:
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g, strict=True):
        for rl, gl in zip(dr, dg, strict=True):
            loss = loss + torch.mean(torch.abs(rl - gl))
    return loss * 2


def discriminator_loss(real_outs, fake_outs) -> torch.Tensor:
    loss = 0
    for dr, dg in zip(real_outs, fake_outs, strict=True):
        loss = loss + torch.mean((1 - dr) ** 2) + torch.mean(dg**2)
    return loss


def generator_loss(fake_outs) -> torch.Tensor:
    loss = 0
    for dg in fake_outs:
        loss = loss + torch.mean((1 - dg) ** 2)
    return loss
