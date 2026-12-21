"""Add the over-smoothing correction to a trained frame-level checkpoint.

python -m restoration.calibrate <in.pt> <out.pt>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common.config import PATHS
from restoration.frame_data import AlignedDataset
from restoration.frame_model import calibrate_detail
from restoration.inference import ConformerRestorer


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate the per-bin detail gain")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=PATHS.restoration_cache_dir)
    a = p.parse_args()
    model = ConformerRestorer(a.checkpoint).model
    gain = calibrate_detail(model, AlignedDataset(a.cache, "train"))
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    ck["detail_gain"] = gain.cpu()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(
        f"detail gain: mean {gain.mean():.2f}, range {gain.min():.2f}-{gain.max():.2f}"
    )


if __name__ == "__main__":
    main()
