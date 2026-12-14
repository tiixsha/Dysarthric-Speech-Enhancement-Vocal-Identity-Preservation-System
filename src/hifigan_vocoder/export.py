"""Export the trained generator to ONNX for the Flutter / TFLite app.

    pip install onnx onnxscript          # export-only extras, not in requirements.txt
    python -m hifigan_vocoder.export --out data/vocoder/checkpoints/hifigan.onnx

Weight-norm is folded first (needed by mobile runtimes). The mel-frame axis is
dynamic. Convert onward to TFLite (e.g. ``onnx2tf``) and validate against the
PyTorch output before trusting it: conversion and INT8 quantisation both change
the audio.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common.config import PATHS
from hifigan_vocoder.config import ModelConfig
from hifigan_vocoder.models import Generator


def main() -> None:
    ap = argparse.ArgumentParser(description="Export vocoder generator to ONNX")
    ap.add_argument("--checkpoint", type=Path, default=PATHS.vocoder_generator_path)
    ap.add_argument(
        "--out", type=Path, default=PATHS.vocoder_checkpoints_dir / "hifigan.onnx"
    )
    ap.add_argument("--frames", type=int, default=64, help="example input length")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    gen = Generator(cfg)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()
    gen.remove_weight_norm()

    mel = torch.randn(1, cfg.num_mels, args.frames)
    emb = torch.nn.functional.normalize(torch.randn(1, cfg.speaker_emb_dim), dim=-1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        gen,
        (mel, emb),
        str(args.out),
        input_names=["mel", "spk_emb"],
        output_names=["wav"],
        dynamic_axes={"mel": {2: "frames"}, "wav": {2: "samples"}},
        opset_version=17,
    )
    n = sum(p.numel() for p in gen.parameters())
    print(
        f"Saved {args.out} | {n / 1e6:.2f} M params "
        f"(~{n * 4 / 1e6:.1f} MB fp32, ~{n / 1e6:.1f} MB int8)"
    )


if __name__ == "__main__":
    main()
