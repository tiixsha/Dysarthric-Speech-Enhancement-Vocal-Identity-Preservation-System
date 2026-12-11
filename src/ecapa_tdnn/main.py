"""CLI entry point for extracting a 192-dim ECAPA-TDNN speaker embedding."""

import argparse
from pathlib import Path

from common.audio import load_audio_16k
from common.config import PATHS
from common.speaker import ECAPASpeakerEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 192-dim ECAPA embedding")
    parser.add_argument("wav_path", type=Path, help="Path to input WAV file")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PATHS.ecapa_checkpoint_path,
    )
    args = parser.parse_args()

    encoder = ECAPASpeakerEncoder(
        pretrained_dir=PATHS.ecapa_pretrained_dir,
        checkpoint_path=args.checkpoint,
    )
    audio = load_audio_16k(args.wav_path)
    emb = encoder.encode(audio)
    print(f"Embedding shape: {emb.shape}, L2 norm: {(emb @ emb) ** 0.5:.4f}")


if __name__ == "__main__":
    main()
