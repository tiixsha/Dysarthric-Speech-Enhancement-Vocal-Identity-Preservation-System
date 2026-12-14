"""Build ``data/vocoder/`` from a folder of CLEAN speech (e.g. LibriSpeech).

    python -m hifigan_vocoder.prepare_data --src data/raw/LibriSpeech/train-clean-100

Creates (all under ``PATHS.vocoder_dir`` unless --dst is given):
    wavs/<utt>.wav               16 kHz mono, -23 LUFS (same target as preprocessing.py)
    embeddings/<speaker>.npy     192-d L2-normalised ECAPA e_s (mean of up to 20 utts)
    embeddings/<utt>.npy         only with --per-utterance (recommended, see below)
    filelists/train.txt|val.txt  "<utt>|<speaker>"

Speaker id = first dash-separated field of the file name (LibriSpeech
``<spk>-<chapter>-<utt>.flac``), or the parent folder with --spk-from-parent.

Embeddings come from the repo's fine-tuned ECAPA-TDNN (``common.speaker``), the same
encoder the pipeline uses at run time. ``--per-utterance`` stores one embedding per
utterance: at inference the vocoder sees a single-utterance embedding, not a
speaker average, so training on per-utterance embeddings matches that better
(slower to prepare).
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.audio import TARGET_SAMPLE_RATE, load_audio_16k, save_audio_16k
from common.config import PATHS

TARGET_LUFS = -23.0
MIN_SECONDS = 1.0


def loudness_normalise(wav: np.ndarray) -> np.ndarray:
    """BS.1770 normalisation to -23 LUFS (as preprocessing.py), then peak-safe."""
    import pyloudnorm as pyln

    if len(wav) >= int(0.4 * TARGET_SAMPLE_RATE):  # BS.1770 needs a 400 ms block
        meter = pyln.Meter(TARGET_SAMPLE_RATE)
        measured = meter.integrated_loudness(wav.astype(np.float64))
        if np.isfinite(measured):
            wav = pyln.normalize.loudness(wav, measured, TARGET_LUFS)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    return (wav / peak * 0.95).astype(np.float32) if peak > 0.99 else wav


def collect(src: Path, spk_from_parent: bool) -> dict[str, list[Path]]:
    by_spk: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() in {".wav", ".flac"}:
            spk = p.parent.name if spk_from_parent else p.stem.split("-")[0]
            by_spk[spk].append(p)
    return by_spk


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare clean-speech vocoder data")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, default=PATHS.vocoder_dir)
    ap.add_argument("--val-per-speaker", type=int, default=1)
    ap.add_argument("--max-utts-per-speaker", type=int, default=200)
    ap.add_argument("--spk-from-parent", action="store_true")
    ap.add_argument("--per-utterance", action="store_true")
    ap.add_argument("--no-loudnorm", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from common.speaker import ECAPASpeakerEncoder  # lazy: pulls in speechbrain

    encoder = ECAPASpeakerEncoder(device=args.device)

    wavs, embs, lists = (args.dst / d for d in ("wavs", "embeddings", "filelists"))
    for d in (wavs, embs, lists):
        d.mkdir(parents=True, exist_ok=True)

    by_spk = collect(args.src, args.spk_from_parent)
    if not by_spk:
        raise SystemExit(f"No .wav/.flac files found under {args.src}")

    train, val = [], []
    for spk, paths in by_spk.items():
        random.Random(0).shuffle(paths)
        spk_embs, kept = [], 0
        for p in paths[: args.max_utts_per_speaker]:
            wav = load_audio_16k(p)
            if len(wav) < MIN_SECONDS * TARGET_SAMPLE_RATE:
                continue
            if not args.no_loudnorm:
                wav = loudness_normalise(wav)
            utt = p.stem
            save_audio_16k(wavs / f"{utt}.wav", wav)
            if args.per_utterance:
                np.save(embs / f"{utt}.npy", encoder.encode(wav))
            elif len(spk_embs) < 20:
                spk_embs.append(encoder.encode(wav))
            (val if kept < args.val_per_speaker else train).append(f"{utt}|{spk}")
            kept += 1
        if spk_embs:
            e = np.mean(spk_embs, axis=0)
            np.save(embs / f"{spk}.npy", (e / np.linalg.norm(e)).astype(np.float32))
        elif args.per_utterance and kept:
            # speaker-level fallback file so any utterance without its own .npy works
            first = (train + val)[-1].split("|")[0]
            np.save(embs / f"{spk}.npy", np.load(embs / f"{first}.npy"))
        print(f"speaker {spk}: kept {kept} utterances")

    (lists / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (lists / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    print(
        f"Done: {len(train)} train / {len(val)} val utterances, {len(by_spk)} speakers"
    )
    print(f"Next: python -m hifigan_vocoder.train   (data dir: {args.dst})")


if __name__ == "__main__":
    main()
