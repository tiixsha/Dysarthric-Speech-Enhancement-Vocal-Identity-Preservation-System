"""Objective check of the vocoder: re-synthesise real clips and compare the voices.

For every clip:  mel = log-mel(clip),  e_s = ECAPA(clip),  clip' = vocoder(mel, e_s)
    SECS         cosine(ECAPA(clip), ECAPA(clip'))        with the speaker embedding
    SECS (no e_s) same, but the vocoder gets no embedding  -> does conditioning help?
    mel L1       |log-mel(clip) - log-mel(clip')|          spectral accuracy
    RTF          synthesis time / audio duration

If SECS is high here, the vocoder is not what limits voice similarity in the full
pipeline: any loss of identity comes from the mels it is given.

    python -m hifigan_vocoder.evaluate                                  # held-out LibriSpeech clips
    python -m hifigan_vocoder.evaluate --wav-dir data\\preprocessed\\torgo --n 40
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.audio import TARGET_SAMPLE_RATE, load_audio_16k, save_audio_16k
from common.config import PATHS
from common.mel import compute_log_mel

SECS_TARGET = 0.85  # proposal target


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mel_l1(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.shape[1], b.shape[1])
    return float(np.mean(np.abs(a[:, :n] - b[:, :n])))


def pick_clips(
    wav_dir: Path | None, data_dir: Path, n: int, min_seconds: float
) -> list[Path]:
    """Choose up to ``n`` clips of at least ``min_seconds`` (evenly spread, reproducible)."""
    if wav_dir is not None:
        paths = sorted(
            p for p in wav_dir.rglob("*") if p.suffix.lower() in {".wav", ".flac"}
        )
    else:
        listfile = data_dir / "filelists" / "val.txt"
        names = [
            ln.split("|")[0] for ln in listfile.read_text().splitlines() if ln.strip()
        ]
        paths = [data_dir / "wavs" / f"{name}.wav" for name in names]
    stride = max(
        1, len(paths) // (n * 3)
    )  # look at a spread of files, not just the first
    chosen: list[Path] = []
    for p in paths[::stride]:
        if len(load_audio_16k(p)) >= min_seconds * TARGET_SAMPLE_RATE:
            chosen.append(p)
        if len(chosen) >= n:
            break
    return chosen


def _read_list(path: Path) -> list[tuple[str, str]]:
    out = []
    for ln in path.read_text().splitlines():
        if ln.strip():
            utt, spk = ln.strip().split("|")[:2]
            out.append((utt, spk))
    return out


def find_reference_clips(
    clips: list[Path], data_dir: Path, min_seconds: float
) -> dict[Path, tuple[Path | None, Path | None]]:
    """For each held-out clip: (another clip of the same speaker, a clip of another speaker).

    These give the scale of the SECS numbers for *this* encoder: how similar two
    different recordings of the same person score, and how similar two different people do.
    """
    lists = data_dir / "filelists"
    val_spk = dict(_read_list(lists / "val.txt"))
    by_spk: dict[str, list[Path]] = defaultdict(list)
    for utt, spk in _read_list(lists / "train.txt"):
        by_spk[spk].append(data_dir / "wavs" / f"{utt}.wav")
    speakers = sorted(by_spk)

    def first_long_enough(paths: list[Path]) -> Path | None:
        for p in paths:
            if len(load_audio_16k(p)) >= min_seconds * TARGET_SAMPLE_RATE:
                return p
        return None

    refs: dict[Path, tuple[Path | None, Path | None]] = {}
    for clip in clips:
        spk = val_spk.get(clip.stem)
        same = first_long_enough(by_spk.get(spk, [])) if spk else None
        other = None
        if spk in by_spk:
            j = speakers.index(spk)
            for k in range(1, len(speakers)):
                other = first_long_enough(by_spk[speakers[(j + k) % len(speakers)]][:3])
                if other:
                    break
        refs[clip] = (same, other)
    return refs


def evaluate(
    vocoder,
    encoder,
    clips: list[Path],
    out_dir: Path,
    save_examples: int = 3,
    refs: dict[Path, tuple[Path | None, Path | None]] | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(clips):
        audio = load_audio_16k(path)
        mel = compute_log_mel(audio, TARGET_SAMPLE_RATE)
        emb = encoder.encode(audio)

        t0 = time.perf_counter()
        wav = vocoder.vocode(mel, emb)
        dt = time.perf_counter() - t0
        wav_plain = vocoder.vocode(mel, None)

        same_p, other_p = (refs or {}).get(path, (None, None))
        nan = float("nan")
        rows.append(
            {
                "clip": str(path),
                "seconds": round(len(audio) / TARGET_SAMPLE_RATE, 2),
                "secs": cosine(emb, encoder.encode(wav)),
                "secs_no_embedding": cosine(emb, encoder.encode(wav_plain)),
                "mel_l1": mel_l1(mel, compute_log_mel(wav, TARGET_SAMPLE_RATE)),
                "rtf": dt / (len(wav) / TARGET_SAMPLE_RATE),
                "ref_same_speaker": cosine(emb, encoder.encode(load_audio_16k(same_p)))
                if same_p
                else nan,
                "ref_other_speaker": cosine(
                    emb, encoder.encode(load_audio_16k(other_p))
                )
                if other_p
                else nan,
            }
        )
        if i < save_examples:
            save_audio_16k(out_dir / f"example{i + 1}_original.wav", audio)
            save_audio_16k(out_dir / f"example{i + 1}_vocoded.wav", wav)
        print(f"[{i + 1}/{len(clips)}] SECS {rows[-1]['secs']:.3f}  {path.name}")

    with open(out_dir / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def summarise(rows: list[dict]) -> str:
    m = lambda k: float(np.nanmean([r[k] for r in rows]))  # noqa: E731
    above = float(np.mean([r["secs"] >= SECS_TARGET for r in rows]))
    text = (
        f"\nClips evaluated:                 {len(rows)}\n"
        f"SECS (with speaker embedding):   {m('secs'):.3f}   (target > {SECS_TARGET})\n"
        f"SECS (no speaker embedding):     {m('secs_no_embedding'):.3f}\n"
        f"Clips at or above the target:    {above * 100:.0f}%\n"
        f"Mel L1 (lower is better):        {m('mel_l1'):.3f}\n"
        f"Real-time factor (<1 is fast):   {m('rtf'):.3f}\n"
    )
    if not all(np.isnan(r["ref_same_speaker"]) for r in rows):
        same, other = m("ref_same_speaker"), m("ref_other_speaker")
        text += (
            "\nHow to read the SECS numbers with THIS encoder (reference points):\n"
            f"  same speaker, different clip:  {same:.3f}   (what real recordings of one person score)\n"
            f"  different speaker:             {other:.3f}   (what two different people score)\n"
            f"  vocoded vs original, as a share of the same-speaker score: "
            f"{m('secs') / same * 100:.0f}%\n"
        )
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the vocoder by re-synthesis")
    ap.add_argument("--checkpoint", type=Path, default=PATHS.vocoder_generator_path)
    ap.add_argument("--data-dir", type=Path, default=PATHS.vocoder_dir)
    ap.add_argument(
        "--wav-dir", type=Path, default=None, help="evaluate on this folder instead"
    )
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--min-seconds", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=PATHS.vocoder_dir / "eval")
    ap.add_argument(
        "--device", default="cpu", help="cpu keeps the GPU free for training"
    )
    args = ap.parse_args()

    from common.speaker import ECAPASpeakerEncoder
    from hifigan_vocoder.inference import HiFiGANVocoder

    clips = pick_clips(args.wav_dir, args.data_dir, args.n, args.min_seconds)
    if not clips:
        raise SystemExit("No clips found (check --wav-dir / --min-seconds).")
    vocoder = HiFiGANVocoder(args.checkpoint, device=args.device)
    encoder = ECAPASpeakerEncoder(device=args.device)
    refs = (
        find_reference_clips(clips, args.data_dir, args.min_seconds)
        if args.wav_dir is None
        else None
    )
    rows = evaluate(vocoder, encoder, clips, args.out, refs=refs)
    print(summarise(rows))
    print(f"Per-clip results and example wavs saved in {args.out}")


if __name__ == "__main__":
    main()
