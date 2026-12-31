"""Restore dysarthric recordings: Whisper writes the words, YourTTS speaks them clearly.

The voice comes from a sample of the same speaker, about 30 s in total. Give either a
TORGO speaker whose sample was already made by `asr_resynthesis.evaluate`, or any
recordings of the person (not the ones being restored):

    python -m asr_resynthesis.restore clip.wav --speaker F03
    python -m asr_resynthesis.restore clip1.wav clip2.wav --voice me1.wav me2.wav

For every input, `--out-dir` gets `<name>_original.wav` and `<name>_restored.wav`, and
`restore_results.csv` lists the text, confidence and time taken. When Whisper is not sure
enough of the words, nothing is spoken: there is no `_restored.wav`, and the row says
`accepted=False`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from asr_resynthesis.evaluate import build_voice_samples
from asr_resynthesis.pipeline import RecognizeAndResynthesize
from common.audio import (
    MIN_VOICE_SECONDS,
    TARGET_SAMPLE_RATE,
    VOICE_SECONDS,
    load_audio_16k,
    save_audio_16k,
)
from common.config import PATHS

MAX_SECONDS = 30.0  # Whisper only reads the first 30 s


def saved_voice(speaker: str, folder: Path | None = None) -> Path:
    """The voice sample `asr_resynthesis.evaluate` made for a TORGO speaker."""
    folder = Path(folder or PATHS.asr_resynthesis_dir / "eval" / "voice_samples")
    name = speaker if speaker.startswith("torgo_") else f"torgo_{speaker}"
    path = folder / f"{name}_ref30s.wav"
    if not path.is_file():
        found = sorted(p.name.split("_ref")[0] for p in folder.glob("*_ref30s.wav"))
        raise ValueError(f"No voice sample for '{speaker}'. Available: {found}")
    return path


def joined_voice(recordings: list[Path], out_dir: Path) -> Path:
    """Join a person's recordings, silence trimmed, into one voice sample."""
    path = build_voice_samples(
        {"voice": [str(p) for p in recordings]}, out_dir, VOICE_SECONDS
    )["voice"]
    seconds = len(load_audio_16k(path)) / TARGET_SAMPLE_RATE
    if seconds < MIN_VOICE_SECONDS:
        raise ValueError(
            f"The voice sample has only {seconds:.1f} s of speech; at least "
            f"{MIN_VOICE_SECONDS:.0f} s is needed, and about 30 s is best."
        )
    return path


def check_recording(path: Path) -> np.ndarray:
    audio = load_audio_16k(path)
    seconds = len(audio) / TARGET_SAMPLE_RATE
    if not np.any(audio):
        raise ValueError(f"{path} is empty or silent.")
    if seconds > MAX_SECONDS:
        raise ValueError(
            f"{path} is {seconds:.0f} s long; the limit is {MAX_SECONDS:.0f} s. "
            "Split it into sentences."
        )
    return audio


def restore_files(
    pipe: RecognizeAndResynthesize,
    inputs: list[Path],
    voice: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Restore each recording and save it beside its original. One row per input."""
    repeated = [n for n, k in Counter(Path(p).stem for p in inputs).items() if k > 1]
    if repeated:
        raise ValueError(f"Inputs share a file name, so would overwrite: {repeated}")
    recordings = [(Path(p), check_recording(Path(p))) for p in inputs]

    rows = []
    for path, audio in recordings:
        res = pipe.run(audio, voice, TARGET_SAMPLE_RATE)
        save_audio_16k(out_dir / f"{path.stem}_original.wav", audio)
        restored = out_dir / f"{path.stem}_restored.wav"
        if res.accepted:
            save_audio_16k(restored, res.audio)
        else:
            restored.unlink(missing_ok=True)  # from an earlier run with this name
        rows.append(
            {
                "input": str(path),
                "accepted": res.accepted,
                "transcript": res.transcript,
                "confidence": round(res.confidence, 3),
                "asr_ms": round(res.timings_ms["asr"]),
                "tts_ms": round(res.timings_ms["tts"]),
                "restored": str(restored) if res.accepted else "",
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "restore_results.csv", index=False)
    return table


def main() -> None:
    p = argparse.ArgumentParser(description="Restore dysarthric recordings")
    p.add_argument("inputs", type=Path, nargs="+", help="recordings, up to 30 s each")
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--speaker", help="a TORGO speaker, e.g. F03")
    who.add_argument(
        "--voice", type=Path, nargs="+", help="recordings of the same person"
    )
    p.add_argument(
        "--out-dir", type=Path, default=PATHS.asr_resynthesis_dir / "restored"
    )
    a = p.parse_args()

    try:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        voice = (
            saved_voice(a.speaker) if a.speaker else joined_voice(a.voice, a.out_dir)
        )
        table = restore_files(RecognizeAndResynthesize(), a.inputs, voice, a.out_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    for r in table.itertuples():
        status = "RESTORED" if r.accepted else "NOT SURE - please repeat"
        print(f"{status}: {r.input}\n    heard: {r.transcript} ({r.confidence})")
    print(f"\nSaved in {a.out_dir}")


if __name__ == "__main__":
    main()
