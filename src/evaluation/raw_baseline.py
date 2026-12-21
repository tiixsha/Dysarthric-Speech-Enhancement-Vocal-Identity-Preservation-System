"""WER of raw dysarthric TORGO audio per speaker, and of the FreeVC targets.

The raw numbers are what restoration has to beat; the target numbers are the best
it can hope for, since it is trained to imitate those targets.

    python -m evaluation.raw_baseline --per-speaker 60
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.audio import load_audio_16k, trim_silence
from common.config import PATHS
from evaluation.metrics import WhisperASR, normalize_text, word_error_rate
from restoration.data import _trim_target, resolve_data_path
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path


def main() -> None:
    p = argparse.ArgumentParser(description="Per-speaker WER baseline on TORGO")
    p.add_argument("--per-speaker", type=int, default=60)
    p.add_argument("--whisper-model", default="openai/whisper-small.en")
    p.add_argument(
        "--out", type=Path, default=PATHS.restoration_dir / "eval" / "raw_baseline.csv"
    )
    a = p.parse_args()
    df = pd.read_csv(PATHS.ecapa_split_manifest, low_memory=False)
    df = df[(df["dataset"] == "torgo") & (df["group"] == "dysarthric")]
    df = df[df["transcription"].notna()].copy()
    df["length"] = [
        "sentence" if len(normalize_text(t)) >= 3 else "word"
        for t in df["transcription"]
    ]
    vc = pd.read_csv(
        PATHS.vits_dir / "manifests" / "parallel_torgo_vc_ref30s_manifest.csv"
    )
    targets = {Path(r.dysarthric_wav_path).name: r for r in vc.itertuples()}
    asr = WhisperASR(model_id=a.whisper_model)

    rows = []
    for (spk, length), g in df.groupby(["global_speaker_id", "length"]):
        for r in g.sample(min(len(g), a.per_speaker // 2), random_state=0).itertuples():
            path = resolve_ecapa_audio_path(str(r.file_path), PATHS.ecapa_dir)
            clips = {"raw": trim_silence(load_audio_16k(path))}
            t = targets.get(Path(path).name)
            if t is not None:
                clips["target"] = _trim_target(
                    load_audio_16k(resolve_data_path(t.clean_target_wav_path)),
                    load_audio_16k(resolve_data_path(t.control_wav_path)),
                )
            n = len(normalize_text(r.transcription))
            for system, audio in clips.items():
                hyp = asr.transcribe(audio)
                err = word_error_rate(r.transcription, hyp) * n
                rows.append(
                    {
                        "speaker": spk,
                        "length": length,
                        "system": system,
                        "reference": r.transcription,
                        "hypothesis": hyp,
                        "words": n,
                        "errors": err,
                        "capped": min(err, n),
                    }
                )
    res = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    s = res.groupby(["length", "speaker", "system"])[["capped", "words"]].sum()
    print((s["capped"] / s["words"]).unstack().round(2).to_string())
    s = res.groupby(["length", "system"])[["capped", "words"]].sum()
    print((s["capped"] / s["words"]).unstack().round(3).to_string())


if __name__ == "__main__":
    main()
