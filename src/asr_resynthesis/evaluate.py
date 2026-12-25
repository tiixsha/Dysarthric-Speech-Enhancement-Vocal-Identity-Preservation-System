"""Evaluate Recognise -> Resynthesize on held-out TORGO test utterances."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from asr_resynthesis.pipeline import RecognizeAndResynthesize
from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from common.speaker import ECAPASpeakerEncoder
from evaluation.metrics import WhisperASR, cosine_similarity, word_error_rate
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path


def evaluate_resynthesis(
    manifest_path: Path = PATHS.ecapa_split_manifest,
    ecapa_root: Path = PATHS.ecapa_dir,
    limit: int = 30,
    min_words: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    mask = (
        (df["dataset"] == "torgo")
        & (df["group"] == "dysarthric")
        & (df["split"] == "test")
        & (df["transcription"].notna())
    )
    test_df = df[mask].copy()
    if min_words > 0:
        test_df = test_df[
            test_df["transcription"].astype(str).str.split().str.len() >= min_words
        ]
    test_df = test_df.reset_index(drop=True)
    if limit and len(test_df) > limit:
        test_df = test_df.sample(n=limit, random_state=seed).reset_index(drop=True)

    encoder = ECAPASpeakerEncoder(
        pretrained_dir=PATHS.ecapa_pretrained_dir,
        checkpoint_path=PATHS.ecapa_checkpoint_path,
    )
    asr_eval = WhisperASR(model_id="openai/whisper-small.en")
    pipe = RecognizeAndResynthesize()

    # Build 1 reference clip per test speaker (longest <= 8s)
    refs: dict[str, Path] = {}
    ref_embs: dict[str, np.ndarray] = {}
    for spk, grp in test_df.groupby("global_speaker_id"):
        best_idx = (grp["duration_sec"] - 4.0).abs().idxmin()
        p = resolve_ecapa_audio_path(str(grp.loc[best_idx, "file_path"]), ecapa_root)
        refs[str(spk)] = p
        ref_embs[str(spk)] = encoder.encode(load_audio_16k(p), TARGET_SAMPLE_RATE)

    rows = []
    for _, row in test_df.iterrows():
        spk = str(row["global_speaker_id"])
        ref_text = str(row["transcription"]).strip()
        wav = load_audio_16k(
            resolve_ecapa_audio_path(str(row["file_path"]), ecapa_root)
        )
        res = pipe.run(wav, refs[spk], TARGET_SAMPLE_RATE)

        out_hyp = asr_eval.transcribe(res.audio, TARGET_SAMPLE_RATE)
        out_emb = encoder.encode(res.audio, TARGET_SAMPLE_RATE)
        rows.append(
            {
                "speaker": spk,
                "asr_wer": min(1.0, word_error_rate(ref_text, res.transcript)),
                "output_wer": min(1.0, word_error_rate(ref_text, out_hyp)),
                "secs": cosine_similarity(out_emb, ref_embs[spk]),
                "latency_ms": res.timings_ms["total"],
            }
        )

    out_df = pd.DataFrame(rows)
    print(
        f"n={len(out_df)} (min_words={min_words}) | "
        f"ASR WER={out_df['asr_wer'].mean():.4f} | "
        f"Output WER={out_df['output_wer'].mean():.4f} | "
        f"SECS={out_df['secs'].mean():.4f} | "
        f"p50={out_df['latency_ms'].median():.1f} ms"
    )
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Recognise -> Resynthesize")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--min-words", type=int, default=4)
    args = parser.parse_args()
    evaluate_resynthesis(limit=args.limit, min_words=args.min_words)


if __name__ == "__main__":
    main()
