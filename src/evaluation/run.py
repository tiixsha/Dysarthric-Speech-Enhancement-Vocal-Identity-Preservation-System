"""Baseline evaluation runner: SECS ceiling, raw dysarthric audio, and stub pipeline."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from common.speaker import ECAPASpeakerEncoder
from evaluation.metrics import (
    WhisperASR,
    compute_mcd_dtw,
    compute_pesq,
    cosine_similarity,
    summarize_latencies,
    word_error_rate,
)
from pipeline.orchestrator import SpeechEnhancementPipeline
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path


def load_fixed_test_list(
    manifest_path: Path,
    ecapa_root: Path,
    limit: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Build a deterministic test subset of transcribed TORGO dysarthric utterances."""
    df = pd.read_csv(manifest_path)
    mask = (
        (df["split"] == "test")
        & (df["group"] == "dysarthric")
        & (df["transcription"].notna())
        & (df["transcription"].astype(str).str.strip() != "")
    )
    test_df = df[mask].copy().reset_index(drop=True)
    if limit and len(test_df) > limit:
        test_df = test_df.sample(n=limit, random_state=seed).reset_index(drop=True)

    speaker_refs: dict[str, Path] = {}
    for spk, grp in test_df.groupby("global_speaker_id"):
        # Pick the utterance closest to 4.0s as enrollment reference for that speaker.
        best_idx = (grp["duration_sec"] - 4.0).abs().idxmin()
        speaker_refs[str(spk)] = resolve_ecapa_audio_path(
            str(grp.loc[best_idx, "file_path"]), ecapa_root
        )
    return test_df, speaker_refs


def measure_secs_ceiling(
    test_df: pd.DataFrame,
    ecapa_root: Path,
    encoder: ECAPASpeakerEncoder,
    n_pairs: int = 100,
    seed: int = 42,
) -> float:
    """Measure real same-speaker cosine similarity ceiling across held-out test speakers."""
    rng = random.Random(seed)
    by_spk = test_df.groupby("global_speaker_id")["file_path"].apply(list).to_dict()
    eligible = [s for s, files in by_spk.items() if len(files) >= 2]
    emb_cache: dict[str, np.ndarray] = {}

    def get_emb(raw_path: str) -> np.ndarray:
        if raw_path not in emb_cache:
            wav = load_audio_16k(resolve_ecapa_audio_path(raw_path, ecapa_root))
            emb_cache[raw_path] = encoder.encode(wav, TARGET_SAMPLE_RATE)
        return emb_cache[raw_path]

    sims: list[float] = []
    for _ in range(n_pairs):
        spk = rng.choice(eligible)
        f1, f2 = rng.sample(by_spk[spk], 2)
        sims.append(cosine_similarity(get_emb(f1), get_emb(f2)))
    return float(np.mean(sims)) if sims else 0.0


def run_baselines(
    manifest_path: Path = PATHS.ecapa_split_manifest,
    ecapa_root: Path = PATHS.ecapa_dir,
    limit: int = 50,
    whisper_model: str = "openai/whisper-base.en",
    skip_asr: bool = False,
) -> pd.DataFrame:
    test_df, speaker_refs = load_fixed_test_list(manifest_path, ecapa_root, limit=limit)
    encoder = ECAPASpeakerEncoder(
        pretrained_dir=PATHS.ecapa_pretrained_dir,
        checkpoint_path=PATHS.ecapa_checkpoint_path,
    )
    asr = None if skip_asr else WhisperASR(model_id=whisper_model)
    pipeline = SpeechEnhancementPipeline(
        speaker_encoder=encoder,
        device=encoder.device,
    )

    secs_ceiling = measure_secs_ceiling(
        test_df, ecapa_root, encoder, n_pairs=min(100, len(test_df))
    )

    ref_embs: dict[str, np.ndarray] = {}
    for spk, ref_path in speaker_refs.items():
        ref_embs[spk] = encoder.encode(load_audio_16k(ref_path), TARGET_SAMPLE_RATE)

    raw_wers, raw_secs = [], []
    stub_wers, stub_secs, stub_mcds, stub_pesqs, stub_lats = [], [], [], [], []

    for _, row in test_df.iterrows():
        spk = str(row["global_speaker_id"])
        transcript = str(row["transcription"])
        wav_path = resolve_ecapa_audio_path(str(row["file_path"]), ecapa_root)
        raw_audio = load_audio_16k(wav_path)
        ref_emb = ref_embs[spk]

        # Raw dysarthric baseline
        raw_emb = encoder.encode(raw_audio, TARGET_SAMPLE_RATE)
        raw_secs.append(cosine_similarity(raw_emb, ref_emb))
        if asr is not None:
            raw_hyp = asr.transcribe(raw_audio, TARGET_SAMPLE_RATE)
            raw_wers.append(word_error_rate(transcript, raw_hyp))

        # Stub pipeline baseline
        res = pipeline.run(raw_audio, TARGET_SAMPLE_RATE, speaker_embedding=ref_emb)
        stub_lats.append(res.timings_ms["total"])
        stub_emb = encoder.encode(res.enhanced_audio, TARGET_SAMPLE_RATE)
        stub_secs.append(cosine_similarity(stub_emb, ref_emb))
        stub_mcds.append(
            compute_mcd_dtw(raw_audio, res.enhanced_audio, TARGET_SAMPLE_RATE)
        )
        pesq_val = compute_pesq(raw_audio, res.enhanced_audio, TARGET_SAMPLE_RATE)
        if pesq_val is not None:
            stub_pesqs.append(pesq_val)
        if asr is not None:
            stub_hyp = asr.transcribe(res.enhanced_audio, TARGET_SAMPLE_RATE)
            stub_wers.append(word_error_rate(transcript, stub_hyp))

    lat_stats = summarize_latencies(stub_lats)
    summary = pd.DataFrame(
        [
            {
                "system": "SECS Ceiling (real same-speaker)",
                "n": len(test_df),
                "WER": None,
                "SECS": round(secs_ceiling, 4),
                "MCD_dB": None,
                "PESQ": None,
                "p50_ms": None,
                "p99_ms": None,
            },
            {
                "system": "Raw Dysarthric Audio",
                "n": len(test_df),
                "WER": round(float(np.mean(raw_wers)), 4) if raw_wers else None,
                "SECS": round(float(np.mean(raw_secs)), 4),
                "MCD_dB": 0.0,
                "PESQ": None,
                "p50_ms": 0.0,
                "p99_ms": 0.0,
            },
            {
                "system": "Stub Pipeline (Griffin-Lim)",
                "n": len(test_df),
                "WER": round(float(np.mean(stub_wers)), 4) if stub_wers else None,
                "SECS": round(float(np.mean(stub_secs)), 4),
                "MCD_dB": round(float(np.mean(stub_mcds)), 2),
                "PESQ": round(float(np.mean(stub_pesqs)), 3) if stub_pesqs else None,
                "p50_ms": round(lat_stats["p50_ms"], 1)
                if lat_stats["p50_ms"]
                else None,
                "p99_ms": round(lat_stats["p99_ms"], 1)
                if lat_stats["p99_ms"]
                else None,
            },
        ]
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation baselines")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--whisper-model", default="openai/whisper-base.en")
    parser.add_argument("--skip-asr", action="store_true")
    args = parser.parse_args()

    table = run_baselines(
        limit=args.limit,
        whisper_model=args.whisper_model,
        skip_asr=args.skip_asr,
    )
    print("\n=== Baseline Evaluation Summary ===")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
