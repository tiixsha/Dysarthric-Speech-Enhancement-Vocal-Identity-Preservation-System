"""Evaluate HiFi-GAN vs. Griffin-Lim copy-synthesis quality on TORGO test speech."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from common.interfaces import StubVocoder
from common.mel import compute_log_mel
from common.speaker import ECAPASpeakerEncoder
from evaluation.metrics import (
    compute_mcd_dtw,
    compute_pesq,
    cosine_similarity,
    summarize_latencies,
)
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path
from vocoder.hifigan import HiFiGANVocoder


def run_copy_synthesis_benchmark(
    manifest_path: Path = PATHS.ecapa_split_manifest,
    ecapa_root: Path = PATHS.ecapa_dir,
    limit: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    torgo_test = df[(df["dataset"] == "torgo") & (df["split"] == "test")].copy()
    if limit and len(torgo_test) > limit:
        torgo_test = torgo_test.sample(n=limit, random_state=seed).reset_index(
            drop=True
        )

    encoder = ECAPASpeakerEncoder(
        pretrained_dir=PATHS.ecapa_pretrained_dir,
        checkpoint_path=PATHS.ecapa_checkpoint_path,
    )
    stub_vocoder = StubVocoder()
    hifigan_vocoder = HiFiGANVocoder(device=encoder.device)

    rows = []
    for name, voc in [
        ("Griffin-Lim (StubVocoder)", stub_vocoder),
        ("HiFi-GAN (LibriTTS 16kHz)", hifigan_vocoder),
    ]:
        mcds, pesqs, secs_list, lats = [], [], [], []
        for _, row in torgo_test.iterrows():
            wav_path = resolve_ecapa_audio_path(str(row["file_path"]), ecapa_root)
            ref_audio = load_audio_16k(wav_path)
            mel = compute_log_mel(ref_audio, TARGET_SAMPLE_RATE)

            t0 = time.perf_counter()
            recon = voc.vocode(mel)
            lats.append((time.perf_counter() - t0) * 1000.0)

            mcds.append(compute_mcd_dtw(ref_audio, recon, TARGET_SAMPLE_RATE))
            p = compute_pesq(ref_audio, recon, TARGET_SAMPLE_RATE)
            if p is not None:
                pesqs.append(p)
            e_ref = encoder.encode(ref_audio, TARGET_SAMPLE_RATE)
            e_rec = encoder.encode(recon, TARGET_SAMPLE_RATE)
            secs_list.append(cosine_similarity(e_ref, e_rec))

        lat_stats = summarize_latencies(lats)
        rows.append(
            {
                "vocoder": name,
                "n": len(torgo_test),
                "MCD_dB": round(float(np.mean(mcds)), 3),
                "PESQ": round(float(np.mean(pesqs)), 3) if pesqs else None,
                "SECS": round(float(np.mean(secs_list)), 4),
                "p50_ms": round(lat_stats["p50_ms"], 2)
                if lat_stats["p50_ms"]
                else None,
                "p99_ms": round(lat_stats["p99_ms"], 2)
                if lat_stats["p99_ms"]
                else None,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy-synthesis benchmark for vocoders"
    )
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    table = run_copy_synthesis_benchmark(limit=args.limit)
    print("\n=== Vocoder Copy-Synthesis Benchmark (TORGO Test) ===")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
