"""
run_feature_extraction_batch.py

Runs the Feature Extraction Module over every WAV in
captured_utterances/processed/ (P2's output) and saves one .npz
feature bundle per utterance into captured_utterances/features/.

Usage:
    python run_feature_extraction_batch.py /path/to/captured_utterances
"""

import sys
from pathlib import Path

import numpy as np

from acquisition_preprocessing.feature_extraction import (
    extract_features,
    load_utterance,
    route_features,
)


def main():
    if len(sys.argv) != 2:
        print(
            "Usage: python run_feature_extraction_batch.py <path_to_captured_utterances_dir>"
        )
        sys.exit(1)

    base_dir = Path(sys.argv[1])
    processed_dir = base_dir / "processed"
    features_dir = base_dir / "features"
    features_dir.mkdir(exist_ok=True)

    wav_files = sorted(processed_dir.glob("*.wav"))
    if not wav_files:
        print(f"No .wav files found in {processed_dir}")
        sys.exit(1)

    n_ok, n_fail = 0, 0

    for wav_path in wav_files:
        out_path = features_dir / (wav_path.stem + ".npz")
        if out_path.exists():
            continue  # already processed, skip

        try:
            audio = load_utterance(str(wav_path))
            bundle = extract_features(audio)
            route_features(bundle)

            np.savez(
                out_path,
                log_mel=bundle.log_mel,
                mfcc=bundle.mfcc,
                f0_hz=bundle.f0_hz,
                voiced_flag=bundle.voiced_flag,
                hnr_db=bundle.hnr_db,
                estimated_snr_db=bundle.report.estimated_snr_db,
                mean_f0_hz=bundle.report.mean_f0_hz,
                voiced_fraction=bundle.report.voiced_fraction,
                mean_hnr_db=bundle.report.mean_hnr_db,
            )
            n_ok += 1
            print(f"[OK]   {wav_path.name} -> {out_path.name}")
        except Exception as e:
            n_fail += 1
            print(f"[FAIL] {wav_path.name}: {e}")

    print()
    print(f"Done: {n_ok} succeeded, {n_fail} failed, {len(wav_files)} total")


if __name__ == "__main__":
    main()
