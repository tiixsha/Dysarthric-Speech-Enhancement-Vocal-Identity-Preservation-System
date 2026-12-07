"""
compute_missing_durations.py

Fills in duration_sec for any manifest rows where it's currently null,
by reading the actual audio file. Leaves already-populated rows untouched.
Logs any files that fail to load (so they surface instead of silently
staying null).

Usage:
    python compute_missing_durations.py
"""

import pandas as pd
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

INPUT_MANIFEST = "manifests/combined_manifest.csv"          # your ORIGINAL manifest
OUTPUT_MANIFEST = "manifests/combined_manifest_durations_filled.csv"
FAILED_LOG = "duration_computation_failures.csv"

PATH_COL = "file_path"
DURATION_COL = "duration_sec"
DATA_ROOT = Path(".")   # adjust if file_path values are relative to a different root


def main():
    df = pd.read_csv(INPUT_MANIFEST)
    null_mask = df[DURATION_COL].isna()
    print(f"Total rows: {len(df)}")
    print(f"Rows needing duration computed: {null_mask.sum()}")

    failures = []
    filled = 0

    for idx in tqdm(df[null_mask].index, desc="Computing durations"):
        rel_path = df.at[idx, PATH_COL]
        full_path = DATA_ROOT / rel_path
        try:
            info = sf.info(str(full_path))
            duration = info.frames / info.samplerate
            df.at[idx, DURATION_COL] = duration
            filled += 1
        except Exception as e:
            failures.append({PATH_COL: rel_path, "error": str(e)})

    df.to_csv(OUTPUT_MANIFEST, index=False)

    if failures:
        pd.DataFrame(failures).to_csv(FAILED_LOG, index=False)

    print(f"\n=== Summary ===")
    print(f"Successfully filled: {filled}")
    print(f"Failed to load:      {len(failures)}")
    print(f"Still null after run: {df[DURATION_COL].isna().sum()}")
    print(f"\nUpdated manifest saved to: {Path(OUTPUT_MANIFEST).resolve()}")
    if failures:
        print(f"Failure log saved to:     {Path(FAILED_LOG).resolve()}")


if __name__ == "__main__":
    main()