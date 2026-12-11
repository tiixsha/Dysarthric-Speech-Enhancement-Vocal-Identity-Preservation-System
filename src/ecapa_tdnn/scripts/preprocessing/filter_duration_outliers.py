"""
filter_duration_outliers.py

Filters known bad/outlier-duration files from the combined manifest
(TORGO + UASpeech) and writes:
  1. A cleaned manifest (outliers removed)
  2. An exclusion log CSV (what was removed + why) for your report/appendix

Usage:
    python filter_duration_outliers.py
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG — adjust paths/columns to match your project
# ---------------------------------------------------------------------------
INPUT_MANIFEST = "manifests/combined_manifest.csv"  # your existing manifest
OUTPUT_MANIFEST = "manifests/combined_manifest_cleaned.csv"  # cleaned output
EXCLUSION_LOG = "manifests/excluded_files_log.csv"  # audit trail

DURATION_COL = "duration_sec"
PATH_COL = "file_path"

# Explicit hard-coded exclusions confirmed from manual inspection
# (the 2 extreme TORGO files + 13 UASpeech noisereduced cluster + 4 identical 0.15s TORGO files)
HARDCODED_EXCLUDE_SUBSTRINGS = [
    "torgo_hf_16541.wav",
    "torgo_hf_13459.wav",
    "torgo_hf_07806.wav",
    "torgo_hf_08739.wav",
    "torgo_hf_15561.wav",
    "torgo_hf_15827.wav",
]

# Duration-based rules (dataset-aware)
# Tune these after spot-checking the 0.3-0.5s borderline files
RULES = {
    "torgo": {"min_sec": 0.30, "max_sec": 10.0},
    "uaspeech": {"min_sec": 0.20, "max_sec": 5.0},
}


def classify_dataset(path: str) -> str:
    p = path.lower()
    if "torgo" in p:
        return "torgo"
    if "uaspeech" in p:
        return "uaspeech"
    return "other"


def main():
    df = pd.read_csv(INPUT_MANIFEST)
    df["_dataset"] = df[PATH_COL].apply(classify_dataset)

    exclusion_records = []

    # --- Rule 1: explicit hardcoded exclusions (manually confirmed bad files) ---
    mask_hardcoded = df[PATH_COL].apply(
        lambda p: any(sub in p for sub in HARDCODED_EXCLUDE_SUBSTRINGS)
    )
    for _, row in df[mask_hardcoded].iterrows():
        exclusion_records.append(
            {
                PATH_COL: row[PATH_COL],
                DURATION_COL: row[DURATION_COL],
                "reason": "manually confirmed corrupted/placeholder segment",
            }
        )

    # --- Rule 2: dataset-aware duration bounds ---
    def out_of_bounds(row):
        rule = RULES.get(row["_dataset"])
        if rule is None:
            return False
        return not (rule["min_sec"] <= row[DURATION_COL] <= rule["max_sec"])

    mask_duration = df.apply(out_of_bounds, axis=1)
    for _, row in df[mask_duration & ~mask_hardcoded].iterrows():
        rule = RULES[row["_dataset"]]
        exclusion_records.append(
            {
                PATH_COL: row[PATH_COL],
                DURATION_COL: row[DURATION_COL],
                "reason": f"duration outside [{rule['min_sec']}, {rule['max_sec']}]s "
                f"bound for {row['_dataset']}",
            }
        )

    # --- Combine masks and split ---
    exclude_mask = mask_hardcoded | mask_duration
    cleaned_df = df[~exclude_mask].drop(columns=["_dataset"])
    excluded_df = pd.DataFrame(exclusion_records)

    # --- Save outputs ---
    cleaned_df.to_csv(OUTPUT_MANIFEST, index=False)
    excluded_df.to_csv(EXCLUSION_LOG, index=False)

    # --- Summary ---
    print("=== Filtering Summary ===")
    print(f"Original files:  {len(df)}")
    print(f"Excluded files:  {len(excluded_df)}")
    print(f"Remaining files: {len(cleaned_df)}")
    print(f"\nOriginal total duration:  {df[DURATION_COL].sum() / 3600:.2f} hours")
    print(
        f"Cleaned total duration:   {cleaned_df[DURATION_COL].sum() / 3600:.2f} hours"
    )
    print(f"\nCleaned manifest saved to: {Path(OUTPUT_MANIFEST).resolve()}")
    print(f"Exclusion log saved to:    {Path(EXCLUSION_LOG).resolve()}")

    if len(excluded_df):
        print("\n=== Excluded files preview ===")
        print(excluded_df.to_string(index=False))


if __name__ == "__main__":
    main()
