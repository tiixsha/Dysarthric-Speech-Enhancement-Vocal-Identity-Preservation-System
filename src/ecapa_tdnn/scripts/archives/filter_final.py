"""
filter_final.py

Final filtering pass on combined_manifest_final.csv (post duration-fill,
post UASpeech silence-trim). Applies:
  1. Hardcoded exclusions for the 6 confirmed-corrupted TORGO files
     (2 extreme-duration mislabeled files + 4 fixed-0.15s truncated files)
  2. Evidence-based duration bounds, set from actual transcription review:
       TORGO:    0.3s - 25s   (covers isolated words through real 23s sentences)
       UASpeech: 0.2s - 10s   (generous margin above observed ~8s max)

Outputs the training-ready manifest + a full exclusion log.

Usage:
    python filter_final.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
INPUT_MANIFEST = ROOT / "manifests" / "combined_manifest_final.csv"
OUTPUT_MANIFEST = ROOT / "manifests" / "combined_manifest_ready.csv"
EXCLUSION_LOG = ROOT / "manifests" / "final_exclusion_log.csv"

DURATION_COL = "duration_sec"
PATH_COL = "file_path"

# Confirmed via transcription review: single-word content at 180-194s duration
# (torgo_hf_16541.wav = "no" @ 193.8s, torgo_hf_13459.wav = "hill" @ 179.9s)
# and full-sentence content truncated to a fixed 0.150000s placeholder
HARDCODED_EXCLUDE_SUBSTRINGS = [
    "torgo_hf_16541.wav",
    "torgo_hf_13459.wav",
    "torgo_hf_07806.wav",
    "torgo_hf_08739.wav",
    "torgo_hf_15561.wav",
    "torgo_hf_15827.wav",
]

# Evidence-based bounds (confirmed against real transcription content, not guessed)
RULES = {
    "torgo": {"min_sec": 0.30, "max_sec": 25.0},
    "uaspeech": {"min_sec": 0.20, "max_sec": 10.0},
}


def classify_dataset(path: str) -> str:
    p = str(path).lower()
    if "torgo" in p:
        return "torgo"
    if "uaspeech" in p:
        return "uaspeech"
    return "other"


def main():
    df = pd.read_csv(INPUT_MANIFEST)
    df["_dataset"] = df[PATH_COL].apply(classify_dataset)

    exclusion_records = []

    # --- Rule 1: hardcoded, transcription-confirmed corrupted files ---
    mask_hardcoded = df[PATH_COL].apply(
        lambda p: any(sub in p for sub in HARDCODED_EXCLUDE_SUBSTRINGS)
    )
    for _, row in df[mask_hardcoded].iterrows():
        exclusion_records.append(
            {
                PATH_COL: row[PATH_COL],
                DURATION_COL: row[DURATION_COL],
                "reason": "confirmed corrupted via transcription review "
                "(duration physically inconsistent with labeled content)",
            }
        )

    # --- Rule 2: evidence-based duration bounds ---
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
                "reason": f"duration outside evidence-based [{rule['min_sec']}, {rule['max_sec']}]s "
                f"bound for {row['_dataset']}",
            }
        )

    exclude_mask = mask_hardcoded | mask_duration
    cleaned_df = df[~exclude_mask].drop(columns=["_dataset"])
    excluded_df = pd.DataFrame(exclusion_records)

    cleaned_df.to_csv(OUTPUT_MANIFEST, index=False)
    excluded_df.to_csv(EXCLUSION_LOG, index=False)

    print("=== Final Filtering Summary ===")
    print(f"Original files:  {len(df)}")
    print(f"Excluded files:  {len(excluded_df)}")
    print(f"Remaining files: {len(cleaned_df)}")
    print(f"\nOriginal total duration:  {df[DURATION_COL].sum() / 3600:.2f} hours")
    print(
        f"Cleaned total duration:   {cleaned_df[DURATION_COL].sum() / 3600:.2f} hours"
    )

    if len(excluded_df):
        print("\n=== Excluded files ===")
        print(excluded_df.to_string(index=False))

    print(f"\nReady manifest saved to: {OUTPUT_MANIFEST}")
    print(f"Exclusion log saved to:  {EXCLUSION_LOG}")


if __name__ == "__main__":
    main()
