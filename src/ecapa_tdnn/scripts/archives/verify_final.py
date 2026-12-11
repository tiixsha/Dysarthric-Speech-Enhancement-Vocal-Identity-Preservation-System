"""
verify_final.py

Sanity-checks combined_manifest_ready.csv against combined_manifest_final.csv:
  - Row counts reconcile (ready + excluded == original)
  - No overlap, no lost/duplicated files
  - No leftover out-of-bounds files
  - Confirms the 6 hardcoded corrupted files are gone
  - Duration summary before/after, by dataset
  - Per-group (dysarthric/typical) breakdown, since that matters for
    your speaker-independent stratified split later

Usage:
    python verify_final.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
ORIGINAL_MANIFEST = ROOT / "manifests" / "combined_manifest_final.csv"
READY_MANIFEST = ROOT / "manifests" / "combined_manifest_ready.csv"
EXCLUSION_LOG = ROOT / "manifests" / "final_exclusion_log.csv"

DURATION_COL = "duration_sec"
PATH_COL = "file_path"

HARDCODED_EXCLUDE_SUBSTRINGS = [
    "torgo_hf_16541.wav",
    "torgo_hf_13459.wav",
    "torgo_hf_07806.wav",
    "torgo_hf_08739.wav",
    "torgo_hf_15561.wav",
    "torgo_hf_15827.wav",
]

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


def check(label, condition):
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return condition


def main():
    orig = pd.read_csv(ORIGINAL_MANIFEST)
    ready = pd.read_csv(READY_MANIFEST)
    excluded = pd.read_csv(EXCLUSION_LOG)

    all_passed = True

    all_passed &= check(
        f"Row counts add up ({len(ready)} + {len(excluded)} == {len(orig)})",
        len(ready) + len(excluded) == len(orig),
    )

    overlap = set(ready[PATH_COL]) & set(excluded[PATH_COL])
    all_passed &= check(f"No overlap ({len(overlap)} overlapping)", len(overlap) == 0)

    combined_paths = set(ready[PATH_COL]) | set(excluded[PATH_COL])
    all_passed &= check(
        "Ready + excluded together match original exactly",
        combined_paths == set(orig[PATH_COL]),
    )

    still_present = [
        s for s in HARDCODED_EXCLUDE_SUBSTRINGS if ready[PATH_COL].str.contains(s).any()
    ]
    all_passed &= check(
        f"All 6 hardcoded corrupted files removed ({len(still_present)} still present)",
        len(still_present) == 0,
    )

    ready["_dataset"] = ready[PATH_COL].apply(classify_dataset)

    def out_of_bounds(row):
        rule = RULES.get(row["_dataset"])
        if rule is None:
            return False
        return not (rule["min_sec"] <= row[DURATION_COL] <= rule["max_sec"])

    leftover = ready[ready.apply(out_of_bounds, axis=1)]
    all_passed &= check(
        f"No leftover out-of-bounds files ({len(leftover)} found)", len(leftover) == 0
    )

    orig["_dataset"] = orig[PATH_COL].apply(classify_dataset)
    print("\n=== Duration summary (hours) ===")
    for ds in ["torgo", "uaspeech"]:
        before = orig[orig["_dataset"] == ds][DURATION_COL].sum() / 3600
        after = ready[ready["_dataset"] == ds][DURATION_COL].sum() / 3600
        n_before = (orig["_dataset"] == ds).sum()
        n_after = (ready["_dataset"] == ds).sum()
        print(
            f"{ds:10s}  before: {before:7.2f}h ({n_before} files)   after: {after:7.2f}h ({n_after} files)"
        )

    print("\n=== Overall ===")
    print(f"Total files:    {len(orig)} -> {len(ready)}  ({len(excluded)} excluded)")
    print(
        f"Total duration: {orig[DURATION_COL].sum() / 3600:.2f}h -> {ready[DURATION_COL].sum() / 3600:.2f}h"
    )

    if "group" in ready.columns:
        print("\n=== Group breakdown (ready manifest) ===")
        for ds in ["torgo", "uaspeech"]:
            sub = ready[ready["_dataset"] == ds]
            print(f"\n{ds}:")
            print(sub.groupby("group")["global_speaker_id"].nunique().to_string())

    print(
        f"\n{'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED — review above'}"
    )


if __name__ == "__main__":
    main()
