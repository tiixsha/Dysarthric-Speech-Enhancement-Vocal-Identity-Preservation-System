# build_true_final.py
import re

import pandas as pd

allp = pd.read_csv("manifests/combined_manifest_all_processed.csv")
exclusions = pd.read_csv("manifests/final_exclusion_log.csv")


def extract_torgo_stem(path):
    m = re.search(r"(torgo_hf_\d+)", path)
    return m.group(1) if m else None


excl_torgo_stems = set(
    exclusions[exclusions["file_path"].str.contains("torgo_hf")]["file_path"].apply(
        extract_torgo_stem
    )
)
print(f"TORGO stems to exclude: {excl_torgo_stems}")

allp["stem"] = allp["file_path"].apply(
    lambda p: extract_torgo_stem(p) if "torgo" in p else None
)
before = len(allp)
final = allp[~allp["stem"].isin(excl_torgo_stems)].drop(columns=["stem"])
print(f"Dropped {before - len(final)} TORGO rows (should be 2)")

ua_excl_row = exclusions[exclusions["file_path"].str.contains("uaspeech", case=False)]
if len(ua_excl_row):
    ua_filename = ua_excl_row["file_path"].iloc[0].split("\\")[-1]
    before2 = len(final)
    final = final[~final["file_path"].str.contains(ua_filename, regex=False)]
    print(f"Dropped {before2 - len(final)} UASpeech row(s) matching {ua_filename}")

final.to_csv("manifests/combined_manifest_TRUE_final.csv", index=False)
print(f"\nFinal row count: {len(final)}")
print(final["dataset"].value_counts())
print(final["group"].value_counts())
