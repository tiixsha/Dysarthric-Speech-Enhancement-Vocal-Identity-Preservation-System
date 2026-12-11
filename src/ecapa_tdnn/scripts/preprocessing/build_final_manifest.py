"""
build_final_manifest.py

Single-step replacement for the old build_combined_manifest.py -> filter_final.py
-> verify_final.py -> build_true_final.py chain.

Input : manifests/torgo_manifest.csv, manifests/uaspeech_manifest.csv
        (audio referenced here must already be loudness-normalized via
        audio_preprocessing.py, and UASpeech audio must already be trimmed
        via tim_silence_uaspeech.py, BEFORE running this script)
Output: manifests/combined_manifest_TRUE_final.csv
"""

import pandas as pd

torgo = pd.read_csv("manifests/torgo_manifest.csv")
uaspeech = pd.read_csv("manifests/uaspeech_manifest.csv")

# Normalize group labels to one shared vocabulary
torgo["group"] = torgo["group"].replace(
    {"healthy": "typical", "dysarthria": "dysarthric"}
)
uaspeech["group"] = uaspeech["group"].replace({"control": "typical"})

combined = pd.concat([torgo, uaspeech], ignore_index=True)

# Known-bad files, confirmed via manual review + Filter_duration_outliers.py
# (see manifests/final_exclusion_log.csv for the original reasoning)
EXCLUDED_TORGO_STEMS = {
    "torgo_hf_13459",
    "torgo_hf_16541",  # corrupted: mislabeled full-session recordings (~180-194s)
    "torgo_hf_07806",
    "torgo_hf_08739",  # corrupted: 0.15s stub files
    "torgo_hf_15561",
    "torgo_hf_15827",  # corrupted: 0.15s stub files
}
combined = combined[
    ~combined["file_path"]
    .str.extract(r"(torgo_hf_\d+)", expand=False)
    .isin(EXCLUDED_TORGO_STEMS)
]
# UASpeech duration-outlier exclusion (note: this also drops CM01_B3_LZ_M5.wav as a
# known, accepted side effect of the original substring-match exclusion logic)
combined = combined[
    ~combined["file_path"].str.contains(
        r"M01_B3_LZ_M5\.wav|CM01_B3_LZ_M5\.wav", regex=True
    )
]

combined.to_csv("manifests/combined_manifest_TRUE_final.csv", index=False)

print(f"Final manifest: {len(combined)} rows")
print(combined["dataset"].value_counts())
print(combined["group"].value_counts())
