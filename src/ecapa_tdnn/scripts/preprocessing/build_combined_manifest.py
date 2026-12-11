# from pathlib import Path
# import pandas as pd

# ROOT = Path(__file__).parent.parent
# MANIFESTS = ROOT / "manifests"

# torgo = pd.read_csv(MANIFESTS / "torgo_manifest.csv")
# uaspeech = pd.read_csv(MANIFESTS / "uaspeech_manifest.csv")

# # ---- Normalize group labels to one shared vocabulary ----
# GROUP_MAP = {
#     "healthy": "typical",
#     "dysarthria": "dysarthric",
#     "control": "typical",
#     "dysarthric": "dysarthric",
# }

# torgo["group"] = torgo["group"].map(GROUP_MAP)
# uaspeech["group"] = uaspeech["group"].map(GROUP_MAP)

# assert torgo["group"].isna().sum() == 0, "Unmapped group value in TORGO — check GROUP_MAP"
# assert uaspeech["group"].isna().sum() == 0, "Unmapped group value in UASpeech — check GROUP_MAP"

# print("TORGO group counts (normalized):")
# print(torgo["group"].value_counts(), "\n")
# print("UASpeech group counts (normalized):")
# print(uaspeech["group"].value_counts(), "\n")

# # ---- Ensure global_speaker_id is dataset-prefixed on both ----
# if not torgo["global_speaker_id"].str.startswith("torgo_").all():
#     torgo["global_speaker_id"] = "torgo_" + torgo["global_speaker_id"].astype(str)

# if not uaspeech["global_speaker_id"].str.startswith("uaspeech_").all():
#     uaspeech["global_speaker_id"] = "uaspeech_" + uaspeech["global_speaker_id"].astype(str)

# # ---- Combine ----
# combined = pd.concat([torgo, uaspeech], ignore_index=True)

# # ---- Sanity check: no speaker ID collisions across datasets ----
# dupes = combined[combined.duplicated("global_speaker_id", keep=False)]
# if len(dupes):
#     overlap = dupes.groupby("global_speaker_id")["dataset"].nunique()
#     bad = overlap[overlap > 1]
#     if len(bad):
#         raise ValueError(f"Speaker ID collision across datasets: {list(bad.index)}")

# combined.to_csv(MANIFESTS / "combined_manifest.csv", index=False)

# print("=" * 50)
# print(f"combined_manifest.csv: {len(combined):,} rows")
# print(f"Total unique speakers: {combined['global_speaker_id'].nunique()}")
# print(f"\nGroup breakdown:")
# print(combined.groupby(["dataset", "group"])["global_speaker_id"].nunique())
# print(f"\nSaved to {MANIFESTS / 'combined_manifest.csv'}")

# import pandas as pd

# full = pd.read_csv("manifests/combined_manifest_durations_filled.csv")
# trimmed_ua = pd.read_csv("manifests/combined_manifest_uaspeech_trimmed.csv")

# # Drop old UASpeech rows, replace with trimmed versions
# torgo_only = full[~full["file_path"].str.lower().str.contains("uaspeech")]
# final = pd.concat([torgo_only, trimmed_ua], ignore_index=True)

# final.to_csv("manifests/combined_manifest_final.csv", index=False)
# print(f"TORGO rows: {len(torgo_only)}  |  UASpeech (trimmed) rows: {len(trimmed_ua)}  |  Total: {len(final)}")

import pandas as pd

full = pd.read_csv("manifests/combined_manifest_durations_filled.csv")
trimmed_ua = pd.read_csv("manifests/combined_manifest_uaspeech_trimmed.csv")

# Drop old UASpeech rows, replace with trimmed versions
torgo_only = full[~full["file_path"].str.lower().str.contains("uaspeech")]
final = pd.concat([torgo_only, trimmed_ua], ignore_index=True)
final.to_csv(
    "manifests/combined_manifest_final.csv", index=False
)  # add manifests/ prefix
print(
    f"TORGO rows: {len(torgo_only)}  |  UASpeech (trimmed) rows: {len(trimmed_ua)}  |  Total: {len(final)}"
)
