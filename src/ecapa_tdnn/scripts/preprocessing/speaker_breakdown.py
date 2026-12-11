# import pandas as pd

# processed = pd.read_csv("manifests/combined_manifest_processed.csv")
# log = pd.read_csv("manifests/audio_processing_log.csv")

# failed_paths = set(log[log["status"] == "failed"]["file_path"])
# processed_paths = set(processed["file_path"])

# overlap = failed_paths & processed_paths
# print(f"Failed files still present in processed manifest: {len(overlap)}")
# print("Should be 0 — confirms processed manifest already excludes all 4 failures" if len(overlap) == 0 else f"PROBLEM: {overlap}")

# print(f"\nFinal group counts:")
# print(processed["group"].value_counts())
# print(f"\nFinal speaker count: {processed['global_speaker_id'].nunique()}")

# speaker_breakdown.py
import pandas as pd

processed = pd.read_csv("manifests/combined_manifest_TRUE_final.csv")

print("=== Speakers per dataset ===")
print(processed.groupby("dataset")["global_speaker_id"].nunique())

print("\n=== Full speaker list with utterance counts, grouped by dataset ===")
for dataset_name, group_df in processed.groupby("dataset"):
    print(
        f"\n--- {dataset_name} ({group_df['global_speaker_id'].nunique()} speakers) ---"
    )
    print(group_df["global_speaker_id"].value_counts().sort_index())

print("\n=== Sanity check: any speaker ID appearing in more than one dataset? ===")
dupe_check = processed.groupby("global_speaker_id")["dataset"].nunique()
cross_dataset = dupe_check[dupe_check > 1]
print(
    f"{len(cross_dataset)} speaker IDs found in multiple datasets"
    + (" — good, none." if len(cross_dataset) == 0 else f":\n{cross_dataset}")
)

# Save it to a file too, so you have a reference doc for the split script
summary = (
    processed.groupby(["dataset", "global_speaker_id"])
    .agg(
        n_utterances=("file_path", "count"),
        group=("group", "first"),
        gender=("gender", "first"),
    )
    .reset_index()
)
summary.to_csv("manifests/speaker_summary.csv", index=False)
print("\nSaved manifests/speaker_summary.csv")
