# split_speakers.py
import numpy as np
import pandas as pd

SEED = 42
TEST_SPEAKER_FRACTION = (
    0.15  # fraction of speakers per bucket held out entirely for test
)
VAL_UTTERANCE_FRACTION = (
    0.10  # fraction of each train-speaker's utterances held out for val
)

rng = np.random.default_rng(SEED)

manifest = pd.read_csv("manifests/combined_manifest_TRUE_final.csv")

speakers = (
    manifest.groupby(["global_speaker_id", "dataset", "group"])
    .size()
    .reset_index(name="n_utterances")
)
speakers["bucket"] = speakers["dataset"] + "_" + speakers["group"]

test_speakers = []
for bucket, group_df in speakers.groupby("bucket"):
    n_speakers = len(group_df)
    n_test = max(1, round(n_speakers * TEST_SPEAKER_FRACTION))
    chosen = group_df.sample(n=n_test, random_state=SEED)["global_speaker_id"].tolist()
    test_speakers.extend(chosen)
    print(f"{bucket}: {n_speakers} speakers -> {n_test} held out for test")

test_speakers = set(test_speakers)
speakers["split_pool"] = speakers["global_speaker_id"].apply(
    lambda s: "test" if s in test_speakers else "trainval"
)

print(
    f"\nTotal speakers held out for test (never seen in training): {len(test_speakers)}"
)
print(sorted(test_speakers))

manifest["speaker_pool"] = manifest["global_speaker_id"].map(
    dict(zip(speakers["global_speaker_id"], speakers["split_pool"], strict=False))
)

rows = []
for _speaker_id, group_df in manifest.groupby("global_speaker_id"):
    pool = group_df["speaker_pool"].iloc[0]
    if pool == "test":
        rows.append(group_df.assign(split="test"))
    else:
        shuffled = group_df.sample(frac=1.0, random_state=SEED)
        n_val = max(1, round(len(shuffled) * VAL_UTTERANCE_FRACTION))
        val_rows = shuffled.iloc[:n_val].assign(split="val")
        train_rows = shuffled.iloc[n_val:].assign(split="train")
        rows.append(val_rows)
        rows.append(train_rows)

final = pd.concat(rows, ignore_index=True).drop(columns=["speaker_pool"])
final.to_csv("manifests/split_manifest.csv", index=False)

print("\n=== Row counts per split ===")
print(final["split"].value_counts())

print("\n=== Speaker counts per split ===")
for split_name, split_df in final.groupby("split"):
    print(f"{split_name}: {split_df['global_speaker_id'].nunique()} speakers")

train_speakers = set(final[final.split == "train"]["global_speaker_id"])
val_speakers = set(final[final.split == "val"]["global_speaker_id"])
test_speakers_actual = set(final[final.split == "test"]["global_speaker_id"])
print(
    f"\nOverlap train&test speakers (MUST be 0): {len(train_speakers & test_speakers_actual)}"
)
print(
    f"Overlap val&test speakers (MUST be 0): {len(val_speakers & test_speakers_actual)}"
)
