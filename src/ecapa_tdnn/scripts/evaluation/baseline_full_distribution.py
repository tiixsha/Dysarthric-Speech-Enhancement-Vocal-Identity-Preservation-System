# baseline_full_distribution.py
import random

import pandas as pd
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY,
)

SEED = 42
random.seed(SEED)
N_SAME_PAIRS = 300
N_DIFF_PAIRS = 300

manifest = pd.read_csv("manifests/split_manifest.csv")
train_df = manifest[manifest["split"] == "train"].copy()

cos = torch.nn.CosineSimilarity(dim=0)


def get_embedding(path):
    signal, fs = torchaudio.load(path)
    return classifier.encode_batch(signal).squeeze()


embedding_cache = {}


def cached_embedding(path):
    if path not in embedding_cache:
        embedding_cache[path] = get_embedding(path)
    return embedding_cache[path]


speaker_files = train_df.groupby("global_speaker_id")["file_path"].apply(list).to_dict()
eligible_speakers = [s for s, files in speaker_files.items() if len(files) >= 2]

same_pairs = []
for _ in range(N_SAME_PAIRS):
    spk = random.choice(eligible_speakers)
    f1, f2 = random.sample(speaker_files[spk], 2)
    same_pairs.append((spk, f1, f2))

all_speakers = list(speaker_files.keys())
diff_pairs = []
for _ in range(N_DIFF_PAIRS):
    spk1, spk2 = random.sample(all_speakers, 2)
    f1 = random.choice(speaker_files[spk1])
    f2 = random.choice(speaker_files[spk2])
    diff_pairs.append((spk1, spk2, f1, f2))

rows = []
meta = train_df.set_index("file_path")[["dataset", "group"]].to_dict("index")

print("Computing same-speaker similarities...")
for i, (_spk, f1, f2) in enumerate(same_pairs):
    if i % 50 == 0:
        print(f"  {i}/{N_SAME_PAIRS}")
    sim = cos(cached_embedding(f1), cached_embedding(f2)).item()
    rows.append(
        {
            "pair_type": "same",
            "similarity": sim,
            "dataset": meta[f1]["dataset"],
            "group": meta[f1]["group"],
        }
    )

print("Computing different-speaker similarities...")
for i, (_spk1, _spk2, f1, f2) in enumerate(diff_pairs):
    if i % 50 == 0:
        print(f"  {i}/{N_DIFF_PAIRS}")
    sim = cos(cached_embedding(f1), cached_embedding(f2)).item()
    rows.append(
        {
            "pair_type": "diff",
            "similarity": sim,
            "dataset": meta[f1]["dataset"],
            "group": meta[f1]["group"],
        }
    )

results = pd.DataFrame(rows)
results.to_csv("manifests/baseline_similarity_results.csv", index=False)

print("\n=== Overall ===")
print(results.groupby("pair_type")["similarity"].describe())
print("\n=== By dataset ===")
print(
    results.groupby(["dataset", "pair_type"])["similarity"].describe()[
        ["mean", "std", "min", "max"]
    ]
)
print("\n=== By group (typical vs dysarthric) ===")
print(
    results.groupby(["group", "pair_type"])["similarity"].describe()[
        ["mean", "std", "min", "max"]
    ]
)
