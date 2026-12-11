# baseline_similarity_check.py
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
manifest = pd.read_csv("manifests/split_manifest.csv")
train_df = manifest[manifest["split"] == "train"]

speaker_counts = train_df["global_speaker_id"].value_counts()
speaker_A = speaker_counts.index[0]
speaker_B = speaker_counts.index[1]

a_files = train_df[train_df["global_speaker_id"] == speaker_A]["file_path"].tolist()[:2]
b_files = train_df[train_df["global_speaker_id"] == speaker_B]["file_path"].tolist()[:1]


def get_embedding(path):
    signal, fs = torchaudio.load(path)
    emb = classifier.encode_batch(signal)
    return emb.squeeze()  # shape (192,)


emb_A1 = get_embedding(a_files[0])
emb_A2 = get_embedding(a_files[1])
emb_B1 = get_embedding(b_files[0])

print(f"Embedding shape: {emb_A1.shape}")

cos = torch.nn.CosineSimilarity(dim=0)
print(
    f"\nSpeaker A ({speaker_A}) vs itself, 2 utterances: {cos(emb_A1, emb_A2).item():.4f}"
)
print(
    f"Speaker A vs Speaker B ({speaker_B}), different speakers: {cos(emb_A1, emb_B1).item():.4f}"
)
