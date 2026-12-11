"""
Isolated check: does encoder.mods.embedding_model's `lengths` argument expect
a relative fraction (0,1] of the padded length, or an absolute frame count?

We build one batch with two copies of the SAME utterance: one padded with a
lot of trailing silence, one left short (no padding). If `lengths` correctly
masks padding, both should produce nearly identical embeddings (cosine
similarity close to 1.0), because the only difference between them is
padding, not content. If lengths is being interpreted wrong, the padded
one's embedding will be pulled off course by the silence and similarity
will visibly drop.
"""

import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
encoder.to(DEVICE)
encoder.eval()

torch.manual_seed(0)
real_signal = torch.randn(
    16000
)  # 1 second of "speech" (noise stand-in, fine for a masking check)
silence_pad = torch.zeros(16000)  # 1 more second of silence appended

short_clip = real_signal.clone()
padded_clip = torch.cat(
    [real_signal, silence_pad]
)  # same content + 1s of trailing silence

batch = torch.stack(
    [padded_clip, padded_clip.clone()]
)  # [2, 32000] — identical tensors, we vary only the lengths we tell the model about each
# clip 0 has real content in first 16000 samples then we pretend the rest doesn't exist
# clip 1 is literally the same tensor - use lengths to tell the model how much is real

print("--- Trying relative-fraction convention (0,1] ---")
lengths_relative = torch.tensor(
    [16000 / 32000, 32000 / 32000]
)  # clip 0 is 50% real, clip 1 is 100% real
with torch.no_grad():
    feats = encoder.mods.compute_features(batch.to(DEVICE))
    emb = encoder.mods.embedding_model(feats, lengths_relative.to(DEVICE)).squeeze(1)
sim = F.cosine_similarity(emb[0:1], emb[1:2]).item()
print(
    f"Cosine similarity between (real+silence, masked as 50% real) vs (real+silence, masked as 100% real): {sim:.4f}"
)
print(
    "If lengths correctly masks padding, these two should NOT be similar (we told it two different things about the same audio) -- expected LOW similarity here, confirming the argument does something."
)

print("\n--- Reference: full-length clip, no padding at all ---")
with torch.no_grad():
    feats_ref = encoder.mods.compute_features(short_clip.unsqueeze(0).to(DEVICE))
    emb_ref = encoder.mods.embedding_model(
        feats_ref, torch.tensor([1.0]).to(DEVICE)
    ).squeeze(1)
sim_to_ref = F.cosine_similarity(emb[0:1], emb_ref).item()
print(
    f"Cosine similarity: (real content only, lengths=0.5 i.e. told 'half is padding') vs (same real content, no padding at all): {sim_to_ref:.4f}"
)
print(
    "If lengths=0.5 correctly masks out the trailing silence we appended, this should be close to 1.0"
)
print(
    "(both represent the same underlying 1s of real signal, just described differently)"
)
