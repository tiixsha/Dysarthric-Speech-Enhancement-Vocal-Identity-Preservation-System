# inspect_blocks.py
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY,
)

blocks = classifier.mods.embedding_model.blocks

print(f"Number of blocks: {len(blocks)}\n")
for i, block in enumerate(blocks):
    n_params = sum(p.numel() for p in block.parameters())
    print(f"blocks[{i}]: {type(block).__name__:20s} params: {n_params:,}")

print(
    "\n=== classifier module (VoxCeleb's original head - NOT reusable for our speakers) ==="
)
print(classifier.mods.classifier)
