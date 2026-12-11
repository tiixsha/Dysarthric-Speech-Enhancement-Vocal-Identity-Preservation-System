# inspect_model_layers.py
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY,
)

embedding_model = classifier.mods.embedding_model

print("=== Top-level named children of embedding_model ===\n")
for name, module in embedding_model.named_children():
    n_params = sum(p.numel() for p in module.parameters())
    print(f"{name:30s} {type(module).__name__:25s} params: {n_params:,}")

print(
    f"\nTotal embedding_model params: {sum(p.numel() for p in embedding_model.parameters()):,}"
)

print("\n=== All available modules in classifier.mods ===")
for name in classifier.mods.keys():
    print(f"  {name}")
