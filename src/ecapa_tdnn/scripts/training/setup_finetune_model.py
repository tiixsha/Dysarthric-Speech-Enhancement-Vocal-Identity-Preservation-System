# setup_finetune_model.py
import torch
import torch.nn as nn
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

N_TRAIN_SPEAKERS = 37

classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY,
)
embedding_model = classifier.mods.embedding_model

# Everything loads frozen by default (inference-oriented wrapper) -
# start fully frozen, then explicitly unfreeze only what we want trainable.
for param in embedding_model.parameters():
    param.requires_grad = False

for param in embedding_model.blocks[2].parameters():
    param.requires_grad = True
for param in embedding_model.blocks[3].parameters():
    param.requires_grad = True
for param in embedding_model.mfa.parameters():
    param.requires_grad = True
for param in embedding_model.asp.parameters():
    param.requires_grad = True
for param in embedding_model.asp_bn.parameters():
    param.requires_grad = True
for param in embedding_model.fc.parameters():
    param.requires_grad = True

new_head = nn.Linear(192, N_TRAIN_SPEAKERS)

frozen_params = sum(p.numel() for p in embedding_model.parameters() if not p.requires_grad)
trainable_params = sum(p.numel() for p in embedding_model.parameters() if p.requires_grad)
head_params = sum(p.numel() for p in new_head.parameters())

print(f"Frozen (embedding_model):    {frozen_params:,}")
print(f"Trainable (embedding_model): {trainable_params:,}")
print(f"New head params:             {head_params:,}")
print(f"Total trainable (backbone + head): {trainable_params + head_params:,}")

print("\nPer-block requires_grad check:")
for i, block in enumerate(embedding_model.blocks):
    states = set(p.requires_grad for p in block.parameters())
    print(f"  blocks[{i}]: requires_grad = {states}")
for name in ["mfa", "asp", "asp_bn", "fc"]:
    module = getattr(embedding_model, name)
    states = set(p.requires_grad for p in module.parameters())
    print(f"  {name}: requires_grad = {states}")