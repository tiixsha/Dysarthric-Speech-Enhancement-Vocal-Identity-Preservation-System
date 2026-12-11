# aam_softmax_head.py
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    def __init__(self, embedding_dim=192, n_speakers=37, margin=0.2, scale=30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_speakers, embedding_dim))
        nn.init.xavier_normal_(self.weight)
        self.margin = margin
        self.scale = scale
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)

    def forward(self, embeddings, labels):
        embeddings = F.normalize(embeddings, dim=1)
        weight = F.normalize(self.weight, dim=1)
        cosine = F.linear(embeddings, weight)
        sine = torch.sqrt((1.0 - torch.clamp(cosine**2, 0, 1.0 - 1e-6)).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        output = output * self.scale
        return output


if __name__ == "__main__":
    head = AAMSoftmax(embedding_dim=192, n_speakers=37, margin=0.2, scale=30.0)
    fake_embeddings = torch.randn(8, 192)
    fake_labels = torch.randint(0, 37, (8,))

    logits = head(fake_embeddings, fake_labels)
    print(f"Output shape: {logits.shape}  (expect: torch.Size([8, 37]))")

    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, fake_labels)
    print(f"Loss with scale=30: {loss.item():.4f}")

    unscaled_logits = logits / head.scale
    unscaled_loss = loss_fn(unscaled_logits, fake_labels)
    print(
        f"Same logits with scale divided back out: {unscaled_loss.item():.4f}  (expect: close to ln(37) = {math.log(37):.4f})"
    )
    print(f"Logit std (post-scale): {logits.std().item():.4f}")

    n_params = sum(p.numel() for p in head.parameters())
    print(f"Head params: {n_params:,}  (expect: 37 * 192 = {37 * 192:,})")
