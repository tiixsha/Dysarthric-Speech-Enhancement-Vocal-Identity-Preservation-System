import argparse
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import torch.nn as nn
from sklearn.metrics import roc_curve
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.config import PATHS
from ecapa_tdnn.scripts.training.aam_softmax_head import AAMSoftmax
from ecapa_tdnn.scripts.training.length_bucket_sampler import LengthBucketSampler
from ecapa_tdnn.scripts.training.speaker_dataset import (
    SpeakerDataset,
    collate_variable_length,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE_LR = 1e-5
HEAD_LR = 2e-4
N_EPOCHS = 5
BATCH_SIZE = 8
VAL_PAIRS_PER_CLASS = 20  # matches baseline (300 same + 300 diff)
CHECKPOINT_PATH = PATHS.ecapa_checkpoint_path
LAST_CHECKPOINT_PATH = PATHS.ecapa_dir / "checkpoints" / "ecapa_last.pt"


def compute_eer(same_scores, diff_scores):
    """Same EER computation as the baseline script, so numbers are comparable."""
    y_true = np.concatenate([np.ones(len(same_scores)), np.zeros(len(diff_scores))])
    y_score = np.concatenate([same_scores, diff_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return eer


@torch.no_grad()
def validate(encoder, val_ds, device):
    """Extract embeddings for the val split, sample same/diff pairs, return EER."""
    encoder.eval()

    by_speaker = {}
    for i in range(len(val_ds)):
        _, _, label = val_ds[i]
        by_speaker.setdefault(label, []).append(i)

    speakers = [s for s, idxs in by_speaker.items() if len(idxs) >= 2]

    def embed(idx):
        waveform, _, _ = val_ds[idx]
        waveform = waveform.unsqueeze(0).to(device)
        full_length = torch.tensor([1.0]).to(
            device
        )  # single clip, no padding, all real
        feats = encoder.mods.compute_features(waveform)
        feats = encoder.mods.mean_var_norm(feats, full_length)
        emb = encoder.mods.embedding_model(feats, full_length).squeeze()
        return emb.detach().cpu().numpy()

    rng = np.random.default_rng(42)  # fixed seed so val EER is comparable across epochs
    same_scores, diff_scores = [], []

    for _ in range(VAL_PAIRS_PER_CLASS):
        s = rng.choice(speakers)
        i1, i2 = rng.choice(by_speaker[s], size=2, replace=False)
        e1, e2 = embed(i1), embed(i2)
        same_scores.append(
            np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
        )

    for _ in range(VAL_PAIRS_PER_CLASS):
        s1, s2 = rng.choice(speakers, size=2, replace=False)
        i1 = rng.choice(by_speaker[s1])
        i2 = rng.choice(by_speaker[s2])
        e1, e2 = embed(i1), embed(i2)
        diff_scores.append(
            np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
        )

    encoder.train()
    same_arr = np.asarray(same_scores, dtype=np.float64)
    diff_arr = np.asarray(diff_scores, dtype=np.float64)
    if not np.isfinite(same_arr).all() or not np.isfinite(diff_arr).all():
        return float("nan")
    return compute_eer(same_arr, diff_arr)


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune ECAPA-TDNN on TORGO+UA-Speech"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from ecapa_last.pt"
    )
    args = parser.parse_args()

    # Disable cuDNN to avoid Windows 1D dilated-conv illegal memory access on variable lengths.
    torch.backends.cudnn.enabled = False

    train_ds = SpeakerDataset(
        PATHS.ecapa_split_manifest, split="train", max_duration_sec=4.0
    )
    val_ds = SpeakerDataset(
        PATHS.ecapa_split_manifest,
        split="val",
        speaker_to_idx=train_ds.speaker_to_idx,
    )

    train_sampler = LengthBucketSampler(
        train_ds.lengths, batch_size=BATCH_SIZE, shuffle=True
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=0,
        collate_fn=collate_variable_length,
    )

    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PATHS.ecapa_pretrained_dir),
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": DEVICE},
    )
    encoder.to(DEVICE)
    print(f"Running on device: {DEVICE}")

    # re-apply the same freeze/unfreeze split confirmed via requires_grad in the log
    for p in encoder.mods.embedding_model.blocks[0].parameters():
        p.requires_grad = False
    for p in encoder.mods.embedding_model.blocks[1].parameters():
        p.requires_grad = False
    for p in encoder.mods.embedding_model.blocks[2].parameters():
        p.requires_grad = True
    for p in encoder.mods.embedding_model.blocks[3].parameters():
        p.requires_grad = True
    for p in encoder.mods.embedding_model.mfa.parameters():
        p.requires_grad = True
    for p in encoder.mods.embedding_model.asp.parameters():
        p.requires_grad = True
    for p in encoder.mods.embedding_model.asp_bn.parameters():
        p.requires_grad = True
    for p in encoder.mods.embedding_model.fc.parameters():
        p.requires_grad = True

    head = AAMSoftmax(
        embedding_dim=192,
        n_speakers=len(train_ds.speaker_to_idx),
        margin=0.15,
        scale=30.0,
    ).to(DEVICE)

    backbone_params = [
        p for p in encoder.mods.embedding_model.parameters() if p.requires_grad
    ]
    all_trainable_params = backbone_params + list(head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)
    loss_fn = nn.CrossEntropyLoss()

    best_eer = float("inf")
    start_epoch = 0
    if args.resume and Path(LAST_CHECKPOINT_PATH).exists():
        last_ckpt = torch.load(
            LAST_CHECKPOINT_PATH, map_location=DEVICE, weights_only=False
        )
        encoder.mods.embedding_model.load_state_dict(last_ckpt["encoder_state"])
        head.load_state_dict(last_ckpt["head_state"])
        optimizer.load_state_dict(last_ckpt["optimizer_state"])
        scheduler.load_state_dict(last_ckpt["scheduler_state"])
        start_epoch = int(last_ckpt["epoch"]) + 1
        best_eer = float(last_ckpt.get("best_eer", float("inf")))
        print(f"Resumed from epoch {start_epoch} (best_eer={best_eer:.4f})")

    for epoch in range(start_epoch, N_EPOCHS):
        encoder.train()
        # Keep frozen normalization and early blocks in eval mode so running stats stay fixed.
        encoder.mods.mean_var_norm.eval()
        encoder.mods.embedding_model.blocks[0].eval()
        encoder.mods.embedding_model.blocks[1].eval()
        head.train()
        epoch_loss = 0.0
        steps_used = 0
        skipped_batches = 0

        for waveforms, lengths, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            waveforms = waveforms.to(DEVICE)
            lengths = lengths.to(DEVICE)
            labels = labels.to(DEVICE)

            feats = encoder.mods.compute_features(waveforms)
            feats = encoder.mods.mean_var_norm(feats, lengths)
            embeddings = encoder.mods.embedding_model(feats, lengths).squeeze(1)

            if not torch.isfinite(embeddings).all():
                skipped_batches += 1
                continue

            logits = head(embeddings, labels)
            loss = loss_fn(logits, labels)

            if not torch.isfinite(loss):
                skipped_batches += 1
                continue

            optimizer.zero_grad()
            loss.backward()

            grads_finite = all(
                torch.isfinite(p.grad).all()
                for p in all_trainable_params
                if p.grad is not None
            )
            if not grads_finite:
                optimizer.zero_grad()
                skipped_batches += 1
                continue

            torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            steps_used += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, steps_used)
        val_eer = validate(encoder, val_ds, DEVICE)

        print(
            f"Epoch {epoch + 1}/{N_EPOCHS}  train_loss={avg_loss:.4f}  "
            f"val_EER={val_eer:.4f}  (skipped={skipped_batches})"
        )

        if np.isfinite(val_eer) and val_eer < best_eer:
            best_eer = val_eer
            Path(CHECKPOINT_PATH).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "encoder_state": encoder.mods.embedding_model.state_dict(),
                    "head_state": head.state_dict(),
                    "epoch": epoch,
                    "val_eer": val_eer,
                },
                CHECKPOINT_PATH,
            )
            print(f"  -> new best, saved to {CHECKPOINT_PATH}")

        Path(LAST_CHECKPOINT_PATH).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "encoder_state": encoder.mods.embedding_model.state_dict(),
                "head_state": head.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_eer": best_eer,
            },
            LAST_CHECKPOINT_PATH,
        )

    print(
        f"\nBest val EER: {best_eer:.4f}  (baseline was 0.1733 overall / pretrained, unfine-tuned)"
    )


if __name__ == "__main__":
    main()
