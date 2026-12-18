"""Train BiLSTM + Temporal Attention emergency intent classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from acquisition_preprocessing.feature_extraction import compute_mfcc
from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from common.mel import compute_log_mel
from intent_classifier.model import ALL_INTENT_CLASSES, BiLSTMIntentNet


class IntentMFCCDataset(Dataset):
    """Loads 16 kHz audio and extracts normalized [T, 120] MFCC sequences."""

    def __init__(self, manifest_path: Path, split: str, augment: bool = False) -> None:
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.class_to_idx = {c: i for i, c in enumerate(ALL_INTENT_CLASSES)}
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        row = self.df.iloc[idx]
        wav = load_audio_16k(row["file_path"])
        mel = compute_log_mel(wav, TARGET_SAMPLE_RATE)
        mfcc = compute_mfcc(mel)  # [120, T]
        feats = mfcc.T.copy()  # [T, 120]
        feats = (feats - feats.mean(axis=0, keepdims=True)) / (
            feats.std(axis=0, keepdims=True) + 1e-6
        )
        tensor = torch.from_numpy(feats)
        if self.augment:
            # Lightweight SpecAugment-style frequency & time masking
            if tensor.shape[0] > 8:
                t_len = int(np.random.randint(1, max(2, tensor.shape[0] // 6)))
                t0 = int(np.random.randint(0, tensor.shape[0] - t_len))
                tensor[t0 : t0 + t_len, :] = 0.0
            f_len = int(np.random.randint(1, 16))
            f0 = int(np.random.randint(0, 120 - f_len))
            tensor[:, f0 : f0 + f_len] = 0.0
        label = self.class_to_idx[str(row["label"])]
        return tensor, tensor.shape[0], label


def collate_mfcc_batch(batch):
    feats, lengths, labels = zip(*batch, strict=False)
    max_t = max(lengths)
    padded = torch.zeros(len(batch), max_t, feats[0].shape[1], dtype=torch.float32)
    for i, f in enumerate(feats):
        padded[i, : f.shape[0]] = f
    return (
        padded,
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_split(
    model: BiLSTMIntentNet, loader: DataLoader, device: str
) -> tuple[float, float]:
    model.eval()
    none_idx = ALL_INTENT_CLASSES.index("none")
    correct, total = 0, 0
    em_correct, em_total = 0, 0

    for x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)
        logits, _ = model(x, lengths=lengths)
        preds = logits.argmax(dim=-1)
        correct += int((preds == y).sum().item())
        total += len(y)
        em_mask = y != none_idx
        if em_mask.any():
            em_correct += int((preds[em_mask] == y[em_mask]).sum().item())
            em_total += int(em_mask.sum().item())

    acc = correct / max(1, total)
    em_recall = em_correct / max(1, em_total)
    return acc, em_recall


def train_intent_model(
    manifest_path: Path = PATHS.intent_manifest,
    checkpoint_path: Path = PATHS.intent_checkpoint_path,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = IntentMFCCDataset(manifest_path, "train", augment=True)
    val_ds = IntentMFCCDataset(manifest_path, "val", augment=False)

    # Balanced inverse-frequency class weights so rare emergency classes aren't drowned by 'none'
    counts = np.bincount(
        [train_ds.class_to_idx[str(lbl)] for lbl in train_ds.df["label"]],
        minlength=len(ALL_INTENT_CLASSES),
    ).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = torch.tensor(
        counts.sum() / (len(ALL_INTENT_CLASSES) * counts),
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_mfcc_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_mfcc_batch
    )

    model = BiLSTMIntentNet(num_classes=len(ALL_INTENT_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_recall = -1.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, lengths, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits, _ = model(x, lengths=lengths)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        val_acc, val_em_recall = evaluate_split(model, val_loader, device)
        avg_loss = total_loss / max(1, len(train_loader))
        print(
            f"Epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}  "
            f"val_acc={val_acc:.4f}  val_emergency_recall={val_em_recall:.4f}"
        )

        if np.isfinite(val_em_recall) and val_em_recall >= best_recall:
            best_recall = val_em_recall
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_emergency_recall": val_em_recall,
                    "classes": ALL_INTENT_CLASSES,
                },
                checkpoint_path,
            )
            print(f"  -> saved best checkpoint to {checkpoint_path}")

    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train BiLSTM emergency intent classifier"
    )
    parser.add_argument("--manifest", type=Path, default=PATHS.intent_manifest)
    parser.add_argument("--checkpoint", type=Path, default=PATHS.intent_checkpoint_path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_intent_model(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
