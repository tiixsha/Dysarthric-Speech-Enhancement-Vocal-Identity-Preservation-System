"""Train and test the text intent classifier.

    python -m intent_classifier.text_train

The epoch and the alert threshold are chosen on the validation sentences. The test
sentences are used once, for the final numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.config import PATHS
from intent_classifier.model import ALL_INTENT_CLASSES
from intent_classifier.text_data import build_text_dataset
from intent_classifier.text_model import (
    NONE_INDEX,
    TextIntentClassifier,
    WordVectors,
    build_text_net,
    predict,
)

# Sentences drawn per epoch, with repeats, for each emergency class and for the tricky
# "none" sentences. Ordinary sentences are each used once.
DRAWS_PER_CLASS = 500
DRAWS_TRICKY = 2500
# Limits on false alerts, as a share of ordinary validation sentences and short pieces.
MAX_FALSE_ALERTS = {"clinc": 0.003, "short": 0.01}


def emergency_scores(probs: torch.Tensor) -> np.ndarray:
    return 1.0 - probs[:, NONE_INDEX].numpy()


def pick_threshold(scores: np.ndarray, df: pd.DataFrame) -> float:
    """The lowest threshold that keeps false alerts within the limits.
    Lowest, because a missed emergency is worse than a false alert."""
    threshold = max(
        float(np.quantile(scores[(df["source"] == s).to_numpy()], 1.0 - limit))
        for s, limit in MAX_FALSE_ALERTS.items()
    )
    return min(max(threshold, 0.05), 0.95)


def report(scores: np.ndarray, probs: torch.Tensor, df: pd.DataFrame, t: float) -> dict:
    labels = df["label"].to_numpy()
    emergency = labels != "none"
    alert = scores >= t
    top = np.array(ALL_INTENT_CLASSES)[probs[:, :NONE_INDEX].argmax(1).numpy()]
    hard = (df["source"] == "hard").to_numpy()
    ordinary = (df["source"] == "clinc").to_numpy()
    short = (df["source"] == "short").to_numpy()
    recall = {
        c: float((alert & (top == c))[labels == c].mean())
        for c in ALL_INTENT_CLASSES[:NONE_INDEX]
    }
    return {
        "alert_recall": float(alert[emergency].mean()),
        "right_class_recall": float(np.mean(list(recall.values()))),
        "false_alerts_ordinary": float(alert[ordinary].mean()),
        "false_alerts_short": float(alert[short].mean()),
        "false_alerts_tricky": float(alert[hard].mean()),
        "recall_by_class": recall,
        "missed": df["text"][emergency & ~alert].tolist(),
        "false_tricky": df["text"][hard & alert].tolist(),
    }


def train(
    out_path: Path = PATHS.intent_text_checkpoint_path,
    epochs: int = 12,
    seed: int = 0,
    df: pd.DataFrame | None = None,
    word_vectors=None,
    device: str | None = None,
) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    df = df if df is not None else build_text_dataset()
    word_vectors = word_vectors or WordVectors(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr, va = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val"))
    x_tr, x_va = (word_vectors(d["text"].tolist()) for d in (tr, va))
    y_tr = torch.tensor([ALL_INTENT_CLASSES.index(c) for c in tr["label"]])
    tricky = np.flatnonzero((tr["source"] == "hard").to_numpy())
    by_class = [
        np.flatnonzero((tr["label"] == c).to_numpy())
        for c in ALL_INTENT_CLASSES[:NONE_INDEX]
    ]
    ordinary = np.flatnonzero(tr["source"].isin(["clinc", "short"]).to_numpy())

    net = build_text_net().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.02)
    best = (-np.inf, None, None)
    for epoch in range(epochs):
        net.train()
        order = np.concatenate(
            [
                ordinary,
                rng.choice(tricky, DRAWS_TRICKY),
                *(rng.choice(rows, DRAWS_PER_CLASS) for rows in by_class),
            ]
        )
        rng.shuffle(order)
        for i in range(0, len(order), 128):
            rows = order[i : i + 128].tolist()
            loss = loss_fn(predict(net, [x_tr[j] for j in rows]), y_tr[rows].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()

        net.eval()
        with torch.no_grad():
            probs = torch.cat(
                [
                    predict(net, x_va[i : i + 256]).softmax(-1).cpu()
                    for i in range(0, len(x_va), 256)
                ]
            )
        scores = emergency_scores(probs)
        threshold = pick_threshold(scores, va)
        r = report(scores, probs, va, threshold)
        # A missed emergency counts twice as much as a false alert on a tricky sentence.
        value = 2 * r["right_class_recall"] - r["false_alerts_tricky"]
        print(
            f"epoch {epoch + 1}: threshold {threshold:.2f}, right class "
            f"{r['right_class_recall']:.1%}, tricky false alerts "
            f"{r['false_alerts_tricky']:.1%}"
        )
        if value > best[0]:
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best = (value, state, threshold)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best[1], "threshold": best[2]}, out_path)
    return out_path


def test(path: Path, df: pd.DataFrame | None = None, word_vectors=None) -> dict:
    df = df if df is not None else build_text_dataset()
    te = df[df["split"] == "test"].reset_index(drop=True)
    model = TextIntentClassifier(path, word_vectors=word_vectors)
    probs = model.probabilities(te["text"].tolist())
    return report(emergency_scores(probs), probs, te, model.threshold)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the text intent classifier")
    p.add_argument("--out", type=Path, default=PATHS.intent_text_checkpoint_path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-test", action="store_true", help="skip the test sentences")
    a = p.parse_args()
    path = train(a.out, a.epochs, a.seed)
    print(f"\nSaved {path}")
    if a.no_test:
        return
    print("Test sentences (wordings not used in training):")
    for name, value in test(path).items():
        print(
            f"  {name}: {value:.1%}"
            if isinstance(value, float)
            else f"  {name}: {value}"
        )


if __name__ == "__main__":
    main()
