"""Evaluate BiLSTM intent classifier on the test split (and optionally HiFi-GAN output)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from acquisition_preprocessing.feature_extraction import compute_mfcc
from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from common.interfaces import EMERGENCY_CLASSES
from common.mel import compute_log_mel
from intent_classifier.model import ALL_INTENT_CLASSES, BiLSTMIntentClassifier


def evaluate_intent(
    manifest_path: Path = PATHS.intent_manifest,
    checkpoint_path: Path = PATHS.intent_checkpoint_path,
    through_vocoder: bool = False,
) -> None:
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    clf = BiLSTMIntentClassifier(checkpoint_path=checkpoint_path)

    vocoder = None
    if through_vocoder:
        from vocoder.hifigan import HiFiGANVocoder

        vocoder = HiFiGANVocoder(device=clf.device)

    y_true, y_pred = [], []
    for _, row in test_df.iterrows():
        wav = load_audio_16k(row["file_path"])
        mel = compute_log_mel(wav, TARGET_SAMPLE_RATE)
        if vocoder is not None:
            recon = vocoder.vocode(mel)
            mel = compute_log_mel(recon, TARGET_SAMPLE_RATE)
        mfcc = compute_mfcc(mel)
        res = clf.classify(mfcc)
        y_true.append(str(row["label"]))
        y_pred.append(res.predicted_class)

    print("\n=== Classification Report (Test Split) ===")
    print(
        classification_report(
            y_true, y_pred, labels=list(ALL_INTENT_CLASSES), zero_division=0
        )
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(ALL_INTENT_CLASSES))
    em_recalls = []
    for i, _cls in enumerate(EMERGENCY_CLASSES):
        total = int(cm[i].sum())
        if total > 0:
            em_recalls.append(cm[i, i] / total)
    if em_recalls:
        print(f"Macro Emergency Recall: {float(np.mean(em_recalls)):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BiLSTM intent classifier")
    parser.add_argument("--manifest", type=Path, default=PATHS.intent_manifest)
    parser.add_argument("--checkpoint", type=Path, default=PATHS.intent_checkpoint_path)
    parser.add_argument("--through-vocoder", action="store_true")
    args = parser.parse_args()
    evaluate_intent(
        args.manifest, args.checkpoint, through_vocoder=args.through_vocoder
    )


if __name__ == "__main__":
    main()
