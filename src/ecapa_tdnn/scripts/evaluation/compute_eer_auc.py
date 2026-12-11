"""Compute EER and ROC-AUC from similarity results CSV."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, roc_curve

from common.config import PATHS


def compute_eer_auc(df: pd.DataFrame):
    if df["label"].nunique() < 2:
        return None, None, len(df)
    fpr, tpr, _thresholds = roc_curve(df["label"], df["similarity"])
    auc = roc_auc_score(df["label"], df["similarity"])
    fnr = 1 - tpr
    eer = brentq(lambda x: interp1d(fpr, fnr - fpr)(x), 0.0, 1.0)
    return eer, auc, len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute EER and AUC from CSV")
    parser.add_argument(
        "--results",
        type=Path,
        default=PATHS.ecapa_baseline_results,
    )
    args = parser.parse_args()

    results = pd.read_csv(args.results)
    results["label"] = (results["pair_type"] == "same").astype(int)

    print("=== Overall ===")
    eer, auc, n = compute_eer_auc(results)
    print(f"n={n}, EER={eer:.4f}, AUC={auc:.4f}")

    print("\n=== By dataset ===")
    for name, group_df in results.groupby("dataset"):
        eer, auc, n = compute_eer_auc(group_df)
        print(f"{name}: n={n}, EER={eer:.4f}, AUC={auc:.4f}")

    print("\n=== By group (typical vs dysarthric) ===")
    for name, group_df in results.groupby("group"):
        eer, auc, n = compute_eer_auc(group_df)
        print(f"{name}: n={n}, EER={eer:.4f}, AUC={auc:.4f}")


if __name__ == "__main__":
    main()
