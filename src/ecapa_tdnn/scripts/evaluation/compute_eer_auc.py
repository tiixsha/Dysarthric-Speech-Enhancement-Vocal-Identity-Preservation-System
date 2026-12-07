# compute_eer_auc.py
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d

results = pd.read_csv("manifests/baseline_similarity_results.csv")
results["label"] = (results["pair_type"] == "same").astype(int)  # 1 = same speaker, 0 = different

def compute_eer_auc(df):
    if df["label"].nunique() < 2:
        return None, None, len(df)
    fpr, tpr, thresholds = roc_curve(df["label"], df["similarity"])
    auc = roc_auc_score(df["label"], df["similarity"])
    fnr = 1 - tpr
    eer = brentq(lambda x: interp1d(fpr, fnr - fpr)(x), 0.0, 1.0)
    return eer, auc, len(df)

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