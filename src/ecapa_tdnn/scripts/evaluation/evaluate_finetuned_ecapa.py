"""Evaluate pretrained vs. fine-tuned ECAPA-TDNN on the speaker-disjoint test split."""

import random
from pathlib import Path

import pandas as pd
import torch
import torchaudio
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, roc_curve
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

from common.config import PATHS

SEED = 42
N_SAME_PAIRS = 500
N_DIFF_PAIRS = 500
CHECKPOINT_PATH = PATHS.ecapa_checkpoint_path
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_audio_path(raw_path: str, data_root: Path) -> str:
    p = Path(raw_path)
    if p.exists():
        return str(p)
    norm = raw_path.replace("\\", "/")
    if "processed_audio/" in norm:
        rel = "processed_audio/" + norm.split("processed_audio/", 1)[1]
        candidate = data_root / rel
        if candidate.exists():
            return str(candidate)
    return str(p)


def compute_eer_auc(df: pd.DataFrame):
    if df["label"].nunique() < 2:
        return None, None, len(df)
    fpr, tpr, _ = roc_curve(df["label"], df["similarity"])
    auc = roc_auc_score(df["label"], df["similarity"])
    fnr = 1 - tpr
    eer = brentq(lambda x: interp1d(fpr, fnr - fpr)(x), 0.0, 1.0)
    return eer, auc, len(df)


@torch.no_grad()
def evaluate_model(classifier, pairs, meta, data_root):
    cos = torch.nn.CosineSimilarity(dim=0)
    cache = {}

    def get_emb(path: str):
        if path not in cache:
            resolved = resolve_audio_path(path, data_root)
            signal, fs = torchaudio.load(resolved)
            if signal.shape[0] > 1:
                signal = signal[:1]
            if fs != 16000:
                signal = torchaudio.functional.resample(signal, fs, 16000)
            signal = signal.to(DEVICE)
            cache[path] = classifier.encode_batch(signal).squeeze().cpu()
        return cache[path]

    rows = []
    for pair_type, f1, f2 in pairs:
        sim = cos(get_emb(f1), get_emb(f2)).item()
        rows.append(
            {
                "pair_type": pair_type,
                "label": 1 if pair_type == "same" else 0,
                "similarity": sim,
                "dataset": meta[f1]["dataset"],
                "group": meta[f1]["group"],
            }
        )
    return pd.DataFrame(rows)


def print_summary(title: str, df: pd.DataFrame):
    print(f"\n==================== {title} ====================")
    eer, auc, n = compute_eer_auc(df)
    same_mean = df[df["pair_type"] == "same"]["similarity"].mean()
    diff_mean = df[df["pair_type"] == "diff"]["similarity"].mean()
    print(
        f"Overall (n={n}): EER={eer:.4f}, AUC={auc:.4f}, same_cos={same_mean:.4f}, diff_cos={diff_mean:.4f}"
    )
    for col in ["dataset", "group"]:
        for name, grp in df.groupby(col):
            e, a, cnt = compute_eer_auc(grp)
            s_m = grp[grp["pair_type"] == "same"]["similarity"].mean()
            print(
                f"  {col}={name} (n={cnt}): EER={e:.4f}, AUC={a:.4f}, same_cos={s_m:.4f}"
            )


def main():
    manifest_path = PATHS.ecapa_split_manifest.resolve()
    data_root = manifest_path.parent.parent
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].copy()

    random.seed(SEED)
    speaker_files = (
        test_df.groupby("global_speaker_id")["file_path"].apply(list).to_dict()
    )
    eligible = [s for s, files in speaker_files.items() if len(files) >= 2]
    all_speakers = list(speaker_files.keys())

    pairs = []
    for _ in range(N_SAME_PAIRS):
        spk = random.choice(eligible)
        f1, f2 = random.sample(speaker_files[spk], 2)
        pairs.append(("same", f1, f2))
    for _ in range(N_DIFF_PAIRS):
        s1, s2 = random.sample(all_speakers, 2)
        f1 = random.choice(speaker_files[s1])
        f2 = random.choice(speaker_files[s2])
        pairs.append(("diff", f1, f2))

    meta = test_df.set_index("file_path")[["dataset", "group"]].to_dict("index")

    # 1. Pretrained baseline on test split
    baseline = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PATHS.ecapa_pretrained_dir),
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": DEVICE},
    )
    baseline.eval()
    base_res = evaluate_model(baseline, pairs, meta, data_root)
    print_summary("Pretrained Baseline (Test Split)", base_res)

    # 2. Fine-tuned model on test split
    finetuned = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PATHS.ecapa_pretrained_dir),
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": DEVICE},
    )
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    finetuned.mods.embedding_model.load_state_dict(ckpt["encoder_state"])
    finetuned.eval()
    ft_res = evaluate_model(finetuned, pairs, meta, data_root)
    print_summary(f"Fine-Tuned Epoch {ckpt['epoch'] + 1} (Test Split)", ft_res)
    ft_res.to_csv(PATHS.ecapa_finetuned_test_results, index=False)


if __name__ == "__main__":
    main()
