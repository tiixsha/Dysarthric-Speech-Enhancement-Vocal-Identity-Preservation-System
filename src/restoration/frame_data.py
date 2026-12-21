"""Aligned cache and dataset for the frame-level restorer (`frame_model`).

Takes caches made by `restoration.data` / `restoration.uaspeech` and adds, per
clip, the target Mel warped onto the source timing and the source's HuBERT states:

    <cache>/aligned/<uid>.npz   src, tgt [80, T] log-Mel; hubert [T_h, 768] float16
    <cache>/aligned.csv         index.csv rows + `similarity` of the alignment

    python -m restoration.frame_data <cache_dir> <manifest.csv>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from common.audio import load_audio_16k, trim_silence
from common.mel import HOP_SECONDS, compute_log_mel
from restoration.align import HUBERT_FPS, HubertFeatures, align_to_source, warp
from restoration.data import _trim_target, resolve_data_path

MIN_SIMILARITY = 0.15  # below this DTW found no believable match; drop the pair


def build_aligned_cache(cache_dir: Path, manifest_path: Path) -> Path:
    cache = Path(cache_dir)
    (cache / "aligned").mkdir(exist_ok=True)
    index = pd.read_csv(cache / "index.csv")
    manifest = pd.read_csv(manifest_path)
    if len(index) != len(manifest):
        raise ValueError("index.csv and the manifest do not describe the same rows")
    hubert = HubertFeatures()
    sims = []
    rows = zip(index.itertuples(), manifest.to_dict("records"), strict=True)
    for row, m in tqdm(rows, total=len(index), desc="Aligning", mininterval=30):
        src_audio = trim_silence(
            load_audio_16k(resolve_data_path(m["dysarthric_wav_path"]))
        )
        control = m.get("control_wav_path")
        tgt_audio = _trim_target(
            load_audio_16k(resolve_data_path(m["clean_target_wav_path"])),
            load_audio_16k(resolve_data_path(control))
            if isinstance(control, str)
            else None,
        )
        with np.load(cache / "mels" / f"{row.uid}.npz") as z:
            src = z["src"]
        tgt = compute_log_mel(tgt_audio)
        src_feat = hubert(src_audio)
        pos, sim = align_to_source(
            src_feat, hubert(tgt_audio), src.shape[1], tgt.shape[1]
        )
        np.savez(
            cache / "aligned" / f"{row.uid}.npz",
            src=src,
            tgt=warp(tgt, pos),
            hubert=src_feat.astype(np.float16),
        )
        sims.append(sim)
    index["similarity"] = sims
    index.to_csv(cache / "aligned.csv", index=False)
    return cache / "aligned.csv"


def hubert_to_mel_rate(hubert: np.ndarray, n_frames: int) -> np.ndarray:
    """[T_h, 768] at 50 fps -> [n_frames, 768] at the Mel frame rate."""
    pos = np.arange(n_frames) * HOP_SECONDS * HUBERT_FPS
    return warp(hubert.astype(np.float32).T, np.clip(pos, 0, len(hubert) - 1)).T


class AlignedDataset(Dataset):
    """Items: (src [T, 80], tgt [T, 80], hubert [T, 768], spk [192]); raw log-Mel."""

    def __init__(
        self, cache_dir: str | Path, split: str, max_frames: int = 800
    ) -> None:
        self.cache = Path(cache_dir)
        idx = pd.read_csv(self.cache / "aligned.csv")
        keep = (
            (idx["split"] == split)
            & (idx["src_frames"] <= max_frames)
            & (idx["similarity"] >= MIN_SIMILARITY)
        )
        self.index = idx[keep].reset_index(drop=True)
        with np.load(self.cache / "speakers.npz") as z:
            self.speakers = {k: torch.from_numpy(z[k]) for k in z.files}

    def __len__(self) -> int:
        return len(self.index)

    def lengths(self) -> list[int]:
        return self.index["src_frames"].tolist()

    def __getitem__(self, i: int) -> tuple[torch.Tensor, ...]:
        uid, spk = self.index.at[i, "uid"], self.index.at[i, "speaker"]
        with np.load(self.cache / "aligned" / f"{uid}.npz") as z:
            src, tgt, hub = z["src"], z["tgt"], z["hubert"]
        return (
            torch.from_numpy(src.T.astype(np.float32)),
            torch.from_numpy(tgt.T.astype(np.float32)),
            torch.from_numpy(hubert_to_mel_rate(hub, src.shape[1])),
            self.speakers[str(spk)],
        )


def collate_aligned(batch: list[tuple[torch.Tensor, ...]]) -> dict[str, torch.Tensor]:
    src, tgt, hub, spk = zip(*batch, strict=True)
    pad = torch.nn.utils.rnn.pad_sequence
    return {
        "src": pad(src, batch_first=True),
        "tgt": pad(tgt, batch_first=True),
        "hubert": pad(hub, batch_first=True),
        "spk": torch.stack(spk),
        "lengths": torch.tensor([len(s) for s in src]),
    }


def mel_stats(datasets: list[AlignedDataset]) -> dict[str, torch.Tensor]:
    """Per-bin mean/std of sources and targets (they differ: pre-emphasis)."""
    out = {}
    for j, name in enumerate(("src", "tgt")):
        n, s1, s2 = 0, torch.zeros(80).double(), torch.zeros(80).double()
        for ds in datasets:
            for i in range(0, len(ds), 4):
                x = ds[i][j].double()
                n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + (x**2).sum(0)
        mean = s1 / n
        out[f"{name}_mean"] = mean.float()
        out[f"{name}_std"] = (s2 / n - mean**2).clamp_min(1e-4).sqrt().float()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Align targets to sources")
    p.add_argument("cache_dir", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    idx = pd.read_csv(build_aligned_cache(a.cache_dir, a.manifest))
    idx["speaker_src"] = idx["uid"].str.extract(r"^\d+_((?:torgo|uaspeech)_\w+?)_")[0]
    print(idx.groupby("speaker_src")["similarity"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
