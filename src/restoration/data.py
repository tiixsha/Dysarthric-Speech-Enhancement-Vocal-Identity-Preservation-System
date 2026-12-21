"""Parallel-Mel cache, dataset and batching for restoration training.

`prepare_cache` reads the parallel manifest written by
`vits_digital_twin.vc_targets` (columns `global_speaker_id`, `split`,
`dysarthric_wav_path`, `clean_target_wav_path`, optional `secs_score`) and writes:

    <cache>/mels/<uid>.npz      src [80, T_in] and tgt [80, T_out] raw log-Mel
    <cache>/speakers.npz        one L2-normalised 192-dim embedding per speaker
    <cache>/stats.npz           per-bin mean/std over train frames
    <cache>/index.csv           uid, speaker, split, src_frames, tgt_frames, secs

Sources go through the same preprocessing as at inference
(`acquisition_preprocessing.preprocessing.run_pipeline`, which includes
pre-emphasis), so the model sees what the live pipeline gives it. Both sides are
trimmed of leading/trailing silence (the live input is VAD-trimmed); targets
are trimmed at the speech region of their TORGO control clip (see `_trim_target`).

    python -m restoration.data --manifest <parallel_manifest.csv> [--min-secs 0.3]
"""

from __future__ import annotations

import argparse
import hashlib
import random
from collections.abc import Callable, Iterator
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from common.audio import (
    ensure_float32_audio,
    float32_to_int16,
    load_audio_16k,
    speech_interval,
)
from common.audio import trim_silence as _trim
from common.config import PATHS
from common.mel import compute_log_mel

MAX_ENROLL_UTTS = 20
HOLDOUT_FRACTION = 0.12


def resolve_data_path(path: str | Path, data_dir: Path | None = None) -> Path:
    """Map an absolute path written on another machine onto this `data/` folder.

    Manifests store absolute paths such as
    `D:\\Work\\...\\data\\vits_targets\\vc_wav\\x.wav`. If that file doesn't
    exist here, everything after the last `data` component is re-rooted under
    `data_dir` (default `PATHS.data_dir`).
    """
    p = Path(path)
    if p.exists():
        return p
    parts = PureWindowsPath(str(path)).parts if "\\" in str(path) else p.parts
    lowered = [x.lower() for x in parts]
    if "data" in lowered:
        cut = len(lowered) - 1 - lowered[::-1].index("data")
        return Path(data_dir or PATHS.data_dir).joinpath(*parts[cut + 1 :])
    return p


def normalize_prompt(text: object) -> str:
    return " ".join(str(text).lower().split())


def is_heldout_prompt(text: object, fraction: float = HOLDOUT_FRACTION) -> bool:
    """Stable choice of prompts kept out of training for *every* speaker.

    The ECAPA split is per clip: 88% of its TORGO val clips have the same speaker
    saying the same prompt in train (repeats / second microphone), so it measures
    memorisation. Holding out whole prompts does not have that leak.
    """
    digest = hashlib.md5(normalize_prompt(text).encode()).hexdigest()
    return int(digest, 16) % 1000 < fraction * 1000


def _trim_target(target: np.ndarray, control: np.ndarray | None) -> np.ndarray:
    """Trim a FreeVC target using its *control* clip's speech region.

    TORGO control clips are fixed ~3 s windows with a clean silence floor;
    FreeVC keeps their timing but fills the silence with artefacts ~25 dB below
    the speech, so trimming the target itself fails. Map the control interval
    onto the target (lengths differ by a few ms) instead.
    """
    if control is None or len(control) == 0:
        return _trim(target)
    a, b = speech_interval(control)
    scale = len(target) / len(control)
    return target[int(a * scale) : max(int(a * scale) + 1, int(b * scale))]


def _preprocess(audio: np.ndarray) -> np.ndarray:
    from acquisition_preprocessing.preprocessing import run_pipeline

    out, _report = run_pipeline(float32_to_int16(audio), 16000)
    return ensure_float32_audio(out)


def prepare_cache(
    manifest_path: str | Path,
    cache_dir: str | Path,
    embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    preprocess: bool = True,
    min_secs: float | None = None,
    holdout_fraction: float | None = None,
    reuse_src_from: str | Path | None = None,
) -> Path:
    """Build the training cache; returns the path of `index.csv`.

    holdout_fraction: re-split train/val by prompt (see `is_heldout_prompt`).
    reuse_src_from: older cache of the same manifest rows whose preprocessed
        source Mels are copied instead of recomputed (they don't depend on targets).
    If the manifest has `target_speaker_id`, the pair is conditioned on that
    speaker, with the voiceprint taken from the target audio (real parallel pairs).
    """
    cache = Path(cache_dir)
    (cache / "mels").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_path)
    if min_secs is not None and "secs_score" in df.columns:
        df = df[df["secs_score"] >= min_secs].reset_index(drop=True)
    if embed_fn is None:
        from common.speaker import ECAPASpeakerEncoder

        encoder = ECAPASpeakerEncoder(
            pretrained_dir=PATHS.ecapa_pretrained_dir,
            checkpoint_path=PATHS.ecapa_checkpoint_path,
        )
        embed_fn = encoder.encode

    rows = []
    spk_embs: dict[str, list[np.ndarray]] = {}
    for i, r in tqdm(df.iterrows(), total=len(df), desc="Caching Mels"):
        src_spk = str(r["global_speaker_id"])
        own_target = isinstance(r.get("target_speaker_id"), str)
        spk = r["target_speaker_id"] if own_target else src_spk
        uid = f"{i:05d}_{src_spk}_{Path(r['dysarthric_wav_path']).stem}"
        src_audio = _trim(load_audio_16k(resolve_data_path(r["dysarthric_wav_path"])))
        control = None
        if "control_wav_path" in r and isinstance(r["control_wav_path"], str):
            ctrl_path = resolve_data_path(r["control_wav_path"])
            control = load_audio_16k(ctrl_path) if ctrl_path.exists() else None
        tgt_audio = _trim_target(
            load_audio_16k(resolve_data_path(r["clean_target_wav_path"])), control
        )
        if len(spk_embs.setdefault(spk, [])) < MAX_ENROLL_UTTS:
            voice = tgt_audio if own_target else src_audio
            spk_embs[spk].append(np.asarray(embed_fn(voice), dtype=np.float32))
        if reuse_src_from is not None:
            with np.load(Path(reuse_src_from) / "mels" / f"{uid}.npz") as z:
                src = z["src"]
        else:
            src = compute_log_mel(_preprocess(src_audio) if preprocess else src_audio)
        tgt = compute_log_mel(tgt_audio)
        split, text = r["split"], r.get("transcription", "")
        if holdout_fraction is not None:
            split = "val" if is_heldout_prompt(text, holdout_fraction) else "train"
        np.savez(cache / "mels" / f"{uid}.npz", src=src, tgt=tgt)
        rows.append(
            {
                "uid": uid,
                "speaker": spk,
                "split": split,
                "text": text,
                "src_frames": src.shape[1],
                "tgt_frames": tgt.shape[1],
                "secs": r.get("secs_score", np.nan),
            }
        )

    index = pd.DataFrame(rows)
    index_path = cache / "index.csv"
    index.to_csv(index_path, index=False)

    speakers = {}
    for spk, embs in spk_embs.items():
        mean = np.mean(embs, axis=0)
        speakers[spk] = (mean / max(np.linalg.norm(mean), 1e-8)).astype(np.float32)
    np.savez(cache / "speakers.npz", **speakers)

    train = index[index["split"] == "train"]
    if len(train) == 0:
        train = index
    s1 = np.zeros(80)
    s2 = np.zeros(80)
    count = 0
    for uid in train["uid"]:
        with np.load(cache / "mels" / f"{uid}.npz") as z:
            for key in ("src", "tgt"):
                m = z[key].astype(np.float64)
                s1 += m.sum(1)
                s2 += (m**2).sum(1)
                count += m.shape[1]
    mean = s1 / count
    std = np.sqrt(np.maximum(s2 / count - mean**2, 1e-6))
    np.savez(
        cache / "stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32)
    )
    return index_path


def load_stats(cache_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(cache_dir) / "stats.npz") as z:
        return z["mean"], z["std"]


class ParallelMelDataset(Dataset):
    """Items: (src [T_in, 80], tgt [T_out, 80], spk [192]); Mels normalised."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        max_frames: int = 1000,
        max_ratio: float = 5.0,
        stats_dir: str | Path | None = None,
    ) -> None:
        self.cache = Path(cache_dir)
        index = pd.read_csv(self.cache / "index.csv")
        index = index[index["split"] == split]
        ratio = index["tgt_frames"] / index["src_frames"]
        keep = (
            (index["src_frames"] <= max_frames)
            & (index["tgt_frames"] <= max_frames)
            & (ratio <= max_ratio)
            & (ratio >= 1.0 / max_ratio)
        )
        self.index = index[keep].reset_index(drop=True)
        self.mean, self.std = load_stats(stats_dir or self.cache)
        with np.load(self.cache / "speakers.npz") as z:
            self.speakers = {k: z[k] for k in z.files}

    def __len__(self) -> int:
        return len(self.index)

    def lengths(self) -> list[int]:
        return self.index["src_frames"].tolist()

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.index.iloc[i]
        with np.load(self.cache / "mels" / f"{row['uid']}.npz") as z:
            src = (z["src"].T - self.mean) / self.std
            tgt = (z["tgt"].T - self.mean) / self.std
        spk = self.speakers[str(row["speaker"])]
        return (
            torch.from_numpy(src.astype(np.float32)),
            torch.from_numpy(tgt.astype(np.float32)),
            torch.from_numpy(spk),
        )


def collate(batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict:
    srcs, tgts, spks = zip(*batch, strict=True)
    src_len = torch.tensor([s.shape[0] for s in srcs])
    tgt_len = torch.tensor([t.shape[0] for t in tgts])
    return {
        "src": torch.nn.utils.rnn.pad_sequence(srcs, batch_first=True),
        "tgt": torch.nn.utils.rnn.pad_sequence(tgts, batch_first=True),
        "spk": torch.stack(spks),
        "src_len": src_len,
        "tgt_len": tgt_len,
    }


class FrameBudgetSampler(Sampler[list[int]]):
    """Length-sorted batches capped at `max_frames` padded source frames."""

    def __init__(
        self, lengths: list[int], max_frames: int, shuffle: bool = True, seed: int = 0
    ) -> None:
        self.lengths = lengths
        self.max_frames = max_frames
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        self.batches: list[list[int]] = []
        cur: list[int] = []
        for i in order:
            if cur and lengths[i] * (len(cur) + 1) > max_frames:
                self.batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            self.batches.append(cur)

    def __iter__(self) -> Iterator[list[int]]:
        batches = list(self.batches)
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return len(self.batches)


def main() -> None:
    p = argparse.ArgumentParser(description="Build the restoration training cache")
    p.add_argument(
        "--manifest",
        type=Path,
        default=PATHS.vits_dir / "manifests" / "parallel_torgo_vc_ref30s_manifest.csv",
    )
    p.add_argument("--cache-dir", type=Path, default=PATHS.restoration_cache_dir)
    p.add_argument("--min-secs", type=float, default=None)
    p.add_argument("--no-preprocess", action="store_true")
    p.add_argument(
        "--holdout",
        type=float,
        default=HOLDOUT_FRACTION,
        help="fraction of prompts held out of training for all speakers",
    )
    p.add_argument("--reuse-src-from", type=Path, default=None)
    a = p.parse_args()
    out = prepare_cache(
        a.manifest,
        a.cache_dir,
        preprocess=not a.no_preprocess,
        min_secs=a.min_secs,
        holdout_fraction=a.holdout,
        reuse_src_from=a.reuse_src_from,
    )
    idx = pd.read_csv(out)
    print(f"Wrote {out} ({len(idx)} pairs)")
    print(idx.groupby("split")[["src_frames", "tgt_frames"]].describe().T)


if __name__ == "__main__":
    main()
