from pathlib import Path

import pandas as pd
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

SAMPLE_RATE = 16000


class SpeakerDataset(Dataset):
    def __init__(
        self, manifest_path, split, speaker_to_idx=None, max_duration_sec=None
    ):
        manifest = pd.read_csv(manifest_path)
        self.data_root = Path(manifest_path).resolve().parent.parent
        self.df = manifest[manifest["split"] == split].reset_index(drop=True)
        self.max_samples = (
            int(max_duration_sec * SAMPLE_RATE) if max_duration_sec else None
        )

        # in SpeakerDataset.__init__, after building self.df:
        lengths = (self.df["duration_sec"].values * SAMPLE_RATE).astype(int)
        if self.max_samples is not None:
            lengths = lengths.clip(max=self.max_samples)
        self.lengths = lengths

        if speaker_to_idx is None:
            speakers = sorted(self.df["global_speaker_id"].unique())
            self.speaker_to_idx = {s: i for i, s in enumerate(speakers)}
        else:
            self.speaker_to_idx = speaker_to_idx

    def __len__(self):
        return len(self.df)

    def _resolve_audio_path(self, raw_path: str) -> str:
        p = Path(raw_path)
        if p.exists():
            return str(p)
        norm = raw_path.replace("\\", "/")
        if "processed_audio/" in norm:
            rel = "processed_audio/" + norm.split("processed_audio/", 1)[1]
            candidate = self.data_root / rel
            if candidate.exists():
                return str(candidate)
        return str(p)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform, sr = torchaudio.load(self._resolve_audio_path(row["file_path"]))
        waveform = waveform[0]  # mono

        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

        if self.max_samples is not None and waveform.shape[0] > self.max_samples:
            start = torch.randint(
                0, waveform.shape[0] - self.max_samples + 1, (1,)
            ).item()
            waveform = waveform[start : start + self.max_samples]

        label = self.speaker_to_idx[row["global_speaker_id"]]
        # return raw, un-cropped, un-padded waveform + its true length
        return waveform, waveform.shape[0], label


def collate_variable_length(batch):
    """
    Pads every clip in the batch to the length of the longest clip in that
    batch (not a fixed global constant), and returns a relative-length
    tensor in [0, 1] — the format SpeechBrain's pooling/ASP layers expect
    for their `lengths` argument, so padded frames get masked out rather
    than treated as real signal.
    """
    waveforms, lengths, labels = zip(*batch, strict=False)
    max_len = max(lengths)

    padded = torch.zeros(len(batch), max_len)
    for i, wav in enumerate(waveforms):
        padded[i, : wav.shape[0]] = wav

    lengths_tensor = torch.tensor(lengths, dtype=torch.float32) / max_len
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    return padded, lengths_tensor, labels_tensor


if __name__ == "__main__":
    train_ds = SpeakerDataset("manifests/split_manifest.csv", split="train")
    val_ds = SpeakerDataset(
        "manifests/split_manifest.csv",
        split="val",
        speaker_to_idx=train_ds.speaker_to_idx,
    )

    print(f"Train dataset size: {len(train_ds)}")
    print(f"Val dataset size: {len(val_ds)}")
    print(f"Number of speaker classes: {len(train_ds.speaker_to_idx)}")
    print(f"Lengths array shape: {train_ds.lengths.shape}")
    print(f"Lengths sample: {train_ds.lengths[:5]}")
    print(
        f"Min/max length (samples): {train_ds.lengths.min()} / {train_ds.lengths.max()}"
    )
    print(f"Any NaNs: {pd.isna(train_ds.lengths).any()}")

    # single-item sanity check before batching
    wav, length, label = train_ds[0]
    print(
        f"\nSingle item — waveform shape: {wav.shape}, length: {length}, label: {label}"
    )

    # --- BEFORE: plain random batching (kept for comparison) ---
    train_loader = DataLoader(
        train_ds,
        batch_size=16,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_variable_length,
    )
    batch_waveforms, batch_lengths, batch_labels = next(iter(train_loader))
    print(f"\n[RANDOM] batch waveform shape: {batch_waveforms.shape}")
    print(f"[RANDOM] relative lengths in batch: {batch_lengths.tolist()}")

    # --- AFTER: length-bucketed batching ---
    from length_bucket_sampler import LengthBucketSampler

    train_sampler = LengthBucketSampler(train_ds.lengths, batch_size=16, shuffle=True)
    bucketed_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=0,
        collate_fn=collate_variable_length,
    )
    batch_waveforms, batch_lengths, batch_labels = next(iter(bucketed_loader))
    print(f"\n[BUCKETED] batch waveform shape: {batch_waveforms.shape}")
    print(f"[BUCKETED] relative lengths in batch: {batch_lengths.tolist()}")
    print(
        f"Label values (should all be 0-{len(train_ds.speaker_to_idx) - 1}): {batch_labels.tolist()}"
    )
