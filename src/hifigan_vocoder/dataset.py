"""Vocoder dataset.

Filelist format (one line per utterance):  ``<utt_id>|<speaker_id>``

    wav        <vocoder_dir>/wavs/<utt_id>.wav            16 kHz mono clean speech
    embedding  <vocoder_dir>/embeddings/<utt_id>.npy      (192,)  if present,
               else <vocoder_dir>/embeddings/<speaker_id>.npy
    pred mel   <vocoder_dir>/pred_mels/<utt_id>.npy       (80, T) fine-tune only

Stage 1 (default): the input mel is computed on the fly from the clean wav.
Stage 2 (``fine_tune=True``): the input mel is the restoration model's predicted
mel, the target is the clean wav.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from common.audio import load_audio_16k
from common.config import PATHS
from common.mel import MEL_CONFIG
from hifigan_vocoder.mel_torch import log_mel_torch

HOP = MEL_CONFIG.hop_length
# log(1e-5): what silence looks like after the shared mel clamp.
MEL_FLOOR = float(np.log(MEL_CONFIG.min_clamp))


class VocoderDataset(Dataset):
    def __init__(
        self,
        data_dir: Path | str = PATHS.vocoder_dir,
        split: str = "train",
        segment_size: int | None = 8192,
        fine_tune: bool = False,
    ) -> None:
        self.dir = Path(data_dir)
        listfile = self.dir / "filelists" / f"{split}.txt"
        with open(listfile, encoding="utf-8") as f:
            self.items = [ln.strip().split("|") for ln in f if ln.strip()]
        if not self.items:
            raise ValueError(f"{listfile} is empty.")
        self.segment = segment_size if split == "train" else None
        self.fine_tune = fine_tune

    def __len__(self) -> int:
        return len(self.items)

    def _embedding(self, utt: str, spk: str) -> torch.Tensor:
        for name in (utt, spk):
            p = self.dir / "embeddings" / f"{name}.npy"
            if p.exists():
                e = np.load(p).astype(np.float32).reshape(-1)
                return torch.from_numpy(e / (np.linalg.norm(e) + 1e-8))
        raise FileNotFoundError(
            f"No embedding for utterance {utt!r} or speaker {spk!r} in "
            f"{self.dir / 'embeddings'}"
        )

    def __getitem__(self, i: int):
        utt, spk = self.items[i][0], self.items[i][1]
        wav = load_audio_16k(self.dir / "wavs" / f"{utt}.wav")
        emb = self._embedding(utt, spk)

        if self.fine_tune:
            mel = np.load(self.dir / "pred_mels" / f"{utt}.npy").astype(np.float32)
            frames = min(mel.shape[1], len(wav) // HOP)
            mel, wav = mel[:, :frames], wav[: frames * HOP]
            if self.segment:
                seg_f = self.segment // HOP
                if frames >= seg_f:
                    s = random.randint(0, frames - seg_f)
                    mel = mel[:, s : s + seg_f]
                    wav = wav[s * HOP : (s + seg_f) * HOP]
                else:
                    mel = np.pad(
                        mel, ((0, 0), (0, seg_f - frames)), constant_values=MEL_FLOOR
                    )
                    wav = np.pad(wav, (0, self.segment - len(wav)))
            return (
                torch.from_numpy(mel),
                torch.from_numpy(wav).float().unsqueeze(0),
                emb,
            )

        wav_t = torch.from_numpy(wav).float()
        if self.segment:
            if len(wav_t) >= self.segment:
                s = random.randint(0, len(wav_t) - self.segment)
                wav_t = wav_t[s : s + self.segment]
            else:
                wav_t = torch.nn.functional.pad(wav_t, (0, self.segment - len(wav_t)))
        mel = log_mel_torch(wav_t.unsqueeze(0)).squeeze(0)
        mel = mel[:, : len(wav_t) // HOP]  # center=True adds one frame; drop it
        return mel, wav_t.unsqueeze(0), emb
