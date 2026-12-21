"""Frame alignment of a clean target to its dysarthric source (DTW on HuBERT).

Dysarthric speech is not a uniformly slowed copy of healthy speech: pauses and
drawn-out sounds fall anywhere. HuBERT features describe *what* is being said
largely independent of the voice, so DTW on them finds matching sounds.
"""

from __future__ import annotations

import librosa
import numpy as np
import torch

from common.mel import HOP_SECONDS

HUBERT_ID = "facebook/hubert-base-ls960"
HUBERT_LAYER = 9
HUBERT_FPS = 50.0


class HubertFeatures:
    def __init__(self, device: str | None = None) -> None:
        from transformers import HubertModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = HubertModel.from_pretrained(HUBERT_ID).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """16 kHz audio -> [T, 768] hidden states at 50 frames/s."""
        x = np.asarray(audio, dtype=np.float32)
        x = (x - x.mean()) / (x.std() + 1e-7)
        x = np.pad(x, (200, 200))  # centre the 25 ms windows; keeps >= 1 frame
        out = self.model(
            torch.from_numpy(x)[None].to(self.device), output_hidden_states=True
        )
        return out.hidden_states[HUBERT_LAYER][0].float().cpu().numpy()


def _for_matching(feat: np.ndarray) -> np.ndarray:
    """Centre (drops much of the speaker/channel offset) and L2-normalise frames."""
    f = feat - feat.mean(0, keepdims=True)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)


def align_to_source(
    src_feat: np.ndarray, tgt_feat: np.ndarray, src_frames: int, tgt_frames: int
) -> tuple[np.ndarray, float]:
    """For each source Mel frame, the matching target Mel frame (fractional).

    Returns (positions [src_frames], monotonic; mean cosine similarity on the path).
    """
    cost = 1.0 - _for_matching(src_feat) @ _for_matching(tgt_feat).T
    _, path = librosa.sequence.dtw(
        C=cost,
        step_sizes_sigma=np.array([[1, 1], [1, 0], [0, 1]]),
        weights_mul=np.array([1.0, 1.0, 1.0]),
    )
    path = path[::-1]
    similarity = float(1.0 - cost[path[:, 0], path[:, 1]].mean())
    n = src_feat.shape[0]
    sums = np.bincount(path[:, 0], weights=path[:, 1], minlength=n)
    matched = sums / np.maximum(np.bincount(path[:, 0], minlength=n), 1)
    matched = np.convolve(np.pad(matched, 2, mode="edge"), np.ones(5) / 5, "valid")
    seconds = np.arange(src_frames) * HOP_SECONDS
    pos = np.interp(seconds * HUBERT_FPS, np.arange(n), matched)
    return np.clip(pos / HUBERT_FPS / HOP_SECONDS, 0, tgt_frames - 1), similarity


def warp(mel: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Sample [80, T] Mel at fractional frame positions (linear interpolation)."""
    lo = np.floor(positions).astype(int)
    hi = np.minimum(lo + 1, mel.shape[1] - 1)
    w = (positions - lo).astype(np.float32)
    return mel[:, lo] * (1 - w) + mel[:, hi] * w
