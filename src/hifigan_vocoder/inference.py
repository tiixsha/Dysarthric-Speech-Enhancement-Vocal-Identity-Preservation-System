"""Inference wrapper implementing the ``common.interfaces.NeuralVocoder`` protocol.

    from hifigan_vocoder import HiFiGANVocoder
    vocoder = HiFiGANVocoder()                      # data/vocoder/checkpoints/generator_latest.pt
    wav = vocoder.vocode(enhanced_log_mel, e_s)     # float32, 16 kHz

CLI (analysis-synthesis sanity check, needs no restoration model):
    python -m hifigan_vocoder.inference --wav in.wav --out out.wav
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from common.mel import MEL_CONFIG, compute_log_mel
from hifigan_vocoder.config import ModelConfig
from hifigan_vocoder.models import Generator

HOP = MEL_CONFIG.hop_length


class HiFiGANVocoder:
    """Speaker-conditioned HiFi-GAN generator (weight-norm folded for speed)."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        ckpt_path = Path(checkpoint) if checkpoint else PATHS.vocoder_generator_path
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Vocoder checkpoint not found: {ckpt_path}. "
                "Train one with `python -m hifigan_vocoder.train`."
            )
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.cfg = ModelConfig.from_dict(ckpt["model_cfg"])
        self.generator = Generator(self.cfg).to(self.device)
        self.generator.load_state_dict(ckpt["generator"])
        self.generator.eval()
        self.generator.remove_weight_norm()

    def _prep(self, log_mel, speaker_embedding):
        mel = torch.as_tensor(
            np.asarray(log_mel), dtype=torch.float32, device=self.device
        )
        if mel.dim() == 3:
            mel = mel[0]
        if speaker_embedding is None:
            # FiLM is zero-initialised, so a zero vector means "no conditioning".
            emb = torch.zeros(1, self.cfg.speaker_emb_dim, device=self.device)
        else:
            emb = torch.as_tensor(
                np.asarray(speaker_embedding), dtype=torch.float32, device=self.device
            ).reshape(1, -1)
            emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
        return mel, emb

    @torch.no_grad()
    def vocode(
        self,
        log_mel: np.ndarray,
        speaker_embedding: np.ndarray | None = None,
    ) -> np.ndarray:
        """[80, T] Log-Mel (+ [192] e_s)  ->  float32 waveform of T * 256 samples."""
        mel, emb = self._prep(log_mel, speaker_embedding)
        wav = self.generator(mel.unsqueeze(0), emb)
        return wav.squeeze().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def vocode_stream(
        self,
        log_mel: np.ndarray,
        speaker_embedding: np.ndarray | None = None,
        chunk: int = 16,
        context: int = 8,
    ) -> np.ndarray:
        """Chunked synthesis that mimics the on-device streaming path.

        Decodes ``chunk`` frames at a time with ``context`` extra frames on each
        side (so chunk borders are seamless). 1 frame = 16 ms.
        """
        mel, emb = self._prep(log_mel, speaker_embedding)
        n_frames = mel.shape[1]
        out = []
        for s in range(0, n_frames, chunk):
            e = min(s + chunk, n_frames)
            lo, hi = max(0, s - context), min(n_frames, e + context)
            y = self.generator(mel[:, lo:hi].unsqueeze(0), emb).squeeze()
            out.append(y[(s - lo) * HOP : (e - lo) * HOP].cpu())
        return torch.cat(out).numpy().astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="HiFi-GAN analysis-synthesis test")
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("vocoded.wav"))
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--embedding", type=Path, default=None, help=".npy, shape (192,)")
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    voc = HiFiGANVocoder(args.checkpoint)
    audio = load_audio_16k(args.wav)
    mel = compute_log_mel(audio, TARGET_SAMPLE_RATE)
    emb = np.load(args.embedding) if args.embedding else None

    t0 = time.perf_counter()
    fn = voc.vocode_stream if args.stream else voc.vocode
    wav = fn(mel, emb)
    dt = time.perf_counter() - t0
    dur = len(wav) / TARGET_SAMPLE_RATE
    print(
        f"{dur:.2f} s audio in {dt * 1000:.0f} ms (RTF {dt / dur:.3f}; <1 = real-time)"
    )
    sf.write(str(args.out), wav, TARGET_SAMPLE_RATE, subtype="PCM_16")


if __name__ == "__main__":
    main()
