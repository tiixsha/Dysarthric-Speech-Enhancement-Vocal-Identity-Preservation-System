"""SpeechBrain 16 kHz HiFi-GAN wrapper implementing the NeuralVocoder protocol."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common.config import PATHS

DEFAULT_HIFIGAN_SOURCE = "speechbrain/tts-hifigan-libritts-16kHz"


class HiFiGANVocoder:
    """Convert [80, T] Log-Mel spectrograms to 16 kHz float32 waveforms via HiFi-GAN."""

    def __init__(
        self,
        source: str = DEFAULT_HIFIGAN_SOURCE,
        pretrained_dir: str | Path = PATHS.vocoder_pretrained_dir,
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        from speechbrain.inference.vocoders import HIFIGAN
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hifigan = HIFIGAN.from_hparams(
            source=source,
            savedir=str(pretrained_dir),
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": self.device},
        )
        if checkpoint_path and Path(checkpoint_path).exists():
            ckpt = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            state = ckpt.get("generator_state", ckpt)
            self.hifigan.mods.generator.load_state_dict(state)
        self.hifigan.eval()

    @torch.no_grad()
    def vocode(
        self,
        log_mel: np.ndarray,
        speaker_embedding: np.ndarray | None = None,
    ) -> np.ndarray:
        """Synthesize 1D float32 waveform in [-1.0, 1.0] from [80, T] Log-Mel."""
        arr = np.asarray(log_mel, dtype=np.float32)
        if arr.ndim == 2:
            mel_tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        elif arr.ndim == 3:
            mel_tensor = torch.from_numpy(arr).to(self.device)
        else:
            raise ValueError(
                f"Expected 2D [80, T] or 3D [B, 80, T] Mel, got {arr.shape}"
            )

        waveform = self.hifigan.decode_batch(mel_tensor).squeeze().cpu().numpy()
        audio = np.asarray(waveform, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio
