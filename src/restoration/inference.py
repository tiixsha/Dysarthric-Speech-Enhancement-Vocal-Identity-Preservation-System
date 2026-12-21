"""Trained restoration model behind the `SpeechRestorer` interface.

    python -m restoration.inference in.wav out.wav [--checkpoint ...] [--hifigan] [--ecapa]

Without `--hifigan` the Griffin-Lim stub vocoder is used; without `--ecapa` the
stub speaker encoder is used (only sensible for smoke tests).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from common.config import PATHS
from restoration.frame_data import hubert_to_mel_rate
from restoration.frame_model import FrameRestorer, FrameRestorerConfig
from restoration.model import RestorationConfig, RestorationNet


def load_model(checkpoint_path: str | Path, device: str = "cpu") -> RestorationNet:
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = RestorationNet(RestorationConfig(**ck["config"]))
    model.load_state_dict(ck["model_state"])
    return model.to(device).eval()


class ConformerRestorer:
    """`restore(log_mel [80, T_in], embedding [192]) -> log_mel [80, T_out]`.

    Loads either design: the frame-level model (`frame_model`, checkpoint `kind`
    "frame", T_out = T_in) or the older `RestorationNet`. If `needs_audio` is true
    the model also uses HuBERT states, computed from the 16 kHz `audio` argument.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = PATHS.restoration_checkpoint_path,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hubert = None
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if ck.get("kind") == "frame":
            self.model = FrameRestorer(FrameRestorerConfig(**ck["config"]))
            self.model.load_state_dict(ck["model_state"])
            if "detail_gain" in ck:
                self.model.detail_gain.copy_(ck["detail_gain"])
            self.model = self.model.to(self.device).eval()
        else:
            self.model = load_model(checkpoint_path, self.device)
        if self.needs_audio:
            from restoration.align import HubertFeatures

            self.hubert = HubertFeatures(self.device)

    @property
    def needs_audio(self) -> bool:
        return isinstance(self.model, FrameRestorer) and self.model.cfg.use_hubert

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, device: str = "cpu"
    ) -> ConformerRestorer:
        obj = cls.__new__(cls)
        obj.device = device
        obj.hubert = None
        obj.model = model.to(device).eval()
        return obj

    def restore(
        self,
        log_mel: np.ndarray,
        speaker_embedding: np.ndarray,
        audio: np.ndarray | None = None,
    ) -> np.ndarray:
        mel = torch.as_tensor(np.asarray(log_mel, dtype=np.float32), device=self.device)
        spk = torch.as_tensor(
            np.asarray(speaker_embedding, dtype=np.float32), device=self.device
        )
        if not self.needs_audio:
            return self.model.restore(mel, spk).cpu().numpy().astype(np.float32)
        if audio is None:
            raise ValueError("This checkpoint needs the waveform (HuBERT features)")
        feats = hubert_to_mel_rate(self.hubert(audio), mel.shape[1])
        feats = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
        return self.model.restore(mel, spk, feats).cpu().numpy().astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run the pipeline with the trained restorer"
    )
    p.add_argument("input_wav", type=Path)
    p.add_argument("output_wav", type=Path)
    p.add_argument("--checkpoint", type=Path, default=PATHS.restoration_checkpoint_path)
    p.add_argument("--hifigan", action="store_true", help="use the HiFi-GAN vocoder")
    p.add_argument(
        "--ecapa", action="store_true", help="use the fine-tuned ECAPA encoder"
    )
    p.add_argument("--device", default=None)
    a = p.parse_args()

    from pipeline.orchestrator import SpeechEnhancementPipeline

    restorer = ConformerRestorer(a.checkpoint, a.device)
    encoder = vocoder = None
    if a.ecapa:
        from common.speaker import ECAPASpeakerEncoder

        encoder = ECAPASpeakerEncoder(
            pretrained_dir=PATHS.ecapa_pretrained_dir,
            checkpoint_path=PATHS.ecapa_checkpoint_path,
        )
    if a.hifigan:
        from vocoder.hifigan import HiFiGANVocoder

        vocoder = HiFiGANVocoder(pretrained_dir=PATHS.vocoder_pretrained_dir)
    pipe = SpeechEnhancementPipeline(
        speaker_encoder=encoder, restorer=restorer, vocoder=vocoder
    )
    res = pipe.run_wav(a.input_wav, a.output_wav)
    print(f"Saved {a.output_wav}: {res.enhanced_mel.shape[1]} Mel frames")
    print("Timings (ms):", {k: round(v, 1) for k, v in res.timings_ms.items()})


if __name__ == "__main__":
    main()
