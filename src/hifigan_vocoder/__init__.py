"""Speaker-conditioned HiFi-GAN neural vocoder (Log-Mel + e_s -> 16 kHz waveform)."""

from hifigan_vocoder.config import ModelConfig, TrainConfig
from hifigan_vocoder.inference import HiFiGANVocoder

__all__ = ["HiFiGANVocoder", "ModelConfig", "TrainConfig"]
