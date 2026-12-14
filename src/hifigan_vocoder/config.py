"""Model and training hyper-parameters for the HiFi-GAN vocoder.

Audio/mel parameters are NOT defined here: they come from ``common.mel.MEL_CONFIG``
so the vocoder can never drift from the feature extractor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from common.mel import MEL_CONFIG


@dataclass
class ModelConfig:
    """Generator architecture. ``upsample_rates`` must multiply to the mel hop."""

    num_mels: int = MEL_CONFIG.n_mels
    speaker_emb_dim: int = 192
    upsample_rates: tuple[int, ...] = (8, 8, 2, 2)
    upsample_kernel_sizes: tuple[int, ...] = (16, 16, 4, 4)
    upsample_initial_channel: int = 128
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = (
        (1, 3, 5),
        (1, 3, 5),
        (1, 3, 5),
    )

    def __post_init__(self) -> None:
        hop = 1
        for r in self.upsample_rates:
            hop *= r
        if hop != MEL_CONFIG.hop_length:
            raise ValueError(
                f"upsample_rates multiply to {hop}, "
                f"but the shared mel hop is {MEL_CONFIG.hop_length}."
            )

    @classmethod
    def mobile(cls) -> ModelConfig:
        """~1.1 M params: intended for the on-device (TFLite) build."""
        return cls(upsample_initial_channel=128)

    @classmethod
    def v1(cls) -> ModelConfig:
        """~14.7 M params: HiFi-GAN V1 width, for desktop quality reference."""
        return cls(upsample_initial_channel=512)

    @classmethod
    def from_variant(cls, name: str) -> ModelConfig:
        if name == "mobile":
            return cls.mobile()
        if name == "v1":
            return cls.v1()
        raise ValueError(f"Unknown variant {name!r} (use 'mobile' or 'v1').")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        d = dict(d)
        d["upsample_rates"] = tuple(d["upsample_rates"])
        d["upsample_kernel_sizes"] = tuple(d["upsample_kernel_sizes"])
        d["resblock_kernel_sizes"] = tuple(d["resblock_kernel_sizes"])
        d["resblock_dilation_sizes"] = tuple(
            tuple(x) for x in d["resblock_dilation_sizes"]
        )
        return cls(**d)


@dataclass
class TrainConfig:
    """Training hyper-parameters (HiFi-GAN paper defaults)."""

    batch_size: int = 16
    segment_size: int = 8192  # samples per crop; multiple of the mel hop
    learning_rate: float = 2e-4
    adam_b1: float = 0.8
    adam_b2: float = 0.99
    lr_decay: float = 0.999
    lambda_mel: float = 45.0
    lambda_fm: float = 2.0
    num_workers: int = 2
    max_steps: int = 500_000
    checkpoint_interval: int = 5_000
    validation_interval: int = 2_500
    log_interval: int = 100
    fine_tune: bool = False  # True: mel input = restoration model's predicted mels
    seed: int = 1234

    def __post_init__(self) -> None:
        if self.segment_size % MEL_CONFIG.hop_length:
            raise ValueError("segment_size must be a multiple of the mel hop size.")
