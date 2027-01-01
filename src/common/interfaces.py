"""Component contracts and pass-through stubs for the enhancement pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import librosa
import numpy as np

from common.mel import MEL_CONFIG

EMERGENCY_CLASSES: tuple[str, ...] = (
    "Help",
    "Emergency",
    "Pain",
    "Fall",
    "Doctor",
    "Ambulance",
    "Hospital",
    "Danger",
    "Cannot Breathe",
    "Call Family",
)


@dataclass
class IntentResult:
    """Output of the emergency intent classifier."""

    predicted_class: str
    confidence: float
    is_emergency: bool
    probabilities: dict[str, float] = field(default_factory=dict)


class UnusableAudioError(ValueError):
    """The recording itself cannot be processed (empty, silent or too long)."""


# restored: `enhanced_audio` is the enhanced speech.
# unsure:   the words were not recognised with enough confidence; ask to repeat.
# no_voice: the words were recognised, but there is no voice sample to speak them with.
# For the last two, `enhanced_audio` is the original recording.
RestoreStatus = Literal["restored", "unsure", "no_voice"]


@dataclass
class PipelineResult:
    """Full output of one end-to-end pipeline pass."""

    enhanced_audio: np.ndarray
    sample_rate: int
    speaker_embedding: np.ndarray
    enhanced_mel: np.ndarray
    intent: IntentResult
    timings_ms: dict[str, float]
    status: RestoreStatus = "restored"
    # Only set by Recognise -> Resynthesize; the text is a guess when `unsure`.
    transcript: str | None = None
    transcript_confidence: float | None = None


class SpeakerEncoder(Protocol):
    def encode(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Return L2-normalized 192-dim speaker embedding."""


class SpeechRestorer(Protocol):
    def restore(self, log_mel: np.ndarray, speaker_embedding: np.ndarray) -> np.ndarray:
        """Map [80, T_in] dysarthric Log-Mel + [192] embedding -> [80, T_out] enhanced Log-Mel."""


class NeuralVocoder(Protocol):
    def vocode(
        self,
        log_mel: np.ndarray,
        speaker_embedding: np.ndarray | None = None,
    ) -> np.ndarray:
        """Synthesize 16 kHz float32 waveform from [80, T] Log-Mel."""


class IntentClassifier(Protocol):
    def classify(self, mfcc: np.ndarray) -> IntentResult:
        """Classify [120, T] MFCC matrix across emergency classes or 'none'."""


class TranscriptClassifier(Protocol):
    def classify(self, text: str) -> IntentResult:
        """Classify a transcript across emergency classes or 'none'."""


class StubSpeakerEncoder:
    """Fast deterministic 192-dim speaker encoder stub for offline/unit tests."""

    def encode(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        vec = np.ones(192, dtype=np.float32)
        return vec / np.linalg.norm(vec)


class StubRestorer:
    """Identity pass-through stub for SpeechRestorer."""

    def restore(self, log_mel: np.ndarray, speaker_embedding: np.ndarray) -> np.ndarray:
        return np.asarray(log_mel, dtype=np.float32)


class StubVocoder:
    """Griffin-Lim fallback stub for NeuralVocoder (replaces with HiFi-GAN in Step 5)."""

    def vocode(
        self,
        log_mel: np.ndarray,
        speaker_embedding: np.ndarray | None = None,
    ) -> np.ndarray:
        mel_linear = np.exp(np.asarray(log_mel, dtype=np.float32))
        stft_mag = librosa.feature.inverse.mel_to_stft(
            mel_linear,
            sr=MEL_CONFIG.sample_rate,
            n_fft=MEL_CONFIG.n_fft,
            power=MEL_CONFIG.power,
            fmin=MEL_CONFIG.fmin,
            fmax=MEL_CONFIG.fmax,
            htk=MEL_CONFIG.htk,
            norm=MEL_CONFIG.norm,
        )
        audio = librosa.griffinlim(
            stft_mag,
            n_iter=16,
            hop_length=MEL_CONFIG.hop_length,
            win_length=MEL_CONFIG.win_length,
        )
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio.astype(np.float32)


class StubIntentClassifier:
    """Non-emergency default stub for IntentClassifier (replaced in Step 8)."""

    def classify(self, mfcc: np.ndarray) -> IntentResult:
        probs = dict.fromkeys(EMERGENCY_CLASSES, 0.0)
        return IntentResult(
            predicted_class="none",
            confidence=1.0,
            is_emergency=False,
            probabilities=probs,
        )
