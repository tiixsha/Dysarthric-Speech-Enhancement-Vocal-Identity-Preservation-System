"""End-to-end pipeline orchestrator with per-stage latency tracking."""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from acquisition_preprocessing.feature_extraction import compute_mfcc, extract_features
from acquisition_preprocessing.preprocessing import PIPELINE_SAMPLE_RATE, run_pipeline
from common.audio import (
    TARGET_SAMPLE_RATE,
    ensure_float32_audio,
    load_audio_16k,
    resample_16k,
    save_audio_16k,
)
from common.interfaces import (
    IntentClassifier,
    IntentResult,
    NeuralVocoder,
    PipelineResult,
    SpeakerEncoder,
    SpeechRestorer,
    StubIntentClassifier,
    StubRestorer,
    StubSpeakerEncoder,
    StubVocoder,
    TranscriptClassifier,
    UnusableAudioError,
)
from common.mel import compute_log_mel

if TYPE_CHECKING:
    from asr_resynthesis.pipeline import RecognizeAndResynthesize

MAX_SECONDS = 30.0  # Whisper ignores anything after the first 30 s


class SpeechEnhancementPipeline:
    """Runs a recording through one of two routes.

    With `resynthesizer` (the one the system uses): Whisper -> YourTTS -> classify.
    Without it: preprocessing -> features -> embedding -> restore -> vocode -> classify.
    """

    def __init__(
        self,
        speaker_encoder: SpeakerEncoder | None = None,
        restorer: SpeechRestorer | None = None,
        vocoder: NeuralVocoder | None = None,
        classifier: IntentClassifier | None = None,
        device: str = "cpu",
        resynthesizer: RecognizeAndResynthesize | None = None,
        text_classifier: TranscriptClassifier | None = None,
    ) -> None:
        self.speaker_encoder = speaker_encoder or StubSpeakerEncoder()
        self.restorer = restorer or StubRestorer()
        self.vocoder = vocoder or StubVocoder()
        self.classifier = classifier or StubIntentClassifier()
        self.device = device
        self.resynthesizer = resynthesizer
        self.text_classifier = text_classifier
        # The backend calls this from several threads, but the models take one at a time.
        self._resynthesis_lock = threading.Lock()

    def run(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        speaker_embedding: np.ndarray | None = None,
        voice_sample: str | Path | None = None,
    ) -> PipelineResult:
        """`voice_sample` is a WAV of the user's voice, used only by the resynthesizer."""
        if self.resynthesizer is not None:
            return self._run_resynthesis(
                audio, sample_rate, speaker_embedding, voice_sample
            )
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        preprocessed_int16, _prep_report = run_pipeline(audio, sample_rate)
        preprocessed_f32 = ensure_float32_audio(preprocessed_int16)
        timings["preprocessing"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bundle = extract_features(
            preprocessed_f32, PIPELINE_SAMPLE_RATE, device=self.device
        )
        timings["features"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        if speaker_embedding is None:
            emb = self.speaker_encoder.encode(preprocessed_f32, PIPELINE_SAMPLE_RATE)
        else:
            emb = np.asarray(speaker_embedding, dtype=np.float32)
        timings["embedding"] = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        if getattr(self.restorer, "needs_audio", False):
            # Features come from the un-preprocessed speech, as in training.
            enhanced_mel = self.restorer.restore(
                bundle.log_mel, emb, audio=ensure_float32_audio(audio)
            )
        else:
            enhanced_mel = self.restorer.restore(bundle.log_mel, emb)
        timings["restore"] = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        enhanced_audio = self.vocoder.vocode(enhanced_mel, emb)
        timings["vocode"] = (time.perf_counter() - t4) * 1000.0

        t5 = time.perf_counter()
        # Re-extract 120-dim MFCC from enhanced waveform per Proposal Section 4.1.9.
        enhanced_mel_re = compute_log_mel(enhanced_audio, TARGET_SAMPLE_RATE)
        enhanced_mfcc = compute_mfcc(enhanced_mel_re)
        intent = self.classifier.classify(enhanced_mfcc)
        timings["classify"] = (time.perf_counter() - t5) * 1000.0

        timings["total"] = sum(timings.values())
        return PipelineResult(
            enhanced_audio=enhanced_audio,
            sample_rate=TARGET_SAMPLE_RATE,
            speaker_embedding=emb,
            enhanced_mel=enhanced_mel,
            intent=intent,
            timings_ms=timings,
        )

    def _run_resynthesis(
        self,
        audio: np.ndarray,
        sample_rate: int,
        speaker_embedding: np.ndarray | None,
        voice_sample: str | Path | None,
    ) -> PipelineResult:
        # Whisper gets the recording as it is: preprocessing raised its error rate.
        wav = resample_16k(audio, sample_rate)
        if not np.any(wav):
            raise UnusableAudioError("The recording is empty or silent.")
        if len(wav) > MAX_SECONDS * TARGET_SAMPLE_RATE:
            raise UnusableAudioError(
                f"The recording is longer than {MAX_SECONDS:.0f} s."
            )

        t0 = time.perf_counter()
        if speaker_embedding is None:
            emb = self.speaker_encoder.encode(wav, TARGET_SAMPLE_RATE)
        else:
            emb = np.asarray(speaker_embedding, dtype=np.float32)
        t1 = time.perf_counter()
        with self._resynthesis_lock:
            res = self.resynthesizer.run(wav, voice_sample, TARGET_SAMPLE_RATE)
        t2 = time.perf_counter()

        intent = self._classify_emergency(res.transcript, res.accepted, wav)
        timings = {
            "embedding": (t1 - t0) * 1000.0,
            "asr": res.timings_ms["asr"],
            "tts": res.timings_ms["tts"],
            "classify": (time.perf_counter() - t2) * 1000.0,
        }
        timings["total"] = sum(timings.values())

        status = "restored"
        if not res.spoken:
            status = "no_voice" if res.accepted else "unsure"
        confidence = res.confidence
        if confidence is not None and not math.isfinite(confidence):
            confidence = None  # Whisper wrote nothing; infinity is not valid JSON
        return PipelineResult(
            enhanced_audio=res.audio,
            sample_rate=TARGET_SAMPLE_RATE,
            speaker_embedding=emb,
            enhanced_mel=compute_log_mel(res.audio, TARGET_SAMPLE_RATE),
            intent=intent,
            timings_ms=timings,
            status=status,
            transcript=res.transcript,
            transcript_confidence=confidence,
        )

    def _classify_emergency(
        self, transcript: str, trusted: bool, wav: np.ndarray
    ) -> IntentResult:
        """A trusted transcript decides alone. Otherwise the original recording is
        checked too, and either one can raise the alert.

        The restored speech is never classified: the audio classifier learned its
        emergencies from YourTTS voices, so it gives false alerts on them.
        """
        if self.text_classifier is not None:
            intent = self.text_classifier.classify(transcript)
            if trusted or intent.is_emergency:
                return intent
        mel = compute_log_mel(wav, TARGET_SAMPLE_RATE)
        return self.classifier.classify(compute_mfcc(mel))

    def run_wav(
        self,
        input_wav: str | Path,
        output_wav: str | Path,
        speaker_embedding: np.ndarray | None = None,
    ) -> PipelineResult:
        audio = load_audio_16k(input_wav)
        result = self.run(
            audio, TARGET_SAMPLE_RATE, speaker_embedding=speaker_embedding
        )
        save_audio_16k(output_wav, result.enhanced_audio)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end speech enhancement")
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("output_wav", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    pipeline = SpeechEnhancementPipeline(device=args.device)
    result = pipeline.run_wav(args.input_wav, args.output_wav)
    print(f"Saved enhanced audio to {args.output_wav}")
    print(
        f"Intent: {result.intent.predicted_class} (conf={result.intent.confidence:.2f})"
    )
    print("Timings (ms):", {k: round(v, 2) for k, v in result.timings_ms.items()})


if __name__ == "__main__":
    main()
