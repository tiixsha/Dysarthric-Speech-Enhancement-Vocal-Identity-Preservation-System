"""End-to-end pipeline orchestrator with per-stage latency tracking."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from acquisition_preprocessing.feature_extraction import compute_mfcc, extract_features
from acquisition_preprocessing.preprocessing import PIPELINE_SAMPLE_RATE, run_pipeline
from common.audio import (
    TARGET_SAMPLE_RATE,
    ensure_float32_audio,
    load_audio_16k,
    save_audio_16k,
)
from common.interfaces import (
    IntentClassifier,
    NeuralVocoder,
    PipelineResult,
    SpeakerEncoder,
    SpeechRestorer,
    StubIntentClassifier,
    StubRestorer,
    StubSpeakerEncoder,
    StubVocoder,
)
from common.mel import compute_log_mel


class SpeechEnhancementPipeline:
    """Orchestrates preprocessing -> features -> embedding -> restore -> vocode -> classify."""

    def __init__(
        self,
        speaker_encoder: SpeakerEncoder | None = None,
        restorer: SpeechRestorer | None = None,
        vocoder: NeuralVocoder | None = None,
        classifier: IntentClassifier | None = None,
        device: str = "cpu",
    ) -> None:
        self.speaker_encoder = speaker_encoder or StubSpeakerEncoder()
        self.restorer = restorer or StubRestorer()
        self.vocoder = vocoder or StubVocoder()
        self.classifier = classifier or StubIntentClassifier()
        self.device = device

    def run(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        speaker_embedding: np.ndarray | None = None,
    ) -> PipelineResult:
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
    parser.add_argument(
        "--vocoder-checkpoint",
        type=Path,
        default=None,
        help="Trained HiFi-GAN generator (.pt); omit to use the Griffin-Lim stub.",
    )
    parser.add_argument(
        "--ecapa",
        action="store_true",
        help="Use the fine-tuned ECAPA-TDNN encoder instead of the stub embedding.",
    )
    args = parser.parse_args()

    vocoder = None
    if args.vocoder_checkpoint is not None:
        from hifigan_vocoder import HiFiGANVocoder

        vocoder = HiFiGANVocoder(args.vocoder_checkpoint, device=args.device)
    encoder = None
    if args.ecapa:
        from common.speaker import ECAPASpeakerEncoder

        encoder = ECAPASpeakerEncoder(device=args.device)

    pipeline = SpeechEnhancementPipeline(
        speaker_encoder=encoder, vocoder=vocoder, device=args.device
    )
    result = pipeline.run_wav(args.input_wav, args.output_wav)
    print(f"Saved enhanced audio to {args.output_wav}")
    print(
        f"Intent: {result.intent.predicted_class} (conf={result.intent.confidence:.2f})"
    )
    print("Timings (ms):", {k: round(v, 2) for k, v in result.timings_ms.items()})


if __name__ == "__main__":
    main()
