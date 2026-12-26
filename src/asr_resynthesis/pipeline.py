"""Recognise-then-resynthesize pipeline: Whisper ASR + YourTTS voice cloning.

YourTTS speaks whatever Whisper writes, so a misheard recording would come out as a
clear but wrong sentence. When Whisper's confidence is below `min_confidence`, nothing
is synthesized: the original recording is returned with `accepted=False`, and the caller
can play it or ask the user to repeat.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common.audio import TARGET_SAMPLE_RATE, ensure_float32_audio, load_audio_16k
from vits_digital_twin.generate_targets import DEFAULT_MODEL as YOURTTS_MODEL
from vits_digital_twin.generate_targets import resample_to_16k

UNTRAINED_WHISPER = "openai/whisper-small.en"
# Chosen on 272 TORGO sentences outside the test set, for the untrained model only
# (docs/RESTORATION_COMPARISON.md, section 2.2). Recalibrate for any other checkpoint.
MIN_CONFIDENCE = -0.40


@dataclass
class ResynthesisResult:
    """Output of Recognise -> Resynthesize.

    `accepted` is False when the transcript was not trusted; `audio` is then the
    original recording and `transcript` is only a guess.
    """

    transcript: str
    audio: np.ndarray
    sample_rate: int
    timings_ms: dict[str, float]
    confidence: float | None = None
    accepted: bool = True


class WhisperRecognizer:
    """Whisper ASR wrapper supporting fine-tuned local encoder checkpoints.

    The untrained model is the default: encoder training helped the speakers it was
    trained on but raised the WER of the unseen speaker (docs/RESTORATION_COMPARISON.md).
    """

    def __init__(
        self,
        model_path: str | Path = UNTRAINED_WHISPER,
        fallback_model_id: str = UNTRAINED_WHISPER,
        device: str | None = None,
    ) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = Path(model_path)
        has_valid_ckpt = (
            ckpt.is_dir()
            and (ckpt / "config.json").is_file()
            and (ckpt / "preprocessor_config.json").is_file()
        )
        source = str(ckpt) if has_valid_ckpt else fallback_model_id
        if not has_valid_ckpt and ckpt.exists():
            print(
                f"Warning: '{ckpt}' has no complete Whisper checkpoint; "
                f"falling back to '{fallback_model_id}'."
            )
        self.processor = WhisperProcessor.from_pretrained(source)
        self.model = WhisperForConditionalGeneration.from_pretrained(source).to(
            self.device
        )
        self.model.eval()

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
        return self.transcribe_scored(audio, sr)[0]

    @torch.no_grad()
    def transcribe_scored(
        self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE
    ) -> tuple[str, float]:
        """(text, confidence). Confidence is the mean log-probability Whisper gave the
        tokens it wrote, including end-of-text: 0 is certain, more negative is less sure.
        """
        wav = ensure_float32_audio(audio)
        feats = self.processor.feature_extractor(
            wav, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(self.device)
        out = self.model.generate(
            feats,
            max_new_tokens=64,
            return_dict_in_generate=True,
            output_scores=True,
        )
        ids, scores = out["sequences"][0], out["scores"]
        # The sequence may start with prompt tokens, which have no score.
        written = ids[len(ids) - len(scores) :]
        log_probs = [
            step[0].log_softmax(-1)[token].item()
            for step, token in zip(scores, written, strict=True)
        ]
        text = self.processor.batch_decode(ids[None], skip_special_tokens=True)[0]
        confidence = float(np.mean(log_probs)) if log_probs else float("-inf")
        return str(text).strip(), confidence


class YourTTSResynthesizer:
    """Synthesizes fluent 16 kHz speech conditioned on a speaker's reference WAV."""

    def __init__(
        self,
        model_name: str = YOURTTS_MODEL,
        device: str | None = None,
    ) -> None:
        from TTS.api import TTS

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tts = TTS(model_name=model_name).to(self.device)

    def synthesize(self, text: str, reference_wav: str | Path) -> np.ndarray:
        clean_text = text.strip()
        if not clean_text:
            return np.zeros(int(0.2 * TARGET_SAMPLE_RATE), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "tts_raw.wav"
            out_path = Path(tmpdir) / "tts_16k.wav"
            self.tts.tts_to_file(
                text=clean_text,
                speaker_wav=str(reference_wav),
                language="en",
                file_path=str(raw_path),
            )
            resample_to_16k(raw_path, out_path)
            return load_audio_16k(out_path)


class RecognizeAndResynthesize:
    """End-to-end Recognise -> Resynthesize speech enhancement.

    `min_confidence=None` turns the check off and always speaks the transcript.
    """

    def __init__(
        self,
        recognizer=None,
        resynthesizer=None,
        min_confidence: float | None = MIN_CONFIDENCE,
    ) -> None:
        self.min_confidence = min_confidence
        self.recognizer = recognizer or WhisperRecognizer()
        self.resynthesizer = resynthesizer or YourTTSResynthesizer()

    def run(
        self,
        audio: np.ndarray,
        reference_wav: str | Path,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> ResynthesisResult:
        t0 = time.perf_counter()
        transcript, confidence = self.recognizer.transcribe_scored(audio, sample_rate)
        asr_ms = (time.perf_counter() - t0) * 1000.0

        if self.min_confidence is not None and (
            not transcript or confidence < self.min_confidence
        ):
            return ResynthesisResult(
                transcript=transcript,
                audio=ensure_float32_audio(audio),
                sample_rate=sample_rate,
                timings_ms={"asr": asr_ms, "tts": 0.0, "total": asr_ms},
                confidence=confidence,
                accepted=False,
            )

        t1 = time.perf_counter()
        synth_audio = self.resynthesizer.synthesize(transcript, reference_wav)
        tts_ms = (time.perf_counter() - t1) * 1000.0

        return ResynthesisResult(
            transcript=transcript,
            audio=synth_audio,
            sample_rate=TARGET_SAMPLE_RATE,
            timings_ms={"asr": asr_ms, "tts": tts_ms, "total": asr_ms + tts_ms},
            confidence=confidence,
        )
