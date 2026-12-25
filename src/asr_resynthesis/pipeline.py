"""Recognise-then-resynthesize pipeline: Whisper ASR + YourTTS voice cloning."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common.audio import TARGET_SAMPLE_RATE, ensure_float32_audio, load_audio_16k
from common.config import PATHS
from vits_digital_twin.generate_targets import DEFAULT_MODEL as YOURTTS_MODEL
from vits_digital_twin.generate_targets import resample_to_16k


@dataclass
class ResynthesisResult:
    """Output of Recognise -> Resynthesize."""

    transcript: str
    audio: np.ndarray
    sample_rate: int
    timings_ms: dict[str, float]


class WhisperRecognizer:
    """Whisper ASR wrapper supporting fine-tuned local encoder checkpoints."""

    def __init__(
        self,
        model_path: str | Path = PATHS.whisper_encoder_checkpoint_dir,
        fallback_model_id: str = "openai/whisper-small.en",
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

    @torch.no_grad()
    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
        wav = ensure_float32_audio(audio)
        feats = self.processor.feature_extractor(
            wav, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(self.device)
        gen_ids = self.model.generate(feats, max_new_tokens=64)
        return str(
            self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        ).strip()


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
    """End-to-end Recognise -> Resynthesize speech enhancement."""

    def __init__(
        self,
        recognizer=None,
        resynthesizer=None,
    ) -> None:
        self.recognizer = recognizer or WhisperRecognizer()
        self.resynthesizer = resynthesizer or YourTTSResynthesizer()

    def run(
        self,
        audio: np.ndarray,
        reference_wav: str | Path,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> ResynthesisResult:
        t0 = time.perf_counter()
        transcript = self.recognizer.transcribe(audio, sample_rate)
        asr_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        synth_audio = self.resynthesizer.synthesize(transcript, reference_wav)
        tts_ms = (time.perf_counter() - t1) * 1000.0

        return ResynthesisResult(
            transcript=transcript,
            audio=synth_audio,
            sample_rate=TARGET_SAMPLE_RATE,
            timings_ms={"asr": asr_ms, "tts": tts_ms, "total": asr_ms + tts_ms},
        )
