"""Evaluate Recognise -> Resynthesize on held-out TORGO clips, before and after training.

Test groups come from `restoration.evaluate.build_eval_list` (45 clips each):
    seen_spk_new_prompt   speakers Whisper was trained on, sentences it never saw
    F03_new_prompt        a speaker it never saw, sentences it never saw  (the real test)
    F03_seen_prompt       a speaker it never saw, sentences used in training

For every clip:
    1. YourTTS voice sample = ~30 s of that speaker's own clips, joined (never a test clip).
    2. Whisper (the model given by --model) turns the raw recording into text.
    3. YourTTS speaks that text in the speaker's voice.
    4. The spoken audio is transcribed again with the *untrained* whisper-small.en, so the
       final-audio WER is always measured by the same judge.
    5. Voice similarity (SECS) is measured against the speaker's voiceprint built from
       scoring clips that are not used anywhere else, for the original recording and the output.

WER is capped at 100% per clip (`capped_wer`). Results go to one CSV per model.

    python -m asr_resynthesis.evaluate --model openai/whisper-small.en
    python -m asr_resynthesis.evaluate --model data\\asr_resynthesis\\checkpoints\\whisper_small_encoder_best
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from asr_resynthesis.whisper_train import capped_wer
from common.audio import (
    TARGET_SAMPLE_RATE,
    load_audio_16k,
    save_audio_16k,
    trim_silence,
)
from common.config import PATHS
from evaluation.metrics import cosine_similarity

UNTRAINED_MODEL = "openai/whisper-small.en"
SAVE_AUDIO_PER_GROUP = 3


def model_tag(model: str) -> str:
    """A file-name-safe name for a model, so each model gets its own CSV."""
    name = Path(model).name if Path(model).exists() else model.replace("/", "_")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def check_model(model: str) -> None:
    """Stop on a mistyped checkpoint path. WhisperRecognizer would silently use the
    untrained model instead, and the 'after training' result would be wrong."""
    if model == UNTRAINED_MODEL:
        return
    ckpt = Path(model)
    if not (ckpt.is_dir() and (ckpt / "config.json").is_file()):
        raise SystemExit(
            f"--model '{model}' is not 'openai/whisper-small.en' and is not a folder "
            "with a saved Whisper checkpoint (config.json missing). Check the path."
        )


def build_voice_samples(
    cond_paths: dict[str, list[str]], out_dir: Path, seconds: float
) -> dict[str, Path]:
    """Join up to `seconds` of each speaker's conditioning clips into one WAV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    refs: dict[str, Path] = {}
    for spk, paths in cond_paths.items():
        chunks, total = [], 0
        for p in paths:
            if total >= seconds * TARGET_SAMPLE_RATE:
                break
            audio = trim_silence(load_audio_16k(p))
            chunks.append(audio)
            total += len(audio)
        if not chunks:
            continue
        ref = np.concatenate(chunks)[: int(seconds * TARGET_SAMPLE_RATE)]
        refs[spk] = out_dir / f"{spk}_ref{int(seconds)}s.wav"
        sf.write(str(refs[spk]), ref, TARGET_SAMPLE_RATE)
    return refs


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for group, g in rows.groupby("eval_group"):
        refs = g["reference"].tolist()
        out.append(
            {
                "group": group,
                "n": len(g),
                "transcript_WER": capped_wer(refs, g["transcript"].tolist()),
                "output_WER": capped_wer(refs, g["output_hypothesis"].tolist()),
                "SECS_original": g["secs_original"].mean(),
                "SECS_output": g["secs_output"].mean(),
                "latency_p50_ms": g["latency_ms"].median(),
            }
        )
    return pd.DataFrame(out).round(3)


def evaluate_resynthesis(
    model: str = UNTRAINED_MODEL,
    per_group: int = 45,
    min_words: int = 4,
    ref_seconds: float = 30.0,
    out_dir: Path | None = None,
    *,
    eval_list=None,
    encoder=None,
    pipe=None,
    judge=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (one row per clip, one row per group). The keyword arguments let tests
    pass in fakes; normal runs leave them out."""
    out_dir = Path(out_dir or PATHS.asr_resynthesis_dir / "eval")
    tag = model_tag(model)

    if eval_list is None:
        from restoration.evaluate import build_eval_list

        eval_list = build_eval_list(per_group, min_words=min_words)
    ev, cond_paths, score_paths = eval_list

    if encoder is None:
        from common.speaker import ECAPASpeakerEncoder

        encoder = ECAPASpeakerEncoder(
            pretrained_dir=PATHS.ecapa_pretrained_dir,
            checkpoint_path=PATHS.ecapa_checkpoint_path,
        )
    if pipe is None:
        from asr_resynthesis.pipeline import (
            RecognizeAndResynthesize,
            WhisperRecognizer,
        )

        pipe = RecognizeAndResynthesize(
            recognizer=WhisperRecognizer(model, fallback_model_id=UNTRAINED_MODEL),
            min_confidence=None,  # score every clip; the CSV keeps the confidence
        )
    if judge is None:
        from evaluation.metrics import WhisperASR

        judge = WhisperASR(model_id=UNTRAINED_MODEL, max_new_tokens=48)

    from restoration.evaluate import voiceprint

    voice_samples = build_voice_samples(
        cond_paths, out_dir / "voice_samples", ref_seconds
    )
    score = {s: voiceprint(encoder, p) for s, p in score_paths.items()}
    missing = set(ev["global_speaker_id"]) - set(voice_samples)
    missing |= set(ev["global_speaker_id"]) - set(score)
    if missing:
        raise SystemExit(
            f"No voice sample or scoring clips for speakers: {sorted(missing)}"
        )

    audio_dir = out_dir / f"audio_{tag}"
    rows = []
    for k, r in ev.iterrows():
        if k % 10 == 0:
            print(f"clip {k}/{len(ev)}", flush=True)
        spk = r["global_speaker_id"]
        ref_text = str(r["transcription"]).strip()
        raw = load_audio_16k(r["path"])
        res = pipe.run(raw, voice_samples[spk], TARGET_SAMPLE_RATE)
        hyp = judge.transcribe(res.audio, TARGET_SAMPLE_RATE)
        rows.append(
            {
                "eval_group": r["eval_group"],
                "speaker": spk,
                "reference": ref_text,
                "transcript": res.transcript,
                "output_hypothesis": hyp,
                "secs_original": cosine_similarity(
                    encoder.encode(trim_silence(raw)), score[spk]
                ),
                "secs_output": cosine_similarity(
                    encoder.encode(trim_silence(res.audio)), score[spk]
                ),
                "latency_ms": res.timings_ms["total"],
                "confidence": res.confidence,
                "clip": r["path"],
            }
        )
        nth = sum(1 for x in rows[:-1] if x["eval_group"] == r["eval_group"])
        if nth < SAVE_AUDIO_PER_GROUP:
            save_audio_16k(
                audio_dir / f"{r['eval_group']}_{nth:02d}_{spk}.wav", res.audio
            )

    rows_df = pd.DataFrame(rows)
    summary = summarise(rows_df)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_df.to_csv(out_dir / f"results_{tag}.csv", index=False)
    summary.to_csv(out_dir / f"summary_{tag}.csv", index=False)
    print(f"\nModel: {model}\n{summary.to_string(index=False)}")
    print(f"\nSaved {out_dir / f'results_{tag}.csv'} and summary_{tag}.csv")
    return rows_df, summary


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Recognise -> Resynthesize")
    p.add_argument(
        "--model",
        default=UNTRAINED_MODEL,
        help="'openai/whisper-small.en' (untrained) or the path of a trained checkpoint folder",
    )
    p.add_argument("--per-group", type=int, default=45)
    p.add_argument("--min-words", type=int, default=4)
    p.add_argument("--ref-seconds", type=float, default=30.0)
    p.add_argument("--out-dir", type=Path, default=PATHS.asr_resynthesis_dir / "eval")
    a = p.parse_args()
    check_model(a.model)
    evaluate_resynthesis(a.model, a.per_group, a.min_words, a.ref_seconds, a.out_dir)


if __name__ == "__main__":
    main()
