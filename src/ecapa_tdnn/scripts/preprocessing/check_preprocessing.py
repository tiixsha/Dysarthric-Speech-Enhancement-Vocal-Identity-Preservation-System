"""
verify_preprocessing_mismatch.py

Compares embeddings produced from held-out test-speaker audio under:
  A: baseline dataset-pipeline preprocessing (current training-style)
  B: baseline + pre-emphasis
  C: baseline + denoising (RNNoise + Wiener, matching production order)
  D: baseline + pre-emphasis + denoising

Reports cosine similarity of each variant against baseline, per utterance
and in aggregate, so you can see both the average effect and any outliers.
"""

import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from pyrnnoise import RNNoise
from scipy.signal import wiener
from speechbrain.inference.speaker import EncoderClassifier

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CHECKPOINT_PATH = "<your finetuned checkpoint>"  # e.g. "results/ecapa_strategyC/save"
MANIFEST_PATH = "manifests/split_manifest.csv"  # from Stage 4
TEST_SPEAKERS = {
    "torgo_F03",
    "torgo_FC01",
    "uaspeech_CM09",
    "uaspeech_CM12",
    "uaspeech_M09",
    "uaspeech_M11",
}
N_UTTERANCES_PER_SPEAKER = 3  # keep the run small to start; raise once it works
OUTPUT_CSV = "preprocessing_mismatch_results.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

model = EncoderClassifier.from_hparams(
    source=CHECKPOINT_PATH,
    run_opts={"device": device},
)
model.eval()


def embed(waveform: torch.Tensor) -> torch.Tensor:
    """waveform: 1D float tensor, mono, 16kHz. Returns 1D embedding tensor."""
    with torch.no_grad():
        wav = waveform.unsqueeze(0).to(device)  # [1, T]
        length = torch.tensor([1.0]).to(device)  # full-length, no padding
        emb = model.encode_batch(wav, length)
        return emb.squeeze().cpu()


# ---------------------------------------------------------------------------
# Preprocessing variants
# ---------------------------------------------------------------------------


def apply_pre_emphasis(waveform: torch.Tensor, coeff: float = 0.97) -> torch.Tensor:
    return torch.cat([waveform[:1], waveform[1:] - coeff * waveform[:-1]])


# --- RNNoise ---
# Swap this import/binding for whatever your production system actually uses.

_rnnoise = RNNoise(sample_rate=48000)


def apply_rnnoise(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if sample_rate != 48000:
        up = torchaudio.transforms.Resample(sample_rate, 48000)
        wav_48k = up(waveform)
    else:
        wav_48k = waveform

    pcm16 = (wav_48k.clamp(-1, 1) * 32767).to(torch.int16).numpy()

    frame_size = 480  # 10ms at 48kHz
    pad_len = (-len(pcm16)) % frame_size
    if pad_len:
        pcm16 = np.pad(pcm16, (0, pad_len))

    denoised_frames = []
    for i in range(0, len(pcm16), frame_size):
        frame = pcm16[i : i + frame_size]
        denoised_frame = _rnnoise.process_frame(frame)  # binding-specific
        denoised_frames.append(denoised_frame)

    denoised_pcm16 = np.concatenate(denoised_frames)
    denoised_float = torch.from_numpy(denoised_pcm16).float() / 32767.0

    if sample_rate != 48000:
        down = torchaudio.transforms.Resample(48000, sample_rate)
        denoised_float = down(denoised_float)

    return denoised_float


def apply_wiener(waveform: torch.Tensor, kernel_size: int = 15) -> torch.Tensor:
    wav_np = waveform.numpy()
    filtered = wiener(wav_np, mysize=kernel_size)
    filtered = np.nan_to_num(filtered)
    return torch.from_numpy(filtered).float()


def apply_denoise(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    denoised = apply_rnnoise(waveform, sample_rate)
    denoised = apply_wiener(denoised)
    return denoised


# ---------------------------------------------------------------------------
# Build test utterance list from the manifest (held-out test speakers only)
# ---------------------------------------------------------------------------


def load_test_utterances():
    import pandas as pd

    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["global_speaker_id"].isin(TEST_SPEAKERS)]

    selected = []
    for speaker in TEST_SPEAKERS:
        speaker_rows = df[df["global_speaker_id"] == speaker]
        n = min(N_UTTERANCES_PER_SPEAKER, len(speaker_rows))
        selected.append(speaker_rows.sample(n=n, random_state=42))

    result = pd.concat(selected)
    return list(zip(result["global_speaker_id"], result["file_path"], strict=False))


# ---------------------------------------------------------------------------
# Main comparison loop
# ---------------------------------------------------------------------------


def main():
    test_utterances = load_test_utterances()
    print(
        f"Testing {len(test_utterances)} utterances across {len(TEST_SPEAKERS)} speakers\n"
    )

    results = {"pre_emphasis": [], "denoise": [], "both": []}
    per_utterance_rows = []

    for speaker_id, file_path in test_utterances:
        if not os.path.exists(file_path):
            print(f"  [skip] missing file: {file_path}")
            continue

        wav, sr = torchaudio.load(file_path)
        wav = wav[0]  # mono

        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            wav = resampler(wav)
            sr = 16000

        emb_baseline = embed(wav)
        emb_preemph = embed(apply_pre_emphasis(wav))
        emb_denoise = embed(apply_denoise(wav, sr))
        emb_both = embed(apply_denoise(apply_pre_emphasis(wav), sr))

        sim_preemph = F.cosine_similarity(emb_baseline, emb_preemph, dim=0).item()
        sim_denoise = F.cosine_similarity(emb_baseline, emb_denoise, dim=0).item()
        sim_both = F.cosine_similarity(emb_baseline, emb_both, dim=0).item()

        results["pre_emphasis"].append(sim_preemph)
        results["denoise"].append(sim_denoise)
        results["both"].append(sim_both)

        per_utterance_rows.append(
            {
                "speaker": speaker_id,
                "file_path": file_path,
                "sim_pre_emphasis": sim_preemph,
                "sim_denoise": sim_denoise,
                "sim_both": sim_both,
            }
        )

        print(
            f"  {speaker_id:16s} preemph={sim_preemph:.4f}  denoise={sim_denoise:.4f}  both={sim_both:.4f}"
        )

    print("\n--- Summary ---")
    for k, v in results.items():
        if not v:
            continue
        print(f"{k:14s} mean={sum(v) / len(v):.4f}  min={min(v):.4f}  max={max(v):.4f}")

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per_utterance_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_utterance_rows)
    print(f"\nPer-utterance results written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
