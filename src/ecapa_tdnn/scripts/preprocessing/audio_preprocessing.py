"""
preprocess_audio.py

Dataset preprocessing pipeline (separate from P2 model work):
  1. Corrupt/unreadable file filtering (final pass — catches load errors
     beyond what duration-based filtering already caught)
  2. Resample to 16kHz (only if source isn't already)
  3. Mono conversion (only if source is stereo)
  4. DC offset removal
  5. Loudness normalization to target LUFS
  6. Minimum duration filtering/flagging (safety net, re-checks the bound
     already applied in filter_duration_outliers.py)

Reads from the CLEANED manifest (post duration-outlier filtering) and
writes processed .wav files to a new directory, plus:
  - a new manifest pointing at the processed files
  - a processing log (per-file: status, reason if skipped/failed)

Install deps first:
    pip install soundfile librosa pyloudnorm numpy pandas tqdm --break-system-packages

Usage:
    python preprocess_audio.py
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

print("PYTHON RUNNING THIS SCRIPT:", sys.executable)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
INPUT_MANIFEST = (
    "manifests/torgo_only_to_process.csv"  # output of filter_duration_outliers.py
)
OUTPUT_DIR = "processed_audio"  # where processed .wav files go
OUTPUT_MANIFEST = "manifests/combined_manifest_processed.csv"
PROCESSING_LOG = "manifests/audio_processing_log.csv"

PATH_COL = "file_path"
DURATION_COL = "duration_sec"

TARGET_SR = 16000
TARGET_LUFS = (
    -23.0
)  # broadcast-standard reference; adjust if your pipeline expects another value
MIN_DURATION_SEC = 0.20  # safety-net floor; should already be enforced upstream

# Root directory your file_path values are relative to (adjust to your setup)
DATA_ROOT = Path(".")


def load_audio_safely(path: Path):
    """Attempt to load audio; return (audio, sr) or raise on failure."""
    audio, sr = sf.read(str(path), always_2d=False)
    return audio, sr


def process_file(src_path: Path, dst_path: Path):
    """
    Runs steps 1-5 on a single file. Returns a dict with status/reason.
    Raises nothing — all failures are caught and logged.
    """
    try:
        audio, sr = load_audio_safely(src_path)
    except Exception as e:
        return {"status": "failed", "reason": f"unreadable/corrupt file: {e}"}

    if audio is None or len(audio) == 0:
        return {"status": "failed", "reason": "empty audio buffer"}

    # --- Step 3: mono conversion (only if stereo) ---
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # --- Step 2: resample to target SR (only if different) ---
    if sr != TARGET_SR:
        try:
            audio = librosa.resample(
                audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR
            )
            sr = TARGET_SR
        except Exception as e:
            return {"status": "failed", "reason": f"resample failed: {e}"}

    # --- Step 6: minimum duration check (safety net) ---
    duration = len(audio) / sr
    if duration < MIN_DURATION_SEC:
        return {
            "status": "skipped",
            "reason": f"duration {duration:.3f}s below floor {MIN_DURATION_SEC}s",
        }

    # --- Step 4: DC offset removal ---
    audio = audio - np.mean(audio)

    # --- Step 5: loudness normalization to target LUFS ---
    try:
        meter = pyln.Meter(sr)
        current_loudness = meter.integrated_loudness(audio)
        # pyloudnorm returns -inf for near-silent audio; guard against that
        if np.isfinite(current_loudness):
            audio = pyln.normalize.loudness(audio, current_loudness, TARGET_LUFS)
        else:
            return {
                "status": "skipped",
                "reason": "near-silent audio, loudness undefined (-inf LUFS)",
            }
    except Exception as e:
        return {"status": "failed", "reason": f"loudness normalization failed: {e}"}

    # Guard against clipping introduced by normalization
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak * 0.99

    # --- Write output ---
    try:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_path), audio, sr, subtype="PCM_16")
    except Exception as e:
        return {"status": "failed", "reason": f"write failed: {e}"}

    return {"status": "ok", "reason": "", "duration_sec": duration}


def main():
    df = pd.read_csv(INPUT_MANIFEST)
    out_dir = Path(OUTPUT_DIR)

    records = []
    processed_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        src_path = DATA_ROOT / row[PATH_COL]
        # Mirror the relative path structure inside the output dir
        rel_path = Path(row[PATH_COL])
        dst_path = out_dir / rel_path

        result = process_file(src_path, dst_path)
        result[PATH_COL] = row[PATH_COL]
        records.append(result)

        if result["status"] == "ok":
            new_row = row.copy()
            new_row[PATH_COL] = str(dst_path)
            new_row[DURATION_COL] = result["duration_sec"]
            processed_rows.append(new_row)

    log_df = pd.DataFrame(records)
    log_df.to_csv(PROCESSING_LOG, index=False)

    processed_df = pd.DataFrame(processed_rows)
    processed_df.to_csv(OUTPUT_MANIFEST, index=False)

    # --- Summary ---
    status_counts = log_df["status"].value_counts()
    print("\n=== Processing Summary ===")
    print(status_counts.to_string())
    print(f"\nProcessed manifest saved to: {Path(OUTPUT_MANIFEST).resolve()}")
    print(f"Processing log saved to:     {Path(PROCESSING_LOG).resolve()}")

    if "failed" in status_counts:
        print(
            f"\n{status_counts['failed']} files failed — review {PROCESSING_LOG} before proceeding to the split."
        )


if __name__ == "__main__":
    main()

# # merge_processed_outputs.py
# import pandas as pd

# torgo_done = pd.read_csv("manifests/combined_manifest_processed.csv")  # freshly re-run, TORGO only
# uaspeech_done = pd.read_csv("manifests/uaspeech_processed_only.csv")   # the copy you saved

# final = pd.concat([torgo_done, uaspeech_done], ignore_index=True)
# final.to_csv("manifests/combined_manifest_all_processed.csv", index=False)

# print(f"Merged: {len(final)} rows")
# print(final["dataset"].value_counts())
