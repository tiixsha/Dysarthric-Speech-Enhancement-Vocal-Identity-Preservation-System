"""
trim_silence_uaspeech.py

Applies energy-based silence trimming to UASpeech audio files:
  - Scans each file frame-by-frame (30ms frames)
  - Finds the first and last frame above the energy threshold
  - Trims everything outside that range (with a small padding buffer)
  - Writes trimmed audio to a new directory
  - Recomputes duration_sec post-trim and writes an updated manifest
  - Logs before/after duration and silence ratio per file, for review

Run on the FULL UASpeech set, not just the known top-15 outliers —
many files may have partial silence padding that didn't make the
top-15 cut but still hurts embedding quality if left untrimmed.

Usage:
    python trim_silence_uaspeech.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
INPUT_MANIFEST = ROOT / "manifests" / "combined_manifest_durations_filled.csv"
OUTPUT_DIR = ROOT / "processed_audio" / "uaspeech_trimmed"
OUTPUT_MANIFEST = ROOT / "manifests" / "combined_manifest_uaspeech_trimmed.csv"
TRIM_LOG = ROOT / "manifests" / "uaspeech_trim_log.csv"

SILENCE_THRESHOLD_DB = -40.0
FRAME_MS = 30
PAD_MS = (
    100  # keep a small buffer around detected speech, avoid clipping onsets/offsets
)
MIN_TRIMMED_DURATION_SEC = 0.20  # if trimming leaves less than this, flag as suspicious


def rms_db(frame):
    rms = np.sqrt(np.mean(frame.astype(np.float64) ** 2) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


MAX_GAP_MS = 300  # merge voiced frames separated by a gap shorter than this (avoid chopping one word into fragments)


def trim_silence(audio, sr):
    """
    Finds the longest contiguous voiced segment, merging small gaps first.
    This handles INTERIOR silence, not just leading/trailing silence —
    important when a stray noise burst near the start/end otherwise
    anchors a naive first-to-last trim and leaves a long silent middle intact.
    """
    frame_len = int(sr * FRAME_MS / 1000)
    pad_len = int(sr * PAD_MS / 1000)
    max_gap_frames = max(1, int(MAX_GAP_MS / FRAME_MS))
    n_frames = len(audio) // frame_len

    if n_frames == 0:
        return audio, 0.0  # too short to frame; leave as-is

    energies = np.array(
        [rms_db(audio[i * frame_len : (i + 1) * frame_len]) for i in range(n_frames)]
    )
    is_voiced = energies >= SILENCE_THRESHOLD_DB

    if not is_voiced.any():
        return audio, 1.0  # entirely below threshold — no detected speech at all

    # Merge voiced frames separated by gaps shorter than max_gap_frames
    merged = is_voiced.copy()
    gap_start = None
    for i, v in enumerate(is_voiced):
        if not v and gap_start is None:
            gap_start = i
        elif v and gap_start is not None:
            if i - gap_start <= max_gap_frames:
                merged[gap_start:i] = True
            gap_start = None

    # Find contiguous voiced runs in the merged mask, pick the longest
    runs = []
    run_start = None
    for i, v in enumerate(merged):
        if v and run_start is None:
            run_start = i
        elif not v and run_start is not None:
            runs.append((run_start, i))
            run_start = None
    if run_start is not None:
        runs.append((run_start, len(merged)))

    longest_run = max(runs, key=lambda r: r[1] - r[0])
    start_frame, end_frame = longest_run

    start_sample = max(0, start_frame * frame_len - pad_len)
    end_sample = min(len(audio), end_frame * frame_len + pad_len)

    trimmed = audio[start_sample:end_sample]
    silence_ratio_before = 1 - (is_voiced.sum() / n_frames)
    return trimmed, silence_ratio_before


def main():
    df = pd.read_csv(INPUT_MANIFEST)
    ua = df[df["file_path"].str.lower().str.contains("uaspeech")].copy()

    records = []
    updated_rows = []

    for _, row in tqdm(ua.iterrows(), total=len(ua), desc="Trimming UASpeech"):
        src_path = Path(row["file_path"])
        try:
            audio, sr = sf.read(str(src_path))
        except Exception as e:
            records.append(
                {
                    "file_path": row["file_path"],
                    "status": "failed",
                    "reason": f"read error: {e}",
                }
            )
            continue

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        duration_before = len(audio) / sr
        trimmed, silence_ratio = trim_silence(audio, sr)
        duration_after = len(trimmed) / sr

        if duration_after < MIN_TRIMMED_DURATION_SEC:
            records.append(
                {
                    "file_path": row["file_path"],
                    "status": "flagged",
                    "reason": f"trimmed duration {duration_after:.3f}s below floor "
                    f"({duration_before:.2f}s -> {duration_after:.2f}s, "
                    f"silence_ratio={silence_ratio * 100:.1f}%) — no real speech detected?",
                }
            )
            continue

        # Mirror directory structure under OUTPUT_DIR
        rel_path = Path(row["file_path"])
        dst_path = (
            OUTPUT_DIR / rel_path.name
            if rel_path.is_absolute()
            else OUTPUT_DIR / rel_path
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_path), trimmed, sr, subtype="PCM_16")

        records.append(
            {
                "file_path": row["file_path"],
                "status": "trimmed",
                "reason": f"{duration_before:.2f}s -> {duration_after:.2f}s "
                f"(silence_ratio={silence_ratio * 100:.1f}%)",
            }
        )

        new_row = row.copy()
        new_row["file_path"] = str(dst_path)
        new_row["duration_sec"] = duration_after
        updated_rows.append(new_row)

    log_df = pd.DataFrame(records)
    log_df.to_csv(TRIM_LOG, index=False)

    updated_df = pd.DataFrame(updated_rows)
    updated_df.to_csv(OUTPUT_MANIFEST, index=False)

    print("=== Trim Summary ===")
    print(log_df["status"].value_counts().to_string())
    print(f"\nTrimmed manifest saved to: {OUTPUT_MANIFEST}")
    print(f"Trim log saved to:         {TRIM_LOG}")

    if "flagged" in log_df["status"].values:
        n_flagged = (log_df["status"] == "flagged").sum()
        print(
            f"\n{n_flagged} files flagged as having no real detectable speech — review {TRIM_LOG.name}"
        )


if __name__ == "__main__":
    main()
