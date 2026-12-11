import random
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).parent.parent
manifest_path = ROOT / "manifests" / "torgo_manifest.csv"

df = pd.read_csv(manifest_path)
print(f"Loaded manifest: {len(df):,} rows\n")

# Sample rows spread across the file, not just the first few
random.seed(42)
sample_idx = random.sample(range(len(df)), min(15, len(df)))

print("=== Alignment check: manifest duration vs actual file duration ===\n")
mismatches = []

for idx in sample_idx:
    row = df.iloc[idx]
    file_path = Path(row["file_path"])

    if not file_path.exists():
        print(f"[{idx}] MISSING FILE: {file_path}")
        mismatches.append(idx)
        continue

    actual_duration = sf.info(file_path).duration
    manifest_duration = row["duration_sec"]
    diff = abs(actual_duration - manifest_duration)

    status = "OK" if diff < 0.05 else "MISMATCH"
    if status == "MISMATCH":
        mismatches.append(idx)

    print(f"[{idx}] {file_path.name}")
    print(
        f'      speaker={row["global_speaker_id"]}  transcription="{row["transcription"]}"'
    )
    print(
        f"      manifest_duration={manifest_duration:.3f}s  actual_duration={actual_duration:.3f}s  diff={diff:.3f}s  [{status}]\n"
    )

print("=" * 50)
if mismatches:
    print(f"WARNING: {len(mismatches)}/{len(sample_idx)} rows FAILED alignment check.")
    print(f"Mismatched indices: {mismatches}")
    print("Do NOT trust file_path <-> transcription pairing until this is fixed.")
else:
    print(f"PASS: All {len(sample_idx)} sampled rows aligned within tolerance.")
    print("file_path <-> transcription pairing looks correct.")
