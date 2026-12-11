from pathlib import Path

import pandas as pd
from datasets import Audio, load_dataset

print("Downloading/loading abnerh/TORGO-database from Hugging Face...")
dataset = load_dataset("abnerh/TORGO-database")
train = dataset["train"]

# Skip HF's broken auto-decode step — we decode nothing here,
# we just pull the raw file bytes and write them to disk ourselves.
train = train.cast_column("audio", Audio(decode=False))

print(f"Total rows: {len(train):,}")
print(f"Columns: {train.column_names}\n")

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "raw" / "torgo_hf_wav"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFESTS = ROOT / "manifests"
MANIFESTS.mkdir(exist_ok=True)

rows = []
for i, item in enumerate(train):
    audio_info = item["audio"]  # {'bytes': ..., 'path': ...} — raw bytes, untouched
    out_path = OUT_DIR / f"torgo_hf_{i:05d}.wav"

    if audio_info["bytes"] is not None:
        with open(out_path, "wb") as f:
            f.write(audio_info["bytes"])  # real wav file, fully playable, disk-based
    else:
        print(f"Warning: no bytes for row {i}, path was {audio_info['path']}")
        continue

    rows.append(
        {
            "file_path": str(out_path),
            "transcription": item["transcription"],
            "speech_status": item["speech_status"],
            "gender": item["gender"],
            "duration_sec": item["duration"],
        }
    )

    if i % 2000 == 0:
        print(f"  {i}/{len(train)} extracted...")

df = pd.DataFrame(rows)
df.to_csv(MANIFESTS / "torgo_hf_raw.csv", index=False)
print(f"\nExtracted {len(df)} wav files to {OUT_DIR}")
print(f"Saved manifest to {MANIFESTS / 'torgo_hf_raw.csv'}")
print("\n=== speech_status value counts ===")
print(df["speech_status"].value_counts())
print("\n=== gender value counts ===")
print(df["gender"].value_counts())
