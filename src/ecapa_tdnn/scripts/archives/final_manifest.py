# reconcile_final_manifest.py
from pathlib import Path

import pandas as pd

ready = pd.read_csv("manifests/combined_manifest_ready.csv")
all_processed = pd.read_csv("manifests/combined_manifest_all_processed.csv")

# Extract a comparable stem for TORGO rows from both files (paths differ: raw/... vs processed_audio/raw/...)
ready_torgo = ready[ready["dataset"] == "torgo"].copy()
proc_torgo = all_processed[all_processed["dataset"] == "torgo"].copy()

ready_torgo["stem"] = ready_torgo["file_path"].apply(lambda p: Path(p).stem)
proc_torgo["stem"] = proc_torgo["file_path"].apply(lambda p: Path(p).stem)

missing_from_processed = set(ready_torgo["stem"]) - set(proc_torgo["stem"])
print(
    f"TORGO files in 'ready' but missing from 'all_processed': {len(missing_from_processed)}"
)

if missing_from_processed:
    missing_rows = ready_torgo[ready_torgo["stem"].isin(missing_from_processed)]
    print(
        missing_rows[
            ["file_path", "duration_sec", "transcription", "global_speaker_id"]
        ]
    )

    # Cross-reference against the processing log to get the actual failure reason
    log = pd.read_csv("manifests/audio_processing_log.csv")
    log["stem"] = log["file_path"].apply(lambda p: Path(p).stem)
    reasons = log[log["stem"].isin(missing_from_processed)]
    print("\nReasons from audio_processing_log.csv:")
    print(reasons[["file_path", "status", "reason"]])
