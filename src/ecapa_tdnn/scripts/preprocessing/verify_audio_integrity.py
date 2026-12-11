# verify_audio_integrity.py
import pandas as pd
import torch
import torchaudio

manifest = pd.read_csv("manifests/combined_manifest_TRUE_final.csv")
results = []

for i, row in enumerate(manifest.itertuples()):
    if i % 2000 == 0:
        print(f"{i}/{len(manifest)}")
    try:
        waveform, sr = torchaudio.load(row.file_path)
        rms = waveform.pow(2).mean().sqrt().item()
        results.append(
            {
                "file_path": row.file_path,
                "dataset": row.dataset,
                "loaded_ok": True,
                "sample_rate": sr,
                "num_channels": waveform.shape[0],
                "num_samples": waveform.shape[1],
                "measured_duration": waveform.shape[1] / sr,
                "manifest_duration": row.duration_sec,
                "rms": rms,
                "max_abs_amplitude": waveform.abs().max().item(),
                "has_nan_or_inf": bool(
                    torch.isnan(waveform).any() or torch.isinf(waveform).any()
                ),
            }
        )
    except Exception as e:
        results.append(
            {
                "file_path": row.file_path,
                "dataset": row.dataset,
                "loaded_ok": False,
                "error": str(e),
            }
        )

report = pd.DataFrame(results)
report.to_csv("manifests/audio_integrity_report.csv", index=False)

print("\n=== Summary ===")
print(f"Failed to load: {(~report['loaded_ok']).sum()}")
print(f"\nSample rates found: {report['sample_rate'].value_counts(dropna=False)}")
print(f"\nChannel counts: {report['num_channels'].value_counts(dropna=False)}")
print(f"\nSilent/near-silent files (rms < 0.0001): {(report['rms'] < 0.0001).sum()}")
print(
    f"\nClipped files (max_abs >= 0.999): {(report['max_abs_amplitude'] >= 0.999).sum()}"
)
print(f"\nFiles with NaN/Inf: {report['has_nan_or_inf'].sum()}")
print(
    f"\nDuration mismatch >0.05s vs manifest: {(abs(report['measured_duration'] - report['manifest_duration']) > 0.05).sum()}"
)
