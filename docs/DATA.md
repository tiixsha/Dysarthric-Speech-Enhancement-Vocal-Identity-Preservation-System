# Data Layout & Reproducibility Guide

All audio corpora, processed waveforms, manifests, pretrained weights, checkpoints, and synthesized targets are excluded from Git via `.gitignore` and stored under `data/` (or a custom directory pointed to by `DYSARTHRIA_DATA_DIR`).

## Directory Structure

```text
data/
├── acquisition/
│   └── captured_utterances/
│       ├── raw/                       # 16 kHz PCM utterances captured by VAD
│       ├── processed/                 # Output of 5-stage preprocessing
│       ├── rejected/                  # Utterances failing duration/VAD gates
│       └── features/                  # .npz feature bundles
├── corpora/
│   ├── raw/
│   │   ├── torgo_hf_wav/              # Raw TORGO recordings
│   │   └── uaspeech_wav/              # Raw UA-Speech recordings
│   ├── processed_audio/
│   │   ├── raw/torgo_hf_wav/          # Normalized 16 kHz TORGO audio
│   │   └── uaspeech_trimmed/          # Silence-trimmed 16 kHz UA-Speech audio
│   ├── manifests/
│   │   ├── combined_manifest_TRUE_final.csv
│   │   ├── split_manifest.csv         # Speaker-disjoint test + train/val splits
│   │   ├── baseline_similarity_results.csv
│   │   └── finetuned_test_similarity_results.csv
│   ├── pretrained_models/
│   │   └── spkrec-ecapa-voxceleb/     # SpeechBrain pretrained ECAPA-TDNN cache
│   └── checkpoints/
│       └── ecapa_finetuned_best.pt    # Fine-tuned ECAPA-TDNN checkpoint
├── vits_targets/
│   ├── wav/                           # Clean 16 kHz Digital Twin WAVs by speaker
│   ├── vc_wav/                        # FreeVC control->dysarthric targets by speaker
│   ├── vc_wav_ref30s/                 # Same, with a 30 s voice reference
│   └── manifests/
│       ├── parallel_torgo_manifest.csv
│       └── parallel_torgo_vc_manifest.csv
│       └── parallel_torgo_vc_ref30s_manifest.csv   # input to restoration training
└── restoration/
    ├── cache/                         # python -m restoration.data
    │   ├── mels/<uid>.npz             # src / tgt raw log-Mel [80, T]
    │   ├── speakers.npz               # per-speaker mean ECAPA embedding
    │   ├── stats.npz                  # per-bin Mel mean/std (train split)
    │   └── index.csv
    └── checkpoints/                   # python -m restoration.train
        ├── restoration_best.pt
        ├── restoration_last.pt
        └── log.csv
```

## Custom Data Location

By default, `src/common/config.py` (`PATHS`) resolves `data/` inside the repository root. If your team stores datasets on a shared or external drive, set `DYSARTHRIA_DATA_DIR`:

```powershell
$env:DYSARTHRIA_DATA_DIR = "D:\SharedDatasets\dysarthria_data"
```

## Reproducing ECAPA-TDNN Results from a Fresh Clone

1. Create and activate the Python 3.11 environment from the repo root:
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install -e . --no-deps
   ```
2. Place the shared `data/` folder at `<repo_root>/data/` (or set `DYSARTHRIA_DATA_DIR`).
3. Run evaluation directly from the repo root (no `cd` required):
   ```powershell
   python -m ecapa_tdnn.scripts.evaluation.compute_eer_auc
   python -m ecapa_tdnn.scripts.evaluation.evaluate_finetuned_ecapa
   ```
4. To re-run fine-tuning from scratch:
   ```powershell
   python -m ecapa_tdnn.scripts.training.train_ecapa
   ```

## Training the Restoration Model (Step 6)

Experimental: no trained model beats raw audio yet (see `STEPS.md`). After the
FreeVC targets exist (`python -m vits_digital_twin.vc_targets`), from `src/`:

```powershell
$R = "../data/restoration"
python -m restoration.data --holdout 0.12   # Mel cache, prompt-disjoint validation
python -m restoration.frame_data $R/cache ../data/vits_targets/manifests/parallel_torgo_vc_ref30s_manifest.csv
python -m restoration.train_frame --caches $R/cache --out-dir $R/my_run   # ~5 min/epoch with UA-Speech added
python -m restoration.evaluate --checkpoints mine=$R/my_run/restoration_best.pt --min-words 4 --out-dir $R/eval/my_run
```

Pass `--out-dir`: the default is the folder the backend loads from.

The backend picks up `data/restoration/checkpoints/restoration_best.pt`
automatically when `DYSARTHRIA_LOAD_MODELS=1`.
