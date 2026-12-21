# Reorganization Log (`CHANGES.md`)

This file tracks all structural moves, cleanups, and engineering decisions made during the repository reorganization.

## Phase 1 & 2: Discovery & Decisions
- **Unified Environment**: Consolidated separate Python 3.13 (`myenv`) and Python 3.11 (`ecapa-env`, `Datasets/myenv`) environments into a single **Python 3.11** environment (`requirements.txt` + `pyproject.toml`), matching `Proposal.pdf` and `speechbrain==0.5.14` / `torch==2.6.0` compatibility.
- **Single README**: Consolidated all documentation into a single root `README.md`.
- **Duplicate `feature_extraction.py` Resolution**: Diffed `Acquisition-Preprocessing/feature_extraction.py` against `Acquisition-Preprocessing/AcquistionandPreprocessing/src/feature_extraction.py`; the former was 100% commented out and removed, while the active `src/feature_extraction.py` was kept.
- **Dataset Deduplication**: Retained the newer `Datasets/` workspace (Aug 16) under `data/ecapa/` and removed older duplicate copies (`Datasets - Copy/`, `ECAPA-TDNN/Datasets/`), discarded audio (`Discarded/torgo_wav/`), and `.zip` archives (`Datasets.zip`, `ECAPA-TDNN.zip`, `AcquistionandPreprocessing.zip`) after creating a full external backup.
- **Gitignored Data & Manifests**: Excluded `data/` (raw/processed audio, pretrained models, checkpoints, and 2–23 MB manifest CSVs) and `certs/` (`*.pem`, `*.key`) from version control.
- **Research Paper Filtering**: Kept 6 speech/ECAPA/BiLSTM/dysarthria papers in `docs/research/` and removed 2 exact SHA-256 duplicates (`2506.11165`, `phasized Channel Attention, Propagation and Aggregation.pdf`) and 8 unrelated papers (OFDM, 802.11n, WiFi sensing, image denoising, code review, LaTeX equations).

## Phase 3: Execution
1. **Backups**: Created full workspace backup at `d:\Work\Projects\Major_Project_backup_20261207` and Git branch `backup/pre-reorg`.
2. **Git History Reconciliation**: Merged `origin/main` (`0adf7ea`) cleanly into local `main` (no force-push), untracked previously committed `__pycache__/*.pyc` and `captured_utterances/*` (`f8cdcfc`), and promoted `.git` to the repository root.
3. **Moves (`git mv` & restructuring)**:
   - `Acquisition-Preprocessing/AcquistionandPreprocessing/src/*` → `src/acquisition_preprocessing/`
   - `Acquisition-Preprocessing/AcquistionandPreprocessing/static/*` → `src/acquisition_preprocessing/static/`
   - `Acquisition-Preprocessing/AcquistionandPreprocessing/captured_utterances/*` → `data/acquisition/captured_utterances/`
   - `Acquisition-Preprocessing/AcquistionandPreprocessing/{cert,key}.pem` → `certs/` (untracked, gitignored)
   - `ECAPA-TDNN/main.py` → `src/ecapa_tdnn/main.py`
   - `Datasets/scripts/*` → `src/ecapa_tdnn/scripts/`
   - `Datasets/{raw,processed_audio,manifests,pretrained_models,checkpoints,splits}` → `data/ecapa/`
   - `Reports/Proposal.pdf` → `docs/proposal/Proposal.pdf`
   - Selected speech/ML PDFs from `Research Paper/` → `docs/research/`
4. **Import & Path Fixes**:
   - Updated `src/acquisition_preprocessing/preprocessing.py` (`from acquisition_preprocessing.rnnoise_backend import ...`).
   - Updated `src/acquisition_preprocessing/server.py` (`from acquisition_preprocessing.preprocessing import ...`, `STATIC_DIR`, and `OUT_DIR` pointing to `data/acquisition/captured_utterances`).
   - Updated `src/acquisition_preprocessing/run_feature_extraction_batch.py` (`from acquisition_preprocessing.feature_extraction import ...`).
5. **Repo Standards**: Added `.gitignore`, `LICENSE` (MIT), `pyproject.toml`, `requirements.txt`, `README.md`, `tests/test_imports.py`, `.github/pull_request_template.md`, and `.github/workflows/ci.yml`.
- **Project Naming**: Removed `DysarthriaClear` / `dysarthria-clear` references from `README.md`, `pyproject.toml`, and `requirements.txt`, standardizing on **Dysarthric Speech Enhancement and Vocal Identity Preservation System**.
- **Audio Acquisition Fix**: Added `ensure_float32_audio()` in `src/acquisition_preprocessing/feature_extraction.py` so `extract_features()` seamlessly accepts `int16` PCM directly from `preprocessing.run_pipeline()`, and added an end-to-end in-memory pipeline test in `tests/test_imports.py`.
- **ECAPA-TDNN Fine-Tuning & Evaluation (`feat/ecapa-finetuning`)**:
  - Updated `src/ecapa_tdnn/scripts/training/speaker_dataset.py` to resolve manifest audio paths relative to `data/ecapa/` and apply 4.0s random training crops (preventing Windows CUDA TDR timeouts on long clips).
  - Fixed `AAMSoftmax` `sqrt(0)` backward NaN in `src/ecapa_tdnn/scripts/training/aam_softmax_head.py`, added gradient clipping & finite-loss/grad guards in `src/ecapa_tdnn/scripts/training/train_ecapa.py`, and pinned `speechbrain==1.0.3` + `huggingface_hub<1.0.0`.
  - Added `src/ecapa_tdnn/scripts/evaluation/evaluate_finetuned_ecapa.py` to benchmark pretrained vs. fine-tuned ECAPA-TDNN on the speaker-disjoint `test` split (`n=1000` pairs):
    - **Pretrained Baseline**: `EER=0.2120`, `AUC=0.8676` (TORGO `0.2037`, UA-Speech `0.2130`, Dysarthric `0.2053`, Typical `0.2112`)
    - **Fine-Tuned Epoch 2** (`val_EER=0.0750`): `EER=0.1620`, `AUC=0.9088` (TORGO `0.1667`, UA-Speech `0.1729`, Dysarthric `0.1847`, Typical `0.1394`)
- **VITS Digital Twin Target Generator**: Scaffolded `src/vits_digital_twin/` (`speaker_reference.py`, `generate_targets.py`) and `tests/test_vits_digital_twin.py` to generate 16 kHz clean Digital Twin targets for transcribed TORGO dysarthric utterances (`4,484` train+val rows) and score identity preservation (SECS) using `ecapa_finetuned_best.pt`.
- **VITS Digital Twin Generation Complete**:
  - Generated `4,484` pseudo-parallel `(dysarthric, clean_digital_twin)` 16 kHz WAV pairs (`train`: `4,036`, `val`: `448`) in `data/vits_targets/manifests/parallel_torgo_manifest.csv`.
  - Mean durations: `3.68 s` (dysarthric) → `1.63 s` (clean VITS); mean ECAPA-TDNN `secs_score = 0.1198` (max `0.5778`, `torgo_F04` mean `0.2038`, `torgo_M03` mean `0.1905`; vs. `diff_cos = 0.0062` baseline).
  - Updated `requirements.txt` with `coqui-tts==0.25.3` and `transformers<=4.46.2,>=4.43.0`.
- **README Alignment**: Updated `README.md` to reflect the full 7-subsystem / 8-stage proposed architecture from `docs/proposal/Proposal.pdf` (including Mermaid pipeline diagram, implementation status table, ECAPA-TDNN & VITS Digital Twin benchmarks, and updated repository layout).
- **CI & Ruff Cleanup**: Formatted `src/` and `tests/` with Ruff, resolved all 17 non-`E501` lint errors, and added `ignore = ["E501"]` to `pyproject.toml` so `ruff check src/ tests/` and `pytest tests/ -v` both pass cleanly.
- **Step 1 — Shared Foundation & Pipeline Orchestrator**:
  - Created `src/common/` (`audio.py`, `mel.py`, `interfaces.py`, `speaker.py`) with HiFi-GAN-compatible 16 kHz Log-Mel extraction (`n_fft=1024`, `win_length=1024`, `hop_length=256`, `80` Mels, `0–8000 Hz`, `power=1.0`, `slaney`, `log(clamp(x, 1e-5))`), ECAPA speaker wrapper, component protocols, and pass-through stubs (`StubSpeakerEncoder`, `StubRestorer`, `StubVocoder`, `StubIntentClassifier`).
  - Created `src/pipeline/orchestrator.py` (`SpeechEnhancementPipeline`) running `preprocessing -> features -> embedding -> restore -> vocode -> classify` with per-stage `timings_ms`.
  - Wired `src/acquisition_preprocessing/feature_extraction.py` to `common.mel.compute_log_mel` and `common.audio.ensure_float32_audio`, and updated the stale `MIN_SPEECH_PROB` docstring reference.
  - Added `tests/test_pipeline.py` covering shared Mel alignment, PCM roundtrips, and end-to-end WAV-to-WAV stub pipeline execution.
- **Data Layout & Root-Runnable Scripts**:
  - Created `src/common/config.py` (`ProjectPaths` / `PATHS` with `DYSARTHRIA_DATA_DIR` override) and added package `__init__.py` files under `src/ecapa_tdnn/scripts/`.
  - Updated `src/ecapa_tdnn/main.py`, `train_ecapa.py`, `compute_eer_auc.py`, and `evaluate_finetuned_ecapa.py` to use package imports and `PATHS` so they run directly from the repo root (`python -m ...`).
  - Added `docs/DATA.md` documenting the exact `data/` layout and fresh-clone reproduction steps, and updated `README.md`.
- **Evaluation Harness & Baselines**:
  - Created `src/evaluation/metrics.py` (`word_error_rate`, `cosine_similarity`, `compute_mcd_dtw`, `compute_pesq`, `summarize_latencies`, `WhisperASR`) and `src/evaluation/run.py` (`python -m evaluation.run`).
  - Added `tests/test_evaluation.py` and `pesq>=0.0.4` in `requirements.txt`.
- **Control-to-Dysarthric VC Targets**:
  - Added `src/vits_digital_twin/vc_targets.py` (`build_control_dysarthric_pairs`, `generate_vc_targets`) matching `4,418 / 4,484` (98.5%) transcribed TORGO dysarthric utterances with gender-matched control speakers (`FC01–03`, `MC01–04`) reading the exact same prompt, converted via FreeVC (`freevc24`) and scored with fine-tuned ECAPA-TDNN.
  - Added `tests/test_vc_targets.py` (`12 passed` across `pytest tests/ -v`, `ruff check` 0 errors).
  - 10-pair smoke test results: **Mean SECS = `0.2263`** (vs. `0.1198` YourTTS), **Mean duration = `3.91 s`** (vs. `4.11 s` dysarthric, compared to `1.63 s` YourTTS).
- **HiFi-GAN Neural Vocoder (`src/vocoder/`)**:
  - Added `src/vocoder/hifigan.py` (`HiFiGANVocoder` wrapping `speechbrain/tts-hifigan-libritts-16kHz` behind `NeuralVocoder`), `src/vocoder/evaluate_copy_synthesis.py`, and `tests/test_vocoder.py`.
  - Added `vocoder_dir`, `vocoder_pretrained_dir`, and `vocoder_checkpoint_path` to `src/common/config.py`.
  - Verified `common.mel.compute_log_mel` matches SpeechBrain `mel_spectogram` (`mean -5.199` vs `-5.197`, `std 1.331` vs `1.330`).
  - TORGO Test copy-synthesis (`n=20`): HiFi-GAN achieved `SECS = 0.8596`, `p50 = 140.10 ms` (2.5× faster than Griffin-Lim `353.04 ms`), `MCD = 60.316 dB`, `PESQ = 2.266` (`ruff check` 0 errors, `14 passed` in `pytest`).
- **Emergency Intent Dataset & BiLSTM Classifier (`src/intent_classifier/`)**:
  - Created `src/intent_classifier/model.py` (`BiLSTMIntentNet`: 2-layer BiLSTM 256/dir + Temporal Attention Pooling + 11-class head; `BiLSTMIntentClassifier` with `0.85` default emergency threshold and `0.70` safety threshold for `"Cannot Breathe"`).
  - Created `src/intent_classifier/build_dataset.py` (multi-speaker YourTTS synthesis for 10 emergency classes + speaker-disjoint `'none'` distractors from TORGO/UA-Speech + SNR noise augmentation), `train.py`, and `evaluate.py` (including `--through-vocoder` evaluation).
  - Added `intent_dir`, `intent_manifest`, `intent_checkpoint_path` to `src/common/config.py` and `tests/test_intent_classifier.py`.
- **ECAPA-TDNN 5-Epoch Fine-Tuning Complete**:
  - Disabled cuDNN in `src/ecapa_tdnn/scripts/training/train_ecapa.py` (`torch.backends.cudnn.enabled = False`) and added `ecapa_last.pt` + `--resume` checkpointing.
  - Completed all 5 epochs with `skipped=0`; `train_loss` converged `4.6242 -> 0.7724`, best `val_EER = 0.0500` (Epoch 4).
  - Speaker-disjoint `test` split (`n=1000`): **`EER = 0.1580`** (vs `0.2120` pretrained), **`AUC = 0.9129`** (vs `0.8676`), TORGO `0.1790`, UA-Speech `0.1598`, Dysarthric `0.1928`, Typical `0.1266`.
- **Emergency Intent Dataset & BiLSTM Training Results**:
  - Generated `1,485` speaker-disjoint samples (`205` emergency across 10 classes + `none` distractors per split) in `data/intent/manifests/intent_manifest.csv`.
  - Added utterance-level CMVN (`model.py` & `train.py`), SpecAugment, and inverse-frequency class weights (`train.py`).
  - Trained 30 epochs (`val_acc = 0.9169`, `val_emergency_recall = 0.8732`), saved `data/intent/checkpoints/bilstm_intent_best.pt`.
  - Speaker-disjoint `test` split (`n = 355`):
    - **Direct MFCC**: `89%` accuracy, **`0.8360` Macro Emergency Recall** (`Emergency`: `1.00`, `Hospital`: `1.00`, `Call Family`: `0.95`, `Ambulance`: `0.90`, `Cannot Breathe`: `0.85`).
    - **Through HiFi-GAN Vocoder**: `86%` accuracy, **`0.7770` Macro Emergency Recall** (`none` precision `1.00`, recall `0.99`).
- **Dataset Directory Rename**: Renamed `data/ecapa/` to `data/corpora/` to reflect shared use across ECAPA-TDNN, VITS/FreeVC, Speech Restoration, HiFi-GAN, and Evaluation; updated `src/common/config.py`, `src/common/speaker.py`, `src/vits_digital_twin/generate_targets.py`, `docs/DATA.md`, `README.md`, and local manifest CSV paths.
- **FastAPI Backend, Storage & Caregiver Alerts (`src/backend/`)**:
  - Created `src/backend/storage.py` (`BackendStore` SQLite schema for `users`, `caregivers`, `embeddings`, `sessions`, `alerts`, plus `EmbeddingCache` with optional Redis backing).
  - Created `src/backend/alerts.py` (`AlertDispatcher` for FCM push + Twilio SMS with dry-run mode when credentials are unset).
  - Created `src/backend/app.py` (`POST /users`, `POST /caregivers`, `POST /enroll`, `POST /enhance`, `GET /history`, `POST /alerts/test`, `WS /stream`, `GET /health`).
  - Added `backend_dir` and `backend_db_path` to `src/common/config.py`, and `tests/test_backend.py`.
- **Docker & Flutter Mobile Client**:
  - Added `Dockerfile`, `docker-compose.yml` (FastAPI API + Redis cache + `./data` volume), and `.dockerignore`.
  - Added `DYSARTHRIA_LOAD_MODELS=1` runtime wiring in `src/backend/app.py` (`_build_default_pipeline`) to load fine-tuned ECAPA-TDNN, HiFi-GAN, and BiLSTM checkpoints in production.
  - Scaffolded accessible Flutter 3.22 / Dart 3.4 mobile app under `mobile/` (`pubspec.yaml`, `api_client.dart`, `talk_screen.dart`, `enroll_screen.dart`, `caregivers_screen.dart`, `history_screen.dart`, `main.dart`, `README.md`).
- **MCD Fix (`src/evaluation/metrics.py`)**:
  - `compute_mcd_dtw` applied the `10/ln(10)` dB factor to `librosa.feature.mfcc` cepstra, which are already in dB (10·log10 power), inflating MCD ~10x (e.g. the `60.316 dB` copy-synthesis figure). It now uses the standard front end: WORLD (`pyworld`) spectral envelope -> mel-cepstrum (order 24, alpha 0.42, numpy port of `pysptk.sp2mc`) -> DTW -> MCD excluding c0. Previously reported MCD numbers need re-running.
  - Added `pyworld==0.3.5` and `httpx2` (required by the starlette>=1.x `TestClient` in `tests/test_backend.py`) to `requirements.txt`.
- **Step 6 — Speech Restoration Network (`src/restoration/`), experimental: no trained model beats raw audio yet (numbers in `STEPS.md`)**:
  - First design (`model.py`, `losses.py`, `train.py`): Conformer encoder with FiLM speaker conditioning, length predictor and position-query decoder. Trained; its output is unintelligible.
  - Second design (`align.py`, `frame_data.py`, `frame_model.py`, `train_frame.py`): targets aligned to the source with DTW on HuBERT features, then a Conformer + FiLM predicts a correction to the input Mel. Logs Whisper WER on held-out sentences and picks the best checkpoint by it. Trained; WER is worse than its input. `calibrate.py` adds a per-bin correction for over-smoothing.
  - `data.py`: Mel cache with prompt-level hold-out (the earlier split leaked prompts into validation). `uaspeech.py`: 9,900 real dysarthric/healthy word pairs. `evaluate.py`: WER and SECS of raw, passthrough, restored and target audio. `inference.py`: `ConformerRestorer` loads either design; `pipeline/orchestrator.py` passes the waveform when the model needs HuBERT features.
  - `evaluation/raw_baseline.py`: per-speaker WER of raw audio and targets. `WhisperASR` gained `max_new_tokens` and fp16 on GPU.
  - `vits_digital_twin/vc_targets.py`: 30 s reference by default, `secs_enrolled` column.
  - `PATHS.restoration_*` in `src/common/config.py`; the backend loads `restoration_best.pt` from `data/restoration/checkpoints/` if present, so keep failed models out of it.
- **RNNoise off by default (`src/acquisition_preprocessing/preprocessing.py`)**: `run_pipeline(use_rnnoise=False)`; its output was 20 ms late when mixed with the dry signal (echo), now aligned. It raised WER on clean and noisy dysarthric speech (numbers in `STEPS.md`, Step 3). Departs from the proposal. `rnnoise_mean_speech_prob` is `None` when off; tests in `tests/test_preprocessing.py`.
