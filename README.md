# Dysarthric Speech Enhancement and Vocal Identity Preservation System

**A real-time, software-based speech enhancement pipeline that transforms dysarthric speech into clear, intelligible audio while preserving the speaker's unique vocal identity and detecting safety-critical emergency intents.**

Developed as a Bachelor in Computer Engineering major project at **Sagarmatha Engineering College** (Institute of Engineering, Tribhuvan University, Lalitpur, Nepal).

**Authors:** Pramila Oli (`079BCT023`), Rohit Paudel (`079BCT027`), Tisha Manandhar (`079BCT035`), Tiya Shrestha (`079BCT036`)  
**Proposal:** [docs/proposal/Proposal.pdf](docs/proposal/Proposal.pdf)  
**License:** [MIT](LICENSE)

---

## Proposed System Architecture

Per Chapter 4 of [Proposal.pdf](docs/proposal/Proposal.pdf), the system operates as a cascaded pipeline across seven subsystems within a **300 ms** end-to-end latency budget:

```mermaid
flowchart LR
    A["1. Audio Acquisition<br/>(16 kHz PCM + WebRTC VAD)"] --> B["2. Audio Preprocessing<br/>(DC, Pre-emphasis, -23 LUFS,<br/>RNNoise off by default, Wiener)"]
    B --> C["3. Feature Extraction<br/>(STFT, Log-Mel 80xT,<br/>MFCC 120xT, CREPE F0, HNR)"]
    C --> D["4. Speaker Identity Encoder<br/>(ECAPA-TDNN -> 192-dim e_s)"]
    C --> E["5. Speech Restoration<br/>(Slimmed Seq2Seq Conformer + FiLM)"]
    D --> E
    T["VITS Digital Twin<br/>(Synthetic Clean Targets)"] -.->|Training Supervision| E
    E --> F["6. Neural Vocoder<br/>(HiFi-GAN + e_s)"]
    D --> F
    F --> G["Audio Output<br/>(Clear 16 kHz Speech)"]
    F --> H["7. Intent Classifier & Alerts<br/>(BiLSTM + Attention -> 10 Classes)"]
```

### Subsystem Breakdown & Implementation Status

| Subsystem | Proposed Architecture (Proposal Ch. 4) | Codebase Path | Status |
| :--- | :--- | :--- | :--- |
| **1. Audio Acquisition Layer** | 16 kHz 16-bit PCM capture, WebRTC VAD segmentation, pre-roll & hangover padding. | `src/acquisition_preprocessing/server.py`, `static/index.html` | Implemented |
| **2. Audio Preprocessing Module** | Serial 5-stage conditioning: DC offset removal, pre-emphasis ($H(z)=1-0.97z^{-1}$), `-23 LUFS` loudness normalization, RNNoise (off by default: it raised WER on dysarthric speech, see `STEPS.md` Step 3), adaptive Wiener filtering. | `src/acquisition_preprocessing/preprocessing.py`, `rnnoise_backend.py` | Implemented |
| **3. Feature Extraction Module** | Multi-path parallel extraction: STFT (`n_fft=1024`, `hop=256`, Hann) → 80-bin Log-Mel (`[80 x T]`), 120-dim MFCC (`40 + Δ + ΔΔ`), CREPE $F_0$, autocorrelation HNR. | `src/acquisition_preprocessing/feature_extraction.py`, `run_feature_extraction_batch.py` | Implemented |
| **4. Speaker Identity Encoder** | ECAPA-TDNN (SE-Res2Blocks + Attentive Statistics Pooling + L2-normalized 192-dim $e_s$), fine-tuned on TORGO & UA-Speech via AAM-Softmax. | `src/ecapa_tdnn/` | Implemented & Fine-Tuned |
| **5. Synthetic Parallel Data (VITS)** | Speaker-conditioned VITS ("Digital Twin") generating fluent clean target waveforms from transcripts + speaker reference audio for restoration supervision. | `src/vits_digital_twin/` | Implemented & Generated |
| **6. Speech Restoration Model** | Slimmed Seq2Seq Conformer encoder (6–8 layers) with FiLM speaker conditioning ($\gamma(e_s), \beta(e_s)$), 6-layer Transformer decoder, and 5-layer CNN Post-net. | — | Planned |
| **7. Neural Vocoder** | HiFi-GAN (256x transposed conv upsampling, Multi-Receptive Field Fusion, speaker conditioning, MSD/MPD discriminators, `tanh` output). | — | Planned |
| **8. Intent & Alert System** | 2-layer BiLSTM (256/dir) + Temporal Attention over re-extracted 120-dim MFCCs across 10 emergency classes (`Help`, `Emergency`, `Pain`, `Fall`, `Doctor`, `Ambulance`, `Hospital`, `Danger`, `Cannot Breathe`, `Call Family`) → FCM Push & Twilio SMS. | `src/intent_classifier/` | Implemented & Trained (Classifier) |
| **Mobile Client & Backend** | Flutter 3.22 (Dart 3.4) edge app with TFLite quantized/pruned inference, PostgreSQL + Redis session caching. | — | Planned |

---

## Target & Current Benchmark Metrics

### Proposal Targets (Chapter 5)

| Metric | Target | Description |
| :--- | :--- | :--- |
| **Word Error Rate (WER)** | `< 20%` | End-to-end intelligibility across mixed severity levels |
| **Mean Opinion Score (MOS)** | `> 3.8` | Perceptual naturalness of restored speech |
| **PESQ** | `> 3.5` | Perceptual Evaluation of Speech Quality |
| **Mel-Cepstral Distortion (MCD)** | `< 4.0 dB` | Spectral reconstruction fidelity (mild cases) |
| **Speaker Embedding Cosine Similarity (SECS)** | `> 0.85` | Vocal identity preservation against enrollment |
| **End-to-End Latency** | `< 300 ms` | Real-time edge inference budget |
| **Emergency Intent Recall** | `>= 95%` | Macro-averaged recall across 10 safety-critical classes |

### Current Component Results
- **ECAPA-TDNN Speaker Identity Encoder** (speaker-disjoint `test` split, `n = 1,000` pairs):
  - Pretrained baseline: `EER = 0.2120`, `AUC = 0.8676`
  - Fine-tuned (5-epoch run, best Epoch 4, `val_EER = 0.0500`): **`EER = 0.1580`**, **`AUC = 0.9129`** (TORGO `0.1790`, UA-Speech `0.1598`, Dysarthric `0.1928`, Typical `0.1266`)
- **VITS Digital Twin Target Generation**: `4,484` pseudo-parallel 16 kHz TORGO pairs generated (`train: 4,036`, `val: 448`), reducing mean utterance duration from `3.68 s` (dysarthric) to `1.63 s` (fluent target).

---

## Installation & Quick Start

The entire project runs in a **single unified Python 3.11 environment**.

### 1. Create and Activate the Environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run Tests & Linting

```powershell
pytest tests/ -v
ruff check src/ tests/
```

### 3. Run the Audio Acquisition & Preprocessing Server

```powershell
uvicorn acquisition_preprocessing.server:app --host 0.0.0.0 --port 8000
```

*(For HTTPS on LAN to enable browser microphone access, pass `--ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem` using local untracked certificates.)*

### 4. ECAPA-TDNN Fine-Tuning & Evaluation

All ECAPA-TDNN scripts run directly from the repo root using `src/common/config.py` (set `DYSARTHRIA_DATA_DIR` to override `data/`):

```powershell
python -m ecapa_tdnn.scripts.training.train_ecapa
python -m ecapa_tdnn.scripts.evaluation.compute_eer_auc
python -m ecapa_tdnn.scripts.evaluation.evaluate_finetuned_ecapa
```

### 5. Generate VITS Digital Twin Targets

```powershell
.\.venv\Scripts\python.exe -m vits_digital_twin.generate_targets --limit 10   # smoke test
.\.venv\Scripts\python.exe -m vits_digital_twin.generate_targets              # full 4,484 pairs
```

---

## Dataset Management

Raw audio, processed waveforms, model checkpoints, synthesized VITS targets, and large CSV manifests are excluded from Git via `.gitignore` and stored locally under `data/`:

```text
data/
├── acquisition/
│   └── captured_utterances/     # Live WebSocket raw/, processed/, rejected/, features/
├── corpora/
│   ├── raw/                     # TORGO (torgo_hf_wav/) & UA-Speech (uaspeech_wav/)
│   ├── processed_audio/         # Trimmed & normalized 16 kHz PCM waveforms
│   ├── manifests/               # Dataset split & evaluation CSV manifests
│   ├── pretrained_models/       # SpeechBrain spkrec-ecapa-voxceleb cache
│   └── checkpoints/             # Fine-tuned ECAPA-TDNN checkpoints (ecapa_finetuned_best.pt)
└── vits_targets/
    ├── wav/                     # Clean 16 kHz Digital Twin waveforms by speaker
    └── manifests/               # parallel_torgo_manifest.csv
```

Corpora referenced in the proposal: **TORGO**, **UA-Speech**, **LibriSpeech**, and **VoxCeleb2**.

---

## Repository Layout

```text
.
├── .github/                     # PR template and CI workflow
├── .gitignore                   # Excludes venvs, __pycache__, certs, audio, models, data/
├── CHANGES.md                   # Reorganization & engineering decision log
├── LICENSE                      # MIT License
├── README.md                    # Project documentation
├── pyproject.toml               # Package, pytest, and Ruff configuration (Python 3.11)
├── requirements.txt             # Unified Python 3.11 dependencies
├── docs/
│   ├── proposal/Proposal.pdf    # Official project proposal report
│   └── research/                # Core speech enhancement, ECAPA-TDNN, & BiLSTM papers
├── src/
│   ├── acquisition_preprocessing/
│   ├── ecapa_tdnn/
│   └── vits_digital_twin/
└── tests/
    ├── test_imports.py
    └── test_vits_digital_twin.py
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
