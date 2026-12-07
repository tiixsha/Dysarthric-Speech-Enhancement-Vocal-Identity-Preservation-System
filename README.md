# DysarthriaClear

### Dysarthric Speech Enhancement and Vocal Identity Preservation System

**DysarthriaClear is a real-time, software-based speech enhancement pipeline that transforms dysarthric speech into clear, intelligible audio while preserving the speaker's unique vocal identity.**

Developed as a Bachelor in Computer Engineering major project at **Sagarmatha Engineering College** (Institute of Engineering, Tribhuvan University, Lalitpur, Nepal), the system combines signal conditioning, neural speaker identity encoding, Conformer-based speech restoration, HiFi-GAN waveform synthesis, and safety-critical emergency intent detection.

**Authors:** Pramila Oli (`079BCT023`), Rohit Paudel (`079BCT027`), Tisha Manandhar (`079BCT035`), Tiya Shrestha (`079BCT036`)  
**License:** MIT

---

## Overview

Individuals with dysarthria (arising from stroke, cerebral palsy, ALS, or Parkinson's disease) often rely on Augmentative and Alternative Communication (AAC) devices that replace their natural voice with generic robotic speech or require expensive specialized hardware. DysarthriaClear addresses these limitations through a modular, real-time pipeline targeting an end-to-end latency under **300 ms**:

- **Audio Acquisition & VAD**: Captures 16 kHz, 16-bit PCM audio and segments speech frames using WebRTC VAD with pre-roll buffering and hangover padding.
- **Audio Preprocessing**: Applies DC offset removal, pre-emphasis ($H(z) = 1 - 0.97z^{-1}$), -23 LUFS loudness normalization, RNNoise neural denoising, and Wiener filtering.
- **Multi-Branch Feature Extraction**: Extracts 80-bin Log-Mel spectrograms, 120-dimensional MFCC matrices (static + $\Delta$ + $\Delta\Delta$), CREPE neural $F_0$ trajectories, and autocorrelation-based HNR.
- **Speaker Identity Encoder (ECAPA-TDNN)**: Distills a 192-dimensional L2-normalized vocal fingerprint ($e_s$) from MFCCs, fine-tuned on dysarthric corpora (TORGO & UA-Speech) with AAM-Softmax.
- **Speech Restoration & Vocoding *(Planned / In Progress)***: Slimmed Seq2Seq Conformer Transformer with FiLM speaker conditioning (trained using VITS synthetic "Digital Twin" targets) followed by HiFi-GAN waveform synthesis.
- **Emergency Intent Detection *(Planned / In Progress)***: BiLSTM + Temporal Attention classifier restricted to 10 high-priority emergency classes to trigger caregiver alerts.

---

## Target Performance Metrics

| Metric | Target | Description |
| :--- | :--- | :--- |
| **Word Error Rate (WER)** | `< 20%` | End-to-end intelligibility across mixed severity levels |
| **Mean Opinion Score (MOS)** | `> 3.8` | Perceptual naturalness of restored speech |
| **PESQ** | `> 3.5` | Perceptual Evaluation of Speech Quality |
| **Mel-Cepstral Distortion (MCD)** | `< 4.0 dB` | Spectral reconstruction fidelity (mild cases) |
| **Speaker Embedding Cosine Similarity (SECS)** | `> 0.85` | Vocal identity preservation against enrollment |
| **End-to-End Latency** | `< 300 ms` | Real-time edge inference budget |
| **Emergency Intent Recall** | `>= 95%` | Macro-averaged recall across 10 safety-critical classes |

---

## System Architecture & Module Breakdown

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| **Audio Acquisition & Server** | `src/acquisition_preprocessing/server.py`, `static/index.html` | FastAPI + WebSocket streaming server, WebRTC VAD utterance segmentation, and browser capture UI. |
| **Audio Preprocessing** | `src/acquisition_preprocessing/preprocessing.py`, `rnnoise_backend.py` | 5-stage serial conditioning: DC removal, pre-emphasis, -23 LUFS normalization, RNNoise, Wiener filtering. |
| **Feature Extraction** | `src/acquisition_preprocessing/feature_extraction.py`, `run_feature_extraction_batch.py` | Parallel extraction of Log-Mel (`[80 x T]`), MFCC (`[120 x T]`), CREPE $F_0$, and HNR. |
| **ECAPA-TDNN Identity Encoder** | `src/ecapa_tdnn/main.py` | SpeechBrain `spkrec-ecapa-voxceleb` 192-dim speaker embedding extraction. |
| **Dataset & Training Pipeline** | `src/ecapa_tdnn/scripts/` | Corpus manifest builders, silence trimming, integrity checks, AAM-Softmax fine-tuning, and EER/AUC evaluation. |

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

### 2. Run Verification & Tests

```powershell
pytest tests/
ruff check src/ tests/
```

### 3. Run the Audio Acquisition & Preprocessing Server

```powershell
uvicorn acquisition_preprocessing.server:app --host 0.0.0.0 --port 8000
```

*(If running over HTTPS on LAN for microphone permissions, pass `--ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem` using your local untracked certificates.)*

### 4. Run ECAPA-TDNN Training & Evaluation Scripts

Dataset scripts expect `data/ecapa/` as the working directory (where `manifests/`, `raw/`, `processed_audio/`, `pretrained_models/`, and `checkpoints/` reside):

```powershell
cd data/ecapa
python ../../src/ecapa_tdnn/scripts/evaluation/compute_eer_auc.py
```

---

## Dataset Management

Raw audio, processed waveforms, model checkpoints, and large manifest CSVs are excluded from Git via `.gitignore` and stored locally under `data/`:

```text
data/
├── acquisition/
│   └── captured_utterances/     # Live WebSocket raw/, processed/, rejected/, features/
└── ecapa/
    ├── raw/                     # TORGO (torgo_hf_wav/) & UA-Speech (uaspeech_wav/)
    ├── processed_audio/         # Trimmed & normalized 16 kHz PCM waveforms
    ├── manifests/               # Dataset split & processing CSV manifests
    ├── pretrained_models/       # SpeechBrain spkrec-ecapa-voxceleb cache
    └── checkpoints/             # Fine-tuned ECAPA-TDNN checkpoints
```

Corpora used: **TORGO**, **UA-Speech**, **LibriSpeech**, and **VoxCeleb2**.

---

## Repository Layout

```text
.
├── .github/                     # PR template and CI workflow
├── .gitignore                   # Excludes venvs, __pycache__, certs, audio, models, data/
├── CHANGES.md                   # Reorganization & decision log
├── LICENSE                      # MIT License
├── README.md                    # Project documentation
├── pyproject.toml               # Package, pytest, and Ruff configuration (Python 3.11)
├── requirements.txt             # Unified Python 3.11 dependencies
├── docs/
│   ├── proposal/Proposal.pdf    # Official project proposal report
│   └── research/                # Core speech enhancement, ECAPA-TDNN, & BiLSTM papers
├── src/
│   ├── acquisition_preprocessing/
│   └── ecapa_tdnn/
└── tests/
    └── test_imports.py
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
