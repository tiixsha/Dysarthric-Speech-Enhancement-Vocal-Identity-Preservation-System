# Speech Restoration Comparison: Mel-to-Mel Conformer vs. Recognise-then-Resynthesize

**Project:** Dysarthric Speech Enhancement and Vocal Identity Preservation System  
**Branch:** `step6-restoration`  
**Updated:** 2026-12-22

---

## 1. Executive Summary

Two **Mel-to-Mel Conformer** restoration designs were trained and evaluated on TORGO/UA-Speech, and both **degraded intelligibility relative to the raw recordings** (`50–100%` WER vs. `21%` raw on unseen speaker `F03`). A preprocessing diagnosis also revealed that **RNNoise**, **pre-emphasis**, and **Wiener filtering** added `+9.1` WER points on clean TORGO speech before restoration even ran.

Switching to the planned **Recognise → Resynthesize** fallback (clean `DC + -23 LUFS` preprocessing → `whisper-small.en` ASR → `YourTTS` speaker-conditioned resynthesis) cut **unseen-speaker sentence WER from `50%` (best Conformer) down to `23.5%` (`ASR WER: 18.1%`)** with **`SECS = 0.3389`** — **zero fine-tuning performed yet**.

---

## 2. Side-by-Side Results (Unseen Test Speaker `F03`, Sentences ≥ 4 Words)

| Approach | Evaluation Set | Output WER ↓ | SECS ↑ | Latency (p50) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Original raw recording** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `21%` | `0.50` | — | Reference ceiling for intelligibility & voice similarity |
| **Old preprocessing + HiFi-GAN (no restoration)** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `39%` | `0.40` | — | `+18` WER points lost to old preprocessing + vocoder |
| **Conformer Design 1 (Mel-to-Mel, length-predicted)** | TORGO test (`25` epochs) | `99–100%` | — | — | Output was unintelligible buzz; linear alignment averaged mismatched frames |
| **Conformer Design 2 (HuBERT-aligned, best epoch 3)** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `50%` | `0.32` | — | Overfit after epoch 9; training speakers worsened `44% → 70%` |
| **Conformer Design 2 (final epoch 24)** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `67%` | `0.10` | — | Severe overfitting and collapse in speaker identity |
| **Recognise (`whisper-small.en`) → Resynthesize (`YourTTS`)** | `F03`, `min_words=4` (`n=30`, zero-shot, **4 s ref**) | **`23.5%`** (`ASR: 18.1%`) | **`0.3389`** | `764.7 ms` | **No fine-tuning yet;** DC + LUFS preprocessing only |

> **Note on SECS ceiling:** Across real TORGO recordings, same-speaker ECAPA-TDNN cosine similarity is `0.46–0.59` (mean `0.55`, `F03 = 0.50`). The proposal's `0.85` target exceeds what real recordings achieve with this speaker encoder, so SECS should be reported relative to the empirical real-recording ceiling.

---

## 3. Why the Mel-to-Mel Conformers Failed

1. **Preprocessing damage (fixed on `step6-restoration`)**: On 160 TORGO dysarthric sentences (`whisper-small.en`), the old preprocessing chain raised WER from `43.6%` (raw) to `52.7%` (`+9.1` points). Disabling **RNNoise** (`+6.3` pts), **pre-emphasis**, and **Wiener** (`+3.3` pts combined) restores WER to **`43.6%` (`0.0` change vs. raw, `SECS = 0.62`)**.
2. **Insufficient sentence diversity**: TORGO's 806 training sentences cover only ~100 unique prompts, causing Mel-to-Mel models to memorize tVraining sentences and fail on unseen text.
3. **Alignment bottleneck**: Design 1's straight-line length alignment collapsed into buzz; Design 2's HuBERT-aligned frame prediction produced real speech sounds but frequently the wrong words.
4. **Weak single-clip targets**: Early FreeVC targets using a single ~4.5 s reference averaged `SECS = 0.12` (raised to `0.20` using 30 s joined reference clips, still well below the `0.55` real-recording ceiling).

---

## 4. Recogniser Comparison (`Whisper` Fine-Tuning Study)

From the Dec 20–21 diagnosis (`whisper-base.en`, `n=45` clips per group):

| Configuration | Known speakers, new sentences | `F03`, new sentences | `F03`, training sentences |
| :--- | :---: | :---: | :---: |
| Untrained `whisper-base.en` | `61%` | `29%` | `30%` |
| Full model fine-tuned (35 min) | `83%` *(memorized)* | `84%` *(memorized)* | `15%` |
| **Encoder-only fine-tuned (5 min, `fp32`)** | **`45%`** (-16 pts) | `31%` | **`21%`** |

- Freezing the decoder prevents memorizing TORGO's ~100 sentences while still adapting the acoustic encoder to dysarthric speech.
- `src/asr_resynthesis/whisper_train.py` applies this exact encoder-only `fp32` strategy to the stronger **`openai/whisper-small.en`** backbone.

---

## 5. Short-Word Diagnostic & Caveats

Evaluating `RecognizeAndResynthesize` on **unfiltered random clips** (`n=30`, dominated by 1-word utterances) yielded `ASR WER = 0.5058`, `Output WER = 0.9458`. Inspecting 5 clips explained why:

- **Full sentences work cleanly**: `'The misguided souls have lost their way'` → `ASR: 0.00 WER`, `TTS: 0.00 WER` (`3.22 s`).
- **Single-word clips are fragile in `YourTTS`**: `'slip'` → `ASR: 'Slip.' (0.00)` → `TTS: 'See ya.' (2.00 uncapped)`.
- **Uncapped per-clip WER** allows a 1-word insertion to count as `200%` WER. Filtering to sentences (`--min-words 4`) and capping per-clip WER at `1.0` matches the earlier Conformer evaluation protocol.

---

## 6. Architectural Trade-Offs

| Dimension | Mel-to-Mel Conformer | Recognise → Resynthesize |
| :--- | :--- | :--- |
| **Intelligibility (unseen speaker)** | `50–100%` WER (worse than raw) | **`23.5%` WER** (zero-shot) |
| **Speaker similarity (SECS)** | `0.10–0.32` | **`0.3389`** (4 s ref; expected higher with 30 s ref) |
| **Prosody & emotion** | Preserved in principle | Lost (only words + voice timbre transfer) |
| **Typical failure mode** | Mumbled/unintelligible audio | Clear audio with occasional wrong word |
| **Latency (p50)** | Fast (single forward pass) | **`764.7 ms`** (exceeds `300 ms` proposal target; can optimize) |
| **Single-word utterances** | Unusable | Needs padding/alternative TTS or short-phrase handling |

---

## 7. Next Steps

1. **Fine-tune `whisper-small.en` encoder only** (`python -m asr_resynthesis.whisper_train --epochs 5 --batch-size 4`) to reduce WER further on severe known speakers (`F01`, `M01`, `M04`).
2. **Switch evaluation & enrollment to ~30 s joined reference audio** (reusing `build_speaker_references` from `src/vits_digital_twin/vc_targets.py`) to improve `YourTTS` SECS.
3. **Run the same comparison with `n=45` per group** (both `F03` and known speakers on new sentences) once the encoder-only checkpoint finishes training.
4. **Update the proposal/report methodology section** to justify the preprocessing simplification (removing RNNoise, pre-emphasis, Wiener by default) and the pivot from Mel-to-Mel Conformer to Recognise → Resynthesize using the tables above.
