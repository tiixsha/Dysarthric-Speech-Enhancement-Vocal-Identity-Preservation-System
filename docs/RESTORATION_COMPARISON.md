# Speech Restoration Comparison: Mel-to-Mel Conformer vs. Recognise-then-Resynthesize

**Project:** Dysarthric Speech Enhancement and Vocal Identity Preservation System  
**Branch:** `feat/asr-resynthesis` (first written on `step6-restoration`)  
**Updated:** 2026-12-27

---

## 1. Executive Summary

Two **Mel-to-Mel Conformer** restoration designs were trained and evaluated on TORGO/UA-Speech, and both **degraded intelligibility relative to the raw recordings** (`50–100%` WER vs. `21%` raw on unseen speaker `F03`). A preprocessing diagnosis also revealed that **RNNoise**, **pre-emphasis**, and **Wiener filtering** added `+9.1` WER points on clean TORGO speech before restoration even ran.

Switching to the planned **Recognise → Resynthesize** fallback (`whisper-small.en` ASR → `YourTTS` speaker-conditioned resynthesis; the raw recording is sent to Whisper with no preprocessing) was evaluated on 135 held-out clips (45 per group, sentences of at least 4 words, a 30 s joined voice sample per speaker). With the **untrained** Whisper, the final-audio WER is `22.5%` on the unseen speaker `F03` (new sentences) and `49.4%` on the seven known speakers (new sentences). Encoder-only fine-tuning of Whisper (best epoch 3 of 5) lowered the known-speaker WER to `40.0%` but **raised** `F03`'s to `32.1%`, so that model was not adopted. Averaging a trained encoder 50/50 with the untrained weights removes the harm to `F03` and keeps most of the gain; the blend trained on TORGO and UA-Speech is now the default recogniser (section 2.3). Voice similarity is unchanged by the fine-tuning (SECS `0.34–0.41`).

---

## 2. Side-by-Side Results (Unseen Test Speaker `F03`, Sentences ≥ 4 Words)

| Approach | Evaluation Set | Output WER ↓ | SECS ↑ | Latency (p50) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Original raw recording** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `21%` | `0.50` | — | Reference ceiling for intelligibility & voice similarity |
| **Old preprocessing + HiFi-GAN (no restoration)** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `39%` | `0.40` | — | `+18` WER points lost to old preprocessing + vocoder |
| **Conformer Design 1 (Mel-to-Mel, length-predicted)** | TORGO test (`25` epochs) | `99–100%` | — | — | Output was unintelligible buzz; linear alignment averaged mismatched frames |
| **Conformer Design 2 (HuBERT-aligned, best epoch 3)** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `50%` | `0.32` | — | Overfit after epoch 9; training speakers worsened `44% → 70%` |
| **Conformer Design 2 (final epoch 24)** | `F03`, new sentences (`n=45`, `whisper-small.en`) | `67%` | `0.10` | — | Severe overfitting and collapse in speaker identity |
| **Recognise (untrained `whisper-small.en`) → Resynthesize (`YourTTS`)** | `F03`, new sentences (`n=45`, ≥ 4 words, 30 s voice sample) | **`22.5%`** (transcript: `19.4%`) | **`0.386`** | `≈0.7 s` | Raw audio sent to Whisper (no preprocessing) |
| **Recognise (encoder-trained `whisper-small.en`, epoch 3) → Resynthesize (`YourTTS`)** | `F03`, new sentences (`n=45`, ≥ 4 words, 30 s voice sample) | `32.1%` (transcript: `26.5%`) | `0.393` | `0.73 s` | Fine-tuning raised WER on the unseen speaker |

> **Note on SECS ceiling:** Across real TORGO recordings, same-speaker ECAPA-TDNN cosine similarity is `0.46–0.59` (mean `0.55`, `F03 = 0.50`). The proposal's `0.85` target exceeds what real recordings achieve with this speaker encoder, so SECS should be reported relative to the empirical real-recording ceiling.

### 2.1 Recognise → Resynthesize, all test groups (135 clips)

Sentences of at least 4 words; WER is corpus-level with each clip capped at 100%. *Transcript* WER is Whisper's text against the reference; *output* WER re-transcribes the final YourTTS audio with the **untrained** `whisper-small.en`. SECS is against the speaker's voiceprint, built from clips used nowhere else.

| Test group (n=45 each) | Whisper | Transcript WER | Output WER | SECS (original recording) | SECS (output) | Latency (p50) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Known speakers, new sentences | untrained | `46.1%` | `49.4%` | `0.673` | `0.347` | `0.69 s` |
| Known speakers, new sentences | encoder-trained | `37.3%` | `40.0%` | `0.673` | `0.344` | `0.68 s` |
| `F03`, new sentences | untrained | `19.4%` | `22.5%` | `0.512` | `0.386` | `≈0.7 s`* |
| `F03`, new sentences | encoder-trained | `26.5%` | `32.1%` | `0.512` | `0.393` | `0.73 s` |
| `F03`, sentences used in training | untrained | `18.9%` | `23.1%` | `0.504` | `0.414` | `0.76 s` |
| `F03`, sentences used in training | encoder-trained | `15.6%` | `22.2%` | `0.504` | `0.405` | `0.69 s` |

\* The first run's `F03`, new sentences group reported 2.98 s because it was the first group evaluated and the GPU was still warming up; the other groups of that run (0.69 s and 0.76 s) are used here.

Reading the table:
- **Training helped the speakers it trained on** (known speakers, `46.1% → 37.3%` transcript WER) and slightly on `F03`'s old sentences.
- **It hurt the unseen speaker on new sentences** (`19.4% → 26.5%`), which is the realistic case for a new user. By the rule set for this comparison (use the trained model only if it lowers the known-speaker WER *without clearly raising* `F03`'s), the trained model is **not** adopted.
- **Voice similarity is unchanged** by Whisper training (SECS differences are at most `0.01`), as expected: the voice comes from YourTTS and the voice sample.
- **The output keeps part of the voice**: `75%` of the original recording's SECS for `F03` (`0.386 / 0.512`) and `52%` for the known speakers (`0.347 / 0.673`).

---

### 2.2 Confidence check (untrained Whisper)

A misheard recording would be spoken by YourTTS as a clear but wrong sentence. The pipeline therefore returns the original recording when Whisper's confidence (mean token log-probability) is below `-0.40`. The cutoff was chosen on 272 sentences from the seven known speakers, none of them test clips, and then applied once to the 135 test clips. A transcript counts as wrong when at least half of its words are wrong.

| Test clips | Clips | Spoken | Wrong transcripts stopped | Usable transcripts blocked |
| :--- | :---: | :---: | :---: | :---: |
| `F03` (unseen speaker) | 90 | 73 | 11 of 13 | 6 of 77 |
| Harder known speakers (`F01`, `M01`, `M02`, `M04`, `M05`) | 31 | 4 | 20 of 22 | 7 of 9 |
| Clear known speakers (`F04`, `M03`) | 14 | 14 | 0 of 0 | 0 of 14 |
| **All** | **135** | **91** | **31 of 35 (89%)** | **13 of 100 (13%)** |

Transcript WER is `28.2%` over all clips and `10.2%` over the clips that are spoken. For the harder speakers almost everything is held back (4 of 31 spoken), so the check makes the system safer but does not make it useful for them. The cutoff applies only to the untrained model and to sentences of at least 4 words.

---

### 2.3 Blended recogniser, with and without UA-Speech

Two encoders were trained for one epoch: on TORGO only (3,397 clips, 7 speakers), and on TORGO plus 150 single-word clips from each of 13 UA-Speech speakers (5,347 clips, 20 speakers). Each was averaged 50/50 with the untrained weights; the share was fixed before the results were seen. WER is of the transcript, before YourTTS.

| Test clips | Untrained | TORGO only, 50/50 | TORGO + UA-Speech, 50/50 |
| :--- | :---: | :---: | :---: |
| UA-Speech `M09`, `M11` (unseen, 100 single words) | `60.6%` | `46.2%` | `48.1%` |
| `F03`, new sentences (unseen, n=45) | `19.4%` | `19.1%` | `17.3%` |
| Known speakers, new sentences (n=45) | `46.1%` | `38.2%` | `37.6%` |
| Validation sentences (n=70) | `39.8%` | `23.3%` | `27.2%` |

- **Adding UA-Speech gave no clear gain.** The test differences between the two blends are within chance, and validation was about 4 points worse (95% range 0.2 to 8.2).
- **The TORGO + UA-Speech blend is the recogniser the system uses**, because it covers more dysarthric speakers and performs about the same on the test clips.
- **Confidence cutoff `-0.35`**, chosen on the 70 validation clips. On the 135 test clips of section 2.1 it speaks 92, lets 5 of 32 wrong transcripts through and blocks 16 of 103 usable ones; WER of what is spoken is `8.4%`. For the TORGO-only blend (cutoff `-0.30`): 87 spoken, 2 of 32, 18 of 103, `6.9%`.
- **Not yet measured:** severe speakers it was not trained on.

### 2.4 Final audio with the blended recogniser

`python -m asr_resynthesis.evaluate --model data/asr_resynthesis/checkpoints/whisper_torgo_ua_blend`. The same judge (untrained `whisper-small.en`) transcribes the original recording and the final YourTTS audio. *Spoken* clips are those that pass the `-0.35` confidence cutoff; for the rest the system asks the user to repeat.

| Test clips | n | Original WER | Output WER | Difference (95% range, points) | SECS original / output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Known speakers, new sentences | 45 | `46.1%` | `39.1%` | `-13.6` to `-0.3` | `0.673` / `0.339` |
| of these, harder speakers (`F01`, `M01`, `M02`, `M04`, `M05`) | 31 | `64.4%` | `52.8%` | `-20.6` to `-2.8` | - |
| `F03`, new sentences | 45 | `19.4%` | `21.6%` | `-1.8` to `+5.9` | `0.512` / `0.388` |
| `F03`, sentences used in training | 45 | `18.9%` | `21.3%` | `-1.1` to `+6.5` | `0.504` / `0.401` |
| All clips | 135 | `28.2%` | `27.4%` | `-4.1` to `+2.1` | - |
| Spoken clips only | 92 | `11.0%` | `13.1%` | `-0.1` to `+4.4` | - |

- **The gain is for harder speech from speakers it was trained on.** `F03` is already fairly clear to Whisper, and there the output is no better than the original.
- **The cutoff makes the output reliable, by speaking less.** 92 of 135 clips are spoken; for the harder speakers only 7 of 31.
- WER here is measured by Whisper, not by people. Whether listeners find the output clearer needs a listening test (MOS).

---

## 3. Why the Mel-to-Mel Conformers Failed

1. **Preprocessing damage (fixed on `step6-restoration`)**: On 160 TORGO dysarthric sentences (`whisper-small.en`), the old preprocessing chain raised WER from `43.6%` (raw) to `52.7%` (`+9.1` points). Disabling **RNNoise** (`+6.3` pts), **pre-emphasis**, and **Wiener** (`+3.3` pts combined) restores WER to **`43.6%` (`0.0` change vs. raw, `SECS = 0.62`)**.
2. **Insufficient sentence diversity**: TORGO's 806 training sentences cover only ~100 unique prompts, causing Mel-to-Mel models to memorize training sentences and fail on unseen text.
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

### 4.1 `whisper-small.en` encoder-only training (this branch)

`python -m asr_resynthesis.whisper_train --epochs 5 --batch-size 4` on 3,397 training clips, 70 validation clips (10 unseen sentences, 7 speakers), RTX 3050 Ti, about 33 min per epoch.

| Epoch | Training loss | Validation WER |
| :--- | :---: | :---: |
| Before training | — | `39.8%` |
| 1 | `0.756` | `24.4%` |
| 2 | `0.143` | `24.9%` |
| **3 (saved as best)** | `0.056` | **`23.9%`** |
| 4 | `0.031` | `25.1%` |
| 5 | `0.017` | `24.4%` |

Training loss kept falling while validation WER stopped improving after epoch 1, i.e. the encoder started to memorise the training sentences. Speaker `M04` (the most severe case) did not improve on the validation set (`0.75 → 0.83`), and the held-out evaluation in section 2.1 shows the gain does not carry over to the unseen speaker `F03`.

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
| **Intelligibility (unseen speaker `F03`, new sentences)** | `50–100%` WER (worse than raw) | **`22.5%`** output WER with untrained Whisper (`32.1%` after encoder training) |
| **Speaker similarity (SECS)** | `0.10–0.32` | **`0.386`** (30 s joined voice sample; real recordings `0.51`) |
| **Prosody & emotion** | Preserved in principle | Lost (only words + voice timbre transfer) |
| **Typical failure mode** | Mumbled/unintelligible audio | Clear audio with occasional wrong word |
| **Latency (p50)** | Fast (single forward pass) | **`≈0.7 s`** (exceeds `300 ms` proposal target; can optimize) |
| **Single-word utterances** | Unusable | Needs padding/alternative TTS or short-phrase handling |

---

## 7. Next Steps

1. **Run a listening test (MOS)**, since every WER here is measured by Whisper.
2. **Test on severe unseen speakers.** The unseen speakers so far (`F03`, UA-Speech `M09` and `M11`) are not among the most severe.
3. **Improve voice similarity** (SECS `0.39` against `0.51` for real recordings of `F03`): longer or cleaner voice samples, or a better voice-cloning model.
4. **Reduce latency** (`≈0.7 s` against the `300 ms` target) and handle single-word utterances, which YourTTS renders poorly.
5. **Update the proposal/report methodology section** to justify the preprocessing simplification (removing RNNoise, pre-emphasis, Wiener by default) and the pivot from Mel-to-Mel Conformer to Recognise → Resynthesize using the tables above.
