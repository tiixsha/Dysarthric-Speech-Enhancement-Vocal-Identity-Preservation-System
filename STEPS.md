# Project steps, in order

Dysarthric Speech Enhancement and Vocal Identity Preservation System.
First written 2026-12-11; status updated 2026-12-19 from `origin/main` at
`4904a98`, the `feat/hifigan-vocoder` branch and local branch `step6-restoration`.

Each step builds on the ones before it. A step is done only when its
"Done when" line is true.

Status key: **DONE** / **PARTIAL** / **NOT STARTED**.

| # | Step | Status |
|---|------|--------|
| 1 | Environment and shared foundation | DONE |
| 2 | Data layout and reproducibility | DONE (Drive link-shared 2026-12-18) |
| 3 | Evaluation harness and baselines | PARTIAL (MCD fixed, SECS ceiling and raw WER baseline measured) |
| 4 | Better training targets | DONE (4,418 FreeVC pairs, redone with 30 s reference; identity still weak) |
| 5 | Vocoder | PARTIAL (Tiya, on `feat/hifigan-vocoder`) |
| 6 | Speech restoration model | PARTIAL (Whisper + YourTTS works from the command line; not yet in the backend) |
| 7 | Emergency phrase dataset | DONE (synthetic voices only) |
| 8 | Intent classifier | DONE (text version; audio version in the backlog) |
| 9 | Backend: server, storage, alerts | DONE (SQLite, not PostgreSQL) |
| 10 | Flutter mobile app | PARTIAL (Dart files not pushed) |
| 11 | Integration, latency, export | PARTIAL (Docker only) |
| 12 | MOS test, report, defence | NOT STARTED |

Environment: conda env `dysarthria` (Python 3.11, torch 2.6 + CUDA, speechbrain 1.0.3).
Branch `step6-restoration` (local, uncommitted). Adds
`httpx2` and `pyworld` to `requirements.txt`.

Who is on what: Tiya - Step 5 vocoder branch.
Rohit - Steps 3, 6 and the rest.

---

## Step 1 - Environment and shared foundation — DONE

`src/common/` (`audio.py`, `mel.py`, `interfaces.py`, `speaker.py`, `config.py`)
and `src/pipeline/orchestrator.py` (`SpeechEnhancementPipeline`), with stubs
for each component. `common/mel.py` uses the pretrained 16 kHz HiFi-GAN format
(n_fft 1024, hop 256, 80 Mels, 0-8000 Hz, slaney, `log(clamp(x, 1e-5))`).

## Step 2 - Data layout and reproducibility — DONE

`common/config.py` (`PATHS`, `DYSARTHRIA_DATA_DIR` override), `docs/DATA.md`,
scripts runnable from the repo root, `data/ecapa` renamed to `data/corpora`.
ECAPA re-trained 5 epochs: test EER 0.158 (pretrained 0.212), AUC 0.913.

The `data/` folder is on Google Drive, link-shared since 2026-12-18. The new
30 s-reference targets are only on Rohit's PC so far.

## Step 3 - Evaluation harness and baselines — PARTIAL

Done: `src/evaluation/` (WER via Whisper, SECS, MCD-DTW, PESQ, latency) and
`python -m evaluation.run`.

Fixed (2026-12-18): MCD used librosa MFCCs, which are already in dB, and then
applied `10/ln(10)` again, so it was about 10x too high (the 60 dB copy-synthesis
figure). It now uses the standard front end: WORLD spectral envelope ->
mel-cepstrum (order 24, alpha 0.42, same as `pysptk.sp2mc`) -> DTW -> MCD.
Every MCD number reported so far must be re-run.

**SECS ceiling (2026-12-18, fine-tuned ECAPA, 12 clips per speaker):**

| Speaker | same speaker, 2 real clips (ceiling) | vs other speakers (floor) | FreeVC target vs its source clip |
|---|---|---|---|
| F01 | 0.30 | 0.03 | 0.19 |
| F04 | 0.42 | -0.01 | 0.25 |
| M01 | 0.49 | 0.07 | 0.14 |
| M02 | 0.46 | 0.07 | 0.07 |
| M03 | 0.54 | 0.06 | 0.26 |
| M04 | 0.37 | 0.06 | 0.07 |
| M05 | 0.28 | 0.07 | -0.02 |

So the proposal's SECS > 0.85 is not reachable with this encoder: real clips of
the same person score 0.28-0.54. Report SECS as a fraction of the ceiling.

Splits: train/val share the same 7 TORGO dysarthric speakers (val = unseen
utterances); the speaker-disjoint test speaker is **F03** (+ control FC01).

Against a voiceprint averaged over many clips (what enrolment gives), real clips
score higher, 0.46-0.59; see Step 4.

**Raw-audio WER baseline (2026-12-18, Whisper-small.en, up to 30 sentences per
speaker, WER capped at 100% per clip; `evaluation/raw_baseline.py`):**

| | F01 | F03 | F04 | M01 | M02 | M03 | M04 | M05 | all |
|---|---|---|---|---|---|---|---|---|---|
| raw dysarthric | .66 | .27 | .04 | .59 | .58 | .02 | .76 | .46 | .435 |
| FreeVC target | .01 | - | .08 | .10 | .07 | .06 | .04 | .14 | .071 |

F04 and M03 are already clear, so there is nothing to gain on them. Single words are
a poor test: even clean targets score 0.50.

**Preprocessing diagnosis (20-21 Dec).** 160 fresh TORGO dysarthric sentences (20 per
speaker), Whisper-small.en, heard after Mel + vocoder. Difference from raw with a 95%
interval (paired bootstrap over clips):

| version | WER | vs raw | voice similarity (SECS) |
|---|---|---|---|
| raw | .436 | - | .62 |
| DC removal + loudness only | .436 | .000 (-.008, .008) | .62 |
| + pre-emphasis + Wiener (the code now) | .469 | +.033 (.009, .057) | .60 |
| RNNoise only, as it was | .500 | +.063 (.035, .092) | .57 |
| full chain, as it was | .527 | +.091 (.060, .120) | .54 |

- RNNoise is the largest cost: removing it recovers 5.8 of the 9.1 points. An earlier
  run on 112 other clips with Whisper-base.en also ranked it worst.
- Cause 1, a bug: RNNoise output is 20 ms late and was mixed with the undelayed signal,
  which made an echo. Fixed, but the fix alone recovers little (RNNoise only: .500 to
  .486, not statistically clear).
- Cause 2, the model: it attenuates dysarthric speech as if it were noise, most after
  pre-emphasis (M02 by 25 dB, M04 17, M01 16).
- It did not help at 10 dB noise either (64 clips, Whisper-base.en, heard directly):
  babble .711 raw, .825 RNNoise; pink .676 raw, .691 RNNoise.
- Pre-emphasis + Wiener cost a further 3.3 points together. Neither is clearly harmful
  alone in the smaller run.
- The vocoder is not the problem: raw .416 heard directly, .436 through it.

Done: `run_pipeline(use_rnnoise=False)` is the default and the echo is fixed. **This
departs from the proposal, which lists RNNoise**; report it with the table above.
`data/restoration/cache` and `cache_uaspeech` were built with the old chain: rebuild
them before any new restoration training.

Left:
- Re-run vocoder copy synthesis to get the corrected MCD.
- Team decision: also drop pre-emphasis and Wiener from the path that feeds the models
  (recommended; DC removal + loudness costs nothing).

Done when: a baseline table with a correct MCD and the SECS ceiling is committed.

## Step 4 - Better training targets — DONE

**Redone 2026-12-18 with 30 s of reference audio** (`vc_wav_ref30s/`,
`parallel_torgo_vc_ref30s_manifest.csv`; Tisha's originals untouched). SECS
against the same voiceprints, 60 clips per speaker:

| | F01 | F04 | M01 | M02 | M03 | M04 | M05 | mean |
|---|---|---|---|---|---|---|---|---|
| real clips | .59 | .46 | .58 | .57 | .56 | .53 | .54 | .55 |
| control voice, unconverted | .07 | .23 | .08 | .03 | .12 | -.01 | .05 | .08 |
| old targets | .15 | .28 | .15 | .08 | .25 | .00 | -.06 | .12 |
| new targets | .18 | .35 | .15 | .13 | .34 | .06 | .17 | .20 |

Better for six of seven speakers (M01 unchanged) but far from the real voice. FreeVC
targets do not carry the speaker's identity well, so a model trained on them
would not either.

First run, for reference:

Full run done by Tisha (2026-12-18, on Drive as `vits_targets.zip`): 4,418 pairs
(3,976 train / 442 val), mean SECS 0.153. Per speaker: F01 0.17, F04 0.25,
M01 0.14, M02 0.10, M03 0.27, M04 0.13, M05 0.00. FreeVC keeps the voice for
F01/F04/M01/M03 (30-60% of ceiling, see Step 3) but not for M02/M04/M05.
Manifest paths are absolute from Tisha's machine; `restoration.data.resolve_data_path`
re-roots them under the local `data/`.

Earlier: `vits_digital_twin/vc_targets.py` pairs 4,418 / 4,484 TORGO utterances
with a gender-matched control speaker reading the same prompt, then applies FreeVC.
10-pair smoke test: SECS 0.23 (YourTTS 0.12), duration 3.9 s (input 4.1 s).

Left:
- Identity is still weak. Trying another VC model (e.g. kNN-VC) is a team decision.
- Upload the new targets to Drive.

Done when: full target set exists and mean SECS is close to the ceiling.

## Step 5 - Vocoder — PARTIAL

Two implementations exist:
- `main`: `src/vocoder/hifigan.py`, the pretrained SpeechBrain HiFi-GAN in a wrapper.
  Copy synthesis on TORGO test: SECS 0.86, p50 140 ms, PESQ 2.27.
- `feat/hifigan-vocoder` (Tiya, unmerged): `src/hifigan_vocoder/`, a
  speaker-conditioned HiFi-GAN with FiLM (mobile 1.1 M / v1 14.7 M params),
  training, streaming inference, ONNX export. Its CHANGES.md and orchestrator
  edits conflict with main.

Left: choose one or combine them, merge the branch, train/fine-tune on TORGO,
keep speaker conditioning only if it improves SECS.

Done when: one vocoder in `main`, measured, and used by the pipeline.

## Step 6 - Speech restoration model — PARTIAL (two designs trained, neither works)

**No trained model beats the unprocessed audio. Do not deploy either one.**
`data/restoration/checkpoints/` is deliberately empty: the backend loads
whatever `restoration_best.pt` it finds there.

Correction: an earlier version of this file called the 5-epoch smoke run a success
("alignment found", val L1 falling). That was wrong. The diagonal alignment was
forced by the guided-attention loss, and a blurred Mel can have a low L1.

Validation was also leaking: 395 of 448 val clips had the same speaker and prompt
in train. About 12% of prompts are now held out completely
(`restoration.data.is_heldout_prompt`).

**Run A - original design** (`model.py`, `train.py`: length predictor +
position-query decoder). 25 epochs, best val L1 0.568 at epoch 10. Output is an
unintelligible buzz: capped WER 0.99-1.0 in a 14-per-group sentence check, and
0.97 even on training prompts.

**Run C - second design** (`align.py`, `frame_data.py`, `frame_model.py`,
`train_frame.py`). Targets are aligned to the source first (DTW on HuBERT
features); a Conformer + FiLM then predicts a correction to the input Mel, also
using HuBERT features. Trained on 12,287 pairs: TORGO + FreeVC targets, and
UA-Speech words paired with healthy speakers (`uaspeech.py`). 24 epochs, 2 h.
Whisper-base WER on 48 held-out sentences (input 0.639, aligned target 0.196):

| epoch | 2 | 5 | 8 | 11 | 14 | 17 | 20 | 23 |
|---|---|---|---|---|---|---|---|---|
| train loss | 1.30 | 1.17 | 1.09 | 1.01 | 0.95 | 0.90 | 0.86 | 0.85 |
| val loss | 1.24 | 1.20 | 1.17 | 1.19 | 1.21 | 1.19 | 1.21 | 1.20 |
| WER | 0.673 | 0.709 | 0.691 | 0.709 | 0.728 | 0.761 | 0.774 | 0.752 |

It produces real speech sounds but often the wrong words. Val loss is flat after
epoch 8 while train loss keeps falling, so more epochs of the same will not help.

Full evaluation (Whisper-small.en, sentences of 4+ words, 45 clips per group;
`data/restoration/eval/runC/`). Capped WER, lower is better / SECS, higher is better:

| | F03, new prompts | F03, seen prompts | training speakers, new prompts |
|---|---|---|---|
| raw recording | .21 / .50 | .22 / .49 | .44 / .69 |
| preprocessing + vocoder only | .39 / .40 | .40 / .37 | .59 / .59 |
| restored, best (epoch 2) | .50 / .32 | .56 / .32 | .70 / .39 |
| restored, last (epoch 23) | .67 / .10 | .66 / .10 | .77 / .23 |
| FreeVC target | - | - | .08 / .20 |

F03 was never trained on. Restoration is worse than raw on both measures in every
group, and training longer also loses the speaker's voice. Preprocessing + vocoder
alone adds 15-18 points of WER (old chain with RNNoise, see Step 3), so any restorer
starts with that handicap. It does not explain the whole failure: the restored output
is also worse than its own preprocessed input.

Left:
1. **Team decision (the week-8 go/no-go):** move to recognise the words, then resynthesise
   them in the user's voice. First test (21 Dec), Whisper-base.en fine-tuned on TORGO
   dysarthric speech without F03 or the held-out prompts, 45 clips per group, WER:

   | | F03, new prompts | F03, seen prompts | training speakers, new prompts |
   |---|---|---|---|
   | before fine-tuning | .29 | .30 | .61 |
   | whole model, 35 min | .84 | .15 | .83 |
   | decoder frozen, 5 min | .31 | .21 | .45 |

   TORGO's training sentences are 806 recordings of only 100 different sentences, so the
   whole model memorised them and writes them for any input. Freezing the decoder
   avoids that and helps speakers it has trained on, but not a new speaker saying new
   sentences. Probably also why the restoration models overfit (not tested).
   Next: the same with Whisper-small.en, and more varied text. The voice step
   after recognition is not tested.
2. If Mel-to-Mel is kept: far more varied sentences, rebuilt caches, judged by WER.
3. Not run: `--no-film`, `--no-hubert` ablations.

**Recognise -> Resynthesize (27 Dec), the approach now used:** Whisper (TORGO +
UA-Speech blend) writes the words and YourTTS speaks them in the user's voice. No
separate vocoder is needed. Results: `docs/RESTORATION_COMPARISON.md`, section 2.4.

    python -m asr_resynthesis.restore clip.wav --speaker F03
    python -m asr_resynthesis.restore clip.wav --voice my_voice_1.wav my_voice_2.wav

It beats the raw-audio WER for known speakers (46.1% -> 39.1%) but not for the unseen
speaker F03 (19.4% -> 21.6%). Left: use it in `backend/app.py`, which still builds the
Mel restorer + HiFi-GAN and stores only embeddings, while YourTTS needs a voice recording.

Done when: `restore()` uses a trained checkpoint and beats the raw-audio WER baseline.

## Step 7 - Emergency phrase dataset — DONE

1,485 speaker-disjoint clips: YourTTS multi-speaker synthesis for the 10 classes
plus TORGO/UA-Speech "none" distractors and noise augmentation.

Left (quality): no real dysarthric recordings of the phrases. Add team
recordings and simulated dysarthria if time allows.

## Step 8 - Intent classifier — DONE (text version, 2026-12-31)

**Text version (used by the backend).** `src/intent_classifier/text_data.py`,
`text_model.py`, `text_train.py`: Whisper transcript -> frozen MiniLM word vectors ->
BiLSTM + attention -> 10 classes + "none". Train with
`python -m intent_classifier.text_train` (about 40 s); the model is
`data/intent/checkpoints/text_intent_best.pt`, which is not in git.

| Test | Result |
|---|---|
| Emergency sentences, new wordings (80) | 96.3% raise an alert, 93.8% also name the right class |
| Ordinary sentences, CLINC150 (5,439) | 0.2% false alerts |
| Tricky sentences, e.g. "my uncle drives an ambulance" (32) | 6.2% false alerts |
| Whisper text of synthetic emergency clips, confident (132) | 88.6% raise an alert |
| Same, unsure (73) | 39.7% raise an alert |
| Whisper text of real ordinary clips (455) | 3 false alerts, all on unsure transcripts |

The written sentences are ours, and the emergency clips are synthetic voices saying
phrases that are also in training. No real dysarthric emergency speech has been tested.
Short words were added to training after a first look at the real clips, so those false
alert counts may be slightly optimistic.

In the backend: a confident transcript decides alone. When Whisper is unsure, the text or
the audio version (on the original recording) can raise the alert.

**Audio version (first version, backup only).** BiLSTM on MFCC, thresholds 0.85 (0.70 for
Cannot Breathe). 89% accuracy, macro emergency recall 0.836 on synthetic voices. All its
emergency clips are YourTTS and all its "none" clips are real, so it partly learned the
voice: it gives false alerts on 99 of 300 ordinary sentences spoken by YourTTS, and on 0
of the 300 original recordings. Never run it on restored speech.

**Backlog: classify the original recording.** Test with 10 ordinary UA-Speech words
standing in for emergency words, 15 dysarthric speakers, thresholds at 5% false alerts:

| Input | Words found |
|---|---|
| Restored speech | 38% |
| Whisper text (untrained Whisper) | 41-44% |
| Original audio, Whisper encoder features, trained on YourTTS voices | 36% |
| Same, trained on healthy speakers | 61% |
| Same, healthy speakers + 2 recordings by the user of each word | 83% |

To do: record the emergency phrases with real people, record each phrase twice at
enrolment, then train a small classifier on Whisper encoder features.

## Step 9 - Backend — DONE

`src/backend/`: FastAPI (`/users`, `/caregivers`, `/enroll`, `/enhance`,
`/history`, `/alerts/test`, `WS /stream`, `/health`), SQLite + optional Redis,
FCM + Twilio with dry-run mode. `DYSARTHRIA_LOAD_MODELS=1` loads real models.

`httpx2` added to requirements (`tests/test_backend.py` now runs). Uses the
trained restorer automatically when its checkpoint exists. Left: decide
whether SQLite is acceptable instead of the proposal's PostgreSQL; a live alert test.

## Step 10 - Flutter mobile app — PARTIAL

Only `mobile/pubspec.yaml` and `mobile/README.md` are in git. CHANGES.md lists
`main.dart`, `api_client.dart`, `talk_screen.dart`, `enroll_screen.dart`,
`caregivers_screen.dart`, `history_screen.dart`, which were never committed.

Done when: the full loop works from a real Android phone.

## Step 11 - Integration, latency and export — PARTIAL

Done: Dockerfile, docker-compose (API + Redis).
Left: all real models in the pipeline, end-to-end evaluation with Step 3,
latency from end of utterance, ONNX export, CI running the tests.

## Step 12 - MOS test, report and defence — NOT STARTED

- MOS listening test: 10-15 listeners, about 20 clips, a Google Form.
- Final report, results tables, demo video, viva preparation.

## Suggested order from here

1. Team: decide whether Step 6 moves to recognise-then-resynthesise (recommended).
2. Team: accept RNNoise off, and decide on pre-emphasis and Wiener (Step 3).
3. Tiya: finish and merge the vocoder branch (Step 5).
4. Push the missing Flutter files (Step 10).
5. Retrain intent on final vocoder output, integration, MOS, report.
