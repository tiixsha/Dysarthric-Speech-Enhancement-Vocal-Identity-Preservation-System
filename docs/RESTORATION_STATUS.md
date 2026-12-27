# Speech restoration: status and handover

**Updated:** 2026-12-27 | **Branch:** `feat/asr-resynthesis`

## Is it complete?

**The restoration module works on its own, from recording to restored speech. It is not yet connected to the backend or app.**

| Part | Status |
| :--- | :--- |
| Whisper trained on dysarthric speech (TORGO + UA-Speech) | Done |
| YourTTS voice generation (pretrained, not trained by us) | Done |
| Confidence check: asks the user to repeat when unsure | Done |
| Command to restore any recording | Done |
| Evaluation on 135 test clips | Done |
| Connection to the backend and app | **Not done** |
| Better handling of unsure words | **Not done** |
| Listening test with people (MOS) | **Not done** |

## How it works

1. **Whisper** writes down the words in the dysarthric recording.
2. **Confidence check:** if Whisper is not sure enough, nothing is spoken and the user is asked to repeat.
3. **YourTTS** speaks the text, copying the voice from about 30 seconds of the same person's recordings.

The output is newly generated speech, not a cleaned copy of the recording. YourTTS produces the audio itself, so no separate vocoder is needed.

## What happened so far

1. **Direct restoration (Conformer, two designs).** Both made speech harder to understand than the original: 50% word error rate (WER) at best, against 21% for the original recordings, on speaker F03. Dropped.
2. **Preprocessing.** RNNoise, pre-emphasis and the Wiener filter added 9.1 points of WER, so they are off by default.
3. **Switch to Whisper + YourTTS.**
4. **Training Whisper on TORGO.** It helped the speakers it was trained on but hurt the unseen speaker F03 (transcript WER 19.4% to 26.5%).
5. **Blending.** Averaging the trained and untrained Whisper 50/50 kept most of the gain without hurting F03. The model in use was trained on 5,347 clips from 20 TORGO and UA-Speech speakers, then blended.
6. **Final evaluation and the `restore` command** (27 December).

## Results

WER is the share of words wrong, so lower is better. An untrained Whisper judged both the original and the restored audio.

| Test clips | Original | Restored |
| :--- | :---: | :---: |
| Harder speakers it was trained on (31 clips) | 64.4% | **52.8%** |
| All speakers it was trained on, new sentences (45 clips) | 46.1% | **39.1%** |
| F03, never trained on, new sentences (45 clips) | 19.4% | 21.6% |

The 31 harder clips are part of the 45. Full tables: [RESTORATION_COMPARISON.md](RESTORATION_COMPARISON.md), section 2.4.

## Known limits

- **No gain yet for a new speaker** who is already fairly clear (F03). Severe speakers it was not trained on have not been tested.
- **It often asks to repeat.** It speaks 92 of the 135 test clips, and only 7 of the 31 harder ones.
- **A wrong word is spoken clearly.** 5 of the 32 badly wrong transcripts passed the confidence check.
- **The voice match is partial:** similarity 0.34 to 0.40, against 0.50 to 0.67 for the speakers' real recordings. The 0.85 target is above what real recordings reach with this measure.
- **Single words are unreliable** in YourTTS. Full sentences work best.
- **WER was measured by Whisper, not by people.**

## How to run it

The models are not on GitHub. Get this folder from a teammate and put it at the same path:

    data/asr_resynthesis/checkpoints/whisper_torgo_ua_blend/        (about 970 MB)

Without it the program prints a warning and uses the untrained Whisper. YourTTS downloads itself on first use. `--speaker` also needs `data/asr_resynthesis/eval/voice_samples/`.

In PowerShell, from the project folder:

    pip install -r requirements.txt
    $env:PYTHONPATH="src"
    python -m asr_resynthesis.restore clip.wav --speaker F03
    python -m asr_resynthesis.restore clip.wav --voice my_voice1.wav my_voice2.wav

`--voice` takes other recordings of the same person: at least 5 seconds of speech, ideally about 30. Each input can be up to 30 seconds long. Results go to `data/asr_resynthesis/restored/`.

## What is left

1. **Connect it to the backend.** `src/backend/app.py` still uses the old restorer and HiFi-GAN. Enrolment saves only a voice embedding, but YourTTS needs the voice recording, so enrolment must save that too.
2. **Mark unsure words** and let the user correct only those. On 43 rejected clips, marking words below 50% confidence found 68% of the wrong words.
3. **Run a listening test** with 10 to 15 people.
4. **Test on severe speakers** it was not trained on.

## Main files

| File | Purpose |
| :--- | :--- |
| `src/asr_resynthesis/restore.py` | Command to restore recordings |
| `src/asr_resynthesis/pipeline.py` | Whisper, confidence check and YourTTS |
| `src/asr_resynthesis/whisper_train.py` | Training |
| `src/asr_resynthesis/blend.py` | Blending trained and untrained Whisper |
| `src/asr_resynthesis/evaluate.py` | Evaluation |
