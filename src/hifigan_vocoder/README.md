# HiFi-GAN Neural Vocoder

Speaker-conditioned HiFi-GAN: **enhanced Log-Mel `[80, T]` + 192-d `e_s` -> 16 kHz waveform (`T * 256` samples)**.
The speaker embedding is injected with FiLM in the input stem and in every residual block.

| File | Purpose |
| :--- | :--- |
| `config.py` | `ModelConfig` (`mobile` / `v1`) and `TrainConfig`. Audio/mel params are imported from `common.mel.MEL_CONFIG`, never redefined. |
| `mel_torch.py` | Differentiable copy of `common.mel.compute_log_mel` for the training loss (parity-tested). |
| `models.py`, `losses.py` | Generator + MPD/MSD, LSGAN + feature-matching + mel L1 losses. |
| `dataset.py` | wav + embedding (+ predicted mel for stage 2). |
| `prepare_data.py` | Build `data/vocoder/` from clean speech with the repo's ECAPA-TDNN. |
| `train.py` | Training, `--resume`, `--init`, `--fine-tune`. |
| `inference.py` | `HiFiGANVocoder` (`NeuralVocoder` protocol), streaming synthesis, analysis-synthesis CLI. |
| `export.py` | Fold weight-norm and export ONNX for the TFLite path. |

## Where the data lives

Everything is under `data/vocoder/` (git-ignored, honours `DYSARTHRIA_DATA_DIR`); layout in `docs/DATA.md`.
The vocoder is trained on **clean** speech, not dysarthric speech, so it does **not** need the preprocessed
TORGO/UA-Speech audio in stage 1. Mels are computed on the fly.

## Stage 1: pretrain on clean speech

```powershell
python -m hifigan_vocoder.prepare_data --src data/raw/LibriSpeech/train-clean-100 --per-utterance
python -m hifigan_vocoder.train --variant mobile          # add --resume after an interruption
```

Needs a GPU in practice (Colab/Kaggle is fine; copy `data/vocoder/` there). Listen to
`checkpoints/samples/step*_pred.wav` against `*_target.wav` and watch `val_mel_l1` in `train_log.csv`.
Sanity check with no other model involved:

```powershell
python -m hifigan_vocoder.inference --wav some_clean.wav --out vocoded.wav
```

If that sounds clean, the vocoder is fine and any later artefacts come from the restoration model.

## Stage 2: fine-tune on restoration-model output (after the Conformer exists)

At run time the vocoder receives *predicted* mels, not ground truth. Run the restorer over the training
utterances, save its mels to `data/vocoder/pred_mels/<utt>.npy`, put the matching clean target wav in
`wavs/` with the same `<utt>` name, list it in the filelists, then:

```powershell
python -m hifigan_vocoder.train --fine-tune --init data/vocoder/checkpoints/generator_latest.pt --out data/vocoder/checkpoints_ft
```

**Caution about the VITS Digital Twin targets:** `CHANGES.md` records a mean ECAPA SECS of 0.12 between the
dysarthric utterance and its twin, i.e. the twins do not sound like the speaker. Pairing a twin wav with the
*dysarthric* speaker's embedding teaches the vocoder the wrong identity. Either compute the embedding from the
twin wav itself, or fix the twin identity first.

## Use in the pipeline

```powershell
python -m pipeline.orchestrator in.wav out.wav --vocoder-checkpoint data/vocoder/checkpoints/generator_latest.pt --ecapa
```

or in code: `SpeechEnhancementPipeline(speaker_encoder=ECAPASpeakerEncoder(), vocoder=HiFiGANVocoder())`.

## Mobile

`mobile`: 1.1 M params (~4.5 MB fp32, ~1.1 MB INT8). `v1`: 14.7 M params, too heavy for real-time on a phone.
`HiFiGANVocoder.vocode_stream(chunk=16, context=8)` reproduces the chunked on-device path (1 frame = 16 ms).
Export with `pip install onnx onnxscript` then `python -m hifigan_vocoder.export`. Re-check SECS/MOS after
TFLite conversion and again after INT8 quantisation. Benchmark on a real phone: CPU numbers here are not phone numbers.
