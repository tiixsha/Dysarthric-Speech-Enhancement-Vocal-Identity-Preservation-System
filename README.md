# DysarthriaClear — Audio Front-End (P1 + P2, Combined)

This module merges the two front-end stages of the DysarthriaClear
pipeline into a single running service:

- **Process P1 — Audio Acquisition Layer**: MEMS mic → ADC → 16-bit PCM
  @ 16 kHz → WebRTC VAD (Mode 3, Aggressive) → ring-buffer/hangover
  segmenter → one complete, VAD-confirmed utterance.
- **Process P2 — Audio Preprocessing Module**: runs immediately, in the
  same process, on every utterance P1 hands off — DC offset removal,
  pre-emphasis, BS.1770 loudness normalization, RNNoise spectral noise
  reduction, and Wiener filtering, in that strict serial order.

Together they act as the hardware-software gateway described in the
report: P1 gates the signal so only confirmed speech is ever processed,
and P2 standardizes that speech into a clean, consistent waveform before
it reaches the ECAPA-TDNN identity encoder and Conformer restoration
model.

Your **phone** captures audio in its browser (no app install). Your
**laptop** runs the Python server that resamples, VAD-gates, preprocesses,
saves clips, and produces a diagnostic plot.

---

## How the two stages are joined

| Stage | Trigger | Output |
|---|---|---|
| P1 | Every 30 ms audio frame | Speech/silence label; on hangover close, one utterance (int16 @ 16 kHz) |
| **Hand-off** | Utterance closes | Raw utterance passed directly into `preprocessing.run_pipeline()` — no intermediate file, no separate process |
| P2 | Once per utterance | Cleaned utterance (int16 @ 16 kHz) + a `PreprocessingReport` (loudness, gating method used, RNNoise speech probability) |

`server.py` saves **both** outputs so P1 and P2 can be inspected
independently:

- `captured_utterances/raw/utterance_<ts>_<n>.wav` — P1 output only
  (VAD-trimmed, unprocessed).
- `captured_utterances/processed/utterance_<ts>_<n>.wav` — P1 output
  after the full P2 pipeline. **This is the file downstream models
  should consume.**

Each `utterance_saved` WebSocket message also reports P2's diagnostics
(measured LUFS or fallback flag, RNNoise mean speech probability, and
P2's own processing latency in ms) so you can confirm the hand-off ran
and see how much of the 300 ms end-to-end budget it used.

---

## 0. Requirements

- Phone and laptop **on the same Wi-Fi network**.
- Laptop: Python 3.9+.
- Phone: any modern browser (Chrome/Safari are both fine).

## 1. Install dependencies (on the laptop)

```bash
cd DysarthriaClear-AudioFrontend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Generate a self-signed HTTPS certificate

Browsers require a "secure context" (HTTPS) to grant microphone access to
any page that isn't `localhost` — so accessing the server from your phone
at your laptop's LAN IP needs a cert, even a self-signed one.

```bash
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 -subj "/CN=localhost"
```

(On Windows without OpenSSL installed, use Git Bash, WSL, or install
OpenSSL via `choco install openssl`.)

This creates `key.pem` and `cert.pem` in the project folder.

## 3. Find your laptop's LAN IP address

- macOS: `ipconfig getifaddr en0` (or check System Settings → Wi-Fi → Details)
- Windows: `ipconfig` → look for "IPv4 Address" under your Wi-Fi adapter
- Linux: `ip addr show` or `hostname -I`

## 4. Start the server

```bash
uvicorn server:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

You should see `Uvicorn running on https://0.0.0.0:8443`.

## 5. Open the page on your phone

Navigate to:

```
https://<YOUR_LAPTOP_IP>:8443 
```

Your phone browser will show a security warning because the certificate
is self-signed — this is expected. Tap **"Advanced" → "Proceed"**
(Chrome) or **"Show Details" → "visit this website"** (Safari). This
only affects the warning, not your actual security on your own local
network.

## 6. Run the test

1. Tap **"Start Recording"** and grant microphone permission when prompted.
2. Speak, pause, speak again. Watch the on-screen indicator flip between
   **SPEECH** (green) and **silence** (gray).
3. Each time you speak and then pause, P1 closes the utterance and hands
   it to P2 automatically — you'll see a log line like:

   ```
   Saved utterance_1783849084_2.wav (640 ms) — P2: -23.0 LUFS, speech_prob=0.91, preproc=38.2ms
   ```

4. Tap **"Stop & Save Session Plot"** when done.

## 7. Inspect the results (on the laptop)

Look inside `captured_utterances/`:

- `raw/utterance_<timestamp>_<n>.wav` — P1 output only: silence trimmed,
  nothing else changed.
- `processed/utterance_<timestamp>_<n>.wav` — same segment after the
  full P2 pipeline (DC removal, pre-emphasis, loudness normalization,
  RNNoise, Wiener filtering). Compare the two to hear what P2 does.
- `session_plot_<timestamp>.png` — full session waveform with orange
  regions showing which 30 ms frames the VAD (P1) classified as speech.

## What "success" looks like

- Silence periods: indicator stays gray, no orange highlighting, nothing
  forwarded to P2 — no wasted computation on non-speech.
- Speech periods: indicator turns green, an orange region appears in the
  plot, a `raw/` clip is saved, and moments later a matching `processed/`
  clip appears with a loudness reading near **-23 LUFS** and a
  `p2_latency_ms` figure well inside the project's 300 ms real-time
  budget.

---

## Module reference

| File | Role |
|---|---|
| `server.py` | FastAPI + WebSocket server. Owns P1 (VAD segmentation) and calls P2 (`run_pipeline`) on every closed utterance. |
| `preprocessing.py` | Process P2 implementation: DC offset removal, pre-emphasis, BS.1770 loudness normalization, RNNoise noise reduction, Wiener filtering. |
| `rnnoise_backend.py` | Low-level ctypes binding used by `preprocessing.py` to call the native RNNoise library at its fixed 48 kHz frame size. |
| `static/index.html` | Phone-side recording UI: streams mic audio over WebSocket, shows live VAD state and P2 diagnostics. |
| `requirements.txt` | Single merged dependency list for both P1 and P2. |

## Design notes carried over from each module

- **P1** discards silence before it ever reaches P2 — this is the
  resource-conservation purpose described in the report: deep models
  downstream never waste power/time on non-speech.
- **P2** operates on the *whole utterance* P1 hands it, not on individual
  10/30 ms VAD frames — loudness measurement (BS.1770) and pre-emphasis
  filter continuity are only well-defined at that granularity.
- Utterances shorter than 400 ms can't form a valid BS.1770 gated
  measurement block; P2 falls back to RMS-based normalization for those
  and reports the fallback explicitly (`used_bs1770_gating: false`)
  rather than fabricating a LUFS value.
- RNNoise's native rate (48 kHz) and the pipeline rate (16 kHz) are an
  exact 3:1 ratio, so the resample round-trip around the RNNoise call
  uses `scipy.signal.resample_poly`'s integer-ratio polyphase path.
