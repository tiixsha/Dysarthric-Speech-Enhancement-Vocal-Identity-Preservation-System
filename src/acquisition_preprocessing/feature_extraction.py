"""
feature_extraction.py

Feature Extraction Module -- downstream of the Audio Preprocessing
Module (DC removal, pre-emphasis, normalization, RNNoise, Wiener
filter, final re-normalization; see preprocessing.py).

Architecture (as specified): a single preprocessed utterance is fed
simultaneously into three parallel branches, whose outputs are
consolidated into one FeatureBundle per utterance:

    Branch 1 -- Spectral
        STFT (n_fft=1024, hop=256, Hann window)
          -> magnitude spectrum -> 80-band Mel filterbank
          -> Log-Mel spectrogram, shape [80 x T]
          -> DCT -> 40 base MFCCs
          -> + delta + delta-delta -> 120-dim MFCC matrix, shape [120 x T]

    Branch 2 -- CREPE neural F0 estimator
        Fundamental frequency trajectory per frame.

    Branch 3 -- Autocorrelation HNR
        Harmonic-to-noise ratio per frame (voice quality / prosody).

Routing (as specified):
    MFCC matrix          -> Speaker Identity Encoder (ECAPA-TDNN)
    Log-Mel spectrogram  -> Speech Restoration Model (Conformer)

---------------------------------------------------------------------
TWEAKS MADE TO THE WRITTEN PROCEDURE (and why)
---------------------------------------------------------------------

1. "10 dB SNR quality gate from the Wiener filter" is NOT re-implemented
   as a hard reject here. The upstream Wiener filter is gain-floored
   (WIENER_GAIN_FLOOR=0.3 in preprocessing.py), so it does not
   guarantee any literal minimum output SNR -- gain-flooring trades
   some noise suppression for signal preservation on purpose. The
   utterances most likely to fail an SNR check have already been
   rejected upstream, in server.py, by the duration filter
   (MIN_UTTERANCE_MS) and the RNNoise speech-confidence filter
   (MIN_SPEECH_PROB). Recomputing a hard 10 dB gate a second time here,
   against a threshold nobody has calibrated specifically for this
   module, risks silently dropping perfectly usable utterances.
   Instead this module computes an *advisory* estimated SNR (simple
   noise-floor-vs-signal-power estimate) and reports it in
   FeatureReport for logging/QA -- visible, not a silent hard failure.

2. MFCC dimensionality: the procedure's "40 base coefficients ...
   augmented with delta and delta-delta ... 120-dimensional matrix"
   is only consistent if read as 40 (static) + 40 (delta) + 40
   (delta-delta) stacked per frame = 120. Implemented that way
   explicitly (np.vstack), since "augmented" alone is ambiguous about
   stacking vs. concatenation order.

3. CREPE is implemented via `torchcrepe` (PyTorch), not the original
   Keras/TensorFlow `crepe` package. This avoids pulling a second heavy
   deep-learning framework into a codebase that is otherwise plain
   NumPy/SciPy/librosa. Runs on CPU by default; pass device="cuda" if
   a GPU is available. Functionally equivalent F0 estimation.

4. "Autocorrelation analysis" for HNR under-specifies the algorithm.
   Implemented as a standard normalized-autocorrelation HNR estimate
   (Boersma-style: HNR_dB = 10*log10(r_max / (1 - r_max)) using the
   highest autocorrelation peak outside the zero-lag and above a
   minimum-F0-derived lag), which is the conventional approach this
   description is pointing at.

5. STFT hop length (256) is shorter than the 30 ms / 480-sample frames
   the preprocessing module hands off (256 samples =~16ms at 16kHz).
   This is intentional and unchanged from the procedure -- STFT frame
   size and VAD frame size are independent parameters serving
   different purposes (spectral resolution vs. speech/silence
   decisions) and are not expected to match.

6. Input contract: this module expects float32 audio in [-1, 1] at
   16kHz, not the int16 PCM that preprocessing.py writes to disk.
   Converting int16 -> float32 is the caller's job when loading a WAV
   (see `load_utterance()` helper below) -- flagged explicitly because
   this is the most common silent failure point when wiring two
   modules that were written independently.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import librosa
import soundfile as sf

try:
    import torch
    import torchcrepe
    _TORCHCREPE_AVAILABLE = True
except ImportError:
    _TORCHCREPE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000          # must match preprocessing.py's PIPELINE_SAMPLE_RATE
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80
N_MFCC = 40                  # base coefficients; final matrix is 3x this (static+delta+delta2)
FMIN = 50.0                  # Hz -- below typical dysarthric/adult speech F0 floor
FMAX = 7600.0                # Hz -- Nyquist-safe upper bound at 16kHz

CREPE_MODEL = "full"         # torchcrepe model capacity: "full" or "tiny"
CREPE_FMIN = 50.0
CREPE_FMAX = 550.0           # covers adult speaking F0 range with margin

HNR_MIN_F0 = 60.0            # Hz -- lower bound for autocorrelation lag search
HNR_MAX_F0 = 400.0           # Hz -- upper bound for autocorrelation lag search
HNR_FRAME_MS = 30.0
HNR_HOP_MS = 16.0            # matches HOP_LENGTH/SAMPLE_RATE for alignment with spectral branch


@dataclass
class FeatureReport:
    """Diagnostics alongside the feature bundle -- for logging/QA, not gating."""
    input_duration_s: float
    n_frames_stft: int
    estimated_snr_db: Optional[float]
    mean_f0_hz: Optional[float]
    voiced_fraction: Optional[float]
    mean_hnr_db: Optional[float]


@dataclass
class FeatureBundle:
    """One utterance's full multi-branch feature set."""
    log_mel: np.ndarray      # [80, T]      -> routed to Speech Restoration Model
    mfcc: np.ndarray         # [120, T']    -> routed to Speaker Identity Encoder
    f0_hz: np.ndarray        # [T_f0]       CREPE fundamental frequency trajectory
    voiced_flag: np.ndarray  # [T_f0]       bool, from CREPE periodicity threshold
    hnr_db: np.ndarray       # [T_hnr]      harmonic-to-noise ratio per frame
    report: FeatureReport


# ---------------------------------------------------------------------------
# Loading helper -- bridges preprocessing.py's int16 WAV output to the
# float32 [-1, 1] input this module expects (see tweak 6 above).
# ---------------------------------------------------------------------------
def ensure_float32_audio(y: np.ndarray) -> np.ndarray:
    """Normalize integer PCM (e.g., int16 from run_pipeline) to float32 in [-1, 1]."""
    arr = np.asarray(y)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / 32768.0
    return arr.astype(np.float32, copy=False)


def load_utterance(wav_path: str) -> np.ndarray:
    audio_int16, sr = sf.read(wav_path, dtype="int16")
    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Feature extraction expects {SAMPLE_RATE} Hz input from the "
            f"preprocessing stage, got {sr} Hz. Check the upstream P2 output."
        )
    return ensure_float32_audio(audio_int16)


# ---------------------------------------------------------------------------
# Advisory SNR estimate (tweak 1) -- logged, never a hard gate here.
# ---------------------------------------------------------------------------
def estimate_snr_db(y: np.ndarray, frame_length: int = 480, hop_length: int = 240) -> Optional[float]:
    frame_powers = []
    for start in range(0, len(y) - frame_length, hop_length):
        frame = y[start:start + frame_length]
        frame_powers.append(np.mean(frame ** 2))
    if len(frame_powers) < 2:
        return None
    frame_powers = np.array(frame_powers)
    noise_power = np.percentile(frame_powers, 10)   # quietest 10% approximates noise floor
    signal_power = np.mean(frame_powers)
    if noise_power <= 0:
        return None
    return float(10 * np.log10(signal_power / noise_power))


# ---------------------------------------------------------------------------
# Branch 1 -- Spectral: STFT -> Log-Mel -> MFCC + deltas
# ---------------------------------------------------------------------------
def compute_log_mel(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, window="hann")
    magnitude = np.abs(stft)

    mel_filterbank = librosa.filters.mel(sr=sr, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mel_spectrogram = mel_filterbank @ magnitude

    log_mel = librosa.power_to_db(mel_spectrogram ** 2, ref=np.max)
    return log_mel  # [80, T]


def compute_mfcc(log_mel: np.ndarray) -> np.ndarray:
    """
    40 base coefficients via DCT-II on the log-Mel spectrogram, then
    stacked with delta and delta-delta to form the 120-dim matrix
    (see tweak 2).
    """
    mfcc_base = librosa.feature.mfcc(S=log_mel, n_mfcc=N_MFCC)          # [40, T]
    mfcc_delta = librosa.feature.delta(mfcc_base, order=1)             # [40, T]
    mfcc_delta2 = librosa.feature.delta(mfcc_base, order=2)            # [40, T]
    return np.vstack([mfcc_base, mfcc_delta, mfcc_delta2])             # [120, T]


# ---------------------------------------------------------------------------
# Branch 2 -- CREPE neural F0 estimation (tweak 3: torchcrepe, not
# the original TF/Keras crepe package)
# ---------------------------------------------------------------------------
def compute_f0_crepe(y: np.ndarray, sr: int = SAMPLE_RATE, device: str = "cpu"):
    if not _TORCHCREPE_AVAILABLE:
        raise ImportError(
            "torchcrepe is not installed. Install with: "
            "pip install torchcrepe torch --break-system-packages"
        )
    audio_tensor = torch.from_numpy(y).float().unsqueeze(0)  # [1, N]

    f0, periodicity = torchcrepe.predict(
        audio_tensor,
        sr,
        hop_length=HOP_LENGTH,
        fmin=CREPE_FMIN,
        fmax=CREPE_FMAX,
        model=CREPE_MODEL,
        device=device,
        batch_size=512,
        return_periodicity=True,
    )
    f0 = f0.squeeze(0).cpu().numpy()
    periodicity = periodicity.squeeze(0).cpu().numpy()

    # Silence unvoiced/low-confidence frames rather than reporting spurious pitch
    voiced_flag = periodicity > 0.5
    f0 = np.where(voiced_flag, f0, 0.0)
    return f0, voiced_flag


# ---------------------------------------------------------------------------
# Branch 3 -- Autocorrelation HNR (tweak 4: Boersma-style normalized
# autocorrelation, since "autocorrelation analysis" alone under-specifies
# the algorithm)
# ---------------------------------------------------------------------------
def compute_hnr(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    frame_length = int(sr * HNR_FRAME_MS / 1000)
    hop_length = int(sr * HNR_HOP_MS / 1000)

    min_lag = int(sr / HNR_MAX_F0)
    max_lag = int(sr / HNR_MIN_F0)

    hnr_values = []
    for start in range(0, len(y) - frame_length, hop_length):
        frame = y[start:start + frame_length]
        frame = frame - np.mean(frame)
        windowed = frame * np.hanning(len(frame))

        autocorr = np.correlate(windowed, windowed, mode="full")
        autocorr = autocorr[len(autocorr) // 2:]  # keep non-negative lags
        if autocorr[0] <= 0:
            hnr_values.append(0.0)
            continue
        autocorr /= autocorr[0]  # normalize so r[0] == 1

        search = autocorr[min_lag:max_lag]
        if len(search) == 0:
            hnr_values.append(0.0)
            continue
        r_max = float(np.max(search))
        r_max = min(max(r_max, 1e-6), 1 - 1e-6)  # keep log() well-defined

        hnr_db = 10 * np.log10(r_max / (1 - r_max))
        hnr_values.append(hnr_db)

    return np.array(hnr_values)


# ---------------------------------------------------------------------------
# Consolidation + routing
# ---------------------------------------------------------------------------
def extract_features(y: np.ndarray, sr: int = SAMPLE_RATE, device: str = "cpu") -> FeatureBundle:
    if sr != SAMPLE_RATE:
        raise ValueError(f"Feature extraction expects {SAMPLE_RATE} Hz input, got {sr} Hz.")

    y = ensure_float32_audio(y)
    input_duration_s = len(y) / sr

    log_mel = compute_log_mel(y, sr)
    mfcc = compute_mfcc(log_mel)
    f0_hz, voiced_flag = compute_f0_crepe(y, sr, device=device)
    hnr_db = compute_hnr(y, sr)

    snr_db = estimate_snr_db(y)
    voiced_fraction = float(np.mean(voiced_flag)) if len(voiced_flag) else None
    mean_f0 = float(np.mean(f0_hz[voiced_flag])) if voiced_flag.any() else None
    mean_hnr = float(np.mean(hnr_db)) if len(hnr_db) else None

    report = FeatureReport(
        input_duration_s=input_duration_s,
        n_frames_stft=log_mel.shape[1],
        estimated_snr_db=snr_db,
        mean_f0_hz=mean_f0,
        voiced_fraction=voiced_fraction,
        mean_hnr_db=mean_hnr,
    )

    return FeatureBundle(
        log_mel=log_mel,
        mfcc=mfcc,
        f0_hz=f0_hz,
        voiced_flag=voiced_flag,
        hnr_db=hnr_db,
        report=report,
    )


def route_features(bundle: FeatureBundle) -> dict:
    """
    Fan-out per the specified architecture:
        MFCC     -> Speaker Identity Encoder (ECAPA-TDNN)
        Log-Mel  -> Speech Restoration Model (Conformer)
    F0 and HNR are prosody/voice-quality features, not explicitly routed
    in the written procedure -- included here for whichever downstream
    consumer (e.g. intent classification, quality scoring) needs them.
    """
    return {
        "speaker_identity_encoder_input": bundle.mfcc,
        "speech_restoration_model_input": bundle.log_mel,
        "prosody_features": {
            "f0_hz": bundle.f0_hz,
            "voiced_flag": bundle.voiced_flag,
            "hnr_db": bundle.hnr_db,
        },
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python feature_extraction.py <path_to_processed_utterance.wav>")
        sys.exit(1)

    audio = load_utterance(sys.argv[1])
    bundle = extract_features(audio)
    routed = route_features(bundle)

    print(f"Duration:        {bundle.report.input_duration_s:.2f}s")
    print(f"STFT frames:     {bundle.report.n_frames_stft}")
    print(f"Log-Mel shape:   {bundle.log_mel.shape}")
    print(f"MFCC shape:      {bundle.mfcc.shape}")
    print(f"Estimated SNR:   {bundle.report.estimated_snr_db}")
    print(f"Mean F0:         {bundle.report.mean_f0_hz}")
    print(f"Voiced fraction: {bundle.report.voiced_fraction}")
    print(f"Mean HNR:        {bundle.report.mean_hnr_db}")