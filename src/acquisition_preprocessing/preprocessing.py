"""
preprocessing.py

Audio Preprocessing Module (P2).

Takes one full utterance from the VAD stage (P1) -- not individual
VAD frames. Loudness measurement and the pre-emphasis filter both need
a contiguous signal to behave correctly, so this only ever runs on
whole utterances.

Pipeline order:
    1. DC offset removal
    2. Pre-emphasis
    3. Loudness normalization (BS.1770 / LUFS)
    4. RNNoise denoising -- OFF by default (`use_rnnoise=True` enables it).
       It removes dysarthric speech along with the noise: measured on TORGO it
       raises Whisper's word error rate on clean and on noisy recordings.
       See STEPS.md, Step 3.
    5. Wiener filter (gain-floored so it doesn't finish the job RNNoise
       started and erase weak speech along with the noise)
    6. Re-normalize -- steps 4/5 only ever reduce level, so we can't
       just trust step 3's normalization to have held

In: 16kHz/16-bit mono PCM. Out: same. The 48kHz round-trip for RNNoise
is internal and invisible to the caller.
"""

from dataclasses import dataclass

import numpy as np
import pyloudnorm as pyln
from scipy.signal import istft, lfilter, resample_poly, stft

from acquisition_preprocessing.rnnoise_backend import (
    RNNOISE_FRAME_SIZE,
    RNNOISE_SAMPLE_RATE,
    RNNoiseDenoiser,
)

PIPELINE_SAMPLE_RATE = 16000
TARGET_LUFS = -23.0
PRE_EMPHASIS_ALPHA = 0.97

# BS.1770 needs at least one 400ms gated block to measure loudness
# properly. Anything shorter than this falls back to RMS scaling --
# flagged in the report rather than faked as a real LUFS reading.
MIN_SAMPLES_FOR_BS1770 = int(0.4 * PIPELINE_SAMPLE_RATE)

# RNNoise returns its output this many 48kHz samples late (20 ms, measured).
RNNOISE_DELAY_SAMPLES = 960

# Floor on how much of RNNoise's output we trust even at zero
# confidence -- see reduce_noise_rnnoise().
MIN_WET = 0.4

# Wiener gain floor -- see wiener_filter().
WIENER_GAIN_FLOOR = 0.3


@dataclass
class PreprocessingReport:
    """Per-utterance numbers for logging/QA."""

    input_duration_s: float
    dc_offset_removed: float
    measured_loudness_lufs: float | None  # pre-step-3 measurement
    used_bs1770_gating: bool  # False if it fell back to RMS
    # RNNoise's own confidence, averaged; None when RNNoise is off
    rnnoise_mean_speech_prob: float | None
    final_loudness_lufs: float | None  # actual loudness of what's returned
    final_used_bs1770_gating: bool


def remove_dc_offset(pcm_float: np.ndarray) -> tuple[np.ndarray, float]:
    """Step 1: subtract the mean so the waveform is centered on zero."""
    offset = float(np.mean(pcm_float))
    return pcm_float - offset, offset


def pre_emphasis(
    pcm_float: np.ndarray, alpha: float = PRE_EMPHASIS_ALPHA
) -> np.ndarray:
    """
    Step 2: first-order high-pass, H(z) = 1 - alpha*z^-1.

    Run once over the whole utterance -- lfilter carries the filter
    state across samples, so we don't get a pop/discontinuity every
    30ms the way we would if this ran per VAD frame instead.
    """
    b = [1.0, -alpha]
    a = [1.0]
    return lfilter(b, a, pcm_float)


def normalize_loudness(
    pcm_float: np.ndarray,
    sample_rate: int = PIPELINE_SAMPLE_RATE,
    target_lufs: float = TARGET_LUFS,
) -> tuple[np.ndarray, float | None, bool]:
    """
    Normalize to target_lufs via BS.1770 (pyloudnorm), measured over
    the whole utterance. Used twice -- step 3 before denoising, step 6
    after.

    Returns (normalized, measured_lufs_or_None, used_bs1770_gating).
    Utterances under 400ms can't get a valid gated BS.1770 reading, so
    those fall back to RMS scaling instead -- and we report that
    fallback rather than pretending it's a real LUFS number.
    """
    if len(pcm_float) >= MIN_SAMPLES_FOR_BS1770:
        meter = pyln.Meter(sample_rate)  # BS.1770-4 gated measurement by default
        measured = meter.integrated_loudness(pcm_float.astype(np.float64))
        if np.isfinite(measured):
            normalized = pyln.normalize.loudness(pcm_float, measured, target_lufs)
            return normalized, float(measured), True

    # Too short for BS.1770, or it returned -inf on silence/degenerate input.
    rms = np.sqrt(np.mean(np.square(pcm_float))) + 1e-12
    target_rms = 10 ** (target_lufs / 20.0)
    normalized = pcm_float * (target_rms / rms)
    return normalized, None, False


def reduce_noise_rnnoise(
    pcm_float: np.ndarray, sample_rate: int = PIPELINE_SAMPLE_RATE
) -> tuple[np.ndarray, float]:
    """
    Step 4: RNNoise denoising, blended against the dry signal by
    RNNoise's own per-frame confidence.

    RNNoise only runs at 48kHz, so we resample up, denoise, resample
    back down.

    Why the blend: RNNoise's gain can only attenuate, and on dysarthric
    speech its confidence is often way too low (8-13% on real clips
    we've tested), which means it's treating most of the utterance as
    noise and suppressing actual speech along with it. So instead of
    trusting the denoised output outright, each 10ms frame gets blended
    dry/wet based on that frame's confidence -- high confidence trusts
    RNNoise fully, low confidence keeps more of the original. MIN_WET
    is the floor so we never drop below 40% wet even at zero confidence.

    Returns (denoised_at_pipeline_rate, mean_speech_probability).
    """
    # 48000 = 3 * 16000, so this is an exact-ratio polyphase resample.
    up = resample_poly(pcm_float, RNNOISE_SAMPLE_RATE, sample_rate)

    # RNNoise's C API wants 16-bit PCM. Clip just in case resampling
    # overshoot pushed anything past full scale.
    up_int16 = np.clip(np.round(up * 32767.0), -32768, 32767).astype(np.int16)

    # The denoised signal comes back delayed. Run on past the end and drop the
    # start, otherwise the blend below adds a 20 ms echo to the speech.
    padded = np.concatenate([up_int16, np.zeros(RNNOISE_DELAY_SAMPLES, np.int16)])
    with RNNoiseDenoiser() as denoiser:
        denoised_int16, speech_probs = denoiser.process(padded)
    denoised_int16 = denoised_int16[RNNOISE_DELAY_SAMPLES:]
    speech_probs = speech_probs[RNNOISE_DELAY_SAMPLES // RNNOISE_FRAME_SIZE :]

    dry_float_48k = up_int16.astype(np.float64) / 32768.0
    wet_float_48k = denoised_int16.astype(np.float64) / 32768.0

    # One confidence value per 480-sample (10ms) RNNoise frame,
    # expanded out to per-sample so we can blend directly.
    wet_weight_per_frame = MIN_WET + (1.0 - MIN_WET) * speech_probs
    wet_weight = np.repeat(wet_weight_per_frame, RNNOISE_FRAME_SIZE)
    if len(wet_weight) < len(dry_float_48k):
        wet_weight = np.pad(
            wet_weight, (0, len(dry_float_48k) - len(wet_weight)), mode="edge"
        )
    wet_weight = wet_weight[: len(dry_float_48k)]

    denoised_float_48k = wet_weight * wet_float_48k + (1.0 - wet_weight) * dry_float_48k

    down = resample_poly(denoised_float_48k, sample_rate, RNNOISE_SAMPLE_RATE)

    # Polyphase resampling can drift the length by a few samples --
    # trim/pad back to exactly match the input.
    if len(down) > len(pcm_float):
        down = down[: len(pcm_float)]
    elif len(down) < len(pcm_float):
        down = np.pad(down, (0, len(pcm_float) - len(down)))

    mean_speech_prob = (
        float(np.mean(speech_probs)) if len(speech_probs) else float("nan")
    )
    return down, mean_speech_prob


def wiener_filter(
    pcm_float: np.ndarray,
    sample_rate: int = PIPELINE_SAMPLE_RATE,
    noise_estimate_ms: float = 100.0,
    gain_floor: float = WIENER_GAIN_FLOOR,
) -> np.ndarray:
    """
    Step 5: frequency-domain Wiener filter.

    Estimates the noise floor from the first noise_estimate_ms of the
    utterance (there's usually still some non-speech energy in there
    from the trigger/hangover padding), then applies the standard
    a-priori-SNR Wiener gain per STFT bin:

        G(f) = SNR_prior(f) / (1 + SNR_prior(f))

    with SNR_prior estimated via decision-directed smoothing.

    gain_floor stops this from finishing off whatever weak/breathy
    speech energy step 4 already knocked down -- it can still cut real
    background noise, just not all the way to zero.
    """
    nperseg = 512
    noverlap = nperseg // 2
    f, t, Z = stft(pcm_float, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    power = np.abs(Z) ** 2

    noise_frames = max(
        1, int((noise_estimate_ms / 1000.0) * sample_rate / (nperseg - noverlap))
    )
    noise_frames = min(noise_frames, power.shape[1])
    noise_psd = np.mean(power[:, :noise_frames], axis=1, keepdims=True)

    alpha_dd = 0.98  # decision-directed smoothing factor
    gain_prev = np.ones((power.shape[0], 1))
    gains = np.zeros_like(power)

    for k in range(power.shape[1]):
        post_snr = power[:, k : k + 1] / (noise_psd + 1e-12)
        prior_snr = alpha_dd * (gain_prev**2) * post_snr + (1 - alpha_dd) * np.maximum(
            post_snr - 1, 0
        )
        gain = prior_snr / (1 + prior_snr)
        gain = np.maximum(gain, gain_floor)
        gains[:, k : k + 1] = gain
        gain_prev = gain

    Z_filtered = Z * gains
    _, filtered = istft(Z_filtered, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    if len(filtered) > len(pcm_float):
        filtered = filtered[: len(pcm_float)]
    elif len(filtered) < len(pcm_float):
        filtered = np.pad(filtered, (0, len(pcm_float) - len(filtered)))

    return filtered


def run_pipeline(
    pcm_int16: np.ndarray,
    sample_rate: int = PIPELINE_SAMPLE_RATE,
    use_rnnoise: bool = False,
    use_pre_emphasis: bool = False,
    use_wiener: bool = False,
) -> tuple[np.ndarray, PreprocessingReport]:
    """
    Run the P2 preprocessing pipeline on one VAD-confirmed utterance.

    By default only DC offset removal and -23 LUFS loudness normalization run
    (pre-emphasis, RNNoise, and Wiener are off by default because they degrade
    dysarthric intelligibility on clean recordings; enable them for noisy mics).
    """
    if sample_rate != PIPELINE_SAMPLE_RATE:
        raise ValueError(
            f"P2 expects {PIPELINE_SAMPLE_RATE} Hz input from the VAD stage, got {sample_rate} Hz."
        )

    # Everything below assumes normalized float in [-1, 1]. pyloudnorm's
    # BS.1770 implementation expects this convention -- feed it raw
    # int16 magnitudes and it'll happily give back a meaningless
    # positive LUFS reading and a garbage normalization gain.
    x = pcm_int16.astype(np.float64) / 32768.0
    input_duration_s = len(x) / sample_rate

    # Step 1
    x, dc_offset = remove_dc_offset(x)

    # Step 2 (optional; off by default)
    if use_pre_emphasis:
        x = pre_emphasis(x)

    # Step 3
    x, measured_lufs, used_gating = normalize_loudness(x, sample_rate)

    # Step 4 -- confidence-weighted RNNoise blend (off by default)
    mean_speech_prob = None
    if use_rnnoise:
        x, mean_speech_prob = reduce_noise_rnnoise(x, sample_rate)

    # Step 5 -- gain-floored Wiener filter (off by default)
    if use_wiener:
        x = wiener_filter(x, sample_rate)

    # Step 6 -- re-normalize against target loudness if steps 4/5 ran
    if use_rnnoise or use_wiener:
        x, final_lufs, final_gated = normalize_loudness(x, sample_rate)
    else:
        final_lufs, final_gated = measured_lufs, used_gating

    # Back to 16-bit PCM.
    peak = np.max(np.abs(x)) + 1e-12
    if peak > 1.0:
        x = x / peak
    out = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)

    report = PreprocessingReport(
        input_duration_s=input_duration_s,
        dc_offset_removed=dc_offset,
        measured_loudness_lufs=measured_lufs,
        used_bs1770_gating=used_gating,
        rnnoise_mean_speech_prob=mean_speech_prob,
        final_loudness_lufs=final_lufs,
        final_used_bs1770_gating=final_gated,
    )
    return out, report
