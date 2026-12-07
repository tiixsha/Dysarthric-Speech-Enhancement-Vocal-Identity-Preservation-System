"""
rnnoise_backend.py

Thin, dependency-safe wrapper around the RNNoise C library.

Why this file exists (implementation note):
The `pyrnnoise` package's high-level `RNNoise` class imports a file-I/O
convenience layer (`audiolab`) that is unrelated to denoising itself and,
in this environment, fails to import due to an unrelated `av` version
mismatch. That failure has nothing to do with the RNNoise inference path
we actually need. To avoid pulling in that broken import chain, this
module loads `pyrnnoise/rnnoise.py` -- the low-level ctypes binding to
the compiled `librnnoise` shared library -- directly by file path,
skipping the package's `__init__.py`.

RNNoise's C library is hard-coded to a 48,000 Hz internal sample rate and
a fixed frame size (480 samples = 10 ms at 48 kHz). It is NOT tunable
to 16 kHz at the API level. Any caller working in 16 kHz PCM (as this
pipeline does upstream) MUST resample to 48 kHz before calling RNNoise
and resample the result back down afterward. That resampling is handled
in preprocessing.py, not here -- this module only wraps the native
48 kHz frame-by-frame denoising call.
"""

import ctypes
import importlib.util
import os

import numpy as np

_MODULE_PATH = None
for _pkg_root in __import__("sys").path:
    candidate = os.path.join(_pkg_root, "pyrnnoise", "rnnoise.py")
    if os.path.exists(candidate):
        _MODULE_PATH = candidate
        break

if _MODULE_PATH is None:
    raise ImportError(
        "Could not locate pyrnnoise/rnnoise.py. Install with: "
        "pip install pyrnnoise --break-system-packages"
    )

_spec = importlib.util.spec_from_file_location("_rnnoise_native", _MODULE_PATH)
_native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_native)

RNNOISE_SAMPLE_RATE = _native.SAMPLE_RATE   # 48000, fixed by the library
RNNOISE_FRAME_SIZE = _native.FRAME_SIZE     # samples per frame at 48 kHz


class RNNoiseDenoiser:
    """
    Frame-by-frame RNNoise denoiser operating on 16-bit PCM at RNNOISE_SAMPLE_RATE.

    This class does not resample. Callers must supply audio already at
    48 kHz, int16. Use `preprocessing.reduce_noise_rnnoise` for the
    16 kHz <-> 48 kHz resampling wrapper used by the full pipeline.
    """

    def __init__(self):
        self._state = _native.create()

    def process(self, pcm_48k_int16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Denoise a full utterance.

        Args:
            pcm_48k_int16: 1-D int16 array sampled at 48,000 Hz.

        Returns:
            (denoised, speech_probs): denoised is a 1-D int16 array of the
            same length as the input; speech_probs is a 1-D float array,
            one value per 480-sample (10 ms) internal RNNoise frame,
            giving that frame's model-estimated speech probability.
        """
        if pcm_48k_int16.dtype != np.int16:
            raise ValueError("RNNoise requires int16 PCM input at 48 kHz.")

        n = len(pcm_48k_int16)
        frame_size = RNNOISE_FRAME_SIZE
        n_frames = int(np.ceil(n / frame_size))
        padded_len = n_frames * frame_size

        padded = np.zeros(padded_len, dtype=np.int16)
        padded[:n] = pcm_48k_int16

        out = np.zeros(padded_len, dtype=np.int16)
        probs = np.zeros(n_frames, dtype=np.float64)
        for i in range(n_frames):
            start = i * frame_size
            end = start + frame_size
            frame_out, speech_prob = _native.process_mono_frame(
                self._state, padded[start:end]
            )
            out[start:end] = frame_out
            probs[i] = speech_prob

        return out[:n], probs

    def close(self):
        if self._state is not None:
            _native.destroy(self._state)
            self._state = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
