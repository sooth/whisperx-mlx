"""ctypes FFI bindings for libwhisperx_native.dylib (GIL-releasing native C++20/ObjC++20)."""

from __future__ import annotations

import ctypes
import logging
import threading
from typing import List, Optional, Tuple

import numpy as np

from whisperx_mlx._native.build import build_native_library, is_supported_platform

logger = logging.getLogger(__name__)

_LIB_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_LOAD_ATTEMPTED = False


def get_native_lib() -> Optional[ctypes.CDLL]:
    """Load (and compile if stale/missing) libwhisperx_native.dylib."""
    global _LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LIB
    with _LIB_LOCK:
        if _LOAD_ATTEMPTED:
            return _LIB
        _LOAD_ATTEMPTED = True
        if not is_supported_platform():
            return None
        dylib_path = build_native_library(force=False)
        if dylib_path is None:
            return None
        try:
            lib = ctypes.CDLL(str(dylib_path))
            _configure_signatures(lib)
            _LIB = lib
            return _LIB
        except OSError as exc:
            logger.warning("Failed to load %s: %s", dylib_path, exc)
            return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_void_p = ctypes.c_void_p

    lib.wx_free.argtypes = [c_void_p]
    lib.wx_free.restype = None

    lib.wx_ctc_align.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        c_int32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        c_int32_p,
        c_int32_p,
        c_float_p,
    ]
    lib.wx_ctc_align.restype = ctypes.c_int

    lib.wx_load_audio_mono.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(c_float_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.wx_load_audio_mono.restype = ctypes.c_int

    lib.wx_plda_transform.argtypes = [
        c_float_p,
        ctypes.c_int,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
    ]
    lib.wx_plda_transform.restype = ctypes.c_int

    lib.wx_vbx_cluster.argtypes = [
        c_float_p,
        ctypes.c_int,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        c_int32_p,
        c_float_p,
        c_int32_p,
    ]
    lib.wx_vbx_cluster.restype = ctypes.c_int

    lib.wx_diarizer_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.wx_diarizer_create.restype = c_void_p

    lib.wx_diarizer_destroy.argtypes = [c_void_p]
    lib.wx_diarizer_destroy.restype = None

    lib.wx_diarizer_run.argtypes = [
        c_void_p,
        c_float_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(c_float_p),
        ctypes.POINTER(c_float_p),
        ctypes.POINTER(c_int32_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.wx_diarizer_run.restype = ctypes.c_int

    lib.wx_diarizer_run_plda_coreml.argtypes = [
        c_void_p,
        c_float_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.wx_diarizer_run_plda_coreml.restype = ctypes.c_int

    lib.wx_silero_vad_probs.argtypes = [
        c_float_p,       # audio_16k
        ctypes.c_size_t, # n_samples
        c_float_p,       # stft_basis
        c_float_p,       # conv0_w
        c_float_p,       # conv0_b
        c_float_p,       # conv1_w
        c_float_p,       # conv1_b
        c_float_p,       # conv2_w
        c_float_p,       # conv2_b
        c_float_p,       # conv3_w
        c_float_p,       # conv3_b
        c_float_p,       # lstm_w_ih
        c_float_p,       # lstm_w_hh
        c_float_p,       # lstm_b
        c_float_p,       # out_w
        ctypes.c_float,  # out_b
        c_float_p,       # out_probs
    ]
    lib.wx_silero_vad_probs.restype = ctypes.c_int


def native_ctc_align(
    emission: np.ndarray,
    tokens: List[int],
    blank_id: int = 0,
    pipe_id: int = -1,
    blank_stay_penalty: float = 0.35,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run C++20 Viterbi CTC alignment; returns (starts, ends, scores) or None."""
    lib = get_native_lib()
    if lib is None:
        return None
    if emission.ndim != 2 or len(tokens) == 0:
        return None

    em = np.ascontiguousarray(emission, dtype=np.float32)
    tok = np.ascontiguousarray(tokens, dtype=np.int32)
    T, V = em.shape
    J = tok.shape[0]
    if T < J:
        return None

    out_starts = np.empty(J, dtype=np.int32)
    out_ends = np.empty(J, dtype=np.int32)
    out_scores = np.empty(J, dtype=np.float32)

    ok = lib.wx_ctc_align(
        em.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(T),
        int(V),
        tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(J),
        int(blank_id),
        int(pipe_id),
        ctypes.c_float(blank_stay_penalty),
        out_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_ends.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if not ok:
        return None
    return out_starts, out_ends, out_scores


def native_load_audio_mono(path: str, target_sr: int = 16000) -> Optional[np.ndarray]:
    """Decode audio file to float32 mono using CoreAudio ExtAudioFile, or None if unsupported."""
    lib = get_native_lib()
    if lib is None:
        return None
    out_ptr = ctypes.POINTER(ctypes.c_float)()
    out_len = ctypes.c_size_t(0)
    ok = lib.wx_load_audio_mono(
        path.encode("utf-8"),
        int(target_sr),
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    )
    if not ok:
        return None
    try:
        n = int(out_len.value)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        arr = np.ctypeslib.as_array(out_ptr, shape=(n,)).copy()
        return arr
    finally:
        if out_ptr:
            lib.wx_free(out_ptr)


def native_silero_vad_probs(audio_16k: np.ndarray, weights: dict) -> Optional[np.ndarray]:
    """Run native C++20/Accelerate Silero VAD 16kHz probabilities, or None if unavailable."""
    lib = get_native_lib()
    if lib is None:
        return None
    wav = np.ascontiguousarray(audio_16k, dtype=np.float32).reshape(-1)
    n_samples = int(wav.shape[0])
    if n_samples == 0:
        return np.zeros((0,), dtype=np.float32)

    n_frames = (n_samples + 511) // 512
    out_probs = np.empty(n_frames, dtype=np.float32)
    c_fp = ctypes.POINTER(ctypes.c_float)

    ok = lib.wx_silero_vad_probs(
        wav.ctypes.data_as(c_fp),
        ctypes.c_size_t(n_samples),
        weights["stft_basis"].ctypes.data_as(c_fp),
        weights["conv0_w"].ctypes.data_as(c_fp),
        weights["conv0_b"].ctypes.data_as(c_fp),
        weights["conv1_w"].ctypes.data_as(c_fp),
        weights["conv1_b"].ctypes.data_as(c_fp),
        weights["conv2_w"].ctypes.data_as(c_fp),
        weights["conv2_b"].ctypes.data_as(c_fp),
        weights["conv3_w"].ctypes.data_as(c_fp),
        weights["conv3_b"].ctypes.data_as(c_fp),
        weights["lstm_w_ih"].ctypes.data_as(c_fp),
        weights["lstm_w_hh"].ctypes.data_as(c_fp),
        weights["lstm_b"].ctypes.data_as(c_fp),
        weights["out_w"].ctypes.data_as(c_fp),
        ctypes.c_float(float(weights["out_b"])),
        out_probs.ctypes.data_as(c_fp),
    )
    if not ok:
        return None
    return out_probs
