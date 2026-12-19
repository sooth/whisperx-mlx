"""Native Objective-C++20 CoreML ANE + Accelerate VBx diarization backend.

Runs pyannote/speaker-diarization-community-1 compiled CoreML models on the
Apple Neural Engine (Segmentation + WeSpeaker Embedding) and CPU (FBank +
Accelerate BLAS PLDA/VBx clustering) via libwhisperx_native.dylib.

Because ctypes releases the Python GIL during wx_diarizer_run and CoreML uses
ANE/CPU (no Metal GPU / MLX / libomp contention), this backend runs concurrently
with MLX Whisper + Wav2Vec2 on the Metal GPU.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from whisperx_mlx._native import get_native_lib
from whisperx_mlx.audio import load_audio
from whisperx_mlx.diarization.base import (
    DiarizationBackend,
    DiarizationSegment,
    normalize_speaker_ids,
)

logger = logging.getLogger(__name__)

_REQUIRED_FILES = (
    "Segmentation.mlmodelc",
    "FBank.mlmodelc",
    "Embedding.mlmodelc",
    "xvector-transform.json",
    "plda-parameters.json",
)


def find_coreml_diarization_dir() -> Optional[str]:
    """Locate a directory containing compiled community-1 CoreML diarization models."""
    candidates = []
    env_dir = os.environ.get("WHISPERX_COREML_DIARIZATION_DIR")
    if env_dir:
        candidates.append(os.path.expanduser(env_dir))
    candidates.extend([
        os.path.expanduser("~/Library/Application Support/FluidAudio/Models/speaker-diarization"),
        os.path.expanduser("~/.cache/whisperx_mlx/coreml-diarization"),
    ])

    for path in candidates:
        if not path or not os.path.isdir(path):
            continue
        if all(os.path.exists(os.path.join(path, name)) for name in _REQUIRED_FILES):
            return path
    return None


class CoreMLDiarizationPipeline(DiarizationBackend):
    """Native CoreML ANE community-1 + Accelerate VBx speaker diarization."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        ahc_threshold: float = 0.6,
        fa: float = 0.07,
        fb: float = 0.42,
        distinct_cos_floor: float = 0.0,
        min_cameo_windows: int = 0,
        step_seconds: float = 2.5,
    ):
        self._lib = get_native_lib()
        if self._lib is None:
            raise RuntimeError("Native CoreML library libwhisperx_native.dylib is unavailable")

        resolved_dir = model_dir or find_coreml_diarization_dir()
        if resolved_dir is None:
            raise FileNotFoundError(
                "CoreML speaker-diarization models not found. Expected Segmentation.mlmodelc, "
                "FBank.mlmodelc, Embedding.mlmodelc, xvector-transform.json, and plda-parameters.json "
                "in WHISPERX_COREML_DIARIZATION_DIR or "
                "~/Library/Application Support/FluidAudio/Models/speaker-diarization"
            )

        self._model_dir = resolved_dir
        self._ahc_threshold = float(ahc_threshold)
        self._fa = float(fa)
        self._fb = float(fb)
        self._distinct_cos_floor = float(distinct_cos_floor)
        self._min_cameo_windows = int(min_cameo_windows)
        self._step_seconds = float(step_seconds)
        self._lock = threading.Lock()

        err_buf = ctypes.create_string_buffer(512)
        handle = self._lib.wx_diarizer_create(
            resolved_dir.encode("utf-8"),
            err_buf,
            len(err_buf),
        )
        if not handle:
            raise RuntimeError(
                f"Failed to initialize CoreML diarizer from {resolved_dir}: "
                f"{err_buf.value.decode('utf-8', errors='replace')}"
            )
        self._handle = handle
        logger.info("Loaded native CoreML ANE community-1 diarizer from %s", resolved_dir)

    def __del__(self):
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            try:
                lib.wx_diarizer_destroy(handle)
            except Exception:
                pass
            self._handle = None

    @property
    def backend_name(self) -> str:
        return "coreml"

    def __call__(
        self,
        audio: Union[str, np.ndarray],
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_embeddings: bool = False,
    ) -> Union[List[DiarizationSegment], Tuple[List[DiarizationSegment], Optional[Dict[str, np.ndarray]]]]:
        if isinstance(audio, str):
            audio_data = load_audio(audio)
        else:
            audio_data = np.asarray(audio, dtype=np.float32)
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=-1, dtype=np.float32)

        audio_contig = np.ascontiguousarray(audio_data, dtype=np.float32)
        n_samples = int(audio_contig.shape[0])
        if n_samples < 1600:
            return ([], None) if return_embeddings else []

        starts_ptr = ctypes.POINTER(ctypes.c_float)()
        ends_ptr = ctypes.POINTER(ctypes.c_float)()
        spks_ptr = ctypes.POINTER(ctypes.c_int32)()
        count = ctypes.c_size_t(0)
        err_buf = ctypes.create_string_buffer(512)

        with self._lock:
            ok = self._lib.wx_diarizer_run(
                self._handle,
                audio_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_size_t(n_samples),
                int(min_speakers or 0),
                int(max_speakers or 0),
                ctypes.c_float(self._ahc_threshold),
                ctypes.c_float(self._fa),
                ctypes.c_float(self._fb),
                ctypes.c_float(self._distinct_cos_floor),
                int(self._min_cameo_windows),
                ctypes.c_float(self._step_seconds),
                ctypes.byref(starts_ptr),
                ctypes.byref(ends_ptr),
                ctypes.byref(spks_ptr),
                ctypes.byref(count),
                err_buf,
                len(err_buf),
            )

        if not ok:
            msg = err_buf.value.decode("utf-8", errors="replace")
            logger.error("CoreML diarization failed: %s", msg)
            return ([], None) if return_embeddings else []

        try:
            n_turns = int(count.value)
            if n_turns == 0:
                return ([], None) if return_embeddings else []
            starts = np.ctypeslib.as_array(starts_ptr, shape=(n_turns,)).copy()
            ends = np.ctypeslib.as_array(ends_ptr, shape=(n_turns,)).copy()
            spks = np.ctypeslib.as_array(spks_ptr, shape=(n_turns,)).copy()
        finally:
            if starts_ptr:
                self._lib.wx_free(starts_ptr)
            if ends_ptr:
                self._lib.wx_free(ends_ptr)
            if spks_ptr:
                self._lib.wx_free(spks_ptr)

        segments = [
            DiarizationSegment(
                start=round(float(starts[i]), 3),
                end=round(float(ends[i]), 3),
                speaker=f"SPEAKER_{int(spks[i]):02d}",
            )
            for i in range(n_turns)
        ]
        segments = normalize_speaker_ids(segments)

        if return_embeddings:
            unique_speakers = {seg.speaker for seg in segments}
            embeddings = {spk: np.zeros(256, dtype=np.float32) for spk in unique_speakers}
            return segments, embeddings

        return segments
