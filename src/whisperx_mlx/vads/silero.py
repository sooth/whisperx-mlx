"""
Silero-based Voice Activity Detection for WhisperX-MLX.

A lightweight VAD option using Silero's pre-trained models from torch.hub.
"""

import logging
from io import IOBase
from pathlib import Path
from typing import Mapping, Optional, Union, List, Dict, Any

import torch
import numpy as np

from whisperx_mlx.vads.vad import Vad, Segment as SegmentX

logger = logging.getLogger(__name__)

AudioFile = Union[str, Path, IOBase, Mapping]


def _extract_native_weights(vad_pipeline: Any) -> Optional[Dict[str, Any]]:
    """Extract contiguous float32 Silero 16kHz weights for native Accelerate execution."""
    try:
        model_16k = getattr(vad_pipeline, "_model", None)
        if model_16k is None:
            return None
        if getattr(model_16k, "log_stft", False):
            return None
        if int(getattr(model_16k, "context_size_samples", 64)) != 64:
            return None
        sd = model_16k.state_dict()

        def _arr(key: str, expected_shape: tuple) -> Optional[np.ndarray]:
            t = sd.get(key)
            if t is None or tuple(t.shape) != expected_shape:
                return None
            return np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)

        stft_basis = _arr("stft.forward_basis_buffer", (258, 1, 256))
        conv0_w = _arr("encoder.0.reparam_conv.weight", (128, 129, 3))
        conv0_b = _arr("encoder.0.reparam_conv.bias", (128,))
        conv1_w = _arr("encoder.1.reparam_conv.weight", (64, 128, 3))
        conv1_b = _arr("encoder.1.reparam_conv.bias", (64,))
        conv2_w = _arr("encoder.2.reparam_conv.weight", (64, 64, 3))
        conv2_b = _arr("encoder.2.reparam_conv.bias", (64,))
        conv3_w = _arr("encoder.3.reparam_conv.weight", (128, 64, 3))
        conv3_b = _arr("encoder.3.reparam_conv.bias", (128,))
        lstm_w_ih = _arr("decoder.rnn.weight_ih", (512, 128))
        lstm_w_hh = _arr("decoder.rnn.weight_hh", (512, 128))
        lstm_b_ih = _arr("decoder.rnn.bias_ih", (512,))
        lstm_b_hh = _arr("decoder.rnn.bias_hh", (512,))
        out_w = _arr("decoder.decoder.2.weight", (1, 128, 1))
        out_b = _arr("decoder.decoder.2.bias", (1,))

        tensors = (
            stft_basis, conv0_w, conv0_b, conv1_w, conv1_b,
            conv2_w, conv2_b, conv3_w, conv3_b,
            lstm_w_ih, lstm_w_hh, lstm_b_ih, lstm_b_hh, out_w, out_b,
        )
        if any(x is None for x in tensors):
            return None

        return {
            "stft_basis": np.ascontiguousarray(stft_basis.reshape(258, 256), dtype=np.float32),
            "conv0_w": conv0_w,
            "conv0_b": conv0_b,
            "conv1_w": conv1_w,
            "conv1_b": conv1_b,
            "conv2_w": conv2_w,
            "conv2_b": conv2_b,
            "conv3_w": conv3_w,
            "conv3_b": conv3_b,
            "lstm_w_ih": lstm_w_ih,
            "lstm_w_hh": lstm_w_hh,
            "lstm_b": np.ascontiguousarray(lstm_b_ih + lstm_b_hh, dtype=np.float32),
            "out_w": np.ascontiguousarray(out_w.reshape(128), dtype=np.float32),
            "out_b": float(out_b[0]),
        }
    except Exception:
        return None


class Silero(Vad):
    """Silero-based Voice Activity Detection.

    Uses the Silero VAD model from torch.hub for lightweight
    and efficient speech detection.
    """

    def __init__(
        self,
        chunk_size: float = 30,
        vad_onset: float = 0.5,
        vad_offset: float = 0.363,
        **kwargs,
    ):
        """Initialize Silero VAD.

        Args:
            chunk_size: Maximum chunk duration in seconds
            vad_onset: Onset threshold for speech detection
            vad_offset: Offset threshold (not used by Silero)
        """
        super().__init__(vad_onset=vad_onset, **kwargs)
        logger.info("Initializing Silero voice activity detection...")

        self.chunk_size = chunk_size
        self.vad_offset = vad_offset

        # Load Silero VAD model from torch.hub
        self.vad_pipeline, vad_utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        (self.get_speech_timestamps, _, self.read_audio, _, _) = vad_utils
        fn_unwrapped = getattr(self.get_speech_timestamps, "__wrapped__", self.get_speech_timestamps)
        self._timestamps_from_probs = fn_unwrapped.__globals__.get(
            "get_speech_timestamps_from_probs"
        )
        self._native_weights = _extract_native_weights(self.vad_pipeline)

    def __call__(self, audio: AudioFile, **kwargs) -> List[SegmentX]:
        """Run Silero VAD on audio.

        Args:
            audio: Audio data dictionary with 'waveform' and 'sample_rate'

        Returns:
            List of speech segments

        Raises:
            ValueError: If sample rate is not 16000 Hz
        """
        sample_rate = audio["sample_rate"]
        if sample_rate != 16000:
            raise ValueError("Silero VAD only supports 16000Hz sample rate")

        waveform = audio["waveform"]

        # Fast native C++20/Accelerate path (bit-exact match to snakers4/silero-vad)
        if self._native_weights is not None and self._timestamps_from_probs is not None:
            from whisperx_mlx._native import native_silero_vad_probs

            if isinstance(waveform, np.ndarray):
                wav_np = waveform
            else:
                wav_np = waveform.detach().cpu().numpy()
            if wav_np.ndim > 1:
                wav_np = np.squeeze(wav_np)
            wav_np = np.ascontiguousarray(wav_np, dtype=np.float32).reshape(-1)
            probs = native_silero_vad_probs(wav_np, self._native_weights)
            if probs is not None:
                timestamps = self._timestamps_from_probs(
                    probs,
                    sampling_rate=sample_rate,
                    threshold=self.vad_onset,
                    max_speech_duration_s=self.chunk_size,
                    audio_length_samples=int(wav_np.shape[0]),
                )
                return [
                    SegmentX(ts['start'] / sample_rate, ts['end'] / sample_rate, "UNKNOWN")
                    for ts in timestamps
                ]

        # Fallback: PyTorch TorchScript loop
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform)
        if waveform.dim() > 1:
            waveform = waveform.squeeze()

        timestamps = self.get_speech_timestamps(
            waveform,
            model=self.vad_pipeline,
            sampling_rate=sample_rate,
            max_speech_duration_s=self.chunk_size,
            threshold=self.vad_onset,
        )

        return [
            SegmentX(ts['start'] / sample_rate, ts['end'] / sample_rate, "UNKNOWN")
            for ts in timestamps
        ]

    @staticmethod
    def preprocess_audio(audio: np.ndarray) -> np.ndarray:
        """Preprocess audio for Silero VAD.

        Silero expects raw audio samples, no preprocessing needed.

        Args:
            audio: NumPy array of audio samples

        Returns:
            Same audio array (no transformation)
        """
        return audio

    @staticmethod
    def merge_chunks(
        segments_list: List[SegmentX],
        chunk_size: float,
        onset: float = 0.5,
        offset: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Merge Silero VAD segments into chunks for transcription.

        Args:
            segments_list: List of speech segments from Silero
            chunk_size: Maximum chunk duration
            onset: Onset threshold (for compatibility)
            offset: Offset threshold (for compatibility)

        Returns:
            List of merged segment dictionaries
        """
        assert chunk_size > 0

        if not segments_list:
            logger.warning("No active speech found in audio")
            return []

        return Vad.merge_chunks(segments_list, chunk_size, onset, offset)
