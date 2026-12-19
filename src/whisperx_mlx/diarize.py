"""
Speaker diarization module for WhisperX-MLX.

This module provides speaker diarization with automatic backend selection:
- Senko (CoreML): Fast diarization on Apple Silicon (~7.7s for 1hr audio)
- Pyannote: Cross-platform fallback (slower but widely compatible)

The unified DiarizationPipeline class automatically selects the optimal
backend based on the platform and installed packages.
"""

import logging
from typing import Optional, Union, List, Dict, Any, Tuple

import numpy as np

from whisperx_mlx.diarization import load_diarization_pipeline
from whisperx_mlx.diarization.base import DiarizationSegment

logger = logging.getLogger(__name__)

# Re-export Segment as alias for backwards compatibility
Segment = DiarizationSegment


class DiarizationPipeline:
    """Unified diarization interface with automatic backend selection.

    This class wraps the backend-specific implementations and provides
    a consistent interface for speaker diarization.

    On Apple Silicon Macs with Senko installed, it uses CoreML-accelerated
    diarization for maximum performance. Otherwise, it falls back to
    pyannote-audio.
    """

    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.1",
        use_auth_token: Optional[str] = None,
        device: str = "auto",
        backend: str = "auto",
    ):
        """Initialize the diarization pipeline.

        Args:
            model_name: HuggingFace model name (used by pyannote backend)
            use_auth_token: HuggingFace authentication token (required for pyannote)
            device: Device for computation ('auto', 'cpu', 'cuda', 'mps', 'mlx')
            backend: Diarization backend: 'auto', 'senko', or 'pyannote'
        """
        self._backend = load_diarization_pipeline(
            backend=backend,
            use_auth_token=use_auth_token,
            device=device,
        )
        self._model_name = model_name
        logger.info(f"Using diarization backend: {self._backend.backend_name}")

    @property
    def backend_name(self) -> str:
        """Return the name of the active backend."""
        return self._backend.backend_name

    def __call__(
        self,
        audio: Union[str, np.ndarray],
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_embeddings: bool = False,
    ) -> Union[List[Segment], Tuple[List[Segment], Optional[Dict[str, np.ndarray]]]]:
        """Run speaker diarization on audio.

        Args:
            audio: Path to audio file or numpy array (16kHz mono)
            min_speakers: Minimum number of speakers (optional hint)
            max_speakers: Maximum number of speakers (optional hint)
            return_embeddings: Whether to return speaker embeddings

        Returns:
            List of Segment objects with speaker labels.
            If return_embeddings is True, also returns speaker embeddings dict.
        """
        return self._backend(
            audio,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            return_embeddings=return_embeddings,
        )


def assign_word_speakers(
    diarize_segments: List[Segment],
    transcript_result: Dict[str, Any],
    speaker_embeddings: Optional[Dict[str, np.ndarray]] = None,
    fill_nearest: bool = True,
    max_nearest_gap: float = 15.0,
) -> Dict[str, Any]:
    """Assign speaker labels to transcript segments and words based on diarization.

    Uses O((W + D) log D) sorted interval overlap for both segments and words,
    with fallback to the parent segment speaker and nearest diarization turn
    boundary (within max_nearest_gap seconds) so brief interjections are never
    left unassigned.
    """
    if not diarize_segments:
        logger.warning("No diarization segments, skipping speaker assignment")
        return transcript_result

    from bisect import bisect_right

    sorted_diar = sorted(diarize_segments, key=lambda s: (s.start, s.end))
    d_starts = [s.start for s in sorted_diar]
    d_ends = [s.end for s in sorted_diar]
    d_speakers = [s.speaker for s in sorted_diar]
    n_diar = len(sorted_diar)

    # Prefix max of d_ends enables pruning intervals that ended before query start.
    prefix_max_end = [0.0] * n_diar
    cur_max = -1.0
    for i, en in enumerate(d_ends):
        if en > cur_max:
            cur_max = en
        prefix_max_end[i] = cur_max

    def get_majority_speaker(start: float, end: float) -> Optional[str]:
        """Return speaker with greatest temporal overlap over [start, end]."""
        if end < start:
            start, end = end, start
        query_end = end if end > start else start + 1e-4

        # Candidate intervals must satisfy d_starts[i] < query_end.
        hi = bisect_right(d_starts, query_end) - 1
        if hi < 0:
            return None

        speaker_times: Dict[str, float] = {}
        i = hi
        while i >= 0 and prefix_max_end[i] > start:
            ov = min(query_end, d_ends[i]) - max(start, d_starts[i])
            if ov > 0.0:
                spk = d_speakers[i]
                speaker_times[spk] = speaker_times.get(spk, 0.0) + ov
            i -= 1

        if not speaker_times:
            return None
        return max(speaker_times, key=speaker_times.get)

    def get_nearest_speaker(start: float, end: float) -> Optional[str]:
        """Return nearest diarization turn speaker within max_nearest_gap seconds."""
        if not fill_nearest:
            return None
        mid = 0.5 * (start + end)
        idx = bisect_right(d_starts, mid)
        best_spk = None
        best_dist = max_nearest_gap

        # Scan a generous neighborhood around bisect point so isolated shouts still match.
        lo_scan = max(0, idx - 16)
        hi_scan = min(n_diar, idx + 4)
        for i in range(lo_scan, hi_scan):
            if d_starts[i] <= mid <= d_ends[i]:
                return d_speakers[i]
            dist = min(abs(mid - d_starts[i]), abs(mid - d_ends[i]))
            if dist <= best_dist:
                best_dist = dist
                best_spk = d_speakers[i]
        return best_spk

    # Process segments and words
    result = dict(transcript_result)
    segments = result.get("segments", [])

    for segment in segments:
        seg_start = float(segment.get("start", 0.0) or 0.0)
        seg_end = float(segment.get("end", seg_start) or seg_start)
        seg_speaker = get_majority_speaker(seg_start, seg_end)
        if seg_speaker is None:
            seg_speaker = get_nearest_speaker(seg_start, seg_end)
        segment["speaker"] = seg_speaker

        words = segment.get("words", [])
        for word in words:
            w_start = word.get("start")
            w_end = word.get("end")
            if w_start is not None and w_end is not None:
                ws = float(w_start)
                we = float(w_end)
                word_speaker = get_majority_speaker(ws, we)
                if word_speaker is None:
                    word_speaker = seg_speaker or get_nearest_speaker(ws, we)
            else:
                word_speaker = seg_speaker
            word["speaker"] = word_speaker

    # Add speaker embeddings if available
    if speaker_embeddings:
        result["speaker_embeddings"] = speaker_embeddings

    return result
