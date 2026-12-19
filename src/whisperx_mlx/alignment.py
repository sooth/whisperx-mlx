"""
Forced Alignment with Whisper - adapted from WhisperX
Original author: C. Max Bain

This module provides word-level alignment using wav2vec2 models.
"""
import math

from dataclasses import dataclass
from typing import Iterable, Optional, Union, List

import numpy as np
import pandas as pd
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from whisperx_mlx.audio import SAMPLE_RATE, load_audio
from whisperx_mlx.schema import (
    AlignedTranscriptionResult,
    SingleSegment,
    SingleAlignedSegment,
    SingleWordSegment,
)
import nltk
from nltk.data import load as nltk_load
import logging

logger = logging.getLogger(__name__)

# Check if MLX is available
try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

# Import NumPy/Native CTC functions for MLX path
from whisperx_mlx.backends.ctc_numpy import (
    align_chars_native_or_np,
    get_trellis_np,
    backtrack_beam_np,
    merge_repeats_np,
    Point as PointNp,
    Segment as SegmentNp,
)

_SENTENCE_SPLITTER = None


def _get_sentence_splitter():
    """Return process-cached NLTK Punkt English sentence splitter."""
    global _SENTENCE_SPLITTER
    if _SENTENCE_SPLITTER is None:
        try:
            _SENTENCE_SPLITTER = nltk_load("tokenizers/punkt/english.pickle")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)
            _SENTENCE_SPLITTER = nltk_load("tokenizers/punkt/english.pickle")
    return _SENTENCE_SPLITTER


def _interpolate_optional_floats(values: List[Optional[float]], method: str = "nearest") -> List[Optional[float]]:
    """Interpolate missing float values (nearest/linear + ffill/bfill) without Pandas."""
    n = len(values)
    if n == 0:
        return []
    valid_idx = [i for i, v in enumerate(values) if v is not None and not math.isnan(v)]
    if not valid_idx:
        return [None] * n
    if len(valid_idx) == n:
        return list(values)

    out: List[Optional[float]] = list(values)
    first_v = values[valid_idx[0]]
    last_v = values[valid_idx[-1]]
    for i in range(0, valid_idx[0]):
        out[i] = first_v
    for i in range(valid_idx[-1] + 1, n):
        out[i] = last_v

    for k in range(len(valid_idx) - 1):
        i0 = valid_idx[k]
        i1 = valid_idx[k + 1]
        v0 = float(values[i0])
        v1 = float(values[i1])
        span = i1 - i0
        for i in range(i0 + 1, i1):
            if method == "linear":
                frac = (i - i0) / span
                out[i] = v0 + frac * (v1 - v0)
            else:
                # 'nearest' matches pandas Series.interpolate(method='nearest')
                out[i] = v0 if (i - i0) <= (i1 - i) else v1
    return out

LANGUAGES_WITHOUT_SPACES = ["ja", "zh"]

DEFAULT_ALIGN_MODELS_TORCH = {
    "en": "WAV2VEC2_ASR_BASE_960H",
    "fr": "VOXPOPULI_ASR_BASE_10K_FR",
    "de": "VOXPOPULI_ASR_BASE_10K_DE",
    "es": "VOXPOPULI_ASR_BASE_10K_ES",
    "it": "VOXPOPULI_ASR_BASE_10K_IT",
}

DEFAULT_ALIGN_MODELS_HF = {
    "ja": "jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "nl": "jonatasgrosman/wav2vec2-large-xlsr-53-dutch",
    "uk": "Yehor/wav2vec2-xls-r-300m-uk-with-small-lm",
    "pt": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
    "ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    "cs": "comodoro/wav2vec2-xls-r-300m-cs-250",
    "ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
    "pl": "jonatasgrosman/wav2vec2-large-xlsr-53-polish",
    "hu": "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian",
    "fi": "jonatasgrosman/wav2vec2-large-xlsr-53-finnish",
    "fa": "jonatasgrosman/wav2vec2-large-xlsr-53-persian",
    "el": "jonatasgrosman/wav2vec2-large-xlsr-53-greek",
    "tr": "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish",
    "da": "saattrupdan/wav2vec2-xls-r-300m-ftspeech",
    "he": "imvladikon/wav2vec2-xls-r-300m-hebrew",
    "vi": 'nguyenvulebinh/wav2vec2-base-vi-vlsp2020',
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
    "ur": "kingabzpro/wav2vec2-large-xls-r-300m-Urdu",
    "te": "anuragshas/wav2vec2-large-xlsr-53-telugu",
    "hi": "theainerd/Wav2Vec2-large-xlsr-hindi",
    "ca": "softcatala/wav2vec2-large-xlsr-catala",
    "ml": "gvs/wav2vec2-large-xlsr-malayalam",
    "no": "NbAiLab/nb-wav2vec2-1b-bokmaal-v2",
    "nn": "NbAiLab/nb-wav2vec2-1b-nynorsk",
    "sk": "comodoro/wav2vec2-xls-r-300m-sk-cv8",
    "sl": "anton-l/wav2vec2-large-xlsr-53-slovenian",
    "hr": "classla/wav2vec2-xls-r-parlaspeech-hr",
    "ro": "gigant/romanian-wav2vec2",
    "eu": "stefan-it/wav2vec2-large-xlsr-53-basque",
    "gl": "ifrz/wav2vec2-large-xlsr-galician",
    "ka": "xsway/wav2vec2-large-xlsr-georgian",
    "lv": "jimregan/wav2vec2-large-xlsr-latvian-cv",
    "tl": "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official",
    "sv": "KBLab/wav2vec2-large-voxrex-swedish",
}


def interpolate_nans(x, method='nearest'):
    """Interpolate NaN values in a pandas Series."""
    if x.isna().all():
        return x
    return x.interpolate(method=method).ffill().bfill()


def load_align_model(language_code: str, device: str, model_name: Optional[str] = None, model_dir=None, use_mlx: bool = True):
    """Load a wav2vec2 alignment model for the specified language.

    Args:
        language_code: ISO 639-1 language code (e.g., 'en', 'fr')
        device: PyTorch device to load the model on
        model_name: Specific model name (auto-selected if None)
        model_dir: Directory to cache models
        use_mlx: Use MLX backend for supported models (5-7x faster on Apple Silicon)

    Returns:
        Tuple of (model, metadata) where metadata includes language and dictionary
    """
    if model_name is None:
        # use default model
        if language_code in DEFAULT_ALIGN_MODELS_TORCH:
            model_name = DEFAULT_ALIGN_MODELS_TORCH[language_code]
        elif language_code in DEFAULT_ALIGN_MODELS_HF:
            model_name = DEFAULT_ALIGN_MODELS_HF[language_code]
        else:
            logger.error(f"No default alignment model for language: {language_code}. "
                        f"Please find a wav2vec2.0 model finetuned on this language at https://huggingface.co/models, "
                        f"then pass the model name via --align_model [MODEL_NAME]")
            raise ValueError(f"No default align-model for language: {language_code}")

    # Check if we can use MLX backend (only for torchaudio models on Apple Silicon)
    if use_mlx and MLX_AVAILABLE and model_name in torchaudio.pipelines.__all__:
        try:
            from whisperx_mlx.backends.mlx_wav2vec2 import load_wav2vec2_from_torchaudio
            logger.info(f"Loading MLX-accelerated alignment model: {model_name}")
            align_model, mlx_metadata = load_wav2vec2_from_torchaudio(model_name)
            labels = mlx_metadata["labels"]
            align_dictionary = {c.lower(): i for i, c in enumerate(labels)}
            align_metadata = {"language": language_code, "dictionary": align_dictionary, "type": "mlx"}
            return align_model, align_metadata
        except Exception as e:
            logger.warning(f"Failed to load MLX model, falling back to PyTorch: {e}")

    # Fall back to PyTorch-based models
    if device == "mlx":
        device = "cpu"
    elif device not in ["cpu", "cuda"] and not device.startswith("cuda:"):
        device = "cpu"

    if model_name in torchaudio.pipelines.__all__:
        pipeline_type = "torchaudio"
        bundle = torchaudio.pipelines.__dict__[model_name]
        align_model = bundle.get_model(dl_kwargs={"model_dir": model_dir}).to(device)
        labels = bundle.get_labels()
        align_dictionary = {c.lower(): i for i, c in enumerate(labels)}
    else:
        try:
            processor = Wav2Vec2Processor.from_pretrained(model_name, cache_dir=model_dir)
            align_model = Wav2Vec2ForCTC.from_pretrained(model_name, cache_dir=model_dir)
        except Exception as e:
            print(e)
            print(f"Error loading model from huggingface, check https://huggingface.co/models for finetuned wav2vec2.0 models")
            raise ValueError(f'The chosen align_model "{model_name}" could not be found in huggingface (https://huggingface.co/models) or torchaudio (https://pytorch.org/audio/stable/pipelines.html#id14)')
        pipeline_type = "huggingface"
        align_model = align_model.to(device)
        labels = processor.tokenizer.get_vocab()
        align_dictionary = {char.lower(): code for char,code in processor.tokenizer.get_vocab().items()}

    align_metadata = {"language": language_code, "dictionary": align_dictionary, "type": pipeline_type}

    return align_model, align_metadata


def _collect_mlx_emissions(
    model,
    audio: torch.Tensor,
    transcript: List[dict],
    segment_data: dict,
    max_duration: float,
) -> dict:
    """Run MLX wav2vec2 on all alignable segments (batched transformer)."""
    waves = []
    keys = []
    for sdx, segment in enumerate(transcript):
        if len(segment_data[sdx]["clean_char"]) == 0:
            continue
        t1 = segment["start"]
        t2 = segment["end"]
        if t1 >= max_duration:
            continue
        f1 = int(t1 * SAMPLE_RATE)
        f2 = int(t2 * SAMPLE_RATE)
        waveform_segment = audio[:, f1:f2]
        if waveform_segment.shape[-1] < 400:
            waveform_segment = torch.nn.functional.pad(
                waveform_segment, (0, 400 - waveform_segment.shape[-1])
            )
        waves.append(mx.array(waveform_segment.numpy()))
        keys.append(sdx)
    if not waves:
        return {}
    if hasattr(model, "eval"):
        model.eval()
    if hasattr(model, "emit_segments"):
        outputs = model.emit_segments(waves)
    else:
        outputs = []
        for w in waves:
            y = model(w if w.ndim == 2 else w[None, :])
            mx.eval(y)
            outputs.append(y[0])
    return {sdx: np.array(out) for sdx, out in zip(keys, outputs)}


def align(
    transcript: Iterable[SingleSegment],
    model: torch.nn.Module,
    align_model_metadata: dict,
    audio: Union[str, np.ndarray, torch.Tensor],
    device: str,
    interpolate_method: str = "nearest",
    return_char_alignments: bool = False,
    print_progress: bool = False,
    combined_progress: bool = False,
) -> AlignedTranscriptionResult:
    """
    Align phoneme recognition predictions to known transcription.

    Args:
        transcript: List of transcription segments with text and timestamps
        model: Alignment model (from load_align_model)
        align_model_metadata: Model metadata including dictionary
        audio: Audio data (path, numpy array, or tensor)
        device: Device for computation
        interpolate_method: Method for interpolating timestamps
        return_char_alignments: Whether to include character-level alignments
        print_progress: Whether to print progress
        combined_progress: Whether progress is combined with transcription

    Returns:
        AlignedTranscriptionResult with word-level timestamps
    """
    # wav2vec2 models only support CPU and CUDA, not MLX
    if device == "mlx":
        device = "cpu"
    elif device not in ["cpu", "cuda"] and not device.startswith("cuda:"):
        device = "cpu"

    if not torch.is_tensor(audio):
        if isinstance(audio, str):
            audio = load_audio(audio)
        audio = torch.from_numpy(audio)
    if len(audio.shape) == 1:
        audio = audio.unsqueeze(0)

    MAX_DURATION = audio.shape[1] / SAMPLE_RATE

    model_dictionary = align_model_metadata["dictionary"]
    model_lang = align_model_metadata["language"]
    model_type = align_model_metadata["type"]

    # 1. Preprocess to keep only characters in dictionary
    transcript = list(transcript)  # Convert to list if iterator
    total_segments = len(transcript)
    sentence_splitter = _get_sentence_splitter()

    blank_id = 0
    for char, code in model_dictionary.items():
        if char == "[pad]" or char == "<pad>":
            blank_id = code
    pipe_id = model_dictionary.get("|", -1)
    is_spaceless = model_lang in LANGUAGES_WITHOUT_SPACES

    # Store temporary processing values
    segment_data: dict = {}
    for sdx, segment in enumerate(transcript):
        # strip spaces at beginning / end, but keep track of the amount.
        if print_progress:
            base_progress = ((sdx + 1) / total_segments) * 100
            percent_complete = (50 + base_progress / 2) if combined_progress else base_progress
            print(f"Progress: {percent_complete:.2f}%...")

        num_leading = len(segment["text"]) - len(segment["text"].lstrip())
        num_trailing = len(segment["text"]) - len(segment["text"].rstrip())
        text = segment["text"]

        # split into words
        if model_lang not in LANGUAGES_WITHOUT_SPACES:
            per_word = text.split(" ")
        else:
            per_word = text

        clean_char, clean_cdx = [], []
        for cdx, char in enumerate(text):
            char_ = char.lower()
            # wav2vec2 models use "|" character to represent spaces
            if model_lang not in LANGUAGES_WITHOUT_SPACES:
                char_ = char_.replace(" ", "|")

            # ignore whitespace at beginning and end of transcript
            if cdx < num_leading:
                pass
            elif cdx > len(text) - num_trailing - 1:
                pass
            elif char_ in model_dictionary.keys():
                clean_char.append(char_)
                clean_cdx.append(cdx)
            else:
                # add placeholder
                clean_char.append('*')
                clean_cdx.append(cdx)

        clean_wdx = []
        for wdx, wrd in enumerate(per_word):
            if any([c in model_dictionary.keys() for c in wrd.lower()]):
                clean_wdx.append(wdx)
            else:
                # index for placeholder
                clean_wdx.append(wdx)

        sentence_spans = list(sentence_splitter.span_tokenize(text))

        segment_data[sdx] = {
            "clean_char": clean_char,
            "clean_cdx": clean_cdx,
            "clean_wdx": clean_wdx,
            "sentence_spans": sentence_spans
        }

    aligned_segments: List[SingleAlignedSegment] = []

    mlx_emissions = {}
    if model_type == "mlx":
        mlx_emissions = _collect_mlx_emissions(
            model, audio, transcript, segment_data, MAX_DURATION
        )

    # 2. Get prediction matrix from alignment model & align
    for sdx, segment in enumerate(transcript):

        t1 = segment["start"]
        t2 = segment["end"]
        text = segment["text"]

        aligned_seg: SingleAlignedSegment = {
            "start": t1,
            "end": t2,
            "text": text,
            "words": [],
            "chars": None,
        }

        if return_char_alignments:
            aligned_seg["chars"] = []

        # check we can align
        if len(segment_data[sdx]["clean_char"]) == 0:
            logger.warning(f'Failed to align segment ("{segment["text"]}"): no characters in this segment found in model dictionary, resorting to original')
            aligned_segments.append(aligned_seg)
            continue

        if t1 >= MAX_DURATION:
            logger.warning(f'Failed to align segment ("{segment["text"]}"): original start time longer than audio duration, skipping')
            aligned_segments.append(aligned_seg)
            continue

        text_clean = "".join(segment_data[sdx]["clean_char"])
        tokens = [model_dictionary.get(c, -1) for c in text_clean]

        if model_type == "mlx":
            emission_np = mlx_emissions.get(sdx)
            if emission_np is None:
                aligned_segments.append(aligned_seg)
                continue
        else:
            f1 = int(t1 * SAMPLE_RATE)
            f2 = int(t2 * SAMPLE_RATE)
            waveform_segment = audio[:, f1:f2]
            # Handle the minimum input length for wav2vec2 models
            if waveform_segment.shape[-1] < 400:
                lengths = torch.as_tensor([waveform_segment.shape[-1]]).to(device)
                waveform_segment = torch.nn.functional.pad(
                    waveform_segment, (0, 400 - waveform_segment.shape[-1])
                )
            else:
                lengths = None
            # PyTorch path
            with torch.inference_mode():
                if model_type == "torchaudio":
                    emissions, _ = model(waveform_segment.to(device), lengths=lengths)
                elif model_type == "huggingface":
                    emissions = model(waveform_segment.to(device)).logits
                else:
                    raise NotImplementedError(f"Align model of type {model_type} not supported.")
                emissions = torch.log_softmax(emissions, dim=-1)
            emission_np = None  # Will use PyTorch path
            emission = emissions[0].cpu().detach()

        # Use native C++20 Viterbi CTC for MLX path (with NumPy fallback)
        if model_type == "mlx":
            char_segments = align_chars_native_or_np(
                emission_np,
                tokens,
                text_clean,
                blank_id=blank_id,
                pipe_id=pipe_id,
            )
            if char_segments is None:
                logger.warning(f'Failed to align segment ("{segment["text"]}"): backtrack failed, resorting to original')
                aligned_segments.append(aligned_seg)
                continue
            trellis_frames = int(emission_np.shape[0])
        else:
            trellis = get_trellis(emission, tokens, blank_id)
            path = backtrack_beam(trellis, emission, tokens, blank_id, beam_width=2)
            if path is None:
                logger.warning(f'Failed to align segment ("{segment["text"]}"): backtrack failed, resorting to original')
                aligned_segments.append(aligned_seg)
                continue
            char_segments = merge_repeats(path, text_clean)
            trellis_frames = int(trellis.size(0))

        duration = t2 - t1
        ratio = (duration / (trellis_frames - 1)) if trellis_frames > 1 else duration

        # O(L) direct character timestamp assignment (no O(L^2) .index() or Pandas DataFrame)
        clean_cdx_map = {cdx: idx for idx, cdx in enumerate(segment_data[sdx]["clean_cdx"])}
        text_len = len(text)
        char_records = []
        word_idx = 0
        for cdx, char in enumerate(text):
            c_idx = clean_cdx_map.get(cdx)
            if c_idx is not None:
                char_seg = char_segments[c_idx]
                c_start = round(char_seg.start * ratio + t1, 3)
                c_end = round(char_seg.end * ratio + t1, 3)
                c_score = round(char_seg.score, 3)
            else:
                c_start = None
                c_end = None
                c_score = None

            char_records.append((char, c_start, c_end, c_score, word_idx))

            if is_spaceless:
                word_idx += 1
            elif cdx == text_len - 1 or text[cdx + 1] == " ":
                word_idx += 1

        raw_subsegments = []
        for sstart, send in segment_data[sdx]["sentence_spans"]:
            # Half-open Punkt span [sstart, send)
            curr_chars = char_records[sstart:send]
            sentence_text = text[sstart:send]

            sentence_start = None
            sentence_end = None
            sentence_words = []

            # Group characters in curr_chars by monotonically increasing word_idx
            i = 0
            n_curr = len(curr_chars)
            while i < n_curr:
                w_id = curr_chars[i][4]
                j = i + 1
                while j < n_curr and curr_chars[j][4] == w_id:
                    j += 1

                w_chars = []
                w_start = None
                w_end = None
                w_score_sum = 0.0
                w_score_cnt = 0
                for k in range(i, j):
                    ch, cs, ce, csc, _ = curr_chars[k]
                    if cs is not None and (sentence_start is None or cs < sentence_start):
                        sentence_start = cs
                    if ch != " " and ce is not None and (sentence_end is None or ce > sentence_end):
                        sentence_end = ce
                    w_chars.append(ch)
                    if ch != " ":
                        if cs is not None and (w_start is None or cs < w_start):
                            w_start = cs
                        if ce is not None and (w_end is None or ce > w_end):
                            w_end = ce
                        if csc is not None:
                            w_score_sum += csc
                            w_score_cnt += 1

                word_text = "".join(w_chars).strip()
                if word_text:
                    word_segment = {"word": word_text}
                    if w_start is not None:
                        word_segment["start"] = w_start
                    if w_end is not None:
                        word_segment["end"] = w_end
                    if w_score_cnt > 0:
                        word_segment["score"] = round(w_score_sum / w_score_cnt, 3)
                    sentence_words.append(word_segment)
                i = j

            subseg = {
                "text": sentence_text,
                "start": sentence_start,
                "end": sentence_end,
                "words": sentence_words,
            }
            if return_char_alignments:
                subseg["chars"] = [
                    {
                        k: v
                        for k, v in (
                            ("char", ch),
                            ("start", cs),
                            ("end", ce),
                            ("score", csc),
                        )
                        if v is not None
                    }
                    for ch, cs, ce, csc, _ in curr_chars
                ]
            raw_subsegments.append(subseg)

        if not raw_subsegments:
            aligned_segments.append(aligned_seg)
            continue

        # Interpolate any missing sentence start/end values across subsegments
        interp_starts = _interpolate_optional_floats(
            [s["start"] for s in raw_subsegments], method=interpolate_method
        )
        interp_ends = _interpolate_optional_floats(
            [s["end"] for s in raw_subsegments], method=interpolate_method
        )
        for s, st, en in zip(raw_subsegments, interp_starts, interp_ends):
            s["start"] = st if st is not None else t1
            s["end"] = en if en is not None else t2

        # Group subsegments sharing identical (start, end), sorted by (start, end)
        joiner = "" if is_spaceless else " "
        grouped = {}
        for s in raw_subsegments:
            key = (s["start"], s["end"])
            existing = grouped.get(key)
            if existing is None:
                entry = {
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                    "words": list(s["words"]),
                }
                if return_char_alignments:
                    entry["chars"] = list(s.get("chars") or [])
                grouped[key] = entry
            else:
                existing["text"] = existing["text"] + joiner + s["text"]
                existing["words"].extend(s["words"])
                if return_char_alignments:
                    existing["chars"].extend(s.get("chars") or [])

        for key in sorted(grouped.keys()):
            aligned_segments.append(grouped[key])

    # create word_segments list
    word_segments: List[SingleWordSegment] = []
    for segment in aligned_segments:
        word_segments += segment["words"]

    return {"segments": aligned_segments, "word_segments": word_segments}


# CTC alignment functions from PyTorch tutorial
# source: https://pytorch.org/tutorials/intermediate/forced_alignment_with_torchaudio_tutorial.html


def get_trellis(emission, tokens, blank_id=0):
    num_frame = emission.size(0)
    num_tokens = len(tokens)

    trellis = torch.zeros((num_frame, num_tokens))
    trellis[1:, 0] = torch.cumsum(emission[1:, blank_id], 0)
    trellis[0, 1:] = -float("inf")
    trellis[-num_tokens + 1:, 0] = float("inf")

    for t in range(num_frame - 1):
        trellis[t + 1, 1:] = torch.maximum(
            # Score for staying at the same token
            trellis[t, 1:] + emission[t, blank_id],
            # Score for changing to the next token
            trellis[t, :-1] + get_wildcard_emission(emission[t], tokens[1:], blank_id),
        )
    return trellis


def get_wildcard_emission(frame_emission, tokens, blank_id):
    """Processing token emission scores containing wildcards (vectorized version)"""
    assert 0 <= blank_id < len(frame_emission)

    # Convert tokens to a tensor if they are not already
    tokens = torch.tensor(tokens) if not isinstance(tokens, torch.Tensor) else tokens

    # Create a mask to identify wildcard positions
    wildcard_mask = (tokens == -1)

    # Get scores for non-wildcard positions
    regular_scores = frame_emission[tokens.clamp(min=0).long()]

    # Create a mask and compute the maximum value without modifying frame_emission
    max_valid_score = frame_emission.clone()
    max_valid_score[blank_id] = float('-inf')
    max_valid_score = max_valid_score.max()

    # Use where operation to combine results
    result = torch.where(wildcard_mask, max_valid_score, regular_scores)

    return result


@dataclass
class Point:
    token_index: int
    time_index: int
    score: float


@dataclass
class BeamState:
    """State in beam search."""
    token_index: int
    time_index: int
    score: float
    path: List[Point]


def backtrack_beam(trellis, emission, tokens, blank_id=0, beam_width=5):
    """Standard CTC beam search backtracking implementation."""
    T, J = trellis.size(0) - 1, trellis.size(1) - 1

    init_state = BeamState(
        token_index=J,
        time_index=T,
        score=trellis[T, J],
        path=[Point(J, T, emission[T, blank_id].exp().item())]
    )

    beams = [init_state]

    while beams and beams[0].token_index > 0:
        next_beams = []

        for beam in beams:
            t, j = beam.time_index, beam.token_index

            if t <= 0:
                continue

            p_stay = emission[t - 1, blank_id]
            p_change = get_wildcard_emission(emission[t - 1], [tokens[j]], blank_id)[0]

            stay_score = trellis[t - 1, j]
            change_score = trellis[t - 1, j - 1] if j > 0 else float('-inf')

            # Stay
            if not math.isinf(stay_score):
                new_path = beam.path.copy()
                new_path.append(Point(j, t - 1, p_stay.exp().item()))
                next_beams.append(BeamState(
                    token_index=j,
                    time_index=t - 1,
                    score=stay_score,
                    path=new_path
                ))

            # Change
            if j > 0 and not math.isinf(change_score):
                new_path = beam.path.copy()
                new_path.append(Point(j - 1, t - 1, p_change.exp().item()))
                next_beams.append(BeamState(
                    token_index=j - 1,
                    time_index=t - 1,
                    score=change_score,
                    path=new_path
                ))

        # sort by score
        beams = sorted(next_beams, key=lambda x: x.score, reverse=True)[:beam_width]

        if not beams:
            break

    if not beams:
        return None

    best_beam = beams[0]
    t = best_beam.time_index
    j = best_beam.token_index
    while t > 0:
        prob = emission[t - 1, blank_id].exp().item()
        best_beam.path.append(Point(j, t - 1, prob))
        t -= 1

    return best_beam.path[::-1]


@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    def __repr__(self):
        return f"{self.label}\t({self.score:4.2f}): [{self.start:5d}, {self.end:5d})"

    @property
    def length(self):
        return self.end - self.start


def merge_repeats(path, transcript):
    i1, i2 = 0, 0
    segments = []
    while i1 < len(path):
        while i2 < len(path) and path[i1].token_index == path[i2].token_index:
            i2 += 1
        score = sum(path[k].score for k in range(i1, i2)) / (i2 - i1)
        segments.append(
            Segment(
                transcript[path[i1].token_index],
                path[i1].time_index,
                path[i2 - 1].time_index + 1,
                score,
            )
        )
        i1 = i2
    return segments
