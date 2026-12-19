# WhisperX-MLX

WhisperX with a heterogeneous Apple Silicon engine (**Metal GPU** + **Apple Neural Engine** + **Accelerate AMX/BLAS** + **C++20 / Objective-C++20**) for transcription, word-level alignment, and speaker diarization.

The **default** Apple Silicon path (`large-v3`, no extra flags) is the fast path: it runs bit-exact native Accelerate Silero VAD at **4,728× real-time**, batches VAD chunks through an fp16 encoder and 8-bit EOT-compacted decoder on the Metal GPU, aligns words at **626× real-time** with MLX Wav2Vec2 + C++20 Viterbi CTC, and overlaps **214× real-time** CoreML ANE `community-1` + VBx speaker diarization concurrently behind the GPU pass (**+0.13s** effective overhead) — delivering **48.7× real-time** full end-to-end transcription, alignment, and diarization on a 20-minute episode (**2.69× faster** than before) with **0.0 WER** and **100.00% token match** versus baseline `large-v3`.

## Features

- **Heterogeneous Apple Silicon acceleration** (Metal GPU + Apple Neural Engine + Accelerate BLAS + native C++20/Objective-C++20 Release `libwhisperx_native.dylib`, auto-compiled on first run)
- **GPU transcription via MLX** (`mlx-community/whisper-large-v3-mlx` by default; automatic fallback to `faster-whisper` off Apple Silicon)
- **Batched ASR (`batch_size=16`) with 8-bit decoder** (`bits=8`, `group_size=64`), fp16 encoder, fused encoder SDPA (`mx.fast.scaled_dot_product_attention`), cached mel filters with fused `mx.eval`, GPU timestamp logit filter, preallocated KV cache with **active EOT batch compaction**, `initial_prompt` support, and selective temperature fallback on high-compression chunks
- **Native Accelerate Silero VAD (16 kHz)** — bit-exact C++20 BLAS (`cblas_sgemm`/`cblas_sgemv`) using the exact `snakers4/silero-vad` weights (**10.9× faster** than PyTorch TorchScript; **4,728× real-time**)
- **626× real-time word-level alignment (`--align`)** — MLX Wav2Vec2 (`eval` mode, fused SDPA), exact C++20 Viterbi CTC aligner with explicit `<pre_blank>`/`<post_blank>` states and `0.35` intra-word blank-stay penalty (eliminating multi-second stretched words), process-cached Punkt, and zero-Pandas $O(L)$ span assembly
- **214× real-time CoreML ANE speaker diarization (`--diarize`)** — native Objective-C++20 `community-1` (`Segmentation` + `FBank` + **100% ANE `B=1` WeSpeaker ResNet34** embeddings) + C++20 Accelerate BLAS PLDA / centroid AHC / VBx clustering, VAD speech-masked and overlapped concurrently with GPU ASR (**+0.13s** wall-time overhead, no HF token needed when local CoreML models are present; automatic fallback to `senko` / `pyannote`)
- **Fast audio & speaker post-processing** — CoreAudio `ExtAudioFile` native mono WAV decoding (`ffmpeg -vn -sn -dn` for video containers) and $O((W+D)\log D)$ binary-search speaker assignment with nearest-turn fallback (**0 unassigned words**)
- **Process-level model caches** for Whisper, Silero, Wav2Vec2, and diarization pipelines

## Performance

### Full Pipeline End-to-End (`--align --diarize`, 20m15s multi-speaker episode)

Measured on an Apple M4 Max on a 20m15s (`1,215.07s`) multi-speaker episode (`large-v3`, Silero VAD, Wav2Vec2 word alignment, speaker diarization):

| Pipeline | Wall time | Real-time factor | Speedup vs pre-release | Quality |
|---|---:|---:|---:|---|
| Previous full pipeline (`848f779`: PyTorch Silero + MLX `large-v3` + NumPy/Pandas CTC + PyAnnote 3.1 CPU) | 67.0s | 18.1× RT | 1.00× | `14` over-split clusters, `5.64s` stretched word |
| **Current full pipeline (`dae9815`, cold)** | **24.95s** *(~22–24s warm idle)* | **48.7× RT** *(~50–55× idle)* | **2.69× faster** | **100.00% (`2,701/2,701`) token match**, `0` intro hallucinations, **`8` clusters**, **`0` unassigned words**, **`95.5% / 93.9%`** purity |

**Stage-by-stage breakdown (`20m15s` / `1,215.07s` audio, M4 Max):**

| Stage | Before (`848f779`) | Now (`dae9815`) | Stage Speedup | Throughput |
|---|---:|---:|---:|---:|
| **Silero VAD (16 kHz, 37,971 frames)** | 2.814s (PyTorch JIT) | **0.257s** (C++20 Accelerate BLAS) | **10.9× faster** | **4,728× RT** *(bit-exact: `max_abs_diff = 1.75e-5`, `240/240` identical segs)* |
| **Word Alignment (`--align`, 386 segs / 2,701 words)** | NumPy/Pandas CTC | **1.94s** (MLX SDPA + C++20 CTC) | — | **626× RT** *(max word `0.927s`, fixed `5.64s` → `0.081s` stretch)* |
| **Speaker Diarization (`--diarize`, standalone)** | ~45–50s (PyAnnote 3.1 CPU) | **5.67s** warm / **5.75s** cold (CoreML ANE + BLAS VBx) | **~8.5× faster** | **214× RT** *(WeSpeaker `Embedding` `B=1` 100% ANE: `3.76 ms/emb` vs `9.06 ms/emb` CPU)* |
| **Concurrent Diarization Overhead (`large-v3`)** | ~45–50s sequential | **+0.13s** overlapped behind GPU | **~98% hidden** | Runs concurrently after VAD masking with zero GPU contention |

---

### Short-Clip Gating Suites (`short.wav`, ~90s, `large-v3`, M4 Max)

Measured on M4 Max, `short.wav` (~90s), default `large-v3` MLX, Silero VAD, English, greedy temp-0. Timed runs are post-warmup in one process.

**ASR only** (`transcribe()`, no `--align`):

| Path | Wall time | Notes |
|---|---|---|
| Sequential per-VAD-chunk decode | 6.17s median | quality/speed baseline |
| Early batched MLX (fp16 decoder, batch 16) | 3.34s median | pre-`1c40a24` baseline |
| Previous default MLX (`1c40a24` / `848f779`) | 2.97–2.99s | 8-bit decoder + prealloc KV |
| **Current default MLX (`dae9815`)** | **2.49–2.67s** median | **~2.3–2.5×** vs sequential (`WER = 0.0`) |

Normalized WER versus sequential per-chunk decode is **0.0**. Spoken markers `famous` / `gordon` / `ramsay` still appear.

**ASR + word timestamps** (`transcribe_with_alignment` / CLI `--align`):

| Path | Wall time | Notes |
|---|---|---|
| Pre-cache aligned MLX baseline | 4.81s median | 4.81 / 4.75 / 5.03s |
| Previous aligned MLX (`848f779`) | 3.49s median | ~1.38× vs 4.81s |
| **Current aligned MLX (`dae9815`)** | **2.70–2.91s** median | **1.65–1.78×** vs 4.81s (~22% faster than `848f779`); `WER = 0.0` |

WER versus the reference aligned transcript is **0.0** across deterministic reruns (identical word `start`/`end` timestamps). A one-shot CLI process still pays initial model load; the `2.70–2.91s` bar is reused weights after warmup.

## Changelog

Newest first. Short-clip numbers are the same M4 Max / `short.wav` / `large-v3` / Silero / greedy setup as above unless noted.

### 2026-12-19 — `dae9815` — Native C++20/Obj-C++20, ANE diarization, Accelerate VAD & CTC

Full-stack Apple Silicon upgrade (`--align --diarize` 20m15s episode: **67.0s → 24.95s cold**, **2.69× faster**, **100.00% token agreement**).

| Area | What landed | Measured impact |
|---|---|---|
| **Native Accelerate Silero VAD** (`_native/silero_vad.cpp`) | Batched C++20 `cblas_sgemm` STFT + Conv1d + L1-resident `cblas_sgemv` `LSTMCell` using exact `silero_vad.jit` weights | 20m15s VAD: `2.814s` → **0.257s** (**10.9× faster**, `4,728×` RT, `240/240` identical segs) |
| **CoreML ANE Diarization** (`_native/coreml_diarizer.mm`, `vbx_cluster.cpp`, `diarization/coreml_backend.py`) | Native Obj-C++20 `community-1` (`Segmentation`, `FBank`, **`B=1` 100% ANE WeSpeaker ResNet34 `Embedding`**) + Accelerate BLAS PLDA / AHC / VBx + VAD speech masking + concurrent GPU overlap | Diarization: ~45–50s CPU → **5.67s** standalone (**214× RT**), **+0.13s** overlapped behind `large-v3`; `14 → 8` clusters, `0` unassigned words, `95.5% / 93.9%` purity |
| **Native Viterbi CTC & Zero-Pandas Alignment** (`_native/ctc_align.cpp`, `alignment.py`, `mlx_wav2vec2.py`) | Exact $O(T(J+2))$ Viterbi CTC with `<pre_blank>`/`<post_blank>` and `0.35` blank-stay penalty, fused Wav2Vec2 SDPA, process-cached Punkt, $O(L)$ pure-Python span assembly | 20m15s alignment in **1.94s** (**626× RT**); fixed `5.64s → 0.081s` stretched word; `short.wav` aligned `3.49s → 2.70–2.91s` |
| **MLX Batched Decode & Audio I/O** (`mlx_speedups.py`, `mlx_whisper.py`, `audio.py`, `diarize.py`) | Active EOT batch KV compaction (`n_batch >= 8`), cached STFT/mel filters with fused `mx.eval`, `initial_prompt` + temperature fallback on high compression, CoreAudio `ExtAudioFile` WAV decode, $O((W+D)\log D)$ speaker assignment | Saves ~2.5s & ~2.1 GB peak memory on 20m15s decode; `short.wav` default ASR `2.97s → 2.49–2.67s` |

Tried and **not** shipped: passing `B=32` to `Embedding.mlmodelc` (its un-enumerated `RangeDim` with default `B=1` caused `ANECompilerService` to silently eject ResNet34 off ANE onto 16-core CPU BNNS, slowing embeddings 2.4× from `3.76` to `9.06 ms/emb`), `QOS_CLASS_UTILITY` on the diarizer thread (pushed `FBank` onto E-cores), `B=16` batched TorchScript Silero VAD (`8.54s` vs `0.257s` C++20 Accelerate BLAS), running CoreML concurrently during single-threaded PyTorch Silero VAD (CPU starvation), and `blank_stay_penalty = 0.80` (shifted boundaries earlier without improving `|end|` p90).

### 2026-09-05 — aligned path (`--align`)

Word timestamps on, no extra fast flag. Default model still `large-v3`.

| Step | What landed | `short.wav` wall time |
|---|---|---|
| Pre-change `transcribe_with_alignment` | reload Whisper + Silero + wav2vec2 every call, then `del` | **4.81s** median |
| Process-level ASR + align cache | warmup pays load; timed runs still run Silero + decode + CTC | ASR portion ~2.88s once cached |
| Load NLTK `punkt` **once** per `align()` | was once per segment (49× on this clip) | align 1.02s → **~0.49s** |
| wav2vec2 `model.eval()` | MLX Dropout defaulted to train (10% drop); eval matches torchaudio | correctness, not the bulk of the 1.3s |
| **Shipped aligned path** | cache + punkt-once + eval; wav2vec2 still **per-segment** (transformer batch moved 8/268 boxes) | **3.49s** median (~1.38× vs 4.81s) |

Tried and **not** shipped for `--align`: padding raw waveforms into a wav2vec2 batch (conv0 GroupNorm changes every frame), transformer batch with pad mask (8 words shifted, one by 264ms), loading MLX wav2vec2 on a worker thread (`no Stream in current thread`).

Unittest: `tests/test_aligned_path_speed_quality.py` (WER 0.0, markers in words, word-time stability, median &lt; 0.80 × 4.81s).

### 2026-09-04 — `1c40a24`

Default MLX ASR, no extra flag. Greedy tokens match the previous large-v3 transcript (WER 0.0).

| Step | What landed | `short.wav` wall time |
|---|---|---|
| Sequential per-VAD-chunk decode | quality/speed baseline (`transcribe_sequential`) | 6.17s median |
| Batched VAD encode/decode | already default from `1a4b975`; this commit’s pre-change measurement | 3.34s median |
| GPU timestamp filter, skip greedy logZ, preallocated decoder KV, encoder SDPA (dual-scale), pipeline `batch_size` 16, Silero `inference_mode` + 1 torch thread, reused `DecodingTask` | still fp16 decoder | ~3.15–3.17s cooled overall (not every pair under 3.17s) |
| **8-bit decoder** (`bits=8`, `group_size=64`); encoder stays fp16 | current default | **2.97s / 2.99s** overall on two independent 90s-idle sessions; every pair under 3.17s; unittest 2.93s vs sequential 6.17s (~2.1×) |

Tried and **not** shipped (WER rose or wall time got worse): `without_timestamps`, decoder SDPA, 8-bit encoder, `mx.compile` encoder wrapper, turbo/distil as default, transcribe-time Metal preheat.

### `c5f2c06` — alignment

MLX Wav2Vec2 encoder + NumPy CTC: **2.6×** faster `--align` than the previous alignment path. Not on the default transcribe path (still `--align`).

### `1a4b975` — batched MLX ASR

True batched encode/decode of VAD chunks (stack mels, one `DecodingTask.run`). About **6–7×** on long files versus sequential per-chunk `mlx_whisper.transcribe`. This is the batched path the later ASR numbers build on.

### `0a0713f`

Faster diarization startup (load diarization in parallel). Not ASR decode.

## Installation

```bash
# Apple Silicon (recommended)
uv tool install --python 3.12 "whisperx-mlx[mlx]"

# or
pip install "whisperx-mlx[mlx]"

# CUDA/CPU fallback
pip install "whisperx-mlx[faster-whisper]"
```

Needs **ffmpeg** on `PATH`.

## Quick Start

### Command Line

```bash
# Default: large-v3, MLX on Apple Silicon, Silero VAD
whisperx-mlx audio.mp3 --model large-v3 --backend mlx --language en

# Word alignment
whisperx-mlx audio.mp3 --model large-v3 --align

# Speaker diarization (auto uses native CoreML ANE on Apple Silicon; falls back to senko/pyannote)
whisperx-mlx audio.mp3 --model large-v3 --align --diarize

# Explicit diarization backend (auto, coreml, senko, pyannote)
whisperx-mlx audio.mp3 --model large-v3 --align --diarize --diarization-backend pyannote --hf-token YOUR_TOKEN
```

There is no `--fast` flag. The defaults above are the optimized path.

### Python API

```python
from whisperx_mlx import transcribe, transcribe_with_alignment, transcribe_with_diarization

result = transcribe("audio.mp3", model="large-v3", backend="mlx", language="en")

for segment in result["segments"]:
    print(f"{segment['start']:.2f} - {segment['end']:.2f}: {segment['text']}")

aligned = transcribe_with_alignment(
    "audio.mp3", model="large-v3", backend="mlx", language="en"
)
for w in aligned["word_segments"]:
    print(f"{w['start']:.2f} - {w['end']:.2f}: {w['word']}")

diarized = transcribe_with_diarization(
    "audio.mp3", model="large-v3", backend="mlx", language="en", align=True
)
for segment in diarized["segments"]:
    print(f"[{segment['speaker']}] {segment['start']:.2f} - {segment['end']:.2f}: {segment['text']}")
```

## Models

| Name | Hugging Face repo |
|---|---|
| `large-v3` (default), `large` | `mlx-community/whisper-large-v3-mlx` |
| `tiny` / `tiny.en`, `base` / `base.en`, `small` / `small.en`, `medium` / `medium.en` | `mlx-community/whisper-<name>-mlx` |
| `large-v2` | `mlx-community/whisper-large-v2-mlx` |
| `turbo`, `large-v3-turbo` | `mlx-community/whisper-large-v3-turbo` |
| `distil-large-v3` | `mlx-community/distil-whisper-large-v3` |

A full `org/repo` path is accepted as `--model`. Switching the default to turbo/distil is not done here: those checkpoints change tokens versus large-v3.

## Requirements

- Python 3.10+
- FFmpeg (for non-WAV/video containers; mono 16 kHz WAV uses CoreAudio natively on macOS)
- MLX & native acceleration: macOS on Apple Silicon (M1–M4) with Xcode Command Line Tools (`clang++` auto-compiles `libwhisperx_native.dylib` in Release mode on first run)
- Diarization: CoreML `community-1` models (default `auto` backend on Apple Silicon, via `~/Library/Application Support/FluidAudio/Models/speaker-diarization` or `WHISPERX_COREML_DIARIZATION_DIR`), `senko`, or `pyannote` with a Hugging Face token

## License

BSD-2-Clause (same as WhisperX)
