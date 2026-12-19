#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Free heap buffers allocated by wx_* functions.
void wx_free(void* ptr);

// Exact O(T * (J + 2)) Viterbi CTC forced aligner with explicit <pre_blank>
// and <post_blank> boundary states and intra-word blank stay penalty.
// Returns 1 on success, 0 on unalignable input.
int wx_ctc_align(
    const float* emission,    // row-major [T, V] log-probabilities
    int T,
    int V,
    const int32_t* tokens,    // [J], -1 = wildcard
    int J,
    int blank_id,
    int pipe_id,              // token id of '|', or -1 if none
    float blank_stay_penalty, // e.g. 0.35f
    int32_t* out_starts,      // [J] inclusive start frame
    int32_t* out_ends,        // [J] exclusive end frame
    float* out_scores         // [J] mean probability over character frames
);

// Decode audio file to 16kHz (or target_sr) mono float32 using macOS CoreAudio
// ExtAudioFile. Returns 1 on success, 0 if format is unsupported (caller falls
// back to ffmpeg). Caller frees *out_samples via wx_free().
int wx_load_audio_mono(
    const char* path,
    int target_sr,
    float** out_samples,
    size_t* out_len
);

// Apply exact Kaldi/pyannote xvector-transform + PLDA projection (matching
// PldaRho.mlmodelc). Computes both X (features, [N, 128]) and rho = X * sqrt(psi)
// ([N, 128]). Either out_features or out_rho may be NULL.
int wx_plda_transform(
    const float* embeddings,  // [N, 256]
    int N,
    const float* mean1,       // [256]
    const float* lda,         // [256, 128] row-major
    const float* mean2,       // [128]
    const float* mu,          // [128]
    const float* tr,          // [128, 128] row-major
    const float* psi,         // [128]
    float* out_features,      // [N, 128] optional
    float* out_rho            // [N, 128] optional
);

// Run centroid-linkage AHC + Landini/pyannote VBx + distinct minor-speaker
// cluster preservation.
// out_labels: [N] integer cluster IDs in [0, *out_num_speakers - 1]
// out_centroids: [N * 256] buffer; first (*out_num_speakers) * 256 floats filled
// with L2-normalized 256-d speaker centroids.
// Returns 1 on success, 0 on error.
int wx_vbx_cluster(
    const float* embeddings,  // [N, 256] raw WeSpeaker embeddings
    int N,
    const float* mean1,       // [256]
    const float* lda,         // [256, 128]
    const float* mean2,       // [128]
    const float* mu,          // [128]
    const float* tr,          // [128, 128]
    const float* psi,         // [128]
    float ahc_threshold,      // e.g. 0.6f
    float fa,                 // e.g. 0.07f
    float fb,                 // e.g. 0.8f
    int min_speakers,         // <= 0 for unconstrained
    int max_speakers,         // <= 0 for unconstrained
    float distinct_cos_floor, // e.g. 0.42f; <= 0 disables cameo preservation
    int min_cameo_windows,    // e.g. 3
    int32_t* out_labels,      // [N]
    float* out_centroids,     // [N * 256]
    int32_t* out_num_speakers
);

// Opaque handle for compiled CoreML community-1 speaker diarization models.
typedef struct WxDiarizer WxDiarizer;

// Load Segmentation.mlmodelc (ANE), FBank.mlmodelc (CPU), Embedding.mlmodelc (ANE),
// xvector-transform.json, and plda-parameters.json from model_dir.
// Returns NULL on failure (error message written to err_buf if provided).
WxDiarizer* wx_diarizer_create(
    const char* model_dir,
    char* err_buf,
    size_t err_buf_len
);

void wx_diarizer_destroy(WxDiarizer* handle);

// Run full CoreML ANE diarization on 16kHz mono float32 audio.
// Allocates *out_starts, *out_ends, *out_speakers (length *out_count);
// caller frees each with wx_free().
// Returns 1 on success, 0 on failure.
int wx_diarizer_run(
    WxDiarizer* handle,
    const float* audio_16k,
    size_t n_samples,
    int min_speakers,
    int max_speakers,
    float ahc_threshold,
    float fa,
    float fb,
    float distinct_cos_floor,
    int min_cameo_windows,
    float step_seconds,       // e.g. 1.0f
    float** out_starts,
    float** out_ends,
    int32_t** out_speakers,
    size_t* out_count,
    char* err_buf,
    size_t err_buf_len
);

// Helper for unit testing: run PldaRho.mlmodelc on [N, 256] embeddings (if present
// in model_dir) so tests can verify wx_plda_transform matches CoreML bit-for-bit.
int wx_diarizer_run_plda_coreml(
    WxDiarizer* handle,
    const float* embeddings,
    int N,
    float* out_rho,
    char* err_buf,
    size_t err_buf_len
);

// Compute per-512-sample speech probabilities matching snakers4/silero-vad (16 kHz)
// bit-for-bit using batched Accelerate BLAS Conv1d + L1-resident LSTMCell.
// out_probs must have length ceil(n_samples / 512) (for n_samples > 0).
// Returns 1 on success, 0 on invalid arguments.
int wx_silero_vad_probs(
    const float* audio_16k,
    size_t n_samples,
    const float* stft_basis,  // [258, 256]
    const float* conv0_w,     // [128, 129, 3] PyTorch O,I,K layout
    const float* conv0_b,     // [128]
    const float* conv1_w,     // [64, 128, 3]
    const float* conv1_b,     // [64]
    const float* conv2_w,     // [64, 64, 3]
    const float* conv2_b,     // [64]
    const float* conv3_w,     // [128, 64, 3]
    const float* conv3_b,     // [128]
    const float* lstm_w_ih,   // [512, 128]
    const float* lstm_w_hh,   // [512, 128]
    const float* lstm_b,      // [512] = bias_ih + bias_hh
    const float* out_w,       // [128]
    float out_b,
    float* out_probs          // [N_frames] where N_frames = (n_samples + 511) / 512
);

#ifdef __cplusplus
}
#endif
