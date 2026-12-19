#include "whisperx_native.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace {

constexpr int kWinSamples = 512;
constexpr int kCtxSamples = 64;
constexpr int kFrameSamples = kCtxSamples + kWinSamples; // 576
constexpr int kReflectPad = 64;
constexpr int kPaddedSamples = kFrameSamples + kReflectPad; // 640
constexpr int kFilterLen = 256;
constexpr int kHopLen = 128;
constexpr int kStftSteps = 4; // (640 - 256) / 128 + 1
constexpr int kStftBins = 129;
constexpr int kStftOutCh = 258;
constexpr int kBlockFrames = 1024;

inline void add_bias_relu(float* buf, int rows, int cols, const float* bias) {
    for (int r = 0; r < rows; ++r) {
        float* row = buf + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            float v = row[c] + bias[c];
            row[c] = v > 0.0f ? v : 0.0f;
        }
    }
}

} // namespace

extern "C" int wx_silero_vad_probs(
    const float* audio_16k,
    size_t n_samples,
    const float* stft_basis,
    const float* conv0_w,
    const float* conv0_b,
    const float* conv1_w,
    const float* conv1_b,
    const float* conv2_w,
    const float* conv2_b,
    const float* conv3_w,
    const float* conv3_b,
    const float* lstm_w_ih,
    const float* lstm_w_hh,
    const float* lstm_b,
    const float* out_w,
    float out_b,
    float* out_probs
) {
    if (n_samples == 0) {
        return 1;
    }
    if (!audio_16k || !stft_basis || !conv0_w || !conv0_b || !conv1_w || !conv1_b ||
        !conv2_w || !conv2_b || !conv3_w || !conv3_b || !lstm_w_ih || !lstm_w_hh ||
        !lstm_b || !out_w || !out_probs) {
        return 0;
    }

    const size_t n_frames = (n_samples + static_cast<size_t>(kWinSamples) - 1) / static_cast<size_t>(kWinSamples);

    // Pre-permute Conv1d weights from PyTorch [O, I, K] to [O, K, I] for contiguous im2col GEMMs.
    std::vector<float> w0_oki(128 * 3 * 129);
    for (int o = 0; o < 128; ++o) {
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < 129; ++i) {
                w0_oki[(o * 3 + k) * 129 + i] = conv0_w[(o * 129 + i) * 3 + k];
            }
        }
    }

    std::vector<float> w1_oki(64 * 3 * 128);
    for (int o = 0; o < 64; ++o) {
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < 128; ++i) {
                w1_oki[(o * 3 + k) * 128 + i] = conv1_w[(o * 128 + i) * 3 + k];
            }
        }
    }

    // Conv2 (stride=2, pad=1 on L=2 -> L=1): output 0 reads [0, x0, x1], so only taps k=1,2 contribute.
    std::vector<float> w2_12(64 * 2 * 64);
    for (int o = 0; o < 64; ++o) {
        for (int k = 1; k < 3; ++k) {
            for (int i = 0; i < 64; ++i) {
                w2_12[(o * 2 + (k - 1)) * 64 + i] = conv2_w[(o * 64 + i) * 3 + k];
            }
        }
    }

    // Conv3 (stride=1, pad=1 on L=1 -> L=1): output 0 reads [0, x0, 0], so only center tap k=1 contributes.
    std::vector<float> w3_c(128 * 64);
    for (int o = 0; o < 128; ++o) {
        for (int i = 0; i < 64; ++i) {
            w3_c[o * 64 + i] = conv3_w[(o * 64 + i) * 3 + 1];
        }
    }

    const size_t max_b = std::min<size_t>(static_cast<size_t>(kBlockFrames), n_frames);
    std::vector<float> stft_in(max_b * kStftSteps * kFilterLen);
    std::vector<float> stft_out(max_b * kStftSteps * kStftOutCh);
    std::vector<float> mag(max_b * kStftSteps * kStftBins);
    std::vector<float> col0(max_b * kStftSteps * (3 * 129));
    std::vector<float> h0(max_b * kStftSteps * 128);
    std::vector<float> col1(max_b * 2 * (3 * 128));
    std::vector<float> h1(max_b * 2 * 64);
    std::vector<float> h2(max_b * 64);
    std::vector<float> h3(max_b * 128);
    std::vector<float> gates(max_b * 512);

    float h_state[128] = {0.0f};
    float c_state[128] = {0.0f};
    float frame[kPaddedSamples];

    for (size_t base = 0; base < n_frames; base += static_cast<size_t>(kBlockFrames)) {
        const int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(kBlockFrames), n_frames - base));

        // 1. Construct framed + right-reflect-padded STFT input windows [4*B, 256].
        for (int b = 0; b < B; ++b) {
            const size_t global_n = base + static_cast<size_t>(b);
            const size_t start = global_n * static_cast<size_t>(kWinSamples);

            if (global_n == 0) {
                std::memset(frame, 0, static_cast<size_t>(kCtxSamples) * sizeof(float));
            } else {
                std::memcpy(frame, audio_16k + (start - static_cast<size_t>(kCtxSamples)),
                            static_cast<size_t>(kCtxSamples) * sizeof(float));
            }

            const size_t avail = std::min<size_t>(static_cast<size_t>(kWinSamples), n_samples - start);
            std::memcpy(frame + kCtxSamples, audio_16k + start, avail * sizeof(float));
            if (avail < static_cast<size_t>(kWinSamples)) {
                std::memset(frame + kCtxSamples + avail, 0,
                            (static_cast<size_t>(kWinSamples) - avail) * sizeof(float));
            }

            // PyTorch F.pad(..., [0, 64], "reflect"): does not duplicate boundary element frame[575].
            for (int k = 0; k < kReflectPad; ++k) {
                frame[kFrameSamples + k] = frame[kFrameSamples - 2 - k];
            }

            for (int s = 0; s < kStftSteps; ++s) {
                std::memcpy(stft_in.data() + static_cast<size_t>(b * kStftSteps + s) * kFilterLen,
                            frame + s * kHopLen,
                            static_cast<size_t>(kFilterLen) * sizeof(float));
            }
        }

        // 2. STFT magnitude [4*B, 129].
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            4 * B, kStftOutCh, kFilterLen,
            1.0f, stft_in.data(), kFilterLen,
            stft_basis, kFilterLen,
            0.0f, stft_out.data(), kStftOutCh
        );

        const int total_stft_rows = 4 * B;
        for (int r = 0; r < total_stft_rows; ++r) {
            const float* src = stft_out.data() + static_cast<size_t>(r) * kStftOutCh;
            float* dst = mag.data() + static_cast<size_t>(r) * kStftBins;
            for (int m = 0; m < kStftBins; ++m) {
                const float re = src[m];
                const float im = src[kStftBins + m];
                dst[m] = std::sqrt(re * re + im * im);
            }
        }

        // 3. Encoder Conv0 (129 -> 128, k=3, s=1, pad=1, L=4 -> L=4) + ReLU.
        for (int b = 0; b < B; ++b) {
            const float* base_mag = mag.data() + static_cast<size_t>(b * 4) * kStftBins;
            for (int t = 0; t < 4; ++t) {
                float* dst = col0.data() + static_cast<size_t>(b * 4 + t) * (3 * kStftBins);
                if (t == 0) {
                    std::memset(dst, 0, static_cast<size_t>(kStftBins) * sizeof(float));
                } else {
                    std::memcpy(dst, base_mag + static_cast<size_t>(t - 1) * kStftBins,
                                static_cast<size_t>(kStftBins) * sizeof(float));
                }
                std::memcpy(dst + kStftBins, base_mag + static_cast<size_t>(t) * kStftBins,
                            static_cast<size_t>(kStftBins) * sizeof(float));
                if (t == 3) {
                    std::memset(dst + 2 * kStftBins, 0, static_cast<size_t>(kStftBins) * sizeof(float));
                } else {
                    std::memcpy(dst + 2 * kStftBins, base_mag + static_cast<size_t>(t + 1) * kStftBins,
                                static_cast<size_t>(kStftBins) * sizeof(float));
                }
            }
        }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            4 * B, 128, 3 * kStftBins,
            1.0f, col0.data(), 3 * kStftBins,
            w0_oki.data(), 3 * kStftBins,
            0.0f, h0.data(), 128
        );
        add_bias_relu(h0.data(), 4 * B, 128, conv0_b);

        // 4. Encoder Conv1 (128 -> 64, k=3, s=2, pad=1, L=4 -> L=2 at t_in=0,2) + ReLU.
        for (int b = 0; b < B; ++b) {
            const float* src = h0.data() + static_cast<size_t>(b * 4) * 128;
            float* r0 = col1.data() + static_cast<size_t>(b * 2) * (3 * 128);
            std::memset(r0, 0, 128 * sizeof(float));
            std::memcpy(r0 + 128, src, 256 * sizeof(float)); // t=0, t=1

            float* r1 = col1.data() + static_cast<size_t>(b * 2 + 1) * (3 * 128);
            std::memcpy(r1, src + 128, 384 * sizeof(float)); // t=1, t=2, t=3
        }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            2 * B, 64, 3 * 128,
            1.0f, col1.data(), 3 * 128,
            w1_oki.data(), 3 * 128,
            0.0f, h1.data(), 64
        );
        add_bias_relu(h1.data(), 2 * B, 64, conv1_b);

        // 5. Encoder Conv2 (64 -> 64, k=3, s=2, pad=1, L=2 -> L=1) + ReLU.
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            B, 64, 128,
            1.0f, h1.data(), 128,
            w2_12.data(), 128,
            0.0f, h2.data(), 64
        );
        add_bias_relu(h2.data(), B, 64, conv2_b);

        // 6. Encoder Conv3 (64 -> 128, k=3, s=1, pad=1, L=1 -> L=1) + ReLU.
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            B, 128, 64,
            1.0f, h2.data(), 64,
            w3_c.data(), 64,
            0.0f, h3.data(), 128
        );
        add_bias_relu(h3.data(), B, 128, conv3_b);

        // 7. Batched LSTM input projection gates[B, 512] = h3 @ W_ih^T + (b_ih + b_hh).
        for (int b = 0; b < B; ++b) {
            std::memcpy(gates.data() + static_cast<size_t>(b) * 512, lstm_b, 512 * sizeof(float));
        }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            B, 512, 128,
            1.0f, h3.data(), 128,
            lstm_w_ih, 128,
            1.0f, gates.data(), 512
        );

        // 8. Sequential LSTMCell(128, 128) + ReLU + 1x1 output conv + sigmoid.
        for (int b = 0; b < B; ++b) {
            float* g = gates.data() + static_cast<size_t>(b) * 512;
            cblas_sgemv(
                CblasRowMajor, CblasNoTrans,
                512, 128,
                1.0f, lstm_w_hh, 128,
                h_state, 1,
                1.0f, g, 1
            );

            float acc = out_b;
            for (int d = 0; d < 128; ++d) {
                const float ig = 1.0f / (1.0f + std::exp(-g[d]));
                const float fg = 1.0f / (1.0f + std::exp(-g[128 + d]));
                const float gg = std::tanh(g[256 + d]);
                const float og = 1.0f / (1.0f + std::exp(-g[384 + d]));
                const float cd = fg * c_state[d] + ig * gg;
                c_state[d] = cd;
                const float hd = og * std::tanh(cd);
                h_state[d] = hd;
                if (hd > 0.0f) {
                    acc += hd * out_w[d];
                }
            }
            out_probs[base + static_cast<size_t>(b)] = 1.0f / (1.0f + std::exp(-acc));
        }
    }

    return 1;
}
