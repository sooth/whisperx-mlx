#include "whisperx_native.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

extern "C" void wx_free(void* ptr) {
    std::free(ptr);
}

extern "C" int wx_ctc_align(
    const float* emission,
    int T,
    int V,
    const int32_t* tokens,
    int J,
    int blank_id,
    int pipe_id,
    float blank_stay_penalty,
    int32_t* out_starts,
    int32_t* out_ends,
    float* out_scores
) {
    if (!emission || !tokens || !out_starts || !out_ends || !out_scores) {
        return 0;
    }
    if (T <= 0 || V <= 0 || J <= 0 || T < J) {
        return 0;
    }
    if (blank_id < 0 || blank_id >= V) {
        return 0;
    }

    // Check if any wildcard (-1) tokens exist; precompute per-frame max non-blank.
    bool has_wildcard = false;
    for (int j = 0; j < J; ++j) {
        if (tokens[j] < 0 || tokens[j] >= V) {
            has_wildcard = true;
            break;
        }
    }

    std::vector<float> max_non_blank;
    if (has_wildcard) {
        max_non_blank.resize(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            const float* row = emission + static_cast<size_t>(t) * static_cast<size_t>(V);
            float best = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                if (v != blank_id && row[v] > best) {
                    best = row[v];
                }
            }
            max_non_blank[static_cast<size_t>(t)] = best;
        }
    }

    auto emit_tok = [&](int t, int32_t tok) -> float {
        if (tok >= 0 && tok < V) {
            return emission[static_cast<size_t>(t) * static_cast<size_t>(V) + static_cast<size_t>(tok)];
        }
        return max_non_blank[static_cast<size_t>(t)];
    };

    const int S = J + 2; // 0 = <pre_blank>, 1..J = tokens[0..J-1], J+1 = <post_blank>
    const float NEG_INF = -std::numeric_limits<float>::infinity();

    std::vector<float> dp(static_cast<size_t>(S), NEG_INF);
    std::vector<float> next_dp(static_cast<size_t>(S), NEG_INF);
    std::vector<uint8_t> backptr(static_cast<size_t>(T) * static_cast<size_t>(S), 0);

    // Initialization at t = 0: can start in <pre_blank> or directly on tokens[0].
    dp[0] = emission[static_cast<size_t>(blank_id)];
    dp[1] = emit_tok(0, tokens[0]);

    for (int t = 1; t < T; ++t) {
        const float* row = emission + static_cast<size_t>(t) * static_cast<size_t>(V);
        const float b_emit = row[static_cast<size_t>(blank_id)];
        uint8_t* bp = backptr.data() + static_cast<size_t>(t) * static_cast<size_t>(S);

        // State 0: <pre_blank> stays in 0 with zero penalty.
        next_dp[0] = dp[0] + b_emit;
        bp[0] = 0;

        // States 1..J: tokens[0..J-1]
        const int max_s = std::min(J, t + 1);
        for (int s = 1; s <= max_s; ++s) {
            const int32_t tok = tokens[s - 1];
            const float c_emit = (tok >= 0 && tok < V) ? row[static_cast<size_t>(tok)] : max_non_blank[static_cast<size_t>(t)];
            const float stay_emit = (tok == pipe_id)
                ? std::max(c_emit, b_emit)
                : std::max(c_emit, b_emit - blank_stay_penalty);

            const float stay_score = dp[static_cast<size_t>(s)] + stay_emit;
            const float step_score = dp[static_cast<size_t>(s - 1)] + c_emit;

            if (step_score >= stay_score) {
                next_dp[static_cast<size_t>(s)] = step_score;
                bp[static_cast<size_t>(s)] = 1;
            } else {
                next_dp[static_cast<size_t>(s)] = stay_score;
                bp[static_cast<size_t>(s)] = 0;
            }
        }
        for (int s = max_s + 1; s <= J; ++s) {
            next_dp[static_cast<size_t>(s)] = NEG_INF;
            bp[static_cast<size_t>(s)] = 0;
        }

        // State J+1: <post_blank> absorbs trailing silence after tokens[J-1] with zero penalty.
        {
            const float stay_score = dp[static_cast<size_t>(J + 1)] + b_emit;
            const float step_score = dp[static_cast<size_t>(J)] + b_emit;
            if (step_score >= stay_score) {
                next_dp[static_cast<size_t>(J + 1)] = step_score;
                bp[static_cast<size_t>(J + 1)] = 1;
            } else {
                next_dp[static_cast<size_t>(J + 1)] = stay_score;
                bp[static_cast<size_t>(J + 1)] = 0;
            }
        }

        dp.swap(next_dp);
    }

    int s = (dp[static_cast<size_t>(J + 1)] > dp[static_cast<size_t>(J)]) ? (J + 1) : J;
    if (!std::isfinite(dp[static_cast<size_t>(s)])) {
        return 0;
    }

    std::vector<double> score_sum(static_cast<size_t>(J), 0.0);
    std::vector<int32_t> frame_cnt(static_cast<size_t>(J), 0);
    for (int j = 0; j < J; ++j) {
        out_starts[j] = T;
        out_ends[j] = 0;
    }

    for (int t = T - 1; t >= 0; --t) {
        const uint8_t step = (t > 0)
            ? backptr[static_cast<size_t>(t) * static_cast<size_t>(S) + static_cast<size_t>(s)]
            : 0;
        if (s >= 1 && s <= J) {
            const int j = s - 1;
            if (t < out_starts[j]) out_starts[j] = t;
            if (t + 1 > out_ends[j]) out_ends[j] = t + 1;

            const float* row = emission + static_cast<size_t>(t) * static_cast<size_t>(V);
            const int32_t tok = tokens[j];
            const float c_emit = (tok >= 0 && tok < V) ? row[static_cast<size_t>(tok)] : max_non_blank[static_cast<size_t>(t)];
            const float b_emit = row[static_cast<size_t>(blank_id)];
            const float frame_logp = (step == 1) ? c_emit : std::max(c_emit, b_emit);
            score_sum[static_cast<size_t>(j)] += std::exp(static_cast<double>(frame_logp));
            frame_cnt[static_cast<size_t>(j)] += 1;
        }
        if (t > 0 && step == 1) {
            s -= 1;
        }
    }

    for (int j = 0; j < J; ++j) {
        if (frame_cnt[static_cast<size_t>(j)] <= 0) {
            return 0;
        }
        out_scores[j] = static_cast<float>(
            score_sum[static_cast<size_t>(j)] / static_cast<double>(frame_cnt[static_cast<size_t>(j)])
        );
    }
    return 1;
}
