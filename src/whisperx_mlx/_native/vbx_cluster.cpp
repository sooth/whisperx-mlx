#include "whisperx_native.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

constexpr int kEmbDim = 256;
constexpr int kPldaDim = 128;

inline void l2_normalize_inplace(float* v, int dim, float scale = 1.0f, float eps = 1e-12f) {
    float norm_sq = 0.0f;
    vDSP_svesq(v, 1, &norm_sq, static_cast<vDSP_Length>(dim));
    float norm = std::sqrt(std::max(norm_sq, eps));
    float factor = scale / norm;
    vDSP_vsmul(v, 1, &factor, v, 1, static_cast<vDSP_Length>(dim));
}

// Centroid-linkage Agglomerative Hierarchical Clustering on L2-normalized 256-d
// embeddings (matches scipy.cluster.hierarchy.linkage(metric="euclidean",
// method="centroid") used by pyannote.audio VBxClustering).
std::vector<int32_t> run_ahc_centroid(
    const float* norm_emb, // [N, 256] L2-normalized
    int N,
    float threshold
) {
    std::vector<int32_t> labels(static_cast<size_t>(N), 0);
    if (N <= 1) {
        return labels;
    }

    const float thresh_sq = threshold * threshold;
    struct Cluster {
        std::vector<int> members;
        std::vector<float> sum_vec;
        std::vector<float> centroid;
        bool active = true;
    };

    std::vector<Cluster> clusters(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        auto& c = clusters[static_cast<size_t>(i)];
        c.members.push_back(i);
        c.sum_vec.assign(norm_emb + static_cast<size_t>(i) * kEmbDim,
                         norm_emb + static_cast<size_t>(i + 1) * kEmbDim);
        c.centroid = c.sum_vec;
    }

    // Precompute upper-triangular squared Euclidean distances between active clusters.
    // N is typically 150-1200 for a 20m-60m recording; O(N^2) matrix is ~0.5-5 MB.
    std::vector<float> dist_sq(static_cast<size_t>(N) * static_cast<size_t>(N),
                               std::numeric_limits<float>::infinity());
    auto sq_dist = [](const float* a, const float* b) -> float {
        float acc = 0.0f;
        vDSP_distancesq(a, 1, b, 1, &acc, static_cast<vDSP_Length>(kEmbDim));
        return acc;
    };

    // Initial pairwise distances via BLAS GEMM: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    // Since norm_emb rows are unit-norm, ||a - b||^2 = max(0, 2 - 2 a.b).
    {
        std::vector<float> gram(static_cast<size_t>(N) * static_cast<size_t>(N), 0.0f);
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            N, N, kEmbDim,
            1.0f, norm_emb, kEmbDim,
            norm_emb, kEmbDim,
            0.0f, gram.data(), N
        );
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                float d2 = std::max(0.0f, 2.0f - 2.0f * gram[static_cast<size_t>(i) * N + j]);
                dist_sq[static_cast<size_t>(i) * N + j] = d2;
                dist_sq[static_cast<size_t>(j) * N + i] = d2;
            }
        }
    }

    // Track nearest active neighbor for each cluster so finding global min is O(N).
    std::vector<int> nn_idx(static_cast<size_t>(N), -1);
    std::vector<float> nn_dist(static_cast<size_t>(N), std::numeric_limits<float>::infinity());
    auto refresh_nn = [&](int i) {
        int best_j = -1;
        float best_d = std::numeric_limits<float>::infinity();
        const float* row = dist_sq.data() + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            if (j != i && clusters[static_cast<size_t>(j)].active) {
                if (row[j] < best_d) {
                    best_d = row[j];
                    best_j = j;
                }
            }
        }
        nn_idx[static_cast<size_t>(i)] = best_j;
        nn_dist[static_cast<size_t>(i)] = best_d;
    };

    for (int i = 0; i < N; ++i) {
        refresh_nn(i);
    }

    int active_count = N;
    while (active_count > 1) {
        int best_a = -1;
        int best_b = -1;
        float best_d = std::numeric_limits<float>::infinity();
        for (int i = 0; i < N; ++i) {
            if (clusters[static_cast<size_t>(i)].active && nn_dist[static_cast<size_t>(i)] < best_d) {
                best_d = nn_dist[static_cast<size_t>(i)];
                best_a = i;
                best_b = nn_idx[static_cast<size_t>(i)];
            }
        }
        if (best_a < 0 || best_b < 0 || best_d > thresh_sq) {
            break;
        }

        // Merge best_b into best_a
        auto& ca = clusters[static_cast<size_t>(best_a)];
        auto& cb = clusters[static_cast<size_t>(best_b)];
        ca.members.insert(ca.members.end(), cb.members.begin(), cb.members.end());
        cb.members.clear();
        cb.active = false;
        active_count -= 1;

        vDSP_vadd(ca.sum_vec.data(), 1, cb.sum_vec.data(), 1, ca.sum_vec.data(), 1,
                  static_cast<vDSP_Length>(kEmbDim));
        float inv_sz = 1.0f / static_cast<float>(ca.members.size());
        vDSP_vsmul(ca.sum_vec.data(), 1, &inv_sz, ca.centroid.data(), 1,
                   static_cast<vDSP_Length>(kEmbDim));

        // Update distances from best_a to all other active clusters
        for (int j = 0; j < N; ++j) {
            if (j == best_a || !clusters[static_cast<size_t>(j)].active) {
                continue;
            }
            float d2 = sq_dist(ca.centroid.data(), clusters[static_cast<size_t>(j)].centroid.data());
            dist_sq[static_cast<size_t>(best_a) * N + j] = d2;
            dist_sq[static_cast<size_t>(j) * N + best_a] = d2;

            if (nn_idx[static_cast<size_t>(j)] == best_a || nn_idx[static_cast<size_t>(j)] == best_b) {
                refresh_nn(j);
            } else if (d2 < nn_dist[static_cast<size_t>(j)]) {
                nn_dist[static_cast<size_t>(j)] = d2;
                nn_idx[static_cast<size_t>(j)] = best_a;
            }
        }
        refresh_nn(best_a);
    }

    int32_t next_id = 0;
    for (int i = 0; i < N; ++i) {
        if (!clusters[static_cast<size_t>(i)].active) continue;
        for (int m : clusters[static_cast<size_t>(i)].members) {
            labels[static_cast<size_t>(m)] = next_id;
        }
        next_id += 1;
    }
    return labels;
}

} // namespace

extern "C" int wx_plda_transform(
    const float* embeddings,
    int N,
    const float* mean1,
    const float* lda,
    const float* mean2,
    const float* mu,
    const float* tr,
    const float* psi,
    float* out_features,
    float* out_rho
) {
    if (!embeddings || N <= 0 || !mean1 || !lda || !mean2 || !mu || !tr || !psi) {
        return 0;
    }

    // Matches PldaRho.mlmodelc/model.mil bit-for-bit:
    // 1. x1 = embeddings - mean1
    // 2. u1 = (x1 / sqrt(max(||x1||^2, 1e-12))) * 16.0  (sqrt(256))
    // 3. projected = u1 @ lda   (lda is [256, 128] row-major)
    // 4. x2 = projected - mean2
    // 5. u2 = (x2 / sqrt(max(||x2||^2, 1e-12))) * sqrt(128)
    // 6. c  = u2 - mu
    // 7. features = c @ tr^T    (tr is [128, 128] row-major)
    // 8. rho = features * sqrt(psi)
    const float scale1 = std::sqrt(static_cast<float>(kEmbDim));  // 16.0f
    const float scale2 = std::sqrt(static_cast<float>(kPldaDim)); // 11.3137085f
    const float eps = 1e-12f;

    std::vector<float> u1(static_cast<size_t>(N) * kEmbDim);
    for (int n = 0; n < N; ++n) {
        const float* src = embeddings + static_cast<size_t>(n) * kEmbDim;
        float* dst = u1.data() + static_cast<size_t>(n) * kEmbDim;
        for (int d = 0; d < kEmbDim; ++d) {
            dst[d] = src[d] - mean1[d];
        }
        l2_normalize_inplace(dst, kEmbDim, scale1, eps);
    }

    std::vector<float> projected(static_cast<size_t>(N) * kPldaDim, 0.0f);
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        N, kPldaDim, kEmbDim,
        1.0f, u1.data(), kEmbDim,
        lda, kPldaDim,
        0.0f, projected.data(), kPldaDim
    );

    for (int n = 0; n < N; ++n) {
        float* row = projected.data() + static_cast<size_t>(n) * kPldaDim;
        for (int d = 0; d < kPldaDim; ++d) {
            row[d] -= mean2[d];
        }
        l2_normalize_inplace(row, kPldaDim, scale2, eps);
        for (int d = 0; d < kPldaDim; ++d) {
            row[d] -= mu[d];
        }
    }

    std::vector<float> feat_buf;
    float* features = out_features;
    if (!features) {
        feat_buf.resize(static_cast<size_t>(N) * kPldaDim);
        features = feat_buf.data();
    }

    // linear(weight=tr, x=c) -> c @ tr^T
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        N, kPldaDim, kPldaDim,
        1.0f, projected.data(), kPldaDim,
        tr, kPldaDim,
        0.0f, features, kPldaDim
    );

    if (out_rho) {
        std::vector<float> sqrt_psi(kPldaDim);
        for (int d = 0; d < kPldaDim; ++d) {
            sqrt_psi[static_cast<size_t>(d)] = std::sqrt(std::max(psi[d], 0.0f));
        }
        for (int n = 0; n < N; ++n) {
            const float* frow = features + static_cast<size_t>(n) * kPldaDim;
            float* rrow = out_rho + static_cast<size_t>(n) * kPldaDim;
            vDSP_vmul(frow, 1, sqrt_psi.data(), 1, rrow, 1, static_cast<vDSP_Length>(kPldaDim));
        }
    }

    return 1;
}

extern "C" int wx_vbx_cluster(
    const float* embeddings,
    int N,
    const float* mean1,
    const float* lda,
    const float* mean2,
    const float* mu,
    const float* tr,
    const float* psi,
    float ahc_threshold,
    float fa,
    float fb,
    int min_speakers,
    int max_speakers,
    float distinct_cos_floor,
    int min_cameo_windows,
    int32_t* out_labels,
    float* out_centroids,
    int32_t* out_num_speakers
) {
    if (!embeddings || N <= 0 || !out_labels || !out_centroids || !out_num_speakers) {
        return 0;
    }

    // 1. L2-normalize 256-d embeddings for cosine similarity and AHC.
    std::vector<float> norm_emb(static_cast<size_t>(N) * kEmbDim);
    for (int n = 0; n < N; ++n) {
        float* dst = norm_emb.data() + static_cast<size_t>(n) * kEmbDim;
        std::memcpy(dst, embeddings + static_cast<size_t>(n) * kEmbDim, kEmbDim * sizeof(float));
        l2_normalize_inplace(dst, kEmbDim, 1.0f, 1e-12f);
    }

    if (N == 1) {
        out_labels[0] = 0;
        std::memcpy(out_centroids, norm_emb.data(), kEmbDim * sizeof(float));
        *out_num_speakers = 1;
        return 1;
    }

    // 2. AHC initialization (centroid linkage on Euclidean distance of unit vectors).
    std::vector<int32_t> ahc_labels = run_ahc_centroid(norm_emb.data(), N, ahc_threshold);
    int K = 0;
    for (int32_t lbl : ahc_labels) {
        K = std::max(K, static_cast<int>(lbl) + 1);
    }
    if (K <= 1 && min_speakers <= 1) {
        std::fill(out_labels, out_labels + N, 0);
        std::vector<float> c(kEmbDim, 0.0f);
        for (int n = 0; n < N; ++n) {
            vDSP_vadd(c.data(), 1, norm_emb.data() + static_cast<size_t>(n) * kEmbDim, 1,
                      c.data(), 1, static_cast<vDSP_Length>(kEmbDim));
        }
        l2_normalize_inplace(c.data(), kEmbDim);
        std::memcpy(out_centroids, c.data(), kEmbDim * sizeof(float));
        *out_num_speakers = 1;
        return 1;
    }

    // 3. Transform to PLDA space (features X and rho = X * sqrt(Phi)).
    std::vector<float> features(static_cast<size_t>(N) * kPldaDim);
    std::vector<float> rho(static_cast<size_t>(N) * kPldaDim);
    if (!wx_plda_transform(embeddings, N, mean1, lda, mean2, mu, tr, psi,
                           features.data(), rho.data())) {
        return 0;
    }

    // Precompute G[n] = -0.5 * (sum_d X[n, d]^2 + D * log(2*pi))
    const double d_log_2pi = static_cast<double>(kPldaDim) * std::log(2.0 * M_PI);
    std::vector<double> G(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) {
        float norm_sq = 0.0f;
        vDSP_svesq(features.data() + static_cast<size_t>(n) * kPldaDim, 1,
                   &norm_sq, static_cast<vDSP_Length>(kPldaDim));
        G[static_cast<size_t>(n)] = -0.5 * (static_cast<double>(norm_sq) + d_log_2pi);
    }

    // 4. Variational Bayes (BUT / pyannote VBx with loopP = 0.0, init_smoothing = 7.0).
    const double init_smoothing = 7.0;
    std::vector<float> gamma(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
    {
        const double exp_s = std::exp(init_smoothing);
        const double denom = exp_s + static_cast<double>(K - 1);
        const float p_hi = static_cast<float>(exp_s / denom);
        const float p_lo = static_cast<float>(1.0 / denom);
        for (int n = 0; n < N; ++n) {
            float* row = gamma.data() + static_cast<size_t>(n) * K;
            std::fill(row, row + K, p_lo);
            row[ahc_labels[static_cast<size_t>(n)]] = p_hi;
        }
    }

    std::vector<double> pi(static_cast<size_t>(K), 1.0 / static_cast<double>(K));
    std::vector<float> gamma_rho(static_cast<size_t>(K) * kPldaDim);
    std::vector<float> alpha(static_cast<size_t>(K) * kPldaDim);
    std::vector<double> invL(static_cast<size_t>(K) * kPldaDim);
    std::vector<float> rho_alpha_t(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<double> speaker_c(static_cast<size_t>(K));

    const double fa_d = static_cast<double>(fa);
    const double fb_d = static_cast<double>(fb);
    const double ratio = fa_d / std::max(fb_d, 1e-9);
    double prev_elbo = -std::numeric_limits<double>::infinity();

    for (int iter = 0; iter < 20; ++iter) {
        // N_k = sum_n gamma[n, k]
        std::vector<double> Nk(static_cast<size_t>(K), 0.0);
        for (int n = 0; n < N; ++n) {
            const float* grow = gamma.data() + static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) {
                Nk[static_cast<size_t>(k)] += static_cast<double>(grow[k]);
            }
        }

        // gamma_rho = gamma^T @ rho   ([K, N] @ [N, 128] -> [K, 128])
        cblas_sgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans,
            K, kPldaDim, N,
            1.0f, gamma.data(), K,
            rho.data(), kPldaDim,
            0.0f, gamma_rho.data(), kPldaDim
        );

        double kl_term = 0.0;
        for (int k = 0; k < K; ++k) {
            double c_acc = 0.0;
            for (int d = 0; d < kPldaDim; ++d) {
                const double phi_d = static_cast<double>(psi[d]);
                const double il = 1.0 / (1.0 + ratio * Nk[static_cast<size_t>(k)] * phi_d);
                const double a = ratio * il * static_cast<double>(gamma_rho[static_cast<size_t>(k) * kPldaDim + d]);
                invL[static_cast<size_t>(k) * kPldaDim + d] = il;
                alpha[static_cast<size_t>(k) * kPldaDim + d] = static_cast<float>(a);
                c_acc += phi_d * (il + a * a);
                kl_term += std::log(il) - il - a * a + 1.0;
            }
            speaker_c[static_cast<size_t>(k)] = -0.5 * c_acc;
        }

        // rho_alpha_t = rho @ alpha^T   ([N, 128] @ [128, K] -> [N, K])
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            N, K, kPldaDim,
            1.0f, rho.data(), kPldaDim,
            alpha.data(), kPldaDim,
            0.0f, rho_alpha_t.data(), K
        );

        std::vector<double> log_pi(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            log_pi[static_cast<size_t>(k)] = (pi[static_cast<size_t>(k)] > 1e-12)
                ? std::log(pi[static_cast<size_t>(k)])
                : -1e30;
        }

        double lse_sum = 0.0;
        std::vector<double> new_pi(static_cast<size_t>(K), 0.0);
        for (int n = 0; n < N; ++n) {
            const float* dot_row = rho_alpha_t.data() + static_cast<size_t>(n) * K;
            float* grow = gamma.data() + static_cast<size_t>(n) * K;
            double max_lp = -std::numeric_limits<double>::infinity();
            std::vector<double> lp(static_cast<size_t>(K));
            for (int k = 0; k < K; ++k) {
                double v = fa_d * (static_cast<double>(dot_row[k]) + speaker_c[static_cast<size_t>(k)] + G[static_cast<size_t>(n)])
                           + log_pi[static_cast<size_t>(k)];
                lp[static_cast<size_t>(k)] = v;
                if (v > max_lp) max_lp = v;
            }
            double sum_exp = 0.0;
            for (int k = 0; k < K; ++k) {
                double e = (lp[static_cast<size_t>(k)] > -1e20) ? std::exp(lp[static_cast<size_t>(k)] - max_lp) : 0.0;
                lp[static_cast<size_t>(k)] = e;
                sum_exp += e;
            }
            const double lse = max_lp + std::log(std::max(sum_exp, 1e-30));
            lse_sum += lse;
            const double inv_s = 1.0 / std::max(sum_exp, 1e-30);
            for (int k = 0; k < K; ++k) {
                double g = lp[static_cast<size_t>(k)] * inv_s;
                grow[k] = static_cast<float>(g);
                new_pi[static_cast<size_t>(k)] += g;
            }
        }

        double pi_sum = 0.0;
        for (int k = 0; k < K; ++k) {
            new_pi[static_cast<size_t>(k)] /= static_cast<double>(N);
            if (new_pi[static_cast<size_t>(k)] < 1e-7) {
                new_pi[static_cast<size_t>(k)] = 0.0;
            }
            pi_sum += new_pi[static_cast<size_t>(k)];
        }
        if (pi_sum > 0.0) {
            for (int k = 0; k < K; ++k) {
                pi[static_cast<size_t>(k)] = new_pi[static_cast<size_t>(k)] / pi_sum;
            }
        }

        const double elbo = lse_sum + 0.5 * fb_d * kl_term;
        if (iter > 0 && std::abs(elbo - prev_elbo) < 1e-4) {
            break;
        }
        prev_elbo = elbo;
    }

    // 5. Extract surviving VBx clusters & compute weighted L2-normalized 256-d centroids.
    std::vector<int> active_k;
    for (int k = 0; k < K; ++k) {
        if (pi[static_cast<size_t>(k)] > 1e-4) {
            active_k.push_back(k);
        }
    }
    if (active_k.empty()) {
        int best_k = static_cast<int>(std::max_element(pi.begin(), pi.end()) - pi.begin());
        active_k.push_back(best_k);
    }

    // Hard-assign points to surviving VBx clusters via max gamma, keeping only
    // clusters that actually own >= 1 embedding (or weight >= 0.5).
    std::vector<std::vector<float>> centroids;
    std::vector<int> cluster_counts;
    {
        std::vector<int> k_to_m(static_cast<size_t>(K), -1);
        for (int idx = 0; idx < static_cast<int>(active_k.size()); ++idx) {
            k_to_m[static_cast<size_t>(active_k[static_cast<size_t>(idx)])] = idx;
        }
        const int M0 = static_cast<int>(active_k.size());
        std::vector<std::vector<float>> sums(static_cast<size_t>(M0), std::vector<float>(kEmbDim, 0.0f));
        std::vector<int> counts(static_cast<size_t>(M0), 0);
        for (int n = 0; n < N; ++n) {
            const float* grow = gamma.data() + static_cast<size_t>(n) * K;
            int best_m = 0;
            float best_g = -1.0f;
            for (int m = 0; m < M0; ++m) {
                float g = grow[active_k[static_cast<size_t>(m)]];
                if (g > best_g) {
                    best_g = g;
                    best_m = m;
                }
            }
            counts[static_cast<size_t>(best_m)] += 1;
            const float* e = norm_emb.data() + static_cast<size_t>(n) * kEmbDim;
            for (int d = 0; d < kEmbDim; ++d) {
                sums[static_cast<size_t>(best_m)][static_cast<size_t>(d)] += e[d];
            }
        }
        for (int m = 0; m < M0; ++m) {
            if (counts[static_cast<size_t>(m)] > 0) {
                l2_normalize_inplace(sums[static_cast<size_t>(m)].data(), kEmbDim);
                centroids.push_back(std::move(sums[static_cast<size_t>(m)]));
                cluster_counts.push_back(counts[static_cast<size_t>(m)]);
            }
        }
    }

    auto dot256 = [](const float* a, const float* b) -> float {
        float res = 0.0f;
        vDSP_dotpr(a, 1, b, 1, &res, static_cast<vDSP_Length>(kEmbDim));
        return res;
    };

    // 6. Distinct minor-speaker preservation:
    // If VBx pruned/absorbed a coherent AHC cluster (e.g. a 3-10s cameo character
    // or robotic voice like Kemo or Computer) whose centroid has low cosine similarity
    // to EVERY surviving VBx main cluster (< distinct_cos_floor), promote it back
    // as its own cluster rather than force-merging it into an unrelated main speaker.
    if (distinct_cos_floor > 0.0f && min_cameo_windows > 0) {
        std::vector<std::vector<int>> ahc_members(static_cast<size_t>(K));
        for (int n = 0; n < N; ++n) {
            ahc_members[static_cast<size_t>(ahc_labels[static_cast<size_t>(n)])].push_back(n);
        }

        // Order candidate AHC clusters by size descending so strongest cameos go first.
        std::vector<int> cand_ids(static_cast<size_t>(K));
        std::iota(cand_ids.begin(), cand_ids.end(), 0);
        std::sort(cand_ids.begin(), cand_ids.end(), [&](int a, int b) {
            return ahc_members[static_cast<size_t>(a)].size() > ahc_members[static_cast<size_t>(b)].size();
        });

        for (int cid : cand_ids) {
            if (max_speakers > 0 && static_cast<int>(centroids.size()) >= max_speakers) {
                break;
            }
            const auto& members = ahc_members[static_cast<size_t>(cid)];
            if (static_cast<int>(members.size()) < min_cameo_windows) {
                continue;
            }
            std::vector<float> c_cand(kEmbDim, 0.0f);
            for (int idx : members) {
                const float* e = norm_emb.data() + static_cast<size_t>(idx) * kEmbDim;
                for (int d = 0; d < kEmbDim; ++d) {
                    c_cand[static_cast<size_t>(d)] += e[d];
                }
            }
            l2_normalize_inplace(c_cand.data(), kEmbDim);

            // Check internal coherence of this candidate cameo cluster
            float mean_intra_cos = 0.0f;
            for (int idx : members) {
                mean_intra_cos += dot256(c_cand.data(), norm_emb.data() + static_cast<size_t>(idx) * kEmbDim);
            }
            mean_intra_cos /= static_cast<float>(members.size());
            if (mean_intra_cos < 0.62f) {
                continue;
            }

            // Check maximum cosine similarity to all existing centroids
            float max_sim = -1.0f;
            for (const auto& c_exist : centroids) {
                float s = dot256(c_cand.data(), c_exist.data());
                if (s > max_sim) max_sim = s;
            }
            if (max_sim < distinct_cos_floor) {
                centroids.push_back(std::move(c_cand));
                cluster_counts.push_back(static_cast<int>(members.size()));
            }
        }
    }

    // 7. Enforce max_speakers / min_speakers if caller requested them.
    if (max_speakers > 0 && static_cast<int>(centroids.size()) > max_speakers) {
        // Greedily merge closest centroid pairs weighted by cluster size until <= max_speakers.
        while (static_cast<int>(centroids.size()) > max_speakers) {
            int M = static_cast<int>(centroids.size());
            int ba = 0, bb = 1;
            float best_sim = -2.0f;
            for (int a = 0; a < M; ++a) {
                for (int b = a + 1; b < M; ++b) {
                    float s = dot256(centroids[static_cast<size_t>(a)].data(),
                                     centroids[static_cast<size_t>(b)].data());
                    if (s > best_sim) {
                        best_sim = s;
                        ba = a;
                        bb = b;
                    }
                }
            }
            float wa = static_cast<float>(cluster_counts[static_cast<size_t>(ba)]);
            float wb = static_cast<float>(cluster_counts[static_cast<size_t>(bb)]);
            for (int d = 0; d < kEmbDim; ++d) {
                centroids[static_cast<size_t>(ba)][static_cast<size_t>(d)] =
                    wa * centroids[static_cast<size_t>(ba)][static_cast<size_t>(d)] +
                    wb * centroids[static_cast<size_t>(bb)][static_cast<size_t>(d)];
            }
            l2_normalize_inplace(centroids[static_cast<size_t>(ba)].data(), kEmbDim);
            cluster_counts[static_cast<size_t>(ba)] += cluster_counts[static_cast<size_t>(bb)];
            centroids.erase(centroids.begin() + bb);
            cluster_counts.erase(cluster_counts.begin() + bb);
        }
    }

    if (min_speakers > 0 && static_cast<int>(centroids.size()) < min_speakers && min_speakers <= N) {
        // Farthest-point seeding to reach min_speakers
        while (static_cast<int>(centroids.size()) < min_speakers) {
            int best_n = 0;
            float lowest_max_sim = 2.0f;
            for (int n = 0; n < N; ++n) {
                float ms = -2.0f;
                const float* e = norm_emb.data() + static_cast<size_t>(n) * kEmbDim;
                for (const auto& c : centroids) {
                    ms = std::max(ms, dot256(e, c.data()));
                }
                if (ms < lowest_max_sim) {
                    lowest_max_sim = ms;
                    best_n = n;
                }
            }
            std::vector<float> nc(norm_emb.data() + static_cast<size_t>(best_n) * kEmbDim,
                                  norm_emb.data() + static_cast<size_t>(best_n + 1) * kEmbDim);
            centroids.push_back(std::move(nc));
            cluster_counts.push_back(1);
        }
    }

    // 8. Final assignment + 1 centroid refinement pass (pruning any empty centroids).
    int M = static_cast<int>(centroids.size());
    std::vector<int32_t> assign(static_cast<size_t>(N), 0);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::vector<float>> new_sums(static_cast<size_t>(M), std::vector<float>(kEmbDim, 0.0f));
        std::vector<int> new_cnts(static_cast<size_t>(M), 0);
        for (int n = 0; n < N; ++n) {
            const float* e = norm_emb.data() + static_cast<size_t>(n) * kEmbDim;
            int best_m = 0;
            float best_s = -2.0f;
            for (int m = 0; m < M; ++m) {
                float s = dot256(e, centroids[static_cast<size_t>(m)].data());
                if (s > best_s) {
                    best_s = s;
                    best_m = m;
                }
            }
            assign[static_cast<size_t>(n)] = best_m;
            new_cnts[static_cast<size_t>(best_m)] += 1;
            for (int d = 0; d < kEmbDim; ++d) {
                new_sums[static_cast<size_t>(best_m)][static_cast<size_t>(d)] += e[d];
            }
        }
        std::vector<std::vector<float>> next_centroids;
        std::vector<int> remap(static_cast<size_t>(M), -1);
        for (int m = 0; m < M; ++m) {
            if (new_cnts[static_cast<size_t>(m)] > 0) {
                l2_normalize_inplace(new_sums[static_cast<size_t>(m)].data(), kEmbDim);
                remap[static_cast<size_t>(m)] = static_cast<int>(next_centroids.size());
                next_centroids.push_back(std::move(new_sums[static_cast<size_t>(m)]));
            }
        }
        for (int n = 0; n < N; ++n) {
            assign[static_cast<size_t>(n)] = remap[static_cast<size_t>(assign[static_cast<size_t>(n)])];
        }
        centroids = std::move(next_centroids);
        M = static_cast<int>(centroids.size());
    }

    for (int n = 0; n < N; ++n) {
        out_labels[n] = assign[static_cast<size_t>(n)];
    }
    for (int m = 0; m < M; ++m) {
        std::memcpy(out_centroids + static_cast<size_t>(m) * kEmbDim,
                    centroids[static_cast<size_t>(m)].data(),
                    kEmbDim * sizeof(float));
    }
    *out_num_speakers = M;
    return 1;
}
