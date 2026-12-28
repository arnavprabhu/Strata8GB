// tests/q4lite/q4_bw_parity_test.cu - CUDA parity tests for SealKV attention (remapped tree slots,
// Seal4/Seal2, sink/ring boundaries) and Two-Pass FP8 QSA scorer (outward bounds, n_env <= 256,
// fast path, and all-tie device fallback) against exact host references.
// Exits with code 77 (CTest SKIP_RETURN_CODE) when no CUDA GPU is available.
#include "q4_prefill_bw.hpp"
#include "q4_qsa_bw.hpp"
#include "q4_qsa_env_math.hpp"
#include "q4_sealkv_bw.hpp"
#include "q4_sealkv_math.hpp"
#include "q4_spec.hpp"
#include "q4_spec_math.hpp"
#include "q4_tree_bw.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace strata::q4lite;
namespace K = strata::kernels;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {

// Exact host reference for SealKV attention on unsealed (sink/ring FP16) + sealed (decoded) cells,
// or exact FP32 KV reference for verifying remapped tree slots are never dropped.
void host_ref_attn_fp16(const std::vector<float>& q_all,
                        const std::vector<float>& k_phys,
                        const std::vector<float>& v_phys,
                        const std::vector<int32_t>& sel_ids,
                        const std::vector<int32_t>& steps,
                        int cap, int N, int nh, int nkv, int hd,
                        std::vector<float>& out) {
    out.assign(static_cast<size_t>(N) * nh * hd, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int t = 0; t < N; ++t) {
        const int width = steps[t * K::kStepCount + K::kStepWidth];
        const int32_t* ids = sel_ids.data() + static_cast<size_t>(t) * cap;
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / (nh / nkv);
            const float* q = q_all.data() + (static_cast<size_t>(t) * nh + h) * hd;
            std::vector<float> logits;
            std::vector<int> cells;
            logits.reserve(static_cast<size_t>(width));
            cells.reserve(static_cast<size_t>(width));
            float m = -1e30f;
            for (int j = 0; j < width; ++j) {
                const int c = ids[j];
                if (c < 0) continue;
                const float* k = k_phys.data() + (static_cast<size_t>(c) * nkv + kvh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    const float kf = sealkv_f16_bits_to_f32(sealkv_f32_to_f16_rn_bits(k[d]));
                    dot += static_cast<double>(q[d]) * kf;
                }
                const float s = static_cast<float>(dot) * scale;
                logits.push_back(s);
                cells.push_back(c);
                m = std::max(m, s);
            }
            double l = 0.0;
            std::vector<double> acc(hd, 0.0);
            for (size_t idx = 0; idx < cells.size(); ++idx) {
                const double p = std::exp(static_cast<double>(logits[idx] - m));
                l += p;
                const float* v = v_phys.data() + (static_cast<size_t>(cells[idx]) * nkv + kvh) * hd;
                for (int d = 0; d < hd; ++d) {
                    const float vf = sealkv_f16_bits_to_f32(sealkv_f32_to_f16_rn_bits(v[d]));
                    acc[d] += p * vf;
                }
            }
            float* o = out.data() + (static_cast<size_t>(t) * nh + h) * hd;
            for (int d = 0; d < hd; ++d) o[d] = (l > 0.0) ? static_cast<float>(acc[d] / l) : 0.0f;
        }
    }
}

void test_sealkv_tree_remap_case(int pos0, int bits, int N, std::mt19937& rng) {
    constexpr int nh = 4;
    constexpr int nkv = 2;
    constexpr int hd = 256;
    constexpr int max_ctx = 512;
    constexpr int cap = 512;

    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int total_toks = pos0 + N;
    std::vector<float> k_all(static_cast<size_t>(total_toks) * nkv * hd);
    std::vector<float> v_all(static_cast<size_t>(total_toks) * nkv * hd);
    for (float& x : k_all) x = nd(rng);
    for (float& x : v_all) x = nd(rng);

    // Make provisional tree tokens [pos0, pos0 + N) have distinct strong keys/values so dropping
    // any remapped cell with c >= n_kv produces a large, unmistakable error!
    std::vector<float> q_all(static_cast<size_t>(N) * nh * hd);
    for (float& x : q_all) x = nd(rng);
    for (int t = 0; t < N; ++t) {
        const int phys = pos0 + t;
        for (int kvh = 0; kvh < nkv; ++kvh) {
            for (int d = 0; d < hd; ++d) {
                k_all[(static_cast<size_t>(phys) * nkv + kvh) * hd + d] = q_all[(static_cast<size_t>(t) * nh + kvh * (nh / nkv)) * hd + d] * 2.5f;
                v_all[(static_cast<size_t>(phys) * nkv + kvh) * hd + d] = static_cast<float>((t + 1) * 3) + 0.01f * static_cast<float>(d);
            }
        }
    }

    // Build SealKV state on GPU
    const size_t pool_bytes = static_cast<size_t>(max_ctx) * sealkv_per_cell_bytes(nkv, hd, bits);
    const size_t aux_bytes = sealkv_aux_bytes(nkv, hd);
    uint8_t *d_kpool = nullptr, *d_vpool = nullptr;
    void* d_aux = nullptr;
    CK(cudaMalloc(&d_kpool, pool_bytes));
    CK(cudaMalloc(&d_vpool, pool_bytes));
    CK(cudaMalloc(&d_aux, aux_bytes));
    CK(cudaMemset(d_kpool, 0, pool_bytes));
    CK(cudaMemset(d_vpool, 0, pool_bytes));
    CK(cudaMemset(d_aux, 0, aux_bytes));

    SealKvState st{};
    sealkv_assign_aux(st, d_kpool, d_vpool, d_aux, nkv, hd, bits);
    sealkv_reset(st, 0);

    // Prefill committed prefix [0, pos0)
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    CK(cudaMalloc(&d_k, k_all.size() * sizeof(float)));
    CK(cudaMalloc(&d_v, v_all.size() * sizeof(float)));
    CK(cudaMalloc(&d_q, q_all.size() * sizeof(float)));
    CK(cudaMalloc(&d_out, q_all.size() * sizeof(float)));
    CK(cudaMalloc(&d_scratch, static_cast<size_t>(N) * nh * 8 * (hd + 2) * sizeof(float)));
    CK(cudaMemcpy(d_k, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v, v_all.data(), v_all.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q, q_all.data(), q_all.size() * sizeof(float), cudaMemcpyHostToDevice));

    sealkv_append_host(st, d_k, d_v, pos0, 0, nkv, hd, 0);

    // Append provisional tree nodes [pos0, pos0 + N) via sealkv_append_dev (matching attn_window_tree_dev)
    std::vector<int32_t> steps_kv(static_cast<size_t>(N) * K::kStepCount, 0);
    for (int t = 0; t < N; ++t) {
        steps_kv[t * K::kStepCount + K::kStepPos]   = pos0 + t;
        steps_kv[t * K::kStepCount + K::kStepNKv]   = pos0 + t + 1;
        steps_kv[t * K::kStepCount + K::kStepNBid]  = (pos0 + t + 1) / 4;
        steps_kv[t * K::kStepCount + K::kStepWidth] = pos0 + t + 1;
    }
    int32_t *d_steps_kv = nullptr, *d_steps = nullptr, *d_sel = nullptr;
    CK(cudaMalloc(&d_steps_kv, steps_kv.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_steps_kv, steps_kv.data(), steps_kv.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    sealkv_append_dev(st, d_k + static_cast<size_t>(pos0) * nkv * hd,
                      d_v + static_cast<size_t>(pos0) * nkv * hd,
                      N, d_steps_kv, K::kStepCount, nkv, hd, 0);

    // Build tree verification steps and remapped sel_ids:
    // Node t has depth = (t == 0 ? 0 : 1) so logical n_kv = pos0 + depth + 1,
    // while its remapped physical cell is pos0 + t (>= logical n_kv for all t >= 2!).
    std::vector<int32_t> steps(static_cast<size_t>(N) * K::kStepCount, 0);
    std::vector<int32_t> sel_ids(static_cast<size_t>(N) * cap, -1);
    for (int t = 0; t < N; ++t) {
        const int depth = (t == 0) ? 0 : 1;
        const int logical_n_kv = pos0 + depth + 1;
        steps[t * K::kStepCount + K::kStepPos]   = pos0 + depth;
        steps[t * K::kStepCount + K::kStepNKv]   = logical_n_kv;
        steps[t * K::kStepCount + K::kStepNBid]  = logical_n_kv / 4;
        steps[t * K::kStepCount + K::kStepWidth] = logical_n_kv;
        for (int c = 0; c < pos0; ++c) sel_ids[static_cast<size_t>(t) * cap + c] = c;
        sel_ids[static_cast<size_t>(t) * cap + pos0] = pos0 + 0;  // root ancestor
        if (depth == 1) sel_ids[static_cast<size_t>(t) * cap + pos0 + 1] = pos0 + t;  // remapped physical slot!
    }

    CK(cudaMalloc(&d_steps, steps.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel, sel_ids.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_steps, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sel, sel_ids.data(), sel_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    sealkv_attention(st, d_q, d_sel, d_steps, K::kStepCount, cap, N, nh, nkv, hd, d_scratch, d_out, 0);
    CK(cudaDeviceSynchronize());

    std::vector<float> got(q_all.size(), 0.0f);
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref;
    host_ref_attn_fp16(q_all, k_all, v_all, sel_ids, steps, cap, N, nh, nkv, hd, ref);

    // For pos0 < 128 all tokens are unsealed FP16 -> exact match (< 1e-3).
    // For pos0 = 250, [128..207] are Seal4/Seal2 compressed, while the dominant remapped tree slot is exact FP16!
    const float tol = (pos0 < kSealSinkToks) ? 2e-3f : ((bits == 4) ? 0.15f : 0.35f);
    double max_err = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]));
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    CHECK(max_err < tol);

    cudaFree(d_sel); cudaFree(d_steps); cudaFree(d_steps_kv);
    cudaFree(d_scratch); cudaFree(d_out); cudaFree(d_q); cudaFree(d_v); cudaFree(d_k);
    cudaFree(d_aux); cudaFree(d_vpool); cudaFree(d_kpool);
}

void host_ref_qsa_scores(const std::vector<float>& pooled,
                         const std::vector<float>& dead,
                         const std::vector<float>& q_idx,
                         const std::vector<int32_t>& steps,
                         int nq, int64_t max_blocks,
                         std::vector<float>& ref) {
    ref.assign(static_cast<size_t>(nq) * static_cast<size_t>(max_blocks), -1.0e30f);
    for (int qi = 0; qi < nq; ++qi) {
        const int64_t n_kv  = steps[qi * K::kStepCount + K::kStepNKv];
        const int64_t n_bid = steps[qi * K::kStepCount + K::kStepNBid];
        for (int64_t b = 0; b <= n_bid && b < max_blocks; ++b) {
            const float* key = (b == n_bid) ? dead.data() : pooled.data() + static_cast<size_t>(b) * gpu::kQsaEnvIdxDim;
            float score = 0.0f;
            for (int h = 0; h < gpu::kQsaEnvIdxHeads; ++h) {
                const float* qh = q_idx.data() + (static_cast<size_t>(qi) * gpu::kQsaEnvIdxHeads + h) * gpu::kQsaEnvIdxDim;
                float d = 0.0f;
                for (int i = 0; i < gpu::kQsaEnvIdxDim; ++i) d += key[i] * qh[i];
                score += (d > 0.0f ? d : 0.0f);
            }
            if (b == n_bid && (n_kv % gpu::kQsaEnvR) != 0) score += 1e9f;
            ref[static_cast<size_t>(qi) * static_cast<size_t>(max_blocks) + static_cast<size_t>(b)] = score;
        }
    }
}

std::vector<int64_t> select_top_blocks(const float* scores, int64_t n_bid, int64_t k) {
    std::vector<int64_t> idx(static_cast<size_t>(n_bid));
    std::iota(idx.begin(), idx.end(), 0);
    const int64_t take = std::min(k, n_bid);
    std::partial_sort(idx.begin(), idx.begin() + take, idx.end(), [&](int64_t a, int64_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    idx.resize(static_cast<size_t>(take));
    std::sort(idx.begin(), idx.end());
    return idx;
}

void test_qsa_two_pass_case(const char* name, int64_t n_bid, int64_t tail_w, int64_t width,
                            const std::vector<float>& pooled, const std::vector<float>& q_idx) {
    const int nq = 2;
    const int64_t max_blocks = n_bid + 1;
    std::vector<float> dead(gpu::kQsaEnvIdxDim, 0.25f);
    std::vector<int32_t> steps(static_cast<size_t>(nq) * K::kStepCount, 0);
    for (int qi = 0; qi < nq; ++qi) {
        const int64_t n_kv = n_bid * gpu::kQsaEnvR + tail_w;
        steps[qi * K::kStepCount + K::kStepPos]   = static_cast<int32_t>(n_kv - 1);
        steps[qi * K::kStepCount + K::kStepNKv]   = static_cast<int32_t>(n_kv);
        steps[qi * K::kStepCount + K::kStepNBid]  = static_cast<int32_t>(n_bid);
        steps[qi * K::kStepCount + K::kStepWidth] = static_cast<int32_t>(width);
    }

    float *d_pooled = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_out = nullptr;
    int32_t* d_steps = nullptr;
    CK(cudaMalloc(&d_pooled, pooled.size() * sizeof(float)));
    CK(cudaMalloc(&d_dead, dead.size() * sizeof(float)));
    CK(cudaMalloc(&d_q, q_idx.size() * sizeof(float)));
    CK(cudaMalloc(&d_steps, steps.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_out, static_cast<size_t>(nq) * static_cast<size_t>(max_blocks) * sizeof(float)));
    CK(cudaMemcpy(d_pooled, pooled.data(), pooled.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dead, dead.data(), dead.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q, q_idx.data(), q_idx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_steps, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Default opt-in bw_qsa_two_pass_scores must stay OFF unless STRATA_BW_Q4_QSA_FP8=1
    if (n_bid < 16384) {
        CHECK(!gpu::bw_qsa_two_pass_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, max_blocks, d_out, 0));
    }

    const bool ok = gpu::bw_qsa_two_pass_scores_unchecked(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, max_blocks, d_out, 0);
    CHECK(ok);
    CK(cudaDeviceSynchronize());

    std::vector<float> got(static_cast<size_t>(nq) * static_cast<size_t>(max_blocks));
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref;
    host_ref_qsa_scores(pooled, dead, q_idx, steps, nq, max_blocks, ref);

    const int64_t need_blocks = gpu::qsa_env_needed_blocks(n_bid * gpu::kQsaEnvR + tail_w, n_bid, width);
    for (int qi = 0; qi < nq; ++qi) {
        const float* g_row = got.data() + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
        const float* r_row = ref.data() + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
        CHECK(std::fabs(g_row[n_bid] - r_row[n_bid]) < 1e-3f * (std::fabs(r_row[n_bid]) + 1.0f));
        const auto top_got = select_top_blocks(g_row, n_bid, need_blocks > 0 ? need_blocks : n_bid);
        const auto top_ref = select_top_blocks(r_row, n_bid, need_blocks > 0 ? need_blocks : n_bid);
        if (top_got != top_ref) {
            std::printf("FAIL %s qi=%d: top-K mismatch\n", name, qi);
            ++g_bad;
        }
    }

    cudaFree(d_out); cudaFree(d_steps); cudaFree(d_q); cudaFree(d_dead); cudaFree(d_pooled);
}

// Mixed n_bid case at the global envelope boundary: query 0 has n_bid=4096 (256 per-row envelopes)
// while the batch active_blocks=4097 gives global n_env=257, so global selection prunes envelope 0
// and the fallback soundness check must use global n_env rather than per-row n_bid.
void test_qsa_mixed_nbid_boundary_case(const char* name, const std::vector<float>& pooled,
                                       const std::vector<float>& q_idx) {
    const int nq = 2;
    const int64_t n_bids[2] = {4096, 4097};
    const int64_t max_blocks = 4098;
    const int64_t active_blocks = 4097;
    const int64_t width = 2048;
    std::vector<float> dead(gpu::kQsaEnvIdxDim, 0.25f);
    std::vector<int32_t> steps(static_cast<size_t>(nq) * K::kStepCount, 0);
    for (int qi = 0; qi < nq; ++qi) {
        const int64_t n_kv = n_bids[qi] * gpu::kQsaEnvR;
        steps[qi * K::kStepCount + K::kStepPos]   = static_cast<int32_t>(n_kv - 1);
        steps[qi * K::kStepCount + K::kStepNKv]   = static_cast<int32_t>(n_kv);
        steps[qi * K::kStepCount + K::kStepNBid]  = static_cast<int32_t>(n_bids[qi]);
        steps[qi * K::kStepCount + K::kStepWidth] = static_cast<int32_t>(width);
    }

    float *d_pooled = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_out = nullptr;
    int32_t* d_steps = nullptr;
    CK(cudaMalloc(&d_pooled, pooled.size() * sizeof(float)));
    CK(cudaMalloc(&d_dead, dead.size() * sizeof(float)));
    CK(cudaMalloc(&d_q, q_idx.size() * sizeof(float)));
    CK(cudaMalloc(&d_steps, steps.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_out, static_cast<size_t>(nq) * static_cast<size_t>(max_blocks) * sizeof(float)));
    CK(cudaMemcpy(d_pooled, pooled.data(), pooled.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dead, dead.data(), dead.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q, q_idx.data(), q_idx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_steps, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    const bool ok = gpu::bw_qsa_two_pass_scores_unchecked(
        d_pooled, d_dead, d_q, d_steps, nq, max_blocks, active_blocks, d_out, 0);
    CHECK(ok);
    CK(cudaDeviceSynchronize());

    std::vector<float> got(static_cast<size_t>(nq) * static_cast<size_t>(max_blocks));
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> ref;
    host_ref_qsa_scores(pooled, dead, q_idx, steps, nq, max_blocks, ref);

    for (int qi = 0; qi < nq; ++qi) {
        const int64_t n_bid = n_bids[qi];
        const int64_t need_blocks = gpu::qsa_env_needed_blocks(n_bid * gpu::kQsaEnvR, n_bid, width);
        const float* g_row = got.data() + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
        const float* r_row = ref.data() + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
        CHECK(std::fabs(g_row[n_bid] - r_row[n_bid]) < 1e-3f * (std::fabs(r_row[n_bid]) + 1.0f));
        const auto top_got = select_top_blocks(g_row, n_bid, need_blocks > 0 ? need_blocks : n_bid);
        const auto top_ref = select_top_blocks(r_row, n_bid, need_blocks > 0 ? need_blocks : n_bid);
        if (top_got != top_ref) {
            std::printf("FAIL %s qi=%d: top-K mismatch (mixed n_bid/global n_env)\n", name, qi);
            ++g_bad;
        }
    }

    cudaFree(d_out); cudaFree(d_steps); cudaFree(d_q); cudaFree(d_dead); cudaFree(d_pooled);
}

void test_top1_prob_gpu(std::mt19937& rng) {
    float* d_out = nullptr;
    CK(cudaMalloc(&d_out, sizeof(float)));

    auto run_case = [&](const std::vector<float>& host_lg, int n_override, float expected, float tol) {
        float* d_lg = nullptr;
        if (!host_lg.empty()) {
            CK(cudaMalloc(&d_lg, host_lg.size() * sizeof(float)));
            CK(cudaMemcpy(d_lg, host_lg.data(), host_lg.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        const float sentinel = -77.0f;
        CK(cudaMemcpy(d_out, &sentinel, sizeof(float), cudaMemcpyHostToDevice));
        gpu::top1_prob(d_lg, n_override, d_out, 0);
        CK(cudaDeviceSynchronize());
        float got = -1.0f;
        CK(cudaMemcpy(&got, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::isfinite(got));
        CHECK(got >= 0.0f && got <= 1.0f);
        CHECK(std::fabs(got - expected) <= tol);
        if (d_lg) cudaFree(d_lg);
    };

    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    run_case({}, 0, 0.0f, 0.0f);
    run_case({}, -5, 0.0f, 0.0f);
    run_case({ninf, ninf, ninf, ninf}, 4, 0.0f, 0.0f);
    run_case({1.0f, 2.0f, ninf, 0.5f}, 4, 0.0f, 0.0f);
    run_case({1.0f, pinf, 2.0f, 0.0f}, 4, 0.0f, 0.0f);
    run_case({1.0f, qnan, 2.0f, 0.0f}, 4, 0.0f, 0.0f);
    run_case({42.0f}, 1, 1.0f, 1e-6f);
    run_case({2.0f, 2.0f, 2.0f, 2.0f}, 4, 0.25f, 1e-5f);

    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> big(4096);
    for (float& x : big) x = nd(rng);
    const float ref_big = q4_top1_prob_row(big.data(), static_cast<int>(big.size()));
    run_case(big, static_cast<int>(big.size()), ref_big, 1e-4f);

    cudaFree(d_out);
}

void test_tree16_df2_ndraft_gpu() {
    gpu::BwTree16Dev tr;
    CHECK(tr.alloc());

    int32_t *d_anchor = nullptr, *d_tok = nullptr, *d_alt = nullptr, *d_alt2 = nullptr;
    int32_t *d_chain = nullptr, *d_chain_on = nullptr, *d_suf = nullptr, *d_suf_len = nullptr, *d_suf_ctx = nullptr;
    float *d_prob = nullptr, *d_alt_prob = nullptr;
    CK(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, 7 * sizeof(int32_t)));
    CK(cudaMalloc(&d_alt, 7 * sizeof(int32_t)));
    CK(cudaMalloc(&d_alt2, sizeof(int32_t)));
    CK(cudaMalloc(&d_chain, 7 * sizeof(int32_t)));
    CK(cudaMalloc(&d_chain_on, sizeof(int32_t)));
    CK(cudaMalloc(&d_suf, 16 * sizeof(int32_t)));
    CK(cudaMalloc(&d_suf_len, sizeof(int32_t)));
    CK(cudaMalloc(&d_suf_ctx, sizeof(int32_t)));
    CK(cudaMalloc(&d_prob, 7 * sizeof(float)));
    CK(cudaMalloc(&d_alt_prob, 7 * sizeof(float)));

    const int32_t h_anchor = 100;
    const int32_t h_alt2 = 300;
    int32_t h_suf[16];
    for (int i = 0; i < 16; ++i) h_suf[i] = 400 + i;
    CK(cudaMemcpy(d_anchor, &h_anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_alt2, &h_alt2, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_suf, h_suf, 16 * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int ndraft : {1, 2, 3, 5, 7}) {
        int32_t h_tok[7], h_alt[7], h_chain[7];
        float h_prob[7], h_alt_prob[7];
        for (int i = 0; i < 7; ++i) {
            const bool valid = i < ndraft;
            h_tok[i] = valid ? (1000 + i) : (99000 + i);
            h_alt[i] = valid ? (2000 + i) : (99100 + i);
            h_chain[i] = valid ? (3000 + i) : (99200 + i);
            h_prob[i] = valid ? 0.9f : 0.0f;
            h_alt_prob[i] = valid ? 0.05f : 0.0f;
        }
        CK(cudaMemcpy(d_tok, h_tok, 7 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_alt, h_alt, 7 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_chain, h_chain, 7 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_prob, h_prob, 7 * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_alt_prob, h_alt_prob, 7 * sizeof(float), cudaMemcpyHostToDevice));

        auto verify_tree = [&](int N, int32_t chain_flag, int32_t suf_l, int32_t suf_c) {
            CK(cudaMemcpy(d_chain_on, &chain_flag, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_suf_len, &suf_l, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_suf_ctx, &suf_c, sizeof(int32_t), cudaMemcpyHostToDevice));
            gpu::bw_tree16_build_df2_dev(tr, N, d_anchor, d_tok, d_prob, d_alt, d_alt_prob, d_alt2,
                                         d_chain, d_chain_on, d_suf, d_suf_len, 0, false, 0.35f, d_suf_ctx, ndraft);
            CK(cudaDeviceSynchronize());
            int32_t got_tok[16] = {}, got_par[16] = {};
            CK(cudaMemcpy(got_tok, tr.d_tokens, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_par, tr.d_parent, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK(got_tok[0] == h_anchor);
            CHECK(got_par[0] == -1);
            for (int s = 1; s < N; ++s) {
                CHECK(got_par[s] >= 0 && got_par[s] < s);
                CHECK(got_tok[s] < 99000);
            }
        };

        verify_tree(8, 0, 0, 0);     // Case C (N <= 8 with confidence pruning enabled)
        verify_tree(16, 1, 0, 0);    // Case B (2-block chained DFlash2)
        verify_tree(16, 0, 10, 4);   // Case A (suffix-dominant + DFlash2 graft)
    }

    cudaFree(d_alt_prob); cudaFree(d_prob); cudaFree(d_suf_ctx); cudaFree(d_suf_len); cudaFree(d_suf);
    cudaFree(d_chain_on); cudaFree(d_chain); cudaFree(d_alt2); cudaFree(d_alt); cudaFree(d_tok); cudaFree(d_anchor);
    tr.destroy();
}

// Dual-stream concurrent stress test for bw_qsa_two_pass_scores_unchecked interleaved with bw_qsa_release
// and buffer growth across two non-blocking streams. Verifies zero CUDA errors and exact top-K parity.
void test_qsa_dual_stream_stress(std::mt19937& rng) {
    int orig_dev = -1;
    CK(cudaGetDevice(&orig_dev));

    cudaStream_t s1 = nullptr, s2 = nullptr;
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct StreamJob {
        int nq = 0;
        int64_t n_bid = 0;
        int64_t max_blocks = 0;
        int64_t width = 0;
        std::vector<float> pooled, dead, q_idx, ref;
        std::vector<int32_t> steps;
        float *d_pooled = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_out = nullptr;
        int32_t* d_steps = nullptr;
    };

    auto init_job = [&](StreamJob& job, int nq, int64_t n_bid, int64_t width) {
        job.nq = nq;
        job.n_bid = n_bid;
        job.max_blocks = n_bid + 1;
        job.width = width;
        job.pooled.resize(static_cast<size_t>(job.max_blocks) * gpu::kQsaEnvIdxDim);
        job.dead.assign(gpu::kQsaEnvIdxDim, 0.25f);
        job.q_idx.resize(static_cast<size_t>(nq) * gpu::kQsaEnvIdxHeads * gpu::kQsaEnvIdxDim);
        job.steps.assign(static_cast<size_t>(nq) * K::kStepCount, 0);
        for (float& x : job.q_idx) x = nd(rng);
        for (int64_t b = 0; b < n_bid; ++b) {
            const float gain = (b < 200) ? 3.5f : 0.05f;
            for (int d = 0; d < gpu::kQsaEnvIdxDim; ++d) {
                job.pooled[static_cast<size_t>(b) * gpu::kQsaEnvIdxDim + d] = job.q_idx[d] * gain + 0.02f * nd(rng);
            }
        }
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_kv = n_bid * gpu::kQsaEnvR;
            job.steps[qi * K::kStepCount + K::kStepPos]   = static_cast<int32_t>(n_kv - 1);
            job.steps[qi * K::kStepCount + K::kStepNKv]   = static_cast<int32_t>(n_kv);
            job.steps[qi * K::kStepCount + K::kStepNBid]  = static_cast<int32_t>(n_bid);
            job.steps[qi * K::kStepCount + K::kStepWidth] = static_cast<int32_t>(width);
        }
        host_ref_qsa_scores(job.pooled, job.dead, job.q_idx, job.steps, nq, job.max_blocks, job.ref);
        CK(cudaMalloc(&job.d_pooled, job.pooled.size() * sizeof(float)));
        CK(cudaMalloc(&job.d_dead, job.dead.size() * sizeof(float)));
        CK(cudaMalloc(&job.d_q, job.q_idx.size() * sizeof(float)));
        CK(cudaMalloc(&job.d_steps, job.steps.size() * sizeof(int32_t)));
        CK(cudaMalloc(&job.d_out, static_cast<size_t>(nq) * static_cast<size_t>(job.max_blocks) * sizeof(float)));
        CK(cudaMemcpy(job.d_pooled, job.pooled.data(), job.pooled.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(job.d_dead, job.dead.data(), job.dead.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(job.d_q, job.q_idx.data(), job.q_idx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(job.d_steps, job.steps.data(), job.steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    };

    auto free_job = [&](StreamJob& job) {
        if (job.d_out) cudaFree(job.d_out);
        if (job.d_steps) cudaFree(job.d_steps);
        if (job.d_q) cudaFree(job.d_q);
        if (job.d_dead) cudaFree(job.d_dead);
        if (job.d_pooled) cudaFree(job.d_pooled);
    };

    // Different nq/n_bid sizes so concurrent threads force workspace reallocation + cross-stream reuse.
    StreamJob j1, j2;
    init_job(j1, 2, 512, 256);
    init_job(j2, 4, 4800, 2048);

    std::atomic<int> failures{0};
    auto worker = [&](const StreamJob& job, cudaStream_t st, int iters) {
        if (cudaSetDevice(orig_dev) != cudaSuccess) {
            failures.fetch_add(1);
            return;
        }
        for (int i = 0; i < iters; ++i) {
            if (!gpu::bw_qsa_two_pass_scores_unchecked(
                    job.d_pooled, job.d_dead, job.d_q, job.d_steps,
                    job.nq, job.max_blocks, job.max_blocks, job.d_out, st)) {
                failures.fetch_add(1);
                break;
            }
            if ((i & 3) == 3) {
                gpu::bw_qsa_release();
            }
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != orig_dev) {
                failures.fetch_add(1);
                break;
            }
        }
    };

    std::thread t1(worker, std::cref(j1), s1, 16);
    std::thread t2(worker, std::cref(j2), s2, 16);
    t1.join();
    t2.join();

    CHECK(failures.load() == 0);
    CK(cudaStreamSynchronize(s1));
    CK(cudaStreamSynchronize(s2));
    CK(cudaGetLastError());

    // Final numeric parity check on both streams after concurrent stress
    auto verify_job = [&](const StreamJob& job, cudaStream_t st) {
        CHECK(gpu::bw_qsa_two_pass_scores_unchecked(
            job.d_pooled, job.d_dead, job.d_q, job.d_steps,
            job.nq, job.max_blocks, job.max_blocks, job.d_out, st));
        CK(cudaStreamSynchronize(st));
        std::vector<float> got(static_cast<size_t>(job.nq) * static_cast<size_t>(job.max_blocks));
        CK(cudaMemcpy(got.data(), job.d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const int64_t need_blocks = gpu::qsa_env_needed_blocks(job.n_bid * gpu::kQsaEnvR, job.n_bid, job.width);
        for (int qi = 0; qi < job.nq; ++qi) {
            const float* g_row = got.data() + static_cast<size_t>(qi) * static_cast<size_t>(job.max_blocks);
            const float* r_row = job.ref.data() + static_cast<size_t>(qi) * static_cast<size_t>(job.max_blocks);
            CHECK(select_top_blocks(g_row, job.n_bid, need_blocks) == select_top_blocks(r_row, job.n_bid, need_blocks));
        }
    };
    verify_job(j1, s1);
    verify_job(j2, s2);

    // CUDA graph capture safety: launch on s2, then capture + replay on s1
    CHECK(gpu::bw_qsa_two_pass_scores_unchecked(
        j1.d_pooled, j1.d_dead, j1.d_q, j1.d_steps,
        j1.nq, j1.max_blocks, j1.max_blocks, j1.d_out, s2));
    CK(cudaStreamSynchronize(s2));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal));
    const bool cap_ok = gpu::bw_qsa_two_pass_scores_unchecked(
        j1.d_pooled, j1.d_dead, j1.d_q, j1.d_steps,
        j1.nq, j1.max_blocks, j1.max_blocks, j1.d_out, s1);
    CK(cudaStreamEndCapture(s1, &graph));
    CHECK(cap_ok);
    if (graph) {
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(exec, s1));
        CK(cudaStreamSynchronize(s1));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }

    gpu::bw_qsa_release();
    int end_dev = -1;
    CK(cudaGetDevice(&end_dev));
    CHECK(end_dev == orig_dev);

    free_job(j2);
    free_job(j1);
    CK(cudaStreamDestroy(s2));
    CK(cudaStreamDestroy(s1));
}

// Dual-stream concurrent stress test for Blackwell prefill helpers interleaved with
// bw_prefill_warmup, bw_prefill_release_scratch, and bw_prefill_release.
void test_prefill_dual_stream_stress() {
    int orig_dev = -1;
    CK(cudaGetDevice(&orig_dev));

    cudaStream_t s1 = nullptr, s2 = nullptr;
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

    // Warmup under an impossible VRAM reserve floor must degrade cleanly with no sticky CUDA error.
    gpu::bw_prefill_set_vram_reserve(std::numeric_limits<uint64_t>::max());
    gpu::bw_prefill_warmup(orig_dev);
    CK(cudaGetLastError());
    gpu::bw_prefill_release();

    // Restore normal reserve floor and warm up.
    gpu::bw_prefill_set_vram_reserve(0);
    gpu::bw_prefill_warmup(orig_dev);
    CK(cudaGetLastError());

    constexpr int rows = 512;
    constexpr int K = 1024;
    constexpr int N = 512;
    int8_t *d_qp = nullptr, *d_x1 = nullptr;
    float *d_ep = nullptr, *d_xs = nullptr, *d_xf = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    uint16_t* d_x16 = nullptr;
    CK(cudaMalloc(&d_qp, static_cast<size_t>(rows) * K));
    CK(cudaMalloc(&d_ep, static_cast<size_t>(rows) * (K / 64) * sizeof(float)));
    CK(cudaMalloc(&d_x1, static_cast<size_t>(N) * K));
    CK(cudaMalloc(&d_xs, static_cast<size_t>(N) * (K / 64) * sizeof(float)));
    CK(cudaMalloc(&d_xf, static_cast<size_t>(N) * K * sizeof(float)));
    CK(cudaMalloc(&d_x16, static_cast<size_t>(N) * K * sizeof(uint16_t)));
    CK(cudaMalloc(&d_out1, static_cast<size_t>(N) * rows * sizeof(float)));
    CK(cudaMalloc(&d_out2, static_cast<size_t>(N) * rows * sizeof(float)));
    CK(cudaMemset(d_qp, 1, static_cast<size_t>(rows) * K));
    CK(cudaMemset(d_ep, 0, static_cast<size_t>(rows) * (K / 64) * sizeof(float)));
    CK(cudaMemset(d_x1, 1, static_cast<size_t>(N) * K));
    CK(cudaMemset(d_xs, 0, static_cast<size_t>(N) * (K / 64) * sizeof(float)));
    CK(cudaMemset(d_xf, 0, static_cast<size_t>(N) * K * sizeof(float)));
    CK(cudaMemset(d_x16, 0, static_cast<size_t>(N) * K * sizeof(uint16_t)));

    std::atomic<int> failures{0};
    auto worker = [&](cudaStream_t st, float* d_out, int iters) {
        if (cudaSetDevice(orig_dev) != cudaSuccess) {
            failures.fetch_add(1);
            return;
        }
        for (int i = 0; i < iters; ++i) {
            (void)gpu::bw_dense_gemm_qp(d_qp, d_ep, rows, K, N, 1, d_x1, nullptr, d_xs, d_out, rows, orig_dev, st);
            (void)gpu::bw_dense_gemm_cublaslt_fp8(nullptr, 8, d_qp, d_ep, rows, K, d_xf, N, d_out, rows, orig_dev, st);
            (void)gpu::bw_dense_gemm_cublaslt_x16(nullptr, 8, d_qp, d_ep, rows, K, d_x16, N, d_out, rows, orig_dev, st);
            if ((i & 3) == 1) {
                gpu::bw_prefill_release_scratch(orig_dev, st);
            } else if ((i & 3) == 3) {
                gpu::bw_prefill_release();
                gpu::bw_prefill_warmup(orig_dev);
            }
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != orig_dev) {
                failures.fetch_add(1);
                break;
            }
        }
    };

    std::thread t1(worker, s1, d_out1, 12);
    std::thread t2(worker, s2, d_out2, 12);
    t1.join();
    t2.join();

    CHECK(failures.load() == 0);
    CK(cudaStreamSynchronize(s1));
    CK(cudaStreamSynchronize(s2));
    CK(cudaGetLastError());

    gpu::bw_prefill_release_scratch(-1, nullptr);
    gpu::bw_prefill_release();
    gpu::bw_prefill_set_vram_reserve(0);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());

    int end_dev = -1;
    CK(cudaGetDevice(&end_dev));
    CHECK(end_dev == orig_dev);

    cudaFree(d_out2); cudaFree(d_out1); cudaFree(d_x16); cudaFree(d_xf);
    cudaFree(d_xs); cudaFree(d_x1); cudaFree(d_ep); cudaFree(d_qp);
    CK(cudaStreamDestroy(s2));
    CK(cudaStreamDestroy(s1));
}

}  // namespace

int main() {
    int n_dev = 0;
    const cudaError_t err = cudaGetDeviceCount(&n_dev);
    if (err != cudaSuccess || n_dev <= 0) {
        std::printf("q4_bw_parity_test: skipped (no CUDA GPU available)\n");
        return 77;
    }

    std::mt19937 rng(777);

    // 1. SealKV attention with remapped tree slots (Seal4 and Seal2; N=1 split-K and N=8 non-split-K)
    test_sealkv_tree_remap_case(120, 4, 8, rng);  // pos0 < 128 (spans sink boundary)
    test_sealkv_tree_remap_case(120, 2, 8, rng);
    test_sealkv_tree_remap_case(250, 4, 8, rng);  // pos0 crosses ring wraparound 256
    test_sealkv_tree_remap_case(250, 2, 8, rng);
    test_sealkv_tree_remap_case(250, 4, 1, rng);  // N=1 split-K path

    // 2. Two-Pass FP8 QSA scorer parity tests
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q_idx(2 * gpu::kQsaEnvIdxHeads * gpu::kQsaEnvIdxDim);
    for (float& x : q_idx) x = nd(rng);

    // 2a. n_env <= kTopEnv (16 envelopes = 256 blocks)
    {
        const int64_t n_bid = 256;
        std::vector<float> pooled(static_cast<size_t>(n_bid + 1) * gpu::kQsaEnvIdxDim);
        for (float& x : pooled) x = nd(rng);
        test_qsa_two_pass_case("n_env<=256", n_bid, 2, 128 + 2, pooled, q_idx);
    }

    // 2b. n_env > kTopEnv (300 envelopes = 4800 blocks) with clear top-K winners (fast path)
    {
        const int64_t n_bid = 4800;
        std::vector<float> pooled(static_cast<size_t>(n_bid + 1) * gpu::kQsaEnvIdxDim, 0.0f);
        for (int64_t b = 0; b < n_bid; ++b) {
            const float gain = (b < 600) ? 4.0f : 0.05f;
            for (int d = 0; d < gpu::kQsaEnvIdxDim; ++d) {
                pooled[static_cast<size_t>(b) * gpu::kQsaEnvIdxDim + d] = q_idx[d] * gain + 0.01f * nd(rng);
            }
        }
        test_qsa_two_pass_case("fast_path_300env", n_bid, 1, 2048 + 1, pooled, q_idx);
    }

    // 2c. n_env > kTopEnv (300 envelopes = 4800 blocks) with all envelopes tied (device fallback path)
    {
        const int64_t n_bid = 4800;
        std::vector<float> pooled(static_cast<size_t>(n_bid + 1) * gpu::kQsaEnvIdxDim, 0.0f);
        for (int64_t b = 0; b < n_bid; ++b) {
            for (int d = 0; d < gpu::kQsaEnvIdxDim; ++d) {
                pooled[static_cast<size_t>(b) * gpu::kQsaEnvIdxDim + d] = (q_idx[d] >= 0.0f) ? 1.0f : -1.0f;
            }
        }
        test_qsa_two_pass_case("all_tie_fallback", n_bid, 0, 2048, pooled, q_idx);
    }

    // 2d. Subnormal and zero blocks
    {
        const int64_t n_bid = 4800;
        std::vector<float> pooled(static_cast<size_t>(n_bid + 1) * gpu::kQsaEnvIdxDim, 0.0f);
        for (int64_t b = 0; b < 600; ++b) {
            for (int d = 0; d < gpu::kQsaEnvIdxDim; ++d) {
                pooled[static_cast<size_t>(b) * gpu::kQsaEnvIdxDim + d] = q_idx[d] * 1.0e-18f;
            }
        }
        test_qsa_two_pass_case("subnormal_zero", n_bid, 3, 2048 + 3, pooled, q_idx);
    }

    // 2e. >256 global envelopes with mixed n_bid queries (row n_bid=4096, batch active_blocks=4097)
    // Query 0 has per-row 256 envelopes but global selection sees 257 and prunes envelope 0, whose
    // top-512 blocks must still be recovered by the device fallback using the global n_env.
    {
        const int64_t max_blocks = 4098;
        std::vector<float> q_mixed(static_cast<size_t>(2) * gpu::kQsaEnvIdxHeads * gpu::kQsaEnvIdxDim,
                                   1.0f / static_cast<float>(gpu::kQsaEnvIdxDim));
        std::vector<float> pooled(static_cast<size_t>(max_blocks) * gpu::kQsaEnvIdxDim, 0.0f);
        auto fill_blk = [&](int64_t b, float val) {
            for (int d = 0; d < gpu::kQsaEnvIdxDim; ++d) {
                pooled[static_cast<size_t>(b) * gpu::kQsaEnvIdxDim + d] = val;
            }
        };
        // Envelope 0: tight uniform blocks with fine score 4 * 1.25 = 5.
        for (int64_t b = 0; b < gpu::kQsaEnvGroup; ++b) fill_blk(b, 1.25f);
        // Envelopes 1..255: huge within-block cancellation -> fine ~0, upper bound ~2 + margin*300000 > 5.
        for (int64_t b = gpu::kQsaEnvGroup; b < 256 * gpu::kQsaEnvGroup; ++b) {
            for (int d = 0; d < gpu::kQsaEnvIdxDim; ++d) {
                const bool odd = (d & 1) != 0;
                pooled[static_cast<size_t>(b) * gpu::kQsaEnvIdxDim + d] = odd ? -299999.0f : 300000.0f;
            }
        }
        // Block 4096 (envelope 256, outside query 0's n_bid): very high so envelope 256 is selected.
        fill_blk(4096, 500.0f);
        test_qsa_mixed_nbid_boundary_case("mixed_nbid_global_env_boundary", pooled, q_mixed);
    }

    // 3. top1_prob_kernel guard & parity and k_tree16_build_df2 ndraft bounding
    test_top1_prob_gpu(rng);
    test_tree16_df2_ndraft_gpu();

    // 4. Dual-stream concurrent stress, release interleaving, device guard, and graph capture safety
    test_qsa_dual_stream_stress(rng);
    test_prefill_dual_stream_stress();

    gpu::bw_qsa_release();
    gpu::bw_prefill_release();
    if (g_bad == 0) std::printf("q4_bw_parity_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
