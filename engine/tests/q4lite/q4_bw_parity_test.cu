// tests/q4lite/q4_bw_parity_test.cu - CUDA parity tests for SealKV attention (remapped tree slots,
// Seal4/Seal2, sink/ring boundaries) and Two-Pass FP8 QSA scorer (outward bounds, n_env <= 256,
// fast path, and all-tie device fallback) against exact host references.
// Exits with code 77 (CTest SKIP_RETURN_CODE) when no CUDA GPU is available.
#include "q4_qsa_bw.hpp"
#include "q4_qsa_env_math.hpp"
#include "q4_sealkv_bw.hpp"
#include "q4_sealkv_math.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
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

    gpu::bw_qsa_release();
    if (g_bad == 0) std::printf("q4_bw_parity_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
