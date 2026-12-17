// q4_qsa_env_math_test: host-runnable unit tests for FP8 E4M3 outward rounding, FP16 scale
// round-up, subnormal/zero safety, envelope upper-bound soundness, and pruned-envelope fallback.
// No GPU required.
#include "q4_qsa_env_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::q4lite::gpu;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

namespace {

float fine_block_score(const float* key128, const float* q_4x128) {
    float score = 0.0f;
    for (int h = 0; h < kQsaEnvIdxHeads; ++h) {
        const float* qh = q_4x128 + h * kQsaEnvIdxDim;
        float d = 0.0f;
        for (int i = 0; i < kQsaEnvIdxDim; ++i) d += key128[i] * qh[i];
        score += (d > 0.0f ? d : 0.0f);
    }
    return score;
}

float build_and_score_env_host(const float* blocks16x128, int n_blocks, const float* q_4x128,
                               uint16_t* out_sc = nullptr) {
    float lo[kQsaEnvIdxDim], hi[kQsaEnvIdxDim];
    float blk_am = 0.0f;
    for (int d = 0; d < kQsaEnvIdxDim; ++d) {
        lo[d] = 3.0e38f;
        hi[d] = -3.0e38f;
        for (int b = 0; b < n_blocks; ++b) {
            const float v = blocks16x128[b * kQsaEnvIdxDim + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
        blk_am = std::max(blk_am, std::max(std::fabs(lo[d]), std::fabs(hi[d])));
    }
    const uint16_t sc_h = qsa_env_scale_f16_ru(blk_am);
    if (out_sc) *out_sc = sc_h;
    const float sc = qsa_f16_bits_to_f32(sc_h);
    CHECK(std::isfinite(sc) && sc >= 0.0f);

    uint8_t env_lo[kQsaEnvIdxDim], env_hi[kQsaEnvIdxDim];
    float lo_hat[kQsaEnvIdxDim], hi_hat[kQsaEnvIdxDim], ak[kQsaEnvIdxDim];
    for (int d = 0; d < kQsaEnvIdxDim; ++d) {
        env_lo[d] = qsa_f32_to_fp8_e4m3_rd_scaled(lo[d], sc);
        env_hi[d] = qsa_f32_to_fp8_e4m3_ru_scaled(hi[d], sc);
        CHECK((env_lo[d] & 0x7Fu) != 0x7Fu);  // never FP8 NaN
        CHECK((env_hi[d] & 0x7Fu) != 0x7Fu);  // never FP8 NaN
        lo_hat[d] = qsa_fp8_e4m3_bits_to_f32(env_lo[d]) * sc;
        hi_hat[d] = qsa_fp8_e4m3_bits_to_f32(env_hi[d]) * sc;
        CHECK(std::isfinite(lo_hat[d]) && std::isfinite(hi_hat[d]));
        CHECK(lo_hat[d] <= lo[d]);
        CHECK(hi_hat[d] >= hi[d]);
        ak[d] = std::max(std::fabs(lo_hat[d]), std::fabs(hi_hat[d]));
    }

    float score = 0.0f;
    for (int h = 0; h < kQsaEnvIdxHeads; ++h) {
        const float* qh = q_4x128 + h * kQsaEnvIdxDim;
        float d = 0.0f;
        float abs_sum = 0.0f;
        for (int i = 0; i < kQsaEnvIdxDim; ++i) {
            d += (qh[i] >= 0.0f) ? (qh[i] * hi_hat[i]) : (qh[i] * lo_hat[i]);
            abs_sum += std::fabs(qh[i]) * ak[i];
        }
        score += qsa_env_head_upper_bound(d, abs_sum);
    }
    return qsa_env_total_upper_bound(score);
}

void test_f16_round_up() {
    CHECK(qsa_f32_to_f16_ru_bits(0.0f) == 0x0000u);
    CHECK(qsa_f32_to_f16_ru_bits(-0.0f) == 0x0000u);
    CHECK(qsa_f32_to_f16_ru_bits(-1.0f) == 0x0000u);

    // Subnormal values must round up to >= x and never underflow to 0
    const float subnormals[] = {1e-38f, 1e-20f, 1e-12f, 1e-8f, 5.9604645e-8f, 6.0e-8f, 6.1035e-5f};
    for (float x : subnormals) {
        const uint16_t h = qsa_f32_to_f16_ru_bits(x);
        const float f = qsa_f16_bits_to_f32(h);
        CHECK(h >= 0x0001u && h <= kQsaF16MaxFiniteBits);
        CHECK(std::isfinite(f) && f >= x);
    }

    // Normal values and boundary transitions
    const float normals[] = {1.0f / 16384.0f, 0.001f, 0.1f, 1.0f, 1.0001f, 3.14159265f, 100.5f, 65504.0f};
    for (float x : normals) {
        const uint16_t h = qsa_f32_to_f16_ru_bits(x);
        const float f = qsa_f16_bits_to_f32(h);
        CHECK(h <= kQsaF16MaxFiniteBits);
        CHECK(std::isfinite(f) && f >= x);
    }

    // Overflow clamps to finite max (never Inf/NaN)
    const uint16_t h_ovf = qsa_f32_to_f16_ru_bits(1.0e8f);
    CHECK(h_ovf == kQsaF16MaxFiniteBits);
    CHECK(std::isfinite(qsa_f16_bits_to_f32(h_ovf)));
}

void test_fp8_decode_and_outward_rounding(std::mt19937& rng) {
    // Monotonicity of positive E4M3FN encodings 0x00..0x7E and negative 0x80..0xFE
    float prev_pos = -1.0f;
    for (uint8_t b = 0x00u; b <= kQsaFp8MaxPosBits; ++b) {
        const float v = qsa_fp8_e4m3_bits_to_f32(b);
        CHECK(std::isfinite(v) && v > prev_pos);
        prev_pos = v;
        if (b > 0u) CHECK(qsa_fp8_e4m3_bits_to_f32(static_cast<uint8_t>(b | 0x80u)) == -v);
    }
    CHECK(prev_pos == 448.0f);

    // Exhaustive outward rounding check on random values across subnormals, normals, and negatives
    std::uniform_real_distribution<float> ud(-448.0f, 448.0f);
    for (int i = 0; i < 10000; ++i) {
        const float x = ud(rng);
        const uint8_t rd = qsa_f32_to_fp8_e4m3_rd_bits(x);
        const uint8_t ru = qsa_f32_to_fp8_e4m3_ru_bits(x);
        CHECK((rd & 0x7Fu) != 0x7Fu && (ru & 0x7Fu) != 0x7Fu);
        const float f_rd = qsa_fp8_e4m3_bits_to_f32(rd);
        const float f_ru = qsa_fp8_e4m3_bits_to_f32(ru);
        CHECK(f_rd <= x && x <= f_ru);
    }

    // Tiny positive/negative values below smallest E4M3 subnormal (2^-9)
    CHECK(qsa_fp8_e4m3_bits_to_f32(qsa_f32_to_fp8_e4m3_ru_bits(1e-7f)) > 1e-7f);
    CHECK(qsa_fp8_e4m3_bits_to_f32(qsa_f32_to_fp8_e4m3_rd_bits(1e-7f)) == 0.0f);
    CHECK(qsa_fp8_e4m3_bits_to_f32(qsa_f32_to_fp8_e4m3_rd_bits(-1e-7f)) < -1e-7f);
    CHECK(qsa_fp8_e4m3_bits_to_f32(qsa_f32_to_fp8_e4m3_ru_bits(-1e-7f)) == 0.0f);
}

void test_envelope_soundness_edge_cases(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float q[kQsaEnvIdxHeads * kQsaEnvIdxDim];
    for (int i = 0; i < kQsaEnvIdxHeads * kQsaEnvIdxDim; ++i) q[i] = nd(rng);

    // 1. All-zero block
    {
        std::vector<float> zeros(kQsaEnvGroup * kQsaEnvIdxDim, 0.0f);
        uint16_t sc_h = 0xFFFFu;
        const float env_sc = build_and_score_env_host(zeros.data(), kQsaEnvGroup, q, &sc_h);
        CHECK(sc_h == 0x0000u);
        CHECK(env_sc == 0.0f);
        CHECK(fine_block_score(zeros.data(), q) == 0.0f);
    }

    // 2. Subnormal-magnitude block (1e-20f): previously zeroed out by blk_am <= 1e-12f!
    {
        std::vector<float> tiny(kQsaEnvGroup * kQsaEnvIdxDim, 0.0f);
        for (float& v : tiny) v = nd(rng) * 1.0e-20f;
        uint16_t sc_h = 0;
        const float env_sc = build_and_score_env_host(tiny.data(), kQsaEnvGroup, q, &sc_h);
        CHECK(sc_h == 0x0001u);  // smallest positive FP16 subnormal
        CHECK(std::isfinite(env_sc));
        for (int b = 0; b < kQsaEnvGroup; ++b) {
            const float fine = fine_block_score(tiny.data() + b * kQsaEnvIdxDim, q);
            CHECK(env_sc >= fine);
        }
    }

    // 3. Random + high-cancellation stress trials
    for (int trial = 0; trial < 500; ++trial) {
        std::vector<float> blks(kQsaEnvGroup * kQsaEnvIdxDim);
        const float scale = (trial % 5 == 0) ? 1e-6f : ((trial % 5 == 1) ? 100.0f : 1.0f);
        for (float& v : blks) v = nd(rng) * scale;
        for (float& v : q) v = nd(rng);
        // Inject near-cancelling identical blocks with opposite signs to test FP32 dot margin
        if (trial % 7 == 0) {
            for (int d = 0; d < kQsaEnvIdxDim; ++d) {
                const float val = (d & 1) ? 1.0000001f : -1.0f;
                for (int b = 0; b < kQsaEnvGroup; ++b) blks[b * kQsaEnvIdxDim + d] = val;
            }
            for (int h = 0; h < kQsaEnvIdxHeads; ++h) {
                for (int d = 0; d < kQsaEnvIdxDim; ++d) q[h * kQsaEnvIdxDim + d] = 1.0f;
            }
        }
        const float env_sc = build_and_score_env_host(blks.data(), kQsaEnvGroup, q);
        CHECK(std::isfinite(env_sc));
        for (int b = 0; b < kQsaEnvGroup; ++b) {
            const float fine = fine_block_score(blks.data() + b * kQsaEnvIdxDim, q);
            CHECK(env_sc >= fine);
        }
    }
}

void test_pruned_envelope_fallback() {
    // Case 1: n_env <= kTopEnv (256) -> never needs fallback
    {
        const int64_t n_bid = 256 * kQsaEnvGroup;  // exactly 256 envelopes = 4096 blocks
        const int64_t n_env = (n_bid + kQsaEnvGroup - 1) / kQsaEnvGroup;
        const int64_t n_kv = n_bid * kQsaEnvR;
        const int64_t width = 2048;
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, -1.0e30f, 0));
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 10.0f, 0));
    }

    // Case 2: n_env > kTopEnv (300 envelopes = 4800 blocks), width = 2048 (need 512 blocks)
    {
        const int64_t n_bid = 300 * kQsaEnvGroup;  // 4800 blocks
        const int64_t n_env = (n_bid + kQsaEnvGroup - 1) / kQsaEnvGroup;
        const int64_t n_kv = n_bid * kQsaEnvR + 2; // 2 tail tokens
        const int64_t width = 2048 + 2;            // 512 completed blocks + 2 tail tokens
        CHECK(qsa_env_needed_blocks(n_kv, n_bid, width) == 512);

        // Enough blocks strictly above max_pruned -> sound, no fallback
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 512));
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 1000));

        // Fewer than 512 blocks strictly above max_pruned -> must trigger fallback
        CHECK(qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 511));
        CHECK(qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 0));

        // All envelopes tied at cutoff score 5.0f -> 0 blocks strictly > 5.0f -> triggers fallback!
        CHECK(qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 0));
    }

    // Case 3: End-to-end host simulation of Pass 1 + Pass 2 + fallback on 300 envelopes
    {
        const int n_env = 300;
        const int n_bid = n_env * kQsaEnvGroup;  // 4800 blocks
        const int64_t n_kv = static_cast<int64_t>(n_bid) * kQsaEnvR;
        const int64_t width = 2048;  // 512 blocks

        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> q(kQsaEnvIdxHeads * kQsaEnvIdxDim);
        for (float& v : q) v = nd(rng);

        // Subcase 3a: All blocks identical -> all envelopes tie -> fallback MUST trigger and match exact top-512
        std::vector<float> pooled_tie(static_cast<size_t>(n_bid) * kQsaEnvIdxDim);
        for (int d = 0; d < kQsaEnvIdxDim; ++d) {
            const float val = std::fabs(q[d]) > 0.1f ? (q[d] > 0.0f ? 1.0f : -1.0f) : 0.0f;
            for (int b = 0; b < n_bid; ++b) pooled_tie[static_cast<size_t>(b) * kQsaEnvIdxDim + d] = val;
        }
        std::vector<float> env_sc(n_env);
        for (int e = 0; e < n_env; ++e) {
            env_sc[e] = build_and_score_env_host(pooled_tie.data() + static_cast<size_t>(e) * kQsaEnvGroup * kQsaEnvIdxDim,
                                                 kQsaEnvGroup, q.data());
        }
        // Arbitrary selection of 256 envelopes (e.g. last 256) leaves first 44 pruned with identical max_pruned
        float max_pruned = -1.0e30f;
        for (int e = 0; e < n_env - kQsaEnvTopK; ++e) max_pruned = std::max(max_pruned, env_sc[e]);
        int32_t strict_cnt = 0;
        for (int e = n_env - kQsaEnvTopK; e < n_env; ++e) {
            for (int j = 0; j < kQsaEnvGroup; ++j) {
                const int b = e * kQsaEnvGroup + j;
                const float fs = fine_block_score(pooled_tie.data() + static_cast<size_t>(b) * kQsaEnvIdxDim, q.data());
                if (fs > max_pruned) ++strict_cnt;
            }
        }
        CHECK(strict_cnt == 0);
        CHECK(qsa_env_needs_fallback(n_kv, n_bid, width, n_env, max_pruned, strict_cnt));

        // Subcase 3b: 600 strong blocks planted in 40 envelopes -> Pass 2 finds >= 512 strictly above max_pruned
        std::vector<float> pooled_sep(static_cast<size_t>(n_bid) * kQsaEnvIdxDim, 0.0f);
        for (int b = 0; b < n_bid; ++b) {
            const float gain = (b < 600) ? 5.0f : 0.05f;
            for (int d = 0; d < kQsaEnvIdxDim; ++d) {
                pooled_sep[static_cast<size_t>(b) * kQsaEnvIdxDim + d] = q[d] * gain;
            }
        }
        std::vector<int> order(n_env);
        std::iota(order.begin(), order.end(), 0);
        for (int e = 0; e < n_env; ++e) {
            env_sc[e] = build_and_score_env_host(pooled_sep.data() + static_cast<size_t>(e) * kQsaEnvGroup * kQsaEnvIdxDim,
                                                 kQsaEnvGroup, q.data());
        }
        std::partial_sort(order.begin(), order.begin() + kQsaEnvTopK, order.end(),
                          [&](int a, int b) { return env_sc[a] > env_sc[b]; });
        float max_pruned_sep = -1.0e30f;
        for (int i = kQsaEnvTopK; i < n_env; ++i) max_pruned_sep = std::max(max_pruned_sep, env_sc[order[i]]);
        int32_t strict_sep = 0;
        for (int i = 0; i < kQsaEnvTopK; ++i) {
            const int e = order[i];
            for (int j = 0; j < kQsaEnvGroup; ++j) {
                const int b = e * kQsaEnvGroup + j;
                const float fs = fine_block_score(pooled_sep.data() + static_cast<size_t>(b) * kQsaEnvIdxDim, q.data());
                if (fs > max_pruned_sep) ++strict_sep;
            }
        }
        CHECK(strict_sep >= 600);
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, max_pruned_sep, strict_sep));
    }

    // Case 4: Global envelope count boundary mismatch (row n_bid=4096, batch nb=4097 -> global 257 env > 256)
    {
        const int64_t n_bid = 4096;                 // per-row envelopes = 256
        const int64_t batch_nb = 4097;              // global envelopes = 257
        const int64_t n_env = (batch_nb + kQsaEnvGroup - 1) / kQsaEnvGroup;
        CHECK(n_env == 257);
        const int64_t n_kv = n_bid * kQsaEnvR;
        const int64_t width = 2048;                 // 512 completed blocks needed
        CHECK(qsa_env_needed_blocks(n_kv, n_bid, width) == 512);
        // Selection pruned an envelope globally, so soundness check must use global n_env=257.
        CHECK(qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 511));
        CHECK(qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 0));
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, 5.0f, 512));
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, -1.0e30f, 0));
        // With no global pruning (global n_env <= 256), no fallback is needed.
        CHECK(!qsa_env_needs_fallback(n_kv, n_bid, width, 256, 5.0f, 0));
    }
}

}  // namespace

int main() {
    std::mt19937 rng(2026);
    test_f16_round_up();
    test_fp8_decode_and_outward_rounding(rng);
    test_envelope_soundness_edge_cases(rng);
    test_pruned_envelope_fallback();
    if (g_bad == 0) std::printf("q4_qsa_env_math_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
