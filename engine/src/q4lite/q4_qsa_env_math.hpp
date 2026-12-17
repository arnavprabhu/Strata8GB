// src/q4lite/q4_qsa_env_math.hpp - Shared host/device FP8 E4M3 outward-rounding and soundness-check
// helpers for the Two-Pass QSA Envelope Scorer (q4_qsa_bw.cu and tests/q4lite/q4_qsa_env_math_test.cpp).
// No CUDA/HIP runtime dependency.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_QSA_ENV_HD __host__ __device__ __forceinline__
#else
#define STRATA_QSA_ENV_HD inline
#endif

namespace strata::q4lite::gpu {

inline constexpr int kQsaEnvIdxDim   = 128;
inline constexpr int kQsaEnvIdxHeads = 4;
inline constexpr int kQsaEnvR        = 4;
inline constexpr int kQsaEnvGroup    = 16;   // 16 compressed blocks (64 tokens) per hierarchical envelope
inline constexpr int kQsaEnvTopK     = 256;  // top 256 envelopes = 4,096 blocks

// Conservative FP32 summation margin for 128-element butterfly dot product + 4-head accumulation:
// 128 * u (where u = 2^-24 ~= 5.96e-8) covers worst-case rounding error on both the envelope
// upper-bound dot product and the reference fine dot product even under cancellation.
inline constexpr float kQsaEnvDotMargin  = 128.0f * 5.9604644775390625e-8f;  // 2^-17 ~= 7.63e-6
inline constexpr float kQsaEnvHeadMargin = 1.0f + 8.0f * 1.1920928955078125e-7f;

inline constexpr uint16_t kQsaF16MaxFiniteBits = 0x7BFFu;  // 65504.0f
inline constexpr uint8_t  kQsaFp8MaxPosBits    = 0x7Eu;    // +448.0f (0x7F is NaN in E4M3FN)
inline constexpr uint8_t  kQsaFp8MaxNegBits    = 0xFEu;    // -448.0f (0xFF is NaN in E4M3FN)

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define STRATA_QSA_ENV_DEVICE 1
#else
#define STRATA_QSA_ENV_DEVICE 0
#endif

STRATA_QSA_ENV_HD uint32_t qsa_f32_to_bits(float x) {
#if STRATA_QSA_ENV_DEVICE
    return __float_as_uint(x);
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

STRATA_QSA_ENV_HD float qsa_bits_to_f32(uint32_t u) {
#if STRATA_QSA_ENV_DEVICE
    return __uint_as_float(u);
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

// Decode IEEE-754 FP16 bit pattern to FP32.
STRATA_QSA_ENV_HD float qsa_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    if (exp == 0u) {
        if (man == 0u) return qsa_bits_to_f32(sign);
        const float v = static_cast<float>(man) * (1.0f / 16777216.0f);  // man * 2^-24
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) {
        return qsa_bits_to_f32(sign | 0x7F800000u | (man << 13));
    }
    return qsa_bits_to_f32(sign | ((exp + 112u) << 23) | (man << 13));
}

// Convert non-negative finite FP32 scale to FP16 rounded UP (+infinity), clamped to finite max (65504.0f).
// Never produces Inf or NaN. For x == 0.0f returns 0x0000; for any x in (0, 2^-24] returns 0x0001 (2^-24).
STRATA_QSA_ENV_HD uint16_t qsa_f32_to_f16_ru_bits(float x) {
    if (!(x > 0.0f)) return 0x0000u;
    if (x >= 65504.0f) return kQsaF16MaxFiniteBits;

    const uint32_t abs_u = qsa_f32_to_bits(x) & 0x7FFFFFFFu;
    if (abs_u < 0x38800000u) {
        // Subnormal range: x < 2^-14. Smallest positive FP16 subnormal is 2^-24 (0x0001).
        const float scaled = x * 16777216.0f;  // x * 2^24 in (0, 1024)
        uint32_t m = static_cast<uint32_t>(scaled);
        if (static_cast<float>(m) < scaled) ++m;
        if (m == 0u) m = 1u;
        return static_cast<uint16_t>(m);  // if m == 1024 -> 0x0400 (exact 2^-14 normal)
    }
    const uint32_t biased = abs_u - 0x38000000u;
    uint32_t h = biased >> 13;
    if ((biased & 0x1FFFu) != 0u) ++h;
    if (h > kQsaF16MaxFiniteBits) h = kQsaF16MaxFiniteBits;
    return static_cast<uint16_t>(h);
}

// Exact IEEE/NVIDIA FP8 E4M3FN decode (S=1, E=4, M=3, bias=7, 0x7F/0xFF=NaN, max finite=448.0f).
STRATA_QSA_ENV_HD float qsa_fp8_e4m3_bits_to_f32(uint8_t bits) {
    const uint8_t mag = bits & 0x7Fu;
    if (mag == 0u) return (bits & 0x80u) ? -0.0f : 0.0f;
    if (mag == 0x7Fu) return 0.0f;  // NaN is never produced by outward-rounding encoders
    const uint32_t exp = (mag >> 3) & 0x0Fu;
    const uint32_t man = mag & 0x07u;
    float val = 0.0f;
    if (exp == 0u) {
        val = static_cast<float>(man) * (1.0f / 512.0f);  // man * 2^-9
    } else {
        const uint32_t fbits = ((exp + 120u) << 23) | (man << 20);
        val = qsa_bits_to_f32(fbits);
    }
    return (bits & 0x80u) ? -val : val;
}

// Step one representable finite FP8 E4M3 value toward +448.0f (saturating at 0x7E).
STRATA_QSA_ENV_HD uint8_t qsa_fp8_e4m3_next_up(uint8_t b) {
    if (b == kQsaFp8MaxPosBits) return kQsaFp8MaxPosBits;
    if ((b & 0x80u) == 0u) return static_cast<uint8_t>(b + 1u);
    if (b == 0x80u) return 0x01u;  // -0.0 -> +2^-9
    return static_cast<uint8_t>(b - 1u);
}

// Step one representable finite FP8 E4M3 value toward -448.0f (saturating at 0xFE).
STRATA_QSA_ENV_HD uint8_t qsa_fp8_e4m3_next_down(uint8_t b) {
    if (b == kQsaFp8MaxNegBits) return kQsaFp8MaxNegBits;
    if ((b & 0x80u) != 0u) return static_cast<uint8_t>(b + 1u);
    if (b == 0x00u) return 0x81u;  // +0.0 -> -2^-9
    return static_cast<uint8_t>(b - 1u);
}

// Directed rounding of finite FP32 x into FP8 E4M3FN, saturating to [-448.0f, +448.0f].
// round_up == true rounds toward +infinity; round_up == false rounds toward -infinity.
STRATA_QSA_ENV_HD uint8_t qsa_f32_to_fp8_e4m3_directed_bits(float x, bool round_up) {
    if (!(x == x)) return 0x00u;  // NaN guard
    if (x == 0.0f) return 0x00u;
    if (x >= 448.0f) return kQsaFp8MaxPosBits;
    if (x <= -448.0f) return kQsaFp8MaxNegBits;

    const bool neg = (x < 0.0f);
    const bool away_from_zero = (round_up != neg);
    const float ax = neg ? -x : x;
    const uint32_t fb = qsa_f32_to_bits(ax);
    const int fexp = static_cast<int>((fb >> 23) & 0xFFu) - 127;
    const uint32_t fman = fb & 0x7FFFFFu;

    uint32_t mag = 0u;
    if (fexp < -9) {
        // 0 < ax < 2^-9 (below smallest positive E4M3 subnormal)
        mag = away_from_zero ? 1u : 0u;
    } else if (fexp < -6) {
        // Subnormal range [2^-9, 2^-6): exact steps of 2^-9
        const float scaled = ax * 512.0f;  // in [1.0, 8.0)
        uint32_t m = static_cast<uint32_t>(scaled);
        if (away_from_zero && static_cast<float>(m) < scaled) ++m;
        mag = m;  // m == 8 -> 0x08 (exp=1, man=0 = 2^-6, exact)
    } else {
        // Normal range [2^-6, 448.0)
        const uint32_t e = static_cast<uint32_t>(fexp + 7);
        const uint32_t m = fman >> 20;
        const uint32_t rem = fman & 0xFFFFFu;
        mag = (e << 3) | m;
        if (away_from_zero && rem != 0u) ++mag;
        if (mag > kQsaFp8MaxPosBits) mag = kQsaFp8MaxPosBits;
    }
    if (mag == 0u) return 0x00u;
    return static_cast<uint8_t>(neg ? (0x80u | mag) : mag);
}

STRATA_QSA_ENV_HD uint8_t qsa_f32_to_fp8_e4m3_ru_bits(float x) {
    return qsa_f32_to_fp8_e4m3_directed_bits(x, true);
}

STRATA_QSA_ENV_HD uint8_t qsa_f32_to_fp8_e4m3_rd_bits(float x) {
    return qsa_f32_to_fp8_e4m3_directed_bits(x, false);
}

// Compute envelope scale (FP16 rounded up) from block max-abs `blk_am`.
// Returns 0x0000 for all-zero blocks and a positive finite FP16 >= blk_am / 448.0f otherwise.
STRATA_QSA_ENV_HD uint16_t qsa_env_scale_f16_ru(float blk_am) {
    if (!(blk_am > 0.0f)) return 0x0000u;
    // Division by 448.0f can round down by up to 0.5 ULP; nudge up by 1 ULP if sc * 448.0f < blk_am.
    uint16_t h = qsa_f32_to_f16_ru_bits(blk_am * (1.0f / 448.0f));
    while (h < kQsaF16MaxFiniteBits && qsa_f16_bits_to_f32(h) * 448.0f < blk_am) {
        ++h;
    }
    return h;
}

// Scale-verified outward rounding for env_hi: guarantees fp8_to_f32(b) * sc >= v (up to finite max).
STRATA_QSA_ENV_HD uint8_t qsa_f32_to_fp8_e4m3_ru_scaled(float v, float sc) {
    if (!(sc > 0.0f)) return 0x00u;
    uint8_t b = qsa_f32_to_fp8_e4m3_ru_bits(v / sc);
    while (b != kQsaFp8MaxPosBits && qsa_fp8_e4m3_bits_to_f32(b) * sc < v) {
        b = qsa_fp8_e4m3_next_up(b);
    }
    return b;
}

// Scale-verified outward rounding for env_lo: guarantees fp8_to_f32(b) * sc <= v (down to finite min).
STRATA_QSA_ENV_HD uint8_t qsa_f32_to_fp8_e4m3_rd_scaled(float v, float sc) {
    if (!(sc > 0.0f)) return 0x00u;
    uint8_t b = qsa_f32_to_fp8_e4m3_rd_bits(v / sc);
    while (b != kQsaFp8MaxNegBits && qsa_fp8_e4m3_bits_to_f32(b) * sc > v) {
        b = qsa_fp8_e4m3_next_down(b);
    }
    return b;
}

// Per-head upper bound with FP32 dot-product summation margin.
STRATA_QSA_ENV_HD float qsa_env_head_upper_bound(float dot_sum, float abs_sum) {
    const float upper = dot_sum + kQsaEnvDotMargin * abs_sum;
    return (upper > 0.0f) ? upper : 0.0f;
}

// Total 4-head upper bound with accumulation margin.
STRATA_QSA_ENV_HD float qsa_env_total_upper_bound(float head_sum) {
    return (head_sum > 0.0f) ? (head_sum * kQsaEnvHeadMargin) : 0.0f;
}

// Minimum number of completed 4-token blocks required from [0, n_bid) to satisfy top-`width` selection.
STRATA_QSA_ENV_HD int64_t qsa_env_needed_blocks(int64_t n_kv, int64_t n_bid, int64_t width) {
    if (n_kv <= width || width <= 0) return 0;
    const int64_t tail_w = n_kv - n_bid * kQsaEnvR;
    const int64_t need_toks = width - (tail_w > 0 ? tail_w : 0);
    if (need_toks <= 0) return 0;
    return (need_toks + kQsaEnvR - 1) / kQsaEnvR;
}

// Soundness check for Pass 2 pruning:
// `n_env` is the global envelope count over the batch's active blocks (the same count that envelope
// selection used). When envelopes were pruned (n_env > kQsaEnvTopK), Pass 2 is provably exact
// (including lowest-index tie-breaking) if it found at least `need_blocks` completed blocks strictly
// exceeding `max_pruned`. Otherwise, trigger the device-side exact fallback pass.
STRATA_QSA_ENV_HD bool qsa_env_needs_fallback(int64_t n_kv, int64_t n_bid, int64_t width, int64_t n_env,
                                              float max_pruned, int32_t pass2_strict_cnt) {
    if (n_env <= kQsaEnvTopK) return false;
    if (max_pruned <= -1.0e29f) return false;  // no envelope was pruned
    const int64_t need_blocks = qsa_env_needed_blocks(n_kv, n_bid, width);
    if (need_blocks <= 0) return false;
    return static_cast<int64_t>(pass2_strict_cnt) < need_blocks;
}

}  // namespace strata::q4lite::gpu
