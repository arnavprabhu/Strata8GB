// src/q4lite/q4_sealkv_math.hpp - Shared host/device math and cell-routing helpers for SealKV
// (q4_sealkv_bw.cu and tests/q4lite/q4_sealkv_math_test.cpp). No CUDA/HIP runtime dependency.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SEALKV_HD __host__ __device__ __forceinline__
#else
#define STRATA_SEALKV_HD inline
#endif

namespace strata::q4lite {

inline constexpr int kSealBlockToks = 16;
inline constexpr int kSealSinkToks  = 128;
inline constexpr int kSealRingToks  = 256;
inline constexpr int kSealLagToks   = 32;  // > kAttnVerifyMax (16) so speculative tokens are never sealed

// Packed on-device 16-token x 128-dim block layouts (16-byte aligned, multiple of 16 bytes so per-cell byte rate is integer):
//   Seal4: 2B mean_scale + 2B pad + 64B mean_q4 + 32B tok_std[16] + 1024B codes[16][64] + 12B pad = 1136 B (= 71 B/tok/half)
//   Seal2: 2B mean_scale + 2B pad + 64B mean_q4 + 32B tok_std[16] +  512B codes[16][32] + 12B pad =  624 B (= 39 B/tok/half)
struct alignas(16) SealBlock4 {
    uint16_t mean_scale_f16;
    uint16_t pad0;
    uint8_t  mean_q4[64];
    uint16_t tok_std_f16[16];
    uint8_t  codes[16 * 64];
    uint8_t  pad1[12];
};
static_assert(sizeof(SealBlock4) == 1136, "SealBlock4 size");

struct alignas(16) SealBlock2 {
    uint16_t mean_scale_f16;
    uint16_t pad0;
    uint8_t  mean_q4[64];
    uint16_t tok_std_f16[16];
    uint8_t  codes[16 * 32];
    uint8_t  pad1[12];
};
static_assert(sizeof(SealBlock2) == 624, "SealBlock2 size");

inline constexpr size_t sealkv_block_bytes(int bits) {
    return bits == 2 ? sizeof(SealBlock2) : sizeof(SealBlock4);
}
// Bytes per token per pool (K or V) across all `nkv` heads of `hd` dims (hd must be a multiple of 128):
inline constexpr size_t sealkv_per_cell_bytes(int nkv, int hd, int bits) {
    return (size_t) nkv * (size_t) (hd / 128) * (sealkv_block_bytes(bits) / kSealBlockToks);
}
// Fixed per-layer auxiliary FP16 sink (128 tok) + ring (256 tok) + sealed_until scalar (16 B aligned):
inline constexpr size_t sealkv_aux_bytes(int nkv, int hd) {
    const size_t sink_one = ((size_t) kSealSinkToks * nkv * hd * 2 + 15) & ~size_t(15);
    const size_t ring_one = ((size_t) kSealRingToks * nkv * hd * 2 + 15) & ~size_t(15);
    return 2 * sink_one + 2 * ring_one + 16;
}

inline constexpr float kSealFwht128Norm = 0.08838834764831845f;  // 1 / sqrt(128)

inline constexpr float kSealLloyd2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
inline constexpr float kSealLloyd4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};
// Midpoints between consecutive Lloyd-Max centroids for exact nearest-centroid quantization.
inline constexpr float kSealMid2[3] = {-0.9816f, 0.0f, 0.9816f};
inline constexpr float kSealMid4[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f,
     0.0f,
     0.2582f,  0.5224f,  0.79955f,  1.09925f,  1.4371f,  1.8435f,  2.4008f
};

STRATA_SEALKV_HD float seal_sign(int d) {
    return (((static_cast<uint32_t>(d) * 0x9E3779B1u) >> 7) & 1u) ? -1.0f : 1.0f;
}

STRATA_SEALKV_HD uint32_t seal_quant_lloyd2(float z) {
    uint32_t c = 0;
    c += (z >= -0.9816f);
    c += (z >=  0.0f);
    c += (z >=  0.9816f);
    return c;
}

STRATA_SEALKV_HD uint32_t seal_quant_lloyd4(float z) {
    // Function-local constexpr table ensures safe dynamic indexing in CUDA/HIP device code.
    constexpr float mid4[15] = {
        -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f,
         0.0f,
         0.2582f,  0.5224f,  0.79955f,  1.09925f,  1.4371f,  1.8435f,  2.4008f
    };
    // 4-step binary search over 15 sorted midpoints (exact nearest Lloyd-Max centroid).
    int lo = 0;
    if (z >= mid4[lo + 7]) lo += 8;
    if (z >= mid4[lo + 3]) lo += 4;
    if (z >= mid4[lo + 1]) lo += 2;
    if (z >= mid4[lo])     lo += 1;
    return static_cast<uint32_t>(lo);
}

STRATA_SEALKV_HD float seal_dequant_lloyd2(uint32_t code) {
    constexpr float lut[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    return lut[code & 3u];
}

STRATA_SEALKV_HD float seal_dequant_lloyd4(uint32_t code) {
    constexpr float lut[16] = {
        -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
         0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
    };
    return lut[code & 15u];
}

// Normalized 128-point FWHT in place: exact involution (H = H^T = H^-1), matching warp_fwht128.
STRATA_SEALKV_HD void seal_fwht128_inplace(float x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= kSealFwht128Norm;
}

// Forward orthogonal transform: H * D * x (Rademacher sign flip followed by normalized FWHT-128).
STRATA_SEALKV_HD void seal_rotate128(const float in[128], float out[128]) {
    for (int d = 0; d < 128; ++d) out[d] = in[d] * seal_sign(d);
    seal_fwht128_inplace(out);
}

// Inverse orthogonal transform: D * H * y (normalized FWHT-128 followed by Rademacher sign flip).
STRATA_SEALKV_HD void seal_unrotate128(const float in[128], float out[128]) {
    for (int d = 0; d < 128; ++d) out[d] = in[d];
    seal_fwht128_inplace(out);
    for (int d = 0; d < 128; ++d) out[d] *= seal_sign(d);
}

// Physical storage routing for a selected cell index `c`.
// Note: tree verification remaps logical cells >= pos0 to provisional physical slots `pos0 + anc[d]`
// which can exceed logical `n_kv = pos0 + depth + 1`, so routing only rejects `c < 0`.
enum class SealCellSource : uint8_t {
    Invalid = 0,
    Sink    = 1,
    Sealed  = 2,
    Ring    = 3,
};

struct SealCellRoute {
    SealCellSource source;
    int index;  // Sink: cell [0..127]; Sealed: block (c >> 4); Ring: slot (c & 255)
    int sub;    // Sealed: token sub-index (c & 15); 0 otherwise
};

STRATA_SEALKV_HD SealCellRoute sealkv_route_cell(int c, int sealed_until) {
    if (c < 0) return {SealCellSource::Invalid, -1, 0};
    if (c < kSealSinkToks) return {SealCellSource::Sink, c, 0};
    if (c < sealed_until) return {SealCellSource::Sealed, c >> 4, c & (kSealBlockToks - 1)};
    return {SealCellSource::Ring, c & (kSealRingToks - 1), 0};
}

STRATA_SEALKV_HD int sealkv_target_sealed_until(int end_pos) {
    const int lagged = (end_pos - kSealLagToks) & ~(kSealBlockToks - 1);
    return (lagged > kSealSinkToks) ? lagged : kSealSinkToks;
}

// Portable IEEE-754 FP32 <-> FP16 round-to-nearest-even helpers for host parity tests.
inline uint16_t sealkv_f32_to_f16_rn_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                           // Inf
    }
    if (abs_u > 0x477FEFFFu) return static_cast<uint16_t>(sign | 0x7C00u);      // overflow -> Inf
    if (abs_u < 0x38800000u) {
        // Subnormal or zero in FP16
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const int exp = static_cast<int>(abs_u >> 23) - 127;
        const uint32_t man = (abs_u & 0x7FFFFFu) | 0x800000u;
        const int shift = -14 - exp + 13;  // shift right to align bit 0 with 2^-24
        const uint32_t round_bit = 1u << (shift - 1);
        uint32_t hman = man >> shift;
        const uint32_t rem = man & ((round_bit << 1) - 1u);
        if (rem > round_bit || (rem == round_bit && (hman & 1u))) ++hman;
        return static_cast<uint16_t>(sign | hman);
    }
    const uint32_t biased = abs_u - 0x38000000u;
    const uint32_t h_raw = biased >> 13;
    const uint32_t rem = biased & 0x1FFFu;
    const uint32_t rounded = h_raw + ((rem > 0x1000u || (rem == 0x1000u && (h_raw & 1u))) ? 1u : 0u);
    return static_cast<uint16_t>(sign | rounded);
}

inline float sealkv_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            float v = static_cast<float>(man) * (1.0f / 16777216.0f);  // man * 2^-24
            return (sign != 0u) ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace strata::q4lite
