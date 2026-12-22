// src/quant/x86/dot_avx2.cpp - the AVX2 tier of the quant layer's dot kernels.
//
// What is here: the registration table of the Avx2 contract (the plain kernels `avx2::dot_<N>` come from x86_dots.inc, which is included below
// and is also each optimised kernel's bit oracle) and Strata's optimised kernels
//
//     dot_{q4_0_q8_0, q4_1_q8_1, q5_0_q8_0, q5_1_q8_1, q8_0_q8_0, iq4_nl_q8_0, mxfp4_q8_0, q4_K_q8_K, q5_K_q8_K, q6_K_q8_K, iq1_m_q8_K, iq2_xxs_q8_K, iq2_xs_q8_K, iq3_xxs_q8_K, iq3_s_q8_K, iq4_xs_q8_K}_opt  one weight row x one activation row
//     dot_{q2_0_q8_0, q4_0_q8_0, q4_1_q8_1, q5_0_q8_0, q5_1_q8_1, q8_0_q8_0, iq4_nl_q8_0, mxfp4_q8_0, q2_K_q8_K, q3_K_q8_K, q4_K_q8_K, q6_K_q8_K, iq3_xxs_q8_K, iq3_s_q8_K, iq4_xs_q8_K}_x4_avx2  four weight rows x one activation row
//     dot_iq3_s_q8_K_mt_avx2                                                                          multi-token shared-decode row range
//
// All of them compute the same bits as the plain kernel of the same name.  What was measured on the plain kernels (probe_*.cpp / model_*.cpp in
// tests/clean_p2) and is reproduced here:
//   * The integer part of a block is exact and lands in 8 int32 lanes: lane l holds the products of elements 4l .. 4l+3 of every 32-element group
//     (Q6_K adds its bias term, -32 * scale * bsums, to lane t / 2 for sub-block t; Q4_K keeps 4 min lanes (sub-block pairs), Q5_K one min sum).
//   * The float part per block is acc[l] = fma(D, float(lane l), acc[l]) with D = float(d_w) * d_a (IQ3_XXS: times 0.25), blocks in order.
//   * Q5_K keeps its single min sum in a scalar float updated by ordinary C arithmetic (accm + dm * mtot), which the compiler fuses or not exactly as it
//     does in the plain kernel of the same translation unit (GCC / Clang fuse, MSVC does not): bit identity holds under either.
//   * The 8 float lanes are added as ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)); Q4_K / Q5_K subtract their min part (4 lanes added as
//     (m0 + m2) + (m1 + m3), or one float) from that sum.
//   * Where a kernel moves the sign of a weight (or of a grid sign) onto the activation with the usual abs / sign trick, an activation of -128
//     wraps; that is part of the bits and is kept (Q8_0, IQ4_XS, IQ3_XXS).  Q6_K / Q4_K / Q5_K weights are unsigned and have no such effect.
// The float chain acc = fma(D, lanes, acc) is sequential per row (it is the contract); the integer work of a block does not depend on it, so the
// blocks' integer parts overlap in the out-of-order core.
// Compiled with AVX2 + FMA + F16C only (no EVEX / ZMM instruction), MSVC-compatible intrinsics only.
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define D2_UNROLL4 _Pragma("GCC unroll 4")
#define D2_UNROLL8 _Pragma("GCC unroll 8")
#else
#define D2_UNROLL4
#define D2_UNROLL8
#endif

namespace strata::quant {
namespace avx2 {

#include "x86_helpers.inc"
#include "x86_dots.inc"

namespace d2_ {

// ---- small helpers ---------------------------------------------------------------------------------------------------------------------------

// ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)): the lane order of the Avx2 contract
inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // (v0+v4, v1+v5, v2+v6, v3+v7)
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));                                    // (a0+a2, a1+a3, ..)
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// (m0 + m2) + (m1 + m3)
inline float tree4(__m128 a) {
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

inline uint64_t ld64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

// u8 x s8 products of 32 bytes -> int16 pair sums -> (times 16 x int16 scales) int32 lanes of 4 products
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }

// a block's float accumulation step: acc += D * float(lanes), fused
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

#ifndef D2_NO_PREFETCH
inline void prefetch1(const void* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
}
inline void prefetch2(const uint8_t* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
    _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
}
#else
inline void prefetch1(const void*) {}
inline void prefetch2(const uint8_t*) {}
#endif

// Q4_K / Q5_K 6-bit scales and mins of a block (12 bytes at s12). Returns mins as 8 x uint32 in YMM and writes scales as 8 x int16 in XMM (no stack store-forwarding stall).
inline __m256i unpack_scales_mins_reg(const uint8_t* s12, __m128i& sc16) {
    const uint32_t u0 = ld32(s12), u1 = ld32(s12 + 4), u2 = ld32(s12 + 8);
    const uint32_t sc_lo = u0 & 0x3f3f3f3fu;
    const uint32_t m_lo = u1 & 0x3f3f3f3fu;
    const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    sc16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
    return _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
}

template <int J>
inline __m256i bcast_i16_lane(__m128i v) {
    if constexpr (J == 0) return _mm256_broadcastw_epi16(v);
    else return _mm256_broadcastw_epi16(_mm_bsrli_si128(v, 2 * J));
}

// the min products of a block: lane j = m_j * B_j with B_j = bsums[2j] + bsums[2j+1] added as 16-bit integers (8 x int32)
inline __m256i min_products(__m256i m32, const uint8_t* bsums) {
    const __m256i bs = ld256(bsums);
    return _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), m32);   // the high half of each pair is multiplied by 0
}
// Q4_K: the four min lanes m_{2k} B_{2k} + m_{2k+1} B_{2k+1} sit in the even lanes (the odd lanes hold unused values)
inline __m256i min_lanes4(__m256i mm, const uint8_t* bsums) {
    const __m256i p = min_products(mm, bsums);
    return _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
}
// (k0 + k2) + (k1 + k3) of the four min lanes held in the even lanes of v
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // lanes 0+4, 1+5, 2+6, 3+7
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));                              // (0+4) + (2+6)
}

inline __m256i bcast16p(const uint32_t* p) { return _mm256_set1_epi32((int)*p); }

// ============================================================================================================================================
// Q8_0 x Q8_0 : 34-byte blocks of 32 elements
// ============================================================================================================================================
inline __m256i q8_0_lanes(const uint8_t* w, const uint8_t* y) {
    const __m256i x = ld256(w + 2);
    const __m256i ax = _mm256_sign_epi8(x, x);                   // |x| (128 for -128, read as unsigned)
    const __m256i sy = _mm256_sign_epi8(ld256(y + 2), x);        // y with the sign of x (a y of -128 under a negative x wraps)
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
}

// ============================================================================================================================================
// Q4_K / Q5_K x Q8_K : 144 / 176-byte blocks of 256 elements; activation block 292 bytes (d float, qs[256], bsums[16] int16)
// ============================================================================================================================================
// sub-blocks j = 2g (low nibbles of qs[32g .. 32g+31]) and 2g+1 (high nibbles); aq = the activation's qs
template <int G>
inline void q4_pair(const uint8_t* wq, __m128i sc16, const uint8_t* aq, __m256i lowmask, __m256i& s0, __m256i& s1) {
    const __m256i q = ld256(wq + 32 * G);
    const __m256i lo = _mm256_and_si256(q, lowmask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
    s0 = _mm256_add_epi32(s0, madd_group(lo, ld256(aq + 64 * G), bcast_i16_lane<2 * G>(sc16)));
    s1 = _mm256_add_epi32(s1, madd_group(hi, ld256(aq + 64 * G + 32), bcast_i16_lane<2 * G + 1>(sc16)));
}

inline __m256i q4_K_lanes(const uint8_t* wq, __m128i sc16, const uint8_t* aq) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    q4_pair<0>(wq, sc16, aq, lowmask, s0, s1);
    q4_pair<1>(wq, sc16, aq, lowmask, s0, s1);
    q4_pair<2>(wq, sc16, aq, lowmask, s0, s1);
    q4_pair<3>(wq, sc16, aq, lowmask, s0, s1);
    return _mm256_add_epi32(s0, s1);
}

// the fifth bit of sub-block J: bit J of qh[l] for element l of the 32-group, moved to bit 4
template <int J>
inline __m256i q5_bit(__m256i qh) {
    const __m256i sh = (J <= 4) ? _mm256_slli_epi16(qh, 4 - (J <= 4 ? J : 4)) : _mm256_srli_epi16(qh, (J > 4 ? J : 4) - 4);
    return _mm256_and_si256(sh, _mm256_set1_epi8(0x10));
}

template <int G>
inline void q5_pair(const uint8_t* wq, __m256i qh, __m128i sc16, const uint8_t* aq, __m256i& s0, __m256i& s1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i q = ld256(wq + 32 * G);
    const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, lowmask), q5_bit<2 * G>(qh));
    const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask), q5_bit<2 * G + 1>(qh));
    s0 = _mm256_add_epi32(s0, madd_group(lo, ld256(aq + 64 * G), bcast_i16_lane<2 * G>(sc16)));
    s1 = _mm256_add_epi32(s1, madd_group(hi, ld256(aq + 64 * G + 32), bcast_i16_lane<2 * G + 1>(sc16)));
}

inline __m256i q5_K_lanes(const uint8_t* qh_p, const uint8_t* wq, __m128i sc16, const uint8_t* aq) {
    const __m256i qh = ld256(qh_p);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    q5_pair<0>(wq, qh, sc16, aq, s0, s1);
    q5_pair<1>(wq, qh, sc16, aq, s0, s1);
    q5_pair<2>(wq, qh, sc16, aq, s0, s1);
    q5_pair<3>(wq, qh, sc16, aq, s0, s1);
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks: ql[128], qh[64], scales[16] int8, d half
// ============================================================================================================================================
inline __m256i q6_K_lanes(const uint8_t* xb, const uint8_t* yb) {
    const uint8_t* ql = xb;
    const uint8_t* qh = xb + 128;
    alignas(32) int16_t sc16[16];
    const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
    _mm256_store_si256((__m256i*)sc16, sc16v);
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    // scale pair (sc[s0], sc[s0+1]) broadcast as 32 bits, then word 0 to the low lane and word 1 to the high lane
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int h = 0; h < 2; ++h) {
        const __m256i a = ld256(ql + 64 * h);          // low nibbles: group 0, high nibbles: group 2
        const __m256i b = ld256(ql + 64 * h + 32);     // low nibbles: group 1, high nibbles: group 3
        const __m256i hb = ld256(qh + 32 * h);         // two high bits for each of the four groups
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
        const uint8_t* aq = yb + 4 + 128 * h;
        int32_t pr[4];
        std::memcpy(&pr[0], &sc16[8 * h + 0], 4);
        std::memcpy(&pr[1], &sc16[8 * h + 2], 4);
        std::memcpy(&pr[2], &sc16[8 * h + 4], 4);
        std::memcpy(&pr[3], &sc16[8 * h + 6], 4);
        s0 = _mm256_add_epi32(s0, madd_group(q0, ld256(aq), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[0]), pick)));
        s1 = _mm256_add_epi32(s1, madd_group(q1, ld256(aq + 32), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[1]), pick)));
        s0 = _mm256_add_epi32(s0, madd_group(q2, ld256(aq + 64), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[2]), pick)));
        s1 = _mm256_add_epi32(s1, madd_group(q3, ld256(aq + 96), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[3]), pick)));
    }
    // bias: -32 * sum over sub-block pairs of scale_t * bsums_t, lane t / 2
    const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
    return _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
}

// ============================================================================================================================================
// IQ4_XS x Q8_K : 136-byte blocks: d half, scales_h u16, scales_l[4], qs[128]
// ============================================================================================================================================
// the eight group scales (ls - 32) as int16
inline __m128i iq4_xs_scales(const uint8_t* xb) {
    const __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)ld32(xb + 4)), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)ld16(xb + 2)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                                          _mm256_set1_epi32(3)), 4);
    const __m256i v = _mm256_sub_epi32(_mm256_or_si256(lo, hi), _mm256_set1_epi32(32));
    return _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

inline __m256i iq4_group(__m256i kv, const uint8_t* ay, __m256i scale16) {
    const __m256i ax = _mm256_sign_epi8(kv, kv);
    const __m256i sy = _mm256_sign_epi8(ld256(ay), kv);
    return madd_group(ax, sy, scale16);
}

template <int K>
inline void iq4_pair(const uint8_t* xb, const uint8_t* aq, __m256i table, __m256i lowmask, __m128i lsv, __m256i& s0, __m256i& s1) {
    const __m256i raw = ld256(xb + 8 + 32 * K);
    const __m256i lo = _mm256_shuffle_epi8(table, _mm256_and_si256(raw, lowmask));
    const __m256i hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(raw, 4), lowmask));
    const __m256i kv0 = _mm256_permute2x128_si256(lo, hi, 0x20);
    const __m256i kv1 = _mm256_permute2x128_si256(lo, hi, 0x31);
    s0 = _mm256_add_epi32(s0, iq4_group(kv0, aq + 64 * K, bcast_i16_lane<2 * K>(lsv)));
    s1 = _mm256_add_epi32(s1, iq4_group(kv1, aq + 64 * K + 32, bcast_i16_lane<2 * K + 1>(lsv)));
}

inline __m256i iq4_xs_lanes(const uint8_t* xb, const uint8_t* aq) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m128i lsv = iq4_xs_scales(xb);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    iq4_pair<0>(xb, aq, table, lowmask, lsv, s0, s1);
    iq4_pair<1>(xb, aq, table, lowmask, lsv, s0, s1);
    iq4_pair<2>(xb, aq, table, lowmask, lsv, s0, s1);
    iq4_pair<3>(xb, aq, table, lowmask, lsv, s0, s1);
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// Q2_0 x Q8_0 : 18-byte blocks of 64 2-bit values (2 x 32-element Q8_0 activation blocks)
// ============================================================================================================================================
inline void unpack_q2_0(const uint8_t* codes, __m256i& lo, __m256i& hi) {
    const __m128i b = _mm_loadu_si128((const __m128i*)codes);
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i c0 = _mm_and_si128(b, m3);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
    const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);   // bytes 0..7
    const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);   // bytes 8..15
    lo = _mm256_set_m128i(_mm_unpackhi_epi16(a0, a1), _mm_unpacklo_epi16(a0, a1));  // values 0..31
    hi = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1), _mm_unpacklo_epi16(b0, b1));  // values 32..63
}

// Unpack two 16-byte Q2_0 blocks simultaneously in 256-bit lanes to halve port-5 shuffle pressure.
inline void unpack_q2_0_x2(const uint8_t* codes0, const uint8_t* codes1,
                           __m256i& lo0, __m256i& hi0, __m256i& lo1, __m256i& hi1) {
    const __m256i b = _mm256_set_m128i(_mm_loadu_si128((const __m128i*)codes1), _mm_loadu_si128((const __m128i*)codes0));
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i c0 = _mm256_and_si256(b, m3);
    const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), m3);
    const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), m3);
    const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(b, 6), m3);
    const __m256i a0 = _mm256_unpacklo_epi8(c0, c1), a1 = _mm256_unpacklo_epi8(c2, c3);
    const __m256i b0 = _mm256_unpackhi_epi8(c0, c1), b1 = _mm256_unpackhi_epi8(c2, c3);
    const __m256i u0 = _mm256_unpacklo_epi16(a0, a1);  // lane0: blk0[0..15],  lane1: blk1[0..15]
    const __m256i u1 = _mm256_unpackhi_epi16(a0, a1);  // lane0: blk0[16..31], lane1: blk1[16..31]
    const __m256i u2 = _mm256_unpacklo_epi16(b0, b1);  // lane0: blk0[32..47], lane1: blk1[32..47]
    const __m256i u3 = _mm256_unpackhi_epi16(b0, b1);  // lane0: blk0[48..63], lane1: blk1[48..63]
    lo0 = _mm256_permute2x128_si256(u0, u1, 0x20);
    lo1 = _mm256_permute2x128_si256(u0, u1, 0x31);
    hi0 = _mm256_permute2x128_si256(u2, u3, 0x20);
    hi1 = _mm256_permute2x128_si256(u2, u3, 0x31);
}

// Reduce two 8-lane int32 vectors to a pair of floats (lane 0 = sum(i0), lane 2 = sum(i1)) without GPR crossings.
inline __m128 hsum_i32_pair_ps(__m256i i0, __m256i i1) {
    const __m128i a0 = _mm_add_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i b = _mm_add_epi32(_mm_unpacklo_epi64(a0, a1), _mm_unpackhi_epi64(a0, a1));
    const __m128i c = _mm_add_epi32(b, _mm_shuffle_epi32(b, 0xb1));
    return _mm_cvtepi32_ps(c);
}

inline void acc_q2_0_block(float& sumf, float d0, float d1_0, float d1_1, float fs0, float fs1) {
    float f0 = d1_0 * fs0;
    STRATA_NOFUSE(f0);
    float f1 = d1_1 * fs1;
    STRATA_NOFUSE(f1);
    float sumi = 0.0f;
    sumi += f0;
    sumi += f1;
    float prod = d0 * sumi;
    STRATA_NOFUSE(prod);
    sumf += prod;
}

// ============================================================================================================================================
// IQ1_M x Q8_K : 56-byte blocks: qs[32], qh[16], scales[8] (16 x 3-bit sub-scales + fp16 d in top nibbles)
// ============================================================================================================================================
inline __m256i iq1_m_scales_and_d(const uint8_t* scb, uint16_t& d16) {
    const uint16_t sc0 = ld16(scb), sc1 = ld16(scb + 2), sc2 = ld16(scb + 4), sc3 = ld16(scb + 6);
    d16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half.
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256i scales = _mm256_set1_epi64x((long long)ld64(scb));
    scales = _mm256_srlv_epi64(scales, scales_shift);
    return _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
}

inline void iq1_m_grid_pair(const uint8_t* qs, uint32_t qh32, __m256i& g1, __m256i& g2) {
    const uint64_t qs64 = ld64(qs);
    const uint32_t i0 = (uint32_t)(qs64 & 0xffu) | ((qh32 << 8) & 0x700u);
    const uint32_t i1 = (uint32_t)((qs64 >> 8) & 0xffu) | ((qh32 << 4) & 0x700u);
    const uint32_t i2 = (uint32_t)((qs64 >> 16) & 0xffu) | (qh32 & 0x700u);
    const uint32_t i3 = (uint32_t)((qs64 >> 24) & 0xffu) | ((qh32 >> 4) & 0x700u);
    const uint32_t i4 = (uint32_t)((qs64 >> 32) & 0xffu) | ((qh32 >> 8) & 0x700u);
    const uint32_t i5 = (uint32_t)((qs64 >> 40) & 0xffu) | ((qh32 >> 12) & 0x700u);
    const uint32_t i6 = (uint32_t)((qs64 >> 48) & 0xffu) | ((qh32 >> 16) & 0x700u);
    const uint32_t i7 = (uint32_t)(qs64 >> 56) | ((qh32 >> 20) & 0x700u);
    g1 = _mm256_set_epi64x((long long)iq1s_grid[i3], (long long)iq1s_grid[i2], (long long)iq1s_grid[i1], (long long)iq1s_grid[i0]);
    g2 = _mm256_set_epi64x((long long)iq1s_grid[i7], (long long)iq1s_grid[i6], (long long)iq1s_grid[i5], (long long)iq1s_grid[i4]);
}

inline void iq1_m_delta_neg(uint32_t qh32, __m256i& neg1, __m256i& neg2) {
    const __m256i sgn_shift = _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    const __m256i d32 = _mm256_srai_epi32(_mm256_sllv_epi32(_mm256_set1_epi32((int)qh32), sgn_shift), 31);
    neg1 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(d32));
    neg2 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(d32, 1));
}

// ============================================================================================================================================
// IQ2_XS x Q8_K : 74-byte blocks: d half, qs[32] uint16 (9-bit grid idx + 7-bit sign idx), scales[8] (two 4-bit scales per byte)
// ============================================================================================================================================
// Unpack 8 scale bytes into 16 x int16: low 128-bit lane holds lo_0..7, high 128-bit lane holds hi_0..7 (each 2*nibble + 1).
inline __m256i iq2_xs_scales(const uint8_t* scb) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i raw = _mm_loadl_epi64((const __m128i*)scb);
    const __m128i lo8 = _mm_and_si128(raw, m0f);
    const __m128i hi8 = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    const __m256i sc = _mm256_set_m128i(_mm_cvtepu8_epi16(hi8), _mm_cvtepu8_epi16(lo8));
    return _mm256_add_epi16(_mm256_slli_epi16(sc, 1), _mm256_set1_epi16(1));
}

}  // namespace d2_

// ============================================================================================================================================
// the kernels
// ============================================================================================================================================
void dot_q2_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK2_0 == 0);
    const int nb = n / QK2_0;
    const block_q2_0* STRATA_RESTRICT x = (const block_q2_0*)vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;

    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float sumf = 0.0f;

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        __m256i q0a, q1a, q0b, q1b;
        d2_::unpack_q2_0_x2(x[i + 0].qs, x[i + 1].qs, q0a, q1a, q0b, q1b);

        const __m256i y0a = _mm256_loadu_si256((const __m256i*)y[2 * i + 0].qs);
        const __m256i y1a = _mm256_loadu_si256((const __m256i*)y[2 * i + 1].qs);
        const __m256i y0b = _mm256_loadu_si256((const __m256i*)y[2 * i + 2].qs);
        const __m256i y1b = _mm256_loadu_si256((const __m256i*)y[2 * i + 3].qs);

        // |maddubs(q, y)| <= 768, |maddubs(1, y)| <= 256, difference <= 512: exact in int16 (including y == -128)
        const __m256i p0a = _mm256_sub_epi16(_mm256_maddubs_epi16(q0a, y0a), _mm256_maddubs_epi16(ones8, y0a));
        const __m256i p1a = _mm256_sub_epi16(_mm256_maddubs_epi16(q1a, y1a), _mm256_maddubs_epi16(ones8, y1a));
        const __m256i p0b = _mm256_sub_epi16(_mm256_maddubs_epi16(q0b, y0b), _mm256_maddubs_epi16(ones8, y0b));
        const __m256i p1b = _mm256_sub_epi16(_mm256_maddubs_epi16(q1b, y1b), _mm256_maddubs_epi16(ones8, y1b));

        const __m128 fsa = d2_::hsum_i32_pair_ps(_mm256_madd_epi16(p0a, ones16), _mm256_madd_epi16(p1a, ones16));
        const __m128 fsb = d2_::hsum_i32_pair_ps(_mm256_madd_epi16(p0b, ones16), _mm256_madd_epi16(p1b, ones16));

        d2_::acc_q2_0_block(sumf, h2f(x[i + 0].d), h2f(y[2 * i + 0].d), h2f(y[2 * i + 1].d),
                            _mm_cvtss_f32(fsa), _mm_cvtss_f32(_mm_movehl_ps(fsa, fsa)));
        d2_::acc_q2_0_block(sumf, h2f(x[i + 1].d), h2f(y[2 * i + 2].d), h2f(y[2 * i + 3].d),
                            _mm_cvtss_f32(fsb), _mm_cvtss_f32(_mm_movehl_ps(fsb, fsb)));
    }
    for (; i < nb; ++i) {
        __m256i q0, q1;
        d2_::unpack_q2_0(x[i].qs, q0, q1);
        const __m256i y0 = _mm256_loadu_si256((const __m256i*)y[2 * i + 0].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i*)y[2 * i + 1].qs);
        const __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(q0, y0), _mm256_maddubs_epi16(ones8, y0));
        const __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(q1, y1), _mm256_maddubs_epi16(ones8, y1));
        const __m128 fs = d2_::hsum_i32_pair_ps(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
        d2_::acc_q2_0_block(sumf, h2f(x[i].d), h2f(y[2 * i + 0].d), h2f(y[2 * i + 1].d),
                            _mm_cvtss_f32(fs), _mm_cvtss_f32(_mm_movehl_ps(fs, fs)));
    }

    *s = sumf;
}

void dot_q2_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK2_0 == 0);
    const int nb = n / QK2_0;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_q2_0* rows[4] = {
        (const block_q2_0*)(wb + 0 * row_bytes),
        (const block_q2_0*)(wb + 1 * row_bytes),
        (const block_q2_0*)(wb + 2 * row_bytes),
        (const block_q2_0*)(wb + 3 * row_bytes),
    };
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)a;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    // Group each 16-byte lane by mod-4 index: [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]
    const __m256i shuf_p = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < nb; ++i) {
        const __m256i y0 = _mm256_loadu_si256((const __m256i*)y[2 * i + 0].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i*)y[2 * i + 1].qs);
        const float d1_0 = h2f(y[2 * i + 0].d);
        const float d1_1 = h2f(y[2 * i + 1].d);

        // Deinterleave y0 and y1 into 4 bit-plane vectors once across all 4 rows (eliminates weight interleaves).
        const __m256i sy0 = _mm256_shuffle_epi8(y0, shuf_p);
        const __m256i sy1 = _mm256_shuffle_epi8(y1, shuf_p);
        const __m128i t0 = _mm_unpacklo_epi32(_mm256_castsi256_si128(sy0), _mm256_extracti128_si256(sy0, 1));
        const __m128i t1 = _mm_unpackhi_epi32(_mm256_castsi256_si128(sy0), _mm256_extracti128_si256(sy0, 1));
        const __m128i u0 = _mm_unpacklo_epi32(_mm256_castsi256_si128(sy1), _mm256_extracti128_si256(sy1, 1));
        const __m128i u1 = _mm_unpackhi_epi32(_mm256_castsi256_si128(sy1), _mm256_extracti128_si256(sy1, 1));
        const __m256i yp0 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(t0, u0));
        const __m256i yp1 = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(t0, u0));
        const __m256i yp2 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(t1, u1));
        const __m256i yp3 = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(t1, u1));

        // Activation byte sums per half-block (in lanes 0 and 2 of each 128-bit lane, matching row sums below).
        const __m256i ys = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_maddubs_epi16(ones8, yp0), _mm256_maddubs_epi16(ones8, yp1)),
            _mm256_add_epi16(_mm256_maddubs_epi16(ones8, yp2), _mm256_maddubs_epi16(ones8, yp3)));
        const __m256i yi = _mm256_madd_epi16(ys, ones16);

        // Process 2 rows per 256-bit vector: 4 planes summed in int16 (max 4 * 768 = 3072, exact in int16).
        for (int g = 0; g < 2; ++g) {
            const int r0 = 2 * g + 0;
            const int r1 = 2 * g + 1;
            const __m256i b = _mm256_set_m128i(_mm_loadu_si128((const __m128i*)rows[r1][i].qs),
                                               _mm_loadu_si128((const __m128i*)rows[r0][i].qs));
            const __m256i c0 = _mm256_and_si256(b, m3);
            const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), m3);
            const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), m3);
            const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(b, 6), m3);
            const __m256i p = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_maddubs_epi16(c0, yp0), _mm256_maddubs_epi16(c1, yp1)),
                _mm256_add_epi16(_mm256_maddubs_epi16(c2, yp2), _mm256_maddubs_epi16(c3, yp3)));
            const __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(p, ones16), yi);
            const __m256i h = _mm256_add_epi32(d, _mm256_shuffle_epi32(d, 0xb1));
            const __m128 fs0 = _mm_cvtepi32_ps(_mm256_castsi256_si128(h));
            const __m128 fs1 = _mm_cvtepi32_ps(_mm256_extracti128_si256(h, 1));
            d2_::acc_q2_0_block(sumf[r0], h2f(rows[r0][i].d), d1_0, d1_1,
                                _mm_cvtss_f32(fs0), _mm_cvtss_f32(_mm_movehl_ps(fs0, fs0)));
            d2_::acc_q2_0_block(sumf[r1], h2f(rows[r1][i].d), d1_0, d1_1,
                                _mm_cvtss_f32(fs1), _mm_cvtss_f32(_mm_movehl_ps(fs1, fs1)));
        }
    }

    for (int r = 0; r < 4; ++r) out[r] = sumf[r];
}
void dot_q8_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 34;
        const uint8_t* yb = y + (size_t)i * 34;
        const float D = h2f(d2_::ld16(xb)) * h2f(d2_::ld16(yb));
        acc = d2_::acc_step(acc, D, d2_::q8_0_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q8_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 32;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 34;
        const float dy = h2f(d2_::ld16(yb));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 34;
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * dy, d2_::q8_0_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

namespace d2_ {
// one Q4_K block of one row against the activation block: float accumulators updated
inline void q4_K_block(const uint8_t* xb, const uint8_t* yb, __m256& acc, __m256& accm) {
    const float da = ldf(yb);
    __m128i sc16;
    const __m256i m = unpack_scales_mins_reg(xb + 4, sc16);
    acc = acc_step(acc, h2f(ld16(xb)) * da, q4_K_lanes(xb + 16, sc16, yb + 4));
#ifndef D2_NO_MIN
    const float dm = h2f(ld16(xb + 2)) * da;
    accm = _mm256_fmadd_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(min_lanes4(m, yb + 260)), accm);
#endif
}
}  // namespace d2_

void dot_q4_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        d2_::prefetch2(x + (size_t)(i + 3) * 144);
        d2_::q4_K_block(x + (size_t)i * 144, y + (size_t)i * 292, acc, accm);
    }
    *s = d2_::tree8(acc) - d2_::tree4_even(accm);
}

void dot_q4_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 accm[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            d2_::prefetch2(w0 + r * row_bytes + (size_t)(i + 2) * 144);
            d2_::q4_K_block(w0 + r * row_bytes + (size_t)i * 144, yb, acc[r], accm[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]) - d2_::tree4_even(accm[r]);
}

void dot_q5_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    float accm = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 176;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 176);
        const float da = d2_::ldf(yb);
        __m128i sc16;
        const __m256i m = d2_::unpack_scales_mins_reg(xb + 4, sc16);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * da, d2_::q5_K_lanes(xb + 16, xb + 48, sc16, yb + 4));
        // the min part of Q5_K is one integer per block: sum_j m_j * (bsums[2j] + bsums[2j+1])
        const __m256i p = d2_::min_products(m, yb + 260);
        const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
        const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
        // plain C arithmetic on purpose: the plain kernel's scalar tail contracts into an fma exactly where the translation unit's flags allow it
        // (GCC / Clang here, not MSVC), and this must follow the same flags
        const float dm = h2f(d2_::ld16(xb + 2)) * da;
#if defined(__FMA__) && (defined(__GNUC__) || defined(__clang__)) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__))
        accm = __builtin_fmaf(dm, (float)mtot, accm);
#else
        accm = accm + dm * (float)mtot;
#endif
    }
    *s = d2_::tree8(acc) - accm;
}

void dot_q6_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 210;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 210);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb + 208)) * d2_::ldf(yb), d2_::q6_K_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q6_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 210;
            d2_::prefetch2(xb + 2 * 210);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb + 208)) * da, d2_::q6_K_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

void dot_iq4_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 136;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 136);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb), d2_::iq4_xs_lanes(xb, yb + 4));
    }
    *s = d2_::tree8(acc);
}

void dot_iq4_xs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 136;
            d2_::prefetch2(xb + 2 * 136);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da, d2_::iq4_xs_lanes(xb, yb + 4));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

namespace d2_ {

// 4-bit odd scale table (2*s + 1 for s in 0..15): memory-broadcast vpbroadcastw avoids 2 Port-5 uops (vmovd + vpbroadcastw) per group.
alignas(32) static const int16_t k_iq3_scales[16] = {
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
};

// Hardware vpgatherdd is fast on Intel 12th-14th gen+ (Alder/Raptor/Meteor/Arrow Lake, which all report AVX-VNNI and are immune to Downfall/GDS)
// and slower than GPR loads on AMD Zen 2/3/4 or Downfall-mitigated Skylake-Rocket Lake.  STRATA_IQ3S_GATHER=0|1 overrides.
inline bool iq3_use_gather() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_IQ3S_GATHER");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return caps().avx_vnni;
    }();
    return on;
}

inline __m256i iq3_xxs_lanes(const uint8_t* xb, const uint8_t* aq, bool use_gather) {
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL8
    for (int g = 0; g < 8; ++g) {
        const uint32_t wg = ld32(xb + 66 + 4 * g);
        const uint8_t* ip = xb + 2 + 8 * g;   // 8 grid points of 4 values (value k of a point in byte k of the 32-bit table entry)
        __m256i grid;
        if (use_gather) {
            const __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)ip));
            grid = _mm256_i32gather_epi32((const int*)iq3xxs_grid, idx, 4);
        } else {
            const __m128i g0 = _mm_set_epi32((int)iq3xxs_grid[ip[3]], (int)iq3xxs_grid[ip[2]], (int)iq3xxs_grid[ip[1]], (int)iq3xxs_grid[ip[0]]);
            const __m128i g1 = _mm_set_epi32((int)iq3xxs_grid[ip[7]], (int)iq3xxs_grid[ip[6]], (int)iq3xxs_grid[ip[5]], (int)iq3xxs_grid[ip[4]]);
            grid = _mm256_set_m128i(g1, g0);
        }
        // the signs of the four runs of 8 elements: ksigns64 spreads a sign byte to 8 bytes of 00 / ff
        const __m256i neg = _mm256_set_epi64x((long long)ksigns64[(wg >> 21) & 127], (long long)ksigns64[(wg >> 14) & 127],
                                              (long long)ksigns64[(wg >> 7) & 127], (long long)ksigns64[wg & 127]);
        const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(ld256(aq + 32 * g), neg), neg);   // -y where neg (a y of -128 wraps)
        const __m256i t = madd_group(grid, sy, _mm256_set1_epi16(k_iq3_scales[wg >> 28]));
        if (g & 1) s1 = _mm256_add_epi32(s1, t); else s0 = _mm256_add_epi32(s0, t);
    }
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// IQ3_S x Q8_K : 110-byte blocks: d half (0), qs[64] (2), qh[8] (66), signs[32] (74), scales[4] (106)
// Eliminates the 32-byte store -> 4-byte load forwarding stall (`union index_t`) in x86_dots.inc::dot_iq3_s_q8_K.
// Bit-exact against avx2::dot_iq3_s_q8_K for all inputs (including -128 activation wrap).
// ============================================================================================================================================
inline __m256i iq3_s_sign_mask(const uint8_t* signs4, __m256i mask1, __m256i mask2) {
    const __m256i aux = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(signs4)), mask1), mask2);
    return _mm256_cmpeq_epi8(aux, mask2);
}

inline __m256i iq3_s_grid_gpr64(const uint8_t* qs, uint32_t qh_byte) {
    const uint32_t h0 = (qh_byte << 8) & 256u;
    const uint32_t h1 = (qh_byte << 7) & 256u;
    const uint32_t h2 = (qh_byte << 6) & 256u;
    const uint32_t h3 = (qh_byte << 5) & 256u;
    const uint32_t h4 = (qh_byte << 4) & 256u;
    const uint32_t h5 = (qh_byte << 3) & 256u;
    const uint32_t h6 = (qh_byte << 2) & 256u;
    const uint32_t h7 = (qh_byte << 1) & 256u;
    const uint64_t g01 = (uint64_t)iq3s_grid[qs[0] | h0] | ((uint64_t)iq3s_grid[qs[1] | h1] << 32);
    const uint64_t g23 = (uint64_t)iq3s_grid[qs[2] | h2] | ((uint64_t)iq3s_grid[qs[3] | h3] << 32);
    const uint64_t g45 = (uint64_t)iq3s_grid[qs[4] | h4] | ((uint64_t)iq3s_grid[qs[5] | h5] << 32);
    const uint64_t g67 = (uint64_t)iq3s_grid[qs[6] | h6] | ((uint64_t)iq3s_grid[qs[7] | h7] << 32);
    return _mm256_set_epi64x((long long)g67, (long long)g45, (long long)g23, (long long)g01);
}

inline __m256i iq3_s_lanes_gpr64(const uint8_t* xb, const uint8_t* aq, __m256i mask1, __m256i mask2) {
    const uint8_t* qs = xb + 2;
    const uint8_t* qh = xb + 66;
    const uint8_t* signs = xb + 74;
    const uint8_t* scales = xb + 106;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int g = 0; g < 4; ++g) {
        const uint8_t sc = scales[g];
        const __m256i q2_0 = iq3_s_grid_gpr64(qs + 16 * g, qh[2 * g]);
        const __m256i q2_1 = iq3_s_grid_gpr64(qs + 16 * g + 8, qh[2 * g + 1]);
        const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
        const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
        const __m256i q8s_0 = _mm256_sub_epi8(_mm256_xor_si256(neg0, ld256(aq + 64 * g)), neg0);
        const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(neg1, ld256(aq + 64 * g + 32)), neg1);
        s0 = _mm256_add_epi32(s0, madd_group(q2_0, q8s_0, _mm256_set1_epi16(k_iq3_scales[sc & 0xf])));
        s1 = _mm256_add_epi32(s1, madd_group(q2_1, q8s_1, _mm256_set1_epi16(k_iq3_scales[sc >> 4])));
    }
    return _mm256_add_epi32(s0, s1);
}

inline __m256i iq3_s_lanes_gather(const uint8_t* xb, const uint8_t* aq,
                                  __m256i mask1, __m256i mask2,
                                  __m256i idx_shift, __m256i idx_mask) {
    const uint8_t* qs = xb + 2;
    const uint8_t* signs = xb + 74;
    const uint8_t* scales = xb + 106;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        __m256i qhv = _mm256_set1_epi32((int)ld32(xb + 66 + 4 * half));
        for (int p = 0; p < 2; ++p) {
            const int g = 2 * half + p;
            const uint8_t sc = scales[g];
            const __m256i lo0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g)));
            const __m256i hi0 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
            const __m256i q2_0 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo0, hi0), 4);
            qhv = _mm256_srli_epi32(qhv, 8);

            const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g + 8)));
            const __m256i hi1 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
            const __m256i q2_1 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo1, hi1), 4);
            if (p == 0) qhv = _mm256_srli_epi32(qhv, 8);

            const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
            const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
            const __m256i q8s_0 = _mm256_sub_epi8(_mm256_xor_si256(neg0, ld256(aq + 64 * g)), neg0);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(neg1, ld256(aq + 64 * g + 32)), neg1);
            s0 = _mm256_add_epi32(s0, madd_group(q2_0, q8s_0, _mm256_set1_epi16(k_iq3_scales[sc & 0xf])));
            s1 = _mm256_add_epi32(s1, madd_group(q2_1, q8s_1, _mm256_set1_epi16(k_iq3_scales[sc >> 4])));
        }
    }
    return _mm256_add_epi32(s0, s1);
}

// Multi-token bit-exact IQ3_S row kernel: decodes each weight block's grid & sign masks ONCE for T tokens (T in 1..4).
template <int T, bool UseGather>
inline void iq3_s_row_mt_T(int nb, const uint8_t* STRATA_RESTRICT w, const uint8_t* const* STRATA_RESTRICT acts,
                           float* STRATA_RESTRICT out_t,
                           __m256i mask1, __m256i mask2, __m256i idx_shift, __m256i idx_mask) {
    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = w + (size_t)i * 110;
        prefetch2(xb + 3 * 110);
        const float dw = h2f(ld16(xb));
        const uint8_t* qs = xb + 2;
        const uint8_t* qh = xb + 66;
        const uint8_t* signs = xb + 74;
        const uint8_t* scales = xb + 106;
        __m256i sum[T];
        for (int t = 0; t < T; ++t) sum[t] = _mm256_setzero_si256();
        const size_t yoff = (size_t)i * 292;

        for (int half = 0; half < 2; ++half) {
            __m256i qhv = UseGather ? _mm256_set1_epi32((int)ld32(qh + 4 * half)) : _mm256_setzero_si256();
            for (int p = 0; p < 2; ++p) {
                const int g = 2 * half + p;
                const uint8_t sc = scales[g];

                __m256i q2_0;
                if constexpr (UseGather) {
                    const __m256i lo0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g)));
                    const __m256i hi0 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
                    q2_0 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo0, hi0), 4);
                    qhv = _mm256_srli_epi32(qhv, 8);
                } else {
                    q2_0 = iq3_s_grid_gpr64(qs + 16 * g, qh[2 * g]);
                }
                const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
                const __m256i sc0 = _mm256_set1_epi16(k_iq3_scales[sc & 0xf]);
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = ld256(acts[t] + yoff + 4 + 64 * g);
                    const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(neg0, q8), neg0);
                    sum[t] = _mm256_add_epi32(sum[t], madd_group(q2_0, q8s, sc0));
                }

                __m256i q2_1;
                if constexpr (UseGather) {
                    const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g + 8)));
                    const __m256i hi1 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
                    q2_1 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo1, hi1), 4);
                    if (p == 0) qhv = _mm256_srli_epi32(qhv, 8);
                } else {
                    q2_1 = iq3_s_grid_gpr64(qs + 16 * g + 8, qh[2 * g + 1]);
                }
                const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
                const __m256i sc1 = _mm256_set1_epi16(k_iq3_scales[sc >> 4]);
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = ld256(acts[t] + yoff + 4 + 64 * g + 32);
                    const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(neg1, q8), neg1);
                    sum[t] = _mm256_add_epi32(sum[t], madd_group(q2_1, q8s, sc1));
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            acc[t] = acc_step(acc[t], dw * ldf(acts[t] + yoff), sum[t]);
        }
    }
    for (int t = 0; t < T; ++t) out_t[t] = tree8(acc[t]);
}

template <bool UseGather>
void iq3_s_mt_rows_impl(int n, const uint8_t* w0, size_t row_bytes, const void* const* acts, int nt,
                        float* const* out, int r0, int r1, float scale) {
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w0 + (size_t)r * row_bytes;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const uint8_t* ap[4] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1],
                                    (const uint8_t*)acts[t + 2], (const uint8_t*)acts[t + 3]};
            float v[4];
            iq3_s_row_mt_T<4, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
            out[t + 2][r] = v[2] * scale;
            out[t + 3][r] = v[3] * scale;
        }
        const int rem = nt - t;
        if (rem == 3) {
            const uint8_t* ap[3] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1], (const uint8_t*)acts[t + 2]};
            float v[3];
            iq3_s_row_mt_T<3, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
            out[t + 2][r] = v[2] * scale;
        } else if (rem == 2) {
            const uint8_t* ap[2] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1]};
            float v[2];
            iq3_s_row_mt_T<2, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
        } else if (rem == 1) {
            const uint8_t* ap[1] = {(const uint8_t*)acts[t]};
            float v[1];
            iq3_s_row_mt_T<1, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t][r] = v[0] * scale;
        }
    }
}

}  // namespace d2_

// ============================================================================================================================================
// IQ3_XXS x Q8_K : 98-byte blocks: d half, 64 grid indices, 8 x uint32 (four 7-bit sign indices + a 4-bit scale)
// ============================================================================================================================================
void dot_iq3_xxs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const bool use_gather = d2_::iq3_use_gather();
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 98;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 98);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb) * 0.25f, d2_::iq3_xxs_lanes(xb, yb + 4, use_gather));
    }
    *s = d2_::tree8(acc);
}

// ============================================================================================================================================
// IQ1_M x Q8_K : 56-byte blocks: qs[32], qh[16], scales[8]
// ============================================================================================================================================
void dot_iq1_m_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / QK_K;

    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i two8 = _mm256_set1_epi8(2);
    const __m256i base_idx1 = _mm256_set1_epi16(0x0100);
    const __m256i base_idx2 = _mm256_add_epi8(base_idx1, _mm256_set1_epi8(8));

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 56;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 4 * 56);

        uint16_t d16 = 0;
        const __m256i scales = d2_::iq1_m_scales_and_d(xb + 48, d16);
        __m256i sidx1 = base_idx1;
        __m256i sidx2 = base_idx2;

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        D2_UNROLL4
        for (int it = 0; it < 4; ++it) {
            const uint32_t qh32 = d2_::ld32(xb + 32 + 4 * it);
            __m256i g1, g2, neg1, neg2;
            d2_::iq1_m_grid_pair(xb + 8 * it, qh32, g1, g2);
            d2_::iq1_m_delta_neg(qh32, neg1, neg2);

            const __m256i q8_1 = d2_::ld256(yb + 4 + 64 * it);
            const __m256i q8_2 = d2_::ld256(yb + 4 + 64 * it + 32);

            // Grid values are in {-1, 0, +1}, so |g| == g & 1 (uses all ALU ports).
            const __m256i dot1 = _mm256_maddubs_epi16(_mm256_and_si256(g1, one8), _mm256_sign_epi8(q8_1, g1));
            const __m256i dot2 = _mm256_maddubs_epi16(_mm256_and_si256(g2, one8), _mm256_sign_epi8(q8_2, g2));
            const __m256i dot3 = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(q8_1, _mm256_or_si256(neg1, one8)));
            const __m256i dot4 = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(q8_2, _mm256_or_si256(neg2, one8)));

            const __m256i scale1 = _mm256_shuffle_epi8(scales, sidx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, sidx2);
            sidx1 = _mm256_add_epi8(sidx1, two8);
            sidx2 = _mm256_add_epi8(sidx2, two8);

            const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
            const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
            const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
            const __m256i p4 = _mm256_madd_epi16(dot4, scale2);

            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));
        }

        const float d = d2_::ldf(yb) * h2f(d16);
        accum1 = d2_::acc_step(accum1, d, sumi1);
        accum2 = d2_::acc_step(accum2, d, sumi2);
    }

    *s = d2_::tree8(accum1) + IQ1M_DELTA * d2_::tree8(accum2);
}

void dot_iq1_m_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    assert(n % QK_K == 0);
    const uint8_t* w0 = (const uint8_t*)w_base;
    const uint8_t* y = (const uint8_t*)a;
    const int nb = n / QK_K;

    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i mone16 = _mm256_set1_epi16(1);
    const __m256i v_m128 = _mm256_set1_epi8((char)0x80);
    const __m256i two8 = _mm256_set1_epi8(2);
    const __m256i base_idx1 = _mm256_set1_epi16(0x0100);
    const __m256i base_idx2 = _mm256_add_epi8(base_idx1, _mm256_set1_epi8(8));

    __m256 accum1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 accum2[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);

        // Precompute activation pair sums once per block for all 4 rows.
        // Detect any -128 byte once per block so the common [-127, 127] path avoids per-row sign/maddubs on the delta term.
        alignas(32) int16_t p_pos[8][16];
        __m256i any_m128 = _mm256_setzero_si256();
        D2_UNROLL8
        for (int c = 0; c < 8; ++c) {
            const __m256i q8c = d2_::ld256(yb + 4 + 32 * c);
            any_m128 = _mm256_or_si256(any_m128, _mm256_cmpeq_epi8(q8c, v_m128));
            _mm256_store_si256((__m256i*)p_pos[c], _mm256_maddubs_epi16(one8, q8c));
        }
        const bool has_m128 = !_mm256_testz_si256(any_m128, any_m128);

        if (!has_m128) {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 56;
                d2_::prefetch2(xb + 4 * 56);

                uint16_t d16 = 0;
                const __m256i scales = d2_::iq1_m_scales_and_d(xb + 48, d16);
                __m256i sidx1 = base_idx1;
                __m256i sidx2 = base_idx2;

                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                D2_UNROLL4
                for (int it = 0; it < 4; ++it) {
                    const uint32_t qh32 = d2_::ld32(xb + 32 + 4 * it);
                    __m256i g1, g2, neg1, neg2;
                    d2_::iq1_m_grid_pair(xb + 8 * it, qh32, g1, g2);
                    d2_::iq1_m_delta_neg(qh32, neg1, neg2);

                    const __m256i q8_1 = d2_::ld256(yb + 4 + 64 * it);
                    const __m256i q8_2 = d2_::ld256(yb + 4 + 64 * it + 32);

                    const __m256i dot1 = _mm256_maddubs_epi16(_mm256_and_si256(g1, one8), _mm256_sign_epi8(q8_1, g1));
                    const __m256i dot2 = _mm256_maddubs_epi16(_mm256_and_si256(g2, one8), _mm256_sign_epi8(q8_2, g2));

                    const __m256i scale1 = _mm256_shuffle_epi8(scales, sidx1);
                    const __m256i scale2 = _mm256_shuffle_epi8(scales, sidx2);
                    sidx1 = _mm256_add_epi8(sidx1, two8);
                    sidx2 = _mm256_add_epi8(sidx2, two8);

                    const __m256i sscale1 = _mm256_sign_epi16(scale1, _mm256_or_si256(neg1, mone16));
                    const __m256i sscale2 = _mm256_sign_epi16(scale2, _mm256_or_si256(neg2, mone16));

                    const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
                    const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_load_si256((const __m256i*)p_pos[2 * it]), sscale1);
                    const __m256i p4 = _mm256_madd_epi16(_mm256_load_si256((const __m256i*)p_pos[2 * it + 1]), sscale2);

                    sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));
                }

                const float d = da * h2f(d16);
                accum1[r] = d2_::acc_step(accum1[r], d, sumi1);
                accum2[r] = d2_::acc_step(accum2[r], d, sumi2);
            }
        } else {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 56;
                d2_::prefetch2(xb + 2 * 56);

                uint16_t d16 = 0;
                const __m256i scales = d2_::iq1_m_scales_and_d(xb + 48, d16);
                __m256i sidx1 = base_idx1;
                __m256i sidx2 = base_idx2;

                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                D2_UNROLL4
                for (int it = 0; it < 4; ++it) {
                    const uint32_t qh32 = d2_::ld32(xb + 32 + 4 * it);
                    __m256i g1, g2, neg1, neg2;
                    d2_::iq1_m_grid_pair(xb + 8 * it, qh32, g1, g2);
                    d2_::iq1_m_delta_neg(qh32, neg1, neg2);

                    const __m256i q8_1 = d2_::ld256(yb + 4 + 64 * it);
                    const __m256i q8_2 = d2_::ld256(yb + 4 + 64 * it + 32);

                    const __m256i dot1 = _mm256_maddubs_epi16(_mm256_and_si256(g1, one8), _mm256_sign_epi8(q8_1, g1));
                    const __m256i dot2 = _mm256_maddubs_epi16(_mm256_and_si256(g2, one8), _mm256_sign_epi8(q8_2, g2));
                    const __m256i dot3 = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(q8_1, _mm256_or_si256(neg1, one8)));
                    const __m256i dot4 = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(q8_2, _mm256_or_si256(neg2, one8)));

                    const __m256i scale1 = _mm256_shuffle_epi8(scales, sidx1);
                    const __m256i scale2 = _mm256_shuffle_epi8(scales, sidx2);
                    sidx1 = _mm256_add_epi8(sidx1, two8);
                    sidx2 = _mm256_add_epi8(sidx2, two8);

                    const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
                    const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
                    const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
                    const __m256i p4 = _mm256_madd_epi16(dot4, scale2);

                    sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));
                }

                const float d = da * h2f(d16);
                accum1[r] = d2_::acc_step(accum1[r], d, sumi1);
                accum2[r] = d2_::acc_step(accum2[r], d, sumi2);
            }
        }
    }

    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(accum1[r]) + IQ1M_DELTA * d2_::tree8(accum2[r]);
}

// ============================================================================================================================================
// IQ2_XXS x Q8_K : 66-byte blocks: d half, qs[32] uint16 (8 groups of 4 grid index bytes + 4-byte packed signs & scale)
// ============================================================================================================================================
void dot_iq2_xxs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / QK_K;
    const uint64_t* signs64 = (const uint64_t*)keven_signs_q2xs;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 66;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 4 * 66);

        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        D2_UNROLL8
        for (int g = 0; g < 8; ++g) {
            const uint8_t* qp = xb + 2 + 8 * g;
            const uint32_t idx = d2_::ld32(qp);
            const uint32_t wg = d2_::ld32(qp + 4);
            const __m256i q2 = _mm256_set_epi64x(
                (long long)iq2xxs_grid[idx >> 24],
                (long long)iq2xxs_grid[(idx >> 16) & 0xffu],
                (long long)iq2xxs_grid[(idx >> 8) & 0xffu],
                (long long)iq2xxs_grid[idx & 0xffu]);
            const __m256i s2 = _mm256_set_epi64x(
                (long long)signs64[(wg >> 21) & 127u],
                (long long)signs64[(wg >> 14) & 127u],
                (long long)signs64[(wg >> 7) & 127u],
                (long long)signs64[wg & 127u]);
            const __m256i q8s = _mm256_sign_epi8(d2_::ld256(yb + 4 + 32 * g), s2);
            const __m256i p = d2_::madd_group(q2, q8s, _mm256_set1_epi16((short)(2 * (wg >> 28) + 1)));
            if (g & 1) s1 = _mm256_add_epi32(s1, p); else s0 = _mm256_add_epi32(s0, p);
        }

        const float d = h2f(d2_::ld16(xb)) * d2_::ldf(yb);
        accumf = d2_::acc_step(accumf, d, _mm256_add_epi32(s0, s1));
    }

    *s = 0.125f * d2_::tree8(accumf);
}

// ============================================================================================================================================
// IQ2_XS x Q8_K : 74-byte blocks: d half, qs[32] uint16 (9-bit grid idx + 7-bit sign idx), scales[8]
// ============================================================================================================================================
void dot_iq2_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / QK_K;
    const uint64_t* signs64 = (const uint64_t*)keven_signs_q2xs;
    const __m256i base_sidx = _mm256_set1_epi16(0x0100);
    const __m256i two8 = _mm256_set1_epi8(2);

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 74;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 4 * 74);

        const __m256i scales = d2_::iq2_xs_scales(xb + 66);
        __m256i sidx = base_sidx;
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        D2_UNROLL8
        for (int g = 0; g < 8; ++g) {
            const uint64_t q64 = d2_::ld64(xb + 2 + 8 * g);
            const uint32_t w0 = (uint32_t)(q64 & 0xffffu);
            const uint32_t w1 = (uint32_t)((q64 >> 16) & 0xffffu);
            const uint32_t w2 = (uint32_t)((q64 >> 32) & 0xffffu);
            const uint32_t w3 = (uint32_t)(q64 >> 48);
            const __m256i q2 = _mm256_set_epi64x(
                (long long)iq2xs_grid[w3 & 511u],
                (long long)iq2xs_grid[w2 & 511u],
                (long long)iq2xs_grid[w1 & 511u],
                (long long)iq2xs_grid[w0 & 511u]);
            const __m256i s2 = _mm256_set_epi64x(
                (long long)signs64[w3 >> 9],
                (long long)signs64[w2 >> 9],
                (long long)signs64[w1 >> 9],
                (long long)signs64[w0 >> 9]);
            const __m256i q8s = _mm256_sign_epi8(d2_::ld256(yb + 4 + 32 * g), s2);
            const __m256i sc = _mm256_shuffle_epi8(scales, sidx);
            sidx = _mm256_add_epi8(sidx, two8);
            const __m256i p = d2_::madd_group(q2, q8s, sc);
            if (g & 1) s1 = _mm256_add_epi32(s1, p); else s0 = _mm256_add_epi32(s0, p);
        }

        const float d = h2f(d2_::ld16(xb)) * d2_::ldf(yb);
        accumf = d2_::acc_step(accumf, d, _mm256_add_epi32(s0, s1));
    }

    *s = 0.125f * d2_::tree8(accumf);
}

// ============================================================================================================================================
// MXFP4 x Q8_0 : 17-byte blocks: e8m0 scale + qs[16]
// ============================================================================================================================================
void dot_mxfp4_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*)vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;
    const int nb = n / QK_MXFP4;

    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_fp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 8 < nb) d2_::prefetch1(&x[ib + 8]);
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
        const __m256i nib_1 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q4bits_1, 4), q4bits_1), m4b);
        const __m256i nib_2 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q4bits_2, 4), q4bits_2), m4b);
        const __m256i q4b_1 = _mm256_shuffle_epi8(lut, nib_1);
        const __m256i q4b_2 = _mm256_shuffle_epi8(lut, nib_2);
        const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
        const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
        const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
        const __m256 scale0 = _mm256_set1_ps(h2f(y[ib + 0].d) * e8m0_to_fp32_half(x[ib + 0].e));
        const __m256 scale1 = _mm256_set1_ps(h2f(y[ib + 1].d) * e8m0_to_fp32_half(x[ib + 1].e));
        accum1 = _mm256_fmadd_ps(scale0, _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(scale1, _mm256_cvtepi32_ps(p_2), accum2);
    }

    float sumf = d2_::tree8(_mm256_add_ps(accum1, accum2));

    for (; ib < nb; ++ib) {
        const float d = h2f(y[ib].d) * e8m0_to_fp32_half(x[ib].e);
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4 / 2; ++j) {
            sumi1 += y[ib].qs[j + 0] * kvalues_fp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4 / 2] * kvalues_fp4[x[ib].qs[j] >> 4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void dot_mxfp4_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const int nb = n / QK_MXFP4;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_mxfp4* x0 = (const block_mxfp4*)(wb + 0 * row_bytes);
    const block_mxfp4* x1 = (const block_mxfp4*)(wb + 1 * row_bytes);
    const block_mxfp4* x2 = (const block_mxfp4*)(wb + 2 * row_bytes);
    const block_mxfp4* x3 = (const block_mxfp4*)(wb + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;

    static constexpr uint8_t kFp4Plus12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0,
    };
    const __m256i lut_u = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kFp4Plus12));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();
    __m256 a2_0 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();

    auto step_block = [&](int k, __m256& r0, __m256& r1, __m256& r2, __m256& r3) {
        const float dy = h2f(y[k].d);
        const __m256i q8 = _mm256_loadu_si256((const __m256i*)y[k].qs);
        const __m256i is_m128 = _mm256_cmpeq_epi8(q8, _mm256_set1_epi8((char)0x80));
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(_mm256_testz_si256(is_m128, is_m128), 1)) {
#else
        if (_mm256_testz_si256(is_m128, is_m128)) {
#endif
            const __m256i bias = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(12), q8), mone);
            auto row_fast = [&](const block_mxfp4& blk, __m256& acc) {
                const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
                const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
                const __m256i u = _mm256_shuffle_epi8(lut_u, nib);
                const __m256i p = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(u, q8), mone), bias);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dy * e8m0_to_fp32_half(blk.e)), _mm256_cvtepi32_ps(p), acc);
            };
            row_fast(x0[k], r0);
            row_fast(x1[k], r1);
            row_fast(x2[k], r2);
            row_fast(x3[k], r3);
        } else {
            const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_fp4));
            auto row_slow = [&](const block_mxfp4& blk, __m256& acc) {
                const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
                const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
                const __m256i q4 = _mm256_shuffle_epi8(lut_s, nib);
                const __m256i p = _mm256_madd_epi16(mul_add_epi8(q4, q8), mone);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dy * e8m0_to_fp32_half(blk.e)), _mm256_cvtepi32_ps(p), acc);
            };
            row_slow(x0[k], r0);
            row_slow(x1[k], r1);
            row_slow(x2[k], r2);
            row_slow(x3[k], r3);
        }
    };

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 8 < nb) {
            d2_::prefetch1(&x0[ib + 8]);
            d2_::prefetch1(&x1[ib + 8]);
            d2_::prefetch1(&x2[ib + 8]);
            d2_::prefetch1(&x3[ib + 8]);
        }
        step_block(ib + 0, a1_0, a1_1, a1_2, a1_3);
        step_block(ib + 1, a2_0, a2_1, a2_2, a2_3);
    }

    const block_mxfp4* rows[4] = {x0, x1, x2, x3};
    const __m256 sums[4] = {
        _mm256_add_ps(a1_0, a2_0),
        _mm256_add_ps(a1_1, a2_1),
        _mm256_add_ps(a1_2, a2_2),
        _mm256_add_ps(a1_3, a2_3),
    };
    for (int r = 0; r < 4; ++r) {
        float sumf = d2_::tree8(sums[r]);
        const block_mxfp4* xr = rows[r];
        for (int t = ib; t < nb; ++t) {
            const float d = h2f(y[t].d) * e8m0_to_fp32_half(xr[t].e);
            int sumi1 = 0;
            int sumi2 = 0;
            for (int j = 0; j < QK_MXFP4 / 2; ++j) {
                sumi1 += y[t].qs[j + 0] * kvalues_fp4[xr[t].qs[j] & 0xf];
                sumi2 += y[t].qs[j + QK_MXFP4 / 2] * kvalues_fp4[xr[t].qs[j] >> 4];
            }
            sumf += d * (sumi1 + sumi2);
        }
        out[r] = sumf;
    }
}

// ============================================================================================================================================
// Q4_0 x Q8_0 : 18-byte blocks (d half + qs[16]) against 34-byte Q8_0 blocks (d half + qs[32])
// ============================================================================================================================================
void dot_q4_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*)vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;
    const int nb = n / QK8_0;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i eight8 = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto step2 = [&](int ib, __m256& acc) {
        const __m128i raw0 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i raw1 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i qx0 = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw0, 4), raw0), m4b), eight8);
        const __m256i qx1 = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw1, 4), raw1), m4b), eight8);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
        const __m256i lanes0 = _mm256_madd_epi16(mul_add_epi8(qx0, qy0), ones16);
        const __m256i lanes1 = _mm256_madd_epi16(mul_add_epi8(qx1, qy1), ones16);
        acc = d2_::acc_step(acc, h2f(x[ib + 0].d) * h2f(y[ib + 0].d), lanes0);
        acc = d2_::acc_step(acc, h2f(x[ib + 1].d) * h2f(y[ib + 1].d), lanes1);
    };

    __m256 acc = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 16 < nb; ib += 2) {
        d2_::prefetch1(&x[ib + 16]);
        step2(ib, acc);
    }
    for (; ib + 1 < nb; ib += 2) {
        step2(ib, acc);
    }
    if (ib < nb) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)x[ib].qs);
        const __m256i qx = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b), eight8);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        const __m256i lanes = _mm256_madd_epi16(mul_add_epi8(qx, qy), ones16);
        acc = d2_::acc_step(acc, h2f(x[ib].d) * h2f(y[ib].d), lanes);
    }
    *s = d2_::tree8(acc);
}

void dot_q2_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const uint8_t* STRATA_RESTRICT w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m256i sh0 = get_scale_shuffle_q3k(0);
    const __m256i sh1 = get_scale_shuffle_q3k(1);
    const __m256i sh2 = get_scale_shuffle_q3k(2);
    const __m256i sh3 = get_scale_shuffle_q3k(3);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const __m256i bsums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const int8_t* q8 = y[i].qs;
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)(q8 +   0));
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(q8 +  32));
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(q8 +  64));
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)(q8 +  96));
        const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)(q8 + 128));
        const __m256i q8_5 = _mm256_loadu_si256((const __m256i*)(q8 + 160));
        const __m256i q8_6 = _mm256_loadu_si256((const __m256i*)(q8 + 192));
        const __m256i q8_7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xp = w0 + r * row_bytes + (size_t)i * sizeof(block_q2_K);
            d2_::prefetch2(xp + 2 * sizeof(block_q2_K));
            const block_q2_K& xb = *(const block_q2_K*)xp;
            const float d = dy * h2f(xb.d);
            const float dmin = -dy * h2f(xb.dmin);
            const __m128i ms = _mm_loadu_si128((const __m128i*)xb.scales);
            const __m128i sc8 = _mm_and_si128(ms, m4);
            const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
            const __m256i prod = _mm256_madd_epi16(_mm256_cvtepi8_epi16(mn8), bsums);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[r]);

            const __m256i all_sc = _mm256_cvtepi8_epi16(sc8);
            const __m128i l_sc = _mm256_castsi256_si128(all_sc);
            const __m128i h_sc = _mm256_extracti128_si256(all_sc, 1);
            const __m256i sc_lo = MM256_SET_M128I(l_sc, l_sc);
            const __m256i sc_hi = MM256_SET_M128I(h_sc, h_sc);

            const __m256i qb0 = _mm256_loadu_si256((const __m256i*)(xb.qs));
            __m256i p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh0), _mm256_maddubs_epi16(_mm256_and_si256(qb0, m3), q8_0));
            __m256i p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh1), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1));
            __m256i p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh2), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2));
            __m256i p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh3), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3));
            __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));

            const __m256i qb1 = _mm256_loadu_si256((const __m256i*)(xb.qs + 32));
            __m256i p4 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh0), _mm256_maddubs_epi16(_mm256_and_si256(qb1, m3), q8_4));
            __m256i p5 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh1), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5));
            __m256i p6 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh2), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6));
            __m256i p7 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh3), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7)));

            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_q3_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const uint8_t* STRATA_RESTRICT w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m256i b0 = _mm256_set1_epi8(1 << 0);
    const __m256i b1 = _mm256_set1_epi8(1 << 1);
    const __m256i b2 = _mm256_set1_epi8(1 << 2);
    const __m256i b3 = _mm256_set1_epi8(1 << 3);
    const __m256i b4 = _mm256_set1_epi8(1 << 4);
    const __m256i b5 = _mm256_set1_epi8(1 << 5);
    const __m256i b6 = _mm256_set1_epi8(1 << 6);
    const __m256i b7 = _mm256_set1_epi8((char)(1u << 7));
    const __m256i sh0 = get_scale_shuffle_q3k(0);
    const __m256i sh1 = get_scale_shuffle_q3k(1);
    const __m256i sh2 = get_scale_shuffle_q3k(2);
    const __m256i sh3 = get_scale_shuffle_q3k(3);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const int8_t* q8 = y[i].qs;
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)(q8 +   0));
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(q8 +  32));
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(q8 +  64));
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)(q8 +  96));
        const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)(q8 + 128));
        const __m256i q8_5 = _mm256_loadu_si256((const __m256i*)(q8 + 160));
        const __m256i q8_6 = _mm256_loadu_si256((const __m256i*)(q8 + 192));
        const __m256i q8_7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xp = w0 + r * row_bytes + (size_t)i * sizeof(block_q3_K);
            d2_::prefetch2(xp + 2 * sizeof(block_q3_K));
            const block_q3_K& xb = *(const block_q3_K*)xp;
            const float d = dy * h2f(xb.d);

            uint32_t aux[3];
            std::memcpy(aux, xb.scales, 12);
            __m128i sc128 = _mm_set_epi32(
                (int)(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int)(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int)((aux[1] & kmask2)        | (((aux[2] >> 2) & kmask1) << 4)),
                (int)((aux[0] & kmask2)        | (((aux[2] >> 0) & kmask1) << 4)));
            sc128 = _mm_sub_epi8(sc128, m32);
            const __m256i all_sc = _mm256_cvtepi8_epi16(sc128);
            const __m128i l_sc = _mm256_castsi256_si128(all_sc);
            const __m128i h_sc = _mm256_extracti128_si256(all_sc, 1);
            const __m256i sc_lo = MM256_SET_M128I(l_sc, l_sc);
            const __m256i sc_hi = MM256_SET_M128I(h_sc, h_sc);

            const __m256i hb = _mm256_loadu_si256((const __m256i*)xb.hmask);
            const __m256i qb0 = _mm256_loadu_si256((const __m256i*)(xb.qs));

            const __m256i h0 = _mm256_slli_epi16(_mm256_andnot_si256(hb, b0), 2);
            const __m256i h1 = _mm256_slli_epi16(_mm256_andnot_si256(hb, b1), 1);
            const __m256i h2 = _mm256_andnot_si256(hb, b2);
            const __m256i h3 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b3), 1);

            __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb0, m3), q8_0), _mm256_maddubs_epi16(h0, q8_0));
            __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1), _mm256_maddubs_epi16(h1, q8_1));
            __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2), _mm256_maddubs_epi16(h2, q8_2));
            __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3), _mm256_maddubs_epi16(h3, q8_3));

            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh0), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh1), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh2), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh3), p3);
            __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));

            const __m256i qb1 = _mm256_loadu_si256((const __m256i*)(xb.qs + 32));
            const __m256i h4 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b4), 2);
            const __m256i h5 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b5), 3);
            const __m256i h6 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b6), 4);
            const __m256i h7 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b7), 5);

            __m256i p4 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb1, m3), q8_4), _mm256_maddubs_epi16(h4, q8_4));
            __m256i p5 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5), _mm256_maddubs_epi16(h5, q8_5));
            __m256i p6 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6), _mm256_maddubs_epi16(h6, q8_6));
            __m256i p7 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7), _mm256_maddubs_epi16(h7, q8_7));

            p4 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh0), p4);
            p5 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh1), p5);
            p6 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh2), p6);
            p7 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh3), p7);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7)));

            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_iq3_xxs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    const bool use_gather = d2_::iq3_use_gather();
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        const uint8_t* aq = yb + 4;
        const uint8_t* xb = w0 + (size_t)i * 98;
        for (int r = 0; r < 4; ++r) {
            if (nb > 2) d2_::prefetch2(xb + 2 * 98);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da * 0.25f, d2_::iq3_xxs_lanes(xb, aq, use_gather));
            xb += row_bytes;
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

// ============================================================================================================================================
// IQ3_S x Q8_K : 110-byte blocks: d half, qs[64], qh[8], signs[32], scales[4]
// ============================================================================================================================================
void dot_iq3_s_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc = _mm256_setzero_ps();
    if (d2_::iq3_use_gather()) {
        const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        const __m256i idx_mask = _mm256_set1_epi32(256);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = x + (size_t)i * 110;
            const uint8_t* yb = y + (size_t)i * 292;
            d2_::prefetch2(xb + 3 * 110);
            acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb),
                                d2_::iq3_s_lanes_gather(xb, yb + 4, mask1, mask2, idx_shift, idx_mask));
        }
    } else {
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = x + (size_t)i * 110;
            const uint8_t* yb = y + (size_t)i * 292;
            d2_::prefetch2(xb + 3 * 110);
            acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb),
                                d2_::iq3_s_lanes_gpr64(xb, yb + 4, mask1, mask2));
        }
    }
    *s = d2_::tree8(acc);
}

void dot_q4_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_q4_0* x0 = (const block_q4_0*)(wb + 0 * row_bytes);
    const block_q4_0* x1 = (const block_q4_0*)(wb + 1 * row_bytes);
    const block_q4_0* x2 = (const block_q4_0*)(wb + 2 * row_bytes);
    const block_q4_0* x3 = (const block_q4_0*)(wb + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i eight8 = _mm256_set1_epi8(8);
    const __m256i m128 = _mm256_set1_epi8((char)0x80);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

    auto step1 = [&](int ib) {
        const float dy = h2f(y[ib].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        const __m256i is_m128 = _mm256_cmpeq_epi8(qy, m128);
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(_mm256_testz_si256(is_m128, is_m128), 1)) {
#else
        if (_mm256_testz_si256(is_m128, is_m128)) {
#endif
            const __m256i bias16 = _mm256_maddubs_epi16(eight8, qy);
            auto row_fast = [&](const block_q4_0& blk, __m256& acc) {
                const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
                const __m256i u = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
                const __m256i lanes = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u, qy), bias16), ones16);
                acc = d2_::acc_step(acc, h2f(blk.d) * dy, lanes);
            };
            row_fast(x0[ib], a0);
            row_fast(x1[ib], a1);
            row_fast(x2[ib], a2);
            row_fast(x3[ib], a3);
        } else {
            auto row_slow = [&](const block_q4_0& blk, __m256& acc) {
                const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
                const __m256i u = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
                const __m256i lanes = _mm256_madd_epi16(mul_add_epi8(_mm256_sub_epi8(u, eight8), qy), ones16);
                acc = d2_::acc_step(acc, h2f(blk.d) * dy, lanes);
            };
            row_slow(x0[ib], a0);
            row_slow(x1[ib], a1);
            row_slow(x2[ib], a2);
            row_slow(x3[ib], a3);
        }
    };

    int ib = 0;
    for (; ib + 16 < nb; ++ib) {
        d2_::prefetch1(&x0[ib + 16]);
        d2_::prefetch1(&x1[ib + 16]);
        d2_::prefetch1(&x2[ib + 16]);
        d2_::prefetch1(&x3[ib + 16]);
        step1(ib);
    }
    for (; ib < nb; ++ib) {
        step1(ib);
    }

    out[0] = d2_::tree8(a0);
    out[1] = d2_::tree8(a1);
    out[2] = d2_::tree8(a2);
    out[3] = d2_::tree8(a3);
}

// ============================================================================================================================================
// Q4_1 x Q8_1 : 20-byte blocks (d, m half + qs[16]) against 36-byte Q8_1 blocks (d, s half + qs[32])
// ============================================================================================================================================
void dot_q4_1_q8_1_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_1 == 0);
    const block_q4_1* STRATA_RESTRICT x = (const block_q4_1*)vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK8_1;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto step2 = [&](int ib, __m256& acc, float& summs) {
        const __m128i raw0 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i raw1 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i u0 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw0, 4), raw0), m4b);
        const __m256i u1 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw1, 4), raw1), m4b);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
        const __m256i lanes0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qy0), ones16);
        const __m256i lanes1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qy1), ones16);

        summs += h2f(x[ib + 0].m) * h2f(y[ib + 0].s);
        acc = d2_::acc_step(acc, h2f(x[ib + 0].d) * h2f(y[ib + 0].d), lanes0);
        summs += h2f(x[ib + 1].m) * h2f(y[ib + 1].s);
        acc = d2_::acc_step(acc, h2f(x[ib + 1].d) * h2f(y[ib + 1].d), lanes1);
    };

    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;
    int ib = 0;
    for (; ib + 16 < nb; ib += 2) {
        d2_::prefetch1(&x[ib + 16]);
        step2(ib, acc, summs);
    }
    for (; ib + 1 < nb; ib += 2) {
        step2(ib, acc, summs);
    }
    if (ib < nb) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)x[ib].qs);
        const __m256i u = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qy), ones16);
        summs += h2f(x[ib].m) * h2f(y[ib].s);
        acc = d2_::acc_step(acc, h2f(x[ib].d) * h2f(y[ib].d), lanes);
    }
    *s = d2_::tree8(acc) + summs;
}

void dot_q4_1_q8_1_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_1 == 0);
    const int nb = n / QK8_1;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_q4_1* x0 = (const block_q4_1*)(wb + 0 * row_bytes);
    const block_q4_1* x1 = (const block_q4_1*)(wb + 1 * row_bytes);
    const block_q4_1* x2 = (const block_q4_1*)(wb + 2 * row_bytes);
    const block_q4_1* x3 = (const block_q4_1*)(wb + 3 * row_bytes);
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*)vy;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    auto step1 = [&](int ib) {
        const float dy = h2f(y[ib].d);
        const float sy = h2f(y[ib].s);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        auto row = [&](const block_q4_1& blk, __m256& acc, float& summs) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
            const __m256i u = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
            const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qy), ones16);
            summs += h2f(blk.m) * sy;
            acc = d2_::acc_step(acc, h2f(blk.d) * dy, lanes);
        };
        row(x0[ib], a0, m0);
        row(x1[ib], a1, m1);
        row(x2[ib], a2, m2);
        row(x3[ib], a3, m3);
    };

    int ib = 0;
    for (; ib + 16 < nb; ++ib) {
        d2_::prefetch1(&x0[ib + 16]);
        d2_::prefetch1(&x1[ib + 16]);
        d2_::prefetch1(&x2[ib + 16]);
        d2_::prefetch1(&x3[ib + 16]);
        step1(ib);
    }
    for (; ib < nb; ++ib) {
        step1(ib);
    }

    out[0] = d2_::tree8(a0) + m0;
    out[1] = d2_::tree8(a1) + m1;
    out[2] = d2_::tree8(a2) + m2;
    out[3] = d2_::tree8(a3) + m3;
}

namespace d2_ {
alignas(32) static constexpr uint8_t kQ5Sel[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
};
alignas(32) static constexpr uint8_t kQ5Bitsel[32] = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
};
}  // namespace d2_

// ============================================================================================================================================
// Q5_0 x Q8_0 : 22-byte blocks (d half, qh[4], qs[16]) against 34-byte Q8_0 blocks (d half, qs[32])
// ============================================================================================================================================
void dot_q5_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const block_q5_0* STRATA_RESTRICT x = (const block_q5_0*)vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;
    const int nb = n / QK8_0;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i c16 = _mm256_set1_epi8(0x10);
    const __m256i bitsel = _mm256_load_si256((const __m256i*)d2_::kQ5Bitsel);
    const __m256i sel = _mm256_load_si256((const __m256i*)d2_::kQ5Sel);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto unpack_s5 = [&](const block_q5_0& blk) -> __m256i {
        const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
        const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)d2_::ld32(blk.qh)), sel);
        const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), c16);
        return _mm256_sub_epi8(_mm256_or_si256(nib, fifth), c16);
    };

    auto step2 = [&](int ib, __m256& acc) {
        const __m256i qx0 = unpack_s5(x[ib + 0]);
        const __m256i qx1 = unpack_s5(x[ib + 1]);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
        const __m256i lanes0 = _mm256_madd_epi16(mul_add_epi8(qx0, qy0), ones16);
        const __m256i lanes1 = _mm256_madd_epi16(mul_add_epi8(qx1, qy1), ones16);
        acc = d2_::acc_step(acc, h2f(x[ib + 0].d) * h2f(y[ib + 0].d), lanes0);
        acc = d2_::acc_step(acc, h2f(x[ib + 1].d) * h2f(y[ib + 1].d), lanes1);
    };

    __m256 acc = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 16 < nb; ib += 2) {
        d2_::prefetch1(&x[ib + 16]);
        step2(ib, acc);
    }
    for (; ib + 1 < nb; ib += 2) {
        step2(ib, acc);
    }
    if (ib < nb) {
        const __m256i qx = unpack_s5(x[ib]);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        const __m256i lanes = _mm256_madd_epi16(mul_add_epi8(qx, qy), ones16);
        acc = d2_::acc_step(acc, h2f(x[ib].d) * h2f(y[ib].d), lanes);
    }
    *s = d2_::tree8(acc);
}

void dot_q5_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_q5_0* x0 = (const block_q5_0*)(wb + 0 * row_bytes);
    const block_q5_0* x1 = (const block_q5_0*)(wb + 1 * row_bytes);
    const block_q5_0* x2 = (const block_q5_0*)(wb + 2 * row_bytes);
    const block_q5_0* x3 = (const block_q5_0*)(wb + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i c16 = _mm256_set1_epi8(0x10);
    const __m256i bitsel = _mm256_load_si256((const __m256i*)d2_::kQ5Bitsel);
    const __m256i sel = _mm256_load_si256((const __m256i*)d2_::kQ5Sel);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 16 < nb) {
            d2_::prefetch1(&x0[ib + 16]);
            d2_::prefetch1(&x1[ib + 16]);
            d2_::prefetch1(&x2[ib + 16]);
            d2_::prefetch1(&x3[ib + 16]);
        }
        const float dy = h2f(y[ib].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        auto row = [&](const block_q5_0& blk, __m256& acc) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
            const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
            const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)d2_::ld32(blk.qh)), sel);
            const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), c16);
            const __m256i qx = _mm256_sub_epi8(_mm256_or_si256(nib, fifth), c16);
            const __m256i lanes = _mm256_madd_epi16(mul_add_epi8(qx, qy), ones16);
            acc = d2_::acc_step(acc, h2f(blk.d) * dy, lanes);
        };
        row(x0[ib], a0);
        row(x1[ib], a1);
        row(x2[ib], a2);
        row(x3[ib], a3);
    }

    out[0] = d2_::tree8(a0);
    out[1] = d2_::tree8(a1);
    out[2] = d2_::tree8(a2);
    out[3] = d2_::tree8(a3);
}

// ============================================================================================================================================
// Q5_1 x Q8_1 : 24-byte blocks (d, m half, qh[4], qs[16]) against 36-byte Q8_1 blocks (d, s half, qs[32])
// ============================================================================================================================================
void dot_q5_1_q8_1_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_1 == 0);
    const block_q5_1* STRATA_RESTRICT x = (const block_q5_1*)vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK8_1;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i c16 = _mm256_set1_epi8(0x10);
    const __m256i bitsel = _mm256_load_si256((const __m256i*)d2_::kQ5Bitsel);
    const __m256i sel = _mm256_load_si256((const __m256i*)d2_::kQ5Sel);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto unpack_u5 = [&](const block_q5_1& blk) -> __m256i {
        const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
        const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)d2_::ld32(blk.qh)), sel);
        const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), c16);
        return _mm256_or_si256(nib, fifth);
    };

    auto step2 = [&](int ib, __m256& acc, float& summs) {
        const __m256i u0 = unpack_u5(x[ib + 0]);
        const __m256i u1 = unpack_u5(x[ib + 1]);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
        const __m256i lanes0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qy0), ones16);
        const __m256i lanes1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qy1), ones16);

        summs += h2f(x[ib + 0].m) * h2f(y[ib + 0].s);
        acc = d2_::acc_step(acc, h2f(x[ib + 0].d) * h2f(y[ib + 0].d), lanes0);
        summs += h2f(x[ib + 1].m) * h2f(y[ib + 1].s);
        acc = d2_::acc_step(acc, h2f(x[ib + 1].d) * h2f(y[ib + 1].d), lanes1);
    };

    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;
    int ib = 0;
    for (; ib + 16 < nb; ib += 2) {
        d2_::prefetch1(&x[ib + 16]);
        step2(ib, acc, summs);
    }
    for (; ib + 1 < nb; ib += 2) {
        step2(ib, acc, summs);
    }
    if (ib < nb) {
        const __m256i u = unpack_u5(x[ib]);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qy), ones16);
        summs += h2f(x[ib].m) * h2f(y[ib].s);
        acc = d2_::acc_step(acc, h2f(x[ib].d) * h2f(y[ib].d), lanes);
    }
    *s = d2_::tree8(acc) + summs;
}

void dot_q5_1_q8_1_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_1 == 0);
    const int nb = n / QK8_1;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_q5_1* x0 = (const block_q5_1*)(wb + 0 * row_bytes);
    const block_q5_1* x1 = (const block_q5_1*)(wb + 1 * row_bytes);
    const block_q5_1* x2 = (const block_q5_1*)(wb + 2 * row_bytes);
    const block_q5_1* x3 = (const block_q5_1*)(wb + 3 * row_bytes);
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*)vy;

    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i c16 = _mm256_set1_epi8(0x10);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 16 < nb) {
            d2_::prefetch1(&x0[ib + 16]);
            d2_::prefetch1(&x1[ib + 16]);
            d2_::prefetch1(&x2[ib + 16]);
            d2_::prefetch1(&x3[ib + 16]);
        }
        const float dy = h2f(y[ib].d);
        const float sy = h2f(y[ib].s);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        auto row = [&](const block_q5_1& blk, __m256& acc, float& summs) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
            const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
            const __m256i bitsel = _mm256_load_si256((const __m256i*)d2_::kQ5Bitsel);
            const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)d2_::ld32(blk.qh)), _mm256_load_si256((const __m256i*)d2_::kQ5Sel));
            const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), c16);
            const __m256i u = _mm256_or_si256(nib, fifth);
            const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qy), ones16);
            summs += h2f(blk.m) * sy;
            acc = d2_::acc_step(acc, h2f(blk.d) * dy, lanes);
        };
        row(x0[ib], a0, m0);
        row(x1[ib], a1, m1);
        row(x2[ib], a2, m2);
        row(x3[ib], a3, m3);
    }

    out[0] = d2_::tree8(a0) + m0;
    out[1] = d2_::tree8(a1) + m1;
    out[2] = d2_::tree8(a2) + m2;
    out[3] = d2_::tree8(a3) + m3;
}

// ============================================================================================================================================
// IQ4_NL x Q8_0 : 18-byte blocks (d half + qs[16]) against 34-byte Q8_0 blocks (d half + qs[32])
// ============================================================================================================================================
void dot_iq4_nl_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl* STRATA_RESTRICT x = (const block_iq4_nl*)vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;
    const int nb = n / QK4_NL;

    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto step2 = [&](int ib, __m256& accum1, __m256& accum2) {
        const __m128i raw0 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i raw1 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i nib0 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw0, 4), raw0), m4b);
        const __m256i nib1 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw1, 4), raw1), m4b);
        const __m256i q4_0 = _mm256_shuffle_epi8(lut, nib0);
        const __m256i q4_1 = _mm256_shuffle_epi8(lut, nib1);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
        const __m256i lanes0 = _mm256_madd_epi16(mul_add_epi8(q4_0, qy0), ones16);
        const __m256i lanes1 = _mm256_madd_epi16(mul_add_epi8(q4_1, qy1), ones16);
        accum1 = d2_::acc_step(accum1, h2f(y[ib + 0].d) * h2f(x[ib + 0].d), lanes0);
        accum2 = d2_::acc_step(accum2, h2f(y[ib + 1].d) * h2f(x[ib + 1].d), lanes1);
    };

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();

    int ib = 0;
    for (; ib + 16 < nb; ib += 2) {
        d2_::prefetch1(&x[ib + 16]);
        step2(ib, accum1, accum2);
    }
    for (; ib + 1 < nb; ib += 2) {
        step2(ib, accum1, accum2);
    }

    float sumf = d2_::tree8(_mm256_add_ps(accum1, accum2));

    for (; ib < nb; ++ib) {
        const float d = h2f(y[ib].d) * h2f(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL / 2; ++j) {
            sumi1 += y[ib].qs[j + 0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK4_NL / 2] * kvalues_iq4nl[x[ib].qs[j] >> 4];
        }
        { float t = d * (float)(sumi1 + sumi2); STRATA_NOFUSE(t); sumf += t; }
    }
    *s = sumf;
}

void dot_iq4_nl_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const int nb = n / QK4_NL;
    const uint8_t* wb = (const uint8_t*)w_base;
    const block_iq4_nl* x0 = (const block_iq4_nl*)(wb + 0 * row_bytes);
    const block_iq4_nl* x1 = (const block_iq4_nl*)(wb + 1 * row_bytes);
    const block_iq4_nl* x2 = (const block_iq4_nl*)(wb + 2 * row_bytes);
    const block_iq4_nl* x3 = (const block_iq4_nl*)(wb + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*)vy;

    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();
    __m256 a2_0 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();

    auto step_block = [&](int k, __m256& r0, __m256& r1, __m256& r2, __m256& r3) {
        const float dy = h2f(y[k].d);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[k].qs);
        auto row = [&](const block_iq4_nl& blk, __m256& acc) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)blk.qs);
            const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
            const __m256i q4 = _mm256_shuffle_epi8(lut, nib);
            const __m256i lanes = _mm256_madd_epi16(mul_add_epi8(q4, qy), ones16);
            acc = d2_::acc_step(acc, dy * h2f(blk.d), lanes);
        };
        row(x0[k], r0);
        row(x1[k], r1);
        row(x2[k], r2);
        row(x3[k], r3);
    };

    int ib = 0;
    for (; ib + 16 < nb; ib += 2) {
        d2_::prefetch1(&x0[ib + 16]);
        d2_::prefetch1(&x1[ib + 16]);
        d2_::prefetch1(&x2[ib + 16]);
        d2_::prefetch1(&x3[ib + 16]);
        step_block(ib + 0, a1_0, a1_1, a1_2, a1_3);
        step_block(ib + 1, a2_0, a2_1, a2_2, a2_3);
    }
    for (; ib + 1 < nb; ib += 2) {
        step_block(ib + 0, a1_0, a1_1, a1_2, a1_3);
        step_block(ib + 1, a2_0, a2_1, a2_2, a2_3);
    }

    const block_iq4_nl* rows[4] = {x0, x1, x2, x3};
    const __m256 sums[4] = {
        _mm256_add_ps(a1_0, a2_0),
        _mm256_add_ps(a1_1, a2_1),
        _mm256_add_ps(a1_2, a2_2),
        _mm256_add_ps(a1_3, a2_3),
    };
    for (int r = 0; r < 4; ++r) {
        float sumf = d2_::tree8(sums[r]);
        const block_iq4_nl* xr = rows[r];
        for (int t = ib; t < nb; ++t) {
            const float d = h2f(y[t].d) * h2f(xr[t].d);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < QK4_NL / 2; ++j) {
                sumi1 += y[t].qs[j + 0] * kvalues_iq4nl[xr[t].qs[j] & 0xf];
                sumi2 += y[t].qs[j + QK4_NL / 2] * kvalues_iq4nl[xr[t].qs[j] >> 4];
            }
            { float tprod = d * (float)(sumi1 + sumi2); STRATA_NOFUSE(tprod); sumf += tprod; }
        }
        out[r] = sumf;
    }
}

void dot_iq3_s_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    if (d2_::iq3_use_gather()) {
        const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        const __m256i idx_mask = _mm256_set1_epi32(256);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = y + (size_t)i * 292;
            const float da = d2_::ldf(yb);
            const uint8_t* aq = yb + 4;
            const uint8_t* xb = w0 + (size_t)i * 110;
            for (int r = 0; r < 4; ++r) {
                if (nb > 2) d2_::prefetch2(xb + 2 * 110);
                acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da,
                                       d2_::iq3_s_lanes_gather(xb, aq, mask1, mask2, idx_shift, idx_mask));
                xb += row_bytes;
            }
        }
    } else {
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = y + (size_t)i * 292;
            const float da = d2_::ldf(yb);
            const uint8_t* aq = yb + 4;
            const uint8_t* xb = w0 + (size_t)i * 110;
            for (int r = 0; r < 4; ++r) {
                if (nb > 2) d2_::prefetch2(xb + 2 * 110);
                acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da,
                                       d2_::iq3_s_lanes_gpr64(xb, aq, mask1, mask2));
                xb += row_bytes;
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

void dot_iq3_s_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                            float* const* out, int r0, int r1, float scale) {
    if (d2_::iq3_use_gather()) {
        d2_::iq3_s_mt_rows_impl<true>(n, (const uint8_t*)w_base, row_bytes, acts, nt, out, r0, r1, scale);
    } else {
        d2_::iq3_s_mt_rows_impl<false>(n, (const uint8_t*)w_base, row_bytes, acts, nt, out, r0, r1, scale);
    }
}

}  // namespace avx2

namespace {

#define ENTRY(W, A, N) {avx2::dot_##N, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_OPT(W, A, N) {avx2::dot_##N##_opt, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_X4(W, A, N) {avx2::dot_##N##_x4_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_x4"}
#define ENTRY_MT(W, A, N) {avx2::dot_##N##_mt_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_mt"}

const DotKernel kTable[] = {
    ENTRY_OPT(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY_OPT(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY_OPT(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY_OPT(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the plain kernel: the optimised one measures at the same latency floor (measured), so no slowdown risk
    ENTRY_OPT(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY_OPT(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY_OPT(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY_OPT(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY_OPT(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY_OPT(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY_OPT(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY_OPT(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),
};

const DotX4Kernel kX4Table[] = {
    ENTRY_X4(Q2_0, Q8_0, q2_0_q8_0),
    ENTRY_X4(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY_X4(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY_X4(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY_X4(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY_X4(Q8_0, Q8_0, q8_0_q8_0),
    ENTRY_X4(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY_X4(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY_X4(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY_X4(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_X4(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_X4(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY_X4(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY_X4(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_X4(IQ4_XS, Q8_K, iq4_xs_q8_K),
};

const DotMtKernel kMtTable[] = {
    ENTRY_MT(IQ3_S, Q8_K, iq3_s_q8_K),
};

#undef ENTRY
#undef ENTRY_OPT
#undef ENTRY_X4
#undef ENTRY_MT

}  // namespace

DotTable avx2_dot_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }
DotX4Table avx2_dot_x4_table() noexcept { return {kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])}; }
DotMtTable avx2_dot_mt_table() noexcept { return {kMtTable, (int)(sizeof kMtTable / sizeof kMtTable[0])}; }

}  // namespace strata::quant
