// src/quant/x86/dot_avx2_fork.cpp - Strata8GB opt-in AVX2 dot kernels with in-register scale broadcasts.
//
// Eliminates stack store-forwarding stalls in Q4_K, Q5_K, and IQ4_XS by broadcasting 16-bit scales
// directly from XMM via _mm256_broadcastw_epi16 (bit-exact with dot_avx2.cpp).
// Compiled only when STRATA_FORK_OPTS=ON with the exact same ISA and FP-contraction flags as dot_avx2.cpp,
// and selected at runtime only when STRATA_AVX2_REG_SCALES=1.
#include "tier_common.hpp"

#include "../registry.hpp"
#include "strata/quant/dot.hpp"

#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define D2_UNROLL4 _Pragma("GCC unroll 4")
#else
#define D2_UNROLL4
#endif

namespace strata::quant {
namespace avx2_fork {
namespace d2_ {

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16);
}

inline __m256 acc_step(__m256 acc, float D, __m256i lanes) {
    return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc);
}

#ifndef D2_NO_PREFETCH
inline void prefetch2(const uint8_t* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
    _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
}
#else
inline void prefetch2(const uint8_t*) {}
#endif

// Q4_K / Q5_K 6-bit scales and mins of a block (12 bytes at s12). Returns mins as 8 x uint32 in YMM
// and writes scales as 8 x int16 in XMM (no stack store-forwarding stall).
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

inline __m256i min_products(__m256i m32, const uint8_t* bsums) {
    const __m256i bs = ld256(bsums);
    return _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), m32);
}

inline __m256i min_lanes4(__m256i mm, const uint8_t* bsums) {
    const __m256i p = min_products(mm, bsums);
    return _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
}

inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}

// ============================================================================================================================================
// Q4_K / Q5_K x Q8_K
// ============================================================================================================================================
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

// ============================================================================================================================================
// IQ4_XS x Q8_K
// ============================================================================================================================================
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

}  // namespace d2_

void dot_q4_K_q8_K_reg(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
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

void dot_q4_K_q8_K_x4_avx2_reg(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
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

void dot_q5_K_q8_K_reg(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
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
        const __m256i p = d2_::min_products(m, yb + 260);
        const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
        const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
        const float dm = h2f(d2_::ld16(xb + 2)) * da;
        accm = accm + dm * (float)mtot;
    }
    *s = d2_::tree8(acc) - accm;
}

void dot_iq4_xs_q8_K_reg(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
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

void dot_iq4_xs_q8_K_x4_avx2_reg(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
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

}  // namespace avx2_fork

namespace {

const DotKernel kForkTable[] = {
    {avx2_fork::dot_q4_K_q8_K_reg, Type::Q4_K, Type::Q8_K, Arith::Avx2, Isa::Avx2, "avx2_q4_K_q8_K_reg"},
    {avx2_fork::dot_q5_K_q8_K_reg, Type::Q5_K, Type::Q8_K, Arith::Avx2, Isa::Avx2, "avx2_q5_K_q8_K_reg"},
    {avx2_fork::dot_iq4_xs_q8_K_reg, Type::IQ4_XS, Type::Q8_K, Arith::Avx2, Isa::Avx2, "avx2_iq4_xs_q8_K_reg"},
};

const DotX4Kernel kForkX4Table[] = {
    {avx2_fork::dot_q4_K_q8_K_x4_avx2_reg, Type::Q4_K, Type::Q8_K, Arith::Avx2, Isa::Avx2, "avx2_q4_K_q8_K_x4_reg"},
    {avx2_fork::dot_iq4_xs_q8_K_x4_avx2_reg, Type::IQ4_XS, Type::Q8_K, Arith::Avx2, Isa::Avx2, "avx2_iq4_xs_q8_K_x4_reg"},
};

}  // namespace

DotTable avx2_fork_dot_table() noexcept { return {kForkTable, (int)(sizeof kForkTable / sizeof kForkTable[0])}; }
DotX4Table avx2_fork_dot_x4_table() noexcept { return {kForkX4Table, (int)(sizeof kForkX4Table / sizeof kForkX4Table[0])}; }

}  // namespace strata::quant
