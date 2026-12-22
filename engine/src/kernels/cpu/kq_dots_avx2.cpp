// kq_dots_avx2.cpp - see kq_dots_avx2.hpp.  Written from FORMAT-SPEC (Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, Q8_K, Q8_1 layouts) and the float composition
// measured on the single-token Avx2 dots of the quant layer (tests/clean_p2/probe_*.cpp, model_*.cpp):
//   * the integer part of a block is exact, in 8 int32 lanes (lane l = elements 4l .. 4l+3 of each 32-element group, scales applied inside the lane);
//   * acc[l] += fma(D, float(lane l)) per block with D = float(d_w) * d_a, blocks in order; the 8 lanes are added as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7));
//   * Q4_K: min lanes (sub-block pairs) accumulated the same way with dm = float(dmin) * d_a, and the result is the sum minus their tree (k0+k2)+(k1+k3);
//   * Q5_K: single scalar min sum updated by ordinary C arithmetic (accm + dm * (float)mtot), matching dot_q5_K_q8_K_opt's contraction rules;
//   * Q6_K: bias term (-32 * sum of scale_t * bsums_t) subtracted from lane t / 2 before acc_step;
//   * Q5_1: the min part sum_b m_w * s_a (sequential float), added to the lane sum; Q8_0: the sign of a weight moves onto the activation (-128 wraps).
#include "kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define KQD_UNROLL4 _Pragma("GCC unroll 4")
inline void keep_in_reg(__m256i& v) { __asm__("" : "+x"(v)); }
inline __m256i and_lowmask(__m256i q) {
    alignas(32) static constexpr uint8_t kLowMask[32] = {
        15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
    };
    __m256i r;
    __asm__("vpand %2, %1, %0" : "=x"(r) : "x"(q), "m"(kLowMask));
    return r;
}
#else
#define KQD_UNROLL4
inline void keep_in_reg(__m256i&) {}
inline __m256i and_lowmask(__m256i q) { return _mm256_and_si256(q, _mm256_set1_epi8(0x0f)); }
#endif

namespace strata::kernels::cpu::kqd {

bool kq256_zen3_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KQ256_ZEN3");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 &&
              sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 && sizeof(block_q8_K) == 292 && sizeof(block_q8_1) == 36,
              "block layouts of the format spec");

namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline void prefetch2(const uint8_t* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
    _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
}

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// the four min lanes sit in the even lanes: (k0 + k2) + (k1 + k3)
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

// Q4_K / Q5_K 6-bit scales and mins of a block (12 bytes at s12). Returns mins as 8 x uint32 in YMM and writes scales as 8 x int16 in XMM.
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

// Q5_K fifth bit of sub-block J: bit J of qh[l] moved to bit 4
template <int J>
inline __m256i q5_bit(__m256i qh) {
    if constexpr (J < 4) return _mm256_and_si256(_mm256_slli_epi16(qh, 4 - J), _mm256_set1_epi8(0x10));
    else if constexpr (J == 4) return _mm256_and_si256(qh, _mm256_set1_epi8(0x10));
    else return _mm256_and_si256(_mm256_srli_epi16(qh, J - 4), _mm256_set1_epi8(0x10));
}

// Q6_K scale pair K (0..3) from an XMM of 8 x int16 scales: low 128-bit lane gets sc[2K], high 128-bit lane gets sc[2K+1]
template <int K>
inline __m256i q6_scale_pair(__m128i sc_half, __m256i pick) {
    const __m128i rep = _mm_shuffle_epi32(sc_half, _MM_SHUFFLE(K, K, K, K));
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(rep), pick);
}

// Opt-in Zen 3 (STRATA_KQ256_ZEN3=1) register-aware multi-token templates (NT=1..8):
//   * Q4_K / Q6_K: unpack 1 weight sub-group at a time and accumulate exact int32 lanes across NT tokens so the hot
//     madd loop stays inside AVX2's 16 YMM registers without spilling w[8]/scv[8]; FP32 acc_step order is unchanged.
//   * Q5_1: single weight pass up to NT=8 (eliminates the stock t0 += 4 double weight read for nt=5..8).
namespace {

template<int NT>
inline void q4k_dot_zen3_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(32) __m256 acc[NT];
    alignas(32) __m256 accm[NT];
    for (int t = 0; t < NT; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 144), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 144 + 64), _MM_HINT_T0);
        }
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));

        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        const size_t yoff = (size_t)i * 292;
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            const __m256i w0 = _mm256_and_si256(q, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
            const __m256i sc0 = _mm256_set1_epi32((int)sc32[2 * g]);
            const __m256i sc1 = _mm256_set1_epi32((int)sc32[2 * g + 1]);
            const size_t aoff = yoff + 4 + (size_t)(64 * g);
            for (int t = 0; t < NT; ++t) {
                const uint8_t* a = (const uint8_t*)act[t] + aoff;
                s[t] = _mm256_add_epi32(s[t], madd_group(w0, ld256(a), sc0));
                s[t] = _mm256_add_epi32(s[t], madd_group(w1, ld256(a + 32), sc1));
            }
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float da = ldf(yb);
            acc[t] = acc_step(acc[t], dw * da, s[t]);
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

template<int NT>
inline void q6k_dot_zen3_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 210), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 210 + 128), _MM_HINT_T0);
        }
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        alignas(32) int16_t sc16[16];
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        _mm256_store_si256((__m256i*)sc16, sc16v);

        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        const size_t yoff = (size_t)i * 292;
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i hb = ld256(qh + 32 * h);
            const size_t base = yoff + 4 + (size_t)(128 * h);
            {
                const __m256i w0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
                int32_t pr0;
                std::memcpy(&pr0, &sc16[8 * h + 0], 4);
                const __m256i sc0 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr0), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w0, ld256((const uint8_t*)act[t] + base), sc0));
            }
            {
                const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
                int32_t pr2;
                std::memcpy(&pr2, &sc16[8 * h + 4], 4);
                const __m256i sc2 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr2), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w2, ld256((const uint8_t*)act[t] + base + 64), sc2));
            }
            const __m256i b = ld256(ql + 64 * h + 32);
            {
                const __m256i w1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
                int32_t pr1;
                std::memcpy(&pr1, &sc16[8 * h + 2], 4);
                const __m256i sc1 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr1), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w1, ld256((const uint8_t*)act[t] + base + 32), sc1));
            }
            {
                const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
                int32_t pr3;
                std::memcpy(&pr3, &sc16[8 * h + 6], 4);
                const __m256i sc3 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr3), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w3, ld256((const uint8_t*)act[t] + base + 96), sc3));
            }
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float da = ldf(yb);
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * da, lanes);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

template<int NT>
inline void q5_1_dot_zen3_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.f;
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 24;
        if ((i & 3) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 24), _MM_HINT_T0);
        const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
        const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
        const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
        const __m256i q5 = _mm256_or_si256(nib, fifth);
        const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 36;
            const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
            acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
            summs[t] += mw * h2f(ld16(yb + 2));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) + summs[t];
}

template<int NT>
inline void q4k_gu_chunk_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                              float* const* ff, int r0, int r1) {
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        q4k_dot_zen3_t<NT>(blob + (size_t)r * gu_row, nb, act, g);
        q4k_dot_zen3_t<NT>(blob + up_off + (size_t)r * gu_row, nb, act, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q4k_rows_chunk_zen3(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                                float* const* out, int r0, int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        q4k_dot_zen3_t<NT>(w + (size_t)r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT>
inline void q6k_gu_chunk_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                              float* const* ff, int r0, int r1) {
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        q6k_dot_zen3_t<NT>(blob + (size_t)r * gu_row, nb, act, g);
        q6k_dot_zen3_t<NT>(blob + up_off + (size_t)r * gu_row, nb, act, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q6k_rows_chunk_zen3(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                                float* const* out, int r0, int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        q6k_dot_zen3_t<NT>(w + (size_t)r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

}  // namespace

// ============================================================================================================================================
// Q4_K x Q8_K : 144-byte weight blocks against 292-byte activation blocks, tiled in NT = 1..4
// ============================================================================================================================================
template <int NT, int G>
inline void q4k_sub_pair(const uint8_t* wq, __m128i sc16, const uint8_t* const y[NT], size_t yoff, __m256i s[NT]) {
    {
        const __m256i w = and_lowmask(ld256(wq + 32 * G));
        const __m256i sc = bcast_i16_lane<2 * G>(sc16);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            const __m256i p = madd_group(w, ld256(y[t] + yoff + 4 + 64 * G), sc);
            if constexpr (G == 0) s[t] = p;
            else s[t] = _mm256_add_epi32(s[t], p);
            keep_in_reg(s[t]);
        }
    }
    {
        const __m256i w = and_lowmask(_mm256_srli_epi16(ld256(wq + 32 * G), 4));
        const __m256i sc = bcast_i16_lane<2 * G + 1>(sc16);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            s[t] = _mm256_add_epi32(s[t], madd_group(w, ld256(y[t] + yoff + 4 + 64 * G + 32), sc));
            keep_in_reg(s[t]);
        }
    }
}

template <int NT>
void q4k_dot_t(const block_q4_K* x, int nb, const void* const* act, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const uint8_t* y[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) y[t] = (const uint8_t*)act[t];
    __m256 acc[NT], accm[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        const size_t yoff = (size_t)i * 292;
        prefetch2(xb + 3 * 144);
        __m128i sc16;
        const __m256i mm = unpack_scales_mins_reg(xb + 4, sc16);
        const float dmin = h2f(ld16(xb + 2));
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = y[t] + yoff;
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * ldf(yb)), _mm256_cvtepi32_ps(min_lanes4(mm, yb + 260)), accm[t]);
        }
        __m256i s[NT];
        q4k_sub_pair<NT, 0>(xb + 16, sc16, y, yoff, s);
        q4k_sub_pair<NT, 1>(xb + 16, sc16, y, yoff, s);
        q4k_sub_pair<NT, 2>(xb + 16, sc16, y, yoff, s);
        q4k_sub_pair<NT, 3>(xb + 16, sc16, y, yoff, s);
        const float dw = h2f(ld16(xb));
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            acc[t] = acc_step(acc[t], dw * ldf(y[t] + yoff), s[t]);
        }
    }
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

// ============================================================================================================================================
// Q5_K x Q8_K : 176-byte weight blocks against 292-byte activation blocks, tiled in NT = 1..4
// ============================================================================================================================================
template <int NT, int G>
inline void q5k_sub_pair(const uint8_t* qh_p, const uint8_t* wq, __m128i sc16, const uint8_t* const y[NT], size_t yoff, __m256i s[NT]) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    {
        const __m256i w = _mm256_or_si256(_mm256_and_si256(ld256(wq + 32 * G), lowmask), q5_bit<2 * G>(ld256(qh_p)));
        const __m256i sc = bcast_i16_lane<2 * G>(sc16);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            const __m256i p = madd_group(w, ld256(y[t] + yoff + 4 + 64 * G), sc);
            if constexpr (G == 0) s[t] = p;
            else s[t] = _mm256_add_epi32(s[t], p);
            keep_in_reg(s[t]);
        }
    }
    {
        const __m256i w = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ld256(wq + 32 * G), 4), lowmask), q5_bit<2 * G + 1>(ld256(qh_p)));
        const __m256i sc = bcast_i16_lane<2 * G + 1>(sc16);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            s[t] = _mm256_add_epi32(s[t], madd_group(w, ld256(y[t] + yoff + 4 + 64 * G + 32), sc));
            keep_in_reg(s[t]);
        }
    }
}

template <int NT>
void q5k_dot_t(const block_q5_K* x, int nb, const void* const* act, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const uint8_t* y[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) y[t] = (const uint8_t*)act[t];
    __m256 acc[NT];
    float accm[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        accm[t] = 0.0f;
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 176;
        const size_t yoff = (size_t)i * 292;
        prefetch2(xb + 3 * 176);
        __m128i sc16;
        const __m256i mm = unpack_scales_mins_reg(xb + 4, sc16);
        const float dmin = h2f(ld16(xb + 2));
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = y[t] + yoff;
            const __m256i p = min_products(mm, yb + 260);
            const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
            const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
            const float dm = dmin * ldf(yb);
#if defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
            accm[t] = __builtin_fmaf(dm, (float)mtot, accm[t]);
#else
            accm[t] = accm[t] + dm * (float)mtot;
#endif
        }
        __m256i s[NT];
        q5k_sub_pair<NT, 0>(xb + 16, xb + 48, sc16, y, yoff, s);
        q5k_sub_pair<NT, 1>(xb + 16, xb + 48, sc16, y, yoff, s);
        q5k_sub_pair<NT, 2>(xb + 16, xb + 48, sc16, y, yoff, s);
        q5k_sub_pair<NT, 3>(xb + 16, xb + 48, sc16, y, yoff, s);
        const float dw = h2f(ld16(xb));
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            acc[t] = acc_step(acc[t], dw * ldf(y[t] + yoff), s[t]);
        }
    }
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) - accm[t];
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte weight blocks (ql[128], qh[64], scales[16], d) against 292-byte activation blocks, tiled in NT = 1..4
// ============================================================================================================================================
template <int NT, int H>
inline void q6k_half(const uint8_t* ql, const uint8_t* qh, __m128i sc_half, __m256i pick, const uint8_t* const y[NT], size_t yoff, __m256i s[NT]) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const size_t base = yoff + 4 + 128 * H;
    {
        const __m256i hb = ld256(qh + 32 * H);
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ld256(ql + 64 * H), lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
        const __m256i sc0 = q6_scale_pair<0>(sc_half, pick);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            const __m256i p = madd_group(q0, ld256(y[t] + base), sc0);
            if constexpr (H == 0) s[t] = p;
            else s[t] = _mm256_add_epi32(s[t], p);
            keep_in_reg(s[t]);
        }
    }
    {
        const __m256i hb = ld256(qh + 32 * H);
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ld256(ql + 64 * H), 4), lowmask), _mm256_and_si256(hb, hmask));
        const __m256i sc2 = q6_scale_pair<2>(sc_half, pick);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            s[t] = _mm256_add_epi32(s[t], madd_group(q2, ld256(y[t] + base + 64), sc2));
            keep_in_reg(s[t]);
        }
    }
    {
        const __m256i hb = ld256(qh + 32 * H);
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ld256(ql + 64 * H + 32), lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
        const __m256i sc1 = q6_scale_pair<1>(sc_half, pick);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            s[t] = _mm256_add_epi32(s[t], madd_group(q1, ld256(y[t] + base + 32), sc1));
            keep_in_reg(s[t]);
        }
    }
    {
        const __m256i hb = ld256(qh + 32 * H);
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ld256(ql + 64 * H + 32), 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
        const __m256i sc3 = q6_scale_pair<3>(sc_half, pick);
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            s[t] = _mm256_add_epi32(s[t], madd_group(q3, ld256(y[t] + base + 96), sc3));
            keep_in_reg(s[t]);
        }
    }
}

template <int NT>
void q6k_dot_t(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const uint8_t* y[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) y[t] = (const uint8_t*)act[t];
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256 acc[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        const size_t yoff = (size_t)i * 292;
        prefetch2(xb + 3 * 210);
        __m256i s[NT];
        q6k_half<NT, 0>(xb, xb + 128, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*)(xb + 192))), pick, y, yoff, s);
        q6k_half<NT, 1>(xb, xb + 128, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*)(xb + 200))), pick, y, yoff, s);
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        const float dw = h2f(ld16(xb + 208));
        KQD_UNROLL4
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = y[t] + yoff;
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            acc[t] = acc_step(acc[t], dw * ldf(yb), _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5)));
        }
    }
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

// ============================================================================================================================================
// Q5_1 x Q8_1 : 24-byte weight blocks (d, m, qh[4], qs[16]) against 36-byte activation blocks (d, s, qs[32]), tiled in NT = 1..4
// ============================================================================================================================================
template <int NT>
inline void q5_1_block(const uint8_t* xb, const uint8_t* const y[NT], size_t yoff,
                       __m256i lowmask, __m256i bitsel, __m256i ones, __m256i sel,
                       __m256 acc[NT], float summs[NT]) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
    const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
    const __m256i q5 = _mm256_or_si256(nib, fifth);
    const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) {
        const uint8_t* yb = y[t] + yoff;
        const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
        acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
        summs[t] += mw * h2f(ld16(yb + 2));
    }
}

template <int NT>
void q5_1_dot_t(const block_q5_1* x, int nb, const void* const* act, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const uint8_t* y[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) y[t] = (const uint8_t*)act[t];
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256 acc[NT];
    float summs[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.0f;
    }
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        const uint8_t* xb = xr + (size_t)i * 24;
        prefetch2(xb + 8 * 24);
        q5_1_block<NT>(xb, y, (size_t)i * 36, lowmask, bitsel, ones, sel, acc, summs);
        q5_1_block<NT>(xb + 24, y, (size_t)(i + 1) * 36, lowmask, bitsel, ones, sel, acc, summs);
    }
    if (i < nb) {
        q5_1_block<NT>(xr + (size_t)i * 24, y, (size_t)i * 36, lowmask, bitsel, ones, sel, acc, summs);
    }
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) + summs[t];
}

// ============================================================================================================================================
// Q8_0 x Q8_0 : 34-byte blocks of 32 elements, tiled in NT = 1..4
// ============================================================================================================================================
template <int NT>
inline void q8_0_block(const uint8_t* xb, const uint8_t* const y[NT], size_t yoff, __m256i ones, __m256 acc[NT]) {
    const __m256i w = ld256(xb + 2);
    const __m256i aw = _mm256_sign_epi8(w, w);
    const float dw = h2f(ld16(xb));
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) {
        const uint8_t* yb = y[t] + yoff;
        const __m256i sy = _mm256_sign_epi8(ld256(yb + 2), w);
        acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
    }
}

template <int NT>
void q8_0_dot_t(const block_q8_0* x, int nb, const void* const* act, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const uint8_t* y[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) y[t] = (const uint8_t*)act[t];
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        const uint8_t* xb = xr + (size_t)i * 34;
        prefetch2(xb + 8 * 34);
        q8_0_block<NT>(xb, y, (size_t)i * 34, ones, acc);
        q8_0_block<NT>(xb + 34, y, (size_t)(i + 1) * 34, ones, acc);
    }
    if (i < nb) {
        q8_0_block<NT>(xr + (size_t)i * 34, y, (size_t)i * 34, ones, acc);
    }
    KQD_UNROLL4
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

}  // namespace

void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    if (kq256_zen3_enabled()) {
        const uint8_t* xr = (const uint8_t*)x;
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int n = (nt - t0) < 8 ? (nt - t0) : 8;
            switch (n) {
                case 1: q4k_dot_zen3_t<1>(xr, nb, act + t0, res + t0); break;
                case 2: q4k_dot_zen3_t<2>(xr, nb, act + t0, res + t0); break;
                case 3: q4k_dot_zen3_t<3>(xr, nb, act + t0, res + t0); break;
                case 4: q4k_dot_zen3_t<4>(xr, nb, act + t0, res + t0); break;
                case 5: q4k_dot_zen3_t<5>(xr, nb, act + t0, res + t0); break;
                case 6: q4k_dot_zen3_t<6>(xr, nb, act + t0, res + t0); break;
                case 7: q4k_dot_zen3_t<7>(xr, nb, act + t0, res + t0); break;
                default: q4k_dot_zen3_t<8>(xr, nb, act + t0, res + t0); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        switch (n) {
            case 1: q4k_dot_t<1>(x, nb, act + t0, res + t0); break;
            case 2: q4k_dot_t<2>(x, nb, act + t0, res + t0); break;
            case 3: q4k_dot_t<3>(x, nb, act + t0, res + t0); break;
            case 4: q4k_dot_t<4>(x, nb, act + t0, res + t0); break;
        }
    }
}

void q5k_dot(const block_q5_K* x, int nb, const void* const* act, int nt, float* res) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        switch (n) {
            case 1: q5k_dot_t<1>(x, nb, act + t0, res + t0); break;
            case 2: q5k_dot_t<2>(x, nb, act + t0, res + t0); break;
            case 3: q5k_dot_t<3>(x, nb, act + t0, res + t0); break;
            case 4: q5k_dot_t<4>(x, nb, act + t0, res + t0); break;
        }
    }
}

void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    if (kq256_zen3_enabled()) {
        const uint8_t* xr = (const uint8_t*)x;
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int n = (nt - t0) < 8 ? (nt - t0) : 8;
            switch (n) {
                case 1: q6k_dot_zen3_t<1>(xr, nb, act + t0, res + t0); break;
                case 2: q6k_dot_zen3_t<2>(xr, nb, act + t0, res + t0); break;
                case 3: q6k_dot_zen3_t<3>(xr, nb, act + t0, res + t0); break;
                case 4: q6k_dot_zen3_t<4>(xr, nb, act + t0, res + t0); break;
                case 5: q6k_dot_zen3_t<5>(xr, nb, act + t0, res + t0); break;
                case 6: q6k_dot_zen3_t<6>(xr, nb, act + t0, res + t0); break;
                case 7: q6k_dot_zen3_t<7>(xr, nb, act + t0, res + t0); break;
                default: q6k_dot_zen3_t<8>(xr, nb, act + t0, res + t0); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        switch (n) {
            case 1: q6k_dot_t<1>(x, nb, act + t0, res + t0); break;
            case 2: q6k_dot_t<2>(x, nb, act + t0, res + t0); break;
            case 3: q6k_dot_t<3>(x, nb, act + t0, res + t0); break;
            case 4: q6k_dot_t<4>(x, nb, act + t0, res + t0); break;
        }
    }
}

void q5_1_dot_nt(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    if (kq256_zen3_enabled()) {
        const uint8_t* xr = (const uint8_t*)x;
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int n = (nt - t0) < 8 ? (nt - t0) : 8;
            switch (n) {
                case 1: q5_1_dot_zen3_t<1>(xr, nb, act + t0, res + t0); break;
                case 2: q5_1_dot_zen3_t<2>(xr, nb, act + t0, res + t0); break;
                case 3: q5_1_dot_zen3_t<3>(xr, nb, act + t0, res + t0); break;
                case 4: q5_1_dot_zen3_t<4>(xr, nb, act + t0, res + t0); break;
                case 5: q5_1_dot_zen3_t<5>(xr, nb, act + t0, res + t0); break;
                case 6: q5_1_dot_zen3_t<6>(xr, nb, act + t0, res + t0); break;
                case 7: q5_1_dot_zen3_t<7>(xr, nb, act + t0, res + t0); break;
                default: q5_1_dot_zen3_t<8>(xr, nb, act + t0, res + t0); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        switch (n) {
            case 1: q5_1_dot_t<1>(x, nb, act + t0, res + t0); break;
            case 2: q5_1_dot_t<2>(x, nb, act + t0, res + t0); break;
            case 3: q5_1_dot_t<3>(x, nb, act + t0, res + t0); break;
            case 4: q5_1_dot_t<4>(x, nb, act + t0, res + t0); break;
        }
    }
}

void q8_0_dot_nt(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        switch (n) {
            case 1: q8_0_dot_t<1>(x, nb, act + t0, res + t0); break;
            case 2: q8_0_dot_t<2>(x, nb, act + t0, res + t0); break;
            case 3: q8_0_dot_t<3>(x, nb, act + t0, res + t0); break;
            case 4: q8_0_dot_t<4>(x, nb, act + t0, res + t0); break;
        }
    }
}

void q4k_gu_rows_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                      float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q4k_gu_chunk_zen3<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q4k_gu_chunk_zen3<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q4k_gu_chunk_zen3<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q4k_gu_chunk_zen3<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q4k_gu_chunk_zen3<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q4k_gu_chunk_zen3<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q4k_gu_chunk_zen3<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q4k_gu_chunk_zen3<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q4k_rows_zen3(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q4k_rows_chunk_zen3<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q4k_rows_chunk_zen3<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q4k_rows_chunk_zen3<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q4k_rows_chunk_zen3<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q4k_rows_chunk_zen3<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q4k_rows_chunk_zen3<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q4k_rows_chunk_zen3<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q4k_rows_chunk_zen3<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

void q6k_gu_rows_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                      float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q6k_gu_chunk_zen3<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q6k_gu_chunk_zen3<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q6k_gu_chunk_zen3<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q6k_gu_chunk_zen3<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q6k_gu_chunk_zen3<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q6k_gu_chunk_zen3<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q6k_gu_chunk_zen3<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q6k_gu_chunk_zen3<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q6k_rows_zen3(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q6k_rows_chunk_zen3<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q6k_rows_chunk_zen3<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q6k_rows_chunk_zen3<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q6k_rows_chunk_zen3<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q6k_rows_chunk_zen3<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q6k_rows_chunk_zen3<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q6k_rows_chunk_zen3<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q6k_rows_chunk_zen3<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace strata::kernels::cpu::kqd
