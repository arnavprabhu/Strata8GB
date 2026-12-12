// src/quant/x86/dot_avx.cpp - the Avx contract: ggml-cpu's dot products as its AVX-only flavour compiles them (the older-CPU build, STRATA_ISA_FLOOR=avx).
// Compiled with -mavx and AVX2, FMA and F16C explicitly off (/arch:AVX), so no wider instruction can leak in.  Types ggml has no AVX branch for run its
// generic C code under this contract (the ported code's own #else).
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

#if defined(__AVX2__) || defined(__FMA__) || defined(__F16C__)
#error "dot_avx.cpp is the AVX-only tier: compile it without AVX2, FMA and F16C"
#endif

namespace strata::quant {
namespace avx {

#include "x86_helpers.inc"
#include "x86_dots.inc"

void dot_q2_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK2_0 == 0);
    const int nb = n / QK2_0;
    const block_q2_0* STRATA_RESTRICT x = (const block_q2_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const __m128i b = _mm_loadu_si128((const __m128i*) x[i].qs);
        const __m128i c0 = _mm_and_si128(b, m3);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
        const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);
        const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);
        const __m128i v0 = _mm_unpacklo_epi16(a0, a1);   // values 0..15
        const __m128i v1 = _mm_unpackhi_epi16(a0, a1);   // values 16..31
        const __m128i v2 = _mm_unpacklo_epi16(b0, b1);   // values 32..47
        const __m128i v3 = _mm_unpackhi_epi16(b0, b1);   // values 48..63

        const __m128i y0a = _mm_loadu_si128((const __m128i*) (y[2 * i + 0].qs + 0));
        const __m128i y0b = _mm_loadu_si128((const __m128i*) (y[2 * i + 0].qs + 16));
        const __m128i y1a = _mm_loadu_si128((const __m128i*) (y[2 * i + 1].qs + 0));
        const __m128i y1b = _mm_loadu_si128((const __m128i*) (y[2 * i + 1].qs + 16));

        // Each int16 lane of p0a/p0b is at most 2 * 2 * 128 = 512; sum <= 1024, exact in int16.
        const __m128i p0a = _mm_sub_epi16(_mm_maddubs_epi16(v0, y0a), _mm_maddubs_epi16(ones8, y0a));
        const __m128i p0b = _mm_sub_epi16(_mm_maddubs_epi16(v1, y0b), _mm_maddubs_epi16(ones8, y0b));
        const __m128i p1a = _mm_sub_epi16(_mm_maddubs_epi16(v2, y1a), _mm_maddubs_epi16(ones8, y1a));
        const __m128i p1b = _mm_sub_epi16(_mm_maddubs_epi16(v3, y1b), _mm_maddubs_epi16(ones8, y1b));

        const __m128i i0 = _mm_madd_epi16(_mm_add_epi16(p0a, p0b), ones16);
        const __m128i i1 = _mm_madd_epi16(_mm_add_epi16(p1a, p1b), ones16);
        const __m128i r0 = _mm_add_epi32(_mm_unpacklo_epi64(i0, i1), _mm_unpackhi_epi64(i0, i1));
        const __m128i r1 = _mm_add_epi32(r0, _mm_shuffle_epi32(r0, 0xb1));
        const __m128 fs = _mm_cvtepi32_ps(r1);
        const float fs0 = _mm_cvtss_f32(fs);
        const float fs1 = _mm_cvtss_f32(_mm_movehl_ps(fs, fs));

        const float d0 = h2f(x[i].d);
        const float d1_0 = h2f(y[2 * i + 0].d);
        const float d1_1 = h2f(y[2 * i + 1].d);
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

    *s = sumf;
}

}  // namespace avx

namespace {
#define ENTRY(T, ACT, NAME) {avx::dot_##NAME, Type::T, Type::ACT, Arith::Avx, Isa::Avx1, "avx_" #NAME}
const DotKernel kTable[] = {
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),   ENTRY(Q4_1, Q8_1, q4_1_q8_1),   ENTRY(Q5_0, Q8_0, q5_0_q8_0),   ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0), ENTRY(MXFP4, Q8_0, mxfp4_q8_0), ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),   ENTRY(Q3_K, Q8_K, q3_K_q8_K),   ENTRY(Q4_K, Q8_K, q4_K_q8_K),   ENTRY(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY(Q6_K, Q8_K, q6_K_q8_K),   ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),  ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),  ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K), ENTRY(IQ2_S, Q8_K, iq2_s_q8_K), ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K), ENTRY(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY(IQ4_XS, Q8_K, iq4_xs_q8_K),
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),
};
#undef ENTRY
}  // namespace

DotTable avx_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
