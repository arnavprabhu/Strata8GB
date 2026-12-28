// dot_adversarial.hpp - shared adversarial block/activation generators and padded-stride helpers for x86 dot verifiers
// (dot_avx2_verify.cpp and dot_avx512_verify.cpp).  Header-only, no ggml dependency, no AVX-512 instructions.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

namespace strata::quant::adv {

struct Layout {
    int wb;     // weight bytes per block
    int ab;     // activation bytes per weight block
    int elems;  // elements per weight block
    Type act;   // activation type
};

inline bool layout_for(Type st, Layout* out) noexcept {
    switch (st) {
        case Type::Q2_0:    *out = {18,  68,  64, Type::Q8_0}; return true;
        case Type::Q4_0:    *out = {18,  34,  32, Type::Q8_0}; return true;
        case Type::Q4_1:    *out = {20,  36,  32, Type::Q8_1}; return true;
        case Type::Q5_0:    *out = {22,  34,  32, Type::Q8_0}; return true;
        case Type::Q5_1:    *out = {24,  36,  32, Type::Q8_1}; return true;
        case Type::Q8_0:    *out = {34,  34,  32, Type::Q8_0}; return true;
        case Type::IQ4_NL:  *out = {18,  34,  32, Type::Q8_0}; return true;
        case Type::MXFP4:   *out = {17,  34,  32, Type::Q8_0}; return true;
        case Type::NVFP4:   *out = {36,  68,  64, Type::Q8_0}; return true;
        case Type::Q4_K:    *out = {144, 292, 256, Type::Q8_K}; return true;
        case Type::Q5_K:    *out = {176, 292, 256, Type::Q8_K}; return true;
        case Type::Q6_K:    *out = {210, 292, 256, Type::Q8_K}; return true;
        case Type::IQ1_M:   *out = {56,  292, 256, Type::Q8_K}; return true;
        case Type::IQ2_XXS: *out = {66,  292, 256, Type::Q8_K}; return true;
        case Type::IQ2_XS:  *out = {74,  292, 256, Type::Q8_K}; return true;
        case Type::IQ3_XXS: *out = {98,  292, 256, Type::Q8_K}; return true;
        case Type::IQ3_S:   *out = {110, 292, 256, Type::Q8_K}; return true;
        case Type::IQ4_XS:  *out = {136, 292, 256, Type::Q8_K}; return true;
        default: return false;
    }
}

inline void put_half(uint8_t* p, uint16_t h) noexcept {
    p[0] = (uint8_t)(h & 0xffu);
    p[1] = (uint8_t)(h >> 8);
}

inline uint16_t rand_half(std::mt19937_64& rng, int lo = -14, int hi = 8) {
    const float m = 0.5f + (float)(rng() % 1000) / 1000.0f;
    return fp32_to_fp16(std::ldexp(m, lo + (int)(rng() % (unsigned)(hi - lo + 1))) * ((rng() & 1) ? 1.f : -1.f));
}

inline uint16_t special_half(std::mt19937_64& rng) {
    static const uint16_t sp[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400,
        0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x2e66, 0x5640,
    };
    return (rng() % 3 == 0) ? sp[rng() % (sizeof sp / sizeof sp[0])] : rand_half(rng, -14, 8);
}

inline int pick_nb(long it, std::mt19937_64& rng) {
    static const int kLargeNb[] = {16, 17, 32, 33, 64};
    return (it % 20 == 0) ? kLargeNb[(it / 20) % 5] : (1 + (int)(rng() % 9));
}

inline uint32_t float_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline bool bits_equal_or_both_nan(float a, float b) noexcept {
    return std::memcmp(&a, &b, 4) == 0 || (a != a && b != b);
}

inline bool fill_weights(Type st, int nrow, int nb, int style, std::mt19937_64& rng, std::vector<uint8_t>& w) {
    Layout lay{};
    if (!layout_for(st, &lay)) return false;
    w.resize((size_t)nrow * (size_t)nb * (size_t)lay.wb);
    for (auto& b : w) b = (uint8_t)rng();
    if (style == 1) {
        for (auto& b : w) b = (rng() & 1) ? 0xff : 0x00;  // extreme quants
    } else if (style == 2) {
        for (auto& b : w) b = (rng() & 3) ? 0 : (uint8_t)rng();
    }
    for (int r = 0; r < nrow; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = &w[((size_t)r * (size_t)nb + (size_t)b) * (size_t)lay.wb];
            if (st == Type::IQ1_M) {
                const uint16_t h = special_half(rng);
                uint16_t sc[4];
                std::memcpy(sc, p + 48, sizeof sc);
                sc[0] = (uint16_t)((sc[0] & 0x0FFFu) | ((h & 0x000Fu) << 12));
                sc[1] = (uint16_t)((sc[1] & 0x0FFFu) | ((h & 0x00F0u) << 8));
                sc[2] = (uint16_t)((sc[2] & 0x0FFFu) | ((h & 0x0F00u) << 4));
                sc[3] = (uint16_t)((sc[3] & 0x0FFFu) | (h & 0xF000u));
                std::memcpy(p + 48, sc, sizeof sc);
            } else if (st == Type::MXFP4) {
                static const uint8_t sp_e[] = {0, 1, 2, 127, 128, 254, 255};
                p[0] = (rng() % 3 == 0) ? sp_e[rng() % (sizeof sp_e / sizeof sp_e[0])] : (uint8_t)rng();
            } else if (st == Type::NVFP4) {
                static const uint8_t sp_ue4m3[] = {0x00, 0x01, 0x07, 0x08, 0x38, 0x40, 0x7E, 0x7F, 0x80, 0xF8, 0xFE, 0xFF};
                for (int k = 0; k < 4; ++k) {
                    p[k] = (rng() % 3 == 0) ? sp_ue4m3[rng() % (sizeof sp_ue4m3 / sizeof sp_ue4m3[0])] : (uint8_t)rng();
                }
            } else {
                put_half(p + (st == Type::Q6_K ? 208 : 0), special_half(rng));
                if (st == Type::Q4_K || st == Type::Q5_K || st == Type::Q4_1 || st == Type::Q5_1) {
                    put_half(p + 2, special_half(rng));
                }
            }
        }
    }
    return true;
}

inline bool fill_activations(Type st, int nb, int style, bool real, std::mt19937_64& rng, std::vector<uint8_t>& a) {
    Layout lay{};
    if (!layout_for(st, &lay)) return false;
    const int n = nb * lay.elems;
    a.resize((size_t)nb * (size_t)lay.ab);
    if (real) {
        std::vector<float> x((size_t)n);
        std::normal_distribution<float> nd(0.f, (rng() % 4 == 0) ? 1e-3f : 1.f);
        for (auto& v : x) v = nd(rng);
        if (lay.act == Type::Q8_0) {
            quantize_q8_0_ref(x.data(), a.data(), n);
        } else if (lay.act == Type::Q8_1) {
            quantize_q8_1_ref(x.data(), a.data(), n);
        } else {
            quantize_q8_K_ref(x.data(), a.data(), n);
        }
    } else {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = &a[(size_t)b * (size_t)lay.ab];
            if (st == Type::Q2_0 || st == Type::NVFP4) {
                for (int k = 0; k < 2; ++k) {
                    uint8_t* pk = p + k * 34;
                    put_half(pk, special_half(rng));
                    for (int i = 0; i < 32; ++i) pk[2 + i] = (style == 3) ? 0x80 : (uint8_t)rng();
                }
            } else if (lay.act == Type::Q8_0) {
                put_half(p, special_half(rng));
                for (int i = 0; i < 32; ++i) p[2 + i] = (style == 3) ? 0x80 : (uint8_t)rng();
            } else if (lay.act == Type::Q8_1) {
                put_half(p, special_half(rng));
                put_half(p + 2, special_half(rng));
                for (int i = 0; i < 32; ++i) p[4 + i] = (style == 3) ? 0x80 : (uint8_t)rng();
            } else {
                static const float extreme_d[] = {
                    0.0f, -0.0f,
                    1.17549435e-38f, -1.17549435e-38f,  // FLT_MIN (normal/subnormal boundary)
                    1.40129846e-45f, -1.40129846e-45f,  // smallest subnormal
                    3.40282347e+38f, -3.40282347e+38f,  // FLT_MAX (overflow boundary)
                    1.0e+36f, -1.0e+36f                 // near overflow boundary (overflows before * 0.25f)
                };
                const uint64_t dk = rng() % 16;
                const float d = (dk < sizeof(extreme_d) / sizeof(extreme_d[0]))
                    ? extreme_d[dk]
                    : std::ldexp(0.5f + (float)(rng() % 1000) / 1000.f, (int)(rng() % 20) - 14) * ((rng() & 1) ? 1.f : -1.f);
                std::memcpy(p, &d, 4);
                for (int i = 0; i < 256; ++i) p[4 + i] = (style == 3) ? 0x80 : (style == 4 ? 0x7f : (uint8_t)rng());
                for (int k = 0; k < 16; ++k) {   // consistent bsums
                    int16_t s = 0;
                    for (int i = 0; i < 16; ++i) s = (int16_t)(s + (int8_t)p[4 + 16 * k + i]);
                    std::memcpy(p + 260 + 2 * k, &s, 2);
                }
                if (style == 5) {
                    for (int k = 0; k < 16; ++k) {
                        int16_t s = (int16_t)rng();
                        std::memcpy(p + 260 + 2 * k, &s, 2);  // bsums not tied to qs
                    }
                }
            }
        }
    }
    return true;
}

inline std::vector<uint8_t> make_padded_rows(const std::vector<uint8_t>& w, int nrow, size_t wrow, size_t pad, uint8_t sentinel = 0xA5) {
    const size_t wrow_pad = wrow + pad;
    std::vector<uint8_t> w_pad((size_t)nrow * wrow_pad, sentinel);
    for (int r = 0; r < nrow; ++r) {
        std::memcpy(&w_pad[(size_t)r * wrow_pad], &w[(size_t)r * wrow], wrow);
    }
    return w_pad;
}

inline void count_q8_0_m128_blocks(const uint8_t* a, int nblocks, long* fast_blocks, long* slow_blocks) noexcept {
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* qs = a + (size_t)b * 34 + 2;
        bool has_m128 = false;
        for (int i = 0; i < 32; ++i) {
            if (qs[i] == 0x80) {
                has_m128 = true;
                break;
            }
        }
        if (has_m128) ++(*slow_blocks);
        else ++(*fast_blocks);
    }
}

}  // namespace strata::quant::adv
