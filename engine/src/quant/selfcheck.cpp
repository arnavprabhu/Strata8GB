// src/quant/selfcheck.cpp - the layer's start-up self-checks (see selfcheck.hpp for what they do and do not prove).
#include "strata/quant/selfcheck.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#include "internal.hpp"
#include "registry.hpp"
#include "strata/quant/act.hpp"

namespace strata::quant {
#if defined(STRATA_QUANT_X86_TIERS)
namespace avx2 {
void dot_iq1_m_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy);
}
#endif
namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint32_t next() {   // xorshift64*
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
};

constexpr uint16_t kH1 = 0x3C00, kH05 = 0x3800;   // fp16 1.0 and 0.5

template <typename B>
B* blk(std::vector<uint8_t>& row, size_t i) { return reinterpret_cast<B*>(row.data()) + i; }

// A random weight row of n elements whose scales are powers of two, so every float operation of every contract is exact.
std::vector<uint8_t> make_weights(Type t, int n, Rng& r) {
    const TypeInfo* ti = type_info(t);
    const size_t nb = (size_t) (n / ti->blck);
    std::vector<uint8_t> row(nb * ti->bytes);
    for (uint8_t& b : row) b = (uint8_t) r.next();
    for (size_t i = 0; i < nb; ++i) {
        switch (t) {
            case Type::Q2_0: blk<block_q2_0>(row, i)->d = kH1; break;
            case Type::Q4_0: blk<block_q4_0>(row, i)->d = kH1; break;
            case Type::Q4_1: blk<block_q4_1>(row, i)->d = kH1, blk<block_q4_1>(row, i)->m = kH05; break;
            case Type::Q5_0: blk<block_q5_0>(row, i)->d = kH1; break;
            case Type::Q5_1: blk<block_q5_1>(row, i)->d = kH1, blk<block_q5_1>(row, i)->m = kH05; break;
            case Type::Q8_0: blk<block_q8_0>(row, i)->d = kH05; break;
            case Type::IQ4_NL: blk<block_iq4_nl>(row, i)->d = kH1; break;
            case Type::MXFP4: blk<block_mxfp4>(row, i)->e = 127; break;
            case Type::NVFP4: for (int j = 0; j < 4; ++j) blk<block_nvfp4>(row, i)->d[j] = 0x38; break;
            case Type::Q2_K: blk<block_q2_K>(row, i)->d = kH1, blk<block_q2_K>(row, i)->dmin = kH05; break;
            case Type::Q3_K: blk<block_q3_K>(row, i)->d = kH1; break;
            case Type::Q4_K: blk<block_q4_K>(row, i)->d = kH1, blk<block_q4_K>(row, i)->dmin = kH05; break;
            case Type::Q5_K: blk<block_q5_K>(row, i)->d = kH1, blk<block_q5_K>(row, i)->dmin = kH05; break;
            case Type::Q6_K: blk<block_q6_K>(row, i)->d = kH1; break;
            case Type::IQ2_XXS: blk<block_iq2_xxs>(row, i)->d = kH1; break;
            case Type::IQ2_XS: blk<block_iq2_xs>(row, i)->d = kH1; break;
            case Type::IQ2_S: blk<block_iq2_s>(row, i)->d = kH1; break;
            case Type::IQ3_XXS: blk<block_iq3_xxs>(row, i)->d = kH1; break;
            case Type::IQ3_S: blk<block_iq3_s>(row, i)->d = kH1; break;
            case Type::IQ1_S: blk<block_iq1_s>(row, i)->d = kH1; break;
            case Type::IQ4_XS: blk<block_iq4_xs>(row, i)->d = kH1; break;
            case Type::IQ1_M: {   // the fp16 scale is spread over the top nibbles of the four 16-bit scale words: 0x3C00 = nibbles 0, 0, C, 3
                uint16_t* sc = reinterpret_cast<uint16_t*>(blk<block_iq1_m>(row, i)->scales);
                sc[0] = (uint16_t) ((sc[0] & 0x0FFF) | 0x0000);
                sc[1] = (uint16_t) ((sc[1] & 0x0FFF) | 0x0000);
                sc[2] = (uint16_t) ((sc[2] & 0x0FFF) | 0xC000);
                sc[3] = (uint16_t) ((sc[3] & 0x0FFF) | 0x3000);
                break;
            }
            default: break;
        }
    }
    return row;
}

// A random activation row: values in [-3, 3], scale 1.
std::vector<uint8_t> make_act(Type act, int n, Rng& r) {
    const TypeInfo* ti = type_info(act);
    const size_t nb = (size_t) (n / ti->blck);
    std::vector<uint8_t> row(nb * ti->bytes);
    auto q = [&r] { return (int8_t) ((int) (r.next() % 7) - 3); };
    for (size_t i = 0; i < nb; ++i) {
        if (act == Type::Q8_0) {
            block_q8_0* b = blk<block_q8_0>(row, i);
            b->d = kH1;
            for (int j = 0; j < QK8_0; ++j) b->qs[j] = q();
        } else if (act == Type::Q8_1) {
            block_q8_1* b = blk<block_q8_1>(row, i);
            int sum = 0;
            for (int j = 0; j < QK8_1; ++j) sum += b->qs[j] = q();
            b->d = kH1;
            b->s = fp32_to_fp16((float) sum);
        } else {
            block_q8_K* b = blk<block_q8_K>(row, i);
            b->d = 1.0f;
            for (int j = 0; j < QK_K; ++j) b->qs[j] = q();
            for (int g = 0; g < QK_K / 16; ++g) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) sum += b->qs[g * 16 + j];
                b->bsums[g] = (int16_t) sum;
            }
        }
    }
    return row;
}

bool same_float(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0 || (a == b) || (a != a && b != b); }

#if defined(STRATA_QUANT_X86_TIERS)
std::vector<uint8_t> make_iq1_m_arbitrary(int n, Rng& r) {
    const size_t nb = (size_t) (n / QK_K);
    std::vector<uint8_t> row(nb * sizeof(block_iq1_m));
    for (uint8_t& b : row) b = (uint8_t) r.next();
    for (size_t i = 0; i < nb; ++i) {
        const uint16_t sign = (uint16_t) ((r.next() & 1u) << 15);
        const uint16_t exp = (uint16_t) ((8u + (r.next() % 8u)) << 10);
        const uint16_t man = (uint16_t) (r.next() & 0x03FFu);
        const uint16_t h = (uint16_t) (sign | exp | man);
        uint16_t* sc = reinterpret_cast<uint16_t*>(blk<block_iq1_m>(row, i)->scales);
        sc[0] = (uint16_t) ((sc[0] & 0x0FFF) | ((h & 0x000F) << 12));
        sc[1] = (uint16_t) ((sc[1] & 0x0FFF) | ((h & 0x00F0) << 8));
        sc[2] = (uint16_t) ((sc[2] & 0x0FFF) | ((h & 0x0F00) << 4));
        sc[3] = (uint16_t) ((sc[3] & 0x0FFF) | (h & 0xF000));
    }
    return row;
}

// mode 0: full signed int8 [-128, 127], mode 1: all -128 (wrapping edge case), mode 2: quantize_q8_K_ref
std::vector<uint8_t> make_q8_K_oracle_act(int n, int mode, Rng& r) {
    const size_t nb = (size_t) (n / QK_K);
    std::vector<uint8_t> row(nb * sizeof(block_q8_K));
    if (mode == 2) {
        std::vector<float> x((size_t) n);
        for (float& v : x) v = (float) ((int) (r.next() % 2001) - 1000) * 1e-3f;
        quantize_q8_K_ref(x.data(), row.data(), n);
        return row;
    }
    for (size_t i = 0; i < nb; ++i) {
        block_q8_K* b = blk<block_q8_K>(row, i);
        b->d = (float) ((int) (r.next() % 201) - 100) * 0.01f;
        for (int j = 0; j < QK_K; ++j)
            b->qs[j] = mode == 1 ? (int8_t) -128 : (int8_t) ((int) (r.next() & 0xFFu) - 128);
        for (int g = 0; g < QK_K / 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) sum += b->qs[g * 16 + j];
            b->bsums[g] = (int16_t) sum;
        }
    }
    return row;
}
#endif

bool check_dot(const DotKernel& k, std::string* why) {
    const TypeInfo* ti = type_info(k.weight);
    const TypeInfo* ai = type_info(k.act);
    if (ti == nullptr || ai == nullptr) return false;
    const int unit = ti->blck > ai->blck ? ti->blck : ai->blck;
    const int counts[] = {1, 2, 3, 5};
    Rng r((uint64_t) k.weight * 1000 + 7);
    for (int c : counts) {
        const int n = unit * c;
        for (int rep = 0; rep < 3; ++rep) {
            const std::vector<uint8_t> w = make_weights(k.weight, n, r);
            const std::vector<uint8_t> a = make_act(k.act, n, r);
            float ref = 0.f, got = 0.f;
            dot_ref(k.weight, n, &ref, w.data(), a.data());
            k.fn(n, &got, w.data(), a.data());
            if (!same_float(ref, got)) {
                if (why) {
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "%s: n=%d reference %.9g (%08x) kernel %.9g (%08x)", k.name, n, ref, f32_to_bits(ref), got,
                                  f32_to_bits(got));
                    *why = buf;
                }
                return false;
            }
        }
    }
#if defined(STRATA_QUANT_X86_TIERS)
    if (k.weight == Type::IQ1_M && k.arith == Arith::Avx2 && k.isa == Isa::Avx2) {
        Rng r2(0x1013A7E1ull);
        for (int c : counts) {
            const int n = unit * c;
            for (int mode = 0; mode < 3; ++mode) {
                const std::vector<uint8_t> w = make_iq1_m_arbitrary(n, r2);
                const std::vector<uint8_t> a = make_q8_K_oracle_act(n, mode, r2);
                float ref = 0.f, got = 0.f;
                avx2::dot_iq1_m_q8_K(n, &ref, w.data(), a.data());
                k.fn(n, &got, w.data(), a.data());
                if (std::memcmp(&ref, &got, sizeof ref) != 0 && !(ref != ref && got != got)) {
                    if (why) {
                        char buf[180];
                        std::snprintf(buf, sizeof buf, "%s: n=%d mode=%d oracle %.9g (%08x) kernel %.9g (%08x)", k.name, n, mode, ref,
                                      f32_to_bits(ref), got, f32_to_bits(got));
                        *why = buf;
                    }
                    return false;
                }
            }
        }
    }
#endif
    return true;
}

bool check_dot_x4(const DotX4Kernel& k, std::string* why) {
    const TypeInfo* ti = type_info(k.weight);
    const TypeInfo* ai = type_info(k.act);
    if (ti == nullptr || ai == nullptr || k.fn == nullptr) return false;
    const int unit = ti->blck > ai->blck ? ti->blck : ai->blck;
    const int counts[] = {1, 2, 3, 5};
    const size_t pads[] = {0, 64};
    Rng r((uint64_t) k.weight * 1000 + 47);
    for (int c : counts) {
        const int n = unit * c;
        const size_t wrow = (size_t) (n / ti->blck) * ti->bytes;
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<uint8_t> w_rows[4];
            for (int row = 0; row < 4; ++row) w_rows[row] = make_weights(k.weight, n, r);
            const std::vector<uint8_t> a = make_act(k.act, n, r);
            float ref[4] = {};
            for (int row = 0; row < 4; ++row) dot_ref(k.weight, n, &ref[row], w_rows[row].data(), a.data());
            for (size_t pad : pads) {
                const size_t stride = wrow + pad;
                std::vector<uint8_t> wbuf(4 * stride, 0xA5);
                for (int row = 0; row < 4; ++row) std::memcpy(wbuf.data() + (size_t) row * stride, w_rows[row].data(), wrow);
                float got[4] = {};
                k.fn(n, got, wbuf.data(), stride, a.data());
                for (int row = 0; row < 4; ++row) {
                    if (!same_float(ref[row], got[row])) {
                        if (why) {
                            char buf[200];
                            std::snprintf(buf, sizeof buf, "%s: n=%d row=%d stride=%zu reference %.9g (%08x) kernel %.9g (%08x)", k.name, n, row, stride,
                                          ref[row], f32_to_bits(ref[row]), got[row], f32_to_bits(got[row]));
                            *why = buf;
                        }
                        return false;
                    }
                }
            }
        }
    }
#if defined(STRATA_QUANT_X86_TIERS)
    if (k.weight == Type::IQ1_M && k.arith == Arith::Avx2 && k.isa == Isa::Avx2) {
        Rng r2(0x1013A7E4ull);
        for (int c : counts) {
            const int n = unit * c;
            const size_t wrow = (size_t) (n / ti->blck) * ti->bytes;
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<uint8_t> w_rows[4];
                for (int row = 0; row < 4; ++row) w_rows[row] = make_iq1_m_arbitrary(n, r2);
                const std::vector<uint8_t> a = make_q8_K_oracle_act(n, mode, r2);
                float ref[4] = {};
                for (int row = 0; row < 4; ++row) avx2::dot_iq1_m_q8_K(n, &ref[row], w_rows[row].data(), a.data());
                for (size_t pad : pads) {
                    const size_t stride = wrow + pad;
                    std::vector<uint8_t> wbuf(4 * stride, 0xA5);
                    for (int row = 0; row < 4; ++row) std::memcpy(wbuf.data() + (size_t) row * stride, w_rows[row].data(), wrow);
                    float got[4] = {};
                    k.fn(n, got, wbuf.data(), stride, a.data());
                    for (int row = 0; row < 4; ++row) {
                        if (std::memcmp(&ref[row], &got[row], sizeof ref[row]) != 0 && !(ref[row] != ref[row] && got[row] != got[row])) {
                            if (why) {
                                char buf[200];
                                std::snprintf(buf, sizeof buf, "%s: n=%d mode=%d row=%d stride=%zu oracle %.9g (%08x) kernel %.9g (%08x)", k.name, n,
                                              mode, row, stride, ref[row], f32_to_bits(ref[row]), got[row], f32_to_bits(got[row]));
                                *why = buf;
                            }
                            return false;
                        }
                    }
                }
            }
        }
    }
#endif
    return true;
}

void oracle_q8_0_1_x86(const float* x, void* vy, int64_t n, bool q81) {
    uint8_t* y = (uint8_t*) vy;
    const size_t stride = q81 ? 36 : 34;
    const size_t qoff = q81 ? 4 : 2;
    auto vmax = [](float a, float b) { return a > b ? a : b; };
    for (int64_t b = 0; b < n / 32; ++b) {
        const float* xb = x + 32 * b;
        float m8[8];
        for (int j = 0; j < 8; ++j) {
            float m = std::fabs(xb[j]);
            m = vmax(m, std::fabs(xb[8 + j]));
            m = vmax(m, std::fabs(xb[16 + j]));
            m = vmax(m, std::fabs(xb[24 + j]));
            m8[j] = m;
        }
        float m4[4];
        for (int j = 0; j < 4; ++j) m4[j] = vmax(m8[4 + j], m8[j]);
        const float amax = vmax(vmax(m4[0], m4[2]), vmax(m4[1], m4[3]));
        const float d = amax / 127.0f;
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        uint8_t* yb = y + (size_t) b * stride;
        const uint16_t dh = fp32_to_fp16(d);
        std::memcpy(yb, &dh, 2);
        uint32_t usum = 0;
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j] * id;
            int32_t q;
            if (std::isnan(v) || v >= 2147483648.0f || v < -2147483648.0f) q = INT32_MIN;
            else q = (int32_t) std::nearbyintf(v);
            const int8_t q8 = (int8_t) (q > 127 ? 127 : (q < -128 ? -128 : q));
            yb[qoff + (size_t) j] = (uint8_t) q8;
            usum += (uint32_t) q;
        }
        if (q81) {
            const uint16_t sh = fp32_to_fp16(d * (float) (int32_t) usum);
            std::memcpy(yb + 2, &sh, 2);
        }
    }
}

void oracle_q8_0_1_neon(const float* x, void* vy, int64_t n, bool q81) {
    uint8_t* y = (uint8_t*) vy;
    const size_t stride = q81 ? 36 : 34;
    const size_t qoff = q81 ? 4 : 2;
    for (int64_t b = 0; b < n / 32; ++b) {
        const float* xb = x + 32 * b;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* yb = y + (size_t) b * stride;
        const uint16_t dh = fp32_to_fp16(d);
        std::memcpy(yb, &dh, 2);
        uint32_t usum = 0;
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j] * id;
            int32_t q;
            if (std::isnan(v)) q = 0;
            else if (v >= 2147483648.0f) q = INT32_MAX;
            else if (v <= -2147483648.0f) q = INT32_MIN;
            else q = (int32_t) std::nearbyintf(v);
            const int8_t q8 = (int8_t) (q > 127 ? 127 : (q < -128 ? -128 : q));
            yb[qoff + (size_t) j] = (uint8_t) q8;
            usum += (uint32_t) q;
        }
        if (q81) {
            const uint16_t sh = fp32_to_fp16(d * (float) (int32_t) usum);
            std::memcpy(yb + 2, &sh, 2);
        }
    }
}

bool check_act(const ActKernel& k, std::string* why) {
    const TypeInfo* ti = type_info(k.act);
    if (ti == nullptr) return false;
    const ActKernel* ref = nullptr;
    const ActTable g = generic_act_table();
    for (int i = 0; i < g.n; ++i)
        if (g.v[i].act == k.act) ref = &g.v[i];
    if (ref == nullptr) return false;
    Rng r(0xAC7 + (uint64_t) k.act);
    for (int c : {1, 2, 3, 5}) {
        const int n = ti->blck * c;
        std::vector<float> x((size_t) n);
        for (float& v : x) v = (float) ((int) (r.next() % 20001) - 10000) * (1.0f / 977.0f);   // arbitrary values, ties are improbable
        std::vector<uint8_t> a((size_t) c * ti->bytes, 0xAB), b((size_t) c * ti->bytes, 0xAB);
        ref->fn(x.data(), a.data(), n);
        k.fn(x.data(), b.data(), n);
        if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
            if (why) *why = std::string(k.name) + ": the blocks differ from the reference quantizer";
            return false;
        }
    }
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const bool is_q8k = k.act == Type::Q8_K;
        const bool is_generic_q8 = !is_q8k && k.arith == Arith::Generic;
        // Upstream generic q8_0_ref/q8_1_ref casts roundf(NaN/Inf) to int8_t (UB under UBSan), so test only all-zero for Generic Q8_0/Q8_1.
        const int nb = is_generic_q8 ? 1 : 5;
        const int n = ti->blck * nb;
        std::vector<float> x((size_t) n, 0.0f);
        if (!is_generic_q8) {
            // block 0: all-zero; block 1: denormals; block 2: all-NaN;
            // block 3: finite max at x[5] + NaN at final lane; block 4: finite max at x[5] + NaN in same SIMD lane
            const int same_lane = ti->blck == 32 ? 21 : 37;
            for (int i = 0; i < ti->blck; ++i) {
                x[(size_t) (1 * ti->blck + i)] = (float) ((i % 7) - 3) * 1e-40f;
                x[(size_t) (2 * ti->blck + i)] = qnan;
                const float fin = (float) ((int) (r.next() % 2001) - 1000) * 0.001f;
                x[(size_t) (3 * ti->blck + i)] = fin;
                x[(size_t) (4 * ti->blck + i)] = fin;
            }
            x[(size_t) (3 * ti->blck + 5)] = 10.0f;
            x[(size_t) (3 * ti->blck + ti->blck - 1)] = qnan;
            x[(size_t) (4 * ti->blck + 5)] = -10.0f;
            x[(size_t) (4 * ti->blck + same_lane)] = qnan;
        }
        std::vector<uint8_t> a((size_t) nb * ti->bytes, 0xAB), b((size_t) nb * ti->bytes, 0xAB);
        if (is_q8k || is_generic_q8) {
            ref->fn(x.data(), a.data(), n);
        } else if (k.arith == Arith::Neon) {
            oracle_q8_0_1_neon(x.data(), a.data(), n, k.act == Type::Q8_1);
        } else {
            const ActKernel* avx2_ref = k.isa == Isa::Avx512 ? act_kernel(k.act, Arith::Avx2, Isa::Avx2) : nullptr;
            if (avx2_ref != nullptr && avx2_ref->arith == Arith::Avx2 && avx2_ref->isa == Isa::Avx2)
                avx2_ref->fn(x.data(), a.data(), n);
            else
                oracle_q8_0_1_x86(x.data(), a.data(), n, k.act == Type::Q8_1);
        }
        k.fn(x.data(), b.data(), n);
        if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
            if (why) *why = std::string(k.name) + ": edge-case blocks differ from the reference quantizer";
            return false;
        }
    }
    return true;
}

// one verdict per (kind, type, arith, isa), computed on first use
struct Verdicts {
    std::mutex mu;
    std::vector<std::pair<uint64_t, bool>> v;
};
Verdicts& verdicts() {
    static Verdicts* x = new Verdicts;
    return *x;
}
uint64_t key(int kind, Type t, Arith a, Isa i) { return ((uint64_t) kind << 32) | ((uint64_t) (int) t << 12) | ((uint64_t) (int) a << 4) | (uint64_t) (int) i; }

}  // namespace

bool selfcheck(const DotKernel& k, std::string* why) { return check_dot(k, why); }
bool selfcheck(const DotX4Kernel& k, std::string* why) { return check_dot_x4(k, why); }
bool selfcheck(const ActKernel& k, std::string* why) { return check_act(k, why); }

const DotKernel* checked_dot_kernel(Type w, Arith a) noexcept {
    const DotKernel* v[16];
    const int n = dot_kernels(w, a, v, 16);
    for (int i = 0; i < n; ++i) {
        const DotKernel* k = v[i];
        if (!isa_ok(k->isa)) continue;
        Verdicts& vd = verdicts();
        const uint64_t kk = key(0, w, a, k->isa);
        bool known = false, ok = false;
        {
            std::lock_guard<std::mutex> lk(vd.mu);
            for (auto& e : vd.v)
                if (e.first == kk) known = true, ok = e.second;
        }
        if (!known) {
            std::string why;
            ok = check_dot(*k, &why);
            if (!ok) std::fprintf(stderr, "strata: quant self-check failed, kernel dropped: %s\n", why.c_str());
            std::lock_guard<std::mutex> lk(vd.mu);
            vd.v.emplace_back(kk, ok);
        }
        if (ok) return k;
    }
    return nullptr;
}

const DotX4Kernel* checked_dot_x4_kernel(Type w, Arith a) noexcept {
    const DotX4Kernel* v[16];
    const int n = dot_x4_kernels(w, a, v, 16);
    for (int i = 0; i < n; ++i) {
        const DotX4Kernel* k = v[i];
        if (!isa_ok(k->isa)) continue;
        Verdicts& vd = verdicts();
        const uint64_t kk = key(2, w, a, k->isa);
        bool known = false, ok = false;
        {
            std::lock_guard<std::mutex> lk(vd.mu);
            for (auto& e : vd.v)
                if (e.first == kk) known = true, ok = e.second;
        }
        if (!known) {
            std::string why;
            ok = check_dot_x4(*k, &why);
            if (!ok) std::fprintf(stderr, "strata: quant self-check failed, kernel dropped: %s\n", why.c_str());
            std::lock_guard<std::mutex> lk(vd.mu);
            vd.v.emplace_back(kk, ok);
        }
        if (ok) return k;
    }
    return nullptr;
}

const ActKernel* checked_act_kernel(Type act, Arith a) noexcept {
    const Isa top = best_isa();
    for (int ii = (int) top; ii >= 0; --ii) {
        const ActKernel* k = act_kernel(act, a, (Isa) ii);
        if (k == nullptr) return nullptr;
        Verdicts& vd = verdicts();
        const uint64_t kk = key(1, act, a, k->isa);
        bool known = false, ok = false;
        {
            std::lock_guard<std::mutex> lk(vd.mu);
            for (auto& e : vd.v)
                if (e.first == kk) known = true, ok = e.second;
        }
        if (!known) {
            std::string why;
            ok = check_act(*k, &why);
            if (!ok) std::fprintf(stderr, "strata: quant self-check failed, kernel dropped: %s\n", why.c_str());
            std::lock_guard<std::mutex> lk(vd.mu);
            vd.v.emplace_back(kk, ok);
        }
        if (ok) return k;
        ii = (int) k->isa;   // continue below the failed kernel's level
    }
    return nullptr;
}

}  // namespace strata::quant
