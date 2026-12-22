// SPDX-License-Identifier: MIT
// tests/core/dot_x4_test.cpp - bit-exact parity tests for all registered 4-row shared-activation dot kernels
// against 1-row Arith::Avx2 kernels across contiguous and padded strides, including -128 activations.

#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::quant;

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

void verify_x4_type(Type wt, Type at, int n) {
    const TypeInfo* wi = strata::quant::type_info(wt);
    const TypeInfo* ai = strata::quant::type_info(at);
    assert(wi != nullptr && ai != nullptr);

    const DotX4Kernel* ks4[16];
    const int nk4 = dot_x4_kernels(wt, Arith::Avx2, ks4, 16);
    std::vector<const DotX4Kernel*> run4;
    for (int i = 0; i < nk4; ++i) {
        if (ks4[i] != nullptr && ks4[i]->fn != nullptr && isa_ok(ks4[i]->isa)) {
            run4.push_back(ks4[i]);
        }
    }
    if (run4.empty()) {
        std::printf("dot_x4_test: %s x4 skipped (no runnable kernel on this CPU)\n", wi->name);
        return;
    }

    const DotKernel* k1 = dot_kernel(wt, Arith::Avx2, Isa::Avx2);
    assert(k1 != nullptr && k1->fn != nullptr);
    const DotKernel* k1_best = dot_kernel(wt, Arith::Avx2);
    assert(k1_best != nullptr && k1_best->fn != nullptr);

    const size_t w_row = row_bytes((int) wt, n);
    const size_t a_row = row_bytes((int) at, n);
    constexpr size_t kPadBytes = 64;
    const size_t w_row_pad = w_row + kPadBytes;
    std::vector<uint8_t> w(4 * w_row);
    std::vector<uint8_t> w_pad(4 * w_row_pad);
    std::vector<uint8_t> a(a_row);

    std::mt19937 rng(0x57A7A000u ^ static_cast<uint32_t>(wt) ^ static_cast<uint32_t>(n));
    constexpr int kNormalTrials = 20;
    constexpr int kTrials = 26;
    for (int trial = 0; trial < kTrials; ++trial) {
        const bool edge_trial = (trial >= kNormalTrials);
        for (auto& b : w) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& b : a) b = static_cast<uint8_t>(rng() & 0xFFu);
        if (trial == 21 || trial == 24 || trial == 25) {
            for (auto& b : w) b = (rng() & 1u) ? 0xFFu : 0x00u;
        } else if (trial == 22) {
            std::fill(w.begin(), w.end(), static_cast<uint8_t>(0x00u));
        } else if (trial == 23) {
            std::fill(w.begin(), w.end(), static_cast<uint8_t>(0xFFu));
        }

        auto make_half = [&](uint8_t* p) {
            uint16_t h = 0;
            if (!edge_trial) {
                // Valid normal fp16 in +/- [0.0078, 2.0) (exponent 8..15 -> bits 8..15 << 10)
                const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
                const uint16_t exp  = static_cast<uint16_t>((8u + (rng() % 8u)) << 10);
                const uint16_t man  = static_cast<uint16_t>(rng() & 0x03FFu);
                h = static_cast<uint16_t>(sign | exp | man);
            } else if (trial == 24) {
                static const uint16_t kExtreme[] = {0x7bff, 0xfbff};
                h = kExtreme[rng() % 2u];
            } else if (trial == 25) {
                static const uint16_t kTiny[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff};
                h = kTiny[rng() % (sizeof(kTiny) / sizeof(kTiny[0]))];
            } else {
                static const uint16_t kEdge[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00};
                h = kEdge[rng() % (sizeof(kEdge) / sizeof(kEdge[0]))];
            }
            std::memcpy(p, &h, 2);
        };
        // Trials 0..11: standard [-127, 127]; trials 12..15: full int8 [-128, 127]; trials 16..19: all -128 activations;
        // trials 20..25: edge fp16 scales (0, -0, subnormals, max) and 0x00/0xff weight patterns.
        auto make_act_q = [&]() -> int8_t {
            if (trial >= 16 && trial < kNormalTrials) return static_cast<int8_t>(-128);
            if (trial == 21 || trial == 22 || trial == 24 || trial == 25) return static_cast<int8_t>(-128);
            if (trial >= 12) return static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
            return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        };
        const int nb_a = n / ai->blck;
        const size_t bs_a = ai->bytes;
        for (int i = 0; i < nb_a; ++i) {
            uint8_t* bp = a.data() + i * bs_a;
            if (at == Type::Q8_0) {
                make_half(bp);
                int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
                for (int k = 0; k < 32; ++k) qs[k] = make_act_q();
            } else if (at == Type::Q8_1) {
                make_half(bp);
                make_half(bp + 2);
                int8_t* qs = reinterpret_cast<int8_t*>(bp + 4);
                for (int k = 0; k < 32; ++k) qs[k] = make_act_q();
            } else if (at == Type::Q8_K) {
                float d = static_cast<float>(static_cast<int>(rng() % 200) - 100) * 0.01f;
                std::memcpy(bp, &d, 4);
                int8_t* qs = reinterpret_cast<int8_t*>(bp + 4);
                int16_t* bsums = reinterpret_cast<int16_t*>(bp + 4 + 256);
                for (int k = 0; k < 256; ++k) qs[k] = make_act_q();
                for (int g = 0; g < 16; ++g) {
                    int s = 0;
                    for (int k = 0; k < 16; ++k) s += qs[g * 16 + k];
                    bsums[g] = static_cast<int16_t>(s);
                }
            }
        }
        const int nb_w = n / wi->blck;
        const size_t bs_w = wi->bytes;
        for (int r = 0; r < 4; ++r) {
            uint8_t* rowp = w.data() + r * w_row;
            for (int i = 0; i < nb_w; ++i) {
                uint8_t* bp = rowp + i * bs_w;
                if (wt == Type::Q2_0 || wt == Type::Q4_0 || wt == Type::Q5_0 || wt == Type::Q8_0 || wt == Type::IQ4_NL || wt == Type::IQ4_XS || wt == Type::IQ3_XXS) {
                    make_half(bp);
                } else if (wt == Type::Q4_1 || wt == Type::Q5_1) {
                    make_half(bp);
                    make_half(bp + 2);
                } else if (wt == Type::Q2_K) {
                    make_half(bp + 80);
                    make_half(bp + 82);
                } else if (wt == Type::Q3_K) {
                    make_half(bp + 108);
                } else if (wt == Type::Q4_K || wt == Type::Q5_K) {
                    make_half(bp);
                    make_half(bp + 2);
                } else if (wt == Type::Q6_K) {
                    make_half(bp + 208);
                } else if (wt == Type::MXFP4) {
                    if (!edge_trial) {
                        bp[0] = static_cast<uint8_t>(120 + (bp[0] % 16));
                    } else if (trial == 24) {
                        static const uint8_t kExtremeE[] = {254, 255};
                        bp[0] = kExtremeE[rng() % 2u];
                    } else if (trial == 25) {
                        static const uint8_t kTinyE[] = {0, 1, 2};
                        bp[0] = kTinyE[rng() % 3u];
                    } else {
                        static const uint8_t kEdgeE[] = {0, 1, 2, 127, 128, 254, 255};
                        bp[0] = kEdgeE[rng() % (sizeof(kEdgeE) / sizeof(kEdgeE[0]))];
                    }
                } else if (wt == Type::IQ1_M) {
                    uint16_t h = 0;
                    make_half(reinterpret_cast<uint8_t*>(&h));
                    uint16_t sc[4];
                    std::memcpy(sc, bp + 48, sizeof(sc));
                    sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((h & 0x000Fu) << 12));
                    sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((h & 0x00F0u) << 8));
                    sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((h & 0x0F00u) << 4));
                    sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (h & 0xF000u));
                    std::memcpy(bp + 48, sc, sizeof(sc));
                }
            }
        }

        std::fill(w_pad.begin(), w_pad.end(), static_cast<uint8_t>(0xA5));
        for (int r = 0; r < 4; ++r) {
            std::memcpy(w_pad.data() + (size_t) r * w_row_pad, w.data() + (size_t) r * w_row, w_row);
        }

        float ref[4] = {};
        for (int r = 0; r < 4; ++r) {
            k1->fn(n, &ref[r], w.data() + (size_t) r * w_row, a.data());
        }

        if (k1_best != k1) {
            for (int r = 0; r < 4; ++r) {
                float got1 = 0.0f;
                k1_best->fn(n, &got1, w.data() + (size_t) r * w_row, a.data());
                const bool both_nan = std::isnan(got1) && std::isnan(ref[r]);
                const bool nan_allowed = edge_trial && both_nan;
                if (!nan_allowed && (std::isnan(got1) || std::isnan(ref[r]) || std::memcmp(&got1, &ref[r], sizeof(float)) != 0)) {
                    std::fprintf(stderr,
                                 "dot_x4_test FAIL: %s (%s vs %s) [1-row] trial=%d row=%d ref=%.9g (%08x) got=%.9g (%08x)\n",
                                 wi->name, k1_best->name, k1->name, trial, r, ref[r], float_bits(ref[r]), got1,
                                 float_bits(got1));
                    std::abort();
                }
            }
        }

        for (const DotX4Kernel* k4 : run4) {
            const struct {
                const char* label;
                const uint8_t* ptr;
                size_t stride;
            } cases[2] = {
                {"contiguous", w.data(), w_row},
                {"padded", w_pad.data(), w_row_pad},
            };
            for (const auto& c : cases) {
                float got[4] = {};
                k4->fn(n, got, c.ptr, c.stride, a.data());
                for (int r = 0; r < 4; ++r) {
                    const bool both_nan = std::isnan(got[r]) && std::isnan(ref[r]);
                    const bool nan_allowed = edge_trial && both_nan;
                    if (!nan_allowed && (std::isnan(got[r]) || std::isnan(ref[r]) || std::memcmp(&got[r], &ref[r], sizeof(float)) != 0)) {
                        std::fprintf(stderr,
                                     "dot_x4_test FAIL: %s (%s vs %s) [%s] trial=%d row=%d ref=%.9g (%08x) got=%.9g (%08x)\n",
                                     wi->name, k4->name, k1->name, c.label, trial, r, ref[r], float_bits(ref[r]), got[r],
                                     float_bits(got[r]));
                        std::abort();
                    }
                }
            }
        }
    }
    if (k1_best != k1) {
        std::printf("dot_x4_test: %s (%s) vs %s PASS (n=%d, %dx4 rows, 1-row, -128)\n", wi->name, k1_best->name, k1->name, n, kTrials);
    }
    for (const DotX4Kernel* k4 : run4) {
        std::printf("dot_x4_test: %s (%s) vs %s PASS (n=%d, %dx4 rows, contiguous+padded, -128)\n", wi->name, k4->name, k1->name, n, kTrials);
    }
}

}  // namespace

int main() {
    const struct {
        Type wt;
        Type at;
    } suites[] = {
        {Type::Q2_0,    Type::Q8_0},
        {Type::Q4_0,    Type::Q8_0},
        {Type::Q4_1,    Type::Q8_1},
        {Type::Q5_0,    Type::Q8_0},
        {Type::Q5_1,    Type::Q8_1},
        {Type::IQ4_NL,  Type::Q8_0},
        {Type::Q8_0,    Type::Q8_0},
        {Type::MXFP4,   Type::Q8_0},
        {Type::Q2_K,    Type::Q8_K},
        {Type::Q3_K,    Type::Q8_K},
        {Type::Q4_K,    Type::Q8_K},
        {Type::Q5_K,    Type::Q8_K},
        {Type::Q6_K,    Type::Q8_K},
        {Type::IQ4_XS,  Type::Q8_K},
        {Type::IQ3_XXS, Type::Q8_K},
        {Type::IQ1_M,   Type::Q8_K},
    };
    for (const auto& s : suites) {
        const TypeInfo* wi = strata::quant::type_info(s.wt);
        assert(wi != nullptr);
        for (int nb : {1, 3, 5}) {
            verify_x4_type(s.wt, s.at, nb * wi->blck);
        }
        if (s.wt == Type::Q2_0) {
            verify_x4_type(s.wt, s.at, 1152);
        } else if (s.wt == Type::MXFP4) {
            verify_x4_type(s.wt, s.at, 2016);
        }
        verify_x4_type(s.wt, s.at, 2048);
    }
    std::printf("dot_x4_test: ALL SUITES PASSED\n");
    return 0;
}
