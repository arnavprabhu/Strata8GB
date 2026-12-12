// tests/quant/dot_avx2_fork_test.cpp - verify STRATA_FORK_OPTS + STRATA_AVX2_REG_SCALES dispatch and bit-exactness.
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace sq = strata::quant;

static int g_fail = 0;
#define CHECK(c, ...)                                  \
    do {                                               \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::printf("FAIL line %d: ", __LINE__);   \
            std::printf(__VA_ARGS__);                  \
            std::printf("\n");                         \
        }                                              \
    } while (0)

static bool env_reg_scales_on() {
    const char* e = std::getenv("STRATA_AVX2_REG_SCALES");
    return e != nullptr && std::atoi(e) != 0;
}

static void make_small_half(std::mt19937& rng, uint8_t* p) {
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    const uint16_t exp  = static_cast<uint16_t>((8u + (rng() % 8u)) << 10);
    const uint16_t man  = static_cast<uint16_t>(rng() & 0x03FFu);
    const uint16_t h    = static_cast<uint16_t>(sign | exp | man);
    std::memcpy(p, &h, 2);
}

static void fill_q8_k(std::mt19937& rng, std::vector<uint8_t>& a, int n) {
    const sq::TypeInfo* ai = sq::type_info(sq::Type::Q8_K);
    const int nb = n / ai->blck;
    for (int i = 0; i < nb; ++i) {
        uint8_t* bp = a.data() + (size_t) i * ai->bytes;
        const float d = static_cast<float>(static_cast<int>(rng() % 200) - 100) * 0.01f;
        std::memcpy(bp, &d, 4);
        int8_t* qs = reinterpret_cast<int8_t*>(bp + 4);
        int16_t* bsums = reinterpret_cast<int16_t*>(bp + 4 + 256);
        for (int k = 0; k < 256; ++k) qs[k] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int k = 0; k < 16; ++k) s += qs[g * 16 + k];
            bsums[g] = static_cast<int16_t>(s);
        }
    }
}

static void fill_weights(std::mt19937& rng, sq::Type wt, std::vector<uint8_t>& w, int rows, int n) {
    const sq::TypeInfo* wi = sq::type_info(wt);
    const size_t w_row = sq::row_bytes((int) wt, n);
    const int nb = n / wi->blck;
    for (auto& b : w) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (int r = 0; r < rows; ++r) {
        uint8_t* rowp = w.data() + (size_t) r * w_row;
        for (int i = 0; i < nb; ++i) {
            uint8_t* bp = rowp + (size_t) i * wi->bytes;
            make_small_half(rng, bp);
            if (wt == sq::Type::Q4_K || wt == sq::Type::Q5_K) make_small_half(rng, bp + 2);
        }
    }
}

int main() {
    if (!sq::isa_ok(sq::Isa::Avx2)) {
        std::printf("dot_avx2_fork_test: skipped (CPU lacks AVX2)\n");
        return 0;
    }

#ifdef STRATA_FORK_OPTS
    const bool expect_reg = env_reg_scales_on();
#else
    const bool expect_reg = false;
#endif

    struct Case {
        sq::Type wt;
        const char* base_name;
        const char* fork_name;
        const char* x4_base_name;
        const char* x4_fork_name;
    };
    const Case cases[] = {
        {sq::Type::Q4_K,   "avx2_q4_K_q8_K",   "avx2_q4_K_q8_K_reg",   "avx2_q4_K_q8_K_x4",   "avx2_q4_K_q8_K_x4_reg"},
        {sq::Type::Q5_K,   "avx2_q5_K_q8_K",   "avx2_q5_K_q8_K_reg",   nullptr,               nullptr},
        {sq::Type::IQ4_XS, "avx2_iq4_xs_q8_K", "avx2_iq4_xs_q8_K_reg", "avx2_iq4_xs_q8_K_x4", "avx2_iq4_xs_q8_K_x4_reg"},
    };

    const int n = 1024;
    const size_t a_row = sq::row_bytes((int) sq::Type::Q8_K, n);
    std::vector<uint8_t> a(a_row);
    std::mt19937 rng(0xF02C2026u);

    for (const Case& c : cases) {
        const sq::DotKernel* k = sq::dot_kernel(c.wt, sq::Arith::Avx2, sq::Isa::Avx2);
        CHECK(k != nullptr, "dot_kernel returned null");
        if (k != nullptr) {
            const char* want = expect_reg ? c.fork_name : c.base_name;
            CHECK(std::strcmp(k->name, want) == 0, "dot_kernel name=%s expected=%s", k->name, want);
        }

        if (c.x4_base_name != nullptr) {
            const sq::DotX4Kernel* k4 = sq::dot_x4_kernel(c.wt, sq::Arith::Avx2, sq::Isa::Avx2);
            CHECK(k4 != nullptr, "dot_x4_kernel returned null");
            if (k4 != nullptr) {
                const char* want4 = expect_reg ? c.x4_fork_name : c.x4_base_name;
                CHECK(std::strcmp(k4->name, want4) == 0, "dot_x4_kernel name=%s expected=%s", k4->name, want4);
            }
        }

        if (expect_reg) {
            // Compare fork kernel vs upstream kernel in dot_kernels() bit-for-bit.
            const sq::DotKernel* ks[16];
            const int nk = sq::dot_kernels(c.wt, sq::Arith::Avx2, ks, 16);
            const sq::DotKernel* k_base = nullptr;
            const sq::DotKernel* k_fork = nullptr;
            for (int i = 0; i < nk; ++i) {
                if (std::strcmp(ks[i]->name, c.base_name) == 0) k_base = ks[i];
                if (std::strcmp(ks[i]->name, c.fork_name) == 0) k_fork = ks[i];
            }
            CHECK(k_base != nullptr && k_fork != nullptr, "missing base or fork kernel for %s", c.base_name);
            if (k_base != nullptr && k_fork != nullptr) {
                const size_t w_row = sq::row_bytes((int) c.wt, n);
                std::vector<uint8_t> w(4 * w_row);
                for (int trial = 0; trial < 16; ++trial) {
                    fill_q8_k(rng, a, n);
                    fill_weights(rng, c.wt, w, 4, n);
                    float ref[4] = {};
                    float got[4] = {};
                    for (int r = 0; r < 4; ++r) {
                        k_base->fn(n, &ref[r], w.data() + (size_t) r * w_row, a.data());
                        k_fork->fn(n, &got[r], w.data() + (size_t) r * w_row, a.data());
                        CHECK(std::memcmp(&ref[r], &got[r], sizeof(float)) == 0,
                              "%s trial %d row %d mismatch: ref=%g got=%g", c.fork_name, trial, r, (double) ref[r], (double) got[r]);
                    }
                    if (c.x4_fork_name != nullptr) {
                        const sq::DotX4Kernel* k4 = sq::dot_x4_kernel(c.wt, sq::Arith::Avx2, sq::Isa::Avx2);
                        float got4[4] = {};
                        k4->fn(n, got4, w.data(), w_row, a.data());
                        for (int r = 0; r < 4; ++r) {
                            CHECK(std::memcmp(&ref[r], &got4[r], sizeof(float)) == 0,
                                  "%s trial %d row %d mismatch: ref=%g got4=%g", c.x4_fork_name, trial, r, (double) ref[r], (double) got4[r]);
                        }
                    }
                }
            }
        }
    }

    std::printf("dot_avx2_fork_test (expect_reg=%d): %d failures -> %s\n", expect_reg ? 1 : 0, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
