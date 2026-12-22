// dot_avx2_verify: the optimised Avx2 kernels of dot_avx2.cpp against the plain kernels of the same translation unit (bit identical), and the 4-row
// kernels against the one-row kernels (bit identical per row).  Weights and activations are random bytes (all quants, -128 activations, subnormal /
// negative / zero scales), plus real Q8_K activations made by the reference quantiser.  Also a float64 sanity bound against the exact value.
// Built against the library of the *new* dot_avx2 (tests/clean_p2/build_quant_manual.sh with USE_CLEAN=1); the plain kernels are called by their
// namespace-qualified names.
// usage: dot_avx2_verify [rows per type]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "internal.hpp"
#include "model_ref.hpp"
#include "probe_blocks.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

static constexpr int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
namespace strata::quant::generic {
void dot_q2_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT x, const void* STRATA_RESTRICT y);
}  // namespace strata::quant::generic
namespace strata::quant::avx2 {
#define DECL(N)                                                                                                         \
    void dot_##N(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT x, const void* STRATA_RESTRICT y);                                                        \
    void dot_##N##_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT x, const void* STRATA_RESTRICT y);
DECL(q4_0_q8_0) DECL(q4_1_q8_1) DECL(q5_0_q8_0) DECL(q5_1_q8_1) DECL(q8_0_q8_0) DECL(iq4_nl_q8_0) DECL(mxfp4_q8_0) DECL(q4_K_q8_K) DECL(q5_K_q8_K) DECL(q6_K_q8_K) DECL(iq1_m_q8_K) DECL(iq2_xxs_q8_K) DECL(iq2_xs_q8_K) DECL(iq3_xxs_q8_K) DECL(iq3_s_q8_K) DECL(iq4_xs_q8_K)
void dot_q2_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT x, const void* STRATA_RESTRICT y);
void dot_q2_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_q4_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_q4_1_q8_1_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_q5_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_q5_1_q8_1_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_q8_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_iq4_nl_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_mxfp4_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_q4_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_iq1_m_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
void dot_iq4_xs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w, size_t rb, const void* STRATA_RESTRICT a);
}  // namespace strata::quant::avx2

using namespace strata::quant;
typedef void (*Fn)(int, float* STRATA_RESTRICT, const void* STRATA_RESTRICT, const void* STRATA_RESTRICT);
typedef void (*Fn4)(int, float*, const void* STRATA_RESTRICT, size_t, const void* STRATA_RESTRICT);

struct T {
    const char* name;
    Type st;
    PT pt;
    int wb, ab, elems;
    Fn plain, opt;
    Fn4 x4;
    bool x4_dispatched;
};

static uint16_t special_half(std::mt19937_64& rng) {
    static const uint16_t sp[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x2e66, 0x5640};
    return (rng() % 3 == 0) ? sp[rng() % (sizeof sp / sizeof sp[0])] : rand_half(rng, -14, 8);
}

static const std::vector<std::vector<int>>& load_grid_table(const char* filename, size_t expected_rows, std::vector<std::vector<int>>& cache) {
    if (cache.empty()) {
        const char* dir = std::getenv("STRATA_FORMAT_TABLES");
        const std::string path = std::string(dir ? dir : "terminal/tools/format_tables") + "/" + filename;
        std::ifstream f(path);
        std::string ln;
        while (std::getline(f, ln)) {
            if (ln.empty() || ln[0] == '#') continue;
            std::istringstream ss(ln.substr(ln.find(':') + 1));
            std::vector<int> r;
            int v;
            while (ss >> v) r.push_back(v);
            cache.push_back(r);
        }
        if (cache.size() != expected_rows) {
            std::fprintf(stderr, "dot_avx2_verify: %s has %zu rows, %zu expected; set STRATA_FORMAT_TABLES\n", path.c_str(), cache.size(), expected_rows);
            std::exit(2);
        }
    }
    return cache;
}

static const std::vector<std::vector<int>>& iq1s_grid_table() {
    static std::vector<std::vector<int>> g;
    return load_grid_table("iq1s_grid.txt", 2048, g);
}

static const std::vector<std::vector<int>>& iq2xxs_grid_table() {
    static std::vector<std::vector<int>> g;
    return load_grid_table("iq2xxs_grid.txt", 256, g);
}

static const std::vector<std::vector<int>>& iq2xs_grid_table() {
    static std::vector<std::vector<int>> g;
    return load_grid_table("iq2xs_grid.txt", 512, g);
}

static const std::vector<std::vector<int>>& iq3s_grid_table() {
    static std::vector<std::vector<int>> g;
    return load_grid_table("iq3s_grid.txt", 512, g);
}

int main(int argc, char** argv) {
    const long rows = argc > 1 ? atol(argv[1]) : 100000;
    using namespace strata::quant::avx2;
    const T types[] = {
        {"q2_0", Type::Q2_0, PQ8_0, 18, 68, 64, strata::quant::generic::dot_q2_0_q8_0_generic, dot_q2_0_q8_0, dot_q2_0_q8_0_x4_avx2, true},
        {"q4_0", Type::Q4_0, PQ8_0, 18, 34, 32, dot_q4_0_q8_0, dot_q4_0_q8_0_opt, dot_q4_0_q8_0_x4_avx2, true},
        {"q4_1", Type::Q4_1, PQ5_1, 20, 36, 32, dot_q4_1_q8_1, dot_q4_1_q8_1_opt, dot_q4_1_q8_1_x4_avx2, true},
        {"q5_0", Type::Q5_0, PQ8_0, 22, 34, 32, dot_q5_0_q8_0, dot_q5_0_q8_0_opt, dot_q5_0_q8_0_x4_avx2, true},
        {"q5_1", Type::Q5_1, PQ5_1, 24, 36, 32, dot_q5_1_q8_1, dot_q5_1_q8_1_opt, dot_q5_1_q8_1_x4_avx2, true},
        {"q8_0", Type::Q8_0, PQ8_0, 34, 34, 32, dot_q8_0_q8_0, dot_q8_0_q8_0_opt, dot_q8_0_q8_0_x4_avx2, true},
        {"iq4_nl", Type::IQ4_NL, PQ8_0, 18, 34, 32, dot_iq4_nl_q8_0, dot_iq4_nl_q8_0_opt, dot_iq4_nl_q8_0_x4_avx2, true},
        {"mxfp4", Type::MXFP4, PQ8_0, 17, 34, 32, dot_mxfp4_q8_0, dot_mxfp4_q8_0_opt, dot_mxfp4_q8_0_x4_avx2, true},
        {"q4_K", Type::Q4_K, PQ4_K, 144, 292, 256, dot_q4_K_q8_K, dot_q4_K_q8_K_opt, dot_q4_K_q8_K_x4_avx2, false},
        {"q5_K", Type::Q5_K, PQ5_K, 176, 292, 256, dot_q5_K_q8_K, dot_q5_K_q8_K_opt, nullptr, false},
        {"q6_K", Type::Q6_K, PQ6_K, 210, 292, 256, dot_q6_K_q8_K, dot_q6_K_q8_K_opt, nullptr, false},
        {"iq1_m", Type::IQ1_M, PQ8_0, 56, 292, 256, dot_iq1_m_q8_K, dot_iq1_m_q8_K_opt, dot_iq1_m_q8_K_x4_avx2, false},
        {"iq2_xxs", Type::IQ2_XXS, PQ8_0, 66, 292, 256, dot_iq2_xxs_q8_K, dot_iq2_xxs_q8_K_opt, nullptr, false},
        {"iq2_xs", Type::IQ2_XS, PQ8_0, 74, 292, 256, dot_iq2_xs_q8_K, dot_iq2_xs_q8_K_opt, nullptr, false},
        {"iq3_xxs", Type::IQ3_XXS, PIQ3_XXS, 98, 292, 256, dot_iq3_xxs_q8_K, dot_iq3_xxs_q8_K_opt, nullptr, false},
        {"iq3_s", Type::IQ3_S, PIQ3_XXS, 110, 292, 256, dot_iq3_s_q8_K, dot_iq3_s_q8_K_opt, nullptr, false},
        {"iq4_xs", Type::IQ4_XS, PIQ4_XS, 136, 292, 256, dot_iq4_xs_q8_K, dot_iq4_xs_q8_K_opt, dot_iq4_xs_q8_K_x4_avx2, false},
    };
    std::mt19937_64 rng(424242);
    int fail = 0;
    for (const T& t : types) {
        const DotX4Kernel* dk4 = dot_x4_kernel(t.st, Arith::Avx2, Isa::Avx2);
        if (t.x4_dispatched) {
            if (dk4 == nullptr || dk4->fn != t.x4 || dk4->isa != Isa::Avx2 || dk4->arith != Arith::Avx2) {
                printf("FAIL %-8s dispatch: dot_x4_kernel(Avx2, Avx2) did not return expected kX4Table kernel\n", t.name);
                ++fail;
            }
        } else if (dk4 != nullptr) {
            printf("FAIL %-8s dispatch: unexpected AVX2 x4 kernel %s\n", t.name, dk4->name);
            ++fail;
        }
        long bad = 0, bad_x4 = 0, bad_val = 0, nval = 0, nx4 = 0;
        double worst_rel = 0;
        static const int kLargeNb[] = {16, 17, 32, 33, 64};
        for (long it = 0; it < rows; ++it) {
            const int nb = (it % 20 == 0) ? kLargeNb[(it / 20) % 5] : (1 + (int)(rng() % 9));
            const int n = nb * t.elems;
            const int nrow = t.x4 ? 4 : 1;
            std::vector<uint8_t> w((size_t)nrow * nb * t.wb), a((size_t)nb * t.ab);
            const int style = (int)(rng() % 6);
            for (auto& b : w) b = (uint8_t)rng();
            if (style == 1) for (auto& b : w) b = (rng() & 1) ? 0xff : 0x00;    // extreme quants
            if (style == 2) for (auto& b : w) b = (rng() & 3) ? 0 : (uint8_t)rng();
            // scales
            for (int r = 0; r < nrow; ++r)
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = &w[((size_t)r * nb + b) * t.wb];
                    if (t.st == Type::IQ1_M) {
                        const uint16_t h = special_half(rng);
                        uint16_t sc[4];
                        std::memcpy(sc, p + 48, sizeof sc);
                        sc[0] = (uint16_t)((sc[0] & 0x0FFFu) | ((h & 0x000Fu) << 12));
                        sc[1] = (uint16_t)((sc[1] & 0x0FFFu) | ((h & 0x00F0u) << 8));
                        sc[2] = (uint16_t)((sc[2] & 0x0FFFu) | ((h & 0x0F00u) << 4));
                        sc[3] = (uint16_t)((sc[3] & 0x0FFFu) | (h & 0xF000u));
                        std::memcpy(p + 48, sc, sizeof sc);
                    } else if (t.st == Type::MXFP4) {
                        static const uint8_t sp_e[] = {0, 1, 2, 127, 128, 254, 255};
                        p[0] = (rng() % 3 == 0) ? sp_e[rng() % (sizeof sp_e / sizeof sp_e[0])] : (uint8_t)rng();
                    } else {
                        put_half(p + (t.pt == PQ6_K ? 208 : 0), special_half(rng));
                        if (t.pt == PQ4_K || t.pt == PQ5_K || t.st == Type::Q4_1 || t.st == Type::Q5_1) put_half(p + 2, special_half(rng));
                    }
                }
            // activation
            const bool real = (it & 1) == 0;
            if (real) {
                std::vector<float> x(n);
                std::normal_distribution<float> nd(0.f, (rng() % 4 == 0) ? 1e-3f : 1.f);
                for (auto& v : x) v = nd(rng);
                if (t.st == Type::Q2_0 || t.st == Type::Q4_0 || t.st == Type::Q5_0 || t.st == Type::Q8_0 || t.st == Type::IQ4_NL || t.st == Type::MXFP4) {
                    quantize_q8_0_ref(x.data(), a.data(), n);
                } else if (t.st == Type::Q4_1 || t.st == Type::Q5_1) {
                    quantize_q8_1_ref(x.data(), a.data(), n);
                } else {
                    quantize_q8_K_ref(x.data(), a.data(), n);
                }
            } else {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = &a[(size_t)b * t.ab];
                    if (t.st == Type::Q2_0) {
                        for (int k = 0; k < 2; ++k) {
                            uint8_t* pk = p + k * 34;
                            put_half(pk, special_half(rng));
                            for (int i = 0; i < 32; ++i) pk[2 + i] = (style == 3) ? 0x80 : (uint8_t)rng();
                        }
                    } else if (t.st == Type::Q8_0 || t.st == Type::MXFP4 || t.st == Type::Q4_0 || t.st == Type::Q5_0 || t.st == Type::IQ4_NL) {
                        put_half(p, special_half(rng));
                        for (int i = 0; i < 32; ++i) p[2 + i] = (style == 3) ? 0x80 : (uint8_t)rng();
                    } else if (t.st == Type::Q4_1 || t.st == Type::Q5_1) {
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
                        if (style == 5) for (int k = 0; k < 16; ++k) { int16_t s = (int16_t)rng(); std::memcpy(p + 260 + 2 * k, &s, 2); }   // bsums not tied to qs
                    }
                }
            }
            float rp = 0, ro = 0;
            t.plain(n, &rp, w.data(), a.data());
            t.opt(n, &ro, w.data(), a.data());
            if (std::memcmp(&rp, &ro, 4) && !(rp != rp && ro != ro)) {
                if (++bad <= 3) printf("  %s MISMATCH n=%d style=%d plain %.9g (%08x) opt %.9g (%08x)\n", t.name, n, style, rp, *(uint32_t*)&rp, ro, *(uint32_t*)&ro);
            }
            if (t.x4) {
                const size_t wrow = (size_t)nb * t.wb;
                const size_t pad = (1 + (size_t)(it % 4)) * 16;
                const size_t wrow_pad = wrow + pad;
                std::vector<uint8_t> w_pad(4 * wrow_pad, 0xA5);
                for (int r = 0; r < 4; ++r) std::memcpy(&w_pad[(size_t)r * wrow_pad], &w[(size_t)r * wrow], wrow);
                float o4[4], o4_pad[4];
                t.x4(n, o4, w.data(), wrow, a.data());
                t.x4(n, o4_pad, w_pad.data(), wrow_pad, a.data());
                for (int r = 0; r < 4; ++r) {
                    float one = 0;
                    t.plain(n, &one, &w[(size_t)r * wrow], a.data());
                    ++nx4;
                    if (std::memcmp(&one, &o4[r], 4) && !(one != one && o4[r] != o4[r])) ++bad_x4;
                    ++nx4;
                    if (std::memcmp(&one, &o4_pad[r], 4) && !(one != one && o4_pad[r] != o4_pad[r])) ++bad_x4;
                }
            }
            // float64 sanity: |opt - V| <= 2^-20 * sum |terms|, V from the exact integer lanes (types with a lane model)
            if (t.pt != PQ8_0 && t.pt != PQ5_1 && t.st != Type::IQ1_M && t.st != Type::IQ3_S && real) {
                ProbeType pt{t.name, t.pt, strata::quant::Type::Q8_0, t.elems, t.wb, t.ab};
                ProbeRow row(pt, nb);
                std::memcpy(row.w.data(), w.data(), (size_t)nb * t.wb);
                std::memcpy(row.a.data(), a.data(), (size_t)nb * t.ab);
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    int lane[8];
                    lane_ints(t.pt, row.wb(b), row.ab(b), lane);
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) tot += lane[l];
                    const double term = (double)row.D(b) * (double)tot;
                    V += term;
                    for (int l = 0; l < 8; ++l) S += std::fabs((double)row.D(b) * (double)lane[l]);   // the error scale is the lane magnitudes, not their cancelling sum
                    if (t.pt == PQ4_K || t.pt == PQ5_K) {
                        const uint8_t* s12 = row.wb(b) + 4;
                        const int16_t* bs = (const int16_t*)(row.ab(b) + 260);
                        long M = 0, Mk[4] = {0, 0, 0, 0};
                        for (int j = 0; j < 8; ++j) {
                            const int mj = j < 4 ? (s12[j + 4] & 63) : ((s12[j + 4] >> 4) | ((s12[j] >> 6) << 4));
                            M += (long)mj * (bs[2 * j] + bs[2 * j + 1]);
                            Mk[j / 2] += (long)mj * (bs[2 * j] + bs[2 * j + 1]);
                        }
                        const double dmv = (double)fp16_to_fp32(get_half(row.wb(b) + 2)) * (double)row.act_d(b);
                        V -= dmv * (double)M;
                        if (t.pt == PQ4_K) for (int k = 0; k < 4; ++k) S += std::fabs(dmv * (double)Mk[k]);   // four min lanes
                        else S += std::fabs(dmv * (double)M);
                    }
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {   // outside the subnormal / overflow ranges the relative bound is meaningful
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::Q2_0) {
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 18];
                    const double d0 = (double)fp16_to_fp32(get_half(xb));
                    for (int k = 0; k < 2; ++k) {
                        const uint8_t* yb = &a[(size_t)(2 * b + k) * 34];
                        const double d1 = (double)fp16_to_fp32(get_half(yb));
                        const uint8_t* qs = xb + 2 + k * 8;
                        const int8_t* qy = (const int8_t*)(yb + 2);
                        int sumi = 0;
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t byte = qs[j];
                            sumi += ((int)((byte >> 0) & 3) - 1) * (int)qy[j * 4 + 0];
                            sumi += ((int)((byte >> 2) & 3) - 1) * (int)qy[j * 4 + 1];
                            sumi += ((int)((byte >> 4) & 3) - 1) * (int)qy[j * 4 + 2];
                            sumi += ((int)((byte >> 6) & 3) - 1) * (int)qy[j * 4 + 3];
                        }
                        const double term = d0 * d1 * (double)sumi;
                        V += term;
                        S += std::fabs(term);
                    }
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::Q4_0) {
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 18];
                    const uint8_t* yb = &a[(size_t)b * 34];
                    const double d = (double)fp16_to_fp32(get_half(xb)) * (double)fp16_to_fp32(get_half(yb));
                    const uint8_t* qs = xb + 2;
                    const int8_t* qy = (const int8_t*)(yb + 2);
                    int lane[8] = {};
                    for (int j = 0; j < 16; ++j) {
                        const int q4_lo = (int)(qs[j] & 0x0f) - 8;
                        const int q4_hi = (int)(qs[j] >> 4) - 8;
                        const int ax_lo = q4_lo < 0 ? -q4_lo : q4_lo;
                        const int sy_lo = (int)(int8_t)(q4_lo < 0 ? -(int)qy[j] : (int)qy[j]);
                        const int ax_hi = q4_hi < 0 ? -q4_hi : q4_hi;
                        const int sy_hi = (int)(int8_t)(q4_hi < 0 ? -(int)qy[16 + j] : (int)qy[16 + j]);
                        lane[j / 4] += ax_lo * sy_lo;
                        lane[4 + j / 4] += ax_hi * sy_hi;
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot;
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::Q4_1) {
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 20];
                    const uint8_t* yb = &a[(size_t)b * 36];
                    const double d = (double)fp16_to_fp32(get_half(xb)) * (double)fp16_to_fp32(get_half(yb));
                    const double ms = (double)fp16_to_fp32(get_half(xb + 2)) * (double)fp16_to_fp32(get_half(yb + 2));
                    const uint8_t* qs = xb + 4;
                    const int8_t* qy = (const int8_t*)(yb + 4);
                    int lane[8] = {};
                    for (int j = 0; j < 16; ++j) {
                        const int u_lo = (int)(qs[j] & 0x0f);
                        const int u_hi = (int)(qs[j] >> 4);
                        lane[j / 4] += u_lo * (int)qy[j];
                        lane[4 + j / 4] += u_hi * (int)qy[16 + j];
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot + ms;
                    S += std::fabs(ms);
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::Q5_0) {
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 22];
                    const uint8_t* yb = &a[(size_t)b * 34];
                    const double d = (double)fp16_to_fp32(get_half(xb)) * (double)fp16_to_fp32(get_half(yb));
                    uint32_t qh = 0;
                    std::memcpy(&qh, xb + 2, 4);
                    const uint8_t* qs = xb + 6;
                    const int8_t* qy = (const int8_t*)(yb + 2);
                    int lane[8] = {};
                    for (int j = 0; j < 16; ++j) {
                        const int q5_lo = ((int)(qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4)) - 16;
                        const int q5_hi = ((int)(qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4)) - 16;
                        const int ax_lo = q5_lo < 0 ? -q5_lo : q5_lo;
                        const int sy_lo = (int)(int8_t)(q5_lo < 0 ? -(int)qy[j] : (int)qy[j]);
                        const int ax_hi = q5_hi < 0 ? -q5_hi : q5_hi;
                        const int sy_hi = (int)(int8_t)(q5_hi < 0 ? -(int)qy[16 + j] : (int)qy[16 + j]);
                        lane[j / 4] += ax_lo * sy_lo;
                        lane[4 + j / 4] += ax_hi * sy_hi;
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot;
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::Q5_1) {
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 24];
                    const uint8_t* yb = &a[(size_t)b * 36];
                    const double d = (double)fp16_to_fp32(get_half(xb)) * (double)fp16_to_fp32(get_half(yb));
                    const double ms = (double)fp16_to_fp32(get_half(xb + 2)) * (double)fp16_to_fp32(get_half(yb + 2));
                    uint32_t qh = 0;
                    std::memcpy(&qh, xb + 4, 4);
                    const uint8_t* qs = xb + 8;
                    const int8_t* qy = (const int8_t*)(yb + 4);
                    int lane[8] = {};
                    for (int j = 0; j < 16; ++j) {
                        const int u_lo = (int)(qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4);
                        const int u_hi = (int)(qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
                        lane[j / 4] += u_lo * (int)qy[j];
                        lane[4 + j / 4] += u_hi * (int)qy[16 + j];
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot + ms;
                    S += std::fabs(ms);
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::Q8_0) {
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 34];
                    const uint8_t* yb = &a[(size_t)b * 34];
                    const double d0 = (double)fp16_to_fp32(get_half(xb));
                    const double d1 = (double)fp16_to_fp32(get_half(yb));
                    const int8_t* qx = (const int8_t*)(xb + 2);
                    const int8_t* qy = (const int8_t*)(yb + 2);
                    int lane[8] = {};
                    for (int j = 0; j < 32; ++j) {
                        const int ax = qx[j] < 0 ? -(int)qx[j] : (int)qx[j];
                        const int sy = (int)(int8_t)(qx[j] < 0 ? -(int)qy[j] : (int)qy[j]);
                        lane[j / 4] += ax * sy;
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d0 * d1 * (double)lane[l]);
                    }
                    V += d0 * d1 * (double)tot;
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::IQ4_NL) {
                double V = 0, S = 0;
                const int nb_even = nb & ~1;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 18];
                    const uint8_t* yb = &a[(size_t)b * 34];
                    const double d = (double)fp16_to_fp32(get_half(yb)) * (double)fp16_to_fp32(get_half(xb));
                    const uint8_t* qs = xb + 2;
                    const int8_t* qy = (const int8_t*)(yb + 2);
                    if (b < nb_even) {
                        int lane[8] = {};
                        for (int j = 0; j < 16; ++j) {
                            const int q4_lo = kKV[qs[j] & 0x0f];
                            const int q4_hi = kKV[qs[j] >> 4];
                            const int ax_lo = q4_lo < 0 ? -q4_lo : q4_lo;
                            const int sy_lo = (int)(int8_t)(q4_lo < 0 ? -(int)qy[j] : (int)qy[j]);
                            const int ax_hi = q4_hi < 0 ? -q4_hi : q4_hi;
                            const int sy_hi = (int)(int8_t)(q4_hi < 0 ? -(int)qy[16 + j] : (int)qy[16 + j]);
                            lane[j / 4] += ax_lo * sy_lo;
                            lane[4 + j / 4] += ax_hi * sy_hi;
                        }
                        int tot = 0;
                        for (int l = 0; l < 8; ++l) {
                            tot += lane[l];
                            S += std::fabs(d * (double)lane[l]);
                        }
                        V += d * (double)tot;
                    } else {
                        int sumi = 0;
                        for (int j = 0; j < 16; ++j) {
                            sumi += (int)qy[j] * kKV[qs[j] & 0x0f];
                            sumi += (int)qy[16 + j] * kKV[qs[j] >> 4];
                        }
                        const double term = d * (double)sumi;
                        V += term;
                        S += std::fabs(term);
                    }
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::IQ1_M && real) {
                const auto& G = iq1s_grid_table();
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 56];
                    const uint8_t* yb = &a[(size_t)b * 292];
                    float act_d = 0;
                    std::memcpy(&act_d, yb, 4);
                    const int8_t* q8 = (const int8_t*)(yb + 4);
                    const uint8_t* qs = xb;
                    const uint8_t* qh = xb + 32;
                    uint16_t sc[4];
                    std::memcpy(sc, xb + 48, sizeof sc);
                    const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
                    const double d = (double)fp16_to_fp32(scale_u16) * (double)act_d;
                    int lane1[8] = {}, lane2[8] = {};
                    for (int ib = 0; ib < 8; ++ib) {
                        const int ls1 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1;
                        const int ls2 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1;
                        for (int l = 0; l < 4; ++l) {
                            const int gidx = qs[ib * 4 + l] | (((int)qh[ib * 2 + l / 2] << (8 - 4 * (l % 2))) & 0x700);
                            const auto& grid = G[(size_t)gidx];
                            const int delta = (qh[ib * 2 + l / 2] & ((l % 2) ? 0x80 : 0x08)) ? -1 : 1;
                            const int ls = (l < 2) ? ls1 : ls2;
                            for (int j = 0; j < 8; ++j) {
                                const int8_t qa = q8[ib * 32 + l * 8 + j];
                                const int gv = grid[(size_t)j];
                                const int sy1 = (int)(int8_t)(gv < 0 ? -(int)qa : (int)qa);
                                const int sy2 = (int)(int8_t)(delta < 0 ? -(int)qa : (int)qa);
                                const int ll = (l * 8 + j) / 4;
                                lane1[ll] += ls * (gv < 0 ? -gv : gv) * sy1;
                                lane2[ll] += ls * sy2;
                            }
                        }
                    }
                    int tot1 = 0, tot2 = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot1 += lane1[l];
                        tot2 += lane2[l];
                        S += std::fabs(d) * (std::fabs((double)lane1[l]) + 0.125 * std::fabs((double)lane2[l]));
                    }
                    V += d * ((double)tot1 + 0.125 * (double)tot2);
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::MXFP4) {
                double V = 0, S = 0;
                const int nb_even = nb & ~1;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 17];
                    const uint8_t* yb = &a[(size_t)b * 34];
                    const double d = (double)fp16_to_fp32(get_half(yb)) * (double)e8m0_to_fp32_half(xb[0]);
                    const uint8_t* qs = xb + 1;
                    const int8_t* qy = (const int8_t*)(yb + 2);
                    if (b < nb_even) {
                        int lane[8] = {};
                        for (int j = 0; j < 16; ++j) {
                            const int q4_lo = kvalues_fp4[qs[j] & 0x0f];
                            const int q4_hi = kvalues_fp4[qs[j] >> 4];
                            const int ax_lo = q4_lo < 0 ? -q4_lo : q4_lo;
                            const int sy_lo = (int)(int8_t)(q4_lo < 0 ? -(int)qy[j] : (int)qy[j]);
                            const int ax_hi = q4_hi < 0 ? -q4_hi : q4_hi;
                            const int sy_hi = (int)(int8_t)(q4_hi < 0 ? -(int)qy[16 + j] : (int)qy[16 + j]);
                            lane[j / 4] += ax_lo * sy_lo;
                            lane[4 + j / 4] += ax_hi * sy_hi;
                        }
                        int tot = 0;
                        for (int l = 0; l < 8; ++l) {
                            tot += lane[l];
                            S += std::fabs(d * (double)lane[l]);
                        }
                        V += d * (double)tot;
                    } else {
                        int sumi = 0;
                        for (int j = 0; j < 16; ++j) {
                            sumi += (int)qy[j] * (int)kvalues_fp4[qs[j] & 0x0f];
                            sumi += (int)qy[16 + j] * (int)kvalues_fp4[qs[j] >> 4];
                        }
                        const double term = d * (double)sumi;
                        V += term;
                        S += std::fabs(term);
                    }
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::IQ2_XXS && real) {
                const auto& G = iq2xxs_grid_table();
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 66];
                    const uint8_t* yb = &a[(size_t)b * 292];
                    float act_d = 0;
                    std::memcpy(&act_d, yb, 4);
                    const double d = 0.125 * (double)fp16_to_fp32(get_half(xb)) * (double)act_d;
                    const int8_t* q8 = (const int8_t*)(yb + 4);
                    int lane[8] = {};
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        uint32_t aux32[2];
                        std::memcpy(aux32, xb + 2 + ib32 * 8, sizeof aux32);
                        const uint8_t* aux8 = (const uint8_t*)aux32;
                        const int ls = 2 * (int)(aux32[1] >> 28) + 1;
                        for (int l = 0; l < 4; ++l) {
                            const auto& grid = G[aux8[l]];
                            const int s7 = (int)((aux32[1] >> (7 * l)) & 127u);
                            for (int j = 0; j < 8; ++j) {
                                const int8_t qa = q8[ib32 * 32 + l * 8 + j];
                                const int sy = (int)(int8_t)(ksign(s7, j) ? -(int)qa : (int)qa);
                                lane[2 * l + j / 4] += ls * grid[(size_t)j] * sy;
                            }
                        }
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot;
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::IQ2_XS && real) {
                const auto& G = iq2xs_grid_table();
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 74];
                    const uint8_t* yb = &a[(size_t)b * 292];
                    float act_d = 0;
                    std::memcpy(&act_d, yb, 4);
                    const double d = 0.125 * (double)fp16_to_fp32(get_half(xb)) * (double)act_d;
                    const uint8_t* qs = xb + 2;
                    const uint8_t* scales = xb + 66;
                    const int8_t* q8 = (const int8_t*)(yb + 4);
                    int lane[8] = {};
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        const int ls1 = 2 * (scales[ib32] & 0xf) + 1;
                        const int ls2 = 2 * (scales[ib32] >> 4) + 1;
                        for (int l = 0; l < 4; ++l) {
                            uint16_t q = 0;
                            std::memcpy(&q, qs + (ib32 * 4 + l) * 2, 2);
                            const auto& grid = G[(size_t)(q & 511u)];
                            const int s7 = (int)(q >> 9);
                            const int ls = (l < 2) ? ls1 : ls2;
                            for (int j = 0; j < 8; ++j) {
                                const int8_t qa = q8[ib32 * 32 + l * 8 + j];
                                const int sy = (int)(int8_t)(ksign(s7, j) ? -(int)qa : (int)qa);
                                lane[2 * l + j / 4] += ls * grid[(size_t)j] * sy;
                            }
                        }
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot;
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            } else if (t.st == Type::IQ3_S && real) {
                const auto& G = iq3s_grid_table();
                double V = 0, S = 0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* xb = &w[(size_t)b * 110];
                    const uint8_t* yb = &a[(size_t)b * 292];
                    float act_d = 0;
                    std::memcpy(&act_d, yb, 4);
                    const double d = (double)fp16_to_fp32(get_half(xb)) * (double)act_d;
                    const uint8_t* qs = xb + 2;
                    const uint8_t* qh = xb + 66;
                    const uint8_t* signs = xb + 74;
                    const uint8_t* scales = xb + 106;
                    const int8_t* q8 = (const int8_t*)(yb + 4);
                    int lane[8] = {};
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        const int ls = 2 * ((scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf) + 1;
                        for (int l = 0; l < 4; ++l) {
                            const int idx1 = qs[ib32 * 8 + 2 * l + 0] | (((int)qh[ib32] << (8 - 2 * l)) & 256);
                            const int idx2 = qs[ib32 * 8 + 2 * l + 1] | (((int)qh[ib32] << (7 - 2 * l)) & 256);
                            const auto& g1 = G[(size_t)idx1];
                            const auto& g2 = G[(size_t)idx2];
                            const uint8_t sgn = signs[ib32 * 4 + l];
                            for (int j = 0; j < 4; ++j) {
                                const int8_t qa1 = q8[ib32 * 32 + l * 8 + j];
                                const int8_t qa2 = q8[ib32 * 32 + l * 8 + j + 4];
                                const int sy1 = (int)(int8_t)((sgn & (1u << j)) ? -(int)qa1 : (int)qa1);
                                const int sy2 = (int)(int8_t)((sgn & (1u << (j + 4))) ? -(int)qa2 : (int)qa2);
                                lane[2 * l + 0] += ls * g1[(size_t)j] * sy1;
                                lane[2 * l + 1] += ls * g2[(size_t)j] * sy2;
                            }
                        }
                    }
                    int tot = 0;
                    for (int l = 0; l < 8; ++l) {
                        tot += lane[l];
                        S += std::fabs(d * (double)lane[l]);
                    }
                    V += d * (double)tot;
                }
                if (S > 1e-20 && S < 1e30 && std::isfinite(ro)) {
                    ++nval;
                    const double rel = std::fabs((double)ro - V) / S;
                    if (rel > worst_rel) worst_rel = rel;
                    if (rel > std::ldexp(1.0, -20)) ++bad_val;
                }
            }
        }
        const bool ok = bad == 0 && bad_x4 == 0 && bad_val == 0 && nval > 0;
        printf("%s %-8s rows %ld: opt vs plain mismatches %ld, x4 vs one-row %ld/%ld, float64 bound violations %ld/%ld (worst %.3g of 2^-20)\n", ok ? "ok  " : "FAIL", t.name, rows, bad,
               bad_x4, nx4, bad_val, nval, worst_rel / std::ldexp(1.0, -20));
        if (!ok) ++fail;
    }
    printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail ? 1 : 0;
}
