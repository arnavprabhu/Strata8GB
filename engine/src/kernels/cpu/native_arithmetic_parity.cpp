// A token's native expert result must not depend on how many other tokens share its group.
// Compare the invariant entry points with the production singleton dispatch, including SwiGLU.
// Synthetic packed blocks only: no GPU, model download or private fixtures.
#include "ggml.h"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <utility>

namespace cpu = strata::kernels::cpu;
namespace {
constexpr int width = 8, hidden = 512;
size_t checked = 0;
bool equal(const std::vector<float> &actual, const std::vector<float> &expected, int count) {
    for (int i = 0; i < count; ++i) {
        ++checked;
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float)))
            return false;
    }
    return true;
}

bool check_format(int gu, int down, int ff, bool folded = false, int gu_rows = 0, int down_rows = 0) {
    if (gu_rows <= 0) gu_rows = ff;
    if (down_rows <= 0) down_rows = hidden;
    cpu::NativeFmt fmt;
    std::string error;
    if (!cpu::native_fmt(gu, down, hidden, ff, fmt, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    std::vector<float> gu_signs(hidden), down_signs(ff);
    if (folded) {
        for (int i = 0; i < hidden; ++i) gu_signs[i] = i % 3 ? 1.f : -1.f;
        for (int i = 0; i < ff; ++i) down_signs[i] = i % 5 ? 1.f : -1.f;
        fmt.had_block = 128;
        fmt.had_gu = fmt.had_d = true;
        fmt.gu_signs = gu_signs.data();
        fmt.d_signs = down_signs.data();
    }
    std::mt19937 rng(20261016 + gu * 100 + down + ff + gu_rows * 7 + down_rows * 13);
    std::vector<uint8_t> blob(fmt.bytes);
    for (auto &byte : blob)
        byte = static_cast<uint8_t>(rng());
    // Use finite block scales and random packed values. NVFP4 has four UE4M3 sub-block scales.
    const uint16_t scale = 0x2400; // 2^-6; exclude NaN/Inf scales from the random bytes.
    auto scales = [&](size_t first, size_t last, int type) {
        const size_t block = cpu::tq_supported(type) ? cpu::tq_block_bytes(type) : ggml_type_size(static_cast<ggml_type>(type));
        for (size_t at = first; at < last; at += block) {
            if (type == cpu::kNvfp4Type) std::memset(blob.data() + at, 0x28, 4); // finite UE4M3 sub-block scales
            else if (type == 39) blob[at] = 121; // MXFP4: finite UE8M0 exponent (2^-6)
            else if (type == 14) std::memcpy(blob.data() + at + 208, &scale, sizeof(scale)); // Q6_K: d at byte 208
            else if (type == 29) { // IQ1_M: fp16 d packed into top nibbles of scales[0..3] at byte 48
                uint16_t sc[4];
                std::memcpy(sc, blob.data() + at + 48, sizeof(sc));
                sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((scale & 0x000Fu) << 12));
                sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((scale & 0x00F0u) << 8));
                sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((scale & 0x0F00u) << 4));
                sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (scale & 0xF000u));
                std::memcpy(blob.data() + at + 48, sc, sizeof(sc));
            } else {
                std::memcpy(blob.data() + at, &scale, sizeof(scale));
                if (type == 12 || type == 13 || type == 7) std::memcpy(blob.data() + at + 2, &scale, sizeof(scale));
            }
        }
    };
    scales(0, fmt.down_off, gu);
    scales(fmt.down_off, fmt.tail_off ? fmt.tail_off : blob.size(), down);
    if (fmt.tail_off) {
        const float tail[4] = {gu == cpu::kNvfp4Type ? .5f : 1.f, gu == cpu::kNvfp4Type ? .75f : 1.f,
                               down == cpu::kNvfp4Type ? 1.25f : 1.f, 0.f};
        std::memcpy(blob.data() + fmt.tail_off, tail, sizeof(tail));
    }

    std::vector<std::vector<uint8_t>> act(width, std::vector<uint8_t>(fmt.act_bytes));
    std::vector<std::vector<uint8_t>> hq(width, std::vector<uint8_t>(fmt.h_bytes));
    std::vector<std::vector<float>> gates(width, std::vector<float>(ff)), downs(width, std::vector<float>(hidden));
    auto solo_gates = gates, solo_downs = downs;
    const void *ap[width], *hp[width];
    float *gp[width], *dp[width], *sg[width], *sd[width];
    for (int t = 0; t < width; ++t) {
        ap[t] = act[t].data();
        hp[t] = hq[t].data();
        gp[t] = gates[t].data();
        dp[t] = downs[t].data();
        sg[t] = solo_gates[t].data();
        sd[t] = solo_downs[t].data();
    }
    for (float amplitude : {0.f, .01f, .3f, 3.f}) {
        std::vector<float> x(hidden), h(ff);
        for (int t = 0; t < width; ++t) {
            for (auto &v : x)
                v = (static_cast<int>(rng() % 2049) - 1024) * amplitude / 1024.f;
            for (auto &v : h)
                v = (static_cast<int>(rng() % 2049) - 1024) * amplitude / 1024.f;
            cpu::native_quant_act(fmt, x.data(), act[t].data());
            cpu::native_quant_h(fmt, h.data(), hq[t].data());
            std::fill(solo_gates[t].begin(), solo_gates[t].end(), std::nanf(""));
            std::fill(solo_downs[t].begin(), solo_downs[t].end(), std::nanf(""));
            cpu::native_gu_rows(fmt, blob.data(), ap + t, 1, sg + t, 0, gu_rows);
            cpu::native_down_rows(fmt, blob.data(), hp + t, 1, sd + t, 0, down_rows);
        }
        for (int nt = 1; nt <= width; ++nt) {
            for (int t = 0; t < nt; ++t) {
                std::fill(gates[t].begin(), gates[t].end(), std::nanf(""));
                std::fill(downs[t].begin(), downs[t].end(), std::nanf(""));
            }
            cpu::native_gu_rows_invariant(fmt, blob.data(), ap, nt, gp, 0, gu_rows);
            cpu::native_down_rows_invariant(fmt, blob.data(), hp, nt, dp, 0, down_rows);
            for (int t = 0; t < nt; ++t) {
                if (!equal(gates[t], solo_gates[t], gu_rows) || !equal(downs[t], solo_downs[t], down_rows)) {
                    std::fprintf(stderr, "native arithmetic mismatch: gu=%d down=%d ff=%d gu_rows=%d down_rows=%d nt=%d token=%d scale=%g\n",
                                 gu, down, ff, gu_rows, down_rows, nt, t, amplitude);
                    return false;
                }
            }
        }
    }
    return true;
}

bool check_iq4nl_reference() {
#if defined(STRATA_OWN_CPU_QUANT)
    if (!cpu::cpu_avx2_ok() || !cpu::pq::flavour_avx2())
        return true;
    const auto tr = cpu::pq::traits(cpu::pq::kTIq4nl);
    const auto t8 = cpu::pq::traits(cpu::pq::kTQ8_0);
    if (!tr.has_dot() || !t8.has_from_float()) {
        std::fprintf(stderr, "iq4nl_reference_rows: missing IQ4_NL dot or Q8_0 quantizer\n");
        return false;
    }
    constexpr int rows = 16;
    constexpr int max_nt = 4;
    std::mt19937 rng(20261017);
    for (int n : {64, 96, 160}) {
        const size_t rb = cpu::pq::row_size_of(cpu::pq::kTIq4nl, n);
        const size_t nb = static_cast<size_t>(n) / 32;
        const size_t bb = rb / nb;
        std::vector<uint8_t> w(static_cast<size_t>(rows) * rb);
        for (auto &byte : w)
            byte = static_cast<uint8_t>(rng());
        for (int r = 0; r < rows; ++r) {
            for (size_t k = 0; k < nb; ++k) {
                uint8_t *d = &w[static_cast<size_t>(r) * rb + k * bb];
                d[0] = 0x66;
                d[1] = 0x2e;
            }
        }
        const size_t act_bytes = cpu::pq::row_size_of(cpu::pq::kTQ8_0, n);
        std::vector<std::vector<uint8_t>> hq(max_nt, std::vector<uint8_t>(act_bytes));
        std::vector<std::vector<float>> want(max_nt, std::vector<float>(rows));
        std::vector<std::vector<float>> got(max_nt, std::vector<float>(rows));
        const void *hp[max_nt];
        float *op[max_nt];
        std::vector<float> x(static_cast<size_t>(n));
        for (int t = 0; t < max_nt; ++t) {
            for (auto &v : x)
                v = (static_cast<int>(rng() % 2001) - 1000) * 0.001f;
            t8.from_float(x.data(), hq[t].data(), n);
            hp[t] = hq[t].data();
            op[t] = got[t].data();
            for (int r = 0; r < rows; ++r)
                tr.dot(n, &want[t][static_cast<size_t>(r)], w.data() + static_cast<size_t>(r) * rb, hq[t].data());
        }
        for (int nt = 1; nt <= max_nt; ++nt) {
            for (int t = 0; t < nt; ++t)
                std::fill(got[t].begin(), got[t].end(), std::nanf(""));
            cpu::iq4nl_reference_rows(w.data(), rb, n, hp, nt, op, 0, rows);
            for (int t = 0; t < nt; ++t) {
                if (!equal(got[t], want[t], rows)) {
                    std::fprintf(stderr, "iq4nl_reference_rows mismatch: n=%d nt=%d token=%d\n", n, nt, t);
                    return false;
                }
            }
        }
    }
#endif
    return true;
}
} // namespace

int main() {
    // 16/17 and IQ4_XS exercise the per-token legacy fallback as well as optimized 18/21/22.
    for (int gu : {16, 17, 18, 21, 22, 23}) {
        if (!check_format(gu, 20, 64) || !check_format(gu, 20, 96) || !check_format(gu, 42, 64))
            return 1;
    }
    // Q4_0 (2), Q5_0 (6), Q5_K (13), Q6_K (14), IQ1_M (29), and MXFP4 (39): both gate/up and down projections.
    for (int ty : {2, 6, 39}) {
        if (!check_format(ty, ty, 64) || !check_format(ty, 20, 96))
            return 1;
    }
    for (int ty : {13, 14, 29}) {
        if (!check_format(ty, ty, 256) || !check_format(ty, 20, 256))
            return 1;
    }
    // Non-multiple-of-4 row counts (remainders 1, 2, 3) exercise both 4-row dot_x4 and 1..3 scalar tail loops
    // in native_gu_rows_impl and native_down_rows_impl.
    for (int rem_rows : {5, 6, 7}) {
        for (auto pair : {std::pair{2, 2}, {6, 6}, {12, 8}, {13, 13}, {14, 14}, {18, 20}, {23, 42}, {29, 29}, {39, 39}}) {
            const int ff = (pair.second == 13 || pair.second == 14 || pair.second == 29) ? 256 : 64;
            if (!check_format(pair.first, pair.second, ff, false, rem_rows, rem_rows))
                return 1;
        }
    }
    // NVFP4's kernels already preserve singleton arithmetic. Mixed formats also carry scale tails.
    for (auto pair : {std::pair{40, 40}, {40, 20}, {40, 42}, {22, 40}, {23, 40}})
        if (!check_format(pair.first, pair.second, 64)) return 1;
    // STRATA_KQ256 selects grouped Q4_K/Q5_K/Q6_K/Q5_1/Q8_0 kernels only when their target arithmetic matches.
    if (!check_format(12, 7, 64) || !check_format(12, 8, 64) ||
        !check_format(13, 8, 64) || !check_format(14, 8, 64) ||
        !check_format(8, 8, 64) || !check_format(12, 12, 256) ||
        !check_format(13, 13, 256) || !check_format(14, 14, 256)) return 1;
    // 0.2 adds Trellis formats and folded expert inputs. Exercise both their
    // production singleton dispatch and every grouped width through the new API.
    for (int gu : {144, 145, 146})
        for (int down : {20, 144, 145, 146})
            for (bool folded : {false, true})
                if (!check_format(gu, down, 256, folded)) return 1;
    if (!check_format(22, 20, 256, true)) return 1;
    if (!check_iq4nl_reference()) return 1;
    std::printf("native_arithmetic_parity: %zu finite bitwise comparisons passed\n", checked);
}
