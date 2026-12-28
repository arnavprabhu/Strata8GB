// dot_avx512_verify: adversarial 0-ULP bit-exact verifier for all AVX-512 VNNI dot kernels in dot_avx512.cpp
// (15 single-row kernels in avx512_dot_table() + 9 four-row kernels in avx512_dot_x4_table()) against their
// Arith::Avx2 oracles.  Gates execution on isa_ok(Isa::Avx512) and exits 77 when unavailable so CTest marks it skipped.
// usage: dot_avx512_verify [rows per type]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef STRATA_QUANT_X86_TIERS
#define STRATA_QUANT_X86_TIERS 1
#endif

#include "dot_adversarial.hpp"
#include "registry.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

using namespace strata::quant;

namespace {

bool check_x4_batch(const DotX4Kernel& k4, const DotKernel& oracle, const adv::Layout& lay,
                    int nb, long it, const std::vector<uint8_t>& w, const std::vector<uint8_t>& a,
                    long* bad_x4, long* nx4, int style) {
    const int n = nb * lay.elems;
    const size_t wrow = (size_t)nb * (size_t)lay.wb;
    const size_t pad = (1 + (size_t)(it % 4)) * 16;
    const size_t wrow_pad = wrow + pad;
    const std::vector<uint8_t> w_pad = adv::make_padded_rows(w, 4, wrow, pad, 0xA5);

    float o4[4] = {}, o4_pad[4] = {};
    k4.fn(n, o4, w.data(), wrow, a.data());
    k4.fn(n, o4_pad, w_pad.data(), wrow_pad, a.data());

    bool ok = true;
    for (int r = 0; r < 4; ++r) {
        float one = 0;
        oracle.fn(n, &one, &w[(size_t)r * wrow], a.data());
        ++(*nx4);
        if (!adv::bits_equal_or_both_nan(one, o4[r])) {
            ok = false;
            if (++(*bad_x4) <= 3) {
                std::printf("  %s MISMATCH (contig r=%d) n=%d style=%d oracle %.9g (%08x) avx512 %.9g (%08x)\n",
                            k4.name, r, n, style, one, adv::float_bits(one), o4[r], adv::float_bits(o4[r]));
            }
        }
        ++(*nx4);
        if (!adv::bits_equal_or_both_nan(one, o4_pad[r])) {
            ok = false;
            if (++(*bad_x4) <= 3) {
                std::printf("  %s MISMATCH (padded r=%d pad=%zu) n=%d style=%d oracle %.9g (%08x) avx512 %.9g (%08x)\n",
                            k4.name, r, pad, n, style, one, adv::float_bits(one), o4_pad[r], adv::float_bits(o4_pad[r]));
            }
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (!isa_ok(Isa::Avx512)) {
        std::printf("skip: this CPU has no AVX-512 VNNI (isa_ok(Isa::Avx512) is false)\n");
        return 77;
    }

    const long rows = argc > 1 ? std::atol(argv[1]) : 100000;
    if (rows <= 0) {
        std::fprintf(stderr, "dot_avx512_verify: rows must be > 0\n");
        return 2;
    }

    std::mt19937_64 rng(512512);
    int fail = 0;

    // 1. Single-row AVX-512 dot kernels (avx512_dot_table)
    const DotTable tbl = avx512_dot_table();
    if (tbl.n <= 0 || tbl.v == nullptr) {
        std::printf("FAIL avx512_dot_table() is empty\n");
        return 1;
    }

    for (int idx = 0; idx < tbl.n; ++idx) {
        const DotKernel& k = tbl.v[idx];
        const TypeInfo* ti = type_info(k.weight);
        const char* tname = ti ? ti->name : k.name;

        adv::Layout lay{};
        if (!adv::layout_for(k.weight, &lay)) {
            std::printf("FAIL %-10s (%s): no adversarial generator for registered AVX-512 type %d\n",
                        tname, k.name, (int)k.weight);
            ++fail;
            continue;
        }
        if (ti == nullptr || (size_t)lay.wb != ti->bytes || lay.elems != ti->blck || lay.act != k.act) {
            std::printf("FAIL %-10s (%s): layout mismatch against type_info\n", tname, k.name);
            ++fail;
            continue;
        }

        const DotKernel* dk = dot_kernel(k.weight, Arith::Avx2, Isa::Avx512);
        if (dk == nullptr || dk->fn != k.fn || dk->isa != Isa::Avx512 || dk->arith != Arith::Avx2 || dk->weight != k.weight || dk->act != k.act) {
            std::printf("FAIL %-10s dispatch: dot_kernel(Avx2, Avx512) returned %s instead of %s\n",
                        tname, dk ? dk->name : "nullptr", k.name);
            ++fail;
            continue;
        }

        const DotKernel* oracle = dot_kernel(k.weight, Arith::Avx2, Isa::Avx2);
        if (oracle == nullptr || oracle->isa != Isa::Avx2 || oracle->arith != Arith::Avx2) {
            std::printf("FAIL %-10s oracle: dot_kernel(Avx2, Avx2) returned %s\n",
                        tname, oracle ? oracle->name : "nullptr");
            ++fail;
            continue;
        }

        long bad = 0;
        std::vector<uint8_t> w, a;
        for (long it = 0; it < rows; ++it) {
            const int nb = adv::pick_nb(it, rng);
            const int n = nb * lay.elems;
            const int style = (int)(rng() % 6);
            const bool real = (it & 1) == 0;
            adv::fill_weights(k.weight, 1, nb, style, rng, w);
            adv::fill_activations(k.weight, nb, style, real, rng, a);

            float ref_v = 0, got_v = 0;
            oracle->fn(n, &ref_v, w.data(), a.data());
            k.fn(n, &got_v, w.data(), a.data());
            if (!adv::bits_equal_or_both_nan(ref_v, got_v)) {
                if (++bad <= 3) {
                    std::printf("  %s MISMATCH n=%d style=%d oracle %.9g (%08x) avx512 %.9g (%08x)\n",
                                k.name, n, style, ref_v, adv::float_bits(ref_v), got_v, adv::float_bits(got_v));
                }
            }
        }
        const bool ok = bad == 0;
        std::printf("%s %-24s rows %ld: avx512 vs avx2 mismatches %ld\n",
                    ok ? "ok  " : "FAIL", k.name, rows, bad);
        if (!ok) ++fail;
    }

    // 2. Four-row AVX-512 dot kernels (avx512_dot_x4_table)
    const DotX4Table tbl4 = avx512_dot_x4_table();
    if (tbl4.n <= 0 || tbl4.v == nullptr) {
        std::printf("FAIL avx512_dot_x4_table() is empty\n");
        return 1;
    }

    for (int idx = 0; idx < tbl4.n; ++idx) {
        const DotX4Kernel& k4 = tbl4.v[idx];
        const TypeInfo* ti = type_info(k4.weight);
        const char* tname = ti ? ti->name : k4.name;

        adv::Layout lay{};
        if (!adv::layout_for(k4.weight, &lay)) {
            std::printf("FAIL %-10s (%s): no adversarial generator for registered AVX-512 x4 type %d\n",
                        tname, k4.name, (int)k4.weight);
            ++fail;
            continue;
        }
        if (ti == nullptr || (size_t)lay.wb != ti->bytes || lay.elems != ti->blck || lay.act != k4.act) {
            std::printf("FAIL %-10s (%s): layout mismatch against type_info\n", tname, k4.name);
            ++fail;
            continue;
        }

        const DotX4Kernel* dk4 = dot_x4_kernel(k4.weight, Arith::Avx2, Isa::Avx512);
        if (dk4 == nullptr || dk4->fn != k4.fn || dk4->isa != Isa::Avx512 || dk4->arith != Arith::Avx2 || dk4->weight != k4.weight || dk4->act != k4.act) {
            std::printf("FAIL %-10s dispatch: dot_x4_kernel(Avx2, Avx512) returned %s instead of %s\n",
                        tname, dk4 ? dk4->name : "nullptr", k4.name);
            ++fail;
            continue;
        }

        const DotKernel* oracle = dot_kernel(k4.weight, Arith::Avx2, Isa::Avx2);
        if (oracle == nullptr || oracle->isa != Isa::Avx2 || oracle->arith != Arith::Avx2) {
            std::printf("FAIL %-10s oracle: dot_kernel(Avx2, Avx2) returned %s\n",
                        tname, oracle ? oracle->name : "nullptr");
            ++fail;
            continue;
        }

        long bad_x4 = 0, nx4 = 0;
        long fast_m128_blocks = 0, slow_m128_blocks = 0;
        const bool track_m128 = (k4.weight == Type::Q4_0 || k4.weight == Type::MXFP4);
        std::vector<uint8_t> w, a;

        // Explicit deterministic has_m128 fast/slow/mixed probes for Q4_0 and MXFP4 x4 kernels
        // (covers has_m128 == 0 fast path, all-0x80 slow path, and alternating single-byte -128 across odd/even blocks).
        if (track_m128) {
            for (int probe = 0; probe < 3; ++probe) {
                const int nb = (probe == 2) ? 5 : 4;
                adv::fill_weights(k4.weight, 4, nb, probe, rng, w);
                adv::fill_activations(k4.weight, nb, (probe == 1) ? 3 : 0, (probe == 0), rng, a);
                if (probe == 0) {
                    // Guarantee fast path (no 0x80 byte in any block)
                    for (int b = 0; b < nb; ++b) {
                        for (int i = 0; i < 32; ++i) {
                            if (a[(size_t)b * 34 + 2 + (size_t)i] == 0x80) a[(size_t)b * 34 + 2 + (size_t)i] = 0x7f;
                        }
                    }
                } else if (probe == 2) {
                    // Alternating fast/slow blocks with a single -128 lane per slow block (hits both acc1 and acc2 slots + odd tail)
                    for (int b = 0; b < nb; ++b) {
                        for (int i = 0; i < 32; ++i) {
                            if (a[(size_t)b * 34 + 2 + (size_t)i] == 0x80) a[(size_t)b * 34 + 2 + (size_t)i] = 0x01;
                        }
                        if (b & 1) a[(size_t)b * 34 + 2 + (size_t)(b * 7 % 32)] = 0x80;
                    }
                }
                adv::count_q8_0_m128_blocks(a.data(), nb, &fast_m128_blocks, &slow_m128_blocks);
                check_x4_batch(k4, *oracle, lay, nb, probe, w, a, &bad_x4, &nx4, probe);
            }
        }

        for (long it = 0; it < rows; ++it) {
            const int nb = adv::pick_nb(it, rng);
            const int style = (int)(rng() % 6);
            const bool real = (it & 1) == 0;
            adv::fill_weights(k4.weight, 4, nb, style, rng, w);
            adv::fill_activations(k4.weight, nb, style, real, rng, a);
            if (track_m128) adv::count_q8_0_m128_blocks(a.data(), nb, &fast_m128_blocks, &slow_m128_blocks);
            check_x4_batch(k4, *oracle, lay, nb, it, w, a, &bad_x4, &nx4, style);
        }

        const bool m128_ok = !track_m128 || (fast_m128_blocks > 0 && slow_m128_blocks > 0);
        const bool ok = bad_x4 == 0 && m128_ok;
        if (track_m128) {
            std::printf("%s %-24s rows %ld: x4 vs avx2 one-row %ld/%ld (has_m128 fast=%ld slow=%ld)\n",
                        ok ? "ok  " : "FAIL", k4.name, rows, bad_x4, nx4, fast_m128_blocks, slow_m128_blocks);
        } else {
            std::printf("%s %-24s rows %ld: x4 vs avx2 one-row %ld/%ld\n",
                        ok ? "ok  " : "FAIL", k4.name, rows, bad_x4, nx4);
        }
        if (!ok) ++fail;
    }

    std::printf("verified %d single-row + %d four-row = %d AVX-512 dot kernels\n", tbl.n, tbl4.n, tbl.n + tbl4.n);
    std::printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail ? 1 : 0;
}
