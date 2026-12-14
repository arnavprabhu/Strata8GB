// q4_8gb_budget_parity_test: the CPU-only sizing mirror (include/strata/core/kv_budget.hpp) against the production code it
// copies: qsa_state_bytes (src/core/layer.cpp) and kv_block_bytes (src/kernels/cuda/kv_stream.cu), over every KV format
// switch, streamed / resident / ring plans, both RoPE cases and the elastic K/V.  q4_8gb_budget_test pins the 8 GB numbers
// with the mirror; this test keeps the mirror honest.  Needs a CUDA build (links strata_engine) but no GPU: both production
// functions are plain arithmetic.  Registered by strata_q4_8gb_budget_parity() (cmake/backends/cuda.cmake).
#include "strata/core/kv_budget.hpp"
#include "strata/core/layer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::core;
using namespace strata::kernels;

static int g_bad = 0;
static int g_checked = 0;

static void expect_eq(uint64_t mirror, uint64_t production, const char* what, int64_t cells, int64_t resident, int64_t ring,
                      bool rope, bool int8, bool q4, bool hybrid) {
    ++g_checked;
    if (mirror == production) return;
    std::printf("FAIL %s: mirror %llu != production %llu (cells %lld, kv_resident %lld, ring %lld, rope %d, int8 %d, q4 %d, hybrid %d)\n",
                what, static_cast<unsigned long long>(mirror), static_cast<unsigned long long>(production),
                static_cast<long long>(cells), static_cast<long long>(resident), static_cast<long long>(ring), rope, int8, q4, hybrid);
    ++g_bad;
}

int main(int argc, char** argv) {
    bool require_q4_lite = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--require-q4-lite") == 0) {
            require_q4_lite = true;
        } else {
            std::printf("q4_8gb_budget_parity_test: unknown argument '%s'\n", argv[i]);
            return 2;
        }
    }
    // The production plan reads A/B switches and a floor override from the environment; the mirror models the defaults.
    for (const char* e : {"STRATA_KV_RING_OFF", "STRATA_KV_MAIN_OFF", "STRATA_KV_RESIDENT_MIN"}) {
        if (std::getenv(e) != nullptr) {
            std::printf("q4_8gb_budget_parity_test: %s is set; unset it to compare the default sizing\n", e);
            return 1;
        }
    }
    if (qsa_kv_resident_min() != kDefaultKvResidentMin) {
        std::printf("FAIL qsa_kv_resident_min() %lld != mirror %lld\n", static_cast<long long>(qsa_kv_resident_min()),
                    static_cast<long long>(kDefaultKvResidentMin));
        ++g_bad;
    }

    const ModelGeometry g = q4_lite_geometry();
    if (std::strcmp(kGeometryName, "q4_lite") == 0) {   // a q4_lite build: the mirror's shape is the compiled one
        const ModelGeometry& c = kCompiledGeometry;
        const bool same = c.n_embd == g.n_embd && c.n_layers == g.n_layers && c.n_head == g.n_head && c.n_head_kv == g.n_head_kv &&
                          c.ssm_v_heads == g.ssm_v_heads && c.hc_lr == g.hc_lr && c.n_expert == g.n_expert &&
                          c.n_expert_used == g.n_expert_used && c.n_ff == g.n_ff && c.n_ff_shexp == g.n_ff_shexp &&
                          c.n_mtp_layers == g.n_mtp_layers && c.qsa_interval == g.qsa_interval && c.n_qsa_layers() == g.n_qsa_layers();
        if (!same) {
            std::printf("FAIL q4_lite_geometry() differs from the compiled q4_lite geometry\n");
            ++g_bad;
        }
    } else if (require_q4_lite) {
        std::printf("FAIL q4_8gb_budget_parity_test: --require-q4-lite requires compiled geometry 'q4_lite', got '%s'\n",
                    kGeometryName);
        return 1;
    } else {
        std::printf("note: compiled geometry is '%s' (not 'q4_lite'); skipping kCompiledGeometry == q4_lite_geometry() check\n",
                    kGeometryName);
    }
    const QsaShapes s = qsa_shapes(g);

    for (int fmt : {static_cast<int>(kKvF16), static_cast<int>(kKvInt8), static_cast<int>(kKvQ4), static_cast<int>(kKvHybrid)})
        expect_eq(compute_kv_block_bytes(s, fmt), kv_block_bytes(s, fmt), "kv_block_bytes", 0, 0, 0, false, fmt == kKvInt8,
                  fmt == kKvQ4, fmt == kKvHybrid);

    for (int sw = 0; sw < 8; ++sw) {
        const bool int8 = (sw & 1) != 0, q4 = (sw & 2) != 0, hybrid = (sw & 4) != 0;
        qsa_set_kv_int8(int8);
        qsa_set_kv_q4(q4);
        qsa_set_kv_hybrid(hybrid);
        for (int64_t cells : {int64_t{8192}, int64_t{131072}, k256kMaxCells}) {
            for (int64_t resident : {int64_t{0}, int64_t{1024}, k256kDefaultKvResident, int64_t{1} << 20}) {
                qsa_set_kv_resident(resident);
                for (int64_t ring : {int64_t{0}, int64_t{2048}, int64_t{-1}}) {
                    for (bool rope : {true, false}) {
                        expect_eq(compute_qsa_state_vram_bytes(g, cells, resident, rope, hybrid, int8, q4, ring),
                                  qsa_state_bytes(g, cells, rope, ring), "qsa_state_bytes", cells, resident, ring, rope, int8, q4, hybrid);
                    }
                }
            }
        }
    }
    // MTP drafter parity: compute_mtp_state_vram_bytes vs production qsa_state_bytes with mtp.cpp's hybrid->INT8 toggle
    constexpr int kMtpMaxT = 4;
    for (int sw = 0; sw < 8; ++sw) {
        const bool int8 = (sw & 1) != 0, q4 = (sw & 2) != 0, hybrid = (sw & 4) != 0;
        qsa_set_kv_hybrid(false);
        qsa_set_kv_int8(int8 || hybrid);
        qsa_set_kv_q4(q4);
        for (int64_t cells : {int64_t{8192}, k256kMaxCells}) {
            for (int64_t resident : {int64_t{0}, int64_t{1024}, k256kDefaultKvResident}) {
                qsa_set_kv_resident(resident);
                for (int64_t mtp_window : {int64_t{0}, int64_t{4096}, int64_t{16384}, int64_t{32768}}) {
                    const MtpKvPlan mp = compute_mtp_kv_plan(cells, mtp_window, kMtpMaxT, resident, s.page_size);
                    if (mp.mode == 1) {
                        std::printf("FAIL mtp_kv_plan entered Mode 1 (cells %lld, resident %lld, window %lld)\n",
                                    static_cast<long long>(cells), static_cast<long long>(resident),
                                    static_cast<long long>(mtp_window));
                        ++g_bad;
                    }
                    if (resident > 0 && mp.mode == 2 && mp.slots > resident / s.page_size) {
                        std::printf("FAIL mtp_kv_plan slots %lld > resident/page_size %lld\n",
                                    static_cast<long long>(mp.slots), static_cast<long long>(resident / s.page_size));
                        ++g_bad;
                    }
                    expect_eq(compute_mtp_state_vram_bytes(g, cells, resident, mtp_window, kMtpMaxT, hybrid, int8, q4),
                              qsa_state_bytes(g, cells, false, mp.ring_cells), "mtp qsa_state_bytes", cells, resident,
                              mp.ring_cells, false, int8, q4, hybrid);
                }
            }
        }
    }
    // the elastic K/V (only where the driver has VMM; elsewhere qsa_set_kv_elastic leaves it off)
    qsa_set_kv_int8(true);
    qsa_set_kv_q4(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_elastic(true, 4096);
    const bool elastic = qsa_kv_elastic();
    for (int64_t resident : {int64_t{0}, k256kDefaultKvResident}) {
        qsa_set_kv_resident(resident);
        expect_eq(compute_qsa_state_vram_bytes(g, k256kMaxCells, resident, false, false, true, false, 0, elastic),
                  qsa_state_bytes(g, k256kMaxCells, false, 0), "qsa_state_bytes (elastic)", k256kMaxCells, resident, 0, false, true,
                  false, false);
    }
    qsa_set_kv_elastic(false, 0);
    qsa_set_kv_resident(0);
    qsa_set_kv_int8(false);

    if (g_bad == 0) std::printf("q4_8gb_budget_parity_test: ok (%d comparisons with production sizing)\n", g_checked);
    return g_bad == 0 ? 0 : 1;
}
