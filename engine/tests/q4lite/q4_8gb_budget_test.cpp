// q4_8gb_budget_test: CPU-only regression gate for 256K int8 KV sizing (kv_plan / kv_pool_bytes)
// and 8 GB sm_89 VRAM reserve bounds (7,807 MiB allocatable, 7,743 MiB ceiling with 64 MiB reserve).
// Modeled on q4_mtp_reserve_test.cpp; requires no GPU, no model weights, and no network.
#include "strata/core/kv_budget.hpp"
#include "q4_mtp_reserve.hpp"

#include <cstdint>
#include <cstdio>

using namespace strata::core;
using namespace strata::kernels;
using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    const ModelGeometry g = q4_lite_geometry();
    const QsaShapes s = qsa_shapes(g);

    // 1. Qwen4-35B-A3B (q4_lite) geometry invariants
    CHECK(g.n_layers == 40);
    CHECK(g.n_qsa_layers() == 10);
    CHECK(g.n_gdn_layers() == 30);
    CHECK(s.n_head == 16);
    CHECK(s.n_head_kv == 2);
    CHECK(s.head_dim == 256);
    CHECK(s.page_size == 4);
    CHECK(kv_q8_bytes_per_cell(s) == 1056);  // 2*256*2 codes + 2*(256/64)*2*2 scales
    CHECK(kv_q4_bytes_per_cell(s) == 576);   // 2*144*2

    // 2. 256K int8 KV with --kv-resident 16384 (iq4-256k production profile)
    const KvBudgetPlan plan = compute_kv_plan(s, k256kMaxCells, k256kDefaultKvResident);
    CHECK(plan.mode == 1);
    CHECK(plan.pages == 65536);
    CHECK(plan.slots == 4096);
    CHECK(plan.pooled_rows == 65538);

    const uint64_t vram_pool_layer = compute_kv_pool_bytes(s, plan.slots, /*hybrid=*/false, /*int8=*/true);
    CHECK(vram_pool_layer == 4096ULL * 4ULL * 1056ULL + 64ULL);   // 17,301,568 B (~16.50 MiB/layer)

    // Pinned host KV of one streamed layer: qsa_state_init pins pages x kv_block_bytes + 4 x 256 (not kv_pool_bytes' + 64)
    CHECK(compute_kv_block_bytes(s, kKvInt8) == 4224);   // one page: 2 x (8 x 256) codes + 2 x (8 x 4) x 2 scales
    const uint64_t host_layer = compute_layer_kv_host_bytes(s, plan, kKvInt8);
    CHECK(host_layer == 65536ULL * 4224ULL + 1024ULL);   // 276,825,088 B (~264.00 MiB/layer)
    CHECK(host_layer - compute_kv_pool_bytes(s, plan.pages, false, true) == 960);   // the slack an old mirror dropped
    CHECK(compute_layer_kv_host_bytes(s, compute_kv_plan(s, k256kMaxCells, 0), kKvInt8) == 0);   // resident: nothing pinned

    const uint64_t total_vram_kv_pools = vram_pool_layer * static_cast<uint64_t>(g.n_qsa_layers());
    const uint64_t total_host_kv_bytes = compute_session_kv_host_bytes(
        g, k256kMaxCells, k256kDefaultKvResident, /*hybrid=*/false, /*int8=*/true);
    CHECK(total_host_kv_bytes == host_layer * 10ULL);
    CHECK(total_host_kv_bytes == 2768250880ULL);   // 10 pinned allocations, 9,600 B of slack in all
    // Documented in docs/QWEN4_8GB.md: 2.58 GiB pinned 256K int8 KV across 10 QSA layers
    const double total_host_kv_gib = static_cast<double>(total_host_kv_bytes) / (1024.0 * 1024.0 * 1024.0);
    CHECK(total_host_kv_gib >= 2.55 && total_host_kv_gib <= 2.60);
    // 10 streamed VRAM KV pools stay under 166 MiB (vs ~2,640 MiB unstreamed)
    const double total_vram_kv_mib = static_cast<double>(total_vram_kv_pools) / (1024.0 * 1024.0);
    CHECK(total_vram_kv_mib >= 164.0 && total_vram_kv_mib <= 166.0);

    // Full 10-layer QSA VRAM state (1 layer with RoPE cos/sin + 9 sharing RoPE), exact bytes of qsa_state_bytes:
    // pools 17,301,632 + page table 262,144 + residency map 82,080 + tail 1,536 + dead 512 + pooled 33,555,456
    // + block_pos 16 + step counts and attention status 32 + pos_dev 64, aligned, + 256 = 51,203,728 per layer
    CHECK(qsa_step_bytes() == 16);
    const uint64_t first_state = compute_qsa_state_vram_bytes(
        g, k256kMaxCells, k256kDefaultKvResident, /*with_rope=*/true, /*hybrid=*/false, /*int8=*/true);
    const uint64_t rest_state = compute_qsa_state_vram_bytes(
        g, k256kMaxCells, k256kDefaultKvResident, /*with_rope=*/false, /*hybrid=*/false, /*int8=*/true);
    CHECK(rest_state == 51203728ULL);
    CHECK(first_state == rest_state + 262144ULL * 32ULL * 4ULL * 2ULL);   // + the cos/sin tables
    const uint64_t session_qsa_vram_bytes = first_state + 9ULL * rest_state;
    CHECK(session_qsa_vram_bytes == 579146144ULL);
    const double session_qsa_vram_mib = static_cast<double>(session_qsa_vram_bytes) / (1024.0 * 1024.0);
    CHECK(session_qsa_vram_mib > 500.0 && session_qsa_vram_mib < 600.0);
    // --vram-elastic: a fully resident state's pools are in their own VMM range, a streamed one's are not
    CHECK(compute_qsa_state_vram_bytes(g, k256kMaxCells, k256kDefaultKvResident, false, false, true, false, 0, /*elastic=*/true) == rest_state);
    CHECK(compute_qsa_state_vram_bytes(g, k256kMaxCells, 0, false, false, true, false, 0, /*elastic=*/true) <
          compute_qsa_state_vram_bytes(g, k256kMaxCells, 0, false, false, true, false, 0, /*elastic=*/false));

    // 3. KV mode transitions: unstreamed (mode 0), streamed floor clamp (mode 1), and MTP ring (mode 2)
    const KvBudgetPlan full = compute_kv_plan(s, k256kMaxCells, /*kv_resident=*/0);
    CHECK(full.mode == 0 && full.slots == full.pages);
    const KvBudgetPlan forced_full = compute_kv_plan(s, k256kMaxCells, k256kDefaultKvResident, /*ring_cells=*/-1);
    CHECK(forced_full.mode == 0 && forced_full.slots == forced_full.pages);
    const KvBudgetPlan clamped = compute_kv_plan(s, k256kMaxCells, /*kv_resident=*/1024);
    CHECK(clamped.mode == 1 && clamped.slots == kDefaultKvResidentMin / s.page_size);
    const KvBudgetPlan ring = compute_kv_plan(s, k256kMaxCells, k256kDefaultKvResident, /*ring_cells=*/2048);
    CHECK(ring.mode == 2 && ring.slots == 512 && ring.pooled_rows == 2);

    // Format size ordering at 256K: Q4_0 < K8V4 hybrid < INT8 < FP16
    CHECK(compute_kv_format(true, true, true) == kKvHybrid && compute_kv_format(false, true, true) == kKvQ4);
    CHECK(compute_kv_block_bytes(s, kKvHybrid) == 4ULL * 816ULL && compute_kv_block_bytes(s, kKvQ4) == 4ULL * 576ULL);
    const uint64_t b_q4 = compute_kv_pool_bytes(s, plan.pages, false, false, true);
    const uint64_t b_hyb = compute_kv_pool_bytes(s, plan.pages, true, false, false);
    const uint64_t b_i8 = compute_kv_pool_bytes(s, plan.pages, false, true, false);
    const uint64_t b_f16 = compute_kv_pool_bytes(s, plan.pages, false, false, false);
    CHECK(b_q4 < b_hyb && b_hyb < b_i8 && b_i8 < b_f16);
    CHECK(b_hyb == 65536ULL * 4ULL * 816ULL + 64ULL);

    // 4. 8 GB sm_89 VRAM reserve bounds (7,807 MiB allocatable, 64 MiB reserve -> 7,743 MiB ceiling)
    CHECK(k8GbAllocatableVramMib == 7807);
    CHECK(k8GbMaxPeakVramMib == 7743);
    CHECK(k8GbBaselinePeakVramMib <= k8GbMaxPeakVramMib);
    CHECK(k8GbAllocatableVramMib - k8GbBaselinePeakVramMib == 165);

    // Verify DFlash2 and MTP reserve math stay coherent under the 7,807 MiB 8 GB envelope
    const uint64_t df2_res = q4_dflash2_reserve_mib(/*chunk=*/256, /*slots=*/1);
    CHECK(df2_res >= 720 && df2_res < 1000);
    // Streamed QSA state + DFlash2 reserve + baseline 64 MiB reserve must fit comfortably inside 7,807 MiB
    CHECK(static_cast<uint64_t>(session_qsa_vram_mib) + df2_res + k8GbDefaultReserveMib < k8GbAllocatableVramMib);

    // 5. DFlash2 reserve math (upstream planner sized from the pack): floor, chunk and pack monotonicity
    const uint64_t kCompactMib = 10958;   // Compact Qwen4-35B-A3B model (experts offloaded to RAM)
    CHECK(q4_dflash2_reserve_mib(256, 1) >= 720);
    CHECK(q4_dflash2_reserve_mib(4096, 1) > q4_dflash2_reserve_mib(256, 1));
    CHECK(q4_dflash2_reserve_mib(1024, 2) > q4_dflash2_reserve_mib(1024, 1));
    CHECK(q4_dflash2_reserve_mib(4096, 1, 600) > q4_dflash2_reserve_mib(4096, 1, 213));
    CHECK(q4_dflash2_extra_mib(4096) > q4_dflash2_extra_mib(256));
    CHECK(q4_dflash2_resident_mib(256, 1) > q4_dflash2_reserve_mib(256, 1));

    // 6. 8 GB card, Compact model: an automatic chunk steps down to 256 and DFlash2 stays on
    {
        const Q4Dflash2Plan p = q4_dflash2_plan(k8GbAllocatableVramMib, kCompactMib, 4096, /*chunk_explicit=*/false, k8GbDefaultReserveMib);
        CHECK(!p.drop_df2);
        CHECK(p.chunk == 256);
        CHECK(p.reserve_mib == q4_dflash2_reserve_mib(256, 1));
        CHECK(q4_dflash2_resident_mib(p.chunk, 1) <= k8GbAllocatableVramMib);
    }

    // 7. A larger explicit user reserve is kept; an explicit chunk is never changed
    {
        const Q4Dflash2Plan p = q4_dflash2_plan(16000, kCompactMib, 1024, /*chunk_explicit=*/true, 3500);
        CHECK(!p.drop_df2 && p.chunk == 1024 && p.reserve_mib == 3500);
    }

    // 8. A card that cannot hold the drafter beside the trunk drops DFlash2; unknown free memory (0) never drops it
    {
        const Q4Dflash2Plan p_drop = q4_dflash2_plan(3000, kCompactMib, 256, /*chunk_explicit=*/true, k8GbDefaultReserveMib);
        CHECK(p_drop.drop_df2);
        const Q4Dflash2Plan p_unknown = q4_dflash2_plan(0, kCompactMib, 4096, /*chunk_explicit=*/false, k8GbDefaultReserveMib);
        CHECK(!p_unknown.drop_df2 && p_unknown.chunk == 4096);
    }

    // On an 8 GB card (7,807 MiB allocatable) with a Compact model (10,958 MiB, experts offloaded to RAM),
    // q4_mtp_plan must step chunk down from 1024 -> 256 to preserve resident experts and fit without dropping MTP
    const Q4MtpPlan p8 = q4_mtp_plan(k8GbAllocatableVramMib, kCompactMib, 1024, false, k256kMaxCells, 1, k8GbDefaultReserveMib);
    CHECK(!p8.drop_mtp);
    CHECK(p8.chunk == 256);
    CHECK(p8.slots == 1);
    CHECK(p8.reserve_mib >= q4_mtp_reserve_mib(256, k256kMaxCells, 1));
    CHECK(q4_mtp_resident_mib(p8.chunk, k256kMaxCells, p8.slots) <= k8GbAllocatableVramMib);

    // 9. 8 GB 262K MTP reserve parameterized by KV format, embed_on_host (131 MiB I.emb_dev), and --vram-cap-mib
    {
        const uint64_t r_i8 = q4_mtp_reserve_mib(256, k256kMaxCells, 1, 0.0, kMtpKvInt8, false);
        const uint64_t r_i8_eh = q4_mtp_reserve_mib(256, k256kMaxCells, 1, 0.0, kMtpKvInt8, true);
        const uint64_t r_fp16_eh = q4_mtp_reserve_mib(256, k256kMaxCells, 1, 0.0, kMtpKvFp16, true);
        const uint64_t r_k8v4_eh = q4_mtp_reserve_mib(256, k256kMaxCells, 1, 0.0, kMtpKvK8V4, true);
        const uint64_t r_q4_eh = q4_mtp_reserve_mib(256, k256kMaxCells, 1, 0.0, kMtpKvQ4, true);
        CHECK(r_i8_eh - r_i8 == 131);
        CHECK(r_fp16_eh - r_i8 >= 379);
        CHECK(r_q4_eh < r_k8v4_eh && r_k8v4_eh < r_i8_eh && r_i8_eh < r_fp16_eh);

        // Default FP16 KV + embed_on_host on an 8 GB card still fits at chunk 256 with the full +379 MiB budgeted
        const Q4MtpPlan p8_fp16 = q4_mtp_plan(k8GbAllocatableVramMib, kCompactMib, 1024, false, k256kMaxCells, 1,
                                              k8GbDefaultReserveMib, false, 0.0, kMtpKvFp16, true);
        CHECK(!p8_fp16.drop_mtp);
        CHECK(p8_fp16.chunk == 256);
        CHECK(p8_fp16.slots == 1);
        CHECK(p8_fp16.reserve_mib == r_fp16_eh);
        CHECK(q4_mtp_resident_mib(p8_fp16.chunk, k256kMaxCells, p8_fp16.slots, 0.0, kMtpKvFp16, true) <= k8GbAllocatableVramMib);

        // --vram-cap-mib 8192 on a 24 GB / 32 GB card matches a native 8192 MiB card (slots, chunk, reserve, drop)
        const Q4MtpPlan native_cap = q4_mtp_plan(8192, kCompactMib, 1024, false, k256kMaxCells, 8,
                                                 k8GbDefaultReserveMib, false, 0.0, kMtpKvFp16, true);
        const Q4MtpPlan emul_32g = q4_mtp_plan(q4_clamp_plan_free_mib(31000, 8192), kCompactMib, 1024, false, k256kMaxCells, 8,
                                               k8GbDefaultReserveMib, false, 0.0, kMtpKvFp16, true);
        CHECK(emul_32g.chunk == native_cap.chunk && emul_32g.slots == native_cap.slots &&
              emul_32g.reserve_mib == native_cap.reserve_mib && emul_32g.drop_mtp == native_cap.drop_mtp);
        CHECK(!emul_32g.drop_mtp && emul_32g.chunk == 256 && emul_32g.slots < 8);
    }

    if (g_bad == 0) {
        std::printf("q4_8gb_budget_test: ok (256K int8 KV: %.2f MiB VRAM pools / %.2f GiB host, QSA state %.1f MiB, 8 GB ceiling %llu/%llu MiB)\n",
                    total_vram_kv_mib, total_host_kv_gib, session_qsa_vram_mib,
                    static_cast<unsigned long long>(k8GbMaxPeakVramMib),
                    static_cast<unsigned long long>(k8GbAllocatableVramMib));
    }
    return g_bad == 0 ? 0 : 1;
}
