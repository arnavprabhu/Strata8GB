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

    // 5. DFlash2 host-embedding gating: 8 GB GPU keeps embed_tokens on host; 12 GB / 16 GB+ keep GPU embeddings
    CHECK(!q4_dflash2_allow_gpu_embed(/*total_mib=*/8192, /*free_mib=*/k8GbAllocatableVramMib));
    CHECK(!q4_dflash2_allow_gpu_embed(/*total_mib=*/k8GbAllocatableVramMib, /*free_mib=*/k8GbAllocatableVramMib));
    CHECK(!q4_dflash2_allow_gpu_embed(/*total_mib=*/12288, /*free_mib=*/6000));   // 12 GB card with heavy external load
    CHECK(q4_dflash2_allow_gpu_embed(/*total_mib=*/12288, /*free_mib=*/10500));  // 12 GB card with display headroom
    CHECK(q4_dflash2_allow_gpu_embed(/*total_mib=*/16384, /*free_mib=*/15000));  // 16 GB card

    // 6. DFlash2 exact post-expert tap (q4_engine.cu enable_taps) and suffix (q4_tree_bw.cu BwGpuSuffixIndex) math
    // d_taps + d_taps_win = (chunk + 16) * 5 * 2048 * 4 B: 10.625 MiB at chunk 256, 160.625 MiB at chunk 4096
    CHECK(std::abs(q4_dflash2_taps_mib(256) - 10.625) < 1e-6);
    CHECK(std::abs(q4_dflash2_taps_mib(4096) - 160.625) < 1e-6);
    // BwGpuSuffixIndex = 3.5 MiB hash tables + max(max_ctx, 32768) * 4 B: 3.625 MiB at 8K/32K, 4.5 MiB at 256K
    CHECK(std::abs(q4_dflash2_suffix_mib(8192) - 3.625) < 1e-6);
    CHECK(std::abs(q4_dflash2_suffix_mib(32768) - 3.625) < 1e-6);
    CHECK(std::abs(q4_dflash2_suffix_mib(k256kMaxCells) - 4.5) < 1e-6);
    // Reserve grows with chunk (up to 4096), context (up to 256K), and slots
    const uint64_t df2_256_8k = q4_dflash2_reserve_mib(256, 1, 8192);
    const uint64_t df2_256_256k = q4_dflash2_reserve_mib(256, 1, k256kMaxCells);
    const uint64_t df2_4096_256k = q4_dflash2_reserve_mib(4096, 1, k256kMaxCells);
    const uint64_t df2_4096_2s = q4_dflash2_reserve_mib(4096, 2, k256kMaxCells);
    CHECK(df2_256_8k == 738);
    CHECK(df2_256_256k == 739);
    CHECK(df2_4096_256k == 1157);
    CHECK(df2_4096_256k > df2_256_256k + 400);
    CHECK(df2_4096_2s == df2_4096_256k + 300);

    // 7. Co-enabled --mtp + --dflash2 reserve accounting (after chunk auto-scaling)
    const uint64_t kCompactMib = 10958;
    const uint64_t mtp_res_1024 = q4_mtp_reserve_mib(1024, 131072, 1);
    const uint64_t df2_extra_1024 = q4_dflash2_extra_reserve_mib(1024, 131072);
    CHECK(df2_extra_1024 == 275);   // ceil(230 + 40.625 + 4.0) = 275 MiB
    const Q4Dflash2Plan co_16g = q4_dflash2_plan(
        /*free_mib=*/15000, kCompactMib, /*chunk=*/1024, /*chunk_explicit=*/false,
        /*max_ctx=*/131072, /*slots=*/1, /*user_reserve_mib=*/mtp_res_1024,
        /*embed_on_host=*/false, /*with_mtp=*/true, /*mtp_q8=*/false);
    CHECK(!co_16g.drop_dflash2);
    CHECK(co_16g.chunk == 1024 && co_16g.slots == 1);
    CHECK(co_16g.reserve_mib == mtp_res_1024 + df2_extra_1024);
    CHECK(!co_16g.notes.empty());
    // Explicit larger --vram-reserve still wins when co-enabled
    const Q4Dflash2Plan co_explicit_res = q4_dflash2_plan(
        15000, kCompactMib, 1024, false, 131072, 1, /*user_reserve_mib=*/3500,
        /*embed_on_host=*/false, /*with_mtp=*/true, /*mtp_q8=*/false);
    CHECK(!co_explicit_res.drop_dflash2 && co_explicit_res.reserve_mib == 3500);
    // Q8 MTP trunk variant also reserves both drafters
    const uint64_t mtp_q8_res = q4_mtp_reserve_mib_bw(1024, 131072, 1, true);
    const Q4Dflash2Plan co_q8 = q4_dflash2_plan(
        15000, kCompactMib, 1024, false, 131072, 1, mtp_q8_res,
        /*embed_on_host=*/false, /*with_mtp=*/true, /*mtp_q8=*/true);
    CHECK(!co_q8.drop_dflash2 && co_q8.reserve_mib == mtp_q8_res + df2_extra_1024);

    // 8. DFlash2 3-step fallback ladder (host-only embed drop; slots -> chunk -> drop; 12 GB+ parity)
    {
        // 8 GB GPU: q4_dflash2_allow_gpu_embed is false -> embed_on_host=true -> drops DFlash2 with a note
        const bool embed_host_8g = !q4_dflash2_allow_gpu_embed(8192, k8GbAllocatableVramMib);
        const Q4Dflash2Plan p_8g = q4_dflash2_plan(
            k8GbAllocatableVramMib, kCompactMib, 256, false, k256kMaxCells, 1, 640, embed_host_8g);
        CHECK(p_8g.drop_dflash2);
        CHECK(p_8g.chunk == 256 && p_8g.slots == 1 && p_8g.reserve_mib == 640);
        CHECK(!p_8g.notes.empty());

        // Step 1: shrink slots first when multi-slot exceeds free VRAM
        const uint64_t res_1s = q4_dflash2_resident_mib(256, 8192, 1);
        const uint64_t res_4s = q4_dflash2_resident_mib(256, 8192, 4);
        CHECK(res_4s > res_1s);
        const Q4Dflash2Plan p_slots = q4_dflash2_plan(
            res_1s + 700, kCompactMib, 256, false, 8192, 4, 640, false);
        CHECK(!p_slots.drop_dflash2 && p_slots.slots < 4 && p_slots.slots >= 1 && p_slots.chunk == 256);

        // Step 2: shrink chunk (when not explicit) before dropping DFlash2
        const uint64_t res_256 = q4_dflash2_resident_mib(256, k256kMaxCells, 1);
        const uint64_t res_4096 = q4_dflash2_resident_mib(4096, k256kMaxCells, 1);
        CHECK(res_4096 > res_256);
        const Q4Dflash2Plan p_chunk = q4_dflash2_plan(
            (res_256 + res_4096) / 2, kCompactMib, 4096, /*chunk_explicit=*/false, k256kMaxCells, 1, 640, false);
        CHECK(!p_chunk.drop_dflash2 && p_chunk.chunk < 4096 && p_chunk.chunk >= 256);
        CHECK(p_chunk.reserve_mib == q4_dflash2_reserve_mib(p_chunk.chunk, 1, k256kMaxCells));

        // Explicit --chunk is respected until Step 3 (drops DFlash2 instead of shrinking chunk)
        const Q4Dflash2Plan p_chunk_exp = q4_dflash2_plan(
            (res_256 + res_4096) / 2, kCompactMib, 4096, /*chunk_explicit=*/true, k256kMaxCells, 1, 640, false);
        CHECK(p_chunk_exp.drop_dflash2 && p_chunk_exp.chunk == 4096 && p_chunk_exp.reserve_mib == 640);

        // Step 3: free VRAM below even 1-slot chunk-256 resident footprint -> drops DFlash2
        const Q4Dflash2Plan p_drop = q4_dflash2_plan(
            res_256 - 200, kCompactMib, 1024, false, k256kMaxCells, 3, 640, false);
        CHECK(p_drop.drop_dflash2 && p_drop.reserve_mib == 640);

        // 12 GB / 16 GB+ default-path parity: keeps chunk, slots, and GPU embeddings unchanged when DFlash2 fits
        const Q4Dflash2Plan p_12g = q4_dflash2_plan(
            10500, kCompactMib, 256, false, 8192, 1, 640, /*embed_on_host=*/false);
        CHECK(!p_12g.drop_dflash2 && p_12g.chunk == 256 && p_12g.slots == 1 && p_12g.reserve_mib == df2_256_8k);
        const Q4Dflash2Plan p_24g = q4_dflash2_plan(
            23599, /*Ultra=*/26778, 1024, false, 131072, 1, 640, /*embed_on_host=*/false);
        CHECK(!p_24g.drop_dflash2 && p_24g.chunk == 1024 && p_24g.slots == 1 &&
              p_24g.reserve_mib == q4_dflash2_reserve_mib(1024, 1, 131072));
    }

    // On an 8 GB card (7,807 MiB allocatable) with a Compact model (10,958 MiB, experts offloaded to RAM),
    // q4_mtp_plan must step chunk down from 1024 -> 256 to preserve resident experts and fit without dropping MTP
    const Q4MtpPlan p8 = q4_mtp_plan(k8GbAllocatableVramMib, kCompactMib, 1024, false, k256kMaxCells, 1, k8GbDefaultReserveMib);
    CHECK(!p8.drop_mtp);
    CHECK(p8.chunk == 256);
    CHECK(p8.slots == 1);
    CHECK(p8.reserve_mib >= q4_mtp_reserve_mib(256, k256kMaxCells, 1));
    CHECK(q4_mtp_resident_mib(p8.chunk, k256kMaxCells, p8.slots) <= k8GbAllocatableVramMib);

    if (g_bad == 0) {
        std::printf("q4_8gb_budget_test: ok (256K int8 KV: %.2f MiB VRAM pools / %.2f GiB host, QSA state %.1f MiB, 8 GB ceiling %llu/%llu MiB)\n",
                    total_vram_kv_mib, total_host_kv_gib, session_qsa_vram_mib,
                    static_cast<unsigned long long>(k8GbMaxPeakVramMib),
                    static_cast<unsigned long long>(k8GbAllocatableVramMib));
    }
    return g_bad == 0 ? 0 : 1;
}
