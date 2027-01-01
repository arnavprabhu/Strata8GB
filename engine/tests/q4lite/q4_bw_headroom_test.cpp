// q4_bw_headroom_test: CPU-only unit tests for NVIDIA BW/NV lazy workspace headroom gate math
// (src/q4lite/q4_bw_headroom.hpp). No GPU, no model weights, no network.
#include "q4_bw_headroom.hpp"
#include "q4_qsa_env_math.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

using namespace strata::q4lite::bw;
using namespace strata::q4lite::gpu;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kReserve640 = 640ULL * kMiB;

    // 1. Basic headroom floor boundary checks (fresh allocation, reclaim = 0)
    CHECK(bw_headroom_allows(700ULL * kMiB, 60ULL * kMiB, kReserve640, 0));      // exact floor
    CHECK(!bw_headroom_allows(700ULL * kMiB, 60ULL * kMiB + 1ULL, kReserve640, 0));  // 1 B over
    CHECK(!bw_headroom_allows(640ULL * kMiB, 1ULL, kReserve640, 0));             // already at floor
    CHECK(!bw_headroom_allows(600ULL * kMiB, 1ULL, kReserve640, 0));             // below floor
    CHECK(bw_headroom_allows(600ULL * kMiB, 0ULL, kReserve640, 0));              // zero-byte alloc always ok

    // 2. Growth / replacement with reclaimed buffer bytes
    CHECK(bw_headroom_allows(640ULL * kMiB, 32ULL * kMiB, kReserve640, 32ULL * kMiB));
    CHECK(!bw_headroom_allows(640ULL * kMiB, 64ULL * kMiB, kReserve640, 32ULL * kMiB));
    CHECK(bw_headroom_allows(672ULL * kMiB, 64ULL * kMiB, kReserve640, 32ULL * kMiB));
    CHECK(!bw_headroom_allows(672ULL * kMiB - 1ULL, 64ULL * kMiB, kReserve640, 32ULL * kMiB));

    // 3. Zero reserve floor (e.g. standalone parity tests that do not set a floor)
    CHECK(bw_headroom_allows(100ULL, 100ULL, 0ULL, 0ULL));
    CHECK(!bw_headroom_allows(99ULL, 100ULL, 0ULL, 0ULL));

    // 4. Overflow safety in bw_headroom_allows and checked arithmetic
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    CHECK(bw_headroom_allows(kMax, 1024ULL, kReserve640, 1024ULL));
    CHECK(!bw_headroom_allows(kMax, 1ULL, kMax, 0ULL));
    CHECK(bw_headroom_allows(kMax, 0ULL, kMax, 0ULL));
    {
        uint64_t out = 0;
        CHECK(!bw_checked_add(kMax, 1ULL, &out));
        CHECK(bw_checked_add(kMax - 1ULL, 1ULL, &out) && out == kMax);
        CHECK(!bw_checked_mul(kMax / 2ULL + 1ULL, 2ULL, &out));
        CHECK(bw_checked_mul(1024ULL, 1024ULL, &out) && out == kMiB);
    }

    // 5. Realistic 8 GB RTX 3070 / 640 MiB reserve scenarios:
    //    - cublaslt_x16 w_f16 (rows=256, K=8192) = 4 MiB
    //    - cublaslt_fp8 w_f16 (rows=8192, K=2048) = 32 MiB + x_f16 (N=512, K=2048) = 2 MiB
    //    - bw_dense_gemm_qp part (nz=4, N=512, rows=8192) = 64 MiB
    {
        uint64_t w_x16 = 0, w_fp8 = 0, x_fp8 = 0, part_512 = 0, sw_b = 0, sx_b = 0;
        CHECK(bw_prefill_f16_bytes(256ULL * 8192ULL, &w_x16) && w_x16 == 4ULL * kMiB);
        CHECK(bw_prefill_f16_bytes(8192ULL * 2048ULL, &w_fp8) && w_fp8 == 32ULL * kMiB);
        CHECK(bw_prefill_f16_bytes(512ULL * 2048ULL, &x_fp8) && x_fp8 == 2ULL * kMiB);
        CHECK(bw_prefill_part_bytes(4, 512, 8192, &part_512) && part_512 == 64ULL * kMiB);
        CHECK(bw_prefill_scale_bytes(8192ULL, &sw_b) && sw_b == 32768ULL);
        CHECK(bw_prefill_scale_bytes(512ULL, &sx_b) && sx_b == 2048ULL);
        uint64_t bad_part = 1;
        CHECK(!bw_prefill_part_bytes(0, 512, 8192, &bad_part) && bad_part == 0);
        bad_part = 1;
        CHECK(!bw_prefill_part_bytes(-1, 512, 8192, &bad_part) && bad_part == 0);

        // Right after expert loading fills VRAM down to 640 MiB reserve:
        // free_b == 640 MiB -> every lazy prefill allocation must be denied
        CHECK(!bw_headroom_allows(640ULL * kMiB, w_x16, kReserve640));
        CHECK(!bw_headroom_allows(640ULL * kMiB, w_fp8 + x_fp8, kReserve640));
        CHECK(!bw_headroom_allows(640ULL * kMiB, part_512, kReserve640));

        // With 680 MiB free (40 MiB headroom above 640 MiB floor):
        // 4 MiB x16 and 34 MiB fp8 fit, but 64 MiB part does not
        CHECK(bw_headroom_allows(680ULL * kMiB, w_x16, kReserve640));
        CHECK(bw_headroom_allows(680ULL * kMiB, w_fp8 + x_fp8, kReserve640));
        CHECK(!bw_headroom_allows(680ULL * kMiB, part_512, kReserve640));
    }

    // 6. QSA two-pass envelope workspace sizing at 262K context (max_blocks=65537, n_env=4097, nq=256)
    {
        const size_t env_cap = (65537ULL + kQsaEnvGroup - 1ULL) / kQsaEnvGroup;  // 4097
        const size_t nq = 256;
        uint64_t env_b = 0, sc_b = 0, top_b = 0, total_qsa = 0;
        CHECK(env_cap == 4097ULL);
        CHECK(bw_qsa_env_bytes(env_cap, kQsaEnvIdxDim, &env_b));
        CHECK(bw_qsa_scores_bytes(nq * env_cap, &sc_b));
        CHECK(bw_qsa_top_bytes(nq, kQsaEnvTopK, &top_b));
        CHECK(bw_checked_add(env_b, sc_b, &total_qsa));
        CHECK(bw_checked_add(total_qsa, top_b, &total_qsa));
        // Expected ~5.26 MiB (env ~1.01 MiB, scores ~4.00 MiB, top ~0.25 MiB)
        const double total_mib = static_cast<double>(total_qsa) / static_cast<double>(kMiB);
        CHECK(total_mib > 5.20 && total_mib < 5.35);
        CHECK(!bw_headroom_allows(640ULL * kMiB + 5ULL * kMiB, total_qsa, kReserve640));
        CHECK(bw_headroom_allows(640ULL * kMiB + 6ULL * kMiB, total_qsa, kReserve640));
    }

    // 7. bw_dense_gemm_qp() EXACT vs FAST headroom action (0.0-ULP parity guard)
    CHECK(bw_qp_headroom_action(/*exact_mode=*/true,  /*headroom_ok=*/true)  == BwQpHeadroomAction::RunSplitK);
    CHECK(bw_qp_headroom_action(/*exact_mode=*/false, /*headroom_ok=*/true)  == BwQpHeadroomAction::RunSplitK);
    CHECK(bw_qp_headroom_action(/*exact_mode=*/true,  /*headroom_ok=*/false) == BwQpHeadroomAction::FallbackStock);
    CHECK(bw_qp_headroom_action(/*exact_mode=*/false, /*headroom_ok=*/false) == BwQpHeadroomAction::ClampNzTo1);

    // 8. Shared reserve planner: NVIDIA async prefill host-expert DMA stager
    {
        constexpr uint64_t kGiB = 1024ULL * kMiB;
        constexpr uint64_t kReserve1000 = 1000ULL * kMiB;  // --mtp
        constexpr uint64_t kReserve1240 = 1240ULL * kMiB;  // 640 MiB + 600 MiB --vision
        constexpr uint64_t kSlabMeta = 40ULL * 256ULL * sizeof(const uint8_t*);

        // Free == configured reserve: must skip across 640 MiB default, --mtp, --vision
        {
            const auto p640 = plan_nv_prefill_stager(kReserve640, kReserve640, kSlabMeta);
            CHECK(p640.want_nbuf == 0 && p640.cap_bytes == 0);
            CHECK(p640.effective_reserve_bytes == kReserve640);
            CHECK(p640.skipped_by_reserve && !p640.shrunk_by_reserve);

            const auto pmtp = plan_nv_prefill_stager(kReserve1000, kReserve1000, kSlabMeta);
            CHECK(pmtp.want_nbuf == 0 && pmtp.cap_bytes == 0);
            CHECK(pmtp.effective_reserve_bytes == kReserve1000);
            CHECK(pmtp.skipped_by_reserve);

            const auto pvis = plan_nv_prefill_stager(kReserve1240, kReserve1240, kSlabMeta);
            CHECK(pvis.want_nbuf == 0 && pvis.cap_bytes == 0);
            CHECK(pvis.effective_reserve_bytes == kReserve1240);
            CHECK(pvis.skipped_by_reserve);
        }

        // Exact boundary: 64 MiB + meta above 640 MiB reserve allocates 1 x 64 MiB; 1 byte less skips
        {
            const auto p_ok = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 64ULL * kMiB, kReserve640, kSlabMeta);
            CHECK(p_ok.want_nbuf == 1 && p_ok.cap_bytes == 64ULL * kMiB);
            CHECK(p_ok.shrunk_by_reserve && !p_ok.skipped_by_reserve);

            const auto p_short = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 64ULL * kMiB - 1ULL, kReserve640, kSlabMeta);
            CHECK(p_short.want_nbuf == 0 && p_short.cap_bytes == 0);
            CHECK(p_short.skipped_by_reserve);
        }

        // Plenty of spare VRAM above 640 MiB reserve -> full 2 x 256 MiB (no shrink)
        {
            const auto p_full = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 600ULL * kMiB, kReserve640, kSlabMeta);
            CHECK(p_full.want_nbuf == 2 && p_full.cap_bytes == 256ULL * kMiB);
            CHECK(!p_full.shrunk_by_reserve && !p_full.skipped_by_reserve);
        }

        // Configured reserve < 384 MiB (e.g. 0 in standalone test) enforces 384 MiB allocator minimum floor
        {
            const auto p_min = plan_nv_prefill_stager(384ULL * kMiB + kSlabMeta + 64ULL * kMiB - 1ULL, 0ULL, kSlabMeta);
            CHECK(p_min.want_nbuf == 0 && p_min.effective_reserve_bytes == 384ULL * kMiB);
            CHECK(!p_min.skipped_by_reserve);

            const auto p_min_ok = plan_nv_prefill_stager(384ULL * kMiB + kSlabMeta + 256ULL * kMiB, 0ULL, kSlabMeta);
            CHECK(p_min_ok.want_nbuf == 2 && p_min_ok.cap_bytes == 128ULL * kMiB);
        }

        // STRATA_RTX30_CUDA small-card (<= 13 GiB) tiers and overrides
        {
            // Free == 640 MiB reserve -> skips even though small-card min floor is 128 MiB
            const auto p_r30_skip = plan_nv_prefill_stager(
                kReserve640, kReserve640, kSlabMeta, /*rtx30_small=*/true, 8ULL * kGiB);
            CHECK(p_r30_skip.want_nbuf == 0 && p_r30_skip.effective_reserve_bytes == kReserve640);
            CHECK(p_r30_skip.skipped_by_reserve);

            // Tiers strictly above 640 MiB reserve: 32, 64, 128, 192 MiB spare
            const auto t1 = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 32ULL * kMiB, kReserve640, kSlabMeta, true, 8ULL * kGiB);
            CHECK(t1.want_nbuf == 1 && t1.cap_bytes == 32ULL * kMiB && t1.shrunk_by_reserve);
            const auto t2 = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 64ULL * kMiB, kReserve640, kSlabMeta, true, 8ULL * kGiB);
            CHECK(t2.want_nbuf == 2 && t2.cap_bytes == 32ULL * kMiB && t2.shrunk_by_reserve);
            const auto t3 = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 128ULL * kMiB, kReserve640, kSlabMeta, true, 8ULL * kGiB);
            CHECK(t3.want_nbuf == 2 && t3.cap_bytes == 64ULL * kMiB && t3.shrunk_by_reserve);
            const auto t4 = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 192ULL * kMiB, kReserve640, kSlabMeta, true, 8ULL * kGiB);
            CHECK(t4.want_nbuf == 2 && t4.cap_bytes == 96ULL * kMiB && !t4.shrunk_by_reserve);

            // Override nbuf_ov == 0 disables stager without marking skipped_by_reserve
            const auto ov0 = plan_nv_prefill_stager(2ULL * kGiB, kReserve640, kSlabMeta, true, 8ULL * kGiB, /*nbuf_ov=*/0, /*mib_ov=*/0);
            CHECK(ov0.want_nbuf == 0 && !ov0.skipped_by_reserve && !ov0.shrunk_by_reserve);

            // Override nbuf_ov = 1, mib_ov = 48 respects 640 MiB reserve
            const auto ov1 = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 48ULL * kMiB, kReserve640, kSlabMeta, true, 8ULL * kGiB, /*nbuf_ov=*/1, /*mib_ov=*/48);
            CHECK(ov1.want_nbuf == 1 && ov1.cap_bytes == 48ULL * kMiB);

            // Large RTX30 (> 13 GiB) has 256 MiB allocator min floor and 2x256 MiB max tier
            const auto r30_big = plan_nv_prefill_stager(kReserve640 + kSlabMeta + 512ULL * kMiB, kReserve640, kSlabMeta, true, 24ULL * kGiB);
            CHECK(r30_big.want_nbuf == 2 && r30_big.cap_bytes == 256ULL * kMiB);
        }

        // Overflow safety
        {
            const auto p_ovf = plan_nv_prefill_stager(kMax, kMax, 1024ULL);
            CHECK(p_ovf.want_nbuf == 0 && p_ovf.cap_bytes == 0);
        }
    }

    // 9. Shared reserve planner: NVIDIA in-graph decode LRU
    {
        constexpr uint64_t kReserve1000 = 1000ULL * kMiB;
        constexpr uint64_t kReserve1240 = 1240ULL * kMiB;
        constexpr uint64_t kSlotStride = 1152ULL * 1024ULL;  // ~1.125 MiB per Q4 expert slot (256-B aligned)
        uint64_t meta_b = 0;
        CHECK(bw_lru_meta_bytes(40 * 256, &meta_b) && meta_b > kMiB);
        uint64_t bad_meta = 1;
        CHECK(!bw_lru_meta_bytes(0, &bad_meta) && bad_meta == 0);
        CHECK(!bw_lru_meta_bytes(-5, &bad_meta) && bad_meta == 0);

        // Free == configured reserve: must skip across 640 MiB, --mtp, --vision
        {
            const auto l640 = plan_bw_lru(kReserve640, kReserve640, meta_b, kSlotStride, 256);
            CHECK(l640.n_slots == 0 && l640.pool_bytes == 0 && l640.effective_reserve_bytes == kReserve640);
            CHECK(l640.skipped_by_reserve);

            const auto lmtp = plan_bw_lru(kReserve1000, kReserve1000, meta_b, kSlotStride, 256);
            CHECK(lmtp.n_slots == 0 && lmtp.effective_reserve_bytes == kReserve1000 && lmtp.skipped_by_reserve);

            const auto lvis = plan_bw_lru(kReserve1240, kReserve1240, meta_b, kSlotStride, 256);
            CHECK(lvis.n_slots == 0 && lvis.effective_reserve_bytes == kReserve1240 && lvis.skipped_by_reserve);
        }

        // Exact 16-slot minimum boundary vs 1 byte short
        {
            const uint64_t exact16 = kReserve640 + meta_b + 16ULL * kSlotStride;
            const auto l_ok = plan_bw_lru(exact16, kReserve640, meta_b, kSlotStride, 256);
            CHECK(l_ok.n_slots == 16 && l_ok.pool_bytes == 16ULL * kSlotStride);
            CHECK(l_ok.shrunk_by_reserve && !l_ok.skipped_by_reserve);

            const auto l_short = plan_bw_lru(exact16 - 1ULL, kReserve640, meta_b, kSlotStride, 256);
            CHECK(l_short.n_slots == 0 && l_short.pool_bytes == 0 && l_short.skipped_by_reserve);
        }

        // Plenty of spare VRAM -> full 64 slots (no shrink)
        {
            const auto l_full = plan_bw_lru(kReserve640 + meta_b + 80ULL * kSlotStride, kReserve640, meta_b, kSlotStride, 256);
            CHECK(l_full.n_slots == 64 && l_full.pool_bytes == 64ULL * kSlotStride);
            CHECK(!l_full.shrunk_by_reserve && !l_full.skipped_by_reserve);

            // Capped at host_experts / 2 when host_experts < 128
            const auto l_cap = plan_bw_lru(kReserve640 + meta_b + 80ULL * kSlotStride, kReserve640, meta_b, kSlotStride, 60);
            CHECK(l_cap.n_slots == 30 && l_cap.pool_bytes == 30ULL * kSlotStride);
        }

        // Configured reserve < 384 MiB enforces 384 MiB minimum floor
        {
            const auto l_floor = plan_bw_lru(384ULL * kMiB + meta_b + 16ULL * kSlotStride - 1ULL, 0ULL, meta_b, kSlotStride, 256);
            CHECK(l_floor.n_slots == 0 && l_floor.effective_reserve_bytes == 384ULL * kMiB);
            CHECK(!l_floor.skipped_by_reserve);
        }

        // Overflow safety and degenerate inputs
        {
            CHECK(plan_bw_lru(kMax, kReserve640, meta_b, kMax / 8ULL, 256).n_slots == 0);
            CHECK(plan_bw_lru(kMax, kMax, meta_b, kSlotStride, 256).n_slots == 0);
            CHECK(plan_bw_lru(kReserve640 + 100ULL * kMiB, kReserve640, meta_b, 0ULL, 256).n_slots == 0);
            CHECK(plan_bw_lru(kReserve640 + 100ULL * kMiB, kReserve640, meta_b, kSlotStride, 0).n_slots == 0);
        }
    }

    // 10. Shared reserve planner: RDNA2/3 HIP prefill stager (explicit vs automatic reserve)
    {
        constexpr uint64_t kReserve1000 = 1000ULL * kMiB;
        constexpr uint64_t kReserve1240 = 1240ULL * kMiB;
        constexpr uint64_t kSlabMeta = 40ULL * 256ULL * sizeof(const uint8_t*);

        // Explicit --vram-reserve (startup_stage_reserved = false): never dips below user floor
        {
            const auto r_skip = plan_rdna23_prefill_stager(
                kReserve640, kReserve640, /*startup_stage_reserved=*/false, /*target_mib=*/160, /*min_headroom_mib=*/128, kSlabMeta);
            CHECK(r_skip.use_mb == 0 && r_skip.stage_bytes == 0);
            CHECK(r_skip.effective_reserve_bytes == kReserve640 && r_skip.skipped_by_reserve);

            // 640 MiB reserve + 80 MiB spare -> shrinks to 79 MiB (because kSlabMeta ~ 80 KiB is protected)
            const auto r_shrink = plan_rdna23_prefill_stager(
                kReserve640 + 80ULL * kMiB, kReserve640, false, 160, 128, kSlabMeta);
            CHECK(r_shrink.use_mb == 79 && r_shrink.stage_bytes == 79ULL * kMiB);
            CHECK(r_shrink.shrunk_by_reserve && !r_shrink.skipped_by_reserve);
            CHECK(kReserve640 + 80ULL * kMiB - r_shrink.stage_bytes - kSlabMeta >= kReserve640);

            // Plenty of spare VRAM above explicit reserve -> full 160 MiB
            const auto r_full = plan_rdna23_prefill_stager(
                kReserve640 + 161ULL * kMiB, kReserve640, false, 160, 128, kSlabMeta);
            CHECK(r_full.use_mb == 160 && r_full.stage_bytes == 160ULL * kMiB);
            CHECK(!r_full.shrunk_by_reserve && !r_full.skipped_by_reserve);
        }

        // Automatic reserve (startup_stage_reserved = true): startup added q4_rdna23_stage_reserve_mib(160) = 161 MiB
        {
            // Base 640 MiB + 161 MiB stage reserve = 801 MiB total configured reserve
            const uint64_t total_auto_640 = kReserve640 + 161ULL * kMiB;
            // Right after expert loading fills VRAM down to 801 MiB -> full 160 MiB stage fits without eroding 640 MiB base
            const auto a_full = plan_rdna23_prefill_stager(
                total_auto_640, total_auto_640, /*startup_stage_reserved=*/true, 160, 128, kSlabMeta);
            CHECK(a_full.effective_reserve_bytes == kReserve640);
            CHECK(a_full.use_mb == 160 && a_full.stage_bytes == 160ULL * kMiB);
            CHECK(total_auto_640 - a_full.stage_bytes - kSlabMeta >= kReserve640);

            // If free VRAM already dropped to the 640 MiB base reserve -> skips (protects base reserve!)
            const auto a_base = plan_rdna23_prefill_stager(
                kReserve640, total_auto_640, true, 160, 128, kSlabMeta);
            CHECK(a_base.use_mb == 0 && a_base.effective_reserve_bytes == kReserve640 && a_base.skipped_by_reserve);

            // With --mtp (1000 MiB base + 161 MiB stage) and --vision (1240 MiB base + 161 MiB stage)
            const auto a_mtp_ok = plan_rdna23_prefill_stager(kReserve1000 + 161ULL * kMiB, kReserve1000 + 161ULL * kMiB, true, 160, 128, kSlabMeta);
            CHECK(a_mtp_ok.use_mb == 160 && a_mtp_ok.effective_reserve_bytes == kReserve1000);
            const auto a_mtp_skip = plan_rdna23_prefill_stager(kReserve1000, kReserve1000 + 161ULL * kMiB, true, 160, 128, kSlabMeta);
            CHECK(a_mtp_skip.use_mb == 0 && a_mtp_skip.effective_reserve_bytes == kReserve1000);

            const auto a_vis_ok = plan_rdna23_prefill_stager(kReserve1240 + 161ULL * kMiB, kReserve1240 + 161ULL * kMiB, true, 160, 128, kSlabMeta);
            CHECK(a_vis_ok.use_mb == 160 && a_vis_ok.effective_reserve_bytes == kReserve1240);
            const auto a_vis_skip = plan_rdna23_prefill_stager(kReserve1240, kReserve1240 + 161ULL * kMiB, true, 160, 128, kSlabMeta);
            CHECK(a_vis_skip.use_mb == 0 && a_vis_skip.effective_reserve_bytes == kReserve1240);
        }

        // Minimum 32 MiB stage boundary and overflow safety
        {
            const auto r_min = plan_rdna23_prefill_stager(kReserve640 + kSlabMeta + 32ULL * kMiB, kReserve640, false, 160, 128, kSlabMeta);
            CHECK(r_min.use_mb == 32 && r_min.stage_bytes == 32ULL * kMiB);
            const auto r_below = plan_rdna23_prefill_stager(kReserve640 + kSlabMeta + 32ULL * kMiB - 1ULL, kReserve640, false, 160, 128, kSlabMeta);
            CHECK(r_below.use_mb == 0 && r_below.stage_bytes == 0);
            CHECK(plan_rdna23_prefill_stager(kMax, kReserve640, false, 160, kMax, kSlabMeta).use_mb == 0);
            CHECK(plan_rdna23_prefill_stager(kMax, kMax, false, 160, 128, kSlabMeta).use_mb == 0);
        }
    }

    if (g_bad == 0) {
        std::printf("q4_bw_headroom_test: ok\n");
    }
    return g_bad == 0 ? 0 : 1;
}
