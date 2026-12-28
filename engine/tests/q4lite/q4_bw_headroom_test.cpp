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

        // bw_prefill_warmup() 32 MiB cuBLASLt workspace headroom gate
        constexpr uint64_t kLtWs32 = 32ULL * kMiB;
        CHECK(!bw_headroom_allows(640ULL * kMiB, kLtWs32, kReserve640));
        CHECK(!bw_headroom_allows(672ULL * kMiB - 1ULL, kLtWs32, kReserve640));
        CHECK(bw_headroom_allows(672ULL * kMiB, kLtWs32, kReserve640));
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

    if (g_bad == 0) {
        std::printf("q4_bw_headroom_test: ok\n");
    }
    return g_bad == 0 ? 0 : 1;
}
