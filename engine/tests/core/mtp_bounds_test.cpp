// Host-only unit tests for shared core MtpDrafter bounds clamping and min_p early-stop rules
// (include/strata/core/mtp_bounds.hpp). No GPU required.
#include "strata/core/mtp_bounds.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using strata::core::clamp_mtp_chain_steps;
using strata::core::clamp_mtp_draft_steps;
using strata::core::mtp_min_p_accepts;

static int failed = 0;
#define CHECK(x)                                                                                 \
    do {                                                                                         \
        if (!(x)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                    \
            ++failed;                                                                            \
        }                                                                                        \
    } while (0)

namespace {

// Simulates the three early-stop loop shapes used across CUDA standard/SYCL (loop while accepts),
// CUDA halo_pipe_minp (break on !accepts before last step), and Metal chain/non-chain (break on !accepts).
int run_standard_loop(int max_steps, const std::vector<float>& probs, float min_p) {
    if (max_steps <= 0) return 0;
    int n = 1;
    float pj = probs[0];
    for (int j = 1; j < max_steps && mtp_min_p_accepts(pj, min_p); ++j) {
        pj = probs[(size_t) j];
        ++n;
    }
    return n;
}

int run_halo_pipe_loop(int max_steps, const std::vector<float>& probs, float min_p) {
    if (max_steps <= 0) return 0;
    int n = 0;
    bool stopped = false;
    for (int j = 0; j + 1 < max_steps; ++j) {
        n = j + 1;
        if (!mtp_min_p_accepts(probs[(size_t) j], min_p)) {
            stopped = true;
            break;
        }
    }
    if (!stopped) n = max_steps;
    return n;
}

int run_metal_loop(int max_steps, const std::vector<float>& probs, float min_p) {
    int n = 0;
    for (int j = 0; j < max_steps; ++j) {
        ++n;
        if (!mtp_min_p_accepts(probs[(size_t) j], min_p)) break;
    }
    return n;
}

}  // namespace

int main() {
    // ---- clamp_mtp_draft_steps: normal in-bounds cases
    CHECK(clamp_mtp_draft_steps(8, 7, 10, 2, 1024) == 7);
    CHECK(clamp_mtp_draft_steps(8, 4, 10, 2, 1024) == 4);
    CHECK(clamp_mtp_draft_steps(5, 7, 10, 2, 1024) == 4);
    CHECK(clamp_mtp_draft_steps(8, 1 << 30, 0, 0, 4096) == 7);

    // Exact boundary cells: step j writes cell pos + accepted + j < max_cells.
    CHECK(clamp_mtp_draft_steps(8, 7, 90, 3, 100) == 7);   // cells 93..99
    CHECK(clamp_mtp_draft_steps(8, 7, 91, 3, 100) == 6);   // cells 94..99
    CHECK(clamp_mtp_draft_steps(8, 7, 96, 3, 100) == 1);   // cell 99 only
    CHECK(clamp_mtp_draft_steps(8, 7, 99, 0, 100) == 1);   // cell 99 only
    CHECK(clamp_mtp_draft_steps(8, 7, 97, 3, 100) == 0);   // pos + accepted == max_cells
    CHECK(clamp_mtp_draft_steps(8, 7, 100, 0, 100) == 0);  // pos == max_cells

    // Zero and negative remaining cells.
    CHECK(clamp_mtp_draft_steps(8, 7, 101, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(8, 7, 95, 10, 100) == 0);
    CHECK(clamp_mtp_draft_steps(8, 7, 0, 0, 0) == 0);
    CHECK(clamp_mtp_draft_steps(8, 7, 0, 0, -16) == 0);

    // Invalid / degenerate inputs.
    CHECK(clamp_mtp_draft_steps(1, 7, 0, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(0, 7, 0, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(-4, 7, 0, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(8, 0, 0, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(8, -3, 0, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(8, 7, -1, 0, 100) == 0);
    CHECK(clamp_mtp_draft_steps(8, 7, 0, -1, 100) == 0);

    // Large pos near INT64_MAX must not overflow pos + accepted.
    const int64_t kMax64 = std::numeric_limits<int64_t>::max();
    CHECK(clamp_mtp_draft_steps(8, 7, kMax64, 1, kMax64) == 0);
    CHECK(clamp_mtp_draft_steps(8, 7, kMax64 - 2, 1, kMax64) == 1);
    CHECK(clamp_mtp_draft_steps(8, 7, kMax64 - 2, 2, kMax64) == 0);

    // ---- clamp_mtp_chain_steps: chain_launch and chain_extend caps
    CHECK(clamp_mtp_chain_steps(7, 8, 10, 2, 1024) == 7);
    CHECK(clamp_mtp_chain_steps(10, 8, 10, 2, 1024) == 7);  // capped by max_t - 1
    CHECK(clamp_mtp_chain_steps(3, 8, 10, 2, 1024) == 3);   // capped by requested
    CHECK(clamp_mtp_chain_steps(0, 8, 10, 2, 1024) == 0);
    CHECK(clamp_mtp_chain_steps(-2, 8, 10, 2, 1024) == 0);
    CHECK(clamp_mtp_chain_steps(7, 8, 95, 2, 100) == 3);    // cells 97, 98, 99
    CHECK(clamp_mtp_chain_steps(7, 8, 98, 2, 100) == 0);    // 0 cells left
    CHECK(clamp_mtp_chain_steps(7, 8, 99, 2, 100) == 0);    // negative remaining

    // Simulate chain_launch + chain_extend storing chain_max_steps_ near max_cells.
    {
        const int max_t = 8;
        const int64_t max_cells = 100;
        const int64_t pos = 94;
        const int accepted = 2;  // cell 96; available cells: 96, 97, 98, 99 => 4 steps
        const int chain_max_steps = clamp_mtp_chain_steps(max_t - 1, max_t, pos, accepted, max_cells);
        CHECK(chain_max_steps == 4);
        // Initial launch asks for 2 outputs (valid: 2 <= 4).
        int chain_n = clamp_mtp_chain_steps(2, max_t, pos, accepted, max_cells);
        CHECK(chain_n == 2);
        // Extending up to chain_max_steps (3, then 4) stays strictly below max_cells.
        for (int next_n = chain_n + 1; next_n <= max_t - 1; ++next_n) {
            const bool allowed = next_n <= chain_max_steps;
            if (next_n <= 4) {
                CHECK(allowed);
                CHECK(pos + accepted + (next_n - 1) < max_cells);
                chain_n = next_n;
            } else {
                CHECK(!allowed);
                CHECK(pos + accepted + (next_n - 1) >= max_cells);
            }
        }
        CHECK(chain_n == 4);
    }

    // ---- mtp_min_p_accepts: NaN, zero, negative, and boundary values
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float nqnan = -qnan;
    const float inf = std::numeric_limits<float>::infinity();

    // min_p <= 0 disables early stopping (accepts everything, including 0, negative, and NaN).
    CHECK(mtp_min_p_accepts(0.0f, 0.0f));
    CHECK(mtp_min_p_accepts(-1.0f, 0.0f));
    CHECK(mtp_min_p_accepts(qnan, 0.0f));
    CHECK(mtp_min_p_accepts(qnan, -0.0f));
    CHECK(mtp_min_p_accepts(qnan, -0.5f));
    CHECK(mtp_min_p_accepts(0.0f, -0.1f));

    // min_p > 0 rejects NaN and values strictly below min_p; accepts >= min_p.
    const float min_p = 0.25f;
    CHECK(!mtp_min_p_accepts(qnan, min_p));
    CHECK(!mtp_min_p_accepts(nqnan, min_p));
    CHECK(!mtp_min_p_accepts(-inf, min_p));
    CHECK(!mtp_min_p_accepts(0.0f, min_p));
    CHECK(!mtp_min_p_accepts(std::nextafter(min_p, 0.0f), min_p));
    CHECK(mtp_min_p_accepts(min_p, min_p));
    CHECK(mtp_min_p_accepts(std::nextafter(min_p, 1.0f), min_p));
    CHECK(mtp_min_p_accepts(1.0f, min_p));
    CHECK(mtp_min_p_accepts(inf, min_p));

    // Cross-backend loop parity: finite sequences and NaN stop at the exact same step count.
    {
        const std::vector<float> all_high = {0.9f, 0.8f, 0.7f, 0.6f};
        CHECK(run_standard_loop(4, all_high, 0.5f) == 4);
        CHECK(run_halo_pipe_loop(4, all_high, 0.5f) == 4);
        CHECK(run_metal_loop(4, all_high, 0.5f) == 4);

        const std::vector<float> drop_at_1 = {0.9f, 0.2f, 0.9f, 0.9f};
        CHECK(run_standard_loop(4, drop_at_1, 0.5f) == 2);
        CHECK(run_halo_pipe_loop(4, drop_at_1, 0.5f) == 2);
        CHECK(run_metal_loop(4, drop_at_1, 0.5f) == 2);

        const std::vector<float> nan_at_0 = {qnan, 0.9f, 0.9f, 0.9f};
        CHECK(run_standard_loop(4, nan_at_0, 0.5f) == 1);
        CHECK(run_halo_pipe_loop(4, nan_at_0, 0.5f) == 1);
        CHECK(run_metal_loop(4, nan_at_0, 0.5f) == 1);

        const std::vector<float> nan_at_2 = {0.9f, 0.8f, qnan, 0.9f};
        CHECK(run_standard_loop(4, nan_at_2, 0.5f) == 3);
        CHECK(run_halo_pipe_loop(4, nan_at_2, 0.5f) == 3);
        CHECK(run_metal_loop(4, nan_at_2, 0.5f) == 3);

        // With min_p == 0.0f, NaN does not trigger early stop.
        CHECK(run_standard_loop(4, nan_at_0, 0.0f) == 4);
        CHECK(run_halo_pipe_loop(4, nan_at_0, 0.0f) == 4);
        CHECK(run_metal_loop(4, nan_at_0, 0.0f) == 4);
    }

    if (failed) {
        std::fprintf(stderr, "mtp_bounds_test: %d failed\n", failed);
        return 1;
    }
    std::printf("mtp_bounds_test: ok\n");
    return 0;
}
