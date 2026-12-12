// tests/core/dflash2_draft_plan_test.cpp - CPU unit tests for STRATA_DF2_MAX_DRAFTS clamping and DFlash2 PLE window selection.
#include "strata/core/dflash2_draft_plan.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core;

namespace {

int g_fails = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
            ++g_fails;                                                                 \
        }                                                                              \
    } while (0)

void test_effective_drafts_clamping() {
    // Unset / non-positive caps preserve full ndraft.
    CHECK(dflash2_effective_drafts(7, 0, false) == 7);
    CHECK(dflash2_effective_drafts(7, -3, false) == 7);

    // Valid cap below ndraft clamps on non-tree runs.
    CHECK(dflash2_effective_drafts(7, 1, false) == 1);
    CHECK(dflash2_effective_drafts(7, 3, false) == 3);
    CHECK(dflash2_effective_drafts(7, 6, false) == 6);

    // Cap >= ndraft leaves ndraft unchanged.
    CHECK(dflash2_effective_drafts(7, 7, false) == 7);
    CHECK(dflash2_effective_drafts(7, 16, false) == 7);

    // Tree mode ignores STRATA_DF2_MAX_DRAFTS completely.
    CHECK(dflash2_effective_drafts(7, 1, true) == 7);
    CHECK(dflash2_effective_drafts(7, 3, true) == 7);
    CHECK(dflash2_effective_drafts(7, 0, true) == 7);
}

void test_ple_prefetch_window_selection() {
    // Chain-product draft_conf mode (takes precedence over spec_min_p).
    // Products: 0.9, 0.72, 0.504, 0.3024, 0.1512
    const std::vector<float> p = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 8, 0.35, 0.99) == 3);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 8, 0.95, 0.0) == 0);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 8, 0.10, 0.0) == 5);
    // S_mtp caps the window (S_mtp includes anchor, so max drafts = S_mtp - 1).
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 3, 0.10, 0.0) == 2);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 1, 0.10, 0.0) == 0);

    // Per-token spec_min_p mode when draft_conf <= 0.
    // 0.8 >= 0.5, 0.6 >= 0.5, 0.4 < 0.5 -> stops at 2 (does NOT multiply chain).
    const std::vector<float> q = {0.8f, 0.6f, 0.4f, 0.9f};
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 8, 0.0, 0.5) == 2);
    // With draft_conf = 0.5, chain is 0.8 -> 0.48 < 0.5 -> stops at 1.
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 8, 0.5, 0.5) == 1);

    // Both thresholds disabled: prefetches up to min(S_mtp, n_drafts + 1) - 1.
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 8, 0.0, 0.0) == 4);
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 3, 0.0, 0.0) == 2);

    // Edge cases: null or empty drafts.
    CHECK(dflash2_ple_prefetch_count(nullptr, 4, 8, 0.35, 0.1) == 0);
    CHECK(dflash2_ple_prefetch_count(p.data(), 0, 8, 0.35, 0.1) == 0);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 0, 0.35, 0.1) == 0);
}

}  // namespace

int main() {
    test_effective_drafts_clamping();
    test_ple_prefetch_window_selection();
    if (g_fails == 0) std::printf("dflash2_draft_plan_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
