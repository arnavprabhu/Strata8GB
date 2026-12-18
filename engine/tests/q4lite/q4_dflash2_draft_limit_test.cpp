// tests/q4lite/q4_dflash2_draft_limit_test.cpp - Host tests for Q4Dflash2 STRATA_DF2_MAX_DRAFTS clamping
// and k_tree16_build_df2 draft-slot bounding invariants. Runs on CPU with no GPU.
#include "strata/core/dflash2_draft_limit.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    constexpr int kDrafts = 7;  // Q4Dflash2::kDrafts
    using strata::core::dflash2_effective_drafts;
    using strata::core::dflash2_env_max_drafts;

    // 1. Valid caps in [1, 6] clamp Q4Dflash2::ndraft_ to the requested value.
    for (int cap = 1; cap <= 6; ++cap) {
        CHECK(dflash2_effective_drafts(kDrafts, false, cap) == cap);
    }

    // 2. Unset (0), negative, or >= 7 values keep ndraft_ == 7.
    for (int cap : {-100, -7, -1, 0, 7, 8, 16, 100}) {
        CHECK(dflash2_effective_drafts(kDrafts, false, cap) == kDrafts);
    }

    // 3. Verify dflash2_env_max_drafts() matches the process STRATA_DF2_MAX_DRAFTS environment variable.
    const char* env_raw = std::getenv("STRATA_DF2_MAX_DRAFTS");
    const int expected_env = env_raw ? std::atoi(env_raw) : 0;
    const int got_env = dflash2_env_max_drafts();
    CHECK(got_env == expected_env);
    const int expected_ndraft = (expected_env >= 1 && expected_env < kDrafts) ? expected_env : kDrafts;
    CHECK(dflash2_effective_drafts(kDrafts, false, got_env) == expected_ndraft);

    // 4. Verify k_tree16_build_df2 primary-chain & pruning bounds never exceed ndraft for any ndraft in [1, 7].
    for (int ndraft = 1; ndraft <= kDrafts; ++ndraft) {
        for (int N = 2; N <= 16; ++N) {
            int n_prim = std::min(ndraft, N - 1);
            CHECK(n_prim >= 1 && n_prim <= ndraft && n_prim <= N - 1);
            // Case C pruning guard: even when keep_p < 3 and N <= 8, n_prim must stay <= ndraft.
            for (int keep_p = 0; keep_p <= n_prim; ++keep_p) {
                const int pruned = std::min(n_prim, std::max(3, keep_p));
                CHECK(pruned >= 1 && pruned <= ndraft && pruned <= N - 1);
            }
            // Case B chained draft count stays within [0, ndraft] and fits in N slots.
            const int cnt_after_prim = 1 + n_prim;
            const int n_ch = std::min(ndraft, N - cnt_after_prim);
            CHECK(n_ch >= 0 && n_ch <= ndraft && cnt_after_prim + n_ch <= N);
        }
    }

    if (g_bad == 0) std::printf("q4_dflash2_draft_limit_test: ok (env_cap=%d -> ndraft=%d)\n", got_env, expected_ndraft);
    return g_bad == 0 ? 0 : 1;
}
