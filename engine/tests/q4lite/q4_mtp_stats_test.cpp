// Host-only unit tests for Q4Lite SpecStats::tried[8] / accepted[8] bounds clamping
// when PLD grafting raises nd > 8 (no GPU).
#include "q4_mtp_stats.hpp"

#include <cstdio>

using strata::q4lite::kSpecStatsMaxSteps;
using strata::q4lite::spec_stats_record_greedy;
using strata::q4lite::spec_stats_record_sampled_accept;
using strata::q4lite::spec_stats_record_sampled_try;

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

struct GuardedStats {
    long guard_before[4] = {0x1111, 0x2222, 0x3333, 0x4444};
    long tried[kSpecStatsMaxSteps] = {};
    long guard_mid[4] = {0x5555, 0x6666, 0x7777, 0x8888};
    long accepted[kSpecStatsMaxSteps] = {};
    long guard_after[4] = {0x9999, 0xAAAA, 0xBBBB, 0xCCCC};

    bool guards_intact() const {
        return guard_before[0] == 0x1111 && guard_before[1] == 0x2222 && guard_before[2] == 0x3333 && guard_before[3] == 0x4444 &&
               guard_mid[0] == 0x5555 && guard_mid[1] == 0x6666 && guard_mid[2] == 0x7777 && guard_mid[3] == 0x8888 &&
               guard_after[0] == 0x9999 && guard_after[1] == 0xAAAA && guard_after[2] == 0xBBBB && guard_after[3] == 0xCCCC;
    }
};
}  // namespace

int main() {
    static_assert(kSpecStatsMaxSteps == 8, "SpecStats arrays are 8 elements");

    // 1. Greedy path with PLD graft: mtp_used = 8, nd = 12 (4 grafted), all 12 drafts accepted (keep = 13).
    {
        GuardedStats gs;
        spec_stats_record_greedy(gs.tried, gs.accepted, /*keep=*/13, /*mtp_used=*/8);
        check(gs.guards_intact(), "greedy nd=12 mtp_used=8 does not write out of bounds");
        for (int j = 0; j < 8; ++j) {
            check(gs.tried[j] == 1, "greedy tried[0..7] incremented");
            check(gs.accepted[j] == 1, "greedy accepted[0..7] incremented");
        }
    }

    // 2. Greedy path with mtp_used > 8 (defensive clamp to 8) and keep = 13.
    {
        GuardedStats gs;
        spec_stats_record_greedy(gs.tried, gs.accepted, /*keep=*/13, /*mtp_used=*/12);
        check(gs.guards_intact(), "greedy mtp_used=12 clamped to 8 without OOB");
        for (int j = 0; j < 8; ++j) {
            check(gs.tried[j] == 1 && gs.accepted[j] == 1, "greedy mtp_used=12 records 0..7");
        }
    }

    // 3. Greedy path with mtp_used = 4 and 4 PLD grafts (nd = 8), keep = 9: only MTP slots 0..3 counted.
    {
        GuardedStats gs;
        spec_stats_record_greedy(gs.tried, gs.accepted, /*keep=*/9, /*mtp_used=*/4);
        check(gs.guards_intact(), "greedy mtp_used=4 nd=8 guards intact");
        for (int j = 0; j < 4; ++j) check(gs.tried[j] == 1 && gs.accepted[j] == 1, "greedy mtp_used=4 records 0..3");
        for (int j = 4; j < 8; ++j) check(gs.tried[j] == 0 && gs.accepted[j] == 0, "greedy mtp_used=4 ignores grafted 4..7");
    }

    // 4. Greedy path with rejection at draft 0 (keep = 1, mtp_used = 4): tried[0] == 1, accepted[0] == 0.
    {
        GuardedStats gs;
        spec_stats_record_greedy(gs.tried, gs.accepted, /*keep=*/1, /*mtp_used=*/4);
        check(gs.guards_intact(), "greedy rejection at 0 guards intact");
        check(gs.tried[0] == 1 && gs.accepted[0] == 0, "greedy rejection at 0 records tried[0] only");
        for (int j = 1; j < 8; ++j) check(gs.tried[j] == 0 && gs.accepted[j] == 0, "greedy rejection at 0 leaves 1..7 zero");
    }

    // 5. Sampled path loop over nd = 12 with mtp_used = 8: indices 8..11 must not write out of bounds.
    {
        GuardedStats gs;
        const int nd = 12;
        const int mtp_used = 8;
        for (int j = 0; j < nd; ++j) {
            spec_stats_record_sampled_try(gs.tried, j, mtp_used);
            spec_stats_record_sampled_accept(gs.accepted, j, mtp_used);
        }
        check(gs.guards_intact(), "sampled nd=12 mtp_used=8 does not write out of bounds");
        for (int j = 0; j < 8; ++j) check(gs.tried[j] == 1 && gs.accepted[j] == 1, "sampled nd=12 records 0..7");
    }

    // 6. Sampled path loop over nd = 12 with mtp_used = 12 (defensive clamp) and negative index.
    {
        GuardedStats gs;
        spec_stats_record_sampled_try(gs.tried, -1, 12);
        spec_stats_record_sampled_accept(gs.accepted, -1, 12);
        for (int j = 0; j < 12; ++j) {
            spec_stats_record_sampled_try(gs.tried, j, 12);
            if (j < 6) spec_stats_record_sampled_accept(gs.accepted, j, 12);
        }
        check(gs.guards_intact(), "sampled mtp_used=12 and negative j do not write out of bounds");
        for (int j = 0; j < 8; ++j) check(gs.tried[j] == 1, "sampled mtp_used=12 tried[0..7]==1");
        for (int j = 0; j < 6; ++j) check(gs.accepted[j] == 1, "sampled accepted[0..5]==1");
        for (int j = 6; j < 8; ++j) check(gs.accepted[j] == 0, "sampled accepted[6..7]==0");
    }

    // 7. Sampled path with mtp_used = 3 and 4 PLD grafts (nd = 7): grafted slots 3..6 are not counted.
    {
        GuardedStats gs;
        for (int j = 0; j < 7; ++j) {
            spec_stats_record_sampled_try(gs.tried, j, 3);
            spec_stats_record_sampled_accept(gs.accepted, j, 3);
        }
        check(gs.guards_intact(), "sampled mtp_used=3 nd=7 guards intact");
        for (int j = 0; j < 3; ++j) check(gs.tried[j] == 1 && gs.accepted[j] == 1, "sampled mtp_used=3 records 0..2");
        for (int j = 3; j < 8; ++j) check(gs.tried[j] == 0 && gs.accepted[j] == 0, "sampled mtp_used=3 ignores grafted 3..7");
    }

    if (g_fails == 0) std::printf("q4_mtp_stats_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
