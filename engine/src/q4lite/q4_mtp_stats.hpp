#pragma once
// Host-testable bounds helpers for Q4Lite SpecStats::tried and SpecStats::accepted
// (shared by src/q4lite/q4_mtp.hpp, src/q4lite/q4_mtp.cu, and tests/q4lite/q4_mtp_stats_test.cpp; no GPU required).
#include <algorithm>

namespace strata::q4lite {

constexpr int kSpecStatsMaxSteps = 8;

/// Record per-step MTP draft stats for a greedy verify round.
/// `keep` is the total kept tokens (>= 1, including the target's own token).
/// `mtp_used` is the number of drafts produced by the MTP chain (excluding any PLD-grafted suffix tokens).
inline void spec_stats_record_greedy(long (&tried)[kSpecStatsMaxSteps],
                                     long (&accepted)[kSpecStatsMaxSteps],
                                     int keep,
                                     int mtp_used) {
    if (keep <= 0 || mtp_used <= 0) return;
    const int lim_t = std::min<int>(std::min<int>(keep - 1, mtp_used - 1), kSpecStatsMaxSteps - 1);
    for (int j = 0; j <= lim_t; ++j) tried[j]++;
    const int lim_a = std::min<int>(std::min<int>(keep - 1, mtp_used), kSpecStatsMaxSteps);
    for (int j = 0; j < lim_a; ++j) accepted[j]++;
}

/// Record a sampled draft comparison at 0-based draft index `j`.
/// Ignores PLD-grafted positions (`j >= mtp_used`) and out-of-range indices (`j < 0 || j >= kSpecStatsMaxSteps`).
inline void spec_stats_record_sampled_try(long (&tried)[kSpecStatsMaxSteps], int j, int mtp_used) {
    if (j >= 0 && j < mtp_used && j < kSpecStatsMaxSteps) tried[j]++;
}

/// Record a sampled draft acceptance at 0-based draft index `j`.
/// Ignores PLD-grafted positions (`j >= mtp_used`) and out-of-range indices (`j < 0 || j >= kSpecStatsMaxSteps`).
inline void spec_stats_record_sampled_accept(long (&accepted)[kSpecStatsMaxSteps], int j, int mtp_used) {
    if (j >= 0 && j < mtp_used && j < kSpecStatsMaxSteps) accepted[j]++;
}

}  // namespace strata::q4lite
