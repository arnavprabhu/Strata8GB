// include/strata/core/mtp_bounds.hpp - host-testable KV bounds and min_p early-stop helpers for core MtpDrafter
// (shared by CUDA, SYCL, Metal, generate.cpp, and tests/core/mtp_bounds_test.cpp; pure: no GPU headers).
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// Clamp the number of MTP draft steps for a round whose last accepted row is at cell `pos + accepted`.
/// Draft step `j` (`0 <= j < steps`) writes cell `pos + accepted + j`, which must stay strictly below `max_cells`.
/// Returns `0` when `max_t <= 1`, `max_drafts <= 0`, `pos < 0`, `accepted < 0`, or `pos + accepted >= max_cells`.
inline int clamp_mtp_draft_steps(int max_t, int max_drafts, int64_t pos, int accepted, int64_t max_cells) {
    if (max_t <= 1 || max_drafts <= 0 || pos < 0 || accepted < 0 || max_cells <= 0) return 0;
    if (pos >= max_cells || max_cells - pos <= static_cast<int64_t>(accepted)) return 0;
    const int64_t remaining = max_cells - pos - static_cast<int64_t>(accepted);
    const int64_t cap = std::min<int64_t>(static_cast<int64_t>(max_t - 1), static_cast<int64_t>(max_drafts));
    return static_cast<int>(std::min<int64_t>(cap, remaining));
}

/// Clamp the requested pipelined MTP chain step count to `[0, min(max_t - 1, max(0, max_cells - (pos + accepted)))]`.
inline int clamp_mtp_chain_steps(int requested, int max_t, int64_t pos, int accepted, int64_t max_cells) {
    return clamp_mtp_draft_steps(max_t, requested, pos, accepted, max_cells);
}

/// True when `min_p` early stopping accepts a draft with probability `prob`.
/// Returns `true` when `min_p <= 0.0f` or `prob >= min_p`; returns `false` when `min_p > 0.0f` and `prob` is NaN or `< min_p`.
inline bool mtp_min_p_accepts(float prob, float min_p) {
    return min_p <= 0.0f || prob >= min_p;
}

}  // namespace strata::core
