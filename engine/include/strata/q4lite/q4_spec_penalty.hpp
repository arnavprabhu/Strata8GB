// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/q4lite/q4_spec_penalty.hpp - Shared sliding penalty-window
// lower-bound and eviction helpers for q4lite GPU speculative sampling and CPU tests.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::q4lite {

// Exact lower bound [lo, hist_len) of the penalty window, matching apply_pen in q4_mtp.cu.
inline int spec_pen_window_lo(int hist_len, int pen_last_n, int pen_from) {
    int lo = pen_last_n < 0 ? 0 : std::max(0, hist_len - pen_last_n);
    if (pen_from >= 0) {
        lo = std::max(lo, std::min(pen_from, hist_len));
    }
    return lo;
}

// Token evicted from the penalty window when draft win[1 + r] is appended at step r
// (transitioning history length from n + r to n + r + 1). Returns -1 if no token leaves.
inline int32_t spec_pen_evicted_tok(const std::vector<int>& seq, const int* win,
                                    int r, int pen_last_n, int pen_from) {
    const int n = static_cast<int>(seq.size());
    const int old_lo = spec_pen_window_lo(n + r, pen_last_n, pen_from);
    const int new_lo = spec_pen_window_lo(n + r + 1, pen_last_n, pen_from);
    if (new_lo <= old_lo) return -1;
    if (old_lo < n) return static_cast<int32_t>(seq[old_lo]);
    return static_cast<int32_t>(win[1 + (old_lo - n)]);
}

// Populate drop_toks[0..N-2] with evicted tokens for each draft step r = 0..N-2.
// Returns drop_old (number of drop_toks entries to inspect, 0 if none are active).
inline int spec_pen_plan_evictions(const std::vector<int>& seq, const int* win,
                                   int N, int pen_last_n, int pen_from,
                                   int32_t* drop_toks) {
    int drop_old = 0;
    for (int r = 0; r < N - 1; ++r) {
        const int32_t ev = spec_pen_evicted_tok(seq, win, r, pen_last_n, pen_from);
        drop_toks[r] = ev;
        if (ev >= 0) drop_old = r + 1;
    }
    return drop_old;
}

}  // namespace strata::q4lite
