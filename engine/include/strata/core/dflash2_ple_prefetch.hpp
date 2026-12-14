// include/strata/core/dflash2_ple_prefetch.hpp - pure CPU-testable helper for the DFlash2 PLE prefetch window.
#pragma once

#include <algorithm>
#include <cstddef>

namespace strata::core {

/// Number of drafted tokens (after the anchor token) whose PLE rows should be prefetched for the next verify window.
/// Matches choose_window(): when `draft_conf > 0`, stops once the cumulative chain product drops below `draft_conf`;
/// otherwise when `spec_min_p > 0`, stops once an individual draft probability drops below `spec_min_p`.
inline int dflash2_ple_prefetch_count(const float* dprob, size_t n_drafts, int s_mtp,
                                      double draft_conf, double spec_min_p) {
    if (dprob == nullptr || n_drafts == 0 || s_mtp <= 1) return 0;
    int n_pf = 0;
    const int cap = (std::min)(s_mtp, (int) n_drafts + 1);
    double chain = 1.0;
    for (int t = 1; t < cap; ++t) {
        if (draft_conf > 0.0) {
            if (!((chain *= (double) dprob[(size_t) t - 1]) >= draft_conf)) break;
        } else if (spec_min_p > 0.0 && !(dprob[(size_t) t - 1] >= (float) spec_min_p)) {
            break;
        }
        ++n_pf;
    }
    return n_pf;
}

}  // namespace strata::core
