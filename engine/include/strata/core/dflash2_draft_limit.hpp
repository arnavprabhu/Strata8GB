// Compute DFlash2 effective draft count and mask trimmed output slots independently of the device backend.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

inline constexpr int dflash2_effective_drafts(int ndraft, bool tree_mode, int env_cap) {
    return (!tree_mode && env_cap >= 1 && env_cap < ndraft) ? env_cap : ndraft;
}

inline constexpr int dflash2_batch_snap_extra(int extra, int max_extra, int eff_draft, bool snap_on) {
    const int cap = std::min(max_extra, eff_draft);
    if (extra <= 0 || cap <= 0) return std::max(0, std::min(extra, cap));
    if (!snap_on) return std::min(extra, cap);
    const int target = extra <= 3 ? 3 : 7;
    return std::min(target, cap);
}

inline int dflash2_env_max_drafts() {
    static const int cap = [] {
        const char* e = std::getenv("STRATA_DF2_MAX_DRAFTS");
        return e ? std::atoi(e) : 0;
    }();
    return cap;
}

inline void dflash2_mask_outputs(int k_drafts, int eff_draft,
                                 const volatile int32_t* raw_tok,
                                 const volatile float* raw_prob,
                                 int32_t* drafts, float* probs) {
    for (int i = 0; i < k_drafts; ++i) {
        const bool made = i < eff_draft;
        drafts[i] = made ? raw_tok[i] : 0;
        if (probs) probs[i] = made ? raw_prob[i] : 0.0f;
    }
}

}  // namespace strata::core
