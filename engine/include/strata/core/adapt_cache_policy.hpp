// include/strata/core/adapt_cache_policy.hpp - unified adaptive expert-cache policy resolver (header-only, no GPU needed).
//
// Resolves final adaptive swap cadence (`adapt_every`, `adapt_swaps`, `adapt_decay`) and Zipf-head profile pinning
// (`pin_slots`) once during shared startup before exchange buffers are reserved.
//
// Precedence:
//   1. Explicit CLI overrides (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`) always win.
//   2. Explicit `STRATA_ADAPT_MID=1` in the 15%..65% band applies the 2 / 192 / 0.92 curve (and wins over
//      `STRATA_TINY_CACHE=1` in the 15%..25% overlap band, setting `conflict_mid_vs_tiny = true` so startup logs a warning).
//   3. Explicit `STRATA_TINY_CACHE=1` below 25% residency dampens `adapt_swaps` via `low_vram_adapt_swaps`
//      (16 below 12.5%, 32 for 12.5%..25%), keeping `adapt_every` and `adapt_decay` at their defaults and overriding
//      the default CUDA mid-coverage rule in the 15%..25% band.
//   4. Otherwise, default mid-coverage rules (`adapt_mid_coverage_applies`: on for CUDA, off for HIP, or forced via
//      `STRATA_ADAPT_MID=0`) apply in the 15%..65% band.
//   5. Profile pinning (`pin_slots`) is computed via `low_vram_pin_slots` when `STRATA_TINY_CACHE=1` or
//      `STRATA_CACHE_PIN_FRAC` is non-empty on a partial expert cache.
#pragma once

#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/low_vram_rules.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

struct AdaptCachePolicyInput {
    int adapt_every = 4;
    bool adapt_every_given = false;
    int adapt_swaps = 96;
    bool adapt_swaps_given = false;
    float adapt_decay = 0.7f;
    bool adapt_decay_given = false;
    int64_t resident_slots = 0;
    int64_t total_experts = 0;
    bool all_experts_resident = false;
    bool adapt_mid_default = adapt_mid_default_on();
    const char* adapt_mid_env = nullptr;   ///< STRATA_ADAPT_MID
    const char* tiny_cache_env = nullptr;  ///< STRATA_TINY_CACHE
    const char* pin_frac_env = nullptr;    ///< STRATA_CACHE_PIN_FRAC
};

struct AdaptCachePolicy {
    int adapt_every = 4;
    int adapt_swaps = 96;
    float adapt_decay = 0.7f;
    int64_t pin_slots = 0;
    double coverage = 0.0;
    bool mid_coverage_applied = false;
    bool tiny_cache_swaps_applied = false;
    bool conflict_mid_vs_tiny = false;
};

/// Resolve final adaptive cache parameters and profile-pinning count once from coverage, backend default,
/// CLI flags, and environment variables.
inline AdaptCachePolicy resolve_adapt_cache_policy(const AdaptCachePolicyInput& in) noexcept {
    AdaptCachePolicy out;
    out.adapt_every = in.adapt_every;
    out.adapt_swaps = in.adapt_swaps;
    out.adapt_decay = in.adapt_decay;
    out.coverage = in.total_experts > 0 ? (double) in.resident_slots / (double) in.total_experts : 0.0;

    const bool partial_cache = !in.all_experts_resident && in.resident_slots > 0 &&
                               in.total_experts > 0 && in.resident_slots < in.total_experts;
    const bool tiny_on = tiny_cache_rules_enabled(in.tiny_cache_env);
    const bool tiny_band = partial_cache && (in.resident_slots * 4 < in.total_experts);
    const bool mid_explicit_on = (in.adapt_mid_env != nullptr && in.adapt_mid_env[0] == '1' && in.adapt_mid_env[1] == '\0');
    const bool mid_applies = adapt_mid_coverage_applies(out.coverage, in.adapt_mid_env, in.adapt_mid_default);

    if (partial_cache && in.adapt_every > 0 && in.adapt_swaps > 0) {
        if (tiny_on && tiny_band && mid_explicit_on && mid_applies) {
            out.conflict_mid_vs_tiny = true;
            if (!in.adapt_every_given) out.adapt_every = 2;
            if (!in.adapt_swaps_given) out.adapt_swaps = 192;
            if (!in.adapt_decay_given) out.adapt_decay = 0.92f;
            out.mid_coverage_applied = true;
        } else if (tiny_on && tiny_band) {
            out.adapt_swaps = low_vram_adapt_swaps(out.adapt_swaps, in.adapt_swaps_given,
                                                   in.resident_slots, in.total_experts);
            out.tiny_cache_swaps_applied = true;
        } else if (mid_applies) {
            if (!in.adapt_every_given) out.adapt_every = 2;
            if (!in.adapt_swaps_given) out.adapt_swaps = 192;
            if (!in.adapt_decay_given) out.adapt_decay = 0.92f;
            out.mid_coverage_applied = true;
        }
    }

    const bool pin_env_set = (in.pin_frac_env != nullptr && in.pin_frac_env[0] != '\0');
    if (partial_cache && (tiny_on || pin_env_set)) {
        out.pin_slots = low_vram_pin_slots(in.resident_slots, in.total_experts, in.pin_frac_env);
    }

    return out;
}

/// Populate `pinned_pair` (size `total_experts`) for up to `pin_slots` top-ranked resident experts in `profile`.
/// Returns the number of pinned experts; clears `pinned_pair` when 0 experts are pinned.
inline int64_t build_pinned_pair_mask(const std::vector<std::pair<int32_t, int32_t>>& profile,
                                      const std::vector<int32_t>& host_res,
                                      int64_t n_expert,
                                      int64_t total_experts,
                                      int64_t pin_slots,
                                      std::vector<uint8_t>& pinned_pair) {
    pinned_pair.clear();
    if (pin_slots <= 0 || profile.empty() || host_res.empty() || n_expert <= 0 || total_experts <= 0) return 0;
    pinned_pair.assign((size_t) total_experts, 0);
    int64_t pinned_ct = 0;
    for (size_t i = 0; i < profile.size() && pinned_ct < pin_slots; ++i) {
        if (profile[i].first < 0 || profile[i].second < 0 || profile[i].second >= n_expert) continue;
        const size_t idx = (size_t) profile[i].first * (size_t) n_expert + (size_t) profile[i].second;
        if (idx < host_res.size() && idx < pinned_pair.size() && host_res[idx] >= 0 && pinned_pair[idx] == 0) {
            pinned_pair[idx] = 1;
            ++pinned_ct;
        }
    }
    if (pinned_ct == 0) pinned_pair.clear();
    return pinned_ct;
}

/// True if `(layer, expert)` is protected from eviction by `pinned_pair`.
inline bool is_pair_pinned(const std::vector<uint8_t>& pinned_pair,
                           int64_t n_expert,
                           int64_t layer,
                           int32_t expert) noexcept {
    if (pinned_pair.empty() || n_expert <= 0 || layer < 0 || expert < 0 || expert >= n_expert) return false;
    const size_t idx = (size_t) layer * (size_t) n_expert + (size_t) expert;
    return idx < pinned_pair.size() && pinned_pair[idx] != 0;
}

}  // namespace strata::core
