// include/strata/prefill/lm_override.hpp - process-wide in-process switch for automatic layer-major prefill.
//
// Mirrors pf_fused_override.hpp: the small-card prompt path (strata::small_card_prompt_path in core/sm120_series.hpp)
// is decided in `serve` only after the expert cache is sized.  Instead of mutating STRATA_PREFILL_LAYER_MAJOR in the
// process environment, it sets this atomic override so Prefill::run can distinguish explicit user overrides from the
// automatic single-card path and enforce the automatic VRAM margin and super-chunk target.
// -1 (kLmOverrideUnset): undecided (user env and default rule apply),
//  0 (kLmOverrideOff): off in-process unless user env overrides,
//  1 (kLmOverrideSmallCard): automatic single-card small-cache layer-major path.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline constexpr int kLmOverrideUnset = -1;
inline constexpr int kLmOverrideOff = 0;
inline constexpr int kLmOverrideSmallCard = 1;

inline std::atomic<int>& lm_override() {
    static std::atomic<int> v{kLmOverrideUnset};
    return v;
}

/// Source that activated layer-major prefill for a prompt run.
enum class LmActivation {
    kOff = 0,
    kUserEnv,        ///< explicit STRATA_PREFILL_LAYER_MAJOR != 0 from the user environment
    kSmallCardAuto,  ///< in-process small-card automatic path (lm_override() == kLmOverrideSmallCard)
    kDefaultRule,    ///< strata::prefill_layer_major_default(...)
};

/// Resolve layer-major activation from explicit user env, in-process override, and default rule.
/// Explicit user `STRATA_PREFILL_LAYER_MAJOR` (non-null, non-empty) always wins.
inline LmActivation lm_activation_resolve(const char* env, int ov, bool default_on) noexcept {
    if (env != nullptr && env[0] != '\0')
        return std::atoi(env) != 0 ? LmActivation::kUserEnv : LmActivation::kOff;
    if (ov == kLmOverrideSmallCard) return LmActivation::kSmallCardAuto;
    if (ov == kLmOverrideOff) return LmActivation::kOff;
    return default_on ? LmActivation::kDefaultRule : LmActivation::kOff;
}

inline bool lm_activation_enabled(LmActivation act) noexcept {
    return act != LmActivation::kOff;
}

inline bool lm_activation_is_automatic(LmActivation act) noexcept {
    return act == LmActivation::kSmallCardAuto || act == LmActivation::kDefaultRule;
}

/// Super-chunk target token count: explicit STRATA_PREFILL_LM_TOKENS wins; otherwise only kDefaultRule
/// (multi-GPU layer-split default) uses `default_on_tokens` (32,768), while kSmallCardAuto and kUserEnv
/// preserve `default_tokens` (8,192).
inline int64_t lm_target_tokens(int64_t env_tokens, LmActivation act,
                                int64_t default_tokens, int64_t default_on_tokens) noexcept {
    if (env_tokens > 0) return env_tokens;
    return act == LmActivation::kDefaultRule ? default_on_tokens : default_tokens;
}

}  // namespace strata::prefill
