// include/strata/prefill/lm_budget_rule.hpp - pure VRAM margin and host-buffer release helpers for layer-major prefill.
//
// No GPU, no environment read: callers pass the parsed environment text, effective --vram-reserve-mib,
// Windows WDDM discrete state, and total device VRAM bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "strata/core/low_vram_rules.hpp"

namespace strata::prefill {

inline constexpr int64_t kLmAutoDefaultMarginMib = 512;
inline constexpr int64_t kLmUserExplicitMarginMib = 96;

/// Effective free-VRAM margin (MiB) kept free by layer-major prefill (`lm_prepare`).
///
/// Precedence:
///   1. Explicit `margin_env` (`STRATA_PREFILL_LM_MARGIN_MIB`, non-null and non-empty, parsed >= 0) always wins.
///   2. Non-automatic activation (explicit `STRATA_PREFILL_LAYER_MAJOR=1`) keeps the 96 MiB user margin.
///   3. Automatic activation (`kSmallCardAuto` or `kDefaultRule`) enforces the maximum of:
///      - 512 MiB (`kLmAutoDefaultMarginMib`)
///      - `vram_reserve_mib` (`--vram-reserve-mib`)
///      - `strata::core::wddm_vram_safety_floor_mib(total_vram_bytes)` on Windows WDDM discrete GPUs,
///        unless `wddm_floor_env` (`STRATA_WDDM_VRAM_FLOOR`) is `"0"`.
inline int64_t lm_effective_margin_mib(const char* margin_env, bool automatic, int vram_reserve_mib,
                                       bool wddm_discrete, uint64_t total_vram_bytes,
                                       const char* wddm_floor_env = nullptr) noexcept {
    if (margin_env != nullptr && margin_env[0] != '\0') {
        const int64_t v = (int64_t) std::atoll(margin_env);
        if (v >= 0) return v;
    }
    if (!automatic) return kLmUserExplicitMarginMib;
    int64_t mib = kLmAutoDefaultMarginMib;
    if (vram_reserve_mib > mib) mib = vram_reserve_mib;
    if (wddm_discrete && !(wddm_floor_env != nullptr && wddm_floor_env[0] == '0')) {
        const int floor_mib = strata::core::wddm_vram_safety_floor_mib(total_vram_bytes);
        if (floor_mib > mib) mib = floor_mib;
    }
    return mib;
}

inline int64_t lm_effective_margin_bytes(const char* margin_env, bool automatic, int vram_reserve_mib,
                                         bool wddm_discrete, uint64_t total_vram_bytes,
                                         const char* wddm_floor_env = nullptr) noexcept {
    return lm_effective_margin_mib(margin_env, automatic, vram_reserve_mib, wddm_discrete,
                                   total_vram_bytes, wddm_floor_env) << 20;
}

/// Free all allocated layer-major pinned host buffers via `free_fn` and reset pointers and element counts to zero.
template <class FreeFn>
inline void lm_release_host_bufs(float*& R_host, size_t& R_host_n,
                                 int32_t*& tab_host, size_t& tab_host_n,
                                 int32_t*& idsw_host, size_t& idsw_host_n,
                                 FreeFn&& free_fn) {
    if (R_host != nullptr) free_fn(R_host);
    if (tab_host != nullptr) free_fn(tab_host);
    if (idsw_host != nullptr) free_fn(idsw_host);
    R_host = nullptr;
    R_host_n = 0;
    tab_host = nullptr;
    tab_host_n = 0;
    idsw_host = nullptr;
    idsw_host_n = 0;
}

}  // namespace strata::prefill
