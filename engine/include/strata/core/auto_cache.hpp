// include/strata/core/auto_cache.hpp - the slot count of the automatic expert cache (--expert-cache auto), as a rule with a test.
//
// The auto cache is sized from the VRAM free after the weights, the session and the drafter, minus --vram-reserve-mib (the reserve is what
// the operator wants LEFT once everything is loaded), the draft head that binds later (priced), the prompt path's own buffers when it does
// not borrow cache slots (priced) and the second verifier of --pipeline-windows (priced).  What was never priced is what the load allocates
// AFTER the cache whatever the settings: the CUDA libraries the prompt path and the verifier warm up (cuBLAS handles and workspaces, the
// lazily loaded modules) and the verifier's small buffers.  Measured with STRATA_TRACE=1 on the same build, config and flags
// (--vram-reserve-mib 700, 256K context, MTP, 4 drafts):
//   RTX A4000 16 GB (z440, IQ3_XXS):  883 MiB free after the cache -> 719 after the head and the prompt path (-164) -> 461 after the
//                                    verifier and the drafter's binding (-258 = 178 MiB draft head, priced, + 80)   = 244 MiB unpriced
//   RTX A6000 48 GB (boston, IQ3_S):  919 -> 755 (-164) -> 459 (-296 = 213 MiB draft head, priced, + 83)            = 247 MiB unpriced
//   --prefill 512 / 2048 / auto on the A4000: the same 164 + 80.  v0.2.6 ends at 461 MiB on the same card: not new, but every 16 GB card with
//   the default 700 MiB ends under the 512 MiB line the engine itself warns about (#2065, #4474), and the warning cannot be cured by the
//   operator raising the reserve by the advice's figure without losing the cache it was meant to keep.
// So the reserve is now honest: the cache leaves `reserve + kLateAllocMib`, and the card ends with about the reserve.
#pragma once

#include <cstdint>

namespace strata::core {

/// MiB the load allocates after the cache that no setting prices (see above; measured 244-247, a little margin).
constexpr int64_t kLateAllocMib = 256;

struct AutoCacheSlots {
    int64_t slots = 0;       ///< the cache's slot count (of the largest blob), >= 0
    bool late_priced = false; ///< kLateAllocMib was left out of the cache
};

/// `free_b`: VRAM free now; `reserve_b`: the reserve and everything else that is priced (bytes); `blob`: the largest slot; `min_slots`: the least a working
/// cache needs (#496).  `late_mib` 0 turns the late allocation off (STRATA_DEFAULTS=026).  The late allocation is only left out when the cache still has
/// `min_slots` after it: a small card keeps the sizing it had (its reserve is lowered further elsewhere, #496), never a smaller cache than it can work with.
inline AutoCacheSlots auto_cache_slots(int64_t free_b, int64_t reserve_b, int64_t blob, int64_t min_slots, int64_t late_mib = kLateAllocMib) {
    AutoCacheSlots r;
    if (blob <= 0) return r;
    const int64_t plain = (free_b - reserve_b) / blob;
    const int64_t late = late_mib > 0 ? (free_b - reserve_b - (late_mib << 20)) / blob : plain;
    if (late_mib > 0 && late >= min_slots && late > 0) {
        r.slots = late;
        r.late_priced = true;
    } else {
        r.slots = plain > 0 ? plain : 0;
    }
    return r;
}

// ---- the auto cache's fallbacks (#496), as pure rules ----
// Each rule below is the arithmetic generate.cpp ran inline, moved here unchanged so it can be tested without a GPU
// (src/core/auto_cache_test.cpp checks each one against a copy of the inline code).  Nothing here changes a default:
//  - the first sizing prices `late_mib` (wddm_late_alloc_mib: 192 on Windows WDDM, 256 elsewhere, 0 with STRATA_DEFAULTS=026);
//  - the tighter loan and the head-on-host retry price kLateAllocMib (0 with 026) against the FIRST sizing's reserve, as before;
//  - the reserve shrink leaves `min_slots` beside the priced figures only, never the late allocation (it is not counted twice);
//  - the post-cache figures (what sized_slots keeps free and what the write-and-shrink loop wants) are the first sizing's.
// The owned-prompt-buffer spill (a 100 MiB floor) and the 0-slot mode (a 96 MiB floor) stay in program/owned_prefill_policy.hpp (#48).

/// The smallest reserve (MiB) the shrink goes down to, and the figure the "no VRAM is left" line prices.
constexpr int64_t kSmallReserveMib = 300;
/// The slots a tighter prompt-path loan leaves behind (128 by default).
constexpr int64_t kTightKeepSlots = 16;

/// What the first auto sizing priced, kept for the fallbacks and for the checks after the cache is written.
struct AutoCacheBudget {
    int64_t reserve_b = 0;           ///< (reserve + prompt path's own buffers) MiB in bytes + draft-head binding + the second verifier
    int64_t prefill_mib = 0;         ///< the prompt path's own buffers (0 when it borrows slots)
    int64_t mtp_bind_b = 0;          ///< the draft heads bound after the cache
    int64_t pipe_first_b = 0;        ///< --pipeline-windows' second verifier
    int64_t late_mib = 0;            ///< the late allocation the first sizing priced (0: none)
    int64_t post_cache_late_b = 0;   ///< late_mib in bytes when the first sizing left it out of the cache, else 0
    int64_t post_cache_extra_b = 0;  ///< prefill + draft heads + post_cache_late_b: allocated after the cache (beside reserve + pipe_first)
};

/// The budget before the first sizing (post-cache figures 0 until `plan_initial_slots`).
inline AutoCacheBudget make_auto_cache_budget(int64_t vram_reserve_mib, int64_t prefill_mib, int64_t mtp_bind_b,
                                              int64_t pipe_first_b, int64_t late_mib) noexcept {
    AutoCacheBudget b;
    b.reserve_b = ((vram_reserve_mib + prefill_mib) << 20) + mtp_bind_b + pipe_first_b;
    b.prefill_mib = prefill_mib;
    b.mtp_bind_b = mtp_bind_b;
    b.pipe_first_b = pipe_first_b;
    b.late_mib = late_mib;
    return b;
}

/// The late allocation the tighter loan, the head-on-host retry and the owned-buffer spill price: kLateAllocMib, 0 with
/// STRATA_DEFAULTS=026.  Not the WDDM figure: only the first sizing prices that.
inline int64_t auto_cache_fallback_late_mib(bool defaults026) noexcept {
    return defaults026 ? 0 : kLateAllocMib;
}

/// A profile caps the cache at its own length (`profile_len` 0: no profile).
inline int64_t cap_to_profile(int64_t slots, int64_t profile_len) noexcept {
    return profile_len > 0 && slots > profile_len ? profile_len : slots;
}

/// The first sizing: records whether the late allocation was left out (the post-cache figures) and returns the slots,
/// capped to the profile (before the Metal cap and the clamp to 0 the caller applies).
inline AutoCacheSlots plan_initial_slots(AutoCacheBudget& b, int64_t free_b, int64_t blob, int64_t min_slots,
                                         int64_t profile_len) noexcept {
    AutoCacheSlots s = auto_cache_slots(free_b, b.reserve_b, blob, min_slots, b.late_mib);
    b.post_cache_late_b = s.late_priced ? (b.late_mib << 20) : 0;
    b.post_cache_extra_b = (b.prefill_mib << 20) + b.mtp_bind_b + b.post_cache_late_b;
    s.slots = cap_to_profile(s.slots, profile_len);
    return s;
}

/// SHORT OF VRAM, a loan that leaves less: the slots with `tight_min_slots`, the first sizing's reserve and the fallback late
/// allocation, capped to the profile, never below 0.  The post-cache figures are not changed.
inline int64_t plan_tight_loan_slots(const AutoCacheBudget& b, int64_t free_b, int64_t blob, int64_t tight_min_slots,
                                     int64_t profile_len, bool defaults026) noexcept {
    const int64_t s = cap_to_profile(
        auto_cache_slots(free_b, b.reserve_b, blob, tight_min_slots, auto_cache_fallback_late_mib(defaults026)).slots, profile_len);
    return s > 0 ? s : 0;
}

struct ReserveShrink {
    bool applied = false;
    int64_t reserve_mib = 0;   ///< the lowered reserve (MiB)
    int64_t slots = 0;         ///< the cache at that reserve, capped to the profile
};

/// #496: the largest reserve, down to kSmallReserveMib, that still leaves `min_slots` beside the reserve, the prompt path's
/// own buffers, the draft heads and the second verifier.  Not applied when the reserve is already kSmallReserveMib or less, or
/// when even kSmallReserveMib leaves fewer than `min_slots` (the start then refuses or takes the next fallback).
inline ReserveShrink plan_reserve_shrink(const AutoCacheBudget& b, int64_t free_b, int64_t blob, int64_t min_slots,
                                         int64_t vram_reserve_mib, int64_t profile_len) noexcept {
    ReserveShrink r;
    if (blob <= 0 || vram_reserve_mib <= kSmallReserveMib) return r;
    // C++ division (toward zero), as before: a negative remainder is never rounded down to a whole MiB
    const int64_t fit_mib = (free_b - b.mtp_bind_b - b.pipe_first_b - min_slots * blob) / (1 << 20) - b.prefill_mib;
    if (fit_mib < kSmallReserveMib) return r;
    r.applied = true;
    r.reserve_mib = fit_mib < vram_reserve_mib ? fit_mib : vram_reserve_mib;
    r.slots = cap_to_profile((free_b - (((r.reserve_mib + b.prefill_mib) << 20) + b.mtp_bind_b + b.pipe_first_b)) / blob, profile_len);
    return r;
}

struct HeadToHostPlan {
    int64_t slots = 0;          ///< the cache after the head moved, >= 0
    bool reserve_shrunk = false;
    int64_t reserve_mib = 0;    ///< the reserve after it (unchanged unless reserve_shrunk)
};

/// SHORT OF VRAM, the output head on the host: the cache from the free VRAM after the move (the first sizing's reserve, the
/// fallback late allocation), then the reserve shrink above when that still leaves fewer than `min_slots`.
inline HeadToHostPlan plan_head_to_host(const AutoCacheBudget& b, int64_t free_b, int64_t blob, int64_t min_slots,
                                        int64_t vram_reserve_mib, int64_t profile_len, bool defaults026) noexcept {
    HeadToHostPlan h;
    h.reserve_mib = vram_reserve_mib;
    int64_t s4 = cap_to_profile(
        auto_cache_slots(free_b, b.reserve_b, blob, min_slots, auto_cache_fallback_late_mib(defaults026)).slots, profile_len);
    if (s4 < min_slots) {
        const ReserveShrink rs = plan_reserve_shrink(b, free_b, blob, min_slots, vram_reserve_mib, profile_len);
        if (rs.applied) {
            s4 = rs.slots;
            h.reserve_shrunk = true;
            h.reserve_mib = rs.reserve_mib;
        }
    }
    h.slots = s4 > 0 ? s4 : 0;
    return h;
}

/// "No VRAM is left for the expert cache": how many MiB short the card is (at least 1).  The reserve priced is the one given on
/// the command line, else at most kSmallReserveMib.
inline int64_t auto_cache_short_mib(const AutoCacheBudget& b, int64_t free_b, int64_t blob, int64_t min_slots,
                                    int64_t vram_reserve_mib, bool reserve_given) noexcept {
    const int64_t at_reserve = reserve_given ? vram_reserve_mib
                                             : (vram_reserve_mib < kSmallReserveMib ? vram_reserve_mib : kSmallReserveMib);
    const int64_t need_b = ((at_reserve + b.prefill_mib) << 20) + b.mtp_bind_b + b.pipe_first_b + min_slots * blob;
    const int64_t s = (need_b - free_b + (1 << 20) - 1) >> 20;
    return s > 1 ? s : 1;
}

/// Bytes kept free when sizing a per-layer or profiled cache (`xcache.open_sized`): `--vram-reserve-mib`,
/// `--pipeline-windows`'s second verifier (`pipe_first_b`), and (under `--expert-cache auto`) the post-cache
/// figures recorded by the first sizing (`post_cache_extra_b`).
inline uint64_t sized_cache_keep_free_bytes(int64_t vram_reserve_mib, int64_t pipe_first_b,
                                            int64_t post_cache_extra_b, bool auto_cache) noexcept {
    uint64_t keep_free = vram_reserve_mib > 0 ? (uint64_t) vram_reserve_mib << 20 : 0;
    if (pipe_first_b > 0) keep_free += (uint64_t) pipe_first_b;
    if (auto_cache && post_cache_extra_b > 0) keep_free += (uint64_t) post_cache_extra_b;
    return keep_free;
}

/// Free VRAM room (bytes) available for a sized cache after subtracting `keep_free`, clamped to 0 without underflow.
inline uint64_t sized_cache_free_room_bytes(uint64_t free_b, int64_t vram_reserve_mib, int64_t pipe_first_b,
                                            int64_t post_cache_extra_b, bool auto_cache) noexcept {
    const uint64_t keep_free = sized_cache_keep_free_bytes(vram_reserve_mib, pipe_first_b, post_cache_extra_b, auto_cache);
    return free_b > keep_free ? free_b - keep_free : 0;
}

/// Byte cap for a sized cache: under `--expert-cache auto` the cache may use all `free_room`;
/// with an explicit `--expert-cache N`, it is capped by both the requested `budget_b` and `free_room`.
inline uint64_t sized_cache_cap_bytes(uint64_t free_b, uint64_t budget_b, int64_t vram_reserve_mib, int64_t pipe_first_b,
                                      int64_t post_cache_extra_b, bool auto_cache) noexcept {
    const uint64_t free_room = sized_cache_free_room_bytes(free_b, vram_reserve_mib, pipe_first_b, post_cache_extra_b, auto_cache);
    if (auto_cache) return free_room;
    return budget_b < free_room ? budget_b : free_room;
}

/// Upper bound on automatic expert-cache slots (`--expert-cache auto`): capped by the loaded profile when
/// present, and never above the model's total `(layer, expert)` count (`n_layers * n_expert`). Without the
/// model cap, a profile-less pack on a card where all experts fit (e.g. NVFP4) allocates phantom slots that
/// can never be filled, wasting VRAM and starving downstream prefill buffers and MXFP8 dense weight slabs.
inline int64_t cap_auto_cache_slots(int64_t slots, int64_t profile_slots, int64_t model_experts) {
    if (slots <= 0) return 0;
    if (profile_slots > 0 && slots > profile_slots) slots = profile_slots;
    if (model_experts > 0 && slots > model_experts) slots = model_experts;
    return slots;
}

}  // namespace strata::core
