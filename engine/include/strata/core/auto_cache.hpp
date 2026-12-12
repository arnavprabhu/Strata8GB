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

#include "strata/core/low_vram_rules.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core {

/// MiB the load allocates after the cache that no setting prices (see above; measured 244-247, a little margin).
constexpr int64_t kLateAllocMib = 256;
constexpr int64_t kSmallReserveMib = 300;
constexpr int64_t kTightKeepSlots = 16;
constexpr int64_t kSpillFloorMib = 100;
constexpr int64_t kZeroSlotHeadroomMib = 96;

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

/// Active reserve floor (MiB) that auto-cache fallbacks must never cross.
/// On Windows WDDM discrete GPUs (unless STRATA_WDDM_VRAM_FLOOR=0), preserves the WDDM safety floor;
/// otherwise uses kSmallReserveMib (300 MiB).
inline int64_t auto_cache_reserve_floor_mib(bool wddm_discrete, uint64_t total_vram_bytes,
                                            const char* floor_env = nullptr) noexcept {
    if (wddm_discrete && total_vram_bytes > 0 && !(floor_env != nullptr && floor_env[0] == '0')) {
        return (int64_t) wddm_vram_safety_floor_mib(total_vram_bytes);
    }
    return kSmallReserveMib;
}

/// Single source of truth for auto-cache VRAM reserve and post-cache allocation state across initial sizing
/// and Fallbacks 1-5. Kept pure (no GPU runtime calls) so every transition is host-testable.
struct AutoCacheBudget {
    int64_t vram_reserve_mib = 0;
    int64_t reserve_floor_mib = kSmallReserveMib;
    int64_t prefill_mib = 0;
    int64_t mtp_bind_b = 0;
    int64_t pipe_first_b = 0;
    int64_t late_mib = kLateAllocMib;
    bool late_priced = false;
    bool wddm_discrete = false;

    int64_t reserve_bytes() const noexcept {
        return ((vram_reserve_mib + prefill_mib) << 20) + mtp_bind_b + pipe_first_b;
    }

    int64_t post_cache_late_bytes() const noexcept {
        return (late_priced && late_mib > 0) ? (late_mib << 20) : 0;
    }

    int64_t post_cache_extra_bytes() const noexcept {
        return (prefill_mib << 20) + mtp_bind_b + post_cache_late_bytes();
    }
};

struct ReserveFallbackResult {
    bool applied = false;
    int64_t new_reserve_mib = 0;
    int64_t slots = 0;
};

struct OwnedPrefillCandidate {
    int64_t chunk = 0;
    int64_t own_mib = 0;
};

struct OwnedPrefillFallbackResult {
    bool applied = false;
    int64_t chunk = 0;
    int64_t own_mib = 0;
    int64_t slots = 0;
};

struct HeadToHostFallbackResult {
    int64_t slots = 0;
    bool reserve_adapted = false;
};

struct ZeroSlotFallbackResult {
    bool admitted = false;
    int64_t chunk = 0;
    int64_t own_mib = 0;
};

/// Initial auto-cache sizing from the live AutoCacheBudget state.
inline int64_t plan_initial_slots(AutoCacheBudget& b, int64_t free_b, int64_t blob,
                                  int64_t min_slots, int64_t profile_limit = 0) noexcept {
    const AutoCacheSlots s = auto_cache_slots(free_b, b.reserve_bytes(), blob, min_slots, b.late_mib);
    b.late_priced = s.late_priced;
    int64_t slots = s.slots;
    if (profile_limit > 0 && slots > profile_limit) slots = profile_limit;
    return slots > 0 ? slots : 0;
}

/// Fallback 1: tighter prompt-path loan (keeps kTightKeepSlots instead of 128), recomputed with live late_mib.
inline int64_t plan_tight_loan_fallback(AutoCacheBudget& b, int64_t free_b, int64_t blob,
                                        int64_t tight_min_slots, int64_t profile_limit = 0) noexcept {
    return plan_initial_slots(b, free_b, blob, tight_min_slots, profile_limit);
}

/// Fallback 2: shrink vram_reserve_mib down to at most reserve_floor_mib while subtracting late_mib.
inline ReserveFallbackResult plan_reserve_fallback(AutoCacheBudget& b, int64_t free_b, int64_t blob,
                                                   int64_t min_slots, int64_t profile_limit = 0) noexcept {
    ReserveFallbackResult res;
    if (blob <= 0 || b.vram_reserve_mib <= b.reserve_floor_mib) return res;
    const int64_t late_mib = b.late_mib > 0 ? b.late_mib : 0;
    const int64_t avail_b = free_b - b.mtp_bind_b - b.pipe_first_b - min_slots * blob - (late_mib << 20);
    if (avail_b < 0) return res;
    const int64_t fit_mib = (avail_b >> 20) - b.prefill_mib;
    if (fit_mib < b.reserve_floor_mib) return res;
    const int64_t r = std::min<int64_t>(fit_mib, b.vram_reserve_mib);
    int64_t s2 = (free_b - (((r + b.prefill_mib + late_mib) << 20) + b.mtp_bind_b + b.pipe_first_b)) / blob;
    if (profile_limit > 0 && s2 > profile_limit) s2 = profile_limit;
    if (s2 < 0) s2 = 0;
    b.vram_reserve_mib = r;
    b.late_priced = (late_mib > 0);
    res.applied = true;
    res.new_reserve_mib = r;
    res.slots = s2;
    return res;
}

/// Fallback 3: owned small prefill buffers (1024/512/256 tokens). Updates prefill_mib and keeps
/// vram_reserve_mib at max(kSpillFloorMib, reserve_floor_mib) without folding pick_own or pick_late into it.
inline OwnedPrefillFallbackResult plan_owned_prefill_fallback(AutoCacheBudget& b, int64_t free_b, int64_t blob,
                                                              int64_t profile_limit,
                                                              const OwnedPrefillCandidate* candidates,
                                                              size_t n_candidates) noexcept {
    OwnedPrefillFallbackResult res;
    if (blob <= 0 || candidates == nullptr || n_candidates == 0) return res;
    const int64_t floor_mib = std::max<int64_t>(kSpillFloorMib, b.reserve_floor_mib);
    const int64_t late_mib = b.late_mib > 0 ? b.late_mib : 0;
    int64_t pick_chunk = 0, pick_slots = 0, pick_own = 0;
    for (size_t i = 0; i < n_candidates; ++i) {
        const int64_t c = candidates[i].chunk;
        const int64_t own = candidates[i].own_mib;
        const int64_t room = free_b - b.mtp_bind_b - b.pipe_first_b - ((own + late_mib + floor_mib) << 20);
        int64_t s = room > 0 ? room / blob : 0;
        if (profile_limit > 0 && s > profile_limit) s = profile_limit;
        if (s >= 64 || (s >= 1 && pick_slots < 64)) {
            pick_chunk = c;
            pick_slots = s;
            pick_own = own;
        }
        if (s >= 64) break;
    }
    if (pick_slots >= 1) {
        b.prefill_mib = pick_own;
        b.vram_reserve_mib = floor_mib;
        b.late_priced = (late_mib > 0);
        res.applied = true;
        res.chunk = pick_chunk;
        res.own_mib = pick_own;
        res.slots = pick_slots;
    }
    return res;
}

/// Fallback 4: recompute cache capacity from live AutoCacheBudget after moving output head to host.
inline HeadToHostFallbackResult plan_head_to_host_fallback(AutoCacheBudget& b, int64_t free_b, int64_t blob,
                                                           int64_t min_slots, int64_t profile_limit = 0) noexcept {
    HeadToHostFallbackResult res;
    int64_t s4 = plan_initial_slots(b, free_b, blob, min_slots, profile_limit);
    if (s4 < min_slots) {
        const ReserveFallbackResult rf = plan_reserve_fallback(b, free_b, blob, min_slots, profile_limit);
        if (rf.applied) {
            s4 = rf.slots;
            res.reserve_adapted = true;
        }
    }
    res.slots = s4 > 0 ? s4 : 0;
    return res;
}

/// Minimum free VRAM (bytes) required to admit a 0-slot owned prefill chunk.
inline int64_t zero_slot_need_bytes(const AutoCacheBudget& b, int64_t own_mib) noexcept {
    const int64_t late_mib = b.late_mib > 0 ? b.late_mib : 0;
    const int64_t wddm_floor_b = b.wddm_discrete ? (b.reserve_floor_mib << 20) : 0;
    return ((own_mib + kZeroSlotHeadroomMib + late_mib) << 20) + b.mtp_bind_b + b.pipe_first_b + wddm_floor_b;
}

/// Fallback 5: 0-slot mode admission check (512/256/128-token owned prefill chunks).
inline ZeroSlotFallbackResult plan_zero_slot_fallback(AutoCacheBudget& b, int64_t free_b,
                                                      const OwnedPrefillCandidate* candidates,
                                                      size_t n_candidates) noexcept {
    ZeroSlotFallbackResult res;
    if (candidates == nullptr || n_candidates == 0) return res;
    for (size_t i = 0; i < n_candidates; ++i) {
        const int64_t c = candidates[i].chunk;
        const int64_t own = candidates[i].own_mib;
        if (zero_slot_need_bytes(b, own) <= free_b) {
            res.admitted = true;
            res.chunk = c;
            res.own_mib = own;
            b.prefill_mib = own;
            b.late_priced = (b.late_mib > 0);
            break;
        }
    }
    return res;
}

}  // namespace strata::core
