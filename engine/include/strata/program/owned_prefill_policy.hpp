// include/strata/program/owned_prefill_policy.hpp - shared owned-prefill chunk step-down and budget policy (header-only, no GPU).
//
// The auto-cache low-VRAM fallbacks (owned-prefill spill and 0-slot ExpertCache) price `bytes_needed_owned`; serve prices
// `bytes_needed`, the same count `Prefill::init` makes.  Each has the ladder and limits fork main 3736849f3 shipped: the
// spill fallback keeps its 100 MiB floor and 256-token minimum, the 0-slot fallback keeps its 96 MiB floor and 128-token
// minimum, and serve stops at 512 tokens with the margin picked once from the starting chunk and kept across every
// candidate step.  A caller may pass a policy per call; there is no environment switch for these rules.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace strata::program::owned_prefill {

/// Ordered chunk ladder the auto-cache fallbacks select from (largest to smallest).
inline constexpr std::array<int64_t, 9> kStepChunks = {6144, 4096, 3072, 2048, 1536, 1024, 512, 256, 128};

/// Serve-mode ladder: fork main 3736849f3's `kStepChunks`, which stopped at 512 tokens for both the arithmetic
/// step-down and the prompt-path init retries.
inline constexpr std::array<int64_t, 7> kServeStepChunks = {6144, 4096, 3072, 2048, 1536, 1024, 512};

/// Lowest serve-mode chunk in tokens; a failed 512-token init has no smaller retry.
inline constexpr int64_t kMinChunk = kServeStepChunks.back();

/// Serve-mode headroom (MiB) chosen once from the starting chunk and kept across every candidate step: a 512-token
/// starting chunk or less is the tight-card path, a larger one keeps the normal floor.  This is the rule fork main
/// ships; evaluating a fresh tier per candidate would let a step below 512 MiB use less headroom than the start did.
inline constexpr int64_t kServeHeadroomNormalMib = 512;
inline constexpr int64_t kServeHeadroomTightMib = 128;

inline constexpr int64_t serve_headroom_mib(int64_t start_chunk) noexcept {
    return start_chunk <= 512 ? kServeHeadroomTightMib : kServeHeadroomNormalMib;
}

/// Allocator margin (MiB) added to `bytes_needed_owned` when pricing owned prompt-path buffers in auto-cache fallbacks.
inline constexpr int64_t kOwnedBufferMarginMib = 64;

/// Floor (MiB) beside owned prompt-path buffers for the tight-card (0-slot ExpertCache) fallback.
inline constexpr int64_t kOwnedTightFloorMib = 96;

/// Owned prompt-path buffer size (MiB) priced by auto-cache fallbacks: `bytes_needed_owned` plus `margin_mib`.
/// Saturates at INT64_MAX instead of overflowing.
inline constexpr int64_t owned_buffer_mib(uint64_t owned_bytes, int64_t margin_mib = kOwnedBufferMarginMib) noexcept {
    const uint64_t mib = owned_bytes >> 20;
    if (margin_mib <= 0) return (int64_t) (mib > (uint64_t) std::numeric_limits<int64_t>::max()
                                               ? (uint64_t) std::numeric_limits<int64_t>::max()
                                               : mib);
    const uint64_t cap = (uint64_t) (std::numeric_limits<int64_t>::max() - margin_mib);
    return (int64_t) (mib > cap ? cap : mib) + margin_mib;
}

/// True when `need_bytes` (from `Prefill::bytes_needed` for serve) plus `headroom_mib` fits in `free_bytes`.
/// Overflow-safe: a need or headroom figure that cannot be represented never fits.
inline constexpr bool serve_stage_fits(uint64_t need_bytes, int64_t free_bytes, int64_t headroom_mib) noexcept {
    if (free_bytes <= 0 || headroom_mib < 0) return false;
    const uint64_t free_u = (uint64_t) free_bytes;
    if (need_bytes > free_u) return false;
    const uint64_t head_u = (uint64_t) headroom_mib;
    if (head_u > (std::numeric_limits<uint64_t>::max() >> 20)) return false;
    return (head_u << 20) <= free_u - need_bytes;
}

/// Next strictly smaller serve chunk below `current_chunk` in `kServeStepChunks`, or 0 at the 512-token floor.
inline constexpr int64_t next_step_down(int64_t current_chunk) noexcept {
    for (const int64_t c : kServeStepChunks) {
        if (c < current_chunk) return c;
    }
    return 0;
}

/// Largest serve chunk strictly smaller than `current_chunk` in `kServeStepChunks` for which `fits_fn(chunk)` is true,
/// or 0.  It never returns a chunk below 512 tokens.
template <typename FitsFn>
inline int64_t select_step_down_chunk(int64_t current_chunk, FitsFn&& fits_fn) {
    for (const int64_t c : kServeStepChunks) {
        if (c < current_chunk && fits_fn(c)) return c;
    }
    return 0;
}

/// Auto-cache owned-prefill spill fallback policy.  The defaults are fork main's: candidates 1024, 512 and 256 tokens,
/// a 100 MiB floor beside the late allocations, and a target of 64 cache slots.
inline constexpr int64_t kSpillMaxChunk = 1024;
inline constexpr int64_t kSpillMinChunk = 256;
inline constexpr int64_t kSpillTargetSlots = 64;
inline constexpr int64_t kSpillFloorMib = 100;

struct SpillPolicy {
    int64_t max_chunk = kSpillMaxChunk;
    int64_t min_chunk = kSpillMinChunk;
    int64_t target_slots = kSpillTargetSlots;
    int64_t floor_mib = kSpillFloorMib;
    int64_t buffer_margin_mib = kOwnedBufferMarginMib;
};

/// Result of auto-cache owned-prefill spill fallback (`select_spill_fallback`).
struct SpillPick {
    int64_t chunk = 0;
    int64_t slots = 0;
    int64_t own_mib = 0;
    int64_t late_mib = 0;
    int64_t floor_mib = kSpillFloorMib;
};

namespace detail {

/// `a + b + c` in MiB, refusing a sum that does not fit in int64 (all three must be non-negative).
inline constexpr bool add_mib(int64_t a, int64_t b, int64_t c, int64_t& out) noexcept {
    if (a < 0 || b < 0 || c < 0) return false;
    if (a > std::numeric_limits<int64_t>::max() - b) return false;
    const int64_t ab = a + b;
    if (ab > std::numeric_limits<int64_t>::max() - c) return false;
    out = ab + c;
    return true;
}

/// `mib << 20`, refusing a value that does not fit in int64.
inline constexpr bool mib_to_bytes(int64_t mib, int64_t& out) noexcept {
    if (mib < 0 || mib > (std::numeric_limits<int64_t>::max() >> 20)) return false;
    out = mib << 20;
    return true;
}

}  // namespace detail

/// Auto-cache low-VRAM spill fallback: walks `kStepChunks` from `policy.max_chunk` down to `policy.min_chunk`, pricing
/// each candidate with `owned_buffer_mib(owned_bytes_fn(chunk))`, `late_mib`, and `policy.floor_mib`.
/// Selects the largest candidate that leaves at least `policy.target_slots` cache slots, or otherwise the
/// smallest candidate that leaves at least 1 slot (fork main's loop).
template <typename OwnedBytesFn>
inline SpillPick select_spill_fallback(int64_t free_bytes, int64_t extra_reserved_bytes, int64_t blob_bytes,
                                       int64_t max_slots, int64_t late_mib, OwnedBytesFn&& owned_bytes_fn,
                                       SpillPolicy policy = {}) {
    SpillPick pick;
    pick.floor_mib = policy.floor_mib;
    if (free_bytes <= 0 || extra_reserved_bytes < 0 || blob_bytes <= 0 || max_slots <= 0 || late_mib < 0 ||
        policy.max_chunk < policy.min_chunk || policy.target_slots <= 0 || policy.floor_mib < 0 ||
        policy.buffer_margin_mib < 0)
        return pick;
    const int64_t avail = free_bytes - extra_reserved_bytes;   // free_bytes > 0 and extra >= 0: no overflow
    if (avail <= 0) return pick;
    for (const int64_t c : kStepChunks) {
        if (c > policy.max_chunk || c < policy.min_chunk) continue;
        const int64_t own = owned_buffer_mib(owned_bytes_fn(c), policy.buffer_margin_mib);
        int64_t priced_mib = 0;
        int64_t priced_bytes = 0;
        if (!detail::add_mib(own, late_mib, policy.floor_mib, priced_mib) ||
            !detail::mib_to_bytes(priced_mib, priced_bytes) || priced_bytes >= avail)
            continue;   // no room for even one slot at this candidate
        const int64_t room = avail - priced_bytes;
        const int64_t s = std::min<int64_t>(room / blob_bytes, max_slots);
        if (s >= policy.target_slots || (s >= 1 && pick.slots < policy.target_slots)) {
            pick.chunk = c;
            pick.slots = s;
            pick.own_mib = own;
            pick.late_mib = late_mib;
            pick.floor_mib = policy.floor_mib;
        }
        if (s >= policy.target_slots) break;
    }
    return pick;
}

/// 0-slot ExpertCache fallback policy.  The defaults are fork main's: candidates 512, 256 and 128 tokens with a 96 MiB
/// floor beside the owned buffers.
inline constexpr int64_t kZeroSlotMaxChunk = 512;
inline constexpr int64_t kZeroSlotMinChunk = 128;
inline constexpr int64_t kZeroSlotFloorMib = kOwnedTightFloorMib;

struct ZeroSlotPolicy {
    int64_t max_chunk = kZeroSlotMaxChunk;
    int64_t min_chunk = kZeroSlotMinChunk;
    int64_t floor_mib = kZeroSlotFloorMib;
    int64_t buffer_margin_mib = kOwnedBufferMarginMib;
};

/// Result of 0-slot ExpertCache fallback (`select_zero_slot_fallback`).
struct ZeroSlotPick {
    int64_t chunk = 0;
    int64_t own_mib = 0;
    int64_t floor_mib = kZeroSlotFloorMib;
};

/// 0-slot ExpertCache fallback (`k_floor = 0`): walks `kStepChunks` from `policy.max_chunk` down to
/// `policy.min_chunk`, picking the largest chunk whose `owned_buffer_mib(owned_bytes_fn(chunk)) + policy.floor_mib`
/// fits within `free_bytes` (fork main's 96 MiB rule).
template <typename OwnedBytesFn>
inline ZeroSlotPick select_zero_slot_fallback(int64_t free_bytes, OwnedBytesFn&& owned_bytes_fn,
                                              ZeroSlotPolicy policy = {}) {
    ZeroSlotPick pick;
    pick.floor_mib = policy.floor_mib;
    if (free_bytes <= 0 || policy.floor_mib < 0 || policy.buffer_margin_mib < 0 ||
        policy.min_chunk > policy.max_chunk)
        return pick;
    const int64_t free_mib = free_bytes >> 20;
    if (policy.floor_mib > free_mib) return pick;
    for (const int64_t c : kStepChunks) {
        if (c > policy.max_chunk || c < policy.min_chunk) continue;
        const int64_t own = owned_buffer_mib(owned_bytes_fn(c), policy.buffer_margin_mib);
        if (own <= free_mib - policy.floor_mib) {
            pick.chunk = c;
            pick.own_mib = own;
            pick.floor_mib = policy.floor_mib;
            break;
        }
    }
    return pick;
}

}  // namespace strata::program::owned_prefill
