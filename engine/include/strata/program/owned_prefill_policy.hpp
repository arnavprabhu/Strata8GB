// include/strata/program/owned_prefill_policy.hpp - shared owned-prefill chunk step-down and budget policy (header-only, no GPU).
//
// Both the auto-cache low-VRAM fallbacks (owned-prefill spill and 0-slot ExpertCache) and serve-mode owned prompt-path
// sizing/retry share one ordered chunk ladder, one per-candidate headroom rule, and owned-buffer accounting
// (Prefill::bytes_needed_owned) so tight 8 GB and low-VRAM GPUs can step cleanly down to 256-token and 128-token chunks.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace strata::program::owned_prefill {

/// Ordered chunk ladder for owned-prefill step-down and fallback selection (largest to smallest).
inline constexpr std::array<int64_t, 9> kStepChunks = {6144, 4096, 3072, 2048, 1536, 1024, 512, 256, 128};

/// Lowest supported owned-prefill chunk size in tokens.
inline constexpr int64_t kMinChunk = kStepChunks.back();

/// Required free-VRAM headroom (MiB) beside owned prompt-path buffers, per candidate chunk size.
inline constexpr int64_t kHeadroomNormalMib = 512;   // > 512 tokens
inline constexpr int64_t kHeadroom512Mib    = 128;   // (256, 512] tokens
inline constexpr int64_t kHeadroomTightMib  = 96;    // <= 256 tokens (aligned tight-card floor)

/// Allocator margin (MiB) added to `bytes_needed_owned` when pricing owned prompt-path buffers in auto-cache fallbacks.
inline constexpr int64_t kOwnedBufferMarginMib = 64;

/// Default maximum chunk and slot target for auto-cache owned-prefill spill fallback.
inline constexpr int64_t kSpillMaxChunk    = 1024;
inline constexpr int64_t kSpillTargetSlots = 64;

/// Default maximum chunk for 0-slot ExpertCache (k_floor = 0) fallback.
inline constexpr int64_t kZeroSlotMaxChunk = 512;

/// Required free-VRAM headroom (MiB) for a candidate chunk size.
/// Evaluated per candidate so stepping down from >512 to 512/256/128 unlocks the tight-card headroom.
inline constexpr int64_t headroom_mib(int64_t chunk) noexcept {
    if (chunk > 512) return kHeadroomNormalMib;
    if (chunk > 256) return kHeadroom512Mib;
    return kHeadroomTightMib;
}

/// Required free-VRAM headroom in bytes for a candidate chunk size.
inline constexpr int64_t headroom_bytes(int64_t chunk) noexcept {
    return headroom_mib(chunk) << 20;
}

/// Owned prompt-path buffer size (MiB) priced by auto-cache fallbacks: `bytes_needed_owned` plus allocator margin.
inline constexpr int64_t owned_buffer_mib(uint64_t owned_bytes) noexcept {
    return (int64_t) (owned_bytes >> 20) + kOwnedBufferMarginMib;
}

/// True when `owned_bytes` (from `Prefill::bytes_needed_owned`) plus `headroom_bytes(chunk)` fits in `free_bytes`.
inline constexpr bool owned_stage_fits(int64_t chunk, uint64_t owned_bytes, int64_t free_bytes) noexcept {
    if (free_bytes <= 0) return false;
    const uint64_t free_u = (uint64_t) free_bytes;
    const uint64_t head_u = (uint64_t) headroom_bytes(chunk);
    return owned_bytes <= free_u && head_u <= free_u - owned_bytes;
}

/// Next strictly smaller chunk below `current_chunk` in `kStepChunks`, or 0 if no smaller candidate exists.
inline constexpr int64_t next_step_down(int64_t current_chunk) noexcept {
    for (const int64_t c : kStepChunks) {
        if (c < current_chunk) return c;
    }
    return 0;
}

/// Largest chunk strictly smaller than `current_chunk` in `kStepChunks` for which `fits_fn(chunk)` returns true, or 0.
template <typename FitsFn>
inline int64_t select_step_down_chunk(int64_t current_chunk, FitsFn&& fits_fn) {
    for (const int64_t c : kStepChunks) {
        if (c < current_chunk && fits_fn(c)) return c;
    }
    return 0;
}

/// Result of auto-cache owned-prefill spill fallback (`select_spill_fallback`).
struct SpillPick {
    int64_t chunk = 0;
    int64_t slots = 0;
    int64_t own_mib = 0;
    int64_t late_mib = 0;
    int64_t floor_mib = kHeadroomTightMib;
};

/// Auto-cache low-VRAM spill fallback: walks `kStepChunks` from `max_chunk` (default 1024) down to `kMinChunk` (128),
/// pricing each candidate with `owned_buffer_mib(owned_bytes_fn(chunk))`, `late_mib`, and `kHeadroomTightMib`.
/// Selects the largest candidate that leaves at least `target_slots` (default 64) cache slots, or otherwise the
/// smallest candidate that leaves at least 1 slot.
template <typename OwnedBytesFn>
inline SpillPick select_spill_fallback(int64_t free_bytes, int64_t extra_reserved_bytes, int64_t blob_bytes,
                                       int64_t max_slots, int64_t late_mib, OwnedBytesFn&& owned_bytes_fn,
                                       int64_t max_chunk = kSpillMaxChunk, int64_t target_slots = kSpillTargetSlots) {
    SpillPick pick;
    pick.floor_mib = kHeadroomTightMib;
    if (free_bytes <= 0 || blob_bytes <= 0 || max_slots <= 0) return pick;
    for (const int64_t c : kStepChunks) {
        if (c > max_chunk) continue;
        const int64_t own = owned_buffer_mib(owned_bytes_fn(c));
        const int64_t room = free_bytes - extra_reserved_bytes - ((own + late_mib + kHeadroomTightMib) << 20);
        const int64_t s = room > 0 ? std::min<int64_t>(room / blob_bytes, max_slots) : 0;
        if (s >= target_slots || (s >= 1 && pick.slots < target_slots)) {
            pick.chunk = c;
            pick.slots = s;
            pick.own_mib = own;
            pick.late_mib = late_mib;
            pick.floor_mib = kHeadroomTightMib;
        }
        if (s >= target_slots) break;
    }
    return pick;
}

/// Result of 0-slot ExpertCache fallback (`select_zero_slot_fallback`).
struct ZeroSlotPick {
    int64_t chunk = 0;
    int64_t own_mib = 0;
    int64_t floor_mib = kHeadroomTightMib;
};

/// 0-slot ExpertCache fallback (`k_floor = 0`): walks `kStepChunks` from `max_chunk` (default 512) down to
/// `kMinChunk` (128), picking the largest chunk whose `owned_buffer_mib(owned_bytes_fn(chunk)) + kHeadroomTightMib`
/// fits within `free_bytes`.
template <typename OwnedBytesFn>
inline ZeroSlotPick select_zero_slot_fallback(int64_t free_bytes, OwnedBytesFn&& owned_bytes_fn,
                                              int64_t max_chunk = kZeroSlotMaxChunk) {
    ZeroSlotPick pick;
    pick.floor_mib = kHeadroomTightMib;
    if (free_bytes <= 0) return pick;
    for (const int64_t c : kStepChunks) {
        if (c > max_chunk) continue;
        const int64_t own = owned_buffer_mib(owned_bytes_fn(c));
        if (((own + kHeadroomTightMib) << 20) <= free_bytes) {
            pick.chunk = c;
            pick.own_mib = own;
            pick.floor_mib = kHeadroomTightMib;
            break;
        }
    }
    return pick;
}

}  // namespace strata::program::owned_prefill
