// include/strata/core/mtp_kv_policy.hpp - Pure CPU-only MTP drafter KV ring sizing, clamping, and fallback policy.
//
// Centralizes the MTP drafter's KV mode, ring cell count, effective attention window, and host-pin fallback
// guardrails so `src/core/mtp.cpp` and `include/strata/core/kv_budget.hpp` share a single source of truth with
// zero CUDA dependencies.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

inline constexpr int64_t kMtpDefaultPageSize = 4;
inline constexpr uint64_t kMtpFallbackReserveBytes = 64ULL << 20;  // 64 MiB VRAM headroom floor

/// Extra cells a speculative verify/draft round writes ahead of its queries in the MTP ring buffer.
inline constexpr int64_t mtp_ring_overhead_cells(int max_t) {
    return 4 * static_cast<int64_t>(max_t > 0 ? max_t : 0) + 64;
}

/// Deterministic KV allocation plan for `MtpDrafter::load`.
struct MtpKvPlan {
    int mode = 0;                     // 0 = fully resident in VRAM, 2 = ring over pinned host (never Mode 1)
    int64_t pages = 0;                // total logical pages = ceil(max_cells / page_size)
    int64_t slots = 0;                // VRAM ring pages (<= kv_resident / page_size when mode == 2)
    int64_t ring_cells = -1;          // passed to qsa_state_bytes/init: > 0 for Mode 2 ring, -1 for Mode 0 (never 0)
    int64_t effective_window = 0;     // value for MtpDrafter::window_ (0 = full context in Mode 0)
    bool clamped = false;             // true when kv_resident capped the requested window/ring
    bool window_zero_clamped = false; // true when --mtp-window 0 was routed to clamped Mode 2 under kv_resident > 0
    bool allow_vram_fallback = true;  // false whenever kv_resident > 0 (blocks ring = -1 on host-pin failure)
};

/// Computes the MTP drafter's KV plan from sequence capacity, requested `--mtp-window`, round width `max_t`,
/// and `--kv-resident`.
///
/// Guardrails enforced:
/// - Whenever `kv_resident > 0`, ring pages never exceed `kv_resident / page_size` (Mode 2) or `total_pages` (Mode 0).
/// - `--mtp-window 0` under `kv_resident > 0` is routed to clamped Mode 2 instead of Mode 1 (dense MTP attention does
///   not call `qsa_kv_resolve`, so Mode 1 would leave all pages unmapped and silently output zero attention).
/// - `ring_cells` is always non-zero (`> 0` for Mode 2, `-1` for Mode 0) so `kv_plan` skips allocating 32 MiB of
///   unused `idx_pooled` rows (`pooled_rows = 2`) for every MTP drafter state.
/// - `allow_vram_fallback` is disabled whenever `kv_resident > 0` to prevent silent ~264-296 MiB VRAM fallback.
inline MtpKvPlan compute_mtp_kv_plan(int64_t max_cells,
                                     int64_t mtp_window,
                                     int max_t,
                                     int64_t kv_resident,
                                     int64_t page_size = kMtpDefaultPageSize) {
    MtpKvPlan plan;
    const int64_t ps = std::max<int64_t>(1, page_size);
    const int64_t cells = std::max<int64_t>(0, max_cells);
    const int64_t total_pages = cells > 0 ? (cells + ps - 1) / ps : 0;
    const int64_t overhead = mtp_ring_overhead_cells(max_t);

    plan.pages = total_pages;
    plan.slots = total_pages;
    plan.ring_cells = -1;

    if (kv_resident <= 0) {
        plan.mode = 0;
        plan.effective_window = (mtp_window > 0 && mtp_window < cells) ? mtp_window : 0;
        plan.allow_vram_fallback = true;
        return plan;
    }

    plan.allow_vram_fallback = false;
    const int64_t cap_pages = std::max<int64_t>(1, kv_resident / ps);
    const int64_t cap_cells = cap_pages * ps;
    const int64_t max_window_for_cap = std::max<int64_t>(1, cap_cells - overhead);

    if (mtp_window <= 0 || mtp_window >= cells) {
        if (cap_pages < total_pages) {
            plan.mode = 2;
            plan.slots = cap_pages;
            plan.ring_cells = cap_cells;
            plan.effective_window = max_window_for_cap;
            plan.clamped = true;
            plan.window_zero_clamped = (mtp_window <= 0);
        } else {
            plan.mode = 0;
            plan.slots = total_pages;
            plan.ring_cells = -1;
            plan.effective_window = 0;
        }
        return plan;
    }

    const int64_t desired_ring_cells = mtp_window + overhead;
    const int64_t desired_pages = (desired_ring_cells + ps - 1) / ps;

    if (desired_pages > cap_pages) {
        if (cap_pages < total_pages) {
            plan.mode = 2;
            plan.slots = cap_pages;
            plan.ring_cells = cap_cells;
            plan.effective_window = max_window_for_cap;
            plan.clamped = true;
        } else {
            plan.mode = 0;
            plan.slots = total_pages;
            plan.ring_cells = -1;
            plan.effective_window = mtp_window;
        }
        return plan;
    }

    if (desired_pages < total_pages) {
        plan.mode = 2;
        plan.slots = desired_pages;
        plan.ring_cells = desired_ring_cells;
        plan.effective_window = mtp_window;
    } else {
        plan.mode = 0;
        plan.slots = total_pages;
        plan.ring_cells = -1;
        plan.effective_window = mtp_window;
    }
    return plan;
}

/// Whether `MtpDrafter::load` may fall back to a fully VRAM-resident (`ring = -1`) state after host pinning fails.
/// Blocked whenever `kv_resident > 0` (`!plan.allow_vram_fallback`) or when `full_state_vram_bytes` would breach
/// free VRAM headroom (`free_vram_bytes - reserve_bytes`).
inline bool mtp_allow_vram_fallback(const MtpKvPlan& plan,
                                    uint64_t full_state_vram_bytes,
                                    uint64_t free_vram_bytes,
                                    uint64_t reserve_bytes = kMtpFallbackReserveBytes) {
    if (!plan.allow_vram_fallback) return false;
    if (free_vram_bytes <= reserve_bytes) return false;
    return full_state_vram_bytes <= (free_vram_bytes - reserve_bytes);
}

}  // namespace strata::core
