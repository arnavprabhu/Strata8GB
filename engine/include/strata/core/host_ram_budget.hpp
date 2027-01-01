// include/strata/core/host_ram_budget.hpp - unified host-memory admission planner,
// elastic pin retry shrink math, and sector-aligned SSD ring helpers.
//
// Header-only and free of CUDA / HIP headers so CPU-only test runners compile and execute it
// without a GPU (unit test: engine/tests/core/host_ram_budget_test.cpp).
#pragma once

#include "strata/core/conversation_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::core {

struct HostRamPlan {
    uint64_t budget_bytes = 0;           // remaining bytes available for the target allocation (0 if none or unlimited)
    bool unlimited = false;              // true only when --ram-budget-mib 0 or host memory could not be determined
    uint64_t effective_avail_bytes = 0;  // available host RAM after cgroup / commit clamping
    uint64_t reserve_bytes = 0;          // OS headroom reserved by --ram-reserve-mib
    uint64_t already_pinned_bytes = 0;   // already-pinned host bytes deducted (e.g. embed_tokens, experts)
};

struct PleRamRoom {
    uint64_t cap_bytes = 0;    // total host RAM budget before subtracting pinned experts + embeddings
    uint64_t room_bytes = 0;   // remaining bytes after subtracting pinned experts + embeddings
};

/// Effective available host memory from a HostMemoryReading:
/// clamps `reading.available` by `reading.commit` (Windows commit ceiling) and `reading.cgroup_limit`
/// (tightest finite hard cgroup/operator limit) whenever those fields are finite (~0 = unreported/none).
constexpr uint64_t effective_host_available_bytes(const HostMemoryReading& reading) noexcept {
    uint64_t avail = reading.available;
    if (reading.commit != ~uint64_t{0} && reading.commit < avail) avail = reading.commit;
    if (reading.cgroup_limit != ~uint64_t{0} && reading.cgroup_limit < avail) avail = reading.cgroup_limit;
    return avail;
}

/// Computes the host RAM pinning budget for offloaded experts.
/// - `explicit_budget_mib == 0`: explicit unlimited override (`unlimited = true`).
/// - `explicit_budget_mib > 0`: explicit user cap in MiB, preserved as requested.
/// - `explicit_budget_mib < 0`: automatic budget from `reading` (when `reading_valid`) or `fallback_phys_bytes`,
///   minus `reserve_mib` and `already_pinned_bytes` (clamped at 0; never wraps).
inline HostRamPlan plan_host_ram_budget(const HostMemoryReading& reading,
                                        bool reading_valid,
                                        uint64_t fallback_phys_bytes,
                                        int64_t explicit_budget_mib,
                                        uint64_t reserve_mib,
                                        uint64_t already_pinned_bytes) noexcept {
    HostRamPlan plan;
    plan.reserve_bytes = reserve_mib << 20;
    plan.already_pinned_bytes = already_pinned_bytes;
    if (explicit_budget_mib == 0) {
        plan.unlimited = true;
        return plan;
    }
    if (explicit_budget_mib > 0) {
        plan.budget_bytes = static_cast<uint64_t>(explicit_budget_mib) << 20;
        plan.effective_avail_bytes = plan.budget_bytes;
        return plan;
    }
    const uint64_t avail = reading_valid ? effective_host_available_bytes(reading) : fallback_phys_bytes;
    plan.effective_avail_bytes = avail;
    if (!reading_valid && avail == 0) {
        plan.unlimited = true;
        return plan;
    }
    const uint64_t deduct = (plan.reserve_bytes > ~uint64_t{0} - already_pinned_bytes)
                                ? ~uint64_t{0}
                                : (plan.reserve_bytes + already_pinned_bytes);
    plan.budget_bytes = avail > deduct ? (avail - deduct) : 0;
    return plan;
}

/// Maps a HostRamPlan to an elastic ram_budget_bytes argument (where 0 means unlimited).
/// When the plan is bounded with 0 bytes remaining, returns 1 byte so elastic initialization
/// enforces the cap and spills overflow experts to SSD instead of treating 0 as unlimited.
constexpr uint64_t elastic_budget_arg(const HostRamPlan& plan) noexcept {
    if (plan.unlimited) return 0;
    return plan.budget_bytes > 0 ? plan.budget_bytes : 1ull;
}

/// Maps a HostRamPlan to a non-elastic host_ram_budget (where ~0ull means unlimited).
constexpr uint64_t non_elastic_budget_arg(const HostRamPlan& plan) noexcept {
    return plan.unlimited ? ~uint64_t{0} : plan.budget_bytes;
}

/// Computes the PLE table RAM cap and remaining room after deducting `already_pinned_bytes`
/// (pinned experts + evicted segments + ring + pinned embed_tokens).
inline PleRamRoom plan_ple_ram_room(const HostMemoryReading& reading,
                                    bool reading_valid,
                                    uint64_t fallback_phys_bytes,
                                    int64_t explicit_budget_mib,
                                    uint64_t reserve_mib,
                                    uint64_t already_pinned_bytes) noexcept {
    PleRamRoom out;
    if (explicit_budget_mib > 0) {
        out.cap_bytes = static_cast<uint64_t>(explicit_budget_mib) << 20;
    } else {
        const HostRamPlan gross = plan_host_ram_budget(
            reading, reading_valid, fallback_phys_bytes, /*explicit_budget_mib=*/-1, reserve_mib,
            /*already_pinned_bytes=*/0);
        out.cap_bytes = gross.unlimited ? 0 : gross.budget_bytes;
    }
    out.room_bytes = out.cap_bytes > already_pinned_bytes ? (out.cap_bytes - already_pinned_bytes) : 0;
    return out;
}

/// Gate for non-elastic host expert loading before calling hipHostMalloc / cudaHostAlloc.
inline bool check_non_elastic_host_budget(uint64_t host_bytes, uint64_t host_ram_budget, std::string& err) {
    if (host_bytes == 0 || host_ram_budget == ~uint64_t{0} || host_bytes <= host_ram_budget) {
        return true;
    }
    const uint64_t need_mib = (host_bytes + (1ull << 20) - 1) >> 20;
    const uint64_t budget_mib = host_ram_budget >> 20;
    err = "overflow experts require " + std::to_string(need_mib) +
          " MiB of pinned host RAM, exceeding the host RAM budget of " + std::to_string(budget_mib) +
          " MiB; enable --elastic on for SSD spillover or raise --ram-budget-mib";
    return false;
}

/// Computes the next retry RAM budget after pinning `held` bytes failed.
/// Returns 0 when `held` is below the 256 MiB floor (caller aborts).
/// Otherwise shrinks by 15% (held / 6) or at least 512 MiB, capping the step at
/// held / 2 so values in [256 MiB, 512 MiB] neither underflow uint64_t nor wrap
/// to 0 (which elastic init treats as unlimited RAM).
inline uint64_t elastic_retry_budget(uint64_t held) noexcept {
    if (held < (256ull << 20)) return 0;
    const uint64_t step = std::max<uint64_t>(held / 6, std::min<uint64_t>(512ull << 20, held / 2));
    return held - step;
}

/// Sums pinned host memory held by elastic experts: arena, ring, and all active evicted segments.
template <class SpanRange>
inline uint64_t sum_pinned_bytes(uint64_t arena_bytes, uint64_t ring_bytes, const SpanRange& evict_spans) noexcept {
    uint64_t total = arena_bytes + ring_bytes;
    for (const auto& sp : evict_spans) {
        if (sp.ptr != nullptr && sp.hi > sp.lo) {
            total += (sp.hi - sp.lo);
        }
    }
    return total;
}

/// Sector alignment floor (>= 4096 bytes) for O_DIRECT / FILE_FLAG_NO_BUFFERING ring I/O.
constexpr uint32_t effective_sector_alignment(uint32_t reported_alignment) noexcept {
    return reported_alignment > 4096u ? reported_alignment : 4096u;
}

/// Rounds `max_body_bytes` up to a multiple of `effective_sector_alignment(sector_align)`.
constexpr uint64_t align_slab_stride(uint64_t max_body_bytes, uint32_t sector_align) noexcept {
    const uint64_t a = effective_sector_alignment(sector_align);
    return ((max_body_bytes + a - 1) / a) * a;
}

/// Allocation size for `slots` ring entries of `stride` bytes plus padding so the base pointer
/// can always be aligned up to `effective_sector_alignment(sector_align)`.
constexpr size_t ring_alloc_size(size_t stride, size_t slots, uint32_t sector_align) noexcept {
    const size_t a = static_cast<size_t>(effective_sector_alignment(sector_align));
    return stride * slots + (a - 1);
}

/// Aligns a raw host allocation address up to `effective_sector_alignment(sector_align)`.
constexpr uintptr_t align_ring_ptr(uintptr_t raw_addr, uint32_t sector_align) noexcept {
    const uintptr_t a = static_cast<uintptr_t>(effective_sector_alignment(sector_align));
    return ((raw_addr + a - 1) / a) * a;
}

}  // namespace strata::core
