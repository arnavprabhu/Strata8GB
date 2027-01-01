// include/strata/core/vmm_reserve_guard.hpp - VRAM reserve floor planning and atomic
// multi-pool VMM chunk mapping with ownership-preserving rollback on top of strata/core/vmm.hpp.
// Header-only and free of CUDA / HIP headers (unit test: engine/tests/core/vmm_reserve_guard_test.cpp).
#pragma once

#include "strata/core/vmm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// Default minimum VRAM reserve floor (1 GiB) kept free when growing VMM pools from the driver.
constexpr uint64_t kDefaultVmmReserveFloorBytes = 1ull << 30;

/// Effective VRAM reserve floor: never drops below `min_floor_bytes` even if a smaller
/// custom reserve (or 0) was configured.
constexpr uint64_t effective_vmm_reserve_bytes(
    uint64_t configured_reserve_bytes,
    uint64_t min_floor_bytes = kDefaultVmmReserveFloorBytes) noexcept {
    return configured_reserve_bytes > min_floor_bytes ? configured_reserve_bytes : min_floor_bytes;
}

/// Split of newly needed VMM physical chunks between fresh driver allocations and
/// borrowed chunks from an elastic chunk source (e.g. expert cache).
struct VmmChunkSplit {
    int64_t from_driver = 0;
    int64_t from_source = 0;
    bool ok = false;
};

/// Plans how `need_chunks` physical VMM chunks should be acquired while keeping at least
/// `effective_vmm_reserve_bytes(reserve_bytes, min_floor_bytes)` of VRAM free.
/// - When `has_source` is false (driver-only mode): fails early (`ok = false`) if `mem_info_ok`
///   is false or free VRAM above the reserve floor cannot cover all `need_chunks`.
/// - When `has_source` is true (elastic source mode): allocates up to the available headroom
///   chunks from the driver (0 if `!mem_info_ok` or free VRAM <= floor) and borrows the rest
///   from the chunk source.
inline VmmChunkSplit plan_vmm_chunk_split(
    int64_t need_chunks,
    uint64_t free_vram_bytes,
    bool mem_info_ok,
    uint64_t reserve_bytes,
    uint64_t granularity,
    bool has_source,
    uint64_t min_floor_bytes = kDefaultVmmReserveFloorBytes) noexcept {
    VmmChunkSplit out;
    if (need_chunks <= 0) {
        out.ok = true;
        return out;
    }
    if (granularity == 0) {
        return out;
    }
    const uint64_t keep = effective_vmm_reserve_bytes(reserve_bytes, min_floor_bytes);
    int64_t driver_avail = 0;
    if (mem_info_ok && free_vram_bytes > keep) {
        driver_avail = static_cast<int64_t>((free_vram_bytes - keep) / granularity);
    }
    if (!has_source) {
        if (!mem_info_ok || driver_avail < need_chunks) {
            return out;
        }
        out.from_driver = need_chunks;
        out.from_source = 0;
        out.ok = true;
        return out;
    }
    out.from_driver = std::min(need_chunks, driver_avail);
    out.from_source = need_chunks - out.from_driver;
    out.ok = true;
    return out;
}

/// Target chunk range [lo, hi) within a VmmRange participating in an atomic multi-pool map.
struct VmmPoolSlice {
    VmmRange* range = nullptr;
    int64_t lo = 0;
    int64_t hi = 0;
};

/// Atomically maps `driver_chunks` followed by `source_chunks` onto unmapped slots across
/// all `slices` using `VmmRange::map_range_atomic`.
///
/// On any failure (invalid slice, handle shortage, `map_one` failure, or `set_access` failure):
///   1. Every slot newly mapped in earlier slices is unmapped (pre-existing slots remain intact).
///   2. Every handle in `driver_chunks` is freed via `vmm_chunk_free`.
///   3. Every handle in `source_chunks` is returned to `give_to_source(source_chunks)` (never freed
///      via `vmm_chunk_free`, and driver handles are never passed to `give_to_source`).
template <class GiveSourceFn>
inline bool map_vmm_pools_atomic(const std::vector<VmmPoolSlice>& slices,
                                 const std::vector<VmmChunk>& driver_chunks,
                                 const std::vector<VmmChunk>& source_chunks,
                                 GiveSourceFn&& give_to_source) {
    std::vector<VmmChunk> combined;
    combined.reserve(driver_chunks.size() + source_chunks.size());
    combined.insert(combined.end(), driver_chunks.begin(), driver_chunks.end());
    combined.insert(combined.end(), source_chunks.begin(), source_chunks.end());

    struct Applied {
        VmmRange* range = nullptr;
        std::vector<int64_t> slots;
    };
    std::vector<Applied> applied;
    applied.reserve(slices.size());

    auto rollback = [&] {
        for (auto it = applied.rbegin(); it != applied.rend(); ++it) {
            for (auto sit = it->slots.rbegin(); sit != it->slots.rend(); ++sit) {
                (void) it->range->unmap(*sit);
            }
        }
        for (const VmmChunk h : driver_chunks) {
            if (h != 0) vmm_chunk_free(h);
        }
        if (!source_chunks.empty()) {
            give_to_source(source_chunks);
        }
    };

    std::size_t cursor = 0;
    for (const auto& sl : slices) {
        if (sl.range == nullptr || sl.lo < 0 || sl.hi < sl.lo || sl.hi > sl.range->chunks()) {
            rollback();
            return false;
        }
        std::vector<int64_t> unmapped_slots;
        for (int64_t i = sl.lo; i < sl.hi; ++i) {
            if (!sl.range->mapped(i)) {
                unmapped_slots.push_back(i);
            }
        }
        const std::size_t need = unmapped_slots.size();
        if (need == 0) continue;
        if (cursor + need > combined.size()) {
            rollback();
            return false;
        }
        if (!sl.range->map_range_atomic(sl.lo, sl.hi, combined.data() + cursor, need)) {
            rollback();
            return false;
        }
        cursor += need;
        applied.push_back(Applied{sl.range, std::move(unmapped_slots)});
    }
    return true;
}

}  // namespace strata::core
