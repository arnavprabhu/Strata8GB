// include/strata/ling32/ling32_kv_grow.hpp - pre-flight headroom admission and atomic rollback for Ling-3.2-Air lazy MLA latent KV growth.
// CPU only, no CUDA dependency (directly used by ling32_engine.cu and tested by CPU-only unit tests).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::ling32 {

// Peak extra device bytes needed while growing MLA latent caches from their current capacities `kv_cap_l` to `ncap`:
// total net growth across all growing MLA layers plus one layer of double-buffering peak (the largest old layer buffer
// held while its replacement is allocated/copied), matching strata::core::ink_kv_grow_peak_bytes.
inline size_t kv_grow_peak_bytes(const std::vector<void*>& cache, const std::vector<int>& kv_cap_l, int ncap, size_t row_bytes) {
    if (ncap <= 0 || row_bytes == 0) return 0;
    const size_t new_b = static_cast<size_t>(ncap) * row_bytes;
    size_t net = 0;
    size_t max_old = 0;
    const size_t n = std::min(cache.size(), kv_cap_l.size());
    for (size_t il = 0; il < n; ++il) {
        if (!cache[il] || kv_cap_l[il] >= ncap) continue;
        const size_t old_b = static_cast<size_t>(std::max(0, kv_cap_l[il])) * row_bytes;
        if (new_b > old_b) net += (new_b - old_b);
        max_old = std::max(max_old, old_b);
    }
    return net + max_old;
}

// Overflow-safe check: does `vfree` hold `peak_bytes` while keeping at least `floor_bytes` free?
inline bool kv_grow_fits(size_t vfree, size_t floor_bytes, size_t peak_bytes) {
    return vfree >= peak_bytes && (vfree - peak_bytes) >= floor_bytes;
}

// Overflow-safe shortfall to bring `vfree` up to `need_bytes + floor_bytes` (0 if already satisfied).
inline size_t kv_grow_shortfall(size_t vfree, size_t floor_bytes, size_t need_bytes) {
    if (kv_grow_fits(vfree, floor_bytes, need_bytes)) return 0;
    if (vfree >= need_bytes) return floor_bytes - (vfree - need_bytes);
    const size_t diff = need_bytes - vfree;
    const size_t max_sz = ~static_cast<size_t>(0);
    return (diff > max_sz - floor_bytes) ? max_sz : (diff + floor_bytes);
}

// Atomic staged KV growth across all MLA layers:
//   1. Computes peak_bytes = net growth + 1 layer double-buffering peak and requests upfront pool releases to stay above floor_bytes.
//   2. Rejects up front if free VRAM still cannot satisfy peak_bytes + floor_bytes (restoring any released pool chunks).
//   3. Stages all new layer buffers in `staged[il]` before freeing or mutating any existing `cache[il]`.
//   4. On any layer allocation failure, frees all staged buffers, leaves `cache`, `kv_cap_l`, and `kv_cap` untouched,
//      and calls `regrow_fn(released_total)` to restore released pool chunks within the reserve floor.
//   5. Only after all layers are staged, copies old rows, zeroes tails, syncs, frees old buffers, and commits pointers/capacities.
template <typename GetMemInfoFn, typename MakeRoomFn, typename AllocFn, typename FreeFn, typename CopyZeroFn, typename SyncFn, typename ReleaseFn, typename RegrowFn>
inline bool kv_grow_staged(std::vector<void*>& cache,
                           std::vector<int>& kv_cap_l,
                           int& kv_cap,
                           int ncap,
                           int max_ctx,
                           size_t row_bytes,
                           size_t floor_bytes,
                           size_t initial_released,
                           GetMemInfoFn&& get_mem_info,
                           MakeRoomFn&& make_room,
                           AllocFn&& alloc_fn,
                           FreeFn&& free_fn,
                           CopyZeroFn&& copy_zero_fn,
                           SyncFn&& sync_fn,
                           ReleaseFn&& release_fn,
                           RegrowFn&& regrow_fn,
                           std::string& err) {
    const size_t nbytes = static_cast<size_t>(ncap) * row_bytes;
    const size_t peak_bytes = kv_grow_peak_bytes(cache, kv_cap_l, ncap, row_bytes);
    if (peak_bytes == 0) return true;

    size_t released_total = initial_released;

    // 1. Pre-flight headroom admission & upfront pool release
    if (floor_bytes > 0) {
        size_t fr = 0, tot = 0;
        if (get_mem_info(fr, tot)) {
            for (int t = 0; t < 64 && !kv_grow_fits(fr, floor_bytes, peak_bytes); ++t) {
                const size_t need_rel = kv_grow_shortfall(fr, floor_bytes, peak_bytes);
                const size_t rel = release_fn(need_rel);
                released_total += rel;
                if (rel == 0) break;
                if (!get_mem_info(fr, tot)) break;
            }
            if (!kv_grow_fits(fr, floor_bytes, peak_bytes)) {
                if (released_total > 0) regrow_fn(released_total);
                err = "context needs " + std::to_string(ncap) + " positions of latent cache (peak " +
                      std::to_string(peak_bytes / 1048576ull) + " MiB + " + std::to_string(floor_bytes / 1048576ull) +
                      " MiB VRAM reserve, only " + std::to_string(fr / 1048576ull) + " MiB free)";
                return false;
            }
        }
    }

    // 2. Staged allocation of all growing MLA layers
    std::vector<void*> staged(cache.size(), nullptr);
    auto rollback = [&]() {
        for (void*& p : staged) {
            if (p) {
                free_fn(p);
                p = nullptr;
            }
        }
        if (released_total > 0) regrow_fn(released_total);
    };

    for (size_t il = 0; il < cache.size(); ++il) {
        if (!cache[il] || kv_cap_l[il] >= ncap) continue;
        released_total += make_room(nbytes);
        void* nb = nullptr;
        std::string alloc_err;
        bool ok = alloc_fn(&nb, nbytes, alloc_err);
        for (int t = 0; !ok && t < 64; ++t) {
            const size_t rel = release_fn(nbytes);
            released_total += rel;
            if (rel == 0) break;
            alloc_err.clear();
            ok = alloc_fn(&nb, nbytes, alloc_err);
        }
        if (!ok || !nb) {
            rollback();
            err = "context needs " + std::to_string(ncap) + " positions of latent cache and the card has no more memory for it" +
                  (alloc_err.empty() ? "" : " (" + alloc_err + ")");
            return false;
        }
        staged[il] = nb;
    }

    // 3. Commit: copy old rows, zero tail, synchronize, free old buffers, update pointers & capacities
    for (size_t il = 0; il < cache.size(); ++il) {
        if (!staged[il]) continue;
        const size_t old_b = static_cast<size_t>(std::max(0, kv_cap_l[il])) * row_bytes;
        copy_zero_fn(staged[il], cache[il], old_b, nbytes - old_b);
    }
    sync_fn();
    for (size_t il = 0; il < cache.size(); ++il) {
        if (!staged[il]) continue;
        free_fn(cache[il]);
        cache[il] = staged[il];
        kv_cap_l[il] = ncap;
    }

    kv_cap = max_ctx;
    for (size_t j = 0; j < cache.size(); ++j) {
        if (cache[j] && kv_cap_l[j] < kv_cap) kv_cap = kv_cap_l[j];
    }
    return true;
}

}  // namespace strata::ling32
