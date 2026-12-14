// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and when the cache has nothing to give, new VRAM.
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and a top above its floor; without one of those the K/V still grows, from new VRAM alone. (Before, the
// whole elastic K/V was switched off in that case while its pools stayed at their first cells, and a longer prompt wrote
// past them: an illegal memory access.)
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

#include "strata/core/low_vram_rules.hpp"

namespace strata::core {

struct KvGrowStart {
    bool on = false;          ///< the K/V grows before a request that needs more cells (the pools are elastic)
    bool from_cache = false;  ///< ... and the expert cache gives it slots; false: new VRAM only, the cache stays whole
};

/// `pools_elastic`: the session's pools were made elastic at init (qsa_kv_elastic()). `cache_vmm`: the expert cache
/// is one VMM range; `residency`: a residency table on the device and the host; `source`: an expert source; `top`: the
/// slot the K/V may take room below (the prompt path's loan starts there); `floor`: the slots the cache always keeps.
inline KvGrowStart kv_grow_start(bool pools_elastic, bool cache_vmm, bool residency, bool source, int64_t top,
                                 int64_t floor) {
    KvGrowStart s;
    s.on = pools_elastic;
    s.from_cache = pools_elastic && cache_vmm && residency && source && top > floor;
    return s;
}

/// The cells one grow maps for a request that needs `cells`: whole steps of `step` cells, at most the context.
inline int64_t kv_grow_target(int64_t cells, int64_t step, int64_t max_context) {
    return std::min<int64_t>(max_context, (cells + step - 1) / step * step);
}

/// Protected free-VRAM floor (MiB) that elastic KV growth (--kv-grow) preserves when allocating fresh VMM chunks.
/// Applies `wddm_effective_reserve_mib` on Windows WDDM discrete GPUs (respecting `STRATA_WDDM_VRAM_FLOOR=0` and
/// explicit `--vram-reserve-mib` overrides identically to `generate.cpp`), and clamps negative values to 0.
inline int kv_grow_reserve_floor_mib(bool wddm_discrete, bool reserve_given, bool vision,
                                     int cur_reserve_mib, uint64_t total_vram_bytes,
                                     const char* floor_env = nullptr) noexcept {
    const int eff = wddm_effective_reserve_mib(
        wddm_discrete, reserve_given, vision, cur_reserve_mib, total_vram_bytes, floor_env);
    return eff > 0 ? eff : 0;
}

/// Protected free-VRAM floor in bytes for elastic KV growth.
inline uint64_t kv_grow_reserve_floor_bytes(bool wddm_discrete, bool reserve_given, bool vision,
                                            int cur_reserve_mib, uint64_t total_vram_bytes,
                                            const char* floor_env = nullptr) noexcept {
    return (uint64_t) kv_grow_reserve_floor_mib(
               wddm_discrete, reserve_given, vision, cur_reserve_mib, total_vram_bytes, floor_env)
           << 20;
}

/// Number of fresh VMM chunks required beyond `spare_chunks` and `freeable_cache_chunks`.
inline int64_t kv_grow_fresh_chunks(int64_t need_chunks, int64_t spare_chunks, int64_t freeable_cache_chunks) noexcept {
    if (need_chunks <= 0) return 0;
    const int64_t donated = std::max<int64_t>(0, spare_chunks) + std::max<int64_t>(0, freeable_cache_chunks);
    return need_chunks > donated ? (need_chunks - donated) : 0;
}

struct KvGrowBudget {
    int64_t fresh_chunks = 0;  ///< fresh VMM chunks required beyond spare + freeable expert-cache chunks
    uint64_t fresh_bytes = 0;  ///< fresh_chunks * chunk_bytes
    bool fits = true;          ///< true when cache-only (fresh_chunks == 0) or free_bytes stays strictly above floor_bytes
};

/// Pre-flight VRAM budget check for elastic KV growth. Cache-only growth (`fresh_chunks == 0`) allocates no new
/// device memory and always fits; otherwise mirrors `ink_kv_grow_fits` (`free_bytes > floor_bytes + fresh_bytes`).
inline KvGrowBudget kv_grow_budget(int64_t need_chunks, int64_t spare_chunks, int64_t freeable_cache_chunks,
                                   uint64_t chunk_bytes, uint64_t free_bytes, uint64_t floor_bytes) noexcept {
    KvGrowBudget b;
    b.fresh_chunks = kv_grow_fresh_chunks(need_chunks, spare_chunks, freeable_cache_chunks);
    if (b.fresh_chunks == 0) {
        b.fresh_bytes = 0;
        b.fits = true;
        return b;
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (chunk_bytes == 0 || (uint64_t) b.fresh_chunks > max_u64 / chunk_bytes) {
        b.fresh_bytes = max_u64;
        b.fits = false;
        return b;
    }
    b.fresh_bytes = (uint64_t) b.fresh_chunks * chunk_bytes;
    b.fits = free_bytes > floor_bytes && (free_bytes - floor_bytes) > b.fresh_bytes;
    return b;
}

}  // namespace strata::core
