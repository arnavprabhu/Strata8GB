// Inkling-2-Mini (strata-inkling CUDA): when may the global K/V grow in VRAM? (#6770, #6755)
//
// The 8 global visits grow one visit at a time: the new, larger buffers of a visit are made first, the data is copied, then
// the old buffers are freed. So the device never needs the whole new K/V next to the whole old one; it needs the net
// growth of every visit plus the one old visit that is still held while its replacement is made.
//
// The earlier check compared the free memory with the WHOLE new K/V (n_glob x slots x new_cap), as if the old K/V were not
// already in the card. With a plan that leaves room for the full context, that check starts to refuse when the K/V reaches
// about half of it, and the next long request fails with HTTP 503 while gigabytes are still free.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "strata/core/ink_pin_rule.hpp"

namespace strata::core {

// Next global-K/V capacity (positions) when `needed_pos` does not fit in `old_cap`: whole 8K steps, at least what was asked,
// never past `max_ctx`, 64-aligned.
inline int ink_kv_next_cap(int old_cap, int needed_pos, int max_ctx) {
    int n = std::min(max_ctx, std::max(needed_pos, ((old_cap + 8191) / 8192 + 1) * 8192));
    return std::min(max_ctx, ((n + 63) & ~63));
}

// Peak extra device bytes while `n_glob` visits grow from `old_cap` to `new_cap` positions for `slots` slots, one visit at a time.
// per_pos = bytes of one visit for one position of one slot (K and V, and the FP8 scales when they are used).
inline size_t ink_kv_grow_peak_bytes(int n_glob, int slots, int old_cap, int new_cap, size_t per_pos) {
    if (n_glob <= 0 || new_cap <= old_cap) return 0;
    const size_t s = (size_t)std::max(1, slots);
    const size_t net = (size_t)n_glob * s * (size_t)(new_cap - old_cap) * per_pos;
    const size_t held_old_visit = s * (size_t)old_cap * per_pos;
    return net + held_old_visit;
}

// Does the growth fit in `vfree` bytes while `floor_b` stays free?
inline bool ink_kv_grow_fits(size_t vfree, size_t floor_b, int n_glob, int slots, int old_cap, int new_cap, size_t per_pos) {
    return vfree > floor_b + ink_kv_grow_peak_bytes(n_glob, slots, old_cap, new_cap, per_pos);
}

// Host tail (positions) to map when the card cannot grow the K/V any further and the rest of the K/V goes to pinned host RAM: the WHOLE rest of the
// context first, so the K/V never has to grow again (a spill sized to just the request that hit the limit made the next, longer request end the
// engine: "VRAM exhausted growing elastic global KV cache to 40961 tokens", #6905), and only when that does not fit in host memory, just the request.
inline int ink_kv_host_tail_full(int kv_dev_ctx, int max_ctx) { return std::max(0, max_ctx - kv_dev_ctx); }
inline int ink_kv_host_tail_need(int kv_dev_ctx, int new_cap) { return std::max(0, new_cap - kv_dev_ctx); }

// The capacity to grow to: the full step when it fits, else the tight one (just the request, 256-aligned), else 0 (no room:
// the caller spills the tail to mapped host memory or refuses).
inline int ink_kv_grow_target(size_t vfree, size_t floor_b, int n_glob, int slots, int old_cap, int needed_pos,
                              int max_ctx, size_t per_pos) {
    const int full = ink_kv_next_cap(old_cap, needed_pos, max_ctx);
    if (ink_kv_grow_fits(vfree, floor_b, n_glob, slots, old_cap, full, per_pos)) return full;
    const int tight = std::min(max_ctx, ((needed_pos + 255) & ~255));
    if (tight > old_cap && ink_kv_grow_fits(vfree, floor_b, n_glob, slots, old_cap, tight, per_pos)) return std::min(full, tight);
    return 0;
}

// #6770, K/V in virtual memory (no copy while growing): the context the card can still reach with the K/V held in VRAM. `alloc_ctx` positions are mapped already; every further
// position costs `per_pos` bytes (all global visits, plus the drafter's context); `floor_b` stays free. 256-aligned, never below what is mapped, never above `max_ctx`.
inline int ink_kv_reach_ctx(int alloc_ctx, size_t vfree, size_t floor_b, size_t per_pos, int max_ctx) {
    const size_t room = vfree > floor_b ? vfree - floor_b : 0;
    const size_t more = per_pos > 0 ? room / per_pos : 0;
    const size_t reach = (size_t)std::max(0, alloc_ctx) + std::min<size_t>(more, (size_t)1 << 22);
    const int r = (int)std::min<size_t>(reach, (size_t)max_ctx) & ~255;
    return std::min(max_ctx, std::max(alloc_ctx, r));
}

// Maximum 64-aligned global KV context (tokens) that fits in mapped pinned host RAM:
// enforces both the OS reserve (host_avail - host_os_res) and strata::ink_pin_rule
// (Linux 45%, Windows min(16 GiB, 35%) + 8 GiB floor, STRATA_INK_PIN_GB override).
inline int ink_kv_host_fit_ctx(uint64_t host_avail, uint64_t host_os_res, size_t per_pos_all_glob,
                               int max_ctx, bool windows, const char* pin_env_gib) noexcept {
    if (host_avail <= host_os_res || per_pos_all_glob == 0 || max_ctx <= 0) return 0;
    const uint64_t ram_budget = host_avail - host_os_res;
    const uint64_t max_by_ram = ram_budget / (uint64_t)per_pos_all_glob;
    const int cap_ctx = (int)(std::min<uint64_t>((uint64_t)max_ctx, max_by_ram) & ~(uint64_t)63);
    if (cap_ctx <= 0) return 0;
    auto fits_pin = [&](int ctx) noexcept -> bool {
        const uint64_t bytes = (uint64_t)ctx * (uint64_t)per_pos_all_glob;
        return strata::ink_pin_rule(windows, bytes, host_avail, pin_env_gib).pin;
    };
    if (fits_pin(cap_ctx)) return cap_ctx;
    int lo = 0;
    int hi = cap_ctx / 64;
    while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fits_pin(mid * 64)) lo = mid;
        else hi = mid;
    }
    return lo * 64;
}

// Gate a runtime host KV spill tail candidate (`hcap` tokens across 8 global visits) against both
// available host RAM minus OS reserve and strata::ink_pin_rule. Optionally writes a refusal/acceptance reason.
inline bool ink_kv_host_tail_allowed(int hcap, int max_slots, size_t per_visit_pos,
                                     uint64_t host_avail, uint64_t host_os_res,
                                     bool windows, const char* pin_env_gib,
                                     const char** why_out = nullptr) noexcept {
    if (hcap <= 0 || max_slots <= 0 || per_visit_pos == 0) {
        if (why_out) *why_out = "invalid host tail geometry";
        return false;
    }
    if (host_avail <= host_os_res) {
        if (why_out) *why_out = "host RAM at or below OS reserve";
        return false;
    }
    const uint64_t ram_budget = host_avail - host_os_res;
    const uint64_t per_u = (uint64_t)per_visit_pos;
    if (per_u > ram_budget / 8u) {
        if (why_out) *why_out = "exceeds available host RAM minus OS reserve";
        return false;
    }
    const uint64_t per_8 = 8u * per_u;
    if ((uint64_t)max_slots > ram_budget / per_8) {
        if (why_out) *why_out = "exceeds available host RAM minus OS reserve";
        return false;
    }
    const uint64_t per_pos_all = per_8 * (uint64_t)max_slots;
    if ((uint64_t)hcap > ram_budget / per_pos_all) {
        if (why_out) *why_out = "exceeds available host RAM minus OS reserve";
        return false;
    }
    const uint64_t bytes = (uint64_t)hcap * per_pos_all;
    const strata::InkPinRule rule = strata::ink_pin_rule(windows, bytes, host_avail, pin_env_gib);
    if (why_out) *why_out = rule.why;
    return rule.pin;
}

// Atomic rollback of mapped host KV allocations across global visits 0..failed_visit inclusive,
// leaving SWA visits (and any swa_in_host allocations) untouched.
template <typename DescArray, typename FreeFn>
inline void ink_kv_rollback_host_visits(int failed_visit, DescArray& kv_desc, FreeFn&& free_visit) noexcept {
    for (int u = 0; u <= failed_visit; ++u) {
        if (kv_desc[u].is_swa) continue;
        free_visit(u);
        kv_desc[u].host_cap = 0;
        kv_desc[u].cap_pos = kv_desc[u].dev_cap;
    }
}

// ---- CUDA/HIP VMM KV chunk-budget rules and atomic multi-buffer rollback ----

// Usable free VRAM chunks for VMM KV growth while keeping `floor_b` free and respecting
// `guard_spare_bytes` when `guard_enabled` is true.
inline int64_t ink_kv_vmm_free_chunks(size_t vfree, size_t floor_b,
                                      bool guard_enabled, uint64_t guard_spare_bytes,
                                      uint64_t gran) noexcept {
    if (gran == 0) return 0;
    int64_t chunks = vfree > floor_b ? static_cast<int64_t>((vfree - floor_b) / gran) : 0;
    if (guard_enabled) {
        const int64_t guard_chunks = static_cast<int64_t>(guard_spare_bytes / gran);
        chunks = std::min(chunks, guard_chunks);
    }
    return chunks;
}

struct InkKvVmmBudget {
    size_t   vfree = 0;               // driver free VRAM bytes
    size_t   floor_b = 256ull << 20;  // minimum free VRAM floor (256 MiB)
    bool     guard_enabled = false;   // VramGuard active?
    uint64_t guard_spare_bytes = 0;   // VramGuard::spare_for_growth()
    uint64_t gran = 0;                // VMM chunk granularity (e.g. 2 MiB)
    int64_t  donated_chunks = 0;      // already-donated chunks waiting in donor pool
    int64_t  reclaimable_chunks = 0;  // chunks reclaimable from elastic expert pool (0 when non-elastic)
};

// Total chunks available for VMM KV growth without breaching `floor_b`, `VramGuard`, or `min_keep_bytes_`.
inline int64_t ink_kv_vmm_avail_chunks(const InkKvVmmBudget& b) noexcept {
    if (b.gran == 0) return 0;
    const int64_t free_c = ink_kv_vmm_free_chunks(b.vfree, b.floor_b, b.guard_enabled, b.guard_spare_bytes, b.gran);
    const int64_t don_c = std::max<int64_t>(0, b.donated_chunks);
    const int64_t rec_c = std::max<int64_t>(0, b.reclaimable_chunks);
    return free_c + don_c + rec_c;
}

// Selects the VMM KV growth target capacity:
//   - `target` if `missing_for_target` fits in available chunks,
//   - else `tight` (when `tight > old_cap && tight < target`) if `missing_for_tight` fits,
//   - else 0 (caller spills tail to host RAM or refuses).
inline int ink_kv_vmm_select_target(int old_cap, int target, int tight,
                                    int64_t missing_for_target, int64_t missing_for_tight,
                                    const InkKvVmmBudget& b) noexcept {
    if (b.gran == 0 || target <= old_cap) return 0;
    const int64_t avail = ink_kv_vmm_avail_chunks(b);
    if (missing_for_target <= avail) return target;
    if (tight > old_cap && tight < target && missing_for_tight <= avail) return tight;
    return 0;
}

struct InkKvVmmBufPlan {
    int     visit = 0;
    int     buf = 0;
    int64_t keep_chunks = 0;  // mapped chunk count for old_cap
    int64_t want_chunks = 0;  // target chunk count for upto_pos
    int64_t need_chunks = 0;  // unmapped slots in [0, want_chunks)
};

// Pre-collects exact missing chunk handles (donated first, then newly allocated), maps each planned
// buffer atomically, and on any allocation or mapping failure unmaps all chunks above `keep_chunks`
// in previously mapped buffers and returns donated handles / frees newly allocated handles.
template <typename Handle, typename TakeDonatedFn, typename AllocNewFn,
          typename ReturnDonatedFn, typename FreeNewFn,
          typename MapAtomicFn, typename UnmapFn>
inline bool ink_kv_vmm_map_buffers_atomic(const std::vector<InkKvVmmBufPlan>& plans,
                                          TakeDonatedFn&& take_donated,
                                          AllocNewFn&& alloc_new,
                                          ReturnDonatedFn&& return_donated,
                                          FreeNewFn&& free_new,
                                          MapAtomicFn&& map_atomic,
                                          UnmapFn&& unmap_chunk) {
    int64_t total_need = 0;
    for (const InkKvVmmBufPlan& p : plans) {
        if (p.need_chunks > 0) total_need += p.need_chunks;
    }
    if (total_need <= 0) return true;

    std::vector<Handle> handles;
    handles.reserve(static_cast<std::size_t>(total_need));
    std::size_t n_donated = 0;

    auto release_handles = [&]() {
        for (std::size_t i = 0; i < handles.size(); ++i) {
            if (handles[i] == Handle{0}) continue;
            if (i < n_donated) return_donated(handles[i]);
            else free_new(handles[i]);
        }
    };

    while (static_cast<int64_t>(handles.size()) < total_need) {
        const Handle h = take_donated();
        if (h == Handle{0}) break;
        handles.push_back(h);
        ++n_donated;
    }
    while (static_cast<int64_t>(handles.size()) < total_need) {
        const Handle h = alloc_new();
        if (h == Handle{0}) {
            release_handles();
            return false;
        }
        handles.push_back(h);
    }

    std::size_t mapped_plans = 0;
    std::size_t off = 0;
    for (std::size_t pi = 0; pi < plans.size(); ++pi) {
        const InkKvVmmBufPlan& p = plans[pi];
        if (p.need_chunks <= 0) {
            mapped_plans = pi + 1;
            continue;
        }
        if (!map_atomic(p, handles.data() + off, static_cast<std::size_t>(p.need_chunks))) {
            for (std::size_t ri = mapped_plans; ri > 0; --ri) {
                const InkKvVmmBufPlan& rp = plans[ri - 1];
                if (rp.need_chunks <= 0) continue;
                for (int64_t c = rp.want_chunks - 1; c >= rp.keep_chunks; --c) {
                    (void)unmap_chunk(rp, c);
                }
            }
            release_handles();
            return false;
        }
        off += static_cast<std::size_t>(p.need_chunks);
        mapped_plans = pi + 1;
    }
    return true;
}

}  // namespace strata::core
