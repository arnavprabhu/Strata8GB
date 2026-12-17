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

}  // namespace strata::core
