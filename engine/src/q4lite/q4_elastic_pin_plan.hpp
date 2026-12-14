// src/q4lite/q4_elastic_pin_plan.hpp - pure host-pin budget planner for ElasticExperts::init.
// No CUDA or HIP dependencies (unit test: tests/q4lite/q4_elastic_pin_plan_test.cpp).
//
// When host pinning fails on tight systems, the planner shrinks pinned RAM monotonically in three stages:
//   1. Overflow RAM [P, R) goes to the SSD tier first.
//   2. SSD staging ring slots shrink toward cfg.n_exp (the minimum required by ElasticExperts::stage).
//   3. The KV eviction home [arena_lo, P) caps eff_kv_reserve toward 0 (advancing arena_lo to the next
//      slab boundary if slab_floor would exceed the capped reserve, or to P for a zero-byte arena).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::q4lite {

struct ElasticPinPlan {
    uint64_t arena_lo = 0;
    uint64_t arena_hi = 0;
    uint64_t slab_align = 0;
    int ring_slots = 0;
    bool has_ssd = false;

    uint64_t arena_bytes() const { return arena_hi > arena_lo ? arena_hi - arena_lo : 0; }
    uint64_t ring_bytes() const {
        return (has_ssd && ring_slots > 0) ? static_cast<uint64_t>(ring_slots) * slab_align : 0;
    }
    uint64_t total_pinned_bytes() const { return arena_bytes() + ring_bytes(); }
    uint64_t home_bytes(uint64_t prefix_bytes) const {
        return prefix_bytes > arena_lo ? prefix_bytes - arena_lo : 0;
    }
};

// Start of the slab containing byte `pos` (or `pos` itself when `starts` is empty or `pos` precedes it).
inline uint64_t elastic_slab_floor(const std::vector<uint64_t>& starts, uint64_t pos) {
    auto it = std::upper_bound(starts.begin(), starts.end(), pos);
    return it == starts.begin() ? pos : *(it - 1);
}

// Compute the arena bounds and SSD ring size for one ElasticExperts::init pin attempt.
// - `budget_bytes == 0` means unlimited RAM (all slabs pinned in [0, total_bytes), no SSD tier).
// - `starts` must be ascending pool-order slab start offsets whose ends are starts[1..n-1] and total_bytes.
inline ElasticPinPlan plan_elastic_pin_attempt(uint64_t total_bytes,
                                               uint64_t prefix_bytes,
                                               uint64_t budget_bytes,
                                               uint64_t kv_reserve_bytes,
                                               int n_exp,
                                               int requested_ring_slots,
                                               uint64_t slab_align,
                                               const std::vector<uint64_t>& starts) {
    ElasticPinPlan plan;
    plan.slab_align = slab_align;
    const uint64_t P = std::min<uint64_t>(prefix_bytes, total_bytes);

    if (budget_bytes == 0) {
        plan.arena_lo = 0;
        plan.arena_hi = total_bytes;
        plan.ring_slots = 0;
        plan.has_ssd = false;
        return plan;
    }

    auto cap_arena_lo_to_home = [&](uint64_t max_home) -> uint64_t {
        const uint64_t eff_kv = std::min<uint64_t>(kv_reserve_bytes, max_home);
        const uint64_t lo_raw = P > eff_kv ? P - eff_kv : 0;
        uint64_t lo = elastic_slab_floor(starts, lo_raw);
        if (P - lo > max_home) {
            auto it = std::lower_bound(starts.begin(), starts.end(), lo_raw);
            lo = (it != starts.end() && *it <= P) ? *it : P;
        }
        return lo;
    };

    const uint64_t lo_raw = P > kv_reserve_bytes ? P - kv_reserve_bytes : 0;
    const uint64_t init_arena_lo = elastic_slab_floor(starts, lo_raw);
    const uint64_t init_home = P - init_arena_lo;

    // Everything fits on the card: no overflow slabs and no SSD tier; cap home only if it exceeds budget.
    if (P >= total_bytes) {
        plan.arena_lo = init_home > budget_bytes ? cap_arena_lo_to_home(budget_bytes) : init_arena_lo;
        plan.arena_hi = total_bytes;
        plan.ring_slots = 0;
        plan.has_ssd = false;
        return plan;
    }

    // All overflow slabs [P, total_bytes) plus the KV eviction home fit within budget: no SSD tier.
    if (budget_bytes >= init_home && (budget_bytes - init_home) >= (total_bytes - P)) {
        plan.arena_lo = init_arena_lo;
        plan.arena_hi = total_bytes;
        plan.ring_slots = 0;
        plan.has_ssd = false;
        return plan;
    }

    // SSD tier active: shrink overflow RAM [P, R) first, then ring_slots toward n_exp, then home toward 0.
    plan.has_ssd = true;
    const int min_slots = std::max<int>(1, n_exp);
    const int want_slots = std::max<int>(min_slots, requested_ring_slots > 0 ? requested_ring_slots : 1024);
    const uint64_t want_ring_bytes = static_cast<uint64_t>(want_slots) * slab_align;
    const uint64_t min_ring_bytes = static_cast<uint64_t>(min_slots) * slab_align;

    // Stage 1: full home + full ring fit; spend any remaining room on overflow RAM [P, R).
    if (budget_bytes >= init_home && (budget_bytes - init_home) >= want_ring_bytes) {
        plan.arena_lo = init_arena_lo;
        plan.ring_slots = want_slots;
        const uint64_t overflow_room = budget_bytes - init_home - want_ring_bytes;
        const uint64_t want_R = std::min<uint64_t>(total_bytes, P + overflow_room);
        uint64_t R = P;
        if (want_R < total_bytes) {
            auto it = std::upper_bound(starts.begin(), starts.end(), want_R);
            if (it != starts.begin()) {
                const uint64_t best = *(it - 1);
                if (best > R) R = best;
            }
        } else {
            R = total_bytes;
            plan.has_ssd = false;
            plan.ring_slots = 0;
        }
        plan.arena_hi = R;
        return plan;
    }

    // Overflow RAM [P, R) is exhausted: all experts beyond P stay on the SSD.
    plan.arena_hi = P;

    // Stage 2: full home + minimum ring fit; reduce ring_slots toward min_slots.
    if (budget_bytes >= init_home && (budget_bytes - init_home) >= min_ring_bytes) {
        plan.arena_lo = init_arena_lo;
        const uint64_t avail_ring = budget_bytes - init_home;
        const uint64_t fit_slots = slab_align > 0 ? (avail_ring / slab_align) : static_cast<uint64_t>(want_slots);
        const uint64_t clamped_slots = std::min<uint64_t>(static_cast<uint64_t>(want_slots), fit_slots);
        plan.ring_slots = std::max<int>(min_slots, static_cast<int>(clamped_slots));
        return plan;
    }

    // Stage 3: ring is at its minimum floor (n_exp); cap KV eviction home toward 0.
    plan.ring_slots = min_slots;
    const uint64_t max_home = budget_bytes > min_ring_bytes ? (budget_bytes - min_ring_bytes) : 0;
    plan.arena_lo = cap_arena_lo_to_home(max_home);
    return plan;
}

// Compute the next retry budget after pinning `held` bytes failed.
// Returns 0 to abort retrying when progress stalls (`held >= prev_held`) or `held` is at/below `min_floor_bytes`.
inline uint64_t next_elastic_pin_budget(uint64_t held, uint64_t prev_held, uint64_t min_floor_bytes) {
    if (held == 0 || held >= prev_held || held <= min_floor_bytes) return 0;
    const uint64_t step = std::max<uint64_t>(held / 6, std::min<uint64_t>(512ull << 20, held / 2));
    if (step == 0) return 0;
    const uint64_t next = held > step ? (held - step) : 0;
    const uint64_t clamped = std::max<uint64_t>(next, min_floor_bytes);
    return clamped < held ? clamped : 0;
}

}  // namespace strata::q4lite
