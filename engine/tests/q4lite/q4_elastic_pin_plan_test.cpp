// q4_elastic_pin_plan_test: CPU-only regression test for ElasticExperts::init host-pin budgeting
// (src/q4lite/q4_elastic_pin_plan.hpp). Requires no GPU, no model weights, and no network.
#include "q4_elastic_pin_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

// Build a synthetic pool of `n_slabs` equal-size slabs of `slab_bytes` each.
std::vector<uint64_t> make_uniform_starts(size_t n_slabs, uint64_t slab_bytes, uint64_t& total_out) {
    std::vector<uint64_t> starts;
    starts.reserve(n_slabs);
    uint64_t at = 0;
    for (size_t i = 0; i < n_slabs; ++i) {
        starts.push_back(at);
        at += slab_bytes;
    }
    total_out = at;
    return starts;
}

struct SimResult {
    bool ok = false;
    int attempts = 0;
    ElasticPinPlan final_plan{};
    std::vector<uint64_t> held_trace;
};

// Simulate the ElasticExperts::init retry loop against a synthetic --test-pin-limit-mib ceiling.
SimResult simulate_pin_retries(uint64_t total_bytes,
                               uint64_t prefix_bytes,
                               uint64_t initial_budget,
                               uint64_t kv_reserve_bytes,
                               int n_exp,
                               int requested_ring_slots,
                               uint64_t slab_align,
                               const std::vector<uint64_t>& starts,
                               uint64_t test_pin_limit_bytes) {
    SimResult res;
    uint64_t budget = initial_budget;
    const uint64_t min_ring_bytes = static_cast<uint64_t>(std::max<int>(1, n_exp)) * slab_align;
    const uint64_t min_floor_bytes = min_ring_bytes > 0 ? min_ring_bytes : (256ull << 20);
    uint64_t prev_held = std::numeric_limits<uint64_t>::max();

    for (int attempt = 0;; ++attempt) {
        ++res.attempts;
        const ElasticPinPlan plan = plan_elastic_pin_attempt(
            total_bytes, prefix_bytes, budget, kv_reserve_bytes, n_exp, requested_ring_slots, slab_align, starts);
        res.final_plan = plan;
        const uint64_t held = plan.total_pinned_bytes();
        res.held_trace.push_back(held);

        if (test_pin_limit_bytes == 0 || held <= test_pin_limit_bytes) {
            res.ok = true;
            return res;
        }
        const uint64_t next_budget = attempt >= 14 ? 0 : next_elastic_pin_budget(held, prev_held, min_floor_bytes);
        if (next_budget == 0) {
            res.ok = false;
            return res;
        }
        prev_held = held;
        budget = next_budget;
    }
}

}  // namespace

int main() {
    // 1. next_elastic_pin_budget: [256 MiB, 512 MiB) underflow window, monotonic shrink, stall, and floor checks
    {
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        // Values in [256 MiB, 512 MiB) previously underflowed uint64_t to ~18.4 EiB.
        for (uint64_t mib : {256ull, 257ull, 300ull, 384ull, 511ull}) {
            const uint64_t held = mib * kMiB;
            const uint64_t next = next_elastic_pin_budget(held, max_u64, 64 * kMiB);
            CHECK(next > 0 && next < held);
            CHECK(next == held - held / 2);
        }
        // At 512 MiB, step = max(512/6, min(512, 256)) = 256 MiB -> 256 MiB.
        CHECK(next_elastic_pin_budget(512 * kMiB, max_u64, 64 * kMiB) == 256 * kMiB);
        // At 1 GiB..3 GiB, step = 512 MiB.
        CHECK(next_elastic_pin_budget(2048 * kMiB, max_u64, 64 * kMiB) == 1536 * kMiB);
        // Above 3 GiB, step = held / 6.
        CHECK(next_elastic_pin_budget(6000 * kMiB, max_u64, 64 * kMiB) == 5000 * kMiB);

        // Floor clamping: held > floor, but held - step < floor -> clamps to floor once, then aborts at floor.
        CHECK(next_elastic_pin_budget(300 * kMiB, max_u64, 256 * kMiB) == 256 * kMiB);
        CHECK(next_elastic_pin_budget(256 * kMiB, 300 * kMiB, 256 * kMiB) == 0);
        CHECK(next_elastic_pin_budget(200 * kMiB, max_u64, 256 * kMiB) == 0);

        // Stall termination: held >= prev_held returns 0 immediately.
        CHECK(next_elastic_pin_budget(1024 * kMiB, 1024 * kMiB, 64 * kMiB) == 0);
        CHECK(next_elastic_pin_budget(1500 * kMiB, 1024 * kMiB, 64 * kMiB) == 0);
        CHECK(next_elastic_pin_budget(0, max_u64, 0) == 0);
    }

    // 2. Attempt-0 parity with existing behavior when budget is unlimited or sufficient
    {
        // Qwen4-like pool: 40 layers x 256 experts = 10,240 slabs of 1 MiB (10 GiB total).
        uint64_t total = 0;
        const uint64_t slab = 1 * kMiB;
        const auto starts = make_uniform_starts(10240, slab, total);
        const uint64_t P = 4 * kGiB;
        const uint64_t kv_res = 2640 * kMiB;   // ~2.58 GiB 256K int8 KV reserve from q4_main.cpp

        // Unlimited budget (0): [0, total), no SSD.
        const ElasticPinPlan unlim = plan_elastic_pin_attempt(total, P, 0, kv_res, 256, 0, slab, starts);
        CHECK(unlim.arena_lo == 0 && unlim.arena_hi == total && !unlim.has_ssd && unlim.ring_slots == 0);
        CHECK(unlim.total_pinned_bytes() == total);

        // Sufficient budget for home + all overflow (2640 + 6144 = 8784 MiB): no SSD.
        const ElasticPinPlan fit_all = plan_elastic_pin_attempt(total, P, 9000 * kMiB, kv_res, 256, 0, slab, starts);
        CHECK(!fit_all.has_ssd && fit_all.ring_slots == 0);
        CHECK(fit_all.arena_lo == P - kv_res && fit_all.arena_hi == total);
        CHECK(fit_all.total_pinned_bytes() == kv_res + (total - P));

        // Partial overflow with SSD: budget = 5000 MiB, home = 2640 MiB, ring = 1024 MiB -> overflow = 1336 MiB.
        const ElasticPinPlan partial = plan_elastic_pin_attempt(total, P, 5000 * kMiB, kv_res, 256, 0, slab, starts);
        CHECK(partial.has_ssd && partial.ring_slots == 1024);
        CHECK(partial.arena_lo == P - kv_res);
        CHECK(partial.arena_hi == P + 1336 * kMiB);
        CHECK(partial.total_pinned_bytes() == 5000 * kMiB);

        // All-VRAM model (P == total): no SSD; caps home if budget < home.
        const ElasticPinPlan all_vram = plan_elastic_pin_attempt(total, total, 1024 * kMiB, kv_res, 256, 0, slab, starts);
        CHECK(!all_vram.has_ssd && all_vram.ring_slots == 0 && all_vram.arena_hi == total);
        CHECK(all_vram.arena_bytes() == 1024 * kMiB);
    }

    // 3. Three-stage monotonic shrink: overflow RAM first -> ring_slots toward n_exp -> eff_kv_reserve toward 0
    {
        uint64_t total = 0;
        const uint64_t slab = 1 * kMiB;
        const auto starts = make_uniform_starts(10240, slab, total);
        const uint64_t P = 4 * kGiB;
        const uint64_t kv_res = 2640 * kMiB;
        const int n_exp = 256;

        // Stage 1 -> Stage 2 boundary: budget = 3200 MiB (< home 2640 + full ring 1024 = 3664 MiB).
        // Overflow is 0 (R == P), home stays 2640 MiB, ring shrinks to 3200 - 2640 = 560 slots (>= 256).
        const ElasticPinPlan s2 = plan_elastic_pin_attempt(total, P, 3200 * kMiB, kv_res, n_exp, 0, slab, starts);
        CHECK(s2.has_ssd);
        CHECK(s2.arena_hi == P);
        CHECK(s2.home_bytes(P) == kv_res);
        CHECK(s2.ring_slots == 560 && s2.ring_slots >= n_exp);
        CHECK(s2.total_pinned_bytes() <= 3200 * kMiB);

        // Stage 3: budget = 1000 MiB (< home 2640 + min ring 256 = 2896 MiB).
        // Ring hits floor n_exp (256), home caps to 1000 - 256 = 744 MiB.
        const ElasticPinPlan s3 = plan_elastic_pin_attempt(total, P, 1000 * kMiB, kv_res, n_exp, 0, slab, starts);
        CHECK(s3.has_ssd);
        CHECK(s3.arena_hi == P);
        CHECK(s3.ring_slots == n_exp);
        CHECK(s3.home_bytes(P) == 744 * kMiB);
        CHECK(s3.total_pinned_bytes() == 1000 * kMiB);

        // Extreme Stage 3 (tight host): budget = 256 MiB == min_ring_bytes -> zero-byte arena (arena_lo == arena_hi == P).
        const ElasticPinPlan s3_zero = plan_elastic_pin_attempt(total, P, 256 * kMiB, kv_res, n_exp, 0, slab, starts);
        CHECK(s3_zero.has_ssd);
        CHECK(s3_zero.ring_slots == n_exp);
        CHECK(s3_zero.arena_lo == P && s3_zero.arena_hi == P);
        CHECK(s3_zero.arena_bytes() == 0);
        CHECK(s3_zero.total_pinned_bytes() == 256 * kMiB);

        // Budget below min_ring_bytes: ring_slots never shrinks below n_exp!
        const ElasticPinPlan s3_floor = plan_elastic_pin_attempt(total, P, 100 * kMiB, kv_res, n_exp, 0, slab, starts);
        CHECK(s3_floor.has_ssd);
        CHECK(s3_floor.ring_slots == n_exp);
        CHECK(s3_floor.arena_bytes() == 0);
        CHECK(s3_floor.total_pinned_bytes() == 256 * kMiB);
    }

    // 4. Slab alignment edge case: P cuts a slab and slab_floor would exceed max_home
    {
        // Slabs of 1.5 MiB (1536 KiB), P = 4.25 MiB (cuts slab 2: [3.0 MiB, 4.5 MiB)).
        const uint64_t slab = 1536 * 1024ull;
        uint64_t total = 0;
        const auto starts = make_uniform_starts(16, slab, total);
        const uint64_t P = 4 * kMiB + 256 * 1024ull;   // 4.25 MiB, starts are 0, 1.5, 3.0, 4.5, ...
        const int n_exp = 2;
        const uint64_t min_ring = static_cast<uint64_t>(n_exp) * slab;   // 3.0 MiB

        // Budget allows max_home = 2.0 MiB (budget = 5.0 MiB).
        // lo_raw = 4.25 - 2.0 = 2.25 MiB; slab_floor(2.25) = 1.5 MiB -> home = 2.75 MiB > 2.0 MiB!
        // Planner must advance arena_lo to next slab boundary 3.0 MiB -> home = 1.25 MiB <= 2.0 MiB.
        const ElasticPinPlan p1 = plan_elastic_pin_attempt(total, P, min_ring + 2 * kMiB, 4 * kMiB, n_exp, 4, slab, starts);
        CHECK(p1.has_ssd && p1.ring_slots == n_exp && p1.arena_hi == P);
        CHECK(p1.arena_lo == 3 * kMiB);
        CHECK(p1.home_bytes(P) <= 2 * kMiB);
        CHECK(p1.total_pinned_bytes() <= min_ring + 2 * kMiB);

        // Budget allows max_home = 1.0 MiB (< 1.25 MiB between 3.0 MiB and P = 4.25 MiB).
        // Next slab boundary after 3.25 MiB is 4.5 MiB > P, so arena_lo clamps to P (zero-byte arena).
        const ElasticPinPlan p2 = plan_elastic_pin_attempt(total, P, min_ring + 1 * kMiB, 4 * kMiB, n_exp, 4, slab, starts);
        CHECK(p2.has_ssd && p2.ring_slots == n_exp);
        CHECK(p2.arena_lo == P && p2.arena_hi == P && p2.arena_bytes() == 0);
        CHECK(p2.total_pinned_bytes() == min_ring);
    }

    // 5. Simulated --test-pin-limit-mib retry loops (with large multi-slot KV reserves)
    {
        // Qwen4-35B-A3B-like: 40 layers x 256 experts, 1.4 MiB slabs (~14 GiB), P = 6 GiB,
        // 2-slot 256K KV reserve (~5.16 GiB from q4_main.cpp:L597-L598).
        const uint64_t slab_align = ((1468006ull + 4095) / 4096) * 4096;   // ~1.4 MiB 4K-aligned
        uint64_t total = 0;
        const auto starts = make_uniform_starts(40 * 256, slab_align, total);
        const uint64_t P = 6 * kGiB;
        const uint64_t kv_res = 5280 * kMiB;   // 2 parallel slots of 256K int8 KV
        const int n_exp = 256;
        const uint64_t min_ring_bytes = static_cast<uint64_t>(n_exp) * slab_align;   // ~358 MiB

        // Case A: Pin limit 1200 MiB (must shrink overflow, ring, and KV home).
        const SimResult rA = simulate_pin_retries(total, P, 8 * kGiB, kv_res, n_exp, 0, slab_align, starts, 1200 * kMiB);
        CHECK(rA.ok);
        CHECK(rA.attempts > 1 && rA.attempts <= 15);
        CHECK(rA.final_plan.total_pinned_bytes() <= 1200 * kMiB);
        CHECK(rA.final_plan.ring_slots >= n_exp);
        for (size_t i = 1; i < rA.held_trace.size(); ++i) CHECK(rA.held_trace[i] < rA.held_trace[i - 1]);

        // Case B: Pin limit 400 MiB (just above ~358.9 MiB min ring -> shrinks ring to n_exp and keeps only tiny KV home).
        const SimResult rB = simulate_pin_retries(total, P, 0, kv_res, n_exp, 0, slab_align, starts, 400 * kMiB);
        CHECK(rB.ok);
        CHECK(rB.attempts <= 15);
        CHECK(rB.final_plan.ring_slots == n_exp);
        CHECK(rB.final_plan.total_pinned_bytes() <= 400 * kMiB);
        CHECK(rB.final_plan.total_pinned_bytes() >= min_ring_bytes);
        for (size_t i = 1; i < rB.held_trace.size(); ++i) CHECK(rB.held_trace[i] < rB.held_trace[i - 1]);

        // Case B2: Pin limit == min_ring_bytes (~358.9 MiB) -> shrinks all the way to zero-byte arena + n_exp ring.
        const SimResult rB2 = simulate_pin_retries(total, P, 8 * kGiB, kv_res, n_exp, 0, slab_align, starts, min_ring_bytes);
        CHECK(rB2.ok);
        CHECK(rB2.attempts <= 15);
        CHECK(rB2.final_plan.arena_bytes() == 0);
        CHECK(rB2.final_plan.ring_slots == n_exp);
        CHECK(rB2.final_plan.total_pinned_bytes() == min_ring_bytes);
        for (size_t i = 1; i < rB2.held_trace.size(); ++i) CHECK(rB2.held_trace[i] < rB2.held_trace[i - 1]);

        // Case C: Impossible pin limit 200 MiB (< min_ring_bytes ~358 MiB) -> aborts cleanly before 15 attempts.
        const SimResult rC = simulate_pin_retries(total, P, 2 * kGiB, kv_res, n_exp, 0, slab_align, starts, 200 * kMiB);
        CHECK(!rC.ok);
        CHECK(rC.attempts < 15);
        for (size_t i = 1; i < rC.held_trace.size(); ++i) CHECK(rC.held_trace[i] < rC.held_trace[i - 1]);

        // Case D: Small model with min_ring_bytes = 64 MiB and pin limit 300 MiB (crosses [256, 512) MiB window).
        uint64_t small_total = 0;
        const auto small_starts = make_uniform_starts(2048, 1 * kMiB, small_total);
        const SimResult rD = simulate_pin_retries(small_total, 512 * kMiB, 1024 * kMiB, 400 * kMiB, 64, 512, 1 * kMiB, small_starts, 300 * kMiB);
        CHECK(rD.ok);
        CHECK(rD.final_plan.total_pinned_bytes() <= 300 * kMiB);
        CHECK(rD.final_plan.ring_slots >= 64);
        for (size_t i = 1; i < rD.held_trace.size(); ++i) CHECK(rD.held_trace[i] < rD.held_trace[i - 1]);
    }

    if (g_bad == 0) {
        std::printf("q4_elastic_pin_plan_test: ok\n");
    }
    return g_bad == 0 ? 0 : 1;
}
