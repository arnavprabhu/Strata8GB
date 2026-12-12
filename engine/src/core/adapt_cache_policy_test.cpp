// src/core/adapt_cache_policy_test.cpp - unit tests for unified adaptive cache policy resolver (no GPU needed).
#include "strata/core/adapt_cache_policy.hpp"

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static bool nearf(float a, float b) { return std::fabs(a - b) < 1e-5f; }

int main() {
    using namespace strata::core;
    constexpr int64_t kTotal = 48 * 512;  // 24,576 total (layer, expert) pairs
    // Representative slot counts across all 5 residency bands:
    constexpr int64_t kSlotsLt12_5   = 2560;   // 10.4% (< 12.5%)
    constexpr int64_t kSlots12_5To15 = 3400;   // 13.8% (12.5%..15%)
    constexpr int64_t kSlots15To25   = 4500;   // 18.3% (15%..25%)
    constexpr int64_t kSlots25To65   = 7373;   // 30.0% (25%..65%)
    constexpr int64_t kSlotsGt65     = 18000;  // 73.2% (> 65%)

    auto make_in = [&](int64_t slots, bool cuda_default) {
        AdaptCachePolicyInput in;
        in.resident_slots = slots;
        in.total_experts = kTotal;
        in.adapt_mid_default = cuda_default;
        return in;
    };

    // 1. Default behavior (STRATA_TINY_CACHE unset, STRATA_ADAPT_MID unset, STRATA_CACHE_PIN_FRAC unset)
    //    CUDA (adapt_mid_default=true): 15%..65% -> 2 / 192 / 0.92; outside -> 4 / 96 / 0.70; pin_slots = 0.
    {
        auto p = resolve_adapt_cache_policy(make_in(kSlotsLt12_5, true));
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);

        p = resolve_adapt_cache_policy(make_in(kSlots12_5To15, true));
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied);

        p = resolve_adapt_cache_policy(make_in(kSlots15To25, true));
        CHECK(p.adapt_every == 2 && p.adapt_swaps == 192 && nearf(p.adapt_decay, 0.92f));
        CHECK(p.pin_slots == 0 && p.mid_coverage_applied && !p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);

        p = resolve_adapt_cache_policy(make_in(kSlots25To65, true));
        CHECK(p.adapt_every == 2 && p.adapt_swaps == 192 && nearf(p.adapt_decay, 0.92f));
        CHECK(p.pin_slots == 0 && p.mid_coverage_applied && !p.tiny_cache_swaps_applied);

        p = resolve_adapt_cache_policy(make_in(kSlotsGt65, true));
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied);
    }

    //    HIP (adapt_mid_default=false): 4 / 96 / 0.70 across all bands when env vars unset.
    for (int64_t slots : {kSlotsLt12_5, kSlots12_5To15, kSlots15To25, kSlots25To65, kSlotsGt65}) {
        auto p = resolve_adapt_cache_policy(make_in(slots, false));
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);
    }

    // 2. STRATA_TINY_CACHE=1 across all 5 bands on CUDA and HIP
    //    < 12.5%: 16 swaps, every 4, decay 0.70, pin 25%
    //    12.5%..15%: 32 swaps, every 4, decay 0.70, pin 25%
    //    15%..25%: 32 swaps (overrides default CUDA mid-coverage!), every 4, decay 0.70, pin 25%, no conflict
    //    25%..65%: tiny-cache does not apply; CUDA -> 2/192/0.92, HIP -> 4/96/0.70, pin 0
    //    > 65%: neither applies; 4/96/0.70, pin 0
    for (bool cuda_default : {true, false}) {
        auto in = make_in(kSlotsLt12_5, cuda_default);
        in.tiny_cache_env = "1";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 16 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 640 && !p.mid_coverage_applied && p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);

        in = make_in(kSlots12_5To15, cuda_default);
        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 32 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 850 && !p.mid_coverage_applied && p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);

        in = make_in(kSlots15To25, cuda_default);
        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 32 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 1125 && !p.mid_coverage_applied && p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);

        in = make_in(kSlots25To65, cuda_default);
        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        if (cuda_default) {
            CHECK(p.adapt_every == 2 && p.adapt_swaps == 192 && nearf(p.adapt_decay, 0.92f));
            CHECK(p.mid_coverage_applied);
        } else {
            CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
            CHECK(!p.mid_coverage_applied);
        }
        CHECK(p.pin_slots == 0 && !p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);

        in = make_in(kSlotsGt65, cuda_default);
        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);
    }

    // 3. Explicit STRATA_ADAPT_MID=1 + STRATA_TINY_CACHE=1 conflict in 15%..25% band
    for (bool cuda_default : {true, false}) {
        auto in = make_in(kSlots15To25, cuda_default);
        in.tiny_cache_env = "1";
        in.adapt_mid_env = "1";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 2 && p.adapt_swaps == 192 && nearf(p.adapt_decay, 0.92f));
        CHECK(p.mid_coverage_applied && !p.tiny_cache_swaps_applied && p.conflict_mid_vs_tiny);
        CHECK(p.pin_slots == 1125);  // pinning still active unless STRATA_CACHE_PIN_FRAC=0
    }

    //    No conflict below 15% even if both are set (mid-coverage does not apply < 15%)
    {
        auto in = make_in(kSlots12_5To15, true);
        in.tiny_cache_env = "1";
        in.adapt_mid_env = "1";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 32 && nearf(p.adapt_decay, 0.70f));
        CHECK(!p.mid_coverage_applied && p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);
    }

    //    STRATA_ADAPT_MID=0 with STRATA_TINY_CACHE=1 in 15%..25%: tiny-cache wins cleanly without conflict
    {
        auto in = make_in(kSlots15To25, true);
        in.tiny_cache_env = "1";
        in.adapt_mid_env = "0";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 32 && nearf(p.adapt_decay, 0.70f));
        CHECK(!p.mid_coverage_applied && p.tiny_cache_swaps_applied && !p.conflict_mid_vs_tiny);
    }

    //    STRATA_ADAPT_MID=1 on HIP in 25%..65%: enables mid-coverage
    {
        auto in = make_in(kSlots25To65, false);
        in.adapt_mid_env = "1";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 2 && p.adapt_swaps == 192 && nearf(p.adapt_decay, 0.92f));
        CHECK(p.mid_coverage_applied && !p.conflict_mid_vs_tiny);
    }

    // 4. Explicit CLI overrides always win across all tiers and env vars
    {
        auto in = make_in(kSlots15To25, true);
        in.adapt_every = 8;
        in.adapt_every_given = true;
        in.adapt_swaps = 64;
        in.adapt_swaps_given = true;
        in.adapt_decay = 0.85f;
        in.adapt_decay_given = true;
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 8 && p.adapt_swaps == 64 && nearf(p.adapt_decay, 0.85f));

        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 8 && p.adapt_swaps == 64 && nearf(p.adapt_decay, 0.85f));

        in.adapt_mid_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 8 && p.adapt_swaps == 64 && nearf(p.adapt_decay, 0.85f));
        CHECK(p.conflict_mid_vs_tiny);
    }

    //    Partial CLI overrides: only given flags stay locked, unset ones follow resolved policy
    {
        auto in = make_in(kSlots15To25, true);
        in.adapt_swaps = 48;
        in.adapt_swaps_given = true;
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 2 && p.adapt_swaps == 48 && nearf(p.adapt_decay, 0.92f));
    }

    // 5. STRATA_CACHE_PIN_FRAC standalone and opt-out
    {
        auto in = make_in(kSlots15To25, true);
        in.pin_frac_env = "0.25";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 2 && p.adapt_swaps == 192 && nearf(p.adapt_decay, 0.92f));
        CHECK(p.pin_slots == 1125);

        in = make_in(kSlots15To25, true);
        in.tiny_cache_env = "1";
        in.pin_frac_env = "0";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_swaps == 32 && p.pin_slots == 0);
    }

    // 6. Edge cases: all_experts_resident, 0-slot cache, adaptive disabled
    {
        auto in = make_in(kSlots15To25, true);
        in.all_experts_resident = true;
        in.tiny_cache_env = "1";
        auto p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 4 && p.adapt_swaps == 96 && nearf(p.adapt_decay, 0.70f));
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied);

        in = make_in(0, true);
        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.pin_slots == 0 && !p.mid_coverage_applied && !p.tiny_cache_swaps_applied);

        in = make_in(kSlots15To25, true);
        in.adapt_every = 0;
        in.tiny_cache_env = "1";
        p = resolve_adapt_cache_policy(in);
        CHECK(p.adapt_every == 0 && p.adapt_swaps == 96 && p.pin_slots == 1125);
    }

    // 7. Shared profile-pinning helper & eviction guard
    {
        constexpr int64_t kLayers = 2, kExperts = 4;
        std::vector<int32_t> host_res(kLayers * kExperts, -1);
        host_res[0 * kExperts + 1] = 0;  // resident
        host_res[0 * kExperts + 3] = 1;  // resident
        host_res[1 * kExperts + 2] = 2;  // resident

        std::vector<std::pair<int32_t, int32_t>> profile = {
            {0, 0},  // not resident -> skipped
            {0, 1},  // resident -> pinned #1
            {0, 1},  // duplicate -> skipped
            {1, 2},  // resident -> pinned #2
            {0, 3},  // resident -> beyond pin_slots=2
            {-1, 0}, // out of bounds -> skipped
            {0, 99}, // out of bounds -> skipped
        };

        std::vector<uint8_t> mask;
        const int64_t ct = build_pinned_pair_mask(profile, host_res, kExperts, kLayers * kExperts, 2, mask);
        CHECK(ct == 2);
        CHECK(mask.size() == (size_t) (kLayers * kExperts));
        CHECK(!is_pair_pinned(mask, kExperts, 0, 0));
        CHECK(is_pair_pinned(mask, kExperts, 0, 1));
        CHECK(!is_pair_pinned(mask, kExperts, 0, 3));
        CHECK(is_pair_pinned(mask, kExperts, 1, 2));
        CHECK(!is_pair_pinned(mask, kExperts, -1, 0));
        CHECK(!is_pair_pinned(mask, kExperts, 0, 99));

        // 0 pin_slots clears mask
        CHECK(build_pinned_pair_mask(profile, host_res, kExperts, kLayers * kExperts, 0, mask) == 0);
        CHECK(mask.empty());
        CHECK(!is_pair_pinned(mask, kExperts, 0, 1));
    }

    if (fails == 0) std::printf("adapt_cache_policy_test: OK\n");
    return fails == 0 ? 0 : 1;
}
