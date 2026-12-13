// src/core/low_vram_rules_test.cpp - pure unit tests for Track 6A low-VRAM (<= 13 GiB) rules (no GPU needed).
#include "strata/core/low_vram_rules.hpp"

#include <cstdio>
#include <cstdlib>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;

    // 1. Automatic non-vision VRAM reserve on discrete <= 12.5 GiB GPUs
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 8 * GiB) == kLowVram8ReserveMib);
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 8 * GiB - (128ull << 20)) == kLowVram8ReserveMib);
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 10 * GiB) == kLowVram12ReserveMib);
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 12 * GiB) == kLowVram12ReserveMib);
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 16 * GiB) == 700);
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 24 * GiB) == 700);
    CHECK(low_vram_auto_reserve_mib(true, true, 700, 8 * GiB) == 700);      // explicit reserve kept
    CHECK(low_vram_auto_reserve_mib(true, false, 2100, 8 * GiB) == 2100);   // vision reserve kept
    CHECK(low_vram_auto_reserve_mib(false, false, 700, 8 * GiB) == 700);    // iGPU untouched
    CHECK(low_vram_auto_reserve_mib(true, false, 700, 0) == 700);           // unknown VRAM untouched

    // 2. Tiny-cache (< 25%) adapt_swaps dampening
    constexpr int64_t kTotal = 48 * 512;  // 24,576
    CHECK(low_vram_adapt_swaps(96, false, 0, kTotal) == 0);        // 0-slot 4 GB mode
    CHECK(low_vram_adapt_swaps(96, false, 1400, kTotal) == 16);    // 5.7% (8 GB RTX 3070)
    CHECK(low_vram_adapt_swaps(96, false, 2560, kTotal) == 16);    // 10.4% (12 GB RTX 4070 Ti / 5070)
    CHECK(low_vram_adapt_swaps(96, false, 4500, kTotal) == 32);    // 18.3% (16 GB)
    CHECK(low_vram_adapt_swaps(96, false, 7000, kTotal) == 96);    // 28.5% (>= 25% untouched)
    CHECK(low_vram_adapt_swaps(96, true, 1400, kTotal) == 96);     // explicit --adapt-swaps kept
    CHECK(low_vram_adapt_swaps(12, false, 1400, kTotal) == 12);    // never raises smaller value
    CHECK(low_vram_adapt_swaps(0, false, 1400, kTotal) == 0);

    // 2b. since 0.2.21 the tiny-cache rules (2 and 3) only run with STRATA_TINY_CACHE=1 (RTX 5080, 12.2% cache: -22% decode with them on)
    CHECK(!tiny_cache_rules_enabled(nullptr));
    CHECK(!tiny_cache_rules_enabled(""));
    CHECK(!tiny_cache_rules_enabled("0"));
    CHECK(!tiny_cache_rules_enabled("on"));
    CHECK(tiny_cache_rules_enabled("1"));

    // 3. Zipf-head profile pinning on tiny caches (< 25% resident)
    CHECK(low_vram_pin_slots(0, kTotal, nullptr) == 0);
    CHECK(low_vram_pin_slots(1400, kTotal, nullptr) == 350);       // 25% of 1400
    CHECK(low_vram_pin_slots(2560, kTotal, nullptr) == 640);       // 25% of 2560
    CHECK(low_vram_pin_slots(7000, kTotal, nullptr) == 0);         // >= 25% resident: off by default
    CHECK(low_vram_pin_slots(1400, kTotal, "0") == 0);             // explicit off
    CHECK(low_vram_pin_slots(1400, kTotal, "0.5") == 700);         // explicit 50%
    CHECK(low_vram_pin_slots(1400, kTotal, "0.99") == 1050);       // clamped to 75%

    // 4. Auto STRATA_L3_PF=1 (<= 13 GiB, > 50% host experts, >= 8 workers)
    CHECK(l3_pf_auto_default(nullptr, 12 * GiB, 2560, kTotal, 9));       // 12 GB + 9 workers: ON
    CHECK(l3_pf_auto_default(nullptr, 8 * GiB, 1400, kTotal, 8));        // 8 GB + 8 workers: ON
    CHECK(!l3_pf_auto_default(nullptr, 8 * GiB, 1400, kTotal, 5));       // 5 workers: OFF (static slice hurts)
    CHECK(!l3_pf_auto_default(nullptr, 12 * GiB, 2039, kTotal, 5));      // 5 workers (owner): OFF
    CHECK(!l3_pf_auto_default(nullptr, 16 * GiB, 4000, kTotal, 16));     // > 13 GiB: OFF
    CHECK(!l3_pf_auto_default(nullptr, 12 * GiB, 13000, kTotal, 16));    // >= 50% VRAM resident: OFF
    CHECK(l3_pf_auto_default("1", 24 * GiB, 24000, kTotal, 4));          // explicit =1 wins
    CHECK(!l3_pf_auto_default("0", 12 * GiB, 2560, kTotal, 16));         // explicit =0 wins

    // 4b. STRATA_POOL_STATIC with L3 prefetch (l3_pf_static_plan): the default keeps static slices on every CPU; only an
    //     explicit value changes them (=0 decouples the prefetch, keeping dynamic STRATA_POOL_DEP).  The NUMA split and a
    //     single worker (prefetch_ready false) never prefetch.
    {
        // read the way generate.cpp reads it
        auto plan_env = [](const char* st, bool want_pf, bool native, bool ready) {
#if defined(_WIN32)
            _putenv_s("STRATA_POOL_STATIC", st ? st : "");
#else
            if (st) setenv("STRATA_POOL_STATIC", st, 1); else unsetenv("STRATA_POOL_STATIC");
#endif
            return l3_pf_static_plan(std::getenv("STRATA_POOL_STATIC"), want_pf, native, ready);
        };
        // unset / empty: static slices with the prefetch (the default, hybrid CPUs included: no hybrid input at all)
        for (const char* st : {(const char*) nullptr, ""}) {
            const L3PfStaticPlan p = plan_env(st, true, true, true);
            CHECK(p.want_static && p.static_on && p.prefetch && !p.decoupled && !p.say_off);
            const L3PfStaticPlan q = plan_env(st, false, true, true);
            CHECK(!q.want_static && !q.static_on && !q.prefetch && !q.decoupled && !q.say_off);
        }
        // explicit 0: prefetch decoupled from the slices
        {
            const L3PfStaticPlan p = plan_env("0", true, true, true);
            CHECK(!p.want_static && !p.static_on && p.prefetch && p.decoupled && !p.say_off);
            const L3PfStaticPlan q = plan_env("0", false, true, true);
            CHECK(!q.want_static && !q.prefetch && !q.decoupled && !q.say_off);
        }
        // an unparseable value counts as 0, as before (std::atoi); an empty one as unset
        {
            const L3PfStaticPlan p = plan_env("abc", true, true, true);
            CHECK(!p.want_static && p.prefetch && p.decoupled);
        }
        // explicit non-zero: static slices, with or without the prefetch
        for (const char* st : {"1", "2"}) {
            const L3PfStaticPlan p = plan_env(st, true, true, true);
            CHECK(p.want_static && p.static_on && p.prefetch && !p.decoupled && !p.say_off);
            const L3PfStaticPlan q = plan_env(st, false, true, true);
            CHECK(q.want_static && q.static_on && !q.prefetch && !q.decoupled && !q.say_off);
        }
        // the NUMA split or one worker (not ready): no prefetch and no slices; the off line only when the slices were not asked
        for (const char* st : {(const char*) nullptr, "", "0", "1"}) {
            const L3PfStaticPlan p = plan_env(st, true, true, false);
            CHECK(!p.static_on && !p.prefetch && !p.decoupled);
            CHECK(p.say_off == (st != nullptr && st[0] == '0'));
        }
        // --no-pool or a non-native pack: nothing
        for (const char* st : {(const char*) nullptr, "0", "1"}) {
            const L3PfStaticPlan p = plan_env(st, true, false, true);
            CHECK(!p.static_on && !p.prefetch && !p.decoupled && !p.say_off);
        }
        // the same decisions as generate.cpp made before (main 73dd2dc95), for every value, CPU and pool state
        for (const char* st : {(const char*) nullptr, "", "0", "00", "1", "2", "abc", "-1"})
            for (bool want_pf : {false, true}) for (bool native : {false, true}) for (bool ready : {false, true}) {
                const bool st_set = st != nullptr && st[0] != '\0';
                const bool explicit_off = st_set && std::atoi(st) == 0;
                const bool want_static = !explicit_off && (want_pf || (st_set && std::atoi(st) != 0));
                const bool static_slices = want_static && native && ready;
                const bool prefetch = want_pf && (static_slices || (explicit_off && native && ready));
                const bool say_off = !prefetch && want_pf && explicit_off && native;
                const L3PfStaticPlan p = l3_pf_static_plan(st, want_pf, native, ready);
                CHECK(p.want_static == want_static && p.static_on == static_slices && p.prefetch == prefetch &&
                      p.say_off == say_off && p.decoupled == (prefetch && !static_slices));
            }
#if defined(_WIN32)
        _putenv_s("STRATA_POOL_STATIC", "");
#else
        unsetenv("STRATA_POOL_STATIC");
#endif
    }

    // 5. #6128/#5915 Windows WDDM discrete free-VRAM safety floor
    CHECK(is_wddm_discrete(true, false, false));
    CHECK(!is_wddm_discrete(false, false, false));   // Linux
    CHECK(!is_wddm_discrete(true, true, false));     // Windows APU/UMA
    CHECK(!is_wddm_discrete(true, false, true));     // Windows TCC compute-only

    CHECK(wddm_vram_safety_floor_mib(24 * GiB) == 1280);
    CHECK(wddm_vram_safety_floor_mib(16 * GiB - (128ull << 20)) == 1280);  // 16 GB cards report ~15.9 GiB
    CHECK(wddm_vram_safety_floor_mib(12 * GiB) == 960);
    CHECK(wddm_vram_safety_floor_mib(10 * GiB) == 960);
    CHECK(wddm_vram_safety_floor_mib(8 * GiB) == 640);
    CHECK(wddm_vram_safety_floor_mib(6 * GiB) == 640);
    CHECK(wddm_vram_safety_floor_mib(4 * GiB) == 448);
    CHECK(wddm_vram_safety_floor_mib(0) == 0);

    CHECK(wddm_effective_reserve_mib(true, false, false, 700, 16 * GiB) == 1280);
    CHECK(wddm_effective_reserve_mib(true, false, false, 700, 12 * GiB) == 960);
    CHECK(wddm_effective_reserve_mib(true, false, false, 700, 8 * GiB) == 700);    // 700 >= 640 kept
    CHECK(wddm_effective_reserve_mib(true, false, false, 480, 8 * GiB) == 640);    // never below 640 on 8 GB WDDM
    CHECK(wddm_effective_reserve_mib(true, false, false, 300, 4 * GiB) == 448);
    CHECK(wddm_effective_reserve_mib(true, true, true, 700, 24 * GiB) == 1280);    // #6128 legacy vision --vram-reserve-mib 700 raised
    CHECK(wddm_effective_reserve_mib(true, true, false, 500, 24 * GiB) == 500);    // explicit non-vision user reserve respected
    CHECK(wddm_effective_reserve_mib(true, true, true, 1500, 24 * GiB) == 1500);   // larger user reserve kept
    CHECK(wddm_effective_reserve_mib(true, false, false, 2560, 16 * GiB) == 2560); // Windows HIP 2560 floor preserved
    CHECK(wddm_effective_reserve_mib(true, false, false, 700, 16 * GiB, "0") == 700); // STRATA_WDDM_VRAM_FLOOR=0 opt-out
    CHECK(wddm_effective_reserve_mib(false, false, false, 700, 16 * GiB) == 700);  // Linux/TCC/UMA untouched

    CHECK(wddm_late_alloc_mib(true, false) == 192);
    CHECK(wddm_late_alloc_mib(true, false) >= 134 + 50);   // measured late allocation (RTX 5070, WDDM) plus a margin: the card ends at the reserve or more
    CHECK(wddm_late_alloc_mib(true, false) <= wddm_late_alloc_mib(false, false));   // never more than the plain rule's price (#6836)
    CHECK(wddm_late_alloc_mib(false, false) == 256);
    CHECK(wddm_late_alloc_mib(true, true) == 0);

    // 6. Opt-in STRATA_WDDM_SHRINK_FLOOR=1 policy (off by default to preserve main's 300 MiB shrink)
    CHECK(!wddm_shrink_floor_enabled(nullptr));
    CHECK(!wddm_shrink_floor_enabled(""));
    CHECK(!wddm_shrink_floor_enabled("0"));
    CHECK(!wddm_shrink_floor_enabled("10"));
    CHECK(!wddm_shrink_floor_enabled("true"));
    CHECK(wddm_shrink_floor_enabled("1"));

    {
        const WddmShrinkPolicy def8 = wddm_shrink_policy(true, 8 * GiB, nullptr, nullptr);
        CHECK(!def8.floor_active && def8.min_reserve_mib == 300);
        const WddmShrinkPolicy off8 = wddm_shrink_policy(true, 8 * GiB, nullptr, "0");
        CHECK(!off8.floor_active && off8.min_reserve_mib == 300);
        const WddmShrinkPolicy on8 = wddm_shrink_policy(true, 8 * GiB, nullptr, "1");
        CHECK(on8.floor_active && on8.min_reserve_mib == 640);
        const WddmShrinkPolicy on16 = wddm_shrink_policy(true, 16 * GiB, nullptr, "1");
        CHECK(on16.floor_active && on16.min_reserve_mib == 1280);
        const WddmShrinkPolicy on4 = wddm_shrink_policy(true, 4 * GiB, nullptr, "1");
        CHECK(on4.floor_active && on4.min_reserve_mib == 448);
        const WddmShrinkPolicy dis = wddm_shrink_policy(true, 8 * GiB, "0", "1");
        CHECK(!dis.floor_active && dis.min_reserve_mib == 300);  // STRATA_WDDM_VRAM_FLOOR=0 overrides opt-in
        const WddmShrinkPolicy linux_p = wddm_shrink_policy(false, 8 * GiB, nullptr, "1");
        CHECK(!linux_p.floor_active && linux_p.min_reserve_mib == 300);  // non-WDDM untouched
        const WddmShrinkPolicy zero_v = wddm_shrink_policy(true, 0, nullptr, "1");
        CHECK(!zero_v.floor_active && zero_v.min_reserve_mib == 300);
    }

    if (fails == 0) std::printf("low_vram_rules_test: ok\n");
    return fails ? 1 : 0;
}
