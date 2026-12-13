// src/core/auto_cache_test.cpp - the automatic expert cache's slot rule and its fallbacks (include/strata/core/auto_cache.hpp).
//
// The fallbacks were moved out of generate.cpp without changing what they print or size.  The `main_*` functions below are the
// inline code of fork main 73dd2dc95 (engine/src/program/generate.cpp, the `o.expert_cache < 0` block), copied with only the
// variables renamed to arguments; every rule in the header is checked against them over a grid, a seeded sweep and the
// boundaries where a fallback starts or stops applying (Linux, Windows WDDM, STRATA_DEFAULTS=026, refusals included).
#include "strata/core/auto_cache.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/program/owned_prefill_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr int64_t MiB = 1ll << 20;

// ---- fork main 73dd2dc95, inline (the oracle) ----
struct MainInitial { int64_t slots; bool late_priced; int64_t post_late_b; int64_t post_extra_b; };
// const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
int64_t main_reserve(int vram_reserve_mib, int64_t prefill_mib, int64_t mtp_bind, int64_t pipe_first) {
    return (((int64_t) vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
}
MainInitial main_initial(int64_t free_b, int vram_reserve_mib, int64_t prefill_mib, int64_t mtp_bind, int64_t pipe_first,
                         int64_t blob, int64_t min_slots, int64_t profile_size, bool wddm_discrete, bool d026) {
    const int64_t reserve = main_reserve(vram_reserve_mib, prefill_mib, mtp_bind, pipe_first);
    const int64_t late_mib = wddm_late_alloc_mib(wddm_discrete, d026, kLateAllocMib);
    AutoCacheSlots auto_slots = auto_cache_slots(free_b, reserve, blob, min_slots, late_mib);
    MainInitial m{};
    m.post_late_b = auto_slots.late_priced ? (late_mib << 20) : 0;
    m.post_extra_b = (prefill_mib << 20) + mtp_bind + m.post_late_b;
    int64_t slots = auto_slots.slots;
    if (profile_size > 0) slots = std::min<int64_t>(slots, profile_size);
    m.slots = slots;
    m.late_priced = auto_slots.late_priced;
    return m;
}
int64_t main_tight(int64_t free_b, int64_t reserve, int64_t blob, int64_t min_slots, int64_t profile_size, bool d026) {
    AutoCacheSlots auto_slots = auto_cache_slots(free_b, reserve, blob, min_slots, d026 ? 0 : kLateAllocMib);
    int64_t s3 = auto_slots.slots;
    if (profile_size > 0) s3 = std::min<int64_t>(s3, profile_size);
    return std::max<int64_t>(s3, 0);
}
struct MainShrink { bool applied; int r; int64_t slots; };
MainShrink main_shrink(int64_t free_b, int vram_reserve_mib, int64_t prefill_mib, int64_t mtp_bind, int64_t pipe_first,
                       int64_t blob, int64_t min_slots, int64_t profile_size) {
    constexpr int kSmallReserveMibMain = 300;
    MainShrink m{false, vram_reserve_mib, 0};
    if (vram_reserve_mib > kSmallReserveMibMain) {
        const int64_t fit_mib = (free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
        if (fit_mib >= kSmallReserveMibMain) {
            const int r = (int) std::min<int64_t>(fit_mib, vram_reserve_mib);
            int64_t s2 = (free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
            if (profile_size > 0) s2 = std::min<int64_t>(s2, profile_size);
            m = {true, r, s2};
        }
    }
    return m;
}
struct MainHead { int64_t slots; bool adapted; int reserve; };
MainHead main_head(int64_t free_b, int64_t reserve, int vram_reserve_mib, int64_t prefill_mib, int64_t mtp_bind, int64_t pipe_first,
                   int64_t blob, int64_t min_slots, int64_t profile_size, bool d026) {
    constexpr int kSmallReserveMibMain = 300;
    MainHead m{0, false, vram_reserve_mib};
    AutoCacheSlots a2 = auto_cache_slots(free_b, reserve, blob, min_slots, d026 ? 0 : kLateAllocMib);
    int64_t s4 = a2.slots;
    if (profile_size > 0) s4 = std::min<int64_t>(s4, profile_size);
    if (s4 < min_slots && m.reserve > kSmallReserveMibMain) {
        const int64_t fit_mib = (free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
        if (fit_mib >= kSmallReserveMibMain) {
            const int r = (int) std::min<int64_t>(fit_mib, m.reserve);
            s4 = (free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
            if (profile_size > 0) s4 = std::min<int64_t>(s4, profile_size);
            m.reserve = r;
            m.adapted = true;
        }
    }
    m.slots = std::max<int64_t>(s4, 0);
    return m;
}
int64_t main_short(int64_t free_b, int vram_reserve_mib, bool reserve_given, int64_t prefill_mib, int64_t mtp_bind, int64_t pipe_first,
                   int64_t blob, int64_t min_slots) {
    constexpr int kSmallReserveMibMain = 300;
    const int64_t at_reserve = reserve_given ? vram_reserve_mib : std::min(vram_reserve_mib, kSmallReserveMibMain);
    const int64_t need_b = (((int64_t) at_reserve + prefill_mib) << 20) + mtp_bind + pipe_first + min_slots * blob;
    return std::max<int64_t>(1, (need_b - free_b + (1 << 20) - 1) >> 20);
}

struct Case {
    int64_t free_b; int reserve; int64_t prefill; int64_t mtp; int64_t pipe; int64_t blob; int64_t min_slots; int64_t profile;
    bool wddm; bool d026; bool given;
};
int64_t mismatches = 0;
const char* where = "";
void expect(bool ok, const Case& c, const char* what) {
    ++checks;
    if (ok) return;
    if (++mismatches <= 10)
        std::fprintf(stderr, "MISMATCH (%s) %s: free=%lld reserve=%d prefill=%lld mtp=%lld pipe=%lld blob=%lld min=%lld profile=%lld wddm=%d 026=%d given=%d\n",
                     where, what, (long long) c.free_b, c.reserve, (long long) c.prefill, (long long) c.mtp, (long long) c.pipe,
                     (long long) c.blob, (long long) c.min_slots, (long long) c.profile, (int) c.wddm, (int) c.d026, (int) c.given);
}
// One case through every rule, against main.
void parity(const Case& c) {
    const int64_t late = wddm_late_alloc_mib(c.wddm, c.d026, kLateAllocMib);
    AutoCacheBudget b = make_auto_cache_budget(c.reserve, c.prefill, c.mtp, c.pipe, late);
    const int64_t reserve = main_reserve(c.reserve, c.prefill, c.mtp, c.pipe);
    expect(b.reserve_b == reserve, c, "reserve bytes");
    const MainInitial mi = main_initial(c.free_b, c.reserve, c.prefill, c.mtp, c.pipe, c.blob, c.min_slots, c.profile, c.wddm, c.d026);
    const AutoCacheSlots s = plan_initial_slots(b, c.free_b, c.blob, c.min_slots, c.profile);
    expect(s.slots == mi.slots && s.late_priced == mi.late_priced, c, "first sizing");
    expect(b.post_cache_late_b == mi.post_late_b && b.post_cache_extra_b == mi.post_extra_b, c, "post-cache figures");
    const AutoCacheBudget after_first = b;
    expect(plan_tight_loan_slots(b, c.free_b, c.blob, c.min_slots, c.profile, c.d026) ==
               main_tight(c.free_b, reserve, c.blob, c.min_slots, c.profile, c.d026), c, "tight loan");
    if (c.reserve > (int) kSmallReserveMib) {   // the caller's guard, as on main
        const MainShrink ms = main_shrink(c.free_b, c.reserve, c.prefill, c.mtp, c.pipe, c.blob, c.min_slots, c.profile);
        const ReserveShrink rs = plan_reserve_shrink(b, c.free_b, c.blob, c.min_slots, c.reserve, c.profile);
        expect(rs.applied == ms.applied, c, "reserve shrink applies");
        if (ms.applied) expect(rs.reserve_mib == ms.r && rs.slots == ms.slots, c, "reserve shrink figures");
    } else {
        expect(!plan_reserve_shrink(b, c.free_b, c.blob, c.min_slots, c.reserve, c.profile).applied, c, "no shrink at or under 300 MiB");
    }
    const MainHead mh = main_head(c.free_b, reserve, c.reserve, c.prefill, c.mtp, c.pipe, c.blob, c.min_slots, c.profile, c.d026);
    const HeadToHostPlan hh = plan_head_to_host(b, c.free_b, c.blob, c.min_slots, c.reserve, c.profile, c.d026);
    expect(hh.slots == mh.slots && hh.reserve_shrunk == mh.adapted && hh.reserve_mib == mh.reserve, c, "head to host");
    expect(auto_cache_short_mib(b, c.free_b, c.blob, c.min_slots, c.reserve, c.given) ==
               main_short(c.free_b, c.reserve, c.given, c.prefill, c.mtp, c.pipe, c.blob, c.min_slots), c, "refusal short MiB");
    expect(b.reserve_b == after_first.reserve_b && b.post_cache_extra_b == after_first.post_cache_extra_b &&
               b.post_cache_late_b == after_first.post_cache_late_b, c, "fallbacks leave the first sizing's figures");
}

uint64_t lcg = 0x9e3779b97f4a7c15ull;
uint64_t next_rand() { lcg = lcg * 6364136223846793005ull + 1442695040888963407ull; return lcg >> 17; }
}

int main() {
    // ---- the slot rule (unchanged from main) ----
    {
        const int64_t blob = 2560ll * 1024;   // 2.5 MiB
        const int64_t min_slots = 300;
        // the A4000 of #4474: 9951 MiB free after the weights, 700 reserved + 184 draft head
        const int64_t free_b = 9951 * MiB, reserve_b = (700 + 184) * MiB;
        const AutoCacheSlots a = auto_cache_slots(free_b, reserve_b, blob, min_slots);
        const AutoCacheSlots plain = auto_cache_slots(free_b, reserve_b, blob, min_slots, 0);
        check(a.late_priced && !plain.late_priced, "the late allocation is priced by default and off with late_mib 0");
        check(plain.slots == (free_b - reserve_b) / blob, "late_mib 0 is the old sizing");
        check(a.slots == (free_b - reserve_b - kLateAllocMib * MiB) / blob, "the cache leaves reserve + late allocation");
        check(plain.slots - a.slots == kLateAllocMib * MiB / blob || plain.slots - a.slots == kLateAllocMib * MiB / blob + 1,
              "256 MiB fewer bytes: about 100 slots of 2.5 MiB");
        check(free_b - a.slots * blob - (184 + 244) * MiB >= 700 * MiB - blob, "the end free is the reserve, not 241 MiB under it");
        const AutoCacheSlots small = auto_cache_slots(1200 * MiB, 700 * MiB, blob, min_slots);
        check(!small.late_priced && small.slots == (500 * MiB) / blob, "a card that cannot spare it keeps the old number");
        const AutoCacheSlots tiny = auto_cache_slots(900 * MiB, 700 * MiB, blob, min_slots);
        check(!tiny.late_priced && tiny.slots == 80, "less than min_slots stays as it was");
        check(auto_cache_slots(500 * MiB, 700 * MiB, blob, min_slots).slots == 0, "a negative room is no slots");
        check(auto_cache_slots(1000 * MiB, 700 * MiB, 0, min_slots).slots == 0, "no blob size: no slots, no division");
        const int64_t edge_free = reserve_b + (kLateAllocMib * MiB) + min_slots * blob;
        check(auto_cache_slots(edge_free, reserve_b, blob, min_slots).late_priced, "exactly min_slots after the late allocation: priced");
        check(!auto_cache_slots(edge_free - 1, reserve_b, blob, min_slots).late_priced, "one byte less: the old sizing");
    }

    const int64_t blob = 2560ll * 1024;
    // ---- named cases: what an 8 GB card sees ----
    {
        // Linux 8 GB, 640 MiB reserve, 184 MiB draft head, room to spare: 256 MiB late priced, post-cache = head + late
        AutoCacheBudget b = make_auto_cache_budget(640, 0, 184 * MiB, 0, wddm_late_alloc_mib(false, false, kLateAllocMib));
        const AutoCacheSlots s = plan_initial_slots(b, 3000 * MiB, blob, 300, 0);
        check(s.late_priced && s.slots == (3000 - 640 - 184 - 256) * MiB / blob, "Linux: 256 MiB late priced in the first sizing");
        check(b.post_cache_late_b == 256 * MiB && b.post_cache_extra_b == (184 + 256) * MiB, "Linux: post-cache = head + late");
    }
    {
        // Windows WDDM 8 GB: the reserve was raised to the 640 MiB floor before sizing; 192 MiB late in the first sizing only
        const int wres = wddm_effective_reserve_mib(true, false, false, 450, 8ull << 30, nullptr);
        check(wres == 640, "WDDM 8 GB floor is 640 MiB");
        AutoCacheBudget b = make_auto_cache_budget(wres, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const AutoCacheSlots s = plan_initial_slots(b, 3000 * MiB, blob, 300, 0);
        check(s.late_priced && b.post_cache_late_b == 192 * MiB, "WDDM: 192 MiB late in the first sizing");
        // the tighter loan and the head-on-host retry price 256 MiB on WDDM too, as main did
        const int64_t free_t = b.reserve_b + 256 * MiB + 40 * blob;
        check(plan_tight_loan_slots(b, free_t, blob, 40, 0, false) == 40, "WDDM tight loan prices kLateAllocMib (256), not 192");
        check(plan_tight_loan_slots(b, free_t - 1, blob, 40, 0, false) == (free_t - 1 - b.reserve_b) / blob,
              "one byte less: the tight loan drops the late allocation");
        check(plan_head_to_host(b, free_t, blob, 40, wres, 0, false).slots == 40, "WDDM head on host prices 256 MiB too");
        // the shrink may still go to 300 MiB, under the WDDM floor, as on main
        const int64_t free_s = (300 * MiB) + 184 * MiB + 300 * blob;
        const ReserveShrink rs = plan_reserve_shrink(b, free_s, blob, 300, wres, 0);
        check(rs.applied && rs.reserve_mib == 300 && rs.slots == 300, "WDDM: the shrink reaches 300 MiB, as before");
        // Default policy (STRATA_WDDM_SHRINK_FLOOR unset) matches main (300 MiB, late=0); opt-in (=1) enforces the 640 MiB floor
        const WddmShrinkPolicy pol_default = wddm_shrink_policy(true, 8ull << 30, nullptr, nullptr, kSmallReserveMib);
        check(!pol_default.floor_active && pol_default.min_reserve_mib == kSmallReserveMib,
              "WDDM default shrink policy stays at 300 MiB (main parity)");
        const WddmShrinkPolicy pol_optin = wddm_shrink_policy(true, 8ull << 30, nullptr, "1", kSmallReserveMib);
        check(pol_optin.floor_active && pol_optin.min_reserve_mib == 640,
              "STRATA_WDDM_SHRINK_FLOOR=1 activates 640 MiB floor on 8 GB WDDM");
        const ReserveShrink rs_optin = plan_reserve_shrink(b, free_s, blob, 300, wres, 0, pol_optin.min_reserve_mib,
                                                           pol_optin.floor_active ? b.late_mib : 0);
        check(!rs_optin.applied, "STRATA_WDDM_SHRINK_FLOOR=1: the shrink refuses to drop below the 640 MiB floor");
    }
    {
        // Opt-in STRATA_WDDM_SHRINK_FLOOR=1 when initial reserve > floor (8 GB default 700 MiB -> 640 MiB floor, +192 MiB late)
        const WddmShrinkPolicy pol8 = wddm_shrink_policy(true, 8ull << 30, nullptr, "1", kSmallReserveMib);
        const int64_t floor8 = pol8.min_reserve_mib;
        const int wres = wddm_effective_reserve_mib(true, false, false, 700, 8ull << 30, nullptr);
        check(wres == 700 && pol8.floor_active && floor8 == 640, "WDDM 8 GB keeps 700 MiB reserve above 640 MiB opt-in floor");
        AutoCacheBudget b = make_auto_cache_budget(wres, 150, 184 * MiB, 64 * MiB, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const int64_t free_at_floor = (floor8 + 150 + 192) * MiB + 184 * MiB + 64 * MiB + 300 * blob;
        // first sizing is below min_slots at 700 MiB reserve, so post_cache_late_b starts at 0
        (void) plan_initial_slots(b, free_at_floor, blob, 300, 0);
        check(b.post_cache_late_b == 0, "WDDM: first sizing below min_slots leaves post_cache_late_b at 0");
        const ReserveShrink rs = plan_reserve_shrink(b, free_at_floor, blob, 300, wres, 0, floor8, b.late_mib);
        check(rs.applied && rs.reserve_mib == 640 && rs.slots == 300, "WDDM opt-in: shrink stops at 640 MiB floor and prices 192 MiB late");
        // updating post-cache figures preserves the 192 MiB late allowance for downstream sized_slots / write-and-shrink loops
        b.post_cache_late_b = b.late_mib << 20;
        b.post_cache_extra_b = (b.prefill_mib << 20) + b.mtp_bind_b + b.post_cache_late_b;
        const int64_t want = (rs.reserve_mib << 20) + b.pipe_first_b + b.post_cache_extra_b;
        check(want == (640 + 150 + 192 + 184 + 64) * MiB, "WDDM opt-in: downstream want includes floor + prefill + mtp + pipe + 192 MiB late");
        // one byte less than floor + 192 MiB late: refuses rather than dropping below 640 MiB or omitting late_mib
        check(!plan_reserve_shrink(b, free_at_floor - 1, blob, 300, wres, 0, floor8, b.late_mib).applied,
              "WDDM opt-in: one byte under floor + late refuses to shrink");
        // intermediate fit between floor (640) and initial reserve (700)
        const int64_t free_mid = (670 + 150 + 192) * MiB + 184 * MiB + 64 * MiB + 300 * blob;
        const ReserveShrink rs_mid = plan_reserve_shrink(b, free_mid, blob, 300, wres, 0, floor8, b.late_mib);
        check(rs_mid.applied && rs_mid.reserve_mib == 670 && rs_mid.slots == 300, "WDDM opt-in: shrink picks 670 MiB between floor and reserve");
        // Windows HIP 16+ GB with STRATA_WDDM_SHRINK_FLOOR=1: 2560 MiB initial reserve shrinks down to 1280 MiB floor
        const WddmShrinkPolicy pol16 = wddm_shrink_policy(true, 16ull << 30, nullptr, "1", kSmallReserveMib);
        const int64_t floor16 = pol16.min_reserve_mib;
        check(pol16.floor_active && floor16 == 1280, "WDDM 16+ GB opt-in safety floor is 1280 MiB");
        AutoCacheBudget b16 = make_auto_cache_budget(2560, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const int64_t free_hip_floor = (floor16 + 192) * MiB + 184 * MiB + 300 * blob;
        const ReserveShrink rs_hip = plan_reserve_shrink(b16, free_hip_floor, blob, 300, 2560, 0, floor16, b16.late_mib);
        check(rs_hip.applied && rs_hip.reserve_mib == 1280 && rs_hip.slots == 300, "Windows HIP 16+ GB opt-in: shrink stops at 1280 MiB floor");
        check(!plan_reserve_shrink(b16, free_hip_floor - 1, blob, 300, 2560, 0, floor16, b16.late_mib).applied,
              "Windows HIP 16+ GB opt-in: refuses below 1280 MiB + 192 MiB late");
    }
    {
        // STRATA_WDDM_VRAM_FLOOR=0 overrides STRATA_WDDM_SHRINK_FLOOR=1 and keeps 300 MiB floor and late_mib = 0
        const int wres_off = wddm_effective_reserve_mib(true, false, false, 700, 8ull << 30, "0");
        const WddmShrinkPolicy pol_off = wddm_shrink_policy(true, 8ull << 30, "0", "1", kSmallReserveMib);
        check(wres_off == 700 && !pol_off.floor_active && pol_off.min_reserve_mib == kSmallReserveMib,
              "STRATA_WDDM_VRAM_FLOOR=0 disables opt-in shrink floor too");
        AutoCacheBudget b = make_auto_cache_budget(wres_off, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const int64_t free_300 = (300 * MiB) + 184 * MiB + 300 * blob;
        const ReserveShrink rs = plan_reserve_shrink(b, free_300, blob, 300, wres_off, 0, pol_off.min_reserve_mib, 0);
        check(rs.applied && rs.reserve_mib == 300 && rs.slots == 300, "STRATA_WDDM_VRAM_FLOOR=0: shrink reaches 300 MiB with late=0");
    }
    {
        // WDDM with STRATA_DEFAULTS=026: late_mib is 0, but the 640 MiB WDDM floor is still enforced
        const int64_t floor8 = wddm_vram_safety_floor_mib(8ull << 30);
        AutoCacheBudget b = make_auto_cache_budget(700, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, true, kLateAllocMib));
        check(b.late_mib == 0, "WDDM + 026: late_mib is 0");
        const int64_t free_640 = (640 * MiB) + 184 * MiB + 300 * blob;
        const ReserveShrink rs = plan_reserve_shrink(b, free_640, blob, 300, 700, 0, floor8, b.late_mib);
        check(rs.applied && rs.reserve_mib == 640 && rs.slots == 300, "WDDM + 026: shrink stops at 640 MiB without 192 MiB late");
        check(!plan_reserve_shrink(b, free_640 - 1, blob, 300, 700, 0, floor8, b.late_mib).applied,
              "WDDM + 026: one byte under 640 MiB still refuses");
    }
    {
        // plan_head_to_host forwards min_reserve_mib and late_mib to plan_reserve_shrink
        // 16+ GB Windows HIP (2560 MiB reserve > 1280 MiB floor + 192 MiB late): head-to-host triggers reserve shrink
        const int64_t floor16 = wddm_vram_safety_floor_mib(16ull << 30);
        AutoCacheBudget b16 = make_auto_cache_budget(2560, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const int64_t free_h_ok = (floor16 + 192) * MiB + 184 * MiB + 300 * blob;
        const HeadToHostPlan h_ok = plan_head_to_host(b16, free_h_ok, blob, 300, 2560, 0, false, floor16, b16.late_mib);
        check(h_ok.reserve_shrunk && h_ok.reserve_mib == 1280 && h_ok.slots == 300,
              "WDDM head to host: shrinks to 1280 MiB floor with 192 MiB late");
        const HeadToHostPlan h_low = plan_head_to_host(b16, free_h_ok - 1, blob, 300, 2560, 0, false, floor16, b16.late_mib);
        check(!h_low.reserve_shrunk && h_low.reserve_mib == 2560,
              "WDDM head to host: refuses shrink below 1280 MiB + 192 MiB late");
        // 8 GB WDDM (700 MiB reserve, 640 MiB floor + 192 MiB late): below 700 MiB refuses to shrink to 300 MiB
        const int64_t floor8 = wddm_vram_safety_floor_mib(8ull << 30);
        AutoCacheBudget b = make_auto_cache_budget(700, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const int64_t free_h_300 = (300 * MiB) + 184 * MiB + 300 * blob;
        const HeadToHostPlan h_refuse8 = plan_head_to_host(b, free_h_300, blob, 300, 700, 0, false, floor8, b.late_mib);
        check(!h_refuse8.reserve_shrunk && h_refuse8.reserve_mib == 700,
              "WDDM 8 GB head to host: refuses shrink down to 300 MiB");
        // with STRATA_WDDM_VRAM_FLOOR=0 (floor=300, late=0), head-to-host still shrinks to 300 MiB
        const HeadToHostPlan h_off = plan_head_to_host(b, free_h_300, blob, 300, 700, 0, false, kSmallReserveMib, 0);
        check(h_off.reserve_shrunk && h_off.reserve_mib == 300 && h_off.slots == 300,
              "STRATA_WDDM_VRAM_FLOOR=0 head to host: shrinks to 300 MiB");
    }
    {
        // auto_cache_short_mib respects active WDDM floor
        AutoCacheBudget b = make_auto_cache_budget(700, 0, 184 * MiB, 0, wddm_late_alloc_mib(true, false, kLateAllocMib));
        const int64_t need640 = (640 + 184) * MiB + 300 * blob;
        check(auto_cache_short_mib(b, need640 - 10 * MiB, blob, 300, 700, false, 640) == 10,
              "WDDM refusal: default reserve priced at 640 MiB floor");
        check(auto_cache_short_mib(b, need640 - 10 * MiB, blob, 300, 700, true, 640) == 70,
              "WDDM refusal: explicit reserve priced as given");
        check(auto_cache_short_mib(b, need640 - 150 * MiB, blob, 300, 500, false, 640) == 10,
              "WDDM refusal: reserve under floor priced at reserve");
    }
    {
        // STRATA_DEFAULTS=026: no late allocation anywhere
        AutoCacheBudget b = make_auto_cache_budget(700, 0, 0, 0, wddm_late_alloc_mib(true, true, kLateAllocMib));
        const AutoCacheSlots s = plan_initial_slots(b, 3000 * MiB, blob, 300, 0);
        check(!s.late_priced && b.post_cache_late_b == 0 && b.post_cache_extra_b == 0, "026: nothing late in the first sizing");
        check(plan_tight_loan_slots(b, 3000 * MiB, blob, 10, 0, true) == (2300 * MiB) / blob, "026: the tight loan prices nothing late");
        check(auto_cache_fallback_late_mib(true) == 0 && auto_cache_fallback_late_mib(false) == 256, "fallback late: 0 with 026, else 256");
    }
    {
        // the shrink does not count the late allocation: the reserve that leaves exactly min_slots beside the priced figures
        AutoCacheBudget b = make_auto_cache_budget(640, 150, 184 * MiB, 64 * MiB, kLateAllocMib);
        const int64_t free_b = (420 + 150 + 184 + 64) * MiB + 326 * blob;
        (void) plan_initial_slots(b, free_b, blob, 326, 0);
        check(b.post_cache_late_b == 0, "a card short of min_slots never priced the late allocation");
        const ReserveShrink rs = plan_reserve_shrink(b, free_b, blob, 326, 640, 0);
        check(rs.applied && rs.reserve_mib == 420 && rs.slots == 326, "the shrink leaves min_slots, late_mib not subtracted");
        // what the write-and-shrink loop wants afterwards: the new reserve + pipe_first + the FIRST sizing's post-cache figures
        const int64_t want = (rs.reserve_mib << 20) + 64 * MiB + b.post_cache_extra_b;
        check(want == (420 + 64 + 150 + 184) * MiB, "the shrink loop's want has no late allocation added twice");
        // boundaries: 300 exactly applies, 299 refuses; a reserve of 300 never shrinks
        const int64_t f300 = (300 + 150 + 184 + 64) * MiB + 326 * blob;
        check(plan_reserve_shrink(b, f300, blob, 326, 640, 0).applied, "fit exactly 300 MiB: shrinks");
        check(!plan_reserve_shrink(b, f300 - 1, blob, 326, 640, 0).applied, "a byte under 300 MiB: the start refuses (as before)");
        check(!plan_reserve_shrink(b, free_b, blob, 326, 300, 0).applied, "a 300 MiB reserve never shrinks");
        check(plan_reserve_shrink(b, free_b, blob, 326, 301, 0).reserve_mib == 301, "the shrink never raises the reserve");
        check(plan_reserve_shrink(b, free_b + 500 * MiB, blob, 326, 640, 40).slots == 40, "a profile caps the shrunk cache");
    }
    {
        // the refusal line: how much is short
        AutoCacheBudget b = make_auto_cache_budget(640, 0, 184 * MiB, 0, kLateAllocMib);
        const int64_t need300 = (300 + 184) * MiB + 300 * blob;
        check(auto_cache_short_mib(b, need300 - 10 * MiB, blob, 300, 640, false) == 10, "default reserve: priced at 300 MiB");
        check(auto_cache_short_mib(b, need300 - 10 * MiB, blob, 300, 640, true) == 350, "a given reserve is priced as given");
        check(auto_cache_short_mib(b, need300 - 60 * MiB, blob, 300, 250, false) == 10, "a default reserve under 300 MiB is priced as it is");
        check(auto_cache_short_mib(b, need300 - 10 * MiB, blob, 300, 250, false) == 1, "never less than 1 MiB short");
        check(auto_cache_short_mib(b, need300 - 10 * MiB - 1, blob, 300, 640, false) == 11, "a partial MiB rounds up");
        check(auto_cache_short_mib(b, need300 * 2, blob, 300, 640, false) == 1, "a card with room still says at least 1 MiB");
    }
    {
        // #48's spill and 0-slot rules, as generate.cpp calls them: a 100 MiB floor beside own + late; 96 MiB beside own only
        namespace op = strata::program::owned_prefill;
        auto owned = [](int64_t c) { return (uint64_t) (c * 600) << 10; };   // 600 KiB per token
        const int64_t late = auto_cache_fallback_late_mib(false);
        const op::SpillPick p = op::select_spill_fallback(2000 * MiB, 184 * MiB, blob, 5000, late, owned);
        check(p.chunk == 1024 && p.floor_mib == 100 && p.late_mib == 256, "spill: 1024 tokens, 100 MiB floor, 256 MiB late (WDDM too)");
        check(p.own_mib + p.late_mib + p.floor_mib == op::owned_buffer_mib(owned(1024)) + 256 + 100, "spill reserve = own + late + floor");
        check(p.slots == (2000 * MiB - 184 * MiB - ((p.own_mib + 256 + 100) * MiB)) / blob, "spill cache: the rest after the priced figures");
        const op::SpillPick p026 = op::select_spill_fallback(2000 * MiB, 184 * MiB, blob, 5000, auto_cache_fallback_late_mib(true), owned);
        check(p026.late_mib == 0 && p026.slots == (2000 * MiB - 184 * MiB - ((p026.own_mib + 100) * MiB)) / blob, "spill with 026: no late");
        const int64_t own512 = op::owned_buffer_mib(owned(512));
        const op::ZeroSlotPick z = op::select_zero_slot_fallback((own512 + 96) * MiB, owned);
        check(z.chunk == 512 && z.own_mib == own512 && z.floor_mib == 96, "0-slot: own + 96 MiB admits 512 tokens (no late, draft head or verifier)");
        check(op::select_zero_slot_fallback((own512 + 96) * MiB - 1, owned).chunk < 512, "0-slot: a byte less steps down");
    }

    // ---- parity grid against main ----
    where = "grid";
    const int reserves[] = {250, 300, 301, 448, 640, 700, 960, 1280, 2100};
    const int64_t prefills[] = {0, 150, 643};
    const int64_t mtps[] = {0, 184 * MiB, 213 * MiB + 12345};
    const int64_t pipes[] = {0, 64 * MiB + 7};
    const int64_t blobs[] = {2560ll * 1024, 1327360, 6815744};
    const int64_t mins[] = {1, 40, 326};
    const int64_t profiles[] = {0, 30, 400};
    for (int wd = 0; wd < 2; ++wd)
        for (int d = 0; d < 2; ++d)
            for (int r : reserves)
                for (int64_t pf : prefills)
                    for (int64_t m : mtps)
                        for (int64_t p : pipes)
                            for (int64_t bl : blobs)
                                for (int64_t mn : mins)
                                    for (int64_t pr : profiles) {
                                        const int64_t base = (((int64_t) r + pf) << 20) + m + p;
                                        // the free figures where a rule switches: min_slots with and without each late figure, the 300 MiB fit
                                        const int64_t pts[] = {
                                            0, base / 2, base, base + mn * bl, base + mn * bl + 192 * MiB, base + mn * bl + 256 * MiB,
                                            (300 + pf) * MiB + m + p + mn * bl, base + 4000 * MiB};
                                        for (int64_t f0 : pts)
                                            for (const int64_t dlt : std::initializer_list<int64_t>{-MiB, -1, 0, 1, MiB - 1}) {
                                                const int64_t f = f0 + dlt;
                                                if (f < 0) continue;
                                                parity({f, r, pf, m, p, bl, mn, pr, wd != 0, d != 0, ((f >> 3) & 1) != 0});
                                            }
                                    }
    // ---- seeded sweep ----
    where = "sweep";
    for (int i = 0; i < 200000; ++i) {
        Case c{};
        c.reserve = 200 + (int) (next_rand() % 3000);
        c.prefill = (next_rand() % 3) == 0 ? 0 : (int64_t) (next_rand() % 1200);
        c.mtp = (int64_t) (next_rand() % (600 * MiB));
        c.pipe = (next_rand() % 2) ? 0 : (int64_t) (next_rand() % (300 * MiB));
        c.blob = 256 * (int64_t) (1 + next_rand() % 40000);
        c.min_slots = 1 + (int64_t) (next_rand() % 1200);
        c.profile = (next_rand() % 2) ? 0 : (int64_t) (1 + next_rand() % 20000);
        c.free_b = (int64_t) (next_rand() % (24000 * MiB));
        c.wddm = next_rand() % 2;
        c.d026 = next_rand() % 4 == 0;
        c.given = next_rand() % 2;
        parity(c);
    }
    if (mismatches) {
        std::fprintf(stderr, "FAIL: %lld cases differ from main\n", (long long) mismatches);
        return 1;
    }
    std::printf("auto_cache_test: %d checks passed (parity with fork main 73dd2dc95)\n", checks);
    return 0;
}
