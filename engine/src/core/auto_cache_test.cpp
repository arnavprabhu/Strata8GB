#include "strata/core/auto_cache.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr int64_t MiB = 1ll << 20;
}

int main() {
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
    // the card ends with the reserve: free - slots*blob - priced - 244 MiB unpriced >= reserve
    check(free_b - a.slots * blob - (184 + 244) * MiB >= 700 * MiB - blob, "the end free is the reserve, not 241 MiB under it");
    // a small card: not enough for min_slots after the late allocation -> the old sizing (#496 lowers the reserve elsewhere)
    const AutoCacheSlots small = auto_cache_slots(1200 * MiB, 700 * MiB, blob, min_slots);
    check(!small.late_priced && small.slots == (500 * MiB) / blob, "a card that cannot spare it keeps the old number");
    const AutoCacheSlots tiny = auto_cache_slots(900 * MiB, 700 * MiB, blob, min_slots);
    check(!tiny.late_priced && tiny.slots == 80, "less than min_slots stays as it was");
    check(auto_cache_slots(500 * MiB, 700 * MiB, blob, min_slots).slots == 0, "a negative room is no slots");
    check(auto_cache_slots(1000 * MiB, 700 * MiB, 0, min_slots).slots == 0, "no blob size: no slots, no division");
    // exactly at the limit: min_slots after the late allocation
    const int64_t edge_free = reserve_b + (kLateAllocMib * MiB) + min_slots * blob;
    check(auto_cache_slots(edge_free, reserve_b, blob, min_slots).late_priced, "exactly min_slots after the late allocation: priced");
    check(!auto_cache_slots(edge_free - 1, reserve_b, blob, min_slots).late_priced, "one byte less: the old sizing");

    // --- AutoCacheBudget & reserve floor rules ---
    constexpr uint64_t GiB = 1ull << 30;
    check(auto_cache_reserve_floor_mib(true, 8 * GiB) == kWddmFloor6To8GMib, "WDDM 8 GB floor is 640 MiB");
    check(auto_cache_reserve_floor_mib(true, 6 * GiB) == kWddmFloor6To8GMib, "WDDM 6 GB floor is 640 MiB");
    check(auto_cache_reserve_floor_mib(true, 4 * GiB) == kWddmFloor4GMib, "WDDM 4 GB floor is 448 MiB");
    check(auto_cache_reserve_floor_mib(true, 12 * GiB) == kWddmFloor10To12GMib, "WDDM 12 GB floor is 960 MiB");
    check(auto_cache_reserve_floor_mib(true, 16 * GiB) == kWddmFloor16GPlusMib, "WDDM 16 GB floor is 1280 MiB");
    check(auto_cache_reserve_floor_mib(true, 8 * GiB, "0") == kSmallReserveMib, "STRATA_WDDM_VRAM_FLOOR=0 restores 300 MiB floor");
    check(auto_cache_reserve_floor_mib(false, 8 * GiB) == kSmallReserveMib, "Linux/TCC/UMA floor is 300 MiB");
    check(auto_cache_reserve_floor_mib(true, 0) == kSmallReserveMib, "unreadable total VRAM falls back to 300 MiB floor");

    // High-headroom 16 GB+ startup stays bit-for-bit identical
    {
        AutoCacheBudget hi;
        hi.vram_reserve_mib = 700;
        hi.reserve_floor_mib = kSmallReserveMib;
        hi.prefill_mib = 0;
        hi.mtp_bind_b = 184 * MiB;
        hi.pipe_first_b = 0;
        hi.late_mib = wddm_late_alloc_mib(false, false, kLateAllocMib);
        const int64_t hi_slots = plan_initial_slots(hi, free_b, blob, min_slots);
        check(hi_slots == a.slots, "high-headroom plan_initial_slots matches auto_cache_slots bit-for-bit");
        check(hi.late_priced == a.late_priced, "high-headroom late_priced matches");
        check(hi.reserve_bytes() == reserve_b, "high-headroom reserve_bytes matches");
        check(hi.post_cache_late_bytes() == kLateAllocMib * MiB, "high-headroom post_cache_late_bytes is 256 MiB");
        check(hi.post_cache_extra_bytes() == (184 + kLateAllocMib) * MiB, "high-headroom post_cache_extra_bytes matches");
    }

    // Fallback 1 (tight loan): WDDM 8 GB prices late_mib=192 and refreshes post_cache_extra_bytes()
    {
        AutoCacheBudget b;
        b.vram_reserve_mib = 640;
        b.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        b.wddm_discrete = true;
        b.mtp_bind_b = 180 * MiB;
        b.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);
        check(b.late_mib == kWddmLateAllocMib, "WDDM late_mib is 192 MiB");

        // Free = 1400 MiB -> after reserve (640+180=820) + late (192) = 388 MiB = 155 slots.
        // With min_slots=260, initial sizing cannot price late_mib (plain = 580/2.5 = 232 < 260).
        const int64_t fb = 1400 * MiB;
        const int64_t s0 = plan_initial_slots(b, fb, blob, 260);
        check(s0 < 260 && !b.late_priced, "initial sizing under 260 slots leaves late_priced false");
        check(b.post_cache_late_bytes() == 0, "before Fallback 1 post_cache_late_bytes is 0");

        // Tight loan lowers min_slots to 150 -> 155 >= 150, so late_mib (192 MiB) IS priced!
        const int64_t s1 = plan_tight_loan_fallback(b, fb, blob, 150);
        check(s1 == (fb - b.reserve_bytes() - kWddmLateAllocMib * MiB) / blob, "Fallback 1 uses WDDM 192 MiB late_mib");
        check(b.late_priced, "Fallback 1 refreshes late_priced to true");
        check(b.vram_reserve_mib == 640, "Fallback 1 preserves WDDM 640 MiB reserve");
        check(b.post_cache_late_bytes() == kWddmLateAllocMib * MiB, "Fallback 1 refreshes post_cache_late_bytes to 192 MiB");
        check(b.post_cache_extra_bytes() == b.mtp_bind_b + kWddmLateAllocMib * MiB, "Fallback 1 refreshes post_cache_extra_bytes");

        // STRATA_DEFAULTS=026 (late_mib = 0) never prices late alloc
        AutoCacheBudget b026 = b;
        b026.late_mib = wddm_late_alloc_mib(true, true, kLateAllocMib);
        const int64_t s026 = plan_tight_loan_fallback(b026, fb, blob, 150);
        check(!b026.late_priced && b026.post_cache_late_bytes() == 0, "STRATA_DEFAULTS=026 keeps late_priced false");
        check(s026 == (fb - b026.reserve_bytes()) / blob, "STRATA_DEFAULTS=026 uses plain sizing");
    }

    // Fallback 2 (lower reserve): enforces WDDM 640 MiB floor and subtracts late_mib
    {
        // Case A: 8 GB WDDM starting at 700 MiB, room after min_slots + 192 MiB late is 500 MiB (< 640) -> MUST NOT lower reserve
        AutoCacheBudget w;
        w.vram_reserve_mib = 700;
        w.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        w.wddm_discrete = true;
        w.mtp_bind_b = 180 * MiB;
        w.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);
        const int64_t fb_tight = (500 + 180 + 192) * MiB + 200 * blob;
        const ReserveFallbackResult r_blocked = plan_reserve_fallback(w, fb_tight, blob, 200);
        check(!r_blocked.applied && w.vram_reserve_mib == 700, "Fallback 2 never breaches WDDM 640 MiB floor");

        // Case B: 8 GB WDDM starting at 700 MiB, room after min_slots + 192 MiB late is 660 MiB (>= 640) -> lowers to 660, prices late_mib
        const int64_t fb_fit = (660 + 180 + 192) * MiB + 200 * blob;
        const ReserveFallbackResult r_ok = plan_reserve_fallback(w, fb_fit, blob, 200);
        check(r_ok.applied && r_ok.new_reserve_mib == 660 && w.vram_reserve_mib == 660, "Fallback 2 lowers WDDM reserve to 660 MiB (>= 640)");
        check(r_ok.slots == 200, "Fallback 2 subtracts 192 MiB late_mib from slot count");
        check(w.late_priced && w.post_cache_late_bytes() == 192 * MiB, "Fallback 2 refreshes post_cache_late_bytes");
        check(w.post_cache_extra_bytes() == (180 + 192) * MiB, "Fallback 2 refreshes post_cache_extra_bytes");

        // Case C: Linux 8 GB (floor = 300 MiB, late_mib = 256 MiB) can lower to 420 MiB while still subtracting 256 MiB late_mib
        AutoCacheBudget l;
        l.vram_reserve_mib = 480;
        l.reserve_floor_mib = auto_cache_reserve_floor_mib(false, 8 * GiB);
        l.wddm_discrete = false;
        l.mtp_bind_b = 180 * MiB;
        l.late_mib = wddm_late_alloc_mib(false, false, kLateAllocMib);
        const int64_t fb_lin = (420 + 180 + 256) * MiB + 200 * blob;
        const ReserveFallbackResult r_lin = plan_reserve_fallback(l, fb_lin, blob, 200);
        check(r_lin.applied && l.vram_reserve_mib == 420 && r_lin.slots == 200, "Linux Fallback 2 lowers to 420 MiB with 256 MiB late_mib subtracted");
        check(l.late_priced && l.post_cache_extra_bytes() == (180 + 256) * MiB, "Linux Fallback 2 refreshes post_cache_extra_bytes");
    }

    // Fallback 3 (owned small prefill buffers): preserves WDDM 640 MiB floor, no double-counting in keep_free/want
    {
        AutoCacheBudget w;
        w.vram_reserve_mib = 700;
        w.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        w.wddm_discrete = true;
        w.mtp_bind_b = 180 * MiB;
        w.pipe_first_b = 64 * MiB;
        w.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);

        const OwnedPrefillCandidate cands[3] = {
            {1024, 520},
            { 512, 320},
            { 256, 200},
        };
        // Free = 1600 MiB -> fixed = mtp(180) + pipe(64) + late(192) + floor(640) = 1076 MiB.
        // 1024: room = 1600 - 1076 - 520 = 4 MiB -> 1 slot (< 64)
        //  512: room = 1600 - 1076 - 320 = 204 MiB -> 81 slots (>= 64) -> picked!
        const int64_t fb = 1600 * MiB;
        const OwnedPrefillFallbackResult of = plan_owned_prefill_fallback(w, fb, blob, 4096, cands, 3);
        check(of.applied && of.chunk == 512 && of.own_mib == 320 && of.slots == (204 * MiB) / blob,
              "Fallback 3 picks 512-token owned prefill chunk with >= 64 slots on WDDM");
        check(w.vram_reserve_mib == 640, "Fallback 3 keeps WDDM vram_reserve_mib at 640 MiB (no folding of pick_own/pick_late)");
        check(w.prefill_mib == 320, "Fallback 3 updates prefill_mib to pick_own");
        check(w.late_priced && w.post_cache_late_bytes() == 192 * MiB, "Fallback 3 prices WDDM 192 MiB late_mib");
        check(w.post_cache_extra_bytes() == (320 * MiB) + (180 * MiB) + (192 * MiB),
              "Fallback 3 post_cache_extra_bytes equals prefill_mib + mtp_bind + post_cache_late_b");

        // Verify downstream keep_free (sized_slots) and want (shrink loop) have zero double-counting:
        const int64_t keep_free = (w.vram_reserve_mib << 20) + w.pipe_first_b + w.post_cache_extra_bytes();
        const int64_t want = (w.vram_reserve_mib << 20) + w.pipe_first_b + w.post_cache_extra_bytes();
        check(keep_free == want && keep_free == (640 + 64 + 320 + 180 + 192) * MiB,
              "Fallback 3 keep_free and want have zero double-counting of pick_own or pick_late");
        check((fb - keep_free) / blob == of.slots, "downstream sized_slots budget matches Fallback 3 slots exactly");
    }

    // Fallback 4 (head to host): recomputes from live AutoCacheBudget, enforces WDDM floor, refreshes post_cache_extra_bytes
    {
        // Case A: head-to-host frees enough VRAM that initial sizing succeeds with late_priced = true (192 MiB)
        AutoCacheBudget w_direct;
        w_direct.vram_reserve_mib = 640;
        w_direct.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        w_direct.wddm_discrete = true;
        w_direct.mtp_bind_b = 180 * MiB;
        w_direct.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);
        w_direct.late_priced = false;
        const int64_t fb_direct = (640 + 180 + 192) * MiB + 220 * blob;
        const HeadToHostFallbackResult h4_direct = plan_head_to_host_fallback(w_direct, fb_direct, blob, 200, 4096);
        check(!h4_direct.reserve_adapted && h4_direct.slots == 220 && w_direct.vram_reserve_mib == 640,
              "Fallback 4 direct recovery uses live AutoCacheBudget and WDDM 192 MiB late_mib");
        check(w_direct.late_priced && w_direct.post_cache_late_bytes() == 192 * MiB &&
              w_direct.post_cache_extra_bytes() == (180 + 192) * MiB,
              "Fallback 4 direct recovery refreshes post_cache_late_bytes and post_cache_extra_bytes");

        // Case B: plain < min_slots after head-to-host, fit_mib = 648 >= 640 -> lowers reserve to 648, subtracts 192 MiB late_mib
        AutoCacheBudget w_lower;
        w_lower.vram_reserve_mib = 900;
        w_lower.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        w_lower.wddm_discrete = true;
        w_lower.mtp_bind_b = 180 * MiB;
        w_lower.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);
        w_lower.late_priced = false;
        const int64_t fb_after_head = 1520 * MiB;  // plain = (1520 - 1080)/2.5 = 176 < 200; fit_mib = 1520 - 180 - 500 - 192 = 648 >= 640
        const HeadToHostFallbackResult h4 = plan_head_to_host_fallback(w_lower, fb_after_head, blob, 200, 4096);
        check(h4.reserve_adapted && w_lower.vram_reserve_mib == 648 && w_lower.vram_reserve_mib >= 640,
              "Fallback 4 enforces WDDM 640 MiB floor while lowering reserve to 648 MiB");
        check(h4.slots == 200, "Fallback 4 yields 200 slots after subtracting 192 MiB late_mib");
        check(w_lower.late_priced && w_lower.post_cache_late_bytes() == 192 * MiB, "Fallback 4 refreshes post_cache_late_bytes");
        check(w_lower.post_cache_extra_bytes() == (180 + 192) * MiB, "Fallback 4 refreshes post_cache_extra_bytes");

        // Case C: plain < min_slots and fit_mib < 640 -> refuses to breach WDDM 640 MiB floor
        AutoCacheBudget w_floor;
        w_floor.vram_reserve_mib = 700;
        w_floor.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        w_floor.wddm_discrete = true;
        w_floor.mtp_bind_b = 180 * MiB;
        w_floor.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);
        const int64_t fb_too_tight = 1350 * MiB;   // plain = (1350 - 880)/2.5 = 188 < 200; fit_mib = 478 < 640
        const HeadToHostFallbackResult h4_floor = plan_head_to_host_fallback(w_floor, fb_too_tight, blob, 200, 4096);
        check(!h4_floor.reserve_adapted && w_floor.vram_reserve_mib == 700,
              "Fallback 4 never lowers WDDM reserve below 640 MiB floor");
    }

    // Fallback 5 (0-slot mode): accounts for mtp_bind, pipe_first, late_mib, and WDDM reserve_floor_mib
    {
        const OwnedPrefillCandidate zcands[3] = {
            {512, 320},
            {256, 200},
            {128, 128},
        };

        // Windows WDDM 8 GB: need(own) = (own + 96 + 192 + 640) MiB + mtp(180) + pipe(64) = (own + 1172) MiB
        AutoCacheBudget w;
        w.vram_reserve_mib = 640;
        w.reserve_floor_mib = auto_cache_reserve_floor_mib(true, 8 * GiB);
        w.wddm_discrete = true;
        w.mtp_bind_b = 180 * MiB;
        w.pipe_first_b = 64 * MiB;
        w.late_mib = wddm_late_alloc_mib(true, false, kLateAllocMib);

        check(zero_slot_need_bytes(w, 320) == (320 + 96 + 192 + 640 + 180 + 64) * MiB,
              "WDDM 0-slot need includes own + 96 + late_mib + mtp_bind + pipe_first + WDDM floor");

        // 1380 MiB free: 512 needs 1492 (rejected), 256 needs 1372 (admitted!)
        const ZeroSlotFallbackResult z_ok = plan_zero_slot_fallback(w, 1380 * MiB, zcands, 3);
        check(z_ok.admitted && z_ok.chunk == 256 && z_ok.own_mib == 200, "WDDM 0-slot rejects 512 and admits 256");
        check(w.prefill_mib == 200 && w.late_priced && w.post_cache_extra_bytes() == (200 + 180 + 192) * MiB,
              "WDDM 0-slot refreshes prefill_mib and post_cache_extra_bytes");

        // 1200 MiB free: even 128 needs 1300 MiB -> rejected cleanly
        AutoCacheBudget w_reject = w;
        w_reject.prefill_mib = 0;
        const ZeroSlotFallbackResult z_no = plan_zero_slot_fallback(w_reject, 1200 * MiB, zcands, 3);
        check(!z_no.admitted && w_reject.prefill_mib == 0, "WDDM 0-slot rejects all chunks when below WDDM floor + drafter + pipe + late");

        // Linux (non-WDDM): omits WDDM reserve_floor_mib, still requires own + 96 + late(256) + mtp(180) + pipe(64) = own + 596 MiB
        AutoCacheBudget l;
        l.vram_reserve_mib = 480;
        l.reserve_floor_mib = auto_cache_reserve_floor_mib(false, 8 * GiB);
        l.wddm_discrete = false;
        l.mtp_bind_b = 180 * MiB;
        l.pipe_first_b = 64 * MiB;
        l.late_mib = wddm_late_alloc_mib(false, false, kLateAllocMib);
        check(zero_slot_need_bytes(l, 200) == (200 + 96 + 256 + 180 + 64) * MiB,
              "Linux 0-slot need includes own + 96 + late_mib + mtp_bind + pipe_first without WDDM floor");
        check(!plan_zero_slot_fallback(l, 700 * MiB, zcands, 3).admitted,
              "Linux 0-slot rejects when free VRAM cannot fit 128-tok own + 96 + late + mtp_bind + pipe_first (724 MiB)");
        const ZeroSlotFallbackResult zl = plan_zero_slot_fallback(l, 800 * MiB, zcands, 3);
        check(zl.admitted && zl.chunk == 256 && zl.own_mib == 200, "Linux 0-slot admits 256-tok chunk at 800 MiB free");
    }

    std::printf("auto_cache_test: %d checks passed\n", checks);
    return 0;
}
