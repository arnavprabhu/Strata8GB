// The elastic K/V once the expert cache is known (strata/core/kv_grow_rules.hpp): pools made elastic always grow, from
// the cache's slots only when the cache can give them, else from new VRAM; a grow covers the request, never past the context.
#include "strata/core/kv_grow_rules.hpp"

#include <cstdio>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    // pools not elastic (no --kv-grow, or it was turned off at init): nothing to grow
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).on);
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).from_cache);
    // every condition met: grows from the cache's slots
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).on);
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).from_cache);
    // the refused states: the pools are elastic, so the K/V still grows (new VRAM), the cache gives nothing
    const KvGrowStart floor_hit = kv_grow_start(true, true, true, true, 128, 128);   // --expert-cache 100 -> 128 slots
    CHECK(floor_hit.on && !floor_hit.from_cache);
    CHECK(kv_grow_start(true, true, true, true, 0, 128).on);   // a loan that starts at slot 0
    CHECK(!kv_grow_start(true, true, true, true, 0, 128).from_cache);
    CHECK(kv_grow_start(true, false, true, true, 9000, 128).on);   // no VMM range for the cache
    CHECK(!kv_grow_start(true, false, true, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, false, true, 9000, 128).on);   // no residency table
    CHECK(!kv_grow_start(true, true, false, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, false, 9000, 128).on);   // no expert source
    CHECK(!kv_grow_start(true, true, true, false, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, true, 129, 128).from_cache);   // one slot above the floor
    // the grow target: whole steps, covering the request, at most the context (never a smaller context)
    CHECK(kv_grow_target(20256, 8192, 131072) == 24576);
    CHECK(kv_grow_target(16384, 8192, 131072) == 16384);
    CHECK(kv_grow_target(16385, 8192, 131072) == 24576);
    CHECK(kv_grow_target(1, 8192, 131072) == 8192);
    CHECK(kv_grow_target(130000, 8192, 131072) == 131072);
    CHECK(kv_grow_target(131072 + 256, 8192, 131072) == 131072);
    for (int64_t c = 1; c <= 131072; c += 997) {
        const int64_t t = kv_grow_target(c, 8192, 131072);
        CHECK(t >= c && t <= 131072 && t % 8192 == 0);
    }
    for (int64_t c = 1; c <= 100000; c += 991) CHECK(kv_grow_target(c, 8192, 100000) >= c);

    // Pre-flight VRAM reserve floor: 4 GB, 8 GB, 12 GB, 16 GB WDDM and non-WDDM cards.
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kVram4G  = 4ull * kGiB;
    constexpr uint64_t kVram8G  = 8ull * kGiB;
    constexpr uint64_t kVram12G = 12ull * kGiB;
    constexpr uint64_t kVram16G = 16ull * kGiB;

    // WDDM discrete cards (default reserve not explicitly overridden): enforces WDDM safety floor.
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 300, kVram4G) == kWddmFloor4GMib);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 700, kVram4G) == 700);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 480, kVram8G) == kWddmFloor6To8GMib);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 700, kVram8G) == 700);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 550, kVram12G) == kWddmFloor10To12GMib);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 700, kVram12G) == kWddmFloor10To12GMib);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 700, kVram16G) == kWddmFloor16GPlusMib);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 2560, kVram16G) == 2560);

    // Non-WDDM (Linux / TCC / integrated): keeps configured reserve without WDDM floor bump.
    CHECK(kv_grow_reserve_floor_mib(false, false, false, 300, kVram4G) == 300);
    CHECK(kv_grow_reserve_floor_mib(false, false, false, 480, kVram8G) == 480);
    CHECK(kv_grow_reserve_floor_mib(false, false, false, 550, kVram12G) == 550);
    CHECK(kv_grow_reserve_floor_mib(false, false, false, 700, kVram16G) == 700);

    // Overrides: STRATA_WDDM_VRAM_FLOOR=0 and explicit --vram-reserve-mib (mirroring generate.cpp:L9910-L9922).
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 480, kVram8G, "0") == 480);
    CHECK(kv_grow_reserve_floor_mib(true, false, false, 700, kVram16G, "0") == 700);
    CHECK(kv_grow_reserve_floor_mib(true, true, false, 300, kVram8G) == 300);
    CHECK(kv_grow_reserve_floor_mib(true, true, false, 500, kVram12G) == 500);
    // Legacy --vision --vram-reserve-mib 700 still gets raised to the WDDM floor (#6128).
    CHECK(kv_grow_reserve_floor_mib(true, true, true, kDefaultReserveMib, kVram12G) == kWddmFloor10To12GMib);
    CHECK(kv_grow_reserve_floor_mib(true, true, true, kDefaultReserveMib, kVram16G) == kWddmFloor16GPlusMib);
    CHECK(kv_grow_reserve_floor_mib(true, true, true, 500, kVram12G) == 500);
    // Negative reserve clamps to 0; byte conversion matches MiB << 20.
    CHECK(kv_grow_reserve_floor_mib(false, true, false, -100, kVram8G) == 0);
    CHECK(kv_grow_reserve_floor_bytes(true, false, false, 480, kVram8G) == (uint64_t) kWddmFloor6To8GMib * kMiB);

    // Chunk-budget helper: cache-only growth fits even when free VRAM is at or below the floor.
    constexpr uint64_t kChunk = 2ull * kMiB;
    const uint64_t floor8g = kv_grow_reserve_floor_bytes(true, false, false, 480, kVram8G);
    CHECK(kv_grow_fresh_chunks(16, 4, 12) == 0);
    CHECK(kv_grow_fresh_chunks(16, 10, 10) == 0);
    CHECK(kv_grow_fresh_chunks(16, 2, 10) == 4);
    CHECK(kv_grow_fresh_chunks(0, 0, 0) == 0);
    CHECK(kv_grow_fresh_chunks(-5, 0, 0) == 0);

    const KvGrowBudget cache_only_zero_free = kv_grow_budget(16, 4, 12, kChunk, 0, floor8g);
    CHECK(cache_only_zero_free.fresh_chunks == 0 && cache_only_zero_free.fresh_bytes == 0 && cache_only_zero_free.fits);
    const KvGrowBudget cache_only_below_floor = kv_grow_budget(10, 0, 15, kChunk, floor8g / 2, floor8g);
    CHECK(cache_only_below_floor.fresh_chunks == 0 && cache_only_below_floor.fresh_bytes == 0 && cache_only_below_floor.fits);

    // Exact boundary refusal and acceptance when fresh chunks are needed (mirroring ink_kv_grow_fits).
    // Need 16 chunks, 2 spare + 10 freeable cache => 4 fresh chunks (8 MiB).
    const uint64_t need_fresh_b = 4ull * kChunk;
    const KvGrowBudget at_boundary = kv_grow_budget(16, 2, 10, kChunk, floor8g + need_fresh_b, floor8g);
    CHECK(at_boundary.fresh_chunks == 4 && at_boundary.fresh_bytes == need_fresh_b && !at_boundary.fits);
    const KvGrowBudget one_byte_above = kv_grow_budget(16, 2, 10, kChunk, floor8g + need_fresh_b + 1, floor8g);
    CHECK(one_byte_above.fresh_chunks == 4 && one_byte_above.fresh_bytes == need_fresh_b && one_byte_above.fits);
    const KvGrowBudget below_boundary = kv_grow_budget(16, 2, 10, kChunk, floor8g + need_fresh_b - 1, floor8g);
    CHECK(below_boundary.fresh_chunks == 4 && !below_boundary.fits);
    const KvGrowBudget below_floor = kv_grow_budget(16, 0, 0, kChunk, floor8g, floor8g);
    CHECK(below_floor.fresh_chunks == 16 && !below_floor.fits);
    // Zero chunk granularity with fresh chunks required must refuse safely.
    const KvGrowBudget zero_gran = kv_grow_budget(4, 0, 0, 0, 4ull * kGiB, floor8g);
    CHECK(zero_gran.fresh_chunks == 4 && !zero_gran.fits);

    if (failed) {
        std::fprintf(stderr, "kv_grow_rules_test: %d failed\n", failed);
        return 1;
    }
    std::printf("kv_grow_rules_test: ok\n");
    return 0;
}
