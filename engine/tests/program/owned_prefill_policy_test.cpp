// Owned-prefill chunk step-down and budget policy tests: no GPU, no model.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "strata/program/owned_prefill_policy.hpp"

using namespace strata::program::owned_prefill;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static constexpr int64_t mib(int64_t m) { return m << 20; }

// Synthetic owned-buffer estimator resembling Prefill::bytes_needed_owned (2 MiB-aligned base + linear per-token term).
static uint64_t fake_owned_bytes(int64_t chunk) {
    // Example 8 GB tight-card footprint: ~160 MiB base + ~0.5 MiB/token (rounded up to 2 MiB)
    //   1024 -> 672 MiB, 512 -> 416 MiB, 256 -> 288 MiB, 128 -> 224 MiB
    const uint64_t raw = (uint64_t) (160 + chunk / 2) << 20;
    const uint64_t gran = 2ull << 20;
    return ((raw + gran - 1) / gran) * gran;
}

// ---- references: the exact formulas fork main 3736849f3 ran before the shared helper ----------------------------

struct RefSpill {
    int64_t chunk = 0;
    int64_t slots = 0;
    int64_t own_mib = 0;
    int64_t late_mib = 0;
    int64_t floor_mib = 100;
};

// fork main's auto-cache owned-prefill spill fallback: 1024, 512, 256 tokens; 100 MiB floor; 64-slot target.
template <typename OwnedBytesFn>
static RefSpill reference_spill(int64_t free_bytes, int64_t extra_reserved_bytes, int64_t blob_bytes,
                                int64_t max_slots, int64_t late_mib, OwnedBytesFn&& owned_bytes_fn) {
    RefSpill p;
    for (const int64_t c : {(int64_t) 1024, (int64_t) 512, (int64_t) 256}) {
        const int64_t own = ((int64_t) (owned_bytes_fn(c) >> 20)) + 64;
        const int64_t room = free_bytes - extra_reserved_bytes - ((own + late_mib + p.floor_mib) << 20);
        const int64_t s = room > 0 ? std::min<int64_t>(room / blob_bytes, max_slots) : 0;
        if (s >= 64 || (s >= 1 && p.slots < 64)) {
            p.chunk = c;
            p.slots = s;
            p.own_mib = own;
            p.late_mib = late_mib;
        }
        if (s >= 64) break;
    }
    return p;
}

struct RefZeroSlot {
    int64_t chunk = 0;
    int64_t own_mib = 0;
    int64_t floor_mib = 96;
};

// fork main's 0-slot ExpertCache fallback: 512, 256, 128 tokens; 96 MiB floor.
template <typename OwnedBytesFn>
static RefZeroSlot reference_zero_slot(int64_t free_bytes, OwnedBytesFn&& owned_bytes_fn) {
    RefZeroSlot p;
    for (const int64_t c : {(int64_t) 512, (int64_t) 256, (int64_t) 128}) {
        const int64_t own = ((int64_t) (owned_bytes_fn(c) >> 20)) + 64;
        if (((own + p.floor_mib) << 20) <= free_bytes) {
            p.chunk = c;
            p.own_mib = own;
            break;
        }
    }
    return p;
}

// The fixed starting-chunk margin rule, written independently of select_step_down_chunk.
template <typename NeedFn>
static int64_t reference_fixed_margin_step_down(int64_t start_chunk, NeedFn&& need_bytes_fn, int64_t free_bytes) {
    const int64_t headroom_bytes = serve_headroom_mib(start_chunk) << 20;
    for (const int64_t c : kStepChunks) {
        if (c >= start_chunk) continue;
        if ((int64_t) need_bytes_fn(c) + headroom_bytes <= free_bytes) return c;
    }
    return 0;
}

// fork main's serve ladder, which stopped at 512 tokens and kept the starting chunk's margin.
template <typename NeedFn>
static int64_t reference_main_serve_step_down(int64_t start_chunk, NeedFn&& need_bytes_fn, int64_t free_bytes) {
    const int64_t headroom_bytes = serve_headroom_mib(start_chunk) << 20;
    for (const int64_t c : {(int64_t) 6144, (int64_t) 4096, (int64_t) 3072, (int64_t) 2048,
                            (int64_t) 1536, (int64_t) 1024, (int64_t) 512}) {
        if (c >= start_chunk) continue;
        if ((int64_t) need_bytes_fn(c) + headroom_bytes <= free_bytes) return c;
    }
    return 0;
}

int main() {
    // 1. Ordered chunk ladder and next_step_down transitions
    CHECK(kStepChunks.size() == 9);
    CHECK(kStepChunks.front() == 6144);
    CHECK(kStepChunks.back() == 128);
    CHECK(kMinChunk == 128);
    for (size_t i = 1; i < kStepChunks.size(); ++i) {
        CHECK(kStepChunks[i - 1] > kStepChunks[i]);
    }
    CHECK(next_step_down(8192) == 6144);
    CHECK(next_step_down(6144) == 4096);
    CHECK(next_step_down(4096) == 3072);
    CHECK(next_step_down(3072) == 2048);
    CHECK(next_step_down(2048) == 1536);
    CHECK(next_step_down(1536) == 1024);
    CHECK(next_step_down(1024) == 512);
    CHECK(next_step_down(512) == 256);
    CHECK(next_step_down(256) == 128);
    CHECK(next_step_down(128) == 0);
    CHECK(next_step_down(64) == 0);
    CHECK(next_step_down(768) == 512);

    // 2. Serve keeps the headroom picked from the starting chunk, not a fresh tier per candidate
    CHECK(kServeHeadroomTightMib == 128);
    CHECK(kServeHeadroomNormalMib == 512);
    CHECK(serve_headroom_mib(0) == 128);
    CHECK(serve_headroom_mib(128) == 128);
    CHECK(serve_headroom_mib(256) == 128);
    CHECK(serve_headroom_mib(512) == 128);
    CHECK(serve_headroom_mib(513) == 512);
    CHECK(serve_headroom_mib(768) == 512);
    CHECK(serve_headroom_mib(1024) == 512);
    CHECK(serve_headroom_mib(6144) == 512);
    CHECK(serve_headroom_mib(16384) == 512);

    // 900 MiB free from a 1024-token start: 512 fits its own 128 MiB tier (544 MiB) but not the starting
    // 512 MiB margin (928 MiB); 256 fits (800 MiB).  The candidate must use the starting margin.
    CHECK(owned_stage_fits(fake_owned_bytes(512), mib(900), 128));
    CHECK(!owned_stage_fits(fake_owned_bytes(512), mib(900), serve_headroom_mib(1024)));
    CHECK(select_step_down_chunk(1024, [&](int64_t c) {
              return owned_stage_fits(fake_owned_bytes(c), mib(900), serve_headroom_mib(1024));
          }) == 256);

    // A 512-token start keeps its 128 MiB margin below 512 too: 400 MiB free fits 128 (352 MiB), not 256 (416).
    CHECK(select_step_down_chunk(512, [&](int64_t c) {
              return owned_stage_fits(fake_owned_bytes(c), mib(400), serve_headroom_mib(512));
          }) == 128);

    // Whole free-memory range: the helper equals the fixed-margin reference, and every step fork main could take.
    {
        constexpr int64_t starts[] = {128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192};
        for (const int64_t start : starts) {
            for (int64_t free_b = 0; free_b <= mib(3000); free_b += mib(7)) {
                const int64_t got = select_step_down_chunk(start, [&](int64_t c) {
                    return owned_stage_fits(fake_owned_bytes(c), free_b, serve_headroom_mib(start));
                });
                CHECK(got == reference_fixed_margin_step_down(start, fake_owned_bytes, free_b));
                const int64_t main_pick = reference_main_serve_step_down(start, fake_owned_bytes, free_b);
                if (main_pick != 0) CHECK(got == main_pick);
                if (got != 0) {
                    CHECK(got < start);
                    CHECK(owned_stage_fits(fake_owned_bytes(got), free_b, serve_headroom_mib(start)));
                }
            }
        }
    }

    // 3. owned_stage_fits boundary and overflow safety
    CHECK(owned_stage_fits((uint64_t) mib(672), mib(672 + 512), 512));
    CHECK(!owned_stage_fits((uint64_t) mib(672), mib(672 + 512) - 1, 512));
    CHECK(owned_stage_fits((uint64_t) mib(416), mib(416 + 128), 128));
    CHECK(!owned_stage_fits((uint64_t) mib(416), mib(416 + 128) - 1, 128));
    CHECK(owned_stage_fits((uint64_t) mib(224), mib(224 + 96), 96));
    CHECK(!owned_stage_fits((uint64_t) mib(224), mib(224 + 96) - 1, 96));
    CHECK(owned_stage_fits((uint64_t) mib(512), mib(512), 0));
    CHECK(!owned_stage_fits((uint64_t) mib(512), mib(512), 1));
    CHECK(!owned_stage_fits(0, 0, 512));
    CHECK(!owned_stage_fits(0, -1, 512));
    CHECK(!owned_stage_fits(0, mib(1), -1));
    CHECK(owned_stage_fits(0, mib(1), 0));
    CHECK(!owned_stage_fits(std::numeric_limits<uint64_t>::max(), std::numeric_limits<int64_t>::max(), 0));
    CHECK(!owned_stage_fits(0, std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()));
    CHECK(owned_stage_fits(0, std::numeric_limits<int64_t>::max(), 512));

    CHECK(owned_buffer_mib(0, 0) == 0);
    CHECK(owned_buffer_mib(0) == 64);
    CHECK(owned_buffer_mib(fake_owned_bytes(1024)) == 736);
    CHECK(owned_buffer_mib(fake_owned_bytes(512)) == 480);
    CHECK(owned_buffer_mib(fake_owned_bytes(256)) == 352);
    CHECK(owned_buffer_mib(fake_owned_bytes(128)) == 288);
    CHECK(owned_buffer_mib(std::numeric_limits<uint64_t>::max()) ==
          (int64_t) (std::numeric_limits<uint64_t>::max() >> 20) + 64);
    CHECK(owned_buffer_mib(std::numeric_limits<uint64_t>::max(), 0) ==
          (int64_t) (std::numeric_limits<uint64_t>::max() >> 20));

    // 4. Auto-cache owned-prefill spill fallback: defaults and reference parity over free-memory ranges
    CHECK(kSpillMaxChunk == 1024);
    CHECK(kSpillMinChunk == 256);
    CHECK(kSpillTargetSlots == 64);
    CHECK(kSpillFloorMib == 100);
    {
        constexpr int64_t extras[] = {0, mib(37), mib(384)};
        constexpr int64_t blobs[] = {1, mib(4), 3 * mib(1) + 12345};
        constexpr int64_t max_slots_arr[] = {1, 8, 64, 512};
        constexpr int64_t lates[] = {0, 256};
        constexpr int64_t offsets[] = {0, 12345};
        for (const int64_t extra : extras) {
            for (const int64_t blob : blobs) {
                for (const int64_t max_slots : max_slots_arr) {
                    for (const int64_t late : lates) {
                        for (int64_t free_b = 0; free_b <= mib(4096); free_b += mib(3)) {
                            for (const int64_t off : offsets) {
                                const int64_t free_at = free_b + off;
                                const SpillPick got = select_spill_fallback(free_at, extra, blob, max_slots, late,
                                                                            fake_owned_bytes);
                                const RefSpill want = reference_spill(free_at, extra, blob, max_slots, late,
                                                                      fake_owned_bytes);
                                CHECK(got.chunk == want.chunk);
                                CHECK(got.slots == want.slots);
                                CHECK(got.own_mib == want.own_mib);
                                CHECK(got.late_mib == want.late_mib);
                                CHECK(got.floor_mib == 100);
                                CHECK(got.chunk != 128);   // the default minimum is 256
                            }
                        }
                    }
                }
            }
        }
    }

    // Boundary at the 256-token candidate: priced at 352 + 256 + 100 = 708 MiB; one blob buys exactly one slot.
    {
        constexpr int64_t blob = mib(4);
        constexpr int64_t late = 256;
        const int64_t threshold_256 = mib(352 + late + 100);
        CHECK(select_spill_fallback(threshold_256, 0, blob, 512, late, fake_owned_bytes).slots == 0);
        const SpillPick first = select_spill_fallback(threshold_256 + blob, 0, blob, 512, late, fake_owned_bytes);
        CHECK(first.chunk == 256);
        CHECK(first.slots == 1);
        CHECK(first.own_mib == 352);
        CHECK(first.floor_mib == 100);
    }

    // A per-call policy may reach 128 tokens and use another floor; the defaults above stay untouched.
    {
        SpillPolicy tight;
        tight.floor_mib = 96;
        tight.min_chunk = 128;
        const SpillPick p = select_spill_fallback(mib(660), 0, mib(4), 512, 256, fake_owned_bytes, tight);
        CHECK(p.chunk == 128);
        CHECK(p.slots == 5);
        CHECK(p.own_mib == 288);
        CHECK(p.floor_mib == 96);

        SpillPolicy small;
        small.max_chunk = 512;
        const SpillPick q = select_spill_fallback(mib(1400), 0, mib(4), 512, 256, fake_owned_bytes, small);
        CHECK(q.chunk == 512);
    }

    // Overflow and degenerate inputs: a policy that cannot fit returns no pick instead of wrapping.
    CHECK(select_spill_fallback(mib(1024), std::numeric_limits<int64_t>::max(), mib(4), 512, 0,
                                fake_owned_bytes).chunk == 0);
    CHECK(select_spill_fallback(mib(1024), 0, 0, 512, 0, fake_owned_bytes).chunk == 0);
    CHECK(select_spill_fallback(mib(1024), 0, mib(4), 0, 0, fake_owned_bytes).chunk == 0);
    CHECK(select_spill_fallback(std::numeric_limits<int64_t>::max(), 0, mib(4), 512,
                                std::numeric_limits<int64_t>::max(), fake_owned_bytes).slots == 0);
    {
        const SpillPick huge = select_spill_fallback(std::numeric_limits<int64_t>::max(), 0, mib(4), 512, 0,
                                                     fake_owned_bytes);
        CHECK(huge.chunk == 1024);
        CHECK(huge.slots == 512);
    }

    // 5. 0-slot ExpertCache fallback: defaults and reference parity over free-memory ranges
    CHECK(kZeroSlotMaxChunk == 512);
    CHECK(kZeroSlotMinChunk == 128);
    CHECK(kZeroSlotFloorMib == 96);
    {
        constexpr int64_t offsets[] = {0, 12345, mib(1) - 1};
        for (int64_t free_b = 0; free_b <= mib(2048); free_b += mib(1)) {
            for (const int64_t off : offsets) {
                const int64_t free_at = free_b + off;
                const ZeroSlotPick got = select_zero_slot_fallback(free_at, fake_owned_bytes);
                const RefZeroSlot want = reference_zero_slot(free_at, fake_owned_bytes);
                CHECK(got.chunk == want.chunk);
                CHECK(got.own_mib == want.own_mib);
                CHECK(got.floor_mib == 96);
            }
        }
    }

    // Exact MiB boundaries: 576 MiB fits 512, one byte less moves to 256; 448 -> 256, 384 -> 128.
    {
        const int64_t at_512 = mib(480 + 96);
        CHECK(select_zero_slot_fallback(at_512, fake_owned_bytes).chunk == 512);
        CHECK(select_zero_slot_fallback(at_512 - 1, fake_owned_bytes).chunk == 256);
        const int64_t at_256 = mib(352 + 96);
        CHECK(select_zero_slot_fallback(at_256, fake_owned_bytes).chunk == 256);
        CHECK(select_zero_slot_fallback(at_256 - 1, fake_owned_bytes).chunk == 128);
        const int64_t at_128 = mib(288 + 96);
        CHECK(select_zero_slot_fallback(at_128, fake_owned_bytes).chunk == 128);
        CHECK(select_zero_slot_fallback(at_128 - 1, fake_owned_bytes).chunk == 0);
    }

    // A per-call policy may price a larger set with another floor; the defaults stay untouched.
    {
        ZeroSlotPolicy wide;
        wide.max_chunk = 1024;
        wide.min_chunk = 256;
        wide.floor_mib = 100;
        const ZeroSlotPick p = select_zero_slot_fallback(mib(576), fake_owned_bytes, wide);
        CHECK(p.chunk == 256);
        CHECK(p.own_mib == 352);
        CHECK(p.floor_mib == 100);
    }

    // Degenerate and overflow inputs.
    CHECK(select_zero_slot_fallback(0, fake_owned_bytes).chunk == 0);
    CHECK(select_zero_slot_fallback(-1, fake_owned_bytes).chunk == 0);
    CHECK(select_zero_slot_fallback(mib(1024), fake_owned_bytes).chunk == 512);
    CHECK(select_zero_slot_fallback(std::numeric_limits<int64_t>::max(), fake_owned_bytes).chunk == 512);

    std::printf("%s\n", failed ? "FAILED" : "owned_prefill_policy_test: ok");
    return failed ? 1 : 0;
}
