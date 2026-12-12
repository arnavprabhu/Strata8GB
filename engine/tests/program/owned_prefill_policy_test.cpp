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

// Synthetic serve estimator resembling Prefill::bytes_needed (not the 2 MiB-aligned owned count): a base plus a linear
// per-token term, deliberately not a multiple of 2 MiB.
static uint64_t fake_need_bytes(int64_t chunk) {
    // 1024 -> 670 MiB, 512 -> 414 MiB, 256 -> 286 MiB, 128 -> 222 MiB
    return ((uint64_t) (158 + chunk / 2) << 20) | 12345u;
}

// Synthetic owned-buffer estimator resembling Prefill::bytes_needed_owned (2 MiB-aligned base + linear per-token term).
static uint64_t fake_owned_bytes(int64_t chunk) {
    // Example 8 GB tight-card footprint: ~160 MiB base + ~0.5 MiB/token (rounded up to 2 MiB)
    //   1024 -> 672 MiB, 512 -> 416 MiB, 256 -> 288 MiB, 128 -> 224 MiB
    const uint64_t raw = (uint64_t) (160 + chunk / 2) << 20;
    const uint64_t gran = 2ull << 20;
    return ((raw + gran - 1) / gran) * gran;
}

// ---- references: the exact formulas fork main 3736849f3 ran before the shared helper ----------------------------

// fork main's serve ladder: 6144..512 tokens, margin fixed from the starting chunk, need = bytes_needed.
template <typename NeedFn>
static int64_t reference_serve_step_down(int64_t start_chunk, NeedFn&& need_bytes_fn, int64_t free_bytes) {
    const int64_t headroom_bytes = serve_headroom_mib(start_chunk) << 20;
    for (const int64_t c : {(int64_t) 6144, (int64_t) 4096, (int64_t) 3072, (int64_t) 2048,
                            (int64_t) 1536, (int64_t) 1024, (int64_t) 512}) {
        if (c >= start_chunk) continue;
        if ((int64_t) need_bytes_fn(c) + headroom_bytes <= free_bytes) return c;
    }
    return 0;
}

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

int main() {
    // 1. Serve ladder and next_step_down transitions: 512 is the floor, for arithmetic and init-failure retries.
    CHECK(kStepChunks.size() == 9);
    CHECK(kStepChunks.front() == 6144);
    CHECK(kStepChunks.back() == 128);
    CHECK(kServeStepChunks.size() == 7);
    CHECK(kServeStepChunks.front() == 6144);
    CHECK(kServeStepChunks.back() == 512);
    CHECK(kMinChunk == 512);
    for (size_t i = 1; i < kStepChunks.size(); ++i) CHECK(kStepChunks[i - 1] > kStepChunks[i]);
    for (size_t i = 1; i < kServeStepChunks.size(); ++i) CHECK(kServeStepChunks[i - 1] > kServeStepChunks[i]);
    CHECK(next_step_down(8192) == 6144);
    CHECK(next_step_down(6144) == 4096);
    CHECK(next_step_down(4096) == 3072);
    CHECK(next_step_down(3072) == 2048);
    CHECK(next_step_down(2048) == 1536);
    CHECK(next_step_down(1536) == 1024);
    CHECK(next_step_down(1024) == 512);
    CHECK(next_step_down(768) == 512);
    CHECK(next_step_down(513) == 512);
    CHECK(next_step_down(512) == 0);   // fork main's retry loop had no smaller candidate
    CHECK(next_step_down(256) == 0);
    CHECK(next_step_down(128) == 0);
    CHECK(next_step_down(64) == 0);
    CHECK(next_step_down(0) == 0);

    // The init-failure chain from every starting chunk reaches 512 and then refuses another retry.
    {
        constexpr int64_t starts[] = {16384, 8192, 6144, 4096, 3072, 2048, 1536, 1024, 512, 256, 128};
        for (const int64_t start : starts) {
            int64_t c = start;
            for (int steps = 0; steps < 32 && c > 512; ++steps) c = next_step_down(c);
            if (start > 512) {
                CHECK(c == 512);
                CHECK(next_step_down(c) == 0);
            } else {
                CHECK(c == start);
                CHECK(next_step_down(start) == 0);
            }
        }
    }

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

    // 900 MiB free from a 1024-token start: 512 fits its own 128 MiB tier (542 MiB) but not the starting
    // 512 MiB margin (926 MiB); 256 fits (798 MiB), but serve stops at 512: refused, as fork main did.
    CHECK(serve_stage_fits(fake_need_bytes(512), mib(900), 128));
    CHECK(!serve_stage_fits(fake_need_bytes(512), mib(900), serve_headroom_mib(1024)));
    CHECK(select_step_down_chunk(1024, [&](int64_t c) {
              return serve_stage_fits(fake_need_bytes(c), mib(900), serve_headroom_mib(1024));
          }) == 0);

    // A 1024-token start with 927 MiB free steps to 512 under the fixed margin; the 2 MiB-aligned owned count would not.
    CHECK(serve_stage_fits(fake_need_bytes(512), mib(927), serve_headroom_mib(1024)));
    CHECK(!serve_stage_fits(fake_owned_bytes(512), mib(927), serve_headroom_mib(1024)));
    CHECK(select_step_down_chunk(1024, [&](int64_t c) {
              return serve_stage_fits(fake_need_bytes(c), mib(927), serve_headroom_mib(1024));
          }) == 512);

    // A 512-token start keeps its 128 MiB margin below 512 too: 400 MiB free fits 128 (350 MiB), not 256 (414 MiB),
    // but the serve ladder refuses a candidate below 512.
    CHECK(select_step_down_chunk(512, [&](int64_t c) {
              return serve_stage_fits(fake_need_bytes(c), mib(400), serve_headroom_mib(512));
          }) == 0);

    // Whole free-memory range with two different byte estimates: the helper equals the fixed-margin reference,
    // including every case where fork main refused a step (reference 0).
    {
        constexpr int64_t starts[] = {128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384};
        for (const int64_t start : starts) {
            for (int64_t free_b = 0; free_b <= mib(3000); free_b += mib(7)) {
                for (int estimate = 0; estimate < 2; ++estimate) {
                    auto need = [&](int64_t c) -> uint64_t {
                        return estimate == 0 ? fake_need_bytes(c) : fake_owned_bytes(c);
                    };
                    const int64_t got = select_step_down_chunk(start, [&](int64_t c) {
                        return serve_stage_fits(need(c), free_b, serve_headroom_mib(start));
                    });
                    const int64_t want = reference_serve_step_down(start, need, free_b);
                    CHECK(got == want);
                    if (want == 0) CHECK(got == 0);
                    if (got != 0) {
                        CHECK(got < start);
                        CHECK(got >= 512);
                        CHECK(serve_stage_fits(need(got), free_b, serve_headroom_mib(start)));
                    }
                }
            }
        }
    }

    // 3. serve_stage_fits boundary and overflow safety
    CHECK(serve_stage_fits((uint64_t) mib(672), mib(672 + 512), 512));
    CHECK(!serve_stage_fits((uint64_t) mib(672), mib(672 + 512) - 1, 512));
    CHECK(serve_stage_fits((uint64_t) mib(416), mib(416 + 128), 128));
    CHECK(!serve_stage_fits((uint64_t) mib(416), mib(416 + 128) - 1, 128));
    CHECK(serve_stage_fits((uint64_t) mib(512), mib(512), 0));
    CHECK(!serve_stage_fits((uint64_t) mib(512), mib(512), 1));
    CHECK(!serve_stage_fits(0, 0, 512));
    CHECK(!serve_stage_fits(0, -1, 512));
    CHECK(!serve_stage_fits(0, mib(1), -1));
    CHECK(serve_stage_fits(0, mib(1), 0));
    CHECK(!serve_stage_fits(std::numeric_limits<uint64_t>::max(), std::numeric_limits<int64_t>::max(), 0));
    CHECK(!serve_stage_fits(0, std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()));
    CHECK(serve_stage_fits(0, std::numeric_limits<int64_t>::max(), 512));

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

    // 4 MiB blobs, a 200 MiB draft head and a 200-slot minimum: the spill pick follows the exact main formula.
    {
        constexpr int64_t blob = mib(4);
        constexpr int64_t extra = mib(200);
        constexpr int64_t late = 256;
        for (const int64_t free_mib : {1000, 1300, 2000}) {
            const SpillPick got = select_spill_fallback(mib(free_mib), extra, blob, 200, late, fake_owned_bytes);
            const RefSpill want = reference_spill(mib(free_mib), extra, blob, 200, late, fake_owned_bytes);
            CHECK(got.chunk == want.chunk);
            CHECK(got.slots == want.slots);
            CHECK(got.own_mib == want.own_mib);
        }
        // 1000 MiB free: 200 MiB draft head leaves 800; 1024 needs 736+256+100 = 1092 -> no; 512 needs 480+256+100 = 836
        // -> no; 256 needs 352+256+100 = 708 -> 23 slots, so 256 is picked.
        const SpillPick tight = select_spill_fallback(mib(1000), extra, blob, 200, late, fake_owned_bytes);
        CHECK(tight.chunk == 256);
        CHECK(tight.slots == (mib(1000 - 200 - 708)) / blob);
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

    // 4 MiB blobs, a 200 MiB draft head and the 1000/1300/2000 MiB free points: 0-slot uses own + 96 only,
    // exactly as fork main did (no late allocation, draft head or pipeline price here).
    {
        for (const int64_t free_mib : {1000, 1300, 2000}) {
            const ZeroSlotPick got = select_zero_slot_fallback(mib(free_mib), fake_owned_bytes);
            const RefZeroSlot want = reference_zero_slot(mib(free_mib), fake_owned_bytes);
            CHECK(got.chunk == want.chunk);
            CHECK(got.own_mib == want.own_mib);
        }
        CHECK(select_zero_slot_fallback(mib(1000), fake_owned_bytes).chunk == 512);
        CHECK(select_zero_slot_fallback(mib(1300), fake_owned_bytes).chunk == 512);
        CHECK(select_zero_slot_fallback(mib(2000), fake_owned_bytes).chunk == 512);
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
