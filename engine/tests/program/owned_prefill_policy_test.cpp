// Owned-prefill chunk step-down and budget policy tests: no GPU, no model.
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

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

    // 2. Per-candidate headroom boundaries
    CHECK(headroom_mib(6144) == 512);
    CHECK(headroom_mib(1024) == 512);
    CHECK(headroom_mib(513) == 512);
    CHECK(headroom_mib(512) == 128);
    CHECK(headroom_mib(257) == 128);
    CHECK(headroom_mib(256) == 96);
    CHECK(headroom_mib(128) == 96);
    CHECK(headroom_bytes(1024) == mib(512));
    CHECK(headroom_bytes(512) == mib(128));
    CHECK(headroom_bytes(256) == mib(96));
    CHECK(headroom_bytes(128) == mib(96));

    // 3. owned_stage_fits boundary & overflow safety checks
    CHECK(owned_stage_fits(1024, (uint64_t) mib(672), mib(672 + 512)));
    CHECK(!owned_stage_fits(1024, (uint64_t) mib(672), mib(672 + 512) - 1));
    CHECK(owned_stage_fits(512, (uint64_t) mib(416), mib(416 + 128)));
    CHECK(!owned_stage_fits(512, (uint64_t) mib(416), mib(416 + 128) - 1));
    CHECK(owned_stage_fits(256, (uint64_t) mib(288), mib(288 + 96)));
    CHECK(!owned_stage_fits(256, (uint64_t) mib(288), mib(288 + 96) - 1));
    CHECK(owned_stage_fits(128, (uint64_t) mib(224), mib(224 + 96)));
    CHECK(!owned_stage_fits(128, (uint64_t) mib(224), mib(224 + 96) - 1));
    CHECK(!owned_stage_fits(128, 0, 0));
    CHECK(!owned_stage_fits(128, 0, -1));
    CHECK(!owned_stage_fits(128, std::numeric_limits<uint64_t>::max() - 16, mib(1024)));

    // 4. Step-down selection from 1024 using per-candidate headroom:
    //    fake_owned_bytes: 1024 -> 672 MiB (+512 = 1184), 512 -> 416 (+128 = 544), 256 -> 288 (+96 = 384), 128 -> 224 (+96 = 320).
    auto step_from = [&](int64_t start_chunk, int64_t free_b) {
        return select_step_down_chunk(start_chunk, [&](int64_t c) {
            return owned_stage_fits(c, fake_owned_bytes(c), free_b);
        });
    };

    // Ample VRAM: 1024 fits directly; step-down from 2048 picks 1024 when 1536 doesn't fit.
    CHECK(owned_stage_fits(1024, fake_owned_bytes(1024), mib(1200)));
    CHECK(step_from(2048, mib(1200)) == 1024);

    // 1024 -> 512: 600 MiB free fails 1024 (needs 1184 MiB), would also have failed 512 under frozen 512 MiB headroom (928 MiB),
    // but succeeds at 512 with per-candidate 128 MiB headroom (needs 544 MiB).
    CHECK(!owned_stage_fits(1024, fake_owned_bytes(1024), mib(600)));
    CHECK(step_from(1024, mib(600)) == 512);

    // 1024 -> 256 and 512 -> 256: 400 MiB free fails 512 (needs 544 MiB) and fits 256 (needs 384 MiB).
    CHECK(!owned_stage_fits(512, fake_owned_bytes(512), mib(400)));
    CHECK(step_from(1024, mib(400)) == 256);
    CHECK(step_from(512, mib(400)) == 256);

    // 1024 -> 128, 512 -> 128, 256 -> 128: 340 MiB free fails 256 (needs 384 MiB) and fits 128 (needs 320 MiB).
    CHECK(!owned_stage_fits(256, fake_owned_bytes(256), mib(340)));
    CHECK(step_from(1024, mib(340)) == 128);
    CHECK(step_from(512, mib(340)) == 128);
    CHECK(step_from(256, mib(340)) == 128);

    // Below 128 budget (319 MiB): no step-down candidate fits.
    CHECK(step_from(1024, mib(319)) == 0);
    CHECK(step_from(256, mib(319)) == 0);
    CHECK(step_from(128, mib(500)) == 0);

    // Multi-stage check: stage 0 has plenty of VRAM, stage 1 is tight and forces 1024 -> 256.
    const std::vector<int64_t> stage_free = {mib(4096), mib(400)};
    const int64_t multi_pick = select_step_down_chunk(1024, [&](int64_t c) {
        for (const int64_t fb : stage_free) {
            if (!owned_stage_fits(c, fake_owned_bytes(c), fb)) return false;
        }
        return true;
    });
    CHECK(multi_pick == 256);

    // 5. Auto-cache owned-prefill spill fallback alignment
    constexpr int64_t blob = mib(4);   // 4 MiB per expert slot
    constexpr int64_t max_slots = 512;
    constexpr int64_t late_mib = 256;
    // own_mib(c) = (fake_owned_bytes(c) >> 20) + 64:
    //   1024 -> 736 MiB (+256 + 96 = 1088 MiB)
    //    512 -> 480 MiB (+256 + 96 =  832 MiB)
    //    256 -> 352 MiB (+256 + 96 =  704 MiB)
    //    128 -> 288 MiB (+256 + 96 =  640 MiB)
    CHECK(owned_buffer_mib(fake_owned_bytes(1024)) == 736);
    CHECK(owned_buffer_mib(fake_owned_bytes(512)) == 480);
    CHECK(owned_buffer_mib(fake_owned_bytes(256)) == 352);
    CHECK(owned_buffer_mib(fake_owned_bytes(128)) == 288);

    // Enough room for 1024 + 64 slots (1088 + 256 = 1344 MiB)
    {
        const SpillPick p = select_spill_fallback(mib(1400), 0, blob, max_slots, late_mib, fake_owned_bytes);
        CHECK(p.chunk == 1024 && p.slots == 78 && p.own_mib == 736 && p.late_mib == late_mib && p.floor_mib == 96);
    }
    // 1024 leaves < 64 slots, 512 leaves >= 64 slots (832 + 256 = 1088 MiB)
    {
        const SpillPick p = select_spill_fallback(mib(1120), 0, blob, max_slots, late_mib, fake_owned_bytes);
        CHECK(p.chunk == 512 && p.slots == 72 && p.own_mib == 480 && p.floor_mib == 96);
    }
    // 512 leaves < 64 slots, 256 leaves >= 64 slots (704 + 256 = 960 MiB)
    {
        const SpillPick p = select_spill_fallback(mib(980), 0, blob, max_slots, late_mib, fake_owned_bytes);
        CHECK(p.chunk == 256 && p.slots == 69 && p.own_mib == 352 && p.floor_mib == 96);
    }
    // 256 leaves < 64 slots, 128 leaves >= 64 slots (640 + 256 = 896 MiB)
    {
        const SpillPick p = select_spill_fallback(mib(900), 0, blob, max_slots, late_mib, fake_owned_bytes);
        CHECK(p.chunk == 128 && p.slots == 65 && p.own_mib == 288 && p.floor_mib == 96);
    }
    // Tight card where only 128 leaves a few slots (< 64)
    {
        const SpillPick p = select_spill_fallback(mib(660), 0, blob, max_slots, late_mib, fake_owned_bytes);
        CHECK(p.chunk == 128 && p.slots == 5 && p.own_mib == 288 && p.floor_mib == 96);
    }
    // Too tight even for 128 + 1 slot -> returns 0 slots (falls through to host-head / 0-slot fallback)
    {
        const SpillPick p = select_spill_fallback(mib(640), 0, blob, max_slots, late_mib, fake_owned_bytes);
        CHECK(p.slots == 0 && p.chunk == 0);
    }

    // 6. 0-slot ExpertCache fallback alignment with serve-mode owned_stage_fits
    //    512 needs 480 + 96 = 576 MiB; 256 needs 352 + 96 = 448 MiB; 128 needs 288 + 96 = 384 MiB.
    {
        const int64_t fb = mib(576);
        const ZeroSlotPick z = select_zero_slot_fallback(fb, fake_owned_bytes);
        CHECK(z.chunk == 512 && z.own_mib == 480 && z.floor_mib == 96);
        CHECK(owned_stage_fits(z.chunk, fake_owned_bytes(z.chunk), fb));
    }
    {
        const int64_t fb = mib(448);
        const ZeroSlotPick z = select_zero_slot_fallback(fb, fake_owned_bytes);
        CHECK(z.chunk == 256 && z.own_mib == 352 && z.floor_mib == 96);
        CHECK(owned_stage_fits(z.chunk, fake_owned_bytes(z.chunk), fb));
    }
    {
        const int64_t fb = mib(384);
        const ZeroSlotPick z = select_zero_slot_fallback(fb, fake_owned_bytes);
        CHECK(z.chunk == 128 && z.own_mib == 288 && z.floor_mib == 96);
        CHECK(owned_stage_fits(z.chunk, fake_owned_bytes(z.chunk), fb));
    }
    {
        const ZeroSlotPick z = select_zero_slot_fallback(mib(383), fake_owned_bytes);
        CHECK(z.chunk == 0 && z.own_mib == 0);
    }

    std::printf("%s\n", failed ? "FAILED" : "owned_prefill_policy_test: ok");
    return failed ? 1 : 0;
}
