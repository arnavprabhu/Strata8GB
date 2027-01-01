// strata-inkling CUDA: when the global K/V may grow in VRAM (strata/core/ink_kv_grow.hpp, #6770 / #6755).
// A model of the growth loop: the card has room for the K/V of the whole planned context after the experts are in; every
// 8K step is one request for more. The old check (free memory against the WHOLE new K/V) stopped at about half of the context
// with a gigabyte free; the new one (net growth plus one held old visit) reaches the full context.
#include "strata/core/ink_kv_grow.hpp"

#include <cstdio>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

constexpr size_t kPerPos = 4096;            // K+V of one visit for one position (8 heads x 128 dim x 2 x 2 B)
constexpr size_t kFloor = 256ull << 20;

// the grow rule as it was before the fix (the whole new K/V against the free memory)
bool old_fits(size_t vfree, int n_glob, int slots, int new_cap) {
    return vfree > kFloor + (size_t)n_glob * slots * (size_t)new_cap * kPerPos;
}

// returns the context the K/V reached when requests grow it by 1 position beyond the capacity each time
template <typename Fits>
int run(size_t free_after_alloc_start, int n_glob, int slots, int start_cap, int max_ctx, Fits fits) {
    size_t vfree = free_after_alloc_start;
    int cap = start_cap;
    while (cap < max_ctx) {
        const int next = ink_kv_next_cap(cap, cap + 1, max_ctx);
        if (!fits(vfree, n_glob, slots, cap, next)) return cap;
        vfree -= (size_t)n_glob * slots * (size_t)(next - cap) * kPerPos;     // the net growth stays in the card
        cap = next;
    }
    return cap;
}
}  // namespace

int main() {
    // next capacity: whole 8K steps, covers the request, never past the context, 64-aligned
    CHECK(ink_kv_next_cap(8192, 8193, 131072) == 16384);
    CHECK(ink_kv_next_cap(8192, 20000, 131072) == 20032);
    CHECK(ink_kv_next_cap(120000, 120001, 131072) == 128064 || ink_kv_next_cap(120000, 120001, 131072) % 64 == 0);
    CHECK(ink_kv_next_cap(131000, 131001, 131072) == 131072);
    CHECK(ink_kv_next_cap(8192, 8193, 8192 + 64) == 8256);

    // peak bytes: net growth of all visits plus one held old visit; zero when nothing grows
    CHECK(ink_kv_grow_peak_bytes(8, 1, 8192, 16384, kPerPos) == 8ull * 8192 * kPerPos + 8192ull * kPerPos);
    CHECK(ink_kv_grow_peak_bytes(8, 2, 8192, 16384, kPerPos) == 2 * (8ull * 8192 * kPerPos + 8192ull * kPerPos));
    CHECK(ink_kv_grow_peak_bytes(0, 1, 8192, 16384, kPerPos) == 0);
    CHECK(ink_kv_grow_peak_bytes(8, 1, 16384, 16384, kPerPos) == 0);

    // the plan left room for the whole 131072-token K/V (8 visits), the one visit that is held twice while it grows
    // (the planner's growth margin), the floor and 64 MiB spare
    const int max_ctx = 131072;
    const int n_glob = 8;
    const size_t one_visit = (size_t)max_ctx * kPerPos;
    const size_t room = (size_t)n_glob * max_ctx * kPerPos + one_visit + kFloor + (64ull << 20);
    const int start = 8192;
    const size_t free_start = room - (size_t)n_glob * start * kPerPos;       // after the first 8K are in the card
    const int reached_old = run(free_start, n_glob, 1, start, max_ctx, [](size_t f, int g, int s, int, int nx) { return old_fits(f, g, s, nx); });
    const int reached_new = run(free_start, n_glob, 1, start, max_ctx, [](size_t f, int g, int s, int oc, int nx) {
        return ink_kv_grow_fits(f, kFloor, g, s, oc, nx, kPerPos); });
    std::printf("old rule reached %d of %d tokens, new rule %d\n", reached_old, max_ctx, reached_new);
    CHECK(reached_old < max_ctx * 6 / 10);        // the bug: stops at about half
    CHECK(reached_old > max_ctx * 4 / 10);
    CHECK(reached_new == max_ctx);                // the fix: the whole planned context

    // a card with room for only 3/4 of the context: the new rule gets as far as the room allows (not less than the old one)
    const size_t room34 = (size_t)n_glob * (max_ctx * 3 / 4) * kPerPos + kFloor + (64ull << 20);
    const size_t free34 = room34 - (size_t)n_glob * start * kPerPos;
    const int old34 = run(free34, n_glob, 1, start, max_ctx, [](size_t f, int g, int s, int, int nx) { return old_fits(f, g, s, nx); });
    const int new34 = run(free34, n_glob, 1, start, max_ctx, [](size_t f, int g, int s, int oc, int nx) {
        return ink_kv_grow_fits(f, kFloor, g, s, oc, nx, kPerPos); });
    CHECK(new34 > old34);
    CHECK(new34 > max_ctx * 6 / 10 && new34 <= max_ctx * 3 / 4 + 8192);

    // target: the full step when it fits, the tight one when only that fits, 0 when nothing fits
    const size_t plenty = (size_t)n_glob * 40000 * kPerPos + kFloor;
    CHECK(ink_kv_grow_target(plenty, kFloor, n_glob, 1, 8192, 8193, max_ctx, kPerPos) == 16384);
    const size_t tight_only = kFloor + ink_kv_grow_peak_bytes(n_glob, 1, 8192, 8448, kPerPos) + 1;
    CHECK(ink_kv_grow_target(tight_only, kFloor, n_glob, 1, 8192, 8193, max_ctx, kPerPos) == 8448);
    CHECK(ink_kv_grow_target(kFloor, kFloor, n_glob, 1, 8192, 8193, max_ctx, kPerPos) == 0);
    CHECK(ink_kv_grow_target(0, kFloor, n_glob, 1, 8192, 8193, max_ctx, kPerPos) == 0);

    // #6905: when the card cannot grow the K/V and the rest goes to host RAM, the host tail is the WHOLE rest of the context (so no later, longer request
    // needs to grow it again), and only if that does not fit in host memory just what the request needs
    CHECK(ink_kv_host_tail_full(40960, 65536) == 24576);       // the reporter: the card stopped at 40960 of a 64K context
    CHECK(ink_kv_host_tail_need(40960, 49152) == 8192);
    CHECK(ink_kv_host_tail_full(40960, 65536) > ink_kv_host_tail_need(40960, 41984));
    CHECK(ink_kv_host_tail_full(65536, 65536) == 0);           // nothing left to map
    CHECK(ink_kv_host_tail_full(70000, 65536) == 0);           // never negative
    CHECK(ink_kv_host_tail_need(8192, 8192) == 0);
    // a K/V that grew to its host tail serves every position up to max_ctx: dev + full tail == max_ctx
    for (int dev : {256, 8192, 32768, 40960, 65471}) CHECK(dev + ink_kv_host_tail_full(dev, 65536) == 65536);

    // #6770, K/V in virtual memory: the context the card still reaches. The reporter's RTX 4090 (DSpark: the copy path failed at 99,328 tokens with 1,244 MiB free); FP8 = 2,112 B a position
    // and visit for 8 global visits, plus 4,096 B of drafter context: the range path uses the free memory down to the 256 MiB floor.
    {
        const size_t per_pos = (size_t)8 * 2112 + 4096;
        const size_t vfree = 1244ull << 20;
        CHECK(ink_kv_reach_ctx(99328, vfree, kFloor, per_pos, 131072) == 131072);   // the reporter's 4090: the free 1,244 MiB hold the rest of a 128K context (49K positions more)
        const int reach = ink_kv_reach_ctx(99328, vfree, kFloor, per_pos, 1 << 20);
        CHECK(reach > 99328 && reach % 256 == 0);
        CHECK((size_t)(reach - 99328) * per_pos <= vfree - kFloor);          // what it maps fits
        CHECK((size_t)(reach + 256 - 99328) * per_pos > vfree - kFloor);     // and it is the last 256-position step that does
        CHECK(ink_kv_reach_ctx(99328, kFloor, kFloor, per_pos, 131072) == 99328);   // nothing free above the floor: what is mapped
        CHECK(ink_kv_reach_ctx(99328, 0, kFloor, per_pos, 131072) == 99328);
        CHECK(ink_kv_reach_ctx(8192, (size_t)64 << 30, kFloor, per_pos, 131072) == 131072);   // lots of room: max_ctx
        CHECK(ink_kv_reach_ctx(8192, vfree, kFloor, per_pos, 8192) == 8192);                  // never above max_ctx
    }

    // Host KV budget helpers: startup fit, runtime spill gate, and atomic rollback
    {
        constexpr uint64_t GiB = 1ull << 30;
        constexpr uint64_t kHostOsRes = 2 * GiB;
        constexpr size_t kFp8PerVisit = 2112;
        constexpr size_t kFp16PerVisit = 4096;
        constexpr size_t kFp8AllGlob = 8 * kFp8PerVisit;    // 16,896 B/pos (1 slot)
        constexpr size_t kFp16AllGlob = 8 * kFp16PerVisit;  // 32,768 B/pos (1 slot)
        constexpr int k262k = 262144;

        // Low host RAM (<= 2 GiB OS reserve) or degenerate geometry disables host KV offload (returns 0, never max_ctx)
        for (uint64_t low_ram : {uint64_t{0}, 1 * GiB, 2 * GiB}) {
            CHECK(ink_kv_host_fit_ctx(low_ram, kHostOsRes, kFp8AllGlob, k262k, false, nullptr) == 0);
            CHECK(ink_kv_host_fit_ctx(low_ram, kHostOsRes, kFp16AllGlob, k262k, false, nullptr) == 0);
            CHECK(ink_kv_host_fit_ctx(low_ram, kHostOsRes, kFp8AllGlob, k262k, true, nullptr) == 0);
            CHECK(ink_kv_host_fit_ctx(low_ram, kHostOsRes, kFp16AllGlob, k262k, true, nullptr) == 0);
            CHECK(!ink_kv_host_tail_allowed(8192, 1, kFp8PerVisit, low_ram, kHostOsRes, false, nullptr));
            CHECK(!ink_kv_host_tail_allowed(8192, 1, kFp16PerVisit, low_ram, kHostOsRes, true, nullptr));
        }
        CHECK(ink_kv_host_fit_ctx(30 * GiB, kHostOsRes, 0, k262k, false, nullptr) == 0);
        CHECK(ink_kv_host_fit_ctx(30 * GiB, kHostOsRes, kFp8AllGlob, 0, false, nullptr) == 0);
        CHECK(!ink_kv_host_tail_allowed(0, 1, kFp8PerVisit, 30 * GiB, kHostOsRes, false, nullptr));
        CHECK(!ink_kv_host_tail_allowed(8192, 0, kFp8PerVisit, 30 * GiB, kHostOsRes, false, nullptr));
        CHECK(!ink_kv_host_tail_allowed(8192, 1, 0, 30 * GiB, kHostOsRes, false, nullptr));

        // High-RAM Linux host (30 GiB): 45% = 13.5 GiB; both FP8 (4.125 GiB) and FP16 (8.00 GiB) fit full 262K
        CHECK(ink_kv_host_fit_ctx(30 * GiB, kHostOsRes, kFp8AllGlob, k262k, false, nullptr) == k262k);
        CHECK(ink_kv_host_fit_ctx(30 * GiB, kHostOsRes, kFp16AllGlob, k262k, false, nullptr) == k262k);
        CHECK(ink_kv_host_tail_allowed(k262k, 1, kFp8PerVisit, 30 * GiB, kHostOsRes, false, nullptr));
        CHECK(ink_kv_host_tail_allowed(k262k, 1, kFp16PerVisit, 30 * GiB, kHostOsRes, false, nullptr));

        // Tighter Linux host (16 GiB): 45% = 7.2 GiB; FP8 full 262K (4.125 GiB) fits, FP16 full 262K (8.00 GiB) is capped
        CHECK(ink_kv_host_fit_ctx(16 * GiB, kHostOsRes, kFp8AllGlob, k262k, false, nullptr) == k262k);
        const int lin16_fp16 = ink_kv_host_fit_ctx(16 * GiB, kHostOsRes, kFp16AllGlob, k262k, false, nullptr);
        CHECK(lin16_fp16 > 0 && lin16_fp16 < k262k && (lin16_fp16 % 64) == 0);
        CHECK(strata::ink_pin_rule(false, (uint64_t)lin16_fp16 * kFp16AllGlob, 16 * GiB, nullptr).pin);
        CHECK(!strata::ink_pin_rule(false, (uint64_t)(lin16_fp16 + 64) * kFp16AllGlob, 16 * GiB, nullptr).pin);
        const char* why = nullptr;
        CHECK(!ink_kv_host_tail_allowed(k262k, 1, kFp16PerVisit, 16 * GiB, kHostOsRes, false, nullptr, &why));
        CHECK(why != nullptr && why[0] != '\0');
        CHECK(ink_kv_host_tail_allowed(lin16_fp16, 1, kFp16PerVisit, 16 * GiB, kHostOsRes, false, nullptr));
        // Linux 8 GiB: 45% = 3.6 GiB caps FP8 (4.125 GiB) below 262K
        const int lin8_fp8 = ink_kv_host_fit_ctx(8 * GiB, kHostOsRes, kFp8AllGlob, k262k, false, nullptr);
        CHECK(lin8_fp8 > 0 && lin8_fp8 < k262k && (lin8_fp8 % 64) == 0);
        CHECK(strata::ink_pin_rule(false, (uint64_t)lin8_fp8 * kFp8AllGlob, 8 * GiB, nullptr).pin);
        CHECK(!strata::ink_pin_rule(false, (uint64_t)(lin8_fp8 + 64) * kFp8AllGlob, 8 * GiB, nullptr).pin);
        CHECK(!ink_kv_host_tail_allowed(k262k, 1, kFp8PerVisit, 8 * GiB, kHostOsRes, false, nullptr));

        // Windows 8 GiB floor: <= 8 GiB available leaves 0 room for pinning
        CHECK(ink_kv_host_fit_ctx(8 * GiB, kHostOsRes, kFp8AllGlob, k262k, true, nullptr) == 0);
        CHECK(ink_kv_host_fit_ctx(8 * GiB, kHostOsRes, kFp16AllGlob, k262k, true, nullptr) == 0);
        CHECK(!ink_kv_host_tail_allowed(8192, 1, kFp8PerVisit, 8 * GiB, kHostOsRes, true, nullptr));
        // Windows 10 GiB: 35% = 3.5 GiB, but 8 GiB floor leaves only 2 GiB (65,536 FP16 tokens)
        CHECK(ink_kv_host_fit_ctx(10 * GiB, kHostOsRes, kFp16AllGlob, k262k, true, nullptr) == 65536);
        CHECK(ink_kv_host_tail_allowed(65536, 1, kFp16PerVisit, 10 * GiB, kHostOsRes, true, nullptr));
        CHECK(!ink_kv_host_tail_allowed(65536 + 64, 1, kFp16PerVisit, 10 * GiB, kHostOsRes, true, nullptr));
        // Windows 16 GiB: 35% = 5.6 GiB (tighter than 8 GiB floor); FP8 full 262K (4.125 GiB) fits, FP16 is capped
        CHECK(ink_kv_host_fit_ctx(16 * GiB, kHostOsRes, kFp8AllGlob, k262k, true, nullptr) == k262k);
        const int win16_fp16 = ink_kv_host_fit_ctx(16 * GiB, kHostOsRes, kFp16AllGlob, k262k, true, nullptr);
        CHECK(win16_fp16 > 0 && win16_fp16 < k262k && (win16_fp16 % 64) == 0);
        CHECK(strata::ink_pin_rule(true, (uint64_t)win16_fp16 * kFp16AllGlob, 16 * GiB, nullptr).pin);
        CHECK(!strata::ink_pin_rule(true, (uint64_t)(win16_fp16 + 64) * kFp16AllGlob, 16 * GiB, nullptr).pin);
        // Windows 64 GiB with 4 slots FP16: min(16 GiB, 35% of 64 = 22.4 GiB) = 16 GiB cap -> 131,072 tokens
        CHECK(ink_kv_host_fit_ctx(64 * GiB, kHostOsRes, 4 * kFp16AllGlob, k262k, true, nullptr) == 131072);
        CHECK(ink_kv_host_tail_allowed(131072, 4, kFp16PerVisit, 64 * GiB, kHostOsRes, true, nullptr));
        CHECK(!ink_kv_host_tail_allowed(131072 + 64, 4, kFp16PerVisit, 64 * GiB, kHostOsRes, true, nullptr));

        // STRATA_INK_PIN_GB=0 disables pinning on both Linux and Windows
        CHECK(ink_kv_host_fit_ctx(64 * GiB, kHostOsRes, kFp8AllGlob, k262k, false, "0") == 0);
        CHECK(ink_kv_host_fit_ctx(64 * GiB, kHostOsRes, kFp16AllGlob, k262k, true, "0") == 0);
        CHECK(!ink_kv_host_tail_allowed(8192, 1, kFp8PerVisit, 64 * GiB, kHostOsRes, false, "0"));
        CHECK(!ink_kv_host_tail_allowed(8192, 1, kFp16PerVisit, 64 * GiB, kHostOsRes, true, "0"));

        // Numeric STRATA_INK_PIN_GB overrides
        // 2 GiB cap: 65,536 FP16 tokens (2.00 GiB) fit, +64 exceeds 2 GiB
        CHECK(ink_kv_host_fit_ctx(30 * GiB, kHostOsRes, kFp16AllGlob, k262k, false, "2") == 65536);
        CHECK(ink_kv_host_tail_allowed(65536, 1, kFp16PerVisit, 30 * GiB, kHostOsRes, false, "2"));
        CHECK(!ink_kv_host_tail_allowed(65536 + 64, 1, kFp16PerVisit, 30 * GiB, kHostOsRes, false, "2"));
        // 4 GiB cap on FP8 (16,896 B/pos): 4 GiB / 16896 = 254,200 -> 64-aligned 254,144 < 262,144
        const int cap4_fp8 = ink_kv_host_fit_ctx(30 * GiB, kHostOsRes, kFp8AllGlob, k262k, false, "4");
        CHECK(cap4_fp8 == 254144);
        CHECK((uint64_t)cap4_fp8 * kFp8AllGlob <= 4 * GiB);
        CHECK((uint64_t)(cap4_fp8 + 64) * kFp8AllGlob > 4 * GiB);
        CHECK(ink_kv_host_tail_allowed(cap4_fp8, 1, kFp8PerVisit, 30 * GiB, kHostOsRes, false, "4"));
        CHECK(!ink_kv_host_tail_allowed(k262k, 1, kFp8PerVisit, 30 * GiB, kHostOsRes, false, "4"));
        // Windows override still respects the 8 GiB available RAM floor (10 GiB avail + "16" -> 2 GiB max)
        CHECK(ink_kv_host_fit_ctx(10 * GiB, kHostOsRes, kFp16AllGlob, k262k, true, "16") == 65536);

        // Atomic rollback model: partial failure at visit v frees global visits 0..v, leaves SWA visits untouched
        struct MockKvDesc {
            int cap_pos = 0;
            int dev_cap = 0;
            int host_cap = 0;
            bool is_swa = false;
        };
        constexpr int kVisits = 10;
        MockKvDesc desc[kVisits]{};
        bool host_live[kVisits]{};
        int free_calls[kVisits]{};
        for (int i = 0; i < kVisits; ++i) {
            const bool swa = (i % 3 == 1);  // visits 1, 4, 7 are SWA (e.g. swa_in_host)
            desc[i].is_swa = swa;
            desc[i].dev_cap = swa ? 4096 : 8192;
            desc[i].host_cap = swa ? 0 : 16384;
            desc[i].cap_pos = desc[i].dev_cap + desc[i].host_cap;
            host_live[i] = true;  // SWA may hold swa_in_host; global holds mapped host KV
        }
        const int failed_v = 6;
        ink_kv_rollback_host_visits(failed_v, desc, [&](int u) noexcept {
            host_live[u] = false;
            ++free_calls[u];
        });
        for (int i = 0; i < kVisits; ++i) {
            if (i <= failed_v && !desc[i].is_swa) {
                CHECK(!host_live[i]);
                CHECK(free_calls[i] == 1);
                CHECK(desc[i].host_cap == 0);
                CHECK(desc[i].cap_pos == desc[i].dev_cap);
            } else if (desc[i].is_swa) {
                CHECK(host_live[i]);
                CHECK(free_calls[i] == 0);
                CHECK(desc[i].cap_pos == 4096);
            } else {
                // visits > failed_v untouched by rollback
                CHECK(host_live[i]);
                CHECK(free_calls[i] == 0);
                CHECK(desc[i].host_cap == 16384);
            }
        }
    }

    // CUDA VMM KV chunk-budget rules: non-elastic floor refusal, VramGuard cap, elastic min_keep_bytes_ refusal,
    // and atomic multi-buffer mapping/rollback chunk-count invariants
    {
        constexpr uint64_t kGran = 2ull << 20;  // 2 MiB VMM chunk
        constexpr size_t kVmmFloor = 256ull << 20;

        // Non-elastic: 256 MiB floor strictly enforced (reclaimable_chunks == 0, donated_chunks == 0)
        CHECK(ink_kv_vmm_free_chunks(0, kVmmFloor, false, 0, kGran) == 0);
        CHECK(ink_kv_vmm_free_chunks(kVmmFloor, kVmmFloor, false, 0, kGran) == 0);
        CHECK(ink_kv_vmm_free_chunks(kVmmFloor + 10 * kGran, kVmmFloor, false, 0, kGran) == 10);
        CHECK(ink_kv_vmm_free_chunks(kVmmFloor + 10 * kGran, kVmmFloor, false, 0, 0) == 0);

        // VramGuard cap: takes the minimum of (vfree - floor) and guard_spare_bytes
        CHECK(ink_kv_vmm_free_chunks(kVmmFloor + 20 * kGran, kVmmFloor, true, 6 * kGran, kGran) == 6);
        CHECK(ink_kv_vmm_free_chunks(kVmmFloor + 4 * kGran, kVmmFloor, true, 12 * kGran, kGran) == 4);
        CHECK(ink_kv_vmm_free_chunks(kVmmFloor - kGran, kVmmFloor, true, 12 * kGran, kGran) == 0);

        // Non-elastic target selection: full -> tight -> spill (0)
        {
            InkKvVmmBudget b{};
            b.vfree = kVmmFloor + 128 * kGran;  // 256 MiB above floor = 128 chunks
            b.floor_b = kVmmFloor;
            b.gran = kGran;
            CHECK(ink_kv_vmm_select_target(8192, 16384, 8448, 128, 8, b) == 16384);  // exact fit for full
            CHECK(ink_kv_vmm_select_target(8192, 16384, 8448, 129, 8, b) == 8448);   // full refused, tight fits
            b.vfree = kVmmFloor + 7 * kGran;
            CHECK(ink_kv_vmm_select_target(8192, 16384, 8448, 129, 8, b) == 0);      // both refused -> spill
            b.vfree = kVmmFloor;
            CHECK(ink_kv_vmm_select_target(8192, 16384, 8448, 1, 1, b) == 0);        // at floor -> spill
            CHECK(ink_kv_vmm_select_target(8192, 16384, 8448, 0, 0, b) == 16384);    // 0 missing chunks -> fits
        }

        // Elastic cap refusal under min_keep_bytes_ (1.5 GiB floor on expert pool):
        // e.g. 2.0 GiB mapped experts -> only 512 MiB (256 chunks) reclaimable
        {
            constexpr uint64_t kMinKeepBytes = 1536ull << 20;  // InkElasticSec4Pool::min_keep_bytes_
            constexpr uint64_t kMappedExperts = 2048ull << 20;
            const int64_t reclaimable = (int64_t)((kMappedExperts - kMinKeepBytes) / kGran);  // 256 chunks
            InkKvVmmBudget b{};
            b.vfree = kVmmFloor + 40 * kGran;
            b.floor_b = kVmmFloor;
            b.guard_enabled = true;
            b.guard_spare_bytes = 20 * kGran;  // WDDM contention caps free VRAM to 20 chunks
            b.gran = kGran;
            b.donated_chunks = 10;
            b.reclaimable_chunks = reclaimable;
            CHECK(ink_kv_vmm_avail_chunks(b) == 20 + 10 + 256);
            CHECK(ink_kv_vmm_select_target(131072, 262144, 131328, 286, 32, b) == 262144);
            CHECK(ink_kv_vmm_select_target(131072, 262144, 131328, 287, 32, b) == 131328);  // exceeds min_keep_bytes_ -> tight
            CHECK(ink_kv_vmm_select_target(131072, 262144, 131328, 900, 287, b) == 0);      // both exceed cap -> spill
        }

        // Atomic multi-buffer mapping and rollback chunk-count invariants across 8 global visits x 4 buffers
        struct MockVmmBuf {
            std::vector<uint64_t> slots;
            int64_t mapped_count() const {
                int64_t n = 0;
                for (uint64_t h : slots) if (h != 0) ++n;
                return n;
            }
            bool map_range_atomic(int64_t lo, int64_t hi, const uint64_t* hs, size_t cnt, int fail_after = -1) {
                if (lo < 0 || hi < lo || hi > (int64_t)slots.size()) return false;
                int64_t need = 0;
                for (int64_t i = lo; i < hi; ++i) if (slots[(size_t)i] == 0) ++need;
                if (need == 0) return true;
                if (!hs || cnt < (size_t)need) return false;
                std::vector<int64_t> newly;
                size_t idx = 0;
                for (int64_t i = lo; i < hi; ++i) {
                    if (slots[(size_t)i] != 0) continue;
                    if (fail_after >= 0 && (int)newly.size() >= fail_after) {
                        for (auto it = newly.rbegin(); it != newly.rend(); ++it) slots[(size_t)*it] = 0;
                        return false;
                    }
                    slots[(size_t)i] = hs[idx++];
                    newly.push_back(i);
                }
                return true;
            }
            uint64_t unmap(int64_t c) {
                if (c < 0 || c >= (int64_t)slots.size()) return 0;
                const uint64_t h = slots[(size_t)c];
                slots[(size_t)c] = 0;
                return h;
            }
        };

        auto make_env = [&]() {
            // 8 global visits x 4 buffers (K, V, K_sc, V_sc); old_cap keeps [3, 3, 1, 1] chunks,
            // target wants [7, 7, 1, 1] chunks (0 missing for scale buffers, 8 missing per visit -> 64 total).
            std::vector<MockVmmBuf> bufs(32);
            std::vector<InkKvVmmBufPlan> plans;
            uint64_t seed_h = 1000;
            for (int v = 0; v < 8; ++v) {
                for (int b = 0; b < 4; ++b) {
                    const int64_t keep_c = (b < 2) ? 3 : 1;
                    const int64_t want_c = (b < 2) ? 7 : 1;
                    auto& buf = bufs[(size_t)(v * 4 + b)];
                    buf.slots.assign(16, 0);
                    for (int64_t c = 0; c < keep_c; ++c) buf.slots[(size_t)c] = seed_h++;
                    plans.push_back({v, b, keep_c, want_c, want_c - keep_c});
                }
            }
            return std::make_pair(std::move(bufs), std::move(plans));
        };

        // Case A: Mid-collection OOM (WDDM contention during vmm_chunk_new) -> zero leaked handles, zero new mappings
        {
            auto [bufs, plans] = make_env();
            std::vector<uint64_t> donated = {501, 502, 503, 504, 505};
            int os_alloc_budget = 20;  // need 64 total, 5 donated + 20 OS < 64
            uint64_t next_os_h = 9000;
            int live_os = 0;
            const bool ok = ink_kv_vmm_map_buffers_atomic<uint64_t>(
                plans,
                [&]() -> uint64_t {
                    if (donated.empty()) return 0;
                    uint64_t h = donated.back();
                    donated.pop_back();
                    return h;
                },
                [&]() -> uint64_t {
                    if (os_alloc_budget <= 0) return 0;
                    --os_alloc_budget;
                    ++live_os;
                    return next_os_h++;
                },
                [&](uint64_t h) { donated.push_back(h); },
                [&](uint64_t) { --live_os; },
                [&](const InkKvVmmBufPlan& p, const uint64_t* hs, size_t cnt) {
                    return bufs[(size_t)(p.visit * 4 + p.buf)].map_range_atomic(0, p.want_chunks, hs, cnt);
                },
                [&](const InkKvVmmBufPlan& p, int64_t c) {
                    return bufs[(size_t)(p.visit * 4 + p.buf)].unmap(c);
                });
            CHECK(!ok);
            CHECK(donated.size() == 5);
            CHECK(live_os == 0);
            for (const auto& p : plans) {
                CHECK(bufs[(size_t)(p.visit * 4 + p.buf)].mapped_count() == p.keep_chunks);
            }
        }

        // Case B: Mid-visit mapping failure at visit 5 buffer 1 (after mapping visits 0..4 and visit 5 buffer 0)
        // -> all chunks above old_cap rolled back across visits 0..5, donated restored, OS chunks freed, then tight retry succeeds
        {
            auto [bufs, plans] = make_env();
            std::vector<uint64_t> donated = {601, 602, 603, 604};
            uint64_t next_os_h = 10000;
            int live_os = 0;
            const bool ok = ink_kv_vmm_map_buffers_atomic<uint64_t>(
                plans,
                [&]() -> uint64_t {
                    if (donated.empty()) return 0;
                    uint64_t h = donated.back();
                    donated.pop_back();
                    return h;
                },
                [&]() -> uint64_t {
                    ++live_os;
                    return next_os_h++;
                },
                [&](uint64_t h) { donated.push_back(h); },
                [&](uint64_t) { --live_os; },
                [&](const InkKvVmmBufPlan& p, const uint64_t* hs, size_t cnt) {
                    const int fail_after = (p.visit == 5 && p.buf == 1) ? 2 : -1;
                    return bufs[(size_t)(p.visit * 4 + p.buf)].map_range_atomic(0, p.want_chunks, hs, cnt, fail_after);
                },
                [&](const InkKvVmmBufPlan& p, int64_t c) {
                    return bufs[(size_t)(p.visit * 4 + p.buf)].unmap(c);
                });
            CHECK(!ok);
            CHECK(donated.size() == 4);
            CHECK(live_os == 0);
            for (const auto& p : plans) {
                CHECK(bufs[(size_t)(p.visit * 4 + p.buf)].mapped_count() == p.keep_chunks);
            }

            // Now retry with a smaller `tight` plan (+1 chunk per K/V buffer = 16 chunks total): succeeds cleanly
            std::vector<InkKvVmmBufPlan> tight_plans;
            for (const auto& p : plans) {
                const int64_t want_c = (p.buf < 2) ? (p.keep_chunks + 1) : p.keep_chunks;
                tight_plans.push_back({p.visit, p.buf, p.keep_chunks, want_c, want_c - p.keep_chunks});
            }
            const bool ok_tight = ink_kv_vmm_map_buffers_atomic<uint64_t>(
                tight_plans,
                [&]() -> uint64_t {
                    if (donated.empty()) return 0;
                    uint64_t h = donated.back();
                    donated.pop_back();
                    return h;
                },
                [&]() -> uint64_t {
                    ++live_os;
                    return next_os_h++;
                },
                [&](uint64_t h) { donated.push_back(h); },
                [&](uint64_t) { --live_os; },
                [&](const InkKvVmmBufPlan& p, const uint64_t* hs, size_t cnt) {
                    return bufs[(size_t)(p.visit * 4 + p.buf)].map_range_atomic(0, p.want_chunks, hs, cnt);
                },
                [&](const InkKvVmmBufPlan& p, int64_t c) {
                    return bufs[(size_t)(p.visit * 4 + p.buf)].unmap(c);
                });
            CHECK(ok_tight);
            CHECK(donated.empty());
            CHECK(live_os == 12);  // 16 needed - 4 donated = 12 OS chunks
            for (const auto& p : tight_plans) {
                CHECK(bufs[(size_t)(p.visit * 4 + p.buf)].mapped_count() == p.want_chunks);
            }
        }
    }

    if (failed) {
        std::fprintf(stderr, "ink_kv_grow_test: %d failed\n", failed);
        return 1;
    }
    std::printf("ink_kv_grow_test: ok\n");
    return 0;
}
