// Unit tests for:
//   1. Batch slot host RAM reservation; ram_fit advisory by default, enforced only on opt-in (batch_ram_budget.hpp)
//   2. Pinned memory reserve ordering under STRATA_TEST_PIN_BUDGET_MIB (pin_budget.hpp)
//   3. Deterministic RAII pinned KV ownership, non-owning copy safety, and rollback accounting
#include "strata/core/batch_ram_budget.hpp"
#include "strata/core/batch_vram_budget.hpp"
#include "strata/core/pin_budget.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

using namespace strata::core;

namespace {

int g_checks = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

void test_batch_ram_budget() {
    // 1. 30 GB host with --conversation-cache-mib 4096 and a 40 GiB full arena exceeding available RAM:
    //    must drop optional full arena, preserve --conversation-cache-mib (not collapse to 8 GiB), and clamp by default.
    {
        BatchSlotRamInput in;
        in.available_bytes = 26 * GiB;
        in.slot_host_bytes = 4 * GiB;
        in.full_arena_bytes = 40 * GiB;
        in.conversation_cache_bytes = 4 * GiB;
        in.base_reserve_bytes = 8 * GiB;
        in.requested_slots = 6;
        in.stage_count = 1;
        in.enforce_ram_fit = true;

        const BatchSlotRamPlan p = plan_batch_slot_ram(in);
        check(p.optional_arena_bytes == 0, "30 GB host drops optional full arena when it exceeds available RAM");
        check(p.mandatory_later_bytes == 4 * GiB, "30 GB host preserves --conversation-cache-mib");
        check(p.total_reserve_bytes == 12 * GiB, "total reserve is 8 GiB base + 4 GiB conversation cache (not collapsed to 8 GiB)");
        check(p.ram_fit == 3, "14 GiB remaining fits 3 slots of 4 GiB each");
        check(p.final_fit == 3 && p.clamped, "ram_fit is enforced when opted in");
        in.enforce_ram_fit = BatchSlotRamInput{}.enforce_ram_fit;
        const BatchSlotRamPlan d = plan_batch_slot_ram(in);
        check(d.ram_fit == 3 && d.final_fit == 6 && !d.clamped, "the default is advisory: all requested slots are carved");
    }

    // 2. Planned resident headroom > 8 GiB is preserved on a small host
    {
        BatchSlotRamInput in;
        in.available_bytes = 26 * GiB;
        in.slot_host_bytes = 4 * GiB;
        in.full_arena_bytes = 40 * GiB;
        in.conversation_cache_bytes = 2 * GiB;
        in.resident_headroom_bytes = 10 * GiB;
        in.base_reserve_bytes = 8 * GiB;
        in.requested_slots = 6;
        in.enforce_ram_fit = true;

        const BatchSlotRamPlan p = plan_batch_slot_ram(in);
        check(p.effective_base_bytes == 10 * GiB, "planned resident headroom raises effective base to 10 GiB");
        check(p.total_reserve_bytes == 12 * GiB, "total reserve includes 10 GiB headroom + 2 GiB conversation cache");
        check(p.final_fit == 3 && p.clamped, "clamped to 3 slots");
    }

    // 3. Large host (128 GB) where full arena fits alongside conversation cache and base reserve
    {
        BatchSlotRamInput in;
        in.available_bytes = 100 * GiB;
        in.slot_host_bytes = 12 * GiB;
        in.full_arena_bytes = 46 * GiB;
        in.conversation_cache_bytes = 16 * GiB;
        in.base_reserve_bytes = 8 * GiB;
        in.requested_slots = 4;
        in.enforce_ram_fit = true;

        const BatchSlotRamPlan p = plan_batch_slot_ram(in);
        check(p.optional_arena_bytes == 46 * GiB, "large host reserves full arena");
        check(p.mandatory_later_bytes == 16 * GiB, "large host reserves conversation cache");
        check(p.total_reserve_bytes == 70 * GiB, "total reserve = 46 + 16 + 8 = 70 GiB");
        check(p.ram_fit == 2 && p.final_fit == 2 && p.clamped, "30 GiB remaining fits 2 slots of 12 GiB");
    }

    // 4. STRATA_SLOT_RAM_RESERVE_GIB parsing (as before this change): unset is an 8 GiB advisory check, a positive
    //    value opts in to enforcing that reserve, 0 turns the check off
    {
        const auto def = parse_slot_ram_reserve_env(nullptr);
        check(def.check && !def.enforce_ram_fit && !def.explicit_env && def.reserve_gib == 8.0, "unset env: 8 GiB, advisory");
        const auto empty = parse_slot_ram_reserve_env("");
        check(empty.check && !empty.enforce_ram_fit && !empty.explicit_env, "empty env: advisory, like unset");
        const auto custom = parse_slot_ram_reserve_env("4");
        check(custom.check && custom.enforce_ram_fit && custom.explicit_env && custom.reserve_gib == 4.0, "positive env opts in to enforcing");
        const auto off = parse_slot_ram_reserve_env("0");
        check(!off.check && !off.enforce_ram_fit && off.explicit_env, "0 env turns the check off");

        BatchSlotRamInput in;
        in.available_bytes = 20 * GiB;
        in.slot_host_bytes = 4 * GiB;
        in.conversation_cache_bytes = 4 * GiB;
        in.base_reserve_bytes = (uint64_t) (def.reserve_gib * (double) GiB);
        in.requested_slots = 4;
        in.enforce_ram_fit = def.enforce_ram_fit;
        const BatchSlotRamPlan p = plan_batch_slot_ram(in);
        check(p.ram_fit == 2 && p.final_fit == 4 && !p.clamped, "unset env keeps all requested slots (advisory)");
        in.base_reserve_bytes = (uint64_t) (custom.reserve_gib * (double) GiB);
        in.enforce_ram_fit = custom.enforce_ram_fit;
        const BatchSlotRamPlan q = plan_batch_slot_ram(in);
        check(q.ram_fit == 3 && q.final_fit == 3 && q.clamped, "STRATA_SLOT_RAM_RESERVE_GIB=4 carves only the slots that leave 4 GiB");
    }

    // 5. Layer split stage alignment
    {
        BatchSlotRamInput in;
        in.available_bytes = 30 * GiB;
        in.slot_host_bytes = 4 * GiB;
        in.base_reserve_bytes = 8 * GiB;
        in.requested_slots = 6;
        in.stage_count = 2;
        in.enforce_ram_fit = true;
        const BatchSlotRamPlan p = plan_batch_slot_ram(in);
        check(p.ram_fit == 4 && p.final_fit == 4, "5 slots aligned down to multiple of 2 stages -> 4");
    }
}

void test_batch_vram_budget() {
    // 1. Env override parsing: unset/empty = auto enforced; 0/negative = disabled; positive = custom MiB floor
    {
        const auto def = parse_slot_vram_reserve_env(nullptr);
        check(def.check && !def.explicit_env && def.reserve_mib == 0, "unset STRATA_SLOT_VRAM_RESERVE_MIB: auto enforced");
        const auto empty = parse_slot_vram_reserve_env("");
        check(empty.check && !empty.explicit_env && empty.reserve_mib == 0, "empty STRATA_SLOT_VRAM_RESERVE_MIB: auto enforced");
        const auto off = parse_slot_vram_reserve_env("0");
        check(!off.check && off.explicit_env && off.reserve_mib == 0, "STRATA_SLOT_VRAM_RESERVE_MIB=0 disables check");
        const auto neg = parse_slot_vram_reserve_env("-64");
        check(!neg.check && neg.explicit_env && neg.reserve_mib == 0, "negative STRATA_SLOT_VRAM_RESERVE_MIB disables check");
        const auto custom = parse_slot_vram_reserve_env("1024");
        check(custom.check && custom.explicit_env && custom.reserve_mib == 1024, "positive STRATA_SLOT_VRAM_RESERVE_MIB sets custom MiB");
        const auto frac = parse_slot_vram_reserve_env("0.5");
        check(frac.check && frac.explicit_env && frac.reserve_mib == 1, "small positive fractional env clamps to 1 MiB");
    }

    // 2. Single-GPU Linux/TCC without drafter: fits vs clamps, includes pending native head + late alloc
    {
        BatchSlotVramStageInput s;
        s.device = 0;
        s.total_bytes = 8 * GiB;
        s.free_bytes = 3500 * MiB;
        s.slot_session_bytes = 600 * MiB;
        s.base_reserve_mib = 480;
        s.wddm_discrete = false;
        s.pending_head_bytes = 500 * MiB;
        // total reserve = (480 + 256) MiB + 500 MiB = 1236 MiB; remaining = 2264 MiB -> 3 slots of 600 MiB
        const auto plan = plan_batch_slot_vram({s}, 6);
        check(plan.check_enabled && plan.clamped, "Linux 8 GB tight VRAM clamps 6 -> 3");
        check(plan.stages.size() == 1, "single stage returned");
        check(plan.stages[0].effective_reserve_mib == 480, "non-WDDM keeps base_reserve_mib");
        check(plan.stages[0].late_alloc_mib == 256, "non-WDDM uses 256 MiB late alloc");
        check(plan.stages[0].total_reserve_bytes == (480 + 256 + 500) * MiB, "reserves base + late + pending head");
        check(plan.final_fit == 3 && plan.limiting_stage == 0, "admits 3 slots");
    }

    // 3. Windows WDDM discrete GPU (8 GB, 12 GB, 16 GB) enforces wddm_vram_safety_floor_mib + wddm_late_alloc_mib
    {
        BatchSlotVramStageInput s;
        s.device = 0;
        s.total_bytes = 8 * GiB;
        s.free_bytes = 3000 * MiB;
        s.slot_session_bytes = 700 * MiB;
        s.base_reserve_mib = 480; // below 8 GB WDDM floor (640 MiB)
        s.reserve_given = false;
        s.wddm_discrete = true;
        // effective_reserve = 640 MiB, late_alloc = 192 MiB -> total_reserve = 832 MiB; remaining = 2168 MiB -> 3 slots
        // (leaves 3000 - 2100 = 900 MiB >= 640 + 192 MiB)
        const auto p8 = plan_batch_slot_vram({s}, 4);
        check(p8.stages[0].effective_reserve_mib == kWddmFloor6To8GMib, "8 GB WDDM raises floor to 640 MiB");
        check(p8.stages[0].late_alloc_mib == kWddmLateAllocMib, "WDDM uses 192 MiB late alloc");
        check(p8.final_fit == 3 && p8.clamped, "8 GB WDDM clamps 4 -> 3 keeping floor intact");

        // 12 GB WDDM raises floor to 960 MiB
        s.total_bytes = 12 * GiB;
        s.free_bytes = 3200 * MiB;
        // effective = 960 + 192 = 1152 MiB; remaining = 2048 MiB -> 2 slots of 700 MiB
        const auto p12 = plan_batch_slot_vram({s}, 4);
        check(p12.stages[0].effective_reserve_mib == kWddmFloor10To12GMib, "12 GB WDDM raises floor to 960 MiB");
        check(p12.final_fit == 2 && p12.clamped, "12 GB WDDM clamps 4 -> 2");

        // 16 GB WDDM raises floor to 1280 MiB
        s.total_bytes = 16 * GiB;
        s.free_bytes = 3500 * MiB;
        // effective = 1280 + 192 = 1472 MiB; remaining = 2028 MiB -> 2 slots of 700 MiB
        const auto p16 = plan_batch_slot_vram({s}, 4);
        check(p16.stages[0].effective_reserve_mib == kWddmFloor16GPlusMib, "16 GB WDDM raises floor to 1280 MiB");
        check(p16.final_fit == 2 && p16.clamped, "16 GB WDDM clamps 4 -> 2");

        // STRATA_WDDM_VRAM_FLOOR=0 disables the WDDM floor raise (keeps base_reserve_mib 480)
        s.wddm_floor_env = "0";
        const auto p_no_floor = plan_batch_slot_vram({s}, 4);
        check(p_no_floor.stages[0].effective_reserve_mib == 480, "STRATA_WDDM_VRAM_FLOOR=0 keeps base_reserve_mib");
        check(p_no_floor.final_fit == 4 && !p_no_floor.clamped, "without WDDM floor, 4 slots fit");

        // STRATA_SLOT_VRAM_RESERVE_MIB=0 disables the pre-carve check entirely even on WDDM
        s.wddm_floor_env = nullptr;
        const auto p_off = plan_batch_slot_vram({s}, 4, parse_slot_vram_reserve_env("0"));
        check(!p_off.check_enabled && !p_off.clamped && p_off.final_fit == 4, "STRATA_SLOT_VRAM_RESERVE_MIB=0 disables check");

        // STRATA_SLOT_VRAM_RESERVE_MIB=2048 enforces explicit custom reserve floor
        const auto p_custom = plan_batch_slot_vram({s}, 4, parse_slot_vram_reserve_env("2048"));
        check(p_custom.stages[0].effective_reserve_mib == 2048, "custom STRATA_SLOT_VRAM_RESERVE_MIB sets 2048 MiB floor");
        // 2048 + 192 = 2240 MiB; remaining = 3500 - 2240 = 1260 MiB -> 1 slot of 700 MiB
        check(p_custom.final_fit == 1 && p_custom.clamped, "custom 2048 MiB reserve clamps 4 -> 1");
    }

    // 4. Solo MTP and solo DFlash2 downstream estimates (draft_layer_need_bytes / dflash2_need_bytes) + per-slot drafter overhead
    {
        BatchSlotVramStageInput s;
        s.device = 0;
        s.total_bytes = 12 * GiB;
        s.free_bytes = 6000 * MiB;
        s.slot_session_bytes = 500 * MiB;
        s.base_reserve_mib = 550;
        s.wddm_discrete = false;
        s.carries_drafter = true;
        s.has_mtp = true;
        s.mtp_layer_bytes = 840 * MiB;
        s.pending_head_bytes = 500 * MiB;
        // draft_layer_need_bytes(840, 500) = 840 + 500 + 220 + 1550 = 3110 MiB
        // remaining = 6000 - 3110 = 2890 MiB -> 5 slots of 500 MiB
        const auto p_mtp = plan_batch_slot_vram({s}, 8);
        check(p_mtp.stages[0].drafter_need_bytes == (840 + 500 + 220 + 1550) * MiB, "solo MTP uses draft_layer_need_bytes");
        check(p_mtp.stages[0].total_reserve_bytes == p_mtp.stages[0].drafter_need_bytes, "drafter_need_bytes governs total reserve");
        check(p_mtp.final_fit == 5 && p_mtp.clamped, "solo MTP clamps 8 -> 5");

        // Adding --batch-mtp per-slot private KV + scratch (e.g. 200 MiB/slot) prices each slot at 700 MiB
        s.slot_drafter_bytes = 200 * MiB;
        // remaining = 2890 MiB -> 4 slots of 700 MiB
        const auto p_bmtp = plan_batch_slot_vram({s}, 8);
        check(p_bmtp.stages[0].per_slot_bytes == 700 * MiB, "--batch-mtp adds per-slot drafter overhead");
        check(p_bmtp.final_fit == 4 && p_bmtp.clamped, "--batch-mtp clamps 8 -> 4");

        // Solo DFlash2 + STRATA_BATCH_DF2 per-slot private ring (128 MiB/slot)
        s.has_mtp = false;
        s.has_dflash2 = true;
        s.dflash2_pack_bytes = 760 * MiB;
        s.slot_drafter_bytes = kSlotDf2PrivateBytes;
        // dflash2_need_bytes(760, 500) = 760 + 250 + 500 + 220 + 1550 = 3280 MiB
        // remaining = 6000 - 3280 = 2720 MiB; per_slot = 500 + 128 = 628 MiB -> 4 slots
        const auto p_df2 = plan_batch_slot_vram({s}, 8);
        check(p_df2.stages[0].drafter_need_bytes == (760 + 250 + 500 + 220 + 1550) * MiB, "solo DFlash2 uses dflash2_need_bytes");
        check(p_df2.stages[0].per_slot_bytes == 628 * MiB, "STRATA_BATCH_DF2 prices 128 MiB per-slot private ring");
        check(p_df2.final_fit == 4 && p_df2.clamped, "STRATA_BATCH_DF2 clamps 8 -> 4");

        // Both solo MTP and solo DFlash2 active on the same stage adds DFlash2 pack + 250 MiB ring on top of MTP
        s.has_mtp = true;
        const auto p_both = plan_batch_slot_vram({s}, 8);
        check(p_both.stages[0].drafter_need_bytes == (840 + 500 + 220 + 1550 + 760 + 250) * MiB,
              "both MTP and DFlash2 reserve combined solo drafter footprint");
        // remaining = 6000 - 4120 = 1880 MiB; per_slot = 628 MiB -> 2 slots
        check(p_both.final_fit == 2 && p_both.clamped, "combined drafters clamp 8 -> 2");
    }

    // 5. Multi-GPU layer split: clamps to minimum stage and aligns down to multiple of stage_count
    {
        BatchSlotVramStageInput s0;
        s0.device = 0;
        s0.total_bytes = 12 * GiB;
        s0.free_bytes = 6000 * MiB;
        s0.slot_session_bytes = 500 * MiB;
        s0.base_reserve_mib = 700;
        s0.later = false;
        s0.carries_drafter = false;

        BatchSlotVramStageInput s1;
        s1.device = 1;
        s1.total_bytes = 12 * GiB;
        s1.free_bytes = 4400 * MiB;
        s1.slot_session_bytes = 500 * MiB;
        s1.base_reserve_mib = 700;
        s1.later = true;
        s1.carries_drafter = true;
        s1.has_mtp = true;
        s1.mtp_layer_bytes = 840 * MiB;
        s1.pending_head_bytes = 0; // last stage head already loaded before bslot_ss
        // stage 1: draft_layer_need_bytes(840, 0) = 2610 MiB; stage_reserve = (700 + 256 + 96 + 1000) = 2052 MiB
        // total_reserve = 2610 MiB; remaining = 4400 - 2610 = 1790 MiB -> 3 slots
        // 2-stage alignment: 3 > 2 -> aligned down to 2 slots!
        const auto plan = plan_batch_slot_vram({s0, s1}, 6);
        check(plan.limiting_stage == 1, "stage 1 (carrying drafter) is the limiting stage");
        check(plan.min_stage_fit == 3, "stage 1 fits 3 raw slots");
        check(plan.aligned_fit == 2 && plan.final_fit == 2 && plan.clamped, "2-stage split aligns 3 -> 2 slots");
    }

    // 6. Fewer than 2 slots fit (0 or 1) + edge cases (0 requested, 0 slot bytes, free <= reserve)
    {
        BatchSlotVramStageInput s;
        s.device = 0;
        s.total_bytes = 8 * GiB;
        s.free_bytes = 1200 * MiB;
        s.slot_session_bytes = 600 * MiB;
        s.base_reserve_mib = 700;
        // reserve = 700 + 256 = 956 MiB; remaining = 244 MiB -> 0 slots (< 2 -> caller disables --batch)
        const auto p0 = plan_batch_slot_vram({s}, 4);
        check(p0.final_fit == 0 && p0.clamped, "tight VRAM admits 0 slots");

        s.free_bytes = 500 * MiB; // free < reserve
        const auto p_under = plan_batch_slot_vram({s}, 4);
        check(p_under.final_fit == 0 && p_under.clamped, "free < reserve safely admits 0 without underflow");

        const auto p_req0 = plan_batch_slot_vram({s}, 0);
        check(p_req0.final_fit == 0 && !p_req0.clamped, "requested_slots=0 returns 0 unclamped");

        s.slot_session_bytes = 0;
        const auto p_zero_slot = plan_batch_slot_vram({s}, 4);
        check(p_zero_slot.final_fit == 4 && !p_zero_slot.clamped, "zero per-slot bytes admits requested_slots");
    }
}

void test_pin_reserve_before_batch_kv_and_raii_cleanup() {
    // Set test pin budget before first pin_detail::st() access:
    // 200 MiB total ceiling, 32 MiB soft reserve + 64 MiB hard reserve = 96 MiB reserved -> 104 MiB left for batch KV.
#ifdef _WIN32
    _putenv_s("STRATA_TEST_PIN_BUDGET_MIB", "200");
    _putenv_s("STRATA_PIN_RESERVE_MIB", "32");
#else
    setenv("STRATA_TEST_PIN_BUDGET_MIB", "200", 1);
    setenv("STRATA_PIN_RESERVE_MIB", "32", 1);
#endif

    // Claim reserves BEFORE batch KV pinning (Requirement 7)
    pin_reserve_take();
    check(pin_detail::st().hard != nullptr && pin_detail::st().hard_bytes == 64 * MiB, "hard reserve claimed before batch KV");
    check(pin_detail::st().soft != nullptr && pin_detail::st().soft_bytes == 32 * MiB, "soft reserve claimed before batch KV");
    check(pin_detail::st().sim_used == 96 * MiB, "96 MiB charged to reserves");

    std::atomic<uint64_t> kv_bytes{0};
    enum class Kind { None, CudaHostAlloc, MmapRegistered };
    struct MockQsa {
        uint8_t* host_cpu_base = nullptr;
        size_t bytes = 0;
        Kind kind = Kind::None;
        std::shared_ptr<void> owner;
    };

    auto alloc_kv = [&](MockQsa& q, size_t n, bool use_mmap) -> bool {
        if (!use_mmap) {
            void* p = nullptr;
            if (host_alloc_optional(&p, n, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
            kv_bytes.fetch_add(n, std::memory_order_relaxed);
            q.host_cpu_base = static_cast<uint8_t*>(p);
            q.bytes = n;
            q.kind = Kind::CudaHostAlloc;
            q.owner = std::shared_ptr<void>(p, [&kv_bytes, n](void* ptr) {
                host_free_tracked(ptr);
                kv_bytes.fetch_sub(n, std::memory_order_relaxed);
            });
            return true;
        }
#ifndef _WIN32
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return false;
        if (pin_register(m, n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            munmap(m, n);
            return false;
        }
        kv_bytes.fetch_add(n, std::memory_order_relaxed);
        q.host_cpu_base = static_cast<uint8_t*>(m);
        q.bytes = n;
        q.kind = Kind::MmapRegistered;
        q.owner = std::shared_ptr<void>(m, [&kv_bytes, n](void* ptr) {
            (void) pin_unregister(ptr);
            munmap(ptr, n);
            kv_bytes.fetch_sub(n, std::memory_order_relaxed);
        });
        return true;
#else
        return false;
#endif
    };

    // Simulate 3 batch slots of 40 MiB each (slot 0: CudaHostAlloc, slot 1: MmapRegistered, slot 2: fails at 176+40 > 200)
    std::vector<MockQsa> slots;
    {
        MockQsa s0;
        check(alloc_kv(s0, 40 * MiB, false), "slot 0 (CudaHostAlloc 40 MiB) fits");
        slots.push_back(std::move(s0));

        MockQsa s1;
#ifndef _WIN32
        check(alloc_kv(s1, 40 * MiB, true), "slot 1 (MmapRegistered 40 MiB) fits");
#else
        check(alloc_kv(s1, 40 * MiB, false), "slot 1 (CudaHostAlloc 40 MiB) fits");
#endif
        slots.push_back(std::move(s1));

        // Non-owning copy must NOT double-free when destroyed
        MockQsa non_owning;
        non_owning.host_cpu_base = slots[0].host_cpu_base;
        non_owning.bytes = slots[0].bytes;
        non_owning.kind = slots[0].kind;
        // non_owning.owner is nullptr -> destroying it does nothing
    }
    check(kv_bytes.load() == 80 * MiB, "non-owning copy destruction did not decrement kv_bytes");
    check(pin_detail::st().sim_used == 176 * MiB, "96 MiB reserves + 80 MiB batch KV = 176 MiB");

    // Slot 2 (40 MiB) exceeds 200 MiB ceiling: fails WITHOUT burning soft or hard reserves!
    {
        MockQsa s2;
        check(!alloc_kv(s2, 40 * MiB, false), "slot 2 (40 MiB) refused under 200 MiB ceiling");
        check(pin_detail::st().soft != nullptr && pin_detail::st().hard != nullptr,
              "failed batch KV allocation did not burn soft/hard pinned reserves");
    }

    // Release soft reserve after arena, then verify & session staging (host_alloc_guarded) succeed!
    pin_reserve_release_soft();
    check(pin_detail::st().soft == nullptr, "soft reserve released");
    void* verify_staging = nullptr;
    check(host_alloc_guarded(&verify_staging, 16 * MiB, cudaHostAllocMapped) == cudaSuccess,
          "verify staging allocation succeeds from released soft reserve");
    void* session_staging = nullptr;
    check(host_alloc_guarded(&session_staging, 48 * MiB, cudaHostAllocMapped) == cudaSuccess,
          "session staging allocation succeeds via hard reserve retry");
    check(pin_detail::st().hard == nullptr && pin_detail::st().hard_retries == 1,
          "hard reserve was held and rescued session staging");

    // Trim slot 1 -> immediately frees its 40 MiB and restores kv_bytes to surviving slot 0 (40 MiB)
    slots.resize(1);
    check(kv_bytes.load() == 40 * MiB, "trimming slot 1 decremented kv_bytes to surviving slot 0");

    // Clear remaining slot 0 and staging -> all pinned memory released
    slots.clear();
    host_free_tracked(verify_staging);
    host_free_tracked(session_staging);
    check(kv_bytes.load() == 0, "clearing all slots restored kv_bytes to 0");
    check(pin_detail::st().sim_used == 0, "all simulated pinned bytes uncharged to 0");
    check(strata_mock_cuda::counters().live_host_allocs.empty(), "zero leaked cudaHostAlloc buffers");
    check(strata_mock_cuda::counters().live_registered.empty(), "zero leaked cudaHostRegister buffers");
}

}  // namespace

int main() {
    test_batch_ram_budget();
    test_batch_vram_budget();
    test_pin_reserve_before_batch_kv_and_raii_cleanup();
    std::printf("batch_ram_and_raii_kv_test: %d checks passed\n", g_checks);
    return 0;
}
