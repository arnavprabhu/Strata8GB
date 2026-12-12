// Unit tests for:
//   1. Batch slot host RAM reservation; ram_fit advisory by default, enforced only on opt-in (batch_ram_budget.hpp)
//   2. Pinned memory reserve ordering under STRATA_TEST_PIN_BUDGET_MIB (pin_budget.hpp)
//   3. Deterministic RAII pinned KV ownership, non-owning copy safety, and rollback accounting
#include "strata/core/batch_ram_budget.hpp"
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
    test_pin_reserve_before_batch_kv_and_raii_cleanup();
    std::printf("batch_ram_and_raii_kv_test: %d checks passed\n", g_checks);
    return 0;
}
