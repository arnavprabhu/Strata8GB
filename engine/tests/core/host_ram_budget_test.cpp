// host_ram_budget_test: CPU-only regression tests for unified host-memory admission,
// cgroup / commit clamping, pinned-byte accounting, non-elastic host budget rejection,
// elastic retry budget shrink math, and sector-aligned SSD ring stride / pointer math.
// Requires no GPU, no model weights, and no network.
#include "strata/core/host_ram_budget.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/platform/direct_file.hpp"

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::core;
using namespace strata::platform;
namespace fs = std::filesystem;

namespace {

int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

constexpr uint64_t kKiB = 1ull << 10;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

struct TestEvictSeg {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint8_t* ptr = nullptr;
};

struct CgroupFixture {
    fs::path dir;
    CgroupFixture() {
        static int seq = 0;
        dir = fs::temp_directory_path() /
              ("strata_host_ram_budget_" + std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(seq++));
        fs::remove_all(dir);
        fs::create_directories(dir / "cgroup");
        std::ofstream(dir / "status", std::ios::binary)
            << "Name:\tstrata\nRssAnon:\t    1024 kB\nRssFile:\t       0 kB\nRssShmem:\t       0 kB\n";
    }
    ~CgroupFixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    void put(const std::string& rel, const std::string& text) {
        const fs::path p = dir / rel;
        fs::create_directories(p.parent_path());
        std::ofstream(p, std::ios::binary) << text;
    }
    void put(const std::string& rel, uint64_t v) { put(rel, std::to_string(v) + "\n"); }
    void meminfo(uint64_t total, uint64_t available) {
        put("meminfo", "MemTotal:       " + std::to_string(total / 1024) + " kB\nMemFree:        1024 kB\nMemAvailable:   " +
                           std::to_string(available / 1024) + " kB\n");
    }
    MemoryProbePaths paths() const {
        return {(dir / "meminfo").string(), (dir / "self_cgroup").string(), (dir / "cgroup").string(),
                (dir / "status").string(), (dir / "arcstats").string()};
    }
};

}  // namespace

int main() {
    // 1. Simulated 30 GiB cgroup v2 inside a 64 GiB host using sample_host_memory(HostMemoryPolicy::Startup)
    {
        CgroupFixture f;
        f.meminfo(64 * kGiB, 58 * kGiB);
        f.put("self_cgroup", "0::/container\n");
        f.put("cgroup/cgroup.controllers", "memory\n");
        f.put("cgroup/memory.max", "max\n");
        f.put("cgroup/memory.current", 6 * kGiB);
        f.put("cgroup/container/memory.max", 30 * kGiB);
        f.put("cgroup/container/memory.current", 2 * kGiB);
        f.put("cgroup/container/memory.stat",
              "anon 1610612736\n"
              "file 536870912\n"
              "active_file 268435456\n"
              "inactive_file 268435456\n"
              "file_dirty 0\n"
              "file_writeback 0\n"
              "shmem 0\n"
              "unevictable 0\n");

        HostMemoryReading reading;
        const bool ok = sample_host_memory(f.paths(), 0, reading, HostMemoryPolicy::Startup);
        CHECK(ok);
        CHECK(reading.source == MemorySource::cgroup);
        CHECK(reading.cgroup_limit == 30 * kGiB);
        CHECK(reading.available <= 30 * kGiB);

        const uint64_t reserve_mib = 2048;
        const uint64_t embed_host_bytes = 520 * kMiB;
        const HostRamPlan plan = plan_host_ram_budget(
            reading, ok, /*fallback_phys_bytes=*/64 * kGiB, /*explicit_budget_mib=*/-1, reserve_mib, embed_host_bytes);
        CHECK(!plan.unlimited);
        const uint64_t ceiling = 30 * kGiB - (reserve_mib * kMiB) - embed_host_bytes;
        CHECK(plan.budget_bytes < ceiling);
        CHECK(plan.budget_bytes == reading.available - (reserve_mib * kMiB) - embed_host_bytes);
        CHECK(elastic_budget_arg(plan) == plan.budget_bytes);
        CHECK(non_elastic_budget_arg(plan) == plan.budget_bytes);
    }

    // 2. Windows commit limit clamps available host RAM even when physical RAM is larger
    {
        HostMemoryReading r;
        r.available = 28 * kGiB;
        r.commit = 14 * kGiB;
        r.cgroup_limit = ~uint64_t{0};
        CHECK(effective_host_available_bytes(r) == 14 * kGiB);

        const HostRamPlan plan = plan_host_ram_budget(r, true, 32 * kGiB, -1, 2048, 520 * kMiB);
        CHECK(!plan.unlimited);
        CHECK(plan.budget_bytes == 14 * kGiB - 2048 * kMiB - 520 * kMiB);
    }

    // 3. Explicit user overrides (--ram-budget-mib and --ram-reserve-mib) are preserved
    {
        HostMemoryReading r;
        r.available = 26 * kGiB;
        r.cgroup_limit = 30 * kGiB;

        const HostRamPlan unlim = plan_host_ram_budget(r, true, 64 * kGiB, 0, 2048, 520 * kMiB);
        CHECK(unlim.unlimited);
        CHECK(elastic_budget_arg(unlim) == 0);
        CHECK(non_elastic_budget_arg(unlim) == ~uint64_t{0});

        const HostRamPlan explicit_cap = plan_host_ram_budget(r, true, 64 * kGiB, 12288, 2048, 520 * kMiB);
        CHECK(!explicit_cap.unlimited);
        CHECK(explicit_cap.budget_bytes == 12 * kGiB);
        CHECK(elastic_budget_arg(explicit_cap) == 12 * kGiB);
        CHECK(non_elastic_budget_arg(explicit_cap) == 12 * kGiB);

        const HostRamPlan custom_res = plan_host_ram_budget(r, true, 64 * kGiB, -1, 6144, 520 * kMiB);
        CHECK(!custom_res.unlimited);
        CHECK(custom_res.budget_bytes == 26 * kGiB - 6144 * kMiB - 520 * kMiB);
    }

    // 4. Exhausted headroom clamps to 0 without underflow, and elastic_budget_arg never returns 0 (unlimited)
    {
        HostMemoryReading tight;
        tight.available = 1500 * kMiB;
        const HostRamPlan plan = plan_host_ram_budget(tight, true, 30 * kGiB, -1, 2048, 520 * kMiB);
        CHECK(!plan.unlimited);
        CHECK(plan.budget_bytes == 0);
        CHECK(elastic_budget_arg(plan) == 1ull);
        CHECK(non_elastic_budget_arg(plan) == 0);
    }

    // 5. Fallback when sampling fails
    {
        HostMemoryReading empty;
        const HostRamPlan fb = plan_host_ram_budget(empty, false, 30 * kGiB, -1, 2048, 520 * kMiB);
        CHECK(!fb.unlimited);
        CHECK(fb.budget_bytes == 30 * kGiB - 2048 * kMiB - 520 * kMiB);

        const HostRamPlan unknown = plan_host_ram_budget(empty, false, 0, -1, 2048, 0);
        CHECK(unknown.unlimited);
    }

    // 6. Non-elastic host RAM budget gate
    {
        std::string err;
        CHECK(check_non_elastic_host_budget(0, 0, err));
        CHECK(check_non_elastic_host_budget(16 * kGiB, ~uint64_t{0}, err));
        CHECK(check_non_elastic_host_budget(10 * kGiB, 10 * kGiB, err));

        err.clear();
        CHECK(!check_non_elastic_host_budget(12 * kGiB, 10 * kGiB, err));
        CHECK(err.find("--elastic on") != std::string::npos);
        CHECK(err.find("--ram-budget-mib") != std::string::npos);

        err.clear();
        CHECK(!check_non_elastic_host_budget(1 * kMiB, 0, err));
    }

    // 7. Pinned-byte accounting includes arena, ring, and all active evict_segs; PLE room deducts embed_host_bytes
    {
        uint8_t dummy1 = 0, dummy2 = 0;
        std::vector<TestEvictSeg> segs = {
            {0, 256 * kMiB, &dummy1},
            {256 * kMiB, 768 * kMiB, &dummy2},
            {768 * kMiB, 1024 * kMiB, nullptr},   // inactive (null ptr) must be ignored
            {1024 * kMiB, 1024 * kMiB, &dummy1},  // empty span must be ignored
        };
        const uint64_t arena_bytes = 4 * kGiB;
        const uint64_t ring_bytes = 512 * kMiB;
        const uint64_t pinned_experts = sum_pinned_bytes(arena_bytes, ring_bytes, segs);
        CHECK(pinned_experts == 4 * kGiB + 512 * kMiB + 256 * kMiB + 512 * kMiB);

        HostMemoryReading r;
        r.available = 20 * kGiB;
        const uint64_t embed_host_bytes = 520 * kMiB;
        const PleRamRoom ple_auto = plan_ple_ram_room(r, true, 64 * kGiB, -1, 2048, pinned_experts + embed_host_bytes);
        CHECK(ple_auto.cap_bytes == 18 * kGiB);
        CHECK(ple_auto.room_bytes == 18 * kGiB - pinned_experts - embed_host_bytes);

        const PleRamRoom ple_exp = plan_ple_ram_room(r, true, 64 * kGiB, 16384, 2048, pinned_experts + embed_host_bytes);
        CHECK(ple_exp.cap_bytes == 16 * kGiB);
        CHECK(ple_exp.room_bytes == 16 * kGiB - pinned_experts - embed_host_bytes);
    }

    // 8. Elastic retry budget shrinkage (no underflow in [256 MiB, 512 MiB], no wrap to 0 at 512 MiB)
    {
        CHECK(elastic_retry_budget(0) == 0);
        CHECK(elastic_retry_budget(1) == 0);
        CHECK(elastic_retry_budget(128 * kMiB) == 0);
        CHECK(elastic_retry_budget(256 * kMiB - 1) == 0);

        for (uint64_t held : {256 * kMiB, 257 * kMiB, 300 * kMiB, 384 * kMiB, 511 * kMiB, 512 * kMiB - 1}) {
            const uint64_t next = elastic_retry_budget(held);
            CHECK(next > 0 && next < held);
            CHECK(next == held - held / 2);
        }
        CHECK(elastic_retry_budget(512 * kMiB) == 256 * kMiB);
        for (uint64_t held : {513 * kMiB, 600 * kMiB, 768 * kMiB, 1024 * kMiB - 1}) {
            const uint64_t next = elastic_retry_budget(held);
            CHECK(next > 0 && next < held);
            CHECK(next == held - held / 2);
        }
        for (uint64_t held : {1 * kGiB, 1536 * kMiB, 2 * kGiB, 3 * kGiB, 6000 * kMiB, 16 * kGiB, 64 * kGiB}) {
            const uint64_t expected = held - std::max<uint64_t>(held / 6, 512 * kMiB);
            CHECK(elastic_retry_budget(held) == expected);
        }
        for (uint64_t start : {256 * kMiB, 384 * kMiB, 512 * kMiB, 2 * kGiB, 16 * kGiB}) {
            uint64_t cur = start;
            int steps = 0;
            while (true) {
                const uint64_t next = elastic_retry_budget(cur);
                if (next == 0) break;
                CHECK(next < cur);
                cur = next;
                ++steps;
                CHECK(steps < 64);
            }
            CHECK(cur < 256 * kMiB);
        }
    }

    // 9. Sector-aligned ring stride and pointer alignment for 4 KiB, 8 KiB, and 16 KiB sectors
    {
        CHECK(round_up_sector_alignment(512) == 4 * kKiB);
        CHECK(round_up_sector_alignment(4 * kKiB) == 4 * kKiB);
        CHECK(round_up_sector_alignment(8 * kKiB) == 8 * kKiB);
        CHECK(round_up_sector_alignment(16 * kKiB) == 16 * kKiB);

        const uint64_t sample_slab = 1458176 + 123;
        for (uint32_t sec : {512u, 4096u, 8192u, 16384u}) {
            const uint32_t eff = effective_sector_alignment(sec);
            CHECK(eff == (sec > 4096u ? sec : 4096u));
            const uint64_t stride = align_slab_stride(sample_slab, sec);
            CHECK(stride >= sample_slab);
            CHECK(stride % eff == 0);
            CHECK(stride - sample_slab < eff);

            const uintptr_t raw_4k = 0x7f0000001000ull;
            const size_t slots = 1024;
            const size_t alloc_sz = ring_alloc_size(static_cast<size_t>(stride), slots, sec);
            const uintptr_t aligned = align_ring_ptr(raw_4k, sec);
            CHECK(aligned >= raw_4k);
            CHECK(aligned % eff == 0);
            CHECK((aligned - raw_4k) + stride * slots <= alloc_sz);
        }
    }

    if (g_bad == 0) {
        std::printf("host_ram_budget_test: ok\n");
    }
    return g_bad == 0 ? 0 : 1;
}
