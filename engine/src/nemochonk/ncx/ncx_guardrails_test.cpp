// ncx_guardrails_test.cpp - CPU-only unit tests for ncx memory, WDDM reserve, tmax, and topology guardrails.
// Runs without a GPU or CUDA runtime using synthetic cgroup/meminfo/topology fixtures.
#include "ncx_guardrails.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void write_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    f << content;
}

struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        dir = fs::temp_directory_path() / (std::string("ncx_guardrails_test_") + tag + "_" + std::to_string(std::rand()));
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

constexpr uint64_t kGiB = 1073741824ULL;
constexpr uint64_t kMiB = 1048576ULL;

void test_cgroup_v2_and_v1_clamping() {
    // 1. Cgroup v2: 128 GiB host, 96 GiB MemAvailable, 32 GiB container limit with 10 GiB used + 2 GiB reclaimable file cache.
    //    Effective used = 8 GiB -> cgroup avail = 24 GiB -> clamped from 96 GiB to 24 GiB.
    {
        TempDir td("cgv2");
        const fs::path meminfo = td.dir / "meminfo";
        const fs::path self_cg = td.dir / "self_cgroup";
        const fs::path cg_root = td.dir / "cgroup";

        write_file(meminfo,
                   "MemTotal:       134217728 kB\n"
                   "MemFree:         20971520 kB\n"
                   "MemAvailable:   100663296 kB\n");
        write_file(self_cg, "0::/kubepods/pod1/ctr1\n");
        write_file(cg_root / "kubepods/pod1/memory.max", std::to_string(32ULL * kGiB) + "\n");
        write_file(cg_root / "kubepods/pod1/memory.current", std::to_string(10ULL * kGiB) + "\n");
        write_file(cg_root / "kubepods/pod1/memory.stat",
                   "inactive_file " + std::to_string(2ULL * kGiB) + "\n"
                   "active_file 0\n"
                   "file_mapped 0\n"
                   "file_dirty 0\n"
                   "file_writeback 0\n");
        write_file(cg_root / "kubepods/pod1/ctr1/memory.max", "max\n");

        const ncx::HostAvailInfo info = ncx::probe_host_avail_from_paths(
            meminfo.string(), self_cg.string(), cg_root.string());
        check(info.cgroup_limited, "cgroup v2: limited should be true");
        check(info.cgroup_limit_bytes == 32ULL * kGiB, "cgroup v2: limit == 32 GiB");
        check(info.avail_bytes == 24ULL * kGiB, "cgroup v2: avail clamped to 24 GiB");

        // UMA ncx_mem_info clamping under cgroup v2:
        size_t fb = static_cast<size_t>(60ULL * kGiB);
        size_t tb = static_cast<size_t>(128ULL * kGiB);
        ncx::clamp_uma_mem_info(fb, tb, info);
        check(tb == static_cast<size_t>(32ULL * kGiB), "UMA cgroup v2: total clamped to 32 GiB");
        check(fb == static_cast<size_t>(24ULL * kGiB), "UMA cgroup v2: free clamped to 24 GiB");
    }

    // 2. Cgroup v1: 64 GiB host, 48 GiB MemAvailable, 16 GiB limit with 6 GiB used + 1 GiB clean inactive_file -> 11 GiB avail.
    {
        TempDir td("cgv1");
        const fs::path meminfo = td.dir / "meminfo";
        const fs::path self_cg = td.dir / "self_cgroup";
        const fs::path cg_root = td.dir / "cgroup";

        write_file(meminfo,
                   "MemTotal:       67108864 kB\n"
                   "MemAvailable:   50331648 kB\n");
        write_file(self_cg, "4:memory:/docker/abc123\n");
        write_file(cg_root / "memory/docker/abc123/memory.limit_in_bytes", std::to_string(16ULL * kGiB) + "\n");
        write_file(cg_root / "memory/docker/abc123/memory.usage_in_bytes", std::to_string(6ULL * kGiB) + "\n");
        write_file(cg_root / "memory/docker/abc123/memory.stat",
                   "total_inactive_file " + std::to_string(1ULL * kGiB) + "\n"
                   "total_mapped_file 0\n");

        const ncx::HostAvailInfo info = ncx::probe_host_avail_from_paths(
            meminfo.string(), self_cg.string(), cg_root.string());
        check(info.cgroup_limited, "cgroup v1: limited should be true");
        check(info.cgroup_limit_bytes == 16ULL * kGiB, "cgroup v1: limit == 16 GiB");
        check(info.avail_bytes == 11ULL * kGiB, "cgroup v1: avail clamped to 11 GiB");
    }

    // 3. Unlimited host: no cgroup clamp -> raw MemAvailable preserved; UMA uses max(fb, MemAvailable).
    {
        TempDir td("cgunlim");
        const fs::path meminfo = td.dir / "meminfo";
        const fs::path self_cg = td.dir / "self_cgroup";
        const fs::path cg_root = td.dir / "cgroup";

        write_file(meminfo,
                   "MemTotal:       67108864 kB\n"
                   "MemAvailable:   40000000 kB\n");
        write_file(self_cg, "0::/\n");
        write_file(cg_root / "memory.max", "max\n");

        const ncx::HostAvailInfo info = ncx::probe_host_avail_from_paths(
            meminfo.string(), self_cg.string(), cg_root.string());
        check(!info.cgroup_limited, "unlimited: cgroup_limited should be false");
        check(info.avail_bytes == 40000000ULL * 1024ULL, "unlimited: raw MemAvailable preserved");

        size_t fb = static_cast<size_t>(10ULL * kGiB);
        size_t tb = static_cast<size_t>(64ULL * kGiB);
        ncx::clamp_uma_mem_info(fb, tb, info);
        check(tb == static_cast<size_t>(64ULL * kGiB), "UMA unlimited: total unchanged");
        check(fb == static_cast<size_t>(40000000ULL * 1024ULL), "UMA unlimited: free raised to MemAvailable");
    }
}

void test_stage_deduction_and_shrink_fallbacks() {
    // 1. Staging ring depth planning
    check(ncx::plan_stage_ring_depth(16, 64, nullptr, nullptr) == 16, "stage depth default == 16");
    check(ncx::plan_stage_ring_depth(16, 64, nullptr, "8") == 32, "stage depth with NCX_SSD_PAR=8 == 32");
    check(ncx::plan_stage_ring_depth(16, 64, "48", "8") == 48, "NCX_NSTAGE overrides NCX_SSD_PAR");
    check(ncx::plan_stage_ring_depth(16, 64, "128", nullptr) == 64, "NCX_NSTAGE clamped to NSTAGE_MAX");

    // 2. Deduction of tier.h_stage from tier.h_pin budget
    const size_t slot_bytes = 3342336ULL; // ~3.19 MiB slab
    const uint64_t ram_budget = 1ULL * kGiB;
    const uint64_t pin_budget = ncx::pin_budget_after_stage(ram_budget, 32, slot_bytes);
    check(pin_budget == ram_budget - 32ULL * slot_bytes, "pin_budget_after_stage deducts 32 * slot_bytes");
    check(ncx::pin_budget_after_stage(10ULL * kMiB, 32, slot_bytes) == 0ULL,
          "pin_budget_after_stage saturates to 0 when budget < stage");

    // 3. tier.h_pin shrink-on-failure fallback
    std::vector<uint64_t> slabs(100, 3ULL * kMiB); // 300 MiB total requested
    int dummy_buf = 0;
    {
        int attempts = 0;
        const auto res = ncx::alloc_pin_pool_with_shrink(slabs, [&](size_t bytes) -> void* {
            ++attempts;
            return bytes <= 150ULL * kMiB ? static_cast<void*>(&dummy_buf) : nullptr;
        });
        check(res.ptr == &dummy_buf, "h_pin shrink succeeds below 150 MiB ceiling");
        check(res.shrunk, "h_pin shrink marks shrunk=true");
        check(res.bytes <= 150ULL * kMiB && res.bytes > 0, "h_pin shrunk bytes within ceiling");
        check(res.count > 0 && res.count < slabs.size(), "h_pin shrunk expert count");
        check(attempts >= 2, "h_pin shrink took multiple attempts");
    }
    {
        // Complete failure -> returns nullptr and count == 0 without crashing
        const auto res = ncx::alloc_pin_pool_with_shrink(slabs, [](size_t) -> void* { return nullptr; });
        check(res.ptr == nullptr && res.count == 0 && res.bytes == 0 && res.shrunk,
              "h_pin total failure degrades cleanly to 0 pinned slabs");
    }

    // 4. tier.h_stage shrink-on-failure fallback
    {
        const auto res = ncx::alloc_stage_ring_with_shrink(32, 4ULL * kMiB, [&](size_t bytes) -> void* {
            return bytes <= 32ULL * kMiB ? static_cast<void*>(&dummy_buf) : nullptr;
        });
        check(res.ptr == &dummy_buf && res.nstage == 8 && res.shrunk,
              "h_stage shrinks 32 -> 16 -> 8 slabs cleanly");
    }
    {
        const auto res = ncx::alloc_stage_ring_with_shrink(16, 4ULL * kMiB, [&](size_t bytes) -> void* {
            return bytes <= 4ULL * kMiB ? static_cast<void*>(&dummy_buf) : nullptr;
        });
        check(res.ptr == &dummy_buf && res.nstage == 1 && res.shrunk,
              "h_stage shrinks down to 1 slab");
    }
    {
        const auto res = ncx::alloc_stage_ring_with_shrink(16, 4ULL * kMiB, [](size_t) -> void* { return nullptr; });
        check(res.ptr == nullptr && res.nstage == 0, "h_stage returns nullptr/0 when even 1 slab fails");
    }
}

void test_wddm_reserve_floor_and_overrides() {
    auto near = [](double a, double b) { return std::fabs(a - b) < 1e-6; };

    // Windows WDDM discrete 8 GB -> 640 MiB (0.625 GiB)
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, true, false, false, false, -1.0, nullptr, nullptr),
               640.0 / 1024.0),
          "Windows WDDM 8 GB discrete raises 0.375 GiB to 640 MiB");

    // Windows WDDM discrete 12 GB -> 960 MiB
    check(near(ncx::effective_reserve_gib(0.375, 12ULL * kGiB, true, false, false, false, -1.0, nullptr, nullptr),
               960.0 / 1024.0),
          "Windows WDDM 12 GB discrete raises to 960 MiB");

    // Windows WDDM discrete 16 GB -> 1280 MiB
    check(near(ncx::effective_reserve_gib(0.375, 16ULL * kGiB, true, false, false, false, -1.0, nullptr, nullptr),
               1280.0 / 1024.0),
          "Windows WDDM 16 GB discrete raises to 1280 MiB");

    // Linux discrete 8 GB -> keeps 0.375 GiB
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, false, false, false, false, -1.0, nullptr, nullptr),
               0.375),
          "Linux discrete keeps 0.375 GiB");

    // Windows integrated APU or TCC -> keeps 0.375 GiB
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, true, true, false, false, -1.0, nullptr, nullptr),
               0.375),
          "Windows integrated APU keeps 0.375 GiB");
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, true, false, true, false, -1.0, nullptr, nullptr),
               0.375),
          "Windows TCC keeps 0.375 GiB");

    // Explicit overrides win on Windows WDDM 8 GB:
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, true, false, false, false, 400.0, nullptr, nullptr),
               400.0 / 1024.0),
          "explicit --vram-reserve-mib 400 wins on WDDM");
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, true, false, false, false, -1.0, "0.5", nullptr),
               0.5),
          "explicit NCX_RESERVE_GIB=0.5 wins on WDDM");
    check(near(ncx::effective_reserve_gib(0.375, 8ULL * kGiB, true, false, false, false, -1.0, nullptr, "0"),
               0.375),
          "STRATA_WDDM_VRAM_FLOOR=0 opt-out keeps 0.375 GiB");
}

void test_tmax_8gb_physical_and_emulated() {
    // Physical 8 GB cards: BW_SMALL, ADA, AMPERE all drop to 512
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::BW_SMALL, 2048, 8ULL * kGiB, 0.0) == 512,
          "BW_SMALL physical 8 GB -> tmax 512");
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::ADA, 2048, 8ULL * kGiB, 0.0) == 512,
          "ADA physical 8 GB -> tmax 512");
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::AMPERE, 2048, 8ULL * kGiB, 0.0) == 512,
          "AMPERE physical 8 GB -> tmax 512");

    // Emulated --vram-gib 8 on a 24 GB card: drops to 512 instead of 2048/4096
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::BW_SMALL, 2048, 24ULL * kGiB, 8.0) == 512,
          "BW_SMALL 24 GB with --vram-gib 8 -> tmax 512");
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::ADA, 2048, 24ULL * kGiB, 8.0) == 512,
          "ADA 24 GB with --vram-gib 8 -> tmax 512");
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::AMPERE, 2048, 24ULL * kGiB, 8.0) == 512,
          "AMPERE 24 GB with --vram-gib 8 -> tmax 512");

    // 12 GB BW_SMALL / ADA stay 1024; 24 GB ADA stays 4096
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::BW_SMALL, 2048, 12ULL * kGiB, 0.0) == 1024,
          "BW_SMALL 12 GB -> tmax 1024");
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::ADA, 2048, 12ULL * kGiB, 0.0) == 1024,
          "ADA 12 GB -> tmax 1024");
    check(ncx::resolve_startup_tmax(0, nullptr, ncx::VramRuleArch::ADA, 2048, 24ULL * kGiB, 0.0) == 4096,
          "ADA 24 GB -> tmax 4096");

    // Explicit --tmax and NCX_TMAX always win
    check(ncx::resolve_startup_tmax(2048, nullptr, ncx::VramRuleArch::ADA, 2048, 8ULL * kGiB, 8.0) == 2048,
          "explicit --tmax 2048 wins");
    check(ncx::resolve_startup_tmax(0, "1024", ncx::VramRuleArch::ADA, 2048, 8ULL * kGiB, 8.0) == 1024,
          "explicit NCX_TMAX=1024 wins");
}

void test_hybrid_topology_and_quota_planning() {
    using strata::kernels::cpu::HybridCoreDesc;

    // 1. Intel Core Ultra hybrid: 8P (with SMT), 10 standard E, 2 LP-E (total 20 physical cores, 28 logical).
    //    Put LP-E first in unsorted input to prove ordering moves P-cores first, standard E second, LP-E last.
    std::vector<HybridCoreDesc> cores;
    cores.push_back({{26}, 200, true, true});  // LP-E 0
    cores.push_back({{27}, 200, true, true});  // LP-E 1
    for (int i = 0; i < 10; ++i) {
        cores.push_back({{16 + i}, 600, true, false}); // standard E-cores 16..25
    }
    for (int i = 0; i < 8; ++i) {
        cores.push_back({{2 * i, 2 * i + 1}, 1024, false, false}); // P-cores (0,1), (2,3), ..., (14,15)
    }

    const auto topo = ncx::plan_ncx_cpu_topology(cores, {20}, 28, /*cpu_quota=*/0.0, /*is_hybrid=*/true);
    check(topo.host_core == 0, "hybrid: host core reserved on first P-core (CPU 0)");
    check(topo.host_sibling == 1, "hybrid: host sibling recorded (CPU 1)");
    check(topo.p_cores == 8 && topo.e_cores == 12 && topo.lp_e_cores == 2, "hybrid: 8P + 12E (2 LP-E)");
    // 8P + 12E -> plan_pool_workers picks 8 - 1 + 12/2 = 13 workers
    check(topo.pool_plan.workers == 13, "hybrid 8P+12E -> 13 planned workers");

    const auto wcores = ncx::select_worker_cores(topo, topo.pool_plan.workers);
    check(wcores.size() == 13, "select_worker_cores returns 13 cores");
    // First 7 workers are non-host P-cores (2,4,6,8,10,12,14); next 6 are standard E-cores (16..21); NO LP-E (26,27)!
    for (int c : wcores) {
        check(c != 0 && c != 1, "worker cores exclude host P-core and its SMT sibling");
        check(c != 26 && c != 27, "worker cores stay off LP-E cores 26,27");
    }

    // 2. 64-core / 128-thread host inside an 8-CPU cgroup container
    std::vector<HybridCoreDesc> big_cores;
    for (int i = 0; i < 64; ++i) {
        big_cores.push_back({{i, i + 64}, 1024, false, false});
    }
    const auto cgroup_topo = ncx::plan_ncx_cpu_topology(big_cores, {64}, 128, /*cpu_quota=*/8.0, /*is_hybrid=*/false);
    check(cgroup_topo.pool_plan.workers == 7, "64c host with 8-CPU quota -> 7 workers");
    check(ncx::plan_ncx_cpu_expert_threads(-1, nullptr, cgroup_topo, 0.0, 100, 1000) == 8,
          "NcxCpuExpertPool auto threads bounded to 8 (1 host + 7 workers) under 8-CPU quota");
    check(ncx::plan_ncx_cpu_expert_threads(12, nullptr, cgroup_topo, 0.0, 100, 1000) == 12,
          "explicit --cpu-experts 12 wins over quota");
    check(ncx::plan_ncx_cpu_expert_threads(-1, "10", cgroup_topo, 0.0, 100, 1000) == 10,
          "explicit NCX_CPU_EXPERTS=10 wins over quota");
    check(ncx::plan_ssd_pool_workers(nullptr, cgroup_topo) == 0, "SsdPool off when NCX_SSD_PAR unset");
    check(ncx::plan_ssd_pool_workers("64", cgroup_topo) == 7, "SsdPool NCX_SSD_PAR=64 bounded to 7 under 8-CPU quota");
    check(ncx::plan_ssd_pool_workers("4", cgroup_topo) == 4, "SsdPool NCX_SSD_PAR=4 stays 4");
    check(ncx::plan_vision_cpu_threads(0, cgroup_topo) == 7, "CpuVision auto threads bounded to 7 under 8-CPU quota");
    check(ncx::plan_vision_cpu_threads(4, cgroup_topo) == 4, "CpuVision explicit threads=4 wins");

    // 3. strata::aux_cpus::derive isolates aux/SsdPool threads onto host sibling & unused cores, away from workers
    std::vector<strata::aux_cpus::LogicalCpu> allowed;
    for (int i = 0; i < 8; ++i) {
        allowed.push_back({2 * i, 0, i});
        allowed.push_back({2 * i + 1, 0, i});
    }
    const std::vector<int> workers = {2, 4, 6, 8};
    const std::vector<int> aux = strata::aux_cpus::derive(allowed, /*host_cpu=*/0, workers);
    check(!aux.empty() && aux.front() == 1, "aux_cpus picks host SMT sibling (CPU 1) first");
    for (int c : aux) {
        check(c != 0, "aux_cpus excludes host core");
        for (int w : workers) {
            check(c != w && c != w + 1, "aux_cpus excludes worker cores and worker SMT siblings");
        }
    }
}

}  // namespace

int main() {
    test_cgroup_v2_and_v1_clamping();
    test_stage_deduction_and_shrink_fallbacks();
    test_wddm_reserve_floor_and_overrides();
    test_tmax_8gb_physical_and_emulated();
    test_hybrid_topology_and_quota_planning();
    if (g_fail != 0) {
        std::fprintf(stderr, "ncx_guardrails_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ncx_guardrails_test: ALL PASSED\n");
    return 0;
}
