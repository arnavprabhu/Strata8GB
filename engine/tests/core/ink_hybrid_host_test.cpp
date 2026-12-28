// SPDX-License-Identifier: MIT
// tests/core/ink_hybrid_host_test.cpp - CPU-only unit tests for InkHybridEngine's shared cgroup_mem
// probing (nested cgroup v2 & v1 fixtures) and hybrid CPU topology / worker planning (cgroup CPU quota,
// LP-E core exclusion, RTX 5060 Ti cap, num_threads and STRATA_INK_THREADS overrides).

#include "ink_hybrid_host.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
namespace cpu = strata::kernels::cpu;
namespace cg = strata::platform::cgroup_mem;
using strata::ink::ink_linux_ram_available_bytes;
using strata::ink::plan_ink_hybrid_workers;

void write_text(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    assert(static_cast<bool>(f));
    f << s;
}

fs::path make_temp_dir(const char* suffix) {
    const long pid =
#if defined(_WIN32)
        12345L;
#else
        static_cast<long>(::getpid());
#endif
    fs::path dir = fs::temp_directory_path() / ("strata_ink_hybrid_host_test_" + std::to_string(pid) + "_" + suffix);
    fs::remove_all(dir);
    fs::create_directories(dir);
    return dir;
}

void write_sysfs_cpu(const fs::path& sys_root, int cpu_id, int pkg_id, int core_id, int capacity) {
    const fs::path base = sys_root / "devices/system/cpu" / ("cpu" + std::to_string(cpu_id));
    write_text(base / "topology/physical_package_id", std::to_string(pkg_id) + "\n");
    write_text(base / "topology/core_id", std::to_string(core_id) + "\n");
    if (capacity > 0) {
        write_text(base / "cpu_capacity", std::to_string(capacity) + "\n");
    }
}

void test_nested_cgroup_v2_ram_probe() {
    const fs::path tmp = make_temp_dir("cg_v2");
    const fs::path meminfo = tmp / "meminfo";
    const fs::path self_cg = tmp / "proc_self_cgroup";
    const fs::path cg_root = tmp / "cgroup";

    // Host has 128 GiB total, 96 GiB MemAvailable.
    write_text(meminfo,
               "MemTotal:       " + std::to_string(128ULL * 1024ULL * 1024ULL) + " kB\n"
               "MemFree:        " + std::to_string(64ULL * 1024ULL * 1024ULL) + " kB\n"
               "MemAvailable:   " + std::to_string(96ULL * 1024ULL * 1024ULL) + " kB\n");

    // Leaf slice has "max"; ancestor /kubepods.slice enforces 30 GiB limit, 14 GiB current,
    // 6 GiB inactive_file + 2 GiB active_file - 1 GiB file_mapped = 7 GiB reclaimable ->
    // effective used = 7 GiB -> cgroup available = 23 GiB.
    write_text(self_cg, "0::/kubepods.slice/pod-1/ctr-0\n");
    write_text(cg_root / "memory.max", "max\n");
    write_text(cg_root / "kubepods.slice/pod-1/ctr-0/memory.max", "max\n");
    write_text(cg_root / "kubepods.slice/memory.max", std::to_string(30ULL * cg::kGiB) + "\n");
    write_text(cg_root / "kubepods.slice/memory.current", std::to_string(14ULL * cg::kGiB) + "\n");
    write_text(cg_root / "kubepods.slice/memory.stat",
               "anon " + std::to_string(6ULL * cg::kGiB) + "\n"
               "inactive_file " + std::to_string(6ULL * cg::kGiB) + "\n"
               "active_file " + std::to_string(2ULL * cg::kGiB) + "\n"
               "file_mapped " + std::to_string(1ULL * cg::kGiB) + "\n"
               "file_dirty 0\n"
               "file_writeback 0\n");

    const auto expected_cg = cg::probe_cgroup_room(128ULL * cg::kGiB, self_cg.string(), cg_root.string());
    assert(expected_cg.limited);
    assert(expected_cg.limit_bytes == 30ULL * cg::kGiB);
    assert(expected_cg.available_bytes == 23ULL * cg::kGiB);

    const uint64_t avail = ink_linux_ram_available_bytes(meminfo.string(), self_cg.string(), cg_root.string());
    assert(avail == expected_cg.available_bytes);
    assert(avail == 23ULL * cg::kGiB);

    // When host MemAvailable (10 GiB) is tighter than cgroup room (23 GiB), host MemAvailable wins.
    write_text(meminfo,
               "MemTotal:       " + std::to_string(128ULL * 1024ULL * 1024ULL) + " kB\n"
               "MemAvailable:   " + std::to_string(10ULL * 1024ULL * 1024ULL) + " kB\n");
    const uint64_t tight_host = ink_linux_ram_available_bytes(meminfo.string(), self_cg.string(), cg_root.string());
    assert(tight_host == 10ULL * cg::kGiB);

    fs::remove_all(tmp);
}

void test_nested_cgroup_v1_ram_probe() {
    const fs::path tmp = make_temp_dir("cg_v1");
    const fs::path meminfo = tmp / "meminfo";
    const fs::path self_cg = tmp / "proc_self_cgroup";
    const fs::path cg_root = tmp / "cgroup";

    write_text(meminfo,
               "MemTotal:       " + std::to_string(64ULL * 1024ULL * 1024ULL) + " kB\n"
               "MemAvailable:   " + std::to_string(50ULL * 1024ULL * 1024ULL) + " kB\n");

    write_text(self_cg, "11:perf_event:/\n6:memory:/docker/ctr-42\n");
    // Root and leaf have v1 PAGE_ALIGN(LONG_MAX) sentinel; ancestor /docker caps at 30 GiB,
    // 12 GiB usage, 4 GiB total_inactive_file -> eff used 8 GiB -> available 22 GiB.
    write_text(cg_root / "memory/memory.limit_in_bytes", "9223372036854771712\n");
    write_text(cg_root / "memory/docker/ctr-42/memory.limit_in_bytes", "9223372036854771712\n");
    write_text(cg_root / "memory/docker/memory.limit_in_bytes", std::to_string(30ULL * cg::kGiB) + "\n");
    write_text(cg_root / "memory/docker/memory.usage_in_bytes", std::to_string(12ULL * cg::kGiB) + "\n");
    write_text(cg_root / "memory/docker/memory.stat",
               "total_inactive_file " + std::to_string(4ULL * cg::kGiB) + "\n"
               "total_mapped_file 0\n");

    const auto expected_cg = cg::probe_cgroup_room(64ULL * cg::kGiB, self_cg.string(), cg_root.string());
    assert(expected_cg.limited);
    assert(expected_cg.available_bytes == 22ULL * cg::kGiB);

    const uint64_t avail = ink_linux_ram_available_bytes(meminfo.string(), self_cg.string(), cg_root.string());
    assert(avail == 22ULL * cg::kGiB);

    fs::remove_all(tmp);
}

void test_bare_metal_unconstrained_ram_probe() {
    const fs::path tmp = make_temp_dir("bare_metal");
    const fs::path meminfo = tmp / "meminfo";
    const fs::path self_cg = tmp / "proc_self_cgroup";
    const fs::path cg_root = tmp / "cgroup";

    write_text(meminfo,
               "MemTotal:       " + std::to_string(64ULL * 1024ULL * 1024ULL) + " kB\n"
               "MemAvailable:   " + std::to_string(48ULL * 1024ULL * 1024ULL) + " kB\n");
    write_text(self_cg, "0::/user.slice\n");
    write_text(cg_root / "user.slice/memory.max", "max\n");
    write_text(cg_root / "memory.max", "max\n");

    const uint64_t avail = ink_linux_ram_available_bytes(meminfo.string(), self_cg.string(), cg_root.string());
    assert(avail == 48ULL * cg::kGiB);

    // Fallback when MemAvailable is absent: MemFree + Buffers + Cached.
    write_text(meminfo,
               "MemTotal:       " + std::to_string(64ULL * 1024ULL * 1024ULL) + " kB\n"
               "MemFree:        " + std::to_string(20ULL * 1024ULL * 1024ULL) + " kB\n"
               "Buffers:        " + std::to_string(2ULL * 1024ULL * 1024ULL) + " kB\n"
               "Cached:         " + std::to_string(10ULL * 1024ULL * 1024ULL) + " kB\n");
    const uint64_t fallback = ink_linux_ram_available_bytes(meminfo.string(), self_cg.string(), cg_root.string());
    assert(fallback == 32ULL * cg::kGiB);

    fs::remove_all(tmp);
}

void test_hybrid_meteor_lake_topology_and_planning() {
    const fs::path tmp = make_temp_dir("meteor_lake");
    std::vector<int> allowed;

    // 6 P-cores with SMT (CPUs 0..11, 2 logical per physical core 0..5)
    for (int c = 0; c < 6; ++c) {
        write_sysfs_cpu(tmp, c * 2, 0, c, 1024);
        write_sysfs_cpu(tmp, c * 2 + 1, 0, c, 1024);
        allowed.push_back(c * 2);
        allowed.push_back(c * 2 + 1);
    }
    // 8 standard E-cores (CPUs 12..19, physical cores 6..13)
    for (int i = 0; i < 8; ++i) {
        write_sysfs_cpu(tmp, 12 + i, 0, 6 + i, 600);
        allowed.push_back(12 + i);
    }
    // 2 SoC-tile LP-E cores (CPUs 20..21, physical cores 14..15)
    for (int i = 0; i < 2; ++i) {
        write_sysfs_cpu(tmp, 20 + i, 0, 14 + i, 300);
        allowed.push_back(20 + i);
    }

    write_text(tmp / "devices/cpu_core/cpus", "0-11\n");
    write_text(tmp / "devices/cpu_atom/cpus", "12-19\n");
    write_text(tmp / "devices/cpu_lowpower/cpus", "20-21\n");

    const auto topo = cpu::probe_linux_cpu_topology(tmp.string(), allowed, cpu::PoolAffinity::All);
    assert(topo.is_hybrid);
    assert(topo.plan_input.logical == 22);
    assert(topo.plan_input.cores_per_package.size() == 1);
    assert(topo.plan_input.cores_per_package[0] == 16);
    assert(topo.plan_input.p_cores == 6);
    assert(topo.plan_input.e_cores == 10);
    assert(topo.plan_input.lp_e_cores == 2);
    assert(topo.non_lpe_cores == 14);
    assert(topo.order.host_core == 0);

    // Default plan: 5 P-cores + 10/2 E-cores = 10 workers + 1 master = 11 threads; zero LP-E cores.
    const auto def_plan = plan_ink_hybrid_workers(topo, /*cpu_quota=*/0, /*rtx5060ti_opt=*/false);
    assert(def_plan.n_threads == 11);
    assert(def_plan.host_core == 0);
    assert(def_plan.worker_cores.size() == 10);
    std::set<int> used{def_plan.host_core};
    for (int w : def_plan.worker_cores) {
        assert(w != 20 && w != 21);          // LP-E cores excluded
        assert(w >= 12 || (w % 2 == 0));     // no P-core SMT siblings
        assert(used.insert(w).second);       // all distinct
    }
    assert(def_plan.placement_summary.find("one per physical core") != std::string::npos);
    assert(def_plan.placement_summary.find("host on 0") != std::string::npos);

    // Cgroup CPU quota = 6 -> plan_pool_workers picks 5 workers (+ 1 master = 6 threads), all P-cores.
    const auto quota_plan = plan_ink_hybrid_workers(topo, /*cpu_quota=*/6, /*rtx5060ti_opt=*/false);
    assert(quota_plan.n_threads == 6);
    assert(quota_plan.worker_cores == (std::vector<int>{2, 4, 6, 8, 10}));
    assert(std::string(quota_plan.limit).find("quota") != std::string::npos);

    // Explicit num_threads override = 5 (without STRATA_INK_THREADS)
    const auto num_override = plan_ink_hybrid_workers(topo, /*cpu_quota=*/6, /*rtx5060ti_opt=*/false, 5, nullptr);
    assert(num_override.n_threads == 5);
    assert(num_override.worker_cores.size() == 4);

    // STRATA_INK_THREADS overrides both default and num_threads
    const auto env_override = plan_ink_hybrid_workers(topo, /*cpu_quota=*/6, /*rtx5060ti_opt=*/false, 5, "12");
    assert(env_override.n_threads == 12);
    assert(env_override.worker_cores.size() == 11);
    assert(std::string(env_override.limit) == "STRATA_INK_THREADS");

    fs::remove_all(tmp);
}

void test_hybrid_lunar_lake_lpe_exclusion() {
    const fs::path tmp = make_temp_dir("lunar_lake");
    std::vector<int> allowed;

    // 4 P-cores (CPUs 0..3) + 4 SoC LP-E cores (CPUs 4..7): e_cores == p_cores.
    for (int i = 0; i < 4; ++i) {
        write_sysfs_cpu(tmp, i, 0, i, 1024);
        allowed.push_back(i);
    }
    for (int i = 0; i < 4; ++i) {
        write_sysfs_cpu(tmp, 4 + i, 0, 4 + i, 300);
        allowed.push_back(4 + i);
    }
    write_text(tmp / "devices/cpu_core/cpus", "0-3\n");
    write_text(tmp / "devices/cpu_atom/cpus", "4-7\n");
    write_text(tmp / "devices/cpu_lowpower/cpus", "4-7\n");

    const auto topo = cpu::probe_linux_cpu_topology(tmp.string(), allowed, cpu::PoolAffinity::All);
    assert(topo.is_hybrid);
    assert(topo.plan_input.p_cores == 4);
    assert(topo.plan_input.e_cores == 4);
    assert(topo.plan_input.lp_e_cores == 4);
    assert(topo.non_lpe_cores == 4);

    // Default must exclude all 4 LP-E cores -> 3 P-core workers + 1 master = 4 threads.
    const auto plan = plan_ink_hybrid_workers(topo, /*cpu_quota=*/0, /*rtx5060ti_opt=*/false);
    assert(plan.n_threads == 4);
    assert(plan.host_core == 0);
    assert(plan.worker_cores == (std::vector<int>{1, 2, 3}));

    fs::remove_all(tmp);
}

void test_large_non_hybrid_caps_and_nonfatal_pin() {
    const fs::path tmp = make_temp_dir("server_32c");
    std::vector<int> allowed;

    // 32 physical cores, 2-way SMT (64 logical CPUs) on socket 0.
    for (int c = 0; c < 32; ++c) {
        write_sysfs_cpu(tmp, c, 0, c, 1024);
        write_sysfs_cpu(tmp, c + 32, 0, c, 1024);
        allowed.push_back(c);
        allowed.push_back(c + 32);
    }

    const auto topo = cpu::probe_linux_cpu_topology(tmp.string(), allowed, cpu::PoolAffinity::All);
    assert(!topo.is_hybrid);
    assert(topo.plan_input.logical == 64);
    assert(topo.plan_input.cores_per_package == (std::vector<int>{32}));

    // Default cap: 16 threads (1 master + 15 workers)
    const auto p_def = plan_ink_hybrid_workers(topo, /*cpu_quota=*/0, /*rtx5060ti_opt=*/false);
    assert(p_def.n_threads == 16);
    assert(p_def.worker_cores.size() == 15);

    // RTX 5060 Ti cap: 24 threads (1 master + 23 workers)
    const auto p_5060 = plan_ink_hybrid_workers(topo, /*cpu_quota=*/0, /*rtx5060ti_opt=*/true);
    assert(p_5060.n_threads == 24);
    assert(p_5060.worker_cores.size() == 23);

    // Quota = 10 clamps even with rtx5060ti_opt=true
    const auto p_quota = plan_ink_hybrid_workers(topo, /*cpu_quota=*/10, /*rtx5060ti_opt=*/true);
    assert(p_quota.n_threads == 10);
    assert(p_quota.worker_cores.size() == 9);

    // Non-fatal pinning returns false for invalid CPU IDs without aborting.
    assert(!cpu::pin_current_thread_best_effort(-1, 0));
    assert(!cpu::pin_current_thread_best_effort(INT_MAX, 1));

    fs::remove_all(tmp);
}

}  // namespace

int main() {
    test_nested_cgroup_v2_ram_probe();
    test_nested_cgroup_v1_ram_probe();
    test_bare_metal_unconstrained_ram_probe();
    test_hybrid_meteor_lake_topology_and_planning();
    test_hybrid_lunar_lake_lpe_exclusion();
    test_large_non_hybrid_caps_and_nonfatal_pin();
    std::printf("ink_hybrid_host_test: ALL 6 SUITES PASSED\n");
    return 0;
}
