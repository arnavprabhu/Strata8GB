// SPDX-License-Identifier: MIT
// tests/hy4flash/hy4_platform_helpers_test.cpp - synthetic fixture tests for Hy4-Flash cgroup v1/v2 memory capping
// (nested ancestor chains, clean unmapped file-cache credit, 4 GiB CUDA UMA margin) and shared hybrid CPU topology
// probing, worker pin ordering (P -> E -> LP-E, reserved host P-core, multi-CCD L3 round-robin, Windows >64 LPs),
// and default thread planning.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "hy4_cgroup_mem.h"
#include "strata/kernels/cpu/hybrid_topology.hpp"

namespace {

namespace fs = std::filesystem;
using strata::kernels::cpu::CpuTarget;
using strata::kernels::cpu::ProbedHybridTopology;
using strata::kernels::cpu::WinCoreRaw;
using strata::kernels::cpu::build_hybrid_pin_list;
using strata::kernels::cpu::classify_windows_hybrid_cores;
using strata::kernels::cpu::plan_hy4_default_threads;
using strata::kernels::cpu::probe_linux_hybrid_topology;
using strata::platform::cgroup_mem::kGiB;

int g_fail = 0;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++g_fail;                                                                       \
        }                                                                                   \
    } while (0)

void write_text(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    CHECK(static_cast<bool>(f));
    f << s;
}

fs::path make_temp_dir(const char* tag) {
    const long pid =
#if defined(_WIN32)
        42424L;
#else
        static_cast<long>(::getpid());
#endif
    fs::path dir = fs::temp_directory_path() / (std::string("strata_hy4_platform_test_") + tag + "_" + std::to_string(pid));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void test_nested_cgroup_v2_memory_capping() {
    TempDirGuard guard{make_temp_dir("cgv2")};
    const fs::path cg_root = guard.dir / "cgroup";
    const fs::path self_cg = guard.dir / "proc_self_cgroup";

    // Leaf slice has "max"; parent systemd/k8s slice caps at 16 GiB with 10 GiB current,
    // 6 GiB inactive_file + 2 GiB active_file - (2 GiB file_mapped + 1 GiB file_dirty) = 5 GiB reclaimable.
    // Effective used = 10 - 5 = 5 GiB -> cgroup available = 16 - 5 = 11 GiB.
    write_text(self_cg, "0::/kubepods.slice/pod-1/ctr-a\n");
    write_text(cg_root / "kubepods.slice/pod-1/ctr-a/memory.max", "max\n");
    write_text(cg_root / "kubepods.slice/memory.max", std::to_string(16ULL * kGiB) + "\n");
    write_text(cg_root / "kubepods.slice/memory.current", std::to_string(10ULL * kGiB) + "\n");
    write_text(cg_root / "kubepods.slice/memory.stat",
               "anon " + std::to_string(4ULL * kGiB) + "\n"
               "inactive_file " + std::to_string(6ULL * kGiB) + "\n"
               "active_file " + std::to_string(2ULL * kGiB) + "\n"
               "file_mapped " + std::to_string(2ULL * kGiB) + "\n"
               "file_dirty " + std::to_string(1ULL * kGiB) + "\n"
               "file_writeback 0\n");

    const uint64_t host_total = 64ULL * kGiB;
    const uint64_t host_avail = 40ULL * kGiB;

    // CpuExperts::ram_available_bytes helper
    const uint64_t ram_avail =
        hy4::cap_ram_avail_bytes_with_cgroup(host_avail, host_total, self_cg.string(), cg_root.string());
    CHECK(ram_avail == 11ULL * kGiB);

    // ram_avail_gb helper
    const double ram_gib =
        hy4::cap_ram_avail_gib_with_cgroup(40.0, host_total, self_cg.string(), cg_root.string());
    CHECK(std::fabs(ram_gib - 11.0) < 1e-6);

    // Linux CUDA UMA gpu_mem_avail helper: 11 GiB cgroup room minus 4 GiB UMA safety margin = 7 GiB.
    const size_t uma_avail = hy4::cap_cuda_uma_avail_bytes_with_cgroup(
        static_cast<size_t>(host_avail), host_total, self_cg.string(), cg_root.string());
    CHECK(uma_avail == static_cast<size_t>(7ULL * kGiB));

    // When cgroup headroom <= 4 GiB, CUDA UMA helper saturates cleanly at 0 (no underflow).
    write_text(cg_root / "kubepods.slice/memory.current", std::to_string(18ULL * kGiB) + "\n");
    // eff_used = 18 - 5 = 13 GiB -> cg_avail = 3 GiB <= 4 GiB UMA margin -> 0.
    const size_t uma_tight = hy4::cap_cuda_uma_avail_bytes_with_cgroup(
        static_cast<size_t>(host_avail), host_total, self_cg.string(), cg_root.string());
    CHECK(uma_tight == 0);
}

void test_nested_cgroup_v1_and_unconstrained() {
    TempDirGuard guard{make_temp_dir("cgv1")};
    const fs::path cg_root = guard.dir / "cgroup";
    const fs::path self_cg = guard.dir / "proc_self_cgroup";

    write_text(self_cg, "10:cpu,cpuacct:/\n4:memory:/docker/nested/ctr\n");
    write_text(cg_root / "memory/memory.limit_in_bytes", "9223372036854771712\n");
    write_text(cg_root / "memory/docker/memory.limit_in_bytes", std::to_string(12ULL * kGiB) + "\n");
    write_text(cg_root / "memory/docker/memory.usage_in_bytes", std::to_string(5ULL * kGiB) + "\n");
    write_text(cg_root / "memory/docker/memory.stat",
               "total_inactive_file " + std::to_string(3ULL * kGiB) + "\n"
               "total_mapped_file " + std::to_string(1ULL * kGiB) + "\n");
    // Reclaimable = 3 - 1 = 2 GiB, eff_used = 5 - 2 = 3 GiB -> cg_avail = 12 - 3 = 9 GiB.

    const uint64_t host_total = 64ULL * kGiB;
    const uint64_t ram_avail =
        hy4::cap_ram_avail_bytes_with_cgroup(30ULL * kGiB, host_total, self_cg.string(), cg_root.string());
    CHECK(ram_avail == 9ULL * kGiB);

    const double ram_gib =
        hy4::cap_ram_avail_gib_with_cgroup(30.0, host_total, self_cg.string(), cg_root.string());
    CHECK(std::fabs(ram_gib - 9.0) < 1e-6);

    // CUDA UMA: 9 GiB - 4 GiB margin = 5 GiB.
    const size_t uma_avail = hy4::cap_cuda_uma_avail_bytes_with_cgroup(
        static_cast<size_t>(30ULL * kGiB), host_total, self_cg.string(), cg_root.string());
    CHECK(uma_avail == static_cast<size_t>(5ULL * kGiB));

    // Unconstrained cgroup leaves host available untouched.
    const fs::path self_unlim = guard.dir / "proc_self_unlim";
    write_text(self_unlim, "0::/user.slice\n");
    write_text(cg_root / "user.slice/memory.max", "max\n");
    write_text(cg_root / "memory.max", "max\n");
    CHECK(hy4::cap_ram_avail_bytes_with_cgroup(25ULL * kGiB, host_total, self_unlim.string(), cg_root.string()) ==
          25ULL * kGiB);
    CHECK(std::fabs(hy4::cap_ram_avail_gib_with_cgroup(25.0, host_total, self_unlim.string(), cg_root.string()) -
                    25.0) < 1e-6);
    CHECK(hy4::cap_cuda_uma_avail_bytes_with_cgroup(
              static_cast<size_t>(25ULL * kGiB), host_total, self_unlim.string(), cg_root.string()) ==
          static_cast<size_t>(25ULL * kGiB));
}

void write_linux_cpu(const fs::path& sysfs, int cpu, int pkg, int core, long cap, const std::string& l3_shared) {
    const fs::path base = sysfs / "devices/system/cpu" / ("cpu" + std::to_string(cpu));
    write_text(base / "topology/physical_package_id", std::to_string(pkg) + "\n");
    write_text(base / "topology/core_id", std::to_string(core) + "\n");
    if (cap > 0) write_text(base / "cpu_capacity", std::to_string(cap) + "\n");
    if (!l3_shared.empty()) write_text(base / "cache/index3/shared_cpu_list", l3_shared + "\n");
}

void test_linux_hybrid_meteor_lake_pinning_and_threads() {
    TempDirGuard guard{make_temp_dir("mtl")};
    const fs::path sysfs = guard.dir / "sys";

    // Synthetic Meteor Lake:
    // - 6 P-cores (2-way SMT: LPs 0..11, core_id 0..5, cap 1024, shared L3 "0-19")
    // - 8 standard E-cores (no SMT: LPs 12..19, core_id 6..13, cap 600, shared L3 "0-19")
    // - 2 L3-less LP-E cores (no SMT: LPs 20..21, core_id 14..15, cap 300, NO cache/index3/shared_cpu_list!)
    write_text(sysfs / "devices/cpu_core/cpus", "0-11\n");
    write_text(sysfs / "devices/cpu_atom/cpus", "12-19\n");
    write_text(sysfs / "devices/cpu_lowpower/cpus", "20-21\n");

    std::vector<int> allowed;
    for (int p = 0; p < 6; ++p) {
        const int lp0 = p * 2;
        const int lp1 = p * 2 + 1;
        write_linux_cpu(sysfs, lp0, 0, p, 1024, "0-19");
        write_linux_cpu(sysfs, lp1, 0, p, 1024, "0-19");
        allowed.push_back(lp0);
        allowed.push_back(lp1);
    }
    for (int e = 0; e < 8; ++e) {
        const int lp = 12 + e;
        write_linux_cpu(sysfs, lp, 0, 6 + e, 600, "0-19");
        allowed.push_back(lp);
    }
    for (int lp_e = 0; lp_e < 2; ++lp_e) {
        const int lp = 20 + lp_e;
        write_linux_cpu(sysfs, lp, 0, 14 + lp_e, 300, "");  // L3-less!
        allowed.push_back(lp);
    }

    const ProbedHybridTopology topo = probe_linux_hybrid_topology(sysfs.string(), allowed, /*probe_l3_domains=*/true);
    CHECK(topo.is_hybrid);
    CHECK(topo.layout_known);
    CHECK(topo.p_cores == 6);
    CHECK(topo.p_threads == 12);
    CHECK(topo.e_cores == 10);
    CHECK(topo.lp_e_cores == 2);

    const std::vector<CpuTarget> pins = build_hybrid_pin_list(topo.cores, /*want=*/10, /*linear=*/false);
    // 5 non-host P primaries + 8 standard E primaries + 2 LP-E primaries + 5 non-host P siblings = 20 targets.
    CHECK(pins.size() == 20);

    // Host P-core (LP 0 and its SMT sibling LP 1) must be excluded entirely.
    for (const auto& t : pins) {
        CHECK(t.cpu != 0);
        CHECK(t.cpu != 1);
    }

    // First 5 targets must be the 5 remaining P-core primaries (2, 4, 6, 8, 10).
    for (size_t i = 0; i < 5; ++i) {
        CHECK(pins[i].cpu == static_cast<int>((i + 1) * 2));
    }
    // Next 8 targets must be the 8 standard E-cores (12..19).
    for (size_t i = 0; i < 8; ++i) {
        CHECK(pins[5 + i].cpu == static_cast<int>(12 + i));
    }
    // Next 2 targets must be the 2 LP-E cores (20, 21) — strictly AFTER all P-cores and standard E-cores!
    CHECK(pins[13].cpu == 20);
    CHECK(pins[14].cpu == 21);
    // Remaining 5 targets are the non-host P-core SMT siblings (3, 5, 7, 9, 11).
    for (size_t i = 0; i < 5; ++i) {
        CHECK(pins[15 + i].cpu == static_cast<int>((i + 1) * 2 + 1));
    }

    // Default threads: 6P - 1 host + 10E / 2 = 10 workers (reserves host P-core, never reaches LP-E cores).
    CHECK(plan_hy4_default_threads(topo, 22, 0.0) == 10);
}

void test_linux_multi_ccd_homogeneous_round_robin() {
    TempDirGuard guard{make_temp_dir("ccd")};
    const fs::path sysfs = guard.dir / "sys";

    // Synthetic 2-CCD homogeneous 8c/16t CPU:
    // CCD0 (L3 "0-3,8-11"): physical cores 0..3 -> primaries 0,1,2,3; SMT siblings 8,9,10,11
    // CCD1 (L3 "4-7,12-15"): physical cores 4..7 -> primaries 4,5,6,7; SMT siblings 12,13,14,15
    std::vector<int> allowed;
    for (int c = 0; c < 16; ++c) allowed.push_back(c);
    for (int c = 0; c < 4; ++c) {
        write_linux_cpu(sysfs, c, 0, c, 1024, "0-3,8-11");
        write_linux_cpu(sysfs, c + 8, 0, c, 1024, "0-3,8-11");
    }
    for (int c = 4; c < 8; ++c) {
        write_linux_cpu(sysfs, c, 0, c, 1024, "4-7,12-15");
        write_linux_cpu(sysfs, c + 8, 0, c, 1024, "4-7,12-15");
    }

    const ProbedHybridTopology topo = probe_linux_hybrid_topology(sysfs.string(), allowed, /*probe_l3_domains=*/true);
    CHECK(!topo.is_hybrid);
    CHECK(topo.layout_known);
    CHECK(topo.p_cores == 8);
    CHECK(topo.e_cores == 0);

    // Round-robin mode: excludes host core 0 (LPs 0 and 8).
    // Remaining CCD0 primaries: [1, 2, 3]; CCD1 primaries: [4, 5, 6, 7].
    // Round-robin primaries: [1, 4, 2, 5, 3, 6, 7]; then siblings: [9, 12, 10, 13, 11, 14, 15].
    const std::vector<CpuTarget> rr = build_hybrid_pin_list(topo.cores, /*want=*/7, /*linear=*/false);
    const std::vector<int> want_rr = {1, 4, 2, 5, 3, 6, 7, 9, 12, 10, 13, 11, 14, 15};
    CHECK(rr.size() == want_rr.size());
    for (size_t i = 0; i < want_rr.size() && i < rr.size(); ++i) {
        CHECK(rr[i].cpu == want_rr[i]);
    }

    // Linear mode (STRATA_CPUEXP_PIN=linear): no L3 interleaving, primaries 1..7 then siblings 9..15.
    const std::vector<CpuTarget> lin = build_hybrid_pin_list(topo.cores, /*want=*/7, /*linear=*/true);
    const std::vector<int> want_lin = {1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
    CHECK(lin.size() == want_lin.size());
    for (size_t i = 0; i < want_lin.size() && i < lin.size(); ++i) {
        CHECK(lin[i].cpu == want_lin[i]);
    }

    // Oversubscribed request returns empty (skip pinning).
    CHECK(build_hybrid_pin_list(topo.cores, /*want=*/15, /*linear=*/false).empty());

    // Default threads on 8c/16t reserves 1 host core -> 7.
    CHECK(plan_hy4_default_threads(topo, 16, 0.0) == 7);
}

void test_windows_efficiency_class_and_multigroup() {
    // 3-tier Windows hybrid (EfficiencyClass 2 = P, 1 = E, 0 = LP-E)
    std::vector<WinCoreRaw> win_hybrid;
    // 2 LP-E cores listed FIRST to verify tier sorting puts P-cores first regardless of OS enumeration order.
    win_hybrid.push_back({0, false, 0, 0, {{0, 10}}});
    win_hybrid.push_back({0, false, 0, 0, {{0, 11}}});
    // 4 standard E-cores
    for (int i = 0; i < 4; ++i) win_hybrid.push_back({1, false, 0, 0, {{0, 6 + i}}});
    // 3 P-cores with SMT
    for (int i = 0; i < 3; ++i) win_hybrid.push_back({2, true, 0, 0, {{0, i * 2}, {0, i * 2 + 1}}});

    const ProbedHybridTopology topo = classify_windows_hybrid_cores(win_hybrid);
    CHECK(topo.is_hybrid);
    CHECK(topo.p_cores == 3);
    CHECK(topo.e_cores == 6);
    CHECK(topo.lp_e_cores == 2);

    const std::vector<CpuTarget> pins = build_hybrid_pin_list(topo.cores, /*want=*/4, /*linear=*/false);
    // Host P-core {0,0}/{0,1} excluded; remaining: P primaries (2,4), E primaries (6,7,8,9), LP-E (10,11), P siblings (3,5).
    const std::vector<int> want = {2, 4, 6, 7, 8, 9, 10, 11, 3, 5};
    CHECK(pins.size() == want.size());
    for (size_t i = 0; i < want.size() && i < pins.size(); ++i) {
        CHECK(pins[i].group == 0 && pins[i].cpu == want[i]);
    }

    // Multi-group Windows (>64 logical processors): 2 processor groups (group 0 and group 1), 2 L3 domains.
    std::vector<WinCoreRaw> win_mg;
    for (int i = 0; i < 4; ++i) {
        win_mg.push_back({0, true, 0, 0, {{0, i * 2}, {0, i * 2 + 1}}});
    }
    for (int i = 0; i < 4; ++i) {
        win_mg.push_back({0, true, 1, 1, {{1, i * 2}, {1, i * 2 + 1}}});
    }
    const ProbedHybridTopology mg_topo = classify_windows_hybrid_cores(win_mg);
    CHECK(!mg_topo.is_hybrid);
    CHECK(mg_topo.p_cores == 8);
    const std::vector<CpuTarget> mg_pins = build_hybrid_pin_list(mg_topo.cores, /*want=*/7, /*linear=*/false);
    CHECK(mg_pins.size() == 14);
    // Group 0 core 0 ({0,0}/{0,1}) reserved; primaries alternate group 0 and group 1:
    CHECK(mg_pins[0].group == 0 && mg_pins[0].cpu == 2);
    CHECK(mg_pins[1].group == 1 && mg_pins[1].cpu == 0);
    CHECK(mg_pins[2].group == 0 && mg_pins[2].cpu == 4);
    CHECK(mg_pins[3].group == 1 && mg_pins[3].cpu == 2);
}

void test_default_threads_planning_matrix() {
    auto make_topo = [](bool hybrid, int p, int e, int lp, std::vector<int> per_pkg) {
        ProbedHybridTopology t;
        t.is_hybrid = hybrid;
        t.layout_known = !per_pkg.empty();
        t.p_cores = p;
        t.e_cores = e;
        t.lp_e_cores = lp;
        t.cores_per_package = std::move(per_pkg);
        t.total_logical = (p + e) * 2;
        return t;
    };

    // Small homogeneous CPUs reserve 1 host core
    CHECK(plan_hy4_default_threads(make_topo(false, 4, 0, 0, {4}), 8, 0.0) == 3);
    CHECK(plan_hy4_default_threads(make_topo(false, 6, 0, 0, {6}), 12, 0.0) == 5);
    CHECK(plan_hy4_default_threads(make_topo(false, 8, 0, 0, {8}), 16, 0.0) == 7);

    // Hybrid with e_cores <= p_cores and LP-E cores (e.g. 4P+0E+4LP-E, 6P+2E+2LP-E): never sizes into LP-E cores
    CHECK(plan_hy4_default_threads(make_topo(true, 4, 4, 4, {8}), 8, 0.0) == 3);
    CHECK(plan_hy4_default_threads(make_topo(true, 6, 4, 2, {10}), 16, 0.0) == 7);
    // Hybrid with e_cores > p_cores (8P+16E -> 7 + 8 = 15)
    CHECK(plan_hy4_default_threads(make_topo(true, 8, 16, 0, {24}), 32, 0.0) == 15);

    // High-core-count Threadripper/EPYC headroom preserved
    CHECK(plan_hy4_default_threads(make_topo(false, 20, 0, 0, {20}), 40, 0.0) == 18);
    CHECK(plan_hy4_default_threads(make_topo(false, 28, 0, 0, {28}), 56, 0.0) == 22);
    CHECK(plan_hy4_default_threads(make_topo(false, 32, 0, 0, {32}), 64, 0.0) == 26);
    CHECK(plan_hy4_default_threads(make_topo(false, 64, 0, 0, {32, 32}), 128, 0.0) == 32);

    // Cgroup CPU quota preserves floor(cg) - 2 headroom (clamped at 1)
    CHECK(plan_hy4_default_threads(make_topo(false, 16, 0, 0, {16}), 32, 8.0) == 6);
    CHECK(plan_hy4_default_threads(make_topo(false, 16, 0, 0, {16}), 32, 2.0) == 1);
}

}  // namespace

int main() {
    test_nested_cgroup_v2_memory_capping();
    test_nested_cgroup_v1_and_unconstrained();
    test_linux_hybrid_meteor_lake_pinning_and_threads();
    test_linux_multi_ccd_homogeneous_round_robin();
    test_windows_efficiency_class_and_multigroup();
    test_default_threads_planning_matrix();

    if (g_fail) {
        std::fprintf(stderr, "hy4_platform_helpers_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("hy4_platform_helpers_test: OK\n");
    return 0;
}
