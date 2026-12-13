// cgroup_cpu_test: the CPU quota a container or a systemd unit puts on the process (include/strata/kernels/cpu/cgroup_cpu.hpp), read from a
// fake cgroup mount in a temp directory and a made-up /proc/self/cgroup.  No threads, no real cgroups: it runs anywhere.
#include "strata/kernels/cpu/cgroup_cpu.hpp"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>

namespace cpu = strata::kernels::cpu;
namespace fs = std::filesystem;

static int g_fail = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

static void put(const fs::path& file, const std::string& text) {
    fs::create_directories(file.parent_path());
    std::ofstream(file) << text;
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("strata_cgroup_cpu_test_" + std::to_string((long long) std::time(nullptr)));
    fs::remove_all(root);
    const std::string r = root.string();

    // 1. a container with its own cgroup namespace (RunPod, Docker on a cgroup v2 host): the group is the mount's root
    put(root / "ns" / "cpu.max", "1360000 100000\n");
    expect(near(cpu::cgroup_cpu_quota_at((root / "ns").string(), "0::/\n"), 13.6), "own namespace, v2: 13.6 CPUs");
    // 2. no limit: "max"
    put(root / "nolimit" / "cpu.max", "max 100000\n");
    expect(near(cpu::cgroup_cpu_quota_at((root / "nolimit").string(), "0::/\n"), 0.0), "max: no limit");
    // 3. nothing there, garbage, a zero period
    expect(near(cpu::cgroup_cpu_quota_at((root / "empty").string(), "0::/\n"), 0.0), "no files: no limit");
    put(root / "junk" / "cpu.max", "banana\n");
    expect(near(cpu::cgroup_cpu_quota_at((root / "junk").string(), "0::/\n"), 0.0), "garbage: no limit");
    put(root / "zero" / "cpu.max", "100000 0\n");
    expect(near(cpu::cgroup_cpu_quota_at((root / "zero").string(), "0::/\n"), 0.0), "period 0: no limit");
    // 4. the host's namespace: the limit is on a parent of the process's group, the group itself and the root say nothing
    const fs::path host = root / "host";
    put(host / "cpu.max", "max 100000\n");   // (the real root cgroup has no such file; "max" must not matter either way)
    put(host / "system.slice" / "cpu.max", "400000 100000\n");
    put(host / "system.slice" / "docker-abc.scope" / "cpu.max", "max 100000\n");
    expect(near(cpu::cgroup_cpu_quota_at(host.string(), "0::/system.slice/docker-abc.scope\n"), 4.0), "limit on a parent: 4 CPUs");
    // 5. the group's own limit tighter than the parent's, and looser
    put(host / "system.slice" / "docker-def.scope" / "cpu.max", "150000 100000\n");
    expect(near(cpu::cgroup_cpu_quota_at(host.string(), "0::/system.slice/docker-def.scope\n"), 1.5), "own limit tighter: 1.5 CPUs");
    put(host / "system.slice" / "docker-ghi.scope" / "cpu.max", "800000 100000\n");
    expect(near(cpu::cgroup_cpu_quota_at(host.string(), "0::/system.slice/docker-ghi.scope\n"), 4.0), "own limit looser: the parent's 4 CPUs");
    // 6. a path the mount does not have: the root's own file still counts (what the engine read before)
    put(root / "gone" / "cpu.max", "200000 100000\n");
    expect(near(cpu::cgroup_cpu_quota_at((root / "gone").string(), "0::/not/here\n"), 2.0), "missing path: the root's limit");
    // 7. CRLF, a ".." path, no /proc/self/cgroup at all
    expect(near(cpu::cgroup_cpu_quota_at((root / "gone").string(), "0::/not/here\r\n"), 2.0), "CRLF line");
    expect(near(cpu::cgroup_cpu_quota_at(host.string(), "0::/../../etc\n"), 0.0), "a path with .. is not followed");
    expect(near(cpu::cgroup_cpu_quota_at((root / "ns").string(), ""), 13.6), "no /proc/self/cgroup: the root's file");
    // 8. cgroup v1: Docker's group under the cpu controller, the quota on the group or on a parent; -1 is no limit
    const fs::path v1 = root / "v1";
    put(v1 / "cpu,cpuacct" / "docker" / "abc" / "cpu.cfs_quota_us", "-1\n");
    put(v1 / "cpu,cpuacct" / "docker" / "abc" / "cpu.cfs_period_us", "100000\n");
    put(v1 / "cpu,cpuacct" / "docker" / "cpu.cfs_quota_us", "300000\n");
    put(v1 / "cpu,cpuacct" / "docker" / "cpu.cfs_period_us", "100000\n");
    put(v1 / "cpu,cpuacct" / "cpu.cfs_quota_us", "-1\n");
    put(v1 / "cpu,cpuacct" / "cpu.cfs_period_us", "100000\n");
    const std::string v1_self = "12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n";
    expect(near(cpu::cgroup_cpu_quota_at(v1.string(), v1_self), 3.0), "v1: a parent's 3 CPUs, the group's -1 ignored");
    put(v1 / "cpu,cpuacct" / "docker" / "abc" / "cpu.cfs_quota_us", "50000\n");
    expect(near(cpu::cgroup_cpu_quota_at(v1.string(), v1_self), 0.5), "v1: the group's own half CPU");
    // 9. v1 with a line that does not list the cpu controller: not read
    expect(near(cpu::cgroup_cpu_quota_at(v1.string(), "12:memory:/docker/abc\n"), 0.0), "v1: no cpu controller line");
    // 10. both kinds of line (a hybrid system): the smaller limit wins
    put(root / "hyb" / "cpu.max", "100000 100000\n");
    put(root / "hyb" / "cpu" / "x" / "cpu.cfs_quota_us", "600000\n");
    put(root / "hyb" / "cpu" / "x" / "cpu.cfs_period_us", "100000\n");
    expect(near(cpu::cgroup_cpu_quota_at((root / "hyb").string(), "4:cpu:/x\n0::/\n"), 1.0), "hybrid: the smaller of 1 and 6 CPUs");
    // 11. nested v1/v2 quotas cap HY4 default_threads() and Inkling start_workers() thread counts
    {
        auto hy4_default_threads = [](int host_cpus, double cg) {
            const int phys_cap = std::max(1, host_cpus / 2);
            if (cg > 0.0 && cg < (double) host_cpus) return std::max(1, std::min(phys_cap, (int) std::floor(cg) - 2));
            if (phys_cap >= 28) return phys_cap - 6;
            if (phys_cap >= 20) return phys_cap - 2;
            return phys_cap;
        };
        auto ink_start_workers = [](int hw, double cg, bool rtx5060ti_opt) {
            int n_threads = rtx5060ti_opt ? std::min(24, std::max(2, hw)) : std::min(16, std::max(2, hw / 2));
            const int quota = cg > 0.0 ? std::max(1, (int) cg) : 0;
            if (quota > 0 && n_threads > std::max(2, quota - 1)) n_threads = std::max(2, quota - 1);
            return n_threads;
        };
        // Deeply nested v2 hierarchy: root unlimited, intermediate slice 6.5 CPUs, leaf unlimited
        const fs::path nested_v2 = root / "nested_v2";
        put(nested_v2 / "cpu.max", "max 100000\n");
        put(nested_v2 / "kubepods.slice" / "cpu.max", "max 100000\n");
        put(nested_v2 / "kubepods.slice" / "pod123.slice" / "cpu.max", "650000 100000\n");
        put(nested_v2 / "kubepods.slice" / "pod123.slice" / "ctr.scope" / "cpu.max", "max 100000\n");
        const double q_v2 = cpu::cgroup_cpu_quota_at(nested_v2.string(), "0::/kubepods.slice/pod123.slice/ctr.scope\n");
        expect(near(q_v2, 6.5), "nested v2: 6.5 CPUs on intermediate ancestor");
        expect(hy4_default_threads(32, q_v2) == 4, "nested v2: HY4 default_threads capped 16 -> 4");
        expect(ink_start_workers(32, q_v2, false) == 5, "nested v2: Inkling start_workers capped 16 -> 5");
        expect(ink_start_workers(32, q_v2, true) == 5, "nested v2: Inkling rtx5060ti_opt start_workers capped 24 -> 5");

        // Nested v1 hierarchy under /cpuacct,cpu
        const fs::path nested_v1 = root / "nested_v1";
        put(nested_v1 / "cpuacct,cpu" / "cpu.cfs_quota_us", "-1\n");
        put(nested_v1 / "cpuacct,cpu" / "cpu.cfs_period_us", "100000\n");
        put(nested_v1 / "cpuacct,cpu" / "kubepods" / "pod1" / "cpu.cfs_quota_us", "400000\n");
        put(nested_v1 / "cpuacct,cpu" / "kubepods" / "pod1" / "cpu.cfs_period_us", "100000\n");
        put(nested_v1 / "cpuacct,cpu" / "kubepods" / "pod1" / "ctr1" / "cpu.cfs_quota_us", "-1\n");
        put(nested_v1 / "cpuacct,cpu" / "kubepods" / "pod1" / "ctr1" / "cpu.cfs_period_us", "100000\n");
        const double q_v1 = cpu::cgroup_cpu_quota_at(nested_v1.string(), "3:cpuacct,cpu:/kubepods/pod1/ctr1\n");
        expect(near(q_v1, 4.0), "nested v1 (cpuacct,cpu): 4.0 CPUs on parent");
        expect(hy4_default_threads(32, q_v1) == 2, "nested v1: HY4 default_threads capped 16 -> 2");
        expect(ink_start_workers(32, q_v1, false) == 3, "nested v1: Inkling start_workers capped 16 -> 3");
        expect(ink_start_workers(32, q_v1, true) == 3, "nested v1: Inkling rtx5060ti_opt start_workers capped 24 -> 3");

        // Uncapped host (0.0) leaves both engines unchanged
        expect(hy4_default_threads(32, 0.0) == 16, "uncapped: HY4 default_threads unchanged (16)");
        expect(ink_start_workers(32, 0.0, false) == 16, "uncapped: Inkling start_workers unchanged (16)");
        expect(ink_start_workers(32, 0.0, true) == 24, "uncapped: Inkling rtx5060ti_opt unchanged (24)");
    }
    // 12. the real thing runs and gives a sane number (a machine without cgroups gives 0)
    expect(cpu::cgroup_cpu_quota_at("/sys/fs/cgroup", "") >= 0.0, "the real mount reads without trouble");

    fs::remove_all(root);
    if (g_fail) {
        std::fprintf(stderr, "cgroup_cpu_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("cgroup_cpu_test: OK\n");
    return 0;
}
