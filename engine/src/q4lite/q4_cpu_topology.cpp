// src/q4lite/q4_cpu_topology.cpp - shared CPU topology detection, cgroup v1/v2 quota sizing, and thread pinning
// for q4lite CPU MoE pools (SpecMoeCpuPool and Rdna23CpuMoePool).
//
// Baseline ISA only (no AVX2/AVX-512 flags); standalone from engine/src/kernels/cpu/pool.cpp.
#include "q4_cpu_topology.hpp"

#include "strata/kernels/cpu/cgroup_cpu.hpp"
#include "strata/kernels/cpu/pool_plan.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace strata::q4lite::cpu {

namespace {

constexpr int kMaxExplicitThreads = 64;

#if defined(__linux__)
class LinuxCpuSet {
public:
    explicit LinuxCpuSet(int cpus) : bytes(CPU_ALLOC_SIZE(cpus)), set(CPU_ALLOC(cpus)) {
        if (set) CPU_ZERO_S(bytes, set);
    }
    ~LinuxCpuSet() { CPU_FREE(set); }
    LinuxCpuSet(const LinuxCpuSet&) = delete;
    LinuxCpuSet& operator=(const LinuxCpuSet&) = delete;

    const size_t bytes;
    cpu_set_t* const set;
};

int linux_get_allowed_cpus(std::vector<int>& cpus) {
    for (int count = CPU_SETSIZE;;) {
        LinuxCpuSet current(count);
        if (!current.set) return ENOMEM;
        const int error = pthread_getaffinity_np(pthread_self(), current.bytes, current.set);
        if (error == 0) {
            cpus.clear();
            for (int cpu = 0; cpu < count; ++cpu) {
                if (CPU_ISSET_S(cpu, current.bytes, current.set)) cpus.push_back(cpu);
            }
            return 0;
        }
        if (error != EINVAL || count > INT_MAX / 2) return error;
        count *= 2;
    }
}
#endif

std::string read_file_text(const std::string& path) {
    std::string out;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[512];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
        std::fclose(f);
    }
    return out;
}

long read_sysfs_long(const std::string& path) {
    long v = -1;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}

bool read_cpulist(const std::string& path, std::vector<int>& out) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char text[1024] = {0};
    const size_t n = std::fread(text, 1, sizeof text - 1, f);
    std::fclose(f);
    text[n] = '\0';
    for (const char* p = text; *p;) {
        char* end = nullptr;
        const long lo = std::strtol(p, &end, 10);
        if (end == p) break;
        long hi = lo;
        if (*end == '-') {
            p = end + 1;
            hi = std::strtol(p, &end, 10);
        }
        for (long c = lo; c <= hi && c < 4096; ++c) out.push_back(static_cast<int>(c));
        p = end;
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') ++p;
    }
    return !out.empty();
}

struct DetectedTopology {
    int logical = 0;
    int host_core = -1;
    int host_package = -1;
    long host_phys_core = -1;
    std::vector<int> worker_cores;
    std::vector<int> worker_package;
    std::vector<long> worker_phys_core;
    int p_cores = 0;
    int e_cores = 0;
    int lp_e_cores = 0;
    bool is_hybrid = false;
    bool layout_known = false;
};

void detect_from_sysfs(const std::string& root, const std::vector<int>& allowed, DetectedTopology& topo) {
    using namespace strata::kernels::cpu;

    topo.logical = static_cast<int>(allowed.size());

    auto topo_read = [&root](int cpu, const char* what) -> long {
        return read_sysfs_long(root + "/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + what);
    };
    auto cap_read = [&root](int cpu) -> long {
        return read_sysfs_long(root + "/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity");
    };

    struct CoreLinux {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
        bool is_sibling = false;
    };

    std::vector<CoreLinux> all_cpus;
    all_cpus.reserve(allowed.size());
    std::vector<std::pair<long, long>> seen_phys;
    long max_cap = 0;

    for (int cpu : allowed) {
        CoreLinux cl;
        cl.cpu = cpu;
        cl.pkg = topo_read(cpu, "physical_package_id");
        cl.core = topo_read(cpu, "core_id");
        cl.cap = cap_read(cpu);
        if (cl.cap > 0) max_cap = std::max(max_cap, cl.cap);
        if (cl.pkg >= 0 && cl.core >= 0) {
            const std::pair<long, long> key{cl.pkg, cl.core};
            if (std::find(seen_phys.begin(), seen_phys.end(), key) != seen_phys.end()) {
                cl.is_sibling = true;
            } else {
                seen_phys.push_back(key);
            }
        }
        all_cpus.push_back(cl);
    }

    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    const bool pmu = read_cpulist(root + "/devices/cpu_core/cpus", pmu_core) &&
                     read_cpulist(root + "/devices/cpu_atom/cpus", pmu_atom);
    read_cpulist(root + "/devices/cpu_lowpower/cpus", pmu_lowpower);

    auto is_e = [&](const CoreLinux& cl) {
        return hybrid_cpu_is_efficiency(cl.cpu, cl.cap, max_cap, pmu, pmu_core, pmu_atom, pmu_lowpower);
    };

    bool any_e = false, any_p = false;
    for (const auto& cl : all_cpus) (is_e(cl) ? any_e : any_p) = true;
    topo.is_hybrid = any_e && any_p;

    if (topo.is_hybrid) {
        for (const auto& cl : all_cpus) {
            if (!is_e(cl)) {
                if (!cl.is_sibling) topo.p_cores++;
            } else {
                if (!cl.is_sibling) topo.e_cores++;
            }
        }

        long max_e_cap = 0;
        for (const auto& cl : all_cpus) {
            if (is_e(cl) && cl.cap > 0) max_e_cap = std::max(max_e_cap, cl.cap);
        }

        std::vector<HybridCoreDesc> hybrid_cores;
        std::vector<std::pair<long, long>> hybrid_keys;
        for (const auto& cl : all_cpus) {
            const bool eff = is_e(cl);
            const bool lp = eff && hybrid_cpu_is_lowpower(cl.cpu, cl.cap, max_e_cap, pmu_lowpower);
            if (cl.pkg >= 0 && cl.core >= 0) {
                const std::pair<long, long> key{cl.pkg, cl.core};
                auto it = std::find(hybrid_keys.begin(), hybrid_keys.end(), key);
                if (it != hybrid_keys.end()) {
                    auto& hc = hybrid_cores[static_cast<size_t>(it - hybrid_keys.begin())];
                    hc.lps.push_back(cl.cpu);
                    if (cl.cap > hc.perf) hc.perf = cl.cap;
                    continue;
                }
                hybrid_keys.push_back(key);
            } else {
                hybrid_keys.emplace_back(-1, -1);
            }
            HybridCoreDesc hc;
            hc.lps.push_back(cl.cpu);
            hc.perf = cl.cap;
            hc.is_efficiency = eff;
            hc.is_lowpower = lp;
            if (lp) topo.lp_e_cores++;
            hybrid_cores.push_back(std::move(hc));
        }

        const HybridOrderResult ordered = order_hybrid_cores(hybrid_cores, /*skip_first=*/true, PoolAffinity::All);
        topo.host_core = ordered.host_core;
        topo.worker_cores = ordered.worker_cores;
    } else {
        topo.p_cores = static_cast<int>(seen_phys.size());
        for (const auto& cl : all_cpus) {
            if (!cl.is_sibling) topo.worker_cores.push_back(cl.cpu);
        }
        if (!topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
    }

    // Populate package and physical core IDs for host_core and worker_cores.
    topo.worker_package.assign(topo.worker_cores.size(), -1);
    topo.worker_phys_core.assign(topo.worker_cores.size(), -1);
    bool known = !topo.worker_cores.empty() || topo.host_core >= 0;
    auto pkg_of = [&](int cpu, long& phys_out) -> int {
        for (const auto& cl : all_cpus) {
            if (cl.cpu == cpu) {
                if (cl.pkg < 0 || cl.core < 0) {
                    known = false;
                    phys_out = -1;
                    return -1;
                }
                phys_out = cl.pkg * 1000000L + cl.core;
                return static_cast<int>(cl.pkg);
            }
        }
        known = false;
        phys_out = -1;
        return -1;
    };
    if (topo.host_core >= 0) topo.host_package = pkg_of(topo.host_core, topo.host_phys_core);
    for (size_t i = 0; i < topo.worker_cores.size(); ++i) {
        topo.worker_package[i] = pkg_of(topo.worker_cores[i], topo.worker_phys_core[i]);
    }
    topo.layout_known = known;

    if (known && !topo.is_hybrid && topo.host_core >= 0 && topo.host_package >= 0) {
        // Keep the host socket's cores first (stable inside each socket).
        std::vector<size_t> order(topo.worker_cores.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_partition(order.begin(), order.end(),
                              [&](size_t i) { return topo.worker_package[i] == topo.host_package; });
        std::vector<int> cores, pkgs;
        std::vector<long> phys;
        cores.reserve(order.size());
        pkgs.reserve(order.size());
        phys.reserve(order.size());
        for (size_t i : order) {
            cores.push_back(topo.worker_cores[i]);
            pkgs.push_back(topo.worker_package[i]);
            phys.push_back(topo.worker_phys_core[i]);
        }
        topo.worker_cores = std::move(cores);
        topo.worker_package = std::move(pkgs);
        topo.worker_phys_core = std::move(phys);
    }
}

#if defined(_WIN32)
void detect_from_windows(DetectedTopology& topo) {
    using namespace strata::kernels::cpu;

    topo.logical = static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        const WORD groups = GetActiveProcessorGroupCount();
        for (WORD group = 0; group < groups; ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            if (count == 0 || count == static_cast<DWORD>(-1) || count > 64) continue;
            for (DWORD i = 0; i < count; ++i) topo.worker_cores.push_back(static_cast<int>(group) * 64 + static_cast<int>(i));
        }
        if (!topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
        topo.layout_known = false;
        return;
    }

    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        topo.layout_known = false;
        return;
    }

    struct CoreDesc {
        uint8_t efficiency = 0;
        std::vector<int> lps;
    };
    std::vector<CoreDesc> descs;
    const char* p = buf.data();
    const char* end = p + len;
    while (p < end) {
        const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(p);
        if (e->Relationship == RelationProcessorCore) {
            CoreDesc cd;
            cd.efficiency = e->Processor.EfficiencyClass;
            for (WORD group = 0; group < e->Processor.GroupCount; ++group) {
                const GROUP_AFFINITY& g = e->Processor.GroupMask[group];
                for (int bit = 0; bit < 64; ++bit) {
                    if (g.Mask & (KAFFINITY(1) << bit)) {
                        cd.lps.push_back(static_cast<int>(g.Group) * 64 + bit);
                    }
                }
            }
            if (!cd.lps.empty()) descs.push_back(std::move(cd));
        }
        p += e->Size;
    }

    if (descs.empty()) {
        topo.layout_known = false;
        return;
    }

    uint8_t min_eff = 255, max_eff = 0;
    for (const auto& c : descs) {
        min_eff = (std::min)(min_eff, c.efficiency);
        max_eff = (std::max)(max_eff, c.efficiency);
    }

    topo.is_hybrid = (max_eff > min_eff);
    if (topo.is_hybrid) {
        uint8_t max_e_eff = 0;
        for (const auto& c : descs) {
            if (c.efficiency == max_eff) {
                topo.p_cores++;
            } else {
                topo.e_cores++;
                max_e_eff = (std::max)(max_e_eff, c.efficiency);
            }
        }
        std::vector<HybridCoreDesc> hybrid_cores;
        hybrid_cores.reserve(descs.size());
        for (const auto& c : descs) {
            HybridCoreDesc hc;
            hc.lps = c.lps;
            hc.perf = static_cast<long>(c.efficiency);
            hc.is_efficiency = (c.efficiency < max_eff);
            hc.is_lowpower = hc.is_efficiency && (max_e_eff > min_eff) && (c.efficiency < max_e_eff);
            if (hc.is_lowpower) topo.lp_e_cores++;
            hybrid_cores.push_back(std::move(hc));
        }
        const HybridOrderResult ordered = order_hybrid_cores(hybrid_cores, /*skip_first=*/true, PoolAffinity::All);
        topo.host_core = ordered.host_core;
        topo.worker_cores = ordered.worker_cores;
    } else {
        topo.p_cores = static_cast<int>(descs.size());
        for (const auto& c : descs) topo.worker_cores.push_back(c.lps[0]);
        if (!topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
    }

    // Group-level package fallback: treat all detected cores as one package unless NUMA node differs.
    topo.layout_known = true;
    topo.host_package = 0;
    topo.host_phys_core = 0;
    topo.worker_package.assign(topo.worker_cores.size(), 0);
    topo.worker_phys_core.resize(topo.worker_cores.size());
    for (size_t i = 0; i < topo.worker_cores.size(); ++i) topo.worker_phys_core[i] = static_cast<long>(i + 1);
}
#endif

double detect_cgroup_quota(const Q4CpuPlanOptions& opt) {
    const bool explicit_cgroup = !opt.cgroup_root.empty() || !opt.proc_self_cgroup_path.empty();
#if !defined(__linux__)
    if (!explicit_cgroup) return 0.0;
#endif
    const std::string cgroup_root = opt.cgroup_root.empty() ? "/sys/fs/cgroup" : opt.cgroup_root;
    const std::string proc_path = opt.proc_self_cgroup_path.empty() ? "/proc/self/cgroup" : opt.proc_self_cgroup_path;
    const std::string self_cgroup = read_file_text(proc_path);
    return strata::kernels::cpu::cgroup_cpu_quota_at(cgroup_root, self_cgroup);
}

std::vector<int> resolve_allowed_cpus(const Q4CpuPlanOptions& opt) {
    if (!opt.allowed_cpus.empty()) return opt.allowed_cpus;
    std::vector<int> allowed;
#if defined(__linux__)
    if (linux_get_allowed_cpus(allowed) == 0 && !allowed.empty()) return allowed;
#endif
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 8;
    allowed.reserve(hw);
    for (unsigned i = 0; i < hw; ++i) allowed.push_back(static_cast<int>(i));
    return allowed;
}

}  // namespace

bool q4_cpu_pin_enabled() {
    const char* e = std::getenv("STRATA_Q4_CPU_PIN");
    if (!e || e[0] == '\0') return true;
    if (strata::kernels::cpu::pool_env_is_int(e, 0)) return false;
    if (std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0 ||
        std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0) {
        return false;
    }
    return true;
}

Q4CpuPlan plan_q4_cpu(const Q4CpuPlanOptions& opt) {
    using namespace strata::kernels::cpu;

    Q4CpuPlan result;
    result.pin_enabled = (opt.pin_override >= 0) ? (opt.pin_override != 0) : q4_cpu_pin_enabled();
    result.cpu_quota = detect_cgroup_quota(opt);

    DetectedTopology topo;
    const bool use_sysfs = !opt.sysfs_root.empty();
    if (use_sysfs) {
        detect_from_sysfs(opt.sysfs_root, resolve_allowed_cpus(opt), topo);
    } else {
#if defined(__linux__)
        detect_from_sysfs("/sys", resolve_allowed_cpus(opt), topo);
#elif defined(_WIN32)
        detect_from_windows(topo);
#else
        const std::vector<int> allowed = resolve_allowed_cpus(opt);
        topo.logical = static_cast<int>(allowed.size());
        if (!allowed.empty()) {
            topo.host_core = allowed.front();
            for (size_t i = 1; i < allowed.size(); ++i) topo.worker_cores.push_back(allowed[i]);
        }
        topo.layout_known = false;
#endif
    }

    result.host_core = topo.host_core;
    result.worker_cores = topo.worker_cores;
    result.p_cores = topo.p_cores;
    result.e_cores = topo.e_cores;
    result.lp_e_cores = topo.lp_e_cores;
    result.is_hybrid = topo.is_hybrid;

    // Explicit caller or environment override takes precedence over auto-sizing (clamped 1..64).
    if (opt.force_threads > 0) {
        result.n_threads = std::min(opt.force_threads, kMaxExplicitThreads);
        return result;
    }
    if (opt.env_threads_value && opt.env_threads_value[0] != '\0') {
        const int v = std::atoi(opt.env_threads_value);
        if (v > 0) {
            result.n_threads = std::min(v, kMaxExplicitThreads);
            return result;
        }
    }

    PoolPlanInput in;
    in.logical = topo.logical > 0 ? topo.logical : static_cast<int>(std::thread::hardware_concurrency());
    if (in.logical <= 0) in.logical = 8;
    in.cpu_quota = result.cpu_quota;
    in.affinity = PoolAffinity::All;
    if (topo.is_hybrid) {
        in.p_cores = topo.p_cores;
        in.e_cores = topo.e_cores;
        in.lp_e_cores = topo.lp_e_cores;
    }

    if (topo.layout_known) {
        std::vector<std::pair<int, int>> counts;
        std::vector<std::pair<int, long>> seen_cores;
        auto add = [&](int pkg, long phys) {
            if (phys >= 0) {
                const std::pair<int, long> key{pkg, phys};
                if (std::find(seen_cores.begin(), seen_cores.end(), key) != seen_cores.end()) return;
                seen_cores.push_back(key);
            }
            for (auto& c : counts) {
                if (c.first == pkg) {
                    ++c.second;
                    return;
                }
            }
            counts.emplace_back(pkg, 1);
        };
        if (topo.host_core >= 0) add(topo.host_package, topo.host_phys_core);
        for (size_t i = 0; i < topo.worker_cores.size(); ++i) {
            add(i < topo.worker_package.size() ? topo.worker_package[i] : -1,
                i < topo.worker_phys_core.size() ? topo.worker_phys_core[i] : -1);
        }
        if (topo.host_core >= 0) {
            auto it = std::find_if(counts.begin(), counts.end(),
                                   [&](const auto& c) { return c.first == topo.host_package; });
            if (it != counts.end() && it != counts.begin()) std::iter_swap(counts.begin(), it);
        }
        for (const auto& c : counts) in.cores_per_package.push_back(c.second);
    }

    const PoolPlan plan = plan_pool_workers(in);
    // plan.workers counts worker threads beside the host/doorbell thread (tid 0); q4lite pools count total threads.
    int n_threads = plan.workers + 1;
    if (plan.cores_local > 0) {
        n_threads = std::min(n_threads, plan.cores_local);
    }
    if (topo.is_hybrid && topo.lp_e_cores > 0 && plan.cores_local > topo.lp_e_cores) {
        // Keep spin-barrier workers off low-power E-cores by default.
        n_threads = std::min(n_threads, std::max(1, plan.cores_local - topo.lp_e_cores));
    }
    if (result.cpu_quota > 0.0) {
        // Ensure total participating threads (including tid 0) fit within the container quota.
        n_threads = std::min(n_threads, std::max(1, static_cast<int>(result.cpu_quota)));
    }
    const int cap = opt.max_default_threads > 0 ? opt.max_default_threads : 16;
    result.n_threads = std::max(1, std::min(n_threads, cap));
    return result;
}

bool pin_current_thread_to_cpu(int core) {
    if (core < 0 || core == INT_MAX) return false;
#if defined(__linux__)
    LinuxCpuSet target(core < CPU_SETSIZE ? CPU_SETSIZE : core + 1);
    if (!target.set) return false;
    CPU_SET_S(core, target.bytes, target.set);
    return pthread_setaffinity_np(pthread_self(), target.bytes, target.set) == 0;
#elif defined(_WIN32)
    GROUP_AFFINITY target{};
    target.Group = static_cast<WORD>(core / 64);
    target.Mask = KAFFINITY(1) << (core & 63);
    return SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr) != 0;
#else
    (void)core;
    return true;
#endif
}

}  // namespace strata::q4lite::cpu
