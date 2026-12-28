// SPDX-License-Identifier: MIT
// include/strata/kernels/cpu/pool_topo.hpp - lightweight header-only CPU topology probe and non-fatal thread pinning
// for callers (such as InkHybridEngine) that do not link strata_kernels_cpu.
#pragma once

#include "strata/kernels/cpu/pool_affinity_linux.hpp"
#include "strata/kernels/cpu/pool_affinity_win.hpp"
#include "strata/kernels/cpu/pool_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::kernels::cpu {

struct HostCpuTopology {
    PoolPlanInput plan_input;
    std::vector<HybridCoreDesc> cores;
    HybridOrderResult order;
    std::vector<LogicalCpuInfo> layout;
    bool is_hybrid = false;
    int non_lpe_cores = 0;   ///< physical cores on the host package with !is_lowpower
};

namespace topo_detail {

inline long read_long_file(const std::string& path) {
    long v = -1;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}

inline bool read_cpulist_file(const std::string& path, std::vector<int>& out) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char text[1024] = {};
    const size_t n = std::fread(text, 1, sizeof(text) - 1, f);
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

}  // namespace topo_detail

/// Probes Linux sysfs CPU topology and Intel hybrid PMU lists (`cpu_core`, `cpu_atom`, `cpu_lowpower`) under
/// `sysfs_root` (default `/sys`) for the given `allowed_cpus`, populating `PoolPlanInput`, `HybridCoreDesc`,
/// `HybridOrderResult`, and `LogicalCpuInfo` layout. Portable C++17: testable on any OS with synthetic fixtures.
inline HostCpuTopology probe_linux_cpu_topology(const std::string& sysfs_root,
                                                const std::vector<int>& allowed_cpus,
                                                PoolAffinity affinity = PoolAffinity::All) {
    HostCpuTopology topo;
    topo.plan_input.logical = static_cast<int>(allowed_cpus.size());
    topo.plan_input.affinity = affinity;
    if (allowed_cpus.empty()) return topo;

    struct CoreEntry {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
    };
    std::vector<CoreEntry> all_cpus;
    all_cpus.reserve(allowed_cpus.size());
    long max_cap = 0;
    bool any_topo_known = false;

    for (int cpu : allowed_cpus) {
        CoreEntry ce;
        ce.cpu = cpu;
        const std::string base = sysfs_root + "/devices/system/cpu/cpu" + std::to_string(cpu);
        ce.pkg = topo_detail::read_long_file(base + "/topology/physical_package_id");
        ce.core = topo_detail::read_long_file(base + "/topology/core_id");
        ce.cap = topo_detail::read_long_file(base + "/cpu_capacity");
        if (ce.cap > 0) max_cap = (std::max)(max_cap, ce.cap);
        if (ce.pkg >= 0 && ce.core >= 0) any_topo_known = true;
        all_cpus.push_back(ce);
    }

    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    const bool pmu = topo_detail::read_cpulist_file(sysfs_root + "/devices/cpu_core/cpus", pmu_core) &&
                     topo_detail::read_cpulist_file(sysfs_root + "/devices/cpu_atom/cpus", pmu_atom);
    topo_detail::read_cpulist_file(sysfs_root + "/devices/cpu_lowpower/cpus", pmu_lowpower);

    auto is_e = [&](const CoreEntry& ce) {
        return hybrid_cpu_is_efficiency(ce.cpu, ce.cap, max_cap, pmu, pmu_core, pmu_atom, pmu_lowpower);
    };

    bool any_e = false, any_p = false;
    long max_e_cap = 0;
    for (const auto& ce : all_cpus) {
        if (is_e(ce)) {
            any_e = true;
            if (ce.cap > 0) max_e_cap = (std::max)(max_e_cap, ce.cap);
        } else {
            any_p = true;
        }
    }
    topo.is_hybrid = any_e && any_p;

    struct PhysCore {
        long pkg = -1;
        long core_id = -1;
        long seq_id = -1;
        HybridCoreDesc desc;
    };
    std::vector<PhysCore> phys;
    phys.reserve(all_cpus.size());

    for (const auto& ce : all_cpus) {
        const bool eff = topo.is_hybrid ? is_e(ce) : false;
        const bool lp = eff && hybrid_cpu_is_lowpower(ce.cpu, ce.cap, max_e_cap, pmu_lowpower);

        long seq_id = -1;
        if (ce.pkg >= 0 && ce.core >= 0) {
            auto it = std::find_if(phys.begin(), phys.end(), [&](const PhysCore& p) {
                return p.pkg == ce.pkg && p.core_id == ce.core;
            });
            if (it != phys.end()) {
                it->desc.lps.push_back(ce.cpu);
                if (ce.cap > it->desc.perf) it->desc.perf = ce.cap;
                seq_id = it->seq_id;
                topo.layout.push_back(LogicalCpuInfo{ce.cpu, seq_id});
                continue;
            }
            seq_id = static_cast<long>(phys.size());
        }

        PhysCore pc;
        pc.pkg = ce.pkg;
        pc.core_id = ce.core;
        pc.seq_id = seq_id;
        pc.desc.lps.push_back(ce.cpu);
        pc.desc.perf = ce.cap;
        pc.desc.is_efficiency = eff;
        pc.desc.is_lowpower = lp;
        phys.push_back(std::move(pc));
        topo.layout.push_back(LogicalCpuInfo{ce.cpu, seq_id});
    }

    topo.cores.reserve(phys.size());
    for (const auto& pc : phys) topo.cores.push_back(pc.desc);
    topo.order = order_hybrid_cores(topo.cores, /*skip_first=*/true, affinity);

    // Determine host package from order.host_core so cores_per_package puts the host package first.
    long host_pkg = -1;
    if (topo.order.host_core >= 0) {
        for (const auto& pc : phys) {
            if (!pc.desc.lps.empty() && pc.desc.lps[0] == topo.order.host_core) {
                host_pkg = pc.pkg;
                break;
            }
        }
    }

    if (any_topo_known) {
        std::vector<std::pair<long, int>> pkg_counts;
        for (const auto& pc : phys) {
            if (pc.pkg < 0 || pc.core_id < 0) continue;
            auto it = std::find_if(pkg_counts.begin(), pkg_counts.end(),
                                   [&](const auto& kv) { return kv.first == pc.pkg; });
            if (it != pkg_counts.end()) {
                ++it->second;
            } else {
                pkg_counts.emplace_back(pc.pkg, 1);
            }
        }
        if (host_pkg >= 0) {
            auto it = std::find_if(pkg_counts.begin(), pkg_counts.end(),
                                   [&](const auto& kv) { return kv.first == host_pkg; });
            if (it != pkg_counts.end() && it != pkg_counts.begin()) {
                std::iter_swap(pkg_counts.begin(), it);
            }
        }
        for (const auto& kv : pkg_counts) topo.plan_input.cores_per_package.push_back(kv.second);
    }

    int non_lpe = 0;
    for (const auto& pc : phys) {
        if (any_topo_known && host_pkg >= 0 && pc.pkg >= 0 && pc.pkg != host_pkg) continue;
        if (!pc.desc.is_lowpower) ++non_lpe;
        if (topo.is_hybrid) {
            if (pc.desc.is_efficiency) {
                ++topo.plan_input.e_cores;
                if (pc.desc.is_lowpower) ++topo.plan_input.lp_e_cores;
            } else {
                ++topo.plan_input.p_cores;
            }
        }
    }
    topo.non_lpe_cores = non_lpe;
    return topo;
}

/// Detects the current host CPU topology (Linux sysfs + Intel hybrid PMU, Windows RelationProcessorCore, or fallback).
inline HostCpuTopology detect_host_cpu_topology(PoolAffinity affinity = PoolAffinity::All) {
#if defined(__linux__)
    std::vector<int> allowed;
    std::vector<unsigned long> mask;
    if (detail::get_thread_affinity(mask, &allowed) != 0 || allowed.empty()) {
        allowed.clear();
        const unsigned hc = (std::max)(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < hc; ++i) allowed.push_back(static_cast<int>(i));
    }
    return probe_linux_cpu_topology("/sys", allowed, affinity);
#elif defined(_WIN32)
    HostCpuTopology topo;
    topo.plan_input.affinity = affinity;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        topo.plan_input.logical = n > 0 ? static_cast<int>(n) : (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()));
        const WORD groups = GetActiveProcessorGroupCount();
        for (WORD group = 0; group < groups; ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            if (count == 0 || count == static_cast<DWORD>(-1) || count > 64) continue;
            for (DWORD i = 0; i < count; ++i) {
                const int lp = static_cast<int>(group) * 64 + static_cast<int>(i);
                topo.layout.push_back(LogicalCpuInfo{lp, -1});
                topo.order.worker_cores.push_back(lp);
            }
        }
        if (!topo.order.worker_cores.empty()) {
            topo.order.host_core = topo.order.worker_cores.front();
            topo.order.worker_cores.erase(topo.order.worker_cores.begin());
        }
        topo.non_lpe_cores = topo.plan_input.logical;
        return topo;
    }

    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                                          &len)) {
        const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        topo.plan_input.logical = n > 0 ? static_cast<int>(n) : (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()));
        topo.non_lpe_cores = topo.plan_input.logical;
        return topo;
    }

    struct WinCore {
        uint8_t efficiency = 0;
        std::vector<int> lps;
    };
    std::vector<WinCore> descs;
    const char* p = buf.data();
    const char* end = p + len;
    int logical = 0;
    while (p < end) {
        const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(p);
        if (e->Relationship == RelationProcessorCore) {
            WinCore wc;
            wc.efficiency = e->Processor.EfficiencyClass;
            for (WORD g = 0; g < e->Processor.GroupCount; ++g) {
                const GROUP_AFFINITY& ga = e->Processor.GroupMask[g];
                for (int bit = 0; bit < 64; ++bit) {
                    if (ga.Mask & (KAFFINITY(1) << bit)) {
                        wc.lps.push_back(static_cast<int>(ga.Group) * 64 + bit);
                        ++logical;
                    }
                }
            }
            if (!wc.lps.empty()) descs.push_back(std::move(wc));
        }
        p += e->Size;
    }

    topo.plan_input.logical = logical > 0 ? logical : (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (descs.empty()) {
        topo.non_lpe_cores = topo.plan_input.logical;
        return topo;
    }

    uint8_t min_eff = 255, max_eff = 0;
    for (const auto& c : descs) {
        min_eff = (std::min)(min_eff, c.efficiency);
        max_eff = (std::max)(max_eff, c.efficiency);
    }
    topo.is_hybrid = (max_eff > min_eff);

    uint8_t max_e_eff = 0;
    if (topo.is_hybrid) {
        for (const auto& c : descs) {
            if (c.efficiency < max_eff) max_e_eff = (std::max)(max_e_eff, c.efficiency);
        }
    }

    topo.cores.reserve(descs.size());
    for (size_t idx = 0; idx < descs.size(); ++idx) {
        const auto& c = descs[idx];
        HybridCoreDesc hc;
        hc.lps = c.lps;
        hc.perf = static_cast<long>(c.efficiency);
        hc.is_efficiency = topo.is_hybrid && (c.efficiency < max_eff);
        hc.is_lowpower = hc.is_efficiency && (max_e_eff > min_eff) && (c.efficiency < max_e_eff);
        for (int lp : c.lps) topo.layout.push_back(LogicalCpuInfo{lp, static_cast<long>(idx)});
        if (!hc.is_lowpower) ++topo.non_lpe_cores;
        if (topo.is_hybrid) {
            if (hc.is_efficiency) {
                ++topo.plan_input.e_cores;
                if (hc.is_lowpower) ++topo.plan_input.lp_e_cores;
            } else {
                ++topo.plan_input.p_cores;
            }
        }
        topo.cores.push_back(std::move(hc));
    }
    topo.plan_input.cores_per_package.push_back(static_cast<int>(descs.size()));
    topo.order = order_hybrid_cores(topo.cores, /*skip_first=*/true, affinity);
    return topo;
#else
    HostCpuTopology topo;
    topo.plan_input.logical = (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()));
    topo.plan_input.affinity = affinity;
    topo.non_lpe_cores = topo.plan_input.logical;
    return topo;
#endif
}

/// Non-fatal thread pinning helper: pins the calling thread to `core` on Linux and Windows.
/// Failures (e.g. restricted container sandboxes) are ignored so execution continues unpinned.
inline bool pin_current_thread_best_effort(int core, [[maybe_unused]] int worker = -1) noexcept {
    if (core < 0) return false;
#if defined(_WIN32)
    return detail::set_thread_group_affinity(core, worker);
#elif defined(__linux__) || defined(__APPLE__)
    return detail::pin_thread_to_cpu(core) == 0;
#else
    return false;
#endif
}

}  // namespace strata::kernels::cpu
