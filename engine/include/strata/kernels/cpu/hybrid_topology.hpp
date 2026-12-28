// SPDX-License-Identifier: MIT
// include/strata/kernels/cpu/hybrid_topology.hpp - Shared OS-level hybrid CPU core probing (P-cores, standard E-cores,
// LP-E cores), L3-domain-aware worker pinning, and Hy4-Flash default thread planning.
// Header-only so both strata_kernels_cpu (pool.cpp) and standalone hy4flash builds (hy4_cpu_experts.cpp) consume one
// single hybrid classification and topology implementation.
#pragma once

#include "strata/kernels/cpu/pool_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::kernels::cpu {

/// Lossless logical processor target (supports Windows processor groups > 64 logical processors).
struct CpuTarget {
    uint16_t group = 0;
    int cpu = 0;
};

/// One probed physical core with its logical processors (primary first, SMT siblings after), L3 domain, and hybrid tier.
struct ProbedCore {
    std::vector<int> lps;                ///< Encoded LP IDs: Linux cpu id, Windows group * 64 + bit
    std::vector<CpuTarget> targets;      ///< Lossless (group, cpu_in_group) targets
    int package_id = -1;
    long core_id = -1;
    size_t l3_domain = 0;
    long perf = 0;                       ///< Linux cpu_capacity or Windows EfficiencyClass
    bool is_efficiency = false;
    bool is_lowpower = false;
};

/// Result of OS-level (or synthetic fixture) hybrid topology probing.
struct ProbedHybridTopology {
    bool is_hybrid = false;
    bool layout_known = true;
    int p_cores = 0;
    int p_threads = 0;
    int e_cores = 0;
    int lp_e_cores = 0;
    int total_logical = 0;
    std::vector<int> cores_per_package;
    std::vector<ProbedCore> cores;
};

/// Raw Windows core entry from RelationProcessorCore (pure struct for cross-platform unit testing).
struct WinCoreRaw {
    uint8_t efficiency = 0;
    bool has_smt = false;
    size_t l3_domain = 0;
    int package_id = 0;
    std::vector<CpuTarget> targets;
};

namespace hybrid_topo_detail {

inline bool read_cpulist_file(const std::string& path, std::vector<int>& out) {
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

inline long read_long_file(const std::string& path) {
    long v = -1;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}

inline bool read_line_file(const std::string& path, std::string& out) {
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[256] = {0};
        const bool ok = (std::fgets(buf, sizeof buf, f) != nullptr);
        std::fclose(f);
        if (ok) {
            out = buf;
            while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
            return !out.empty();
        }
    }
    return false;
}

inline std::vector<int> compute_cores_per_package(const std::vector<ProbedCore>& cores) {
    std::vector<std::pair<int, int>> pkg_counts;
    for (const auto& c : cores) {
        if (c.lps.empty()) continue;
        const int pkg = c.package_id >= 0 ? c.package_id : 0;
        auto it = std::find_if(pkg_counts.begin(), pkg_counts.end(),
                               [pkg](const std::pair<int, int>& kv) { return kv.first == pkg; });
        if (it != pkg_counts.end()) {
            ++it->second;
        } else {
            pkg_counts.emplace_back(pkg, 1);
        }
    }
    std::vector<int> out;
    out.reserve(pkg_counts.size());
    for (const auto& kv : pkg_counts) out.push_back(kv.second);
    return out;
}

}  // namespace hybrid_topo_detail

/// Pure Windows EfficiencyClass classification shared by pool.cpp, hy4_cpu_experts.cpp, and unit tests.
inline ProbedHybridTopology classify_windows_hybrid_cores(const std::vector<WinCoreRaw>& raw_cores) {
    ProbedHybridTopology topo;
    if (raw_cores.empty()) {
        topo.layout_known = false;
        return topo;
    }

    uint8_t min_eff = 255, max_eff = 0;
    for (const auto& c : raw_cores) {
        if (c.targets.empty()) continue;
        min_eff = (std::min)(min_eff, c.efficiency);
        max_eff = (std::max)(max_eff, c.efficiency);
    }
    topo.is_hybrid = (max_eff > min_eff);

    uint8_t max_e_eff = 0;
    if (topo.is_hybrid) {
        for (const auto& c : raw_cores) {
            if (!c.targets.empty() && c.efficiency < max_eff) {
                max_e_eff = (std::max)(max_e_eff, c.efficiency);
            }
        }
    }

    topo.cores.reserve(raw_cores.size());
    long next_core_id = 0;
    for (const auto& c : raw_cores) {
        if (c.targets.empty()) continue;
        ProbedCore pc;
        pc.targets = c.targets;
        pc.lps.reserve(c.targets.size());
        for (const auto& t : c.targets) {
            pc.lps.push_back(static_cast<int>(t.group) * 64 + t.cpu);
        }
        pc.package_id = c.package_id;
        pc.core_id = next_core_id++;
        pc.l3_domain = c.l3_domain;
        pc.perf = static_cast<long>(c.efficiency);
        if (topo.is_hybrid) {
            pc.is_efficiency = (c.efficiency < max_eff);
            pc.is_lowpower = pc.is_efficiency && (max_e_eff > min_eff) && (c.efficiency < max_e_eff);
            if (!pc.is_efficiency) {
                topo.p_cores++;
                topo.p_threads += static_cast<int>(pc.lps.size());
            } else {
                topo.e_cores++;
                if (pc.is_lowpower) topo.lp_e_cores++;
            }
        } else {
            topo.p_cores++;
            topo.p_threads += static_cast<int>(pc.lps.size());
        }
        topo.total_logical += static_cast<int>(pc.lps.size());
        topo.cores.push_back(std::move(pc));
    }

    topo.cores_per_package = hybrid_topo_detail::compute_cores_per_package(topo.cores);
    return topo;
}

#if defined(_WIN32)
/// Probes Windows physical cores, EfficiencyClass, and optional L3 cache domains with full >64 LP multi-group support.
inline ProbedHybridTopology probe_windows_hybrid_topology(bool probe_l3_domains = false) {
    auto get_ex = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t>& buf) -> bool {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(rel, nullptr, &len);
        if (len == 0) return false;
        buf.resize(len);
        return GetLogicalProcessorInformationEx(
                   rel, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len) != FALSE;
    };

    struct L3Dom {
        uint16_t group;
        KAFFINITY mask;
    };
    std::vector<L3Dom> l3_doms;
    std::vector<uint8_t> cbuf;
    if (probe_l3_domains && get_ex(RelationCache, cbuf)) {
        size_t off = 0;
        while (off < cbuf.size()) {
            const auto* ex = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(cbuf.data() + off);
            if (ex->Size == 0) break;
            if (ex->Relationship == RelationCache && ex->Cache.Level == 3) {
                l3_doms.push_back({ex->Cache.GroupMask.Group, ex->Cache.GroupMask.Mask});
            }
            off += ex->Size;
        }
    }

    std::vector<uint8_t> pbuf;
    if (!get_ex(RelationProcessorCore, pbuf)) {
        ProbedHybridTopology fallback;
        fallback.layout_known = false;
        const WORD groups = GetActiveProcessorGroupCount();
        for (WORD group = 0; group < groups; ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            if (count == 0 || count == static_cast<DWORD>(-1) || count > 64) continue;
            for (DWORD i = 0; i < count; ++i) {
                ProbedCore pc;
                pc.targets.push_back({group, static_cast<int>(i)});
                pc.lps.push_back(static_cast<int>(group) * 64 + static_cast<int>(i));
                pc.package_id = 0;
                pc.core_id = static_cast<long>(fallback.cores.size());
                fallback.total_logical++;
                fallback.cores.push_back(std::move(pc));
            }
        }
        return fallback;
    }

    std::vector<WinCoreRaw> raw;
    size_t off = 0;
    while (off < pbuf.size()) {
        const auto* ex = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(pbuf.data() + off);
        if (ex->Size == 0) break;
        if (ex->Relationship == RelationProcessorCore) {
            WinCoreRaw cd;
            cd.efficiency = ex->Processor.EfficiencyClass;
            cd.has_smt = (ex->Processor.Flags & LTP_PC_SMT) != 0;
            const uint16_t gc = (std::max)(static_cast<uint16_t>(1), ex->Processor.GroupCount);
            bool matched_l3 = false;
            for (uint16_t gi = 0; gi < gc; ++gi) {
                const GROUP_AFFINITY& gm = ex->Processor.GroupMask[gi];
                if (!matched_l3 && !l3_doms.empty()) {
                    for (size_t k = 0; k < l3_doms.size(); ++k) {
                        if (l3_doms[k].group == gm.Group && (l3_doms[k].mask & gm.Mask) != 0) {
                            cd.l3_domain = k;
                            matched_l3 = true;
                            break;
                        }
                    }
                }
                for (int b = 0; b < static_cast<int>(8 * sizeof(KAFFINITY)); ++b) {
                    if ((gm.Mask >> b) & 1ULL) {
                        cd.targets.push_back({gm.Group, b});
                    }
                }
            }
            if (!cd.targets.empty()) raw.push_back(std::move(cd));
        }
        off += ex->Size;
    }
    return classify_windows_hybrid_cores(raw);
}
#endif

/// Probes Linux sysfs hybrid topology (PMU cpu_core/cpu_atom/cpu_lowpower lists + cpu_capacity + package/core +
/// optional L3 cache domains) under `sysfs_root` (e.g. "/sys" or a synthetic test fixture directory).
inline ProbedHybridTopology probe_linux_hybrid_topology(const std::string& sysfs_root,
                                                        const std::vector<int>& allowed_cpus,
                                                        bool probe_l3_domains = false) {
    using namespace hybrid_topo_detail;
    ProbedHybridTopology topo;
    topo.total_logical = static_cast<int>(allowed_cpus.size());
    if (allowed_cpus.empty()) {
        topo.layout_known = false;
        return topo;
    }

    struct CoreLinux {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
        size_t l3_domain = 0;
        bool is_sibling = false;
    };

    std::unordered_map<std::string, size_t> dom_id;
    auto domain_of = [&](int cpu) -> size_t {
        if (!probe_l3_domains) return 0;
        std::string key = "0";
        const std::string l3_path =
            sysfs_root + "/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/shared_cpu_list";
        if (!read_line_file(l3_path, key)) {
            const std::string pkg_path =
                sysfs_root + "/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id";
            read_line_file(pkg_path, key);
        }
        auto it = dom_id.find(key);
        if (it != dom_id.end()) return it->second;
        const size_t id = dom_id.size();
        dom_id[key] = id;
        return id;
    };

    std::vector<CoreLinux> all_cpus;
    all_cpus.reserve(allowed_cpus.size());
    std::vector<std::pair<long, long>> seen_phys;
    long max_cap = 0;

    for (int cpu : allowed_cpus) {
        CoreLinux cl;
        cl.cpu = cpu;
        const std::string base = sysfs_root + "/devices/system/cpu/cpu" + std::to_string(cpu);
        cl.pkg = read_long_file(base + "/topology/physical_package_id");
        cl.core = read_long_file(base + "/topology/core_id");
        cl.cap = read_long_file(base + "/cpu_capacity");
        cl.l3_domain = domain_of(cpu);
        if (cl.cap > 0) max_cap = (std::max)(max_cap, cl.cap);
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

    topo.layout_known = !seen_phys.empty();

    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    const bool pmu = read_cpulist_file(sysfs_root + "/devices/cpu_core/cpus", pmu_core) &&
                     read_cpulist_file(sysfs_root + "/devices/cpu_atom/cpus", pmu_atom);
    read_cpulist_file(sysfs_root + "/devices/cpu_lowpower/cpus", pmu_lowpower);

    auto is_e = [&](const CoreLinux& cl) {
        return hybrid_cpu_is_efficiency(cl.cpu, cl.cap, max_cap, pmu, pmu_core, pmu_atom, pmu_lowpower);
    };

    bool any_e = false, any_p = false;
    for (const auto& cl : all_cpus) (is_e(cl) ? any_e : any_p) = true;
    topo.is_hybrid = any_e && any_p;

    long max_e_cap = 0;
    if (topo.is_hybrid) {
        for (const auto& cl : all_cpus) {
            if (!is_e(cl)) {
                if (!cl.is_sibling) topo.p_cores++;
                topo.p_threads++;
            } else {
                if (!cl.is_sibling) topo.e_cores++;
                if (cl.cap > 0) max_e_cap = (std::max)(max_e_cap, cl.cap);
            }
        }
    } else {
        topo.p_cores = static_cast<int>(seen_phys.size());
        topo.p_threads = static_cast<int>(all_cpus.size());
    }

    std::vector<std::pair<long, long>> core_keys;
    for (const auto& cl : all_cpus) {
        const bool eff = topo.is_hybrid && is_e(cl);
        const bool lp = eff && hybrid_cpu_is_lowpower(cl.cpu, cl.cap, max_e_cap, pmu_lowpower);
        if (cl.pkg >= 0 && cl.core >= 0) {
            const std::pair<long, long> key{cl.pkg, cl.core};
            auto it = std::find(core_keys.begin(), core_keys.end(), key);
            if (it != core_keys.end()) {
                auto& pc = topo.cores[static_cast<size_t>(it - core_keys.begin())];
                pc.lps.push_back(cl.cpu);
                pc.targets.push_back({0, cl.cpu});
                if (cl.cap > pc.perf) pc.perf = cl.cap;
                continue;
            }
            core_keys.push_back(key);
        } else {
            core_keys.emplace_back(-1, -1);
        }
        ProbedCore pc;
        pc.lps.push_back(cl.cpu);
        pc.targets.push_back({0, cl.cpu});
        pc.package_id = static_cast<int>(cl.pkg);
        pc.core_id = cl.core;
        pc.l3_domain = cl.l3_domain;
        pc.perf = cl.cap;
        pc.is_efficiency = eff;
        pc.is_lowpower = lp;
        if (lp) topo.lp_e_cores++;
        topo.cores.push_back(std::move(pc));
    }

    if (topo.layout_known) {
        topo.cores_per_package = compute_cores_per_package(topo.cores);
    }
    return topo;
}

/// Builds a physical-core-first worker pin list from probed cores:
/// - Reserves the highest-perf P-core (or first core if homogeneous) for the host thread (excluding its SMT siblings).
/// - Sorts remaining cores into P-core, standard E-core, and LP-E tiers (descending `perf` within each tier).
/// - Within each tier, spreads primaries round-robin across L3 cache domains (or linearly when `linear` is true),
///   followed by SMT siblings in the same tier and domain order.
/// - Returns empty when no cores exist or `want > available_targets`.
inline std::vector<CpuTarget> build_hybrid_pin_list(const std::vector<ProbedCore>& cores, int want, bool linear) {
    std::vector<ProbedCore> valid;
    valid.reserve(cores.size());
    for (const auto& c : cores) {
        if (!c.targets.empty()) valid.push_back(c);
    }
    if (valid.empty()) return {};

    // Identify the reserved host P-core: highest-perf P-core (first core in tier order, matching order_hybrid_cores).
    size_t host_idx = 0;
    for (size_t i = 1; i < valid.size(); ++i) {
        const auto& best = valid[host_idx];
        const auto& cur = valid[i];
        if (cur.is_efficiency != best.is_efficiency) {
            if (!cur.is_efficiency) host_idx = i;
        } else if (cur.is_lowpower != best.is_lowpower) {
            if (!cur.is_lowpower) host_idx = i;
        } else if (cur.perf > best.perf) {
            host_idx = i;
        }
    }

    std::vector<ProbedCore> tiers[3];  // 0 = P-cores, 1 = standard E-cores, 2 = LP-E cores
    for (size_t i = 0; i < valid.size(); ++i) {
        if (i == host_idx) continue;  // Reserve host physical core (primary + SMT siblings)
        const auto& c = valid[i];
        const int t = !c.is_efficiency ? 0 : (c.is_lowpower ? 2 : 1);
        tiers[t].push_back(c);
    }

    auto spread_tier = [&](const std::vector<ProbedCore>& tier, bool primaries, std::vector<CpuTarget>& out) {
        if (tier.empty()) return;
        std::vector<ProbedCore> ordered = tier;
        std::stable_sort(ordered.begin(), ordered.end(),
                         [](const ProbedCore& a, const ProbedCore& b) { return a.perf > b.perf; });

        if (linear) {
            for (const auto& c : ordered) {
                if (primaries) {
                    out.push_back(c.targets[0]);
                } else {
                    for (size_t s = 1; s < c.targets.size(); ++s) out.push_back(c.targets[s]);
                }
            }
            return;
        }

        // Group by L3 domain in first-seen order and round-robin across domains.
        std::vector<size_t> dom_ids;
        std::vector<std::vector<CpuTarget>> buckets;
        for (const auto& c : ordered) {
            size_t b = 0;
            auto it = std::find(dom_ids.begin(), dom_ids.end(), c.l3_domain);
            if (it == dom_ids.end()) {
                b = dom_ids.size();
                dom_ids.push_back(c.l3_domain);
                buckets.emplace_back();
            } else {
                b = static_cast<size_t>(it - dom_ids.begin());
            }
            if (primaries) {
                buckets[b].push_back(c.targets[0]);
            } else {
                for (size_t s = 1; s < c.targets.size(); ++s) buckets[b].push_back(c.targets[s]);
            }
        }

        size_t max_len = 0;
        for (const auto& v : buckets) max_len = (std::max)(max_len, v.size());
        for (size_t r = 0; r < max_len; ++r) {
            for (const auto& v : buckets) {
                if (r < v.size()) out.push_back(v[r]);
            }
        }
    };

    std::vector<CpuTarget> all;
    for (int t = 0; t < 3; ++t) spread_tier(tiers[t], /*primaries=*/true, all);
    for (int t = 0; t < 3; ++t) spread_tier(tiers[t], /*primaries=*/false, all);

    if (all.empty() || want > static_cast<int>(all.size())) return {};
    return all;
}

/// Plans the default Hy4-Flash CPU expert worker count using pool_plan.hpp's shared rules while keeping
/// Hy4-Flash's high-core-count headroom (>= 28 cores: -6, >= 20 cores: -2), cgroup CPU quota headroom (floor(cg) - 2),
/// and strict avoidance of LP-E cores by default.
inline int plan_hy4_default_threads(const ProbedHybridTopology& topo, int host_cpus, double cgroup_cpu_quota) {
    PoolPlanInput in;
    in.logical = host_cpus > 0 ? host_cpus : topo.total_logical;
    in.cores_per_package = topo.cores_per_package;
    in.span_packages = true;  // Hy4-Flash spans all CCDs/sockets round-robin
    in.affinity = PoolAffinity::All;
    if (topo.is_hybrid) {
        in.p_cores = topo.p_cores;
        in.e_cores = topo.e_cores;
        in.lp_e_cores = topo.lp_e_cores;
    }

    const PoolPlan plan = plan_pool_workers(in);
    int workers = plan.workers;

    // Never size default workers into L3-less LP-E cores on hybrid CPUs (e.g. 4P+0E+4LP-E or 6P+2E+2LP-E).
    if (topo.is_hybrid && topo.lp_e_cores > 0) {
        const int non_lp_phys = topo.p_cores + (std::max)(0, topo.e_cores - topo.lp_e_cores);
        const int non_lp_workers = (std::max)(1, non_lp_phys - 1);
        workers = (std::min)(workers, non_lp_workers);
    }

    // Preserve Hy4-Flash's high-core-count headroom for GPU submission & DMA threads on Threadripper/EPYC.
    const int phys_cores = plan.cores > 0 ? plan.cores : (std::max)(1, in.logical / 2);
    if (phys_cores >= 28) {
        workers = (std::min)(workers, phys_cores - 6);
    } else if (phys_cores >= 20) {
        workers = (std::min)(workers, phys_cores - 2);
    }

    // Preserve Hy4-Flash's cgroup CPU quota headroom (~2 cores for CUDA/Engram when cgroup-constrained).
    if (cgroup_cpu_quota > 0.0 && cgroup_cpu_quota < static_cast<double>(in.logical)) {
        workers = (std::max)(1, (std::min)(workers, static_cast<int>(std::floor(cgroup_cpu_quota)) - 2));
    }

    return (std::max)(1, workers);
}

}  // namespace strata::kernels::cpu
