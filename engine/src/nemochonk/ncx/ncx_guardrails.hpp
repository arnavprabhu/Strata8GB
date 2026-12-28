// ncx_guardrails.hpp - Pure, CUDA-free host memory, WDDM VRAM reserve, tmax, and CPU topology guardrails for ncx.
// Reuses shared header-only Strata modules (cgroup_mem, low_vram_rules, pool_plan, cgroup_cpu, aux_cpus) without
// duplicating policy logic or introducing CUDA / link dependencies. Compatible with C++17 (nvcc/hipcc) and C++20.
#pragma once

#include "strata/core/low_vram_rules.hpp"
#include "strata/kernels/cpu/cgroup_cpu.hpp"
#include "strata/kernels/cpu/pool_plan.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/cgroup_mem.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace ncx {

// =================================================================================================
// 1. Host RAM & Linux cgroup v1/v2 memory ceiling
// =================================================================================================

struct HostAvailInfo {
    uint64_t avail_bytes = 0;         // effective available bytes (clamped by cgroup when limited)
    uint64_t mem_available_bytes = 0; // raw MemAvailable (Linux) or ullAvailPhys (Windows)
    uint64_t mem_total_bytes = 0;     // raw MemTotal (Linux) or ullTotalPhys (Windows)
    bool cgroup_limited = false;
    uint64_t cgroup_limit_bytes = strata::platform::cgroup_mem::kUnlimited;
    uint64_t cgroup_avail_bytes = strata::platform::cgroup_mem::kUnlimited;
};

/// Reads MemTotal / MemAvailable from `meminfo_path` and clamps against Linux cgroup v1/v2 memory limits.
/// Callable on any OS with synthetic fixture paths for unit testing.
inline HostAvailInfo probe_host_avail_from_paths(const std::string& meminfo_path,
                                                 const std::string& self_cgroup = "/proc/self/cgroup",
                                                 const std::string& cgroup_root = "/sys/fs/cgroup") {
    HostAvailInfo info;
    if (std::ifstream mi(meminfo_path); mi) {
        std::string key, unit;
        unsigned long long kb = 0;
        while (mi >> key >> kb >> unit) {
            if (key == "MemTotal:") info.mem_total_bytes = static_cast<uint64_t>(kb) * 1024ULL;
            else if (key == "MemAvailable:") info.mem_available_bytes = static_cast<uint64_t>(kb) * 1024ULL;
        }
    }
    const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(info.mem_total_bytes, self_cgroup, cgroup_root);
    info.cgroup_limited = cg.limited;
    info.cgroup_limit_bytes = cg.limit_bytes;
    info.cgroup_avail_bytes = cg.available_bytes;
    if (cg.limited) {
        if (info.mem_available_bytes > 0) {
            info.avail_bytes = (std::min)(info.mem_available_bytes, cg.available_bytes);
        } else {
            info.avail_bytes = cg.available_bytes;
        }
    } else {
        info.avail_bytes = info.mem_available_bytes;
    }
    return info;
}

/// Probes available host RAM on the current OS (clamped by Linux cgroup v1/v2 limits when active).
inline HostAvailInfo probe_host_avail() {
#if defined(_WIN32)
    HostAvailInfo info;
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        info.mem_available_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        info.mem_total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        info.avail_bytes = info.mem_available_bytes;
    }
    return info;
#else
    return probe_host_avail_from_paths("/proc/meminfo", "/proc/self/cgroup", "/sys/fs/cgroup");
#endif
}

/// Applies host availability and cgroup memory bounds to Linux UMA (integrated GPU) free/total memory queries.
inline void clamp_uma_mem_info(size_t& fb, size_t& tb, const HostAvailInfo& info) noexcept {
    if (info.cgroup_limited && info.cgroup_limit_bytes < static_cast<uint64_t>(tb)) {
        tb = static_cast<size_t>(info.cgroup_limit_bytes);
    }
    if (info.avail_bytes > 0) {
        const size_t av = static_cast<size_t>(info.avail_bytes);
        if (info.cgroup_limited) {
            fb = (std::min)(av, tb);
        } else if (av > fb) {
            fb = (std::min)(av, tb);
        }
    } else if (info.cgroup_limited) {
        fb = 0;
    }
    if (fb > tb) fb = tb;
}

// =================================================================================================
// 2. Pinned host pool & staging ring budgeting + step-down shrink fallbacks
// =================================================================================================

/// Determines the requested pinned staging ring depth (slabs), honoring NCX_NSTAGE and NCX_SSD_PAR.
inline int plan_stage_ring_depth(int default_nstage, int max_nstage,
                                 const char* nstage_env, const char* ssd_par_env) noexcept {
    const int hi = (std::max)(1, max_nstage);
    const int lo = (std::min)(16, hi);
    if (nstage_env != nullptr && nstage_env[0] != '\0') {
        const int v = std::atoi(nstage_env);
        return (std::max)(lo, (std::min)(hi, v));
    }
    if (ssd_par_env != nullptr && ssd_par_env[0] != '\0') {
        if (std::strcmp(ssd_par_env, "auto") == 0 || std::atoi(ssd_par_env) > 0) {
            return (std::min)(hi, 32);
        }
    }
    return (std::max)(1, (std::min)(hi, default_nstage));
}

/// Deducts `nstage * slot_bytes` for the pinned staging ring before sizing `tier.h_pin`.
inline uint64_t pin_budget_after_stage(uint64_t ram_budget_bytes, int nstage, size_t slot_bytes) noexcept {
    const uint64_t stage_bytes =
        (nstage > 0 && slot_bytes > 0) ? static_cast<uint64_t>(nstage) * static_cast<uint64_t>(slot_bytes) : 0ULL;
    return ram_budget_bytes > stage_bytes ? (ram_budget_bytes - stage_bytes) : 0ULL;
}

struct PinAllocResult {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    size_t count = 0;
    size_t requested_count = 0;
    uint64_t requested_bytes = 0;
    bool shrunk = false;
};

/// Allocates the pinned host expert slab pool with a step-down shrink fallback.
/// `slab_sizes` are the byte sizes of the planned pinned experts in descending priority order.
/// `alloc_fn(size_t bytes) -> void*` attempts to allocate `bytes` of pinned host memory (returning nullptr on failure).
/// Never aborts on failure: shrinks by ~25% per step down to 0 experts (gracefully falling back to SSD/mmap streaming).
template <typename AllocFn>
PinAllocResult alloc_pin_pool_with_shrink(const std::vector<uint64_t>& slab_sizes, AllocFn&& alloc_fn) {
    PinAllocResult res;
    res.requested_count = slab_sizes.size();
    if (slab_sizes.empty()) return res;

    std::vector<uint64_t> prefix(slab_sizes.size() + 1, 0ULL);
    for (size_t i = 0; i < slab_sizes.size(); ++i) prefix[i + 1] = prefix[i] + slab_sizes[i];
    res.requested_bytes = prefix.back();

    size_t count = slab_sizes.size();
    while (count > 0) {
        const uint64_t want = prefix[count];
        if (want == 0) {
            --count;
            continue;
        }
        void* p = alloc_fn(static_cast<size_t>(want));
        if (p != nullptr) {
            res.ptr = p;
            res.bytes = want;
            res.count = count;
            res.shrunk = (count < res.requested_count);
            return res;
        }
        size_t next_count = (count * 3) / 4;
        if (next_count >= count) next_count = count / 2;
        count = next_count;
    }
    res.shrunk = true;
    return res;
}

struct StageAllocResult {
    void* ptr = nullptr;
    int nstage = 0;
    int requested_nstage = 0;
    bool shrunk = false;
};

/// Allocates the pinned staging ring (`nstage * slot_bytes`) with a halving step-down fallback down to 1 slab.
template <typename AllocFn>
StageAllocResult alloc_stage_ring_with_shrink(int requested_nstage, size_t slot_bytes, AllocFn&& alloc_fn) {
    StageAllocResult res;
    res.requested_nstage = (std::max)(1, requested_nstage);
    if (slot_bytes == 0) return res;

    int cur = res.requested_nstage;
    while (cur >= 1) {
        void* p = alloc_fn(static_cast<size_t>(cur) * slot_bytes);
        if (p != nullptr) {
            res.ptr = p;
            res.nstage = cur;
            res.shrunk = (cur < res.requested_nstage);
            return res;
        }
        if (cur == 1) break;
        cur = (std::max)(1, cur / 2);
    }
    res.shrunk = true;
    return res;
}

// =================================================================================================
// 3. Effective VRAM cap, Windows WDDM reserve floor, and 8 GB default_tmax rules
// =================================================================================================

/// Effective VRAM budget in bytes: `min(physical_vram_bytes, vram_cap_gib * 2^30)` when a cap is set.
inline uint64_t effective_vram_bytes(uint64_t physical_vram_bytes, double vram_cap_gib) noexcept {
    if (vram_cap_gib <= 0.0) return physical_vram_bytes;
    const uint64_t cap_bytes = strata::platform::cgroup_mem::gib_to_bytes(vram_cap_gib);
    if (physical_vram_bytes == 0) return cap_bytes;
    return (std::min)(physical_vram_bytes, cap_bytes);
}

/// Computes the active VRAM reserve in GiB using `strata::core::is_wddm_discrete` and
/// `strata::core::wddm_effective_reserve_mib`, while preserving explicit overrides:
///   - `--vram-reserve-mib` (`cli_reserve_mib >= 0`, when `!vram_cap_active`)
///   - `NCX_RESERVE_GIB` (`env_reserve_gib`)
///   - `STRATA_WDDM_VRAM_FLOOR=0` (`wddm_floor_env`)
inline double effective_reserve_gib(double base_reserve_gib,
                                    uint64_t total_vram_bytes,
                                    bool windows,
                                    bool integrated,
                                    bool tcc_driver,
                                    bool vision,
                                    double cli_reserve_mib,
                                    const char* env_reserve_gib,
                                    const char* wddm_floor_env,
                                    bool vram_cap_active = false) noexcept {
    double cur_gib = base_reserve_gib;
    const bool has_env = (env_reserve_gib != nullptr && env_reserve_gib[0] != '\0');
    const bool has_cli = (cli_reserve_mib >= 0.0);
    if (has_env) cur_gib = std::atof(env_reserve_gib);
    if (has_cli && !vram_cap_active) cur_gib = cli_reserve_mib / 1024.0;

    const bool reserve_given = has_env || has_cli;
    const bool wddm = strata::core::is_wddm_discrete(windows, integrated, tcc_driver);
    const int cur_mib = static_cast<int>(std::llround(cur_gib * 1024.0));
    const int eff_mib = strata::core::wddm_effective_reserve_mib(
        wddm, reserve_given, vision, cur_mib, total_vram_bytes, wddm_floor_env);
    if (eff_mib != cur_mib) return static_cast<double>(eff_mib) / 1024.0;
    return cur_gib;
}

/// CUDA-free arch class tag matching `ncx::ArchClass` values relevant to VRAM-based `default_tmax` rules.
enum class VramRuleArch : int { OTHER = 0, BW_SMALL = 2, ADA = 3, AMPERE = 4 };

/// Pure `arch_vram_rules` implementation: caps `default_tmax` to 512 on <= 8.5 GiB BW_SMALL, ADA, and AMPERE GPUs.
inline void apply_vram_tmax_rule(VramRuleArch arch, uint64_t eff_vram_bytes, int& default_tmax) noexcept {
    const double gib = static_cast<double>(eff_vram_bytes) / 1073741824.0;
    switch (arch) {
        case VramRuleArch::BW_SMALL:
            if (gib <= 8.5) default_tmax = 512;
            else if (gib <= 12.5) default_tmax = 1024;
            break;
        case VramRuleArch::ADA:
            if (gib >= 22.0) default_tmax = 4096;
            else if (gib <= 8.5) default_tmax = 512;
            else if (gib <= 12.5) default_tmax = 1024;
            break;
        case VramRuleArch::AMPERE:
            if (gib <= 8.5) default_tmax = 512;
            break;
        default:
            break;
    }
}

/// Resolves startup `tmax` given CLI `--tmax`, `NCX_TMAX`, class default, and effective VRAM budget.
inline int resolve_startup_tmax(int cli_tmax, const char* env_tmax,
                                VramRuleArch arch, int class_default_tmax,
                                uint64_t physical_vram_bytes, double vram_cap_gib) noexcept {
    if (cli_tmax > 0) return cli_tmax;
    if (env_tmax != nullptr && env_tmax[0] != '\0') {
        const int v = std::atoi(env_tmax);
        if (v > 0) return v;
    }
    int tmax = class_default_tmax;
    const uint64_t eff = effective_vram_bytes(physical_vram_bytes, vram_cap_gib);
    apply_vram_tmax_rule(arch, eff, tmax);
    if (eff > 0 && eff < (static_cast<uint64_t>(10) << 30)) {
        tmax = (std::min)(tmax, 512);
    }
    return tmax;
}

// =================================================================================================
// 4. CPU topology probing, cgroup CPU quota, worker planning, and thread pinning
// =================================================================================================

struct CpuTopologyPlan {
    int logical_cpus = 0;
    int physical_cores = 0;
    int p_cores = 0;
    int e_cores = 0;
    int lp_e_cores = 0;
    bool is_hybrid = false;
    bool layout_known = false;
    double cpu_quota = 0.0;
    int host_core = -1;
    int host_sibling = -1;
    std::vector<int> worker_cores; // ordered: non-host P-cores, standard E-cores, LP-E cores
    strata::kernels::cpu::PoolPlan pool_plan;
};

/// Pure topology planner delegating to `strata::kernels::cpu::order_hybrid_cores` and `plan_pool_workers`.
inline CpuTopologyPlan plan_ncx_cpu_topology(const std::vector<strata::kernels::cpu::HybridCoreDesc>& cores,
                                             const std::vector<int>& cores_per_package,
                                             int logical_cpus,
                                             double cpu_quota,
                                             bool is_hybrid) {
    CpuTopologyPlan out;
    out.logical_cpus = (std::max)(1, logical_cpus);
    out.cpu_quota = cpu_quota > 0.0 ? cpu_quota : 0.0;
    out.is_hybrid = is_hybrid;
    out.layout_known = !cores.empty() && !cores_per_package.empty();

    for (const auto& c : cores) {
        if (c.lps.empty()) continue;
        ++out.physical_cores;
        if (is_hybrid) {
            if (!c.is_efficiency) ++out.p_cores;
            else {
                ++out.e_cores;
                if (c.is_lowpower) ++out.lp_e_cores;
            }
        } else {
            ++out.p_cores;
        }
    }

    if (!cores.empty()) {
        const auto ordered = strata::kernels::cpu::order_hybrid_cores(
            cores, /*skip_first=*/true, strata::kernels::cpu::PoolAffinity::All);
        out.host_core = ordered.host_core;
        out.host_sibling = ordered.host_sibling;
        out.worker_cores = ordered.worker_cores;
    }

    strata::kernels::cpu::PoolPlanInput in;
    in.logical = out.logical_cpus;
    in.cores_per_package = cores_per_package;
    in.cpu_quota = out.cpu_quota;
    if (is_hybrid) {
        in.p_cores = out.p_cores;
        in.e_cores = out.e_cores;
        in.lp_e_cores = out.lp_e_cores;
    }
    in.affinity = strata::kernels::cpu::PoolAffinity::All;
    out.pool_plan = strata::kernels::cpu::plan_pool_workers(in);
    return out;
}

/// Probes host CPU topology (physical cores, hybrid P/E/LP-E classes, Linux cgroup CPU quota) and plans workers.
inline CpuTopologyPlan probe_cpu_topology() {
    std::vector<strata::kernels::cpu::HybridCoreDesc> hybrid_cores;
    std::vector<int> cores_per_package;
    int logical = static_cast<int>(std::thread::hardware_concurrency());
    double cpu_quota = 0.0;
    bool is_hybrid = false;

#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<char> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                                             reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                                             &len)) {
            struct WinCore {
                uint8_t eff = 0;
                std::vector<int> lps;
            };
            std::vector<WinCore> descs;
            const char* p = buf.data();
            const char* end = p + len;
            int total_lps = 0;
            while (p < end) {
                const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(p);
                if (e->Relationship == RelationProcessorCore) {
                    WinCore wc;
                    wc.eff = e->Processor.EfficiencyClass;
                    for (WORD g = 0; g < e->Processor.GroupCount; ++g) {
                        const GROUP_AFFINITY& gm = e->Processor.GroupMask[g];
                        for (int bit = 0; bit < 64; ++bit) {
                            if (gm.Mask & (KAFFINITY(1) << bit)) {
                                wc.lps.push_back(static_cast<int>(gm.Group * 64 + bit));
                                ++total_lps;
                            }
                        }
                    }
                    if (!wc.lps.empty()) descs.push_back(std::move(wc));
                }
                p += e->Size;
            }
            if (total_lps > 0) logical = total_lps;
            uint8_t min_eff = 255, max_eff = 0, max_e_eff = 0;
            for (const auto& c : descs) {
                min_eff = (std::min)(min_eff, c.eff);
                max_eff = (std::max)(max_eff, c.eff);
            }
            is_hybrid = (!descs.empty() && max_eff > min_eff);
            if (is_hybrid) {
                for (const auto& c : descs) {
                    if (c.eff < max_eff) max_e_eff = (std::max)(max_e_eff, c.eff);
                }
            }
            hybrid_cores.reserve(descs.size());
            for (const auto& c : descs) {
                strata::kernels::cpu::HybridCoreDesc hc;
                hc.lps = c.lps;
                hc.perf = static_cast<long>(c.eff);
                hc.is_efficiency = is_hybrid && (c.eff < max_eff);
                hc.is_lowpower = hc.is_efficiency && (max_e_eff > min_eff) && (c.eff < max_e_eff);
                hybrid_cores.push_back(std::move(hc));
            }
            if (!hybrid_cores.empty()) cores_per_package.push_back(static_cast<int>(hybrid_cores.size()));
        }
    }
#elif defined(__linux__)
    {
        std::string self_cg;
        if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
            char buf[512];
            size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) self_cg.append(buf, n);
            std::fclose(f);
        }
        cpu_quota = strata::kernels::cpu::cgroup_cpu_quota_at("/sys/fs/cgroup", self_cg);
    }

    std::vector<int> allowed;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof mask, &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) allowed.push_back(c);
        }
    }
    if (allowed.empty()) {
        for (int i = 0; i < logical; ++i) allowed.push_back(i);
    } else {
        logical = static_cast<int>(allowed.size());
    }

    auto read_long = [](const std::string& path) -> long {
        long v = -1;
        if (std::FILE* f = std::fopen(path.c_str(), "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };
    auto read_cpulist = [](const char* path, std::vector<int>& out) -> bool {
        std::FILE* f = std::fopen(path, "r");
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
            while (*p == ',' || *p == ' ' || *p == '\n') ++p;
        }
        return !out.empty();
    };

    struct LinuxCpu {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
    };
    std::vector<LinuxCpu> cpus;
    cpus.reserve(allowed.size());
    long max_cap = 0;
    for (int cpu : allowed) {
        LinuxCpu lc;
        lc.cpu = cpu;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        lc.pkg = read_long(base + "/topology/physical_package_id");
        lc.core = read_long(base + "/topology/core_id");
        lc.cap = read_long(base + "/cpu_capacity");
        if (lc.cap > max_cap) max_cap = lc.cap;
        cpus.push_back(lc);
    }

    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    const bool pmu = read_cpulist("/sys/devices/cpu_core/cpus", pmu_core) &&
                     read_cpulist("/sys/devices/cpu_atom/cpus", pmu_atom);
    read_cpulist("/sys/devices/cpu_lowpower/cpus", pmu_lowpower);

    auto is_e = [&](const LinuxCpu& lc) {
        return strata::kernels::cpu::hybrid_cpu_is_efficiency(
            lc.cpu, lc.cap, max_cap, pmu, pmu_core, pmu_atom, pmu_lowpower);
    };
    bool any_e = false, any_p = false;
    long max_e_cap = 0;
    for (const auto& lc : cpus) {
        if (is_e(lc)) {
            any_e = true;
            if (lc.cap > max_e_cap) max_e_cap = lc.cap;
        } else {
            any_p = true;
        }
    }
    is_hybrid = any_e && any_p;

    std::vector<std::pair<long, long>> keys;
    std::vector<std::pair<long, int>> pkg_counts;
    auto add_pkg = [&](long pkg) {
        for (auto& kv : pkg_counts) {
            if (kv.first == pkg) {
                ++kv.second;
                return;
            }
        }
        pkg_counts.emplace_back(pkg, 1);
    };

    for (const auto& lc : cpus) {
        const bool eff = is_hybrid && is_e(lc);
        const bool lp = eff && strata::kernels::cpu::hybrid_cpu_is_lowpower(lc.cpu, lc.cap, max_e_cap, pmu_lowpower);
        if (lc.pkg >= 0 && lc.core >= 0) {
            const std::pair<long, long> key{lc.pkg, lc.core};
            auto it = std::find(keys.begin(), keys.end(), key);
            if (it != keys.end()) {
                auto& hc = hybrid_cores[static_cast<size_t>(it - keys.begin())];
                hc.lps.push_back(lc.cpu);
                if (lc.cap > hc.perf) hc.perf = lc.cap;
                continue;
            }
            keys.push_back(key);
            add_pkg(lc.pkg);
        } else {
            keys.emplace_back(-1, -1);
        }
        strata::kernels::cpu::HybridCoreDesc hc;
        hc.lps.push_back(lc.cpu);
        hc.perf = lc.cap;
        hc.is_efficiency = eff;
        hc.is_lowpower = lp;
        hybrid_cores.push_back(std::move(hc));
    }
    for (const auto& kv : pkg_counts) cores_per_package.push_back(kv.second);
#endif

    return plan_ncx_cpu_topology(hybrid_cores, cores_per_package, logical, cpu_quota, is_hybrid);
}

/// Plans total thread count (caller + background workers) for `NcxCpuExpertPool`.
/// Explicit `NCX_CPU_EXPERTS` or `--cpu-experts` always wins.
/// In auto mode, respects `plan_pool_workers` (cgroup CPU quota, physical cores, hybrid core balance, host P-core reserve).
inline int plan_ncx_cpu_expert_threads(int explicit_threads,
                                       const char* env_cpu_experts,
                                       const CpuTopologyPlan& topo,
                                       double cpu_on_pool_frac,
                                       int tier_nslots,
                                       size_t total_experts) noexcept {
    if (env_cpu_experts != nullptr && env_cpu_experts[0] != '\0') return std::atoi(env_cpu_experts);
    if (explicit_threads >= 0) return explicit_threads;

    const bool small_pool_enable =
        cpu_on_pool_frac > 0.0 && total_experts > 0 &&
        static_cast<double>(tier_nslots) < cpu_on_pool_frac * static_cast<double>(total_experts);
    const bool large_host_enable = (topo.logical_cpus >= 16) || (topo.physical_cores >= 8);
    if (!large_host_enable && !small_pool_enable) return 0;

    // If a container allows < 2 CPUs, keep 1 thread (caller only, no spin-wait workers).
    if (topo.cpu_quota > 0.0 && topo.cpu_quota < 2.0) return 1;

    // `plan_pool_workers` returns background worker count (excluding host core).
    // `NcxCpuExpertPool(threads)` spawns `threads - 1` background workers + caller.
    int workers = (std::max)(1, topo.pool_plan.workers);
    if (small_pool_enable && !large_host_enable) {
        workers = (std::min)(workers, 7);
    }
    return workers + 1;
}

/// Plans worker thread count for `SsdPool` (0 when disabled, bounded by `plan_pool_workers` when active).
inline int plan_ssd_pool_workers(const char* ssd_par_env, const CpuTopologyPlan& topo) noexcept {
    if (ssd_par_env == nullptr || ssd_par_env[0] == '\0') return 0;
    const int cap = (std::max)(1, (std::min)(64, topo.pool_plan.workers));
    if (std::strcmp(ssd_par_env, "auto") == 0) {
        return (std::min)(8, cap);
    }
    const int req = std::atoi(ssd_par_env);
    if (req <= 0) return 0;
    return (std::min)(req, cap);
}

/// Plans worker thread count for `CpuVision` (explicit `threads > 0` wins; otherwise bounded by `plan_pool_workers`).
inline int plan_vision_cpu_threads(int explicit_threads, const CpuTopologyPlan& topo) noexcept {
    if (explicit_threads > 0) return explicit_threads;
    return (std::max)(1, topo.pool_plan.workers);
}

/// Selects the ordered worker core slice for `NcxCpuExpertPool`'s `n_bg_workers` background threads.
inline std::vector<int> select_worker_cores(const CpuTopologyPlan& topo, int n_bg_workers) {
    std::vector<int> cores;
    if (n_bg_workers <= 0 || topo.worker_cores.empty()) return cores;
    const size_t n = (std::min)(static_cast<size_t>(n_bg_workers), topo.worker_cores.size());
    cores.assign(topo.worker_cores.begin(), topo.worker_cores.begin() + static_cast<std::ptrdiff_t>(n));
    return cores;
}

/// Pins the calling thread to a specific logical CPU id (Linux `sched_setaffinity`, Windows `SetThreadGroupAffinity`).
inline bool pin_current_thread_to_cpu(int cpu) noexcept {
    if (cpu < 0) return false;
#if defined(_WIN32)
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(cpu / 64);
    ga.Mask = KAFFINITY(1) << (cpu % 64);
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
#elif defined(__linux__)
    if (cpu >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof set, &set) == 0;
#else
    (void)cpu;
    return false;
#endif
}

}  // namespace ncx
