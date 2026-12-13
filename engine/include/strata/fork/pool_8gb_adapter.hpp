// include/strata/fork/pool_8gb_adapter.hpp - Strata8GB fork-owned CPU pool topology & planning helpers.
// Keeps hybrid core ordering, physical-core deduplication, and synchronized worker-vector reordering
// isolated from upstream src/kernels/cpu/pool.cpp.
#pragma once

#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

namespace strata::fork {

/// Reorder worker_cores, worker_package, and (when populated) worker_phys_core in lockstep.
inline void reorder_worker_topology(strata::kernels::cpu::CpuTopology& topo, const std::vector<size_t>& order) {
    std::vector<int> cores, pkgs;
    std::vector<long> phys;
    const bool has_phys = topo.worker_phys_core.size() == topo.worker_cores.size();
    cores.reserve(order.size());
    pkgs.reserve(order.size());
    if (has_phys) phys.reserve(order.size());
    for (size_t i : order) {
        cores.push_back(topo.worker_cores[i]);
        pkgs.push_back(topo.worker_package[i]);
        if (has_phys) phys.push_back(topo.worker_phys_core[i]);
    }
    topo.worker_cores = std::move(cores);
    topo.worker_package = std::move(pkgs);
    if (has_phys) topo.worker_phys_core = std::move(phys);
}

/// Build PoolPlanInput with Strata8GB hybrid affinity, dynamic-dep opt-in, LP-E core count,
/// and physical-core deduplication per package (preventing SMT siblings from inflating counts).
inline strata::kernels::cpu::PoolPlanInput build_pool_plan_input(const strata::kernels::cpu::CpuTopology& topo) {
    using namespace strata::kernels::cpu;
    PoolPlanInput in;
    in.logical = topo.logical > 0 ? topo.logical : (int) std::thread::hardware_concurrency();
    in.cpu_quota = topo.cpu_quota;
    in.affinity = topo.affinity;
    in.dynamic_dep = pool_dynamic_dep_opt_in(std::getenv("STRATA_POOL_DEP"), std::getenv("STRATA_POOL_STATIC"),
                                             std::getenv("STRATA_POOL_HYBRID_WORKERS"));
    if (topo.is_hybrid) {
        in.p_cores = topo.p_cores;
        in.e_cores = topo.e_cores;
        in.lp_e_cores = topo.lp_e_cores;
    }
    if (!topo.layout_known) return in;
    std::vector<std::pair<int, int>> counts;
    std::vector<std::pair<int, long>> seen_cores;
    auto add = [&](int pkg, long phys) {
        if (phys >= 0) {
            const std::pair<int, long> key{pkg, phys};
            if (std::find(seen_cores.begin(), seen_cores.end(), key) != seen_cores.end()) return;
            seen_cores.push_back(key);
        }
        for (auto& c : counts)
            if (c.first == pkg) { ++c.second; return; }
        counts.emplace_back(pkg, 1);
    };
    if (topo.host_core >= 0) add(topo.host_package, topo.host_phys_core);
    for (size_t i = 0; i < topo.worker_cores.size(); ++i)
        add(i < topo.worker_package.size() ? topo.worker_package[i] : -1,
            i < topo.worker_phys_core.size() ? topo.worker_phys_core[i] : -1);
    if (topo.host_core >= 0) {
        auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& c) { return c.first == topo.host_package; });
        if (it != counts.begin()) std::iter_swap(counts.begin(), it);
    }
    for (const auto& c : counts) in.cores_per_package.push_back(c.second);
    return in;
}

/// Apply Strata8GB hybrid core ordering on Windows descriptors.
template <typename CoreDescT>
inline void apply_hybrid_order_win(strata::kernels::cpu::CpuTopology& topo, const std::vector<CoreDescT>& descs,
                                   uint8_t max_eff, uint8_t min_eff, bool skip_first,
                                   strata::kernels::cpu::PoolAffinity affinity) {
    using namespace strata::kernels::cpu;
    uint8_t max_e_eff = 0;
    for (const auto& c : descs) {
        if (c.efficiency < max_eff) max_e_eff = (std::max)(max_e_eff, c.efficiency);
    }
    std::vector<HybridCoreDesc> hybrid_cores;
    hybrid_cores.reserve(descs.size());
    for (const auto& c : descs) {
        HybridCoreDesc hc;
        hc.lps = c.lps;
        hc.perf = (long) c.efficiency;
        hc.is_efficiency = (c.efficiency < max_eff);
        hc.is_lowpower = hc.is_efficiency && (max_e_eff > min_eff) && (c.efficiency < max_e_eff);
        if (hc.is_lowpower) topo.lp_e_cores++;
        hybrid_cores.push_back(std::move(hc));
    }
    const HybridOrderResult ordered = order_hybrid_cores(hybrid_cores, skip_first, affinity);
    topo.host_core = ordered.host_core;
    topo.host_sibling = ordered.host_sibling;
    topo.worker_cores = ordered.worker_cores;
}

/// Apply Strata8GB hybrid core ordering on Linux sysfs descriptors.
template <typename CoreLinuxT, typename IsEFn>
inline void apply_hybrid_order_linux(strata::kernels::cpu::CpuTopology& topo, const std::vector<CoreLinuxT>& all_cpus,
                                     const std::vector<int>& pmu_lowpower, IsEFn&& is_e, bool skip_first,
                                     strata::kernels::cpu::PoolAffinity affinity) {
    using namespace strata::kernels::cpu;
    long max_e_cap = 0;
    for (const auto& cl : all_cpus) {
        if (is_e(cl) && cl.cap > 0) max_e_cap = (std::max)(max_e_cap, cl.cap);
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
                auto& hc = hybrid_cores[(size_t) (it - hybrid_keys.begin())];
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
    const HybridOrderResult ordered = order_hybrid_cores(hybrid_cores, skip_first, affinity);
    topo.host_core = ordered.host_core;
    topo.host_sibling = ordered.host_sibling;
    topo.worker_cores = ordered.worker_cores;
}

}  // namespace strata::fork
