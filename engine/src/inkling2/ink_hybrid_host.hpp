// SPDX-License-Identifier: MIT
// engine/src/inkling2/ink_hybrid_host.hpp - CUDA-free host helpers for InkHybridEngine:
//   1. Nested cgroup v1/v2-aware Linux available RAM probe (shared strata::platform::cgroup_mem::probe_cgroup_room)
//   2. Hybrid CPU worker planning and placement summary (shared strata::kernels::cpu::pool_plan + pool_topo)
#pragma once

#include "strata/kernels/cpu/pool_plan.hpp"
#include "strata/kernels/cpu/pool_topo.hpp"
#include "strata/platform/cgroup_mem.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::ink {

/// Linux host available RAM bounded by nested cgroup v1/v2 memory ceilings (ancestor walk + reclaimable file cache).
/// Passes host MemTotal from `meminfo_path` into `strata::platform::cgroup_mem::probe_cgroup_room`, preserving bare-metal
/// behavior when no cgroup limit is active.
inline uint64_t ink_linux_ram_available_bytes(
    const std::string& meminfo_path = "/proc/meminfo",
    const std::string& self_cgroup = "/proc/self/cgroup",
    const std::string& cgroup_root = "/sys/fs/cgroup") noexcept {
    uint64_t mem_total = 0, avail = 0, mfree = 0, mbuf = 0, mcache = 0;
    if (std::FILE* f = std::fopen(meminfo_path.c_str(), "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) mem_total = kb * 1024ull;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) avail = kb * 1024ull;
            else if (std::sscanf(line, "MemFree: %llu kB", &kb) == 1) mfree = kb * 1024ull;
            else if (std::sscanf(line, "Buffers: %llu kB", &kb) == 1) mbuf = kb * 1024ull;
            else if (std::sscanf(line, "Cached: %llu kB", &kb) == 1) mcache = kb * 1024ull;
        }
        std::fclose(f);
    }
    if (avail == 0) avail = mfree + mbuf + mcache;
    try {
        const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(mem_total, self_cgroup, cgroup_root);
        if (cg.limited && cg.available_bytes != strata::platform::cgroup_mem::kUnlimited) {
            avail = (avail == 0) ? cg.available_bytes : (std::min)(avail, cg.available_bytes);
        }
    } catch (...) {
    }
    return avail;
}

struct InkHybridWorkerPlan {
    int n_threads = 1;                   ///< Total InkHybrid threads: 1 master_thr + (n_threads - 1) workers
    int host_core = -1;                  ///< Logical CPU to pin master_thr (-1: unpinned)
    std::vector<int> worker_cores;       ///< Logical CPUs for worker threads t = 1..n_threads-1
    const char* limit = "";              ///< Limiting factor for startup diagnostics
    std::string placement_summary;       ///< describe_worker_placement(...) summary string
};

/// Resolves InkHybridEngine's thread count, host/worker core assignments, and diagnostic summary.
/// - Default path uses `plan_pool_workers` (including cgroup CPU quota), excludes SoC-tile LP-E cores on hybrid CPUs,
///   and applies the RTX 5060 Ti (24-thread) or default (16-thread) ceiling.
/// - Explicit `num_threads_override > 0` and `STRATA_INK_THREADS` (`env_threads`) are preserved, with `env_threads`
///   taking precedence.
inline InkHybridWorkerPlan plan_ink_hybrid_workers(
    const strata::kernels::cpu::HostCpuTopology& topo,
    int cpu_quota,
    bool rtx5060ti_opt,
    int num_threads_override = 0,
    const char* env_threads = nullptr) {
    InkHybridWorkerPlan out;
    out.host_core = topo.order.host_core;

    const bool has_env = (env_threads != nullptr && env_threads[0] != '\0');
    const bool has_override = (num_threads_override > 0) || has_env;

    int total_threads = 1;
    const char* limit = "";

    if (has_env) {
        total_threads = (std::max)(1, (std::min)(128, std::atoi(env_threads)));
        limit = "STRATA_INK_THREADS";
    } else if (num_threads_override > 0) {
        total_threads = (std::max)(1, (std::min)(128, num_threads_override));
        limit = "explicit num_threads";
    } else if (topo.plan_input.logical <= 1) {
        total_threads = 1;
        limit = "single logical CPU";
    } else {
        strata::kernels::cpu::PoolPlanInput in = topo.plan_input;
        in.cpu_quota = cpu_quota > 0 ? static_cast<double>(cpu_quota) : 0.0;
        const strata::kernels::cpu::PoolPlan p = strata::kernels::cpu::plan_pool_workers(in);
        int workers = p.workers;
        limit = p.limit;

        // Exclude SoC-tile LP-E cores by default on hybrid topologies (LP-E cores always sort last in order_hybrid_cores).
        if (topo.is_hybrid && topo.plan_input.lp_e_cores > 0 && topo.non_lpe_cores > 0) {
            const int non_lpe_workers = (std::max)(1, topo.non_lpe_cores - 1);
            if (workers > non_lpe_workers) {
                workers = non_lpe_workers;
                limit = "non-LP physical cores (excluding SoC LP-E cores)";
            }
        }

        total_threads = workers + 1;
        const int cap = rtx5060ti_opt ? 24 : 16;
        if (total_threads > cap) {
            total_threads = cap;
            limit = rtx5060ti_opt ? "the RTX 5060 Ti cap (24 threads)" : "the default InkHybrid cap (16 threads)";
        }
    }

    out.n_threads = total_threads;
    out.limit = limit;

    const size_t want_workers = static_cast<size_t>((std::max)(0, total_threads - 1));
    size_t max_assign = topo.order.worker_cores.size();
    if (!has_override && topo.is_hybrid && topo.plan_input.lp_e_cores > 0 && topo.non_lpe_cores > 0) {
        max_assign = (std::min)(max_assign, static_cast<size_t>((std::max)(0, topo.non_lpe_cores - 1)));
    }
    const size_t assign_n = (std::min)(want_workers, max_assign);
    out.worker_cores.assign(topo.order.worker_cores.begin(),
                            topo.order.worker_cores.begin() + static_cast<std::ptrdiff_t>(assign_n));
    out.placement_summary = strata::kernels::cpu::describe_worker_placement(
        out.worker_cores, out.host_core, topo.layout, /*list_given=*/false);
    return out;
}

}  // namespace strata::ink
