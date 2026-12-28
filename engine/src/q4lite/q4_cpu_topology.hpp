// src/q4lite/q4_cpu_topology.hpp - shared CPU topology detection, cgroup quota sizing, and thread pinning
// for q4lite CPU MoE pools (SpecMoeCpuPool and Rdna23CpuMoePool).
//
// Compiled into q4lite_core at baseline ISA; depends only on header-only strata/kernels/cpu/{cgroup_cpu,pool_plan}.hpp
// and OS thread/topology APIs (never links engine/src/kernels/cpu/pool.cpp or native GGUF expert kernels).
#pragma once

#include <string>
#include <vector>

namespace strata::q4lite::cpu {

struct Q4CpuPlan {
    int n_threads = 1;                 ///< Total participating threads (thread 0 = caller/doorbell, 1..n_threads-1 = workers)
    int host_core = -1;                ///< Preferred physical P-core for host / doorbell_loop() (-1 if unknown)
    std::vector<int> worker_cores;     ///< Ordered physical cores for workers 1..n_threads-1 (P-cores, then E-cores, then LP-E)
    double cpu_quota = 0.0;            ///< Detected Linux cgroup v1/v2 CPU quota in CPUs (0 = unlimited / unavailable)
    int p_cores = 0;                   ///< Physical performance cores (or total physical cores if non-hybrid)
    int e_cores = 0;                   ///< Physical efficiency cores (including lp_e_cores)
    int lp_e_cores = 0;                ///< Physical low-power E-cores (subset of e_cores)
    bool is_hybrid = false;            ///< True when both P-cores and E-cores are present
    bool pin_enabled = true;           ///< False when disabled via STRATA_Q4_CPU_PIN=0 or pin_override=0
};

struct Q4CpuPlanOptions {
    const char* env_threads_value = nullptr;  ///< Raw value from STRATA_Q4_SPECMOEOFF_THREADS or STRATA_RDNA23_THREADS
    int force_threads = 0;                    ///< Explicit >0 override (takes precedence over env_threads_value, clamped to 64)
    int max_default_threads = 16;             ///< Auto-sizing thread cap (default 16)
    std::string sysfs_root;                   ///< Optional sysfs root override (empty = "/sys" on Linux, OS API on Windows)
    std::string cgroup_root;                  ///< Optional cgroup mount root override (empty = "/sys/fs/cgroup" on Linux)
    std::string proc_self_cgroup_path;        ///< Optional /proc/self/cgroup file override (empty = "/proc/self/cgroup" on Linux)
    std::vector<int> allowed_cpus;            ///< Optional explicit allowed logical CPU list (empty = query OS affinity)
    int pin_override = -1;                    ///< -1 = read STRATA_Q4_CPU_PIN, 0 = force off, 1 = force on
};

/// Returns true unless STRATA_Q4_CPU_PIN is explicitly disabled ("0", "false", "off").
bool q4_cpu_pin_enabled();

/// Plans thread count, host/doorbell core, and ordered worker cores using cgroup v1/v2 quotas,
/// hybrid P/E/LP-E topology detection, order_hybrid_cores(), and plan_pool_workers().
Q4CpuPlan plan_q4_cpu(const Q4CpuPlanOptions& opt = {});

/// Pins the calling thread to logical CPU `core`. Fail-open: returns false on invalid core or OS error
/// without aborting. Safe no-op returning (core >= 0) on macOS / unsupported platforms.
bool pin_current_thread_to_cpu(int core);

}  // namespace strata::q4lite::cpu
