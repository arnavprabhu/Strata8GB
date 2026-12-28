// SPDX-License-Identifier: MIT
// hy4_cgroup_mem.h - Shared Hy4-Flash Linux cgroup memory capping helpers backed by
// strata::platform::cgroup_mem::probe_cgroup_room (nested v1/v2 ancestor walk + clean unmapped file-cache credit).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "strata/platform/cgroup_mem.hpp"

namespace hy4 {

/// Caps `avail_bytes` (from /proc/meminfo MemAvailable) by the tightest cgroup v1/v2 headroom across ancestor slices.
inline uint64_t cap_ram_avail_bytes_with_cgroup(uint64_t avail_bytes,
                                                uint64_t host_total_bytes,
                                                const std::string& self_cgroup = "/proc/self/cgroup",
                                                const std::string& cgroup_root = "/sys/fs/cgroup") {
    const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(host_total_bytes, self_cgroup, cgroup_root);
    if (cg.available_bytes != strata::platform::cgroup_mem::kUnlimited) {
        return (avail_bytes == 0) ? cg.available_bytes : std::min(avail_bytes, cg.available_bytes);
    }
    return avail_bytes;
}

/// Caps `avail_gib` (from /proc/meminfo MemAvailable, in binary GiB) by the tightest cgroup v1/v2 headroom in GiB.
inline double cap_ram_avail_gib_with_cgroup(double avail_gib,
                                            uint64_t host_total_bytes,
                                            const std::string& self_cgroup = "/proc/self/cgroup",
                                            const std::string& cgroup_root = "/sys/fs/cgroup") {
    const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(host_total_bytes, self_cgroup, cgroup_root);
    if (cg.available_bytes != strata::platform::cgroup_mem::kUnlimited) {
        const double cg_avail_gib =
            static_cast<double>(cg.available_bytes) / static_cast<double>(strata::platform::cgroup_mem::kGiB);
        return (avail_gib > 0.0) ? std::min(avail_gib, cg_avail_gib) : cg_avail_gib;
    }
    return avail_gib;
}

/// Caps Linux CUDA UMA `avail_bytes` by the tightest cgroup v1/v2 headroom minus the 4 GiB UMA safety margin.
inline size_t cap_cuda_uma_avail_bytes_with_cgroup(size_t avail_bytes,
                                                   uint64_t host_total_bytes,
                                                   const std::string& self_cgroup = "/proc/self/cgroup",
                                                   const std::string& cgroup_root = "/sys/fs/cgroup") {
    const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(host_total_bytes, self_cgroup, cgroup_root);
    if (cg.available_bytes != strata::platform::cgroup_mem::kUnlimited) {
        constexpr uint64_t kUmaMarginBytes = 4ULL * strata::platform::cgroup_mem::kGiB;
        const size_t cg_avail = cg.available_bytes > kUmaMarginBytes
                                    ? static_cast<size_t>(cg.available_bytes - kUmaMarginBytes)
                                    : 0;
        return (avail_bytes == 0) ? cg_avail : std::min(avail_bytes, cg_avail);
    }
    return avail_bytes;
}

}  // namespace hy4
