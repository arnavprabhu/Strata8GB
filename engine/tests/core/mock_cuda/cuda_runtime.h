#pragma once

// Test-only minimal CUDA runtime stub for CPU unit testing of pin_budget.hpp and RAII pinned KV ownership.
#include <cstddef>
#include <cstdlib>
#include <set>

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
};

constexpr unsigned cudaHostAllocPortable = 0x01;
constexpr unsigned cudaHostAllocMapped = 0x02;
constexpr unsigned cudaHostRegisterPortable = 0x01;
constexpr unsigned cudaHostRegisterMapped = 0x02;

namespace strata_mock_cuda {
struct Counters {
    int host_alloc_calls = 0;
    int host_free_calls = 0;
    int host_register_calls = 0;
    int host_unregister_calls = 0;
    int fail_host_alloc_on = -1;
    int fail_host_register_on = -1;
    std::set<void*> live_host_allocs;
    std::set<void*> live_registered;
};
inline Counters& counters() {
    static Counters c;
    return c;
}
}  // namespace strata_mock_cuda

inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }

inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned /*flags*/) {
    auto& c = strata_mock_cuda::counters();
    ++c.host_alloc_calls;
    if (c.fail_host_alloc_on == c.host_alloc_calls) return cudaErrorMemoryAllocation;
    void* q = std::malloc(bytes > 0 ? bytes : 1);
    if (q == nullptr) return cudaErrorMemoryAllocation;
    c.live_host_allocs.insert(q);
    *p = q;
    return cudaSuccess;
}

inline cudaError_t cudaFreeHost(void* p) {
    if (p == nullptr) return cudaSuccess;
    auto& c = strata_mock_cuda::counters();
    ++c.host_free_calls;
    c.live_host_allocs.erase(p);
    std::free(p);
    return cudaSuccess;
}

inline cudaError_t cudaHostRegister(void* p, size_t /*bytes*/, unsigned /*flags*/) {
    auto& c = strata_mock_cuda::counters();
    ++c.host_register_calls;
    if (c.fail_host_register_on == c.host_register_calls) return cudaErrorMemoryAllocation;
    c.live_registered.insert(p);
    return cudaSuccess;
}

inline cudaError_t cudaHostUnregister(void* p) {
    auto& c = strata_mock_cuda::counters();
    ++c.host_unregister_calls;
    c.live_registered.erase(p);
    return cudaSuccess;
}
