// A CPU stand-in for the few cuda_runtime.h names strata/core/pin_budget.hpp and strata/qwen35/host_pin.hpp use, so
// their budget logic runs as a CPU test (q36_host_pin_test).  Pinned memory is plain malloc here; the driver's own
// ceiling is the test knob STRATA_TEST_PIN_BUDGET_MIB, which the real header enforces itself.  Test-only: never on an
// engine target's include path.
#pragma once

#include <cstddef>
#include <cstdlib>

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };

enum : unsigned {
    cudaHostAllocDefault = 0,
    cudaHostAllocPortable = 1,
    cudaHostAllocMapped = 2,
    cudaHostRegisterDefault = 0,
    cudaHostRegisterPortable = 1,
    cudaHostRegisterMapped = 2,
};

namespace cuda_stub {
inline int& host_allocs() {
    static int n = 0;
    return n;
}
}  // namespace cuda_stub

inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned) {
    *p = std::malloc(bytes == 0 ? 1 : bytes);
    if (*p == nullptr) return cudaErrorMemoryAllocation;
    ++cuda_stub::host_allocs();
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) {
    if (p != nullptr) --cuda_stub::host_allocs();
    // through a pointer: pin_budget.hpp uncharges by the pointer's value after the free (never dereferenced), which
    // GCC's -Wuse-after-free reports once a plain free() is inlined here
    static void (*volatile release)(void*) = std::free;
    release(p);
    return cudaSuccess;
}
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : "out of memory"; }
