#pragma once

// Test-only minimal CUDA runtime stub for CPU unit testing of pin_budget.hpp and RAII pinned KV ownership, and for
// compiling the production session code (src/core/layer.cpp, src/core/session.cpp) without a GPU: "device" memory
// is host memory, copies are memcpy, streams, events and graphs are inert handles.
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotReady = 600,
    cudaErrorUnknown = 999,
};
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};
enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};
struct CUstream_st;
struct CUevent_st;
struct CUgraph_st;
struct CUgraphExec_st;
typedef CUstream_st* cudaStream_t;
typedef CUevent_st* cudaEvent_t;
typedef CUgraph_st* cudaGraph_t;
typedef CUgraphExec_st* cudaGraphExec_t;

constexpr unsigned cudaHostAllocDefault = 0x00;

constexpr unsigned cudaHostAllocPortable = 0x01;
constexpr unsigned cudaHostAllocMapped = 0x02;
constexpr unsigned cudaHostRegisterPortable = 0x01;
constexpr unsigned cudaHostRegisterMapped = 0x02;
constexpr unsigned cudaStreamNonBlocking = 0x01;
constexpr unsigned cudaEventDisableTiming = 0x02;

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
    int device_alloc_calls = 0;
    int device_free_calls = 0;
    int stream_sync_calls = 0;
    int fail_device_alloc_on = -1;
    int fail_device_free_on = -1;
    int fail_stream_sync_on = -1;
    std::set<void*> live_device_allocs;
};
inline Counters& counters() {
    static Counters c;
    return c;
}
}  // namespace strata_mock_cuda

inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaFree(void* p) {
    if (p == nullptr) return cudaSuccess;
    auto& c = strata_mock_cuda::counters();
    ++c.device_free_calls;
    if (c.fail_device_free_on == c.device_free_calls) return cudaErrorUnknown;
    c.live_device_allocs.erase(p);
    std::free(p);
    return cudaSuccess;
}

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

// ---- the rest of the runtime the production session code calls (layer.cpp, session.cpp)
inline const char* cudaGetErrorString(cudaError_t) { return "mock cuda error"; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** p, size_t bytes) { return cudaHostAlloc(p, bytes, cudaHostAllocDefault); }
inline cudaError_t cudaMalloc(void** p, size_t bytes) {
    auto& c = strata_mock_cuda::counters();
    ++c.device_alloc_calls;
    if (c.fail_device_alloc_on == c.device_alloc_calls) return cudaErrorMemoryAllocation;
    void* q = std::calloc(bytes > 0 ? bytes : 1, 1);
    if (q == nullptr) return cudaErrorMemoryAllocation;
    c.live_device_allocs.insert(q);
    *p = q;
    return cudaSuccess;
}
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { if (n) std::memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t = nullptr) { return cudaMemcpy(d, s, n, k); }
inline cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind,
                                     cudaStream_t = nullptr) {
    for (size_t r = 0; r < h; ++r) std::memmove((char*) d + r * dp, (const char*) s + r * sp, w);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) { if (n) std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t = nullptr) { return cudaMemset(d, v, n); }
inline cudaError_t cudaMemset2DAsync(void* d, size_t p, int v, size_t w, size_t h, cudaStream_t = nullptr) {
    for (size_t r = 0; r < h; ++r) std::memset((char*) d + r * p, v, w);
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { if (lo) *lo = 0; if (hi) *hi = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned, int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpyPeer(void* dst, int, const void* src, int, size_t n) { if (n) std::memmove(dst, src, n); return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { if (n) *n = 0; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_sync_calls;
    if (c.fail_stream_sync_on == c.stream_sync_calls) return cudaErrorUnknown;
    return cudaSuccess;
}
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) { *g = nullptr; return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t, unsigned long long = 0) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
