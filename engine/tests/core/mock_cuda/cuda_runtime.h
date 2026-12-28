#pragma once

// Test-only minimal CUDA runtime stub for CPU unit testing of pin_budget.hpp and RAII pinned KV ownership, and for
// compiling the production session code (src/core/layer.cpp, src/core/session.cpp) without a GPU: "device" memory
// is host memory, copies are memcpy, streams, events and graphs are inert handles.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorPeerAccessAlreadyEnabled = 704,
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
struct CUgraphNode_st;
struct CUgraphExec_st;
typedef CUstream_st* cudaStream_t;
typedef CUevent_st* cudaEvent_t;
typedef CUgraph_st* cudaGraph_t;
typedef CUgraphNode_st* cudaGraphNode_t;
typedef CUgraphExec_st* cudaGraphExec_t;
struct cudaDeviceProp {
    char luid[8];
    char name[256];
    int major;
    int minor;
    int integrated;
    size_t totalGlobalMem;
    int multiProcessorCount;
};
enum cudaDeviceAttr {
    cudaDevAttrIntegrated = 18,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};
enum cudaDeviceP2PAttr {
    cudaDevP2PAttrNativeAtomicSupported = 3,
};
typedef void (*cudaHostFn_t)(void* userData);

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
    int host_get_device_ptr_calls = 0;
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
    int stream_create_calls = 0;
    int stream_destroy_calls = 0;
    int stream_begin_capture_calls = 0;
    int stream_end_capture_calls = 0;
    int graph_destroy_calls = 0;
    int graph_instantiate_calls = 0;
    int graph_exec_destroy_calls = 0;
    int null_stream_destroy_calls = 0;
    int invalid_stream_destroy_calls = 0;
    int null_graph_destroy_calls = 0;
    int invalid_graph_destroy_calls = 0;
    int null_graph_exec_destroy_calls = 0;
    int invalid_graph_exec_destroy_calls = 0;
    int fail_stream_create_on = -1;
    int fail_stream_begin_capture_on = -1;
    int fail_stream_end_capture_on = -1;
    bool end_capture_returns_graph_on_fail = false;
    int fail_graph_instantiate_on = -1;
    std::uintptr_t next_handle = 1;
    std::set<cudaStream_t> live_streams;
    std::set<cudaStream_t> active_captures;
    std::set<cudaGraph_t> live_graphs;
    std::set<cudaGraphExec_t> live_graph_execs;
    int memcpy_sync_calls = 0;
    int memcpy_async_calls = 0;
    int memcpy_async_nonnull_stream_calls = 0;
    int fail_memcpy_sync_on = -1;
    int fail_memcpy_async_on = -1;
    int event_create_calls = 0;
    int event_destroy_calls = 0;
    int event_record_calls = 0;
    int event_sync_calls = 0;
    int invalid_event_destroy_calls = 0;
    int fail_event_create_on = -1;
    int fail_event_record_on = -1;
    int fail_event_sync_on = -1;
    std::set<cudaEvent_t> live_events;
    std::function<cudaError_t(int)> on_set_device;
    std::function<cudaError_t(cudaStream_t)> on_stream_query;
    std::function<cudaError_t(cudaGraphExec_t, cudaStream_t)> on_graph_launch;
    std::function<void(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t)> on_memcpy_async;
    std::function<void(cudaStream_t, cudaHostFn_t, void*)> on_launch_host_func;
    std::function<cudaError_t(cudaEvent_t, cudaStream_t)> on_event_record;
    std::function<cudaError_t(cudaEvent_t)> on_event_query;
    std::function<void(cudaStream_t)> on_stream_sync;
    int device_count = 1;
    int stream_query_calls = 0;
    int host_func_calls = 0;
    int fail_host_func_on = -1;
    size_t mem_free_bytes = 0;
    size_t mem_total_bytes = 0;
    cudaError_t mem_get_info_err = cudaSuccess;
    int mem_get_info_calls = 0;
    int memset_calls = 0;
    int memset_async_calls = 0;
    int fail_memset_async_on = -1;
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
inline const char* cudaGetErrorName(cudaError_t) { return "cudaErrorMock"; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int dev) {
    auto& c = strata_mock_cuda::counters();
    if (c.on_set_device) return c.on_set_device(dev);
    return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* count) {
    if (count) *count = strata_mock_cuda::counters().device_count;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) { if (can) *can = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetP2PAttribute(int* val, cudaDeviceP2PAttr, int, int) { if (val) *val = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetPCIBusId(char* buf, int len, int) { if (buf && len > 0) buf[0] = '\0'; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) {
    if (prop) std::memset(prop, 0, sizeof(*prop));
    return cudaSuccess;
}
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr, int) {
    if (value) *value = 0;
    return cudaSuccess;
}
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
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) {
    ++strata_mock_cuda::counters().host_get_device_ptr_calls;
    *d = h;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    auto& c = strata_mock_cuda::counters();
    ++c.memcpy_sync_calls;
    if (c.fail_memcpy_sync_on == c.memcpy_sync_calls) return cudaErrorUnknown;
    if (n) std::memmove(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t stream = nullptr) {
    auto& c = strata_mock_cuda::counters();
    ++c.memcpy_async_calls;
    if (stream != nullptr) ++c.memcpy_async_nonnull_stream_calls;
    if (c.fail_memcpy_async_on == c.memcpy_async_calls) return cudaErrorUnknown;
    if (n) std::memmove(d, s, n);
    if (c.on_memcpy_async) c.on_memcpy_async(d, s, n, k, stream);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind,
                                     cudaStream_t = nullptr) {
    for (size_t r = 0; r < h; ++r) std::memmove((char*) d + r * dp, (const char*) s + r * sp, w);
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    auto& c = strata_mock_cuda::counters();
    ++c.mem_get_info_calls;
    if (c.mem_get_info_err != cudaSuccess) return c.mem_get_info_err;
    if (free_b) *free_b = c.mem_free_bytes;
    if (total_b) *total_b = c.mem_total_bytes;
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) {
    ++strata_mock_cuda::counters().memset_calls;
    if (n) std::memset(d, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t = nullptr) {
    auto& c = strata_mock_cuda::counters();
    ++c.memset_async_calls;
    if (c.fail_memset_async_on == c.memset_async_calls) return cudaErrorUnknown;
    return cudaMemset(d, v, n);
}
inline cudaError_t cudaMemset2DAsync(void* d, size_t p, int v, size_t w, size_t h, cudaStream_t = nullptr) {
    for (size_t r = 0; r < h; ++r) std::memset((char*) d + r * p, v, w);
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_create_calls;
    if (c.fail_stream_create_on == c.stream_create_calls) {
        if (s) *s = nullptr;
        return cudaErrorUnknown;
    }
    cudaStream_t h = reinterpret_cast<cudaStream_t>(c.next_handle++);
    c.live_streams.insert(h);
    if (s) *s = h;
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { if (lo) *lo = 0; if (hi) *hi = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned, int) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
inline cudaError_t cudaMemcpyPeer(void* dst, int, const void* src, int, size_t n) { if (n) std::memmove(dst, src, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int, const void* src, int, size_t n, cudaStream_t = nullptr) {
    if (n) std::memmove(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
    auto& c = strata_mock_cuda::counters();
    ++c.host_func_calls;
    if (c.fail_host_func_on == c.host_func_calls) return cudaErrorUnknown;
    if (c.on_launch_host_func) {
        c.on_launch_host_func(stream, fn, userData);
    } else if (fn != nullptr) {
        fn(userData);
    }
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_destroy_calls;
    if (s == nullptr) {
        ++c.null_stream_destroy_calls;
        return cudaErrorUnknown;
    }
    if (c.live_streams.erase(s) == 0) {
        ++c.invalid_stream_destroy_calls;
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_sync_calls;
    if (c.on_stream_sync) c.on_stream_sync(s);
    if (c.fail_stream_sync_on == c.stream_sync_calls) return cudaErrorUnknown;
    return cudaSuccess;
}
inline cudaError_t cudaStreamQuery(cudaStream_t s) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_query_calls;
    if (c.on_stream_query) return c.on_stream_query(s);
    return cudaSuccess;
}
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_begin_capture_calls;
    if (c.fail_stream_begin_capture_on == c.stream_begin_capture_calls) return cudaErrorUnknown;
    if (s == nullptr || c.live_streams.count(s) == 0 || c.active_captures.count(s) != 0) return cudaErrorUnknown;
    c.active_captures.insert(s);
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    auto& c = strata_mock_cuda::counters();
    ++c.stream_end_capture_calls;
    if (g) *g = nullptr;
    if (s == nullptr || c.active_captures.erase(s) == 0) return cudaErrorUnknown;
    if (c.fail_stream_end_capture_on == c.stream_end_capture_calls) {
        if (c.end_capture_returns_graph_on_fail && g) {
            cudaGraph_t h = reinterpret_cast<cudaGraph_t>(c.next_handle++);
            c.live_graphs.insert(h);
            *g = h;
        }
        return cudaErrorUnknown;
    }
    cudaGraph_t h = reinterpret_cast<cudaGraph_t>(c.next_handle++);
    c.live_graphs.insert(h);
    if (g) *g = h;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long = 0) {
    auto& c = strata_mock_cuda::counters();
    ++c.graph_instantiate_calls;
    if (e) *e = nullptr;
    if (g == nullptr || c.live_graphs.count(g) == 0) return cudaErrorUnknown;
    if (c.fail_graph_instantiate_on == c.graph_instantiate_calls) return cudaErrorUnknown;
    cudaGraphExec_t h = reinterpret_cast<cudaGraphExec_t>(c.next_handle++);
    c.live_graph_execs.insert(h);
    if (e) *e = h;
    return cudaSuccess;
}
inline cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t s) {
    auto& c = strata_mock_cuda::counters();
    if (c.on_graph_launch) return c.on_graph_launch(g, s);
    return cudaSuccess;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) {
    auto& c = strata_mock_cuda::counters();
    ++c.graph_destroy_calls;
    if (g == nullptr) {
        ++c.null_graph_destroy_calls;
        return cudaErrorUnknown;
    }
    if (c.live_graphs.erase(g) == 0) {
        ++c.invalid_graph_destroy_calls;
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) {
    auto& c = strata_mock_cuda::counters();
    ++c.graph_exec_destroy_calls;
    if (e == nullptr) {
        ++c.null_graph_exec_destroy_calls;
        return cudaErrorUnknown;
    }
    if (c.live_graph_execs.erase(e) == 0) {
        ++c.invalid_graph_exec_destroy_calls;
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
    auto& c = strata_mock_cuda::counters();
    ++c.event_create_calls;
    if (c.fail_event_create_on == c.event_create_calls) {
        if (e) *e = nullptr;
        return cudaErrorUnknown;
    }
    cudaEvent_t h = reinterpret_cast<cudaEvent_t>(c.next_handle++);
    c.live_events.insert(h);
    if (e) *e = h;
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (e == nullptr) return cudaSuccess;
    auto& c = strata_mock_cuda::counters();
    ++c.event_destroy_calls;
    if (c.live_events.erase(e) == 0) {
        ++c.invalid_event_destroy_calls;
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    auto& c = strata_mock_cuda::counters();
    ++c.event_record_calls;
    if (c.fail_event_record_on == c.event_record_calls) return cudaErrorUnknown;
    if (c.on_event_record) return c.on_event_record(e, s);
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) {
    auto& c = strata_mock_cuda::counters();
    ++c.event_sync_calls;
    if (c.fail_event_sync_on == c.event_sync_calls) return cudaErrorUnknown;
    return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
    auto& c = strata_mock_cuda::counters();
    if (c.on_event_query) return c.on_event_query(e);
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
