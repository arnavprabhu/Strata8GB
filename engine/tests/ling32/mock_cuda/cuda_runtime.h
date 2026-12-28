#pragma once

// Test-only minimal thread-safe CUDA runtime stub for CPU unit testing of
// engine/src/ling32/ling32_tier_store.cu without a GPU.
// Host allocations are 4 KiB-aligned so POSIX O_DIRECT DirectFile reads work
// directly into `host` and `ringb`, enabling ASan/UBSan/TSan/Valgrind checks.
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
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

struct CUstream_st { int dummy = 0; };
struct CUevent_st { int dummy = 0; };
typedef CUstream_st* cudaStream_t;
typedef CUevent_st* cudaEvent_t;

struct cudaDeviceProp {
    int unifiedAddressing = 1;
};

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

enum cudaDeviceAttr {
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
};

enum cudaLaunchAttributeID {
    cudaLaunchAttributeProgrammaticStreamSerialization = 3,
};

struct cudaLaunchAttributeValue {
    int programmaticStreamSerializationAllowed = 0;
};

struct cudaLaunchAttribute {
    cudaLaunchAttributeID id = cudaLaunchAttributeProgrammaticStreamSerialization;
    cudaLaunchAttributeValue val{};
};

struct cudaLaunchConfig_t {
    dim3 gridDim{};
    dim3 blockDim{};
    size_t dynamicSmemBytes = 0;
    cudaStream_t stream = nullptr;
    cudaLaunchAttribute* attrs = nullptr;
    unsigned int numAttrs = 0;
};

constexpr unsigned cudaHostAllocDefault = 0x00;
constexpr unsigned cudaHostAllocPortable = 0x01;
constexpr unsigned cudaHostAllocMapped = 0x02;
constexpr unsigned cudaHostRegisterPortable = 0x01;
constexpr unsigned cudaHostRegisterMapped = 0x02;
constexpr unsigned cudaStreamNonBlocking = 0x01;
constexpr unsigned cudaEventDisableTiming = 0x02;

namespace strata_ling32_mock_cuda {
struct State {
    std::mutex mu;
    int host_alloc_calls = 0;
    int host_free_calls = 0;
    int device_alloc_calls = 0;
    int device_free_calls = 0;
    int event_create_calls = 0;
    int event_destroy_calls = 0;
    int invalid_event_destroys = 0;
    int stream_create_calls = 0;
    int stream_destroy_calls = 0;
    int invalid_stream_destroys = 0;
    int stream_sync_calls = 0;
    int event_record_calls = 0;
    int event_query_calls = 0;
    int event_sync_calls = 0;
    int fail_host_alloc_on = -1;
    int fail_device_alloc_on = -1;
    int fail_event_create_on = -1;
    bool events_start_pending = false;
    size_t mock_free_vram = 8ull << 30;
    size_t mock_total_vram = 8ull << 30;
    bool track_vram_usage = false;
    std::set<void*> live_host_allocs;
    std::set<void*> live_device_allocs;
    std::set<void*> live_registered;
    std::set<cudaEvent_t> live_events;
    std::set<cudaStream_t> live_streams;
    std::set<cudaEvent_t> pending_events;
    std::map<cudaEvent_t, cudaStream_t> event_streams;
    std::function<void(cudaEvent_t)> on_event_sync;

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        host_alloc_calls = 0;
        host_free_calls = 0;
        device_alloc_calls = 0;
        device_free_calls = 0;
        event_create_calls = 0;
        event_destroy_calls = 0;
        invalid_event_destroys = 0;
        stream_create_calls = 0;
        stream_destroy_calls = 0;
        invalid_stream_destroys = 0;
        stream_sync_calls = 0;
        event_record_calls = 0;
        event_query_calls = 0;
        event_sync_calls = 0;
        fail_host_alloc_on = -1;
        fail_device_alloc_on = -1;
        fail_event_create_on = -1;
        events_start_pending = false;
        mock_free_vram = 8ull << 30;
        mock_total_vram = 8ull << 30;
        track_vram_usage = false;
        live_host_allocs.clear();
        live_device_allocs.clear();
        live_registered.clear();
        live_events.clear();
        live_streams.clear();
        pending_events.clear();
        event_streams.clear();
        on_event_sync = nullptr;
    }
};

inline State& state() {
    static State s;
    return s;
}
}  // namespace strata_ling32_mock_cuda

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorNotReady: return "device not ready";
    default: return "mock cuda error";
    }
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr, int) { if (val) *val = 48 * 1024; return cudaSuccess; }
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename... KA, typename... A>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, void (*)(KA...), A...) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) {
    if (prop) prop->unifiedAddressing = 1;
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (free_b) *free_b = s.mock_free_vram;
    if (total_b) *total_b = s.mock_total_vram;
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** p, size_t bytes) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.device_alloc_calls;
    if (s.fail_device_alloc_on == s.device_alloc_calls) return cudaErrorMemoryAllocation;
    void* q = std::calloc(bytes > 0 ? bytes : 1, 1);
    if (!q) return cudaErrorMemoryAllocation;
    s.live_device_allocs.insert(q);
    if (s.track_vram_usage) s.mock_free_vram = s.mock_free_vram > bytes ? s.mock_free_vram - bytes : 0;
    *p = q;
    return cudaSuccess;
}

inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.device_free_calls;
    s.live_device_allocs.erase(p);
    std::free(p);
    return cudaSuccess;
}

inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned /*flags*/) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.host_alloc_calls;
    if (s.fail_host_alloc_on == s.host_alloc_calls) return cudaErrorMemoryAllocation;
    void* q = nullptr;
    const size_t sz = bytes > 0 ? bytes : 4096;
    if (posix_memalign(&q, 4096, sz) != 0 || !q) return cudaErrorMemoryAllocation;
    std::memset(q, 0, sz);
    s.live_host_allocs.insert(q);
    *p = q;
    return cudaSuccess;
}

inline cudaError_t cudaFreeHost(void* p) {
    if (!p) return cudaSuccess;
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.host_free_calls;
    s.live_host_allocs.erase(p);
    std::free(p);
    return cudaSuccess;
}

inline cudaError_t cudaHostRegister(void* p, size_t /*bytes*/, unsigned /*flags*/) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.live_registered.insert(p);
    return cudaSuccess;
}

inline cudaError_t cudaHostUnregister(void* p) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.live_registered.erase(p);
    return cudaSuccess;
}

inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned /*flags*/) {
    *d = h;
    return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    if (n) std::memmove(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t = nullptr) {
    return cudaMemcpy(d, s, n, k);
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) {
    if (n) std::memset(d, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t = nullptr) {
    return cudaMemset(d, v, n);
}

inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* st, unsigned /*flags*/) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.stream_create_calls;
    auto* h = new CUstream_st{};
    s.live_streams.insert(h);
    *st = h;
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t st) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.stream_destroy_calls;
    if (!st || s.live_streams.erase(st) == 0) {
        ++s.invalid_stream_destroys;
        return cudaErrorUnknown;
    }
    delete st;
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t st) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.stream_sync_calls;
    for (auto it = s.pending_events.begin(); it != s.pending_events.end();) {
        auto es = s.event_streams.find(*it);
        if (es == s.event_streams.end() || es->second == st) it = s.pending_events.erase(it);
        else ++it;
    }
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }

inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned /*flags*/) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.event_create_calls;
    if (s.fail_event_create_on == s.event_create_calls) return cudaErrorMemoryAllocation;
    auto* h = new CUevent_st{};
    s.live_events.insert(h);
    *ev = h;
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t ev) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.event_destroy_calls;
    if (!ev || s.live_events.erase(ev) == 0) {
        ++s.invalid_event_destroys;
        return cudaErrorUnknown;
    }
    s.pending_events.erase(ev);
    s.event_streams.erase(ev);
    delete ev;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t st = nullptr) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.event_record_calls;
    if (ev) {
        s.event_streams[ev] = st;
        if (s.events_start_pending) s.pending_events.insert(ev);
        else s.pending_events.erase(ev);
    }
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
    std::function<void(cudaEvent_t)> cb;
    {
        auto& s = strata_ling32_mock_cuda::state();
        std::lock_guard<std::mutex> lk(s.mu);
        ++s.event_sync_calls;
        if (ev) s.pending_events.erase(ev);
        cb = s.on_event_sync;
    }
    if (cb) cb(ev);
    return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t ev) {
    auto& s = strata_ling32_mock_cuda::state();
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.event_query_calls;
    if (ev && s.pending_events.count(ev)) return cudaErrorNotReady;
    return cudaSuccess;
}
