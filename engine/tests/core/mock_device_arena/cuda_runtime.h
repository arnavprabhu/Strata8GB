#pragma once
// Minimal mock CUDA runtime header for host-only testing of engine/src/core/device.cu (DeviceArena).

#include <cstddef>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorLaunchFailure = 719;
constexpr cudaError_t cudaErrorIllegalAddress = 700;

struct cudaDeviceProp {
    char name[256] = "MockGPU";
    int major = 8;
    int minor = 9;
    int multiProcessorCount = 16;
    size_t totalGlobalMem = 8ull << 30;
    int warpSize = 32;
    char gcnArchName[64] = "";
};

struct cudaFuncAttributes {
    int binaryVersion = 89;
};

namespace mock_device_arena_cuda {

struct State {
    int current_device = 0;
    int device_count = 4;
    cudaError_t next_last_error = cudaSuccess;
    cudaError_t next_sync_error = cudaSuccess;
    int launch_count = 0;
    std::map<void*, int> live_allocs;  // ptr -> owning device ordinal
    std::vector<std::string> log;

    void reset() {
        current_device = 0;
        device_count = 4;
        next_last_error = cudaSuccess;
        next_sync_error = cudaSuccess;
        launch_count = 0;
        live_allocs.clear();
        log.clear();
    }
};

inline State& state() {
    static State st;
    return st;
}

}  // namespace mock_device_arena_cuda

inline const char* cudaGetErrorString(cudaError_t e) {
    if (e == cudaSuccess) return "no error";
    if (e == cudaErrorLaunchFailure) return "unspecified launch failure";
    if (e == cudaErrorIllegalAddress) return "an illegal memory access was encountered";
    return "mock cuda error";
}

inline cudaError_t cudaGetDeviceCount(int* count) {
    if (count) *count = mock_device_arena_cuda::state().device_count;
    return cudaSuccess;
}

inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = mock_device_arena_cuda::state().current_device;
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int dev) {
    mock_device_arena_cuda::state().current_device = dev;
    mock_device_arena_cuda::state().log.push_back("cudaSetDevice:" + std::to_string(dev));
    return cudaSuccess;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) {
    (void) dev;
    if (prop) *prop = cudaDeviceProp{};
    return cudaSuccess;
}

inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    if (free_b) *free_b = 6ull << 30;
    if (total_b) *total_b = 8ull << 30;
    return cudaSuccess;
}

inline cudaError_t cudaDriverGetVersion(int* v) {
    if (v) *v = 12040;
    return cudaSuccess;
}

inline cudaError_t cudaRuntimeGetVersion(int* v) {
    if (v) *v = 12040;
    return cudaSuccess;
}

template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T) {
    if (attr) *attr = cudaFuncAttributes{};
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** p, size_t bytes) {
    void* mem = std::malloc(bytes ? bytes : 1);
    if (!mem) return 2;
    *p = mem;
    auto& st = mock_device_arena_cuda::state();
    st.live_allocs[mem] = st.current_device;
    st.log.push_back("cudaMalloc:dev=" + std::to_string(st.current_device));
    return cudaSuccess;
}

inline cudaError_t cudaFree(void* p) {
    auto& st = mock_device_arena_cuda::state();
    st.log.push_back("cudaFree:dev=" + std::to_string(st.current_device));
    if (p) {
        st.live_allocs.erase(p);
        std::free(p);
    }
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() {
    auto& st = mock_device_arena_cuda::state();
    const cudaError_t e = st.next_last_error;
    st.next_last_error = cudaSuccess;
    return e;
}

inline cudaError_t cudaDeviceSynchronize() {
    auto& st = mock_device_arena_cuda::state();
    st.log.push_back("cudaDeviceSynchronize:dev=" + std::to_string(st.current_device));
    const cudaError_t e = st.next_sync_error;
    st.next_sync_error = cudaSuccess;
    return e;
}
