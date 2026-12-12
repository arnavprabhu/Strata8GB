#pragma once
// Minimal mock CUDA runtime header for host-only compilation and runtime testing
// of engine/include/strata/core/on_device.hpp and engine/include/strata/core/gpu_handles.hpp.

#include <cstddef>
#include <string>
#include <vector>

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;

struct MockCudaStream { int id = 0; };
struct MockCudaEvent { int id = 0; };
struct MockCudaGraphExec { int id = 0; };

using cudaStream_t = MockCudaStream*;
using cudaEvent_t = MockCudaEvent*;
using cudaGraphExec_t = MockCudaGraphExec*;

struct MockCudaState {
    int current_device = 0;
    std::vector<std::string> log;
    void reset() {
        current_device = 0;
        log.clear();
    }
};

inline MockCudaState& mock_cuda_state() {
    static MockCudaState st;
    return st;
}

inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = mock_cuda_state().current_device;
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int dev) {
    mock_cuda_state().current_device = dev;
    mock_cuda_state().log.push_back("cudaSetDevice:" + std::to_string(dev));
    return cudaSuccess;
}

inline cudaError_t cudaFree(void* p) {
    (void) p;
    mock_cuda_state().log.push_back("cudaFree:dev=" + std::to_string(mock_cuda_state().current_device));
    return cudaSuccess;
}

inline cudaError_t cudaFreeHost(void* p) {
    (void) p;
    mock_cuda_state().log.push_back("cudaFreeHost:dev=" + std::to_string(mock_cuda_state().current_device));
    return cudaSuccess;
}

inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    mock_cuda_state().log.push_back("cudaStreamSynchronize:" + std::to_string(s ? s->id : -1) +
                                    ":dev=" + std::to_string(mock_cuda_state().current_device));
    return cudaSuccess;
}

inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    mock_cuda_state().log.push_back("cudaStreamDestroy:" + std::to_string(s ? s->id : -1) +
                                    ":dev=" + std::to_string(mock_cuda_state().current_device));
    return cudaSuccess;
}

inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    mock_cuda_state().log.push_back("cudaEventDestroy:" + std::to_string(e ? e->id : -1) +
                                    ":dev=" + std::to_string(mock_cuda_state().current_device));
    return cudaSuccess;
}

inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t g) {
    mock_cuda_state().log.push_back("cudaGraphExecDestroy:" + std::to_string(g ? g->id : -1) +
                                    ":dev=" + std::to_string(mock_cuda_state().current_device));
    return cudaSuccess;
}
