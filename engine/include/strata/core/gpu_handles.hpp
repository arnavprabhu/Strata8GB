#pragma once
// CUDA / HIP move-only RAII wrappers for device buffers, pinned host buffers,
// streams, events, and executable graphs.

#include <cuda_runtime.h>

#include "strata/core/on_device.hpp"
#include "strata/core/raii_handle.hpp"

namespace strata::core {

struct CudaHandleBackend {
    struct ContextHandle {};
    using StreamType = cudaStream_t;
    using EventType = cudaEvent_t;
    using GraphExecType = cudaGraphExec_t;

    static void free_buffer(DeviceBufferKind, void* ptr, int device, ContextHandle, const PreFreeHook& hook) noexcept {
        const OnDevice on_dev(device);
        if (hook) hook(ptr);
        (void) cudaFree(ptr);
    }

    static void free_buffer(HostBufferKind, void* ptr, int device, ContextHandle, const PreFreeHook& hook) noexcept {
        const OnDevice on_dev(device);
        if (hook) hook(ptr);
        (void) cudaFreeHost(ptr);
    }

    static void free_buffer(PolledHostBufferKind, void* ptr, int device, ContextHandle, const PreFreeHook& hook) noexcept {
        const OnDevice on_dev(device);
        if (hook) hook(ptr);
        (void) cudaFreeHost(ptr);
    }

    static bool is_non_destroyable_stream(StreamType) noexcept { return false; }

    static void sync_stream(StreamType s, int device) noexcept {
        const OnDevice on_dev(device);
        (void) cudaStreamSynchronize(s);
    }

    static void destroy_stream(StreamType s, int device) noexcept {
        const OnDevice on_dev(device);
        (void) cudaStreamDestroy(s);
    }

    static void destroy_event(EventType e, int device) noexcept {
        const OnDevice on_dev(device);
        (void) cudaEventDestroy(e);
    }

    static void destroy_graph_exec(GraphExecType g, int device) noexcept {
        const OnDevice on_dev(device);
        (void) cudaGraphExecDestroy(g);
    }
};

template <typename T = void>
using DeviceBuffer = BufferHandle<T, CudaHandleBackend, DeviceBufferKind>;

template <typename T = void>
using HostBuffer = BufferHandle<T, CudaHandleBackend, HostBufferKind>;

template <typename T = void>
using PolledHostBuffer = BufferHandle<T, CudaHandleBackend, PolledHostBufferKind>;

using GpuStream = StreamHandle<CudaHandleBackend>;
using GpuEvent = EventHandle<CudaHandleBackend>;
using GpuGraphExec = GraphExecHandle<CudaHandleBackend>;

}  // namespace strata::core
