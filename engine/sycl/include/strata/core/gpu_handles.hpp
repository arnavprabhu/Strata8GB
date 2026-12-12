#pragma once
// SYCL move-only RAII wrappers for USM device buffers, host buffers, polled host buffers,
// queues, events, and executable command graphs.
//
// Every teardown operation selects the bound device via non-throwing OnDevice and isolates
// SYCL exceptions per resource so one failed free/wait/destroy never aborts other releases.

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include "strata/core/on_device.hpp"
#include "strata/core/raii_handle.hpp"
#include "strata/sycl_queue.hpp"

namespace strata::core {

struct SyclHandleBackend {
    using ContextHandle = sycl::queue*;
    using StreamType = dpct::queue_ptr;
    using EventType = dpct::event_ptr;
    using GraphExecType = dpct::experimental::command_graph_exec_ptr;

    static sycl::queue* resolve_queue(ContextHandle q) noexcept {
        if (q != nullptr) return q;
        try {
            return &dpct::get_in_order_queue();
        } catch (...) {
            return nullptr;
        }
    }

    static void free_buffer(DeviceBufferKind, void* ptr, int device, ContextHandle q, const PreFreeHook& hook) noexcept {
        const OnDevice on_dev(device);
        if (hook) {
            try {
                hook(ptr);
            } catch (...) {
            }
        }
        sycl::queue* target = resolve_queue(q);
        if (target == nullptr) return;
        try {
            sycl::free(ptr, *target);
        } catch (...) {
        }
    }

    static void free_buffer(HostBufferKind, void* ptr, int device, ContextHandle q, const PreFreeHook& hook) noexcept {
        const OnDevice on_dev(device);
        if (hook) {
            try {
                hook(ptr);
            } catch (...) {
            }
        }
        sycl::queue* target = resolve_queue(q);
        if (target == nullptr) return;
        try {
            sycl::free(ptr, *target);
        } catch (...) {
        }
    }

    static void free_buffer(PolledHostBufferKind, void* ptr, int device, ContextHandle q, const PreFreeHook& hook) noexcept {
        const OnDevice on_dev(device);
        if (hook) {
            try {
                hook(ptr);
            } catch (...) {
            }
        }
        sycl::queue* target = resolve_queue(q);
        if (target == nullptr) return;
        try {
            strata::host_free_polled(ptr, *target);
        } catch (...) {
        }
    }

    static bool is_non_destroyable_stream(StreamType q) noexcept {
        if (q == nullptr) return true;
        try {
            return q == &dpct::get_in_order_queue();
        } catch (...) {
            return false;
        }
    }

    static void sync_stream(StreamType q, int device) noexcept {
        if (q == nullptr) return;
        const OnDevice on_dev(device);
        try {
            q->wait();
        } catch (...) {
        }
    }

    static void destroy_stream(StreamType q, int device) noexcept {
        if (q == nullptr) return;
        const OnDevice on_dev(device);
        if (is_non_destroyable_stream(q)) return;
        try {
            sycl::queue* tmp = q;
            dpct::get_current_device().destroy_queue(tmp);
        } catch (...) {
        }
    }

    static void destroy_event(EventType e, int device) noexcept {
        if (e == nullptr) return;
        const OnDevice on_dev(device);
        try {
            dpct::destroy_event(e);
        } catch (...) {
        }
    }

    static void destroy_graph_exec(GraphExecType g, int device) noexcept {
        if (g == nullptr) return;
        const OnDevice on_dev(device);
        try {
            delete g;
        } catch (...) {
        }
    }
};

template <typename T = void>
using DeviceBuffer = BufferHandle<T, SyclHandleBackend, DeviceBufferKind>;

template <typename T = void>
using HostBuffer = BufferHandle<T, SyclHandleBackend, HostBufferKind>;

template <typename T = void>
using PolledHostBuffer = BufferHandle<T, SyclHandleBackend, PolledHostBufferKind>;

using GpuStream = StreamHandle<SyclHandleBackend>;
using GpuEvent = EventHandle<SyclHandleBackend>;
using GpuGraphExec = GraphExecHandle<SyclHandleBackend>;

/// Helper for allocations created by strata::malloc_device_guarded(): attaches
/// strata::device_alloc_unregister so the address registry is always cleaned before sycl::free.
template <typename T>
inline void adopt_guarded(DeviceBuffer<T>& buf, T* ptr, int device = -1, sycl::queue* q = nullptr) noexcept {
    buf.adopt(ptr, device, q, [](void* p) { strata::device_alloc_unregister(p); });
}

}  // namespace strata::core
