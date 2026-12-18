#pragma once
// Minimal mock strata/sycl_queue.hpp for host-only testing of engine/sycl/src/core/device.dp.cpp.

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdlib>

namespace strata {

inline void device_alloc_register(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    auto& st = mock_device_arena_sycl::state();
    st.registered_allocs.insert(p);
    st.log.push_back("device_alloc_register:dev=" + std::to_string(st.current_device));
}

inline void device_alloc_unregister(const void* p) {
    if (p == nullptr) return;
    auto& st = mock_device_arena_sycl::state();
    st.registered_allocs.erase(p);
    st.log.push_back("device_alloc_unregister:dev=" + std::to_string(st.current_device));
}

inline void* malloc_device_guarded(size_t bytes, sycl::queue& q, const char* = "device buffer") {
    void* mem = std::malloc(bytes ? bytes : 1);
    if (!mem) return nullptr;
    auto& st = mock_device_arena_sycl::state();
    st.live_allocs[mem] = q.device_id;
    st.log.push_back("malloc_device_guarded:q_dev=" + std::to_string(q.device_id) +
                     ":cur_dev=" + std::to_string(st.current_device));
    device_alloc_register(mem, bytes);
    return mem;
}

}  // namespace strata
