#pragma once
// Minimal mock strata/sycl_queue.hpp for host-only testing of SYCL RAII wrappers.

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

namespace strata {
inline void device_alloc_unregister(void* p) noexcept {
    (void) p;
    mock_sycl::state().log.push_back("device_alloc_unregister:dev=" +
                                     std::to_string(mock_sycl::state().current_device));
}
inline void host_free_polled(void* p, sycl::queue& q) {
    (void) p;
    mock_sycl::state().log.push_back("host_free_polled:q=" + std::to_string(q.id) +
                                     ":dev=" + std::to_string(mock_sycl::state().current_device));
}
} // namespace strata
