#pragma once
// Minimal mock pinned.hpp for host-only header testing.
#include "cuda_runtime.h"

namespace strata::core {
inline void host_free_polled(void* p) noexcept {
    (void) p;
    mock_cuda_state().log.push_back("host_free_polled:dev=" + std::to_string(mock_cuda_state().current_device));
}
} // namespace strata::core
