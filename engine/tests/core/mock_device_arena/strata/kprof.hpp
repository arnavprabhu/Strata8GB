#pragma once
// Minimal mock strata/kprof.hpp for host-only testing of engine/sycl/src/core/device.dp.cpp.

#include <sycl/sycl.hpp>

namespace strata::kprof {

inline sycl::queue* kp(sycl::queue* q, const char*, const char*, int) { return q; }

}  // namespace strata::kprof
