// src/q4lite/q4_elastic_pin_plan.hpp - pure retry-budget helper for ElasticExperts::init.
// No CUDA or HIP dependencies (unit test: tests/q4lite/q4_elastic_pin_plan_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::q4lite {

// Compute the next retry RAM budget after pinning `held` bytes failed.
// Returns 0 when `held` is below the 256 MiB floor (caller aborts).
// Otherwise shrinks by 15% (held / 6) or at least 512 MiB, capping the step at
// held / 2 so values in [256 MiB, 512 MiB] neither underflow uint64_t nor wrap
// to 0 (which ElasticExperts::init treats as unlimited RAM).
inline uint64_t elastic_retry_budget(uint64_t held) {
    if (held < (256ull << 20)) return 0;
    const uint64_t step = std::max<uint64_t>(held / 6, std::min<uint64_t>(512ull << 20, held / 2));
    return held - step;
}

}  // namespace strata::q4lite
