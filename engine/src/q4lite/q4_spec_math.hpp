// src/q4lite/q4_spec_math.hpp - Host/device finite-check and normalization helpers for q4lite speculative probability kernels.
#pragma once

#include <cmath>

namespace strata::q4lite {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q4_SPEC_HD __host__ __device__
#else
#define STRATA_Q4_SPEC_HD
#endif

STRATA_Q4_SPEC_HD inline bool q4_spec_is_finite(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Normalize top-1 softmax probability from reduced exp-sum `sum` over `n` logits.
// Returns 0.0f when `n <= 0`, when any logit was non-finite, or when `sum` is non-finite or <= 0.0f.
// Clamps valid outputs to [0.0f, 1.0f].
STRATA_Q4_SPEC_HD inline float q4_top1_prob_from_sum(int n, float sum, bool any_nonfinite = false) {
    if (n <= 0 || any_nonfinite || !q4_spec_is_finite(sum) || !(sum > 0.0f)) {
        return 0.0f;
    }
    if (sum <= 1.0f) return 1.0f;
    const float p = 1.0f / sum;
    if (!q4_spec_is_finite(p) || p <= 0.0f) return 0.0f;
    return p > 1.0f ? 1.0f : p;
}

// Scalar host/device reference for one logits row lg[0..n) matching top1_prob_kernel's guard and normalization rule.
STRATA_Q4_SPEC_HD inline float q4_top1_prob_row(const float* lg, int n) {
    if (n <= 0 || lg == nullptr) return 0.0f;
    float mx = lg[0];
    if (!q4_spec_is_finite(mx)) return 0.0f;
    for (int i = 1; i < n; ++i) {
        const float x = lg[i];
        if (!q4_spec_is_finite(x)) return 0.0f;
        if (x > mx) mx = x;
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        sum += ::expf(lg[i] - mx);
#else
        sum += std::exp(lg[i] - mx);
#endif
    }
    return q4_top1_prob_from_sum(n, sum, false);
}

#undef STRATA_Q4_SPEC_HD

}  // namespace strata::q4lite
