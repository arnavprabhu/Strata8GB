// engine/include/strata/inkling2/ink_topk_guard.hpp
// Guarded top-k scratch preparation and readiness checks for Inkling2 candidate logit emission.
// Pure C++ header so both CUDA translation units and CPU-only unit tests share the exact logic.
#pragma once

#include <string>

namespace strata::ink {

// Returns true iff top-k host staging buffers are non-null for a non-empty candidate batch.
template <typename TopkScratch>
inline bool ink_topk_buffers_ready(const TopkScratch& topk, int n_cand) noexcept {
    return n_cand > 0 && topk.h_out != nullptr && topk.h_fin != nullptr;
}

// Ensures top-k scratch capacity and non-null host staging buffers before launching `run_fn`.
// Returns true only when ensure() succeeded, both host buffers are non-null, and run_fn()
// returned true; otherwise sets a non-empty error message in `err` and returns false so
// callers never invoke unpack_cands on null buffers.
template <typename TopkScratch, typename RunFn>
inline bool ink_topk_prepare_and_run(
    TopkScratch& topk,
    int n_cand,
    RunFn&& run_fn,
    std::string& err) {
    if (n_cand <= 0) return true;
    if (!topk.ensure(n_cand) || !ink_topk_buffers_ready(topk, n_cand)) {
        err = "no memory for the candidate scratch";
        return false;
    }
    if (!run_fn()) {
        if (err.empty()) err = "CUDA top-k candidate execution failed";
        return false;
    }
    if (!ink_topk_buffers_ready(topk, n_cand)) {
        err = "no memory for the candidate scratch";
        return false;
    }
    return true;
}

}  // namespace strata::ink
