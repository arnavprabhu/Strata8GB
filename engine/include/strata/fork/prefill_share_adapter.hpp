// include/strata/fork/prefill_share_adapter.hpp - Strata8GB fork-owned CPU prefill share pinned-buffer helpers.
// Consolidates guarded pinned allocation, OOM teardown, and pre-pinning out of upstream src/prefill/prefill.cpp.
#pragma once

#include "strata/core/pin_budget.hpp"
#include "strata/prefill/share_rules.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>

namespace strata::fork {

/// Free all CPU-share pinned buffers and disable CPU sharing for this Prefill instance (init-time path).
template <typename ImplT>
inline void disable_cpu_share_init(ImplT& m, const char* what) {
    m.cpu_dead = true;
    if (m.cpu_x != nullptr) { strata::core::host_free_tracked(m.cpu_x); m.cpu_x = nullptr; m.cpu_x_n = 0; }
    if (m.cpu_rows != nullptr) { strata::core::host_free_tracked(m.cpu_rows); m.cpu_rows = nullptr; m.cpu_rows_n = 0; }
    if (m.cpu_ones != nullptr) { strata::core::host_free_tracked(m.cpu_ones); m.cpu_ones = nullptr; m.cpu_ones_n = 0; }
    std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                         "(pinned memory budget or RAM is short); the GPU streams every expert\n", what);
}

/// Pre-pin CPU-share activation, rows, and row-scale buffers at Prefill::init time.
/// When `allow_grow` is true, existing buffers smaller than `want` are freed and reallocated;
/// when false (kfd_quiet), any non-null buffer is kept as-is.
/// When `init_stream` is true, also initializes the async D2H stream and events on success.
template <typename ImplT>
inline void prepin_cpu_share_buffers(ImplT& m, size_t x_want, size_t rows_want, size_t ones_want,
                                     bool allow_grow, bool init_stream) {
    const char* failed_what = nullptr;
    auto pin = [&](float*& p, size_t& n, size_t want, const char* what) -> bool {
        if (allow_grow) {
            if (p != nullptr && n >= want) return true;
            if (p != nullptr) { strata::core::host_free_tracked(p); p = nullptr; n = 0; }
        } else {
            if (p != nullptr) return true;
        }
        if (strata::core::host_alloc_optional((void**) &p, want * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
            n = want;
            return true;
        }
        p = nullptr;
        n = 0;
        failed_what = what;
        return false;
    };
    const bool ok_x = pin(m.cpu_x, m.cpu_x_n, x_want, "the activation buffer");
    const bool ok_rows = ok_x && pin(m.cpu_rows, m.cpu_rows_n, rows_want, "the rows buffer");
    const bool ones_new = allow_grow ? (m.cpu_ones == nullptr || m.cpu_ones_n < ones_want) : (m.cpu_ones == nullptr);
    const bool ok_ones = ok_rows && pin(m.cpu_ones, m.cpu_ones_n, ones_want, "the row scales buffer");
    if (!ok_ones) {
        disable_cpu_share_init(m, failed_what);
        return;
    }
    if (ones_new && m.cpu_ones != nullptr) std::fill(m.cpu_ones, m.cpu_ones + ones_want, 1.0f);
    if (init_stream && !m.cpu_x_stream) {
        if (cudaStreamCreateWithFlags(&m.cpu_x_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&m.cpu_x_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m.cpu_x_done, cudaEventDisableTiming) != cudaSuccess) {
            if (m.cpu_x_stream) { (void) cudaStreamDestroy(m.cpu_x_stream); m.cpu_x_stream = nullptr; }
            if (m.cpu_x_ready) { (void) cudaEventDestroy(m.cpu_x_ready); m.cpu_x_ready = nullptr; }
            if (m.cpu_x_done) { (void) cudaEventDestroy(m.cpu_x_done); m.cpu_x_done = nullptr; }
            (void) cudaGetLastError();
        }
    }
}

/// Disable CPU sharing mid-run after a pinned allocation failure, releasing remaining pinned buffers once idle.
template <typename ImplT>
inline void disable_cpu_share_runtime(ImplT& m, bool& cpu_maybe, const char* what) {
    m.cpu_dead = true;
    cpu_maybe = false;
    const bool freed = strata::prefill::share_rules::release_share_pinned(
        m.cpu_x, m.cpu_x_n, m.cpu_rows, m.cpu_rows_n, m.cpu_ones, m.cpu_ones_n,
        [&]() -> bool {
            bool ok = true;
            if (m.cpu_x_stream != nullptr && cudaStreamSynchronize(m.cpu_x_stream) != cudaSuccess) ok = false;
            if (m.cs != nullptr && cudaStreamSynchronize(m.cs) != cudaSuccess) ok = false;
            if (!ok) (void) cudaGetLastError();
            return ok;
        },
        [](float* p) { strata::core::host_free_tracked(p); });
    std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                         "(pinned memory budget or RAM is short); the GPU streams every expert%s\n", what,
                 freed ? "" : " (its other pinned buffers are kept until the prompt path is released: "
                              "a copy could not be confirmed done)");
}

/// Ensure a single CPU-share pinned float buffer has at least `want` elements; disables CPU share on OOM.
template <typename ImplT>
inline bool ensure_cpu_share_buf(ImplT& m, bool& cpu_maybe, float*& p, size_t& n, size_t want,
                                 const char* what, bool fill_ones = false) {
    if (n >= want) return true;
    if (p) strata::core::host_free_tracked(p);
    p = nullptr;
    n = 0;
    if (strata::core::host_alloc_optional((void**) &p, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        p = nullptr;
        disable_cpu_share_runtime(m, cpu_maybe, what);
        return false;
    }
    if (fill_ones) std::fill(p, p + want, 1.0f);
    n = want;
    return true;
}

}  // namespace strata::fork
