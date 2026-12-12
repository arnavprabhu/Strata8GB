// strata/qwen35/host_pin.hpp - pinned host buffers strata-q36 can run without (the --kv-resident host KV, the GDN
// checkpoints), next to the ones it cannot (strata/core/pin_budget.hpp's host_alloc_guarded).
//
// An optional buffer is pinned when the budget has room and is pageable otherwise.  It must never spend the headroom
// the engine holds for its required buffers: host_alloc_guarded hands that headroom back on a refusal and retries, so
// an optional buffer allocated through it takes the reserve and leaves the next required buffer (the expert staging,
// h_h / cpu_out) nothing.  pin_alloc_optional charges the same (test) budget and never touches the reserves.
//
// The same semantics as host_alloc_optional / host_free_tracked in the pending pin_budget.hpp change (#22), under
// q36's own names so this header builds with or without it.
#pragma once

#include "strata/core/pin_budget.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace strata::qwen35 {

/// cudaHostAlloc for an optional pinned buffer: charged to the (test) pin budget, never releases the reserves.
inline cudaError_t pin_alloc_optional(void** p, size_t bytes, unsigned flags) {
    auto& s = strata::core::pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    const cudaError_t e = strata::core::pin_detail::alloc_locked(s, p, bytes, flags);
    if (e != cudaSuccess) (void) cudaGetLastError();
    return e;
}

/// cudaFreeHost for a buffer from pin_alloc_optional or host_alloc_guarded: uncharges the (test) pin budget.
inline void pin_free_tracked(void* p) {
    if (p == nullptr) return;
    auto& s = strata::core::pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    strata::core::pin_detail::free_locked(s, p);
}

/// Page-aligned (4096 B) pageable host memory, so a later cudaHostRegister of a slice is page aligned.
inline void* alloc_aligned_host(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    return _aligned_malloc(bytes, 4096);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
    return p;
#endif
}

inline void free_aligned_host(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

/// One optional host buffer: pinned when the budget allows it, else page-aligned pageable.  Zeroed.  nullptr only when
/// the host has no memory at all.
inline void* host_alloc_optional_or_pageable(size_t bytes, bool& pinned) {
    pinned = false;
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (pin_alloc_optional(&p, bytes, cudaHostAllocDefault) == cudaSuccess) {
        pinned = true;
    } else {
        p = alloc_aligned_host(bytes);
        if (p == nullptr) return nullptr;
    }
    std::memset(p, 0, bytes);
    return p;
}

inline void host_free_optional(void* p, bool pinned) {
    if (p == nullptr) return;
    if (pinned) pin_free_tracked(p);
    else free_aligned_host(p);
}

}  // namespace strata::qwen35
