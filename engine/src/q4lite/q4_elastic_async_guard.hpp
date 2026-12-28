// src/q4lite/q4_elastic_async_guard.hpp - pure async-drain dirty predicate and scope-exit
// republish guard for ElasticExperts::take.
// Header-only and free of CUDA / HIP headers so CPU-only test runners compile and execute it
// without a GPU (unit test: tests/q4lite/q4_elastic_async_guard_test.cpp).
#pragma once

#include <utility>

namespace strata::q4lite {

/// State machine phases for non-blocking async expert swaps (STRATA_Q4_ASYNC_ELASTIC).
enum class ElasticAsyncState {
    Idle,
    UsageInFlight,
    DemoteCopy,
    PromoteCopy,
    FinalizeA,
};

/// Returns true when draining `st` completes in-flight swaps that mutate `off[]` / `end[]`
/// and therefore require a subsequent `publish()` to resynchronize host/device slab tables.
constexpr bool async_drain_needs_republish(ElasticAsyncState st, bool has_active_swaps = true) noexcept {
    if (!has_active_swaps) return false;
    return st == ElasticAsyncState::DemoteCopy ||
           st == ElasticAsyncState::PromoteCopy ||
           st == ElasticAsyncState::FinalizeA;
}

/// Scope-exit guard that invokes `fn()` on destruction unless dismissed (or constructed inactive).
template <class Fn>
class AsyncRepublishGuard {
public:
    AsyncRepublishGuard(bool active, Fn fn) noexcept : active_(active), fn_(std::move(fn)) {}
    AsyncRepublishGuard(const AsyncRepublishGuard&) = delete;
    AsyncRepublishGuard& operator=(const AsyncRepublishGuard&) = delete;
    AsyncRepublishGuard(AsyncRepublishGuard&& other) noexcept
        : active_(other.active_), fn_(std::move(other.fn_)) {
        other.active_ = false;
    }
    AsyncRepublishGuard& operator=(AsyncRepublishGuard&&) = delete;

    ~AsyncRepublishGuard() {
        if (active_) fn_();
    }

    void dismiss() noexcept { active_ = false; }
    bool active() const noexcept { return active_; }

private:
    bool active_ = false;
    Fn fn_;
};

template <class Fn>
AsyncRepublishGuard<Fn> make_async_republish_guard(bool active, Fn fn) noexcept {
    return AsyncRepublishGuard<Fn>(active, std::move(fn));
}

}  // namespace strata::q4lite
