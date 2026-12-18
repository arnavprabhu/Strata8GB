// include/strata/core/session_drain.hpp - Backend-agnostic bounded queue drain, cooperative doorbell abort,
// and RAII drain guard for session_loop / session_run_token error recovery.
//
// Header-only and free of CUDA/SYCL headers so both backends and CPU unit tests share the exact same logic.
#pragma once

#include "strata/kernels/elementwise.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <thread>
#include <utility>

namespace strata::core {

/// Result of a single non-blocking queue/stream readiness poll during bounded drain.
enum class DrainPollResult {
    Ready,  ///< All previously submitted work on the queue/stream has completed.
    Busy,   ///< Work is still in flight; keep polling until the deadline.
    Fault,  ///< The queue/stream or device reported an error (do not block).
};

/// Default deadline (ms) for draining a queue/stream on an error or cooperative abort path.
inline constexpr int kDefaultDrainTimeoutMs = 2000;

/// Polls `poll_fn()` up to `timeout_ms` without blocking indefinitely on a wedged GPU.
/// Once `poll_fn()` reports `Ready`, calls `finish_fn()` (e.g. `cs->wait()` on SYCL or no-op on CUDA).
/// Catches `std::exception` (including `sycl::exception`) so cleanup never aborts or skips
/// thread-affinity restoration; `on_exception_fn(exc)` lets SYCL mark `device_is_lost()`.
/// Returns true iff the queue/stream drained cleanly and `device_lost_fn()` is false.
template <typename PollFn, typename FinishFn, typename DeviceLostFn, typename OnExceptionFn>
bool bounded_drain(PollFn&& poll_fn, FinishFn&& finish_fn, DeviceLostFn&& device_lost_fn,
                   OnExceptionFn&& on_exception_fn, int timeout_ms = kDefaultDrainTimeoutMs) noexcept {
    try {
        if (device_lost_fn()) return false;
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms < 0 ? 0 : timeout_ms);
        uint32_t spins = 0;
        for (;;) {
            const DrainPollResult r = poll_fn();
            if (r == DrainPollResult::Ready) {
                finish_fn();
                return !device_lost_fn();
            }
            if (r == DrainPollResult::Fault || device_lost_fn()) {
                return false;
            }
            if (Clock::now() >= deadline) {
                if (poll_fn() == DrainPollResult::Ready) {
                    finish_fn();
                    return !device_lost_fn();
                }
                return false;
            }
            if (++spins < 64u) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    } catch (const std::exception& exc) {
        try {
            on_exception_fn(exc);
        } catch (...) {
        }
        return false;
    } catch (...) {
        return false;
    }
}

/// Writes `strata::kernels::kDoorbellAbort` to `*flag` with fences before and after so any
/// waiting `doorbell_wait_kernel` exits immediately, then runs a bounded drain.
/// If the drain fails (timeout, fault, exception, or lost device), poisons both `session` and `tg`.
/// Returns true iff the queue/stream drained cleanly.
template <typename SessionT, typename TokenGraphT, typename FenceFn, typename DrainFn>
bool abort_and_drain_token_graph(volatile uint32_t* flag, FenceFn&& fence_fn, DrainFn&& drain_fn,
                                 SessionT& session, TokenGraphT& tg) noexcept {
    if (flag != nullptr) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        fence_fn();
        *flag = strata::kernels::kDoorbellAbort;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        fence_fn();
    }
    const bool drained = drain_fn();
    if (!drained) {
        session.mark_poisoned();
        tg.poisoned = true;
    }
    return drained;
}

/// RAII drain guard for `session_loop`. Construct AFTER `LocalFree` so its destructor runs
/// BEFORE `LocalFree::~LocalFree()` destroys `probe` or frees `y_miss`.
/// Arm right before the first asynchronous submission and disarm right after the final sync
/// succeeds so the normal error-free path adds zero extra synchronizations.
template <typename SessionT, typename ScratchT, typename DrainFn>
class SessionLoopDrainGuard {
public:
    SessionLoopDrainGuard(SessionT& session, ScratchT& scratch, DrainFn drain_fn)
        : session_(session), scratch_(scratch), drain_fn_(std::move(drain_fn)) {}

    SessionLoopDrainGuard(const SessionLoopDrainGuard&) = delete;
    SessionLoopDrainGuard& operator=(const SessionLoopDrainGuard&) = delete;

    void arm() noexcept { armed_ = true; }
    void disarm() noexcept { armed_ = false; }

    ~SessionLoopDrainGuard() noexcept {
        if (!armed_) return;
        const bool drained = drain_fn_();
        if (!drained) {
            session_.mark_poisoned();
            scratch_.poisoned = true;
        }
    }

private:
    SessionT& session_;
    ScratchT& scratch_;
    DrainFn drain_fn_;
    bool armed_ = false;
};

template <typename SessionT, typename ScratchT, typename DrainFn>
SessionLoopDrainGuard<SessionT, ScratchT, DrainFn> make_session_loop_drain_guard(
    SessionT& session, ScratchT& scratch, DrainFn&& drain_fn) {
    return SessionLoopDrainGuard<SessionT, ScratchT, DrainFn>(session, scratch, std::forward<DrainFn>(drain_fn));
}

}  // namespace strata::core
