// engine/include/strata/inkling2/hybrid_wake_gate.hpp
// Shared seq_cst spin-to-sleep wake gate for HIP and CUDA hybrid CPU expert worker pools.
//
// Preserves a mutex-free fast path during active decode (when sleeping_ == 0) while enforcing a
// std::memory_order_seq_cst total order between:
//   - Producer: gen_.fetch_add(1, seq_cst) -> sleeping_.load(seq_cst)
//   - Worker:   sleeping_.fetch_add(1, seq_cst) -> gen_.load(seq_cst) (under mu_)
// so StoreLoad reordering on x86-64 or ARM64 can never cause a lost wakeup.
//
// Pure standard C++ header with zero HIP, CUDA, or SYCL dependencies.
// MIT License - Copyright (c) 2026 Strata contributors.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace strata::inkling2 {

class HybridWakeGate {
public:
    HybridWakeGate() = default;
    HybridWakeGate(const HybridWakeGate&) = delete;
    HybridWakeGate& operator=(const HybridWakeGate&) = delete;
    HybridWakeGate(HybridWakeGate&&) = delete;
    HybridWakeGate& operator=(HybridWakeGate&&) = delete;

    // Reset state before spawning workers (must be called when no workers are running).
    void reset() noexcept {
        stop_.store(false, std::memory_order_seq_cst);
        gen_.store(0, std::memory_order_seq_cst);
        sleeping_.store(0, std::memory_order_seq_cst);
    }

    // Lock-free generation load for worker spin loops (pairs with seq_cst publish).
    uint64_t generation() const noexcept {
        return gen_.load(std::memory_order_acquire);
    }

    bool stop_requested() const noexcept {
        return stop_.load(std::memory_order_acquire);
    }

    int sleeping_count() const noexcept {
        return sleeping_.load(std::memory_order_acquire);
    }

    // Publish the next work generation and wake sleeping workers if any.
    // Fast path: when sleeping_ == 0, acquires no mutex.
    uint64_t publish_and_wake() {
        const uint64_t next = gen_.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        return next;
    }

    // Transition a worker from spinning to sleeping until gen_ != seen or stop_ is set.
    // Returns the observed generation on wakeup.
    uint64_t wait_for_generation(uint64_t seen) {
        std::unique_lock<std::mutex> lk(mu_);
        sleeping_.fetch_add(1, std::memory_order_seq_cst);
        uint64_t cur = gen_.load(std::memory_order_seq_cst);
        if (cur == seen && !stop_.load(std::memory_order_seq_cst)) {
            cv_.wait(lk, [&]() {
                cur = gen_.load(std::memory_order_seq_cst);
                return cur != seen || stop_.load(std::memory_order_seq_cst);
            });
        }
        sleeping_.fetch_sub(1, std::memory_order_seq_cst);
        return cur;
    }

    // Signal shutdown and unconditionally wake all waiting workers.
    void request_stop() {
        stop_.store(true, std::memory_order_seq_cst);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

private:
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace strata::inkling2
