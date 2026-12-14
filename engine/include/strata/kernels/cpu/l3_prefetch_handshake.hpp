// include/strata/kernels/cpu/l3_prefetch_handshake.hpp - shared header-only atomic L3 prefetch drain handshake.
//
// Used by hy4_cpu_experts.cpp (CpuExperts::prefetch_experts), ink_hybrid.cuh (InkHybridEngine::kick_l3_prefetch),
// and l3_prefetch_sync_test.cpp so ThreadSanitizer exercises the exact production pf_abort / pf_active / pf_gen
// protocol without requiring CUDA, HIP, or SYCL toolchains.
#pragma once

#include <atomic>
#include <cstdint>

namespace strata::kernels::cpu {

template <typename GenT = uint64_t>
struct L3PrefetchHandshake {
    std::atomic<GenT> pf_gen{0};
    std::atomic<bool> pf_abort{false};
    std::atomic<int> pf_active{0};

    bool abort_requested() const noexcept {
        return pf_abort.load(std::memory_order_acquire);
    }

    int active_count() const noexcept {
        return pf_active.load(std::memory_order_acquire);
    }

    GenT generation() const noexcept {
        return pf_gen.load(std::memory_order_acquire);
    }

    // Producer side: signal abort and wait until all active prefetch workers have drained before
    // mutating the shared prefetch descriptor (pf_layer, pf_n, expert list, cursor).
    template <class WaitFn>
    void begin_publish(WaitFn&& wait_fn) noexcept {
        pf_abort.store(true, std::memory_order_seq_cst);
        while (pf_active.load(std::memory_order_seq_cst) != 0) {
            wait_fn();
        }
    }

    // Producer side: publish the updated prefetch descriptor and re-enable worker entry.
    void end_publish() noexcept {
        pf_gen.fetch_add(1, std::memory_order_release);
        pf_abort.store(false, std::memory_order_release);
    }

    // Worker side: enter a new prefetch generation if one is available and not aborted.
    // Returns true if `body()` was invoked (caller may continue spinning), false otherwise.
    template <class BodyFn>
    bool try_run(GenT& pf_seen, BodyFn&& body) {
        const GenT pg = pf_gen.load(std::memory_order_acquire);
        if (pg != pf_seen && !pf_abort.load(std::memory_order_acquire)) {
            pf_active.fetch_add(1, std::memory_order_seq_cst);
            if (pf_abort.load(std::memory_order_seq_cst)) {
                pf_active.fetch_sub(1, std::memory_order_acq_rel);
            } else {
                pf_seen = pf_gen.load(std::memory_order_acquire);
                body();
                pf_active.fetch_sub(1, std::memory_order_acq_rel);
                return true;
            }
        }
        return false;
    }
};

}  // namespace strata::kernels::cpu
