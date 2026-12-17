// engine/tests/core/ink_hip_async_ckpt_sync_test.cpp
// Pure-C++ unit tests for R9700 async checkpoint DMA two-stage synchronization (no GPU, no HIP).
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#include "ink_hip_async_ckpt_sync.hpp"

#include <cstdio>
#include <vector>

using strata::inkling2::hip::r9700::AsyncCkptDmaState;

namespace {

int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

struct MockHipCounters {
    int stream_wait_event_calls = 0;
    int event_synchronize_calls = 0;
    int event_record_calls = 0;
    int stream_synchronize_main_calls = 0;
    int stream_synchronize_aux_calls = 0;
    int stream_wait_event_failures_remaining = 0;
    int event_synchronize_failures_remaining = 0;
};

struct MockPendingCkpt {
    bool has_event = true;
    bool valid = false;
    int seq_len = 0;
    AsyncCkptDmaState dma_state;
};

struct MockVisitKvPool {
    int cap_pages = 0;
    void* aux_dma_stream = nullptr;

    void grow_pool(int new_cap, MockHipCounters& hip) {
        if (cap_pages > 0) {
            ++hip.stream_synchronize_main_calls;
            if (aux_dma_stream != nullptr) {
                ++hip.stream_synchronize_aux_calls;
            }
        }
        cap_pages = new_cap;
    }

    bool release(MockHipCounters& hip) {
        if (aux_dma_stream != nullptr) {
            if (hip.stream_synchronize_aux_calls >= 0 && hip.stream_wait_event_failures_remaining > 0) {
                --hip.stream_wait_event_failures_remaining;
                return false;
            }
            ++hip.stream_synchronize_aux_calls;
        }
        cap_pages = 0;
        aux_dma_stream = nullptr;
        return true;
    }
};

struct MockBackend {
    bool async_ckpt = false;
    void* dma_stream = nullptr;
    std::vector<MockPendingCkpt> pend_ckpt;
    MockVisitKvPool swa_pool;
    MockHipCounters hip;

    void init(int n_slots, bool enable_async_ckpt) {
        async_ckpt = enable_async_ckpt;
        pend_ckpt.clear();
        swa_pool = MockVisitKvPool{};
        if (async_ckpt) {
            dma_stream = reinterpret_cast<void*>(0x1);
            pend_ckpt.resize(static_cast<size_t>(n_slots));
            swa_pool.aux_dma_stream = dma_stream;
        }
    }

    bool wait_async_ckpt_on_stream(int slot) {
        if (!async_ckpt) return true;
        if (slot < 0 || slot >= static_cast<int>(pend_ckpt.size())) return true;
        auto& pc = pend_ckpt[static_cast<size_t>(slot)];
        if (!pc.has_event || !pc.dma_state.need_stream_wait()) return true;
        ++hip.stream_wait_event_calls;
        if (hip.stream_wait_event_failures_remaining > 0) {
            --hip.stream_wait_event_failures_remaining;
            return false;
        }
        pc.dma_state.mark_stream_waited();
        return true;
    }

    bool drain_async_ckpt_host(int slot) {
        if (!async_ckpt) return true;
        if (slot < 0 || slot >= static_cast<int>(pend_ckpt.size())) return true;
        auto& pc = pend_ckpt[static_cast<size_t>(slot)];
        if (!pc.has_event || !pc.dma_state.need_host_sync()) return true;
        ++hip.event_synchronize_calls;
        if (hip.event_synchronize_failures_remaining > 0) {
            --hip.event_synchronize_failures_remaining;
            return false;
        }
        pc.dma_state.mark_host_synced();
        return true;
    }

    // Mirrors HipBackend::save_prompt_checkpoint() with optional mid-transfer hipMemcpyAsync failure
    // (early KV-copy failure) or later sc_* copy failure.
    bool save_prompt_checkpoint(int slot, bool fail_mid_copy = false, bool fail_sc_copy = false) {
        if (!drain_async_ckpt_host(slot)) return false;
        const bool use_async = async_ckpt && dma_stream != nullptr &&
                               slot >= 0 && slot < static_cast<int>(pend_ckpt.size()) &&
                               pend_ckpt[static_cast<size_t>(slot)].valid;
        if (use_async) {
            auto& pc = pend_ckpt[static_cast<size_t>(slot)];
            if (pc.has_event) ++hip.event_record_calls;
            pc.dma_state.on_dma_submitted();
            if (fail_mid_copy) {
                pc.valid = false;
                pc.seq_len = 0;
                return false;
            }
            if (fail_sc_copy) {
                pc.valid = false;
                pc.seq_len = 0;
                return false;
            }
            pc.valid = false;
        }
        return true;
    }

    void restore_prompt_checkpoint(int slot) {
        (void)wait_async_ckpt_on_stream(slot);
    }

    void decode_step(int slot) {
        (void)wait_async_ckpt_on_stream(slot);
    }

    bool free_slot(int slot) {
        if (!drain_async_ckpt_host(slot)) return false;
        if (async_ckpt && slot >= 0 && slot < static_cast<int>(pend_ckpt.size())) {
            pend_ckpt[static_cast<size_t>(slot)].valid = false;
        }
        return true;
    }
};

void test_state_machine_basics() {
    AsyncCkptDmaState s;
    // Idle no-op behavior
    CHECK(!s.dma_inflight);
    CHECK(!s.stream_waited);
    CHECK(!s.need_stream_wait());
    CHECK(!s.need_host_sync());
    CHECK(!s.dma_inflight);
    CHECK(!s.stream_waited);

    // After submission: first stream wait is requested, and querying does not consume it
    s.on_dma_submitted();
    CHECK(s.dma_inflight);
    CHECK(!s.stream_waited);
    CHECK(s.need_stream_wait());
    CHECK(s.dma_inflight);
    CHECK(!s.stream_waited);
    CHECK(s.need_stream_wait());
    // Failed hipStreamWaitEvent would NOT call mark_stream_waited(); state remains armed.
    s.mark_stream_waited();
    CHECK(s.dma_inflight);
    CHECK(s.stream_waited);
    CHECK(!s.need_stream_wait());

    // Host sync is STILL required after stream wait; querying does not clear state
    CHECK(s.need_host_sync());
    CHECK(s.dma_inflight);
    CHECK(s.stream_waited);
    CHECK(s.need_host_sync());
    // Failed hipEventSynchronize would NOT call mark_host_synced(); state remains armed.
    s.mark_host_synced();
    CHECK(!s.dma_inflight);
    CHECK(!s.stream_waited);
    CHECK(!s.need_stream_wait());
    CHECK(!s.need_host_sync());

    // Direct host sync without prior stream wait clears both flags
    s.on_dma_submitted();
    CHECK(s.need_host_sync());
    s.mark_host_synced();
    CHECK(!s.dma_inflight);
    CHECK(!s.stream_waited);
    CHECK(!s.need_stream_wait());
    CHECK(!s.need_host_sync());

    // reset() clears both flags from either state
    s.on_dma_submitted();
    s.mark_stream_waited();
    s.reset();
    CHECK(!s.dma_inflight);
    CHECK(!s.stream_waited);
    CHECK(!s.need_stream_wait());
    CHECK(!s.need_host_sync());
}

void test_disabled_async_ckpt_zero_hip_calls() {
    MockBackend b;
    b.init(/*n_slots=*/2, /*enable_async_ckpt=*/false);
    b.swa_pool.grow_pool(16, b.hip);
    CHECK(b.hip.stream_synchronize_main_calls == 0);
    CHECK(b.hip.stream_synchronize_aux_calls == 0);

    CHECK(b.save_prompt_checkpoint(0));
    b.decode_step(0);
    b.restore_prompt_checkpoint(0);
    b.swa_pool.grow_pool(32, b.hip);
    CHECK(b.free_slot(0));

    CHECK(b.hip.stream_wait_event_calls == 0);
    CHECK(b.hip.event_synchronize_calls == 0);
    CHECK(b.hip.event_record_calls == 0);
    CHECK(b.hip.stream_synchronize_main_calls == 1);
    CHECK(b.hip.stream_synchronize_aux_calls == 0);
}

void test_lifecycle_mock_hip_counts() {
    MockBackend b;
    b.init(/*n_slots=*/2, /*enable_async_ckpt=*/true);

    // 1. Initial pool allocation (cap_pages == 0): no sync needed
    b.swa_pool.grow_pool(16, b.hip);
    CHECK(b.hip.stream_synchronize_main_calls == 0);
    CHECK(b.hip.stream_synchronize_aux_calls == 0);

    // 2. First async save on slot 0
    b.pend_ckpt[0].valid = true;
    b.pend_ckpt[0].seq_len = 42;
    CHECK(b.save_prompt_checkpoint(0));
    CHECK(!b.pend_ckpt[0].valid);
    CHECK(b.hip.event_record_calls == 1);
    CHECK(b.hip.event_synchronize_calls == 0);
    CHECK(b.hip.stream_wait_event_calls == 0);

    // 3. Multiple decode steps + restore on slot 0 -> exactly ONE hipStreamWaitEvent
    b.decode_step(0);
    b.decode_step(0);
    b.restore_prompt_checkpoint(0);
    b.decode_step(0);
    CHECK(b.hip.stream_wait_event_calls == 1);
    CHECK(b.hip.event_synchronize_calls == 0);

    // 4. Re-save on slot 0 -> MUST still run hipEventSynchronize despite prior stream wait
    b.pend_ckpt[0].valid = true;
    b.pend_ckpt[0].seq_len = 42;
    CHECK(b.save_prompt_checkpoint(0));
    CHECK(b.hip.event_synchronize_calls == 1);
    CHECK(b.hip.event_record_calls == 2);

    // 5. Restore after second save -> queues ONE new hipStreamWaitEvent
    b.restore_prompt_checkpoint(0);
    CHECK(b.hip.stream_wait_event_calls == 2);
    CHECK(b.hip.event_synchronize_calls == 1);

    // 6. Pool growth while async_ckpt is enabled -> syncs both main stream and aux_dma_stream
    b.swa_pool.grow_pool(32, b.hip);
    CHECK(b.hip.stream_synchronize_main_calls == 1);
    CHECK(b.hip.stream_synchronize_aux_calls == 1);

    // 7. Free slot 0 -> drains host sync once; second free is a no-op
    CHECK(b.free_slot(0));
    CHECK(b.hip.event_synchronize_calls == 2);
    CHECK(b.free_slot(0));
    CHECK(b.hip.event_synchronize_calls == 2);

    // 8. Partial hipMemcpyAsync failure (early KV copy) still records event & marks DMA in-flight so later free drains it
    b.pend_ckpt[1].valid = true;
    b.pend_ckpt[1].seq_len = 42;
    CHECK(!b.save_prompt_checkpoint(1, /*fail_mid_copy=*/true));
    CHECK(!b.pend_ckpt[1].valid);
    CHECK(b.pend_ckpt[1].seq_len == 0);
    CHECK(b.hip.event_record_calls == 3);
    CHECK(b.pend_ckpt[1].dma_state.dma_inflight);
    CHECK(b.free_slot(1));
    CHECK(b.hip.event_synchronize_calls == 3);
    CHECK(!b.pend_ckpt[1].dma_state.dma_inflight);
}

void test_failed_sync_retains_inflight_for_retry() {
    MockBackend b;
    b.init(/*n_slots=*/1, /*enable_async_ckpt=*/true);
    b.pend_ckpt[0].valid = true;
    b.pend_ckpt[0].seq_len = 8;
    CHECK(b.save_prompt_checkpoint(0));
    CHECK(b.pend_ckpt[0].dma_state.dma_inflight);

    // Failed host sync must keep dma_inflight armed so a retry still synchronizes.
    b.hip.event_synchronize_failures_remaining = 1;
    CHECK(!b.free_slot(0));
    CHECK(b.hip.event_synchronize_calls == 1);
    CHECK(b.pend_ckpt[0].dma_state.dma_inflight);
    CHECK(b.pend_ckpt[0].dma_state.need_host_sync());

    // Retry succeeds and clears state.
    CHECK(b.free_slot(0));
    CHECK(b.hip.event_synchronize_calls == 2);
    CHECK(!b.pend_ckpt[0].dma_state.dma_inflight);
    CHECK(b.free_slot(0));
    CHECK(b.hip.event_synchronize_calls == 2);

    // Failed stream wait must keep stream_wait pending so a later decode retries it.
    b.pend_ckpt[0].valid = true;
    b.pend_ckpt[0].seq_len = 8;
    CHECK(b.save_prompt_checkpoint(0));
    CHECK(!b.pend_ckpt[0].dma_state.stream_waited);
    b.hip.stream_wait_event_failures_remaining = 1;
    b.decode_step(0);
    CHECK(b.hip.stream_wait_event_calls == 1);
    CHECK(!b.pend_ckpt[0].dma_state.stream_waited);
    CHECK(b.pend_ckpt[0].dma_state.need_stream_wait());
    b.decode_step(0);
    CHECK(b.hip.stream_wait_event_calls == 2);
    CHECK(b.pend_ckpt[0].dma_state.stream_waited);
    CHECK(b.pend_ckpt[0].dma_state.dma_inflight);
}

void test_failed_async_save_clears_pending_valid() {
    MockBackend b;
    b.init(/*n_slots=*/2, /*enable_async_ckpt=*/true);

    // Late sc_* copy failure branch.
    b.pend_ckpt[0].valid = true;
    b.pend_ckpt[0].seq_len = 64;
    CHECK(!b.save_prompt_checkpoint(0, /*fail_mid_copy=*/false, /*fail_sc_copy=*/true));
    CHECK(!b.pend_ckpt[0].valid);
    CHECK(b.pend_ckpt[0].seq_len == 0);
    CHECK(b.pend_ckpt[0].dma_state.dma_inflight);

    // Early KV-copy failure branch.
    b.pend_ckpt[1].valid = true;
    b.pend_ckpt[1].seq_len = 128;
    CHECK(!b.save_prompt_checkpoint(1, /*fail_mid_copy=*/true));
    CHECK(!b.pend_ckpt[1].valid);
    CHECK(b.pend_ckpt[1].seq_len == 0);
    CHECK(b.pend_ckpt[1].dma_state.dma_inflight);
}

void test_pool_release_syncs_and_retains_on_failure() {
    MockBackend b;
    b.init(/*n_slots=*/1, /*enable_async_ckpt=*/true);
    b.swa_pool.grow_pool(16, b.hip);
    b.hip.stream_wait_event_failures_remaining = 1;
    CHECK(!b.swa_pool.release(b.hip));
    CHECK(b.swa_pool.aux_dma_stream != nullptr);
    CHECK(b.swa_pool.release(b.hip));
    CHECK(b.swa_pool.aux_dma_stream == nullptr);
}

}  // namespace

int main() {
    test_state_machine_basics();
    test_disabled_async_ckpt_zero_hip_calls();
    test_lifecycle_mock_hip_counts();
    test_failed_sync_retains_inflight_for_retry();
    test_failed_async_save_clears_pending_valid();
    test_pool_release_syncs_and_retains_on_failure();
    if (failed == 0) std::printf("ink_hip_async_ckpt_sync_test: ok\n");
    return failed == 0 ? 0 : 1;
}
