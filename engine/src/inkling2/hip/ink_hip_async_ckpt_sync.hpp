// engine/src/inkling2/hip/ink_hip_async_ckpt_sync.hpp
// Pure-C++ two-stage DMA lifecycle state machine for R9700 async prompt checkpoints (no HIP headers, unit-tested).
//
// When STRATA_INK_R9700_ASYNC_CKPT is active, save_prompt_checkpoint() queues hipMemcpyAsync transfers on the
// non-blocking r9700_->dma_stream reading SWA KV pool pages and PendingAsyncCkpt::sc_* and writing ckpts_[slot],
// then records ev_dma_done and calls on_dma_submitted().
//
// Two distinct synchronization domains exist:
//   1. GPU compute stream_ (writes to SWA KV pages, pc.sc_*, or restore_prompt_checkpoint() reads of ckpts_[slot]):
//      needs hipStreamWaitEvent(stream_, ev_dma_done, 0) ONCE per submission. Subsequent stream_ writes are already
//      ordered after that wait, so need_stream_wait() is idempotent while keeping dma_inflight == true. The caller
//      marks the wait complete with mark_stream_waited() only after hipStreamWaitEvent() returns hipSuccess.
//   2. Host-side buffer frees/reallocs/page releases (PromptCkpt::alloc_dev/alloc_host, free_slot, reset_slot):
//      a GPU stream wait does NOT mean the DMA has finished on the host timeline, so need_host_sync() still returns
//      true until hipEventSynchronize(ev_dma_done) has drained the transfer. The caller marks the drain complete
//      with mark_host_synced() only after hipEventSynchronize() returns hipSuccess, so a failed sync leaves the
//      inflight state armed and a later retry still synchronizes.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

namespace strata::inkling2::hip::r9700 {

struct AsyncCkptDmaState {
    bool dma_inflight = false;
    bool stream_waited = false;

    void on_dma_submitted() noexcept {
        dma_inflight = true;
        stream_waited = false;
    }

    // Returns true at most once per submission when compute stream_ must enqueue hipStreamWaitEvent(ev_dma_done).
    // Preserves dma_inflight so subsequent host frees still run hipEventSynchronize(ev_dma_done).
    bool need_stream_wait() const noexcept {
        return dma_inflight && !stream_waited;
    }

    // Call only after hipStreamWaitEvent() returned hipSuccess.
    void mark_stream_waited() noexcept {
        if (dma_inflight) stream_waited = true;
    }

    // Returns true when the host must run hipEventSynchronize(ev_dma_done) before freeing/reallocating buffers.
    // Does not clear any state: the caller calls mark_host_synced() only after the sync succeeds.
    bool need_host_sync() const noexcept {
        return dma_inflight;
    }

    // Call only after hipEventSynchronize() returned hipSuccess. Clears both flags because host sync guarantees
    // completion for all streams.
    void mark_host_synced() noexcept {
        dma_inflight = false;
        stream_waited = false;
    }

    void reset() noexcept {
        dma_inflight = false;
        stream_waited = false;
    }
};

}  // namespace strata::inkling2::hip::r9700
