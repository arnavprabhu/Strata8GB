// src/q4lite/q4_staging.hpp - shared RAII 2-slot pinned async staging pipeline for Q4Lite loaders.
//
// Modeled on StagingRing in src/core/weights.cpp: owns two pinned host buffers (up to 2 x 64 MiB),
// optional two device staging buffers for inline S8_K repacking, one non-blocking copy stream, and
// two timing-disabled completion events. Falls back cleanly to 1-slot synchronous mode when the
// second pinned buffer, second device buffer, stream, or either event cannot be allocated.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::q4lite {

constexpr size_t kQ4StageBytes = 64ull << 20;

struct AsyncStagingPipe {
    uint8_t* h_buf[2] = {nullptr, nullptr};
    uint8_t* d_buf[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t done[2] = {nullptr, nullptr};
    bool busy[2] = {false, false};
    bool async_mode = false;
    bool has_dev_stage = false;
    int slot = 0;
    size_t stage_bytes = 0;

    AsyncStagingPipe() = default;
    AsyncStagingPipe(const AsyncStagingPipe&) = delete;
    AsyncStagingPipe& operator=(const AsyncStagingPipe&) = delete;
    AsyncStagingPipe(AsyncStagingPipe&&) = delete;
    AsyncStagingPipe& operator=(AsyncStagingPipe&&) = delete;
    ~AsyncStagingPipe() { release(); }

    bool init(size_t bytes,
              bool need_dev_stage,
              std::string& err,
              const char* host_err_what = "cudaMallocHost (stage)",
              const char* dev_err_what = "cudaMalloc (S8_K repack stage)") {
        release();
        void* h0 = nullptr;
        cudaError_t e = cudaMallocHost(&h0, bytes);
        if (e != cudaSuccess) {
            err = std::string(host_err_what) + ": " + cudaGetErrorString(e);
            return false;
        }
        h_buf[0] = static_cast<uint8_t*>(h0);

        if (need_dev_stage) {
            void* d0 = nullptr;
            e = cudaMalloc(&d0, bytes);
            if (e != cudaSuccess) {
                err = std::string(dev_err_what) + ": " + cudaGetErrorString(e);
                release();
                return false;
            }
            d_buf[0] = static_cast<uint8_t*>(d0);
            has_dev_stage = true;
        }

        // Try to enable 2-slot async pipelining; on tight pinned-memory or VRAM hosts, fall back cleanly to 1-slot sync.
        void* h1 = nullptr;
        bool slot1_ok = (cudaMallocHost(&h1, bytes) == cudaSuccess);
        if (slot1_ok) h_buf[1] = static_cast<uint8_t*>(h1);
        if (slot1_ok && need_dev_stage) {
            void* d1 = nullptr;
            slot1_ok = (cudaMalloc(&d1, bytes) == cudaSuccess);
            if (slot1_ok) d_buf[1] = static_cast<uint8_t*>(d1);
        }
        if (slot1_ok) slot1_ok = (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
        if (slot1_ok) slot1_ok = (cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) == cudaSuccess);
        if (slot1_ok) slot1_ok = (cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) == cudaSuccess);

        if (slot1_ok) {
            async_mode = true;
            slot = 0;
            stage_bytes = bytes;
            return true;
        }

        release_async_only();
        (void) cudaGetLastError();
        async_mode = false;
        slot = 0;
        stage_bytes = bytes;
        return true;
    }

    int active_slot() const noexcept { return async_mode ? slot : 0; }
    uint8_t* host_buf() const noexcept { return h_buf[active_slot()]; }
    uint8_t* dev_buf() const noexcept { return d_buf[active_slot()]; }
    cudaStream_t copy_stream() const noexcept { return async_mode ? stream : nullptr; }

    // Wait only on the target slot's completion event before overwriting h_buf[slot] / d_buf[slot].
    bool wait_current(std::string& err, const char* err_what = "cudaEventSynchronize (stage)") {
        if (!async_mode) return true;
        if (!busy[slot]) return true;
        cudaError_t e = cudaEventSynchronize(done[slot]);
        if (e != cudaSuccess) {
            err = std::string(err_what) + ": " + cudaGetErrorString(e);
            return false;
        }
        busy[slot] = false;
        return true;
    }

    bool copy_h2d(void* dst, const void* src, size_t bytes, std::string& err, const char* err_what) {
        if (bytes == 0) return true;
        cudaError_t e = async_mode
            ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream)
            : cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string(err_what) + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    // Record completion of all GPU work referencing the current slot and advance to the other slot.
    bool commit_slot(std::string& err, const char* err_what = "cudaEventRecord (stage)") {
        if (!async_mode) return true;
        cudaError_t e = cudaEventRecord(done[slot], stream);
        if (e != cudaSuccess) {
            err = std::string(err_what) + ": " + cudaGetErrorString(e);
            return false;
        }
        busy[slot] = true;
        slot ^= 1;
        return true;
    }

    // Synchronize all queued copy/repack work before returning, before verify_upload D2H, or before freeing staging buffers.
    bool sync(std::string& err, const char* err_what = "cudaStreamSynchronize (stage)") {
        if (async_mode) {
            cudaError_t e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) {
                err = std::string(err_what) + ": " + cudaGetErrorString(e);
                return false;
            }
            busy[0] = false;
            busy[1] = false;
            return true;
        }
        if (has_dev_stage) {
            cudaError_t e = cudaStreamSynchronize(nullptr);
            if (e != cudaSuccess) {
                err = std::string(err_what) + ": " + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    // Free optional device repack staging buffers while keeping host staging buffers, stream, and events alive.
    void release_device_buffers() {
        if (!has_dev_stage && d_buf[0] == nullptr && d_buf[1] == nullptr) return;
        if (stream != nullptr && (busy[0] || busy[1])) {
            (void) cudaStreamSynchronize(stream);
            busy[0] = false;
            busy[1] = false;
        } else if (!async_mode && has_dev_stage) {
            (void) cudaStreamSynchronize(nullptr);
        }
        for (int i = 0; i < 2; ++i) {
            if (d_buf[i] != nullptr) {
                (void) cudaFree(d_buf[i]);
                d_buf[i] = nullptr;
            }
        }
        has_dev_stage = false;
    }

    void release() {
        if (stream != nullptr && (busy[0] || busy[1])) {
            (void) cudaStreamSynchronize(stream);
        } else if (!async_mode && has_dev_stage) {
            (void) cudaStreamSynchronize(nullptr);
        }
        release_async_only();
        if (d_buf[0] != nullptr) {
            (void) cudaFree(d_buf[0]);
            d_buf[0] = nullptr;
        }
        if (h_buf[0] != nullptr) {
            (void) cudaFreeHost(h_buf[0]);
            h_buf[0] = nullptr;
        }
        async_mode = false;
        has_dev_stage = false;
        slot = 0;
        stage_bytes = 0;
    }

private:
    void release_async_only() {
        for (int i = 0; i < 2; ++i) {
            if (done[i] != nullptr) {
                (void) cudaEventDestroy(done[i]);
                done[i] = nullptr;
            }
            busy[i] = false;
        }
        if (stream != nullptr) {
            (void) cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (d_buf[1] != nullptr) {
            (void) cudaFree(d_buf[1]);
            d_buf[1] = nullptr;
        }
        if (h_buf[1] != nullptr) {
            (void) cudaFreeHost(h_buf[1]);
            h_buf[1] = nullptr;
        }
    }
};

// Coalesce consecutive VRAM expert slabs in a staged file window [a, j) when they are
// contiguous in both file offset and mapped virtual range offset (and all fit within P).
struct CoalescedVramRun {
    size_t next_idx = 0;
    uint64_t bytes = 0;
};

template <typename GetBytesFn>
inline CoalescedVramRun coalesce_vram_run(const uint32_t* by_file,
                                          size_t a,
                                          size_t j,
                                          const uint64_t* file_off,
                                          const uint64_t* vmm_off,
                                          const uint64_t* vmm_end,
                                          uint64_t vram_prefix_bytes,
                                          GetBytesFn&& body_bytes_fn) {
    const uint32_t k0 = by_file[a];
    uint64_t len = static_cast<uint64_t>(body_bytes_fn(k0));
    size_t b = a + 1;
    while (b < j) {
        const uint32_t kb = by_file[b];
        if (vmm_end[kb] > vram_prefix_bytes) break;
        if (file_off[kb] != file_off[k0] + len) break;
        if (vmm_off[kb] != vmm_off[k0] + len) break;
        len += static_cast<uint64_t>(body_bytes_fn(kb));
        ++b;
    }
    return CoalescedVramRun{b, len};
}

}  // namespace strata::q4lite
