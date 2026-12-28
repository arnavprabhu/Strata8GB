// src/q4lite/q4_bw_ws_guard.hpp - Scoped CUDA device guard and stream capture query
// for Blackwell prefill and QSA workspaces (fork-owned helper; keeps q4_bw.hpp untouched).
#pragma once

#include <cuda_runtime.h>

namespace strata::q4lite::bw {

#if !defined(STRATA_USE_HIP)
// Scoped CUDA device guard: saves the active device, switches to `target_dev` when needed
// (resolving target_dev < 0 to the currently active device), and restores the prior device on exit.
class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int target_dev) {
        if (cudaGetDevice(&prev_dev_) != cudaSuccess) {
            (void)cudaGetLastError();
            ok_ = false;
            return;
        }
        if (target_dev < 0 || target_dev == prev_dev_) {
            active_dev_ = prev_dev_;
            ok_ = true;
            return;
        }
        if (cudaSetDevice(target_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            ok_ = false;
            return;
        }
        active_dev_ = target_dev;
        switched_ = true;
        ok_ = true;
    }

    ~ScopedCudaDevice() {
        if (switched_ && prev_dev_ >= 0) {
            if (cudaSetDevice(prev_dev_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

    bool ok() const { return ok_; }
    int device() const { return active_dev_; }

private:
    int prev_dev_ = -1;
    int active_dev_ = -1;
    bool switched_ = false;
    bool ok_ = false;
};

inline bool stream_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(s, &cap_st);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return cap_st != cudaStreamCaptureStatusNone;
}
#endif

}  // namespace strata::q4lite::bw
