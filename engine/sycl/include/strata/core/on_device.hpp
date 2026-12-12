#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

namespace strata::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) noexcept {
        if (device < 0) return;
        try {
            const int cur = static_cast<int>(dpct::get_current_device_id());
            if (cur != device) {
                dpct::select_device(static_cast<unsigned int>(device));
                previous = cur;
            }
        } catch (...) {
            previous = -1;
        }
    }
    ~OnDevice() noexcept {
        if (previous >= 0) {
            try {
                dpct::select_device(static_cast<unsigned int>(previous));
            } catch (...) {
            }
        }
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace strata::core
