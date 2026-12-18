// What an engine made on the cards and in page-locked memory (buffers, streams, events, handles), each with how to
// release it; OwnedList releases them newest first in its destructor (both on normal ~Engine and on constructor stack
// unwinding), so a lab process can make and drop engines around one loaded model without leaking.
// Every model's engine registers through its own OwnedList: save_state and load_state make page-locked stages on the
// cards' threads at once, so OwnedList::own() is mutex-protected.
#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace fnx {

// the current card, for a release that has to run on it
inline int current_card() {
    int d = -1;
    cudaGetDevice(&d);
    return d;
}

class OwnedList {
public:
    OwnedList() = default;
    OwnedList(const OwnedList&) = delete;
    OwnedList& operator=(const OwnedList&) = delete;
    OwnedList(OwnedList&&) = delete;
    OwnedList& operator=(OwnedList&&) = delete;

    ~OwnedList() noexcept { release_all(); }

    void own(std::function<void()> release) {
        std::lock_guard<std::mutex> l(mu_);
        list_.push_back(std::move(release));
    }

    void own_dev(void* p) {
        const int d = current_card();
        own([d, p] { cudaSetDevice(d); cudaFree(p); });
    }

    void own_pinned(void* p) {
        own([p] { cudaFreeHost(p); });
    }

    void own_stream(cudaStream_t s) {
        const int d = current_card();
        own([d, s] { cudaSetDevice(d); cudaStreamDestroy(s); });
    }

    void own_event(cudaEvent_t e) {
        const int d = current_card();
        own([d, e] { cudaSetDevice(d); cudaEventDestroy(e); });
    }

    void release_all() noexcept {
        std::vector<std::function<void()>> o;
        {
            std::lock_guard<std::mutex> l(mu_);
            o = std::move(list_);
            list_.clear();
        }
        for (auto it = o.rbegin(); it != o.rend(); ++it) {
            try {
                if (*it) (*it)();
            } catch (...) {
            }
        }
        cudaGetLastError();
    }

private:
    std::mutex mu_;
    std::vector<std::function<void()>> list_;
};

}  // namespace fnx
