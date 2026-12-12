#pragma once
// Minimal mock sycl/sycl.hpp for host-only compilation and runtime testing of
// engine/sycl/include/strata/core/on_device.hpp and engine/sycl/include/strata/core/gpu_handles.hpp.

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace mock_sycl {

struct State {
    int current_device = 0;
    std::vector<std::string> log;
    std::unordered_set<void*> throw_on_free;
    bool throw_on_select_device = false;
    bool throw_on_wait = false;
    bool throw_on_destroy_queue = false;

    void reset() {
        current_device = 0;
        log.clear();
        throw_on_free.clear();
        throw_on_select_device = false;
        throw_on_wait = false;
        throw_on_destroy_queue = false;
    }
};

inline State& state() {
    static State st;
    return st;
}

} // namespace mock_sycl

namespace sycl {

class exception : public std::runtime_error {
public:
    explicit exception(const std::string& msg) : std::runtime_error(msg) {}
};

class queue {
public:
    int id = 0;
    void wait() {
        mock_sycl::state().log.push_back("sycl::queue::wait:" + std::to_string(id) +
                                         ":dev=" + std::to_string(mock_sycl::state().current_device));
        if (mock_sycl::state().throw_on_wait) {
            throw sycl::exception("simulated wait failure");
        }
    }
};

class event {
public:
    int id = 0;
};

inline void free(void* p, queue& q) {
    mock_sycl::state().log.push_back("sycl::free:q=" + std::to_string(q.id) +
                                     ":dev=" + std::to_string(mock_sycl::state().current_device));
    if (mock_sycl::state().throw_on_free.count(p)) {
        throw sycl::exception("simulated sycl::free failure");
    }
}

} // namespace sycl
