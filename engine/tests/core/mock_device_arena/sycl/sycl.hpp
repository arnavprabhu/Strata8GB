#pragma once
// Minimal mock sycl/sycl.hpp for host-only testing of engine/sycl/src/core/device.dp.cpp (DeviceArena).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace mock_device_arena_sycl {

struct State {
    int current_device = 0;
    int device_count = 4;
    bool throw_on_submit = false;
    bool throw_on_queues_wait = false;
    bool throw_on_get_in_order_queue = false;
    bool throw_on_select_device = false;
    bool throw_on_any_free = false;
    std::unordered_set<void*> throw_on_free;
    std::map<void*, int> live_allocs;  // ptr -> owning device ordinal
    std::unordered_set<const void*> registered_allocs;
    std::vector<std::string> log;

    void reset() {
        current_device = 0;
        device_count = 4;
        throw_on_submit = false;
        throw_on_queues_wait = false;
        throw_on_get_in_order_queue = false;
        throw_on_select_device = false;
        throw_on_any_free = false;
        throw_on_free.clear();
        live_allocs.clear();
        registered_allocs.clear();
        log.clear();
    }
};

inline State& state() {
    static State st;
    return st;
}

}  // namespace mock_device_arena_sycl

namespace sycl {

class exception : public std::runtime_error {
public:
    explicit exception(const std::string& msg) : std::runtime_error(msg) {}
};

template <int Dims = 3>
struct range {
    size_t d[3] = {1, 1, 1};
    range(size_t a, size_t b, size_t c) : d{a, b, c} {}
    friend range operator*(const range& lhs, const range& rhs) {
        return range(lhs.d[0] * rhs.d[0], lhs.d[1] * rhs.d[1], lhs.d[2] * rhs.d[2]);
    }
};

template <int Dims = 3>
struct nd_range {
    range<Dims> global;
    range<Dims> local;
    nd_range(range<Dims> g, range<Dims> l) : global(g), local(l) {}
};

template <int Dims = 3>
struct nd_item {
    size_t get_group(int) const { return 0; }
    size_t get_local_range(int) const { return 1; }
    size_t get_local_id(int) const { return 0; }
};

namespace ext::oneapi {
namespace this_work_item {
template <int Dims = 3>
inline nd_item<Dims> get_nd_item() {
    return nd_item<Dims>{};
}
}  // namespace this_work_item

namespace experimental {
struct use_root_sync_t {};
inline constexpr use_root_sync_t use_root_sync{};

template <typename... Props>
struct properties {
    explicit properties(Props...) {}
};
}  // namespace experimental
}  // namespace ext::oneapi

template <typename To, typename From>
inline To bit_cast(const From& src) noexcept {
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

struct handler {
    template <typename KernelName, typename NdRange, typename Props, typename KernelFn>
    void parallel_for(NdRange, Props, KernelFn) {}
};

class event {};

class queue {
public:
    int device_id = 0;

    template <typename Fn>
    event submit(Fn&& fn) {
        auto& st = mock_device_arena_sycl::state();
        st.log.push_back("sycl::queue::submit:q_dev=" + std::to_string(device_id) +
                         ":cur_dev=" + std::to_string(st.current_device));
        if (st.throw_on_submit) {
            throw sycl::exception("simulated poison_kernel submit failure");
        }
        handler cgh;
        fn(cgh);
        return event{};
    }
};

inline void free(void* p, queue& q) {
    auto& st = mock_device_arena_sycl::state();
    st.log.push_back("sycl::free:q_dev=" + std::to_string(q.device_id) +
                     ":cur_dev=" + std::to_string(st.current_device));
    const bool should_throw = st.throw_on_any_free || st.throw_on_free.count(p) != 0;
    if (p) {
        st.live_allocs.erase(p);
        std::free(p);
    }
    if (should_throw) {
        throw sycl::exception("simulated sycl::free failure");
    }
}

}  // namespace sycl
