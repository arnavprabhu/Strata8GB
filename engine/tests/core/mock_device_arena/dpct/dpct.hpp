#pragma once
// Minimal mock dpct/dpct.hpp for host-only testing of engine/sycl/src/core/device.dp.cpp (DeviceArena).

#include <sycl/sycl.hpp>
#include <string>

#define __dpct_inline__ inline

#define DPCT_CHECK_ERROR(expr)                                                                     \
    ([&]() -> dpct::err0 {                                                                         \
        try {                                                                                      \
            (expr);                                                                                \
            return 0;                                                                              \
        } catch (const sycl::exception&) {                                                         \
            return -1;                                                                             \
        }                                                                                          \
    }())

template <typename T>
struct dpct_kernel_name {};

namespace dpct {

using err0 = int;
using queue_ptr = sycl::queue*;

inline const char* get_error_string_dummy(err0 e) {
    return e == 0 ? "no error" : "mock dpct error";
}

struct device_info {
    std::string get_name() const { return "MockArcGPU"; }
    int get_major_version() const { return 8; }
    int get_minor_version() const { return 9; }
    int get_max_compute_units() const { return 32; }
    size_t get_global_mem_size() const { return 8ull << 30; }
};

struct kernel_function_info {};

inline void get_kernel_function_info(kernel_function_info*, const void*) {}

struct device_ext {
    int id = 0;

    void get_device_info(device_info& info) const { info = device_info{}; }

    void get_memory_info(size_t& free_b, size_t& total_b) const {
        free_b = 6ull << 30;
        total_b = 8ull << 30;
    }

    void queues_wait_and_throw() {
        auto& st = mock_device_arena_sycl::state();
        st.log.push_back("queues_wait_and_throw:dev=" + std::to_string(st.current_device));
        if (st.throw_on_queues_wait) {
            throw sycl::exception("simulated poison sync failure");
        }
    }
};

inline int device_count() { return mock_device_arena_sycl::state().device_count; }

inline unsigned int get_current_device_id() {
    return static_cast<unsigned int>(mock_device_arena_sycl::state().current_device);
}

inline void select_device(unsigned int dev) {
    auto& st = mock_device_arena_sycl::state();
    if (st.throw_on_select_device) {
        throw sycl::exception("simulated select_device failure");
    }
    st.current_device = static_cast<int>(dev);
    st.log.push_back("dpct::select_device:" + std::to_string(dev));
}

inline device_ext& get_device(int ordinal) {
    static device_ext devs[16];
    const int idx = (ordinal >= 0 && ordinal < 16) ? ordinal : 0;
    devs[idx].id = idx;
    return devs[idx];
}

inline device_ext& get_current_device() {
    return get_device(mock_device_arena_sycl::state().current_device);
}

inline int get_major_version(const device_ext&) { return 12; }

inline sycl::queue& get_in_order_queue() {
    auto& st = mock_device_arena_sycl::state();
    if (st.throw_on_get_in_order_queue) {
        throw sycl::exception("simulated get_in_order_queue failure");
    }
    static sycl::queue queues[16];
    const int idx = (st.current_device >= 0 && st.current_device < 16) ? st.current_device : 0;
    queues[idx].device_id = idx;
    return queues[idx];
}

}  // namespace dpct
