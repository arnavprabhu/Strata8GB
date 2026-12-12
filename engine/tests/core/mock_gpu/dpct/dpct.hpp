#pragma once
// Minimal mock dpct/dpct.hpp for host-only testing of SYCL RAII wrappers.

#include <sycl/sycl.hpp>
#include <string>

namespace dpct {

using queue_ptr = sycl::queue*;
using event_ptr = sycl::event*;

struct device_ext {
    void destroy_queue(queue_ptr q) {
        mock_sycl::state().log.push_back("dpct::destroy_queue:" + std::to_string(q ? q->id : -1) +
                                         ":dev=" + std::to_string(mock_sycl::state().current_device));
        if (mock_sycl::state().throw_on_destroy_queue) {
            throw sycl::exception("simulated destroy_queue failure");
        }
    }
};

struct dev_mgr {
    static dev_mgr& instance() {
        static dev_mgr inst;
        return inst;
    }
    int current_device_id() const { return mock_sycl::state().current_device; }
    void select_device(int dev) {
        if (mock_sycl::state().throw_on_select_device) {
            throw sycl::exception("simulated select_device failure");
        }
        mock_sycl::state().current_device = dev;
        mock_sycl::state().log.push_back("dpct::select_device:" + std::to_string(dev));
    }
    device_ext& current_device() {
        static device_ext d;
        return d;
    }
};

inline device_ext& get_current_device() { return dev_mgr::instance().current_device(); }
inline unsigned int get_current_device_id() { return static_cast<unsigned int>(dev_mgr::instance().current_device_id()); }
inline void select_device(unsigned int dev) { dev_mgr::instance().select_device(static_cast<int>(dev)); }

inline sycl::queue& get_in_order_queue() {
    static sycl::queue default_q{999};
    return default_q;
}

inline void destroy_event(event_ptr e) {
    mock_sycl::state().log.push_back("dpct::destroy_event:" + std::to_string(e ? e->id : -1) +
                                     ":dev=" + std::to_string(mock_sycl::state().current_device));
}

namespace experimental {
struct command_graph_exec {
    int id = 0;
    ~command_graph_exec() {
        mock_sycl::state().log.push_back("delete_graph_exec:" + std::to_string(id) +
                                         ":dev=" + std::to_string(mock_sycl::state().current_device));
    }
};
using command_graph_exec_ptr = command_graph_exec*;
} // namespace experimental

} // namespace dpct
