// Host-only compile & runtime verification of the real CUDA and SYCL RAII headers
// (on_device.hpp + gpu_handles.hpp, and the CUDA dflash2.hpp's nested owners) using
// minimal mock GPU runtime headers.

#include <cstdio>
#include <string>
#include <vector>

#if defined(TEST_CUDA_HEADERS)
#include "strata/core/on_device.hpp"
#include "strata/core/gpu_handles.hpp"
// Compile coverage for the drafter's RAII owners: a nested `struct Owned` may only size its
// per-layer arrays from a constant declared before it, so this include must stay in a
// host-only target that needs no GPU.
#include "strata/core/dflash2.hpp"
#elif defined(TEST_SYCL_HEADERS)
#include "strata/core/on_device.hpp"
#include "strata/core/gpu_handles.hpp"
#else
#error "Define TEST_CUDA_HEADERS or TEST_SYCL_HEADERS"
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while (0)

} // namespace

#if defined(TEST_CUDA_HEADERS)
int main() {
    mock_cuda_state().reset();
    MockCudaStream s0{1}, s1{2};
    MockCudaEvent e0{3};
    MockCudaGraphExec g0{4};
    float d0 = 0.0f, h0 = 0.0f, p0 = 0.0f;

    {
        strata::core::GpuStream stream_own;
        stream_own.adopt(&s0, 1);
        strata::core::GpuStream stream_ext;
        stream_ext.borrow(&s1, 1);
        strata::core::DeviceBuffer<float> dev_buf;
        dev_buf.adopt(&d0, 1);
        strata::core::HostBuffer<float> host_buf;
        host_buf.adopt(&h0, 1);
        strata::core::PolledHostBuffer<float> polled_buf;
        polled_buf.adopt(&p0, 1);
        strata::core::GpuEvent ev;
        ev.adopt(&e0, 1);
        strata::core::GpuGraphExec gr;
        gr.adopt(&g0, 1);

        stream_own.sync();
        stream_ext.sync();
    }

    CHECK(mock_cuda_state().current_device == 0, "CUDA OnDevice must restore device 0");
    bool saw_sync_s0 = false, saw_sync_s1 = false;
    bool saw_destroy_s0 = false, saw_destroy_s1 = false;
    bool saw_graph = false, saw_ev = false, saw_free = false;
    int host_free_count = 0;
    for (const auto& entry : mock_cuda_state().log) {
        if (entry == "cudaStreamSynchronize:1:dev=1") saw_sync_s0 = true;
        if (entry == "cudaStreamSynchronize:2:dev=1") saw_sync_s1 = true;
        if (entry == "cudaStreamDestroy:1:dev=1") saw_destroy_s0 = true;
        if (entry == "cudaStreamDestroy:2:dev=1") saw_destroy_s1 = true;
        if (entry == "cudaGraphExecDestroy:4:dev=1") saw_graph = true;
        if (entry == "cudaEventDestroy:3:dev=1") saw_ev = true;
        if (entry == "cudaFree:dev=1") saw_free = true;
        if (entry == "cudaFreeHost:dev=1") ++host_free_count;
    }
    CHECK(saw_sync_s0, "owned stream synced on dev 1");
    CHECK(saw_sync_s1, "borrowed stream synced on dev 1");
    CHECK(saw_destroy_s0, "owned stream destroyed on dev 1");
    CHECK(!saw_destroy_s1, "borrowed external stream must NOT be destroyed");
    CHECK(saw_graph, "graph exec destroyed on dev 1");
    CHECK(saw_ev, "event destroyed on dev 1");
    CHECK(saw_free, "device buffer freed on dev 1");
    CHECK(host_free_count == 2, "host and polled host buffers freed on dev 1");

    if (g_failures != 0) return 1;
    std::printf("gpu_handles_cuda_header_test: passed\n");
    return 0;
}
#elif defined(TEST_SYCL_HEADERS)
int main() {
    mock_sycl::state().reset();
    sycl::queue q_custom{7};
    sycl::event ev0{8};
    auto* g0 = new dpct::experimental::command_graph_exec{9};
    float d_bad = 0.0f, d_ok = 0.0f, d_guarded = 0.0f, h0 = 0.0f, p0 = 0.0f;

    mock_sycl::state().throw_on_free.insert(&d_bad);

    {
        strata::core::GpuStream s_default;
        s_default.adopt(&dpct::get_in_order_queue(), 0);
        strata::core::GpuStream s_custom;
        s_custom.adopt(&q_custom, 1);
        strata::core::DeviceBuffer<float> b_ok;
        b_ok.adopt(&d_ok, 1, &q_custom);
        strata::core::DeviceBuffer<float> b_bad;
        b_bad.adopt(&d_bad, 1, &q_custom);
        strata::core::DeviceBuffer<float> b_guarded;
        strata::core::adopt_guarded(b_guarded, &d_guarded, 1, &q_custom);
        strata::core::HostBuffer<float> b_host;
        b_host.adopt(&h0, 1, &q_custom);
        strata::core::PolledHostBuffer<float> b_polled;
        b_polled.adopt(&p0, 1, &q_custom);
        strata::core::GpuEvent e_own;
        e_own.adopt(&ev0, 1);
        strata::core::GpuGraphExec g_own;
        g_own.adopt(g0, 1);

        CHECK(!s_default.owned(), "default SYCL queue must never be owned/destroyed");
        CHECK(s_custom.owned(), "custom SYCL queue must be owned");
        s_custom.sync();
    }

    CHECK(mock_sycl::state().current_device == 0, "SYCL OnDevice must restore device 0");

    int free_count = 0;
    bool saw_unregister = false;
    bool saw_destroy_custom = false;
    bool saw_destroy_default = false;
    bool saw_polled = false;
    bool saw_ev = false;
    bool saw_graph = false;
    for (const auto& entry : mock_sycl::state().log) {
        if (entry == "sycl::free:q=7:dev=1") ++free_count;
        if (entry == "device_alloc_unregister:dev=1") saw_unregister = true;
        if (entry == "dpct::destroy_queue:7:dev=1") saw_destroy_custom = true;
        if (entry == "dpct::destroy_queue:999:dev=0" || entry == "dpct::destroy_queue:999:dev=1") saw_destroy_default = true;
        if (entry == "host_free_polled:q=7:dev=1") saw_polled = true;
        if (entry == "dpct::destroy_event:8:dev=1") saw_ev = true;
        if (entry == "delete_graph_exec:9:dev=1") saw_graph = true;
    }
    CHECK(free_count == 4, "all 4 sycl::free calls must execute even when d_bad throws");
    CHECK(saw_unregister, "adopt_guarded must invoke strata::device_alloc_unregister");
    CHECK(saw_destroy_custom, "custom SYCL queue must be destroyed on dev 1");
    CHECK(!saw_destroy_default, "default in-order queue must NEVER be destroyed");
    CHECK(saw_polled, "polled host buffer must free via host_free_polled");
    CHECK(saw_ev, "SYCL event must be destroyed on dev 1");
    CHECK(saw_graph, "SYCL command graph exec must be destroyed on dev 1");

    // Verify OnDevice never calls std::exit or propagates sycl::exception when select_device throws.
    mock_sycl::state().reset();
    mock_sycl::state().throw_on_select_device = true;
    {
        const strata::core::OnDevice on(2);
    }
    CHECK(mock_sycl::state().current_device == 0, "throwing OnDevice must not terminate or corrupt device");

    if (g_failures != 0) return 1;
    std::printf("gpu_handles_sycl_header_test: passed\n");
    return 0;
}
#endif
