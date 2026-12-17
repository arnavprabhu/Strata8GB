// CPU unit test for HostGraphLaunch and LaunchProbeGuard using mock_cuda/cuda_runtime.h.
// Exercises synchronous early return, normal finish(), synchronous launch failure,
// threaded early return (with blocked cudaGraphLaunch unblocked by release_waits_),
// threaded normal finish(), threaded launch failure, and LaunchProbeGuard RAII teardown.
// Runs under cpu-check, ASan+UBSan, and TSan with no GPU.

#include "strata/core/host_graph_launch.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void reset_hooks() {
    auto& c = strata_mock_cuda::counters();
    c.on_set_device = nullptr;
    c.on_stream_query = nullptr;
    c.on_graph_launch = nullptr;
}

void test_sync_early_return_releases_waits() {
    reset_hooks();
    auto& c = strata_mock_cuda::counters();
    std::atomic<int> launches{0};
    c.on_graph_launch = [&](cudaGraphExec_t, cudaStream_t) {
        launches.fetch_add(1, std::memory_order_relaxed);
        return cudaSuccess;
    };
    c.on_stream_query = [](cudaStream_t) { return cudaErrorNotReady; };

    std::atomic<int> releases{0};
    {
        strata::core::HostGraphLaunch launch(nullptr, nullptr, 0, /*threaded=*/false,
                                             [&] { releases.fetch_add(1, std::memory_order_acq_rel); });
        check(!launch.pending(), "sync launch is not pending");
        check(launch.status() == cudaSuccess, "sync launch status is cudaSuccess");
        check(launch.query() == cudaErrorNotReady, "sync launch query delegates to cudaStreamQuery");
        // Early return without calling finish().
    }
    check(launches.load() == 1, "sync early return launched graph once");
    check(releases.load() == 1, "sync early return releases waits in ~HostGraphLaunch");
    reset_hooks();
}

void test_sync_normal_finish_skips_release() {
    reset_hooks();
    auto& c = strata_mock_cuda::counters();
    c.on_graph_launch = [](cudaGraphExec_t, cudaStream_t) { return cudaSuccess; };

    std::atomic<int> releases{0};
    {
        strata::core::HostGraphLaunch launch(nullptr, nullptr, 0, /*threaded=*/false,
                                             [&] { releases.fetch_add(1, std::memory_order_acq_rel); });
        check(launch.finish() == cudaSuccess, "sync normal finish returns cudaSuccess");
    }
    check(releases.load() == 0, "sync normal finish does not invoke release_waits");
    reset_hooks();
}

void test_sync_launch_failure_skips_release() {
    reset_hooks();
    auto& c = strata_mock_cuda::counters();
    c.on_graph_launch = [](cudaGraphExec_t, cudaStream_t) { return cudaErrorUnknown; };

    std::atomic<int> releases{0};
    {
        strata::core::HostGraphLaunch launch(nullptr, nullptr, 0, /*threaded=*/false,
                                             [&] { releases.fetch_add(1, std::memory_order_acq_rel); });
        check(launch.status() == cudaErrorUnknown, "sync launch failure propagates status");
        check(launch.query() == cudaErrorUnknown, "sync launch failure propagates query");
        // Early return without calling finish(): no graph started, so waits must not be released.
    }
    check(releases.load() == 0, "sync launch failure does not invoke release_waits");
    reset_hooks();
}

void test_threaded_early_return_unblocks_and_joins() {
    reset_hooks();
    auto& c = strata_mock_cuda::counters();
    std::atomic<bool> launch_entered{false};
    std::atomic<bool> waits_released{false};
    std::atomic<int> release_calls{0};

    c.on_graph_launch = [&](cudaGraphExec_t, cudaStream_t) {
        launch_entered.store(true, std::memory_order_release);
        while (!waits_released.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return cudaSuccess;
    };

    {
        strata::core::HostGraphLaunch launch(nullptr, nullptr, 0, /*threaded=*/true, [&] {
            release_calls.fetch_add(1, std::memory_order_acq_rel);
            waits_released.store(true, std::memory_order_release);
        });
        while (!launch_entered.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(launch.pending(), "threaded blocked launch reports pending");
        check(launch.query() == cudaErrorNotReady, "threaded pending launch query is cudaErrorNotReady");
        // Early return without calling finish(): ~HostGraphLaunch must call release_waits_ before joining.
    }
    check(waits_released.load(std::memory_order_acquire), "threaded early return released waits");
    check(release_calls.load(std::memory_order_acquire) == 1, "threaded early return called release_waits once");
    reset_hooks();
}

void test_threaded_normal_finish_and_error_propagation() {
    reset_hooks();
    auto& c = strata_mock_cuda::counters();
    c.on_set_device = [](int dev) { return dev < 0 ? cudaErrorUnknown : cudaSuccess; };
    c.on_graph_launch = [](cudaGraphExec_t, cudaStream_t) { return cudaSuccess; };

    std::atomic<int> releases{0};
    {
        strata::core::HostGraphLaunch launch(nullptr, nullptr, 0, /*threaded=*/true,
                                             [&] { releases.fetch_add(1, std::memory_order_acq_rel); });
        check(launch.finish() == cudaSuccess, "threaded normal finish returns cudaSuccess");
    }
    check(releases.load() == 0, "threaded normal finish does not invoke release_waits");

    {
        strata::core::HostGraphLaunch bad_dev(nullptr, nullptr, -1, /*threaded=*/true,
                                              [&] { releases.fetch_add(1, std::memory_order_acq_rel); });
        check(bad_dev.finish() == cudaErrorUnknown, "threaded cudaSetDevice error propagates via finish()");
    }
    check(releases.load() == 1, "threaded cudaSetDevice error releases waits on finish()");

    c.on_graph_launch = [](cudaGraphExec_t, cudaStream_t) { return cudaErrorMemoryAllocation; };
    {
        strata::core::HostGraphLaunch bad_launch(nullptr, nullptr, 0, /*threaded=*/true,
                                                 [&] { releases.fetch_add(1, std::memory_order_acq_rel); });
        check(bad_launch.finish() == cudaErrorMemoryAllocation, "threaded cudaGraphLaunch error propagates via finish()");
    }
    check(releases.load() == 2, "threaded cudaGraphLaunch error releases waits on finish()");
    reset_hooks();
}

void test_probe_thread_raii_teardown() {
    // 1. Early return while probe thread is running: destructor signals done and joins cleanly.
    std::atomic<bool> started{false};
    std::atomic<bool> exited{false};
    auto early_return = [&]() -> bool {
        strata::core::LaunchProbeGuard probe;
        probe.th = std::thread([&] {
            started.store(true, std::memory_order_release);
            while (!probe.done.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            exited.store(true, std::memory_order_release);
        });
        while (!started.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Simulate peer_->launch_window() failure returning false before normal stop().
        return false;
    };
    check(!early_return(), "simulated peer launch failure returned false");
    check(exited.load(std::memory_order_acquire), "LaunchProbeGuard joined probe thread on early return");

    // 2. Normal path calling stop() explicitly, followed by destructor (idempotent).
    std::atomic<bool> exited2{false};
    {
        strata::core::LaunchProbeGuard probe;
        probe.th = std::thread([&] {
            while (!probe.done.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            exited2.store(true, std::memory_order_release);
        });
        probe.stop();
        check(exited2.load(std::memory_order_acquire), "LaunchProbeGuard::stop joined probe thread");
        check(!probe.th.joinable(), "LaunchProbeGuard::stop leaves thread non-joinable");
    }
}

}  // namespace

int main() {
    test_sync_early_return_releases_waits();
    test_sync_normal_finish_skips_release();
    test_sync_launch_failure_skips_release();
    test_threaded_early_return_unblocks_and_joins();
    test_threaded_normal_finish_and_error_propagation();
    test_probe_thread_raii_teardown();
    std::puts("PASS: host_graph_launch_cpu_test");
    return 0;
}
