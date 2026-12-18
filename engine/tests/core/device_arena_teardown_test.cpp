// Host-only regression tests for DeviceArena teardown device scoping, exception safety,
// and poison-path constructor rollback in both CUDA (engine/src/core/device.cu) and
// SYCL (engine/sycl/src/core/device.dp.cpp).

#include <cstdio>
#include <string>

#if defined(TEST_CUDA_DEVICE_ARENA)
#include "../../src/core/device.cu"

namespace strata::core {
namespace {
void launch_poison_kernel(unsigned, int, float*, uint64_t) {
    ++mock_device_arena_cuda::state().launch_count;
}
}  // namespace
}  // namespace strata::core
#elif defined(TEST_SYCL_DEVICE_ARENA)
#include "../../sycl/src/core/device.dp.cpp"
#else
#error "Define TEST_CUDA_DEVICE_ARENA or TEST_SYCL_DEVICE_ARENA"
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

}  // namespace

#if defined(TEST_CUDA_DEVICE_ARENA)

int main() {
    auto& st = mock_device_arena_cuda::state();

    // 1. Multi-GPU teardown: allocate on device 1, switch to device 2, destroy -> frees on dev 1 and restores dev 2.
    st.reset();
    {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/false);
        CHECK(st.current_device == 1, "ctor selects ordinal 1");
        CHECK(st.live_allocs.size() == 1, "arena holds one live allocation");
        CHECK(st.live_allocs[arena.base()] == 1, "allocation belongs to device 1");
        cudaSetDevice(2);
        CHECK(st.current_device == 2, "caller switched to device 2");
    }
    CHECK(st.live_allocs.empty(), "destructor freed allocation with zero leaks");
    CHECK(st.current_device == 2, "destructor restored caller device 2");
    bool saw_free_dev1 = false;
    for (const auto& entry : st.log) {
        if (entry == "cudaFree:dev=1") saw_free_dev1 = true;
    }
    CHECK(saw_free_dev1, "cudaFree ran on owning device 1");

    // 2. Poison kernel launch failure (cudaGetLastError): frees base_ on ordinal_ and rethrows CudaError.
    st.reset();
    st.next_last_error = cudaErrorLaunchFailure;
    bool caught_launch = false;
    try {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/true);
    } catch (const strata::core::CudaError& e) {
        caught_launch = true;
        CHECK(e.code() == cudaErrorLaunchFailure, "rethrows CudaError with launch error code");
    }
    CHECK(caught_launch, "poison launch failure propagates CudaError");
    CHECK(st.live_allocs.empty(), "poison launch failure leaks zero allocations");
    saw_free_dev1 = false;
    for (const auto& entry : st.log) {
        if (entry == "cudaFree:dev=1") saw_free_dev1 = true;
    }
    CHECK(saw_free_dev1, "poison launch rollback freed on device 1");

    // 3. Poison sync failure (cudaDeviceSynchronize): frees base_ on ordinal_ and rethrows CudaError.
    st.reset();
    st.next_sync_error = cudaErrorIllegalAddress;
    bool caught_sync = false;
    try {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/true);
    } catch (const strata::core::CudaError& e) {
        caught_sync = true;
        CHECK(e.code() == cudaErrorIllegalAddress, "rethrows CudaError with sync error code");
    }
    CHECK(caught_sync, "poison sync failure propagates CudaError");
    CHECK(st.live_allocs.empty(), "poison sync failure leaks zero allocations");
    saw_free_dev1 = false;
    for (const auto& entry : st.log) {
        if (entry == "cudaFree:dev=1") saw_free_dev1 = true;
    }
    CHECK(saw_free_dev1, "poison sync rollback freed on device 1");

    if (g_failures != 0) return 1;
    std::printf("device_arena_cuda_test: passed\n");
    return 0;
}

#elif defined(TEST_SYCL_DEVICE_ARENA)

int main() {
    auto& st = mock_device_arena_sycl::state();

    // 1. Multi-GPU teardown: allocate on device 1, switch to device 2, destroy -> unregisters and frees on dev 1's queue, restores dev 2.
    st.reset();
    {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/false);
        CHECK(st.current_device == 1, "ctor selects ordinal 1");
        CHECK(st.live_allocs.size() == 1, "arena holds one live allocation");
        CHECK(st.registered_allocs.size() == 1, "allocation is registered");
        dpct::select_device(2);
        CHECK(st.current_device == 2, "caller switched to device 2");
    }
    CHECK(st.live_allocs.empty(), "destructor freed allocation with zero leaks");
    CHECK(st.registered_allocs.empty(), "destructor unregistered allocation");
    CHECK(st.current_device == 2, "destructor restored caller device 2");
    bool saw_unreg_dev1 = false;
    bool saw_free_dev1 = false;
    for (const auto& entry : st.log) {
        if (entry == "device_alloc_unregister:dev=1") saw_unreg_dev1 = true;
        if (entry == "sycl::free:q_dev=1:cur_dev=1") saw_free_dev1 = true;
    }
    CHECK(saw_unreg_dev1, "device_alloc_unregister ran on device 1");
    CHECK(saw_free_dev1, "sycl::free ran on device 1's in-order queue");

    // 2. Throwing sycl::free inside ~DeviceArena(): caught without std::terminate, unregisters, restores device.
    st.reset();
    {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/false);
        st.throw_on_free.insert(arena.base());
        dpct::select_device(2);
    }
    CHECK(st.live_allocs.empty(), "allocation was freed before throw");
    CHECK(st.registered_allocs.empty(), "allocation unregistered even when sycl::free throws");
    CHECK(st.current_device == 2, "device 2 restored even when sycl::free throws");

    // 3. Throwing poison_kernel submit: unregisters and frees base_ on ordinal_'s queue and propagates exception.
    st.reset();
    st.throw_on_submit = true;
    bool caught_submit = false;
    try {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/true);
    } catch (const sycl::exception&) {
        caught_submit = true;
    }
    CHECK(caught_submit, "poison submit failure propagates sycl::exception");
    CHECK(st.live_allocs.empty(), "poison submit failure leaks zero allocations");
    CHECK(st.registered_allocs.empty(), "poison submit failure clears allocation registry");
    saw_free_dev1 = false;
    for (const auto& entry : st.log) {
        if (entry == "sycl::free:q_dev=1:cur_dev=1") saw_free_dev1 = true;
    }
    CHECK(saw_free_dev1, "poison submit rollback freed on device 1's queue");

    // 4. Failing poison sync (queues_wait_and_throw): unregisters and frees base_ on ordinal_'s queue and propagates CudaError.
    st.reset();
    st.throw_on_queues_wait = true;
    bool caught_sync = false;
    try {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/true);
    } catch (const strata::core::CudaError&) {
        caught_sync = true;
    }
    CHECK(caught_sync, "poison sync failure propagates CudaError");
    CHECK(st.live_allocs.empty(), "poison sync failure leaks zero allocations");
    CHECK(st.registered_allocs.empty(), "poison sync failure clears allocation registry");
    saw_free_dev1 = false;
    for (const auto& entry : st.log) {
        if (entry == "sycl::free:q_dev=1:cur_dev=1") saw_free_dev1 = true;
    }
    CHECK(saw_free_dev1, "poison sync rollback freed on device 1's queue");

    // 5. Poison failure when rollback sycl::free ALSO throws: still propagates original CudaError without std::terminate.
    st.reset();
    st.throw_on_queues_wait = true;
    st.throw_on_any_free = true;
    bool caught_double_fault = false;
    try {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/true);
    } catch (const strata::core::CudaError&) {
        caught_double_fault = true;
    }
    CHECK(caught_double_fault, "poison sync failure propagates CudaError even when rollback sycl::free throws");
    CHECK(st.live_allocs.empty(), "allocation freed during double-fault rollback");
    CHECK(st.registered_allocs.empty(), "registry cleared during double-fault rollback");

    // Also test ~DeviceArena() when get_in_order_queue() throws during teardown.
    st.reset();
    void* leaked_sim = nullptr;
    {
        strata::core::DeviceArena arena(1024, /*ordinal=*/1, /*poison=*/false);
        leaked_sim = arena.base();
        dpct::select_device(2);
        st.throw_on_get_in_order_queue = true;
    }
    CHECK(st.registered_allocs.empty(), "registry cleared even when get_in_order_queue throws in dtor");
    CHECK(st.current_device == 2, "device 2 restored even when get_in_order_queue throws in dtor");
    if (leaked_sim) {
        st.live_allocs.erase(leaked_sim);
        std::free(leaked_sim);
    }

    if (g_failures != 0) return 1;
    std::printf("device_arena_sycl_test: passed\n");
    return 0;
}

#endif
