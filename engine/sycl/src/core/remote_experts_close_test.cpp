// sycl/src/core/remote_experts_close_test.cpp - RemoteExperts must not borrow or destroy a device's default in-order queue.
//
// RemoteExperts used to initialize stream_ to &dpct::get_in_order_queue() and reset stream_ back to it in close().
// When open() failed on an early path after setting device_ and before create_queue(true), close() passed the borrowed
// default queue to destroy_queue(), freeing dpct's _q_in_order (the same use-after-free pattern as #5405). This test
// constructs, closes, fails open() early, calls begin() while unopened, and destroys RemoteExperts, then:
//   1. makes 8 new dpct queues: a freed default queue's memory comes back as one of them at the same address, whereas
//      a live default queue cannot be reused;
//   2. copies and runs a kernel on the default queue.
// Needs one SYCL device (the Arc, or a CPU device); exits 77 (skipped) without one.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/remote_experts.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

class EmptyExpertSource final : public strata::core::ExpertSource {
public:
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
};

int verify_default_queue_alive(const char* label, sycl::queue* before) {
    int fail = 0;
    std::vector<sycl::queue*> fresh;
    for (int i = 0; i < 8; ++i) fresh.push_back(dpct::get_current_device().create_queue(true));
    for (sycl::queue* q : fresh) {
        if (q == before) {
            std::printf("  [%s] a new queue took the default queue's address %p: close() freed the default queue\n",
                        label, (void*) q);
            ++fail;
        }
    }
    for (sycl::queue*& q : fresh) dpct::get_current_device().destroy_queue(q);
    if (fail) return fail;   // the default queue is gone: do not use it

    sycl::queue& q = dpct::get_in_order_queue();
    if (&q != before) {
        std::printf("  [%s] the default queue moved (%p -> %p)\n", label, (void*) before, (void*) &q);
        ++fail;
    }
    try {
        const size_t n = 4096;
        std::vector<int> host(n), back(n, -1);
        for (size_t i = 0; i < n; ++i) host[i] = (int) (i * 7 + 3);
        int* d = sycl::malloc_device<int>(n, q);
        q.memcpy(d, host.data(), n * sizeof(int)).wait();
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] += 1; }).wait();
        q.memcpy(back.data(), d, n * sizeof(int)).wait();
        sycl::free(d, q);
        for (size_t i = 0; i < n; ++i) {
            if (back[i] != host[i] + 1) {
                ++fail;
                std::printf("  [%s] wrong value at %zu: %d\n", label, i, back[i]);
                break;
            }
        }
    } catch (const std::exception& e) {
        std::printf("  [%s] the default queue failed after close(): %s\n", label, e.what());
        ++fail;
    }
    return fail;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev_count = 0;
    try {
        (void) dpct::get_current_device();
        dev_count = (int) dpct::device_count();
    } catch (const std::exception& e) {
        std::printf("remote_experts_close_test: no SYCL device (%s): skipped\n", e.what());
        return 77;
    }
    if (dev_count <= 0) {
        std::printf("remote_experts_close_test: no SYCL device: skipped\n");
        return 77;
    }

    dpct::select_device(0);
    sycl::queue* before0 = &dpct::get_in_order_queue();
    std::printf("device 0: %s; default in-order queue at %p (device_count=%d)\n",
                before0->get_device().get_info<sycl::info::device::name>().c_str(),
                (void*) before0, dev_count);

    int fail = 0;
    strata::core::ExpertCache empty_primary;
    EmptyExpertSource empty_source;
    const std::vector<std::pair<int32_t, int32_t>> ranked = {{0, 0}};

    // Case 1: construct, close repeatedly, call begin() while unopened, fail open() early, and destroy.
    {
        strata::core::RemoteExperts r;
        r.close();
        r.close();

        float dummy_x[1] = {0.0f};
        int32_t dummy_ids[1] = {0};
        std::string begin_err;
        if (r.begin(0, dummy_x, dummy_ids, 1, 1, nullptr, nullptr, begin_err)) {
            std::printf("  unopened begin() unexpectedly succeeded\n");
            ++fail;
        }

        // Invalid device (0 is rejected by device < 1) fails open() before create_queue(true).
        std::vector<uint8_t> claimed = {1};
        std::string open_err;
        if (r.open(0, 1, 1, 1, ranked, empty_primary, empty_source, claimed, open_err)) {
            std::printf("  open(device=0) unexpectedly succeeded\n");
            ++fail;
        }
        r.close();
    }
    fail += verify_default_queue_alive("dev0 after unopened close/open-fail/destroy", before0);

    // Case 2: when a second SYCL device is present, trigger open() to set device_ = 1 and then
    // fail early before create_queue(true) (all experts already claimed -> selected.empty() -> close()).
    if (dev_count >= 2) {
        dpct::select_device(1);
        sycl::queue* before1 = &dpct::get_in_order_queue();
        std::printf("device 1: %s; default in-order queue at %p\n",
                    before1->get_device().get_info<sycl::info::device::name>().c_str(),
                    (void*) before1);

        // Constructed while device 0 is selected, opens device 1 and fails early.
        dpct::select_device(0);
        {
            strata::core::RemoteExperts r;
            std::vector<uint8_t> claimed = {1};
            std::string open_err;
            if (r.open(1, 1, 1, 1, ranked, empty_primary, empty_source, claimed, open_err)) {
                std::printf("  open(device=1, all claimed) from dev0 unexpectedly succeeded\n");
                ++fail;
            }
            r.close();
        }
        dpct::select_device(0);
        fail += verify_default_queue_alive("dev0 after dev1 early open() failure", before0);
        dpct::select_device(1);
        fail += verify_default_queue_alive("dev1 after dev1 early open() failure from dev0", before1);

        // Constructed while device 1 is selected, opens device 1 and fails early.
        dpct::select_device(1);
        {
            strata::core::RemoteExperts r;
            std::vector<uint8_t> claimed = {1};
            std::string open_err;
            if (r.open(1, 1, 1, 1, ranked, empty_primary, empty_source, claimed, open_err)) {
                std::printf("  open(device=1, all claimed) from dev1 unexpectedly succeeded\n");
                ++fail;
            }
            r.close();
        }
        dpct::select_device(1);
        fail += verify_default_queue_alive("dev1 after dev1 early open() failure from dev1", before1);
        dpct::select_device(0);
    }

    std::printf("remote_experts_close_test: %s\n",
                fail ? "FAILED" : "the default in-order queue is alive and works after RemoteExperts close(): ok");
    return fail ? 1 : 0;
}
