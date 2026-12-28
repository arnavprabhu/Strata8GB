// sycl/src/core/jthread_unwind_test.cpp - C++20 std::jthread exception-unwind cleanup for SYCL helper threads.
// Host only: no queue and no GPU.
//   jthread_unwind_test
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-100s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

namespace {

struct LifetimeTracker {
    std::atomic<bool> alive{true};
    std::atomic<bool>* worker_done = nullptr;
    bool worker_finished_before_dtor = false;

    explicit LifetimeTracker(std::atomic<bool>* done) : worker_done(done) {}
    ~LifetimeTracker() {
        worker_finished_before_dtor = worker_done != nullptr && worker_done->load(std::memory_order_acquire);
        alive.store(false, std::memory_order_release);
    }
};

// Case 1: Throwing while a local std::jthread is running unwinds cleanly (no std::terminate) and
// preserves captured stack state until the worker finishes and joins.
void test_exception_unwind_joins_and_preserves_state() {
    bool caught = false;
    bool worker_saw_alive = false;
    std::string herr;

    try {
        std::atomic<bool> started{false};
        std::atomic<bool> release_worker{false};
        std::atomic<bool> inner_done{false};
        LifetimeTracker inner_tracker(&inner_done);
        std::jthread th([&]() {
            started.store(true, std::memory_order_release);
            while (!release_worker.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            // Give the unwinding thread time to enter ~jthread() before completing.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            worker_saw_alive = inner_tracker.alive.load(std::memory_order_acquire);
            herr = "worker-completed";
            inner_done.store(true, std::memory_order_release);
        });

        while (!started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        release_worker.store(true, std::memory_order_release);
        throw std::runtime_error("simulated sycl::exception");
    } catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "exception unwinds past active std::jthread without calling std::terminate");
    check(worker_saw_alive, "captured stack object remains alive until std::jthread finishes");
    check(herr == "worker-completed", "worker output written before catch block runs");
}

// Case 2: Verify exact reverse destruction order between captured state and std::jthread.
void test_reverse_destruction_order() {
    bool finished_before_dtor = false;
    bool caught = false;

    try {
        struct OrderProbe {
            std::atomic<bool> done{false};
            bool* out;
            explicit OrderProbe(bool* o) : out(o) {}
            ~OrderProbe() { *out = done.load(std::memory_order_acquire); }
        } probe{&finished_before_dtor};

        std::jthread th([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            probe.done.store(true, std::memory_order_release);
        });

        throw std::runtime_error("simulated unwind");
    } catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "reverse destruction order test catches exception cleanly");
    check(finished_before_dtor, "std::jthread joins before earlier-declared captured local is destroyed");
}

// Case 3: Default-constructed, conditionally move-assigned std::jthread (cpu_thr / adapt_thr / reg pattern).
void test_move_assigned_jthread_unwind() {
    bool caught = false;
    bool observed_ok = false;

    try {
        bool adapt_ok = false;
        struct CopyOut {
            const bool* src;
            bool* dst;
            ~CopyOut() { *dst = *src; }
        } copy_out{&adapt_ok, &observed_ok};
        (void) copy_out;

        std::jthread adapt_thr;
        adapt_thr = std::jthread([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            adapt_ok = true;
        });

        throw std::runtime_error("simulated commit/load exception");
    } catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "move-assigned std::jthread unwinds cleanly on exception");
    check(observed_ok, "move-assigned std::jthread finishes writing captured bool before it leaves scope");
}

// Case 4: Release-before-join unwind guard (pl_adapt_thr + release_gpu_waits pattern).
void test_release_before_join_guard() {
    // 4a: Unexpected scope exit releases pending waits before joining so the worker cannot deadlock.
    {
        bool caught = false;
        bool worker_completed = false;
        std::atomic<bool> waits_released{false};
        std::atomic<bool> worker_started{false};

        try {
            std::atomic<bool> pl_adapt_done{true};
            bool pl_adapt_ok = false;
            std::jthread pl_adapt_thr;

            struct CopyResult {
                const bool* ok;
                bool* out;
                ~CopyResult() { *out = *ok; }
            } copy_result{&pl_adapt_ok, &worker_completed};
            (void) copy_result;

            struct UnwindGuard {
                std::jthread* thr;
                std::atomic<bool>* release_flag;
                ~UnwindGuard() {
                    if (thr->joinable()) {
                        release_flag->store(true, std::memory_order_release);
                        thr->join();
                    }
                }
            } guard{&pl_adapt_thr, &waits_released};
            (void) guard;

            pl_adapt_done.store(false, std::memory_order_release);
            pl_adapt_thr = std::jthread([&]() {
                worker_started.store(true, std::memory_order_release);
                while (!waits_released.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                pl_adapt_ok = true;
                pl_adapt_done.store(true, std::memory_order_release);
            });

            while (!worker_started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            throw std::runtime_error("simulated pipelined decode exception");
        } catch (const std::runtime_error&) {
            caught = true;
        }

        check(caught, "pl_adapt_thr unwind guard catches exception without deadlock");
        check(waits_released.load(std::memory_order_acquire), "unwind guard releases pending waits before joining");
        check(worker_completed, "blocked worker unblocks and writes pl_adapt_ok before scope finishes");
    }

    // 4b: Normal path where pl_adapt_thr is explicitly joined does not trigger the unwind release.
    {
        std::atomic<bool> waits_released{false};
        bool pl_adapt_ok = false;
        {
            std::jthread pl_adapt_thr;
            struct UnwindGuard {
                std::jthread* thr;
                std::atomic<bool>* release_flag;
                ~UnwindGuard() {
                    if (thr->joinable()) {
                        release_flag->store(true, std::memory_order_release);
                        thr->join();
                    }
                }
            } guard{&pl_adapt_thr, &waits_released};
            (void) guard;

            pl_adapt_thr = std::jthread([&]() { pl_adapt_ok = true; });
            if (pl_adapt_thr.joinable()) pl_adapt_thr.join();
        }
        check(pl_adapt_ok && !waits_released.load(std::memory_order_acquire),
              "normal explicit join leaves unwind guard as a no-op");
    }
}

}  // namespace

int main() {
    test_exception_unwind_joins_and_preserves_state();
    test_reverse_destruction_order();
    test_move_assigned_jthread_unwind();
    test_release_before_join_guard();
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
