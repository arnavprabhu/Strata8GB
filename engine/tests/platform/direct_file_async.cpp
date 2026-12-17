#include "strata/platform/direct_file.hpp"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
using strata::platform::DirectFile;
using strata::platform::Completion;
using strata::platform::ReadRequest;
#if defined(__linux__)
namespace strata::platform::testing {
void set_aio_setup_errno_for_test(int err);
bool last_open_used_linux_aio_for_test();
}  // namespace strata::platform::testing
#endif
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

static void verify_batch_and_lifecycle(DirectFile& f, const char* name, void* memory) {
    std::string error;
    check(f.sector_alignment() >= DirectFile::alignment() && (f.sector_alignment() & (f.sector_alignment() - 1)) == 0,
          "sector_alignment must be power-of-two >= 4096");
    check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");

    // Atomic batch validation: an unaligned second entry must reject the entire batch without queuing the first.
    ReadRequest bad_batch[2] = {
        {0, memory, 4096, 1000},
        {4096, static_cast<char*>(memory) + 1, 4096, 1001},
    };
    check(!f.submit_batch(bad_batch, 2, error), "unaligned batch accepted");
    Completion stale;
    check(f.wait(&stale, 1, 50) == 0, "failed batch queued partial reads");

    // Aligned batch including short EOF on page 16 (17 bytes).
    std::memset(memory, 0, 4096 * 17);
    std::vector<ReadRequest> batch(17);
    for (unsigned i = 0; i < 17; ++i) {
        batch[i] = ReadRequest{i * 4096ull, static_cast<char*>(memory) + i * 4096, 4096u, i};
    }
    check(f.submit_batch(batch.data(), batch.size(), error), error.c_str());
    std::vector<bool> seen(17, false);
    unsigned count = 0;
    while (count < 17) {
        Completion c[17];
        int n = f.wait(c, 17, 5000);
        check(n > 0, "batch completion timeout");
        for (int i = 0; i < n; ++i) {
            check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated batch completion");
            seen[c[i].tag] = true;
            ++count;
            check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect batch full/EOF completion");
            check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "batch read data mismatch");
        }
    }

    // Wake during blocking wait().
    std::jthread waker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        f.wake();
    });
    Completion wc;
    check(f.wait(&wc, 1, 5000) == 1 && wc.tag == DirectFile::WAKE_TAG && wc.ok, "blocking wake lost");
    waker.join();

    // close() drain + reopen isolation.
    check(f.submit(0, memory, 4096, 99, error), error.c_str());
    f.close();
    std::memset(memory, 0, 4096);
    check(f.open(name, error), error.c_str());
    check(f.wait(&wc, 1, 0) == 0, "stale completion on reopen");
    check(f.submit(0, memory, 4096, 100, error), error.c_str());
    check(f.wait(&wc, 1, 5000) == 1 && wc.ok && wc.tag == 100 && wc.bytes == 4096u, "reopened read failed");
    check(static_cast<char*>(memory)[0] == 'x', "reopened read data mismatch");
}

int main() {
    char name[] = "/tmp/strata-direct-test-XXXXXX";
    int fd = mkstemp(name);
    if (fd < 0) return 1;
    close(fd);
    static_assert(strata::platform::round_up_sector_alignment(512, 4096) == 4096);
    static_assert(strata::platform::round_up_sector_alignment(8192, 4096) == 8192);
    static_assert(strata::platform::round_up_sector_alignment(4096, 12288) == 16384);
    for (size_t req_align : {size_t(512), size_t(8192), size_t(16384)}) {
        const size_t expect_align = req_align < DirectFile::alignment() ? DirectFile::alignment() : req_align;
        void* p = DirectFile::alloc_aligned(expect_align * 2, req_align);
        check(p != nullptr, "alloc_aligned with dynamic alignment failed");
        const bool aligned = (reinterpret_cast<uintptr_t>(p) % expect_align) == 0;
        DirectFile::free_aligned(p);
        check(aligned, "alloc_aligned did not honor requested alignment");
    }
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        { std::ofstream f(name, std::ios::binary); std::string bytes(4096 * 16 + 17, 'x'); f.write(bytes.data(), bytes.size()); }
        DirectFile f;
        std::string error;
        unsetenv("STRATA_DIRECT_FILE_AIO");
        setenv("STRATA_IO_THREADS", "4", 1);   // the pool's size (out-of-range values are clamped to 1..64)
        check(f.open(name, error), error.c_str());
#if defined(__linux__)
        check(!strata::platform::testing::last_open_used_linux_aio_for_test(), "default path must not use Linux AIO");
#endif
        check(f.sector_alignment() >= DirectFile::alignment() && (f.sector_alignment() & (f.sector_alignment() - 1)) == 0,
              "sector_alignment must be power-of-two >= 4096");
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        for (unsigned i = 0; i < 17; ++i)
            check(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error.c_str());
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        check(f.submit(0, memory, 4096, 99, error), error.c_str());
        f.close(); // Must drain outstanding buffer writes before returning.
        check(f.sector_alignment() == DirectFile::alignment(), "sector_alignment must reset to 4096 on close");
        std::memset(memory, 0, 4096);
        check(f.open(name, error), error.c_str());
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        check(f.submit(0, memory, 4096, 100, error), error.c_str());
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        verify_batch_and_lifecycle(f, name, memory);
        f.close();

#if defined(__linux__)
        // Opt-in Linux native AIO path
        setenv("STRATA_DIRECT_FILE_AIO", "1", 1);
        strata::platform::testing::set_aio_setup_errno_for_test(0);
        check(f.open(name, error), error.c_str());
        if (strata::platform::testing::last_open_used_linux_aio_for_test()) {
            verify_batch_and_lifecycle(f, name, memory);

            // Queue-depth overflow (> 256 AIO ring capacity): every queued request must produce exactly one completion.
            constexpr unsigned kOverflow = 300;
            std::vector<ReadRequest> big(kOverflow);
            for (unsigned i = 0; i < kOverflow; ++i) {
                const unsigned page = i % 16;
                big[i] = ReadRequest{page * 4096ull, static_cast<char*>(memory) + page * 4096, 4096u, i};
            }
            check(f.submit_batch(big.data(), big.size(), error), error.c_str());
            std::vector<bool> big_seen(kOverflow, false);
            unsigned big_done = 0;
            while (big_done < kOverflow) {
                Completion cs[64];
                int n = f.wait(cs, 64, 5000);
                check(n > 0, "AIO overflow completion timeout");
                for (int i = 0; i < n; ++i) {
                    check(cs[i].tag < kOverflow && !big_seen[cs[i].tag], "AIO overflow wrong/duplicate tag");
                    check(cs[i].ok && cs[i].bytes == 4096u, "AIO overflow read failed");
                    big_seen[cs[i].tag] = true;
                    ++big_done;
                }
            }

            // Multiple threads blocked in wait(..., -1) must all return 0 promptly when close() runs.
            {
                constexpr int kWaiters = 3;
                std::atomic<int> started{0};
                std::atomic<int> returned[kWaiters];
                for (int i = 0; i < kWaiters; ++i) returned[i].store(-1, std::memory_order_relaxed);
                std::vector<std::thread> waiters;
                waiters.reserve(kWaiters);
                for (int i = 0; i < kWaiters; ++i) {
                    waiters.emplace_back([&, i] {
                        started.fetch_add(1, std::memory_order_release);
                        Completion wc;
                        returned[i].store(f.wait(&wc, 1, -1), std::memory_order_release);
                    });
                }
                while (started.load(std::memory_order_acquire) < kWaiters) {
                    std::this_thread::yield();
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                const auto t0 = std::chrono::steady_clock::now();
                f.close();
                for (auto& t : waiters) t.join();
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                check(elapsed_ms < 2000, "AIO close() did not promptly wake blocked wait() threads");
                for (int i = 0; i < kWaiters; ++i) {
                    check(returned[i].load(std::memory_order_acquire) == 0, "AIO waiter did not return 0 on close()");
                }
            }

            // Concurrent submit() and close() stress loop: every submit either succeeds before teardown
            // or fails cleanly with "DirectFile: not open" (and must be TSan-clean).
            for (int iter = 0; iter < 32; ++iter) {
                check(f.open(name, error), error.c_str());
                check(strata::platform::testing::last_open_used_linux_aio_for_test(), "AIO reopen did not use Linux AIO");
                std::atomic<bool> go{false};
                std::atomic<bool> bad_error{false};
                std::thread submitter([&] {
                    go.store(true, std::memory_order_release);
                    for (uint64_t tag = 0; tag < 256; ++tag) {
                        std::string sub_err;
                        if (!f.submit(0, memory, 4096, tag, sub_err)) {
                            if (sub_err != "DirectFile: not open") {
                                bad_error.store(true, std::memory_order_release);
                            }
                            break;
                        }
                    }
                });
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                if ((iter & 1) == 0) std::this_thread::yield();
                f.close();
                submitter.join();
                check(!bad_error.load(std::memory_order_acquire), "concurrent submit() failed with unexpected error");
            }
            f.close();
        } else {
            // In a seccomp-restricted environment without AIO, open() must still have fallen back cleanly.
            verify_batch_and_lifecycle(f, name, memory);
            f.close();
        }

        // Deterministic fallback tests for SYS_io_setup EAGAIN and ENOSYS.
        for (int err_code : {EAGAIN, ENOSYS}) {
            strata::platform::testing::set_aio_setup_errno_for_test(err_code);
            check(f.open(name, error), error.c_str());
            check(!strata::platform::testing::last_open_used_linux_aio_for_test(), "AIO fallback did not activate");
            verify_batch_and_lifecycle(f, name, memory);
            f.close();
        }
        strata::platform::testing::set_aio_setup_errno_for_test(0);
        unsetenv("STRATA_DIRECT_FILE_AIO");
#endif

        DirectFile::free_aligned(memory); unlink(name);
        std::cout << "direct_file_async: passed queued reads, batch submit, short EOF, wake, close drain, reopen, Linux AIO & fallback\n";
        return 0;
    } catch (const std::exception& e) {
#if defined(__linux__)
        strata::platform::testing::set_aio_setup_errno_for_test(0);
#endif
        DirectFile::free_aligned(memory); unlink(name);
        std::cerr << e.what() << '\n'; return 1;
    }
}
