// Windows IOCP teardown and concurrency regression tests for DirectFile.
// Registered under WIN32 in cmake/backends/cpu.cmake.
#include "strata/platform/direct_file.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using strata::platform::Completion;
using strata::platform::DirectFile;
using strata::platform::ReadRequest;

namespace strata::platform::testing {
size_t last_close_all_reqs_for_test();
size_t last_close_free_reqs_for_test();
}  // namespace strata::platform::testing

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

std::string to_utf8(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    check(n > 0, "WideCharToMultiByte size");
    std::string s((size_t) n, '\0');
    check(WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr) == n,
          "WideCharToMultiByte encode");
    return s;
}

}  // namespace

int main() {
    wchar_t tmp[MAX_PATH];
    const DWORD tn = GetTempPathW(MAX_PATH, tmp);
    check(tn > 0 && tn < MAX_PATH, "temp path");

    const std::wstring file = std::wstring(tmp) + L"strata-teardown-win-" + std::to_wstring(GetCurrentProcessId()) + L".bin";
    constexpr size_t kFileBytes = 1024u * 1024u;
    HANDLE h = CreateFileW(file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(h != INVALID_HANDLE_VALUE, "create temp file");
    std::vector<char> payload(kFileBytes, 'q');
    DWORD wrote = 0;
    check(WriteFile(h, payload.data(), (DWORD) payload.size(), &wrote, nullptr) && wrote == payload.size(),
          "write temp file");
    CloseHandle(h);

    const std::string path = to_utf8(file);
    int rc = 0;

    try {
        // 1. Active-read cancellation + immediate buffer zeroing and freeing after close() and ~DirectFile().
        {
            for (int iter = 0; iter < 16; ++iter) {
                auto f = std::make_unique<DirectFile>();
                std::string err;
                check(f->open(path, err), ("open cancel iter: " + err).c_str());
                const uint32_t align = f->sector_alignment();
                check(align >= DirectFile::alignment() && (align & (align - 1)) == 0, "valid sector alignment");

                constexpr size_t kReads = 64;
                const uint64_t pages = kFileBytes / align;
                void* buf = DirectFile::alloc_aligned((size_t) align * kReads);
                check(buf != nullptr, "alloc_aligned cancel buf");
                std::memset(buf, 0x5A, (size_t) align * kReads);

                std::vector<ReadRequest> batch(kReads);
                for (size_t i = 0; i < kReads; ++i) {
                    batch[i] = ReadRequest{(i % pages) * align, static_cast<char*>(buf) + i * align, align, (uint64_t) i};
                }
                check(f->submit_batch(batch.data(), batch.size(), err), ("submit_batch cancel: " + err).c_str());

                if ((iter & 1) == 0) {
                    f->close();
                    check(!f->is_open(), "is_open must be false after close()");
                    check(f->sector_alignment() == DirectFile::alignment(), "sector_alignment must reset on close()");
                    check(strata::platform::testing::last_close_free_reqs_for_test() ==
                              strata::platform::testing::last_close_all_reqs_for_test(),
                          "close() leaked active Req slots");
                    // Immediately zero and unmap buffer after close() to catch any lingering kernel DMA writes.
                    std::memset(buf, 0, (size_t) align * kReads);
                    DirectFile::free_aligned(buf);
                    f.reset();
                } else {
                    // Destroy directly with active reads in flight.
                    f.reset();
                    check(strata::platform::testing::last_close_free_reqs_for_test() ==
                              strata::platform::testing::last_close_all_reqs_for_test(),
                          "~DirectFile() leaked active Req slots");
                    std::memset(buf, 0, (size_t) align * kReads);
                    DirectFile::free_aligned(buf);
                }
            }
        }

        // 2. Multiple threads blocked in wait(..., -1) must all return 0 promptly when close() runs.
        {
            DirectFile f;
            std::string err;
            for (int iter = 0; iter < 8; ++iter) {
                check(f.open(path, err), ("open multi-waiter: " + err).c_str());
                constexpr int kWaiters = 4;
                std::atomic<int> started{0};
                std::atomic<int> returned[kWaiters];
                for (int i = 0; i < kWaiters; ++i) returned[i].store(-1, std::memory_order_relaxed);

                std::vector<std::thread> waiters;
                waiters.reserve(kWaiters);
                for (int i = 0; i < kWaiters; ++i) {
                    waiters.emplace_back([&, i] {
                        started.fetch_add(1, std::memory_order_release);
                        Completion wc{};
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

                check(elapsed_ms < 2000, "close() did not promptly wake blocked wait() threads");
                for (int i = 0; i < kWaiters; ++i) {
                    check(returned[i].load(std::memory_order_acquire) == 0, "blocked waiter did not return 0 on close()");
                }
            }
        }

        // 3. Concurrent submit(), wake(), wait(), and close() stress loop.
        {
            DirectFile f;
            std::string err;
            void* mem = DirectFile::alloc_aligned(64u * 1024u);
            check(mem != nullptr, "alloc_aligned stress mem");
            try {
                for (int iter = 0; iter < 32; ++iter) {
                    check(f.open(path, err), ("open stress: " + err).c_str());
                    const uint32_t align = f.sector_alignment();
                    std::atomic<bool> go{false};
                    std::atomic<bool> bad_error{false};

                    std::thread submitter([&] {
                        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                        for (uint64_t tag = 0; tag < 128; ++tag) {
                            std::string sub_err;
                            if (!f.submit(0, mem, align, tag, sub_err)) {
                                if (sub_err != "DirectFile: not open") {
                                    bad_error.store(true, std::memory_order_release);
                                }
                                break;
                            }
                        }
                    });
                    std::thread waker([&] {
                        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                        for (int i = 0; i < 64; ++i) {
                            f.wake();
                            if ((i & 7) == 0) std::this_thread::yield();
                        }
                    });
                    std::thread waiter([&] {
                        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                        Completion cs[8];
                        for (int i = 0; i < 16; ++i) {
                            const int n = f.wait(cs, 8, 50);
                            if (n == 0 && !f.is_open()) break;
                        }
                    });

                    go.store(true, std::memory_order_release);
                    if ((iter & 1) == 0) std::this_thread::yield();
                    f.close();

                    submitter.join();
                    waker.join();
                    waiter.join();

                    check(!bad_error.load(std::memory_order_acquire), "concurrent submit() failed with unexpected error");
                    check(strata::platform::testing::last_close_free_reqs_for_test() ==
                              strata::platform::testing::last_close_all_reqs_for_test(),
                          "concurrent stress close() leaked Req slots");
                }
            } catch (...) {
                DirectFile::free_aligned(mem);
                throw;
            }
            DirectFile::free_aligned(mem);
        }

        // 4. Reopen isolation (zero stale completions) and Req* slot reuse without leaking all_reqs.
        {
            DirectFile f;
            std::string err;
            check(f.open(path, err), ("open reopen-1: " + err).c_str());
            const uint32_t align = f.sector_alignment();
            constexpr size_t kReads = 32;
            const uint64_t pages = kFileBytes / align;
            void* mem = DirectFile::alloc_aligned((size_t) align * kReads);
            check(mem != nullptr, "alloc_aligned reopen mem");

            try {
                // First round: submit active reads and close without waiting.
                for (size_t i = 0; i < kReads; ++i) {
                    check(f.submit((i % pages) * align, static_cast<char*>(mem) + i * align, align, 1000ull + i, err),
                          ("submit reopen-1: " + err).c_str());
                }
                f.close();
                const size_t baseline_all_reqs = strata::platform::testing::last_close_all_reqs_for_test();
                check(strata::platform::testing::last_close_free_reqs_for_test() == baseline_all_reqs,
                      "reopen-1 close() did not return all Req slots to free_reqs");

                // Repeat reopen + read + close many times; all_reqs must stay bounded (slots reused, never leaked).
                size_t max_all_reqs = baseline_all_reqs;
                for (int round = 0; round < 12; ++round) {
                    std::memset(mem, 0, (size_t) align * kReads);
                    check(f.open(path, err), ("reopen: " + err).c_str());

                    Completion stale{};
                    check(f.wait(&stale, 1, 0) == 0, "stale completion observed on reopen");

                    const uint64_t base_tag = (uint64_t) (round + 2) * 10000ull;
                    for (size_t i = 0; i < kReads; ++i) {
                        check(f.submit((i % pages) * align, static_cast<char*>(mem) + i * align, align, base_tag + i, err),
                              ("submit reopened: " + err).c_str());
                    }

                    if ((round & 1) == 0) {
                        // Drain all completions and verify data.
                        std::vector<bool> seen(kReads, false);
                        size_t done = 0;
                        while (done < kReads) {
                            Completion cs[16];
                            const int n = f.wait(cs, 16, 5000);
                            check(n > 0, "reopened read completion timeout");
                            for (int i = 0; i < n; ++i) {
                                check(cs[i].tag >= base_tag && cs[i].tag < base_tag + kReads,
                                      "reopened completion tag out of range");
                                const size_t idx = (size_t) (cs[i].tag - base_tag);
                                check(!seen[idx], "duplicate completion on reopen");
                                check(cs[i].ok && cs[i].bytes == align, "reopened read failed");
                                check(static_cast<char*>(mem)[idx * align] == 'q', "reopened read payload mismatch");
                                seen[idx] = true;
                                ++done;
                            }
                        }
                    }

                    f.close();
                    const size_t cur_all = strata::platform::testing::last_close_all_reqs_for_test();
                    const size_t cur_free = strata::platform::testing::last_close_free_reqs_for_test();
                    check(cur_free == cur_all, "reopen round close() leaked Req slots");
                    if (cur_all > max_all_reqs) max_all_reqs = cur_all;
                }
                check(max_all_reqs <= kReads, "all_reqs grew beyond max concurrent reads across reopen rounds");
            } catch (...) {
                DirectFile::free_aligned(mem);
                throw;
            }
            DirectFile::free_aligned(mem);
        }

        std::cout << "direct_file_teardown_win: passed\n";
    } catch (const std::exception& e) {
        std::cerr << "direct_file_teardown_win: FAILED: " << e.what() << '\n';
        rc = 1;
    }

    DeleteFileW(file.c_str());
    return rc;
}
