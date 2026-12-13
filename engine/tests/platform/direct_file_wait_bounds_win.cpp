// Windows IOCP regression test for DirectFile::wait output-buffer bounds and overflow queuing.
// Registered under WIN32 in cmake/backends/cpu.cmake.
#include "strata/platform/direct_file.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using strata::platform::Completion;
using strata::platform::DirectFile;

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

constexpr Completion kCanary{0xDEADBEEFCAFEBABEull, 0xA5A55A5Au, true};

bool is_canary(const Completion& c) {
    return c.tag == kCanary.tag && c.bytes == kCanary.bytes && c.ok == kCanary.ok;
}

void check_canaries(const std::vector<Completion>& buf, int from) {
    for (size_t i = (size_t) from; i < buf.size(); ++i) {
        check(is_canary(buf[i]), "DirectFile::wait wrote past out[0..n-1]");
    }
}

}  // namespace

int main() {
    wchar_t tmp[MAX_PATH];
    const DWORD tn = GetTempPathW(MAX_PATH, tmp);
    check(tn > 0 && tn < MAX_PATH, "temp path");

    const std::wstring file = std::wstring(tmp) + L"strata-wait-bounds-" + std::to_wstring(GetCurrentProcessId()) + L".bin";
    constexpr size_t kFileBytes = 256u * 1024u;
    HANDLE h = CreateFileW(file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(h != INVALID_HANDLE_VALUE, "create temp file");
    std::vector<char> payload(kFileBytes, 'z');
    DWORD wrote = 0;
    check(WriteFile(h, payload.data(), (DWORD) payload.size(), &wrote, nullptr) && wrote == payload.size(),
          "write temp file");
    CloseHandle(h);

    void* mem = nullptr;
    int rc = 0;
    try {
        DirectFile f;
        std::string err;
        check(f.open(to_utf8(file), err), ("open: " + err).c_str());

        const uint32_t align = f.sector_alignment();
        check(align >= DirectFile::alignment() && (align & (align - 1)) == 0, "valid sector alignment");
        check(kFileBytes >= (size_t) align * 4, "temp file too small for sector alignment");

        constexpr int kInBoundsReads = 8;
        constexpr int kEofReads = 4;
        constexpr int kTotalReads = kInBoundsReads + kEofReads;
        constexpr int kCanaries = 64;

        mem = DirectFile::alloc_aligned((size_t) align * kTotalReads);
        check(mem != nullptr, "alloc_aligned");

        // 1. max <= 0 and out == nullptr must return 0 without touching out or consuming completions.
        {
            std::vector<Completion> buf(8, kCanary);
            check(f.submit(0, mem, align, 42ull, err), ("submit guard read: " + err).c_str());
            f.wake();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));

            check(f.wait(buf.data(), 0, 50) == 0, "wait(max=0) must return 0");
            check_canaries(buf, 0);
            check(f.wait(buf.data(), -1, 50) == 0, "wait(max=-1) must return 0");
            check_canaries(buf, 0);
            check(f.wait(buf.data(), -100, 50) == 0, "wait(max=-100) must return 0");
            check_canaries(buf, 0);
            check(f.wait(nullptr, 4, 50) == 0, "wait(out=nullptr) must return 0");

            // The submitted read must still be delivered intact (not dropped by the rejected calls).
            bool saw_guard_read = false;
            for (int tries = 0; tries < 16 && !saw_guard_read; ++tries) {
                Completion w{};
                const int n = f.wait(&w, 1, 5000);
                check(n == 1, "guard read completion timeout");
                if (w.tag == DirectFile::WAKE_TAG) {
                    check(w.ok && w.bytes == 0, "bad guard WAKE_TAG");
                } else {
                    check(w.tag == 42ull && w.ok && w.bytes == align, "guard read completion mismatch");
                    saw_guard_read = true;
                }
            }
            check(saw_guard_read, "guard read completion lost");
            Completion w{};
            while (f.wait(&w, 1, 0) > 0) {
                check(w.tag == DirectFile::WAKE_TAG && w.ok && w.bytes == 0, "unexpected non-wake completion");
            }
        }

        // 2. Mix overlapped in-bounds reads, past-EOF reads (immediate queue + nullptr IOCP nudge),
        //    and wake() calls against small out buffers with trailing canaries.
        const int max_values[] = {1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3};
        const uint64_t in_bounds_pages = kFileBytes / align;

        for (size_t round = 0; round < sizeof(max_values) / sizeof(max_values[0]); ++round) {
            const int max = max_values[round];
            const uint64_t base_tag = (uint64_t) (round + 1) * 1000ull;

            // Submit in-bounds reads on the main thread while optionally submitting EOF reads + wake()
            // concurrently so impl_->immediate fills while wait() is in GetQueuedCompletionStatusEx.
            std::jthread eof_submitter;
            auto submit_eofs = [&] {
                std::string local_err;
                for (int i = 0; i < kEofReads; ++i) {
                    const uint64_t off = (uint64_t) kFileBytes + (uint64_t) (i + 1) * align;
                    char* dst = static_cast<char*>(mem) + (size_t) (kInBoundsReads + i) * align;
                    check(f.submit(off, dst, align, base_tag + (uint64_t) (kInBoundsReads + i), local_err),
                          ("submit EOF: " + local_err).c_str());
                }
                f.wake();
            };

            if (round % 2 == 0) {
                eof_submitter = std::jthread(submit_eofs);
            } else {
                submit_eofs();
            }

            for (int i = 0; i < kInBoundsReads; ++i) {
                const uint64_t off = ((uint64_t) i % in_bounds_pages) * align;
                char* dst = static_cast<char*>(mem) + (size_t) i * align;
                check(f.submit(off, dst, align, base_tag + (uint64_t) i, err),
                      ("submit read: " + err).c_str());
            }
            f.wake();

            std::vector<bool> seen((size_t) kTotalReads, false);
            int remaining = kTotalReads;
            std::vector<Completion> buf((size_t) (max + kCanaries), kCanary);

            while (remaining > 0) {
                std::fill(buf.begin(), buf.end(), kCanary);
                const int n = f.wait(buf.data(), max, 5000);
                check(n > 0, "wait timed out before all completions arrived");
                check(n <= max, "wait returned more than max completions");
                check_canaries(buf, n);

                for (int i = 0; i < n; ++i) {
                    const Completion& c = buf[(size_t) i];
                    if (c.tag == DirectFile::WAKE_TAG) {
                        check(c.ok && c.bytes == 0, "bad WAKE_TAG completion");
                        continue;
                    }
                    check(c.tag >= base_tag && c.tag < base_tag + (uint64_t) kTotalReads,
                          "completion tag out of round range");
                    const size_t idx = (size_t) (c.tag - base_tag);
                    check(!seen[idx], "duplicate completion tag");
                    seen[idx] = true;
                    --remaining;

                    if (idx < (size_t) kInBoundsReads) {
                        check(c.ok && c.bytes == align, "in-bounds read completion mismatch");
                        check(static_cast<char*>(mem)[idx * align] == 'z', "in-bounds read payload mismatch");
                    } else {
                        check(c.ok && c.bytes == 0, "EOF read completion mismatch");
                    }
                }
            }

            if (eof_submitter.joinable()) eof_submitter.join();

            // Drain any leftover wake packets and verify no duplicate read tags remain.
            for (;;) {
                std::fill(buf.begin(), buf.end(), kCanary);
                const int n = f.wait(buf.data(), max, 0);
                check(n >= 0 && n <= max, "drain wait returned out-of-range count");
                check_canaries(buf, n);
                if (n == 0) break;
                for (int i = 0; i < n; ++i) {
                    check(buf[(size_t) i].tag == DirectFile::WAKE_TAG, "extra non-wake completion after round");
                }
            }
        }

        f.close();
        std::cout << "direct_file_wait_bounds_win: passed\n";
    } catch (const std::exception& e) {
        std::cerr << "direct_file_wait_bounds_win: FAILED: " << e.what() << '\n';
        rc = 1;
    }

    DirectFile::free_aligned(mem);
    DeleteFileW(file.c_str());
    return rc;
}
