// src/platform/direct_file_test.cpp - DirectFile teardown tests: closing and destroying with queued
// and in-flight reads, buffer release immediately after close, and rapid close/reopen cycles.
#include "strata/platform/direct_file.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
#endif

using strata::platform::Completion;
using strata::platform::DirectFile;

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct TempFile {
    std::string path;
#if defined(_WIN32)
    std::wstring wpath;
#endif

    explicit TempFile(size_t bytes) {
        std::vector<char> payload(bytes, 'A');
#if defined(_WIN32)
        wchar_t tmp[MAX_PATH];
        const DWORD tn = GetTempPathW(MAX_PATH, tmp);
        check(tn > 0 && tn < MAX_PATH, "GetTempPathW");
        wpath = std::wstring(tmp) + L"strata-direct-teardown-" + std::to_wstring(GetCurrentProcessId()) + L".bin";
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(h != INVALID_HANDLE_VALUE, "CreateFileW temp file");
        DWORD wrote = 0;
        const BOOL ok = WriteFile(h, payload.data(), (DWORD) payload.size(), &wrote, nullptr);
        CloseHandle(h);
        check(ok && wrote == payload.size(), "WriteFile temp file");
        const int n = WideCharToMultiByte(CP_UTF8, 0, wpath.c_str(), (int) wpath.size(), nullptr, 0, nullptr, nullptr);
        check(n > 0, "WideCharToMultiByte size");
        path.assign((size_t) n, '\0');
        check(WideCharToMultiByte(CP_UTF8, 0, wpath.c_str(), (int) wpath.size(), path.data(), n, nullptr, nullptr) == n,
              "WideCharToMultiByte encode");
#else
        char tmpl[] = "/tmp/strata-direct-teardown-XXXXXX";
        const int fd = mkstemp(tmpl);
        check(fd >= 0, "mkstemp");
        ::close(fd);
        path = tmpl;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        check(static_cast<bool>(f), "open temp file");
        f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        check(static_cast<bool>(f), "write temp file");
#endif
    }

    ~TempFile() {
#if defined(_WIN32)
        if (!wpath.empty()) DeleteFileW(wpath.c_str());
#else
        if (!path.empty()) ::unlink(path.c_str());
#endif
    }

    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

struct AlignedBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit AlignedBuf(size_t n) : ptr(DirectFile::alloc_aligned(n)), bytes(n) {
        check(ptr != nullptr, "alloc_aligned");
        std::memset(ptr, 0, n);
    }
    ~AlignedBuf() {
        if (ptr) DirectFile::free_aligned(ptr);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

void submit_mixed_batch(DirectFile& f, char* buf, uint32_t align, size_t file_bytes, int count, uint64_t base_tag) {
    std::string err;
    const uint64_t pages = file_bytes / align;
    for (int i = 0; i < count; ++i) {
        // Mix in-bounds reads across the file with occasional past-EOF reads so both IOCP and immediate paths run.
        const uint64_t off = (i % 16 == 15)
            ? (uint64_t) file_bytes + (uint64_t) align
            : ((uint64_t) (i * 7) % pages) * align;
        check(f.submit(off, buf + (size_t) i * align, align, base_tag + (uint64_t) i, err),
              ("submit: " + err).c_str());
    }
    f.wake();
}

}  // namespace

int main() {
    constexpr size_t kFileBytes = 4u * 1024u * 1024u;
    try {
        // 1. Closing an unopened DirectFile is a safe no-op.
        {
            DirectFile f;
            check(!f.is_open(), "new DirectFile must not be open");
            f.close();
            f.close();
        }

        TempFile tf(kFileBytes);
        std::string err;

        uint32_t align = DirectFile::alignment();
        {
            DirectFile probe;
            check(probe.open(tf.path, err), ("probe open: " + err).c_str());
            align = probe.sector_alignment();
            check(align >= DirectFile::alignment() && (align & (align - 1)) == 0, "valid sector alignment");
            check(kFileBytes >= (size_t) align * 16, "temp file too small for sector alignment");
            probe.close();
        }

        // 2. Close with queued and in-flight reads, then immediately release caller buffer.
        {
            constexpr int kBatch = 64;
            DirectFile f;
            check(f.open(tf.path, err), ("open for close-drain: " + err).c_str());
            {
                AlignedBuf buf((size_t) align * kBatch);
                submit_mixed_batch(f, static_cast<char*>(buf.ptr), align, kFileBytes, kBatch, 1000ull);
                f.close();
                check(!f.is_open(), "is_open must be false after close");
                std::memset(buf.ptr, 0x5A, buf.bytes);
            }
            // Double-close after draining must also be safe.
            f.close();
        }

        // 3. Destroy (~DirectFile) with queued and in-flight reads pending, then immediately release buffer.
        for (int iter = 0; iter < 12; ++iter) {
            constexpr int kBatch = 48;
            AlignedBuf buf((size_t) align * kBatch);
            {
                DirectFile f;
                check(f.open(tf.path, err), ("open for dtor-drain: " + err).c_str());
                submit_mixed_batch(f, static_cast<char*>(buf.ptr), align, kFileBytes, kBatch,
                                   10000ull + (uint64_t) iter * 1000ull);
                // Intentionally let ~DirectFile() cancel and drain without calling close() or wait().
            }
            std::memset(buf.ptr, 0xA5, buf.bytes);
        }

        // 4. Rapid close and reopen cycles with queued/in-flight reads, partial drains, and wake packets.
        {
            constexpr int kCycles = 25;
            constexpr int kBatch = 32;
            DirectFile f;
            AlignedBuf buf((size_t) align * kBatch);

            for (int cycle = 0; cycle < kCycles; ++cycle) {
                check(f.open(tf.path, err), ("cycle open: " + err).c_str());
                submit_mixed_batch(f, static_cast<char*>(buf.ptr), align, kFileBytes, kBatch,
                                   100000ull + (uint64_t) cycle * 1000ull);

                if (cycle % 2 == 0) {
                    // Drain a partial subset so in_flight is partially decremented by wait() and partially by close().
                    Completion partial[4];
                    (void) f.wait(partial, 4, 0);
                }

                f.close();
                std::memset(buf.ptr, 0xCC, buf.bytes);

                // Reopen immediately and verify no stale completions leak across close/reopen.
                check(f.open(tf.path, err), ("cycle reopen: " + err).c_str());
                Completion c{};
                check(f.wait(&c, 1, 0) == 0, "stale completion after close/reopen");

                const uint64_t fresh_tag = 900000ull + (uint64_t) cycle;
                check(f.submit(0, buf.ptr, align, fresh_tag, err), ("fresh submit: " + err).c_str());
                const int n = f.wait(&c, 1, 5000);
                check(n == 1 && c.ok && c.tag == fresh_tag && c.bytes == align,
                      "fresh read after reopen failed");
                check(static_cast<char*>(buf.ptr)[0] == 'A' && static_cast<char*>(buf.ptr)[align - 1] == 'A',
                      "fresh read data mismatch");

                f.close();
            }
        }

        std::cout << "direct_file_test: passed close/destroy drain and rapid close/reopen cycles\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "direct_file_test: FAILED: " << e.what() << '\n';
        return 1;
    }
}
