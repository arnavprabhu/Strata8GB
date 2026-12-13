// the file-cache give-back during and after the expert load (include/strata/core/page_cache_drop.hpp).  No GPU.  Cases: the flag and the
// switch, one range and one whole file of a temporary file, every error path (empty path, missing file, bad descriptor, empty range) ignored,
// the final call over a mixed list (a missing file and a repeated path among good ones), the meminfo reader, the draft line.  (The device rule
// is checked in src/core/arch_defaults_test.cpp.)
#include "strata/core/page_cache_drop.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace strata::core;
namespace pcd = strata::core::page_cache_drop;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// portable environment edits for the non-Linux branch (MSVC has no setenv/unsetenv)
[[maybe_unused]] void set_env(const char *k, const char *v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}
[[maybe_unused]] void unset_env(const char *k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    ::unsetenv(k);
#endif
}

#if defined(__linux__)
// a temporary file of `bytes` bytes of a pattern, written through, flushed and read back once (so its pages are clean and cached); "" on failure
std::string make_file(size_t bytes) {
    char path[] = "/tmp/page_cache_drop_test_XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) return std::string();
    std::vector<unsigned char> buf(bytes);
    for (size_t i = 0; i < bytes; ++i) buf[i] = (unsigned char) (i * 131 + 7);
    bool ok = ::write(fd, buf.data(), bytes) == (ssize_t) bytes && ::fdatasync(fd) == 0;
    std::vector<unsigned char> back(bytes);
    ok = ok && ::pread(fd, back.data(), bytes, 0) == (ssize_t) bytes;
    ::close(fd);
    if (!ok) { ::unlink(path); return std::string(); }
    return std::string(path);
}
// how many pages of the file are resident (mincore); -1 when it cannot be told
long resident_pages(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return -1;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size == 0) { ::close(fd); return -1; }
    void* m = ::mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { ::close(fd); return -1; }
    const size_t page = (size_t) ::sysconf(_SC_PAGESIZE);
    const size_t n = ((size_t) st.st_size + page - 1) / page;
    std::vector<unsigned char> vec(n);
    long r = ::mincore(m, (size_t) st.st_size, vec.data()) == 0 ? 0 : -1;
    if (r == 0) for (unsigned char c : vec) r += c & 1;
    ::munmap(m, (size_t) st.st_size);
    ::close(fd);
    return r;
}
#endif
}  // namespace

int main() {
    // 1. the flag and the switch
    {
        arena_cache_drop_flag().store(false);
        CHECK(!pcd::enabled());
#if defined(__linux__)
        ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
        arena_cache_drop_flag().store(true);
        CHECK(pcd::enabled());
        ::setenv("STRATA_NO_ARENA_CACHE_DROP", "1", 1);
        CHECK(!pcd::enabled() && pcd::off_by_env());
        ::setenv("STRATA_NO_ARENA_CACHE_DROP", "0", 1);
        CHECK(pcd::enabled() && !pcd::off_by_env());
        ::setenv("STRATA_NO_ARENA_CACHE_DROP", "", 1);
        CHECK(pcd::enabled() && !pcd::off_by_env());
        ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
        // Headroom-based cache drop activation on Linux: opt-in only (STRATA_ARENA_CACHE_DROP_HEADROOM)
        ::unsetenv("STRATA_ARENA_CACHE_DROP_HEADROOM");
        CHECK(!pcd::headroom_on_by_env());
        ::setenv("STRATA_ARENA_CACHE_DROP_HEADROOM", "0", 1);
        CHECK(!pcd::headroom_on_by_env());
        ::setenv("STRATA_ARENA_CACHE_DROP_HEADROOM", "1", 1);
        CHECK(pcd::headroom_on_by_env());
        ::unsetenv("STRATA_ARENA_CACHE_DROP_HEADROOM");
        constexpr uint64_t GiB = 1ull << 30;
        // High RAM (128 GiB avail, 32 GiB arena, 32 GiB read): file_cache_keeps is true -> stays disabled
        arena_cache_drop_flag().store(false);
        CHECK(!pcd::enable_for_headroom(128 * GiB, 32 * GiB, 32 * GiB));
        CHECK(!arena_cache_drop_flag().load() && !pcd::enabled());
        // Low RAM (48 GiB avail, 32 GiB arena, 32 GiB read): file_cache_keeps is false -> enabled
        arena_cache_drop_flag().store(false);
        CHECK(pcd::enable_for_headroom(48 * GiB, 32 * GiB, 32 * GiB));
        CHECK(arena_cache_drop_flag().load() && pcd::enabled());
        // Unknown / zero available RAM -> enabled to protect low-RAM hosts from OOM
        arena_cache_drop_flag().store(false);
        CHECK(pcd::enable_for_headroom(0, 32 * GiB, 32 * GiB));
        CHECK(arena_cache_drop_flag().load() && pcd::enabled());
        // Pre-existing device-class default (e.g. AMD HIP iGPU / RDNA23) stays enabled on high-RAM hosts
        arena_cache_drop_flag().store(true);
        CHECK(pcd::enable_for_headroom(128 * GiB, 32 * GiB, 32 * GiB));
        CHECK(arena_cache_drop_flag().load() && pcd::enabled());
        // STRATA_NO_ARENA_CACHE_DROP=1 keeps cache drop disabled even under low RAM, zero RAM, or unbuffered request
        ::setenv("STRATA_NO_ARENA_CACHE_DROP", "1", 1);
        arena_cache_drop_flag().store(false);
        CHECK(!pcd::enable_for_headroom(48 * GiB, 32 * GiB, 32 * GiB));
        CHECK(!arena_cache_drop_flag().load() && !pcd::enabled());
        CHECK(!pcd::enable_for_headroom(0, 32 * GiB, 32 * GiB));
        CHECK(!arena_cache_drop_flag().load() && !pcd::enabled());
        ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
        // The arena's start (arm_for_arena) and the GGUF drop-behind are opt-in: without STRATA_ARENA_CACHE_DROP_HEADROOM the
        // flag stays as the device class set it, even with unknown RAM or STRATA_UNBUFFERED_LOAD=1 set, and a GGUF load never
        // drops behind itself, even on a device class that set the flag (integrated AMD, RDNA2/3).
        ::unsetenv("STRATA_ARENA_CACHE_DROP_HEADROOM");
        ::setenv("STRATA_UNBUFFERED_LOAD", "1", 1);
        arena_cache_drop_flag().store(false);
        CHECK(!pcd::arm_for_arena(0, 32 * GiB, 32 * GiB));
        CHECK(!pcd::arm_for_arena(48 * GiB, 32 * GiB, 32 * GiB));
        CHECK(!arena_cache_drop_flag().load() && !pcd::enabled() && !pcd::gguf_drop_behind());
        ::unsetenv("STRATA_UNBUFFERED_LOAD");
        arena_cache_drop_flag().store(true);   // a device class that sets the flag: give-back as before, no GGUF drop-behind
        CHECK(pcd::arm_for_arena(128 * GiB, 32 * GiB, 32 * GiB));
        CHECK(pcd::enabled() && !pcd::gguf_drop_behind());
        ::setenv("STRATA_ARENA_CACHE_DROP_HEADROOM", "0", 1);
        CHECK(pcd::enabled() && !pcd::gguf_drop_behind());
        // the opt-in: low or unknown RAM arms it and the GGUF load drops behind; high RAM leaves it off
        ::setenv("STRATA_ARENA_CACHE_DROP_HEADROOM", "1", 1);
        CHECK(pcd::gguf_drop_behind());   // the device class's flag plus the opt-in
        arena_cache_drop_flag().store(false);
        CHECK(!pcd::gguf_drop_behind());
        CHECK(!pcd::arm_for_arena(128 * GiB, 32 * GiB, 32 * GiB));
        CHECK(!pcd::enabled() && !pcd::gguf_drop_behind());
        CHECK(pcd::arm_for_arena(48 * GiB, 32 * GiB, 32 * GiB));
        CHECK(pcd::enabled() && pcd::gguf_drop_behind());
        arena_cache_drop_flag().store(false);
        CHECK(pcd::arm_for_arena(0, 32 * GiB, 32 * GiB));
        CHECK(pcd::gguf_drop_behind());
        ::setenv("STRATA_NO_ARENA_CACHE_DROP", "1", 1);   // the off switch still wins
        CHECK(!pcd::gguf_drop_behind());
        ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
        ::unsetenv("STRATA_ARENA_CACHE_DROP_HEADROOM");
#else
        arena_cache_drop_flag().store(true);
        CHECK(!pcd::enabled());   // never off Linux
        CHECK(!pcd::enable_for_headroom(0, 32ull << 30, 32ull << 30));
        set_env("STRATA_ARENA_CACHE_DROP_HEADROOM", "1");
        CHECK(!pcd::arm_for_arena(0, 32ull << 30, 32ull << 30) && !pcd::gguf_drop_behind());
        unset_env("STRATA_ARENA_CACHE_DROP_HEADROOM");
#endif
        arena_cache_drop_flag().store(false);
    }
#if defined(__linux__)
    // 2. one range and one whole file of a real file: the calls work, the advised bytes add up, the file is unchanged
    {
        const size_t sz = 4u << 20;
        const std::string p = make_file(sz);
        CHECK(!p.empty());
        if (!p.empty()) {
            const int fd = ::open(p.c_str(), O_RDONLY);
            CHECK(fd >= 0);
            const uint64_t a0 = pcd::advised_bytes().load();
            CHECK(pcd::drop_range(fd, 0, 1u << 20));
            CHECK(pcd::advised_bytes().load() == a0 + (1u << 20));
            CHECK(pcd::drop_range(fd, 1u << 20, sz - (1u << 20)));
            CHECK(pcd::advised_bytes().load() == a0 + sz);
            CHECK(pcd::drop_range(fd, 100u << 20, 4096));   // beyond the end: advice, not an error
            const long before = resident_pages(p);
            CHECK(pcd::drop_file(p));
            const long after = resident_pages(p);
            CHECK(before < 0 || after < 0 || after <= before);   // (tmpfs keeps its pages: only "not more" is required)
            std::vector<unsigned char> back(sz);
            CHECK(::pread(fd, back.data(), sz, 0) == (ssize_t) sz);
            bool same = true;
            for (size_t i = 0; i < sz && same; ++i) same = back[i] == (unsigned char) (i * 131 + 7);
            CHECK(same);   // what a later reader needs is read again, unchanged
            ::close(fd);
            ::unlink(p.c_str());
        }
    }
    // 3. every error path is ignored and returns false; nothing is added to the advised bytes
    {
        const uint64_t a0 = pcd::advised_bytes().load();
        CHECK(!pcd::drop_range(-1, 0, 4096));
        CHECK(!pcd::drop_range(0x7fffffff, 0, 4096));   // not an open descriptor
        const std::string p = make_file(8192);
        const int fd = p.empty() ? -1 : ::open(p.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        CHECK(!pcd::drop_range(fd, 0, 0));              // an empty range
        ::close(fd);
        CHECK(!pcd::drop_range(fd, 0, 4096));           // closed
        if (!p.empty()) ::unlink(p.c_str());
        CHECK(pcd::advised_bytes().load() == a0);
        CHECK(!pcd::drop_file(""));
        CHECK(!pcd::drop_file("/nonexistent/page_cache_drop_test/file.bin"));
        CHECK(!pcd::drop_file("/proc/self/mem/x"));      // a path that cannot be opened
    }
    // 4. the final call over a mixed list: a missing file, an empty path and a repeated path among good ones
    {
        const std::string a = make_file(1u << 20), b = make_file(1u << 20);
        CHECK(!a.empty() && !b.empty());
        const pcd::Outcome o = pcd::give_back({a, "/nonexistent/page_cache_drop_test/x.bin", "", b, a});
        CHECK(o.files == 3);    // a, the missing one, b (the empty path and the repeat are left out)
        CHECK(o.failed == 1);   // the missing one, ignored
        CHECK(o.ms >= 0.0);
        CHECK(o.cached_before > 0 && o.cached_after > 0);   // /proc/meminfo is readable
        const pcd::Outcome none = pcd::give_back({});
        CHECK(none.files == 0 && none.failed == 0);
        if (!a.empty()) ::unlink(a.c_str());
        if (!b.empty()) ::unlink(b.c_str());
    }
    // 5. the meminfo reader
    {
        CHECK(pcd::meminfo_bytes("Cached") > 0);
        CHECK(pcd::meminfo_bytes("MemFree") > 0);
        CHECK(pcd::meminfo_bytes("NoSuchKey") == 0);
        CHECK(pcd::meminfo_bytes("Cach") == 0);   // a prefix is not a key
    }
#endif
    // 6. the draft line: nothing when nothing was given back, a line otherwise, with the numbers and the switch
    {
        pcd::Outcome none;
        CHECK(pcd::draft_line(none).empty());
        pcd::Outcome o;
        o.advised_behind = 9ull << 30;
        o.cached_before = 7ull << 30;
        o.cached_after = 1ull << 30;
        o.ms = 520.0;
        const std::string s = pcd::draft_line(o);
        CHECK(s.rfind("the model files' cached pages were given back after the expert load: ", 0) == 0);
        CHECK(s.find("9.0 GiB") != std::string::npos);
        CHECK(s.find("6.0 GiB") != std::string::npos);
        CHECK(s.find("520 ms") != std::string::npos);
        CHECK(s.find("STRATA_NO_ARENA_CACHE_DROP=1") != std::string::npos);
        pcd::Outcome grew;   // the cache grew meanwhile and nothing was advised behind: nothing to say
        grew.cached_before = 1ull << 30;
        grew.cached_after = 2ull << 30;
        CHECK(pcd::draft_line(grew).empty());
    }
    if (failed != 0) {
        std::fprintf(stderr, "page_cache_drop_test: %d check(s) failed\n", failed);
        return 1;
    }
    std::printf("page_cache_drop_test: ok\n");
    return 0;
}
