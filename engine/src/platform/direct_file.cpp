// src/platform/direct_file.cpp - see include/strata/platform/direct_file.hpp.
#include "strata/platform/direct_file.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <cerrno>
#include <linux/aio_abi.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes, size_t align) {
#if defined(_WIN32)
    (void) align;
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    const size_t eff = std::max<size_t>(align, alignment());
    void* p = nullptr;
    return posix_memalign(&p, eff, bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

/// The number of issuing threads: STRATA_IO_THREADS, else 4 (Windows: overlapped submits) / 16 (Linux: each
/// thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("STRATA_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}

bool validate_request(uint64_t offset, const void* buffer, uint32_t length, uint32_t align) {
    return length != 0 && (offset % align) == 0 && (length % align) == 0 && (((uintptr_t) buffer) % align) == 0;
}

#if defined(__linux__)
constexpr unsigned kAioRingDepth = 256;

bool direct_file_aio_enabled() {
    const char* v = std::getenv("STRATA_DIRECT_FILE_AIO");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

std::atomic<int> g_test_aio_setup_errno{0};
std::atomic<bool> g_last_open_used_linux_aio{false};

void drain_eventfd(int efd) {
    uint64_t val = 0;
    for (;;) {
        const ssize_t r = ::read(efd, &val, sizeof val);
        if (r >= 0) break;
        if (errno == EINTR) continue;
        break;  // EAGAIN
    }
}
#endif
}  // namespace

#if defined(__linux__)
namespace testing {
void set_aio_setup_errno_for_test(int err) { g_test_aio_setup_errno.store(err, std::memory_order_release); }
bool last_open_used_linux_aio_for_test() { return g_last_open_used_linux_aio.load(std::memory_order_acquire); }
}  // namespace testing
#endif

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
    std::mutex mu;                      // everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // requests that completed without a port packet (EOF), failed, or overflowed wait()
    std::deque<Pending> queue;          // submitted, not yet issued
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

namespace {
// The path as a wide string in code page `cp`; empty when the bytes are not valid there (strict for UTF-8, so an ANSI path is not read as UTF-8 with U+FFFD in it) or the path is empty.
std::wstring wide_path_in(const std::string& path, UINT cp) {
    const DWORD flags = cp == CP_UTF8 ? MB_ERR_INVALID_CHARS : 0;
    const int n = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
    if (n <= 1) return std::wstring();
    std::wstring w((size_t) n, L'\0');
    if (MultiByteToWideChar(cp, flags, path.c_str(), -1, w.data(), n) <= 0) return std::wstring();
    w.resize((size_t) n - 1);
    return w;
}
}  // namespace

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    // #8132: a path that came in through argv is in the system's ANSI code page (the Control starts the engine with a wide command line, Windows hands main() the narrow form, and the trunk
    // and the other files are opened with the narrow API in that same code page), so a Chinese or other non-ASCII folder name is not UTF-8 and "D:\<mojibake>\..." was not found (error 3).
    // The path is tried as UTF-8 first (a UTF-8 caller, and every ASCII path, open exactly as before), then, when that file is not there, in the ANSI code page.  A byte string that
    // happens to be valid UTF-8 and also valid ANSI (rare) is found by whichever of the two names a file that exists.
    const std::wstring as_utf8 = wide_path_in(path, CP_UTF8);
    std::wstring as_acp = GetACP() == CP_UTF8 ? std::wstring() : wide_path_in(path, CP_ACP);
    if (as_acp == as_utf8) as_acp.clear();
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    DWORD first_error = ERROR_PATH_NOT_FOUND;
    bool tried = false;
    const std::wstring* const candidates[2] = {&as_utf8, &as_acp};
    for (const std::wstring* wp : candidates) {
        if (wp->empty()) continue;
        impl_->file = CreateFileW(wp->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (impl_->file != INVALID_HANDLE_VALUE) break;
        if (!tried) first_error = GetLastError();
        tried = true;
    }
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string((unsigned long) first_error) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    FILE_STORAGE_INFO fsi{};
    if (GetFileInformationByHandleEx(impl_->file, FileStorageInfo, &fsi, sizeof(fsi))) {
        impl_->sector_align = round_up_sector_alignment(fsi.LogicalBytesPerSector,
                                                        fsi.PhysicalBytesPerSectorForAtomicity);
    } else {
        impl_->sector_align = alignment();
    }
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int n = io_threads(4);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    impl_->sector_align = alignment();
    impl_->immediate.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err);
}

bool DirectFile::submit_batch(const ReadRequest* requests, size_t count, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (count == 0) return true;
    if (requests == nullptr) { err = "DirectFile: null batch"; return false; }
    const uint32_t align = impl_->sector_align;
    for (size_t i = 0; i < count; ++i) {
        if (!validate_request(requests[i].offset, requests[i].buffer, requests[i].length, align)) {
            err = "DirectFile: unaligned request";
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < count; ++i) {
            impl_->queue.push_back(Pending{requests[i].offset, requests[i].buffer, requests[i].length, requests[i].tag});
        }
    }
    if (count == 1) impl_->cv.notify_one();
    else impl_->cv.notify_all();
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || out == nullptr) return 0;
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
        }
    }
    if (n == max || !is_open()) return n;
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = (ULONG) (max - n < 64 ? max - n : 64);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {          // a wake() packet (or an immediate completion's nudge)
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
            if (n < max) out[n++] = Completion{WAKE_TAG, 0, true};
            continue;
        }
        Req* r = (Req*) entries[i].lpOverlapped;
        const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        if (n < max) out[n++] = c;
        else impl_->immediate.push_back(c);
        impl_->free_reqs.push_back(r);
    }
    return n;
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, 0, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
// perf-review F-2: a pool of threads, each doing blocking O_DIRECT preads, so reads run in parallel (the thread
// count is the queue depth).  It replaced one synchronous pread inside `submit`, which read the n-gram table's
// rows one at a time.
struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
    mutable std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    bool closing = false;
    std::vector<std::thread> pool;

#if defined(__linux__)
    bool use_aio = false;
    aio_context_t aio_ctx = 0;
    unsigned aio_capacity = kAioRingDepth;
    int aio_efd = -1;
    int wake_efd = -1;
    size_t aio_inflight = 0;
    size_t aio_waiters = 0;
    std::deque<Pending> aio_overflow;
    std::deque<Completion> aio_done;
    std::vector<iocb> aio_cbs;
    std::vector<iocb*> aio_cbps;
    std::vector<io_event> aio_evs;

    void nudge_aio_efd() const {
        if (aio_efd < 0) return;
        const uint64_t one = 1;
        for (;;) {
            const ssize_t w = ::write(aio_efd, &one, sizeof one);
            if (w == (ssize_t) sizeof one) break;
            if (w < 0 && errno == EINTR) continue;
            break;
        }
    }

    void fill_iocb(iocb& cb, uint64_t offset, void* buffer, uint32_t length, uint64_t tag) const {
        std::memset(&cb, 0, sizeof cb);
        cb.aio_lio_opcode = IOCB_CMD_PREAD;
        cb.aio_fildes = (uint32_t) fd;
        cb.aio_buf = (uint64_t) (uintptr_t) buffer;
        cb.aio_nbytes = length;
        cb.aio_offset = (int64_t) offset;
        cb.aio_data = tag;
        cb.aio_flags = IOCB_FLAG_RESFD;
        cb.aio_resfd = (uint32_t) aio_efd;
    }

    size_t submit_prepared_locked(size_t n) {
        size_t pos = 0;
        while (pos < n) {
            const long r = syscall(SYS_io_submit, aio_ctx, (long) (n - pos), aio_cbps.data() + pos);
            if (r > 0) {
                aio_inflight += (size_t) r;
                pos += (size_t) r;
                continue;
            }
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EAGAIN && aio_inflight > 0) break;
            aio_done.push_back(Completion{aio_cbs[pos].aio_data, 0u, false});
            nudge_aio_efd();
            ++pos;
        }
        return pos;
    }

    void flush_aio_overflow_locked() {
        while (!aio_overflow.empty() && aio_inflight < aio_capacity) {
            const size_t avail = aio_capacity - aio_inflight;
            const size_t n = std::min(aio_overflow.size(), avail);
            for (size_t i = 0; i < n; ++i) {
                const Pending& p = aio_overflow[i];
                fill_iocb(aio_cbs[i], p.offset, p.buffer, p.length, p.tag);
                aio_cbps[i] = &aio_cbs[i];
            }
            const size_t consumed = submit_prepared_locked(n);
            for (size_t i = 0; i < consumed; ++i) aio_overflow.pop_front();
            if (consumed < n) break;
        }
    }

    void submit_aio_locked(const ReadRequest* requests, size_t count) {
        if (aio_overflow.empty() && aio_inflight < aio_capacity) {
            const size_t avail = aio_capacity - aio_inflight;
            const size_t direct = std::min(count, avail);
            for (size_t i = 0; i < direct; ++i) {
                fill_iocb(aio_cbs[i], requests[i].offset, requests[i].buffer, requests[i].length, requests[i].tag);
                aio_cbps[i] = &aio_cbs[i];
            }
            const size_t consumed = submit_prepared_locked(direct);
            for (size_t i = consumed; i < count; ++i) {
                aio_overflow.push_back(Pending{requests[i].offset, requests[i].buffer, requests[i].length, requests[i].tag});
            }
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            aio_overflow.push_back(Pending{requests[i].offset, requests[i].buffer, requests[i].length, requests[i].tag});
        }
        flush_aio_overflow_locked();
    }

    void reap_aio_locked() {
        while (aio_inflight > 0) {
            struct timespec zero_ts{0, 0};
            const long want = (long) std::min<size_t>(aio_evs.size(), aio_inflight);
            const long r = syscall(SYS_io_getevents, aio_ctx, 0L, want, aio_evs.data(), &zero_ts);
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            aio_inflight -= (size_t) r;
            for (long i = 0; i < r; ++i) {
                const io_event& ev = aio_evs[(size_t) i];
                const bool ok = ev.res >= 0;
                const uint32_t bytes = ok ? (uint32_t) ev.res : 0u;
                aio_done.push_back(Completion{ev.data, bytes, ok});
            }
            if ((size_t) r < (size_t) want) break;
        }
        if (!aio_overflow.empty() && aio_inflight < aio_capacity) {
            flush_aio_overflow_locked();
        }
    }

    bool try_init_aio() {
        aio_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        wake_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (aio_efd < 0 || wake_efd < 0) {
            if (aio_efd >= 0) { ::close(aio_efd); aio_efd = -1; }
            if (wake_efd >= 0) { ::close(wake_efd); wake_efd = -1; }
            return false;
        }
        aio_ctx = 0;
        const int test_err = g_test_aio_setup_errno.load(std::memory_order_acquire);
        long rc = 0;
        if (test_err != 0) {
            errno = test_err;
            rc = -1;
        } else {
            rc = syscall(SYS_io_setup, (unsigned) aio_capacity, &aio_ctx);
        }
        if (rc != 0) {
            aio_ctx = 0;
            ::close(aio_efd);
            ::close(wake_efd);
            aio_efd = -1;
            wake_efd = -1;
            return false;
        }
        aio_inflight = 0;
        aio_overflow.clear();
        aio_done.clear();
        aio_cbs.resize(aio_capacity);
        aio_cbps.resize(aio_capacity);
        aio_evs.resize(aio_capacity);
        use_aio = true;
        return true;
    }

    void close_aio() {
        aio_context_t ctx = 0;
        int afd = -1, wfd = -1;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!use_aio) return;
            if (wake_efd >= 0) {
                const uint64_t one = 1;
                for (;;) {
                    const ssize_t w = ::write(wake_efd, &one, sizeof one);
                    if (w == (ssize_t) sizeof one) break;
                    if (w < 0 && errno == EINTR) continue;
                    break;
                }
            }
            cv_done.wait(lk, [&] { return aio_waiters == 0; });
            use_aio = false;
            ctx = aio_ctx;
            afd = aio_efd;
            wfd = wake_efd;
            aio_ctx = 0;
            aio_efd = -1;
            wake_efd = -1;
            aio_inflight = 0;
            aio_overflow.clear();
            aio_done.clear();
        }
        // SYS_io_destroy drains all in-flight kernel DMA writes before returning.
        if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
        if (afd >= 0) ::close(afd);
        if (wfd >= 0) ::close(wfd);
    }
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
            lk.lock();
            done.push_back(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
            cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
#if defined(__APPLE__)   // macOS has no O_DIRECT: F_NOCACHE keeps the reads out of the unified buffer cache
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) != 0) { ::close(impl_->fd); impl_->fd = -1; }
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
    if (impl_->fd < 0) { err = "DirectFile: cannot open " + path; return false; }
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
#if defined(__linux__) && defined(STATX_DIOALIGN)
    struct statx stx{};
    if (statx(impl_->fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 && (stx.stx_mask & STATX_DIOALIGN) != 0) {
        impl_->sector_align = round_up_sector_alignment(stx.stx_dio_offset_align, stx.stx_dio_mem_align);
    } else {
        impl_->sector_align = alignment();
    }
#else
    impl_->sector_align = alignment();
#endif
#if defined(__linux__)
    if (direct_file_aio_enabled() && impl_->try_init_aio()) {
        g_last_open_used_linux_aio.store(true, std::memory_order_release);
        return true;
    }
    g_last_open_used_linux_aio.store(false, std::memory_order_release);
#endif
    const int n = io_threads(16);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->closing = true;
    }
    impl_->cv_done.notify_all();
#if defined(__linux__)
    impl_->close_aio();
#endif
    impl_->stop_pool();
    int old_fd = -1;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        old_fd = impl_->fd;
        impl_->fd = -1;
        impl_->size = 0;
        impl_->sector_align = alignment();
        impl_->done.clear();
        impl_->queue.clear();
        impl_->closing = false;
    }
    if (old_fd >= 0) ::close(old_fd);
}

bool DirectFile::is_open() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->fd >= 0 && !impl_->closing;
}
uint64_t DirectFile::size() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->size;
}
uint32_t DirectFile::sector_alignment() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->sector_align;
}

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err);
}

bool DirectFile::submit_batch(const ReadRequest* requests, size_t count, std::string& err) {
    bool notify_pool = false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->fd < 0 || impl_->closing) { err = "DirectFile: not open"; return false; }
        if (count == 0) return true;
        if (requests == nullptr) { err = "DirectFile: null batch"; return false; }
        const uint32_t align = impl_->sector_align;
        for (size_t i = 0; i < count; ++i) {
            if (!validate_request(requests[i].offset, requests[i].buffer, requests[i].length, align)) {
                err = "DirectFile: unaligned request";
                return false;
            }
        }
#if defined(__linux__)
        if (impl_->use_aio) {
            impl_->submit_aio_locked(requests, count);
            return true;
        }
#endif
        for (size_t i = 0; i < count; ++i) {
            impl_->queue.push_back(Pending{requests[i].offset, requests[i].buffer, requests[i].length, requests[i].tag});
        }
        notify_pool = true;
    }
    if (notify_pool) {
        if (count == 1) impl_->cv_work.notify_one();
        else impl_->cv_work.notify_all();
    }
    return true;
}

void DirectFile::wake() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0 || impl_->closing) return;
#if defined(__linux__)
    if (impl_->use_aio) {
        impl_->aio_done.push_back(Completion{WAKE_TAG, 0, true});
        if (impl_->wake_efd >= 0) {
            const uint64_t one = 1;
            for (;;) {
                const ssize_t w = ::write(impl_->wake_efd, &one, sizeof one);
                if (w == (ssize_t) sizeof one) break;
                if (w < 0 && errno == EINTR) continue;
                break;
            }
        }
        return;
    }
#endif
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || out == nullptr) return 0;
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0 || impl_->closing) return 0;
#if defined(__linux__)
    if (impl_->use_aio) {
        const auto deadline = timeout_ms > 0
            ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
            : std::chrono::steady_clock::time_point{};
        for (;;) {
            if (!impl_->use_aio || impl_->fd < 0 || impl_->closing) return 0;
            impl_->reap_aio_locked();
            int n = 0;
            while (n < max && !impl_->aio_done.empty()) {
                out[n++] = impl_->aio_done.front();
                impl_->aio_done.pop_front();
            }
            if (n > 0 || timeout_ms == 0) return n;
            const int afd = impl_->aio_efd;
            const int wfd = impl_->wake_efd;
            if (afd < 0 || wfd < 0) return 0;
            int poll_ms = -1;
            if (timeout_ms > 0) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) return 0;
                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                poll_ms = rem > 0 ? (int) rem : 1;
            }
            ++impl_->aio_waiters;
            lk.unlock();
            struct pollfd pfds[2];
            pfds[0].fd = afd;
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = wfd;
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;
            const int pr = ::poll(pfds, 2, poll_ms);
            const int poll_err = errno;
            lk.lock();
            if (pr > 0 && !impl_->closing) {
                if (pfds[0].revents & POLLIN) drain_eventfd(afd);
                if (pfds[1].revents & POLLIN) drain_eventfd(wfd);
            }
            --impl_->aio_waiters;
            if (impl_->closing && impl_->aio_waiters == 0) {
                impl_->cv_done.notify_all();
            }
            if (impl_->closing || !impl_->use_aio || impl_->fd < 0) return 0;
            if (pr < 0) {
                if (poll_err == EINTR) continue;
                return 0;
            }
            if (pr == 0) return 0;
        }
    }
#endif
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty() || impl_->closing || impl_->fd < 0; };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    if (impl_->closing || impl_->fd < 0) return 0;
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}  // namespace strata::platform
