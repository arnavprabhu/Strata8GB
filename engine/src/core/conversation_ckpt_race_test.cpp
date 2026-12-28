// #6075: two savers of the background checkpoint copy (STRATA_CKPT_ASYNC=1) on two threads, as a layer split's stages
// save their parts, forced into the order that broke the split: saver B passes its join, saver A takes the staging
// buffer and starts its copy, then B refills or resizes the buffer (and its pinned twin and stream) before A's copy
// has read it.  Each checkpoint must hold its own session's bytes, and every copy must succeed.
//
// Cases: the same size on one card (B's bytes would land in A's checkpoint), B larger on one card (B frees A's buffer
// and stream: "invalid resource handle"), and, with two cards, the same size on card 0 and card 1 (B frees A's buffer
// on A's card).  The order is forced through conversation_checkpoint_test_hook; a saver that is held back by the fix
// (it cannot pass while the other owns the buffer) makes the hook's wait time out after 1.5 s, and the test goes on.
// Without STRATA_CKPT_ASYNC=1, or without a card, the test is skipped (77).
#include "strata/core/conversation_cache.hpp"
#include "conversation_copy.hpp"
#if !defined(STRATA_CKPT_RACE_CPU_ONLY)
#include "strata/core/conversation_snapshot.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& label) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", label.c_str()); }
}

// CPU-only async writer that models STRATA_CKPT_ASYNC background DMA writes into `c.gdn.data()`
// so TSan and ASan+UBSan exercise ConversationCheckpoint's RAII pending-join guard without a GPU.
struct FakeAsyncEngine {
    struct Job {
        const void* dst = nullptr;
        std::thread worker;
        bool active = false;
    };
    std::mutex mu;
    std::vector<Job> jobs;
    std::atomic<int> join_calls{0};

    static std::vector<uint8_t> expected_bytes(size_t n, uint8_t pattern) {
        std::vector<uint8_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(pattern + (i & 0xFF));
        return out;
    }

    void launch(ConversationCheckpoint& c, uint8_t pattern, int delay_ms, size_t n = 65536) {
        c.gdn.assign(n, 0);
        uint8_t* dst = c.gdn.data();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(Job{dst, std::thread([dst, n, pattern, delay_ms] {
                if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint8_t>(pattern + (i & 0xFF));
            }), true});
        }
        c.pending.arm(dst, &FakeAsyncEngine::join_trampoline);
    }

    void join(const void* only) {
        join_calls.fetch_add(1, std::memory_order_relaxed);
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto& j : jobs) {
                if (j.active && (only == nullptr || j.dst == only)) {
                    j.active = false;
                    to_join.push_back(std::move(j.worker));
                }
            }
        }
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
    }

    bool any_active(const void* only = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& j : jobs) {
            if (j.active && (only == nullptr || j.dst == only)) return true;
        }
        return false;
    }

    void reset() {
        join(nullptr);
        std::lock_guard<std::mutex> lk(mu);
        jobs.clear();
        join_calls.store(0, std::memory_order_relaxed);
    }

    static FakeAsyncEngine& instance() {
        static FakeAsyncEngine e;
        return e;
    }
    static void join_trampoline(const void* only) { instance().join(only); }
};

void cpu_raii_lifecycle_tests() {
    auto& eng = FakeAsyncEngine::instance();
    constexpr size_t N = 65536;

    // 1. Immediate destruction of checkpoint with nested stage_parts joins all background writers before freeing gdn.
    eng.reset();
    {
        ConversationCheckpoint c;
        c.ids = {1, 2, 3};
        c.stage_parts.resize(2);
        eng.launch(c, 0x11, 15, N);
        eng.launch(c.stage_parts[0], 0x22, 20, N);
        eng.launch(c.stage_parts[1], 0x33, 25, N);
    }
    check(!eng.any_active(), "cpu raii destroy: all pending writers joined before destruction");
    check(eng.join_calls.load() >= 3, "cpu raii destroy: root and stage_parts joined");
    {
        std::vector<uint8_t> clobber(N, 0xA5);
        check(clobber.size() == N, "cpu raii destroy: freed storage clobbered safely");
    }

    // 2. Copy constructor, copy assignment, and conversation_checkpoints_prefixing join source and leave copy unarmed.
    eng.reset();
    {
        ConversationCheckpoint src;
        src.ids = {10, 20};
        src.stage_parts.resize(1);
        eng.launch(src, 0x41, 15, N);
        eng.launch(src.stage_parts[0], 0x52, 20, N);

        ConversationCheckpoint copied(src);
        check(!eng.any_active(), "cpu raii copy ctor: source and stage_parts joined before reading");
        check(copied.gdn == FakeAsyncEngine::expected_bytes(N, 0x41), "cpu raii copy ctor: root bytes intact");
        check(copied.stage_parts.size() == 1 &&
              copied.stage_parts[0].gdn == FakeAsyncEngine::expected_bytes(N, 0x52),
              "cpu raii copy ctor: stage_parts bytes intact");
        check(!copied.pending.armed() && !copied.stage_parts[0].pending.armed(),
              "cpu raii copy ctor: copy has empty pending guard");
    }

    eng.reset();
    {
        ConversationCheckpoint dst, src;
        dst.ids = {1};
        dst.stage_parts.resize(1);
        src.ids = {2, 3};
        src.stage_parts.resize(1);
        eng.launch(dst, 0x61, 20, N);
        eng.launch(dst.stage_parts[0], 0x62, 20, N);
        eng.launch(src, 0x71, 15, N);
        eng.launch(src.stage_parts[0], 0x72, 15, N);

        dst = src;
        check(!eng.any_active(), "cpu raii copy assign: source and overwritten target joined");
        check(dst.gdn == FakeAsyncEngine::expected_bytes(N, 0x71), "cpu raii copy assign: root bytes updated");
        check(dst.stage_parts.size() == 1 &&
              dst.stage_parts[0].gdn == FakeAsyncEngine::expected_bytes(N, 0x72),
              "cpu raii copy assign: stage_parts bytes updated");
        check(!dst.pending.armed() && !dst.stage_parts[0].pending.armed(),
              "cpu raii copy assign: target has empty pending guard");
    }

    eng.reset();
    {
        std::vector<ConversationCheckpoint> list(1);
        list[0].ids = {5, 6};
        list[0].stage_parts.resize(1);
        eng.launch(list[0], 0x81, 15, N);
        eng.launch(list[0].stage_parts[0], 0x82, 20, N);

        auto pref = conversation_checkpoints_prefixing(list, std::vector<int32_t>{5, 6, 7}, false);
        check(!eng.any_active(), "cpu raii prefixing: source joined before value copy");
        check(pref.size() == 1 && pref[0].gdn == FakeAsyncEngine::expected_bytes(N, 0x81),
              "cpu raii prefixing: copied root bytes match");
        check(pref[0].stage_parts.size() == 1 &&
              pref[0].stage_parts[0].gdn == FakeAsyncEngine::expected_bytes(N, 0x82),
              "cpu raii prefixing: copied stage_parts bytes match");
        check(!pref[0].pending.armed() && !pref[0].stage_parts[0].pending.armed(),
              "cpu raii prefixing: copied checkpoint has empty pending guard");
    }

    // 3. Move construction and conversation_checkpoints_split / merge transfer pending without joining.
    eng.reset();
    {
        ConversationCheckpoint src;
        src.ids = {7, 8, 9};
        src.stage_parts.resize(1);
        eng.launch(src, 0x91, 25, N);
        eng.launch(src.stage_parts[0], 0x92, 25, N);

        ConversationCheckpoint moved(std::move(src));
        check(eng.join_calls.load() == 0, "cpu raii move ctor: transfers pending without joining");
        check(!src.pending.armed() && moved.pending.armed() && moved.stage_parts[0].pending.armed(),
              "cpu raii move ctor: moved checkpoint owns pending guards");

        std::vector<ConversationCheckpoint> vec;
        vec.push_back(std::move(moved));
        auto split = conversation_checkpoints_split(std::move(vec), 1);
        check(eng.join_calls.load() == 0, "cpu raii split: transfers pending without joining");
        check(split.stage0.size() == 1 && split.stage0[0].pending.armed(),
              "cpu raii split: stage0 keeps pending guard");
        check(split.parts.size() == 1 && split.parts[0].size() == 1 && split.parts[0][0].pending.armed(),
              "cpu raii split: split stage part keeps pending guard");

        std::vector<ConversationCheckpoint> merged;
        check(conversation_checkpoints_merge(std::move(split), merged), "cpu raii merge: succeeds");
        check(eng.join_calls.load() == 0, "cpu raii merge: transfers pending without joining");
        check(merged.size() == 1 && merged[0].pending.armed() && merged[0].stage_parts[0].pending.armed(),
              "cpu raii merge: merged checkpoint retains pending guards");

        merged[0].join_and_clear_pending();
        check(!eng.any_active(), "cpu raii split/merge: explicit join completes writers");
        check(merged[0].gdn == FakeAsyncEngine::expected_bytes(N, 0x91) &&
              merged[0].stage_parts[0].gdn == FakeAsyncEngine::expected_bytes(N, 0x92),
              "cpu raii split/merge: bytes intact after deferred join");
    }

    // 4. Move assignment and std::remove_if eviction join overwritten targets (and stage_parts) before freeing gdn.
    eng.reset();
    {
        std::vector<ConversationCheckpoint> vec(3);
        vec[0].ids = {1, 2};
        vec[0].stage_parts.resize(1);
        vec[1].ids = {1, 2, 3};
        vec[1].stage_parts.resize(1);
        vec[2].ids = {1, 2};
        vec[2].stage_parts.resize(1);

        eng.launch(vec[0], 0xA1, 20, N);
        eng.launch(vec[0].stage_parts[0], 0xA2, 20, N);
        const void* evicted0_root = vec[0].gdn.data();
        const void* evicted0_part = vec[0].stage_parts[0].gdn.data();

        eng.launch(vec[1], 0xB1, 25, N);
        eng.launch(vec[1].stage_parts[0], 0xB2, 25, N);

        eng.launch(vec[2], 0xC1, 20, N);
        eng.launch(vec[2].stage_parts[0], 0xC2, 20, N);
        const void* evicted2_root = vec[2].gdn.data();
        const void* evicted2_part = vec[2].stage_parts[0].gdn.data();

        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [](const ConversationCheckpoint& c) { return c.ids.size() == 2; }),
                  vec.end());

        check(!eng.any_active(evicted0_root) && !eng.any_active(evicted0_part),
              "cpu raii remove_if: move-assigned victim and stage_parts joined before overwrite");
        check(!eng.any_active(evicted2_root) && !eng.any_active(evicted2_part),
              "cpu raii remove_if: erased victim and stage_parts joined before destruction");
        check(vec.size() == 1 && vec[0].ids == std::vector<int32_t>({1, 2, 3}),
              "cpu raii remove_if: survivor retained");
        check(vec[0].pending.armed() && vec[0].stage_parts[0].pending.armed(),
              "cpu raii remove_if: survivor keeps pending guards");
        vec[0].join_and_clear_pending();
        check(vec[0].gdn == FakeAsyncEngine::expected_bytes(N, 0xB1) &&
              vec[0].stage_parts[0].gdn == FakeAsyncEngine::expected_bytes(N, 0xB2),
              "cpu raii remove_if: survivor bytes intact");
    }
    eng.reset();
}

#if defined(STRATA_CKPT_RACE_CPU_ONLY)
void cpu_stream_drain_guard_tests() {
    using namespace strata::core::conversation_detail;
    auto& c = strata_mock_cuda::counters();

    auto reset_mock = [&] {
        c.stream_sync_calls = 0;
        c.get_last_error_calls = 0;
        c.last_synced_stream = nullptr;
        c.on_stream_sync = nullptr;
        c.on_event_destroy = nullptr;
        test_copy_fail_countdown().store(0, std::memory_order_relaxed);
    };

    // 1. Explicit stream: armed early exit syncs the exact stream and clears sticky error.
    reset_mock();
    {
        cudaStream_t st = nullptr;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess && st != nullptr,
              "stream drain guard: create explicit stream");
        {
            StreamDrainGuard guard(st);
            check(guard.armed(), "stream drain guard: explicit stream armed by default");
        }
        check(c.stream_sync_calls == 1, "stream drain guard: armed explicit stream syncs once on scope exit");
        check(c.last_synced_stream == st, "stream drain guard: synced the exact explicit stream");
        check(c.get_last_error_calls == 1, "stream drain guard: clears sticky CUDA error on destructor drain");
        check(cudaStreamDestroy(st) == cudaSuccess, "stream drain guard: destroy explicit stream");
    }

    // 2. Explicit stream: disarmed success path adds zero extra CUDA synchronizations.
    reset_mock();
    {
        cudaStream_t st = nullptr;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess && st != nullptr,
              "stream drain guard success: create explicit stream");
        {
            StreamDrainGuard guard(st);
            guard.disarm();
            check(!guard.armed(), "stream drain guard success: disarmed");
        }
        check(c.stream_sync_calls == 0, "stream drain guard success: zero syncs when disarmed");
        check(c.get_last_error_calls == 0, "stream drain guard success: zero getLastError when disarmed");
        check(cudaStreamDestroy(st) == cudaSuccess, "stream drain guard success: destroy explicit stream");
    }

    // 3. Explicit stream: nullptr or arm_now=false never syncs unless armed.
    reset_mock();
    {
        StreamDrainGuard null_guard(nullptr, true);
        check(!null_guard.armed(), "stream drain guard null: stays unarmed for nullptr");
        null_guard.arm();
        check(!null_guard.armed(), "stream drain guard null: arm() is no-op for nullptr");
    }
    {
        cudaStream_t st = nullptr;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "stream drain guard deferred: create");
        {
            StreamDrainGuard guard(st, false);
            check(!guard.armed(), "stream drain guard deferred: unarmed when arm_now=false");
        }
        check(c.stream_sync_calls == 0, "stream drain guard deferred: zero syncs when never armed");
        check(cudaStreamDestroy(st) == cudaSuccess, "stream drain guard deferred: destroy");
    }

    // 4. Ordering: stream sync runs BEFORE cudaEventDestroy on error exit (mirrors park_async & ckpt_async).
    reset_mock();
    {
        cudaStream_t st = nullptr;
        cudaEvent_t done[2] = {nullptr, nullptr};
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "order test: stream");
        check(cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) == cudaSuccess, "order test: events");
        std::vector<std::string> log;
        c.on_stream_sync = [&](cudaStream_t s) { if (s == st) log.push_back("sync"); };
        c.on_event_destroy = [&](cudaEvent_t) { log.push_back("destroy"); };
        cudaError_t original_err = cudaSuccess;
        {
            StreamDrainGuard drain_guard(st, false);
            drain_guard.arm();
            original_err = cudaErrorMemoryAllocation;   // simulated copy/event error: leave armed
        }
        for (cudaEvent_t d : done) if (d) (void) cudaEventDestroy(d);
        c.on_stream_sync = nullptr;
        c.on_event_destroy = nullptr;
        check(original_err == cudaErrorMemoryAllocation, "order test: original cudaError_t preserved");
        check(log.size() == 3 && log[0] == "sync" && log[1] == "destroy" && log[2] == "destroy",
              "order test: cudaStreamSynchronize(st) runs before cudaEventDestroy(done[0..1])");
        check(cudaStreamDestroy(st) == cudaSuccess, "order test: destroy stream");
    }

    // 5. Private-stream guard: drains private_stream while mutex is still held (mirrors ckpt_gather_small),
    //    and performs zero extra syncs when disarmed.
    reset_mock();
    {
        std::mutex mu;
        bool synced_under_lock = false;
        c.on_stream_sync = [&](cudaStream_t) {
            // try_lock must fail if `mu` is still held by the current scope's lock_guard.
            synced_under_lock = !mu.try_lock();
            if (!synced_under_lock) mu.unlock();
        };
        auto gather_like = [&](bool fail_midway) -> int {
            std::lock_guard<std::mutex> lk(mu);
            StreamDrainGuard drain_guard;
            drain_guard.arm();
            if (fail_midway) return -1;
            drain_guard.disarm();
            return 1;
        };
        check(gather_like(true) == -1, "private guard lock order: early return on error");
        check(c.stream_sync_calls == 1, "private guard lock order: sync_private_stream called on error");
        check(synced_under_lock, "private guard lock order: stream drained before mutex unlocked");
        check(c.get_last_error_calls == 1, "private guard lock order: sticky error cleared");

        reset_mock();
        check(gather_like(false) == 1, "private guard success: succeeds");
        check(c.stream_sync_calls == 0, "private guard success: zero extra syncs when disarmed");
    }

    // 6. drain() syncs once and disarms; destructor does not double-sync.
    reset_mock();
    {
        StreamDrainGuard guard;
        guard.arm();
        check(guard.drain() == cudaSuccess, "guard drain(): explicit drain succeeds");
        check(!guard.armed(), "guard drain(): disarmed after explicit drain");
    }
    check(c.stream_sync_calls == 1, "guard drain(): exactly one sync total");

    // 7. copy_nonblocking countdown fault injection triggers StreamDrainGuard drain on 2nd queued copy.
    reset_mock();
    {
        std::vector<uint8_t> src(64, 0x5A), dst(64, 0);
        test_copy_fail_countdown().store(2, std::memory_order_release);
        cudaError_t err = cudaSuccess;
        {
            StreamDrainGuard guard;
            guard.arm();
            err = copy_nonblocking(dst.data(), src.data(), src.size(), true);
            if (err == cudaSuccess) err = copy_nonblocking(dst.data(), src.data(), src.size(), true);
            if (err == cudaSuccess) guard.disarm();
        }
        check(err == cudaErrorMemoryAllocation, "copy_nonblocking countdown: 2nd copy fails with OOM");
        check(c.stream_sync_calls == 1, "copy_nonblocking countdown: armed guard drained private_stream");
    }

    // 8. Multi-threaded TSan/ASan check: worker thread drains via StreamDrainGuard before main thread frees buffer.
    reset_mock();
    {
        cudaStream_t st = nullptr;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "mt drain: stream");
        std::vector<uint8_t> buf(4096, 0);
        std::atomic<bool> drained{false};
        c.on_stream_sync = [&](cudaStream_t s) {
            if (s == st) {
                std::fill(buf.begin(), buf.end(), 0x7E);
                drained.store(true, std::memory_order_release);
            }
        };
        std::thread worker([&] {
            StreamDrainGuard guard(st);
            // Simulated failure: leave guard armed so destructor drains before thread completes.
        });
        worker.join();
        c.on_stream_sync = nullptr;
        check(drained.load(std::memory_order_acquire), "mt drain: worker drained stream before join");
        check(buf[0] == 0x7E && buf.back() == 0x7E, "mt drain: buffer writes visible before teardown");
        buf.clear();
        buf.shrink_to_fit();
        check(cudaStreamDestroy(st) == cudaSuccess, "mt drain: destroy stream");
    }
    reset_mock();
}
#endif

#if !defined(STRATA_CKPT_RACE_CPU_ONLY)
void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA (%s): %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool open_ = false;
    void open() { { std::lock_guard<std::mutex> lk(m); open_ = true; } cv.notify_all(); }
    bool wait() {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::milliseconds(1500), [&] { return open_; });
    }
    void reset() { std::lock_guard<std::mutex> lk(m); open_ = false; }
};
Gate b_at_stage, a_copying, b_filled;
std::atomic<int> copies{0};
std::atomic<int> held_back{0};   // hook waits that timed out: a saver the lock kept out (the fixed order)
thread_local int role = 0;       // 1 = saver A, 2 = saver B; 0 = the background copy threads

void hook(int point) {
    if (point == 1 && role == 2) {          // B has passed its join and is about to take the buffer
        b_at_stage.open();
        if (!a_copying.wait()) ++held_back;  // ... until A's copy runs (never, while B holds the buffer)
    } else if (point == 2 && copies.fetch_add(1) == 0) {   // the first background copy is about to read the buffer
        a_copying.open();
        if (!b_filled.wait()) ++held_back;  // ... after B has refilled it (base) or at once (B's own copy)
    } else if (point == 3 && role == 2) {
        b_filled.open();
    }
}

struct Session {
    int dev = 0;
    SessionState ss;
    size_t bytes = 0;
    std::vector<uint8_t> want;
    Session(const ModelGeometry& g, int device, int64_t rows, uint8_t salt) : dev(device) {
        cuda_check(cudaSetDevice(dev), "set device");
        ss.max_cells = 96; ss.layer_hi = g.n_layers;
        ss.gdn_alloc = rows; ss.qsa_alloc = 0; ss.qsa_ord0 = 0;   // GDN rows only: the part the background copy moves
        ConversationStateSizes z;
        std::string err;
        if (!conversation_session_sizes(g, ss, z, err)) { std::fprintf(stderr, "sizes: %s\n", err.c_str()); std::exit(1); }
        bytes = z.gdn;
        cuda_check(cudaMalloc(&ss.gdn_state, bytes), "session state");
        want.resize(bytes);
        for (size_t i = 0; i < bytes; ++i) want[i] = (uint8_t) (salt + i * 7 + i / 4093);
        cuda_check(cudaMemcpy(ss.gdn_state, want.data(), bytes, cudaMemcpyHostToDevice), "fill");
        cuda_check(cudaDeviceSynchronize(), "fill sync");
    }
    ~Session() { cudaSetDevice(dev); cudaFree(ss.gdn_state); }
};

void race(const ModelGeometry& g, const char* name, int dev_a, int64_t rows_a, int dev_b, int64_t rows_b) {
    b_at_stage.reset(); a_copying.reset(); b_filled.reset();
    copies = 0; held_back = 0;
    Session A(g, dev_a, rows_a, 11), B(g, dev_b, rows_b, 173);
    ConversationCheckpoint ca, cb;
    ca.ids = cb.ids = {1, 2, 3};
    bool ok_a = false, ok_b = false;
    std::string err_a, err_b;
    std::thread tb([&] {
        role = 2;
        cuda_check(cudaSetDevice(B.dev), "B device");
        ok_b = conversation_checkpoint_save(cb, B.ss, g, err_b);
    });
    b_at_stage.wait();   // B is past its join
    std::thread ta([&] {
        role = 1;
        cuda_check(cudaSetDevice(A.dev), "A device");
        ok_a = conversation_checkpoint_save(ca, A.ss, g, err_a);
    });
    ta.join(); tb.join();
    conversation_checkpoint_join(nullptr);
    const std::string n(name);
    check(ok_a, n + ": saver A's save (" + err_a + ")");
    check(ok_b, n + ": saver B's save (" + err_b + ")");
    check(ca.gdn == A.want, n + ": A's checkpoint holds A's running state");
    check(cb.gdn == B.want, n + ": B's checkpoint holds B's running state");
    for (int d : {dev_a, dev_b}) {
        cudaSetDevice(d);
        const cudaError_t e = cudaDeviceSynchronize();
        check(e == cudaSuccess, n + ": the card is still healthy (" + cudaGetErrorString(e) + ")");
    }
    std::printf("%s: %d hook wait(s) timed out (0 = the forced overlap happened; the fix holds B back)\n", name, held_back.load());
}

SessionState* fail_ss = nullptr;
std::atomic<bool> fail_bg_entered{false};
std::atomic<bool> fail_bg_resumed{false};

void fail_hook(int point) {
    if (point == 3 && fail_ss != nullptr) {
        // Force the subsequent ple small-vector copy to fail after the async GDN copy is queued.
        fail_ss->ple_hist = nullptr;
    } else if (point == 2) {
        fail_bg_entered.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        fail_bg_resumed.store(true, std::memory_order_release);
    }
}

void fail_after_async_launch(const ModelGeometry& g, int dev, int64_t rows) {
    Session S(g, dev, rows, 73);
    S.ss.ple_hist = S.ss.gdn_state;   // non-null so c.ple is resized; cleared by fail_hook(3) before the ple copy
    fail_ss = &S.ss;
    fail_bg_entered.store(false, std::memory_order_release);
    fail_bg_resumed.store(false, std::memory_order_release);
    conversation_checkpoint_test_hook(fail_hook);
    {
        ConversationCheckpoint c;
        c.ids = {1, 2, 3};
        std::string err;
        const bool ok = conversation_checkpoint_save(c, S.ss, g, err);
        check(!ok, "fail after async launch: save fails on small-vector copy");
        check(!err.empty(), "fail after async launch: error message set");
        check(c.dev_tag == 0, "fail after async launch: c.dev_tag reset to 0");
        check(fail_bg_entered.load(std::memory_order_acquire),
              "fail after async launch: background GDN copy started");
        check(fail_bg_resumed.load(std::memory_order_acquire),
              "fail after async launch: background GDN copy joined before return");
        check(c.gdn == S.want, "fail after async launch: background GDN copy completed before return");
    }   // destroy local ConversationCheckpoint immediately without calling conversation_checkpoint_join
    fail_ss = nullptr;
    conversation_checkpoint_test_hook(nullptr);
    std::vector<uint8_t> clobber(S.bytes, 0xA5);
    check(clobber.size() == S.bytes, "fail after async launch: freed storage clobbered safely");
    cudaSetDevice(dev);
    const cudaError_t e = cudaDeviceSynchronize();
    check(e == cudaSuccess, std::string("fail after async launch: card healthy (") + cudaGetErrorString(e) + ")");
}

std::atomic<bool> delay_bg_entered{false};
std::atomic<bool> delay_bg_resumed{false};

void delay_bg_hook(int point) {
    if (point == 2) {
        delay_bg_entered.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        delay_bg_resumed.store(true, std::memory_order_release);
    }
}

void vram_slot_save_restore_destroy(const ModelGeometry& g, int dev, int64_t rows) {
    Session src(g, dev, rows, 41);
    Session dst(g, dev, rows, 99);
    delay_bg_entered.store(false, std::memory_order_release);
    delay_bg_resumed.store(false, std::memory_order_release);
    conversation_checkpoint_test_hook(delay_bg_hook);
    const char* slots_env = std::getenv("STRATA_CKPT_VRAM_SLOTS");
    const bool expect_slot = slots_env != nullptr && std::atoi(slots_env) > 0;
    {
        ConversationCheckpoint c;
        c.ids = {1, 2, 3};
        std::string err;
        const bool ok_save = conversation_checkpoint_save(c, src.ss, g, err);
        check(ok_save, "vram slot destroy: save (" + err + ")");
        if (expect_slot) check(c.dev_tag != 0, "vram slot destroy: dev_tag assigned from VRAM slot");
        const bool ok_restore = conversation_checkpoint_restore(c, dst.ss, g, err);
        check(ok_restore, "vram slot destroy: restore (" + err + ")");
    }   // destroy immediately without calling conversation_checkpoint_join; RAII must join pending DMA
    conversation_checkpoint_test_hook(nullptr);
    check(delay_bg_entered.load(std::memory_order_acquire),
          "vram slot destroy: background DMA started");
    check(delay_bg_resumed.load(std::memory_order_acquire),
          "vram slot destroy: RAII destructor joined background DMA before freeing gdn");
    std::vector<uint8_t> clobber(src.bytes, 0xA5);
    check(clobber.size() == src.bytes, "vram slot destroy: freed storage clobbered safely");
    std::vector<uint8_t> got(src.bytes);
    cuda_check(cudaSetDevice(dev), "vram slot destroy set device");
    cuda_check(cudaMemcpy(got.data(), dst.ss.gdn_state, src.bytes, cudaMemcpyDeviceToHost), "vram slot destroy readback");
    check(got == src.want, "vram slot destroy: restored session matches source");
    const cudaError_t e = cudaDeviceSynchronize();
    check(e == cudaSuccess, std::string("vram slot destroy: card healthy (") + cudaGetErrorString(e) + ")");
}

void multistage_stage_parts_copy_and_evict(const ModelGeometry& g, int dev, int64_t rows) {
    Session s0(g, dev, rows, 31);
    Session s1(g, dev, rows, 97);
    conversation_checkpoint_test_hook(delay_bg_hook);

    // Part A: copy_checkpoints_beating must join nested stage_parts before reading their gdn buffers.
    {
        std::vector<ConversationCheckpoint> cs(1);
        cs[0].ids = {1, 2, 3};
        std::string err;
        check(conversation_checkpoint_save(cs[0], s0.ss, g, err), "stage_parts copy: save root (" + err + ")");
        ConversationCheckpoint part;
        part.ids = cs[0].ids;
        delay_bg_entered.store(false, std::memory_order_release);
        delay_bg_resumed.store(false, std::memory_order_release);
        check(conversation_checkpoint_save(part, s1.ss, g, err), "stage_parts copy: save stage_part (" + err + ")");
        cs[0].stage_parts.push_back(std::move(part));

        auto copied = conversation_detail::copy_checkpoints_beating(cs);
        check(delay_bg_entered.load(std::memory_order_acquire),
              "stage_parts copy: background DMA started for stage_part");
        check(delay_bg_resumed.load(std::memory_order_acquire),
              "stage_parts copy: copy_checkpoints_beating joined stage_part before reading");
        check(copied.size() == 1 && copied[0].gdn == s0.want,
              "stage_parts copy: copied root bytes match");
        check(copied[0].stage_parts.size() == 1 && copied[0].stage_parts[0].gdn == s1.want,
              "stage_parts copy: copied stage_part bytes match");
    }

    // Part B: std::remove_if eviction must join overwritten multi-stage checkpoint and its stage_parts.
    {
        std::vector<ConversationCheckpoint> vec(2);
        vec[0].ids = {1, 2};
        vec[1].ids = {1, 2, 3};
        std::string err;
        // Save the kept checkpoint first so the evicted checkpoint's stage_part DMA is in flight during remove_if.
        check(conversation_checkpoint_save(vec[1], s0.ss, g, err), "stage_parts evict: save keeper (" + err + ")");
        conversation_checkpoint_join(nullptr);
        check(conversation_checkpoint_save(vec[0], s0.ss, g, err), "stage_parts evict: save victim root (" + err + ")");
        ConversationCheckpoint part;
        part.ids = vec[0].ids;
        delay_bg_entered.store(false, std::memory_order_release);
        delay_bg_resumed.store(false, std::memory_order_release);
        check(conversation_checkpoint_save(part, s1.ss, g, err), "stage_parts evict: save victim stage_part (" + err + ")");
        vec[0].stage_parts.push_back(std::move(part));

        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [](const ConversationCheckpoint& k) { return k.ids.size() == 2; }),
                  vec.end());
        check(delay_bg_entered.load(std::memory_order_acquire),
              "stage_parts evict: background DMA started for victim stage_part");
        check(delay_bg_resumed.load(std::memory_order_acquire),
              "stage_parts evict: move-assignment joined victim stage_part before overwrite");
        check(vec.size() == 1 && vec[0].gdn == s0.want, "stage_parts evict: keeper preserved");
    }

    conversation_checkpoint_test_hook(nullptr);
    std::vector<uint8_t> clobber(s0.bytes, 0xA5);
    check(clobber.size() == s0.bytes, "stage_parts: freed storage clobbered safely");
    cudaSetDevice(dev);
    const cudaError_t e = cudaDeviceSynchronize();
    check(e == cudaSuccess, std::string("stage_parts: card healthy (") + cudaGetErrorString(e) + ")");
}

std::atomic<int> async_fail_target_point{0};
std::atomic<int> async_fail_hits{0};

cudaError_t inject_ckpt_async_fail(int point) {
    if (point == async_fail_target_point.load(std::memory_order_acquire)) {
        if (async_fail_hits.fetch_add(1, std::memory_order_acq_rel) == 0) {
            return cudaErrorUnknown;
        }
    }
    return cudaSuccess;
}

void ckpt_async_event_fail_drain_test(const ModelGeometry& g, int dev, int64_t rows) {
    // Inject cudaEventRecord (point 4) and cudaEventSynchronize (point 5) failures inside STRATA_CKPT_ASYNC,
    // then immediately resize/free a.stage, a.host, and a.stream on a larger checkpoint save.
    for (int point : {4, 5}) {
        Session small_s(g, dev, rows, (uint8_t) (20 + point));
        Session big_s(g, dev, rows + 1, (uint8_t) (80 + point));
        async_fail_target_point.store(point, std::memory_order_release);
        async_fail_hits.store(0, std::memory_order_release);
        conversation_detail::async_copy_fail_hook().store(inject_ckpt_async_fail, std::memory_order_release);

        ConversationCheckpoint failed_ckpt;
        failed_ckpt.ids = {1, 2, 3};
        std::string err;
        const bool launched = conversation_checkpoint_save(failed_ckpt, small_s.ss, g, err);
        check(launched, "ckpt async event fail: save launched background copy (" + err + ")");
        // Next save joins the failed future (which must have drained st before resolving) and frees/reallocates
        // a.stage, a.host, and a.stream for big_s.
        conversation_detail::async_copy_fail_hook().store(nullptr, std::memory_order_release);
        ConversationCheckpoint ok_ckpt;
        ok_ckpt.ids = {1, 2, 3, 4};
        const bool ok_next = conversation_checkpoint_save(ok_ckpt, big_s.ss, g, err);
        conversation_checkpoint_join(nullptr);
        check(async_fail_hits.load(std::memory_order_acquire) >= 1,
              "ckpt async event fail: injected error hit for point " + std::to_string(point));
        check(ok_next, "ckpt async event fail: subsequent larger save succeeds (" + err + ")");
        check(ok_ckpt.gdn == big_s.want, "ckpt async event fail: subsequent save bytes intact");
        cudaSetDevice(dev);
        const cudaError_t e = cudaDeviceSynchronize();
        check(e == cudaSuccess, std::string("ckpt async event fail: card healthy (") + cudaGetErrorString(e) + ")");
    }
}

void ckpt_gather_fail_drain_test(const ModelGeometry& g, int dev, int64_t rows) {
    const char* gather_env = std::getenv("STRATA_CKPT_GATHER");
    if (gather_env == nullptr || gather_env[0] != '1') {
        std::puts("ckpt_gather_fail_drain_test skipped: STRATA_CKPT_GATHER=1 not set");
        return;
    }
    Session S(g, dev, rows, 55);
    ConversationStateSizes z;
    std::string err;
    check(conversation_session_sizes(g, S.ss, z, err), "ckpt gather fail: sizes");
    cuda_check(cudaMalloc(&S.ss.ple_hist, z.ple), "ckpt gather fail: ple_hist");
    std::vector<uint8_t> want_ple(z.ple, 0x3C);
    cuda_check(cudaMemcpy(S.ss.ple_hist, want_ple.data(), z.ple, cudaMemcpyHostToDevice), "ckpt gather fail: fill ple");

    QsaState qsa{};
    qsa.max_cells = 96;
    qsa.idx_pooled_rows = 32;
    cuda_check(cudaMalloc(&qsa.idx_tail, z.tail), "ckpt gather fail: idx_tail");
    cuda_check(cudaMalloc(&qsa.idx_dead, z.dead), "ckpt gather fail: idx_dead");
    cuda_check(cudaMalloc(&qsa.idx_block_pos, z.block_pos), "ckpt gather fail: idx_block_pos");
    cuda_check(cudaMalloc(&qsa.idx_pooled, (size_t) qsa.idx_pooled_rows * g.idx_key_dim * sizeof(float)),
               "ckpt gather fail: idx_pooled");
    std::vector<uint8_t> want_tail(z.tail, 0x4D), want_dead(z.dead, 0x5E), want_bpos(z.block_pos, 0x6F);
    cuda_check(cudaMemcpy(qsa.idx_tail, want_tail.data(), z.tail, cudaMemcpyHostToDevice), "ckpt gather fail: fill tail");
    cuda_check(cudaMemcpy(qsa.idx_dead, want_dead.data(), z.dead, cudaMemcpyHostToDevice), "ckpt gather fail: fill dead");
    cuda_check(cudaMemcpy(qsa.idx_block_pos, want_bpos.data(), z.block_pos, cudaMemcpyHostToDevice), "ckpt gather fail: fill bpos");
    cuda_check(cudaDeviceSynchronize(), "ckpt gather fail: fill sync");

    S.ss.qsa_states = &qsa;
    S.ss.qsa_alloc = 1;
    S.ss.qsa_ord0 = 0;

    // Copies during save with STRATA_CKPT_ASYNC=1 + STRATA_CKPT_GATHER=1:
    //   #1: GDN D2D into staging buffer
    //   #2: ple_hist queued D2D into gather stage
    //   #3: idx_tail queued D2D into gather stage
    //   #4: idx_dead queued D2D into gather stage
    //   #5: idx_block_pos queued D2D into gather stage
    //   #6: gather stage -> pinned host (final D2H copy)
    // Fail at #3 (mid-gather queued D2D) and #6 (final D2H copy).
    for (long fail_at : {3L, 6L}) {
        conversation_detail::test_copy_fail_countdown().store(fail_at, std::memory_order_release);
        ConversationCheckpoint failed_c;
        failed_c.ids = {1, 2, 3};
        err.clear();
        const bool ok_fail = conversation_checkpoint_save(failed_c, S.ss, g, err);
        conversation_detail::test_copy_fail_countdown().store(0, std::memory_order_release);
        check(!ok_fail, "ckpt gather fail #" + std::to_string(fail_at) + ": save reports failure");
        check(!err.empty(), "ckpt gather fail #" + std::to_string(fail_at) + ": error message preserved");

        // Immediately run a clean save (reuses/reallocates gather staging buffer) and verify bytes & device health.
        ConversationCheckpoint ok_c;
        ok_c.ids = {1, 2, 3};
        err.clear();
        const bool ok_recover = conversation_checkpoint_save(ok_c, S.ss, g, err);
        conversation_checkpoint_join(nullptr);
        check(ok_recover, "ckpt gather fail #" + std::to_string(fail_at) + ": recovery save succeeds (" + err + ")");
        check(ok_c.ple == want_ple && ok_c.tails == want_tail && ok_c.dead == want_dead && ok_c.block_pos == want_bpos,
              "ckpt gather fail #" + std::to_string(fail_at) + ": recovered small-state bytes intact");
        cudaSetDevice(dev);
        const cudaError_t e = cudaDeviceSynchronize();
        check(e == cudaSuccess, std::string("ckpt gather fail: card healthy (") + cudaGetErrorString(e) + ")");
    }

    cudaSetDevice(dev);
    cudaFree(S.ss.ple_hist);
    cudaFree(qsa.idx_tail);
    cudaFree(qsa.idx_dead);
    cudaFree(qsa.idx_block_pos);
    cudaFree(qsa.idx_pooled);
}
#endif
}  // namespace

int main() {
    cpu_raii_lifecycle_tests();
#if defined(STRATA_CKPT_RACE_CPU_ONLY)
    cpu_stream_drain_guard_tests();
    std::printf("conversation_ckpt_raii_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
#else
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no card"); return 77; }
    const char* on = std::getenv("STRATA_CKPT_ASYNC");
    if (on == nullptr || on[0] != '1') { std::puts("SKIP: STRATA_CKPT_ASYNC=1 not set"); return 77; }
    ModelGeometry g;
    g.n_layers = 4; g.n_expert = 256;
    g.ssm_state_size = 64; g.ssm_v_heads = 64; g.ssm_conv_channels = 8;   // a GDN row just over 1 MiB: the background path
    conversation_checkpoint_test_hook(hook);
    race(g, "same size, one card", 0, 2, 0, 2);
    race(g, "B larger, one card", 0, 1, 0, 3);
    if (devices >= 2) race(g, "same size, two cards", 0, 2, 1, 2);
    else std::puts("two-card case skipped: one card");
    conversation_checkpoint_test_hook(nullptr);
    fail_after_async_launch(g, 0, 2);
    vram_slot_save_restore_destroy(g, 0, 2);
    multistage_stage_parts_copy_and_evict(g, 0, 2);
    ckpt_async_event_fail_drain_test(g, 0, 2);
    ckpt_gather_fail_drain_test(g, 0, 2);
    std::printf("conversation_ckpt_race_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
#endif
}
