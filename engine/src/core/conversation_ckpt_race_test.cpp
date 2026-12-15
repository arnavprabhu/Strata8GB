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
#if !defined(STRATA_CKPT_RACE_CPU_ONLY)
#include "strata/core/conversation_snapshot.hpp"
#include "conversation_copy.hpp"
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
#endif
}  // namespace

int main() {
    cpu_raii_lifecycle_tests();
#if defined(STRATA_CKPT_RACE_CPU_ONLY)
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
    std::printf("conversation_ckpt_race_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
#endif
}
