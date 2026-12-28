// Regression test for shared VRAM KV slot lifetime token and VramKv::mu synchronization
// under STRATA_PARK_ASYNC=1 and STRATA_PARK_VRAM_MIB.
//
// Modeled on conversation_ckpt_race_test.cpp. Runs on Linux CPU with mock_cuda
// (STRATA_PARK_VRAM_RACE_MOCK_CUDA) as well as on real CUDA GPUs.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/kernels/kv_q4.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {
int checks = 0, failures = 0;
std::mutex check_mu;

void check(bool ok, const std::string& label) {
    std::lock_guard<std::mutex> lk(check_mu);
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct KvLayerFixture {
    QsaState state{};
    std::vector<void*> device;
    std::array<void*, 5> sources{};
    std::array<size_t, 5> sizes{};

    template <class T>
    void alloc(T*& p, size_t n) {
        if (!n) return;
        void* raw = nullptr;
        cuda_check(cudaMalloc(&raw, n), "cudaMalloc");
        device.push_back(raw);
        p = static_cast<T*>(raw);
    }

    explicit KvLayerFixture(const ModelGeometry& g) {
        state.kv_mode = 0;
        state.kv_int8 = true;
        state.n_pages = 8;
        state.n_slots = state.n_pages;
        state.max_cells = state.n_pages * 4;
        state.idx_pooled_rows = state.max_cells / 4 + 2;
        const size_t rows = static_cast<size_t>(state.max_cells) * static_cast<size_t>(g.n_head_kv);
        const size_t data_bytes = rows * static_cast<size_t>(g.head_dim);
        const size_t scale_bytes = rows * static_cast<size_t>(g.head_dim / 64) * 2;
        const size_t pooled_bytes = static_cast<size_t>(state.idx_pooled_rows) * static_cast<size_t>(g.idx_key_dim) * 4;
        sizes = {data_bytes, data_bytes, scale_bytes, scale_bytes, pooled_bytes};
        alloc(state.k_q, sizes[0]);
        alloc(state.v_q, sizes[1]);
        alloc(state.k_scale, sizes[2]);
        alloc(state.v_scale, sizes[3]);
        alloc(state.idx_pooled, sizes[4]);
        state.idx_pooled_allocation = state.idx_pooled;
        state.idx_pooled_allocation_bytes = sizes[4];
        sources = {state.k_q, state.v_q, state.k_scale, state.v_scale, state.idx_pooled};
        alloc(state.page_table, static_cast<size_t>(state.n_pages) * sizeof(int32_t));
    }

    ~KvLayerFixture() {
        for (void* p : device) cudaFree(p);
    }

    KvLayerFixture(const KvLayerFixture&) = delete;
    KvLayerFixture& operator=(const KvLayerFixture&) = delete;

    static std::vector<uint8_t> pattern_bytes(size_t n, uint8_t salt, size_t part) {
        std::vector<uint8_t> out(n);
        for (size_t i = 0; i < n; ++i)
            out[i] = static_cast<uint8_t>(salt + part * 37 + (i * 13) + (i >> 8));
        return out;
    }

    void fill(uint8_t salt) {
        for (size_t i = 0; i < sources.size(); ++i) {
            if (!sizes[i]) continue;
            auto buf = pattern_bytes(sizes[i], salt, i);
            cuda_check(cudaMemcpy(sources[i], buf.data(), sizes[i], cudaMemcpyHostToDevice), "fill layer");
        }
    }

    bool verify_matches(const ModelGeometry& g, int64_t upto, uint8_t salt) const {
        std::array<uint64_t, 5> expected_sizes{};
        std::string err;
        if (!conversation_kv_part_sizes(state, g, upto, true, expected_sizes, err)) return false;
        for (size_t i = 0; i < sources.size(); ++i) {
            const size_t n = static_cast<size_t>(expected_sizes[i]);
            if (n == 0) continue;
            std::vector<uint8_t> got(n);
            cuda_check(cudaMemcpy(got.data(), sources[i], n, cudaMemcpyDeviceToHost), "verify readback");
            auto want = pattern_bytes(n, salt, i);
            if (got != want) return false;
        }
        return true;
    }
};

struct SessionFixture {
    ModelGeometry g{};
    std::vector<std::unique_ptr<KvLayerFixture>> layers;
    std::vector<QsaState> qsa_states;
    SessionState ss{};
    ConversationStateSizes state_sizes{};
    std::vector<void*> device;

    template <class T>
    void alloc(T*& p, size_t n) {
        if (!n) return;
        void* raw = nullptr;
        cuda_check(cudaMalloc(&raw, n), "cudaMalloc session");
        device.push_back(raw);
        p = static_cast<T*>(raw);
    }

    SessionFixture() {
        g.n_layers = 8;   // 2 QSA layers (every 4th layer) + 6 GDN layers
        g.n_expert = 256;
        g.ssm_state_size = 2;
        g.ssm_v_heads = 2;
        g.ssm_conv_channels = 8;
        const size_t n_qsa = static_cast<size_t>(g.n_qsa_layers());
        layers.reserve(n_qsa);
        qsa_states.resize(n_qsa);
        for (size_t i = 0; i < n_qsa; ++i) {
            layers.push_back(std::make_unique<KvLayerFixture>(g));
        }
        ss.max_cells = layers[0]->state.max_cells;
        ss.layer_lo = 0;
        ss.layer_hi = g.n_layers;
        ss.gdn_alloc = g.n_gdn_layers();
        ss.qsa_alloc = g.n_qsa_layers();
        ss.qsa_ord0 = 0;
        std::string err;
        if (!conversation_state_sizes(g, state_sizes, err)) {
            std::fprintf(stderr, "state sizes failed: %s\n", err.c_str());
            std::exit(1);
        }
        alloc(ss.gdn_state, state_sizes.gdn);
        alloc(ss.ple_hist, state_sizes.ple);
        for (size_t i = 0; i < n_qsa; ++i) {
            alloc(layers[i]->state.idx_tail, state_sizes.tail);
            alloc(layers[i]->state.idx_dead, state_sizes.dead);
            alloc(layers[i]->state.idx_block_pos, state_sizes.block_pos);
            qsa_states[i] = layers[i]->state;
        }
        ss.qsa_states = qsa_states.data();
    }

    ~SessionFixture() {
        for (void* p : device) cudaFree(p);
    }

    void fill(uint8_t salt, size_t tokens) {
        for (size_t i = 0; i < layers.size(); ++i) {
            layers[i]->fill(static_cast<uint8_t>(salt + i * 53));
            cuda_check(cudaMemset(layers[i]->state.idx_tail, salt, state_sizes.tail), "fill tail");
            cuda_check(cudaMemset(layers[i]->state.idx_dead, salt, state_sizes.dead), "fill dead");
            cuda_check(cudaMemset(layers[i]->state.idx_block_pos, salt, state_sizes.block_pos), "fill block_pos");
            qsa_states[i] = layers[i]->state;
        }
        cuda_check(cudaMemset(ss.gdn_state, salt, state_sizes.gdn), "fill gdn");
        cuda_check(cudaMemset(ss.ple_hist, salt, state_sizes.ple), "fill ple");
        (void) tokens;
        cuda_check(cudaDeviceSynchronize(), "fill sync");
    }

    bool verify_kv(int64_t upto, uint8_t salt) const {
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i]->verify_matches(g, upto, static_cast<uint8_t>(salt + i * 53))) return false;
        }
        return true;
    }
};

std::vector<int32_t> make_ids(size_t n, int32_t base) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = base + static_cast<int32_t>(i);
    return out;
}

// 1. Verify shared slot lifetime token:
//    Destroying SavedConversation while its ConversationKv layers are retained keeps the VRAM slot alive
//    until the final ConversationKv::pending token is reset/dropped, preventing premature slot reuse/overwrite.
void test_shared_slot_lifetime() {
    (void) conversation_park_vram_release_all();
    SessionFixture src_a, src_b, src_c, dst;
    constexpr int64_t kTokens = 16;
    const auto ids_a = make_ids(kTokens, 100);
    const auto ids_b = make_ids(kTokens, 200);
    const auto ids_c = make_ids(kTokens, 300);
    const std::vector<ConversationImageKey> no_imgs;
    const std::vector<ConversationCheckpoint> no_ckpts;
    std::string err;

    // Park A: takes slot 1 (64 MiB out of 128 MiB budget)
    src_a.fill(0x11, kTokens);
    uint64_t slot_a = 0;
    std::vector<ConversationKv> retained_a;
    {
        SavedConversation snap_a;
        ConversationView view_a{ids_a, no_imgs, no_ckpts, true};
        check(conversation_snapshot_save(snap_a, view_a, src_a.ss, src_a.g, nullptr, err),
              "shared lifetime: save A (" + err + ")");
        slot_a = conversation_park_slot_tag();
        check(slot_a != 0, "shared lifetime: A acquired a VRAM slot");
        check(snap_a.pending != nullptr, "shared lifetime: snap_a.pending is set");
        check(snap_a.kv.size() == 2, "shared lifetime: snap_a has 2 KV layers");
        for (size_t i = 0; i < snap_a.kv.size(); ++i) {
            check(snap_a.kv[i].dev_tag != 0, "shared lifetime: layer dev_tag set");
            check(snap_a.kv[i].pending != nullptr, "shared lifetime: layer pending token set");
        }
        // Simulate ConversationCache::retain moving kv out before SavedConversation is destroyed.
        retained_a = std::move(snap_a.kv);
    }   // snap_a destroyed here! Slot A MUST stay alive because retained_a still holds pending tokens.

    // Park B: must take a DIFFERENT slot (slot 2, filling the 128 MiB budget) and NOT overwrite slot A.
    src_b.fill(0x55, kTokens);
    SavedConversation snap_b;
    {
        ConversationView view_b{ids_b, no_imgs, no_ckpts, true};
        check(conversation_snapshot_save(snap_b, view_b, src_b.ss, src_b.g, nullptr, err),
              "shared lifetime: save B (" + err + ")");
    }
    const uint64_t slot_b = conversation_park_slot_tag();
    check(slot_b != 0 && slot_b != slot_a, "shared lifetime: B took a distinct VRAM slot while retained_a lives");

    // Drop the first retained layer's token: slot A MUST STILL remain alive because retained_a[1] holds a token.
    retained_a[0].pending.reset();

    // Park C: both 64 MiB slots are still held (128 MiB budget full), so C must NOT steal slot A!
    src_c.fill(0x99, kTokens);
    SavedConversation snap_c;
    {
        ConversationView view_c{ids_c, no_imgs, no_ckpts, true};
        check(conversation_snapshot_save(snap_c, view_c, src_c.ss, src_c.g, nullptr, err),
              "shared lifetime: save C (" + err + ")");
    }
    const uint64_t slot_c = conversation_park_slot_tag();
    check(slot_c == 0, "shared lifetime: C could not reuse slot A while final retained layer still holds token");

    // Restore from retained_a (both full and prefix) and verify bytes are intact (not overwritten by B or C).
    dst.fill(0x00, kTokens);
    for (size_t i = 0; i < retained_a.size(); ++i) {
        check(conversation_kv_restore(retained_a[i], dst.qsa_states[i], dst.g, kTokens, true, err),
              "shared lifetime: restore retained_a layer (" + err + ")");
    }
    check(dst.verify_kv(kTokens, 0x11), "shared lifetime: retained_a full restore matches pattern A");

    dst.fill(0x00, kTokens);
    for (size_t i = 0; i < retained_a.size(); ++i) {
        check(conversation_kv_restore_prefix(retained_a[i], dst.qsa_states[i], dst.g, kTokens, 8, true, err),
              "shared lifetime: prefix restore retained_a layer (" + err + ")");
    }
    check(dst.verify_kv(8, 0x11), "shared lifetime: retained_a prefix restore matches pattern A");

    // Now drop the FINAL retained layer's token: slot A must now be released and reusable!
    retained_a[1].pending.reset();
    SavedConversation snap_d;
    {
        ConversationView view_d{ids_c, no_imgs, no_ckpts, true};
        check(conversation_snapshot_save(snap_d, view_d, src_c.ss, src_c.g, nullptr, err),
              "shared lifetime: save D after final layer release (" + err + ")");
    }
    const uint64_t slot_d = conversation_park_slot_tag();
    check(slot_d != 0 && slot_d != slot_a && slot_d != slot_b,
          "shared lifetime: D acquired released slot A after final retained layer dropped");

    // Verify deterministic OOM reclamation frees VRAM immediately.
    const size_t freed = conversation_park_vram_release_all();
    check(freed >= (size_t(128) << 20), "shared lifetime: release_all immediately reclaimed both 64 MiB slots");
}

// 2. Verify per-holder DMA join before freeing host ConversationBuffer memory.
void test_dma_join_on_destroy() {
    (void) conversation_park_vram_release_all();
    SessionFixture src;
    constexpr int64_t kTokens = 16;
    const auto ids = make_ids(kTokens, 400);
    const std::vector<ConversationImageKey> no_imgs;
    const std::vector<ConversationCheckpoint> no_ckpts;
    std::string err;

#if defined(STRATA_PARK_VRAM_RACE_MOCK_CUDA)
    std::atomic<int> d2h_entered{0};
    std::atomic<int> d2h_finished{0};
    {
        auto& c = strata_mock_cuda::counters();
        std::lock_guard<std::mutex> lk(strata_mock_cuda::counters_mutex());
        c.on_memcpy_async = [&](void*, const void*, size_t, cudaMemcpyKind kind, cudaStream_t) {
            if (kind == cudaMemcpyDeviceToHost) {
                d2h_entered.fetch_add(1, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                d2h_finished.fetch_add(1, std::memory_order_release);
            }
        };
    }
#endif

    // Case 2a: Destroying SavedConversation while DMA is in flight joins before freeing buffers.
    src.fill(0x2A, kTokens);
    {
        SavedConversation snap;
        ConversationView view{ids, no_imgs, no_ckpts, true};
        check(conversation_snapshot_save(snap, view, src.ss, src.g, nullptr, err),
              "dma join destroy image: save (" + err + ")");
    }
#if defined(STRATA_PARK_VRAM_RACE_MOCK_CUDA)
    check(d2h_entered.load(std::memory_order_acquire) > 0, "dma join destroy image: background D2H started");
    check(d2h_finished.load(std::memory_order_acquire) == d2h_entered.load(std::memory_order_acquire),
          "dma join destroy image: SavedConversation destructor joined DMA before freeing buffers");
    d2h_entered.store(0, std::memory_order_release);
    d2h_finished.store(0, std::memory_order_release);
#endif

    // Case 2b: Destroying a single ConversationKv moved out of SavedConversation joins before freeing its buffers.
    src.fill(0x3B, kTokens);
    {
        SavedConversation snap;
        ConversationView view{ids, no_imgs, no_ckpts, true};
        check(conversation_snapshot_save(snap, view, src.ss, src.g, nullptr, err),
              "dma join destroy single kv: save (" + err + ")");
        {
            ConversationKv single = std::move(snap.kv[0]);
            (void) single;
        }   // single destroyed while snap is still alive!
#if defined(STRATA_PARK_VRAM_RACE_MOCK_CUDA)
        check(d2h_entered.load(std::memory_order_acquire) > 0,
              "dma join destroy single kv: background D2H started");
        check(d2h_finished.load(std::memory_order_acquire) == d2h_entered.load(std::memory_order_acquire),
              "dma join destroy single kv: ConversationKv destructor joined DMA before freeing buffers");
#endif
    }

#if defined(STRATA_PARK_VRAM_RACE_MOCK_CUDA)
    {
        auto& c = strata_mock_cuda::counters();
        std::lock_guard<std::mutex> lk(strata_mock_cuda::counters_mutex());
        c.on_memcpy_async = nullptr;
    }
#endif
    (void) conversation_park_vram_release_all();
}

// 3. Concurrent stress test: park, restore, prefix restore, join_for, retained-layer drops, and release_all.
void test_concurrent_stress() {
    (void) conversation_park_vram_release_all();
    constexpr int64_t kTokens = 16;
    constexpr int kIterations = 40;
    const auto ids = make_ids(kTokens, 700);
    const std::vector<ConversationImageKey> no_imgs;
    const std::vector<ConversationCheckpoint> no_ckpts;

    struct Published {
        std::shared_ptr<SavedConversation> snap;
        uint8_t salt = 0;
    };
    std::mutex pub_mu;
    Published latest;
    std::vector<std::shared_ptr<SavedConversation>> trash_snaps;
    std::vector<std::vector<ConversationKv>> trash_kvs;
    std::atomic<bool> done{false};
    std::atomic<int> restores_ok{0};
    std::atomic<int> prefix_restores_ok{0};
    std::atomic<int> releases_called{0};

    // Thread 1: Parker (saves snapshots, moves kv layers to trash, publishes snapshots for concurrent readers).
    std::thread parker([&] {
        SessionFixture src;
        std::string err;
        for (int iter = 0; iter < kIterations; ++iter) {
            const uint8_t salt = static_cast<uint8_t>(1 + (iter * 19) % 200);
            src.fill(salt, kTokens);
            auto snap = std::make_shared<SavedConversation>();
            ConversationView view{ids, no_imgs, no_ckpts, true};
            const bool ok = conversation_snapshot_save(*snap, view, src.ss, src.g, nullptr, err);
            check(ok, "stress parker: save (" + err + ")");
            if (!ok) continue;

            // Publish immutably for restorer and queue previous snapshot for deleter thread.
            {
                std::lock_guard<std::mutex> lk(pub_mu);
                if (latest.snap) trash_snaps.push_back(std::move(latest.snap));
                latest = {snap, salt};
            }
            // Also exercise retained-layer drops independent of SavedConversation on the deleter thread.
            if (iter % 2 == 1) {
                SavedConversation retain_snap;
                if (conversation_snapshot_save(retain_snap, view, src.ss, src.g, nullptr, err)) {
                    std::vector<ConversationKv> retained_kv = std::move(retain_snap.kv);
                    std::lock_guard<std::mutex> lk(pub_mu);
                    trash_kvs.push_back(std::move(retained_kv));
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        done.store(true, std::memory_order_release);
    });

    // Thread 2: Restorer (concurrently restores full + prefix + calls conversation_park_join_for).
    std::thread restorer([&] {
        SessionFixture dst;
        std::string err;
        while (!done.load(std::memory_order_acquire)) {
            std::shared_ptr<SavedConversation> snap;
            uint8_t salt = 0;
            {
                std::lock_guard<std::mutex> lk(pub_mu);
                snap = latest.snap;
                salt = latest.salt;
            }
            if (!snap || snap->kv.size() != dst.qsa_states.size()) {
                std::this_thread::yield();
                continue;
            }
            conversation_park_join_for(*snap);
            bool ok = true;
            for (size_t i = 0; i < snap->kv.size(); ++i) {
                if (!conversation_kv_restore(snap->kv[i], dst.qsa_states[i], dst.g, kTokens, true, err)) {
                    check(false, "stress restorer: restore failed (" + err + ")");
                    ok = false;
                    break;
                }
            }
            if (ok) {
                check(dst.verify_kv(kTokens, salt), "stress restorer: full restored bytes match");
                restores_ok.fetch_add(1, std::memory_order_relaxed);
            }

            ok = true;
            for (size_t i = 0; i < snap->kv.size(); ++i) {
                if (!conversation_kv_restore_prefix(snap->kv[i], dst.qsa_states[i], dst.g, kTokens, 8, true, err)) {
                    check(false, "stress restorer: prefix restore failed (" + err + ")");
                    ok = false;
                    break;
                }
            }
            if (ok) {
                check(dst.verify_kv(8, salt), "stress restorer: prefix restored bytes match");
                prefix_restores_ok.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    // Thread 3: OOM pressure releaser (concurrently calls conversation_park_vram_release_all).
    std::thread releaser([&] {
        while (!done.load(std::memory_order_acquire)) {
            (void) conversation_park_vram_release_all();
            releases_called.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });

    // Thread 4: Deleter (concurrently destroys SavedConversation and retained ConversationKv objects).
    std::thread deleter([&] {
        while (!done.load(std::memory_order_acquire)) {
            std::vector<std::shared_ptr<SavedConversation>> s_batch;
            std::vector<std::vector<ConversationKv>> kv_batch;
            {
                std::lock_guard<std::mutex> lk(pub_mu);
                s_batch.swap(trash_snaps);
                kv_batch.swap(trash_kvs);
            }
            s_batch.clear();
            kv_batch.clear();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    parker.join();
    restorer.join();
    releaser.join();
    deleter.join();

    // Clean up any remaining objects and reclaim VRAM.
    latest.snap.reset();
    trash_snaps.clear();
    trash_kvs.clear();
    conversation_park_join();
    (void) conversation_park_vram_release_all();

    check(restores_ok.load() > 0, "stress: completed concurrent full restores");
    check(prefix_restores_ok.load() > 0, "stress: completed concurrent prefix restores");
    check(releases_called.load() > 0, "stress: completed concurrent release_all calls");
}
}  // namespace

int main() {
#if defined(STRATA_PARK_VRAM_RACE_MOCK_CUDA)
    setenv("STRATA_PARK_ASYNC", "1", 1);
    setenv("STRATA_PARK_VRAM_MIB", "128", 1);
    {
        auto& c = strata_mock_cuda::counters();
        std::lock_guard<std::mutex> lk(strata_mock_cuda::counters_mutex());
        c.mem_free_bytes = static_cast<size_t>(8) << 30;
        c.mem_total_bytes = static_cast<size_t>(8) << 30;
    }
#else
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no card");
        return 77;
    }
    const char* async_on = std::getenv("STRATA_PARK_ASYNC");
    const char* vram_mib = std::getenv("STRATA_PARK_VRAM_MIB");
    if (async_on == nullptr || async_on[0] != '1' || vram_mib == nullptr || std::atoll(vram_mib) < 128) {
        std::puts("SKIP: STRATA_PARK_ASYNC=1 and STRATA_PARK_VRAM_MIB>=128 not set");
        return 77;
    }
#endif

    test_shared_slot_lifetime();
    test_dma_join_on_destroy();
    test_concurrent_stress();

    std::printf("conversation_park_vram_race_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
