// Host-mocked unit and multi-threaded stress tests for elastic GDN pool ownership on SessionState
// (src/core/session.cpp, src/core/layer.cpp), modeled after pinned_session_policy_test.cpp:
//
//   copy_release  releasing a SessionState copy keeps the original's elastic GDN VMM range mapped and valid;
//                 releasing the last holder unmaps the range and reduces session_slot_gdn_elastic_mapped_bytes() to 0.
//   copy_destroy  destroying a SessionState copy or original without calling session_release maintains refcounts
//                 and frees the VMM range on the last destruction.
//   rollback      forcing qsa_state_init to fail under STRATA_SLOT_GDN_ELASTIC rolls back the elastic GDN VMM
//                 reservation without calling session_release; also checks re-init release and non-blocking callbacks.
//   stress        concurrent session_init, ensure, shrink, copy, session_release, and session_slot_gdn_elastic_mapped_bytes
//                 across worker and observer threads with zero leaks or data races.
//
// One scenario per process (pin_budget reads its env once): gdn_elastic_session_test <scenario>.
#include "strata/core/layer.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vmm.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ---- kernel entry points session_init reaches (not linked in this CPU-only test)
namespace {
std::mutex g_rope_mu;
std::set<const float*> g_rope_registered;
}  // namespace

namespace strata::kernels {
void rope_table_set(const float* cos_tab, const float*, int, const RopeScaling&) {
    std::lock_guard<std::mutex> lk(g_rope_mu);
    g_rope_registered.insert(cos_tab);
}
void rope_table_release(const float* cos_tab) {
    std::lock_guard<std::mutex> lk(g_rope_mu);
    g_rope_registered.erase(cos_tab);
}
void build_rope_table(int, const RopeScaling&, int, float*, float*) {}
const RopeScaling& rope_scaling() {
    static const RopeScaling none{};
    return none;
}
void kv_stream_reset(const KvStreamMap&, void*) {}
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 0; }
uint64_t shared_expert_scratch_bytes(int64_t) { return 0; }
void kv_ring_table(int32_t*, int64_t, int64_t, void*) {}
bool native_rope_enabled() { return false; }
bool native_qsa_indexer_enabled() { return false; }
bool rope_table_opted_in() { return false; }
size_t gr_workspace_init(const GrShapes&, void*, GrWorkspace&) { return 0; }
uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                          : rows * (uint64_t) s.head_dim * 2 * 2;
}
}  // namespace strata::kernels

// ---- thread-safe host-mocked VmmRange tracking live reservations and physical chunks
namespace {
constexpr uint64_t kSimGran = 2ull << 20;  // 2 MiB
std::mutex g_vmm_mu;
uint64_t g_vmm_next_handle = 1;
std::set<strata::core::VmmChunk> g_live_chunks;
std::unordered_map<unsigned long long, std::vector<uint8_t>*> g_live_ranges;

size_t live_vmm_ranges() {
    std::lock_guard<std::mutex> lk(g_vmm_mu);
    return g_live_ranges.size();
}
size_t live_vmm_chunks() {
    std::lock_guard<std::mutex> lk(g_vmm_mu);
    return g_live_chunks.size();
}
}  // namespace

namespace strata::core {
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return kSimGran; }
VmmChunk vmm_chunk_new() {
    std::lock_guard<std::mutex> lk(g_vmm_mu);
    const VmmChunk h = g_vmm_next_handle++;
    g_live_chunks.insert(h);
    return h;
}
void vmm_chunk_free(VmmChunk h) {
    if (h == 0) return;
    std::lock_guard<std::mutex> lk(g_vmm_mu);
    g_live_chunks.erase(h);
}
bool VmmRange::reserve(uint64_t bytes) {
    release();
    const uint64_t n = (bytes + kSimGran - 1) / kSimGran;
    auto* backing = new std::vector<uint8_t>((size_t) (n * kSimGran), 0);
    base_ = reinterpret_cast<unsigned long long>(backing->data());
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        g_live_ranges[base_] = backing;
    }
    h_.assign((size_t) n, 0);
    return true;
}
void VmmRange::release() {
    if (base_ == 0) return;
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    std::vector<uint8_t>* backing = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        auto it = g_live_ranges.find(base_);
        if (it != g_live_ranges.end()) {
            backing = it->second;
            g_live_ranges.erase(it);
        }
    }
    delete backing;
    base_ = 0;
    h_.clear();
}
int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (VmmChunk h : h_) n += (h != 0);
    return n;
}
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    h_[(size_t) i] = h;
    return true;
}
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t lo, int64_t hi) { return set_access(lo, hi); }
VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const VmmChunk h = h_[(size_t) i];
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core

using namespace strata::core;

namespace {

std::atomic<int> g_checks{0};
void check(bool ok, const char* label) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stderr, "  ok: %s\n", label);
}

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr int64_t kCells = 4096;
constexpr int64_t kTopK = 8;
constexpr int64_t kLayerLo = 0;
constexpr int64_t kLayerHi = 4;  // 3 GDN layers + 1 QSA layer

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

struct Arena {
    void* p = nullptr;
    explicit Arena(const ModelGeometry& g) {
        const uint64_t bytes = session_bytes(g, kCells, kTopK, kLayerLo, kLayerHi);
        check(cudaMalloc(&p, (size_t) bytes) == cudaSuccess, "allocate session device arena");
    }
    ~Arena() { cudaFree(p); }
};

size_t live_pinned() {
    auto& c = strata_mock_cuda::counters();
    std::lock_guard<std::mutex> lk(strata_mock_cuda::counters_mutex());
    return c.live_host_allocs.size();
}

void scenario_copy_release() {
    qsa_set_kv_resident(0);
    session_set_slot_gdn_elastic(true);
    const ModelGeometry g;
    Arena a(g);

    SessionState ss;
    check(session_init(g, kCells, kTopK, a.p, ss, kLayerLo, kLayerHi) != 0, "elastic session_init succeeds");
    check(ss.gdn_vmm_owner != nullptr && ss.gdn_state != nullptr && ss.gdn_vmm_bytes > 0,
          "elastic session holds owner, pointer, and byte size");
    check(!session_gdn_elastic_is_mapped(ss), "newly initialized elastic GDN starts unmapped");
    const int64_t need_chunks = session_gdn_elastic_need(ss);
    check(need_chunks > 0, "unmapped elastic GDN reports chunks needed");
    check(session_gdn_elastic_mapped_bytes(ss) == 0 && session_slot_gdn_elastic_mapped_bytes() == 0,
          "mapped bytes start at 0");
    check(live_vmm_ranges() == 1 && live_vmm_chunks() == 0, "1 VMM range reserved, 0 chunks mapped");

    check(session_gdn_elastic_ensure(ss), "session_gdn_elastic_ensure maps all chunks");
    const uint64_t expected_mapped = (uint64_t) need_chunks * kSimGran;
    check(session_gdn_elastic_is_mapped(ss) && session_gdn_elastic_need(ss) == 0, "elastic GDN is fully mapped");
    check(session_gdn_elastic_mapped_bytes(ss) == expected_mapped, "per-session mapped bytes match");
    check(session_slot_gdn_elastic_mapped_bytes() == expected_mapped, "global mapped bytes match");
    check(live_vmm_ranges() == 1 && live_vmm_chunks() == (size_t) need_chunks, "expected VMM range and chunks live");

    ss.gdn_state[0] = 42.5f;

    {
        SessionState copy = ss;
        session_release(copy);
        check(!copy.gdn_vmm_owner && copy.gdn_state == nullptr && copy.gdn_vmm_bytes == 0,
              "released copy clears its elastic GDN handle and telemetry");
        session_release(copy);  // idempotent
        check(!copy.gdn_vmm_owner && copy.gdn_state == nullptr && copy.gdn_vmm_bytes == 0,
              "second session_release on copy is idempotent");

        check(ss.gdn_vmm_owner != nullptr && ss.gdn_state != nullptr && ss.gdn_vmm_bytes > 0,
              "original still owns the elastic GDN pool after copy release");
        check(session_gdn_elastic_is_mapped(ss), "original elastic GDN stays mapped after copy release");
        check(session_gdn_elastic_mapped_bytes(ss) == expected_mapped &&
                  session_slot_gdn_elastic_mapped_bytes() == expected_mapped,
              "mapped byte counters stay intact after copy release");
        check(live_vmm_ranges() == 1 && live_vmm_chunks() == (size_t) need_chunks,
              "VMM range and chunks remain live after copy release");
        check(ss.gdn_state[0] == 42.5f, "original GDN state data remains valid");
    }

    SessionState late = ss;
    session_release(ss);
    check(!ss.gdn_vmm_owner && ss.gdn_state == nullptr && ss.gdn_vmm_bytes == 0,
          "releasing original clears original's handle");
    check(late.gdn_vmm_owner != nullptr && session_gdn_elastic_is_mapped(late),
          "copy keeps elastic GDN mapped after original releases");
    check(session_slot_gdn_elastic_mapped_bytes() == expected_mapped && live_vmm_ranges() == 1,
          "global mapped bytes and VMM range stay live while copy survives");
    check(late.gdn_state[0] == 42.5f, "copy reads intact GDN state data");

    session_release(late);
    check(!late.gdn_vmm_owner && late.gdn_state == nullptr && late.gdn_vmm_bytes == 0,
          "last release clears final handle");
    session_release(late);  // idempotent
    check(session_slot_gdn_elastic_mapped_bytes() == 0, "last release drops global mapped bytes to 0");
    check(live_vmm_ranges() == 0 && live_vmm_chunks() == 0, "last release frees VMM range and all chunks");
    check(live_pinned() == 0, "last release frees all pinned host buffers");
}

void scenario_copy_destroy() {
    qsa_set_kv_resident(0);
    session_set_slot_gdn_elastic(true);
    const ModelGeometry g;
    Arena a(g);

    uint64_t expected_mapped = 0;
    size_t expected_chunks = 0;
    std::unique_ptr<SessionState> survivor;
    {
        SessionState orig;
        check(session_init(g, kCells, kTopK, a.p, orig, kLayerLo, kLayerHi) != 0, "elastic session_init succeeds");
        const int64_t need_chunks = session_gdn_elastic_need(orig);
        expected_chunks = (size_t) need_chunks;
        expected_mapped = (uint64_t) need_chunks * kSimGran;
        check(session_gdn_elastic_ensure(orig), "ensure maps chunks");
        orig.gdn_state[0] = 7.25f;

        {
            SessionState temp_copy = orig;
            check(temp_copy.gdn_vmm_owner.use_count() == 2, "copy increments shared_ptr use_count to 2");
        }  // temp_copy destroyed without session_release

        check(orig.gdn_vmm_owner.use_count() == 1, "destroying copy decrements use_count back to 1");
        check(session_gdn_elastic_is_mapped(orig) && session_slot_gdn_elastic_mapped_bytes() == expected_mapped,
              "destroying copy without session_release leaves original mapped");
        check(live_vmm_ranges() == 1 && live_vmm_chunks() == expected_chunks,
              "VMM range and chunks stay live after copy destruction");

        survivor = std::make_unique<SessionState>(orig);
        check(survivor->gdn_vmm_owner.use_count() == 2, "survivor copy increments use_count to 2");
    }  // orig destroyed without session_release

    check(survivor->gdn_vmm_owner.use_count() == 1, "destroying original decrements use_count to 1");
    check(session_gdn_elastic_is_mapped(*survivor) && session_slot_gdn_elastic_mapped_bytes() == expected_mapped,
          "destroying original without session_release keeps survivor mapped");
    check(live_vmm_ranges() == 1 && live_vmm_chunks() == expected_chunks,
          "VMM range and chunks stay live after original destruction");
    check(survivor->gdn_state[0] == 7.25f, "survivor reads intact GDN state data");

    survivor.reset();  // last holder destroyed without session_release
    check(session_slot_gdn_elastic_mapped_bytes() == 0, "destroying last holder drops global mapped bytes to 0");
    check(live_vmm_ranges() == 0 && live_vmm_chunks() == 0, "destroying last holder frees VMM range and chunks");
    check(live_pinned() == 0, "destroying last holder frees all pinned host buffers");
}

void scenario_rollback() {
    set_env("STRATA_TEST_PIN_BUDGET_MIB", "96");
    set_env("STRATA_PIN_RESERVE_MIB", "32");
    qsa_set_kv_resident(0);
    session_set_slot_gdn_elastic(true);
    const ModelGeometry g;
    auto& st = pin_detail::st();
    pin_reserve_take();
    check(st.sim_used == 96 * MiB, "96 MiB pinned ceiling full with headroom");

    // 1. Force qsa_state_init failure under STRATA_SLOT_GDN_ELASTIC; do NOT call session_release.
    {
        Arena a(g);
        SessionState slot;
        check(session_init(g, kCells, kTopK, a.p, slot, kLayerLo, kLayerHi, PinPolicy::Optional) == 0,
              "session_init returns 0 when qsa_state_init fails under PinPolicy::Optional");
        check(slot.gdn_state == nullptr, "failed session_init leaves gdn_state == nullptr");
        check(slot.gdn_vmm_bytes == 0, "failed session_init leaves gdn_vmm_bytes == 0");
        check(!slot.gdn_vmm_owner, "failed session_init leaves gdn_vmm_owner null");
        check(slot.qsa_states == nullptr && !slot.qsa_states_owner && slot.qsa_alloc == 0,
              "failed session_init rolls back QSA states");
        check(live_vmm_ranges() == 0 && live_vmm_chunks() == 0,
              "failed session_init leaks zero VMM reservations without calling session_release");
        check(session_slot_gdn_elastic_mapped_bytes() == 0, "global mapped bytes remain 0 after rollback");
    }

    // 2. Re-init an already-initialized elastic session (Mandatory succeeds by releasing headroom).
    {
        Arena a(g);
        SessionState ss;
        check(session_init(g, kCells, kTopK, a.p, ss, kLayerLo, kLayerHi, PinPolicy::Mandatory) != 0,
              "mandatory elastic session_init succeeds");
        check(session_gdn_elastic_ensure(ss), "ensure maps chunks on first init");
        check(live_vmm_ranges() == 1 && session_slot_gdn_elastic_mapped_bytes() > 0, "first pool is reserved and mapped");

        // Re-initializing overwrites elastic GDN state cleanly without leaking the previous pool.
        check(session_init(g, kCells, kTopK, a.p, ss, kLayerLo, kLayerHi, PinPolicy::Mandatory) != 0,
              "re-init of elastic SessionState succeeds");
        check(live_vmm_ranges() == 1, "re-init released old VMM range before reserving new one");
        check(live_vmm_chunks() == 0 && session_slot_gdn_elastic_mapped_bytes() == 0,
              "re-init unmapped old chunks and starts new pool at 0 mapped bytes");

        // 3. Callbacks (take / give) must not deadlock when querying session_slot_gdn_elastic_mapped_bytes().
        int take_calls = 0;
        bool ok = session_gdn_elastic_ensure(
            ss,
            [&]() -> VmmChunk {
                ++take_calls;
                (void) session_slot_gdn_elastic_mapped_bytes();
                return vmm_chunk_new();
            },
            true);
        check(ok && take_calls > 0, "ensure take callback ran without deadlocking on global mapped bytes query");
        const uint64_t mapped_after = session_slot_gdn_elastic_mapped_bytes();
        check(mapped_after == (uint64_t) take_calls * kSimGran, "mapped bytes match chunks taken");

        int give_calls = 0;
        uint64_t prev_mapped = mapped_after;
        const int64_t freed = session_gdn_elastic_shrink(ss, [&](VmmChunk h) {
            ++give_calls;
            const uint64_t cur = session_slot_gdn_elastic_mapped_bytes();
            check(cur < prev_mapped, "shrink updates global mapped bytes before give callback");
            prev_mapped = cur;
            vmm_chunk_free(h);
        });
        check(freed == take_calls && give_calls == take_calls, "shrink freed all mapped chunks via give callback");
        check(session_slot_gdn_elastic_mapped_bytes() == 0 && live_vmm_chunks() == 0,
              "mapped bytes and live chunks are 0 after shrink");

        session_release(ss);
        check(live_vmm_ranges() == 0 && live_vmm_chunks() == 0, "release cleans up final VMM range");
    }
}

void scenario_stress() {
    qsa_set_kv_resident(0);
    session_set_slot_gdn_elastic(true);
    const ModelGeometry g;

    constexpr int kWorkers = 4;
    constexpr int kIters = 40;
    std::atomic<bool> done{false};
    std::atomic<uint64_t> observer_reads{0};

    std::vector<std::thread> readers;
    for (int r = 0; r < 2; ++r) {
        readers.emplace_back([&]() {
            while (!done.load(std::memory_order_relaxed)) {
                (void) session_slot_gdn_elastic_mapped_bytes();
                observer_reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::vector<std::thread> workers;
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&, w]() {
            Arena a(g);
            for (int i = 0; i < kIters; ++i) {
                SessionState s;
                if (session_init(g, kCells, kTopK, a.p, s, kLayerLo, kLayerHi) == 0) {
                    std::fprintf(stderr, "FAIL: stress session_init failed\n");
                    std::exit(1);
                }
                if (!session_gdn_elastic_ensure(s)) {
                    std::fprintf(stderr, "FAIL: stress session_gdn_elastic_ensure failed\n");
                    std::exit(1);
                }
                const uint64_t mapped = session_gdn_elastic_mapped_bytes(s);
                if (mapped == 0) {
                    std::fprintf(stderr, "FAIL: stress mapped bytes unexpectedly 0\n");
                    std::exit(1);
                }
                {
                    SessionState copy = s;
                    if ((i + w) % 2 == 0) session_release(copy);
                    // otherwise let copy's destructor drop the reference
                }
                if ((i % 3) == 0) {
                    (void) session_gdn_elastic_shrink(s);
                }
                if ((i % 2) == 0) {
                    session_release(s);
                }
                // odd iterations drop s via destructor without session_release
            }
        });
    }

    for (auto& t : workers) t.join();
    done.store(true, std::memory_order_relaxed);
    for (auto& t : readers) t.join();

    check(observer_reads.load(std::memory_order_relaxed) > 0, "observer threads queried mapped bytes concurrently");
    check(session_slot_gdn_elastic_mapped_bytes() == 0, "global mapped bytes return to 0 after stress");
    check(live_vmm_ranges() == 0 && live_vmm_chunks() == 0, "zero leaked VMM ranges or chunks after stress");
    check(live_pinned() == 0, "zero leaked pinned host allocations after stress");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "";
    if (which == "copy_release") scenario_copy_release();
    else if (which == "copy_destroy") scenario_copy_destroy();
    else if (which == "rollback") scenario_rollback();
    else if (which == "stress") scenario_stress();
    else {
        std::fprintf(stderr, "usage: gdn_elastic_session_test copy_release|copy_destroy|rollback|stress\n");
        return 2;
    }
    std::printf("gdn_elastic_session_test %s: %d checks passed\n", which.c_str(), g_checks.load());
    return 0;
}
