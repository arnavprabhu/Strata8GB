// CPU unit tests for PeerExperts::adapt error-path finalization (AdaptGate + refill_ev_) and
// ExpertCache::fill_slot_parts partial-write eviction.
// Links production src/core/peer_experts.cpp and src/core/expert_cache.cpp against tests/core/mock_cuda/cuda_runtime.h.
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// Minimal definitions for symbols referenced by PeerExperts::open that are unrelated to adapt()/apply_pending().
namespace strata::core {
int primary_device() { return 0; }
bool ExpertSource::copy_blob(int64_t, int64_t, uint8_t*) { return false; }
bool ExpertSource::copy_blobs(const int32_t*, const int32_t*, uint8_t* const*, size_t) { return false; }
}  // namespace strata::core

namespace strata::kernels {
size_t moe_hit_grouped_scratch_bytes(int64_t, int64_t, int64_t) { return 4096; }
size_t native_expert_scratch_bytes(int64_t, int64_t) { return 4096; }
const float* hadamard_device_signs(const float*, int) { return nullptr; }
}  // namespace strata::kernels

namespace strata::kernels::cpu {
namespace {
ExpertLayout g_test_layout;
HadamardSpec g_test_hadamard;
}  // namespace

const ExpertLayout& expert_layout() { return g_test_layout; }
const HadamardSpec& hadamard_spec() { return g_test_hadamard; }
const float* hadamard_signs(int) { return nullptr; }
}  // namespace strata::kernels::cpu

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

constexpr int64_t kLayers = 4;
constexpr int64_t kExperts = 8;
constexpr size_t kBlobBytes = 1024;

// Simple in-memory ExpertSource supporting both single-blob and multi-part Q4S blobs.
class TestExpertSource final : public strata::core::ExpertSource {
public:
    bool use_parts = false;
    size_t part_blob_bytes = kBlobBytes;

    TestExpertSource() : data_((size_t)(kLayers * kExperts) * kBlobBytes, 0) {
        for (int64_t l = 0; l < kLayers; ++l) {
            for (int64_t e = 0; e < kExperts; ++e) {
                uint8_t* p = data_.data() + (size_t)(l * kExperts + e) * kBlobBytes;
                std::memset(p, (int)((l * 16 + e + 1) & 0xff), kBlobBytes);
            }
        }
    }

    const uint8_t* blob(int64_t layer, int64_t expert) override {
        return data_.data() + (size_t)(layer * kExperts + expert) * kBlobBytes;
    }

    int blob_parts(int64_t layer, int64_t expert, strata::core::BlobPart* out) override {
        if (!use_parts) return 0;
        const uint8_t* base = blob(layer, expert);
        const uint64_t half = part_blob_bytes / 2;
        out[0] = {base, half, 0};
        out[1] = {base + half, part_blob_bytes - half, half};
        return 2;
    }

private:
    std::vector<uint8_t> data_;
};

void configure_layout(bool q4s_sk, size_t blob_bytes = kBlobBytes) {
    auto& lay = const_cast<strata::kernels::cpu::ExpertLayout&>(strata::kernels::cpu::expert_layout());
    lay = strata::kernels::cpu::ExpertLayout{};
    lay.native = true;
    lay.n_layers = kLayers;
    lay.n_expert = kExperts;
    lay.bytes.assign((size_t)kLayers, blob_bytes);
    lay.max_blob = blob_bytes;
#if defined(STRATA_HAVE_Q4S)
    lay.sk = q4s_sk;
    if (q4s_sk) {
        lay.ebytes.assign((size_t)(kLayers * kExperts), blob_bytes);
        lay.eoff.assign((size_t)(kLayers * kExperts), 0);
    }
#else
    (void)q4s_sk;
#endif
}

void reset_mock_cuda() {
    auto& c = strata_mock_cuda::counters();
    c = strata_mock_cuda::Counters{};
    c.device_count = 2;
    c.mem_free_bytes = 512ull << 20;
    c.mem_total_bytes = 1024ull << 20;
}

bool open_peer(strata::core::PeerExperts& peer, TestExpertSource& src,
               const std::vector<std::pair<int32_t, int32_t>>& ranked) {
    strata::core::ExpertCache primary;
    std::string err;
    const bool ok = peer.open(1, ranked, primary, src, kLayers, kExperts, 128, (int64_t)ranked.size(), err);
    if (!ok) std::fprintf(stderr, "open_peer failed: %s\n", err.c_str());
    return ok;
}

// Mirrors Verifier::adapt_gate_wait's peer readiness predicate for every layer 0..kLayers.
bool all_layers_peer_ready(const strata::core::AdaptGate& ag) {
    for (int32_t layer = 0; layer <= (int32_t)kLayers; ++layer) {
        const int32_t want_peer = std::min(layer, ag.peer_last);
        const bool wait_peer =
            ag.peer_last >= 0 && ((size_t)layer >= ag.peer_has.size() || ag.peer_has[(size_t)layer] != 0);
        if (wait_peer && ag.peer_reached() < want_peer) return false;
    }
    return true;
}

// 1. Mid-batch copy failure on the second swap of a multi-layer batch (copy-signal h_gate_ mode):
//    - Swap 0 (layer 0) succeeds, swap 1 (layer 1) succeeds, swap 2 (layer 1) fails on cudaMemcpyAsync.
//    - Verifies tick(issued_layer) fires for layer 0 and layer 1, h_gate_ reaches 1, cudaStreamQuery flushes,
//      refill_ev_ is recorded, zero blocking cudaStreamSynchronize calls occur, and apply_pending(false)
//      waits until refill_ev_ is ready.
void test_mid_batch_copy_failure_copy_signal() {
    reset_mock_cuda();
    configure_layout(false);
    TestExpertSource src;
    strata::core::PeerExperts peer;
    // Initial resident experts on peer: (0,0), (1,0), (1,1)
    check(open_peer(peer, src, {{0, 0}, {1, 0}, {1, 1}}), "t1: open_peer");

    strata::core::AdaptGate ag;
    ag.peer_hland = peer.set_overlap_gate(&ag.peer_landed, &ag.peer_has, &ag.peer_last, /*copy_signal=*/true);
    check(ag.peer_hland != nullptr, "t1: copy-signal h_gate_ allocated");

    std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
    std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
    // Candidates: (0,4) gain 10, (1,4) gain 9, (1,5) gain 8
    usage[0 * kExperts + 4] = 10.0f;
    usage[1 * kExperts + 4] = 9.0f;
    usage[1 * kExperts + 5] = 8.0f;

    auto& mc = strata_mock_cuda::counters();
    mc.memcpy_async_calls = 0;
    mc.event_record_calls = 0;
    mc.stream_sync_calls = 0;
    mc.stream_query_calls = 0;
    // Call sequence during adapt():
    //   1: H2D swap (0,4)
    //   2: D2H tick(0) at layer 0 -> 1 transition
    //   3: H2D swap (1,4)
    //   4: H2D swap (1,5) -> inject failure here!
    //   5: D2H tick(1) in finalize()
    mc.fail_memcpy_async_on = 4;

    bool ev_ready = false;
    mc.on_event_query = [&](cudaEvent_t) -> cudaError_t {
        return ev_ready ? cudaSuccess : cudaErrorNotReady;
    };

    std::string err;
    const bool ok = peer.adapt(usage.data(), res0.data(), 3, err);
    check(!ok, "t1: adapt returns false on mid-batch copy failure");
    check(!err.empty(), "t1: err is populated on copy failure");
    check(ag.peer_last == 1, "t1: peer_last records last layer with queued copy (1)");
    check(ag.peer_has[0] == 1 && ag.peer_has[1] == 1, "t1: peer_has marks layers 0 and 1");
    check(*ag.peer_hland == 1, "t1: h_gate_ updated to issued_layer (1) via tick");
    check(all_layers_peer_ready(ag), "t1: adapt_gate_wait observes peer_reached >= want_peer for all layers");
    check(mc.event_record_calls == 1, "t1: refill_ev_ recorded once on refill_");
    check(mc.stream_query_calls == 1, "t1: cudaStreamQuery flushed WDDM stream");
    check(mc.stream_sync_calls == 0, "t1: no blocking cudaStreamSynchronize when tick and event record succeed");
    check(peer.has_pending(), "t1: pending_ retains the two queued swaps");
    check(!peer.has(0, 0) && !peer.has(1, 0), "t1: evicted victims are not resident");
    check(peer.has(1, 1), "t1: failed third swap victim remains resident");

    // apply_pending(false) must NOT commit while refill_ev_ is still not ready
    peer.apply_pending(false);
    check(peer.has_pending(), "t1: apply_pending(false) does not commit while refill_ev_ is NotReady");
    check(!peer.has(0, 4) && !peer.has(1, 4), "t1: swapped-in experts not prematurely published");

    // Once refill_ev_ completes, apply_pending(false) commits pending_
    ev_ready = true;
    peer.apply_pending(false);
    check(!peer.has_pending(), "t1: apply_pending(false) drains pending_ once refill_ev_ is ready");
    check(peer.has(0, 4) && peer.has(1, 4), "t1: swapped-in experts published after refill_ev_ completes");
    check(!peer.has(1, 5), "t1: failed swap expert never published");
}

// 2. Cross-layer mid-batch copy failure in host-function mode (h_gate_ == nullptr):
//    - Swap 0 (layer 0) succeeds, swap 1 (layer 2) triggers tick(0) at layer transition then fails.
//    - Verifies tick(0) is called exactly once (not duplicated in finalize), gate_landed_ reaches 0,
//      refill_ev_ is recorded, and no blocking sync occurs.
void test_cross_layer_failure_host_func() {
    reset_mock_cuda();
    configure_layout(false);
    TestExpertSource src;
    strata::core::PeerExperts peer;
    check(open_peer(peer, src, {{0, 0}, {2, 0}}), "t2: open_peer");

    strata::core::AdaptGate ag;
    ag.peer_hland = peer.set_overlap_gate(&ag.peer_landed, &ag.peer_has, &ag.peer_last, /*copy_signal=*/false);
    check(ag.peer_hland == nullptr, "t2: host-function mode has null h_gate_");

    std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
    std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
    usage[0 * kExperts + 4] = 10.0f;
    usage[2 * kExperts + 4] = 9.0f;

    auto& mc = strata_mock_cuda::counters();
    mc.memcpy_async_calls = 0;
    mc.host_func_calls = 0;
    mc.event_record_calls = 0;
    mc.stream_sync_calls = 0;
    mc.stream_query_calls = 0;
    // 1: H2D swap (0,4), 2: H2D swap (2,4) -> fail!
    mc.fail_memcpy_async_on = 2;

    std::string err;
    const bool ok = peer.adapt(usage.data(), res0.data(), 2, err);
    check(!ok, "t2: adapt returns false on second-layer copy failure");
    check(!err.empty(), "t2: err populated");
    check(mc.host_func_calls == 1, "t2: tick(0) called exactly once (no duplicate tick)");
    check(ag.peer_last == 0, "t2: peer_last is 0");
    check(ag.peer_landed.load() == 0, "t2: gate_landed_ reached 0");
    check(all_layers_peer_ready(ag), "t2: adapt_gate_wait does not hang");
    check(mc.event_record_calls == 1, "t2: refill_ev_ recorded");
    check(mc.stream_sync_calls == 0, "t2: no blocking sync");
    check(mc.stream_query_calls == 0, "t2: no stream query when h_gate_ is null");
}

// 3. cudaEventRecord(refill_ev_, refill_) failure with non-empty pending_:
//    3a: all copies succeed, cudaEventRecord fails -> syncs refill_, returns false with "refill event".
//    3b: mid-batch copy fails AND cudaEventRecord fails -> syncs refill_, returns false preserving copy err.
void test_event_record_failure_sync_fallback() {
    // 3a: copy succeeds, event record fails
    {
        reset_mock_cuda();
        configure_layout(false);
        TestExpertSource src;
        strata::core::PeerExperts peer;
        check(open_peer(peer, src, {{0, 0}, {1, 0}}), "t3a: open_peer");

        strata::core::AdaptGate ag;
        ag.peer_hland = peer.set_overlap_gate(&ag.peer_landed, &ag.peer_has, &ag.peer_last, /*copy_signal=*/true);

        std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
        std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
        usage[0 * kExperts + 4] = 10.0f;
        usage[1 * kExperts + 4] = 9.0f;

        auto& mc = strata_mock_cuda::counters();
        mc.event_record_calls = 0;
        mc.stream_sync_calls = 0;
        mc.fail_event_record_on = 1;

        std::string err;
        const bool ok = peer.adapt(usage.data(), res0.data(), 2, err);
        check(!ok, "t3a: adapt returns false when cudaEventRecord fails");
        check(err.find("refill event") != std::string::npos, "t3a: err mentions refill event");
        check(mc.event_record_calls == 1, "t3a: cudaEventRecord attempted");
        check(mc.stream_sync_calls == 1, "t3a: cudaStreamSynchronize fallback called on event record failure");
        check(all_layers_peer_ready(ag), "t3a: overlap gate still finalized");
        check(peer.has_pending(), "t3a: queued swaps retained in pending_");
    }

    // 3b: mid-batch copy fails AND event record also fails
    {
        reset_mock_cuda();
        configure_layout(false);
        TestExpertSource src;
        strata::core::PeerExperts peer;
        check(open_peer(peer, src, {{0, 0}, {0, 1}}), "t3b: open_peer");

        std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
        std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
        usage[0 * kExperts + 4] = 10.0f;
        usage[0 * kExperts + 5] = 9.0f;

        auto& mc = strata_mock_cuda::counters();
        mc.memcpy_async_calls = 0;
        mc.event_record_calls = 0;
        mc.stream_sync_calls = 0;
        mc.fail_memcpy_async_on = 2;
        mc.fail_event_record_on = 1;

        std::string err;
        const bool ok = peer.adapt(usage.data(), res0.data(), 2, err);
        check(!ok, "t3b: adapt returns false");
        check(err.find("refill:") != std::string::npos, "t3b: primary copy error preserved over event error");
        check(mc.stream_sync_calls == 1, "t3b: cudaStreamSynchronize fallback called");
        check(peer.has_pending(), "t3b: first swap still tracked in pending_");
    }
}

// 4. Q4S multi-part fill_slot_parts partial-write guard:
//    4a: Part 0 succeeds, part 1 fails -> res_[out] marked kNotResident, (in, slot) NOT appended to pending_.
//    4b: Part 0 fails immediately -> res_[out] stays resident (slot untouched), pending_ unchanged.
//    4c: Both parts succeed, trailing cudaMemsetAsync fails -> res_[out] marked kNotResident, not in pending_.
void test_q4s_fill_slot_parts_partial_write_guard() {
#if defined(STRATA_HAVE_Q4S)
    // 4a: part 0 succeeds, part 1 fails
    {
        reset_mock_cuda();
        configure_layout(true, kBlobBytes);
        TestExpertSource src;
        src.use_parts = true;
        src.part_blob_bytes = kBlobBytes;
        strata::core::PeerExperts peer;
        check(open_peer(peer, src, {{0, 0}}), "t4a: open_peer");
        check(peer.has(0, 0), "t4a: victim (0,0) initially resident");

        std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
        std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
        usage[0 * kExperts + 4] = 10.0f;

        auto& mc = strata_mock_cuda::counters();
        mc.memcpy_async_calls = 0;
        mc.event_record_calls = 0;
        mc.fail_memcpy_async_on = 2;  // part 0 succeeds (call 1), part 1 fails (call 2)

        std::string err;
        const bool ok = peer.adapt(usage.data(), res0.data(), 1, err);
        check(!ok, "t4a: adapt returns false on part 1 failure");
        check(!err.empty(), "t4a: err populated");
        check(!peer.has(0, 0), "t4a: partially overwritten victim evicted (res_[out] == kNotResident)");
        check(!peer.has_pending(), "t4a: (in, slot) NOT appended to pending_");
        check(!peer.has(0, 4), "t4a: candidate not resident");
        check(mc.event_record_calls == 0, "t4a: no event recorded when pending_ is empty");
    }

    // 4b: part 0 fails immediately (no partial write)
    {
        reset_mock_cuda();
        configure_layout(true, kBlobBytes);
        TestExpertSource src;
        src.use_parts = true;
        src.part_blob_bytes = kBlobBytes;
        strata::core::PeerExperts peer;
        check(open_peer(peer, src, {{0, 0}}), "t4b: open_peer");

        std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
        std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
        usage[0 * kExperts + 4] = 10.0f;

        auto& mc = strata_mock_cuda::counters();
        mc.memcpy_async_calls = 0;
        mc.fail_memcpy_async_on = 1;  // part 0 fails immediately

        std::string err;
        const bool ok = peer.adapt(usage.data(), res0.data(), 1, err);
        check(!ok, "t4b: adapt returns false on part 0 failure");
        check(peer.has(0, 0), "t4b: untouched victim remains resident when part 0 fails");
        check(!peer.has_pending(), "t4b: pending_ remains empty");
    }

    // 4c: both parts succeed, trailing cudaMemsetAsync fails (slot capacity > part_blob_bytes)
    {
        reset_mock_cuda();
        // Use 800-byte blob so open_sized rounds slot capacity up to 1024 (256-byte aligned), triggering tail memset.
        configure_layout(true, 800);
        TestExpertSource src;
        src.use_parts = true;
        src.part_blob_bytes = 800;
        strata::core::PeerExperts peer;
        check(open_peer(peer, src, {{0, 0}}), "t4c: open_peer");

        std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
        std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
        usage[0 * kExperts + 4] = 10.0f;

        auto& mc = strata_mock_cuda::counters();
        mc.memcpy_async_calls = 0;
        mc.memset_async_calls = 0;
        mc.fail_memset_async_on = 1;

        std::string err;
        const bool ok = peer.adapt(usage.data(), res0.data(), 1, err);
        check(!ok, "t4c: adapt returns false on tail memset failure");
        check(!peer.has(0, 0), "t4c: partially overwritten victim evicted on tail memset failure");
        check(!peer.has_pending(), "t4c: candidate NOT appended to pending_");
    }
#endif
}

// 5. Normal multi-layer success path regression: no blocking sync, gate reaches last layer, apply_pending commits.
void test_normal_success_path() {
    reset_mock_cuda();
    configure_layout(false);
    TestExpertSource src;
    strata::core::PeerExperts peer;
    check(open_peer(peer, src, {{0, 0}, {2, 0}}), "t5: open_peer");

    strata::core::AdaptGate ag;
    ag.peer_hland = peer.set_overlap_gate(&ag.peer_landed, &ag.peer_has, &ag.peer_last, /*copy_signal=*/true);

    std::vector<float> usage((size_t)(kLayers * kExperts), 0.0f);
    std::vector<int32_t> res0((size_t)(kLayers * kExperts), strata::core::kNotResident);
    usage[0 * kExperts + 4] = 10.0f;
    usage[2 * kExperts + 5] = 9.0f;

    auto& mc = strata_mock_cuda::counters();
    mc.event_record_calls = 0;
    mc.stream_sync_calls = 0;
    mc.stream_query_calls = 0;

    std::string err;
    const bool ok = peer.adapt(usage.data(), res0.data(), 2, err);
    check(ok, "t5: adapt succeeds");
    check(err.empty(), "t5: err empty on success");
    check(ag.peer_last == 2, "t5: peer_last == 2");
    check(*ag.peer_hland == 2, "t5: h_gate_ == 2");
    check(all_layers_peer_ready(ag), "t5: all layers ready");
    check(mc.event_record_calls == 1, "t5: refill_ev_ recorded once");
    check(mc.stream_query_calls == 1, "t5: WDDM stream flushed once");
    check(mc.stream_sync_calls == 0, "t5: zero blocking stream syncs on steady-state success");

    peer.apply_pending(true);
    check(!peer.has_pending(), "t5: pending_ drained");
    check(peer.has(0, 4) && peer.has(2, 5), "t5: new experts resident");
    check(!peer.has(0, 0) && !peer.has(2, 0), "t5: victims evicted");
}

}  // namespace

int main() {
    test_mid_batch_copy_failure_copy_signal();
    test_cross_layer_failure_host_func();
    test_event_record_failure_sync_fallback();
    test_q4s_fill_slot_parts_partial_write_guard();
    test_normal_success_path();

    if (g_fail != 0) {
        std::fprintf(stderr, "peer_experts_adapt_error_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::puts("peer_experts_adapt_error_test: all checks passed");
    return 0;
}
