// q4_elastic_async_guard_test: CPU-only regression tests for async-drain dirty detection,
// scope-exit republishing on early ElasticExperts::take() exits, and overflow-safe
// evict_segs RAM-budget gating. Requires no GPU, no model weights, and no network.
#include "q4_elastic_async_guard.hpp"
#include "q4_host_budget.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace strata::q4lite;

namespace {

int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

// Minimal host/device table model mirroring ElasticExperts::Impl::drain_async() + publish() + take().
struct FakeElasticTake {
    ElasticAsyncState async_st = ElasticAsyncState::Idle;
    bool has_active_swaps = false;
    uint64_t mapped_prefix = 2 * kMiB;
    std::vector<uint64_t> off = {0, 2 * kMiB};
    std::vector<uint64_t> end = {2 * kMiB, 4 * kMiB};
    // Published table mirror (tracks the last published offsets and residency flags).
    std::vector<uint64_t> published_off = {0, 2 * kMiB};
    std::vector<int> published_in_vram = {1, 0};
    int publish_calls = 0;
    uint64_t last_publish_prefix = 0;
    bool fail_publish = false;

    bool drain_async() {
        if (async_st == ElasticAsyncState::Idle) return false;
        const bool dirty = async_drain_needs_republish(async_st, has_active_swaps);
        if (dirty) {
            std::swap(off[0], off[1]);
            std::swap(end[0], end[1]);
        }
        has_active_swaps = false;
        async_st = ElasticAsyncState::Idle;
        return dirty;
    }

    bool publish(uint64_t prefix, std::string& err) {
        ++publish_calls;
        last_publish_prefix = prefix;
        if (fail_publish) {
            err = "simulated sticky CUDA error";
            return false;
        }
        for (size_t z = 0; z < off.size(); ++z) {
            published_off[z] = off[z];
            published_in_vram[z] = end[z] <= prefix ? 1 : 0;
        }
        return true;
    }

    bool take(bool fail_early, uint64_t new_prefix) {
        const bool need_republish = drain_async();
        auto republish_guard = make_async_republish_guard(need_republish, [&] {
            std::string pub_err;
            (void)publish(mapped_prefix, pub_err);
        });
        if (fail_early) {
            return false;
        }
        std::string err;
        if (!publish(new_prefix, err)) return false;
        republish_guard.dismiss();
        mapped_prefix = new_prefix;
        return true;
    }
};

}  // namespace

int main() {
    // 1. async_drain_needs_republish() predicate across all 5 states
    {
        CHECK(!async_drain_needs_republish(ElasticAsyncState::Idle));
        CHECK(!async_drain_needs_republish(ElasticAsyncState::UsageInFlight));
        CHECK(async_drain_needs_republish(ElasticAsyncState::DemoteCopy));
        CHECK(async_drain_needs_republish(ElasticAsyncState::PromoteCopy));
        CHECK(async_drain_needs_republish(ElasticAsyncState::FinalizeA));

        // No active swaps -> never dirty even if state were non-idle
        CHECK(!async_drain_needs_republish(ElasticAsyncState::DemoteCopy, false));
        CHECK(!async_drain_needs_republish(ElasticAsyncState::PromoteCopy, false));
        CHECK(!async_drain_needs_republish(ElasticAsyncState::FinalizeA, false));
    }

    // 2. Early-exit take() from DemoteCopy, PromoteCopy, and FinalizeA republishes tables once
    for (ElasticAsyncState st : {ElasticAsyncState::DemoteCopy,
                                 ElasticAsyncState::PromoteCopy,
                                 ElasticAsyncState::FinalizeA}) {
        FakeElasticTake sim;
        sim.async_st = st;
        sim.has_active_swaps = true;
        // Before take(), expert 0 was in VRAM (off=0) and expert 1 on host (off=2MiB).
        // drain_async() swaps their offsets; early failure must still republish so tables match.
        CHECK(!sim.take(/*fail_early=*/true, /*new_prefix=*/0));
        CHECK(sim.async_st == ElasticAsyncState::Idle);
        CHECK(sim.publish_calls == 1);
        CHECK(sim.last_publish_prefix == sim.mapped_prefix);
        CHECK(sim.published_off == sim.off);
        CHECK(sim.published_in_vram[0] == 0);
        CHECK(sim.published_in_vram[1] == 1);
    }

    // 3. Early-exit take() from Idle and UsageInFlight does NOT spuriously publish
    for (ElasticAsyncState st : {ElasticAsyncState::Idle, ElasticAsyncState::UsageInFlight}) {
        FakeElasticTake sim;
        sim.async_st = st;
        sim.has_active_swaps = false;
        CHECK(!sim.take(/*fail_early=*/true, /*new_prefix=*/0));
        CHECK(sim.async_st == ElasticAsyncState::Idle);
        CHECK(sim.publish_calls == 0);
        CHECK(sim.published_off == sim.off);
    }

    // 4. Successful take() publishes exactly once (no double publish) for both dirty and clean states
    for (ElasticAsyncState st : {ElasticAsyncState::Idle,
                                 ElasticAsyncState::UsageInFlight,
                                 ElasticAsyncState::DemoteCopy,
                                 ElasticAsyncState::PromoteCopy,
                                 ElasticAsyncState::FinalizeA}) {
        FakeElasticTake sim;
        sim.async_st = st;
        sim.has_active_swaps = (st == ElasticAsyncState::DemoteCopy ||
                                st == ElasticAsyncState::PromoteCopy ||
                                st == ElasticAsyncState::FinalizeA);
        CHECK(sim.take(/*fail_early=*/false, /*new_prefix=*/0));
        CHECK(sim.async_st == ElasticAsyncState::Idle);
        CHECK(sim.publish_calls == 1);
        CHECK(sim.last_publish_prefix == 0);
        CHECK(sim.mapped_prefix == 0);
        CHECK(sim.published_off == sim.off);
        CHECK(sim.published_in_vram[0] == 0);
        CHECK(sim.published_in_vram[1] == 0);
    }

    // 5. Sticky CUDA error during guard republish does not crash or mask the false return
    {
        FakeElasticTake sim;
        sim.async_st = ElasticAsyncState::DemoteCopy;
        sim.has_active_swaps = true;
        sim.fail_publish = true;
        CHECK(!sim.take(/*fail_early=*/true, /*new_prefix=*/0));
        CHECK(sim.publish_calls == 1);
    }

    // 6. can_pin_within_budget() boundary and overflow-safety cases
    {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

        // Unlimited budget (ram_budget_bytes == 0) always allows allocations
        CHECK(can_pin_within_budget(0, 0, 0));
        CHECK(can_pin_within_budget(0, 64 * kGiB, 0));
        CHECK(can_pin_within_budget(kMax, kMax, 0));

        // Zero-byte addition is always allowed
        CHECK(can_pin_within_budget(0, 0, 1));
        CHECK(can_pin_within_budget(10 * kGiB, 0, 10 * kGiB));
        CHECK(can_pin_within_budget(12 * kGiB, 0, 10 * kGiB));

        // Exact fit vs +1 byte over
        CHECK(can_pin_within_budget(0, 4 * kGiB, 4 * kGiB));
        CHECK(can_pin_within_budget(3 * kGiB, 1 * kGiB, 4 * kGiB));
        CHECK(!can_pin_within_budget(3 * kGiB, 1 * kGiB + 1, 4 * kGiB));
        CHECK(!can_pin_within_budget(4 * kGiB, 1, 4 * kGiB));

        // Already over budget rejects any positive allocation without underflow
        CHECK(!can_pin_within_budget(4 * kGiB + 1, 1, 4 * kGiB));
        CHECK(!can_pin_within_budget(kMax, 1, 4 * kGiB));

        // Overflow protection for large add_bytes / current_pinned
        CHECK(!can_pin_within_budget(100, kMax, 1000));
        CHECK(!can_pin_within_budget(kMax - 10, 11, kMax));
        CHECK(can_pin_within_budget(kMax - 10, 10, kMax));
        CHECK(!can_pin_within_budget(kMax, kMax, kMax));

        // 1-byte sentinel from elastic_budget_arg() when host RAM budget is exhausted
        CHECK(can_pin_within_budget(0, 1, 1));
        CHECK(!can_pin_within_budget(0, 2, 1));
        CHECK(!can_pin_within_budget(1, 1, 1));
    }

    if (g_bad == 0) {
        std::printf("q4_elastic_async_guard_test: ok\n");
    }
    return g_bad == 0 ? 0 : 1;
}
