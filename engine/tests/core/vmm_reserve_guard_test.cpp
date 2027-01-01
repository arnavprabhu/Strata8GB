// vmm_reserve_guard_test: CPU-only regression test for VRAM reserve floor enforcement,
// VmmRange::map_range_atomic, multi-pool rollback, and driver vs borrowed chunk ownership
// (include/strata/core/vmm_reserve_guard.hpp + include/strata/core/vmm.hpp).
// Requires no GPU, no CUDA/HIP headers, no model weights, and no network.
#include "strata/core/vmm_reserve_guard.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kGran = 2 * kMiB;

struct FakeVmmState {
    bool available = true;
    uint64_t gran = kGran;
    strata::core::VmmChunk next_driver_handle = 1000;
    std::set<strata::core::VmmChunk> live_driver_chunks;
    std::set<strata::core::VmmChunk> freed_chunks;
    int chunk_new_calls = 0;
    int chunk_free_calls = 0;
    int bad_free_calls = 0;
    int map_one_calls = 0;
    int fail_map_one_on = -1;
    int set_access_calls = 0;
    int fail_set_access_on = -1;
    int unmap_calls = 0;

    void reset() {
        available = true;
        gran = kGran;
        next_driver_handle = 1000;
        live_driver_chunks.clear();
        freed_chunks.clear();
        chunk_new_calls = 0;
        chunk_free_calls = 0;
        bad_free_calls = 0;
        map_one_calls = 0;
        fail_map_one_on = -1;
        set_access_calls = 0;
        fail_set_access_on = -1;
        unmap_calls = 0;
    }
};

FakeVmmState& fake_vmm() {
    static FakeVmmState s;
    return s;
}

}  // namespace

namespace strata::core {

bool vmm_available() { return fake_vmm().available; }
uint64_t vmm_granularity() { return fake_vmm().available ? fake_vmm().gran : 0; }

VmmChunk vmm_chunk_new() {
    auto& s = fake_vmm();
    ++s.chunk_new_calls;
    if (!s.available) return 0;
    const VmmChunk h = s.next_driver_handle++;
    s.live_driver_chunks.insert(h);
    return h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h == 0) return;
    auto& s = fake_vmm();
    ++s.chunk_free_calls;
    if (s.live_driver_chunks.erase(h) == 0) {
        ++s.bad_free_calls;
    } else {
        s.freed_chunks.insert(h);
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    auto& s = fake_vmm();
    if (!s.available || bytes == 0) return false;
    const uint64_t n = (bytes + s.gran - 1) / s.gran;
    void* mem = std::calloc(static_cast<size_t>(n * s.gran), 1);
    if (!mem) return false;
    base_ = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(mem));
    h_.assign(static_cast<size_t>(n), 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    for (int64_t i = 0; i < chunks(); ++i) {
        const VmmChunk h = unmap(i);
        if (h != 0) vmm_chunk_free(h);
    }
    std::free(reinterpret_cast<void*>(static_cast<uintptr_t>(base_)));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    auto& s = fake_vmm();
    ++s.map_one_calls;
    if (s.fail_map_one_on == s.map_one_calls) return false;
    h_[static_cast<size_t>(i)] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    auto& s = fake_vmm();
    ++s.set_access_calls;
    if (s.fail_set_access_on == s.set_access_calls) return false;
    return true;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    ++fake_vmm().unmap_calls;
    const VmmChunk h = h_[static_cast<size_t>(i)];
    h_[static_cast<size_t>(i)] = 0;
    return h;
}

}  // namespace strata::core

namespace {

struct FakeSourcePool {
    static constexpr strata::core::VmmChunk kHandleBase = 1000000ull;
    std::vector<strata::core::VmmChunk> available;
    std::set<strata::core::VmmChunk> taken;
    std::set<strata::core::VmmChunk> returned;
    int give_calls = 0;
    int bad_give_calls = 0;

    explicit FakeSourcePool(int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            available.push_back(kHandleBase + static_cast<strata::core::VmmChunk>(i));
        }
    }

    std::vector<strata::core::VmmChunk> take(int64_t n) {
        std::vector<strata::core::VmmChunk> out;
        for (int64_t i = 0; i < n; ++i) {
            const auto h = available.back();
            available.pop_back();
            taken.insert(h);
            out.push_back(h);
        }
        return out;
    }

    void give(const std::vector<strata::core::VmmChunk>& chunks) {
        ++give_calls;
        for (const auto h : chunks) {
            if (h < kHandleBase || taken.erase(h) == 0) {
                ++bad_give_calls;
            } else {
                returned.insert(h);
                available.push_back(h);
            }
        }
    }
};

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_bad; } } while (0)

void test_reserve_split_planning() {
    using namespace strata::core;

    // Effective floor never drops below 1 GiB default
    CHECK(effective_vmm_reserve_bytes(0) == 1 * kGiB);
    CHECK(effective_vmm_reserve_bytes(640 * kMiB) == 1 * kGiB);
    CHECK(effective_vmm_reserve_bytes(2 * kGiB) == 2 * kGiB);

    // Driver-only mode: fails when headroom is short or mem_info fails
    {
        const auto s_short = plan_vmm_chunk_split(4, 1 * kGiB + 3 * kGran, true, 0, kGran, false);
        CHECK(!s_short.ok);

        const auto s_custom_low = plan_vmm_chunk_split(4, 1 * kGiB + 3 * kGran, true, 640 * kMiB, kGran, false);
        CHECK(!s_custom_low.ok);

        const auto s_custom_hi = plan_vmm_chunk_split(4, 2 * kGiB + 3 * kGran, true, 2 * kGiB, kGran, false);
        CHECK(!s_custom_hi.ok);

        const auto s_err = plan_vmm_chunk_split(4, 8 * kGiB, false, 0, kGran, false);
        CHECK(!s_err.ok);

        const auto s_ok = plan_vmm_chunk_split(4, 2 * kGiB + 4 * kGran, true, 2 * kGiB, kGran, false);
        CHECK(s_ok.ok && s_ok.from_driver == 4 && s_ok.from_source == 0);
    }

    // Elastic source mode: spills to source when free <= reserve floor, splits otherwise
    {
        const auto s_all_src = plan_vmm_chunk_split(2, 1536 * kMiB, true, 2 * kGiB, kGran, true);
        CHECK(s_all_src.ok && s_all_src.from_driver == 0 && s_all_src.from_source == 2);

        const auto s_mixed = plan_vmm_chunk_split(4, 2 * kGiB + 1 * kGran, true, 2 * kGiB, kGran, true);
        CHECK(s_mixed.ok && s_mixed.from_driver == 1 && s_mixed.from_source == 3);

        const auto s_memerr = plan_vmm_chunk_split(3, 8 * kGiB, false, 1 * kGiB, kGran, true);
        CHECK(s_memerr.ok && s_memerr.from_driver == 0 && s_memerr.from_source == 3);
    }
}

void test_rollback_driver_only() {
    using namespace strata::core;
    fake_vmm().reset();

    VmmRange p0, p1, p2;
    CHECK(p0.reserve(6 * kGran) && p1.reserve(6 * kGran) && p2.reserve(6 * kGran));
    // Initial 1 chunk per pool
    const VmmChunk init0 = vmm_chunk_new(), init1 = vmm_chunk_new(), init2 = vmm_chunk_new();
    CHECK(p0.map_range_atomic(0, 1, &init0, 1));
    CHECK(p1.map_range_atomic(0, 1, &init1, 1));
    CHECK(p2.map_range_atomic(0, 1, &init2, 1));

    // Grow each pool by 2 chunks [1, 3) = 6 driver chunks; fail on 4th map_one (2nd chunk of p1)
    std::vector<VmmChunk> drv;
    for (int i = 0; i < 6; ++i) drv.push_back(vmm_chunk_new());
    fake_vmm().map_one_calls = 0;
    fake_vmm().fail_map_one_on = 4;
    const size_t live_before = fake_vmm().live_driver_chunks.size() - 6;

    const std::vector<VmmPoolSlice> slices = {{&p0, 1, 3}, {&p1, 1, 3}, {&p2, 1, 3}};
    int give_called = 0;
    CHECK(!map_vmm_pools_atomic(slices, drv, {}, [&](const std::vector<VmmChunk>&) { ++give_called; }));
    CHECK(give_called == 0);
    CHECK(p0.mapped_count() == 1 && p1.mapped_count() == 1 && p2.mapped_count() == 1);
    CHECK(fake_vmm().live_driver_chunks.size() == live_before);
    CHECK(fake_vmm().bad_free_calls == 0);

    // Retry succeeds
    fake_vmm().fail_map_one_on = -1;
    std::vector<VmmChunk> drv2;
    for (int i = 0; i < 6; ++i) drv2.push_back(vmm_chunk_new());
    CHECK(map_vmm_pools_atomic(slices, drv2, {}, [&](const std::vector<VmmChunk>&) { ++give_called; }));
    CHECK(p0.mapped_count() == 3 && p1.mapped_count() == 3 && p2.mapped_count() == 3);

    p0.release();
    p1.release();
    p2.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

void test_rollback_source_only() {
    using namespace strata::core;
    fake_vmm().reset();

    VmmRange p0, p1, p2;
    CHECK(p0.reserve(6 * kGran) && p1.reserve(6 * kGran) && p2.reserve(6 * kGran));
    FakeSourcePool src(10);
    const auto borrowed = src.take(6);

    // Fail set_access on 3rd call (p2, after p0 and p1 succeeded)
    fake_vmm().set_access_calls = 0;
    fake_vmm().fail_set_access_on = 3;
    const int free_before = fake_vmm().chunk_free_calls;

    const std::vector<VmmPoolSlice> slices = {{&p0, 0, 2}, {&p1, 0, 2}, {&p2, 0, 2}};
    CHECK(!map_vmm_pools_atomic(slices, {}, borrowed, [&](const std::vector<VmmChunk>& c) { src.give(c); }));
    CHECK(p0.mapped_count() == 0 && p1.mapped_count() == 0 && p2.mapped_count() == 0);
    CHECK(fake_vmm().chunk_free_calls == free_before);
    CHECK(fake_vmm().bad_free_calls == 0);
    CHECK(src.give_calls == 1 && src.bad_give_calls == 0);
    CHECK(src.taken.empty() && src.returned.size() == 6 && src.available.size() == 10);

    p0.release();
    p1.release();
    p2.release();
}

void test_rollback_mixed_ownership() {
    using namespace strata::core;
    fake_vmm().reset();

    VmmRange p0, p1;
    CHECK(p0.reserve(6 * kGran) && p1.reserve(6 * kGran));
    const VmmChunk init0 = vmm_chunk_new(), init1 = vmm_chunk_new();
    CHECK(p0.map_range_atomic(0, 1, &init0, 1));
    CHECK(p1.map_range_atomic(0, 1, &init1, 1));

    FakeSourcePool src(10);
    const std::vector<VmmChunk> drv = {vmm_chunk_new(), vmm_chunk_new()};
    const auto borrowed = src.take(4);

    // Fail map_one on 5th call (2nd chunk of p1, after p0 mapped 3 chunks)
    fake_vmm().map_one_calls = 0;
    fake_vmm().fail_map_one_on = 5;
    const int free_before = fake_vmm().chunk_free_calls;

    const std::vector<VmmPoolSlice> slices = {{&p0, 1, 4}, {&p1, 1, 4}};
    CHECK(!map_vmm_pools_atomic(slices, drv, borrowed, [&](const std::vector<VmmChunk>& c) { src.give(c); }));
    CHECK(p0.mapped_count() == 1 && p1.mapped_count() == 1);
    CHECK(fake_vmm().chunk_free_calls == free_before + 2);
    CHECK(fake_vmm().live_driver_chunks.size() == 2);
    CHECK(fake_vmm().bad_free_calls == 0);
    CHECK(src.give_calls == 1 && src.bad_give_calls == 0);
    CHECK(src.taken.empty() && src.returned.size() == 4 && src.available.size() == 10);

    p0.release();
    p1.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

void test_vmm_map_range_atomic_preserves_existing() {
    using namespace strata::core;
    fake_vmm().reset();
    VmmRange r;
    CHECK(r.reserve(5 * kGran));
    const VmmChunk existing = vmm_chunk_new();
    CHECK(r.map_range_atomic(2, 3, &existing, 1));
    CHECK(r.mapped_count() == 1 && r.mapped(2));

    const VmmChunk h[3] = {vmm_chunk_new(), vmm_chunk_new(), vmm_chunk_new()};
    fake_vmm().set_access_calls = 0;
    fake_vmm().fail_set_access_on = 2;
    const int free_before = fake_vmm().chunk_free_calls;
    CHECK(!r.map_range_atomic(1, 5, h, 3));
    CHECK(r.mapped_count() == 1 && !r.mapped(1) && r.mapped(2) && !r.mapped(3) && !r.mapped(4));
    CHECK(fake_vmm().chunk_free_calls == free_before);

    fake_vmm().fail_set_access_on = -1;
    CHECK(r.map_range_atomic(1, 5, h, 3));
    CHECK(r.mapped_count() == 4 && r.mapped(1) && r.mapped(2) && r.mapped(3) && r.mapped(4));

    r.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

}  // namespace

int main() {
    test_reserve_split_planning();
    test_rollback_driver_only();
    test_rollback_source_only();
    test_rollback_mixed_ownership();
    test_vmm_map_range_atomic_preserves_existing();
    std::printf("vmm_reserve_guard_test: %s\n", g_bad ? "FAILED" : "ok");
    return g_bad ? 1 : 0;
}
