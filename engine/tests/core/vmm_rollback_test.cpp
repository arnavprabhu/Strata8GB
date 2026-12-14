// CPU unit test for VmmRange::map_range atomic mode and VmmRange::map_range_atomic rollback (no GPU needed).
// Verifies that mid-range allocation, map_one, and set_access failures unmap every chunk newly mapped during the call,
// return donated chunks via give_back, free fresh chunks via vmm_chunk_free, and preserve pre-existing mappings.
#include "strata/core/vmm.hpp"

#include <cstdio>
#include <set>
#include <vector>

namespace strata::core {
namespace {

constexpr uint64_t kMockGran = 2ull << 20;

struct MockVmm {
    VmmChunk next_handle = 1000;
    int new_calls = 0;
    int fail_new_after = -1;       // if >= 0, fail vmm_chunk_new when new_calls == fail_new_after
    int map_calls = 0;
    int fail_map_after = -1;       // if >= 0, fail map_one when map_calls == fail_map_after
    int access_calls = 0;
    int fail_access_after = -1;    // if >= 0, fail set_access when access_calls == fail_access_after
    std::set<VmmChunk> live_fresh;
    std::vector<VmmChunk> freed_handles;

    void reset() {
        next_handle = 1000;
        new_calls = 0;
        fail_new_after = -1;
        map_calls = 0;
        fail_map_after = -1;
        access_calls = 0;
        fail_access_after = -1;
        live_fresh.clear();
        freed_handles.clear();
    }
} g_mock;

}  // namespace

bool vmm_available() { return true; }
uint64_t vmm_granularity() { return kMockGran; }

VmmChunk vmm_chunk_new() {
    if (g_mock.fail_new_after >= 0 && g_mock.new_calls == g_mock.fail_new_after) {
        ++g_mock.new_calls;
        return 0;
    }
    ++g_mock.new_calls;
    const VmmChunk h = g_mock.next_handle++;
    g_mock.live_fresh.insert(h);
    return h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h == 0) return;
    g_mock.live_fresh.erase(h);
    g_mock.freed_handles.push_back(h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (bytes == 0) return false;
    const uint64_t n = (bytes + kMockGran - 1) / kMockGran;
    base_ = 0x10000000ull;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (g_mock.fail_map_after >= 0 && g_mock.map_calls == g_mock.fail_map_after) {
        ++g_mock.map_calls;
        return false;
    }
    ++g_mock.map_calls;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (g_mock.fail_access_after >= 0 && g_mock.access_calls == g_mock.fail_access_after) {
        ++g_mock.access_calls;
        return false;
    }
    ++g_mock.access_calls;
    return true;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const VmmChunk h = h_[(size_t) i];
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    using namespace strata::core;

    // 1. Atomic rollback on vmm_chunk_new() OOM mid-range: donated chunks returned, fresh chunks freed, prior chunks kept.
    {
        g_mock.reset();
        VmmRange r;
        CHECK(r.reserve(8 * kMockGran));
        CHECK(r.map_range(0, 2, [] { return (VmmChunk) 0; }));
        CHECK(r.mapped_count() == 2);
        const size_t prior_live = g_mock.live_fresh.size();
        CHECK(prior_live == 2);

        // Provide 2 donated chunks (501, 502), then allow 1 fresh chunk, then fail the next vmm_chunk_new().
        std::vector<VmmChunk> spare = {501, 502};
        std::vector<VmmChunk> returned;
        g_mock.new_calls = 0;
        g_mock.fail_new_after = 1;
        const bool ok = r.map_range_atomic(
            2, 7,
            [&]() -> VmmChunk {
                if (spare.empty()) return 0;
                VmmChunk h = spare.back();
                spare.pop_back();
                return h;
            },
            [&](VmmChunk h) { returned.push_back(h); });
        CHECK(!ok);
        CHECK(r.mapped_count() == 2);
        CHECK(r.mapped(0) && r.mapped(1));
        for (int64_t i = 2; i < 8; ++i) CHECK(!r.mapped(i));
        // Both donated chunks must be returned (not freed), and the 1 fresh chunk must be freed.
        CHECK(returned.size() == 2);
        CHECK(g_mock.live_fresh.size() == prior_live);
        for (VmmChunk h : g_mock.freed_handles) CHECK(h != 501 && h != 502);
    }

    // 2. Atomic rollback on map_one() failure for a donated chunk: failed chunk itself is returned via give_back.
    {
        g_mock.reset();
        VmmRange r;
        CHECK(r.reserve(6 * kMockGran));
        std::vector<VmmChunk> spare = {701, 702, 703};
        std::vector<VmmChunk> returned;
        g_mock.map_calls = 0;
        g_mock.fail_map_after = 1;   // first chunk maps, second chunk fails map_one
        const bool ok = r.map_range_atomic(
            0, 3,
            [&]() -> VmmChunk {
                if (spare.empty()) return 0;
                VmmChunk h = spare.back();
                spare.pop_back();
                return h;
            },
            [&](VmmChunk h) { returned.push_back(h); });
        CHECK(!ok);
        CHECK(r.mapped_count() == 0);
        CHECK(returned.size() == 2);   // chunk 0 (unmapped) + chunk 1 (failed map_one)
        CHECK(g_mock.freed_handles.empty());
    }

    // 3. Atomic rollback on set_access() failure on the SECOND run across a pre-mapped hole:
    //    both the first newly mapped run AND the second run must be rolled back; pre-mapped chunk stays mapped.
    {
        g_mock.reset();
        VmmRange r;
        CHECK(r.reserve(8 * kMockGran));
        CHECK(r.map_range(3, 4, [] { return (VmmChunk) 0; }));   // pre-mapped chunk at index 3
        CHECK(r.mapped_count() == 1 && r.mapped(3));

        g_mock.access_calls = 0;
        g_mock.fail_access_after = 1;   // first run [1, 3) set_access succeeds, second run [4, 6) set_access fails
        const bool ok = r.map_range(1, 6, [] { return (VmmChunk) 0; }, /*atomic=*/true);
        CHECK(!ok);
        CHECK(r.mapped_count() == 1 && r.mapped(3));
        CHECK(!r.mapped(1) && !r.mapped(2) && !r.mapped(4) && !r.mapped(5));
        CHECK(g_mock.live_fresh.size() == 1);
    }

    // 4. Non-atomic default map_range preserves partial commit behavior for existing callers.
    {
        g_mock.reset();
        VmmRange r;
        CHECK(r.reserve(6 * kMockGran));
        g_mock.new_calls = 0;
        g_mock.fail_new_after = 2;
        const bool ok = r.map_range(0, 4, [] { return (VmmChunk) 0; });
        CHECK(!ok);
        CHECK(r.mapped_count() == 2 && r.mapped(0) && r.mapped(1) && !r.mapped(2));
    }

    if (failed) {
        std::fprintf(stderr, "vmm_rollback_test: %d failed\n", failed);
        return 1;
    }
    std::printf("vmm_rollback_test: ok\n");
    return 0;
}
