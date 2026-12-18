// q4_kv_elastic_test: CPU-only regression test for KvElastic VRAM reserve enforcement,
// VmmRange::map_range_atomic, multi-pool rollback, and ChunkPool vs driver chunk ownership.
// Compiles production q4_kv_elastic.cu against mock_cuda and a mock VmmRange low-level backend.
#include <cuda_runtime.h>

// Minimal CUDA runtime declarations needed by headers transitively included via q4_elastic.hpp -> q4_model.hpp.
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
enum cudaDeviceAttr { cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization = 3 };
struct cudaLaunchAttributeValue { int programmaticStreamSerializationAllowed = 0; };
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id = cudaLaunchAttributeProgrammaticStreamSerialization;
    cudaLaunchAttributeValue val{};
};
struct cudaLaunchConfig_t {
    dim3 gridDim{};
    dim3 blockDim{};
    size_t dynamicSmemBytes = 0;
    cudaStream_t stream = nullptr;
    cudaLaunchAttribute* attrs = nullptr;
    unsigned int numAttrs = 0;
};
enum cudaLimit { cudaLimitPersistingL2CacheSize = 6 };
enum cudaAccessProperty { cudaAccessPropertyNormal = 0, cudaAccessPropertyPersisting = 2 };
enum cudaStreamAttrID { cudaStreamAttributeAccessPolicyWindow = 1 };
struct cudaAccessPolicyWindow {
    void* base_ptr = nullptr;
    size_t num_bytes = 0;
    float hitRatio = 0.0f;
    cudaAccessProperty hitProp = cudaAccessPropertyNormal;
    cudaAccessProperty missProp = cudaAccessPropertyNormal;
};
struct cudaStreamAttrValue { cudaAccessPolicyWindow accessPolicyWindow{}; };
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr, int) { if (val) *val = 48 * 1024; return cudaSuccess; }
template <typename F> inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename... KA, typename... A> inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, void (*)(KA...), A...) { return cudaSuccess; }
inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return cudaSuccess; }

#include "strata/core/vmm.hpp"
#include "q4_kv_elastic.cu"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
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

void reset_mock_cuda(size_t free_bytes, size_t total_bytes = 16 * kGiB, cudaError_t err = cudaSuccess) {
    auto& c = strata_mock_cuda::counters();
    c.mem_free_bytes = free_bytes;
    c.mem_total_bytes = total_bytes;
    c.mem_get_info_err = err;
    c.mem_get_info_calls = 0;
    c.memset_calls = 0;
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

class FakeChunkPool : public strata::q4lite::ChunkPool {
public:
    static constexpr unsigned long long kHandleBase = 1000000ull;

    explicit FakeChunkPool(int64_t initial_chunks) {
        for (int64_t i = 0; i < initial_chunks; ++i) {
            available.push_back(kHandleBase + static_cast<unsigned long long>(i));
        }
    }

    uint64_t granularity() const override { return kGran; }

    bool take(int64_t n, std::vector<unsigned long long>& out) override {
        ++take_calls;
        if (n <= 0) return true;
        if (static_cast<size_t>(n) > available.size()) return false;
        for (int64_t i = 0; i < n; ++i) {
            const unsigned long long h = available.back();
            available.pop_back();
            taken.insert(h);
            out.push_back(h);
        }
        return true;
    }

    void give(const std::vector<unsigned long long>& chunks) override {
        ++give_calls;
        for (const unsigned long long h : chunks) {
            if (h < kHandleBase || taken.erase(h) == 0) {
                ++bad_give_calls;
            } else {
                returned.insert(h);
                available.push_back(h);
            }
        }
    }

    std::vector<unsigned long long> available;
    std::set<unsigned long long> taken;
    std::set<unsigned long long> returned;
    int take_calls = 0;
    int give_calls = 0;
    int bad_give_calls = 0;
};

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_bad; } } while (0)

// 1. Reserve enforcement when src_ == nullptr (--elastic kv mode)
void test_reserve_without_source() {
    fake_vmm().reset();
    // 2 pools, 1 chunk per 1024 cells (2048 B/cell -> 1024 cells = 2 MiB = 1 chunk)
    const std::vector<strata::q4lite::KvElastic::Pool> pools = {
        {2048, 8 * kGran, 0},
        {2048, 8 * kGran, 0},
    };
    strata::q4lite::KvElastic kv;
    std::string err;

    // Initial fit: free = 1 GiB + 2 chunks -> init(1024) needs 2 chunks -> succeeds
    reset_mock_cuda(1 * kGiB + 2 * kGran);
    CHECK(kv.init(pools, 1024, err));
    CHECK(kv.mapped_bytes() == 2 * kGran);
    CHECK(kv.cells_mapped() == 1024);

    // Default reserve (0 -> effective keep = 1 GiB): need 4 more chunks (total 6), free = 1 GiB + 3 chunks -> fail early without vmm_chunk_new
    const int new_before = fake_vmm().chunk_new_calls;
    reset_mock_cuda(1 * kGiB + 3 * kGran);
    CHECK(!kv.ensure(3072, err));
    CHECK(fake_vmm().chunk_new_calls == new_before);
    CHECK(kv.mapped_bytes() == 2 * kGran);
    CHECK(kv.cells_mapped() == 1024);

    // Custom reserve smaller than 1 GiB (640 MiB): effective keep is still 1 GiB
    kv.set_reserve_bytes(640 * kMiB);
    reset_mock_cuda(1 * kGiB + 3 * kGran);
    CHECK(!kv.ensure(3072, err));
    CHECK(fake_vmm().chunk_new_calls == new_before);

    // Custom reserve larger than 1 GiB (2 GiB): effective keep = 2 GiB
    kv.set_reserve_bytes(2 * kGiB);
    reset_mock_cuda(2 * kGiB + 3 * kGran);
    CHECK(!kv.ensure(3072, err));
    CHECK(fake_vmm().chunk_new_calls == new_before);

    // cudaMemGetInfo error fails early without vmm_chunk_new
    reset_mock_cuda(8 * kGiB, 16 * kGiB, cudaErrorUnknown);
    CHECK(!kv.ensure(3072, err));
    CHECK(fake_vmm().chunk_new_calls == new_before);

    // Free = 2 GiB + 4 chunks -> succeeds
    reset_mock_cuda(2 * kGiB + 4 * kGran);
    CHECK(kv.ensure(3072, err));
    CHECK(fake_vmm().chunk_new_calls == new_before + 4);
    CHECK(kv.mapped_bytes() == 6 * kGran);
    CHECK(kv.cells_mapped() == 3072);

    kv.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

// 2. Reserve enforcement when src_ != nullptr (--elastic on mode)
void test_reserve_with_source() {
    fake_vmm().reset();
    const std::vector<strata::q4lite::KvElastic::Pool> pools = {
        {2048, 8 * kGran, 0},
        {2048, 8 * kGran, 0},
    };
    strata::q4lite::KvElastic kv;
    kv.set_reserve_bytes(2 * kGiB);
    std::string err;

    reset_mock_cuda(3 * kGiB);
    CHECK(kv.init(pools, 1024, err));
    CHECK(kv.mapped_bytes() == 2 * kGran);

    FakeChunkPool src(10);
    kv.set_source(&src);

    // Free = 1.5 GiB (< 2 GiB reserve): 0 chunks from driver, all 2 chunks from src_
    const int new_before = fake_vmm().chunk_new_calls;
    reset_mock_cuda(1536 * kMiB);
    CHECK(kv.ensure(2048, err));
    CHECK(fake_vmm().chunk_new_calls == new_before);
    CHECK(src.take_calls == 1);
    CHECK(src.taken.size() == 2);
    CHECK(kv.mapped_bytes() == 4 * kGran);

    // Free = 2 GiB + 1 chunk: 1 chunk from driver, 3 chunks from src_ (need 4 chunks)
    reset_mock_cuda(2 * kGiB + 1 * kGran);
    CHECK(kv.ensure(4096, err));
    CHECK(fake_vmm().chunk_new_calls == new_before + 1);
    CHECK(src.take_calls == 2);
    CHECK(src.taken.size() == 5);
    CHECK(kv.mapped_bytes() == 8 * kGran);

    // Release pools cleanly: shrink_to_initial hands grown chunks to src_ (which includes the 1 driver chunk)
    kv.shrink_to_initial();
    kv.release();
    // All 5 borrowed chunks were returned to src_; the 2 initial driver chunks were freed on release()
    CHECK(src.taken.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

// 3. Multi-pool rollback on map_one failure when src_ == nullptr (driver-owned chunks)
void test_rollback_driver_only() {
    fake_vmm().reset();
    const std::vector<strata::q4lite::KvElastic::Pool> pools = {
        {2048, 8 * kGran, 64},   // extra > 0: triggers cudaMemset only on full success
        {2048, 8 * kGran, 64},
        {2048, 8 * kGran, 64},
    };
    strata::q4lite::KvElastic kv;
    std::string err;

    reset_mock_cuda(4 * kGiB);
    CHECK(kv.init(pools, 1024, err));
    CHECK(kv.mapped_bytes() == 6 * kGran);   // 1024*2048 + 64 = 2 chunks per pool
    const int memset_after_init = strata_mock_cuda::counters().memset_calls;
    CHECK(memset_after_init == 3);

    // Growing to 3072 cells needs 2 more chunks per pool = 6 chunks total.
    // Fail on the 4th map_one call (2nd chunk of pool 1, after pool 0 mapped 2 chunks and pool 1 mapped 1 chunk).
    fake_vmm().map_one_calls = 0;
    fake_vmm().fail_map_one_on = 4;
    const size_t live_before = fake_vmm().live_driver_chunks.size();
    CHECK(!kv.ensure(3072, err));

    // All pools rolled back to initial mapped count, no cudaMemset called, all 6 newly allocated driver chunks freed
    CHECK(kv.mapped_bytes() == 6 * kGran);
    CHECK(strata_mock_cuda::counters().memset_calls == memset_after_init);
    CHECK(fake_vmm().live_driver_chunks.size() == live_before);
    CHECK(fake_vmm().bad_free_calls == 0);

    // Retry without fault injection succeeds and runs cudaMemset for all 3 pools
    fake_vmm().fail_map_one_on = -1;
    CHECK(kv.ensure(3072, err));
    CHECK(kv.mapped_bytes() == 12 * kGran);
    CHECK(strata_mock_cuda::counters().memset_calls == memset_after_init + 3);

    kv.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

// 4. Multi-pool rollback on set_access failure when src_ != nullptr (all chunks borrowed from src_)
void test_rollback_source_only() {
    fake_vmm().reset();
    const std::vector<strata::q4lite::KvElastic::Pool> pools = {
        {2048, 8 * kGran, 64},
        {2048, 8 * kGran, 0},
        {2048, 8 * kGran, 64},
    };
    strata::q4lite::KvElastic kv;
    std::string err;

    reset_mock_cuda(4 * kGiB);
    CHECK(kv.init(pools, 1024, err));
    const uint64_t mapped_after_init = kv.mapped_bytes();
    CHECK(strata_mock_cuda::counters().memset_calls == 2);

    FakeChunkPool src(10);
    kv.set_source(&src);

    // Free VRAM <= keep: all 6 chunks come from src_.
    // Fail on the 3rd set_access call (pool 2, after pools 0 and 1 succeeded).
    reset_mock_cuda(512 * kMiB);
    fake_vmm().set_access_calls = 0;
    fake_vmm().fail_set_access_on = 3;
    const int free_before = fake_vmm().chunk_free_calls;
    CHECK(!kv.ensure(3072, err));

    // Rolled back cleanly: mapped_bytes unchanged, no cudaMemset, zero vmm_chunk_free calls, all 6 chunks returned via src_->give
    CHECK(kv.mapped_bytes() == mapped_after_init);
    CHECK(strata_mock_cuda::counters().memset_calls == 0);
    CHECK(fake_vmm().chunk_free_calls == free_before);
    CHECK(fake_vmm().bad_free_calls == 0);
    CHECK(src.give_calls == 1);
    CHECK(src.bad_give_calls == 0);
    CHECK(src.taken.empty());
    CHECK(src.returned.size() == 6);
    CHECK(src.available.size() == 10);

    kv.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

// 5. Multi-pool rollback on mixed driver + src_ chunks: driver slice freed, borrowed slice returned to src_->give
void test_rollback_mixed_ownership() {
    fake_vmm().reset();
    const std::vector<strata::q4lite::KvElastic::Pool> pools = {
        {2048, 8 * kGran, 0},
        {2048, 8 * kGran, 0},
    };
    strata::q4lite::KvElastic kv;
    std::string err;

    reset_mock_cuda(4 * kGiB);
    CHECK(kv.init(pools, 1024, err));
    CHECK(kv.mapped_bytes() == 2 * kGran);

    FakeChunkPool src(10);
    kv.set_source(&src);

    // Need 6 chunks total (3 per pool to grow from 1024 to 4096 cells).
    // Free = 1 GiB + 2 chunks -> 2 chunks from driver, 4 chunks from src_.
    // Fail map_one on 5th call (2nd chunk of pool 1, after pool 0 mapped 3 chunks).
    reset_mock_cuda(1 * kGiB + 2 * kGran);
    fake_vmm().map_one_calls = 0;
    fake_vmm().fail_map_one_on = 5;
    const size_t live_before = fake_vmm().live_driver_chunks.size();
    const int free_before = fake_vmm().chunk_free_calls;
    CHECK(!kv.ensure(4096, err));

    CHECK(kv.mapped_bytes() == 2 * kGran);
    // Exactly the 2 driver chunks were freed via vmm_chunk_free
    CHECK(fake_vmm().chunk_free_calls == free_before + 2);
    CHECK(fake_vmm().live_driver_chunks.size() == live_before);
    CHECK(fake_vmm().bad_free_calls == 0);
    // Exactly the 4 src_-borrowed chunks were returned via src_->give (no driver chunks passed to give!)
    CHECK(src.give_calls == 1);
    CHECK(src.bad_give_calls == 0);
    CHECK(src.taken.empty());
    CHECK(src.returned.size() == 4);
    CHECK(src.available.size() == 10);

    kv.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

// 6. VmmRange::map_range_atomic preserves pre-existing mapped slots on rollback across split runs
void test_vmm_map_range_atomic_preserves_existing() {
    fake_vmm().reset();
    strata::core::VmmRange r;
    CHECK(r.reserve(5 * kGran));
    const strata::core::VmmChunk existing = strata::core::vmm_chunk_new();
    CHECK(r.map_range_atomic(2, 3, &existing, 1));
    CHECK(r.mapped_count() == 1 && r.mapped(2));

    const strata::core::VmmChunk h[3] = {
        strata::core::vmm_chunk_new(),
        strata::core::vmm_chunk_new(),
        strata::core::vmm_chunk_new(),
    };
    // Map [1, 5) where slot 2 is already mapped: run1=[1,2), run2=[3,5). Fail set_access on run2 (2nd set_access call).
    fake_vmm().set_access_calls = 0;
    fake_vmm().fail_set_access_on = 2;
    const int free_before = fake_vmm().chunk_free_calls;
    CHECK(!r.map_range_atomic(1, 5, h, 3));
    // Slot 2 must still be mapped; slots 1, 3, 4 must be unmapped; none of h[0..2] freed
    CHECK(r.mapped_count() == 1 && !r.mapped(1) && r.mapped(2) && !r.mapped(3) && !r.mapped(4));
    CHECK(fake_vmm().chunk_free_calls == free_before);

    // Retry succeeds with the same handles
    fake_vmm().fail_set_access_on = -1;
    CHECK(r.map_range_atomic(1, 5, h, 3));
    CHECK(r.mapped_count() == 4 && r.mapped(1) && r.mapped(2) && r.mapped(3) && r.mapped(4));

    r.release();
    CHECK(fake_vmm().live_driver_chunks.empty());
    CHECK(fake_vmm().bad_free_calls == 0);
}

}  // namespace

int main() {
    test_reserve_without_source();
    test_reserve_with_source();
    test_rollback_driver_only();
    test_rollback_source_only();
    test_rollback_mixed_ownership();
    test_vmm_map_range_atomic_preserves_existing();
    std::printf("q4_kv_elastic_test: %s\n", g_bad ? "FAILED" : "ok");
    return g_bad ? 1 : 0;
}
