// ncx_kvarena_test: CPU-only regression test for ncx::KvArena VRAM headroom checks,
// 8 MiB -> 2 MiB granule step fallback, injectable UMA memory-info callback,
// atomic multi-region rollback across 24 regions on create/map/access failure,
// zero leaked handles/mappings, and ncx::elastic_kv_budget_bytes sizing.
#include "ncx_kvarena.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace {

constexpr size_t kMiB = (size_t)1 << 20;
constexpr size_t kGiB = (size_t)1 << 30;
constexpr size_t kGran = 2 * kMiB;
constexpr size_t kMaxTokens = 262144;

struct FakeDriverVmm {
    bool supported = true;
    size_t gran = kGran;
    CUdeviceptr next_va = 0x1000000000ull;
    CUmemGenericAllocationHandle next_handle = 1000;

    std::map<CUdeviceptr, size_t> live_vas;
    std::map<CUmemGenericAllocationHandle, size_t> live_handles;
    std::map<std::pair<CUdeviceptr, size_t>, CUmemGenericAllocationHandle> live_mappings;
    std::set<std::pair<CUdeviceptr, size_t>> live_access;

    int create_calls = 0;
    int release_calls = 0;
    int map_calls = 0;
    int unmap_calls = 0;
    int access_calls = 0;
    int bad_release_calls = 0;
    int bad_unmap_calls = 0;
    int bad_free_va_calls = 0;

    int fail_create_on = -1;
    int fail_map_on = -1;
    int fail_access_on = -1;

    void reset() {
        supported = true;
        gran = kGran;
        next_va = 0x1000000000ull;
        next_handle = 1000;
        live_vas.clear();
        live_handles.clear();
        live_mappings.clear();
        live_access.clear();
        create_calls = 0;
        release_calls = 0;
        map_calls = 0;
        unmap_calls = 0;
        access_calls = 0;
        bad_release_calls = 0;
        bad_unmap_calls = 0;
        bad_free_va_calls = 0;
        fail_create_on = -1;
        fail_map_on = -1;
        fail_access_on = -1;
    }

    size_t live_handle_bytes() const {
        size_t total = 0;
        for (const auto& kv : live_handles) total += kv.second;
        return total;
    }
};

FakeDriverVmm& drv() {
    static FakeDriverVmm s;
    return s;
}

void reset_mock_cuda(size_t free_bytes, size_t total_bytes = 8 * kGiB, cudaError_t err = cudaSuccess) {
    auto& c = strata_mock_cuda::counters();
    c.mem_free_bytes = free_bytes;
    c.mem_total_bytes = total_bytes;
    c.mem_get_info_err = err;
    c.mem_get_info_calls = 0;
}

}  // namespace

CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice /*dev*/) {
    if (attrib == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED && pi) {
        *pi = drv().supported ? 1 : 0;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* /*prop*/, CUmemAllocationGranularity_flags /*option*/) {
    if (!drv().supported || !granularity) return CUDA_ERROR_UNKNOWN;
    *granularity = drv().gran;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr /*addr*/, unsigned long long /*flags*/) {
    auto& s = drv();
    if (!s.supported || !ptr || size == 0) return CUDA_ERROR_UNKNOWN;
    const size_t align = alignment ? alignment : s.gran;
    const CUdeviceptr va = (s.next_va + align - 1) & ~(CUdeviceptr)(align - 1);
    s.next_va = va + size + align;
    s.live_vas[va] = size;
    *ptr = va;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    auto& s = drv();
    auto it = s.live_vas.find(ptr);
    if (it == s.live_vas.end() || it->second != size) {
        ++s.bad_free_va_calls;
        return CUDA_ERROR_UNKNOWN;
    }
    s.live_vas.erase(it);
    return CUDA_SUCCESS;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* /*prop*/, unsigned long long /*flags*/) {
    auto& s = drv();
    ++s.create_calls;
    if (!s.supported || !handle || size == 0) return CUDA_ERROR_UNKNOWN;
    if (s.fail_create_on == s.create_calls) return CUDA_ERROR_OUT_OF_MEMORY;
    const CUmemGenericAllocationHandle h = s.next_handle++;
    s.live_handles[h] = size;
    *handle = h;
    return CUDA_SUCCESS;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    auto& s = drv();
    ++s.release_calls;
    if (s.live_handles.erase(handle) == 0) {
        ++s.bad_release_calls;
        return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t /*offset*/, CUmemGenericAllocationHandle handle, unsigned long long /*flags*/) {
    auto& s = drv();
    ++s.map_calls;
    if (s.fail_map_on == s.map_calls) return CUDA_ERROR_OUT_OF_MEMORY;
    if (s.live_handles.count(handle) == 0) return CUDA_ERROR_UNKNOWN;
    const auto key = std::make_pair(ptr, size);
    if (s.live_mappings.count(key) != 0) return CUDA_ERROR_UNKNOWN;
    s.live_mappings[key] = handle;
    return CUDA_SUCCESS;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    auto& s = drv();
    ++s.unmap_calls;
    const auto key = std::make_pair(ptr, size);
    if (s.live_mappings.erase(key) == 0) {
        ++s.bad_unmap_calls;
        return CUDA_ERROR_UNKNOWN;
    }
    s.live_access.erase(key);
    return CUDA_SUCCESS;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* /*desc*/, size_t /*count*/) {
    auto& s = drv();
    ++s.access_calls;
    if (s.fail_access_on == s.access_calls) return CUDA_ERROR_OUT_OF_MEMORY;
    const auto key = std::make_pair(ptr, size);
    if (s.live_mappings.count(key) == 0) return CUDA_ERROR_UNKNOWN;
    s.live_access.insert(key);
    return CUDA_SUCCESS;
}

namespace {

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_bad; } } while (0)

// Build the exact 24-region NemoChonk DSA layout: 8 layers x (K 512B, V 512B, idx K 256B) = 10 KiB/tok
bool init_24_regions(ncx::KvArena& arena, size_t max_tokens = kMaxTokens) {
    if (!arena.init(0, max_tokens)) return false;
    for (int layer = 0; layer < 8; ++layer) {
        if (!arena.add(512)) return false;
        if (!arena.add(512)) return false;
        if (!arena.add(256)) return false;
    }
    return true;
}

// 1. Reserve refusal before any cuMemCreate call
void test_reserve_refusal() {
    drv().reset();
    ncx::KvArena arena;
    CHECK(init_24_regions(arena));
    CHECK(arena.reserve_bytes() == 384 * kMiB);
    // 24 regions x 2 MiB minimum = 48 MiB needed for 1 token; 24 x 8 MiB = 192 MiB preferred.

    // Free == reserve (0 headroom) -> refuse without calling cuMemCreate
    reset_mock_cuda(384 * kMiB);
    CHECK(!arena.ensure(1));
    CHECK(drv().create_calls == 0);
    CHECK(arena.mapped_bytes() == 0);
    CHECK(drv().live_handles.empty());

    // Free == reserve + 40 MiB (< 48 MiB minimum) -> refuse without calling cuMemCreate
    reset_mock_cuda(384 * kMiB + 40 * kMiB);
    CHECK(!arena.ensure(1));
    CHECK(drv().create_calls == 0);
    CHECK(arena.mapped_bytes() == 0);

    // Custom reserve (512 MiB): free = 512 MiB + 46 MiB (< 48 MiB) -> refuse
    arena.set_reserve_bytes(512 * kMiB);
    reset_mock_cuda(512 * kMiB + 46 * kMiB);
    CHECK(!arena.ensure(1));
    CHECK(drv().create_calls == 0);

    // cudaMemGetInfo error -> refuse without calling cuMemCreate
    reset_mock_cuda(4 * kGiB, 8 * kGiB, cudaErrorUnknown);
    CHECK(!arena.ensure(1));
    CHECK(drv().create_calls == 0);

    // Exceeding max_tokens -> refuse without calling cuMemCreate
    reset_mock_cuda(4 * kGiB);
    CHECK(!arena.ensure(kMaxTokens + 1));
    CHECK(drv().create_calls == 0);

    arena.release();
    CHECK(drv().live_handles.empty());
    CHECK(drv().live_mappings.empty());
    CHECK(drv().live_vas.empty());
    CHECK(drv().bad_release_calls == 0);
    CHECK(drv().bad_unmap_calls == 0);
    CHECK(drv().bad_free_va_calls == 0);
}

// 2. 8 MiB step when headroom is ample vs 2 MiB granule step fallback when headroom is tight
void test_step_fallback() {
    drv().reset();
    // Case A: ample headroom -> 8 MiB step (24 * 8 MiB = 192 MiB)
    {
        ncx::KvArena arena;
        CHECK(init_24_regions(arena));
        reset_mock_cuda(384 * kMiB + 256 * kMiB);
        CHECK(arena.ensure(1));
        CHECK(arena.mapped_bytes() == 24 * 8 * kMiB);
        CHECK(drv().live_handle_bytes() == 24 * 8 * kMiB);
        arena.release();
        CHECK(drv().live_handles.empty());
        CHECK(drv().live_vas.empty());
    }

    // Case B: tight headroom (64 MiB above 384 MiB reserve: < 192 MiB, >= 48 MiB) -> falls back to 2 MiB steps
    {
        ncx::KvArena arena;
        CHECK(init_24_regions(arena));
        reset_mock_cuda(384 * kMiB + 64 * kMiB);
        CHECK(arena.ensure(1));
        CHECK(arena.mapped_bytes() == 24 * 2 * kMiB);
        CHECK(drv().live_handle_bytes() == 24 * 2 * kMiB);

        // Grow to 4097 tokens: K & V (16 regions) need 4 MiB (+2 MiB each = 32 MiB), idx K (8 regions) still fit in 2 MiB (+0).
        // With 40 MiB headroom (< 16 * 8 MiB = 128 MiB, >= 32 MiB), falls back to 2 MiB steps on the 16 K/V regions.
        reset_mock_cuda(384 * kMiB + 40 * kMiB);
        CHECK(arena.ensure(4097));
        CHECK(arena.mapped_bytes() == (16 * 4 + 8 * 2) * kMiB);
        CHECK(drv().live_handle_bytes() == arena.mapped_bytes());

        // Exact fit check: grow to 8193 tokens -> K & V need 6 MiB (+2 MiB x 16 = 32 MiB), idx K needs 4 MiB (+2 MiB x 8 = 16 MiB) => 48 MiB delta.
        reset_mock_cuda(384 * kMiB + 48 * kMiB);
        CHECK(arena.ensure(8193));
        CHECK(arena.mapped_bytes() == (16 * 6 + 8 * 4) * kMiB);
        CHECK(drv().live_handle_bytes() == arena.mapped_bytes());

        arena.release();
        CHECK(drv().live_handles.empty());
        CHECK(drv().live_mappings.empty());
        CHECK(drv().live_vas.empty());
        CHECK(drv().bad_release_calls == 0);
        CHECK(drv().bad_unmap_calls == 0);
        CHECK(drv().bad_free_va_calls == 0);
    }
}

// 3. Injectable mem_info_fn for UMA GPUs (GB10 reclaimable page cache)
void test_uma_mem_info_callback() {
    drv().reset();
    ncx::KvArena arena;
    CHECK(init_24_regions(arena));

    // Raw cudaMemGetInfo reports tiny MemFree (100 MiB < 384 MiB reserve) due to page cache,
    // while injected UMA callback reports 4 GiB MemAvailable.
    reset_mock_cuda(100 * kMiB, 122 * kGiB);
    int cb_calls = 0;
    arena.set_mem_info_fn([&](size_t* fb, size_t* tb) -> bool {
        ++cb_calls;
        *fb = 4 * kGiB;
        *tb = 122 * kGiB;
        return true;
    });
    CHECK(arena.ensure(1));
    CHECK(cb_calls == 1);
    CHECK(strata_mock_cuda::counters().mem_get_info_calls == 0);
    CHECK(arena.mapped_bytes() == 24 * 8 * kMiB);

    // Callback failure refuses cleanly without creating chunks
    const int creates_before = drv().create_calls;
    arena.set_mem_info_fn([](size_t*, size_t*) -> bool { return false; });
    CHECK(!arena.ensure(32768));
    CHECK(drv().create_calls == creates_before);

    arena.release();
    CHECK(drv().live_handles.empty());
    CHECK(drv().live_vas.empty());
}

// 4. Atomic multi-region rollback across 24 regions on create, map, and access failures
void test_atomic_rollback_24_regions() {
    drv().reset();
    ncx::KvArena arena;
    CHECK(init_24_regions(arena));

    // Seed initial 4096 tokens using 2 MiB steps (24 live handles, 48 MiB mapped)
    reset_mock_cuda(384 * kMiB + 48 * kMiB);
    CHECK(arena.ensure(4096));
    CHECK(arena.mapped_bytes() == 48 * kMiB);
    CHECK(drv().live_handles.size() == 24);
    const auto baseline_handles = drv().live_handles;
    const auto baseline_mappings = drv().live_mappings;

    // Now grow to 16385 tokens (needs new chunks on all 24 regions) with ample free VRAM
    reset_mock_cuda(4 * kGiB);

    // 4a. Fail cuMemCreate on region 15 (16th call)
    drv().create_calls = 0;
    drv().fail_create_on = 16;
    CHECK(!arena.ensure(16385));
    CHECK(arena.mapped_bytes() == 48 * kMiB);
    CHECK(drv().live_handles == baseline_handles);
    CHECK(drv().live_mappings == baseline_mappings);
    CHECK(drv().bad_release_calls == 0);
    CHECK(drv().bad_unmap_calls == 0);
    drv().fail_create_on = -1;

    // 4b. Fail cuMemMap on region 12 (13th call)
    drv().map_calls = 0;
    drv().fail_map_on = 13;
    CHECK(!arena.ensure(16385));
    CHECK(arena.mapped_bytes() == 48 * kMiB);
    CHECK(drv().live_handles == baseline_handles);
    CHECK(drv().live_mappings == baseline_mappings);
    CHECK(drv().bad_release_calls == 0);
    CHECK(drv().bad_unmap_calls == 0);
    drv().fail_map_on = -1;

    // 4c. Fail cuMemSetAccess on region 23 (24th and final region)
    drv().access_calls = 0;
    drv().fail_access_on = 24;
    CHECK(!arena.ensure(16385));
    CHECK(arena.mapped_bytes() == 48 * kMiB);
    CHECK(drv().live_handles == baseline_handles);
    CHECK(drv().live_mappings == baseline_mappings);
    CHECK(drv().bad_release_calls == 0);
    CHECK(drv().bad_unmap_calls == 0);
    drv().fail_access_on = -1;

    // Retry without fault injection succeeds cleanly
    CHECK(arena.ensure(16385));
    CHECK(arena.mapped_bytes() > 48 * kMiB);
    CHECK(drv().live_handles.size() == 48);
    CHECK(drv().live_handle_bytes() == arena.mapped_bytes());

    // shrink(0) returns all physical chunks with zero leaks
    arena.shrink(0);
    CHECK(arena.mapped_bytes() == 0);
    CHECK(drv().live_handles.empty());
    CHECK(drv().live_mappings.empty());
    CHECK(drv().bad_release_calls == 0);
    CHECK(drv().bad_unmap_calls == 0);

    arena.release();
    CHECK(drv().live_vas.empty());
    CHECK(drv().bad_free_va_calls == 0);
}

// 5. Elastic KV growth budget helper (for Engine::setup_experts)
void test_elastic_kv_budget() {
    const size_t min_pool = 24 * 3264 * 1024;  // ~76.5 MiB minimum for 24 expert slots

    // Non-elastic (kv_reserved == 0) -> 0 (default runs untouched)
    CHECK(ncx::elastic_kv_budget_bytes(2 * kGiB, 0, min_pool) == 0);

    // 8 GB GPU with 1.8 GiB available after reserve and 2.5 GiB reserved (256K ctx):
    // reserves 512 MiB floor for elastic KV, leaving ~1.3 GiB for tier.d_pool
    CHECK(ncx::elastic_kv_budget_bytes(1843 * kMiB, 2560 * kMiB, min_pool) == 512 * kMiB);

    // Small context (8K ctx -> 80 MiB reserved): never over-reserves beyond kv_reserved
    CHECK(ncx::elastic_kv_budget_bytes(1843 * kMiB, 80 * kMiB, min_pool) == 80 * kMiB);

    // 16 GB GPU (8 GiB avail, 2.5 GiB reserved): 8 GiB / 4 = 2 GiB
    CHECK(ncx::elastic_kv_budget_bytes(8 * kGiB, 2560 * kMiB, min_pool) == 2 * kGiB);

    // Very tight VRAM: never starves min_pool
    CHECK(ncx::elastic_kv_budget_bytes(min_pool + 64 * kMiB, 2560 * kMiB, min_pool) == 64 * kMiB);
    CHECK(ncx::elastic_kv_budget_bytes(min_pool, 2560 * kMiB, min_pool) == 0);
}

}  // namespace

int main() {
    test_reserve_refusal();
    test_step_fallback();
    test_uma_mem_info_callback();
    test_atomic_rollback_24_regions();
    test_elastic_kv_budget();
    std::printf("ncx_kvarena_test: %s\n", g_bad ? "FAILED" : "ok");
    return g_bad ? 1 : 0;
}
