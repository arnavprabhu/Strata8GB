// CPU-verifiable regression test for FileExpertSource exchange staging alias invalidation and soft_in_ bounds guards.
// Links production src/core/expert_source.cpp against tests/core/mock_cuda/cuda_runtime.h (no GPU required).
//
// Scenarios:
//   1. Growing xstage_ via reserve_exchanges after soft_commit_exchanges + commit_exchanges invalidates xstage_dev_
//      so the next soft_commit_exchanges re-queries cudaHostGetDevicePointer and device_alias returns the new buffer.
//   2. Reopening FileExpertSource on a larger blob count while exchanges are soft-committed clears soft_in_ and
//      xstage_dev_, preventing out-of-bounds soft_in_ indexing and stale device aliases.
//   3. Falling back to unpinned std::malloc during reserve_exchanges growth clears xstage_dev_ and xstage_pinned_,
//      so soft_commit_exchanges returns false and device_alias never returns a stale pointer.
//   4. Two-phase commit_flip clears soft_in_ entries so device_alias transitions to the resident complement pointer.

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

// Minimal host-only ExpertCache stubs sufficient for FileExpertSource::pin_cache_complement.
namespace strata::core {

ExpertCache::~ExpertCache() { close(); }

void ExpertCache::close() {
    std::free(base_);
    base_ = nullptr;
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    residency_.clear();
}

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string&) {
    close();
    base_ = static_cast<uint8_t*>(std::malloc(1));
    if (base_ == nullptr) return false;
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
    residency_.assign(static_cast<size_t>(n_layers * n_expert), kNotResident);
    return true;
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return kNotResident;
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_expert_) + static_cast<size_t>(expert);
    if (residency_[idx] != kNotResident) return residency_[idx];
    if (next_free_ >= slots_) return kNotResident;
    const int32_t s = static_cast<int32_t>(next_free_++);
    residency_[idx] = s;
    ++fills_;
    return s;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return kNotResident;
    return residency_[static_cast<size_t>(layer) * static_cast<size_t>(n_expert_) + static_cast<size_t>(expert)];
}

}  // namespace strata::core

namespace {

namespace fs = std::filesystem;
using namespace strata::core;
using namespace strata::kernels::cpu;

int g_checks = 0;

void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stderr, "  ok: %s\n", label);
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / (std::string("strata-xstage-alias-") + tag + "-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void create_canonical_pack(const fs::path& dir, int64_t n_layers, int64_t n_expert) {
    const uint64_t total = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_expert) * static_cast<uint64_t>(BLOB);
    std::ofstream out(dir / "experts.bin", std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(out), "create synthetic experts.bin");
    if (total > 0) {
        out.seekp(static_cast<std::streamoff>(total - 1));
        out.put('\0');
    }
    check(static_cast<bool>(out), "size synthetic experts.bin");
}

void open_source_with_pinned_complement(FileExpertSource& src, ExpertCache& cache, const fs::path& dir,
                                        int64_t n_layers, int64_t n_expert, const std::vector<int>& gpu_experts) {
    std::string err;
    check(expert_layout_load(dir.string(), n_layers, n_expert, err), "expert_layout_load");
    check(src.open(dir.string(), n_layers, n_expert, err), "FileExpertSource::open");
    check(cache.open(static_cast<int64_t>(gpu_experts.size()), n_layers, n_expert, BLOB, err), "ExpertCache::open");
    for (int e : gpu_experts) {
        check(cache.admit(0, e) >= 0, "ExpertCache::admit");
    }
    check(src.pin_cache_complement(cache, err, /*pin=*/true, {}, /*lend_from_slot=*/-1, /*headroom_bytes=*/0),
          "FileExpertSource::pin_cache_complement");
    check(src.complement_pinned(), "complement is pinned");
}

// Scenario 1: Growing xstage_ via reserve_exchanges after soft_commit_exchanges + commit_exchanges.
void test_reserve_growth_invalidates_device_alias() {
    std::fprintf(stderr, "[scenario 1] reserve_exchanges growth invalidates xstage_dev_\n");
    TempDir dir("grow");
    create_canonical_pack(dir.path, 1, 5);

    FileExpertSource src;
    ExpertCache cache;
    open_source_with_pinned_complement(src, cache, dir.path, 1, 5, {2, 3});

    std::string err;
    check(src.reserve_exchanges(1, err), "initial reserve_exchanges(1)");
    check(src.exchange_pinned(), "initial xstage_ is pinned");

    // Stage and soft-commit on initial buffer (q=0).
    uint8_t* buf0 = src.exchange_buffer(0);
    check(buf0 != nullptr, "initial exchange_buffer(0) non-null");
    std::memset(buf0, 0x22, static_cast<size_t>(BLOB));
    check(src.stage_exchange(0, /*in=*/0, /*out=*/2, /*q=*/0), "stage initial exchange (0 -> 2)");

    const int calls_before_first = strata_mock_cuda::counters().host_get_device_ptr_calls;
    check(src.soft_commit_exchanges(), "first soft_commit_exchanges succeeds");
    check(strata_mock_cuda::counters().host_get_device_ptr_calls == calls_before_first + 1,
          "first soft_commit_exchanges queries cudaHostGetDevicePointer");
    check(src.pinned(0, 2), "soft-committed expert 2 reports pinned");
    check(src.device_alias(0, 2) == buf0, "device_alias(0, 2) points to initial exchange_buffer(0)");
    check(src.commit_exchanges() == 1, "commit_exchanges applies initial swap");

    // Grow xstage_ from 1 to 2 buffers: must invalidate cached xstage_dev_.
    check(src.reserve_exchanges(2, err), "grow reserve_exchanges(2)");
    check(src.exchange_pinned(), "grown xstage_ is pinned");
    uint8_t* grown_buf1 = src.exchange_buffer(1);
    check(grown_buf1 != nullptr, "grown exchange_buffer(1) non-null");
    std::memset(grown_buf1, 0x33, static_cast<size_t>(BLOB));

    check(src.stage_exchange(0, /*in=*/1, /*out=*/3, /*q=*/1), "stage exchange on grown buffer (1 -> 3, q=1)");
    const int calls_before_second = strata_mock_cuda::counters().host_get_device_ptr_calls;
    check(src.soft_commit_exchanges(), "second soft_commit_exchanges succeeds after growth");
    check(strata_mock_cuda::counters().host_get_device_ptr_calls == calls_before_second + 1,
          "second soft_commit_exchanges re-queries cudaHostGetDevicePointer for grown xstage_");
    check(src.pinned(0, 3), "soft-committed expert 3 reports pinned");
    check(src.device_alias(0, 3) == grown_buf1,
          "device_alias(0, 3) matches grown exchange_buffer(1) (not stale pre-growth pointer)");

    // Also verify two-phase commit_flip clears soft_in_[3] so device_alias transitions to resident complement.
    src.unpublish_staged_evictions();
    src.commit_copies();
    check(src.commit_flip() == 1, "commit_flip applies staged exchange");
    const uint8_t* alias_after_flip = src.device_alias(0, 3);
    check(alias_after_flip != nullptr && alias_after_flip != grown_buf1,
          "after commit_flip, device_alias(0, 3) resolves to resident complement instead of nullptr or xstage");
    check(alias_after_flip == src.resident_blob(0, 3),
          "after commit_flip, device_alias(0, 3) matches resident_blob(0, 3)");

    src.close();
}

// Scenario 2: Reopening FileExpertSource on a larger blob count while exchanges are still soft-committed.
void test_reopen_larger_model_clears_soft_commit_state() {
    std::fprintf(stderr, "[scenario 2] reopen on larger blob count clears soft_in_ and xstage_dev_\n");
    TempDir dir_small("small");
    TempDir dir_large("large");
    create_canonical_pack(dir_small.path, 1, 4);
    create_canonical_pack(dir_large.path, 1, 6);

    FileExpertSource src;
    ExpertCache cache_small;
    open_source_with_pinned_complement(src, cache_small, dir_small.path, 1, 4, {2});

    std::string err;
    check(src.reserve_exchanges(1, err), "small model reserve_exchanges(1)");
    check(src.stage_exchange(0, /*in=*/0, /*out=*/2, /*q=*/0), "small model stage_exchange(0 -> 2)");
    check(src.soft_commit_exchanges(), "small model soft_commit_exchanges succeeds");
    check(src.pinned(0, 2) && src.device_alias(0, 2) == src.exchange_buffer(0),
          "small model soft-committed alias is active");

    // Reopen directly (open() calls close()) while expert 2 is still soft-committed, with more experts (6 > 4).
    ExpertCache cache_large;
    open_source_with_pinned_complement(src, cache_large, dir_large.path, 1, 6, {2, 5});

    // Expert 2 is GPU-only in the reopened model and must NOT inherit stale soft_in_[2] = 0 from the closed model.
    check(!src.pinned(0, 2), "reopened model does not inherit stale soft_in_ for expert 2");
    check(src.device_alias(0, 2) == nullptr, "reopened model device_alias(0, 2) is nullptr");
    // Indexing experts beyond the previous model's blob count (4 -> 6) must be in-bounds and safe.
    check(!src.pinned(0, 5), "reopened model pinned(0, 5) is safe and false");
    check(src.device_alias(0, 5) == nullptr, "reopened model device_alias(0, 5) is safe and nullptr");
    check(src.pinned(0, 4), "reopened model resident expert 4 is pinned");
    check(src.device_alias(0, 4) == src.resident_blob(0, 4), "reopened model device_alias(0, 4) is resident");

    // Soft-committing expert 5 (index 5 >= previous blobs_ == 4) must resize soft_in_ and re-query xstage_dev_.
    check(src.reserve_exchanges(1, err), "large model reserve_exchanges(1)");
    uint8_t* large_buf = src.exchange_buffer(0);
    check(large_buf != nullptr, "large model exchange_buffer(0) non-null");
    check(src.stage_exchange(0, /*in=*/4, /*out=*/5, /*q=*/0), "large model stage_exchange(4 -> 5)");
    const int calls_before = strata_mock_cuda::counters().host_get_device_ptr_calls;
    check(src.soft_commit_exchanges(), "large model soft_commit_exchanges succeeds for expert 5");
    check(strata_mock_cuda::counters().host_get_device_ptr_calls == calls_before + 1,
          "large model soft_commit_exchanges queries cudaHostGetDevicePointer for new xstage_");
    check(src.pinned(0, 5), "large model soft-committed expert 5 reports pinned");
    check(src.device_alias(0, 5) == large_buf, "large model device_alias(0, 5) matches new exchange_buffer(0)");

    src.close();
}

// Scenario 3: Falling back to unpinned std::malloc (or overflow) during reserve_exchanges growth.
void test_reserve_growth_malloc_fallback_and_overflow() {
    std::fprintf(stderr, "[scenario 3] reserve_exchanges malloc fallback and overflow clear xstage_dev_\n");
    TempDir dir("fallback");
    create_canonical_pack(dir.path, 1, 5);

    FileExpertSource src;
    ExpertCache cache;
    open_source_with_pinned_complement(src, cache, dir.path, 1, 5, {2, 3});

    std::string err;
    check(src.reserve_exchanges(1, err), "initial reserve_exchanges(1)");
    check(src.stage_exchange(0, /*in=*/0, /*out=*/2, /*q=*/0), "stage initial exchange");
    check(src.soft_commit_exchanges(), "initial soft_commit_exchanges populates xstage_dev_");
    check(src.commit_exchanges() == 1, "commit initial exchange");

    // Force the next cudaHostAlloc inside reserve_exchanges(2) to fail so it falls back to std::malloc.
    auto& c = strata_mock_cuda::counters();
    c.fail_host_alloc_on = c.host_alloc_calls + 1;
    check(src.reserve_exchanges(2, err), "reserve_exchanges(2) succeeds via std::malloc fallback");
    c.fail_host_alloc_on = -1;
    check(!src.exchange_pinned(), "fallback xstage_ is not pinned");
    check(src.exchange_capacity() == 2, "fallback exchange_capacity is 2");
    check(src.exchange_buffer(1) != nullptr, "fallback exchange_buffer(1) non-null");

    check(src.stage_exchange(0, /*in=*/1, /*out=*/3, /*q=*/1), "stage exchange on unpinned fallback buffer");
    check(!src.soft_commit_exchanges(), "soft_commit_exchanges refuses unpinned fallback buffer");
    check(!src.pinned(0, 3), "expert 3 not pinned without soft-commit");
    check(src.device_alias(0, 3) == nullptr, "device_alias(0, 3) is nullptr after unpinned fallback");
    check(src.commit_exchanges() == 1, "commit_exchanges still works on unpinned fallback buffer");

    // Overflow during reserve_exchanges after freeing old buffer must leave capacity/pinned/buffer cleanly reset.
    err.clear();
    check(!src.reserve_exchanges(std::numeric_limits<int64_t>::max(), err),
          "reserve_exchanges rejects overflowing capacity");
    check(!err.empty(), "overflow reports an error");
    check(src.exchange_capacity() == 0 && !src.exchange_pinned() && src.exchange_buffer(0) == nullptr,
          "overflow leaves xstage_ state cleanly reset");

    src.close();
}

}  // namespace

int main() {
    test_reserve_growth_invalidates_device_alias();
    test_reopen_larger_model_clears_soft_commit_state();
    test_reserve_growth_malloc_fallback_and_overflow();

    check(strata_mock_cuda::counters().live_host_allocs.empty(), "zero leaked mock cudaHostAlloc buffers");
    check(strata_mock_cuda::counters().live_registered.empty(), "zero leaked mock cudaHostRegister buffers");
    std::fprintf(stderr, "PASS: file_expert_source_exchange_alias_test (%d checks)\n", g_checks);
    return 0;
}
