#pragma once
// CUDA & ROCm 6+ HIP virtual memory (the elastic K/V & expert pool): an address range reserved once, whose physical memory
// is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks
// the expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls are
// reached through the runtime's entry-point query on CUDA (and hipMemMap on ROCm 6+ HIP), so nothing links libcuda directly.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    uint64_t mapped_bytes() const { return (uint64_t) mapped_count() * vmm_granularity(); }
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns. When `atomic` is false (default), false means out of memory and what
    /// was mapped stays mapped; when `atomic` is true, every chunk newly mapped during this call is unmapped and
    /// freed on failure.
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take, bool atomic = false);
    /// Atomic mapping with custom rollback for donated chunks: on failure, every chunk newly mapped during this call
    /// is unmapped; chunks returned by `take()` are passed to `give_back(h)`, while chunks allocated by
    /// `vmm_chunk_new()` are released with `vmm_chunk_free(h)`.
    template <class Take, class GiveBack>
    bool map_range_atomic(int64_t lo, int64_t hi, Take take, GiveBack give_back);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take, class GiveBack>
bool VmmRange::map_range_atomic(int64_t lo, int64_t hi, Take take, GiveBack give_back) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    struct Added {
        int64_t idx;
        bool from_take;
    };
    std::vector<Added> added;
    auto rollback = [&]() {
        for (auto it = added.rbegin(); it != added.rend(); ++it) {
            const VmmChunk h = unmap(it->idx);
            if (h != 0) {
                if (it->from_take) give_back(h);
                else vmm_chunk_free(h);
            }
        }
        added.clear();
    };
    int64_t run = -1;
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !set_access(run, i)) {
                rollback();
                return false;
            }
            run = -1;
            continue;
        }
        VmmChunk h = take();
        const bool from_take = (h != 0);
        if (!from_take) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) {
                if (from_take) give_back(h);
                else vmm_chunk_free(h);
            }
            rollback();
            return false;
        }
        added.push_back({i, from_take});
        if (run < 0) run = i;
    }
    if (run >= 0 && !set_access(run, hi)) {
        rollback();
        return false;
    }
    return true;
}

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take, bool atomic) {
    if (atomic) {
        return map_range_atomic(lo, hi, take, [](VmmChunk h) { vmm_chunk_free(h); });
    }
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core
