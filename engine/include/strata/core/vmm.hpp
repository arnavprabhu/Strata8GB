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
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Maps caller-owned chunk handles onto unmapped slots in [lo, hi) atomically without freeing handles on error.
    /// If map_one or set_access fails partway through, all newly mapped slots are unmapped and false is returned.
    bool map_range_atomic(int64_t lo, int64_t hi, const VmmChunk* chunks, std::size_t count);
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

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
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

inline bool VmmRange::map_range_atomic(int64_t lo, int64_t hi, const VmmChunk* handles, std::size_t count) {
    if (lo < 0 || hi < lo || hi > chunks()) return false;
    int64_t need = 0;
    for (int64_t i = lo; i < hi; ++i) {
        if (!mapped(i)) ++need;
    }
    if (need == 0) return true;
    if (handles == nullptr || count < static_cast<std::size_t>(need)) return false;
    for (int64_t i = 0; i < need; ++i) {
        if (handles[static_cast<std::size_t>(i)] == 0) return false;
    }
    std::vector<int64_t> newly_mapped;
    newly_mapped.reserve(static_cast<std::size_t>(need));
    auto rollback = [&] {
        for (auto it = newly_mapped.rbegin(); it != newly_mapped.rend(); ++it) {
            (void) unmap(*it);
        }
    };
    std::size_t idx = 0;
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
        if (!map_one(i, handles[idx++])) {
            rollback();
            return false;
        }
        newly_mapped.push_back(i);
        if (run < 0) run = i;
    }
    if (run >= 0 && !set_access(run, hi)) {
        rollback();
        return false;
    }
    return true;
}

}  // namespace strata::core
