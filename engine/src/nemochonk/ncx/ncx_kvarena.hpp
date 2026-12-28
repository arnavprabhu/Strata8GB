// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace ncx {

// Reserve a growth budget for elastic KV when NCX_ELASTIC_KV=1 so tier.d_pool does not consume
// all free VRAM down to ArchConfig::reserve_gib on constrained GPUs (e.g. 8 GB cards).
// Leaves at least min_pool_bytes for the expert pool and never reserves more than kv_reserved_bytes.
inline size_t elastic_kv_budget_bytes(size_t avail_after_reserve, size_t kv_reserved_bytes, size_t min_pool_bytes) {
    if (kv_reserved_bytes == 0 || avail_after_reserve <= min_pool_bytes) return 0;
    const size_t spare = avail_after_reserve - min_pool_bytes;
    constexpr size_t kMinTarget = (size_t)512 << 20;  // 512 MiB target floor for long-context KV growth
    const size_t target = std::min(kv_reserved_bytes, std::max(kMinTarget, avail_after_reserve / 4));
    return std::min(target, spare);
}

}  // namespace ncx

#if defined(STRATA_USE_HIP)
// AMD: the CUDA driver VMM API is not available. HIP builds use ncx_elastic_hip.hpp (ElasticBuf, NCX_ELASTIC_KV=1, self-tested: off where the chunks alias,
// i.e. TheRock 10.2 on Windows); this stub keeps the engine code that talks to a KvArena compiling and always reports "unavailable".
namespace ncx {
class KvArena {
public:
    using MemInfoFn = std::function<bool(size_t*, size_t*)>;
    bool init(int, size_t) { return false; }
    size_t granule() const { return 0; }
    void set_reserve_bytes(size_t) {}
    size_t reserve_bytes() const { return 0; }
    void set_mem_info_fn(MemInfoFn) {}
    void* add(size_t) { return nullptr; }
    bool ensure(size_t) { return true; }
    void shrink(size_t) {}
    void release() {}
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    size_t bytes_for(size_t) const { return 0; }
    size_t tokens_max() const { return 0; }
};
}  // namespace ncx
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <utility>
#include <vector>

#include "nc_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace ncx {

class KvArena {
public:
    using MemInfoFn = std::function<bool(size_t*, size_t*)>;

    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    void set_reserve_bytes(size_t bytes) { reserve_bytes_ = bytes; }
    size_t reserve_bytes() const { return reserve_bytes_; }
    void set_mem_info_fn(MemInfoFn fn) { mem_info_fn_ = std::move(fn); }

    // reserve VA for one tensor of max_tokens x bytes_per_token; returns the device pointer (nothing mapped yet) or null
    void* add(size_t bytes_per_token) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (!a.ok || gran_ == 0) return nullptr;
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }

    // map physical memory so that the first `tokens` rows of every tensor are backed; false when the GPU is out of memory
    // or headroom above reserve_bytes_ is insufficient (all newly allocated/mapped chunks are rolled back atomically)
    bool ensure(size_t tokens) {
        if (regions_.empty()) return true;
        if (gran_ == 0 || tokens > max_tokens_) return false;
        const size_t nreg = regions_.size();
        std::vector<size_t> need(nreg, 0);
        std::vector<size_t> target(nreg, 0);
        std::vector<size_t> old_mapped(nreg, 0);
        const size_t big_step = std::max<size_t>(gran_, (size_t)8 << 20);
        size_t total_delta = 0;
        size_t total_min_delta = 0;
        for (size_t i = 0; i < nreg; ++i) {
            const auto& r = regions_[i];
            old_mapped[i] = r.mapped;
            need[i] = round_up(tokens * r.bytes_per_token);
            if (need[i] > r.reserved) return false;
            if (need[i] <= r.mapped) {
                target[i] = r.mapped;
                continue;
            }
            total_min_delta += (need[i] - r.mapped);
            // grow in steps of at least 8 MiB (fewer driver calls), never past the reservation
            size_t t = std::min(r.reserved, std::max<size_t>(need[i], r.mapped + big_step));
            t = round_up(t);
            if (t > r.reserved) t = r.reserved;
            target[i] = t;
            total_delta += (target[i] - r.mapped);
        }
        if (total_delta == 0) return true;

        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (!a.ok) return false;

        size_t fb = 0, tb = 0;
        const bool mem_ok = mem_info_fn_ ? mem_info_fn_(&fb, &tb) : (cudaMemGetInfo(&fb, &tb) == cudaSuccess);
        if (!mem_ok || fb <= reserve_bytes_) return false;
        const size_t avail = fb - reserve_bytes_;
        if (total_delta > avail) {
            // Headroom is tight: fall back from 8 MiB steps to minimum granule-aligned steps (2 MiB).
            if (total_min_delta > avail) return false;
            total_delta = 0;
            for (size_t i = 0; i < nreg; ++i) {
                if (need[i] > regions_[i].mapped) {
                    target[i] = need[i];
                    total_delta += (target[i] - regions_[i].mapped);
                }
            }
            if (total_delta > avail) return false;
        }

        auto rollback = [&](size_t upto) {
            for (size_t p = upto; p-- > 0;) {
                auto& prev = regions_[p];
                while (prev.mapped > old_mapped[p] && !prev.chunks.empty()) {
                    const auto c = prev.chunks.back();
                    prev.chunks.pop_back();
                    a.unmap(prev.va + c.off, c.size);
                    a.release(c.h);
                    prev.mapped = c.off;
                }
                prev.mapped = old_mapped[p];
            }
        };

        for (size_t i = 0; i < nreg; ++i) {
            auto& r = regions_[i];
            if (target[i] <= r.mapped) continue;
            const size_t add = target[i] - r.mapped;
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h{};
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) {
                rollback(i);
                return false;
            }
            if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) {
                a.release(h);
                rollback(i);
                return false;
            }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) {
                a.unmap(r.va + r.mapped, add);
                a.release(h);
                rollback(i);
                return false;
            }
            r.chunks.push_back({h, r.mapped, add});
            r.mapped = target[i];
        }
        return true;
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows
    void shrink(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (!a.ok) return;
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                a.release(c.h);
                r.mapped = c.off;
            }
        }
    }

    // unmap and release all chunks and free all reserved virtual address ranges
    void release() {
        shrink(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.ok) {
            for (auto& r : regions_) {
                if (r.va != 0 && r.reserved > 0) a.free_va(r.va, r.reserved);
            }
        }
        regions_.clear();
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    // bytes the arena needs for `tokens` tokens (what ensure(tokens) would have mapped)
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    size_t reserve_bytes_ = (size_t)384 << 20;  // default 384 MiB (matches ArchConfig::reserve_gib = 0.375)
    MemInfoFn mem_info_fn_;
    std::vector<Region> regions_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP
