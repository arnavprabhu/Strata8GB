// ncx_pp_guard.hpp - host-testable compact prefill eligibility, RAII scratch-flag cleanup,
// grouped-dispatch guard decisions, and offset-sorted parallel SSD read helper.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ncx {

// Eligibility gate for NCX_PP_COMPACT=1 in Engine::pp_begin.
// Compact prefill requires the CUDA INT8 grouped path (grouped_prefill && grouped_i8 > 0)
// and is incompatible with HIP, Blackwell block-scaled MXFP4 experts (bw_experts), and sm_70/75 f16tc.
inline bool compact_prefill_allowed(bool env_compact, bool grouped_prefill, int grouped_i8,
                                    bool bw_experts, bool f16tc, bool is_hip) {
    return !is_hip && env_compact && grouped_prefill && grouped_i8 > 0 && !bw_experts && !f16tc;
}

// RAII scope guard for Engine::pp_begin's temporary allocation flags.
// Ensures every return path (early return or normal exit) clears pp_alloc_compact and pp_alloc_alias.
struct PpAllocFlagGuard {
    int& alloc_compact;
    bool& alloc_alias;
    PpAllocFlagGuard(int& compact_ref, bool& alias_ref, int grp_cap, bool want_alias)
        : alloc_compact(compact_ref), alloc_alias(alias_ref) {
        alloc_compact = grp_cap;
        alloc_alias = want_alias;
    }
    ~PpAllocFlagGuard() {
        alloc_compact = 0;
        alloc_alias = false;
    }
    PpAllocFlagGuard(const PpAllocFlagGuard&) = delete;
    PpAllocFlagGuard& operator=(const PpAllocFlagGuard&) = delete;
};

enum class GroupedDispatchAction : int {
    FallbackPerPair = 0,  // return false from launch_expert_pairs_grouped
    RunGroupedI8 = 1,     // run CUDA INT8 grouped path (supports sc.compact)
    RunGroupedOther = 2,  // run BW / TF32 / HIP WMMA grouped path (requires !sc.compact and sc.a != nullptr)
    AbortUnsafe = 3,      // sc.compact is true at T >= min_T but the compact i8 path cannot run
};

// Pure decision model matching launch_expert_pairs_grouped in ncx_expert_grouped.inc.
// Prefill tail chunks with T < min_T (e.g. 8 < T < 32) allow per-pair fallback because
// 31 * 10 = 310 stays below the minimum pp_grp_cap of 512.
inline GroupedDispatchAction grouped_dispatch_decision(bool grouped_on, int cur_T, int min_T, int np,
                                                       int expert_mode, bool compact, bool is_hip,
                                                       int grouped_i8, bool bw_on, bool has_a,
                                                       bool has_aq_as, bool scratch_alloc_ok) {
    if (cur_T < min_T || np < 1 || expert_mode != 0) {
        return GroupedDispatchAction::FallbackPerPair;
    }
    if (np > (1 << 20)) {
        return compact ? GroupedDispatchAction::AbortUnsafe : GroupedDispatchAction::FallbackPerPair;
    }
    if (is_hip) {
        if (compact) return GroupedDispatchAction::AbortUnsafe;
        if (!grouped_on || !has_a) return GroupedDispatchAction::FallbackPerPair;
        return scratch_alloc_ok ? GroupedDispatchAction::RunGroupedOther
                                : GroupedDispatchAction::FallbackPerPair;
    }
    const bool bw = bw_on && has_aq_as;
    const bool can_i8 = grouped_on && !bw && grouped_i8 > 0 && has_aq_as;
    if (compact) {
        if (!can_i8 || !scratch_alloc_ok) return GroupedDispatchAction::AbortUnsafe;
        return GroupedDispatchAction::RunGroupedI8;
    }
    if (!grouped_on || (!can_i8 && !has_a)) {
        return GroupedDispatchAction::FallbackPerPair;
    }
    if (!scratch_alloc_ok) {
        return GroupedDispatchAction::FallbackPerPair;
    }
    return can_i8 ? GroupedDispatchAction::RunGroupedI8 : GroupedDispatchAction::RunGroupedOther;
}

struct SsdReadJob {
    int id = 0;
    uint64_t off = 0;
    uint32_t bytes = 0;
    int stage_slot = 0;
};

// Offset-sorted parallel wave reader matching NCX_SSD_PAR in ncx_main.cu.
// Invokes `read_fn(dst, off, bytes)` concurrently across `n_threads` workers in waves of `nstage`
// and calls `on_wave_item(job, stage_ptr)` sequentially after each wave completes.
template <typename ReadFn, typename WaveCb>
inline bool run_ssd_par_waves(std::vector<SsdReadJob> items, bool sort_by_offset, int n_threads,
                              int nstage, size_t slot_bytes, uint8_t* h_stage,
                              ReadFn&& read_fn, WaveCb&& on_wave_item) {
    if (items.empty()) return true;
    if (n_threads < 1) n_threads = 1;
    if (nstage < 1) nstage = 1;
    if (sort_by_offset && items.size() > 1) {
        std::sort(items.begin(), items.end(),
                  [](const SsdReadJob& a, const SsdReadJob& b) { return a.off < b.off; });
    }
    int stage_cur = 0;
    for (size_t b0 = 0; b0 < items.size(); b0 += (size_t)nstage) {
        const size_t bn = std::min<size_t>((size_t)nstage, items.size() - b0);
        for (size_t k = 0; k < bn; ++k) {
            items[b0 + k].stage_slot = stage_cur;
            stage_cur = (stage_cur + 1) % nstage;
        }
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        const int workers = std::min<int>(n_threads, (int)bn);
        if (workers == 1) {
            for (size_t k = 0; k < bn; ++k) {
                const SsdReadJob& jb = items[b0 + k];
                if (!read_fn(h_stage + (size_t)jb.stage_slot * slot_bytes, jb.off, jb.bytes)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        } else {
            std::vector<std::thread> th;
            th.reserve((size_t)workers);
            for (int w = 0; w < workers; ++w) {
                th.emplace_back([&]() {
                    for (;;) {
                        const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                        if (k >= bn) break;
                        const SsdReadJob& jb = items[b0 + k];
                        if (!read_fn(h_stage + (size_t)jb.stage_slot * slot_bytes, jb.off, jb.bytes)) {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto& t : th) t.join();
        }
        if (!ok.load()) return false;
        for (size_t k = 0; k < bn; ++k) {
            const SsdReadJob& jb = items[b0 + k];
            on_wave_item(jb, h_stage + (size_t)jb.stage_slot * slot_bytes);
        }
    }
    return true;
}

}  // namespace ncx
