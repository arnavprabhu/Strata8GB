// src/q4lite/q4_bw_headroom.hpp - Pure-C++ VRAM headroom gate math for lazy NVIDIA BW/NV
// prefill and QSA workspaces (no CUDA dependency; unit-tested in tests/q4lite/q4_bw_headroom_test.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::q4lite::bw {

// Overflow-safe uint64_t addition and multiplication.
inline bool bw_checked_add(uint64_t a, uint64_t b, uint64_t* out) {
    if (std::numeric_limits<uint64_t>::max() - a < b) return false;
    *out = a + b;
    return true;
}

inline bool bw_checked_mul(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && std::numeric_limits<uint64_t>::max() / a < b) return false;
    *out = a * b;
    return true;
}

// Returns true iff allocating `alloc_bytes` (while reclaiming `reclaim_bytes` from replaced
// buffers) keeps free VRAM at or above `reserve_floor_bytes`.
inline bool bw_headroom_allows(uint64_t free_bytes, uint64_t alloc_bytes,
                               uint64_t reserve_floor_bytes, uint64_t reclaim_bytes = 0) {
    if (alloc_bytes == 0) return true;
    const uint64_t avail = (std::numeric_limits<uint64_t>::max() - free_bytes < reclaim_bytes)
                               ? std::numeric_limits<uint64_t>::max()
                               : (free_bytes + reclaim_bytes);
    if (avail < reserve_floor_bytes) return false;
    return (avail - reserve_floor_bytes) >= alloc_bytes;
}

// Decision for bw_dense_gemm_qp() when split-K (nz > 1) needs a new/larger ws->part buffer.
// In EXACT mode, clamping nz to 1 would alter the FP32 reduction order vs stock dense_gemm,
// so EXACT falls back to stock (preserving 0.0-ULP parity), while FAST clamps nz to 1.
enum class BwQpHeadroomAction : uint8_t {
    RunSplitK = 0,
    ClampNzTo1 = 1,
    FallbackStock = 2,
};

inline BwQpHeadroomAction bw_qp_headroom_action(bool exact_mode, bool headroom_ok) {
    if (headroom_ok) return BwQpHeadroomAction::RunSplitK;
    return exact_mode ? BwQpHeadroomAction::FallbackStock : BwQpHeadroomAction::ClampNzTo1;
}

// Overflow-checked byte-size helpers for lazy prefill and QSA workspace buffers.
inline bool bw_prefill_part_bytes(int nz, int N, int rows, uint64_t* out) {
    if (nz <= 0 || N <= 0 || rows <= 0) { *out = 0; return false; }
    uint64_t elems = 0;
    if (!bw_checked_mul(static_cast<uint64_t>(nz), static_cast<uint64_t>(N), &elems)) return false;
    if (!bw_checked_mul(elems, static_cast<uint64_t>(rows), &elems)) return false;
    return bw_checked_mul(elems, sizeof(float), out);
}

inline bool bw_prefill_f16_bytes(size_t elems, uint64_t* out) {
    return bw_checked_mul(static_cast<uint64_t>(elems), sizeof(uint16_t), out);
}

inline bool bw_prefill_scale_bytes(size_t elems, uint64_t* out) {
    return bw_checked_mul(static_cast<uint64_t>(elems), sizeof(float), out);
}

inline bool bw_qsa_env_bytes(size_t env_cap, size_t idx_dim, uint64_t* out) {
    uint64_t per_env = 0;
    if (!bw_checked_mul(2ULL, static_cast<uint64_t>(idx_dim), &per_env)) return false;
    if (!bw_checked_add(per_env, sizeof(uint16_t), &per_env)) return false;
    return bw_checked_mul(static_cast<uint64_t>(env_cap), per_env, out);
}

inline bool bw_qsa_scores_bytes(size_t sc_cap, uint64_t* out) {
    return bw_checked_mul(static_cast<uint64_t>(sc_cap), sizeof(float), out);
}

inline bool bw_qsa_top_bytes(size_t top_q_cap, size_t top_env, uint64_t* out) {
    uint64_t ids_per_q = 0;
    if (!bw_checked_mul(static_cast<uint64_t>(top_env), sizeof(int32_t), &ids_per_q)) return false;
    uint64_t per_q = 0;
    if (!bw_checked_add(ids_per_q, 2ULL * sizeof(int32_t) + sizeof(float), &per_q)) return false;
    return bw_checked_mul(static_cast<uint64_t>(top_q_cap), per_q, out);
}

// Overflow-checked metadata byte size for BwMoeLru::init.
inline bool bw_lru_meta_bytes(int total_keys, uint64_t* out) {
    if (total_keys <= 0) { *out = 0; return false; }
    constexpr uint64_t kPerKey = sizeof(void*) + 1ULL + sizeof(int32_t);
    uint64_t table_bytes = 0;
    if (!bw_checked_mul(static_cast<uint64_t>(total_keys), kPerKey, &table_bytes)) {
        *out = 0;
        return false;
    }
    if (!bw_checked_add(table_bytes, 1ULL << 20, out)) {
        *out = 0;
        return false;
    }
    return true;
}

// Shared reserve planner for NVIDIA async prefill host-expert DMA stager (q4_engine.cu).
struct NvPrefillStagerPlan {
    int want_nbuf = 0;
    uint64_t cap_bytes = 0;
    uint64_t effective_reserve_bytes = 0;
    bool shrunk_by_reserve = false;
    bool skipped_by_reserve = false;
};

inline void bw_size_nv_prefill_stager_for_floor(
    uint64_t free_bytes, uint64_t floor_bytes, uint64_t meta_bytes, uint64_t min_cap,
    bool rtx30_small, bool is_small_vram, int nbuf_ov, int mib_ov,
    int* out_nbuf, uint64_t* out_cap) {
    *out_nbuf = 0;
    *out_cap = 0;
    if (nbuf_ov == 0) return;

    uint64_t floor_plus_meta = 0;
    if (!bw_checked_add(floor_bytes, meta_bytes, &floor_plus_meta)) return;
    uint64_t min_needed = 0;
    if (!bw_checked_add(floor_plus_meta, min_cap, &min_needed)) return;
    if (free_bytes < min_needed) return;

    const uint64_t avail = free_bytes - floor_plus_meta;
    int want_nbuf = 0;
    uint64_t cap = 0;
    if (rtx30_small && (nbuf_ov > 0 || mib_ov > 0)) {
        want_nbuf = (nbuf_ov == 1 || nbuf_ov == 2) ? nbuf_ov : ((avail >= (128ULL << 20)) ? 2 : 1);
        const uint64_t max_one = (mib_ov >= 32 && mib_ov <= 256)
                                     ? (static_cast<uint64_t>(mib_ov) << 20)
                                     : (96ULL << 20);
        cap = std::min<uint64_t>(max_one, avail / static_cast<uint64_t>(want_nbuf)) & ~uint64_t(255);
        if (cap < min_cap && want_nbuf == 2 && nbuf_ov < 0) {
            want_nbuf = 1;
            cap = std::min<uint64_t>(max_one, avail) & ~uint64_t(255);
        }
    } else if (rtx30_small && is_small_vram) {
        if (avail >= (192ULL << 20))      { want_nbuf = 2; cap = 96ULL << 20; }
        else if (avail >= (128ULL << 20)) { want_nbuf = 2; cap = 64ULL << 20; }
        else if (avail >= (64ULL << 20))  { want_nbuf = 2; cap = 32ULL << 20; }
        else                              { want_nbuf = 1; cap = 32ULL << 20; }
    } else {
        want_nbuf = (avail >= (256ULL << 20)) ? 2 : 1;
        cap = (want_nbuf == 2) ? (std::min<uint64_t>(256ULL << 20, avail / 2ULL) & ~uint64_t(255))
                               : (std::min<uint64_t>(256ULL << 20, avail) & ~uint64_t(255));
    }

    uint64_t total_stage = 0;
    if (want_nbuf < 1 || cap < min_cap ||
        !bw_checked_mul(static_cast<uint64_t>(want_nbuf), cap, &total_stage) ||
        total_stage > avail) {
        return;
    }
    *out_nbuf = want_nbuf;
    *out_cap = cap;
}

inline NvPrefillStagerPlan plan_nv_prefill_stager(
    uint64_t free_bytes, uint64_t configured_reserve_bytes, uint64_t meta_bytes = 0,
    bool rtx30_small = false, uint64_t vram_bytes = 0, int nbuf_ov = -1, int mib_ov = 0) {
    constexpr uint64_t kGiB = 1ULL << 30;
    const bool is_small_vram = rtx30_small && (vram_bytes <= 13ULL * kGiB);
    const uint64_t allocator_min_floor =
        rtx30_small ? (is_small_vram ? (128ULL << 20) : (256ULL << 20)) : (384ULL << 20);
    const uint64_t min_cap = rtx30_small ? (32ULL << 20) : (64ULL << 20);

    NvPrefillStagerPlan plan;
    plan.effective_reserve_bytes = std::max(configured_reserve_bytes, allocator_min_floor);
    if (nbuf_ov == 0) return plan;

    bw_size_nv_prefill_stager_for_floor(
        free_bytes, plan.effective_reserve_bytes, meta_bytes, min_cap,
        rtx30_small, is_small_vram, nbuf_ov, mib_ov,
        &plan.want_nbuf, &plan.cap_bytes);

    if (plan.effective_reserve_bytes > allocator_min_floor) {
        int base_nbuf = 0;
        uint64_t base_cap = 0;
        bw_size_nv_prefill_stager_for_floor(
            free_bytes, allocator_min_floor, meta_bytes, min_cap,
            rtx30_small, is_small_vram, nbuf_ov, mib_ov,
            &base_nbuf, &base_cap);
        uint64_t eff_stage = 0, base_stage = 0;
        const bool eff_ok = bw_checked_mul(static_cast<uint64_t>(plan.want_nbuf), plan.cap_bytes, &eff_stage);
        const bool base_ok = bw_checked_mul(static_cast<uint64_t>(base_nbuf), base_cap, &base_stage);
        if (plan.want_nbuf == 0 && base_nbuf > 0) {
            plan.skipped_by_reserve = true;
        } else if (plan.want_nbuf > 0 && eff_ok && base_ok && eff_stage < base_stage) {
            plan.shrunk_by_reserve = true;
        }
    }
    return plan;
}

// Shared reserve planner for NVIDIA in-graph decode LRU (q4_lru_bw.cu).
struct BwLruPlan {
    int n_slots = 0;
    uint64_t pool_bytes = 0;
    uint64_t effective_reserve_bytes = 0;
    bool shrunk_by_reserve = false;
    bool skipped_by_reserve = false;
};

inline void bw_size_lru_for_floor(
    uint64_t free_bytes, uint64_t floor_bytes, uint64_t meta_bytes,
    uint64_t slot_stride, int host_experts,
    int* out_slots, uint64_t* out_pool_bytes) {
    *out_slots = 0;
    *out_pool_bytes = 0;
    if (slot_stride == 0 || host_experts <= 0) return;

    uint64_t floor_plus_meta = 0;
    if (!bw_checked_add(floor_bytes, meta_bytes, &floor_plus_meta)) return;
    uint64_t min_pool = 0;
    if (!bw_checked_mul(16ULL, slot_stride, &min_pool)) return;
    uint64_t min_needed = 0;
    if (!bw_checked_add(floor_plus_meta, min_pool, &min_needed)) return;
    if (free_bytes < min_needed) return;

    const uint64_t avail = free_bytes - floor_plus_meta;
    const int target_slots = std::min(64, std::max(16, host_experts / 2));
    const int n_slots = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(target_slots), avail / slot_stride));
    if (n_slots < 16) return;

    uint64_t pool_bytes = 0;
    if (!bw_checked_mul(static_cast<uint64_t>(n_slots), slot_stride, &pool_bytes) || pool_bytes > avail) return;
    *out_slots = n_slots;
    *out_pool_bytes = pool_bytes;
}

inline BwLruPlan plan_bw_lru(
    uint64_t free_bytes, uint64_t configured_reserve_bytes, uint64_t meta_bytes,
    uint64_t slot_stride, int host_experts, uint64_t min_floor_bytes = (384ULL << 20)) {
    BwLruPlan plan;
    plan.effective_reserve_bytes = std::max(configured_reserve_bytes, min_floor_bytes);
    bw_size_lru_for_floor(
        free_bytes, plan.effective_reserve_bytes, meta_bytes, slot_stride, host_experts,
        &plan.n_slots, &plan.pool_bytes);

    if (plan.effective_reserve_bytes > min_floor_bytes) {
        int base_slots = 0;
        uint64_t base_pool = 0;
        bw_size_lru_for_floor(
            free_bytes, min_floor_bytes, meta_bytes, slot_stride, host_experts,
            &base_slots, &base_pool);
        if (plan.n_slots == 0 && base_slots > 0) {
            plan.skipped_by_reserve = true;
        } else if (plan.n_slots > 0 && plan.n_slots < base_slots) {
            plan.shrunk_by_reserve = true;
        }
    }
    return plan;
}

// Shared reserve planner for RDNA2/3 HIP prefill stager (q4_engine.cu ensure_pf_stage).
struct Rdna23PrefillStagerPlan {
    uint64_t use_mb = 0;
    uint64_t stage_bytes = 0;
    uint64_t effective_reserve_bytes = 0;
    bool shrunk_by_reserve = false;
    bool skipped_by_reserve = false;
};

inline void bw_size_rdna23_stager_for_floor(
    uint64_t free_bytes, uint64_t floor_bytes, uint64_t meta_bytes, uint64_t target_mib,
    uint64_t* out_use_mb, uint64_t* out_stage_bytes) {
    *out_use_mb = 0;
    *out_stage_bytes = 0;
    constexpr uint64_t kMiB = 1ULL << 20;
    constexpr uint64_t kMinStageMib = 32ULL;
    if (target_mib < kMinStageMib) return;

    uint64_t floor_plus_meta = 0;
    if (!bw_checked_add(floor_bytes, meta_bytes, &floor_plus_meta)) return;
    uint64_t min_needed = 0;
    if (!bw_checked_add(floor_plus_meta, kMinStageMib * kMiB, &min_needed)) return;
    if (free_bytes < min_needed) return;

    const uint64_t avail = free_bytes - floor_plus_meta;
    const uint64_t avail_mb = avail >> 20;
    const uint64_t use_mb = std::min<uint64_t>(target_mib, avail_mb);
    if (use_mb < kMinStageMib) return;

    uint64_t stage_bytes = 0;
    if (!bw_checked_mul(use_mb, kMiB, &stage_bytes) || stage_bytes > avail) return;
    *out_use_mb = use_mb;
    *out_stage_bytes = stage_bytes;
}

inline Rdna23PrefillStagerPlan plan_rdna23_prefill_stager(
    uint64_t free_bytes, uint64_t configured_reserve_bytes, bool startup_stage_reserved,
    uint64_t target_mib, uint64_t min_headroom_mib = 128ULL, uint64_t meta_bytes = 0) {
    constexpr uint64_t kMiB = 1ULL << 20;
    constexpr uint64_t kMinStageMib = 32ULL;
    Rdna23PrefillStagerPlan plan;

    uint64_t min_headroom_bytes = 0;
    if (!bw_checked_mul(min_headroom_mib, kMiB, &min_headroom_bytes)) {
        plan.effective_reserve_bytes = std::numeric_limits<uint64_t>::max();
        return plan;
    }

    uint64_t base_reserve_bytes = configured_reserve_bytes;
    if (startup_stage_reserved) {
        const uint64_t clamped_target = std::max<uint64_t>(kMinStageMib, target_mib);
        uint64_t allowance_mib = 0;
        uint64_t allowance_bytes = 0;
        if (bw_checked_add(clamped_target, 1ULL, &allowance_mib) &&
            bw_checked_mul(allowance_mib, kMiB, &allowance_bytes)) {
            base_reserve_bytes = (configured_reserve_bytes > allowance_bytes)
                                     ? (configured_reserve_bytes - allowance_bytes)
                                     : 0ULL;
        } else {
            base_reserve_bytes = 0ULL;
        }
    }

    plan.effective_reserve_bytes = std::max(base_reserve_bytes, min_headroom_bytes);
    bw_size_rdna23_stager_for_floor(
        free_bytes, plan.effective_reserve_bytes, meta_bytes, target_mib,
        &plan.use_mb, &plan.stage_bytes);

    if (plan.effective_reserve_bytes > min_headroom_bytes) {
        uint64_t base_mb = 0, base_bytes = 0;
        bw_size_rdna23_stager_for_floor(
            free_bytes, min_headroom_bytes, meta_bytes, target_mib,
            &base_mb, &base_bytes);
        if (plan.use_mb == 0 && base_mb > 0) {
            plan.skipped_by_reserve = true;
        } else if (plan.use_mb > 0 && plan.use_mb < base_mb) {
            plan.shrunk_by_reserve = true;
        }
    }
    return plan;
}

}  // namespace strata::q4lite::bw
