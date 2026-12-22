// src/q4lite/q4_bw_headroom.hpp - Pure-C++ VRAM headroom gate math for lazy NVIDIA BW/NV
// prefill and QSA workspaces (no CUDA dependency; unit-tested in tests/q4lite/q4_bw_headroom_test.cpp).
#pragma once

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

}  // namespace strata::q4lite::bw
