// include/strata/core/workspace_headroom.hpp - Pure-C++ VRAM headroom gate math and
// overflow-safe workspace sizing helpers (no CUDA/HIP dependency; unit-tested in
// engine/tests/core/workspace_headroom_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

/// Overflow-safe uint64_t addition.
inline bool checked_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (std::numeric_limits<uint64_t>::max() - a < b) return false;
    *out = a + b;
    return true;
}

/// Overflow-safe uint64_t multiplication.
inline bool checked_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0 && std::numeric_limits<uint64_t>::max() / a < b) return false;
    *out = a * b;
    return true;
}

/// Returns true iff allocating `alloc_bytes` (while reclaiming `reclaim_bytes` from replaced
/// buffers) keeps free VRAM at or above `reserve_floor_bytes`.
inline bool vram_headroom_allows(uint64_t free_bytes, uint64_t alloc_bytes,
                                 uint64_t reserve_floor_bytes, uint64_t reclaim_bytes = 0) noexcept {
    if (alloc_bytes == 0) return true;
    const uint64_t avail = (std::numeric_limits<uint64_t>::max() - free_bytes < reclaim_bytes)
                               ? std::numeric_limits<uint64_t>::max()
                               : (free_bytes + reclaim_bytes);
    if (avail < reserve_floor_bytes) return false;
    return (avail - reserve_floor_bytes) >= alloc_bytes;
}

/// Decision for split-K GEMM when nz > 1 requires a new/larger partial reduction buffer.
/// In EXACT mode, clamping nz to 1 would alter FP32 reduction order vs stock dense GEMM,
/// so EXACT falls back to stock (preserving 0.0-ULP parity), while FAST clamps nz to 1.
enum class QpHeadroomAction : uint8_t {
    RunSplitK = 0,
    ClampNzTo1 = 1,
    FallbackStock = 2,
};

inline QpHeadroomAction qp_headroom_action(bool exact_mode, bool headroom_ok) noexcept {
    if (headroom_ok) return QpHeadroomAction::RunSplitK;
    return exact_mode ? QpHeadroomAction::FallbackStock : QpHeadroomAction::ClampNzTo1;
}

/// Overflow-checked byte-size helpers for lazy prefill and QSA workspace buffers.
inline bool workspace_part_bytes(int nz, int N, int rows, uint64_t* out) noexcept {
    if (nz <= 0 || N <= 0 || rows <= 0) {
        *out = 0;
        return false;
    }
    uint64_t elems = 0;
    if (!checked_mul(static_cast<uint64_t>(nz), static_cast<uint64_t>(N), &elems)) return false;
    if (!checked_mul(elems, static_cast<uint64_t>(rows), &elems)) return false;
    return checked_mul(elems, sizeof(float), out);
}

inline bool workspace_f16_bytes(size_t elems, uint64_t* out) noexcept {
    return checked_mul(static_cast<uint64_t>(elems), sizeof(uint16_t), out);
}

inline bool workspace_scale_bytes(size_t elems, uint64_t* out) noexcept {
    return checked_mul(static_cast<uint64_t>(elems), sizeof(float), out);
}

inline bool workspace_qsa_env_bytes(size_t env_cap, size_t idx_dim, uint64_t* out) noexcept {
    uint64_t per_env = 0;
    if (!checked_mul(2ULL, static_cast<uint64_t>(idx_dim), &per_env)) return false;
    if (!checked_add(per_env, sizeof(uint16_t), &per_env)) return false;
    return checked_mul(static_cast<uint64_t>(env_cap), per_env, out);
}

inline bool workspace_qsa_scores_bytes(size_t sc_cap, uint64_t* out) noexcept {
    return checked_mul(static_cast<uint64_t>(sc_cap), sizeof(float), out);
}

inline bool workspace_qsa_top_bytes(size_t top_q_cap, size_t top_env, uint64_t* out) noexcept {
    uint64_t ids_per_q = 0;
    if (!checked_mul(static_cast<uint64_t>(top_env), sizeof(int32_t), &ids_per_q)) return false;
    uint64_t per_q = 0;
    if (!checked_add(ids_per_q, 2ULL * sizeof(int32_t) + sizeof(float), &per_q)) return false;
    return checked_mul(static_cast<uint64_t>(top_q_cap), per_q, out);
}

}  // namespace strata::core
