// include/strata/core/kv_budget.hpp - Pure CPU-only 256K KV sizing and 8 GB VRAM budget helpers.
//
// Mirrors `kv_plan` and `kv_pool_bytes` from `src/core/layer.cpp` using the real kernel sizing functions
// (`kv_q8_bytes_per_cell`, `kv_q4_bytes_per_cell`, `kv_q4_bytes_per_head`, `kv_stream_map_bytes`, `QsaShapes`)
// so CPU-only CTest regression gates can validate 256K int8 KV and 8 GB VRAM reserve math without a GPU.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// Hardware & budget constants for the 8 GB sm_89 (RTX 4070 Laptop) iq4-256k profile (docs/QWEN4_8GB.md).
inline constexpr uint64_t k8GbAllocatableVramMib = 7807;
inline constexpr uint64_t k8GbDefaultReserveMib = 64;
inline constexpr uint64_t k8GbMaxPeakVramMib = k8GbAllocatableVramMib - k8GbDefaultReserveMib;  // 7,743 MiB
inline constexpr uint64_t k8GbBaselinePeakVramMib = 7642;
inline constexpr int64_t k8GbMinExpertSlots = 2000;
inline constexpr int64_t k256kMaxCells = 262144;
inline constexpr int64_t k256kDefaultKvResident = 16384;
inline constexpr int64_t kDefaultKvResidentMin = 4096;

/// Qwen4-35B-A3B (`q4_lite`) geometry, usable in CPU-only builds regardless of kCompiledGeometry.
inline constexpr ModelGeometry q4_lite_geometry() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.n_mtp_layers = 1;
    return g;
}

/// Deterministic mirror of `KvPlan` / `kv_plan` in `src/core/layer.cpp:L745-L767`.
struct KvBudgetPlan {
    int mode = 0;  // 0 = fully resident in VRAM, 1 = streamed (VRAM slots + pinned host), 2 = ring (drafter)
    int64_t pages = 0;
    int64_t slots = 0;
    int64_t pooled_rows = 0;
};

inline KvBudgetPlan compute_kv_plan(const strata::kernels::QsaShapes& s,
                                    int64_t max_cells,
                                    int64_t kv_resident,
                                    int64_t ring_cells = 0,
                                    int64_t kv_resident_min = kDefaultKvResidentMin) {
    KvBudgetPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (kv_resident <= 0 || ring_cells < 0) return p;
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) {
            p.mode = 2;
            p.slots = r;
            p.pooled_rows = 2;
        }
    } else {
        const int64_t r = (std::max(kv_resident, kv_resident_min) + s.page_size - 1) / s.page_size;
        if (r < p.pages) {
            p.mode = 1;
            p.slots = r;
        }
    }
    return p;
}

/// Deterministic mirror of `kv_pool_bytes` in `src/core/layer.cpp:L768-L777`.
inline uint64_t compute_kv_pool_bytes(const strata::kernels::QsaShapes& s,
                                      int64_t pages,
                                      bool hybrid,
                                      bool int8,
                                      bool q4 = false) {
    if (hybrid) {
        const uint64_t rows = static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.page_size) *
                              static_cast<uint64_t>(s.n_head_kv);
        return rows * static_cast<uint64_t>(s.head_dim) +
               rows * static_cast<uint64_t>(s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head(static_cast<int>(s.head_dim)) + 64;
    }
    if (q4) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.page_size) *
               strata::kernels::kv_q4_bytes_per_cell(s) + 64;
    }
    return int8 ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.page_size) *
                      strata::kernels::kv_q8_bytes_per_cell(s) + 64
                : static_cast<uint64_t>(pages) * static_cast<uint64_t>(s.n_head_kv) *
                      static_cast<uint64_t>(s.page_size) * static_cast<uint64_t>(s.head_dim) * 2 * 2;
}

/// Per-layer VRAM bytes for one QSA state (mirrors `qsa_state_bytes` in `src/core/layer.cpp:L799-L815`).
inline uint64_t compute_qsa_state_vram_bytes(const ModelGeometry& g,
                                             int64_t max_cells,
                                             int64_t kv_resident,
                                             bool with_rope,
                                             bool hybrid,
                                             bool int8,
                                             bool q4 = false,
                                             int64_t ring_cells = 0) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const KvBudgetPlan p = compute_kv_plan(s, max_cells, kv_resident, ring_cells);
    uint64_t n = 0;
    n += compute_kv_pool_bytes(s, p.slots, hybrid && ring_cells <= 0, int8 || hybrid, q4) + 4 * 16;
    n += static_cast<uint64_t>(p.pages) * 4;
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;
    n += static_cast<uint64_t>(s.idx_block - 1) * static_cast<uint64_t>(s.idx_dim) * 4;
    n += static_cast<uint64_t>(s.idx_dim) * 4;
    n += static_cast<uint64_t>(p.pooled_rows) * static_cast<uint64_t>(s.idx_dim) * 4;
    n += 16;
    if (with_rope) n += static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(s.n_rot / 2) * 4 * 2;
    n += static_cast<uint64_t>(s.n_head) * 4;
    return ((n + 15) & ~uint64_t{15}) + 256;
}

/// Pinned host KV bytes across all QSA layers for a streamed session (`mode == 1`).
inline uint64_t compute_session_kv_host_bytes(const ModelGeometry& g,
                                              int64_t max_cells,
                                              int64_t kv_resident,
                                              bool hybrid,
                                              bool int8,
                                              bool q4 = false) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const KvBudgetPlan p = compute_kv_plan(s, max_cells, kv_resident, 0);
    if (p.mode != 1) return 0;
    const uint64_t per_layer = compute_kv_pool_bytes(s, p.pages, hybrid, int8 || hybrid, q4);
    return per_layer * static_cast<uint64_t>(g.n_qsa_layers());
}

}  // namespace strata::core
