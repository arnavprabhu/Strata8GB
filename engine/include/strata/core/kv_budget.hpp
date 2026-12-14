// include/strata/core/kv_budget.hpp - Pure CPU-only 256K KV sizing and 8 GB VRAM budget helpers.
//
// Byte-for-byte mirrors of the production sizing in `src/core/layer.cpp` (`kv_plan`, `kv_pool_bytes`, `qsa_state_bytes`
// and the pinned host KV allocation of `qsa_state_init`) and `src/kernels/cuda/kv_stream.cu` (`kv_block_bytes`), built
// on the same header-only kernel sizing (`kv_q8_bytes_per_cell`, `kv_q4_bytes_per_cell`, `kv_q4_bytes_per_head`,
// `kv_stream_map_bytes`, `qsa_step_bytes`, `QsaShapes`), so CPU-only CTest gates can check 256K int8 KV and 8 GB VRAM
// reserve math without a GPU.  A mirror can drift: `tests/q4lite/q4_8gb_budget_parity_test.cpp` (CUDA builds,
// `q4lite-sm89-check` preset) compares every function here with the production one it copies.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/mtp_kv_policy.hpp"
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

/// Deterministic mirror of `KvPlan` / `kv_plan` in `src/core/layer.cpp` (without its A/B-only STRATA_KV_RING_OFF /
/// STRATA_KV_MAIN_OFF switches).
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
    p.pooled_rows = ring_cells != 0 ? 2 : max_cells / s.idx_block + 2;
    if (kv_resident <= 0 || ring_cells < 0) return p;
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) {
            p.mode = 2;
            p.slots = r;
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

/// Deterministic mirror of `kv_pool_bytes` in `src/core/layer.cpp` (`q4` is the global `--kv q4_0` switch).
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

/// Per-layer VRAM bytes for one QSA state (mirrors `qsa_state_bytes` in `src/core/layer.cpp`).  `elastic` is
/// `--vram-elastic`'s K/V (qsa_set_kv_elastic): a fully resident state's pools then live in their own VMM range.
inline uint64_t compute_qsa_state_vram_bytes(const ModelGeometry& g,
                                             int64_t max_cells,
                                             int64_t kv_resident,
                                             bool with_rope,
                                             bool hybrid,
                                             bool int8,
                                             bool q4 = false,
                                             int64_t ring_cells = 0,
                                             bool elastic = false,
                                             int64_t kv_resident_min = kDefaultKvResidentMin) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const KvBudgetPlan p = compute_kv_plan(s, max_cells, kv_resident, ring_cells, kv_resident_min);
    uint64_t n = 0;
    if (!(elastic && p.mode == 0))
        n += compute_kv_pool_bytes(s, p.slots, hybrid && ring_cells <= 0, int8 || hybrid, q4) + 4 * 16;
    n += static_cast<uint64_t>(p.pages) * 4;
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;
    n += static_cast<uint64_t>(s.idx_block - 1) * static_cast<uint64_t>(s.idx_dim) * 4;
    n += static_cast<uint64_t>(s.idx_dim) * 4;
    n += static_cast<uint64_t>(p.pooled_rows) * static_cast<uint64_t>(s.idx_dim) * 4;
    n += 16;
    if (with_rope) n += static_cast<uint64_t>(max_cells) * static_cast<uint64_t>(s.n_rot / 2) * 4 * 2;
    n += strata::kernels::qsa_step_bytes() + 16;  // counts and the aligned attention status
    n += static_cast<uint64_t>(s.n_head) * 4;
    return ((n + 15) & ~uint64_t{15}) + 256;
}

/// The KV format of a main-layer state for the given switches (mirrors `qsa_state_init` + `qsa_kv_format`):
/// hybrid K8V4 wins, then Q4_0, then INT8, else FP16.
inline int compute_kv_format(bool hybrid, bool int8, bool q4) {
    if (hybrid) return strata::kernels::kKvHybrid;
    if (q4) return strata::kernels::kKvQ4;
    return int8 ? strata::kernels::kKvInt8 : strata::kernels::kKvF16;
}

/// Bytes of one block (page) of K and V together (mirrors `kv_block_bytes` in `src/kernels/cuda/kv_stream.cu`).
inline uint64_t compute_kv_block_bytes(const strata::kernels::QsaShapes& s, int fmt) {
    const uint64_t rows = static_cast<uint64_t>(s.n_head_kv) * static_cast<uint64_t>(s.page_size);
    if (fmt == strata::kernels::kKvHybrid)
        return rows * static_cast<uint64_t>(s.head_dim) +
               rows * static_cast<uint64_t>(s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head(static_cast<int>(s.head_dim));
    if (fmt == strata::kernels::kKvQ4) return rows * strata::kernels::kv_q4_bytes_per_head(static_cast<int>(s.head_dim)) * 2;
    return fmt == strata::kernels::kKvInt8
               ? rows * static_cast<uint64_t>(s.head_dim) * 2 +
                     rows * static_cast<uint64_t>(s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 * 2
               : rows * static_cast<uint64_t>(s.head_dim) * 2 * 2;
}

/// Pinned host bytes of one streamed QSA layer (mirrors the `kv_host_alloc` size in `qsa_state_init`:
/// every page's K/V block plus 4 x 256 bytes of alignment slack).  0 for a fully resident state.
inline uint64_t compute_layer_kv_host_bytes(const strata::kernels::QsaShapes& s, const KvBudgetPlan& p, int fmt) {
    if (p.mode == 0) return 0;
    return static_cast<uint64_t>(p.pages) * compute_kv_block_bytes(s, fmt) + 4 * 256;
}

/// Pinned host KV bytes across all QSA main layers for a streamed session (`mode == 1`), as `qsa_kv_host_bytes()`
/// reports after the session's states are built.
inline uint64_t compute_session_kv_host_bytes(const ModelGeometry& g,
                                              int64_t max_cells,
                                              int64_t kv_resident,
                                              bool hybrid,
                                              bool int8,
                                              bool q4 = false,
                                              int64_t kv_resident_min = kDefaultKvResidentMin) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const KvBudgetPlan p = compute_kv_plan(s, max_cells, kv_resident, 0, kv_resident_min);
    if (p.mode != 1) return 0;
    return compute_layer_kv_host_bytes(s, p, compute_kv_format(hybrid, int8, q4)) * static_cast<uint64_t>(g.n_qsa_layers());
}

/// The KV format of the MTP drafter state: under `--kv k8v4` (`hybrid`), the drafter uses plain INT8 because
/// its dense attention kernels handle whole formats only (`src/core/mtp.cpp`).
inline int compute_mtp_kv_format(bool hybrid, bool int8, bool q4 = false) {
    return compute_kv_format(/*hybrid=*/false, int8 || hybrid, q4);
}

/// Per-layer VRAM bytes for one MTP drafter QSA state (shares RoPE, never uses hybrid K8V4, and sizes its ring
/// via `compute_mtp_kv_plan` so `pooled_rows == 2` and `slots <= kv_resident / page_size` when streamed).
inline uint64_t compute_mtp_state_vram_bytes(const ModelGeometry& g,
                                             int64_t max_cells,
                                             int64_t kv_resident,
                                             int64_t mtp_window,
                                             int max_t,
                                             bool hybrid,
                                             bool int8,
                                             bool q4 = false,
                                             bool elastic = false,
                                             int64_t kv_resident_min = kDefaultKvResidentMin) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const MtpKvPlan mp = compute_mtp_kv_plan(max_cells, mtp_window, max_t, kv_resident, s.page_size);
    return compute_qsa_state_vram_bytes(g, max_cells, kv_resident, /*with_rope=*/false,
                                        /*hybrid=*/false, int8 || hybrid, q4, mp.ring_cells,
                                        elastic, kv_resident_min);
}

/// Pinned host KV bytes of one MTP drafter layer (Mode 2 ring over pinned host copy; 0 in Mode 0).
/// Uses plain INT8 under `--kv k8v4`.
inline uint64_t compute_mtp_kv_host_bytes(const ModelGeometry& g,
                                          int64_t max_cells,
                                          int64_t kv_resident,
                                          int64_t mtp_window,
                                          int max_t,
                                          bool hybrid,
                                          bool int8,
                                          bool q4 = false,
                                          int64_t kv_resident_min = kDefaultKvResidentMin) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const MtpKvPlan mp = compute_mtp_kv_plan(max_cells, mtp_window, max_t, kv_resident, s.page_size);
    const KvBudgetPlan p = compute_kv_plan(s, max_cells, kv_resident, mp.ring_cells, kv_resident_min);
    return compute_layer_kv_host_bytes(s, p, compute_mtp_kv_format(hybrid, int8, q4));
}

/// Combined pinned host KV bytes across all QSA main layers plus the MTP drafter layers (`g.n_mtp_layers`),
/// as `qsa_kv_host_bytes()` reports when MTP speculative decoding is active (2.84 GiB at 256K INT8 on q4_lite).
inline uint64_t compute_session_kv_host_bytes_with_mtp(const ModelGeometry& g,
                                                       int64_t max_cells,
                                                       int64_t kv_resident,
                                                       int64_t mtp_window,
                                                       int max_t,
                                                       bool hybrid,
                                                       bool int8,
                                                       bool q4 = false,
                                                       int64_t kv_resident_min = kDefaultKvResidentMin) {
    const uint64_t main_host =
        compute_session_kv_host_bytes(g, max_cells, kv_resident, hybrid, int8, q4, kv_resident_min);
    const uint64_t mtp_layers = g.n_mtp_layers > 0 ? static_cast<uint64_t>(g.n_mtp_layers) : 0ULL;
    if (mtp_layers == 0) return main_host;
    return main_host +
           compute_mtp_kv_host_bytes(g, max_cells, kv_resident, mtp_window, max_t, hybrid, int8, q4, kv_resident_min) *
               mtp_layers;
}

}  // namespace strata::core
