// strata/qwen35/memory_policy.hpp - KV mode layout (including k8v4), expert arena pin budget, multi-slot GDN
// checkpoint host RAM admission, and --kv-resident streaming geometry for strata-q36.
//
// Pure C++ (no CUDA headers) so the sizing, budgeting, and layout rules can be unit-tested on CPU without a GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

namespace strata::qwen35 {

constexpr int kKvChunkCells = 256;          // attention split-K chunk width
constexpr int kSplitKMaxTokens = 8;         // max query tokens per split-K attention batch (matches kGemmT / kVerify)
constexpr int kKvDefaultTileCells = 4096;   // max cells per host-streamed KV tile (bounds k16/v16 scratch)

/// Bytes of the engine-wide split-K attention partial buffers (pacc + pm + pl) for `ctx` cells,
/// `n_head` query heads, `head_dim` head dimension, and up to `max_tokens` query tokens per batch.
inline uint64_t splitk_attn_partial_bytes(int ctx,
                                          size_t n_head,
                                          size_t head_dim,
                                          int max_tokens = kSplitKMaxTokens) {
    if (ctx <= 0 || n_head == 0 || head_dim == 0 || max_tokens <= 0) return 0;
    const uint64_t n_chunk = ((uint64_t) ctx + (uint64_t) kKvChunkCells - 1u) / (uint64_t) kKvChunkCells;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    auto mul_sat = [max_u64](uint64_t a, uint64_t b) -> uint64_t {
        if (a == 0 || b == 0) return 0;
        return a > max_u64 / b ? max_u64 : a * b;
    };
    const uint64_t vals_per_row = (uint64_t) head_dim > max_u64 - 2u ? max_u64 : (uint64_t) head_dim + 2u;
    uint64_t bytes = mul_sat((uint64_t) n_head, (uint64_t) max_tokens);
    bytes = mul_sat(bytes, n_chunk);
    bytes = mul_sat(bytes, vals_per_row);
    bytes = mul_sat(bytes, sizeof(float));
    return bytes;
}

// ---- --kv: the width of the K / V cache.
//   KV_FP32: 32-bit K and V (default, bit-compatible)
//   KV_FP16: 16-bit K and V
//   KV_INT8: 8-bit K and V with one FP32 scale per (KV head, cell)
//   KV_Q4:   4-bit Hadamard-rotated K and V with one FP16 scale per 32 values
//   KV_K8V4: hybrid — K in INT8 (FP32 scale per cell), V in Hadamard-rotated Q4_0 (FP16 scale per 32 values)
enum KvMode { KV_FP32 = 0, KV_FP16 = 1, KV_INT8 = 2, KV_Q4 = 3, KV_K8V4 = 4 };

inline const char* kv_name(int m) {
    switch (m) {
        case KV_FP32: return "fp32";
        case KV_FP16: return "fp16";
        case KV_INT8: return "fp8 (int8)";
        case KV_Q4:   return "fp4 (q4_0, rotated)";
        case KV_K8V4: return "k8v4 (K int8, V rotated q4_0)";
        default:      return "unknown";
    }
}

inline bool kv_requires_hd256(int m) {
    return m == KV_Q4 || m == KV_K8V4;
}

/// Bytes of one KV head's K row (one cell).
inline size_t kv_k_row_bytes(size_t head_dim, int m) {
    switch (m) {
        case KV_FP32: return head_dim * 4;
        case KV_FP16: return head_dim * 2;
        case KV_INT8: return head_dim;
        case KV_K8V4: return head_dim;
        case KV_Q4:   return head_dim / 2;
        default:      return head_dim * 4;
    }
}

/// Bytes of one KV head's V row (one cell).
inline size_t kv_v_row_bytes(size_t head_dim, int m) {
    switch (m) {
        case KV_FP32: return head_dim * 4;
        case KV_FP16: return head_dim * 2;
        case KV_INT8: return head_dim;
        case KV_K8V4: return head_dim / 2;
        case KV_Q4:   return head_dim / 2;
        default:      return head_dim * 4;
    }
}

/// Extra scale bytes of one KV head's K row (one cell).
inline size_t kv_k_scale_bytes(size_t head_dim, int m) {
    switch (m) {
        case KV_INT8: return 4;
        case KV_K8V4: return 4;
        case KV_Q4:   return (head_dim / 32) * 2;
        default:      return 0;
    }
}

/// Extra scale bytes of one KV head's V row (one cell).
inline size_t kv_v_scale_bytes(size_t head_dim, int m) {
    switch (m) {
        case KV_INT8: return 4;
        case KV_K8V4: return (head_dim / 32) * 2;
        case KV_Q4:   return (head_dim / 32) * 2;
        default:      return 0;
    }
}

/// K and V of one attention layer, per token.
inline size_t kv_layer_tok_bytes(size_t n_head_kv, size_t head_dim, int m) {
    return n_head_kv * (kv_k_row_bytes(head_dim, m) + kv_k_scale_bytes(head_dim, m) +
                        kv_v_row_bytes(head_dim, m) + kv_v_scale_bytes(head_dim, m));
}

/// K and V of every attention layer, per token.
inline size_t kv_tok_bytes(size_t n_head_kv, size_t head_dim, size_t n_attn, int m) {
    return kv_layer_tok_bytes(n_head_kv, head_dim, m) * n_attn;
}

// ---- Expert arena pin budget policy (STRATA_ARENA_PIN_GIB + sample_host_memory)

/// Parse STRATA_ARENA_PIN_GIB:
///   -3: "none" (pin 0 bytes, all pageable)
///   -2: "auto" (derive cap from host memory)
///   -1: unset / invalid (derive safe cap from host memory)
///    0: no explicit GiB cap (still subject to host RAM safety margin & driver/test pin budget)
///   >0: explicit cap in GiB
inline int parse_arena_pin_gib(const char* env) {
    if (env == nullptr || *env == '\0') return -1;
    if (std::strcmp(env, "none") == 0) return -3;
    if (std::strcmp(env, "auto") == 0) return -2;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || v < 0) return -1;
    return (int) v;
}

/// Whether the arena's pinning is capped by the host's available RAM.  Opt-in: STRATA_ARENA_PIN_GIB set (auto, 0 or a
/// GiB count) or a memory limit given (--memory-limit-mib / STRATA_MEMORY_LIMIT_MIB).  Unset, the engine pins every
/// slice the driver accepts, as the single pinned allocation of the arena did before.
inline bool arena_pin_host_cap_applies(int env_gib, bool memory_limit_set) {
    return env_gib != -1 || memory_limit_set;
}

struct ArenaPinPlan {
    uint64_t cap_bytes = 0;      // max bytes of expert arena to pin via pin_register
    bool explicit_none = false;  // STRATA_ARENA_PIN_GIB=none
    bool host_capped = false;    // capped by available host RAM reading
};

/// Compute the maximum expert-arena bytes to pin via pin_register().
/// `host_avail` is `sample_host_memory()->available` (nullopt when unknown).
/// `headroom_bytes` is the RAM kept unpinned for OS, staging buffers, GDN checkpoints, and host KV.
inline ArenaPinPlan plan_arena_pin_budget(uint64_t total_arena_bytes,
                                          std::optional<uint64_t> host_avail,
                                          uint64_t headroom_bytes,
                                          int env_gib) {
    ArenaPinPlan p;
    if (env_gib == -3) {
        p.explicit_none = true;
        p.cap_bytes = 0;
        return p;
    }
    uint64_t cap = total_arena_bytes;
    if (env_gib > 0) {
        const uint64_t explicit_cap = (uint64_t) env_gib << 30;
        if (explicit_cap < cap) cap = explicit_cap;
    }
    if (host_avail) {
        const uint64_t safe_host = *host_avail > headroom_bytes ? *host_avail - headroom_bytes : 0;
        if (safe_host < cap) {
            cap = safe_host;
            p.host_capped = true;
        }
    }
    p.cap_bytes = cap;
    return p;
}

// ---- Multi-slot GDN checkpoint host RAM admission

struct GdnCkptPlan {
    int requested_n = 0;
    int admitted_n = 0;
    uint64_t total_bytes = 0;     // ckpt_bytes * admitted_n * n_sess
    uint64_t requested_bytes = 0; // ckpt_bytes * requested_n * n_sess
    bool shrunk = false;
};

/// Compute total multi-slot GDN checkpoint bytes (`ckpt_bytes * ckpt_n * n_sess`) and shrink `ckpt_n`
/// if host RAM (`host_avail` minus `reserved_host_bytes` for experts/KV/staging/OS floor) is insufficient.
inline GdnCkptPlan plan_gdn_checkpoints(int requested_n,
                                        uint64_t ckpt_bytes,
                                        int n_sess,
                                        std::optional<uint64_t> host_avail,
                                        uint64_t reserved_host_bytes) {
    GdnCkptPlan p;
    p.requested_n = std::max(0, requested_n);
    const uint64_t ns = (uint64_t) std::max(1, n_sess);
    p.requested_bytes = ckpt_bytes * (uint64_t) p.requested_n * ns;
    p.admitted_n = p.requested_n;
    if (p.requested_n > 0 && ckpt_bytes > 0 && host_avail) {
        const uint64_t room = *host_avail > reserved_host_bytes ? *host_avail - reserved_host_bytes : 0;
        const uint64_t per_ring_step = ckpt_bytes * ns;
        const int fit = per_ring_step > 0 ? (int) std::min<uint64_t>((uint64_t) p.requested_n, room / per_ring_step) : 0;
        if (fit < p.requested_n) {
            p.admitted_n = fit;
            p.shrunk = true;
        }
    }
    p.total_bytes = ckpt_bytes * (uint64_t) p.admitted_n * ns;
    return p;
}

// ---- Host KV streaming RAM admission (--kv-resident)

/// Parse STRATA_Q36_STRICT_ADMISSION: opt-in (=1) enables startup refusal for --kv-resident host-RAM and
/// single-session VRAM admission checks.  Unset (default), --kv-resident keeps its warning-only host-RAM check and
/// skips single-session VRAM refusal.
inline bool parse_strict_admission_env(const char* env) {
    return env != nullptr && std::strcmp(env, "1") == 0;
}

/// Estimate the host-RAM expert arena bytes that place_experts will allocate, mirroring its three placement regimes:
/// 1. All experts fit in VRAM (accounting for packed Q8_0 give-back and reserve): 0 bytes on host.
/// 2. Main layers fit in VRAM and only the MTP layer goes to host (`mtp_only`, accounting for packed give-back and
///    attention-score buffer shrink): `mtp_bytes` on host.
/// 3. Full hybrid mode: `total_main_bytes + mtp_bytes` on host (place_experts allocates `L.hblobs` per layer).
inline uint64_t estimate_hybrid_host_arena_bytes(uint64_t total_main_bytes,
                                                 uint64_t mtp_bytes,
                                                 uint64_t vram_free_after_kv,
                                                 uint64_t packed_bytes,
                                                 uint64_t att_save_bytes,
                                                 bool mtp_cpu_ok,
                                                 uint64_t vram_reserve_bytes = (768ull << 20),
                                                 uint64_t small_reserve_bytes = (256ull << 20)) {
    const uint64_t total_exp = total_main_bytes + mtp_bytes;
    const uint64_t fr_with_packed = vram_free_after_kv + packed_bytes;
    const uint64_t budget_all = fr_with_packed > vram_reserve_bytes ? fr_with_packed - vram_reserve_bytes : 0;
    if (total_exp <= budget_all && total_exp + (256ull << 20) <= fr_with_packed) return 0;
    if (mtp_cpu_ok && mtp_bytes > 0) {
        const uint64_t room_mtp =
            fr_with_packed + att_save_bytes > small_reserve_bytes ? fr_with_packed + att_save_bytes - small_reserve_bytes : 0;
        if (total_main_bytes + (64ull << 20) <= room_mtp) return mtp_bytes;
    }
    return total_exp;
}

struct HostKvAdmissionPlan {
    uint64_t host_kv_bytes = 0;     // total host KV bytes across all sessions: kv_tok_bytes * ctx * n_sess
    uint64_t available_for_kv = 0;  // host_avail - headroom_bytes (clamped to 0; 0 when host_avail is unknown)
    int fit_ctx = 0;                // largest fitting context in 1024-token steps (0 if < 1024 fits or unknown)
    bool over_budget = false;       // true when host_avail is known and host_kv_bytes > available_for_kv
    bool refuse = false;            // true when over_budget && strict_refuse
};

/// Check whether streamed host KV (`kv_tok_bytes * ctx * n_sess`) plus `headroom_bytes` (expected hybrid expert arena,
/// OS, and staging headroom) fits inside `host_avail` (`sample_host_memory()->available`).
/// When `host_avail` is nullopt (unknown), never refuses.  Refusal is opt-in (`strict_refuse == true`).
inline HostKvAdmissionPlan plan_host_kv_admission(int ctx,
                                                  uint64_t kv_tok_bytes,
                                                  int n_sess,
                                                  std::optional<uint64_t> host_avail,
                                                  uint64_t headroom_bytes,
                                                  bool strict_refuse = false) {
    HostKvAdmissionPlan p;
    if (ctx <= 0 || kv_tok_bytes == 0) return p;
    const uint64_t ns = (uint64_t) std::max(1, n_sess);
    constexpr uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    auto mul_sat = [](uint64_t a, uint64_t b) -> uint64_t {
        if (a == 0 || b == 0) return 0;
        return a > max_u64 / b ? max_u64 : a * b;
    };
    const uint64_t per_tok_all = mul_sat(kv_tok_bytes, ns);
    p.host_kv_bytes = mul_sat(per_tok_all, (uint64_t) ctx);
    if (!host_avail) return p;

    p.available_for_kv = *host_avail > headroom_bytes ? *host_avail - headroom_bytes : 0;
    constexpr uint64_t kStepTok = 1024;
    const uint64_t per_step = mul_sat(per_tok_all, kStepTok);
    if (per_step > 0) {
        const uint64_t steps = p.available_for_kv / per_step;
        const uint64_t fit_u64 = mul_sat(steps, kStepTok);
        p.fit_ctx = (int) std::min<uint64_t>(fit_u64, (uint64_t) std::numeric_limits<int>::max());
    }
    p.over_budget = p.host_kv_bytes > p.available_for_kv;
    p.refuse = p.over_budget && strict_refuse;
    return p;
}

/// Format an actionable message (after the engine's "strata-q36: " prefix) when streamed host KV exceeds host RAM.
inline std::string host_kv_admission_line(int ctx,
                                          int n_sess,
                                          const HostKvAdmissionPlan& p,
                                          uint64_t host_avail_bytes,
                                          const char* mem_source) {
    const double GiB = (double) (1ull << 30);
    const char* src = mem_source != nullptr ? mem_source : "unknown";
    char buf[512];
    if (p.fit_ctx >= 1024) {
        std::snprintf(buf, sizeof buf,
                      "host KV cache for %d session(s) at ctx %d needs %.2f GiB, exceeding %.2f GiB available for KV "
                      "(%.2f GiB host RAM available, %s). Start it again with a shorter --max-context (%d tokens fit "
                      "in host RAM), fewer slots (--batch), or unset STRATA_Q36_STRICT_ADMISSION.",
                      std::max(1, n_sess), ctx, (double) p.host_kv_bytes / GiB, (double) p.available_for_kv / GiB,
                      (double) host_avail_bytes / GiB, src, p.fit_ctx);
    } else {
        std::snprintf(buf, sizeof buf,
                      "host KV cache for %d session(s) at ctx %d needs %.2f GiB, exceeding %.2f GiB available for KV "
                      "(%.2f GiB host RAM available, %s). Free host RAM, use fewer slots (--batch), or unset "
                      "STRATA_Q36_STRICT_ADMISSION.",
                      std::max(1, n_sess), ctx, (double) p.host_kv_bytes / GiB, (double) p.available_for_kv / GiB,
                      (double) host_avail_bytes / GiB, src);
    }
    return buf;
}

// ---- --kv-resident streaming geometry & VRAM/host sizing

struct KvResidentPlan {
    bool stream_on = false;           // true when kv_resident > 0 && aligned_resident < ctx
    int vram_cells = 0;               // cells stored per KV head in VRAM (ctx when !stream_on)
    int tile_cells = 0;               // cells per streamed tile (bounds k16/v16 scratch when stream_on)
    uint64_t vram_kv_bytes = 0;       // per-session VRAM KV bytes across all attention layers
    uint64_t host_kv_bytes = 0;       // per-session host KV bytes across all attention layers (0 when !stream_on)
    uint64_t stage_bytes = 0;         // double-buffered VRAM staging bytes (0 when !stream_on)
    uint64_t scratch16_bytes = 0;     // k16 + v16 FP16 scratch bytes
    uint64_t splitk_partial_bytes = 0;// split-K attention partial buffers (pacc + pm + pl)
};

inline KvResidentPlan plan_kv_resident(int ctx,
                                       int kv_resident_arg,
                                       size_t n_head_kv,
                                       size_t head_dim,
                                       size_t n_attn,
                                       int kv_mode,
                                       size_t n_head = 0) {
    KvResidentPlan p;
    p.splitk_partial_bytes = splitk_attn_partial_bytes(ctx, n_head, head_dim);
    const size_t layer_tok = kv_layer_tok_bytes(n_head_kv, head_dim, kv_mode);
    const size_t all_tok = layer_tok * n_attn;
    const size_t fp16_pair_tok = n_head_kv * head_dim * 2 * 2; // k16 + v16

    if (kv_resident_arg <= 0 || kv_resident_arg >= ctx) {
        p.stream_on = false;
        p.vram_cells = ctx;
        p.tile_cells = ctx;
        p.vram_kv_bytes = (uint64_t) all_tok * (uint64_t) ctx;
        p.host_kv_bytes = 0;
        p.stage_bytes = 0;
        p.scratch16_bytes = (uint64_t) fp16_pair_tok * (uint64_t) ctx;
        return p;
    }

    // Align resident window down to a multiple of kKvChunkCells (min kKvChunkCells) so split-K chunks never wrap mid-chunk.
    int res = (kv_resident_arg / kKvChunkCells) * kKvChunkCells;
    if (res < kKvChunkCells) res = kKvChunkCells;
    if (res >= ctx) {
        p.stream_on = false;
        p.vram_cells = ctx;
        p.tile_cells = ctx;
        p.vram_kv_bytes = (uint64_t) all_tok * (uint64_t) ctx;
        p.scratch16_bytes = (uint64_t) fp16_pair_tok * (uint64_t) ctx;
        return p;
    }

    p.stream_on = true;
    p.vram_cells = res;
    p.tile_cells = std::min(res, kKvDefaultTileCells);
    p.vram_kv_bytes = (uint64_t) all_tok * (uint64_t) res;
    p.host_kv_bytes = (uint64_t) all_tok * (uint64_t) ctx;
    p.stage_bytes = (uint64_t) layer_tok * (uint64_t) p.tile_cells * 2; // double-buffered, 1 layer at a time
    p.scratch16_bytes = (uint64_t) fp16_pair_tok * (uint64_t) p.tile_cells;
    return p;
}

/// Number of leading cold cells that must be streamed from host when `npos` cells [0, npos) are active
/// and the newest `vram_cells` cells live in a VRAM ring (`pos % vram_cells`).
/// Aligned up to `kKvChunkCells` so every cold chunk is a full 256-cell chunk and every resident chunk
/// has all its active cells intact in the VRAM ring.
inline int kv_cold_end_cells(int npos, int vram_cells) {
    if (vram_cells <= 0 || npos <= vram_cells) return 0;
    const int min_cold = npos - vram_cells;
    return ((min_cold + kKvChunkCells - 1) / kKvChunkCells) * kKvChunkCells;
}

/// Most cells one forward may write per session.  The ring has `vram_cells` slots (cell c lives in slot
/// c % vram_cells): a pass that writes more cells than that writes two of them into one slot, and the second
/// overwrites the first before the attention reads it.  So with streaming on a pass is capped at the aligned resident
/// window; off, the cap is the chunk itself.
inline int kv_forward_cap(int tmax, bool stream_on, int vram_cells) {
    if (!stream_on || vram_cells <= 0) return tmax;
    return std::max(1, std::min(tmax, vram_cells));
}

/// --kv-resident bookkeeping of one session's ring for one attention layer (host side, no GPU).
///   synced: cells [0, synced) of the host mirror hold the current K / V.  It grows over a contiguous prefix only.
///   hw:     the highest cell ever written into the ring since the last reset.  The ring holds the newest write of
///           cell c in slot c % R, so it is current for cells (hw - R, hw] only: after a rollback below hw (a verify
///           window's rejected cells, a checkpoint resume, a diverged prompt) the slots of the dropped cells still hold
///           them.  The eviction boundary therefore comes from hw, not from the reading row's own cell.
///   top:    the highest cell of the layer's last pass: cells above it were dropped by a rollback and not written
///           since (garbage in every mode), so a flush stops there.
struct KvRingState {
    int64_t synced = 0;
    int64_t hw = -1;
    int64_t top = -1;
};

/// What a pass that writes cells [lo, hi] of one layer must do (kv_plan_write).
struct KvWritePlan {
    bool stream = false;      // the pass evicts or reads cold cells: run it eagerly and mirror its cells
    int64_t flush_lo = 0;     // mirror ring cells [flush_lo, flush_hi) to the host before the pass
    int64_t flush_hi = 0;
    int64_t cold_end = 0;     // eviction boundary: cells below it are read from the host mirror
    bool lost = false;        // a live, unmirrored cell was already overwritten (a bookkeeping bug: stop)
    bool collide = false;     // the pass writes more cells than the ring has slots (kv_forward_cap was skipped)
};

/// The ring's eviction boundary for every row of a pass: from the highest written cell, never from the row.  A row at
/// cell 255 that shares a pass with a row at 256 (R = 256) must read cell 0 from the host: the second row's write
/// went to slot 0.  Each row still stops at its own cell (the kernels' causal limit).
inline int64_t kv_ring_cold_end(const KvRingState& s, int vram_cells) {
    if (s.hw < 0) return 0;
    return (int64_t) kv_cold_end_cells((int) std::min<int64_t>(s.hw + 1, (int64_t) 0x7fffffff), vram_cells);
}

/// Before a pass writes cells [lo, hi] of one layer.  A pass inside the window (every cell ever written fits the ring)
/// evicts nothing: a rewrite only lowers the watermark, and the mirror catches up later.  A pass past the window first
/// copies the live cells below it that the host does not hold yet ([flush_lo, flush_hi), which the caller queues ahead
/// of the pass), and mirrors its own cells during the pass (q36_engine.cu: layer()), so a rewrite below the watermark
/// leaves the watermark where it is.  Calling it twice for one pass is a no-op the second time.
inline KvWritePlan kv_plan_write(KvRingState& s, int64_t lo, int64_t hi, int vram_cells) {
    KvWritePlan w;
    if (hi < lo) return w;
    w.collide = hi - lo + 1 > (int64_t) vram_cells;
    const int64_t hw_old = s.hw;
    const int64_t hw_new = std::max(hw_old, hi);
    w.stream = hw_new + 1 > (int64_t) vram_cells;
    if (!w.stream) {
        if (lo < s.synced) s.synced = lo;
    } else if (s.synced < lo) {
        const int64_t end = std::min(lo, s.top + 1);                   // the live cells below the pass
        const int64_t ring_lo = hw_old + 1 - (int64_t) vram_cells;     // the oldest cell the ring still holds
        if (s.synced < end && s.synced < ring_lo) w.lost = true;
        w.flush_lo = s.synced;
        w.flush_hi = std::max(s.synced, end);
        s.synced = lo;
    }
    s.hw = hw_new;
    s.top = hi;
    w.cold_end = kv_ring_cold_end(s, vram_cells);
    return w;
}

/// After the pass copied cells [lo, hi] of the layer to the host: the watermark moves only over a contiguous prefix.
inline void kv_note_mirrored(KvRingState& s, int64_t lo, int64_t hi) {
    if (hi >= lo && s.synced >= lo && s.synced <= hi) s.synced = hi + 1;
}

/// The cells a whole-session flush (a copy of the session) must copy so that the live cells of [0, upto) are on the
/// host.  Returns false when a live cell is no longer in the ring.
inline bool kv_plan_flush(KvRingState& s, int64_t upto, int vram_cells, int64_t& flush_lo, int64_t& flush_hi) {
    flush_lo = flush_hi = 0;
    if (upto <= s.synced) return true;
    const int64_t end = std::min(upto, s.top + 1);
    const int64_t ring_lo = s.hw + 1 - (int64_t) vram_cells;
    const bool ok = !(s.synced < end && s.synced < ring_lo);
    flush_lo = s.synced;
    flush_hi = std::max(s.synced, end);
    s.synced = upto;
    return ok;
}

}  // namespace strata::qwen35
