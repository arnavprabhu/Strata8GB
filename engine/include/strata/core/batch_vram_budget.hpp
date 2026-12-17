#pragma once

#include "strata/core/batch_ram_budget.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/program/stage_reserve.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core {

/// Per-slot private VRAM overhead for batched DFlash2 drafters (`Dflash2Drafter::clone_alloc` + `clone_bind`):
/// private K/V ring, scratch buffers, and draft logits (about 100 MiB measured, rounded up with margin).
constexpr uint64_t kSlotDf2PrivateBytes = 128ull << 20;

/// Per-slot private scratch, mapped staging, and draft-logit overhead for `--batch-mtp` beyond its private KV state.
constexpr uint64_t kSlotMtpScratchBytes = 32ull << 20;

/// Fallback estimate for a DFlash2 pack when file size is unavailable.
constexpr uint64_t kDefaultDf2PackBytes = 768ull << 20;

/// Fallback estimate for DFlash2's draft head when pending head size is unavailable.
constexpr uint64_t kDefaultDf2HeadBytes = 256ull << 20;

/// Parses `STRATA_SLOT_VRAM_RESERVE_MIB`:
///   - unset or empty: automatic reserve floor (WDDM safety floor / `--vram-reserve-mib` + late alloc + downstream),
///     enforced before `--batch` slot `cudaMalloc`
///   - positive value: custom base reserve floor in MiB, enforced
///   - 0 (or non-positive): disables the pre-carve VRAM admission check
struct SlotVramReserveSetting {
    int64_t reserve_mib = 0;   ///< custom base reserve floor in MiB when `explicit_env && check`
    bool explicit_env = false; ///< true when STRATA_SLOT_VRAM_RESERVE_MIB was non-empty
    bool check = true;         ///< run the pre-carve VRAM check (false only for <= 0)
};

inline SlotVramReserveSetting parse_slot_vram_reserve_env(const char* env) noexcept {
    SlotVramReserveSetting s;
    if (env == nullptr || env[0] == '\0') return s;
    s.explicit_env = true;
    const double v = std::atof(env);
    if (v <= 0.0) {
        s.reserve_mib = 0;
        s.check = false;
    } else {
        s.reserve_mib = (int64_t) v;
        if (s.reserve_mib <= 0) s.reserve_mib = 1;
        s.check = true;
    }
    return s;
}

inline SlotVramReserveSetting read_slot_vram_reserve_env() noexcept {
    return parse_slot_vram_reserve_env(std::getenv("STRATA_SLOT_VRAM_RESERVE_MIB"));
}

/// Per-stage inputs to pre-carve `--batch` GPU VRAM admission before `bslot_ss` calls `cudaMalloc`.
struct BatchSlotVramStageInput {
    int device = 0;                       ///< GPU device ordinal (for logging)
    uint64_t free_bytes = 0;              ///< free VRAM on this stage before carving batch slots
    uint64_t total_bytes = 0;             ///< total physical VRAM on this stage
    uint64_t slot_session_bytes = 0;      ///< `session_bytes()` per batch slot on this stage
    uint64_t slot_drafter_bytes = 0;      ///< per-slot drafter private ring + KV overhead on this stage (0 if none)

    // Base reserve & WDDM floor parameters
    int base_reserve_mib = kDefaultReserveMib; ///< `o.vram_reserve_mib` (or `o.vram_reserve_later_mib` on later stages)
    bool reserve_given = false;                ///< `--vram-reserve-mib` explicitly provided
    bool vision = false;                       ///< `--vision` active
    bool wddm_discrete = false;                ///< `is_wddm_discrete(windows, integrated, tcc)`
    bool defaults026 = false;                  ///< `STRATA_DEFAULTS=026`
    const char* wddm_floor_env = nullptr;      ///< `STRATA_WDDM_VRAM_FLOOR` env value (nullable)

    // Stage role & downstream load estimates (items allocated after `bslot_ss`)
    bool later = false;                   ///< stage index > 0 in a multi-GPU layer split
    bool carries_drafter = false;         ///< this stage will load the solo drafter (MTP and/or DFlash2)
    bool has_mtp = false;                 ///< solo MTP drafter will be loaded on this stage
    bool has_dflash2 = false;             ///< solo DFlash2 drafter will be loaded on this stage
    uint64_t mtp_layer_bytes = 0;         ///< estimated MTP dense.bin + experts.bin bytes (0 -> fallback to drafter_mib)
    uint64_t dflash2_pack_bytes = 0;      ///< estimated DFlash2 pack bytes (0 -> fallback to kDefaultDf2PackBytes)
    uint64_t pending_head_bytes = 0;      ///< output head bytes not yet loaded on this stage (single-GPU; 0 if loaded)
    int64_t drafter_mib = strata::program::stage_reserve::kDrafterMib; ///< stage_reserve drafter_mib
    int64_t df2_bind_mib = 0;             ///< stage_reserve df2_bind_mib (e.g. `df2_search_mib(serve)`)
    int64_t prompt_buffers_mib = 0;       ///< owned prefill buffers MiB (0 when borrowing cache slots)
    int64_t pipe_window_mib = 0;          ///< `--pipeline-windows` second verifier MiB
    int64_t pipe_snap_mib = 0;            ///< `--pipeline-windows >= 2` GDN snapshot MiB (stage 0)
};

struct BatchSlotVramStagePlan {
    int device = 0;
    uint64_t free_bytes = 0;
    uint64_t per_slot_bytes = 0;          ///< `slot_session_bytes + slot_drafter_bytes`
    int64_t effective_reserve_mib = 0;    ///< base reserve after WDDM floor or explicit STRATA_SLOT_VRAM_RESERVE_MIB
    int64_t late_alloc_mib = 0;           ///< unpriced late-allocation allowance (MiB)
    uint64_t stage_reserve_bytes = 0;     ///< `stage_reserve::reserve_mib` (+ pending head when no drafter)
    uint64_t drafter_need_bytes = 0;      ///< downstream solo drafter + head + working cache estimate
    uint64_t total_reserve_bytes = 0;     ///< final bytes withheld before carving slots on this stage
    int admitted_slots = 0;               ///< max slots that fit on this stage within `free_bytes - total_reserve_bytes`
};

struct BatchSlotVramPlan {
    std::vector<BatchSlotVramStagePlan> stages;
    int requested_slots = 0;
    int min_stage_fit = 0;                ///< minimum `admitted_slots` across all stages (before stage_count alignment)
    int aligned_fit = 0;                  ///< after multi-stage alignment
    int final_fit = 0;                    ///< admitted slot count (`requested_slots` when check is disabled)
    int limiting_stage = -1;              ///< index of the stage with the smallest `admitted_slots` (-1 if empty)
    bool check_enabled = true;            ///< false when `STRATA_SLOT_VRAM_RESERVE_MIB <= 0`
    bool clamped = false;                 ///< true when `final_fit < requested_slots`
};

inline BatchSlotVramStagePlan plan_batch_slot_vram_stage(const BatchSlotVramStageInput& in, int requested_slots,
                                                         const SlotVramReserveSetting& env_setting = {}) noexcept {
    BatchSlotVramStagePlan p;
    p.device = in.device;
    p.free_bytes = in.free_bytes;
    p.per_slot_bytes = saturating_add_u64(in.slot_session_bytes, in.slot_drafter_bytes);

    if (requested_slots <= 0) {
        p.admitted_slots = 0;
        return p;
    }
    if (!env_setting.check) {
        p.admitted_slots = requested_slots;
        return p;
    }

    if (env_setting.explicit_env) {
        p.effective_reserve_mib = env_setting.reserve_mib;
    } else {
        p.effective_reserve_mib = wddm_effective_reserve_mib(
            in.wddm_discrete, in.reserve_given, in.vision, in.base_reserve_mib, in.total_bytes, in.wddm_floor_env);
    }

    p.late_alloc_mib =
        wddm_late_alloc_mib(in.wddm_discrete, in.defaults026, strata::program::split_walk::kStageLateAllocMib);

    strata::program::stage_reserve::Inputs rin;
    rin.base_reserve_mib = p.effective_reserve_mib + p.late_alloc_mib;
    rin.prompt_buffers_mib = in.prompt_buffers_mib;
    rin.later = in.later;
    rin.drafter = in.carries_drafter && (in.has_mtp || in.has_dflash2);
    rin.drafter_mib = in.drafter_mib;
    rin.df2_bind_mib = in.has_dflash2 ? in.df2_bind_mib : 0;
    rin.pipe_window_mib = in.pipe_window_mib;
    rin.pipe_snap_mib = in.pipe_snap_mib;

    const int64_t sr_mib = strata::program::stage_reserve::reserve_mib(rin);
    uint64_t sr_bytes = sr_mib > 0 ? ((uint64_t) sr_mib << 20) : 0;
    if (!rin.drafter && in.pending_head_bytes > 0) {
        sr_bytes = saturating_add_u64(sr_bytes, in.pending_head_bytes);
    }
    p.stage_reserve_bytes = sr_bytes;

    uint64_t dneed = 0;
    if (in.carries_drafter) {
        if (in.has_mtp) {
            const uint64_t mtp_b =
                in.mtp_layer_bytes > 0 ? in.mtp_layer_bytes : ((uint64_t) std::max<int64_t>(in.drafter_mib, 0) << 20);
            dneed = std::max(dneed, strata::program::split_walk::draft_layer_need_bytes(mtp_b, in.pending_head_bytes));
        }
        if (in.has_dflash2) {
            const uint64_t df2_b = in.dflash2_pack_bytes > 0 ? in.dflash2_pack_bytes : kDefaultDf2PackBytes;
            const uint64_t df2_head = in.pending_head_bytes > 0 ? in.pending_head_bytes : kDefaultDf2HeadBytes;
            if (in.has_mtp) {
                // Both solo MTP and solo DFlash2 load on this stage; add DFlash2 pack + ring/buffers on top.
                dneed = saturating_add_u64(dneed, saturating_add_u64(df2_b, 250ull << 20));
            } else {
                dneed = std::max(dneed, strata::program::split_walk::dflash2_need_bytes(df2_b, df2_head));
            }
        }
    }
    p.drafter_need_bytes = dneed;

    // Under an explicit STRATA_SLOT_VRAM_RESERVE_MIB=<N> override, honor the operator's custom reserve floor
    // alongside stage_reserve (late alloc, owned prefill, drafter_mib) without forcing split_walk's fixed 1550 MiB
    // working-cache floor when the operator deliberately lowered the floor for A/B testing.
    p.total_reserve_bytes = env_setting.explicit_env ? p.stage_reserve_bytes
                                                     : std::max(p.stage_reserve_bytes, p.drafter_need_bytes);

    if (p.per_slot_bytes == 0) {
        p.admitted_slots = requested_slots;
    } else if (in.free_bytes > p.total_reserve_bytes) {
        p.admitted_slots = (int) std::min<uint64_t>((in.free_bytes - p.total_reserve_bytes) / p.per_slot_bytes,
                                                    (uint64_t) requested_slots);
    } else {
        p.admitted_slots = 0;
    }
    return p;
}

inline BatchSlotVramPlan plan_batch_slot_vram(const std::vector<BatchSlotVramStageInput>& stage_inputs,
                                              int requested_slots,
                                              const SlotVramReserveSetting& env_setting = {}) {
    BatchSlotVramPlan plan;
    plan.requested_slots = std::max(requested_slots, 0);
    plan.check_enabled = env_setting.check;
    plan.stages.reserve(stage_inputs.size());

    if (stage_inputs.empty() || plan.requested_slots <= 0) {
        plan.min_stage_fit = plan.requested_slots;
        plan.aligned_fit = plan.requested_slots;
        plan.final_fit = plan.requested_slots;
        return plan;
    }

    int min_fit = plan.requested_slots;
    int limiting = 0;
    for (size_t i = 0; i < stage_inputs.size(); ++i) {
        const BatchSlotVramStagePlan sp = plan_batch_slot_vram_stage(stage_inputs[i], plan.requested_slots, env_setting);
        if (i == 0 || sp.admitted_slots < min_fit) {
            min_fit = sp.admitted_slots;
            limiting = (int) i;
        }
        plan.stages.push_back(sp);
    }

    plan.min_stage_fit = min_fit;
    plan.limiting_stage = limiting;

    const int stage_count = (int) stage_inputs.size();
    int aligned = min_fit;
    if (env_setting.check && aligned < plan.requested_slots && stage_count > 1 && aligned > stage_count) {
        aligned -= aligned % stage_count;
    }
    plan.aligned_fit = aligned;
    plan.final_fit = env_setting.check ? std::min(plan.requested_slots, aligned) : plan.requested_slots;
    plan.clamped = plan.final_fit < plan.requested_slots;
    return plan;
}

}  // namespace strata::core
