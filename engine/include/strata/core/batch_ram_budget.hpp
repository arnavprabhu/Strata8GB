#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::core {

/// Inputs to multi-slot `--batch` host RAM admission before batch sessions pin host KV.
///
/// Separates the optional full-arena budget (which is dropped if the host will fall back to file-backed / resident
/// experts) from mandatory budgets such as `--conversation-cache-mib` and planned resident copy headroom so a small
/// host never collapses all later budgets to 8 GiB.
struct BatchSlotRamInput {
    uint64_t available_bytes = 0;          ///< effective available host RAM (honors cgroups and --memory-limit-mib)
    uint64_t slot_host_bytes = 0;          ///< pinned host KV bytes per batch slot
    uint64_t full_arena_bytes = 0;         ///< optional full expert arena bytes (0 when --mmap-experts or shared arena)
    uint64_t conversation_cache_bytes = 0; ///< mandatory explicit --conversation-cache-mib budget
    uint64_t resident_headroom_bytes = 0;  ///< mandatory planned resident copy headroom floor (0 if none)
    uint64_t base_reserve_bytes = uint64_t(8) << 30; ///< base OS/runtime reserve (default 8 GiB)
    int requested_slots = 0;               ///< requested --batch slot count
    int stage_count = 1;                   ///< number of pipeline stages (1 + stages.size())
    bool enforce_ram_fit = true;           ///< true by default; false only when STRATA_SLOT_RAM_RESERVE_GIB=0
};

struct BatchSlotRamPlan {
    uint64_t mandatory_later_bytes = 0;    ///< mandatory budgets preserved even when full arena does not fit
    uint64_t optional_arena_bytes = 0;     ///< full arena bytes reserved (0 if full arena exceeds available RAM)
    uint64_t effective_base_bytes = 0;     ///< max(base_reserve_bytes, resident_headroom_bytes)
    uint64_t total_reserve_bytes = 0;      ///< optional_arena_bytes + mandatory_later_bytes + effective_base_bytes
    int ram_fit = 0;                       ///< maximum slots that fit within available_bytes - total_reserve_bytes
    int final_fit = 0;                     ///< admitted slot count (clamped to ram_fit when enforce_ram_fit is true)
    bool clamped = false;                  ///< true when final_fit < requested_slots
};

inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

/// Parses STRATA_SLOT_RAM_RESERVE_GIB:
///   - unset or empty: default 8.0 GiB reserve, enforce ram_fit (true)
///   - positive value: that many GiB reserve, enforce ram_fit (true)
///   - 0 (or non-positive): advisory escape hatch, 8.0 GiB advisory reference, enforce ram_fit (false)
struct SlotRamReserveSetting {
    double reserve_gib = 8.0;
    bool explicit_env = false;
    bool enforce_ram_fit = true;
};

inline SlotRamReserveSetting parse_slot_ram_reserve_env(const char* env) {
    SlotRamReserveSetting s;
    if (env == nullptr || env[0] == '\0') return s;
    s.explicit_env = true;
    const double v = std::atof(env);
    if (v <= 0.0) {
        s.reserve_gib = 8.0;
        s.enforce_ram_fit = false;
    } else {
        s.reserve_gib = v;
        s.enforce_ram_fit = true;
    }
    return s;
}

inline BatchSlotRamPlan plan_batch_slot_ram(const BatchSlotRamInput& in) {
    BatchSlotRamPlan p;
    p.effective_base_bytes = std::max(in.base_reserve_bytes, in.resident_headroom_bytes);
    p.mandatory_later_bytes = in.conversation_cache_bytes;
    const uint64_t mandatory_total = saturating_add_u64(p.mandatory_later_bytes, p.effective_base_bytes);
    if (in.full_arena_bytes > 0 &&
        in.available_bytes >= saturating_add_u64(in.full_arena_bytes, mandatory_total)) {
        p.optional_arena_bytes = in.full_arena_bytes;
    }
    p.total_reserve_bytes = saturating_add_u64(p.optional_arena_bytes, mandatory_total);

    if (in.requested_slots <= 0) {
        p.ram_fit = 0;
        p.final_fit = 0;
        return p;
    }
    if (in.slot_host_bytes == 0) {
        p.ram_fit = in.requested_slots;
    } else if (in.available_bytes > p.total_reserve_bytes) {
        p.ram_fit = (int) std::min<uint64_t>((in.available_bytes - p.total_reserve_bytes) / in.slot_host_bytes,
                                             (uint64_t) in.requested_slots);
    } else {
        p.ram_fit = 0;
    }
    if (p.ram_fit < in.requested_slots && in.stage_count > 1 && p.ram_fit > in.stage_count) {
        p.ram_fit -= p.ram_fit % in.stage_count;
    }
    p.final_fit = in.enforce_ram_fit ? std::min(in.requested_slots, p.ram_fit) : in.requested_slots;
    p.clamped = p.final_fit < in.requested_slots;
    return p;
}

}  // namespace strata::core
