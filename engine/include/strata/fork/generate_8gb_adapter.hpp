#pragma once
/// @file strata/fork/generate_8gb_adapter.hpp
/// Fork-owned 8GB / low-VRAM / DFlash2 adapter helpers for `engine/src/program/generate.cpp`.
///
/// Consolidates fork-only includes and startup/runtime glue (batch slot RAM budget planning,
/// unified adaptive cache policy + profile pinning, CPU prefill share host-memory gate, and
/// DFlash2 PLE prefetch) into single-entry inline helpers so upstream `generate.cpp` stays minimal.

#include "strata/core/adapt_cache_policy.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/batch_ram_budget.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/dflash2_draft_limit.hpp"
#include "strata/core/dflash2_ple_prefetch.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/program/owned_prefill_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::fork {

/// Plans and logs the host RAM budget for `--batch` slot sessions, updating `fit` if clamped.
template <class Opts, class Geom>
inline void plan_and_log_batch_slot_ram(const Opts& o, const Geom& g, int stage_count, int& fit) {
    const strata::core::SlotRamReserveSetting res_setting =
        strata::core::parse_slot_ram_reserve_env(std::getenv("STRATA_SLOT_RAM_RESERVE_GIB"));
    const uint64_t slot_host = (uint64_t) strata::core::qsa_kv_host_bytes();
    strata::core::detail::HostMemory hm;
    if (!res_setting.check || slot_host == 0 || !strata::core::detail::host_available_memory(hm)) return;

    strata::core::BatchSlotRamInput in;
    in.available_bytes = (uint64_t) hm.available;
    in.slot_host_bytes = slot_host;
    if (!o.mmap_experts && o.shared_expert_arena.empty()) {
        const strata::kernels::cpu::ExpertLayout& xl = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            in.full_arena_bytes += (uint64_t) g.n_expert *
                                   (!xl.native || (size_t) l < xl.bytes.size() ? xl.blob_bytes(l) : xl.max_blob);
    }
    if (o.prompt_cache > 0 && o.conversation_cache_mib > 0)
        in.conversation_cache_bytes = (uint64_t) o.conversation_cache_mib << 20;
    if (!res_setting.explicit_env && (o.resident_budget > 0 || o.resident_cpu_experts || o.ram_keep > 0))
        in.resident_headroom_bytes = std::max(o.resident_headroom, o.ram_keep);
    else if (o.ram_keep > 0)
        in.resident_headroom_bytes = o.ram_keep;
    in.base_reserve_bytes = (uint64_t) (res_setting.reserve_gib * 1073741824.0);
    in.requested_slots = fit;
    in.stage_count = stage_count;
    in.enforce_ram_fit = res_setting.enforce_ram_fit;

    const strata::core::BatchSlotRamPlan plan = strata::core::plan_batch_slot_ram(in);
    const double later_gib = (double) (plan.optional_arena_bytes + plan.mandatory_later_bytes) / 1073741824.0;
    const double base_gib = (double) plan.effective_base_bytes / 1073741824.0;
    if (plan.clamped) {
        std::fprintf(stderr, "strata generate: WARNING: --batch %d: a slot's K/V takes %.2f GiB of pinned RAM, %.1f "
                             "GiB are available and the engine still reserves %.1f GiB (mandatory budgets / arena): "
                             "%d slot%s keep%s %.1f GiB free (a smaller --max-context makes a slot smaller; "
                             "STRATA_SLOT_RAM_RESERVE_GIB sets what stays free)\n",
                     o.batch, (double) slot_host / 1073741824.0, (double) in.available_bytes / 1073741824.0,
                     later_gib, plan.final_fit, plan.final_fit == 1 ? "" : "s",
                     plan.final_fit == 1 ? "s" : "", base_gib);
        fit = plan.final_fit;
    } else if (plan.ram_fit < fit) {
        std::fprintf(stderr, "strata generate: WARNING: --batch %d: a slot's K/V takes %.2f GiB of pinned RAM, %.1f "
                             "GiB are available and the engine still reserves %.1f GiB (mandatory budgets / arena): "
                             "only %d slot%s would keep %.1f GiB free, and the system may end the engine when memory "
                             "runs out.  All %d are carved as asked; a smaller --max-context makes a slot smaller, "
                             "and STRATA_SLOT_RAM_RESERVE_GIB=<GiB> carves only the slots that leave that much free\n",
                     o.batch, (double) slot_host / 1073741824.0, (double) in.available_bytes / 1073741824.0,
                     later_gib, plan.ram_fit, plan.ram_fit == 1 ? "" : "s", base_gib, o.batch);
    } else {
        std::fprintf(stderr, "strata generate: --batch %d: the slots' K/V takes %.2f GiB of pinned RAM each; %.1f "
                             "GiB are available, of which the engine still reserves %.1f GiB (+ %.1f GiB headroom)\n",
                     o.batch, (double) slot_host / 1073741824.0, (double) in.available_bytes / 1073741824.0,
                     later_gib, base_gib);
    }
}

/// Resolves and logs the unified startup adaptive expert-cache policy, returning `startup_pin_slots`.
template <class Opts>
inline int64_t apply_startup_adapt_cache_policy(Opts& o, int64_t live_gpu_slots, int64_t total_expert_pairs,
                                                bool all_experts_resident) {
    strata::core::AdaptCachePolicyInput pin_in;
    pin_in.adapt_every = o.adapt_every;
    pin_in.adapt_every_given = o.adapt_every_given;
    pin_in.adapt_swaps = o.adapt_swaps;
    pin_in.adapt_swaps_given = o.adapt_swaps_given;
    pin_in.adapt_decay = o.adapt_decay;
    pin_in.adapt_decay_given = o.adapt_decay_given;
    pin_in.resident_slots = live_gpu_slots;
    pin_in.total_experts = total_expert_pairs;
    pin_in.all_experts_resident = all_experts_resident;
    pin_in.adapt_mid_default = strata::core::adapt_mid_default_on();
    pin_in.adapt_mid_env = std::getenv("STRATA_ADAPT_MID");
    pin_in.tiny_cache_env = std::getenv("STRATA_TINY_CACHE");
    pin_in.pin_frac_env = std::getenv("STRATA_CACHE_PIN_FRAC");

    const int prev_ev = o.adapt_every, prev_sw = o.adapt_swaps;
    const float prev_dc = o.adapt_decay;
    const strata::core::AdaptCachePolicy policy = strata::core::resolve_adapt_cache_policy(pin_in);
    o.adapt_every = policy.adapt_every;
    o.adapt_swaps = policy.adapt_swaps;
    o.adapt_decay = policy.adapt_decay;

    if (policy.conflict_mid_vs_tiny) {
        std::fprintf(stderr, "strata generate: WARNING: both STRATA_TINY_CACHE=1 and STRATA_ADAPT_MID=1 are set "
                             "at %.1f%% expert cache coverage (15%%..25%% overlap): STRATA_ADAPT_MID=1 wins for "
                             "adaptive swaps (unset STRATA_ADAPT_MID or set STRATA_ADAPT_MID=0 for tiny-cache dampening)\n",
                     100.0 * policy.coverage);
    }
    if (policy.mid_coverage_applied &&
        (o.adapt_every != prev_ev || o.adapt_swaps != prev_sw || o.adapt_decay != prev_dc)) {
        std::fprintf(stderr, "strata generate: #4870 mid-coverage expert cache (%lld of %lld slots, %.1f%%): "
                             "adaptive defaults every %d -> %d, swaps %d -> %d, decay %.2f -> %.2f\n",
                     (long long) live_gpu_slots, (long long) total_expert_pairs,
                     100.0 * policy.coverage, prev_ev, o.adapt_every, prev_sw, o.adapt_swaps, prev_dc, o.adapt_decay);
    } else if (policy.tiny_cache_swaps_applied && o.adapt_swaps != prev_sw) {
        std::fprintf(stderr, "strata generate: tiny expert cache (%lld of %lld slots, %.1f%%): dampening adaptive swaps "
                             "%d -> %d to avoid PCIe thrashing (--adapt-swaps N overrides)\n",
                     (long long) live_gpu_slots, (long long) total_expert_pairs,
                     100.0 * policy.coverage, prev_sw, o.adapt_swaps);
    }
    return policy.pin_slots;
}

/// Builds the tiny-cache profile pinning mask and updates `fetch_pin_out`.
template <class Profile>
inline void init_profile_pinning(const Profile& profile, const std::vector<int32_t>& host_res,
                                 int64_t n_expert, int64_t total_expert_pairs, int64_t pin_slots,
                                 int64_t live_gpu_slots, std::vector<uint8_t>& pinned_pair,
                                 const uint8_t*& fetch_pin_out, const char* tag) {
    fetch_pin_out = nullptr;
    const int64_t pinned_ct = strata::core::build_pinned_pair_mask(
        profile, host_res, n_expert, total_expert_pairs, pin_slots, pinned_pair);
    if (pinned_ct > 0) {
        fetch_pin_out = pinned_pair.data();
        std::fprintf(stderr, "%s: tiny expert cache: pinned top %lld of %lld profile experts against eviction "
                             "(STRATA_CACHE_PIN_FRAC=0 turns it off)\n",
                     tag, (long long) pinned_ct, (long long) live_gpu_slots);
    }
}

/// Checks whether host memory permits arming the default / `auto` CPU prefill share (H11).
template <class Opts, class Geom, class Cache, class Src>
inline bool check_share_default_memory_ok(const Opts& o, const Geom& g, const Cache& xcache,
                                          const Src& src, bool is_file_src, int64_t paths) {
    namespace sr = strata::prefill::share_rules;
    sr::ShareMemory sm;
    const auto mem = strata::core::sample_host_memory();
    strata::core::detail::HostMemory hm;
    const bool have_raw = strata::core::detail::host_available_memory(hm);
    sr::set_share_ram(sm, mem ? mem->available : sr::kUnknown, have_raw ? hm.available : sr::kUnknown,
                      strata::core::memory_limit_bytes() != 0);
    if (have_raw) sm.avail_commit = hm.commit == ~uint64_t{0} ? sr::kUnknown : hm.commit;
    // the staged chunk is never larger than the prompt chunk (Prefill::init sizes cpu_x at min(chunk, the limit));
    // --prefill auto may still raise the chunk and the head alias may take up to 2,048 tokens, so those count in full
    const int64_t chunk_bound = o.prefill_auto ? 0
                              : o.prefill_head_alias ? std::max<int64_t>(o.prefill_chunk, 2048) : o.prefill_chunk;
    sm.buffer_bytes = sr::share_run_buffer_bytes(
        strata::prefill::Prefill::cpu_share_max_tokens(), chunk_bound,
        strata::prefill::Prefill::cpu_share_expert_width(),
        strata::prefill::Prefill::cpu_share_rows_max(),
        g.n_expert, g.n_embd, g.n_expert_used, paths);
    if (is_file_src) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (xcache.slot_of(l, e) < 0 && src.resident_blob(l, e) == nullptr && !src.transient(l, e))
                    sm.inplace_bytes += (uint64_t) lay.blob_bytes(l);
    }
    const auto v = sr::default_share_memory_verdict(sm);
    if (v.arm) return true;
    const char* ev = std::getenv("STRATA_PREFILL_CPU_SHARE");
    if (ev == nullptr)
        std::fprintf(stderr, "strata: the CPU prefill share is not armed by default: %s. Set an explicit fraction "
                             "(e.g. STRATA_PREFILL_CPU_SHARE=0.5) to force it anyway\n", v.why.c_str());
    else if (std::strcmp(ev, "auto") == 0)
        std::fprintf(stderr, "strata: STRATA_PREFILL_CPU_SHARE=auto is disarmed: %s. Set an explicit fraction "
                             "(e.g. STRATA_PREFILL_CPU_SHARE=0.5) to force it anyway\n", v.why.c_str());
    else if (std::atof(ev) > 0.0)
        std::fprintf(stderr, "strata: WARNING STRATA_PREFILL_CPU_SHARE=%s is set and kept, but %s: the share can slow "
                             "prompts or fail on a machine this short of memory (STRATA_PREFILL_CPU_SHARE=0 turns it off)\n",
                     ev, v.why.c_str());
    return false;
}

/// Stateful helper that overlaps anchor and draft PLE NVMe prefetches with DFlash2 GPU passes.
template <class Session>
struct Dflash2PlePrefetcher {
    const Session& ss;
    int32_t prev[2];
    bool enabled;

    explicit Dflash2PlePrefetcher(const Session& s)
        : ss(s), prev{s.ple_prev[0], s.ple_prev[1]}, enabled(s.ple.ready() && s.ple.table != nullptr) {}

    inline void prefetch_one(int32_t tok) {
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, prev, 1, ss.ple.consts, rows16);
        prev[0] = prev[1];
        prev[1] = tok;
        ss.ple.table->prefetch_rows(rows16);
    }

    inline void prefetch_drafts(const float* dprob, size_t n_drafts, const int32_t* drafts,
                                int df2_cap, double draft_conf, double spec_min_p) {
        const int n_pf = strata::core::dflash2_ple_prefetch_count(dprob, n_drafts, df2_cap, draft_conf, spec_min_p);
        for (int i = 0; i < n_pf; ++i) prefetch_one(drafts[i]);
    }
};

} // namespace strata::fork
