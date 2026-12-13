#pragma once
/// @file strata/fork/q36_kv_adapter.cuh
/// Fork-owned host-memory, GDN checkpoint, and exact spec-sampling helpers for `engine/src/qwen35/q36_engine.cu`.

#include "strata/core/conversation_memory.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/qwen35/host_pin.hpp"
#include "strata/qwen35/memory_policy.hpp"
#include "strata/qwen35/mtp_bounds.hpp"
#include "strata/qwen35/sampling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <random>
#include <vector>

namespace strata::fork {

/// Guarded pinned allocation for buffers the engine cannot run without; logs pin_exhausted_hint() on failure.
inline void q36_host_alloc_required(void** p, size_t bytes, unsigned flags, const char* what) {
    const cudaError_t e = strata::core::host_alloc_guarded(p, bytes, flags);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata-q36: %s pinned allocation (%.2f MiB) failed: %s; %s\n",
                     what, (double) bytes / 1048576.0, cudaGetErrorString(e),
                     strata::core::pin_exhausted_hint().c_str());
        std::exit(1);
    }
}

/// Plans and logs GDN host checkpoint admission against available host RAM and expected expert arena size.
inline void q36_plan_and_log_gdn_checkpoints(int& ckpt_n, size_t ckpt_bytes, int n_sess, size_t total_exp, size_t fr,
                                             int64_t ckpt_every, int ckpt_layers, size_t ckpt_conv_bytes,
                                             size_t ckpt_S_bytes, size_t ckpt_h_bytes) {
    if (ckpt_bytes == 0) return;
    const uint64_t est_arena = total_exp > fr ? (uint64_t) total_exp : 0;
    const uint64_t host_floor = (1024ull << 20);   // 1 GiB OS + staging headroom
    const auto hm = strata::core::sample_host_memory();
    const strata::qwen35::GdnCkptPlan cp = strata::qwen35::plan_gdn_checkpoints(
        ckpt_n, (uint64_t) ckpt_bytes, n_sess,
        hm ? std::optional<uint64_t>(hm->available) : std::nullopt,
        est_arena + host_floor);
    if (cp.shrunk) {
        std::fprintf(stderr, "strata-q36: GDN checkpoints shrunk from %d to %d per session (%.2f MiB -> %.2f MiB "
                     "across %d session(s)) to fit available host RAM (%.2f GiB, %s)\n",
                     cp.requested_n, cp.admitted_n,
                     (double) cp.requested_bytes / (1 << 20), (double) cp.total_bytes / (1 << 20), n_sess,
                     hm ? (double) hm->available / (double) (1ull << 30) : 0.0,
                     hm ? strata::core::memory_source_name(hm->source) : "unknown");
        ckpt_n = cp.admitted_n;
    }
    if (ckpt_n > 0) {
        std::fprintf(stderr, "strata-q36: GDN checkpoints: %d per session x %.2f MiB host (%.2f MiB in all "
                     "for %d session(s)) every %lld tokens; %d GDN layers, conv %zu B + S %zu B + hlast %zu B each\n",
                     ckpt_n, (double) ckpt_bytes / (1 << 20),
                     (double) ((uint64_t) ckpt_bytes * (uint64_t) ckpt_n * (uint64_t) n_sess) / (1 << 20), n_sess,
                     (long long) ckpt_every, ckpt_layers, ckpt_conv_bytes, ckpt_S_bytes, ckpt_h_bytes);
    }
}

/// Applies `--memory-limit-mib` or `STRATA_MEMORY_LIMIT_MIB` and logs the effective host memory view.
inline void q36_apply_memory_limit(int64_t& memory_limit_mib) {
    if (memory_limit_mib == 0) {
        if (const char* env = std::getenv("STRATA_MEMORY_LIMIT_MIB"); env != nullptr && *env != '\0') {
            char* end = nullptr;
            const long long parsed = std::strtoll(env, &end, 10);
            if (end != env && *end == '\0' && parsed > 0) memory_limit_mib = (int64_t) parsed;
        }
    }
    if (memory_limit_mib > 0) {
        strata::core::set_memory_limit_bytes((uint64_t) memory_limit_mib << 20);
        if (const auto hm = strata::core::sample_host_memory()) {
            std::fprintf(stderr, "strata-q36: host memory limit %lld MiB: %.2f GiB available (%s)\n",
                         (long long) memory_limit_mib, (double) hm->available / (double) (1ull << 30),
                         strata::core::memory_source_name(hm->source));
        }
    }
}

/// Stateful host-side verifier for Q36 MTP speculative steps (penalized greedy & exact speculative sampling).
template <class EngineT>
struct Q36SpecRepicker {
    EngineT& E;
    const strata::qwen35::Sampling& smp;
    const std::vector<int32_t>& hist;
    const std::vector<int32_t>& drafts;
    std::vector<float>& lg;
    std::mt19937_64& rng;
    std::vector<int32_t> spec_h;
    strata::qwen35::Dist spec_dist;

    std::function<int32_t(int)> greedy_fn;
    std::function<int32_t(int)> sampled_fn;

    Q36SpecRepicker(EngineT& engine, const strata::qwen35::Sampling& sampling,
                    const std::vector<int32_t>& history, const std::vector<int32_t>& draft_vec,
                    std::vector<float>& logits, std::mt19937_64& prng)
        : E(engine), smp(sampling), hist(history), drafts(draft_vec), lg(logits), rng(prng) {
        greedy_fn = [this](int r) -> int32_t {
            if (r == 0) {
                spec_h = hist;
                spec_h.insert(spec_h.end(), drafts.begin(), drafts.end());
            }
            E.host_logits_row(r, lg);
            strata::qwen35::apply_penalties(lg, smp, spec_h.data(), hist.size() + (size_t) r);
            return (int32_t) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        };
        sampled_fn = [this](int r) -> int32_t {
            if (r == 0) {
                spec_h = hist;
                spec_h.insert(spec_h.end(), drafts.begin(), drafts.end());
            }
            E.host_logits_row(r, lg);
            return (int32_t) strata::qwen35::spec_row(
                lg, smp, spec_h.data(), hist.size() + (size_t) r,
                r < (int) drafts.size() ? drafts[(size_t) r] : -1, rng, spec_dist);
        };
    }

    const std::function<int32_t(int)>* pick_for_request() const {
        if (!smp.needs_logits()) return nullptr;
        return smp.temperature > 0.f ? &sampled_fn : &greedy_fn;
    }
};

} // namespace strata::fork
