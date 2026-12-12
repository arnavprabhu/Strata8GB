// include/strata/fork/ple_overlap_pf.hpp - Strata8GB opt-in anchor-PLE prefetch overlap for DFlash2.
#pragma once

#include "strata/core/dflash2_ple_prefetch.hpp"
#include "strata/kernels/ngram.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::fork {

/// Cached runtime gate for anchor-PLE prefetch overlap (STRATA_PLE_OVERLAP_PF=1, default off).
inline bool ple_overlap_pf_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PLE_OVERLAP_PF");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

/// Overlap anchor token PLE NVMe prefetch with the DFlash2 GPU draft pass, then prefetch the
/// predicted draft window matching choose_window() (multiplicative draft_conf chain or spec_min_p).
template <int KDrafts, typename DraftFn>
inline bool draft_df2_overlap_pf(bool ple_ready, strata::kernels::PleTable* ple_table,
                                 const strata::kernels::PleConsts& ple_consts, const int32_t ple_prev[2],
                                 int32_t anchor_tok, int32_t* drafts, float* dprob, size_t n_drafts,
                                 int s_mtp, double draft_conf, double spec_min_p, DraftFn&& run_draft) {
    int32_t pf_prev[2] = {ple_prev[0], ple_prev[1]};
    const bool ple_pf_on = ple_ready && ple_table != nullptr;
    auto pf_one = [&](int32_t tok) {
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, pf_prev, 1, ple_consts, rows16);
        pf_prev[0] = pf_prev[1];
        pf_prev[1] = tok;
        ple_table->prefetch_rows(rows16);
    };
    if (ple_pf_on) pf_one(anchor_tok);
    int32_t dd[KDrafts];
    float pp[KDrafts];
    if (!run_draft(dd, pp)) return false;
    for (size_t i = 0; i < n_drafts && i < (size_t) KDrafts; ++i) {
        drafts[i] = dd[i];
        dprob[i] = pp[i];
    }
    if (ple_pf_on) {
        const int n_pf = strata::core::dflash2_ple_prefetch_count(dprob, n_drafts, s_mtp, draft_conf, spec_min_p);
        for (int i = 0; i < n_pf; ++i) pf_one(drafts[(size_t) i]);
    }
    return true;
}

}  // namespace strata::fork
