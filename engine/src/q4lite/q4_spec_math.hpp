// src/q4lite/q4_spec_math.hpp - Host/device finite-check and normalization helpers for q4lite speculative probability kernels.
#pragma once

#include <cmath>

namespace strata::q4lite {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q4_SPEC_HD __host__ __device__
#else
#define STRATA_Q4_SPEC_HD
#endif

STRATA_Q4_SPEC_HD inline bool q4_spec_is_finite(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Normalize top-1 softmax probability from reduced exp-sum `sum` over `n` logits.
// Returns 0.0f when `n <= 0`, when any logit was non-finite, or when `sum` is non-finite or <= 0.0f.
// Clamps valid outputs to [0.0f, 1.0f].
STRATA_Q4_SPEC_HD inline float q4_top1_prob_from_sum(int n, float sum, bool any_nonfinite = false) {
    if (n <= 0 || any_nonfinite || !q4_spec_is_finite(sum) || !(sum > 0.0f)) {
        return 0.0f;
    }
    if (sum <= 1.0f) return 1.0f;
    const float p = 1.0f / sum;
    if (!q4_spec_is_finite(p) || p <= 0.0f) return 0.0f;
    return p > 1.0f ? 1.0f : p;
}

// Scalar host/device reference for one logits row lg[0..n) matching top1_prob_kernel's guard and normalization rule.
STRATA_Q4_SPEC_HD inline float q4_top1_prob_row(const float* lg, int n) {
    if (n <= 0 || lg == nullptr) return 0.0f;
    float mx = lg[0];
    if (!q4_spec_is_finite(mx)) return 0.0f;
    for (int i = 1; i < n; ++i) {
        const float x = lg[i];
        if (!q4_spec_is_finite(x)) return 0.0f;
        if (x > mx) mx = x;
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        sum += ::expf(lg[i] - mx);
#else
        sum += std::exp(lg[i] - mx);
#endif
    }
    return q4_top1_prob_from_sum(n, sum, false);
}

struct Q4ScreenTop2State {
    float best1;
    float best2;
    int id1;
    int id2;
};

STRATA_Q4_SPEC_HD inline Q4ScreenTop2State q4_screen_top2_empty() {
    Q4ScreenTop2State st;
    st.best1 = -INFINITY;
    st.best2 = -INFINITY;
    st.id1 = -1;
    st.id2 = -1;
    return st;
}

struct Q4ScreenTop2GateResult {
    int top1_id;
    int top2_id;
    float top1_prob;
    int cont;
};

STRATA_Q4_SPEC_HD inline bool q4_screen_candidate_better(float cand_v, int cand_id, float cur_v, int cur_id) {
    if (cand_id < 0 || !q4_spec_is_finite(cand_v)) return false;
    if (cur_id < 0 || !q4_spec_is_finite(cur_v)) return true;
    return cand_v > cur_v || (cand_v == cur_v && cand_id < cur_id);
}

STRATA_Q4_SPEC_HD inline void q4_screen_top2_insert(Q4ScreenTop2State& st, float v, int tok) {
    if (tok < 0 || !q4_spec_is_finite(v)) return;
    if (tok == st.id1) {
        if (v > st.best1) st.best1 = v;
        return;
    }
    if (q4_screen_candidate_better(v, tok, st.best1, st.id1)) {
        if (st.id1 >= 0 && q4_screen_candidate_better(st.best1, st.id1, st.best2, st.id2)) {
            st.best2 = st.best1;
            st.id2 = st.id1;
        }
        st.best1 = v;
        st.id1 = tok;
    } else if (tok == st.id2) {
        if (v > st.best2) st.best2 = v;
    } else if (q4_screen_candidate_better(v, tok, st.best2, st.id2)) {
        st.best2 = v;
        st.id2 = tok;
    }
}

STRATA_Q4_SPEC_HD inline void q4_screen_top2_merge(Q4ScreenTop2State& dst, const Q4ScreenTop2State& src) {
    q4_screen_top2_insert(dst, src.best1, src.id1);
    q4_screen_top2_insert(dst, src.best2, src.id2);
}

STRATA_Q4_SPEC_HD inline int q4_screen_minp_continue(float top1_prob, float min_p_thresh, bool has_valid_top1, bool any_nonfinite = false) {
    if (any_nonfinite || !has_valid_top1 || !q4_spec_is_finite(top1_prob) || !q4_spec_is_finite(min_p_thresh)) {
        return 0;
    }
    return top1_prob >= min_p_thresh ? 1 : 0;
}

// Scalar host/device reference matching k_halo_screen_top2_minp_gate: NUL token 188 masking
// (when screen_ids != nullptr), lowest-ID tie-breaking, finite guards, probability clamping, and min-p gating.
STRATA_Q4_SPEC_HD inline Q4ScreenTop2GateResult q4_screen_top2_minp_row(
    const float* screen_logits, const int* screen_ids, int n_screen, float min_p_thresh) {
    Q4ScreenTop2GateResult out{-1, -1, 0.0f, 0};
    if (n_screen <= 0 || screen_logits == nullptr) {
        return out;
    }
    const bool mask_nul = (screen_ids != nullptr);
    Q4ScreenTop2State top2 = q4_screen_top2_empty();
    bool any_nonfinite = false;
    int valid_count = 0;
    for (int r = 0; r < n_screen; ++r) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
        const float v = screen_logits[r];
        if (!q4_spec_is_finite(v)) {
            any_nonfinite = true;
            continue;
        }
        ++valid_count;
        q4_screen_top2_insert(top2, v, tok);
    }
    out.top1_id = top2.id1;
    out.top2_id = top2.id2;
    const bool has_valid_top1 = (top2.id1 >= 0 && q4_spec_is_finite(top2.best1));
    if (any_nonfinite || !has_valid_top1) {
        out.top1_prob = 0.0f;
        out.cont = 0;
        return out;
    }
    float esum = 0.0f;
    for (int r = 0; r < n_screen; ++r) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        esum += ::expf(screen_logits[r] - top2.best1);
#else
        esum += std::exp(screen_logits[r] - top2.best1);
#endif
    }
    out.top1_prob = q4_top1_prob_from_sum(valid_count, esum, any_nonfinite);
    out.cont = q4_screen_minp_continue(out.top1_prob, min_p_thresh, has_valid_top1, any_nonfinite);
    return out;
}

#undef STRATA_Q4_SPEC_HD

}  // namespace strata::q4lite
