// src/q4lite/q4_attn_sizing.hpp - Pure-C++ host attention sizing, KV format state, and KV pool specs
// (no CUDA/HIP runtime dependency). Shared by CPU tests (q4_attn_sizing_test) and GPU attention (q4_attn.cu).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::q4lite {

struct AttnShape {
    int nh = 16, nkv = 2, hd = 256, n_rot = 64;
    int ixh = 4, ixd = 128, ixb = 4, ix_budget = 2048;
    int q_width() const { return nh * hd; }
    int kv_width() const { return nkv * hd; }
    int ix_width() const { return (ixh + 1) * ixd; }
};

enum AttnKvFormat : int { kKvFp16 = 0, kKvInt8 = 1, kKvFp8 = 2, kKvK8V4 = 3, kKvQ4 = 4, kKvSeal4 = 5, kKvSeal2 = 6 };

// Process-wide KV format of every attention layer (set once before attn_state_bytes / attn_state_assign; default fp16).
// fp8 also flips the kernels' E4M3 switch. Returns false for an unknown value (or fp8 when STRATA_KV_FP8 is not built).
bool attn_set_kv_format(int fmt);
int attn_kv_format();
bool attn_parse_kv_format(const char* name, int& fmt);   // fp16 | int8 | fp8 | k8v4 | q4_0 | seal4 | seal2
const char* attn_kv_format_name(int fmt);

size_t attn_state_bytes(const AttnShape& s, int max_ctx);               // full state (16 B aligned parts)
size_t attn_state_bytes_ext(const AttnShape& s, int max_ctx);           // Q4-ELASTIC: without the K / V pools
size_t attn_state_bytes_ext_ix(const AttnShape& s, int max_ctx);        // Blackwell B4 fix: without K / V AND without ix_pooled
size_t attn_state_bytes_paged_meta(const AttnShape& s, int max_ctx);    // STRATA_HALO_Q4: paged-arena metadata only
bool attn_halo_two_pass_on();                                           // true when STRATA_HALO_Q4 fast two-pass INT8 indexing is active on the current device

// One KV array of an attention layer (the pools of the current KV format: fp16 2, int8 / fp8 4, q4_0 2, k8v4 3 arrays):
// bytes per position and for max_ctx positions.
struct KvPoolSpec { uint64_t per_cell = 0, full = 0, extra = 0; };
int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]);   // count, in the order attn_state_assign_ext takes the pools
int attn_kv_pool_specs_ext(const AttnShape& s, int max_ctx, KvPoolSpec out[5], bool elastic_ix);

// Per-call scratch for up to max_n tokens
struct AttnScratch {
    float* q = nullptr;                // [max_n][nh*hd]  normed + roped queries
    float* k = nullptr;                // [max_n][nkv*hd]
    float* qi = nullptr;               // [max_n][ixh*ixd]
    float* raw = nullptr;              // [max_n][ixd]
    int32_t* pos = nullptr;            // [max_n * nh]  rope positions per row
    int32_t* steps = nullptr;          // [max_n][4]
    float* sel_scores = nullptr;       // [sel_batch][max_blocks]
    int32_t* sel_ids = nullptr;        // [max_n][cap]
    float* attn = nullptr;             // [max_n][nh*hd]
    float* attn_scratch = nullptr;     // attn_batch x per-query split-K partials
    float* v_rot = nullptr;            // [max_n][nkv*hd] the rotated V of --kv k8v4 / q4_0 (null otherwise)
    void* tp_buf = nullptr;            // STRATA_HALO_Q4 (fast form): two-pass INT8 QSA scratch (null when switch off / exact / max_n < 16)
    int max_n = 0, max_blocks = 0, cap = 0, sel_batch = 256, attn_batch = 32;
};

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx);
bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& out);

}  // namespace strata::q4lite
