// src/q4lite/q4_attn_sizing.cpp - Pure-C++ host attention sizing, KV format state, and KV pool specs.
// Extracted from q4_attn.cu so CPU-only tests and GPU builds share one source of truth without CUDA/HIP headers.
#include "q4_attn_sizing.hpp"
#include "q4_halo.hpp"
#include "q4_qsa_two_pass.cuh"
#include "q4_r9700_pf.hpp"
#include "q4_sealkv_math.hpp"

#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <algorithm>
#include <string>

namespace strata::q4lite {
namespace K = strata::kernels;
namespace {

constexpr int kTail = 3;   // ixb - 1

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

int g_kv_fmt = kKvFp16;

inline bool kv_is_seal(int fmt) { return fmt == kKvSeal4 || fmt == kKvSeal2; }
inline int kv_seal_bits(int fmt) { return fmt == kKvSeal2 ? 2 : 4; }

K::QsaShapes qshapes(const AttnShape& s) {
    K::QsaShapes q = K::qsa_real_shapes();   // page_size 4
    q.n_head = s.nh; q.n_head_kv = s.nkv; q.head_dim = s.hd; q.n_rot = s.n_rot;
    q.idx_n_head = s.ixh; q.idx_dim = s.ixd; q.idx_block = s.ixb; q.idx_top_k = s.ix_budget;
    return q;
}

// The prompt path's decode-kernel attention runs in batches of this many queries (the scratch holds that many queries'
// partials).  Up to 32 on non-Halo, clamped to max_n (>= 1) so single-token worker scratches hold 1 query;
// STRATA_HALO_Q4 (exact and fast form, Strix Halo only): up to 256 per launch pair (STRATA_HALO_Q4_ATTN_BATCH overrides, 32..1024),
// also clamped to max_n (>= 1).
int attn_batch_of(int max_n) {
    if (r9700_pf_on()) {
        const int want = std::max(32, std::min(1024, r9700_pf_env_sub_int("STRATA_R9700_Q4_PF_ATTN_BATCH", 256)));
        return std::max(1, std::min(want, max_n));
    }
    if (!halo_q4_on()) return std::max(1, std::min(32, max_n));
    const int want = std::max(32, std::min(1024, halo_q4_env_sub_int("STRATA_HALO_Q4_ATTN_BATCH", 256)));
    return std::max(1, std::min(want, max_n));
}

bool halo_two_pass_on() {
    static const bool sub = halo_q4_env_sub("STRATA_HALO_Q4_TWO_PASS", true);
    return sub && halo_q4_fast();
}

size_t halo_ix_extra_bytes(size_t pages) {
    if (!halo_two_pass_on()) return 0;
    const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
    return al16((pages + 1) * sizeof(halo_qsa::HaloIxBlockI8)) + al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
}

size_t ward_ix_extra_bytes(int max_ctx) {
    return K::qsa_ward_lsa_enabled() ? al16((size_t) K::qsa_ward_state_bytes(max_ctx)) : 0;
}

// Bytes of the K/V pools of `pages` pages (4 cells each) per format; fp16 is the 2 x al16 it always was.
size_t kv_pool_bytes(const AttnShape& s, size_t pages, int fmt) {
    const size_t cells = pages * s.nkv * 4;
    if (kv_is_seal(fmt)) {
        const size_t seal_blocks = (pages * 4 + kSealBlockToks - 1) / kSealBlockToks;
        const size_t one = al16(seal_blocks * s.nkv * (s.hd / 128) * sealkv_block_bytes(kv_seal_bits(fmt)));
        return 2 * one;
    }
    if (fmt == kKvInt8 || fmt == kKvFp8) return 2 * al16(cells * s.hd) + 2 * al16(cells * (s.hd / 64) * 2);
    if (fmt == kKvQ4) return 2 * al16(cells * K::kv_q4_bytes_per_head(s.hd));
    if (fmt == kKvK8V4) return al16(cells * s.hd) + al16(cells * (s.hd / 64) * 2) + al16(cells * K::kv_q4_bytes_per_head(s.hd));
    return 2 * al16(cells * s.hd * 2);
}

}  // namespace

bool attn_set_kv_format(int fmt) {
    if (fmt < kKvFp16 || fmt > kKvSeal2 || (fmt == kKvFp8 && !K::kKvFp8Built)) return false;
    g_kv_fmt = fmt;
    K::kv_set_fp8(fmt == kKvFp8);
    return true;
}

int attn_kv_format() { return g_kv_fmt; }

bool attn_parse_kv_format(const char* name, int& fmt) {
    const std::string n = name ? name : "";
    if (n == "fp16") fmt = kKvFp16;
    else if (n == "int8") fmt = kKvInt8;
    else if (n == "fp8") fmt = kKvFp8;
    else if (n == "k8v4") fmt = kKvK8V4;
    else if (n == "q4_0" || n == "q4") fmt = kKvQ4;
    else if (n == "seal4") fmt = kKvSeal4;
    else if (n == "seal2") fmt = kKvSeal2;
    else return false;
    return true;
}

const char* attn_kv_format_name(int fmt) {
    return fmt == kKvInt8 ? "int8" : fmt == kKvFp8 ? "fp8" : fmt == kKvK8V4 ? "k8v4" :
           fmt == kKvQ4 ? "q4_0" : fmt == kKvSeal4 ? "seal4" : fmt == kKvSeal2 ? "seal2" : "fp16";
}

size_t attn_state_bytes(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    const size_t seal_aux = kv_is_seal(g_kv_fmt) ? sealkv_aux_bytes(s.nkv, s.hd) : 0;
    return kv_pool_bytes(s, pages, g_kv_fmt) + seal_aux + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 +
           halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

size_t attn_state_bytes_ext(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    const size_t seal_aux = kv_is_seal(g_kv_fmt) ? sealkv_aux_bytes(s.nkv, s.hd) : 0;
    return seal_aux + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 + halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

size_t attn_state_bytes_ext_ix(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    const size_t seal_aux = kv_is_seal(g_kv_fmt) ? sealkv_aux_bytes(s.nkv, s.hd) : 0;
    return seal_aux + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + 16 + ward_ix_extra_bytes(max_ctx);
}

size_t attn_state_bytes_paged_meta(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    return al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 + halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

bool attn_halo_two_pass_on() { return halo_two_pass_on(); }

int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]) {
    const uint64_t pos = (uint64_t) max_ctx;
    const uint64_t nkv = (uint64_t) s.nkv, hd = (uint64_t) s.hd;
    auto put = [&](int i, uint64_t per_cell) { out[i].per_cell = per_cell; out[i].full = per_cell * pos; };
    const uint64_t scale = nkv * (hd / 64) * 2, q4 = nkv * (uint64_t) K::kv_q4_bytes_per_head(s.hd);
    if (g_kv_fmt == kKvFp16) { put(0, nkv * hd * 2); put(1, nkv * hd * 2); return 2; }
    if (kv_is_seal(g_kv_fmt)) {
        const uint64_t per = (uint64_t) sealkv_per_cell_bytes(s.nkv, s.hd, kv_seal_bits(g_kv_fmt));
        const uint64_t pos16 = ((pos + kSealBlockToks - 1) / kSealBlockToks) * kSealBlockToks;
        out[0].per_cell = per; out[0].full = per * pos16;
        out[1].per_cell = per; out[1].full = per * pos16;
        return 2;
    }
    if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) { put(0, nkv * hd); put(1, nkv * hd); put(2, scale); put(3, scale); return 4; }
    if (g_kv_fmt == kKvQ4) { put(0, q4); put(1, q4); return 2; }
    put(0, nkv * hd); put(1, scale); put(2, q4); return 3;   // k8v4: K int8 + its scales, V q4_0
}

int attn_kv_pool_specs_ext(const AttnShape& s, int max_ctx, KvPoolSpec out[5], bool elastic_ix) {
    const int n = attn_kv_pool_specs(s, max_ctx, out);
    if (elastic_ix) {
        // ix_pooled: 1 float[ixd] per 4-token block -> ixd bytes per cell (512 B per 4-token page = 128 B/cell).
        // Reserve +64 blocks (32 KiB) extra so ix_pooled[n_bid] tail & TC 16-block score tiles never fault on 2 MiB boundaries (e.g. 16384 cells)!
        out[n].per_cell = (uint64_t) s.ixd;
        out[n].full = ((uint64_t) max_ctx / 4 + 1) * (uint64_t) s.ixd * 4;
        out[n].extra = 64ull * (uint64_t) s.ixd * 4;
        return n + 1;
    }
    return n;
}

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx) {
    const K::QsaShapes q = qshapes(s);
    const int cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    const int max_blocks = max_ctx / 4 + 2;
    const int sel_batch = std::max(1, std::min(256, max_n));
    const int attn_batch = attn_batch_of(max_n);
    const size_t attn_scr = (size_t) attn_batch * K::qsa_decode_attn_scratch_floats(cap, q) * 4;
    const size_t tp_extra = (max_n >= 16 && halo_two_pass_on()) ? al16(halo_qsa::two_pass_scratch_bytes(sel_batch, max_ctx)) : 0;
    return 2 * al16((size_t) max_n * s.q_width() * 4) + al16((size_t) max_n * s.kv_width() * 4) + al16((size_t) max_n * s.ixh * s.ixd * 4) +
           al16((size_t) max_n * s.ixd * 4) + al16((size_t) max_n * s.nh * 4) + al16((size_t) max_n * K::kStepCount * 4) + al16((size_t) sel_batch * max_blocks * 4) +
           al16((size_t) max_n * cap * 4) + al16(attn_scr) + ((g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) ? al16((size_t) max_n * s.kv_width() * 4) : 0) + tp_extra + 64;
}

bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& o) {
    if (!base) return false;
    const K::QsaShapes q = qshapes(s);
    o.max_n = max_n;
    o.cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    o.max_blocks = max_ctx / 4 + 2;
    o.sel_batch = std::max(1, std::min(256, max_n));
    o.attn_batch = attn_batch_of(max_n);
    uint8_t* p = (uint8_t*) base;
    o.q = (float*) p;      p += al16((size_t) max_n * s.q_width() * 4);
    o.attn = (float*) p;   p += al16((size_t) max_n * s.q_width() * 4);
    o.k = (float*) p;      p += al16((size_t) max_n * s.kv_width() * 4);
    o.qi = (float*) p;     p += al16((size_t) max_n * s.ixh * s.ixd * 4);
    o.raw = (float*) p;    p += al16((size_t) max_n * s.ixd * 4);
    o.pos = (int32_t*) p;  p += al16((size_t) max_n * s.nh * 4);
    o.steps = (int32_t*) p; p += al16((size_t) max_n * K::kStepCount * 4);
    o.sel_scores = (float*) p; p += al16((size_t) o.sel_batch * o.max_blocks * 4);
    o.sel_ids = (int32_t*) p;  p += al16((size_t) max_n * o.cap * 4);
    o.attn_scratch = (float*) p; p += al16((size_t) o.attn_batch * K::qsa_decode_attn_scratch_floats(o.cap, q) * 4);
    if (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) { o.v_rot = (float*) p; p += al16((size_t) max_n * s.kv_width() * 4); }
    else o.v_rot = nullptr;
    o.tp_buf = (max_n >= 16 && halo_two_pass_on()) ? (void*) p : nullptr;
    return true;
}

}  // namespace strata::q4lite
