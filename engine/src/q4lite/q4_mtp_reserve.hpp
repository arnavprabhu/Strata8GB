// src/q4lite/q4_mtp_reserve.hpp - the card memory a start with the MTP drafter must keep free of experts, computed from the settings actually chosen (chunk, context, --parallel slots), and the
// ladder the engine walks when the card cannot hold it: fewer slots, then a smaller chunk, then no drafter.  No GPU here (unit test: tests/q4lite/q4_mtp_reserve_test.cpp).
//
// The experts take the card down to --vram-reserve; everything the run allocates afterwards comes out of that reserve:
//   the drafter's weights (203 MiB) and experts (254 MiB), its scratch + KV (Q4Mtp::init), the verify-window graphs, the forward graphs and the engine's prefill workspace (gdn / int8 GEMM), the
//   driver's own pages.  The old fixed 1000 MiB was measured with chunk 256 and a short context on a 12 GB RTX 3060.  Measured since (engine 0.1.75.1, Linux, CUDA 12.8, int8 KV, the Control's argv):
//   - the drafter's scratch + KV is exact (the engine prints "MTP: ... scratch + KV N MiB"): 140 MiB at chunk 256 / context 8192, 309 at 256 / 131072, 472 at 1024 / 8192, 641 at 1024 / 131072,
//     849 at 256 / 524288, 1181 at 1024 / 524288 = 140 + 0.4323 MiB per chunk token above 256 + 0.001374 MiB per context token above 8192;
//   - the rest was found by lowering --vram-reserve until a start with a 1085 and a 16384 token request failed (the least reserve that ran, with the drafter's scratch + KV subtracted):
//     RTX 4090 Balanced, chunk 1024: 1350 - 641 = 709; chunk 768: 1175 - 531 = 644; chunk 512: 1050 - 420 = 630; RTX 4060 Ti 16 GB Ultra, chunk 512: 1150 - 420 = 730;
//     RTX 3060 12 GB Balanced, chunk 256: 1100 - 309 = 791  (that is the weights and experts 457 + graphs and workspace 170 - 335: more on the cards whose experts live in RAM).
// So: reserve = scratch + KV + 457 + graphs (350 + 0.07 MiB per chunk token above 256) + slots + a safety margin.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

constexpr double kMtpWeightsMib = 203.0 + 254.0;   // the drafter's weights and its experts (printed by "MTP: weights 203 MiB, experts 254 MiB")
constexpr double kMtpWeightsQ8Mib = 54.0 + 254.0 + 52.0; // Q8_G64 MTP trunk (54 MiB) + experts (254 MiB) + BPE Q4_G64 draft head (52 MiB)
constexpr double kMtpGraphsMib = 350.0;            // verify-window graphs, forward graphs, prefill workspace at chunk 256 (worst measured card: 335)
constexpr double kMtpGraphsPerTokenMib = 0.07;     // the same, per chunk token above 256 (measured slope 0.5 MiB per token in all, 0.4323 of it the drafter's scratch)
constexpr double kMtpSlotMib = 300.0;            // per --parallel slot beyond the first, kept free after the experts (RTX 5090 Ultra, chunk 1024: --parallel 3 needs 1450 - 1600 MiB, --parallel 1 runs with 1000: 225 - 300 per slot)
constexpr double kMtpMarginMib = 143.0;            // safety margin: the tightest measured card (RTX 3060) ran with 50 MiB to spare at 1150, this keeps about 100 MiB

// STRATA_HALO_Q4 fast form takes a 4096-token prefill chunk (q4_main.cpp, CHUNK4K).  The workspaces it allocates lazily AFTER the experts (halo_q8_quant buffers, the dense_gemm splits, the int8
// prefill scratch) are not in the measurements above (chunk <= 1024, CUDA): MiB per chunk token above 256, to be added to the reserve through the `lazy_per_token_mib` argument of q4_mtp_plan (0 = the stock plan).
// REVIEW-STRIX M4; calibrated on the Strix Halo (phaseA-tests/rel0176/gate-strix/RESULTS.md).
constexpr double kHaloLazyPerTokenMib = 0.5;

// MiB of the drafter's scratch + KV (Q4Mtp::init) for a prefill chunk of `chunk` tokens and a context of `ctx` tokens.
inline double q4_mtp_arena_mib(int chunk, long long ctx) {
    const double c = static_cast<double>(std::max(chunk, 16)), x = static_cast<double>(std::max<long long>(ctx, 4));
    return 140.0 + 0.4323 * (c - 256.0) + 0.001374 * (x - 8192.0);
}

// The VRAM reserve (MiB) a start with the MTP drafter needs: never below the old fixed 1000.
inline uint64_t q4_mtp_reserve_mib(int chunk, long long ctx, int slots = 1, double lazy_per_token_mib = 0.0) {
    const double extra_chunk = std::max(0.0, static_cast<double>(chunk) - 256.0) * (kMtpGraphsPerTokenMib + lazy_per_token_mib);
    const double r = std::ceil(q4_mtp_arena_mib(chunk, ctx) + kMtpWeightsMib + kMtpGraphsMib + extra_chunk + kMtpSlotMib * std::max(0, slots - 1) + kMtpMarginMib);
    return static_cast<uint64_t>(std::max(1000.0, r));
}

// Blackwell Q8_G64 MTP reserve (replaces 203 MiB FP32 trunk with 54 MiB Q8_G64 -> saves 149 MiB!).
inline uint64_t q4_mtp_reserve_mib_bw(int chunk, long long ctx, int slots, bool q8_trunk) {
    if (!q8_trunk) return q4_mtp_reserve_mib(chunk, ctx, slots);
    const double extra_chunk = std::max(0.0, static_cast<double>(chunk) - 256.0) * kMtpGraphsPerTokenMib;
    const double r = std::ceil(q4_mtp_arena_mib(chunk, ctx) + kMtpWeightsQ8Mib + kMtpGraphsMib + extra_chunk + kMtpSlotMib * std::max(0, slots - 1) + kMtpMarginMib);
    return static_cast<uint64_t>(std::max(850.0, r));
}

// Blackwell DFlash2 reserve: pack weights (~145 MiB) + 5-layer KV ring & scratch (~85 MiB) = ~230 MiB
// (0 MiB extra draft head VRAM because Ultra.strata's q4_vhead_bw S8_K bit-plane head is reused!), plus post-expert
// enable_taps (d_taps + d_taps_win in q4_engine.cu) and BwGpuSuffixIndex (q4_tree_bw.cu) buffers, plus engine graphs/margin.
constexpr double kDflash2WeightsAndScratchMib = 230.0;
constexpr int kDflash2DefaultTaps = 5;           // default Q4Dflash2 taps_ = {19, 23, 27, 31, 35}
constexpr int kDflash2HiddenDim = 2048;          // Qwen4-35B-A3B hidden dim D
constexpr double kDflash2SuffixTablesMib = 3.5;  // BwGpuSuffixIndex: 65536 * (8 + 1 + 4 + 1) * 4 B = 3.5 MiB
constexpr uint64_t kDflash2MinGpuEmbedTotalMib = 10240;  // >= 10 GiB card floor: keeps embed_tokens on host on 8 GB GPUs, on GPU on 12 GB+ GPUs
constexpr uint64_t kDflash2MinGpuEmbedFreeMib = 8192;    // > 8 GiB free VRAM required to keep 520 MiB embed_tokens GPU-resident for DFlash2

// Whether DFlash2 may keep the 520 MiB embed_tokens table in VRAM on partial-VRAM (< 20 GiB) cards.
// Returns false on 8 GB GPUs (7,807 MiB allocatable) and low-free-VRAM conditions; true on 12 GB / 16 GB+ GPUs with headroom.
inline bool q4_dflash2_allow_gpu_embed(uint64_t total_mib, uint64_t free_mib) {
    if (total_mib > 0 && total_mib < kDflash2MinGpuEmbedTotalMib) return false;
    return free_mib >= kDflash2MinGpuEmbedFreeMib;
}

// Exact enable_taps allocation in MiB (q4_engine.cu: d_taps [max_tokens * n_taps * D] + d_taps_win [16 * n_taps * D] floats).
inline double q4_dflash2_taps_mib(int chunk, int n_taps = kDflash2DefaultTaps, int hidden_dim = kDflash2HiddenDim) {
    const uint64_t rows = static_cast<uint64_t>(std::max(1, chunk)) + 16ULL;
    const uint64_t bytes = rows * static_cast<uint64_t>(std::max(1, n_taps)) * static_cast<uint64_t>(std::max(1, hidden_dim)) * sizeof(float);
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

// Exact BwGpuSuffixIndex allocation in MiB (q4_tree_bw.cu: 3.5 MiB hash tables + max(max_ctx, 32768) * 4 B ring).
inline double q4_dflash2_suffix_mib(long long max_ctx) {
    const uint64_t ring_cap = static_cast<uint64_t>(std::max<long long>(max_ctx, 32768));
    return kDflash2SuffixTablesMib + static_cast<double>(ring_cap * sizeof(int32_t)) / (1024.0 * 1024.0);
}

// Incremental VRAM (MiB) DFlash2 adds on top of an already-reserved MTP drafter (weights/scratch + taps + suffix index).
inline uint64_t q4_dflash2_extra_reserve_mib(int chunk, long long max_ctx = 8192) {
    return static_cast<uint64_t>(std::ceil(kDflash2WeightsAndScratchMib + q4_dflash2_taps_mib(chunk) + q4_dflash2_suffix_mib(max_ctx)));
}

inline uint64_t q4_dflash2_reserve_mib(int chunk, int slots = 1, long long max_ctx = 8192) {
    const double extra_chunk = std::max(0.0, static_cast<double>(chunk) - 256.0) * kMtpGraphsPerTokenMib;
    const double r = std::ceil(kDflash2WeightsAndScratchMib + kMtpGraphsMib + extra_chunk +
                               q4_dflash2_taps_mib(chunk) + q4_dflash2_suffix_mib(max_ctx) +
                               kMtpSlotMib * std::max(0, slots - 1) + kMtpMarginMib);
    return static_cast<uint64_t>(std::max(720.0, r));
}

// What must stay on the card besides the experts when DFlash2 is enabled (optionally co-enabled with MTP).
inline uint64_t q4_dflash2_resident_mib(int chunk, long long max_ctx, int slots = 1, bool with_mtp = false, bool mtp_q8 = false) {
    const uint64_t res = with_mtp
        ? (q4_mtp_reserve_mib_bw(chunk, max_ctx, slots, mtp_q8) + q4_dflash2_extra_reserve_mib(chunk, max_ctx))
        : q4_dflash2_reserve_mib(chunk, slots, max_ctx);
    return static_cast<uint64_t>(3300.0 + 0.72 * chunk + 350.0 * std::max(0, slots - 1)) + res;
}

// What must stay on the card besides the experts: the dense trunk and the engine's own buffers (measured on a 4090: 3273 MiB + 0.72 MiB per chunk token, about 350 MiB per extra slot) plus the reserve.
inline uint64_t q4_mtp_resident_mib(int chunk, long long ctx, int slots, double lazy_per_token_mib = 0.0) {
    return static_cast<uint64_t>(3300.0 + 0.72 * chunk + 350.0 * std::max(0, slots - 1)) + q4_mtp_reserve_mib(chunk, ctx, slots, lazy_per_token_mib);
}

// STRATA_RDNA23's staged prefill experts (q4_engine.cu ensure_pf_stage): a VRAM stage buffer of `stage_mib` (STRATA_RDNA23_PF_STAGE_MB, default 160, at least 32) and the
// per-expert slab pointers (40 layers x 256 experts x 8 B: under 1 MiB), taken on the first prompt chunk of 16+ tokens, AFTER the experts took the card down to the reserve.
// Not one of the things the reserve above was measured for, so it comes on top of it: without it a 128K int8-KV start with the drafter kept only the 128 MiB stage
// headroom for KV growth and the prompt workspace.
inline uint64_t q4_rdna23_stage_reserve_mib(int stage_mib) { return static_cast<uint64_t>(std::max(32, stage_mib)) + 1; }

struct Q4MtpPlan {
    int chunk = 256;
    int slots = 1;
    uint64_t reserve_mib = 1000;
    bool drop_mtp = false;
    std::vector<std::string> notes;   // one line for each step the ladder took
};

// free_mib: the card's free memory before the engine allocates anything; model_mib: the size of the model file; chunk_explicit: --chunk / --max-tokens was given (it wins, until the last step);
// user_reserve_mib: the --vram-reserve in effect (a larger value wins).
// slots_small_chunk: the tier decodes slower with the drafter, --parallel slots and a chunk above 256 (measured on the Ultra tier, RTX 5090, 100 % of the experts on the card, --parallel 3: decode 193 tok/s
// at chunk 512 and 1024, 231 at chunk 256 and with one slot at any chunk; Compact and Balanced do not show it).
inline Q4MtpPlan q4_mtp_plan(uint64_t free_mib, uint64_t model_mib, int chunk, bool chunk_explicit, long long ctx, int slots, uint64_t user_reserve_mib, bool slots_small_chunk = false, double lazy_per_token_mib = 0.0) {
    Q4MtpPlan p;
    p.chunk = chunk;
    p.slots = std::max(1, slots);
    auto line = [&](const std::string& s) { p.notes.push_back(s); };
    if (!chunk_explicit && slots_small_chunk && p.slots > 1 && p.chunk > 256) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (--parallel " + std::to_string(p.slots) + " with the drafter decodes slower on this tier with a bigger chunk)");
        p.chunk = 256;
    }
    // with the drafter a bigger chunk costs experts on the card (its scratch, its graphs and the engine's buffers all grow with it): when the model does not fit the card with 1.5 GiB to spare, part of
    // the experts live in RAM anyway and every expert kept on the card is worth more than the faster prompt (RTX 4090 Ultra: chunk 1024 keeps 74.8 % of the experts on the card, 256 keeps 78.5 %)
    if (!chunk_explicit && p.chunk > 256 && free_mib > 0 && free_mib < model_mib + 1500) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (the model does not fit the card's " + std::to_string(free_mib) + " MiB free memory: a bigger chunk would cost experts on the card)");
        p.chunk = 256;
    }
    auto fits = [&](int c, int s) { return free_mib == 0 || q4_mtp_resident_mib(c, ctx, s, lazy_per_token_mib) <= free_mib; };
    if (!fits(p.chunk, p.slots)) {   // 1. fewer slots
        int s = p.slots;
        while (s > 1 && !fits(p.chunk, s)) --s;
        if (s < p.slots) { line("parallel " + std::to_string(p.slots) + " -> " + std::to_string(s) + " (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold more slots with the drafter)"); p.slots = s; }
    }
    if (!fits(p.chunk, p.slots) && !chunk_explicit) {   // 2. a smaller chunk
        int c = p.chunk;
        while (c > 256 && !fits(c, p.slots)) c /= 2;
        if (c < p.chunk) { line("prefill chunk " + std::to_string(p.chunk) + " -> " + std::to_string(c) + " (the card's " + std::to_string(free_mib) + " MiB free memory is short for the drafter)"); p.chunk = c; }
    }
    if (!fits(p.chunk, p.slots)) {   // 3. no drafter
        line("MTP drafter off (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold it beside the trunk at chunk " + std::to_string(p.chunk) + ")");
        p.drop_mtp = true;
        return p;
    }
    p.reserve_mib = std::max<uint64_t>(user_reserve_mib, q4_mtp_reserve_mib(p.chunk, ctx, p.slots, lazy_per_token_mib));
    if (p.reserve_mib > user_reserve_mib)
        line("VRAM reserve " + std::to_string(user_reserve_mib) + " -> " + std::to_string(p.reserve_mib) + " MiB for the MTP drafter (prefill chunk " + std::to_string(p.chunk) + ", context " + std::to_string(ctx) + ", " +
             std::to_string(p.slots) + " slot" + (p.slots > 1 ? "s" : "") + ")");
    return p;
}

struct Q4Dflash2Plan {
    int chunk = 256;
    int slots = 1;
    uint64_t reserve_mib = 720;
    bool drop_dflash2 = false;
    std::vector<std::string> notes;   // one line for each step the ladder took
};

// Mirrors q4_mtp_plan for the DFlash2 drafter (optionally co-enabled with MTP).
// Checks host-only embeddings first (Q4Dflash2::init requires GPU-resident embed_tokens), then walks the
// 3-step ladder when free VRAM cannot hold DFlash2 beside the trunk: shrink slots, shrink chunk, then drop DFlash2.
// Preserves chunk and slots unchanged on 12 GB+ GPUs whenever DFlash2 already fits in VRAM.
inline Q4Dflash2Plan q4_dflash2_plan(uint64_t free_mib, uint64_t model_mib, int chunk, bool chunk_explicit, long long max_ctx,
                                     int slots, uint64_t user_reserve_mib, bool embed_on_host = false,
                                     bool with_mtp = false, bool mtp_q8 = false) {
    (void)model_mib;
    Q4Dflash2Plan p;
    p.chunk = chunk;
    p.slots = std::max(1, slots);
    p.reserve_mib = user_reserve_mib;
    auto line = [&](const std::string& s) { p.notes.push_back(s); };
    if (embed_on_host) {
        line("DFlash2 drafter off (requires GPU-resident embed_tokens; keeping embed_tokens on the host for this card's memory budget)");
        p.drop_dflash2 = true;
        return p;
    }
    auto need_reserve = [&](int c, int s) -> uint64_t {
        if (with_mtp) return q4_mtp_reserve_mib_bw(c, max_ctx, s, mtp_q8) + q4_dflash2_extra_reserve_mib(c, max_ctx);
        return q4_dflash2_reserve_mib(c, s, max_ctx);
    };
    auto fits = [&](int c, int s) -> bool {
        return free_mib == 0 || q4_dflash2_resident_mib(c, max_ctx, s, with_mtp, mtp_q8) <= free_mib;
    };
    if (!fits(p.chunk, p.slots)) {   // 1. fewer slots
        int s = p.slots;
        while (s > 1 && !fits(p.chunk, s)) --s;
        if (s < p.slots) {
            line("parallel " + std::to_string(p.slots) + " -> " + std::to_string(s) + " (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold more slots with DFlash2)");
            p.slots = s;
        }
    }
    if (!fits(p.chunk, p.slots) && !chunk_explicit) {   // 2. a smaller chunk
        int c = p.chunk;
        while (c > 256 && !fits(c, p.slots)) c = std::max(256, c / 2);
        if (c < p.chunk) {
            line("prefill chunk " + std::to_string(p.chunk) + " -> " + std::to_string(c) + " (the card's " + std::to_string(free_mib) + " MiB free memory is short for DFlash2)");
            p.chunk = c;
        }
    }
    if (!fits(p.chunk, p.slots)) {   // 3. no drafter
        line("DFlash2 drafter off (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold it beside the trunk at chunk " + std::to_string(p.chunk) + ")");
        p.drop_dflash2 = true;
        return p;
    }
    const uint64_t req = need_reserve(p.chunk, p.slots);
    p.reserve_mib = std::max<uint64_t>(user_reserve_mib, req);
    if (p.reserve_mib > user_reserve_mib) {
        line("VRAM reserve " + std::to_string(user_reserve_mib) + " -> " + std::to_string(p.reserve_mib) + " MiB for " +
             (with_mtp ? "MTP + DFlash2" : "DFlash2") + " (prefill chunk " + std::to_string(p.chunk) + ", context " +
             std::to_string(max_ctx) + ", " + std::to_string(p.slots) + " slot" + (p.slots > 1 ? "s" : "") + ")");
    }
    return p;
}

}  // namespace strata::q4lite
