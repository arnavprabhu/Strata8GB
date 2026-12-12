// Unit and regression tests for DFlash2 effective draft cap unification.
// - CPU unit tests (always built): dflash2_effective_drafts() for unset, invalid, in-range,
//   out-of-range, and tree-mode cases, plus choose_window() under zero thresholds.
// - Synthetic DF2P GPU test (built when STRATA_TEST_DFLASH2_GPU=1; skips with exit code 77
//   when no CUDA/HIP device is present): checks zeroed tail outputs, trimmed logits_ VRAM in
//   bind_raw() and clone_bind(), and safe growth when toggling set_tree_mode(true).
#include "strata/core/dflash2_draft_limit.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_TEST_DFLASH2_GPU)
#include "strata/core/dflash2.hpp"
#include <cuda_runtime.h>
#include <filesystem>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif
#endif

static int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)

namespace {

void run_unit_tests() {
    using strata::core::dflash2_effective_drafts;
    using strata::core::dflash2_mask_outputs;
    using strata::spec::WindowRuleIn;
    using strata::spec::choose_window;

    constexpr int kDrafts = 7;

    // 1. Unset / zero / negative env cap falls back to ndraft.
    CHECK(dflash2_effective_drafts(kDrafts, false, 0) == kDrafts);
    CHECK(dflash2_effective_drafts(kDrafts, false, -1) == kDrafts);
    CHECK(dflash2_effective_drafts(kDrafts, false, -99) == kDrafts);
    CHECK(dflash2_effective_drafts(5, false, 0) == 5);
    CHECK(dflash2_effective_drafts(5, false, -3) == 5);

    // 2. In-range env cap trims linear mode to [1, ndraft - 1].
    CHECK(dflash2_effective_drafts(kDrafts, false, 1) == 1);
    CHECK(dflash2_effective_drafts(kDrafts, false, 3) == 3);
    CHECK(dflash2_effective_drafts(kDrafts, false, 5) == 5);
    CHECK(dflash2_effective_drafts(kDrafts, false, 6) == 6);
    CHECK(dflash2_effective_drafts(5, false, 3) == 3);

    // 3. Env cap >= ndraft preserves ndraft.
    CHECK(dflash2_effective_drafts(kDrafts, false, kDrafts) == kDrafts);
    CHECK(dflash2_effective_drafts(kDrafts, false, 12) == kDrafts);
    CHECK(dflash2_effective_drafts(4, false, 4) == 4);
    CHECK(dflash2_effective_drafts(4, false, 7) == 4);

    // 4. Tree mode always ignores STRATA_DF2_MAX_DRAFTS.
    CHECK(dflash2_effective_drafts(kDrafts, true, 0) == kDrafts);
    CHECK(dflash2_effective_drafts(kDrafts, true, 1) == kDrafts);
    CHECK(dflash2_effective_drafts(kDrafts, true, 3) == kDrafts);
    CHECK(dflash2_effective_drafts(5, true, 2) == 5);

    // 5. choose_window() under zero thresholds (spec_min_p == 0, draft_conf == 0) respects df2_cap.
    {
        const int S_mtp = 8;
        const int eff = dflash2_effective_drafts(kDrafts, false, 3);
        const int df2_cap = std::min(S_mtp, eff + 1);
        CHECK(df2_cap == 4);

        const float probs[kDrafts] = {0.9f, 0.8f, 0.7f, 0.0f, 0.0f, 0.0f, 0.0f};
        WindowRuleIn wr;
        wr.use_mtp = true;
        wr.draft_on = true;
        wr.df2_active = true;
        wr.spec_cost = true;
        wr.first_window = false;
        wr.chain_rows = 1;
        wr.cap = df2_cap;
        wr.start = df2_cap;
        wr.spec_min_p = 0.0;
        wr.draft_conf = 0.0;
        wr.dprob = probs;
        CHECK(choose_window(wr) == 4);

        // Even if probabilities were stale/non-zero in tail slots, df2_cap still bounds the window.
        const float stale_probs[kDrafts] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        wr.dprob = stale_probs;
        wr.spec_min_p = 0.1;
        CHECK(choose_window(wr) == 4);
        wr.spec_min_p = 0.0;
        wr.draft_conf = 0.1;
        CHECK(choose_window(wr) == 4);
    }

    // 6. Output masking zeroes trimmed tail slots even with -1 sentinels and stale probabilities.
    {
        volatile int32_t raw_tok[kDrafts] = {42, 43, 44, -1, -1, -1, -1};
        volatile float raw_prob[kDrafts] = {0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f};
        int32_t drafts[kDrafts] = {7, 7, 7, 7, 7, 7, 7};
        float probs[kDrafts] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        dflash2_mask_outputs(kDrafts, 3, raw_tok, raw_prob, drafts, probs);
        CHECK(drafts[0] == 42 && drafts[1] == 43 && drafts[2] == 44);
        CHECK(probs[0] == 0.8f && probs[1] == 0.7f && probs[2] == 0.6f);
        for (int i = 3; i < kDrafts; ++i) {
            CHECK(drafts[i] == 0);
            CHECK(probs[i] == 0.0f);
        }
    }
}

#if defined(STRATA_TEST_DFLASH2_GPU)

bool write_synthetic_df2p(const std::string& path, int vocab) {
    constexpr int N = 512, L = 1, NH = 4, NKV = 1, HD = 128, I = 512, GROUP = 16, RANK = 256;
    constexpr int CONV_STRIDE = 4 * (N / GROUP);
    std::string index =
        "cfg hidden 512\n"
        "cfg layers 1\n"
        "cfg heads 4\n"
        "cfg kv_heads 1\n"
        "cfg head_dim 128\n"
        "cfg inter 512\n"
        "cfg window 64\n"
        "cfg rope_theta 10000\n"
        "cfg eps 1e-6\n"
        "cfg conv_group 16\n"
        "cfg rank 256\n"
        "cfg mask_token 1\n"
        "cfg vocab " + std::to_string(vocab) + "\n"
        "cfg taps 0\n";
    uint64_t off = 0;
    auto add_tensor = [&](const std::string& name, const char* dtype, int rows, int cols) {
        const uint64_t ne = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
        uint64_t bytes = 0;
        if (std::strcmp(dtype, "q4_0") == 0) bytes = (ne / 32u) * 18u;
        else if (std::strcmp(dtype, "bf16") == 0) bytes = ne * 2u;
        else bytes = ne * 4u;
        index += "t " + name + " " + dtype + " " + std::to_string(rows) + " " + std::to_string(cols) + " " +
                 std::to_string(off) + " " + std::to_string(bytes) + "\n";
        off = (off + bytes + 15u) & ~uint64_t{15u};
    };
    add_tensor("fc.weight", "q4_0", N, N);
    add_tensor("hidden_norm.weight", "f32", 1, N);
    add_tensor("norm.weight", "f32", 1, N);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_tensor(p + "attention_conv.kernel_projection.weight", "q4_0", CONV_STRIDE, N);
        add_tensor(p + "attention_conv.base_kernel", "f32", 1, 4 * N);
        add_tensor(p + "mlp_conv.kernel_projection.weight", "q4_0", CONV_STRIDE, N);
        add_tensor(p + "mlp_conv.base_kernel", "f32", 1, 4 * N);
        add_tensor(p + "input_layernorm.weight", "f32", 1, N);
        add_tensor(p + "post_attention_layernorm.weight", "f32", 1, N);
        add_tensor(p + "self_attn.q_norm.weight", "f32", 1, HD);
        add_tensor(p + "self_attn.k_norm.weight", "f32", 1, HD);
        add_tensor(p + "self_attn.q_proj.weight", "q4_0", NH * HD, N);
        add_tensor(p + "self_attn.k_proj.weight", "q4_0", NKV * HD, N);
        add_tensor(p + "self_attn.v_proj.weight", "q4_0", NKV * HD, N);
        add_tensor(p + "self_attn.o_proj.weight", "q4_0", N, NH * HD);
        add_tensor(p + "mlp.gate_proj.weight", "q4_0", I, N);
        add_tensor(p + "mlp.up_proj.weight", "q4_0", I, N);
        add_tensor(p + "mlp.down_proj.weight", "q4_0", N, I);
    }
    add_tensor("candidate_selector.hidden_projection.weight", "q4_0", RANK, N);
    add_tensor("candidate_selector.predecessor_codebook", "bf16", vocab, RANK);
    add_tensor("candidate_selector.successor_codebook", "bf16", vocab, RANK);

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {0x50324644u, 1u, static_cast<uint32_t>(index.size())};
    std::vector<uint8_t> zeros(static_cast<size_t>(off), 0u);
    const bool ok = std::fwrite(hdr, 4, 3, f) == 3 &&
                    std::fwrite(index.data(), 1, index.size(), f) == index.size() &&
                    std::fwrite(zeros.data(), 1, zeros.size(), f) == zeros.size();
    std::fclose(f);
    return ok;
}

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

int run_gpu_tests() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        (void) cudaGetLastError();
        std::printf("dflash2_max_drafts_test: no device, GPU checks skipped\n");
        return 77;
    }

    // Ensure STRATA_DF2_MAX_DRAFTS=3 is set before the first dflash2_env_max_drafts() call
    // (when launched directly outside CTest's ENVIRONMENT setting).
#ifndef _WIN32
    if (std::getenv("STRATA_DF2_MAX_DRAFTS") == nullptr) {
        ::setenv("STRATA_DF2_MAX_DRAFTS", "3", 1);
    }
#endif

    constexpr int N = 512;
    constexpr int kVocab = 256;
    constexpr int kCap = 3;
    constexpr int kDrafts = strata::core::Dflash2Drafter::kDrafts;

    long pid = 0;
#ifndef _WIN32
    pid = static_cast<long>(::getpid());
#endif
    const auto pack_path = std::filesystem::temp_directory_path() /
                           ("strata_df2_max_drafts_" + std::to_string(pid) + ".pack");
    TempFileGuard guard{pack_path};
    if (!write_synthetic_df2p(pack_path.string(), kVocab)) {
        std::fprintf(stderr, "failed to write synthetic pack\n");
        return 1;
    }

    const size_t row_bytes = static_cast<size_t>(N / 32) * 34u;  // GGML_Q8_0
    std::vector<uint8_t> h_head(static_cast<size_t>(kVocab) * row_bytes, 0u);
    for (int i = 0; i < kVocab; ++i) {
        const int col = (i * 31) % N;
        const size_t at = static_cast<size_t>(i) * row_bytes + static_cast<size_t>(col / 32) * 34u;
        h_head[at + 1] = 0x38u;  // fp16 0.5
        h_head[at + 2 + static_cast<size_t>(col % 32)] = static_cast<uint8_t>(1 + (i % 7));
    }
    uint8_t* d_head = nullptr;
    float* d_embed = nullptr;
    float* d_taps = nullptr;
    if (cudaMalloc((void**) &d_head, h_head.size()) != cudaSuccess ||
        cudaMalloc((void**) &d_embed, static_cast<size_t>(strata::core::Dflash2Drafter::kRows) * N * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_taps, static_cast<size_t>(strata::core::Dflash2Drafter::kRows) * N * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        if (d_head) cudaFree(d_head);
        if (d_embed) cudaFree(d_embed);
        if (d_taps) cudaFree(d_taps);
        return 1;
    }
    cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice);
    std::vector<float> h_ones(static_cast<size_t>(strata::core::Dflash2Drafter::kRows) * N, 0.25f);
    cudaMemcpy(d_embed, h_ones.data(), h_ones.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_taps, h_ones.data(), h_ones.size() * sizeof(float), cudaMemcpyHostToDevice);

    auto cleanup = [&]() {
        cudaFree(d_head);
        cudaFree(d_embed);
        cudaFree(d_taps);
    };

    std::string err;
    strata::core::Dflash2Drafter df2;
    strata::core::Dflash2Drafter clone;
    if (!df2.load(pack_path.string(), 0, err)) {
        std::fprintf(stderr, "df2.load failed: %s\n", err.c_str());
        cleanup();
        return 1;
    }
    CHECK(df2.effective_drafts() == kCap);

    // 1. bind_raw() allocates logits_ for effective_drafts() rows, not kDrafts.
    const uint64_t vram_before_bind = df2.vram_bytes();
    const bool bound = df2.bind_raw(
        [d_embed](const int32_t*, int n, float* out, cudaStream_t cs) {
            cudaMemcpyAsync(out, d_embed, static_cast<size_t>(n) * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        },
        d_head, /*GGML_Q8_0=*/8, kVocab, {}, err);
    CHECK(bound);
    const uint64_t expected_trimmed_logits = static_cast<uint64_t>(kCap) * static_cast<uint64_t>(kVocab) * 4u;
    const uint64_t expected_full_logits = static_cast<uint64_t>(kDrafts) * static_cast<uint64_t>(kVocab) * 4u;
    CHECK(df2.vram_bytes() - vram_before_bind == expected_trimmed_logits);

    // 2. clone_bind() also allocates logits_ for effective_drafts() rows.
    CHECK(clone.clone_alloc(df2, err));
    const uint64_t clone_vram_before = clone.vram_bytes();
    CHECK(clone.clone_bind(df2, err));
    CHECK(clone.effective_drafts() == kCap);
    CHECK(clone.vram_bytes() - clone_vram_before == expected_trimmed_logits);

    // 3. Linear draft() returns valid active slots and zeroed tail slots (0 / 0.0f).
    CHECK(df2.prepare(d_taps, err));
    int32_t drafts[kDrafts];
    float probs[kDrafts];
    for (int i = 0; i < kDrafts; ++i) { drafts[i] = -77; probs[i] = 9.0f; }
    CHECK(df2.draft(d_taps, 1, 0, 2, drafts, probs, err));
    for (int i = 0; i < kCap; ++i) {
        CHECK(drafts[i] >= 0 && drafts[i] < kVocab);
        CHECK(probs[i] >= 0.0f && probs[i] <= 1.0f);
    }
    for (int i = kCap; i < kDrafts; ++i) {
        CHECK(drafts[i] == 0);
        CHECK(probs[i] == 0.0f);
    }

    // 4. Enabling tree mode after bind() safely grows logits_ before capture/launch.
    const uint64_t vram_before_tree = df2.vram_bytes();
    df2.set_tree_mode(true, true);
    CHECK(df2.effective_drafts() == kDrafts);
    CHECK(df2.prepare(d_taps, err));
    CHECK(df2.vram_bytes() - vram_before_tree == expected_full_logits - expected_trimmed_logits);
    CHECK(df2.draft(d_taps, 1, 1, 2, drafts, probs, err));
    for (int i = 0; i < kDrafts; ++i) {
        CHECK(drafts[i] >= 0 && drafts[i] < kVocab);
        CHECK(probs[i] >= 0.0f && probs[i] <= 1.0f);
    }

    // 5. Switching back to non-tree mode re-applies the cap and masks tail slots without leaking stale probs.
    df2.set_tree_mode(false, true);
    CHECK(df2.effective_drafts() == kCap);
    CHECK(df2.draft(d_taps, 1, 2, 2, drafts, probs, err));
    for (int i = kCap; i < kDrafts; ++i) {
        CHECK(drafts[i] == 0);
        CHECK(probs[i] == 0.0f);
    }

    cleanup();
    return g_fail == 0 ? 0 : 1;
}

#endif  // STRATA_TEST_DFLASH2_GPU

}  // namespace

int main() {
    run_unit_tests();
    if (g_fail != 0) {
        std::fprintf(stderr, "dflash2_max_drafts_test: %d unit checks failed\n", g_fail);
        return 1;
    }
#if defined(STRATA_TEST_DFLASH2_GPU)
    const int gpu_rc = run_gpu_tests();
    if (gpu_rc != 0) return gpu_rc;
#endif
    std::printf("dflash2_max_drafts_test: ok\n");
    return 0;
}
