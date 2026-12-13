// tests/cuda/qi21_dit_alloc_test.cpp - regression tests for Qi21Dit workspace allocation rollback and
// to_f16_resident RAII cleanup (engine/src/image/dit/qi21_dit.cu), with the CUDA runtime mocked
// (tests/core/mock_cuda) so it runs without a GPU or model files under cpu-check, TSan, and ASan+UBSan.
#include "cuda_runtime.h"
#include "gguf_fixture.hpp"

// Include the production unit directly so tests can inspect Qi21Dit internal capacities, prefix state,
// and all 22 workspace pointers after allocation failures.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "../../src/image/dit/qi21_dit.cu"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_te_dequant_calls = 0;
int g_fail_te_dequant_on = -1;

void reset_mocks() {
    auto& c = strata_mock_cuda::counters();
    c.device_alloc_calls = 0;
    c.device_free_calls = 0;
    c.stream_sync_calls = 0;
    c.fail_device_alloc_on = -1;
    c.fail_device_free_on = -1;
    c.fail_stream_sync_on = -1;
    g_te_dequant_calls = 0;
    g_fail_te_dequant_on = -1;
}

int g_checks = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stdout, "  ok: %s\n", label);
}

bool all_work_ptrs_null(const strata::image::Qi21Dit* d) {
    return d->x == nullptr && d->h == nullptr && d->gu == nullptr && d->q16 == nullptr &&
           d->h16 == nullptr && d->a16 == nullptr && d->m16 == nullptr &&
           d->kw == nullptr && d->vw == nullptr && d->pk == nullptr && d->pv == nullptr &&
           d->pe_img == nullptr && d->pe_txt == nullptr && d->latent == nullptr &&
           d->outp == nullptr && d->ctx_in == nullptr &&
           d->tin == nullptr && d->emb == nullptr && d->te1 == nullptr &&
           d->te2 == nullptr && d->mod == nullptr && d->scale == nullptr;
}

bool all_work_ptrs_non_null(const strata::image::Qi21Dit* d) {
    return d->x != nullptr && d->h != nullptr && d->gu != nullptr && d->q16 != nullptr &&
           d->h16 != nullptr && d->a16 != nullptr && d->m16 != nullptr &&
           d->kw != nullptr && d->vw != nullptr && d->pk != nullptr && d->pv != nullptr &&
           d->pe_img != nullptr && d->pe_txt != nullptr && d->latent != nullptr &&
           d->outp != nullptr && d->ctx_in != nullptr &&
           d->tin != nullptr && d->emb != nullptr && d->te1 != nullptr &&
           d->te2 != nullptr && d->mod != nullptr && d->scale != nullptr;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-qi21-dit-alloc-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

constexpr int kC = 1024;
constexpr int kF = 128;
constexpr int kInCh = 64;
constexpr int kOutCh = 64;
constexpr int kCtxDim = 128;
constexpr int kTDim = 64;
constexpr int kHD = 128;

fs::path write_tiny_dit_gguf(const fs::path& dir) {
    const std::string pfx = "model.diffusion_model.";
    const std::string b0 = pfx + "transformer_blocks.0.";
    std::vector<fixture::Tensor> ts = {
        {b0 + "attn.to_q.weight", {kC, kC}, strata::image::TE_F16, 1},
        {b0 + "attn.to_k.weight", {kC, kC}, strata::image::TE_F16, 2},
        {b0 + "attn.to_v.weight", {kC, kC}, strata::image::TE_F16, 3},
        {b0 + "attn.to_out.0.weight", {kC, kC}, strata::image::TE_F16, 4},
        {b0 + "img_mlp.gate_up.weight", {kC, 2 * kF}, strata::image::TE_F16, 5},
        {b0 + "img_mlp.out.weight", {kF, kC}, strata::image::TE_F16, 6},
        {b0 + "attn.norm_q.weight", {kHD}, strata::image::TE_F32, 7},
        {b0 + "attn.norm_k.weight", {kHD}, strata::image::TE_F32, 8},
        {pfx + "img_in.weight", {kInCh, kC}, strata::image::TE_F16, 9},
        {pfx + "txt_in.in_layer.weight", {kCtxDim, kC}, strata::image::TE_F16, 10},
        {pfx + "txt_in.out_layer.weight", {kC, kC}, strata::image::TE_F16, 11},
        {pfx + "time_text_embed.timestep_embedder.linear_1.weight", {kTDim, kC}, strata::image::TE_F16, 12},
        {pfx + "time_text_embed.timestep_embedder.linear_2.weight", {kC, kC}, strata::image::TE_F16, 13},
        {pfx + "modulation.1.weight", {kC, 4 * kC}, strata::image::TE_F16, 14},
        {pfx + "norm_out.linear.weight", {kC, kC}, strata::image::TE_F16, 15},
        {pfx + "proj_out.weight", {kC, kOutCh}, strata::image::TE_F16, 16},
        {pfx + "txt_in.text_norm.weight", {kCtxDim}, strata::image::TE_F32, 17},
    };
    const fs::path p = dir / "tiny_qi21_dit.gguf";
    fixture::write(p, {}, ts);
    return p;
}

}  // namespace

// ---- stubs for device kernels / GEMM / dequant called by qi21_dit.cu
namespace strata::image {

bool te_type_supported(uint32_t type) {
    return type == TE_F32 || type == TE_F16 || type == TE_Q8_0 || type == TE_Q4_K ||
           type == TE_Q5_K || type == TE_Q6_K || type == TE_IQ4_XS || type == TE_BF16;
}

size_t te_row_bytes(uint32_t type, int64_t ne0) {
    if (ne0 <= 0) return 0;
    if (type == TE_F32) return (size_t) ne0 * 4;
    if (type == TE_F16 || type == TE_BF16) return (size_t) ne0 * 2;
    return 0;
}

std::string te_dequant_f16(uint32_t, const void*, int64_t, int64_t, uint16_t*, void*) {
    ++g_te_dequant_calls;
    if (g_fail_te_dequant_on == g_te_dequant_calls) return "mock te_dequant_f16 failure";
    return std::string();
}

std::string dit_gemm(void*, uint32_t, const void*, int64_t, int64_t, const float*, int64_t, int64_t, float*, int64_t) {
    return std::string();
}

std::string dit_gemm_x16(void*, uint32_t, const void*, int64_t, int64_t, const uint16_t*, int64_t, int64_t, float*,
                         int64_t) {
    return std::string();
}

size_t dit_gemm_buffer_bytes() { return 0; }
void dit_gemm_release() {}

namespace qi21 {
int has_fast_attn(int) { return 0; }
int res_ln_mod_f16(void*, float*, const float*, const float*, uint16_t*, const float*, int, int, float) { return 0; }
int qkv_post(void*, const float*, const float*, const float*, int, const float*, const float*, const float*, void*, int,
             int, void*, void*, int, int, int, int, float) { return 0; }
int swiglu_f16(void*, const float*, uint16_t*, int, int) { return 0; }
int attn_exact_f16(void*, const float*, int, const void*, const void*, int, uint16_t*, int, int, int, int) { return 0; }
int attn_fast_f16(void*, const void*, int, const void*, const void*, int, uint16_t*, int, int, int) { return 0; }
int timestep_embedding(void*, const float*, float*, int, int, float) { return 0; }
int silu(void*, float*, int64_t) { return 0; }
int gelu_tanh(void*, float*, int64_t) { return 0; }
int rms_norm_w1(void*, const float*, const float*, float*, int, int, float) { return 0; }
}  // namespace qi21

}  // namespace strata::image

int main() {
    using namespace strata::image;
    auto& c = strata_mock_cuda::counters();
    TempDir tmp;
    const fs::path gguf = write_tiny_dit_gguf(tmp.path);

    // 1. Normal open, step, close: verify workspace allocation and zero leaks.
    std::printf("[1] normal open, step, close\n");
    {
        reset_mocks();
        std::string err;
        Qi21Dit* d = qi21_dit_open(gguf.string(), 0, &err, 0);
        check(d != nullptr && err.empty(), "qi21_dit_open succeeds");
        check(c.live_device_allocs.size() == 2, "open holds weights + norms (2 device allocs)");
        check(all_work_ptrs_null(d), "workspace pointers start null");

        std::vector<float> latent((size_t) kInCh * 2 * 2, 0.25f);
        std::vector<float> cond((size_t) 2 * kCtxDim, 0.5f);
        std::vector<float> vel((size_t) kOutCh * 2 * 2, 0.0f);
        Qi21DitStats st;
        err = qi21_dit_step(d, latent.data(), 2, 2, cond.data(), 2, 500.0f, vel.data(), &st);
        check(err.empty(), "initial step succeeds");
        check(d->t_cap == 4 && d->l_cap == 2, "capacities committed after allocation");
        check(d->work.size() == 22 && d->work_bytes > 0, "22 workspace buffers tracked");
        check(all_work_ptrs_non_null(d), "all 22 workspace pointers populated");
        check(d->prefix_len == 2 && st.prefix_ran, "prefix cache populated");
        check(c.live_device_allocs.size() == 24, "24 live device allocs (2 weights/norms + 22 work)");

        qi21_dit_close(d);
        check(c.live_device_allocs.empty(), "qi21_dit_close frees all device allocs");
        check(c.live_host_allocs.empty(), "zero leaked pinned host allocs");
    }

    // 2. Mid-allocation failure on initial step (1st, 5th, and 22nd workspace cudaMalloc):
    //    capacities and pointers must roll back cleanly so a follow-up step succeeds.
    std::printf("[2] initial alloc failure rollback and recovery\n");
    for (int fail_idx : {1, 5, 22}) {
        reset_mocks();
        std::string err;
        Qi21Dit* d = qi21_dit_open(gguf.string(), 0, &err, 0);
        check(d != nullptr && err.empty(), "open succeeds before alloc failure test");
        const int base_allocs = c.device_alloc_calls;
        const size_t base_live = c.live_device_allocs.size();

        c.fail_device_alloc_on = base_allocs + fail_idx;
        std::vector<float> big_latent((size_t) kInCh * 4 * 4, 0.1f);
        std::vector<float> big_cond((size_t) 4 * kCtxDim, 0.2f);
        std::vector<float> big_vel((size_t) kOutCh * 4 * 4, 0.0f);
        err = qi21_dit_step(d, big_latent.data(), 4, 4, big_cond.data(), 4, 500.0f, big_vel.data(), nullptr);
        check(!err.empty(), "step fails when workspace cudaMalloc fails");
        check(d->t_cap == 0 && d->l_cap == 0, "t_cap and l_cap remain 0 on alloc failure");
        check(d->work.empty() && d->work_bytes == 0, "d->work cleared and work_bytes reset to 0");
        check(d->prefix_len == -1, "prefix_len reset to -1");
        check(all_work_ptrs_null(d), "all 22 workspace pointers reset to nullptr");
        check(c.live_device_allocs.size() == base_live, "partial workspace allocations rolled back");

        c.fail_device_alloc_on = -1;
        std::vector<float> small_latent((size_t) kInCh * 2 * 2, 0.1f);
        std::vector<float> small_cond((size_t) 2 * kCtxDim, 0.2f);
        std::vector<float> small_vel((size_t) kOutCh * 2 * 2, 0.0f);
        err = qi21_dit_step(d, small_latent.data(), 2, 2, small_cond.data(), 2, 500.0f, small_vel.data(), nullptr);
        check(err.empty(), "smaller follow-up step succeeds after failed initial alloc");
        check(d->t_cap == 4 && d->l_cap == 2 && all_work_ptrs_non_null(d), "follow-up step committed fresh workspace");

        qi21_dit_close(d);
        check(c.live_device_allocs.empty(), "zero device leaks after recovery and close");
    }

    // 3. Multi-dump growth failure: small step succeeds -> larger step fails mid-alloc -> smaller step succeeds.
    //    Before the fix, step 2 freed d->work while raising t_cap/l_cap, so step 3 skipped alloc and hit UAF.
    std::printf("[3] growth alloc failure rollback and smaller follow-up step\n");
    {
        reset_mocks();
        std::string err;
        Qi21Dit* d = qi21_dit_open(gguf.string(), 0, &err, 0);
        check(d != nullptr && err.empty(), "open succeeds for growth test");
        const size_t base_live = c.live_device_allocs.size();

        std::vector<float> small_latent((size_t) kInCh * 2 * 2, 0.3f);
        std::vector<float> small_cond((size_t) 2 * kCtxDim, 0.4f);
        std::vector<float> small_vel((size_t) kOutCh * 2 * 2, 0.0f);
        Qi21DitStats st1;
        err = qi21_dit_step(d, small_latent.data(), 2, 2, small_cond.data(), 2, 500.0f, small_vel.data(), &st1);
        check(err.empty() && d->t_cap == 4 && d->l_cap == 2 && st1.prefix_ran, "step 1 (2x2, L=2) succeeds");

        // Fail on the 10th cudaMalloc of the growth reallocation.
        c.fail_device_alloc_on = c.device_alloc_calls + 10;
        std::vector<float> big_latent((size_t) kInCh * 4 * 4, 0.3f);
        std::vector<float> big_cond((size_t) 4 * kCtxDim, 0.4f);
        std::vector<float> big_vel((size_t) kOutCh * 4 * 4, 0.0f);
        err = qi21_dit_step(d, big_latent.data(), 4, 4, big_cond.data(), 4, 500.0f, big_vel.data(), nullptr);
        check(!err.empty(), "step 2 (4x4, L=4) fails mid-reallocation");
        check(d->t_cap == 0 && d->l_cap == 0, "capacities reset to 0 after failed growth");
        check(d->work.empty() && d->work_bytes == 0, "work vector and bytes reset after failed growth");
        check(d->prefix_len == -1, "prefix cache invalidated after failed growth");
        check(all_work_ptrs_null(d), "all 22 workspace pointers nulled after failed growth");
        check(c.live_device_allocs.size() == base_live, "old and partial workspace buffers freed on failed growth");

        // Follow-up smaller step with identical condition must reallocate and re-run prefix without UAF.
        c.fail_device_alloc_on = -1;
        Qi21DitStats st3;
        err = qi21_dit_step(d, small_latent.data(), 2, 2, small_cond.data(), 2, 500.0f, small_vel.data(), &st3);
        check(err.empty(), "step 3 (2x2, L=2) succeeds after failed growth");
        check(d->t_cap == 4 && d->l_cap == 2 && all_work_ptrs_non_null(d), "step 3 reallocated workspace cleanly");
        check(st3.prefix_ran, "step 3 recomputed invalidated text prefix");

        qi21_dit_close(d);
        check(c.live_device_allocs.empty(), "zero device leaks after growth test");
    }

    // 4. to_f16_resident RAII guard on every error path + success path.
    std::printf("[4] to_f16_resident RAII cleanup on errors and success\n");
    {
        // 4a: te_dequant_f16 fails on 3rd tensor.
        reset_mocks();
        g_fail_te_dequant_on = 3;
        std::string err;
        Qi21Dit* d = qi21_dit_open(gguf.string(), 0, &err, QI21_DIT_F16_RESIDENT);
        check(d == nullptr && !err.empty(), "open fails when te_dequant_f16 errors");
        check(c.live_device_allocs.empty(), "f16 and d_w freed when te_dequant_f16 errors (0 leaks)");

        // 4b: cudaStreamSynchronize fails inside to_f16_resident (2nd sync: 1st is upload, 2nd is to_f16_resident).
        reset_mocks();
        c.fail_stream_sync_on = 2;
        err.clear();
        d = qi21_dit_open(gguf.string(), 0, &err, QI21_DIT_F16_RESIDENT);
        check(d == nullptr && !err.empty(), "open fails when cudaStreamSynchronize errors in to_f16_resident");
        check(c.live_device_allocs.empty(), "f16 freed by RAII and d_w freed by close on sync error (0 leaks)");

        // 4c: cudaFree(d->d_w) fails inside to_f16_resident (1st device cudaFree call).
        reset_mocks();
        c.fail_device_free_on = 1;
        err.clear();
        d = qi21_dit_open(gguf.string(), 0, &err, QI21_DIT_F16_RESIDENT);
        check(d == nullptr && !err.empty(), "open fails when cudaFree(d->d_w) errors in to_f16_resident");
        check(c.live_device_allocs.empty(), "f16 freed by RAII and d_w cleaned up by qi21_dit_close (0 leaks)");

        // 4d: to_f16_resident succeeds.
        reset_mocks();
        err.clear();
        d = qi21_dit_open(gguf.string(), 0, &err, QI21_DIT_F16_RESIDENT);
        check(d != nullptr && err.empty(), "open with QI21_DIT_F16_RESIDENT succeeds");
        check(c.live_device_allocs.size() == 2, "old d_w replaced by f16 (2 live device allocs: f16 + norms)");
        qi21_dit_close(d);
        check(c.live_device_allocs.empty(), "zero device leaks after f16-resident close");
    }

    std::printf("ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
