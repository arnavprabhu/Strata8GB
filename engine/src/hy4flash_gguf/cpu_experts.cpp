#include "strata/hy4flash_gguf/cpu_experts.hpp"
#if defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>
#else
#include "strata/hy4flash_gguf/cpu/pool.hpp"

#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#endif

namespace strata::hy4_flash {


struct CpuExperts::Impl {
#if defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL
    struct Job {
        const uint8_t* blob = nullptr;
        const cpu::NativeFmt* fmt = nullptr;
        int nt = 0;
        const void* nact[kWindowTokens] = {};
        float* out[kWindowTokens] = {};
    };
    struct SplitBuf {
        alignas(64) float ff[kWindowTokens][cpu::kNativeFfMax];
        alignas(64) uint8_t hq[kWindowTokens][cpu::kNativeHBytesMax];
    };
    struct RangeCtx {
        const cpu::NativeFmt* layer_fmt;
        const Job* jobs;
        SplitBuf* scratch;
        int64_t total_rows;
        int per_expert;
        int n_tasks;
    };

    strata::kernels::cpu::ExpertPool pool;
    std::mutex mutex;
    alignas(64) std::array<uint8_t, cpu::kNativeActBytes> activation{};
    std::array<cpu::NativeFmt, 16> formats{};
    std::array<Job, 16> jobs{};
    alignas(64) uint8_t window_activations[kWindowTokens][cpu::kNativeActBytes]{};
    std::array<cpu::NativeFmt, kWindowEntries> window_formats{};
    std::array<Job, kWindowEntries> window_jobs{};
    std::vector<SplitBuf> scratch;

    explicit Impl(int workers)
        : pool(workers > 0 ? workers : 8, true, true),
          scratch(kWindowEntries) {}

    int phase_tasks(int64_t rows) const {
        const int threads = (std::max)(1, pool.workers() + (pool.host_works() ? 1 : 0));
        return (std::max)(1, static_cast<int>((std::min)(rows, static_cast<int64_t>(3 * threads))));
    }

    void run_native_batch(const cpu::NativeFmt& f, const Job* batch_jobs, int count) {
        if (count <= 0) return;
        const int max_batch = static_cast<int>(scratch.size());
        for (int b0 = 0; b0 < count; b0 += max_batch) {
            const int nb = (std::min)(max_batch, count - b0);
            const Job* chunk = batch_jobs + b0;

            const int64_t gu_rows = static_cast<int64_t>(nb) * f.n_ff;
            const int gu_tasks = phase_tasks(gu_rows);
            RangeCtx gu_ctx{&f, chunk, scratch.data(), gu_rows, static_cast<int>(f.n_ff), gu_tasks};
            pool.run_range(gu_tasks, [](void* p, int task_id) {
                const auto& ctx = *static_cast<const RangeCtx*>(p);
                const int64_t g0 = ctx.total_rows * task_id / ctx.n_tasks;
                const int64_t g1 = ctx.total_rows * (task_id + 1) / ctx.n_tasks;
                for (int64_t g = g0; g < g1;) {
                    const int e = static_cast<int>(g / ctx.per_expert);
                    const int r0 = static_cast<int>(g % ctx.per_expert);
                    const int r1 = static_cast<int>((std::min)(static_cast<int64_t>(ctx.per_expert), r0 + (g1 - g)));
                    const Job& job = ctx.jobs[e];
                    const cpu::NativeFmt& fmt = job.fmt ? *job.fmt : *ctx.layer_fmt;
                    SplitBuf& sb = ctx.scratch[static_cast<size_t>(e)];
                    float* ff[kWindowTokens];
                    for (int t = 0; t < job.nt; ++t) ff[t] = sb.ff[t];
                    cpu::native_gu_rows_invariant(fmt, job.blob, job.nact, job.nt, ff, r0, r1);
                    g += r1 - r0;
                }
            }, &gu_ctx);

            for (int e = 0; e < nb; ++e) {
                const Job& job = chunk[e];
                SplitBuf& sb = scratch[static_cast<size_t>(e)];
                for (int t = 0; t < job.nt; ++t) {
                    cpu::native_quant_h(f, sb.ff[t], sb.hq[t]);
                }
            }

            const int64_t down_rows = static_cast<int64_t>(nb) * f.n_embd;
            const int down_tasks = phase_tasks(down_rows);
            RangeCtx down_ctx{&f, chunk, scratch.data(), down_rows, static_cast<int>(f.n_embd), down_tasks};
            pool.run_range(down_tasks, [](void* p, int task_id) {
                const auto& ctx = *static_cast<const RangeCtx*>(p);
                const int64_t g0 = ctx.total_rows * task_id / ctx.n_tasks;
                const int64_t g1 = ctx.total_rows * (task_id + 1) / ctx.n_tasks;
                for (int64_t g = g0; g < g1;) {
                    const int e = static_cast<int>(g / ctx.per_expert);
                    const int r0 = static_cast<int>(g % ctx.per_expert);
                    const int r1 = static_cast<int>((std::min)(static_cast<int64_t>(ctx.per_expert), r0 + (g1 - g)));
                    const Job& job = ctx.jobs[e];
                    const cpu::NativeFmt& fmt = job.fmt ? *job.fmt : *ctx.layer_fmt;
                    const SplitBuf& sb = ctx.scratch[static_cast<size_t>(e)];
                    const void* hq[kWindowTokens];
                    for (int t = 0; t < job.nt; ++t) hq[t] = sb.hq[t];
                    cpu::native_down_rows_invariant(fmt, job.blob, hq, job.nt, job.out, r0, r1);
                    g += r1 - r0;
                }
            }, &down_ctx);
        }
    }
#else
    cpu::ExpertPool pool;
    std::mutex mutex;
    alignas(64) std::array<uint8_t, cpu::kNativeActBytes> activation{};
    std::array<cpu::NativeFmt, 16> formats{};
    std::array<cpu::ExpertJobMulti, 16> jobs{};
    alignas(64) uint8_t window_activations[kWindowTokens][cpu::kNativeActBytes]{};
    std::array<cpu::NativeFmt, kWindowEntries> window_formats{};
    std::array<cpu::ExpertJobMulti, kWindowEntries> window_jobs{};
    explicit Impl(int workers) : pool(workers > 0 ? workers : 8, true, true) {
        // The adaptive split uses the first CPU job to estimate execution cost.
        pool.prepare_split_multi_native();
    }
#endif
};

CpuExperts::CpuExperts(int workers) {
    if (!cpu::native_experts_available())
        throw std::runtime_error("hy4-flash CPU experts require native CPU kernels");
    impl_ = std::make_unique<Impl>(workers);
}
CpuExperts::~CpuExperts() = default;

static bool make_base_format(int gu_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err) {
    // Native Q4_K/Q6_K trunk rows, plus the Q8_0 rows the MTP draft block is stored in. Every plane type, width and
    // buffer limit is checked by native_fmt, with a message; nothing is silently switched to another format.
    if (!std::isfinite(clamp) || clamp < 0.f) {
        err = "hy4-flash CPU experts: invalid SwiGLU clamp"; return false;
    }
    cpu::NativeFmt f{};
    if (!cpu::native_fmt(gu_type, down_type, dim, ff, f, err)) { err = "hy4-flash CPU experts: " + err; return false; }
    f.swiglu_clamp = clamp;
    out = f;
    return true;
}

// `gpu_compatible` is kept for the callers: every CPU expert row quantises its activations by rule E (the GPU's own
// activation block), so there is no second mode any more.
bool CpuExperts::make_format(int gu_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err, bool /*gpu_compatible*/) {
    return make_base_format(gu_type, down_type, dim, ff, clamp, out, err);
}

static bool validate_layer(const cpu::NativeFmt& layer, cpu::NativeFmt& f, std::string& err) {
    if (!make_base_format(layer.gu_type, layer.d_type, layer.n_embd, layer.n_ff,
                     layer.swiglu_clamp, f, err)) return false;
    // The adapter accepts the unrotated native hy4-flash layout, not a hidden Hadamard/scaled variant.
    if (layer.had_gu || layer.had_d) {
        err = "hy4-flash CPU experts: rotated/scaled layouts are unsupported"; return false;
    }
    return true;
}

bool CpuExperts::compute(const cpu::NativeFmt& layer,
                         const uint8_t* const gates[16], const uint8_t* const ups[16],
                         const uint8_t* const downs[16], const int* ranks, int count,
                         const float* input, float* parts, std::string& err) {
    if (count < 0 || count > 16) { err = "hy4-flash CPU experts: count must be in [0,16]"; return false; }
    if (count == 0) return true;
    if (!gates || !ups || !downs || !ranks || !input || !parts) {
        err = "hy4-flash CPU experts: null batch argument"; return false;
    }
    cpu::NativeFmt f{};
    if (!validate_layer(layer, f, err)) return false;
    unsigned seen = 0;
    for (int j = 0; j < count; ++j) {
        if (ranks[j] < 0 || ranks[j] >= 16 || (seen & (1u << ranks[j])) ||
            !gates[j] || !ups[j] || !downs[j]) {
            err = "hy4-flash CPU experts: invalid/duplicate rank or null weight plane"; return false;
        }
        seen |= 1u << ranks[j];
    }
    for (int64_t i = 0; i < f.n_embd; ++i)
        if (!std::isfinite(input[i])) { err = "hy4-flash CPU experts: non-finite input"; return false; }
    try {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        cpu::native_quant_act(f, input, impl_->activation.data());
        for (int j = 0; j < count; ++j) {
            auto& fmt = impl_->formats[j];
            fmt = f;
            fmt.gate_data = gates[j]; fmt.up_data = ups[j]; fmt.down_data = downs[j];
            auto& job = impl_->jobs[j];
#if defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL
            job = Impl::Job{};
#else
            job = cpu::ExpertJobMulti{};
#endif
            job.blob = gates[j]; job.fmt = &fmt; job.nt = 1;
            job.nact[0] = impl_->activation.data();
            job.out[0] = parts + (size_t) ranks[j] * (size_t) f.n_embd;
        }
#if defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL
        impl_->run_native_batch(f, impl_->jobs.data(), count);
#else
        impl_->pool.run_split_multi_native(f, impl_->jobs.data(), count,
                                           cpu::NativeArithmetic::WindowInvariant);
#endif
        for (int j = 0; j < count; ++j)
            for (int64_t i = 0; i < f.n_embd; ++i)
                if (!std::isfinite(parts[(size_t) ranks[j] * (size_t) f.n_embd + i])) {
                    err = "hy4-flash CPU experts: non-finite result"; return false;
                }
        return true;
    } catch (const std::exception& e) {
        err = std::string("hy4-flash CPU experts: ") + e.what(); return false;
    }
}

bool CpuExperts::compute_window(const cpu::NativeFmt& layer, const WindowJob* jobs, int count,
                                int tokens, const float* input, float* parts, std::string& err) {
#if !(defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL)
    static_assert(kWindowTokens <= cpu::MAXT);
#endif
    if (!jobs || !input || !parts || tokens < 1 || tokens > kWindowTokens ||
        count < 1 || count > tokens * kWindowTopK) {
        err = "invalid CPU expert window";
        return false;
    }
    cpu::NativeFmt f{};
    if (!validate_layer(layer, f, err)) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    bool quantized[kWindowTokens] = {};
    bool assigned[kWindowEntries] = {};
    for (int j = 0; j < count; ++j) {
        const auto& source = jobs[j];
        if (source.count < 1 || source.count > tokens ||
            !source.plane[0] || !source.plane[1] || !source.plane[2]) {
            err = "invalid CPU window expert";
            return false;
        }
        auto& fmt = impl_->window_formats[j];
        fmt = f;
        fmt.gate_data = source.plane[0];
        fmt.up_data = source.plane[1];
        fmt.down_data = source.plane[2];
        auto& job = impl_->window_jobs[j];
#if defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL
        job = Impl::Job{};
#endif
        job.fmt = &fmt;
        job.blob = fmt.gate_data;
        job.nt = source.count;
        for (int i = 0; i < source.count; ++i) {
            const int entry = source.entries[i];
            if (entry < 0 || entry >= tokens * kWindowTopK || assigned[entry]) {
                err = "invalid CPU window output rank";
                return false;
            }
            assigned[entry] = true;
            const int t = entry / kWindowTopK;
            if (!quantized[t]) {
                const float* x = input + size_t(t) * f.n_embd;
                for (int d = 0; d < f.n_embd; ++d) {
                    if (!std::isfinite(x[d])) {
                        err = "non-finite CPU window input";
                        return false;
                    }
                }
                cpu::native_quant_act(f, x, impl_->window_activations[t]);
                quantized[t] = true;
            }
            job.nact[i] = impl_->window_activations[t];
            job.out[i] = parts + size_t(entry) * f.n_embd;
        }
    }
#if defined(STRATA_HY4_FLASH_SHARED_POOL) && STRATA_HY4_FLASH_SHARED_POOL
    impl_->run_native_batch(f, impl_->window_jobs.data(), count);
#else
    impl_->pool.run_split_multi_native(f, impl_->window_jobs.data(), count,
                                       cpu::NativeArithmetic::WindowInvariant);
#endif
    for (int j = 0; j < count; ++j) {
        const auto& job = impl_->window_jobs[j];
        for (int i = 0; i < job.nt; ++i) {
            for (int d = 0; d < f.n_embd; ++d) {
                if (!std::isfinite(job.out[i][d])) {
                    err = "non-finite CPU window output";
                    return false;
                }
            }
        }
    }
    return true;
}
} // namespace strata::hy4_flash
