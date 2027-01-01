// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// tests/q4lite/q4_spec_sample_gpu_test.cu - CUDA parity test for gpu::spec_sample_window_gpu
// against the CPU reference (apply_pen / make_dist / spec_accept_sampled_host) across short
// penalty windows (pen_last_n < N - 1), pen_from offsets, exact ties, and non-finite logits
// (all -Inf, all NaN, mixed NaN, single +Inf, multiple +Inf).
// Exits with code 77 (CTest SKIP_RETURN_CODE) when no CUDA GPU is available.
#include "q4_spec_sample_gpu.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_bad; } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {

struct RefCfg {
    float temperature = 0.7f;
    int top_k = 16;
    float top_p = 0.9f;
    float min_p = 0.05f;
    float pen_repeat = 1.15f;
    float pen_freq = 0.1f;
    float pen_present = 0.2f;
    int pen_last_n = 8;
    int pen_from = -1;
    bool has_pen() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

struct RefDist {
    int n = 0;
    int idx[64] = {};
    double pr[64] = {};

    double prob_of(int t) const {
        for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i];
        return 0.0;
    }

    int draw_u(double u_unit, int skip = -1) const {
        double z = 0.0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (!(z > 0.0)) return idx[0];
        double r = u_unit * z;
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0.0) return idx[i];
        }
        return last;
    }
};

void cpu_apply_pen(float* lg, int V, const RefCfg& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || !q.has_pen()) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0.0f ? (x / q.pen_repeat) : (x * q.pen_repeat);
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

void cpu_make_dist(const float* lg_in, int V, const RefCfg& q, const std::vector<int>& seq,
                   std::vector<float>& copy, std::vector<int>& scratch, RefDist& d) {
    const float* lg = lg_in;
    if (q.has_pen() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        cpu_apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1;
        d.idx[0] = best;
        d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) {
            val[p] = val[p - 1];
            d.idx[p] = d.idx[p - 1];
            --p;
        }
        val[p] = x;
        d.idx[p] = i;
    }
    double z = 0.0;
    for (int i = 0; i < n; ++i) {
        d.pr[i] = std::exp((static_cast<double>(val[i]) - static_cast<double>(val[0])) / static_cast<double>(q.temperature));
        z += d.pr[i];
    }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= static_cast<double>(q.min_p)) ++c2;
        cut = std::min(cut, c2);
    }
    if (q.top_p < 1.0f && z > 0.0) {
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += d.pr[i] / z;
            if (acc >= static_cast<double>(q.top_p)) { cut = i + 1; break; }
        }
    }
    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

void cpu_spec_accept_sampled(const float* logits, int V, int N, const int* win, const RefCfg& q,
                             const std::vector<int>& seq, const double u_rand[32],
                             int& keep_out, int& next_out) {
    const int nd = N - 1;
    int keep = 1;
    int next_tok = -1;
    std::vector<int> hist = seq;
    std::vector<float> copy;
    std::vector<int> scratch;
    RefDist dist;
    for (int j = 0; j < nd; ++j) {
        cpu_make_dist(logits + static_cast<size_t>(j) * V, V, q, hist, copy, scratch, dist);
        const int d = win[1 + j];
        if (u_rand[j] < dist.prob_of(d)) {
            ++keep;
            hist.push_back(d);
        } else {
            next_tok = dist.draw_u(u_rand[gpu::SpecGpuSamplerWs::kMaxN + j], d);
            break;
        }
    }
    if (next_tok < 0) {
        cpu_make_dist(logits + static_cast<size_t>(nd) * V, V, q, hist, copy, scratch, dist);
        next_tok = dist.draw_u(u_rand[gpu::SpecGpuSamplerWs::kMaxN + nd], -1);
    }
    keep_out = keep;
    next_out = next_tok;
}

struct GpuHarness {
    gpu::SpecGpuSamplerWs ws;
    float* d_logits = nullptr;
    int32_t* d_keep = nullptr;
    int32_t* d_argmax = nullptr;
    cudaStream_t stream = nullptr;
    size_t logits_cap = 0;

    void init(size_t max_floats) {
        logits_cap = max_floats;
        CK(cudaMalloc(&d_logits, max_floats * sizeof(float)));
        CK(cudaMalloc(&d_keep, sizeof(int32_t)));
        CK(cudaMalloc(&d_argmax, gpu::SpecGpuSamplerWs::kMaxN * sizeof(int32_t)));
        CK(cudaStreamCreate(&stream));
    }

    void run(const std::vector<float>& h_logits, int V, int N, const int* win, const RefCfg& q,
             const std::vector<int>& seq, const double u_rand[32], int& keep_out, int& next_out) {
        CHECK(h_logits.size() <= logits_cap);
        CK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                           cudaMemcpyHostToDevice, stream));
        std::vector<int> scratch;
        std::vector<gpu::SpecPenEntry> pen_host;
        const bool ok = gpu::spec_sample_window_gpu(
            ws, d_logits, V, N, win,
            q.temperature, q.top_k, q.top_p, q.min_p,
            q.has_pen(), q.pen_repeat, q.pen_freq, q.pen_present, q.pen_last_n, q.pen_from,
            seq, scratch, pen_host, u_rand, d_keep, d_argmax, stream);
        CHECK(ok);
        int32_t h_keep = 0;
        int32_t h_am[gpu::SpecGpuSamplerWs::kMaxN] = {};
        CK(cudaMemcpyAsync(&h_keep, d_keep, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(h_am, d_argmax, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CHECK(h_keep >= 1 && h_keep <= N);
        keep_out = h_keep;
        next_out = (h_keep >= 1 && h_keep <= N) ? h_am[h_keep - 1] : -1;
    }

    void release() {
        ws.release();
        if (d_logits) { cudaFree(d_logits); d_logits = nullptr; }
        if (d_keep) { cudaFree(d_keep); d_keep = nullptr; }
        if (d_argmax) { cudaFree(d_argmax); d_argmax = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t derr = cudaGetDeviceCount(&ndev);
    if (derr != cudaSuccess || ndev <= 0) {
        std::printf("q4_spec_sample_gpu_test: no CUDA device available, skipping (code 77)\n");
        return 77;
    }

    constexpr int V = 4096;
    constexpr int N = 4;
    GpuHarness h;
    h.init(static_cast<size_t>(N) * V);

    std::mt19937_64 rng(20270101ull);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    // 1. Short penalty windows (0 < pen_last_n < N - 1) and standard windows:
    //    pen_last_n = 1, 2, 3, 8, -1, 0 with N = 4.
    for (int pen_last_n : {1, 2, 3, 8, -1, 0}) {
        RefCfg sp;
        sp.pen_last_n = pen_last_n;
        sp.pen_repeat = 1.5f;
        sp.pen_freq = 0.4f;
        sp.pen_present = 0.5f;
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<float> logits(static_cast<size_t>(N) * V);
            for (float& x : logits) x = std::normal_distribution<float>(0.0f, 2.0f)(rng);
            // Force drafted tokens to have high logits so all drafts are accepted and row 3
            // exercises eviction of earlier drafts from the short penalty window.
            std::vector<int> seq(static_cast<size_t>(trial % 6 + 2));
            for (int& t : seq) t = static_cast<int>(rng() % 16);
            int win[N] = {seq.back(), 10, 11, 12};
            logits[0 * V + 10] = 12.0f;
            logits[1 * V + 11] = 12.0f;
            logits[2 * V + 12] = 12.0f;
            logits[3 * V + 10] = 6.0f;
            logits[3 * V + 5] = 5.5f;

            double u_rand[32] = {};
            for (int j = 0; j < N - 1; ++j) u_rand[j] = (trial < 10) ? 0.01 : ud(rng);
            for (int j = 0; j < N; ++j) u_rand[gpu::SpecGpuSamplerWs::kMaxN + j] = ud(rng);

            int cpu_keep = 0, cpu_next = -1;
            int gpu_keep = 0, gpu_next = -1;
            cpu_spec_accept_sampled(logits.data(), V, N, win, sp, seq, u_rand, cpu_keep, cpu_next);
            h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
            CHECK(gpu_keep == cpu_keep);
            CHECK(gpu_next == cpu_next);
        }
    }

    // 2. pen_from offsets (including pen_from == 0, < n, == n, > n) with pen_last_n > 0 and < 0.
    for (int pen_last_n : {2, 8, -1}) {
        for (int pen_from : {0, 3, 6, 7, 8}) {
            RefCfg sp;
            sp.pen_last_n = pen_last_n;
            sp.pen_from = pen_from;
            sp.pen_repeat = 1.6f;
            sp.pen_freq = 0.5f;
            sp.pen_present = 0.6f;

            std::vector<float> logits(static_cast<size_t>(N) * V);
            for (float& x : logits) x = std::normal_distribution<float>(0.0f, 1.5f)(rng);
            std::vector<int> seq = {1, 2, 3, 4, 5, 6}; // n = 6
            int win[N] = {6, 10, 11, 12};
            logits[0 * V + 10] = 12.0f;
            logits[1 * V + 11] = 12.0f;
            logits[2 * V + 12] = 12.0f;
            logits[3 * V + 10] = 6.2f;
            logits[3 * V + 11] = 6.1f;
            logits[3 * V + 5] = 5.8f;

            double u_rand[32] = {};
            for (int j = 0; j < N - 1; ++j) u_rand[j] = 0.01;
            for (int j = 0; j < N; ++j) u_rand[gpu::SpecGpuSamplerWs::kMaxN + j] = 0.37;

            int cpu_keep = 0, cpu_next = -1;
            int gpu_keep = 0, gpu_next = -1;
            cpu_spec_accept_sampled(logits.data(), V, N, win, sp, seq, u_rand, cpu_keep, cpu_next);
            h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
            CHECK(gpu_keep == cpu_keep);
            CHECK(gpu_next == cpu_next);
        }
    }

    // 3. Exact ties across block boundaries (both greedy and sampled).
    for (float temp : {0.0f, 0.7f}) {
        RefCfg sp;
        sp.temperature = temp;
        sp.pen_repeat = 1.0f;
        sp.pen_freq = 0.0f;
        sp.pen_present = 0.0f;
        std::vector<float> logits(static_cast<size_t>(N) * V, -5.0f);
        for (int r = 0; r < N; ++r) {
            logits[r * V + 17] = 9.5f;
            logits[r * V + 913] = 9.5f;
            logits[r * V + 3900] = 9.5f;
        }
        std::vector<int> seq = {1, 2, 3};
        int win[N] = {3, 17, 17, 17};
        double u_rand[32] = {};
        for (int j = 0; j < N - 1; ++j) u_rand[j] = 0.25;
        for (int j = 0; j < N; ++j) u_rand[gpu::SpecGpuSamplerWs::kMaxN + j] = 0.1;

        int cpu_keep = 0, cpu_next = -1;
        int gpu_keep = 0, gpu_next = -1;
        cpu_spec_accept_sampled(logits.data(), V, N, win, sp, seq, u_rand, cpu_keep, cpu_next);
        h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
        CHECK(gpu_keep == cpu_keep);
        CHECK(gpu_next == cpu_next);
    }

    // 4. All -Inf rows -> token 0 (never 0x7fffffff).
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> logits(static_cast<size_t>(N) * V, ninf);
        std::vector<int> seq = {1, 2, 3};
        int win[N] = {3, 5, 6, 7};
        double u_rand[32] = {};
        for (int j = 0; j < 32; ++j) u_rand[j] = 0.5;
        for (float temp : {0.0f, 0.7f}) {
            RefCfg sp;
            sp.temperature = temp;
            sp.pen_repeat = 1.0f;
            sp.pen_freq = 0.0f;
            sp.pen_present = 0.0f;
            int gpu_keep = 0, gpu_next = -1;
            h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
            CHECK(gpu_keep == 1);
            CHECK(gpu_next == 0);
        }
    }

    // 5. All NaN rows -> token 0 (never 0x7fffffff).
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> logits(static_cast<size_t>(N) * V, qnan);
        std::vector<int> seq = {1, 2, 3};
        int win[N] = {3, 5, 6, 7};
        double u_rand[32] = {};
        for (int j = 0; j < 32; ++j) u_rand[j] = 0.5;
        for (float temp : {0.0f, 0.7f}) {
            RefCfg sp;
            sp.temperature = temp;
            sp.pen_repeat = 1.0f;
            sp.pen_freq = 0.0f;
            sp.pen_present = 0.0f;
            int gpu_keep = 0, gpu_next = -1;
            h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
            CHECK(gpu_keep == 1);
            CHECK(gpu_next == 0);
        }
    }

    // 6. Mixed NaN rows -> finite candidate beats NaN and -Inf, never returns 0x7fffffff.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> logits(static_cast<size_t>(N) * V, qnan);
        for (int r = 0; r < N; ++r) {
            logits[r * V + 0] = qnan;
            logits[r * V + 2] = ninf;
            logits[r * V + 5] = 4.0f;
            logits[r * V + 9] = -10.0f;
        }
        std::vector<int> seq = {1, 2, 3};
        int win[N] = {3, 1, 2, 3};
        double u_rand[32] = {};
        for (int j = 0; j < 32; ++j) u_rand[j] = 0.5;
        for (float temp : {0.0f, 0.7f}) {
            RefCfg sp;
            sp.temperature = temp;
            sp.pen_repeat = 1.0f;
            sp.pen_freq = 0.0f;
            sp.pen_present = 0.0f;
            int gpu_keep = 0, gpu_next = -1;
            h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
            CHECK(gpu_next == 5);
        }
    }

    // 7. +Inf rows -> single +Inf selects token 3; multiple +Inf assign uniform weight.
    {
        const float pinf = std::numeric_limits<float>::infinity();
        std::vector<float> logits(static_cast<size_t>(N) * V, 0.0f);
        for (int r = 0; r < N; ++r) {
            logits[r * V + 3] = pinf;
            logits[r * V + 5] = 10.0f;
            logits[r * V + 8] = 9.0f;
        }
        std::vector<int> seq = {1, 2, 3};
        int win[N] = {3, 1, 2, 4};
        double u_rand[32] = {};
        for (int j = 0; j < 32; ++j) u_rand[j] = 0.5;
        RefCfg sp;
        sp.temperature = 0.7f;
        sp.top_k = 16;
        sp.top_p = 0.9f;
        sp.min_p = 0.05f;
        sp.pen_repeat = 1.0f;
        sp.pen_freq = 0.0f;
        sp.pen_present = 0.0f;
        int gpu_keep = 0, gpu_next = -1;
        h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
        CHECK(gpu_keep == 1);
        CHECK(gpu_next == 3);

        // Two +Inf candidates (tokens 3 and 7) -> uniform weight 0.5 each when top_p=1.0, min_p=0.0.
        for (int r = 0; r < N; ++r) logits[r * V + 7] = pinf;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        u_rand[gpu::SpecGpuSamplerWs::kMaxN + 0] = 0.25;
        h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
        CHECK(gpu_keep == 1);
        CHECK(gpu_next == 3);

        u_rand[gpu::SpecGpuSamplerWs::kMaxN + 0] = 0.75;
        h.run(logits, V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
        CHECK(gpu_keep == 1);
        CHECK(gpu_next == 7);
    }

    h.release();
    if (g_bad == 0) std::printf("q4_spec_sample_gpu_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
