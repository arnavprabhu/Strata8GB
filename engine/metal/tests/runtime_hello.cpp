// metal/tests/runtime_hello.cpp - the Metal runtime end to end, with the shared src/core/graph.cpp built unchanged:
//   1. gpu::malloc_device / host_alloc (mapped) / memcpy_async / a kernel through metal::dispatch / events / D2H
//   2. the SHARED host file src/core/graph.cpp (CapturedGraph / GraphRegistry), compiled unchanged for Metal:
//      capture a 3-kernel "window", replay it 5 times, wait with wait_ms (event query polling), check the data path
//      is live (each replay reads the buffers' current contents, as a CUDA graph does)
//   3. host_device_pointer: a kernel writes a mapped host buffer that the host reads without a copy
//   4. the cost of replaying a 1,000-dispatch window
#include "strata/core/graph.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace gpu = strata::gpu;

static const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Axpy { device const float* x; device float* y; float a; uint n; };
kernel void axpy(constant Axpy& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) p.y[i] = p.a * p.x[i] + p.y[i];
}
struct Scale { device float* y; device const float* s; uint n; };   // the factor is DATA (a device buffer), not an argument
kernel void scale(constant Scale& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) p.y[i] *= p.s[0];
}
)MSL";
struct Axpy { uint64_t x, y; float a; uint32_t n; };
struct Scale { uint64_t y, s; uint32_t n; };

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    std::string err;
    MTL::ComputePipelineState* p_axpy = gpu::metal::pipeline("hello", kSrc, "axpy", err);
    MTL::ComputePipelineState* p_scale = gpu::metal::pipeline("hello", kSrc, "scale", err);
    CHECK(p_axpy && p_scale, "pipelines: %s", err.c_str());
    if (!p_axpy || !p_scale) return 1;
    const uint32_t N = 1 << 16;
    const gpu::metal::Grid groups{(N + 255) / 256, 1, 1}, threads{256, 1, 1};

    gpu::Stream s = nullptr, s2 = nullptr;
    CHECK(gpu::stream_create(&s, gpu::kStreamNonBlocking) == gpu::kSuccess, "stream");
    CHECK(gpu::stream_create(&s2, gpu::kStreamNonBlocking) == gpu::kSuccess, "stream 2");
    float *dx = nullptr, *dy = nullptr, *ds = nullptr, *hx = nullptr;
    CHECK(gpu::malloc_device((void**) &dx, N * 4) == gpu::kSuccess, "malloc x");
    CHECK(gpu::malloc_device((void**) &dy, N * 4) == gpu::kSuccess, "malloc y");
    CHECK(gpu::malloc_device((void**) &ds, 4) == gpu::kSuccess, "malloc s");
    CHECK(gpu::host_alloc((void**) &hx, N * 4, gpu::kHostAllocMapped) == gpu::kSuccess, "host_alloc");
    CHECK(gpu::host_view(dx) != nullptr && gpu::host_view(dx) != (void*) dx, "a device pointer is a GPU address, not the CPU view");

    // ---- 1. copies, a kernel, an event across two streams, D2H
    std::vector<float> x(N), y(N, 1.0f), got(N);
    for (uint32_t i = 0; i < N; ++i) x[i] = (float) (i % 1000);
    std::memcpy(hx, x.data(), N * 4);
    gpu::memcpy_async(dx, hx, N * 4, gpu::kHostToDevice, s);   // mapped host buffer -> device: a blit
    gpu::memcpy_async(dy, y.data(), N * 4, gpu::kHostToDevice, s);   // pageable -> device
    Axpy a{(uint64_t) dx, (uint64_t) dy, 2.0f, N};
    gpu::metal::dispatch(s, p_axpy, &a, sizeof a, groups, threads);
    gpu::Event ev = nullptr;
    gpu::event_create(&ev, gpu::kEventDisableTiming);
    gpu::event_record(ev, s);
    gpu::stream_wait_event(s2, ev);   // s2's kernel runs after s's
    Axpy a2{(uint64_t) dx, (uint64_t) dy, 1.0f, N};
    gpu::metal::dispatch(s2, p_axpy, &a2, sizeof a2, groups, threads);
    gpu::memcpy_async(got.data(), dy, N * 4, gpu::kDeviceToHost, s2);
    gpu::stream_synchronize(s2);
    int bad = 0;
    for (uint32_t i = 0; i < N; ++i) bad += got[i] != 3.0f * x[i] + 1.0f;
    CHECK(bad == 0, "step 1: %d wrong values", bad);
    std::printf("1. copies + kernel + cross-stream event + D2H: %s\n", bad ? "FAIL" : "OK");

    // ---- 2. the shared CapturedGraph from src/core/graph.cpp
    {
        float one = 1.0f;
        gpu::memcpy_sync(ds, &one, 4, gpu::kHostToDevice);
        strata::core::CapturedGraph g;
        CHECK(g.begin(s, err), "begin: %s", err.c_str());
        Axpy w{(uint64_t) dx, (uint64_t) dy, 1.0f, N};
        Scale sc{(uint64_t) dy, (uint64_t) ds, N};
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        gpu::metal::dispatch(s, p_scale, &sc, sizeof sc, groups, threads);
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        CHECK(g.end(s, err), "end: %s", err.c_str());
        CHECK(g.nodes() == 3, "nodes %zu", g.nodes());
        // host model of y
        std::vector<float> m(N);
        for (uint32_t i = 0; i < N; ++i) m[i] = got[i];
        bool all = true;
        for (int rep = 0; rep < 5; ++rep) {
            const float f = rep % 2 ? 0.5f : 2.0f;   // the per-step value changes as DATA between replays
            float* sv = (float*) gpu::host_view(ds);
            gpu::stream_synchronize(s);
            *sv = f;
            CHECK(g.launch(s, err), "launch: %s", err.c_str());
            CHECK(g.wait_ms(2000), "wait_ms timed out");
            for (uint32_t i = 0; i < N; ++i) m[i] = ((m[i] + x[i]) * f) + x[i];
        }
        gpu::memcpy_sync(got.data(), dy, N * 4, gpu::kDeviceToHost);
        int wrong = 0;
        for (uint32_t i = 0; i < N; ++i) wrong += got[i] != m[i];
        all = wrong == 0;
        CHECK(all, "graph replays: %d wrong values", wrong);
        std::printf("2. shared CapturedGraph (src/core/graph.cpp): 3-kernel window, 5 replays with live data: %s\n", all ? "OK" : "FAIL");

        strata::core::GraphRegistry reg(s);
        int bodies = 0;
        for (int k = 0; k < 4; ++k)
            CHECK(reg.record(strata::core::LayerType::GDN, 1, [&] { ++bodies; gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads); }, err),
                  "record: %s", err.c_str());
        CHECK(bodies == 1 && reg.size() == 1, "registry captured %d bodies", bodies);
        CHECK(reg.launch(strata::core::LayerType::GDN, 1, 2000, err), "registry launch: %s", err.c_str());
        std::printf("   GraphRegistry: body captured once over 4 records, launch+wait: %s\n", bodies == 1 ? "OK" : "FAIL");
    }

    // ---- 3. a mapped host buffer written by a kernel, read by the host with no copy
    {
        float* dview = nullptr;
        CHECK(gpu::host_device_pointer((void**) &dview, hx) == gpu::kSuccess, "host_device_pointer");
        std::memset(hx, 0, N * 4);
        Axpy w{(uint64_t) dx, (uint64_t) dview, 1.0f, N};
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        gpu::stream_synchronize(s);
        int wrong = 0;
        for (uint32_t i = 0; i < N; ++i) wrong += hx[i] != x[i];
        CHECK(wrong == 0, "mapped: %d wrong", wrong);
        std::printf("3. kernel -> mapped host buffer, host reads it in place: %s\n", wrong ? "FAIL" : "OK");
    }

    // ---- 4. replay cost of a 1,000-dispatch window
    {
        strata::core::CapturedGraph g;
        Axpy w{(uint64_t) dx, (uint64_t) dy, 0.0f, 256};
        g.begin(s, err);
        for (int k = 0; k < 1000; ++k) gpu::metal::dispatch(s, p_axpy, &w, sizeof w, gpu::metal::Grid{1, 1, 1}, threads);
        g.end(s, err);
        for (int rep = 0; rep < 5; ++rep) {
            const double t0 = now_ms();
            g.launch(s, err);
            const double t1 = now_ms();
            g.wait_ms(5000);
            std::printf("4. 1000-dispatch window: replay (encode+commit) %.3f ms, until complete %.3f ms\n", t1 - t0, now_ms() - t0);
        }
    }
    // ---- 5. event query and sync after stream_destroy()
    {
        gpu::Stream s_tmp = nullptr;
        gpu::Event ev_tmp = nullptr;
        CHECK(gpu::stream_create(&s_tmp, gpu::kStreamNonBlocking) == gpu::kSuccess, "tmp stream");
        CHECK(gpu::event_create(&ev_tmp, gpu::kEventDisableTiming) == gpu::kSuccess, "tmp event");
        Axpy w{(uint64_t) dx, (uint64_t) dy, 0.0f, 256};
        CHECK(gpu::metal::dispatch(s_tmp, p_axpy, &w, sizeof w, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "tmp dispatch");
        CHECK(gpu::event_record(ev_tmp, s_tmp) == gpu::kSuccess, "tmp event_record 1");
        CHECK(gpu::event_record(ev_tmp, s_tmp) == gpu::kSuccess, "tmp event_record 2 (same stream)");
        CHECK(gpu::stream_destroy(s_tmp) == gpu::kSuccess, "tmp stream_destroy");
        CHECK(gpu::event_synchronize(ev_tmp) == gpu::kSuccess, "event_synchronize after stream_destroy");
        CHECK(gpu::event_query(ev_tmp) == gpu::kSuccess, "event_query after stream_destroy");
        CHECK(gpu::stream_wait_event(s, ev_tmp) == gpu::kSuccess, "stream_wait_event after stream_destroy");
        CHECK(gpu::stream_synchronize(s) == gpu::kSuccess, "stream_synchronize after wait on destroyed stream event");
        CHECK(gpu::event_destroy(nullptr) == gpu::kSuccess, "event_destroy(nullptr)");
        CHECK(gpu::event_destroy(ev_tmp) == gpu::kSuccess, "tmp event_destroy");

        // 5b. destroy waited event and its recording stream BEFORE the waiting stream synchronizes
        {
            gpu::Stream s_rec = nullptr;
            gpu::Event ev_wait = nullptr;
            float* d_buf = nullptr;
            CHECK(gpu::stream_create(&s_rec, gpu::kStreamNonBlocking) == gpu::kSuccess, "5b stream_create");
            CHECK(gpu::event_create(&ev_wait, gpu::kEventDisableTiming) == gpu::kSuccess, "5b event_create");
            CHECK(gpu::malloc_device((void**) &d_buf, 256 * sizeof(float)) == gpu::kSuccess, "5b malloc");
            CHECK(gpu::memset_async(d_buf, 0, 256 * sizeof(float), s_rec) == gpu::kSuccess, "5b memset");
            Axpy w1{(uint64_t) dx, (uint64_t) d_buf, 2.0f, 256};
            CHECK(gpu::metal::dispatch(s_rec, p_axpy, &w1, sizeof w1, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "5b dispatch 1");
            CHECK(gpu::event_record(ev_wait, s_rec) == gpu::kSuccess, "5b event_record");
            CHECK(gpu::stream_wait_event(s, ev_wait) == gpu::kSuccess, "5b stream_wait_event");
            Axpy w2{(uint64_t) dx, (uint64_t) d_buf, 3.0f, 256};
            CHECK(gpu::metal::dispatch(s, p_axpy, &w2, sizeof w2, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "5b dispatch 2");
            CHECK(gpu::event_destroy(ev_wait) == gpu::kSuccess, "5b event_destroy before sync");
            CHECK(gpu::stream_destroy(s_rec) == gpu::kSuccess, "5b stream_destroy before sync");
            CHECK(gpu::stream_synchronize(s) == gpu::kSuccess, "5b stream_synchronize");
            const float* hv = (const float*) gpu::host_view(d_buf);
            int wrong = 0;
            for (uint32_t i = 0; i < 256; ++i) wrong += hv[i] != 5.0f * x[i];
            CHECK(wrong == 0, "5b waited event destroy before sync: %d wrong", wrong);
            CHECK(gpu::free_device(d_buf) == gpu::kSuccess, "5b free");
        }

        // 5c. re-record waited event on a different stream and destroy original stream BEFORE the waiting stream synchronizes
        {
            gpu::Stream s_rec1 = nullptr, s_rec2 = nullptr;
            gpu::Event ev_reuse = nullptr;
            float* d_buf = nullptr;
            CHECK(gpu::stream_create(&s_rec1, gpu::kStreamNonBlocking) == gpu::kSuccess, "5c stream_create 1");
            CHECK(gpu::stream_create(&s_rec2, gpu::kStreamNonBlocking) == gpu::kSuccess, "5c stream_create 2");
            CHECK(gpu::event_create(&ev_reuse, gpu::kEventDisableTiming) == gpu::kSuccess, "5c event_create");
            CHECK(gpu::malloc_device((void**) &d_buf, 256 * sizeof(float)) == gpu::kSuccess, "5c malloc");
            CHECK(gpu::memset_async(d_buf, 0, 256 * sizeof(float), s_rec1) == gpu::kSuccess, "5c memset");
            Axpy w1{(uint64_t) dx, (uint64_t) d_buf, 1.0f, 256};
            CHECK(gpu::metal::dispatch(s_rec1, p_axpy, &w1, sizeof w1, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "5c dispatch 1");
            CHECK(gpu::event_record(ev_reuse, s_rec1) == gpu::kSuccess, "5c event_record 1");
            CHECK(gpu::stream_wait_event(s, ev_reuse) == gpu::kSuccess, "5c stream_wait_event");
            Axpy w2{(uint64_t) dx, (uint64_t) d_buf, 4.0f, 256};
            CHECK(gpu::metal::dispatch(s, p_axpy, &w2, sizeof w2, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "5c dispatch 2");
            CHECK(gpu::event_record(ev_reuse, s_rec2) == gpu::kSuccess, "5c event_record 2 (re-record before sync)");
            CHECK(gpu::stream_destroy(s_rec1) == gpu::kSuccess, "5c stream_destroy 1 before sync");
            CHECK(gpu::stream_synchronize(s) == gpu::kSuccess, "5c stream_synchronize");
            const float* hv = (const float*) gpu::host_view(d_buf);
            int wrong = 0;
            for (uint32_t i = 0; i < 256; ++i) wrong += hv[i] != 5.0f * x[i];
            CHECK(wrong == 0, "5c waited event re-record before sync: %d wrong", wrong);
            CHECK(gpu::event_destroy(ev_reuse) == gpu::kSuccess, "5c event_destroy");
            CHECK(gpu::stream_destroy(s_rec2) == gpu::kSuccess, "5c stream_destroy 2");
            CHECK(gpu::free_device(d_buf) == gpu::kSuccess, "5c free");
        }

        std::printf("5. event query/sync/wait lifetimes (destroy & re-record before sync): OK\n");
    }

    // ---- 6. concurrent free_device() calls on the same pointer
    {
        int bad_races = 0;
        for (int iter = 0; iter < 64; ++iter) {
            void* tmp = nullptr;
            CHECK(gpu::malloc_device(&tmp, 4096) == gpu::kSuccess, "concurrent free malloc %d", iter);
            if (!tmp) break;
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            gpu::Error e1 = gpu::kErrorLaunchFailure, e2 = gpu::kErrorLaunchFailure;
            auto worker = [&](gpu::Error* out) {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                *out = gpu::free_device(tmp);
            };
            std::thread t1(worker, &e1);
            std::thread t2(worker, &e2);
            while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
            go.store(true, std::memory_order_release);
            t1.join();
            t2.join();
            const bool ok = (e1 == gpu::kSuccess && e2 == gpu::kErrorInvalidValue) ||
                            (e2 == gpu::kSuccess && e1 == gpu::kErrorInvalidValue);
            if (!ok) ++bad_races;
        }
        CHECK(bad_races == 0, "concurrent free_device: %d unexpected results", bad_races);
        std::printf("6. concurrent free_device() race check (64 iters): %s\n", bad_races ? "FAIL" : "OK");
    }

    // ---- 7. worker-thread dispatch loop (no default autorelease pool)
    {
        std::atomic<int> worker_fail{0};
        std::thread worker([&] {
            gpu::DeviceProp prop{};
            if (gpu::get_device_properties(&prop, 0) != gpu::kSuccess || prop.name[0] == '\0') {
                worker_fail.fetch_add(1);
            }
            gpu::Stream ws = nullptr;
            float* wb = nullptr;
            if (gpu::stream_create(&ws, gpu::kStreamNonBlocking) != gpu::kSuccess ||
                gpu::malloc_device((void**) &wb, 256 * sizeof(float)) != gpu::kSuccess) {
                worker_fail.fetch_add(1);
                if (wb) gpu::free_device(wb);
                if (ws) gpu::stream_destroy(ws);
                return;
            }
            if (gpu::memset_async(wb, 0, 256 * sizeof(float), ws) != gpu::kSuccess) worker_fail.fetch_add(1);
            Axpy w{(uint64_t) dx, (uint64_t) wb, 1.0f, 256};
            for (int iter = 0; iter < 200; ++iter) {
                if (gpu::metal::dispatch(ws, p_axpy, &w, sizeof w, gpu::metal::Grid{1, 1, 1}, threads) != gpu::kSuccess) {
                    worker_fail.fetch_add(1);
                    break;
                }
                if ((iter % 10) == 9 && gpu::stream_synchronize(ws) != gpu::kSuccess) {
                    worker_fail.fetch_add(1);
                    break;
                }
            }
            std::vector<float> out(256, -1.0f);
            if (gpu::memcpy_async(out.data(), wb, 256 * sizeof(float), gpu::kDeviceToHost, ws) != gpu::kSuccess ||
                gpu::stream_synchronize(ws) != gpu::kSuccess) {
                worker_fail.fetch_add(1);
            } else {
                for (uint32_t i = 0; i < 256; ++i) {
                    if (out[i] != 200.0f * x[i]) {
                        worker_fail.fetch_add(1);
                        break;
                    }
                }
            }
            if (gpu::free_device(wb) != gpu::kSuccess) worker_fail.fetch_add(1);
            if (gpu::stream_destroy(ws) != gpu::kSuccess) worker_fail.fetch_add(1);
        });
        worker.join();
        CHECK(worker_fail.load() == 0, "worker-thread dispatch loop: %d failures", worker_fail.load());
        std::printf("7. worker-thread dispatch loop (200 iters): %s\n", worker_fail.load() ? "FAIL" : "OK");
    }

    // ---- 8. non-default stream drained by device_synchronize() and free_device()
    {
        gpu::Stream s_nd = nullptr;
        float* d_nd = nullptr;
        CHECK(gpu::stream_create(&s_nd, gpu::kStreamNonBlocking) == gpu::kSuccess, "8 stream_create");
        CHECK(gpu::malloc_device((void**) &d_nd, 256 * sizeof(float)) == gpu::kSuccess, "8 malloc");
        CHECK(gpu::memset_async(d_nd, 0, 256 * sizeof(float), s_nd) == gpu::kSuccess, "8 memset");
        Axpy w{(uint64_t) dx, (uint64_t) d_nd, 1.0f, 256};
        for (int iter = 0; iter < 16; ++iter) {
            CHECK(gpu::metal::dispatch(s_nd, p_axpy, &w, sizeof w, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "8 dispatch %d", iter);
        }
        // Do NOT call stream_synchronize(s_nd): device_synchronize() must flush and wait on s_nd.
        CHECK(gpu::device_synchronize() == gpu::kSuccess, "8 device_synchronize");
        const float* hv = (const float*) gpu::host_view(d_nd);
        int wrong = 0;
        for (uint32_t i = 0; i < 256; ++i) wrong += hv[i] != 16.0f * x[i];
        CHECK(wrong == 0, "8 device_synchronize non-default stream: %d wrong", wrong);

        // Enqueue more work on s_nd and free_device() directly without stream_synchronize(s_nd).
        for (int iter = 0; iter < 16; ++iter) {
            CHECK(gpu::metal::dispatch(s_nd, p_axpy, &w, sizeof w, gpu::metal::Grid{1, 1, 1}, threads) == gpu::kSuccess, "8 dispatch2 %d", iter);
        }
        CHECK(gpu::free_device(d_nd) == gpu::kSuccess, "8 free_device after non-default stream work");
        CHECK(gpu::stream_destroy(s_nd) == gpu::kSuccess, "8 stream_destroy");
        std::printf("8. non-default stream drained by device_synchronize() and free_device(): %s\n", wrong ? "FAIL" : "OK");
    }

    const auto st = gpu::metal::stats();
    std::printf("stats: %llu dispatches, %llu command buffers, %llu blits, %llu host syncs\n", (unsigned long long) st.dispatches,
                (unsigned long long) st.command_buffers, (unsigned long long) st.blits, (unsigned long long) st.host_syncs);
    gpu::free_device(dx); gpu::free_device(dy); gpu::free_device(ds); gpu::free_host(hx);
    gpu::event_destroy(ev);
    gpu::stream_destroy(s); gpu::stream_destroy(s2);
    std::printf(g_fail ? "RESULT: %d FAILED\n" : "RESULT: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
