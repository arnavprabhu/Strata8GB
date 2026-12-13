// src/kernels/cpu/pool_stress.cpp - issue #29: the expert pool under the load a big-VRAM card gives it.
//
// With most experts resident on the GPU, many layers hand the pool nothing, the workers go to sleep in the middle
// of a request, and the next tiny batch (one or two experts) is often finished by the host and the awake workers
// before a sleeper has even woken.  That late wake-up is what the park/claim protocol has to survive.  This drives
// hundreds of thousands of such batches - 0-4 jobs, run() and run_split(), with pauses long enough for the workers
// to sleep - and checks that every batch returns, with every job's output written.  A watchdog thread turns a
// hang into a failure instead of a frozen test.
//
//   pool_stress [seconds]        (default 20)
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 20.0;
    const cpu::CpuFeatures feat = cpu::cpu_features();
    const bool has_s2 = feat.usable();
    const bool has_native = cpu::cpu_avx1_ok() && cpu::native_experts_available();
    if (!has_s2 && !has_native) {
        std::printf("CPU lacks %s and native AVX1 support: pool_stress SKIPPED\n", feat.reason());
        return 77;
    }
    const bool has_pf = has_native && cpu::cpu_avx2_ok();
    constexpr int NJ = 4;
    constexpr int kGgmlTypeQ4_0 = 2;

    std::vector<std::vector<uint8_t>> blobs;
    std::vector<float> x(cpu::H, 0.25f);
    cpu::ActQ act{};
    std::vector<float> out;
    std::vector<cpu::ExpertJob> jobs;
    if (has_s2) {
        blobs.assign(NJ, std::vector<uint8_t>(cpu::BLOB, 0));
        cpu::act_quant_q8_1(x.data(), cpu::H, act);
        out.resize((size_t) NJ * cpu::H);
        jobs.resize(NJ);
        for (int e = 0; e < NJ; ++e) {
            jobs[(size_t) e].blob = blobs[(size_t) e].data();
            jobs[(size_t) e].act = &act;
            jobs[(size_t) e].out = out.data() + (size_t) e * cpu::H;
            jobs[(size_t) e].slot = e;
        }
    }

    cpu::NativeFmt nf;
    std::vector<uint8_t> nblob;
    std::vector<std::vector<uint8_t>> nact;
    std::vector<float> nout;
    std::vector<cpu::ExpertJobMulti> njobs;
    constexpr int kPfExperts = 32;
    std::vector<uint16_t> pf_router;
    std::vector<float> pf_x;
    std::vector<int32_t> pf_res;
    if (has_native) {
        std::string err;
        if (!cpu::native_fmt(kGgmlTypeQ4_0, kGgmlTypeQ4_0, cpu::H, cpu::FF, nf, err)) {
            std::fprintf(stderr, "pool_stress: native_fmt Q4_0 failed: %s\n", err.c_str());
            return 1;
        }
        nblob.assign(nf.bytes, 0);
        nact.assign(2, std::vector<uint8_t>(cpu::kNativeActBytes, 0));
        for (int t = 0; t < 2; ++t) cpu::native_quant_act(nf, x.data(), nact[(size_t) t].data());
        nout.resize((size_t) NJ * 2 * cpu::H);
        njobs.resize(NJ);
        for (int e = 0; e < NJ; ++e) {
            njobs[(size_t) e].blob = nblob.data();
            njobs[(size_t) e].nt = (e % 2) + 1;
            for (int t = 0; t < njobs[(size_t) e].nt; ++t) {
                njobs[(size_t) e].nact[t] = nact[(size_t) t].data();
                njobs[(size_t) e].out[t] = nout.data() + ((size_t) e * 2 + (size_t) t) * cpu::H;
            }
        }
        if (has_pf) {
            pf_router.assign((size_t) kPfExperts * cpu::H, 0x3c00u);
            pf_x.assign(2 * (size_t) cpu::H, 0.25f);
            pf_res.assign(kPfExperts, -1);
            for (int e = 0; e < kPfExperts; e += 4) pf_res[(size_t) e] = 0;
        }
    }

    cpu::ExpertPool pool;
    std::printf("pool_stress: %d workers + host, %.0f s (s2=%d native=%d pf=%d)\n",
                pool.workers(), seconds, (int) has_s2, (int) has_native, (int) (has_pf && pool.l3_prefetch_ready()));

    // the watchdog: a batch that does not return within 10 s is a hang
    std::atomic<long long> beat{0};
    std::atomic<bool> finished{false};
    std::thread dog([&] {
        long long last = -1;
        auto since = std::chrono::steady_clock::now();
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const long long b = beat.load();
            const auto now = std::chrono::steady_clock::now();
            if (b != last) { last = b; since = now; continue; }
            if (now - since > std::chrono::seconds(10)) {
                std::printf("\npool_stress: HANG - batch %lld has not returned for 10 s\n", b);
                std::fflush(stdout);
                std::_Exit(3);
            }
        }
    });

    constexpr int kMaxRange = 16;
    std::vector<std::atomic<int>> range_hits(kMaxRange);
    auto range_fn = [](void* ctx, int i) {
        auto* hits = static_cast<std::atomic<int>*>(ctx);
        hits[i].fetch_add(1, std::memory_order_relaxed);
    };

    std::mt19937 rng(29);
    const float SENTINEL = -1.2345e33f;
    long long batches = 0, sleeps = 0, missed = 0;
    long long s2_batches = 0, native_batches = 0, pf_batches = 0, range_batches = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(seconds)) {
        // now and then a gap long enough for every worker to go to sleep (the pool sleeps after 20 ms)
        if (rng() % 64 == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(21 + (int) (rng() % 10)));
            ++sleeps;
        } else if (rng() % 4 == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
        }
        const uint32_t pick = rng() % 10;
        if (has_s2 && pick < 4) {
            const int n = (int) (rng() % (NJ + 1));
            for (int e = 0; e < n; ++e) std::fill(jobs[(size_t) e].out, jobs[(size_t) e].out + cpu::H, SENTINEL);
            if (rng() % 2) pool.run(jobs.data(), n);
            else pool.run_split(jobs.data(), n);
            for (int e = 0; e < n; ++e)
                if (jobs[(size_t) e].out[0] == SENTINEL || jobs[(size_t) e].out[cpu::H - 1] == SENTINEL) ++missed;
            ++s2_batches;
        } else if (pick == 9) {
            const int nt = (int) (rng() % (kMaxRange + 1));
            for (int i = 0; i < nt; ++i) range_hits[(size_t) i].store(0, std::memory_order_relaxed);
            pool.run_range(nt, range_fn, range_hits.data());
            for (int i = 0; i < nt; ++i)
                if (range_hits[(size_t) i].load(std::memory_order_relaxed) != 1) ++missed;
            ++range_batches;
        } else if (has_native) {
            if (has_pf && pool.l3_prefetch_ready() && (rng() % 3 == 0)) {
                cpu::ExpertPool::L3Prefetch q;
                q.router = pf_router.data();
                q.n_embd = cpu::H;
                q.n_expert = kPfExperts;
                q.nt = 2;
                q.k = 8;
                q.top = 4;
                q.fmt = nf;
                q.blob = [&](int) { return (const uint8_t*) nblob.data(); };
                pool.prefetch_next(q, pf_x.data(), pf_res.data());
                ++pf_batches;
            }
            const int n = (int) (rng() % (NJ + 1));
            for (int e = 0; e < n; ++e)
                for (int t = 0; t < njobs[(size_t) e].nt; ++t)
                    std::fill(njobs[(size_t) e].out[t], njobs[(size_t) e].out[t] + cpu::H, SENTINEL);
            pool.run_split_multi_native(nf, njobs.data(), n);
            for (int e = 0; e < n; ++e)
                for (int t = 0; t < njobs[(size_t) e].nt; ++t)
                    if (njobs[(size_t) e].out[t][0] == SENTINEL || njobs[(size_t) e].out[t][cpu::H - 1] == SENTINEL)
                        ++missed;
            ++native_batches;
        } else {
            const int n = (int) (rng() % (NJ + 1));
            for (int e = 0; e < n; ++e) std::fill(jobs[(size_t) e].out, jobs[(size_t) e].out + cpu::H, SENTINEL);
            if (rng() % 2) pool.run(jobs.data(), n);
            else pool.run_split(jobs.data(), n);
            for (int e = 0; e < n; ++e)
                if (jobs[(size_t) e].out[0] == SENTINEL || jobs[(size_t) e].out[cpu::H - 1] == SENTINEL) ++missed;
            ++s2_batches;
        }
        beat.fetch_add(1);
        ++batches;
    }
    finished.store(true);
    dog.join();
    std::printf("pool_stress: %lld batches (s2=%lld native=%lld pf=%lld range=%lld, %lld after the workers slept), %lld jobs not run\n",
                batches, s2_batches, native_batches, pf_batches, range_batches, sleeps, missed);
    if (missed) {
        std::printf("pool_stress: FAILED\n");
        return 1;
    }
    std::printf("pool_stress OK\n");
    return 0;
}
