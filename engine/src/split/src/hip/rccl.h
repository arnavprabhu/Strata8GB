// AMD only: RCCL for the prompt path's chunk sums (the rules and the loader are hip/rccl_dl.hpp: loaded at run time, never linked). open() loads the library, makes
// one communicator per card and runs a self-test (a four-card fp16 all-reduce whose sums must come back exact) before the engine may use it; any failure is one line
// and the host exchange. The engine calls the six functions only through the RcclApi pointers.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "rccl_dl.hpp"

namespace fnx {

struct RcclState {
    RcclApi api;
    std::vector<void*> comm;   // [card]
    ~RcclState() {
        for (void* c : comm)
            if (c && api.CommDestroy) api.CommDestroy(c);
        // (the library stays loaded: RCCL's helper threads may still be winding down)
    }
};

namespace rccl_detail {
static __global__ void k_fill16(__half* p, int n, float scale) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) p[e] = __float2half((float) (e % 16) * scale);
}
static __global__ void k_check16(const __half* p, int n, float scale, unsigned* bad) {
    unsigned b = 0;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) b += __half2float(p[e]) != (float) (e % 16) * scale;
    if (b) atomicAdd(bad, b);
}
}  // namespace rccl_detail

// devs: the cards' device ordinals. On success st holds the communicators; why is the library path (or the reason for the failure).
inline bool rccl_open(const std::vector<int>& devs, std::shared_ptr<RcclState>& st, std::string& why) {
    auto s = std::make_shared<RcclState>();
    if (!rccl_load(s->api, "", why)) return false;
    const std::string lib = why;
    const int n = (int) devs.size();
    s->comm.assign((size_t) n, nullptr);
    auto fail = [&](const char* what, int r) {
        why = std::string(what) + (s->api.ErrorString ? std::string(": ") + s->api.ErrorString(r) : std::string(" failed"));
        return false;
    };
    int r = s->api.CommInitAll(s->comm.data(), n, devs.data());
    if (r != RCCL_SUCCESS) {
        s->comm.assign((size_t) n, nullptr);
        return fail("ncclCommInitAll", r);
    }
    // the self-test: every card holds (e % 16) * (card + 1) as fp16, the sum must be (e % 16) * n (n + 1) / 2 on every card, in full
    const int cnt = 1 << 18;
    const float scale_sum = (float) (n * (n + 1) / 2);
    std::vector<__half*> buf((size_t) n, nullptr);
    std::vector<unsigned*> bad((size_t) n, nullptr);
    std::vector<hipStream_t> str((size_t) n, nullptr);
    auto free_card = [&](int i) {
        hipSetDevice(devs[(size_t) i]);
        if (buf[(size_t) i]) { hipFree(buf[(size_t) i]); buf[(size_t) i] = nullptr; }
        if (bad[(size_t) i]) { hipFree(bad[(size_t) i]); bad[(size_t) i] = nullptr; }
        if (str[(size_t) i]) { hipStreamDestroy(str[(size_t) i]); str[(size_t) i] = nullptr; }
    };
    auto cleanup_all = [&] {
        for (int i = 0; i < n; ++i) free_card(i);
    };
    bool query_err = false;
    auto wait_streams = [&] {
        return rccl_wait_streams(n, std::chrono::seconds(30), [&](int i) {
            if (!str[(size_t) i]) return false;
            if (hipSetDevice(devs[(size_t) i]) != hipSuccess) {
                query_err = true;
                hipGetLastError();
                return false;
            }
            const hipError_t q = hipStreamQuery(str[(size_t) i]);
            if (q == hipErrorNotReady) return true;
            if (q != hipSuccess) {
                query_err = true;
                hipGetLastError();
            }
            return false;
        });
    };
    for (int i = 0; i < n; ++i) {
        if (hipSetDevice(devs[(size_t) i]) != hipSuccess || hipMalloc((void**) &buf[(size_t) i], (size_t) cnt * 2) != hipSuccess ||
            hipMalloc((void**) &bad[(size_t) i], 4) != hipSuccess || hipStreamCreateWithFlags(&str[(size_t) i], hipStreamNonBlocking) != hipSuccess) {
            cleanup_all();
            hipGetLastError();
            why = "the self-test buffers could not be allocated";
            return false;
        }
    }
    for (int i = 0; i < n; ++i) {
        hipSetDevice(devs[(size_t) i]);
        hipMemset(bad[(size_t) i], 0, 4);
        rccl_detail::k_fill16<<<256, 256, 0, str[(size_t) i]>>>(buf[(size_t) i], cnt, (float) (i + 1));
    }
    r = s->api.GroupStart();
    for (int i = 0; i < n && r == RCCL_SUCCESS; ++i) {
        hipSetDevice(devs[(size_t) i]);
        r = s->api.AllReduce(buf[(size_t) i], buf[(size_t) i], (size_t) cnt, RCCL_FLOAT16, RCCL_SUM, s->comm[(size_t) i], (void*) str[(size_t) i]);
    }
    const int r2 = s->api.GroupEnd();
    if (r == RCCL_SUCCESS) r = r2;
    if (r != RCCL_SUCCESS) {
        rccl_cleanup_idle(wait_streams(), free_card);
        hipGetLastError();
        return fail("ncclAllReduce", r);
    }
    for (int i = 0; i < n; ++i) {
        hipSetDevice(devs[(size_t) i]);
        rccl_detail::k_check16<<<256, 256, 0, str[(size_t) i]>>>(buf[(size_t) i], cnt, scale_sum, bad[(size_t) i]);
    }
    // a bounded wait (30 s): a collective that never completes must not hang the start
    const std::vector<bool> idle = wait_streams();
    bool all_idle = true;
    for (bool ok : idle)
        if (!ok) all_idle = false;
    if (!all_idle) {
        rccl_cleanup_idle(idle, free_card);
        hipGetLastError();
        why = "the self-test all-reduce did not finish in 30 s";
        return false;   // (still-busy cards' buffers stay: their kernels may still be running)
    }
    unsigned total = 0;
    for (int i = 0; i < n; ++i) {
        hipSetDevice(devs[(size_t) i]);
        unsigned b = 0;
        hipMemcpy(&b, bad[(size_t) i], 4, hipMemcpyDeviceToHost);
        total += b;
    }
    cleanup_all();
    const hipError_t last_err = hipGetLastError();
    if (query_err || last_err != hipSuccess) {
        why = "a HIP error during the self-test";
        return false;
    }
    if (total) {
        why = "the self-test sum was wrong in " + std::to_string(total) + " values";
        return false;
    }
    st = s;
    why = lib;
    return true;
}

}  // namespace fnx
