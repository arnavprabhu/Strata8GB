// engine/include/strata/inkling2/ink_moe_hook.hpp
// RAII registration guard for the process-global Inkling2 CUDA MoE profiler hook
// (g_ink_moe_hook / g_ink_moe_hook_ctx in engine/src/inkling2/cuda/ink_moe_cuda.cuh).
// Pure C++ header so both CUDA translation units and CPU-only unit tests share the exact guard.
#pragma once

namespace strata::ink {

using InkMoeHookFn = void (*)(int tag, void* ctx);

// Manages registration of (g_ink_moe_hook, g_ink_moe_hook_ctx) for a single runner instance.
// Destroying or resetting the guard clears both globals only when *ctx_slot still matches
// this guard's registered context, leaving any other active runner undisturbed.
class InkMoeHookGuard {
public:
    InkMoeHookGuard() noexcept = default;
    InkMoeHookGuard(InkMoeHookFn& hook_slot, void*& ctx_slot, InkMoeHookFn fn, void* ctx) noexcept {
        bind(hook_slot, ctx_slot, fn, ctx);
    }

    ~InkMoeHookGuard() noexcept { reset(); }

    InkMoeHookGuard(const InkMoeHookGuard&) = delete;
    InkMoeHookGuard& operator=(const InkMoeHookGuard&) = delete;

    InkMoeHookGuard(InkMoeHookGuard&& other) noexcept
        : hook_slot_(other.hook_slot_), ctx_slot_(other.ctx_slot_), ctx_(other.ctx_) {
        other.hook_slot_ = nullptr;
        other.ctx_slot_ = nullptr;
        other.ctx_ = nullptr;
    }

    InkMoeHookGuard& operator=(InkMoeHookGuard&& other) noexcept {
        if (this != &other) {
            reset();
            hook_slot_ = other.hook_slot_;
            ctx_slot_ = other.ctx_slot_;
            ctx_ = other.ctx_;
            other.hook_slot_ = nullptr;
            other.ctx_slot_ = nullptr;
            other.ctx_ = nullptr;
        }
        return *this;
    }

    void bind(InkMoeHookFn& hook_slot, void*& ctx_slot, InkMoeHookFn fn, void* ctx) noexcept {
        reset();
        if (fn != nullptr && ctx != nullptr) {
            ctx_slot = ctx;
            hook_slot = fn;
            hook_slot_ = &hook_slot;
            ctx_slot_ = &ctx_slot;
            ctx_ = ctx;
        }
    }

    void reset() noexcept {
        if (ctx_ != nullptr && hook_slot_ != nullptr && ctx_slot_ != nullptr) {
            if (*ctx_slot_ == ctx_) {
                *hook_slot_ = nullptr;
                *ctx_slot_ = nullptr;
            }
        }
        hook_slot_ = nullptr;
        ctx_slot_ = nullptr;
        ctx_ = nullptr;
    }

    void* context() const noexcept { return ctx_; }

    bool active() const noexcept {
        return ctx_ != nullptr && hook_slot_ != nullptr && ctx_slot_ != nullptr &&
               *ctx_slot_ == ctx_ && *hook_slot_ != nullptr;
    }

private:
    InkMoeHookFn* hook_slot_ = nullptr;
    void** ctx_slot_ = nullptr;
    void* ctx_ = nullptr;
};

}  // namespace strata::ink
