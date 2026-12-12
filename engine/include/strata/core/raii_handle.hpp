#pragma once
// Backend-agnostic move-only RAII wrappers for GPU device buffers, host pinned/polled buffers,
// streams/queues, events, and executable graphs.
//
// Zero runtime overhead in hot loops: callers access the underlying raw pointer/handle via `.get()`.
// Supports both owned handles (freed/destroyed on reset or destruction on their bound device/context)
// and non-owning borrowed references (e.g. external streams, default SYCL queue, shared weight blobs).

#include <functional>
#include <utility>
#include <vector>

namespace strata::core {

struct DeviceBufferKind {};
struct HostBufferKind {};
struct PolledHostBufferKind {};

using PreFreeHook = std::function<void(void*)>;

template <typename T, typename Backend, typename Kind>
class BufferHandle {
public:
    using ContextHandle = typename Backend::ContextHandle;

    BufferHandle() noexcept = default;
    ~BufferHandle() noexcept { reset(); }

    BufferHandle(const BufferHandle&) = delete;
    BufferHandle& operator=(const BufferHandle&) = delete;

    BufferHandle(BufferHandle&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          device_(std::exchange(other.device_, -1)),
          ctx_(std::exchange(other.ctx_, ContextHandle{})),
          owned_(std::exchange(other.owned_, false)),
          pre_free_(std::move(other.pre_free_)) {}

    BufferHandle& operator=(BufferHandle&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            device_ = std::exchange(other.device_, -1);
            ctx_ = std::exchange(other.ctx_, ContextHandle{});
            owned_ = std::exchange(other.owned_, false);
            pre_free_ = std::move(other.pre_free_);
        }
        return *this;
    }

    /// Take ownership of `ptr` allocated on `device` (and optional backend context `ctx`).
    void adopt(T* ptr, int device = -1, ContextHandle ctx = ContextHandle{}, PreFreeHook hook = {}) noexcept {
        reset();
        ptr_ = ptr;
        device_ = device;
        ctx_ = ctx;
        owned_ = (ptr != nullptr);
        pre_free_ = std::move(hook);
    }

    /// Overload for callers that pass a pre-free hook without specifying a backend context.
    void adopt_with_hook(T* ptr, int device, PreFreeHook hook) noexcept {
        adopt(ptr, device, ContextHandle{}, std::move(hook));
    }

    /// Store a non-owning reference (will not be freed or invoke pre-free hooks).
    void borrow(T* ptr, int device = -1, ContextHandle ctx = ContextHandle{}) noexcept {
        reset();
        ptr_ = ptr;
        device_ = device;
        ctx_ = ctx;
        owned_ = false;
        pre_free_ = nullptr;
    }

    /// Attach or replace a pre-free hook on an owned buffer.
    void set_pre_free(PreFreeHook hook) noexcept {
        pre_free_ = std::move(hook);
    }

    /// Release ownership without freeing and return the raw pointer.
    T* release() noexcept {
        T* p = std::exchange(ptr_, nullptr);
        device_ = -1;
        ctx_ = ContextHandle{};
        owned_ = false;
        pre_free_ = nullptr;
        return p;
    }

    /// Free the buffer if owned, then reset to empty.
    void reset() noexcept {
        T* p = std::exchange(ptr_, nullptr);
        const int dev = std::exchange(device_, -1);
        ContextHandle ctx = std::exchange(ctx_, ContextHandle{});
        const bool was_owned = std::exchange(owned_, false);
        PreFreeHook hook = std::move(pre_free_);
        pre_free_ = nullptr;
        if (p != nullptr && was_owned) {
            Backend::free_buffer(Kind{}, static_cast<void*>(p), dev, ctx, hook);
        }
    }

    T* get() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }
    bool owned() const noexcept { return owned_ && ptr_ != nullptr; }
    int device() const noexcept { return device_; }
    ContextHandle context() const noexcept { return ctx_; }

private:
    T* ptr_ = nullptr;
    int device_ = -1;
    ContextHandle ctx_{};
    bool owned_ = false;
    PreFreeHook pre_free_;
};

template <typename Backend>
class StreamHandle {
public:
    using NativeHandle = typename Backend::StreamType;

    StreamHandle() noexcept = default;
    ~StreamHandle() noexcept { reset(); }

    StreamHandle(const StreamHandle&) = delete;
    StreamHandle& operator=(const StreamHandle&) = delete;

    StreamHandle(StreamHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, NativeHandle{})),
          device_(std::exchange(other.device_, -1)),
          owned_(std::exchange(other.owned_, false)) {}

    StreamHandle& operator=(StreamHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, NativeHandle{});
            device_ = std::exchange(other.device_, -1);
            owned_ = std::exchange(other.owned_, false);
        }
        return *this;
    }

    /// Take ownership of `h` created on `device`. Non-destroyable streams (e.g. SYCL default queue)
    /// are automatically recorded as non-owning so they can never be destroyed.
    void adopt(NativeHandle h, int device = -1) noexcept {
        reset();
        handle_ = h;
        device_ = device;
        owned_ = (h != NativeHandle{}) && !Backend::is_non_destroyable_stream(h);
    }

    /// Store a non-owning reference (e.g. external shared stream or default queue).
    void borrow(NativeHandle h, int device = -1) noexcept {
        reset();
        handle_ = h;
        device_ = device;
        owned_ = false;
    }

    /// Synchronize the stream/queue if non-null (safe on both owned and borrowed streams).
    void sync() const noexcept {
        if (handle_ != NativeHandle{}) {
            Backend::sync_stream(handle_, device_);
        }
    }

    NativeHandle release() noexcept {
        NativeHandle h = std::exchange(handle_, NativeHandle{});
        device_ = -1;
        owned_ = false;
        return h;
    }

    void reset() noexcept {
        NativeHandle h = std::exchange(handle_, NativeHandle{});
        const int dev = std::exchange(device_, -1);
        const bool was_owned = std::exchange(owned_, false);
        if (h != NativeHandle{} && was_owned && !Backend::is_non_destroyable_stream(h)) {
            Backend::sync_stream(h, dev);
            Backend::destroy_stream(h, dev);
        }
    }

    NativeHandle get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != NativeHandle{}; }
    bool owned() const noexcept { return owned_ && handle_ != NativeHandle{}; }
    int device() const noexcept { return device_; }

private:
    NativeHandle handle_{};
    int device_ = -1;
    bool owned_ = false;
};

template <typename Backend>
class EventHandle {
public:
    using NativeHandle = typename Backend::EventType;

    EventHandle() noexcept = default;
    ~EventHandle() noexcept { reset(); }

    EventHandle(const EventHandle&) = delete;
    EventHandle& operator=(const EventHandle&) = delete;

    EventHandle(EventHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, NativeHandle{})),
          device_(std::exchange(other.device_, -1)),
          owned_(std::exchange(other.owned_, false)) {}

    EventHandle& operator=(EventHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, NativeHandle{});
            device_ = std::exchange(other.device_, -1);
            owned_ = std::exchange(other.owned_, false);
        }
        return *this;
    }

    void adopt(NativeHandle h, int device = -1) noexcept {
        reset();
        handle_ = h;
        device_ = device;
        owned_ = (h != NativeHandle{});
    }

    void borrow(NativeHandle h, int device = -1) noexcept {
        reset();
        handle_ = h;
        device_ = device;
        owned_ = false;
    }

    NativeHandle release() noexcept {
        NativeHandle h = std::exchange(handle_, NativeHandle{});
        device_ = -1;
        owned_ = false;
        return h;
    }

    void reset() noexcept {
        NativeHandle h = std::exchange(handle_, NativeHandle{});
        const int dev = std::exchange(device_, -1);
        const bool was_owned = std::exchange(owned_, false);
        if (h != NativeHandle{} && was_owned) {
            Backend::destroy_event(h, dev);
        }
    }

    NativeHandle get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != NativeHandle{}; }
    bool owned() const noexcept { return owned_ && handle_ != NativeHandle{}; }
    int device() const noexcept { return device_; }

private:
    NativeHandle handle_{};
    int device_ = -1;
    bool owned_ = false;
};

template <typename Backend>
class GraphExecHandle {
public:
    using NativeHandle = typename Backend::GraphExecType;

    GraphExecHandle() noexcept = default;
    ~GraphExecHandle() noexcept { reset(); }

    GraphExecHandle(const GraphExecHandle&) = delete;
    GraphExecHandle& operator=(const GraphExecHandle&) = delete;

    GraphExecHandle(GraphExecHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, NativeHandle{})),
          device_(std::exchange(other.device_, -1)),
          owned_(std::exchange(other.owned_, false)) {}

    GraphExecHandle& operator=(GraphExecHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, NativeHandle{});
            device_ = std::exchange(other.device_, -1);
            owned_ = std::exchange(other.owned_, false);
        }
        return *this;
    }

    void adopt(NativeHandle h, int device = -1) noexcept {
        reset();
        handle_ = h;
        device_ = device;
        owned_ = (h != NativeHandle{});
    }

    void borrow(NativeHandle h, int device = -1) noexcept {
        reset();
        handle_ = h;
        device_ = device;
        owned_ = false;
    }

    NativeHandle release() noexcept {
        NativeHandle h = std::exchange(handle_, NativeHandle{});
        device_ = -1;
        owned_ = false;
        return h;
    }

    void reset() noexcept {
        NativeHandle h = std::exchange(handle_, NativeHandle{});
        const int dev = std::exchange(device_, -1);
        const bool was_owned = std::exchange(owned_, false);
        if (h != NativeHandle{} && was_owned) {
            Backend::destroy_graph_exec(h, dev);
        }
    }

    NativeHandle get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != NativeHandle{}; }
    bool owned() const noexcept { return owned_ && handle_ != NativeHandle{}; }
    int device() const noexcept { return device_; }

private:
    NativeHandle handle_{};
    int device_ = -1;
    bool owned_ = false;
};

}  // namespace strata::core
