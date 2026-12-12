// Automated unit tests for strata/core/raii_handle.hpp:
// - Move-only & noexcept destructor static guarantees
// - Partial initialization refusal (no leaks on early return)
// - Multi-device teardown (owning device selected & restored per resource)
// - Deterministic teardown order (all streams synced before graphs/events/buffers; streams destroyed last)
// - Non-owning borrowed references (borrow() syncs streams but never frees/destroys)
// - Pre-free hooks (fire before free, move with handle, never double-fire)
// - Exception-tolerant destruction (a throwing backend on resource N never skips resource N+1)

#include "strata/core/raii_handle.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while (0)

struct FakeQueue {
    int id = 0;
    int device = 0;
    bool is_default = false;
};

struct FakeEvent {
    int id = 0;
    int device = 0;
};

struct FakeGraphExec {
    int id = 0;
    int device = 0;
};

struct MockLog {
    int current_device = 0;
    std::vector<std::string> events;
    std::unordered_set<void*> live_ptrs;
    std::unordered_set<FakeQueue*> live_streams;
    std::unordered_set<FakeEvent*> live_events;
    std::unordered_set<FakeGraphExec*> live_graphs;
    std::unordered_set<void*> throw_on_free;
    std::unordered_set<FakeQueue*> throw_on_sync;
    std::unordered_set<FakeQueue*> throw_on_destroy;

    void reset() {
        current_device = 0;
        events.clear();
        live_ptrs.clear();
        live_streams.clear();
        live_events.clear();
        live_graphs.clear();
        throw_on_free.clear();
        throw_on_sync.clear();
        throw_on_destroy.clear();
    }
};

MockLog g_log;

struct MockOnDevice {
    int prev = -1;
    bool switched = false;

    explicit MockOnDevice(int dev) noexcept {
        if (dev < 0 || dev == g_log.current_device) return;
        prev = g_log.current_device;
        g_log.current_device = dev;
        switched = true;
    }
    ~MockOnDevice() noexcept {
        if (switched) g_log.current_device = prev;
    }
};

struct MockBackend {
    using ContextHandle = FakeQueue*;
    using StreamType = FakeQueue*;
    using EventType = FakeEvent*;
    using GraphExecType = FakeGraphExec*;

    static bool is_non_destroyable_stream(StreamType s) noexcept {
        return s == nullptr || s->is_default;
    }

    static void free_buffer(strata::core::DeviceBufferKind, void* p, int dev, ContextHandle q,
                            const strata::core::PreFreeHook& hook) noexcept {
        const MockOnDevice on(dev);
        if (hook) {
            try { hook(p); } catch (...) {}
        }
        try {
            g_log.events.push_back("free_device:dev=" + std::to_string(g_log.current_device) +
                                   ":q=" + std::to_string(q ? q->id : -1));
            g_log.live_ptrs.erase(p);
            if (g_log.throw_on_free.count(p)) {
                throw std::runtime_error("simulated sycl::free failure");
            }
        } catch (...) {
            g_log.events.push_back("caught_free_device");
        }
    }

    static void free_buffer(strata::core::HostBufferKind, void* p, int dev, ContextHandle q,
                            const strata::core::PreFreeHook& hook) noexcept {
        const MockOnDevice on(dev);
        if (hook) {
            try { hook(p); } catch (...) {}
        }
        g_log.events.push_back("free_host:dev=" + std::to_string(g_log.current_device) +
                               ":q=" + std::to_string(q ? q->id : -1));
        g_log.live_ptrs.erase(p);
    }

    static void free_buffer(strata::core::PolledHostBufferKind, void* p, int dev, ContextHandle q,
                            const strata::core::PreFreeHook& hook) noexcept {
        (void) q;
        const MockOnDevice on(dev);
        if (hook) {
            try { hook(p); } catch (...) {}
        }
        g_log.events.push_back("free_polled_host:dev=" + std::to_string(g_log.current_device));
        g_log.live_ptrs.erase(p);
    }

    static void sync_stream(StreamType s, int dev) noexcept {
        if (!s) return;
        const MockOnDevice on(dev);
        try {
            g_log.events.push_back("sync_stream:" + std::to_string(s->id) +
                                   ":dev=" + std::to_string(g_log.current_device));
            if (g_log.throw_on_sync.count(s)) {
                throw std::runtime_error("simulated queue::wait failure");
            }
        } catch (...) {
            g_log.events.push_back("caught_sync_stream");
        }
    }

    static void destroy_stream(StreamType s, int dev) noexcept {
        if (is_non_destroyable_stream(s)) return;
        const MockOnDevice on(dev);
        try {
            g_log.events.push_back("destroy_stream:" + std::to_string(s->id) +
                                   ":dev=" + std::to_string(g_log.current_device));
            g_log.live_streams.erase(s);
            if (g_log.throw_on_destroy.count(s)) {
                throw std::runtime_error("simulated destroy_queue failure");
            }
        } catch (...) {
            g_log.events.push_back("caught_destroy_stream");
        }
    }

    static void destroy_event(EventType e, int dev) noexcept {
        if (!e) return;
        const MockOnDevice on(dev);
        g_log.events.push_back("destroy_event:" + std::to_string(e->id) +
                               ":dev=" + std::to_string(g_log.current_device));
        g_log.live_events.erase(e);
    }

    static void destroy_graph_exec(GraphExecType g, int dev) noexcept {
        if (!g) return;
        const MockOnDevice on(dev);
        g_log.events.push_back("destroy_graph:" + std::to_string(g->id) +
                               ":dev=" + std::to_string(g_log.current_device));
        g_log.live_graphs.erase(g);
    }
};

using DevBuf = strata::core::BufferHandle<float, MockBackend, strata::core::DeviceBufferKind>;
using HostBuf = strata::core::BufferHandle<float, MockBackend, strata::core::HostBufferKind>;
using PolledBuf = strata::core::BufferHandle<float, MockBackend, strata::core::PolledHostBufferKind>;
using StreamH = strata::core::StreamHandle<MockBackend>;
using EventH = strata::core::EventHandle<MockBackend>;
using GraphH = strata::core::GraphExecHandle<MockBackend>;

static_assert(!std::is_copy_constructible_v<DevBuf>);
static_assert(!std::is_copy_assignable_v<DevBuf>);
static_assert(std::is_move_constructible_v<DevBuf>);
static_assert(std::is_move_assignable_v<DevBuf>);
static_assert(std::is_nothrow_destructible_v<DevBuf>);

static_assert(!std::is_copy_constructible_v<StreamH>);
static_assert(!std::is_copy_assignable_v<StreamH>);
static_assert(std::is_move_constructible_v<StreamH>);
static_assert(std::is_move_assignable_v<StreamH>);
static_assert(std::is_nothrow_destructible_v<StreamH>);

static_assert(!std::is_copy_constructible_v<EventH>);
static_assert(!std::is_copy_assignable_v<EventH>);
static_assert(std::is_move_constructible_v<EventH>);
static_assert(std::is_move_assignable_v<EventH>);
static_assert(std::is_nothrow_destructible_v<EventH>);

static_assert(!std::is_copy_constructible_v<GraphH>);
static_assert(!std::is_copy_assignable_v<GraphH>);
static_assert(std::is_move_constructible_v<GraphH>);
static_assert(std::is_move_assignable_v<GraphH>);
static_assert(std::is_nothrow_destructible_v<GraphH>);

void test_partial_init_refusal() {
    g_log.reset();
    FakeQueue q0{10, 0, false};
    FakeQueue q1{11, 0, false};
    FakeEvent e0{20, 0};
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;

    struct PartialOwner {
        StreamH s0;
        StreamH s1;
        DevBuf d0;
        HostBuf h0;
        PolledBuf p0;
        EventH ev0;
        DevBuf d_unallocated;
        ~PartialOwner() noexcept {
            s0.sync();
            s1.sync();
        }
    };

    auto init_and_fail = [&]() -> bool {
        PartialOwner owner;
        g_log.live_streams.insert(&q0);
        owner.s0.adopt(&q0, 0);
        g_log.live_streams.insert(&q1);
        owner.s1.adopt(&q1, 0);
        g_log.live_ptrs.insert(&b0);
        owner.d0.adopt(&b0, 0, &q0);
        g_log.live_ptrs.insert(&b1);
        owner.h0.adopt(&b1, 0, &q0);
        g_log.live_ptrs.insert(&b2);
        owner.p0.adopt(&b2, 0, &q0);
        g_log.live_events.insert(&e0);
        owner.ev0.adopt(&e0, 0);
        return false;
    };

    CHECK(!init_and_fail(), "partial init should return false");
    CHECK(g_log.live_ptrs.empty(), "all allocated buffers must be freed on partial init refusal");
    CHECK(g_log.live_streams.empty(), "all created streams must be destroyed on partial init refusal");
    CHECK(g_log.live_events.empty(), "all created events must be destroyed on partial init refusal");
}

void test_deterministic_teardown_and_secondary_stream_sync() {
    g_log.reset();
    FakeQueue cs{1, 0, false};
    FakeQueue side{2, 0, false};
    FakeQueue copy{3, 0, false};
    FakeEvent ev{4, 0};
    FakeGraphExec gr{5, 0};
    float buf = 0.0f;

    {
        struct VerifierLike {
            StreamH cs_h;
            StreamH side_h;
            StreamH copy_h;
            DevBuf buf_h;
            EventH ev_h;
            GraphH gr_h;

            ~VerifierLike() noexcept {
                cs_h.sync();
                side_h.sync();
                copy_h.sync();
            }
        } v;

        g_log.live_streams.insert(&cs);
        g_log.live_streams.insert(&side);
        g_log.live_streams.insert(&copy);
        g_log.live_events.insert(&ev);
        g_log.live_graphs.insert(&gr);
        g_log.live_ptrs.insert(&buf);

        v.cs_h.adopt(&cs, 0);
        v.side_h.adopt(&side, 0);
        v.copy_h.adopt(&copy, 0);
        v.buf_h.adopt(&buf, 0, &cs);
        v.ev_h.adopt(&ev, 0);
        v.gr_h.adopt(&gr, 0);
    }

    CHECK(g_log.live_ptrs.empty() && g_log.live_streams.empty() &&
          g_log.live_events.empty() && g_log.live_graphs.empty(),
          "all VerifierLike resources must be released");

    // Verify phase ordering:
    // 1. All 3 streams synced before any graph/event/buffer release
    // 2. Graph destroyed
    // 3. Event destroyed
    // 4. Buffer freed (while stream 1 is still alive)
    // 5. Streams destroyed last (each StreamHandle::reset also syncs before destroy)
    CHECK(g_log.events.size() == 12, "expected 12 teardown events");
    if (g_log.events.size() == 12) {
        CHECK(g_log.events[0] == "sync_stream:1:dev=0", "primary stream synced first");
        CHECK(g_log.events[1] == "sync_stream:2:dev=0", "secondary stream synced before teardown");
        CHECK(g_log.events[2] == "sync_stream:3:dev=0", "copy stream synced before teardown");
        CHECK(g_log.events[3] == "destroy_graph:5:dev=0", "graph destroyed before events/buffers/streams");
        CHECK(g_log.events[4] == "destroy_event:4:dev=0", "event destroyed before buffers/streams");
        CHECK(g_log.events[5] == "free_device:dev=0:q=1", "buffer freed while primary stream is still alive");
        CHECK(g_log.events[7] == "destroy_stream:3:dev=0", "copy stream destroyed after buffers");
        CHECK(g_log.events[9] == "destroy_stream:2:dev=0", "side stream destroyed after buffers");
        CHECK(g_log.events[11] == "destroy_stream:1:dev=0", "primary stream destroyed last");
    }
}

void test_multi_device_teardown() {
    g_log.reset();
    g_log.current_device = 0;

    FakeQueue q_dev1{101, 1, false};
    float buf_dev1 = 0.0f;
    float buf_dev2 = 0.0f;

    {
        DevBuf b1;
        DevBuf b2;
        b1.adopt(&buf_dev1, 1, &q_dev1);
        b2.adopt(&buf_dev2, 2, nullptr);
        g_log.live_ptrs.insert(&buf_dev1);
        g_log.live_ptrs.insert(&buf_dev2);
    }

    CHECK(g_log.live_ptrs.empty(), "multi-device buffers must be freed");
    CHECK(g_log.current_device == 0, "original active device must be restored after teardown");

    bool saw_dev2_free = false;
    bool saw_dev1_free = false;
    for (const auto& ev : g_log.events) {
        if (ev == "free_device:dev=2:q=-1") saw_dev2_free = true;
        if (ev == "free_device:dev=1:q=101") saw_dev1_free = true;
    }
    CHECK(saw_dev2_free, "device 2 buffer must free while device 2 is active");
    CHECK(saw_dev1_free, "device 1 buffer must free while device 1 is active");
}

void test_non_owning_references_and_default_queue() {
    g_log.reset();
    FakeQueue ext_q{50, 0, false};
    FakeQueue default_q{51, 0, true};
    float shared_buf = 0.0f;

    g_log.live_streams.insert(&ext_q);
    g_log.live_streams.insert(&default_q);
    g_log.live_ptrs.insert(&shared_buf);

    int hook_calls = 0;
    {
        StreamH borrowed_s;
        borrowed_s.borrow(&ext_q, 0);
        StreamH adopted_default;
        adopted_default.adopt(&default_q, 0);
        DevBuf borrowed_b;
        borrowed_b.borrow(&shared_buf, 0, &ext_q);
        borrowed_b.set_pre_free([&](void*) { ++hook_calls; });

        CHECK(!borrowed_s.owned(), "borrowed stream must not be owning");
        CHECK(!adopted_default.owned(), "non-destroyable default queue must not be owning");
        CHECK(!borrowed_b.owned(), "borrowed buffer must not be owning");

        borrowed_s.sync();
        adopted_default.sync();
    }

    CHECK(g_log.live_streams.count(&ext_q) == 1, "borrowed external stream must NOT be destroyed");
    CHECK(g_log.live_streams.count(&default_q) == 1, "default queue must NOT be destroyed");
    CHECK(g_log.live_ptrs.count(&shared_buf) == 1, "borrowed shared buffer must NOT be freed");
    CHECK(hook_calls == 0, "pre-free hook must NOT fire on non-owning buffer");
}

void test_pre_free_hooks_and_move_semantics() {
    g_log.reset();
    float b1 = 0.0f, b2 = 0.0f;
    g_log.live_ptrs.insert(&b1);
    g_log.live_ptrs.insert(&b2);

    int hook1_calls = 0;
    int hook2_calls = 0;
    {
        DevBuf h1;
        h1.adopt(&b1, 0);
        h1.set_pre_free([&](void*) {
            ++hook1_calls;
            g_log.events.push_back("pre_free_1");
        });

        DevBuf h1_moved(std::move(h1));
        CHECK(!static_cast<bool>(h1), "moved-from handle must be null");
        CHECK(h1_moved.get() == &b1, "moved-to handle must hold pointer");

        DevBuf h2;
        h2.adopt(&b2, 0);
        h2.set_pre_free([&](void*) {
            ++hook2_calls;
            g_log.events.push_back("pre_free_2");
        });
        h2 = std::move(h1_moved);
        CHECK(hook2_calls == 1, "overwritten handle pre-free hook must fire once");
        CHECK(g_log.live_ptrs.count(&b2) == 0, "overwritten handle buffer must be freed");
        CHECK(hook1_calls == 0, "moved handle pre-free hook must not fire yet");

        auto& h2_ref = h2;
        h2 = std::move(h2_ref);
        CHECK(h2.get() == &b1, "self-move must preserve handle");
        CHECK(hook1_calls == 0, "self-move must not fire pre-free hook");
    }

    CHECK(hook1_calls == 1, "moved handle pre-free hook must fire once on final destruction");
    CHECK(g_log.live_ptrs.empty(), "all moved buffers must be freed");

    CHECK(g_log.events.size() == 4, "expected 2 pre-free hooks + 2 frees");
    if (g_log.events.size() == 4) {
        CHECK(g_log.events[0] == "pre_free_2", "hook 2 runs before free 2");
        CHECK(g_log.events[1] == "free_device:dev=0:q=-1", "free 2 runs after hook 2");
        CHECK(g_log.events[2] == "pre_free_1", "hook 1 runs before free 1");
        CHECK(g_log.events[3] == "free_device:dev=0:q=-1", "free 1 runs after hook 1");
    }
}

void test_exception_tolerant_sycl_destruction() {
    g_log.reset();
    FakeQueue q_bad{70, 0, false};
    FakeQueue q_ok{71, 0, false};
    float b_bad = 0.0f, b_ok = 0.0f;

    g_log.live_streams.insert(&q_bad);
    g_log.live_streams.insert(&q_ok);
    g_log.live_ptrs.insert(&b_bad);
    g_log.live_ptrs.insert(&b_ok);
    g_log.throw_on_free.insert(&b_bad);
    g_log.throw_on_sync.insert(&q_bad);
    g_log.throw_on_destroy.insert(&q_bad);

    {
        StreamH s_ok, s_bad;
        s_ok.adopt(&q_ok, 0);
        s_bad.adopt(&q_bad, 0);
        DevBuf d_ok, d_bad;
        d_ok.adopt(&b_ok, 0, &q_ok);
        d_bad.adopt(&b_bad, 0, &q_bad);

        s_bad.sync();
        s_ok.sync();
    }

    CHECK(g_log.live_ptrs.empty(), "throwing free on b_bad must not skip freeing b_ok");
    CHECK(g_log.live_streams.empty(), "throwing destroy on q_bad must not skip destroying q_ok");
}

void test_release_detaches_ownership() {
    g_log.reset();
    float b = 0.0f;
    g_log.live_ptrs.insert(&b);
    int hook_calls = 0;
    float* raw = nullptr;
    {
        DevBuf h;
        h.adopt(&b, 0);
        h.set_pre_free([&](void*) { ++hook_calls; });
        raw = h.release();
        CHECK(!static_cast<bool>(h), "released handle must be null");
    }
    CHECK(raw == &b, "release must return raw pointer");
    CHECK(hook_calls == 0, "release must not invoke pre-free hook");
    CHECK(g_log.live_ptrs.count(&b) == 1, "release must not free buffer");
}

} // namespace

int main() {
    test_partial_init_refusal();
    test_deterministic_teardown_and_secondary_stream_sync();
    test_multi_device_teardown();
    test_non_owning_references_and_default_queue();
    test_pre_free_hooks_and_move_semantics();
    test_exception_tolerant_sycl_destruction();
    test_release_detaches_ownership();

    if (g_failures != 0) {
        std::fprintf(stderr, "gpu_handles_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("gpu_handles_test: all tests passed\n");
    return 0;
}
