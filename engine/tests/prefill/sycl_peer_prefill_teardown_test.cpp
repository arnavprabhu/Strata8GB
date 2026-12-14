// tests/prefill/sycl_peer_prefill_teardown_test.cpp - regression check for SYCL PeerPrefill teardown ordering.
//
// Verifies that PeerPrefill::~PeerPrefill() (via strata::prefill::teardown_peer_prefill) drains s, s_out, and s_cp
// before destroying peer events, resetting ctx, or freeing owned USM buffers (pstage, Dm_b, Dm), including:
//   - Prefill::set_peer(nullptr, ...) resetting m.pp directly,
//   - Prefill::release() + reset()/destruction destroying Impl and m.pp,
//   - sycl::exception thrown by any combination of queue waits without skipping remaining waits or cleanup,
//   - partial initialization where s_out or s_cp (or all queues) remained null, or dev < 0.
#include "../../sycl/src/prefill/peer_prefill_teardown.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct FakeSyclException : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct FakeQueue {
    std::string name;
    bool throw_on_wait = false;
    bool waited = false;
    bool destroyed = false;
};

struct FakeEvent {
    std::string name;
    bool destroyed = false;
};

struct FakeBuffer {
    std::string name;
    bool freed = false;
};

struct Recorder {
    int current_device = 0;
    std::vector<std::string> log;
    int caught_exceptions = 0;

    void record(const std::string &entry) { log.push_back(entry); }

    int index_of(const std::string &entry) const {
        for (size_t i = 0; i < log.size(); ++i) {
            if (log[i] == entry) return static_cast<int>(i);
        }
        return -1;
    }
};

struct FakeContext {
    Recorder *rec = nullptr;
    ~FakeContext() {
        if (rec) rec->record("ctx.reset");
    }
};

struct FakePeerPrefill {
    Recorder *rec = nullptr;
    int dev = -1;
    FakeQueue *s = nullptr;
    FakeQueue *s_out = nullptr;
    FakeQueue *s_cp = nullptr;
    FakeEvent *ev_in = nullptr;
    FakeEvent *ev_done = nullptr;
    FakeEvent *ev_grp[2] = {};
    FakeEvent *ev_dm[2] = {};
    std::vector<FakeEvent *> pcopied;
    std::vector<FakeEvent *> pused;
    std::unique_ptr<FakeContext> ctx;
    std::vector<void *> owned;
    FakeBuffer *host_x = nullptr;
    FakeBuffer *host_rows = nullptr;
    FakeBuffer *host_src = nullptr;
    FakeBuffer *host_bounds = nullptr;

    ~FakePeerPrefill() {
        struct Ops {
            Recorder *rec;
            int get_current_device_id() const { return rec->current_device; }
            void select_device(int d) const {
                rec->current_device = d;
                rec->record("select_device:" + std::to_string(d));
            }
            void wait_queue(FakeQueue *q) const {
                rec->record("wait:" + q->name);
                q->waited = true;
                if (q->throw_on_wait) {
                    throw FakeSyclException("wait failed on " + q->name);
                }
            }
            void on_wait_exception(FakeSyclException const &exc) const {
                ++rec->caught_exceptions;
                rec->record(std::string("caught:") + exc.what());
            }
            void destroy_event(FakeEvent *e) const {
                e->destroyed = true;
                rec->record("destroy_event:" + e->name);
            }
            void free_owned(void *p) const {
                auto *b = static_cast<FakeBuffer *>(p);
                b->freed = true;
                rec->record("free_owned:" + b->name);
            }
            void destroy_queue(FakeQueue *&q) const {
                q->destroyed = true;
                rec->record("destroy_queue:" + q->name);
                q = nullptr;
            }
            void free_host(void *p) const {
                auto *b = static_cast<FakeBuffer *>(p);
                b->freed = true;
                rec->record("free_host:" + b->name);
            }
        };
        strata::prefill::teardown_peer_prefill<FakeSyclException>(*this, Ops{rec});
    }
};

struct FakePrefill {
    struct Impl {
        Recorder *rec = nullptr;
        std::unique_ptr<FakePeerPrefill> pp;
    };
    std::unique_ptr<Impl> impl_ = std::make_unique<Impl>();

    void set_peer(std::unique_ptr<FakePeerPrefill> peer) {
        if (!peer) {
            impl_->pp.reset();
            return;
        }
        impl_->pp = std::move(peer);
    }

    void release() {
        // Mirrors Prefill::release(): drains primary queues only; Impl destruction runs ~PeerPrefill().
        if (impl_ && impl_->rec) impl_->rec->record("primary.release");
    }

    void reset() {
        release();
        impl_.reset(new Impl);
    }
};

struct Fixture {
    Recorder rec;
    FakeQueue q_s{"s"}, q_out{"s_out"}, q_cp{"s_cp"};
    FakeEvent ev_in{"ev_in"}, ev_done{"ev_done"};
    FakeEvent ev_grp0{"ev_grp[0]"}, ev_grp1{"ev_grp[1]"};
    FakeEvent ev_dm0{"ev_dm[0]"}, ev_dm1{"ev_dm[1]"};
    FakeEvent pcopied0{"pcopied[0]"}, pused0{"pused[0]"};
    FakeBuffer buf_pstage{"pstage[0]"}, buf_dmb0{"Dm_b[0]"}, buf_dmb1{"Dm_b[1]"}, buf_dm{"Dm"};
    FakeBuffer h_x{"host_x"}, h_rows{"host_rows"}, h_src{"host_src"}, h_bounds{"host_bounds"};

    std::unique_ptr<FakePeerPrefill> make_full_peer() {
        auto pp = std::make_unique<FakePeerPrefill>();
        pp->rec = &rec;
        pp->dev = 1;
        pp->s = &q_s;
        pp->s_out = &q_out;
        pp->s_cp = &q_cp;
        pp->ev_in = &ev_in;
        pp->ev_done = &ev_done;
        pp->ev_grp[0] = &ev_grp0;
        pp->ev_grp[1] = &ev_grp1;
        pp->ev_dm[0] = &ev_dm0;
        pp->ev_dm[1] = &ev_dm1;
        pp->pcopied = {&pcopied0};
        pp->pused = {&pused0};
        pp->ctx = std::make_unique<FakeContext>();
        pp->ctx->rec = &rec;
        pp->owned = {&buf_pstage, &buf_dmb0, &buf_dmb1, &buf_dm};
        pp->host_x = &h_x;
        pp->host_rows = &h_rows;
        pp->host_src = &h_src;
        pp->host_bounds = &h_bounds;
        return pp;
    }
};

int check_full_ordering(const char *label, const Fixture &f) {
    int fail = 0;
    const auto &r = f.rec;
    auto require = [&](bool cond, const char *msg) {
        if (!cond) {
            std::fprintf(stderr, "[%s] FAILED: %s\n", label, msg);
            ++fail;
        }
    };

    const int i_sel_peer = r.index_of("select_device:1");
    const int i_wait_s = r.index_of("wait:s");
    const int i_wait_out = r.index_of("wait:s_out");
    const int i_wait_cp = r.index_of("wait:s_cp");
    const int i_ev_done = r.index_of("destroy_event:ev_done");
    const int i_ev_grp0 = r.index_of("destroy_event:ev_grp[0]");
    const int i_ev_dm0 = r.index_of("destroy_event:ev_dm[0]");
    const int i_pcopied0 = r.index_of("destroy_event:pcopied[0]");
    const int i_pused0 = r.index_of("destroy_event:pused[0]");
    const int i_ctx = r.index_of("ctx.reset");
    const int i_free_pstage = r.index_of("free_owned:pstage[0]");
    const int i_free_dmb0 = r.index_of("free_owned:Dm_b[0]");
    const int i_free_dmb1 = r.index_of("free_owned:Dm_b[1]");
    const int i_free_dm = r.index_of("free_owned:Dm");
    const int i_dq_cp = r.index_of("destroy_queue:s_cp");
    const int i_dq_out = r.index_of("destroy_queue:s_out");
    const int i_dq_s = r.index_of("destroy_queue:s");
    const int i_sel_prev = r.index_of("select_device:0");
    const int i_ev_in = r.index_of("destroy_event:ev_in");
    const int i_hx = r.index_of("free_host:host_x");
    const int i_hrows = r.index_of("free_host:host_rows");
    const int i_hsrc = r.index_of("free_host:host_src");
    const int i_hbounds = r.index_of("free_host:host_bounds");

    require(i_sel_peer >= 0, "select_device(dev) missing");
    require(i_wait_s > i_sel_peer && i_wait_out > i_sel_peer && i_wait_cp > i_sel_peer,
            "all peer queue waits must occur after select_device(dev)");

    const int last_wait = std::max({i_wait_s, i_wait_out, i_wait_cp});
    const int first_ev = std::min({i_ev_done, i_ev_grp0, i_ev_dm0, i_pcopied0, i_pused0});
    const int last_ev = std::max({i_ev_done, i_ev_grp0, i_ev_dm0, i_pcopied0, i_pused0});
    const int first_free = std::min({i_free_pstage, i_free_dmb0, i_free_dmb1, i_free_dm});
    const int last_free = std::max({i_free_pstage, i_free_dmb0, i_free_dmb1, i_free_dm});
    const int first_dq = std::min({i_dq_cp, i_dq_out, i_dq_s});
    const int last_dq = std::max({i_dq_cp, i_dq_out, i_dq_s});

    require(first_ev > last_wait, "all peer queues must drain before destroying peer events");
    require(i_ctx > last_ev, "peer events must be destroyed before ctx.reset()");
    require(first_free > i_ctx, "ctx.reset() must happen before freeing owned USM (pstage/Dm_b/Dm)");
    require(first_dq > last_free, "owned USM must be freed before destroying peer queues");
    require(i_sel_prev > last_dq, "peer queues must be destroyed before select_device(prev)");
    require(i_ev_in > i_sel_prev && i_hx > i_sel_prev && i_hrows > i_sel_prev &&
                i_hsrc > i_sel_prev && i_hbounds > i_sel_prev,
            "ev_in and host USM cleanup must happen after select_device(prev)");
    require(r.current_device == 0, "previous device must be restored");
    require(f.q_s.waited && f.q_out.waited && f.q_cp.waited, "all peer queues must be waited");
    require(f.q_s.destroyed && f.q_out.destroyed && f.q_cp.destroyed, "all peer queues must be destroyed");
    require(f.buf_pstage.freed && f.buf_dmb0.freed && f.buf_dmb1.freed && f.buf_dm.freed,
            "all owned buffers must be freed");
    require(f.ev_in.destroyed && f.ev_done.destroyed && f.ev_grp0.destroyed && f.ev_grp1.destroyed &&
                f.ev_dm0.destroyed && f.ev_dm1.destroyed && f.pcopied0.destroyed && f.pused0.destroyed,
            "all events must be destroyed");
    require(f.h_x.freed && f.h_rows.freed && f.h_src.freed && f.h_bounds.freed,
            "all host buffers must be freed");
    return fail;
}

int test_set_peer_nullptr() {
    Fixture f;
    FakePrefill pf;
    pf.impl_->rec = &f.rec;
    pf.set_peer(f.make_full_peer());
    pf.set_peer(nullptr);
    return check_full_ordering("set_peer(nullptr)", f);
}

int test_release_and_reset() {
    Fixture f;
    FakePrefill pf;
    pf.impl_->rec = &f.rec;
    pf.set_peer(f.make_full_peer());
    pf.reset();
    int fail = check_full_ordering("release+reset", f);
    if (f.rec.index_of("primary.release") < 0 ||
        f.rec.index_of("primary.release") > f.rec.index_of("select_device:1")) {
        std::fprintf(stderr, "[release+reset] FAILED: primary.release should precede peer teardown\n");
        ++fail;
    }
    return fail;
}

int test_wait_exceptions() {
    int fail = 0;
    for (int mask = 1; mask < 8; ++mask) {
        Fixture f;
        f.q_s.throw_on_wait = (mask & 1) != 0;
        f.q_out.throw_on_wait = (mask & 2) != 0;
        f.q_cp.throw_on_wait = (mask & 4) != 0;
        const int expected_throws = ((mask & 1) != 0) + ((mask & 2) != 0) + ((mask & 4) != 0);

        FakePrefill pf;
        pf.impl_->rec = &f.rec;
        pf.set_peer(f.make_full_peer());
        pf.set_peer(nullptr);

        const std::string label = "wait_exception_mask_" + std::to_string(mask);
        fail += check_full_ordering(label.c_str(), f);
        if (f.rec.caught_exceptions != expected_throws) {
            std::fprintf(stderr, "[%s] FAILED: caught %d exceptions, expected %d\n",
                         label.c_str(), f.rec.caught_exceptions, expected_throws);
            ++fail;
        }
    }
    return fail;
}

int test_partial_init_null_queues() {
    int fail = 0;
    // Case 1: s_out and s_cp never allocated (null)
    {
        Fixture f;
        auto pp = f.make_full_peer();
        pp->s_out = nullptr;
        pp->s_cp = nullptr;
        pp->pcopied.clear();
        pp->pused.clear();
        pp.reset();

        if (!f.q_s.waited || !f.q_s.destroyed) {
            std::fprintf(stderr, "[partial_null_out_cp] FAILED: s was not waited/destroyed\n");
            ++fail;
        }
        if (f.q_out.waited || f.q_out.destroyed || f.q_cp.waited || f.q_cp.destroyed) {
            std::fprintf(stderr, "[partial_null_out_cp] FAILED: null queues should be skipped\n");
            ++fail;
        }
        if (!f.buf_pstage.freed || !f.buf_dmb0.freed || !f.buf_dm.freed || f.rec.current_device != 0) {
            std::fprintf(stderr, "[partial_null_out_cp] FAILED: remaining cleanup did not complete\n");
            ++fail;
        }
    }
    // Case 2: all queues null (early failure after select_device(dev))
    {
        Fixture f;
        auto pp = f.make_full_peer();
        pp->s = nullptr;
        pp->s_out = nullptr;
        pp->s_cp = nullptr;
        pp.reset();

        if (f.q_s.waited || f.q_out.waited || f.q_cp.waited) {
            std::fprintf(stderr, "[all_null_queues] FAILED: null queues should not be waited\n");
            ++fail;
        }
        if (!f.ev_in.destroyed || !f.buf_dm.freed || f.rec.current_device != 0) {
            std::fprintf(stderr, "[all_null_queues] FAILED: cleanup did not complete\n");
            ++fail;
        }
    }
    // Case 3: dev < 0 returns immediately without touching device, queues, events, or USM
    {
        Fixture f;
        auto pp = f.make_full_peer();
        pp->ctx.reset();
        f.rec.log.clear();
        pp->dev = -1;
        pp.reset();
        if (!f.rec.log.empty()) {
            std::fprintf(stderr, "[dev_negative] FAILED: dev < 0 should return immediately\n");
            ++fail;
        }
    }
    return fail;
}

}  // namespace

int main() {
    int fail = 0;
    fail += test_set_peer_nullptr();
    fail += test_release_and_reset();
    fail += test_wait_exceptions();
    fail += test_partial_init_null_queues();
    if (fail) {
        std::fprintf(stderr, "sycl_peer_prefill_teardown_test: %d failure(s)\n", fail);
        return 1;
    }
    std::printf("sycl_peer_prefill_teardown_test: ok\n");
    return 0;
}
