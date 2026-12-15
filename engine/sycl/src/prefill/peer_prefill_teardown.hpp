#pragma once

namespace strata::prefill {

// Drain all peer queues before destroying peer events, resetting ctx, or freeing owned USM.
// Header-only and free of SYCL/DPCT headers so teardown ordering is tested directly on the CPU.
template <typename ExceptionT, typename PeerT, typename Ops>
void teardown_peer_prefill(PeerT &peer, Ops &&ops) noexcept {
    if (peer.dev < 0) return;
    const int prev = ops.get_current_device_id();
    ops.select_device(peer.dev);
    auto wait_queue = [&](auto q) {
        if (!q) return;
        try {
            ops.wait_queue(q);
        } catch (ExceptionT const &exc) {
            ops.on_wait_exception(exc);
        }
    };
    wait_queue(peer.s);
    wait_queue(peer.s_out);
    wait_queue(peer.s_cp);
    if (peer.ev_done) ops.destroy_event(peer.ev_done);
    for (auto e : peer.ev_grp) if (e) ops.destroy_event(e);
    for (auto e : peer.ev_dm) if (e) ops.destroy_event(e);
    for (auto e : peer.pcopied) if (e) ops.destroy_event(e);
    for (auto e : peer.pused) if (e) ops.destroy_event(e);
    peer.ctx.reset();
    for (void *p : peer.owned) ops.free_owned(p);
    if (peer.s_cp) ops.destroy_queue(peer.s_cp);
    if (peer.s_out) ops.destroy_queue(peer.s_out);
    if (peer.s) ops.destroy_queue(peer.s);
    ops.select_device(prev);
    if (peer.ev_in) ops.destroy_event(peer.ev_in);
    if (peer.host_x) ops.free_host(peer.host_x);
    if (peer.host_rows) ops.free_host(peer.host_rows);
    if (peer.host_src) ops.free_host(peer.host_src);
    if (peer.host_bounds) ops.free_host(peer.host_bounds);
}

}  // namespace strata::prefill
