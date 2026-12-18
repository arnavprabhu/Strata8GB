// tests/core/expert_dispatch_multi_cleanup_test.cpp - GPU-free error-path cleanup tests for expert_pool_dispatch_multi.
//
// Verifies that every early-return path in expert_pool_dispatch_multi joins active prefetch workers
// (prefetch_end), drains started peer and remote launches without double-calling finish or overwriting
// d.fail, and resets d.job_of and d.jobs_multi[jx].nt.

#include "strata/core/expert_source.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct PeerStubState {
    int launch_calls = 0;
    int finish_calls = 0;
    bool launch_ok = true;
    bool finish_ok = true;
    std::string launch_err = "peer launch failed";
    std::string finish_err = "peer finish failed";
    std::vector<int32_t> resident_experts;
};

struct RemoteStubState {
    int begin_calls = 0;
    int finish_calls = 0;
    bool begin_ok = true;
    bool finish_ok = true;
    std::string begin_err = "remote begin failed";
    std::string finish_err = "remote finish failed";
};

std::map<const strata::core::PeerExperts*, PeerStubState>& peer_states() {
    static std::map<const strata::core::PeerExperts*, PeerStubState> m;
    return m;
}

std::map<const strata::core::RemoteExperts*, RemoteStubState>& remote_states() {
    static std::map<const strata::core::RemoteExperts*, RemoteStubState> m;
    return m;
}

class FakeExpertSource final : public strata::core::ExpertSource {
public:
    int prefetch_begin_calls = 0;
    int prefetch_end_calls = 0;
    int64_t pending_expert = -1;
    int64_t missing_expert = -1;
    std::vector<uint8_t> dummy_blob = std::vector<uint8_t>(64, 0x5A);

    const uint8_t* blob(int64_t /*layer*/, int64_t expert) override {
        if (expert == missing_expert) return nullptr;
        return dummy_blob.data();
    }

    int64_t prefetch_begin(int64_t /*layer*/, const int64_t* experts, int64_t n, uint8_t* pending) override {
        ++prefetch_begin_calls;
        int64_t npend = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (experts[i] == pending_expert) {
                pending[i] = 1;
                ++npend;
            } else {
                pending[i] = 0;
            }
        }
        return npend;
    }

    int64_t wait_landed(int64_t /*layer*/, const int64_t* /*experts*/, int64_t n, uint8_t* state) override {
        int64_t got = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (state[i] == 1) {
                state[i] = 2;
                ++got;
            }
        }
        return got;
    }

    void prefetch_end() override {
        ++prefetch_end_calls;
    }
};

bool all_job_of_reset(const std::vector<int16_t>& job_of) {
    return std::all_of(job_of.begin(), job_of.end(), [](int16_t v) { return v == -1; });
}

bool all_jobs_nt_zero(const std::vector<strata::kernels::cpu::ExpertJobMulti>& jobs) {
    return std::all_of(jobs.begin(), jobs.end(), [](const auto& j) { return j.nt == 0; });
}

void init_peer(strata::core::PeerExperts& peer, int64_t n_layers, int64_t n_expert,
               const std::vector<int32_t>& resident = {}) {
    PeerStubState st;
    st.resident_experts = resident;
    peer_states()[&peer] = st;
    strata::core::ExpertCache dummy_cache;
    FakeExpertSource dummy_src;
    std::string err;
    require(peer.open(1, {}, dummy_cache, dummy_src, n_layers, n_expert, 0, 0, err),
            "stub PeerExperts::open failed");
}

void init_remote(strata::core::RemoteExperts& remote, int device, int64_t n_layers, int64_t n_expert) {
    remote_states()[&remote] = RemoteStubState{};
    strata::core::ExpertCache dummy_cache;
    FakeExpertSource dummy_src;
    std::vector<uint8_t> claimed;
    std::string err;
    require(remote.open(device, 0, n_layers, n_expert, {}, dummy_cache, dummy_src, claimed, err, false),
            "stub RemoteExperts::open failed");
}

void test_out_of_range_during_async_cold_prefetch() {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kExperts = 16;
    const int64_t H = strata::kernels::cpu::H;

    FakeExpertSource src;
    src.pending_expert = 2;

    strata::core::PeerExperts peer;
    strata::core::RemoteExperts remote0, remote1;
    init_peer(peer, kLayers, kExperts);
    init_remote(remote0, 1, kLayers, kExperts);
    init_remote(remote1, 2, kLayers, kExperts);

    strata::core::ExpertDispatch d;
    d.src = &src;
    d.peer = &peer;
    d.remote[0] = &remote0;
    d.remote[1] = &remote1;
    d.remote_count = 2;
    d.n_expert = kExperts;

    std::vector<float> x_f((size_t) H, 0.25f);
    std::vector<float> out((size_t) (3 * H), 0.0f);
    const int32_t ids[3] = {1, 2, 99};  // 1 opens a job, 2 is pending async prefetch, 99 is out of range

    strata::core::expert_pool_dispatch_multi(d, x_f.data(), ids, 1, 3, out.data());

    require(d.cold_mode == 1, "expected cold_mode == 1 (run with STRATA_COLD_OVERLAP=1)");
    require(d.failed, "expected dispatch to fail on out-of-range expert id");
    require(d.fail != nullptr && std::string(d.fail).find("out of range") != std::string::npos,
            "expected out-of-range error message");
    require(d.fail_layer == 0 && d.fail_expert == 99, "expected fail_layer == 0 and fail_expert == 99");
    require(src.prefetch_begin_calls == 1, "expected prefetch_begin to be called once");
    require(src.prefetch_end_calls == 1, "expected prefetch_end to be called once on early return");
    require(peer_states()[&peer].launch_calls == 1 && peer_states()[&peer].finish_calls == 1,
            "expected peer launch to be drained on early return");
    require(remote_states()[&remote0].begin_calls == 1 && remote_states()[&remote0].finish_calls == 1,
            "expected remote0 to be drained on early return");
    require(remote_states()[&remote1].begin_calls == 1 && remote_states()[&remote1].finish_calls == 1,
            "expected remote1 to be drained on early return");
    require(all_job_of_reset(d.job_of), "expected all d.job_of entries to reset to -1");
    require(all_jobs_nt_zero(d.jobs_multi), "expected all d.jobs_multi[jx].nt entries to reset to 0");
}

void test_missing_blob_preserves_original_error_on_secondary_drain_failure() {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kExperts = 16;
    const int64_t H = strata::kernels::cpu::H;

    FakeExpertSource src;
    src.pending_expert = 2;
    src.missing_expert = 3;

    strata::core::PeerExperts peer;
    strata::core::RemoteExperts remote0;
    init_peer(peer, kLayers, kExperts);
    init_remote(remote0, 1, kLayers, kExperts);
    peer_states()[&peer].finish_ok = false;
    peer_states()[&peer].finish_err = "secondary peer drain failure";
    remote_states()[&remote0].finish_ok = false;
    remote_states()[&remote0].finish_err = "secondary remote drain failure";

    strata::core::ExpertDispatch d;
    d.src = &src;
    d.peer = &peer;
    d.remote[0] = &remote0;
    d.remote_count = 1;
    d.n_expert = kExperts;

    std::vector<float> x_f((size_t) H, 0.25f);
    std::vector<float> out((size_t) (3 * H), 0.0f);
    const int32_t ids[3] = {1, 2, 3};  // 1 opens a job, 2 is pending async prefetch, 3 has missing blob

    strata::core::expert_pool_dispatch_multi(d, x_f.data(), ids, 1, 3, out.data());

    require(d.failed, "expected dispatch to fail on missing blob");
    require(d.fail != nullptr && std::string(d.fail) == "the expert source could not produce a blob",
            "expected original missing-blob error to be preserved across drain failures");
    require(d.fail_layer == 0 && d.fail_expert == 3 && d.missing == 1,
            "expected fail_layer/fail_expert/missing to reflect missing blob");
    require(src.prefetch_begin_calls == 1 && src.prefetch_end_calls == 1,
            "expected prefetch_end to run once on missing-blob early return");
    require(peer_states()[&peer].finish_calls == 1, "expected peer finish drain to run once");
    require(remote_states()[&remote0].finish_calls == 1, "expected remote0 finish drain to run once");
    require(all_job_of_reset(d.job_of), "expected all d.job_of entries to reset to -1");
    require(all_jobs_nt_zero(d.jobs_multi), "expected all d.jobs_multi[jx].nt entries to reset to 0");
}

void test_remote_begin_failure_drains_started_only() {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kExperts = 16;
    const int64_t H = strata::kernels::cpu::H;

    FakeExpertSource src;
    strata::core::PeerExperts peer;
    strata::core::RemoteExperts remote0, remote1;
    init_peer(peer, kLayers, kExperts);
    init_remote(remote0, 1, kLayers, kExperts);
    init_remote(remote1, 2, kLayers, kExperts);
    remote_states()[&remote1].begin_ok = false;
    remote_states()[&remote1].begin_err = "remote1 begin failed";

    strata::core::ExpertDispatch d;
    d.src = &src;
    d.peer = &peer;
    d.remote[0] = &remote0;
    d.remote[1] = &remote1;
    d.remote_count = 2;
    d.n_expert = kExperts;

    std::vector<float> x_f((size_t) H, 0.25f);
    std::vector<float> out((size_t) (2 * H), 0.0f);
    const int32_t ids[2] = {1, 2};

    strata::core::expert_pool_dispatch_multi(d, x_f.data(), ids, 1, 2, out.data());

    require(d.failed, "expected dispatch to fail when remote1::begin fails");
    require(d.fail != nullptr && std::string(d.fail) == "remote1 begin failed",
            "expected remote1 begin error to be preserved");
    require(src.prefetch_begin_calls == 0 && src.prefetch_end_calls == 0,
            "expected no prefetch calls when remote::begin fails");
    require(peer_states()[&peer].finish_calls == 1, "expected started peer to be drained");
    require(remote_states()[&remote0].finish_calls == 1, "expected started remote0 to be drained");
    require(remote_states()[&remote1].finish_calls == 0, "expected unstarted remote1 not to be finished");
}

void test_remote_finish_mid_loop_failure_no_double_finish() {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kExperts = 16;
    const int64_t H = strata::kernels::cpu::H;

    FakeExpertSource src;
    strata::core::PeerExperts peer;
    strata::core::RemoteExperts remote0, remote1;
    init_peer(peer, kLayers, kExperts, {0, 1});  // both experts served by peer => any_cpu == false
    init_remote(remote0, 1, kLayers, kExperts);
    init_remote(remote1, 2, kLayers, kExperts);
    remote_states()[&remote0].finish_ok = false;
    remote_states()[&remote0].finish_err = "remote0 finish failed";

    strata::core::ExpertDispatch d;
    d.src = &src;
    d.peer = &peer;
    d.remote[0] = &remote0;
    d.remote[1] = &remote1;
    d.remote_count = 2;
    d.n_expert = kExperts;

    std::vector<float> x_f((size_t) H, 0.25f);
    std::vector<float> out((size_t) (2 * H), 0.0f);
    const int32_t ids[2] = {0, 1};

    strata::core::expert_pool_dispatch_multi(d, x_f.data(), ids, 1, 2, out.data());

    require(d.failed, "expected dispatch to fail when remote0::finish fails");
    require(d.fail != nullptr && std::string(d.fail) == "remote0 finish failed",
            "expected remote0 finish error to be preserved");
    require(remote_states()[&remote0].finish_calls == 1,
            "expected remote0::finish not to be double-called");
    require(remote_states()[&remote1].finish_calls == 1,
            "expected remaining remote1::finish to be drained");
    require(peer_states()[&peer].finish_calls == 1,
            "expected peer::finish to be drained");
}

void test_peer_finish_failure_no_double_finish() {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kExperts = 16;
    const int64_t H = strata::kernels::cpu::H;

    FakeExpertSource src;
    strata::core::PeerExperts peer;
    strata::core::RemoteExperts remote0;
    init_peer(peer, kLayers, kExperts, {0, 1});  // any_cpu == false
    init_remote(remote0, 1, kLayers, kExperts);
    peer_states()[&peer].finish_ok = false;
    peer_states()[&peer].finish_err = "peer device error";

    strata::core::ExpertDispatch d;
    d.src = &src;
    d.peer = &peer;
    d.remote[0] = &remote0;
    d.remote_count = 1;
    d.n_expert = kExperts;

    std::vector<float> x_f((size_t) H, 0.25f);
    std::vector<float> out((size_t) (2 * H), 0.0f);
    const int32_t ids[2] = {0, 1};

    strata::core::expert_pool_dispatch_multi(d, x_f.data(), ids, 1, 2, out.data());

    require(d.failed, "expected dispatch to fail when peer::finish fails");
    require(d.fail != nullptr && std::string(d.fail) == "the peer GPU's experts failed",
            "expected peer finish failure message");
    require(remote_states()[&remote0].finish_calls == 1, "expected remote0::finish once");
    require(peer_states()[&peer].finish_calls == 1, "expected peer::finish not to be double-called");
}

void test_cold_mode_2_no_double_prefetch_end() {
    constexpr int64_t kLayers = 2;
    constexpr int64_t kExperts = 16;
    const int64_t H = strata::kernels::cpu::H;

    FakeExpertSource src;
    src.pending_expert = 2;
    src.missing_expert = 3;

    strata::core::ExpertDispatch d;
    d.src = &src;
    d.n_expert = kExperts;

    std::vector<float> x_f((size_t) H, 0.25f);
    std::vector<float> out((size_t) (3 * H), 0.0f);
    const int32_t ids[3] = {1, 2, 3};

    strata::core::expert_pool_dispatch_multi(d, x_f.data(), ids, 1, 3, out.data());

    require(d.cold_mode == 2, "expected cold_mode == 2 (run with STRATA_COLD_OVERLAP=2)");
    require(d.failed, "expected dispatch to fail on missing blob in cold_mode == 2");
    require(src.prefetch_begin_calls == 1, "expected prefetch_begin once");
    require(src.prefetch_end_calls == 1, "expected prefetch_end not to be double-called in cold_mode == 2");
    require(all_job_of_reset(d.job_of), "expected all d.job_of entries to reset to -1");
    require(all_jobs_nt_zero(d.jobs_multi), "expected all d.jobs_multi[jx].nt entries to reset to 0");
}

}  // namespace

namespace strata::kernels::cpu {

// Avoid pulling in the AVX-512 act_quant_q8_1 TU from strata_kernels_cpu on AVX2-only hosts.
void act_quant_q8_1(const float* /*x*/, int /*n*/, ActQ& a) {
    std::memset(&a, 0, sizeof a);
}

}  // namespace strata::kernels::cpu

namespace strata::core {

ExpertCache::~ExpertCache() = default;

PeerExperts::~PeerExperts() {
    peer_states().erase(this);
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>& /*ranked*/,
                       const ExpertCache& /*primary*/, ExpertSource& /*src*/, int64_t n_layers, int64_t n_expert,
                       int /*reserve_mib*/, int64_t /*max_slots*/, std::string& /*err*/) {
    device_ = device;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    res_.assign((size_t) (n_layers * n_expert), -1);
    const auto it = peer_states().find(this);
    if (it != peer_states().end()) {
        for (int32_t e : it->second.resident_experts) {
            if (e >= 0 && e < n_expert) res_[(size_t) e] = 0;
        }
    }
    return true;
}

bool PeerExperts::direct_mode() { return false; }

bool PeerExperts::launch(int64_t /*layer*/, const float* /*x*/, const int32_t* /*ids*/, int64_t /*n_tok*/,
                         int64_t /*k*/, const int32_t* /*kind*/, std::string& err, float* /*out*/,
                         uint32_t /*want_flag*/) {
    auto& st = peer_states()[this];
    ++st.launch_calls;
    if (!st.launch_ok) {
        err = st.launch_err;
        return false;
    }
    return true;
}

bool PeerExperts::finish(float* /*out*/, std::string& err) {
    auto& st = peer_states()[this];
    ++st.finish_calls;
    if (!st.finish_ok) {
        err = st.finish_err;
        return false;
    }
    return true;
}

RemoteExperts::~RemoteExperts() {
    remote_states().erase(this);
}

bool RemoteExperts::open(int device, int /*slots*/, int64_t /*layers*/, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& /*ranked*/,
                         const ExpertCache& /*primary*/, ExpertSource& /*source*/,
                         std::vector<uint8_t>& /*claimed*/, std::string& /*err*/, bool /*auto_size*/) {
    device_ = device;
    n_expert_ = experts;
    return true;
}

bool RemoteExperts::begin(int64_t /*layer*/, const float* /*x*/, const int32_t* /*ids*/, int64_t n_tok,
                          int64_t k, const int32_t* /*kind*/, const int32_t* /*primary_res*/,
                          std::string& err) {
    auto& st = remote_states()[this];
    ++st.begin_calls;
    owned_.assign((size_t) (n_tok * k), 0);
    if (!st.begin_ok) {
        err = st.begin_err;
        return false;
    }
    return true;
}

bool RemoteExperts::finish(float* /*out*/, std::string& err) {
    auto& st = remote_states()[this];
    ++st.finish_calls;
    if (!st.finish_ok) {
        err = st.finish_err;
        return false;
    }
    return true;
}

}  // namespace strata::core

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::strcmp(argv[1], "--cold-mode-2") == 0) {
            test_cold_mode_2_no_double_prefetch_end();
            std::cout << "expert_dispatch_multi_cleanup_test (cold_mode=2): ok\n";
            return 0;
        }
        test_out_of_range_during_async_cold_prefetch();
        test_missing_blob_preserves_original_error_on_secondary_drain_failure();
        test_remote_begin_failure_drains_started_only();
        test_remote_finish_mid_loop_failure_no_double_finish();
        test_peer_finish_failure_no_double_finish();
        std::cout << "expert_dispatch_multi_cleanup_test (cold_mode=1): ok\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
