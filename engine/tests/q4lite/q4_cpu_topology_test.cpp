// engine/tests/q4lite/q4_cpu_topology_test.cpp - CPU-only unit tests for shared q4lite CPU topology detection,
// hybrid P/E/LP-E core ordering, Linux cgroup v1/v2 quota sizing, environment overrides, and fail-open thread pinning.
// Requires no GPU, no model weights, and no network.
#include "q4_cpu_topology.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_moe_cpu_rdna23.hpp"

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::q4lite::cpu;
namespace fs = std::filesystem;

namespace {

int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had_old = true;
            old_val = cur;
        }
        set(val);
    }
    ~ScopedEnv() {
        if (had_old) set(old_val.c_str());
        else unset();
    }
    void set(const char* val) {
#ifdef _WIN32
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val) setenv(name.c_str(), val, 1);
        else unsetenv(name.c_str());
#endif
    }
    void unset() {
#ifdef _WIN32
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }
};

struct TempFixture {
    fs::path dir;
    TempFixture() {
        static int seq = 0;
        dir = fs::temp_directory_path() /
              ("strata_q4_cpu_topo_" + std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(seq++));
        fs::remove_all(dir);
        fs::create_directories(dir / "sys");
        fs::create_directories(dir / "cgroup");
    }
    ~TempFixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    void put(const std::string& rel, const std::string& text) {
        const fs::path p = dir / rel;
        fs::create_directories(p.parent_path());
        std::ofstream(p, std::ios::binary) << text;
    }
    void add_cpu(int cpu, int pkg, int core, int cap = -1) {
        const std::string base = "sys/devices/system/cpu/cpu" + std::to_string(cpu);
        put(base + "/topology/physical_package_id", std::to_string(pkg) + "\n");
        put(base + "/topology/core_id", std::to_string(core) + "\n");
        if (cap > 0) put(base + "/cpu_capacity", std::to_string(cap) + "\n");
    }
    std::string sys_path() const { return (dir / "sys").string(); }
    std::string cgroup_path() const { return (dir / "cgroup").string(); }
    std::string proc_cgroup_path() const { return (dir / "proc_self_cgroup").string(); }
};

void test_hybrid_6p_8e_2lpe() {
    TempFixture f;
    std::vector<int> allowed;
    // 6 P-cores with 2-way SMT: logical CPUs 0..11 (core_id 0..5, cap 1024)
    for (int c = 0; c < 6; ++c) {
        f.add_cpu(2 * c, 0, c, 1024);
        f.add_cpu(2 * c + 1, 0, c, 1024);
        allowed.push_back(2 * c);
        allowed.push_back(2 * c + 1);
    }
    // 8 standard E-cores: logical CPUs 12..19 (core_id 6..13, cap 640)
    for (int i = 0; i < 8; ++i) {
        f.add_cpu(12 + i, 0, 6 + i, 640);
        allowed.push_back(12 + i);
    }
    // 2 LP-E cores: logical CPUs 20..21 (core_id 14..15, cap 320)
    for (int i = 0; i < 2; ++i) {
        f.add_cpu(20 + i, 0, 14 + i, 320);
        allowed.push_back(20 + i);
    }
    f.put("sys/devices/cpu_core/cpus", "0-11\n");
    f.put("sys/devices/cpu_atom/cpus", "12-19\n");
    f.put("sys/devices/cpu_lowpower/cpus", "20-21\n");
    f.put("proc_self_cgroup", "0::/\n");
    f.put("cgroup/cpu.max", "max 100000\n");

    Q4CpuPlanOptions opt;
    opt.sysfs_root = f.sys_path();
    opt.cgroup_root = f.cgroup_path();
    opt.proc_self_cgroup_path = f.proc_cgroup_path();
    opt.allowed_cpus = allowed;
    opt.pin_override = 1;

    const Q4CpuPlan p = plan_q4_cpu(opt);
    CHECK(p.is_hybrid);
    CHECK(p.p_cores == 6);
    CHECK(p.e_cores == 10);      // 8 standard E + 2 LP-E
    CHECK(p.lp_e_cores == 2);
    CHECK(p.host_core == 0);     // first P-core primary
    // 15 non-host physical cores: 5 P-cores (2,4,6,8,10), 8 std E-cores (12..19), 2 LP-E cores (20,21)
    CHECK(p.worker_cores.size() == 15);
    const std::vector<int> expected_workers = {2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    CHECK(p.worker_cores == expected_workers);
    // Default plan: 6 P-cores + half of E-cores -> 10 workers + 1 host = 11 threads (all on P + std E, 0 LP-E)
    CHECK(p.n_threads == 11);
    for (int tid = 1; tid < p.n_threads; ++tid) {
        const int core = p.worker_cores[static_cast<size_t>(tid - 1)];
        CHECK(core < 20);  // never places default workers on LP-E cores 20 or 21
    }

    // Reversed allowed_cpus order (LP-E and E listed before P): host_core and first workers must still be P-cores.
    std::vector<int> reversed = allowed;
    std::reverse(reversed.begin(), reversed.end());
    opt.allowed_cpus = reversed;
    const Q4CpuPlan pr = plan_q4_cpu(opt);
    CHECK(pr.is_hybrid);
    CHECK(pr.host_core >= 0 && pr.host_core < 12);
    CHECK(pr.n_threads == 11);
    for (int i = 0; i < 5; ++i) {
        CHECK(pr.worker_cores[static_cast<size_t>(i)] < 12);  // first 5 workers are P-cores
    }
    for (int tid = 1; tid < pr.n_threads; ++tid) {
        CHECK(pr.worker_cores[static_cast<size_t>(tid - 1)] < 20);  // no LP-E cores in default workers
    }
}

void test_hybrid_6p_4e_2lpe_excludes_lpe() {
    // When e_cores == p_cores (4 std E + 2 LP-E = 6), LP-E cores must still be excluded from default worker count.
    TempFixture f;
    std::vector<int> allowed;
    for (int c = 0; c < 6; ++c) {
        f.add_cpu(2 * c, 0, c, 1024);
        f.add_cpu(2 * c + 1, 0, c, 1024);
        allowed.push_back(2 * c);
        allowed.push_back(2 * c + 1);
    }
    for (int i = 0; i < 4; ++i) {
        f.add_cpu(12 + i, 0, 6 + i, 640);
        allowed.push_back(12 + i);
    }
    for (int i = 0; i < 2; ++i) {
        f.add_cpu(16 + i, 0, 10 + i, 320);
        allowed.push_back(16 + i);
    }
    f.put("sys/devices/cpu_core/cpus", "0-11\n");
    f.put("sys/devices/cpu_atom/cpus", "12-15\n");
    f.put("sys/devices/cpu_lowpower/cpus", "16-17\n");
    f.put("proc_self_cgroup", "0::/\n");
    f.put("cgroup/cpu.max", "max 100000\n");

    Q4CpuPlanOptions opt;
    opt.sysfs_root = f.sys_path();
    opt.cgroup_root = f.cgroup_path();
    opt.proc_self_cgroup_path = f.proc_cgroup_path();
    opt.allowed_cpus = allowed;
    opt.pin_override = 1;

    const Q4CpuPlan p = plan_q4_cpu(opt);
    CHECK(p.is_hybrid);
    CHECK(p.lp_e_cores == 2);
    CHECK(p.n_threads == 10);  // 6 P + 4 std E, excluding 2 LP-E
    for (int tid = 1; tid < p.n_threads; ++tid) {
        CHECK(p.worker_cores[static_cast<size_t>(tid - 1)] < 16);
    }
}

void test_cgroup_v2_and_v1_quotas() {
    // 16 physical cores / 32 logical threads host inside a 4-CPU container.
    TempFixture f;
    std::vector<int> allowed;
    for (int c = 0; c < 16; ++c) {
        f.add_cpu(2 * c, 0, c);
        f.add_cpu(2 * c + 1, 0, c);
        allowed.push_back(2 * c);
        allowed.push_back(2 * c + 1);
    }

    // cgroup v2: 4 CPUs (400000 / 100000) in nested group /kubepods/pod0
    f.put("proc_self_cgroup", "0::/kubepods/pod0\n");
    f.put("cgroup/cpu.max", "max 100000\n");
    f.put("cgroup/kubepods/cpu.max", "800000 100000\n");
    f.put("cgroup/kubepods/pod0/cpu.max", "400000 100000\n");

    Q4CpuPlanOptions opt;
    opt.sysfs_root = f.sys_path();
    opt.cgroup_root = f.cgroup_path();
    opt.proc_self_cgroup_path = f.proc_cgroup_path();
    opt.allowed_cpus = allowed;
    opt.pin_override = 1;

    // Both SpecMoeCpuPool and Rdna23CpuMoePool use plan_q4_cpu with max_default_threads=16.
    const Q4CpuPlan v2_plan = plan_q4_cpu(opt);
    CHECK(v2_plan.cpu_quota == 4.0);
    CHECK(v2_plan.n_threads == 4);
    CHECK(v2_plan.host_core == 0);
    CHECK(v2_plan.worker_cores.size() == 15);

    // cgroup v2: 1-CPU container must cap total threads to 1 (no extra spinning workers).
    f.put("cgroup/kubepods/pod0/cpu.max", "100000 100000\n");
    const Q4CpuPlan v2_one = plan_q4_cpu(opt);
    CHECK(v2_one.cpu_quota == 1.0);
    CHECK(v2_one.n_threads == 1);

    // cgroup v1: 4 CPUs (400000 / 100000) under /cpu,cpuacct/docker/c0
    TempFixture fv1;
    for (int c = 0; c < 16; ++c) {
        fv1.add_cpu(2 * c, 0, c);
        fv1.add_cpu(2 * c + 1, 0, c);
    }
    fv1.put("proc_self_cgroup", "3:cpu,cpuacct:/docker/c0\n");
    fv1.put("cgroup/cpu,cpuacct/docker/c0/cpu.cfs_quota_us", "400000\n");
    fv1.put("cgroup/cpu,cpuacct/docker/c0/cpu.cfs_period_us", "100000\n");

    Q4CpuPlanOptions opt_v1;
    opt_v1.sysfs_root = fv1.sys_path();
    opt_v1.cgroup_root = fv1.cgroup_path();
    opt_v1.proc_self_cgroup_path = fv1.proc_cgroup_path();
    opt_v1.allowed_cpus = allowed;
    opt_v1.pin_override = 1;

    const Q4CpuPlan v1_plan = plan_q4_cpu(opt_v1);
    CHECK(v1_plan.cpu_quota == 4.0);
    CHECK(v1_plan.n_threads == 4);

    // Unlimited 32-core / 64-thread host preserves the 16-thread default cap.
    TempFixture fbig;
    std::vector<int> big_allowed;
    for (int c = 0; c < 32; ++c) {
        fbig.add_cpu(2 * c, 0, c);
        fbig.add_cpu(2 * c + 1, 0, c);
        big_allowed.push_back(2 * c);
        big_allowed.push_back(2 * c + 1);
    }
    fbig.put("proc_self_cgroup", "0::/\n");
    fbig.put("cgroup/cpu.max", "max 100000\n");
    Q4CpuPlanOptions opt_big;
    opt_big.sysfs_root = fbig.sys_path();
    opt_big.cgroup_root = fbig.cgroup_path();
    opt_big.proc_self_cgroup_path = fbig.proc_cgroup_path();
    opt_big.allowed_cpus = big_allowed;
    opt_big.pin_override = 1;

    const Q4CpuPlan big_plan = plan_q4_cpu(opt_big);
    CHECK(big_plan.n_threads == 16);
}

void test_env_overrides() {
    TempFixture f;
    std::vector<int> allowed;
    for (int c = 0; c < 4; ++c) {
        f.add_cpu(c, 0, c);
        allowed.push_back(c);
    }
    f.put("proc_self_cgroup", "0::/\n");
    f.put("cgroup/cpu.max", "200000 100000\n");  // 2-CPU quota

    Q4CpuPlanOptions opt;
    opt.sysfs_root = f.sys_path();
    opt.cgroup_root = f.cgroup_path();
    opt.proc_self_cgroup_path = f.proc_cgroup_path();
    opt.allowed_cpus = allowed;

    // STRATA_Q4_SPECMOEOFF_THREADS overrides quota and default cap (clamped to 64).
    {
        ScopedEnv e_spec("STRATA_Q4_SPECMOEOFF_THREADS", "10");
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", nullptr);
        opt.env_threads_value = std::getenv("STRATA_Q4_SPECMOEOFF_THREADS");
        const Q4CpuPlan p = plan_q4_cpu(opt);
        CHECK(p.n_threads == 10);
        CHECK(p.worker_cores.size() == 3);  // extra threads left unpinned cleanly
        CHECK(p.pin_enabled);
    }

    // STRATA_RDNA23_THREADS overrides quota and clamps to 64.
    {
        ScopedEnv e_r23("STRATA_RDNA23_THREADS", "99");
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", "1");
        opt.env_threads_value = std::getenv("STRATA_RDNA23_THREADS");
        const Q4CpuPlan p = plan_q4_cpu(opt);
        CHECK(p.n_threads == 64);
        CHECK(p.pin_enabled);
    }

    // STRATA_Q4_CPU_PIN=0 disables thread pinning.
    {
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", "0");
        opt.env_threads_value = nullptr;
        CHECK(!q4_cpu_pin_enabled());
        const Q4CpuPlan p = plan_q4_cpu(opt);
        CHECK(!p.pin_enabled);
        CHECK(p.n_threads == 2);  // quota still respected when pin=0
    }
    {
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", nullptr);
        CHECK(q4_cpu_pin_enabled());
    }
}

void test_live_pools_and_doorbell() {
    // Fail-open on invalid core IDs.
    CHECK(!pin_current_thread_to_cpu(-1));

    // SpecMoeCpuPool: init + doorbell round-trip with pinning enabled and disabled, and with env override.
    for (int pin = 1; pin >= 0; --pin) {
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", pin ? "1" : "0");
        ScopedEnv e_spec("STRATA_Q4_SPECMOEOFF_THREADS", "3");

        SpecMoeCpuPool pool;
        CHECK(pool.init(16, 8, 256, 256, nullptr, 0, CpuMoeIsa::Scalar));
        CHECK(pool.num_threads() == 3);

        DoorbellBlock db{};
        db.req_seq = 0;
        db.ack_seq = 0;
        std::vector<ExpertSlab> empty_slabs(8);
        const ExpertSlab* slabs_ptr = empty_slabs.data();
        CHECK(pool.arm_doorbell(&db, &slabs_ptr, 1, 8));
        CHECK(pool.doorbell_armed());

#if defined(__SANITIZE_THREAD__)
#define Q4_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define Q4_TEST_TSAN 1
#else
#define Q4_TEST_TSAN 0
#endif
#else
#define Q4_TEST_TSAN 0
#endif

#if !Q4_TEST_TSAN
        // Trigger one empty-slab doorbell request and wait for ack_seq == 1.
        // DoorbellBlock uses volatile fields for GPU-mapped handoff, which TSan cannot observe as atomic.
        db.layer_idx = 0;
        db.N = 1;
        db.top_k = 1;
        db.D = 256;
        db.I = 256;
        db.use_q8 = 0;
        db.ridx[0] = 0;
        std::atomic_thread_fence(std::memory_order_release);
        db.req_seq = 1;

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (db.ack_seq != 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(db.ack_seq == 1);
        CHECK(db.n_missed_out == 0);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
#endif

        pool.disarm_doorbell();
        CHECK(!pool.doorbell_armed());
        pool.destroy();
    }

    // Explicit thread count exceeding available cores must succeed cleanly (extra workers left unpinned).
    {
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", "1");
        SpecMoeCpuPool pool;
        CHECK(pool.init(16, 8, 256, 256, nullptr, 24, CpuMoeIsa::Scalar));
        CHECK(pool.num_threads() == 24);
        pool.destroy();
    }

    // Rdna23CpuMoePool: init / selftest with pinning enabled and disabled.
    for (int pin = 1; pin >= 0; --pin) {
        ScopedEnv e_pin("STRATA_Q4_CPU_PIN", pin ? "1" : "0");
        ScopedEnv e_r23("STRATA_RDNA23_THREADS", "2");
        if (rdna23_avx512_supported()) {
            Rdna23CpuMoePool pool;
            CHECK(pool.init(16, 8, 256, 256, nullptr));
            CHECK(pool.num_threads() == 2);
            pool.destroy();
            std::string rep;
            CHECK(rdna23_cpu_moe_selftest(rep));
        } else {
            Rdna23CpuMoePool pool;
            CHECK(!pool.init(16, 8, 256, 256, nullptr));
            std::string rep;
            CHECK(rdna23_cpu_moe_selftest(rep));  // returns true (SKIP) on non-AVX-512 CPUs
        }
    }
}

}  // namespace

int main() {
    test_hybrid_6p_8e_2lpe();
    test_hybrid_6p_4e_2lpe_excludes_lpe();
    test_cgroup_v2_and_v1_quotas();
    test_env_overrides();
    test_live_pools_and_doorbell();
    if (g_bad == 0) {
        std::printf("q4_cpu_topology_test: ALL PASS\n");
        return 0;
    }
    std::printf("q4_cpu_topology_test: %d FAILED\n", g_bad);
    return 1;
}
