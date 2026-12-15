// pool_cores_test: where the CPU pool's workers are placed, and --pool-cores (experimental, off by default).
// Builds real pools (no model, no GPU).  The default placement must be what detect_cpu_topology() says (one logical
// processor per physical core, the host's core left out); a list given to set_pool_cores() must be taken as it is.
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace cpu = strata::kernels::cpu;

static int g_fail = 0;

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

static std::string join(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

int main() {
    // On a machine with two NUMA nodes (a two-socket CPU, or a container on one) the pool splits itself over both nodes by
    // default and takes cores from each, so its workers no longer follow the topology's order: this test is about that
    // order, so the split is switched off here (pool_tasks_test covers the split).
#if defined(_WIN32)
    _putenv_s("STRATA_NUMA_POOL", "0");
#else
    setenv("STRATA_NUMA_POOL", "0", 1);
#endif
    const std::vector<cpu::LogicalCpuInfo> layout = cpu::logical_cpu_layout();
    std::printf("pool_cores_test: %zu logical processors\n", layout.size());
    expect(!layout.empty(), "the system names its logical processors");
    const cpu::CpuTopology topo = cpu::detect_cpu_topology(true);
    expect(!topo.worker_cores.empty() || topo.host_core >= 0, "the topology has cores");

    // 1. the default: nothing set, the placement is the topology's, one worker per physical core.  On a machine with
    // two NUMA nodes the split runs by itself and puts the workers on the sockets in turn (numa_pool_test and
    // pool_tasks_test cover that): it is switched off here so the topology's order is what gets checked
    {
        put_env("STRATA_NUMA_POOL", "0");
        cpu::set_pool_cores({});
        const int n = (int) std::min<size_t>(2, topo.worker_cores.size());
        if (n >= 1) {
            cpu::ExpertPool pool(n, true, true);
            expect(!pool.explicit_cores(), "default: not an explicit list");
            expect(pool.workers() == n, "default: the worker count asked for");
            expect(std::equal(topo.worker_cores.begin(), topo.worker_cores.begin() + n, pool.worker_cores().begin()),
                   "default: the workers sit on the topology's cores, in its order");
            const std::string line = pool.placement_line();
            std::printf("  default: %s\n", line.c_str());
            expect(line.rfind("CPU workers on logical processors ", 0) == 0, "the start-up line starts as documented");
            std::vector<long> cores;
            bool known = true;
            for (int i = 0; i < n; ++i) {
                long c = -1;
                for (const auto& l : layout) if (l.cpu == pool.worker_cores()[(size_t) i]) c = l.core;
                known = known && c >= 0;
                cores.push_back(c);
            }
            if (known) {
                std::sort(cores.begin(), cores.end());
                expect(std::unique(cores.begin(), cores.end()) == cores.end(), "default: no two workers on one physical core");
                expect(line.find("one per physical core") != std::string::npos, "the line says one per physical core");
            } else {
                expect(line.find("one per physical core") == std::string::npos, "unknown layout: the line does not claim it");
            }
            for (const auto& l : layout) if (l.cpu == topo.host_core)
                for (int i = 0; i < n; ++i)
                    for (const auto& m : layout)
                        if (m.cpu == pool.worker_cores()[(size_t) i] && l.core >= 0)
                            expect(m.core != l.core, "default: no worker on the host's core");
        }
        unset_env("STRATA_NUMA_POOL");
    }

    // 2. --pool-cores: the list as given, in its order; the count is the list's length
    if (topo.worker_cores.size() >= 3) {
        const std::vector<int> want{topo.worker_cores[2], topo.worker_cores[0]};
        cpu::set_pool_cores(want);
        cpu::ExpertPool pool(0, true, true);
        expect(pool.explicit_cores(), "list: explicit");
        expect(pool.workers() == 2, "list: the count is the list's length");
        expect(std::equal(want.begin(), want.end(), pool.worker_cores().begin()), "list: the workers sit on the listed processors, in order");
        expect(std::string(pool.plan_limit()).find("--pool-cores") != std::string::npos, "list: the start-up line names the list");
        const std::string line = pool.placement_line();
        std::printf("  list %s: %s\n", join(want).c_str(), line.c_str());
        expect(line.find("your --pool-cores list") != std::string::npos, "list: the line says it is the person's list");

        // --pool-workers under the list: the first N entries
        cpu::ExpertPool one(1, true, true);
        expect(one.workers() == 1 && one.worker_cores()[0] == want[0], "list + --pool-workers 1: the first entry");
    }

    // 3. a processor that does not exist is left out (warning), the rest stays; nothing usable falls back to the default
    if (topo.worker_cores.size() >= 2) {
        cpu::set_pool_cores({99999, topo.worker_cores[1]});
        cpu::ExpertPool pool(0, true, true);
        expect(pool.explicit_cores() && pool.workers() == 1 && pool.worker_cores()[0] == topo.worker_cores[1],
               "an unusable entry is left out, the usable one kept");
        cpu::set_pool_cores({99999});
        cpu::ExpertPool fallback(1, true, true);
        expect(!fallback.explicit_cores() && fallback.worker_cores()[0] == topo.worker_cores[0],
               "nothing usable: the default placement");
    }

    // 4. two SMT siblings of one core are kept (and warned about by check_pool_cores, tested in pool_plan_test)
    for (const auto& a : layout) {
        const cpu::LogicalCpuInfo* b = nullptr;
        for (const auto& c : layout) if (c.cpu != a.cpu && a.core >= 0 && c.core == a.core) { b = &c; break; }
        if (b == nullptr) continue;
        cpu::set_pool_cores({a.cpu, b->cpu});
        cpu::ExpertPool pool(0, true, true);
        expect(pool.explicit_cores() && pool.workers() == 2 && pool.worker_cores()[0] == a.cpu && pool.worker_cores()[1] == b->cpu,
               "SMT siblings in the list are kept as given");
        const std::string line = pool.placement_line();
        std::printf("  siblings %d,%d: %s\n", a.cpu, b->cpu, line.c_str());
        expect(line.find("more than one worker") != std::string::npos, "the line says two workers share a core");
        break;
    }
    cpu::set_pool_cores({});

    // 5. All, Auto, and PCores on live hardware: host_sibling absent, host core isolated, non-empty plan_limit,
    //    and pool_plan_input() counts distinct physical cores without inflating via SMT siblings.
    {
        put_env("STRATA_NUMA_POOL", "0");
        std::vector<long> layout_phys;
        bool layout_known = !layout.empty();
        for (const auto& l : layout) {
            if (l.core < 0) layout_known = false;
            else layout_phys.push_back(l.core);
        }
        std::sort(layout_phys.begin(), layout_phys.end());
        layout_phys.erase(std::unique(layout_phys.begin(), layout_phys.end()), layout_phys.end());
        auto core_of = [&](int c) -> long {
            for (const auto& l : layout) if (l.cpu == c) return l.core;
            return -1;
        };

        for (cpu::PoolAffinity aff : {cpu::PoolAffinity::All, cpu::PoolAffinity::Auto, cpu::PoolAffinity::PCores}) {
            const cpu::CpuTopology t = cpu::detect_cpu_topology(true, aff);
            if (t.host_sibling >= 0) {
                expect(std::find(t.worker_cores.begin(), t.worker_cores.end(), t.host_sibling) == t.worker_cores.end(),
                       "affinity mode: host_sibling is absent from worker_cores");
            }
            const long host_phys = t.host_core >= 0 ? core_of(t.host_core) : -1;
            if (host_phys >= 0) {
                for (int w : t.worker_cores)
                    expect(core_of(w) != host_phys, "affinity mode: no worker_cores entry shares host's physical core");
            }
            const cpu::PoolPlanInput pin = cpu::pool_plan_input(t);
            if (layout_known && t.layout_known) {
                int counted = 0;
                for (int c : pin.cores_per_package) counted += c;
                expect(counted <= (int) layout_phys.size(),
                       "affinity mode: pool_plan_input() does not exceed distinct physical cores");
            }

            cpu::ExpertPool pool(0, true, true, aff);
            expect(pool.workers() >= 1, "affinity mode default pool: at least 1 worker");
            expect(pool.plan_limit()[0] != '\0', "affinity mode default pool: plan_limit() is non-empty");
            if (host_phys >= 0) {
                const int nw = (int) std::min<size_t>((size_t) pool.workers(), pool.worker_cores().size());
                for (int i = 0; i < nw; ++i)
                    expect(core_of(pool.worker_cores()[(size_t) i]) != host_phys,
                           "affinity mode default pool: active worker does not share host's physical core");
            }
        }
        unset_env("STRATA_NUMA_POOL");
    }

    // 6. The runtime path from the environment to the plan: a hybrid topology built the way detect_cpu_topology builds it
    //    (order_hybrid_cores), every field set, then pool_plan_input() reading STRATA_POOL_HYBRID_WORKERS /
    //    STRATA_POOL_STATIC / STRATA_POOL_DEP, then plan_pool_workers().  The larger count needs STRATA_POOL_HYBRID_WORKERS=1
    //    and STRATA_POOL_STATIC=0 written out and STRATA_POOL_DEP on; anything else keeps the default count, the 8 GB
    //    profile's environment (STRATA_POOL_STATIC=0 without STRATA_POOL_HYBRID_WORKERS) included.
    {
        struct Shape { const char* name; int p, e, lp, def, opt; };
        auto make = [](const Shape& sh, cpu::PoolAffinity aff) {
            // P-cores with SMT (2 logical each), E-cores and LP-E cores without; physical core ids 0..p+e-1
            std::vector<cpu::HybridCoreDesc> cores;
            std::vector<long> phys_of_cpu;
            int lp = 0;
            for (int i = 0; i < sh.p; ++i) {
                cores.push_back({{lp, lp + 1}, 1024, false, false});
                phys_of_cpu.push_back(i);
                phys_of_cpu.push_back(i);
                lp += 2;
            }
            for (int i = 0; i < sh.e; ++i) {
                const bool low = i >= sh.e - sh.lp;
                cores.push_back({{lp}, low ? 312 : 774, true, low});
                phys_of_cpu.push_back(sh.p + i);
                lp += 1;
            }
            const cpu::HybridOrderResult r = cpu::order_hybrid_cores(cores, true, aff);
            cpu::CpuTopology t;
            t.is_hybrid = true;
            t.p_cores = sh.p;
            t.p_threads = 2 * sh.p;
            t.e_cores = sh.e;
            t.lp_e_cores = sh.lp;
            t.affinity = aff;
            t.host_core = r.host_core;
            t.host_sibling = r.host_sibling;
            t.host_package = 0;
            t.host_phys_core = phys_of_cpu[(size_t) r.host_core];
            t.worker_cores = r.worker_cores;
            t.worker_package.assign(r.worker_cores.size(), 0);
            t.worker_phys_core.clear();
            for (int c : r.worker_cores) t.worker_phys_core.push_back(phys_of_cpu[(size_t) c]);
            t.logical = lp;
            t.layout_known = true;
            t.cpu_quota = 0;
            return t;
        };
        auto plan_now = [](const cpu::CpuTopology& t) { return cpu::plan_pool_workers(cpu::pool_plan_input(t)); };
        struct Env { const char* hy; const char* st; const char* dep; bool opt; const char* what; };
        const Env envs[] = {
            {nullptr, nullptr, nullptr, false, "nothing set"},
            {nullptr, "", nullptr, false, "STRATA_POOL_STATIC empty"},
            {nullptr, "abc", nullptr, false, "STRATA_POOL_STATIC unparseable"},
            {nullptr, "0x", nullptr, false, "STRATA_POOL_STATIC '0x'"},
            {nullptr, "1", nullptr, false, "STRATA_POOL_STATIC=1 (static slices)"},
            {nullptr, nullptr, "0", false, "STRATA_POOL_DEP=0 alone"},
            {nullptr, nullptr, "1", false, "STRATA_POOL_DEP=1 alone"},
            {nullptr, "0", "0", false, "STRATA_POOL_STATIC=0 with STRATA_POOL_DEP=0 (dep off)"},
            {nullptr, "1", "1", false, "STRATA_POOL_STATIC=1 with STRATA_POOL_DEP=1"},
            // the dynamic scheduling choice alone (what the 8 GB profile writes): not the worker opt-in
            {nullptr, "0", nullptr, false, "STRATA_POOL_STATIC=0 alone"},
            {nullptr, "0", "1", false, "STRATA_POOL_STATIC=0 with STRATA_POOL_DEP=1"},
            {nullptr, "0", "", false, "STRATA_POOL_STATIC=0 with STRATA_POOL_DEP empty"},
            // STRATA_POOL_HYBRID_WORKERS without the dynamic scheduling, or not written out as 1
            {"1", nullptr, nullptr, false, "STRATA_POOL_HYBRID_WORKERS=1 alone"},
            {"1", "1", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=1 with STRATA_POOL_STATIC=1"},
            {"1", "abc", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=1 with STRATA_POOL_STATIC unparseable"},
            {"1", "", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=1 with STRATA_POOL_STATIC empty"},
            {"1", "0", "0", false, "STRATA_POOL_HYBRID_WORKERS=1, STRATA_POOL_STATIC=0, STRATA_POOL_DEP=0 (disabled)"},
            {"0", "0", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=0 with STRATA_POOL_STATIC=0"},
            {"2", "0", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=2 with STRATA_POOL_STATIC=0"},
            {"yes", "0", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=yes with STRATA_POOL_STATIC=0"},
            {"1x", "0", nullptr, false, "STRATA_POOL_HYBRID_WORKERS=1x with STRATA_POOL_STATIC=0"},
            {"", "0", nullptr, false, "STRATA_POOL_HYBRID_WORKERS empty with STRATA_POOL_STATIC=0"},
            // the explicit opt-in
            {"1", "0", nullptr, true, "STRATA_POOL_HYBRID_WORKERS=1 with STRATA_POOL_STATIC=0"},
            {"1", "0", "1", true, "STRATA_POOL_HYBRID_WORKERS=1, STRATA_POOL_STATIC=0, STRATA_POOL_DEP=1"},
            {"1", "0", "", true, "STRATA_POOL_HYBRID_WORKERS=1, STRATA_POOL_STATIC=0, STRATA_POOL_DEP empty"},
        };
        for (const Shape& sh : {Shape{"6P+8E", 6, 8, 0, 9, 13}, Shape{"8P+12E", 8, 12, 0, 13, 18},
                                Shape{"8P+16E", 8, 16, 0, 15, 22}, Shape{"4P+8E", 4, 8, 0, 7, 11},
                                Shape{"6P+8E+2LP-E", 6, 10, 2, 10, 13}}) {
            const cpu::CpuTopology all = make(sh, cpu::PoolAffinity::All);
            const cpu::CpuTopology aut = make(sh, cpu::PoolAffinity::Auto);
            const cpu::CpuTopology pco = make(sh, cpu::PoolAffinity::PCores);
            for (const Env& e : envs) {
                if (e.hy) put_env("STRATA_POOL_HYBRID_WORKERS", e.hy); else unset_env("STRATA_POOL_HYBRID_WORKERS");
                if (e.st) put_env("STRATA_POOL_STATIC", e.st); else unset_env("STRATA_POOL_STATIC");
                if (e.dep) put_env("STRATA_POOL_DEP", e.dep); else unset_env("STRATA_POOL_DEP");
#if defined(_WIN32)
                // _putenv_s(k, "") removes the variable on Windows: an empty value is the same as unset there
                if ((e.hy && !*e.hy) || (e.st && !*e.st) || (e.dep && !*e.dep)) continue;
#endif
                const cpu::PoolPlanInput in = cpu::pool_plan_input(all);
                expect(in.cores_per_package == std::vector<int>({sh.p + sh.e}), "env->plan: every physical core counted once");
                expect(in.affinity == cpu::PoolAffinity::All, "env->plan: the topology's affinity reaches the plan");
                expect(in.dynamic_dep == e.opt,
                       "env->plan: dynamic_dep only with STRATA_POOL_HYBRID_WORKERS=1, STRATA_POOL_STATIC=0 and STRATA_POOL_DEP on");
                const int got = plan_now(all).workers;
                const int want = e.opt ? sh.opt : sh.def;
                if (got != want)
                    std::fprintf(stderr, "  %s, %s: %d workers, want %d\n", sh.name, e.what, got, want);
                expect(got == want, "env->plan (All): the default count unless the explicit opt-in");
                // --pool-affinity auto / p-cores (opt-in): P-cores but the host's, whatever the environment
                const cpu::PoolPlanInput ia = cpu::pool_plan_input(aut);
                expect(ia.cores_per_package == std::vector<int>({sh.p + sh.e}),
                       "env->plan Auto: SMT siblings in worker_cores do not count as cores");
                expect(plan_now(aut).workers == sh.p - 1, "env->plan Auto: p_cores - 1");
                const cpu::PoolPlanInput ip = cpu::pool_plan_input(pco);
                expect(ip.cores_per_package == std::vector<int>({sh.p}),
                       "env->plan PCores: only the P-cores (siblings de-duplicated)");
                expect(plan_now(pco).workers == sh.p - 1, "env->plan PCores: p_cores - 1");
            }
        }
        unset_env("STRATA_POOL_HYBRID_WORKERS");
        unset_env("STRATA_POOL_STATIC");
        unset_env("STRATA_POOL_DEP");

        // The automatic 8 GB profile's environment, exactly as terminal/strata_control/fork_profile.py QWEN4_8GB_ENV writes
        // it (no --pool-cores, no --pool-workers): the default count on every shape, with the core layout known, without
        // it (as when the OS gives none) and under a container quota.  STRATA_POOL_HYBRID_WORKERS=1 added by hand on top
        // is the opt-in.
        static const char* const kProfile[][2] = {
            {"STRATA_ADAPT_FETCH", "0"}, {"STRATA_L3_PF", "1"}, {"STRATA_POOL_STATIC", "0"}, {"STRATA_L3_PF_TOP", "8"},
            {"STRATA_DF2_GEMM_TC", "1"}, {"STRATA_L2_PF", "1"}, {"STRATA_L2_PF_MIB", "24"},
            {"STRATA_PREFILL_CPU_SHARE", "auto"}, {"STRATA_PREFILL_CPU_SHARE_MAX", "16384"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "256"},
        };
        for (const auto& kv : kProfile) put_env(kv[0], kv[1]);
        unset_env("STRATA_POOL_DEP");
        for (const char* hy : {(const char*) nullptr, "1"}) {
            if (hy) put_env("STRATA_POOL_HYBRID_WORKERS", hy); else unset_env("STRATA_POOL_HYBRID_WORKERS");
            for (const Shape& sh : {Shape{"6P+8E", 6, 8, 0, 9, 13}, Shape{"8P+12E", 8, 12, 0, 13, 18},
                                    Shape{"8P+16E", 8, 16, 0, 15, 22}, Shape{"4P+8E", 4, 8, 0, 7, 11},
                                    Shape{"6P+8E+2LP-E", 6, 10, 2, 10, 13}}) {
                const cpu::CpuTopology known = make(sh, cpu::PoolAffinity::All);
                cpu::CpuTopology unknown = known;   // no core layout from the OS: pool_plan_input keeps cores_per_package empty
                unknown.layout_known = false;
                cpu::CpuTopology quota = known;     // a container quota (docker --cpus 6)
                quota.cpu_quota = 6.0;
                for (const cpu::CpuTopology* t : {&known, (const cpu::CpuTopology*) &unknown, (const cpu::CpuTopology*) &quota}) {
                    cpu::PoolPlanInput in = cpu::pool_plan_input(*t);
                    expect(in.dynamic_dep == (hy != nullptr), "8 GB profile env: dynamic_dep only with STRATA_POOL_HYBRID_WORKERS=1");
                    in.dynamic_dep = false;
                    const int def = cpu::plan_pool_workers(in).workers;   // the default plan (pool_plan_test: = main's)
                    const int got = plan_now(*t).workers;
                    if (!hy) {
                        if (got != def)
                            std::fprintf(stderr, "  8 GB profile, %s (layout %s, quota %.1f): %d workers, want %d\n", sh.name,
                                         t->layout_known ? "known" : "unknown", t->cpu_quota, got, def);
                        expect(got == def, "8 GB profile env: the default worker count");
                    } else {
                        expect(got >= def, "8 GB profile env + STRATA_POOL_HYBRID_WORKERS=1: never fewer workers");
                    }
                }
                const int got_known = plan_now(known).workers;
                if (got_known != (hy ? sh.opt : sh.def))
                    std::fprintf(stderr, "  8 GB profile%s, %s: %d workers, want %d\n", hy ? " + hybrid opt-in" : "", sh.name,
                                 got_known, hy ? sh.opt : sh.def);
                expect(got_known == (hy ? sh.opt : sh.def),
                       "8 GB profile env: 6P+8E 9, 8P+12E 13, 8P+16E 15, 4P+8E 7, 6P+8E+2LP-E 10 (opt-in: 13, 18, 22, 11, 13)");
            }
        }
        for (const auto& kv : kProfile) unset_env(kv[0]);
        unset_env("STRATA_POOL_HYBRID_WORKERS");
    }

    // 7. The same on this machine's own pools (ExpertPool picks its count from the plan): the default count and placement
    //    are the same for every non-opt-in environment (the 8 GB profile's STRATA_POOL_STATIC=0 included), the opt-in
    //    (STRATA_POOL_HYBRID_WORKERS=1 with STRATA_POOL_STATIC=0) never lowers the count, and an explicit count or
    //    --pool-cores list is never changed by it.
    {
        put_env("STRATA_NUMA_POOL", "0");
        cpu::set_pool_cores({});
        auto set3 = [](const char* hy, const char* st, const char* dep) {
            if (hy) put_env("STRATA_POOL_HYBRID_WORKERS", hy); else unset_env("STRATA_POOL_HYBRID_WORKERS");
            if (st) put_env("STRATA_POOL_STATIC", st); else unset_env("STRATA_POOL_STATIC");
            if (dep) put_env("STRATA_POOL_DEP", dep); else unset_env("STRATA_POOL_DEP");
        };
        auto count = [&](const char* hy, const char* st, const char* dep, cpu::PoolAffinity aff) {
            set3(hy, st, dep);
            cpu::ExpertPool pool(0, true, true, aff);
            return pool.workers();
        };
        auto placement = [&](const char* hy, const char* st, const char* dep) {
            set3(hy, st, dep);
            cpu::ExpertPool pool(0, true, true);
            return pool.worker_cores();
        };
        const cpu::PoolAffinity All = cpu::PoolAffinity::All;
        const int def = count(nullptr, nullptr, nullptr, All);
        const int opt = count("1", "0", nullptr, All);
        const std::vector<int> def_cores = placement(nullptr, nullptr, nullptr);
        std::printf("  this machine (%s): default %d workers, STRATA_POOL_HYBRID_WORKERS=1 + STRATA_POOL_STATIC=0 %d\n",
                    topo.is_hybrid ? "hybrid" : "not hybrid", def, opt);
        expect(count(nullptr, "", nullptr, All) == def, "live: STRATA_POOL_STATIC empty -> default count");
        expect(count(nullptr, "abc", nullptr, All) == def, "live: STRATA_POOL_STATIC unparseable -> default count");
        expect(count(nullptr, "1", nullptr, All) == def, "live: STRATA_POOL_STATIC=1 -> default count");
        expect(count(nullptr, nullptr, "0", All) == def, "live: STRATA_POOL_DEP=0 -> default count");
        expect(count(nullptr, "0", nullptr, All) == def, "live: STRATA_POOL_STATIC=0 alone (the 8 GB profile) -> default count");
        expect(count(nullptr, "0", "1", All) == def, "live: STRATA_POOL_STATIC=0 + STRATA_POOL_DEP=1 -> default count");
        expect(placement(nullptr, "0", nullptr) == def_cores, "live: STRATA_POOL_STATIC=0 alone -> default placement");
        expect(count("1", nullptr, nullptr, All) == def, "live: STRATA_POOL_HYBRID_WORKERS=1 alone -> default count");
        expect(count("1", "1", nullptr, All) == def, "live: STRATA_POOL_HYBRID_WORKERS=1 + STRATA_POOL_STATIC=1 -> default count");
        expect(count("1", "0", "0", All) == def, "live: opt-in with STRATA_POOL_DEP=0 -> default count");
        expect(count("yes", "0", nullptr, All) == def, "live: STRATA_POOL_HYBRID_WORKERS=yes -> default count");
        expect(count("0", "0", nullptr, All) == def, "live: STRATA_POOL_HYBRID_WORKERS=0 -> default count");
        expect(opt >= def, "live: the opt-in never lowers the count");
        if (!topo.is_hybrid || topo.e_cores <= topo.p_cores)
            expect(opt == def, "live: not a hybrid with more E- than P-cores -> the opt-in changes nothing");
        for (cpu::PoolAffinity aff : {cpu::PoolAffinity::Auto, cpu::PoolAffinity::PCores}) {
            const int a0 = count(nullptr, nullptr, nullptr, aff);
            expect(count("1", "0", nullptr, aff) == a0, "live: --pool-affinity auto/p-cores ignore the opt-in");
            expect(count(nullptr, "0", nullptr, aff) == a0, "live: --pool-affinity auto/p-cores ignore STRATA_POOL_STATIC=0");
            if (topo.is_hybrid) expect(a0 == std::max(1, topo.p_cores - 1), "live: auto/p-cores -> p_cores - 1 (as before)");
        }
        // explicit core selection and an explicit count stay as given, with STRATA_POOL_STATIC=0 alone and with the opt-in
        for (const char* hy : {(const char*) nullptr, "1"}) {
            set3(hy, "0", nullptr);
            if (topo.worker_cores.size() >= 3) {
                const std::vector<int> want{topo.worker_cores[2], topo.worker_cores[0]};
                cpu::set_pool_cores(want);
                cpu::ExpertPool listed(0, true, true);
                expect(listed.explicit_cores() && listed.workers() == 2, "live STATIC=0 / opt-in + --pool-cores: the list's length");
                expect(std::equal(want.begin(), want.end(), listed.worker_cores().begin()),
                       "live STATIC=0 / opt-in + --pool-cores: the listed processors, in order");
                cpu::set_pool_cores({});
            }
            {
                cpu::ExpertPool two(2, true, true);
                expect(two.workers() == 2, "live STATIC=0 / opt-in + --pool-workers 2: 2 workers");
            }
        }
        set3(nullptr, nullptr, nullptr);
        unset_env("STRATA_NUMA_POOL");
    }

#if defined(__linux__)
    // 8. Linux hybrid topology detection via STRATA_TEST_SYSFS_ROOT: exercises hybrid PMU
    //    (cpu_core / cpu_atom / cpu_lowpower), SMT sibling deduplication, and cpu_capacity fallback
    //    on any non-hybrid Linux host.
    {
        std::vector<int> allowed;
        for (const auto& l : layout) allowed.push_back(l.cpu);
        std::sort(allowed.begin(), allowed.end());
        allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
        if (allowed.size() >= 4) {
            namespace fs = std::filesystem;
            const fs::path root = fs::temp_directory_path() /
                                  ("strata_hybrid_topo_" + std::to_string((long long) std::time(nullptr)) + "_" +
                                   std::to_string((long long) getpid()));
            struct SysfsGuard {
                fs::path dir;
                const char* prev;
                std::string prev_val;
                explicit SysfsGuard(fs::path d) : dir(std::move(d)), prev(std::getenv("STRATA_TEST_SYSFS_ROOT")) {
                    if (prev) prev_val = prev;
                }
                ~SysfsGuard() {
                    if (prev) put_env("STRATA_TEST_SYSFS_ROOT", prev_val.c_str());
                    else unset_env("STRATA_TEST_SYSFS_ROOT");
                    std::error_code ec;
                    fs::remove_all(dir, ec);
                }
            } guard(root);

            auto write_txt = [&](const fs::path& rel, const std::string& text) {
                const fs::path p = root / rel;
                fs::create_directories(p.parent_path());
                std::ofstream(p) << text << "\n";
            };
            auto write_topo = [&](int cpu, int pkg, int core) {
                const fs::path base = fs::path("devices/system/cpu") / ("cpu" + std::to_string(cpu)) / "topology";
                write_txt(base / "physical_package_id", std::to_string(pkg));
                write_txt(base / "core_id", std::to_string(core));
            };

            const int c0 = allowed[0], c1 = allowed[1], c2 = allowed[2], c3 = allowed[3];
            const int extra = (int) allowed.size() - 4;
            std::string atom_list = std::to_string(c2);
            for (size_t i = 4; i < allowed.size(); ++i) atom_list += "," + std::to_string(allowed[i]);

            // 8a. Hybrid PMU: 2 P-cores (c0, c1), 1+ E-core (c2, ...), 1 LP-E-core (c3)
            fs::remove_all(root);
            for (size_t i = 0; i < allowed.size(); ++i) write_topo(allowed[i], 0, (int) i);
            write_txt("devices/cpu_core/cpus", std::to_string(c0) + "," + std::to_string(c1));
            write_txt("devices/cpu_atom/cpus", atom_list);
            write_txt("devices/cpu_lowpower/cpus", std::to_string(c3));
            put_env("STRATA_TEST_SYSFS_ROOT", root.string().c_str());
            {
                const cpu::CpuTopology ht = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
                expect(ht.is_hybrid, "sysfs PMU: detected hybrid");
                expect(ht.p_cores == 2 && ht.p_threads == 2, "sysfs PMU: 2 P-cores / 2 P-threads");
                expect(ht.e_cores == 2 + extra && ht.lp_e_cores == 1, "sysfs PMU: E-cores and 1 LP-E-core");
                expect(ht.host_core == c0, "sysfs PMU: host on first P-core");
                expect(ht.worker_cores.size() == (size_t) (3 + extra), "sysfs PMU: all non-host cores are workers");
                if (ht.worker_cores.size() >= 3) {
                    expect(ht.worker_cores.front() == c1, "sysfs PMU: remaining P-core ordered first");
                    expect(ht.worker_cores[1] == c2, "sysfs PMU: regular E-core ordered before LP-E");
                    expect(ht.worker_cores.back() == c3, "sysfs PMU: LP-E-core ordered last");
                }
                const cpu::CpuTopology p_only = cpu::detect_cpu_topology(true, cpu::PoolAffinity::PCores);
                expect(p_only.is_hybrid && p_only.host_core == c0, "sysfs PMU PCores: hybrid host on c0");
                expect(p_only.worker_cores == std::vector<int>({c1}), "sysfs PMU PCores: only non-host P-core");
            }

            // 8b. Hybrid PMU with SMT siblings on the P-core (c0 and c1 share core_id 0)
            fs::remove_all(root);
            write_topo(c0, 0, 0);
            write_topo(c1, 0, 0);
            write_topo(c2, 0, 1);
            write_topo(c3, 0, 2);
            for (size_t i = 4; i < allowed.size(); ++i) write_topo(allowed[i], 0, (int) (i - 1));
            write_txt("devices/cpu_core/cpus", std::to_string(c0) + "," + std::to_string(c1));
            write_txt("devices/cpu_atom/cpus", atom_list);
            write_txt("devices/cpu_lowpower/cpus", std::to_string(c3));
            {
                const cpu::CpuTopology ht = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
                expect(ht.is_hybrid, "sysfs PMU SMT: detected hybrid");
                expect(ht.p_cores == 1 && ht.p_threads == 2, "sysfs PMU SMT: 1 P-core with 2 threads");
                expect(ht.e_cores == 2 + extra && ht.lp_e_cores == 1, "sysfs PMU SMT: E-cores and 1 LP-E-core");
                expect(ht.host_core == c0 && ht.host_sibling == c1, "sysfs PMU SMT: host and host_sibling");
                expect(std::find(ht.worker_cores.begin(), ht.worker_cores.end(), c1) == ht.worker_cores.end(),
                       "sysfs PMU SMT: host SMT sibling excluded from worker_cores");
                if (ht.worker_cores.size() >= 2) {
                    expect(ht.worker_cores.front() == c2, "sysfs PMU SMT: E-core first");
                    expect(ht.worker_cores.back() == c3, "sysfs PMU SMT: LP-E-core last");
                }
            }

            // 8c. cpu_capacity fallback (no PMU files): favored P-core (1024), non-favored P-core (1012 >= 90%),
            //     E-core (774), and LP-E-core (312).
            fs::remove_all(root);
            for (size_t i = 0; i < allowed.size(); ++i) write_topo(allowed[i], 0, (int) i);
            auto write_cap = [&](int cpu, int cap) {
                write_txt(fs::path("devices/system/cpu") / ("cpu" + std::to_string(cpu)) / "cpu_capacity",
                          std::to_string(cap));
            };
            write_cap(c0, 1024);
            write_cap(c1, 1012);
            write_cap(c2, 774);
            write_cap(c3, 312);
            for (size_t i = 4; i < allowed.size(); ++i) write_cap(allowed[i], 774);
            {
                const cpu::CpuTopology ht = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
                expect(ht.is_hybrid, "sysfs cpu_capacity: detected hybrid");
                expect(ht.p_cores == 2 && ht.p_threads == 2, "sysfs cpu_capacity: 1024 and 1012 both P-cores");
                expect(ht.e_cores == 2 + extra && ht.lp_e_cores == 1, "sysfs cpu_capacity: E-cores and 1 LP-E-core");
                expect(ht.host_core == c0, "sysfs cpu_capacity: host on highest-capacity P-core");
                if (ht.worker_cores.size() >= 3) {
                    expect(ht.worker_cores.front() == c1, "sysfs cpu_capacity: second P-core first");
                    expect(ht.worker_cores[1] == c2, "sysfs cpu_capacity: regular E-core before LP-E");
                    expect(ht.worker_cores.back() == c3, "sysfs cpu_capacity: LP-E-core last");
                }
            }
            std::printf("  sysfs hybrid topology (PMU + SMT + cpu_capacity): OK\n");
        }
    }
#endif

    if (g_fail) {
        std::fprintf(stderr, "pool_cores_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("pool_cores_test: OK\n");
    return 0;
}
