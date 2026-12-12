// pool_cores_test: where the CPU pool's workers are placed, and --pool-cores (experimental, off by default).
// Builds real pools (no model, no GPU).  The default placement must be what detect_cpu_topology() says (one logical
// processor per physical core, the host's core left out); a list given to set_pool_cores() must be taken as it is.
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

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

    // 6. pool_plan_input(): distinct physical core accounting when SMT siblings are present (synthetic hybrid Auto/PCores)
    //    and dynamic_dep toggling via STRATA_POOL_DEP / STRATA_POOL_STATIC.
    {
        cpu::CpuTopology syn;
        syn.is_hybrid = true;
        syn.p_cores = 6;
        syn.p_threads = 12;
        syn.e_cores = 8;
        syn.lp_e_cores = 0;
        syn.affinity = cpu::PoolAffinity::Auto;
        syn.host_core = 0;
        syn.host_sibling = 1;
        syn.host_package = 0;
        syn.host_phys_core = 0;
        syn.logical = 20;
        syn.layout_known = true;
        // 5 non-host P primaries (cores 1..5), 8 E primaries (cores 6..13), 5 non-host P SMT siblings (cores 1..5)
        syn.worker_cores = {2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 3, 5, 7, 9, 11};
        syn.worker_package.assign(syn.worker_cores.size(), 0);
        syn.worker_phys_core = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4, 5};

        unset_env("STRATA_POOL_DEP");
        unset_env("STRATA_POOL_STATIC");
        const cpu::PoolPlanInput in_auto = cpu::pool_plan_input(syn);
        expect(in_auto.cores_per_package == std::vector<int>({14}),
               "pool_plan_input Auto: deduplicates SMT siblings to 14 distinct physical cores");
        expect(in_auto.affinity == cpu::PoolAffinity::Auto && in_auto.dynamic_dep,
               "pool_plan_input Auto: preserves affinity and dynamic_dep=true by default");

        put_env("STRATA_POOL_DEP", "0");
        expect(!cpu::pool_plan_input(syn).dynamic_dep, "STRATA_POOL_DEP=0 sets dynamic_dep=false");
        unset_env("STRATA_POOL_DEP");

        put_env("STRATA_POOL_STATIC", "1");
        expect(!cpu::pool_plan_input(syn).dynamic_dep, "STRATA_POOL_STATIC=1 sets dynamic_dep=false");
        put_env("STRATA_POOL_STATIC", "0");
        expect(cpu::pool_plan_input(syn).dynamic_dep, "STRATA_POOL_STATIC=0 keeps dynamic_dep=true");
        unset_env("STRATA_POOL_STATIC");
    }

    if (g_fail) {
        std::fprintf(stderr, "pool_cores_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("pool_cores_test: OK\n");
    return 0;
}
