// pool_plan_test: the default CPU expert worker count on mock CPUs (include/strata/kernels/cpu/pool_plan.hpp).
// Pure arithmetic, no threads and no OS calls: it runs on any machine.
#include "strata/kernels/cpu/pool_plan.hpp"

#include <cstdio>
#include <string>

namespace cpu = strata::kernels::cpu;

static int g_fail = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

static cpu::PoolPlanInput cpu_of(int logical, std::vector<int> per_package, double quota = 0) {
    cpu::PoolPlanInput in;
    in.logical = logical;
    in.cores_per_package = std::move(per_package);
    in.cpu_quota = quota;
    return in;
}

static void line(const char* name, const cpu::PoolPlanInput& in) {
    const cpu::PoolPlan p = cpu::plan_pool_workers(in);
    std::printf("  %-34s logical %3d  cores %3d (host socket %3d, %d socket%s)  -> %2d workers  [%s]\n", name, in.logical,
                p.cores, p.cores_local, p.packages, p.packages == 1 ? "" : "s", p.workers, p.limit);
}

int main() {
    std::printf("pool_plan_test: cap %d, reserve %d from %d workers\n", cpu::kPoolWorkersCap, cpu::kPoolReserve,
                cpu::kPoolReserveFrom);

    // 8 cores / 16 threads: every physical core but the host's, never the SMT siblings
    const auto c8 = cpu_of(16, {8});
    line("8c/16t", c8);
    expect(cpu::plan_pool_workers(c8).workers == 7, "8c/16t -> 7 workers");

    // 6 cores / 12 threads (the small test PCs) and a CPU without SMT
    expect(cpu::plan_pool_workers(cpu_of(12, {6})).workers == 5, "6c/12t -> 5 workers");
    expect(cpu::plan_pool_workers(cpu_of(4, {4})).workers == 3, "4c/4t (no SMT) -> 3 workers");
    expect(cpu::plan_pool_workers(cpu_of(1, {1})).workers == 1, "1 core -> 1 worker (never 0)");
    expect(cpu::plan_pool_workers(cpu_of(2, {2})).workers == 1, "2 cores -> 1 worker");

    // 16 cores / 32 threads
    const auto c16 = cpu_of(32, {16});
    line("16c/32t", c16);
    {
        const int w = cpu::plan_pool_workers(c16).workers;
        expect(w == 15 - (15 >= cpu::kPoolReserveFrom ? cpu::kPoolReserve : 0) || w == cpu::kPoolWorkersCap,
               "16c/32t -> physical cores minus the host (and the reserve)");
        expect(w <= 15, "16c/32t never above the physical cores minus the host");
    }

    // 64 cores / 128 threads: the cap, far below the logical count
    const auto c64 = cpu_of(128, {64});
    line("64c/128t", c64);
    expect(cpu::plan_pool_workers(c64).workers == cpu::kPoolWorkersCap, "64c/128t -> the cap");
    expect(cpu::plan_pool_workers(c64).workers < 64, "64c/128t is not near the logical count");

    // 2 sockets x 64 cores / 256 threads: the user report - never 255, one socket's cores at most, under the cap
    const auto c2s = cpu_of(256, {64, 64});
    line("2-socket 128c/256t", c2s);
    expect(cpu::plan_pool_workers(c2s).workers == cpu::kPoolWorkersCap, "2-socket 128c/256t -> the cap");
    expect(cpu::plan_pool_workers(c2s).packages == 2, "2-socket: two packages");
    expect(cpu::plan_pool_workers(c2s).cores == 128, "2-socket: 128 physical cores counted");

    // 2 sockets x 20 cores (the Xeons of bench #674 #707: 17-18 workers beat 35): the host's socket only
    const auto xeon = cpu_of(80, {20, 20});
    line("2-socket 40c/80t (Xeon)", xeon);
    expect(cpu::plan_pool_workers(xeon).workers == 18, "2x20c: 18 workers (bench #674 #707: 17-18 beat 35): the host socket only, minus the host and the reserve");
    // ... and a smaller second socket does not matter; the host's socket comes first in the input
    expect(cpu::plan_pool_workers(cpu_of(48, {6, 18})).workers == 5, "host socket of 6 cores: 5 workers");

    // an unknown core layout (no sysfs, a container): half the logical processors for a many-thread CPU, never all
    const auto unk = cpu_of(256, {});
    line("256 logical, layout unknown", unk);
    expect(!cpu::plan_pool_workers(unk).topology_known, "unknown layout is flagged");
    expect(cpu::plan_pool_workers(unk).workers <= cpu::kPoolWorkersCap, "unknown 256 -> at most the cap");
    expect(cpu::plan_pool_workers(unk).workers < 255, "unknown 256 -> never 255");
    expect(cpu::plan_pool_workers(cpu_of(8, {})).workers == 7, "unknown, 8 logical -> 7 workers");

    // hybrid CPUs: with more E-cores than P-cores, the P-cores but the host's plus half of the E-cores
    {
        auto h = cpu_of(20, {20});
        h.p_cores = 8;
        h.e_cores = 12;
        line("hybrid 8P+12E (Core Ultra 7 265)", h);
        expect(cpu::plan_pool_workers(h).workers == 13, "8P+12E -> 13 workers (measured: 12-16 beat the 19 of one per core)");
        auto h2 = cpu_of(32, {24});
        h2.p_cores = 8;
        h2.e_cores = 16;
        expect(cpu::plan_pool_workers(h2).workers == 15, "8P+16E -> 15 workers (#642)");
        auto h3 = cpu_of(24, {16});
        h3.p_cores = 8;
        h3.e_cores = 8;
        expect(cpu::plan_pool_workers(h3).workers == 15, "8P+8E: not more E-cores than P-cores, every core but the host's");
    }

    // #3262: Core Ultra 7 255H (6P + 8E + 2 LP-E, no SMT).  The LP-E cores (CPUs 14-15) are in cpu_lowpower/cpus, in
    // neither the core nor the atom list; they are efficiency cores.
    {
        const std::vector<int> core = {0, 1, 2, 3, 4, 5}, atom = {6, 7, 8, 9, 10, 11, 12, 13}, lp = {14, 15};
        int e = 0, p = 0;
        for (int c = 0; c < 16; ++c) {
            const long cap = c < 6 ? 1024 : c < 14 ? 774 : 312;
            (cpu::hybrid_cpu_is_efficiency(c, cap, 1024, true, core, atom, lp) ? e : p)++;
        }
        expect(p == 6 && e == 10, "255H: 6 P-cores, 8 E + 2 LP-E counted as efficiency cores");
        expect(cpu::hybrid_cpu_is_efficiency(14, 312, 1024, true, core, atom, lp), "LP-E core 14 is an E-core");
        expect(!cpu::hybrid_cpu_is_efficiency(5, 1024, 1024, true, core, atom, lp), "P-core 5 stays a P-core");
        // a CPU in the lists of no kind falls back to its capacity (312 < 90% of 1024: an E-core)
        expect(cpu::hybrid_cpu_is_efficiency(14, 312, 1024, true, core, atom, {}), "LP-E core with no third list: capacity says E");
        // a CPU in no list with a favoured-P capacity is a P-core
        expect(!cpu::hybrid_cpu_is_efficiency(20, 1012, 1024, true, core, atom, lp), "unlisted CPU, capacity 1012/1024: P");
        // the plan with the right counts: 6P + 10E -> 5 + 5 workers, not the 15 of "every core but the host's"
        auto h = cpu_of(16, {16});
        h.p_cores = 6;
        h.e_cores = 10;
        expect(cpu::plan_pool_workers(h).workers == 10, "255H -> 10 workers (the measured 9-13 are flat; 15 is -35%)");
    }

    // a container quota
    const auto q = cpu_of(128, {64}, 4.0);
    line("64c, container quota 4 CPUs", q);
    expect(cpu::plan_pool_workers(q).workers == 3, "quota 4 CPUs -> 3 workers");
    expect(cpu::plan_pool_workers(cpu_of(128, {64}, 200.0)).workers == cpu::kPoolWorkersCap, "a big quota changes nothing");

    // ---- PR#14 regression: the quota against the affinity and the other bounds (the container reports) ----
    {
        // a quota below the cores wins; it truncates toward zero (never rounds), and a generous one changes nothing
        const cpu::PoolPlan q136 = cpu::plan_pool_workers(cpu_of(128, {64}, 13.6));
        expect(q136.workers == 12, "64c/128t under a 13.6-CPU quota -> 12 (never the 32 of the cap or the 64 of the cores)");
        expect(std::string(q136.limit) == "the container's CPU quota", "13.6 names the quota as the bound");
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 4.5)).workers == 3, "quota 4.5 truncates to 3 workers (no rounding up)");
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 3.999)).workers == 2, "quota 3.999 truncates to 2 workers");
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 7.999)).workers == 6, "quota 7.999 clamps 8c/16t to 6 workers");
        // the q == n boundary: the comparison is STRICT, so a quota equal to the cores does not drop another worker
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 8.0)).workers == 7, "quota 8.0 on 8 cores -> 7, NOT clamped (q == 8 - 1 == n, strict <)");
        // sub-core quotas floor at 1 worker, never 0
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 0.5)).workers == 1, "quota 0.5 -> 1 worker (floor)");
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 1.0)).workers == 1, "quota 1.0 -> 1 worker (floor)");
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 1.9)).workers == 1, "quota 1.9 -> 1 worker (floor)");
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 2.0)).workers == 1, "quota 2.0 -> 1 worker");
        // affinity below the quota: the mask bounds, the quota is inert
        expect(cpu::plan_pool_workers(cpu_of(8, {4}, 8.0)).workers == 3, "4 cores under an 8-CPU quota -> 3 (quota inert)");
        expect(cpu::plan_pool_workers(cpu_of(8, {4}, 200.0)).workers == 3, "4 cores under a 200-CPU quota -> 3");
        // no quota (0.0: what an unreadable cgroup gives, see cgroup_quota_plan_test) leaves the count EXACTLY at the
        // pre-cgroup value - the anti silent-collapse pins
        expect(cpu::plan_pool_workers(cpu_of(16, {8}, 0.0)).workers == 7, "no quota: 8c/16t stays 7");
        expect(cpu::plan_pool_workers(cpu_of(32, {16}, 0.0)).workers == 15,
               "no quota: 16c/32t stays 15 (the reserve applies to n after the host's core is dropped: 15 < kPoolReserveFrom)");
        expect(cpu::plan_pool_workers(cpu_of(40, {20}, 0.0)).workers == 18, "no quota: 20c keeps one core free (19 -> 18)");
        // an unknown core layout: the half-logical bound first, then the quota over it
        expect(cpu::plan_pool_workers(cpu_of(16, {}, 4.0)).workers == 3, "16 logical, no layout, quota 4 -> 3");
        expect(cpu::plan_pool_workers(cpu_of(256, {}, 0.0)).workers == cpu::kPoolWorkersCap, "256 logical, no layout, no quota: the cap");
        expect(cpu::plan_pool_workers(cpu_of(8, {}, 0.0)).workers == 7, "8 logical, no layout, no quota -> 7");
    }

    // warnings: only above the plan, and each says what to do
    const cpu::PoolPlan p2s = cpu::plan_pool_workers(c2s);
    expect(cpu::pool_workers_warning(0, c2s, p2s).empty(), "0 (the default) never warns");
    expect(cpu::pool_workers_warning(p2s.workers, c2s, p2s).empty(), "the plan itself never warns");
    expect(cpu::pool_workers_warning(4, c2s, p2s).empty(), "fewer than the plan never warns");
    {
        const std::string w = cpu::pool_workers_warning(256, c2s, p2s);
        expect(!w.empty(), "256 workers on 256 threads warns");
        expect(w.find("--pool-workers " + std::to_string(p2s.workers)) != std::string::npos, "the warning names the recommendation");
        expect(w.find("still runs") != std::string::npos, "the warning says it still runs");
    }
    expect(cpu::pool_workers_warning(200, c2s, p2s).find("physical cores") != std::string::npos,
           "200 workers on 128 cores: more than the physical cores");
    expect(cpu::pool_workers_warning(300, c2s, p2s).find("256 CPU threads") != std::string::npos,
           "300 workers on 256 threads: more than the CPU threads");
    expect(cpu::pool_workers_warning(30, xeon, cpu::plan_pool_workers(xeon)).find("socket") != std::string::npos,
           "30 workers on 2x20c: crosses the socket");
    expect(!cpu::pool_workers_warning(40, c64, cpu::plan_pool_workers(c64)).empty(), "40 workers on 64c is above the cap: warns");
    expect(cpu::pool_workers_warning(8, q, cpu::plan_pool_workers(q)).find("container") != std::string::npos,
           "8 workers under a 4-CPU quota: names the container limit");

    // STRATA_NUMA_SPLIT (span_packages): the default spans every socket, the other bounds stay; off = the plan above
    {
        auto x = xeon;   // 2 x 20 cores: 39 but the host's, one kept free -> 38, then the cap
        x.span_packages = true;
        line("2-socket 40c/80t, NUMA split", x);
        const cpu::PoolPlan px = cpu::plan_pool_workers(x);
        expect(px.workers == cpu::kPoolWorkersCap, "2x20c split: both sockets, then the cap");
        expect(px.cores_local == 40, "2x20c split: every socket counts as local");
        auto b = cpu_of(48, {12, 12});   // the 2 x Xeon Gold 6226 box: 23 but the host's, one kept free
        expect(cpu::plan_pool_workers(b).workers == 11, "2x12c no split: the host socket's 11 (unchanged)");
        b.span_packages = true;
        expect(cpu::plan_pool_workers(b).workers == 22, "2x12c split: 22 workers across both sockets");
        auto one = cpu_of(16, {8});
        one.span_packages = true;
        expect(cpu::plan_pool_workers(one).workers == 7, "one socket: the split changes nothing");
        // the socket warning is silenced while the split is on; the others stay
        expect(cpu::pool_workers_warning(30, x, px).empty(), "30 workers on 2x20c under the split: no socket warning");
        auto bx = cpu_of(80, {20, 20});
        bx.span_packages = true;
        const std::string w = cpu::pool_workers_warning(36, bx, cpu::plan_pool_workers(bx));
        expect(!w.empty() && w.find("socket") == std::string::npos, "36 on 2x20c under the split: the cap warning, not the socket one");
        expect(cpu::pool_workers_warning(60, bx, cpu::plan_pool_workers(bx)).find("physical cores") != std::string::npos,
               "60 on 2x20c under the split: still more than the physical cores");
    }
    // interleave_packages: round-robin over the packages (host's first), stable inside each
    {
        const std::vector<size_t> o = cpu::interleave_packages({0, 0, 0, 1, 1, 1, 1});
        const std::vector<size_t> want = {0, 3, 1, 4, 2, 5, 6};
        expect(o == want, "interleave 3+4: 0 3 1 4 2 5 6");
        expect(cpu::interleave_packages({}).empty(), "interleave of nothing");
        const std::vector<size_t> same = cpu::interleave_packages({1, 1, 1});
        expect(same == std::vector<size_t>({0, 1, 2}), "one package: the order is kept");
    }
    // a configured count under the split, on the 2 x 12-core box: the worker cores as fill_plan_fields orders them
    // (the host's socket first: its 11 cores but the host's, then the other socket's 12), taken in interleave order;
    // the host thread drains on socket 0
    {
        std::vector<int> pkg(11, 0);
        pkg.insert(pkg.end(), 12, 1);
        const std::vector<size_t> o = cpu::interleave_packages(pkg);
        auto per = [&](int n, bool interleaved, int s) {
            int c = 0;
            for (int i = 0; i < n; ++i) c += pkg[interleaved ? o[(size_t) i] : (size_t) i] == s;
            return c;
        };
        expect(per(12, true, 0) == 6 && per(12, true, 1) == 6, "--pool-workers 12 under the split: 6 + 6 workers");
        expect(cpu::numa_slices_balanced(per(12, true, 0) + 1, per(12, true, 1)), "12: 7 / 6 threads, balanced");
        expect(per(13, true, 0) == 7 && per(13, true, 1) == 6, "--pool-workers 13 under the split: 7 + 6 workers");
        expect(cpu::numa_slices_balanced(per(13, true, 0) + 1, per(13, true, 1)), "13: 8 / 6 threads, balanced");
        expect(!cpu::numa_slices_balanced(per(12, false, 0) + 1, per(12, false, 1)),
               "12 in the host-first order would be 12 / 1 threads: refused (what the interleave avoids)");
        expect(per(22, true, 0) == 11 && per(22, true, 1) == 11, "22 (the split default here): 11 + 11 workers");
    }

    // ---- --pool-cores and the start-up line (pure helpers) ----
    {
        std::vector<int> v;
        std::string err;
        expect(cpu::parse_pool_cores("0,2,4,6", v, err) && v == std::vector<int>({0, 2, 4, 6}), "list: 0,2,4,6");
        expect(cpu::parse_pool_cores("2-14:2", v, err) && v == std::vector<int>({2, 4, 6, 8, 10, 12, 14}), "list: 2-14:2");
        expect(cpu::parse_pool_cores("4-6", v, err) && v == std::vector<int>({4, 5, 6}), "list: 4-6");
        expect(cpu::parse_pool_cores(" 6 , 2 ,2, 0-1 ", v, err) && v == std::vector<int>({6, 2, 0, 1}),
               "list: spaces ok, the person's order kept, a repeated number once");
        expect(!cpu::parse_pool_cores("", v, err) && v.empty() && !err.empty(), "list: empty is an error with a message");
        expect(!cpu::parse_pool_cores("0,,2", v, err) && v.empty(), "list: an empty item");
        expect(!cpu::parse_pool_cores("0,a", v, err), "list: letters");
        expect(!cpu::parse_pool_cores("6-2", v, err), "list: a range that goes down");
        expect(!cpu::parse_pool_cores("0-8:0", v, err), "list: a step of 0");
        expect(!cpu::parse_pool_cores("-3", v, err), "list: a negative number");
        expect(!cpu::parse_pool_cores("0-99999", v, err) && v.empty(), "list: a silly range is refused with a message, not expanded");
        expect(cpu::parse_pool_cores("0-4095", v, err) && v.size() == 4096, "list: 4096 entries are fine");
        expect(cpu::format_cpu_list({2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30}) == "2,4,...,30", "format: a stride");
        expect(cpu::format_cpu_list({0, 1, 2, 3, 4}) == "0-4", "format: a run");
        expect(cpu::format_cpu_list({2, 4, 7}) == "2,4,7", "format: short and irregular lists in full");
        expect(cpu::format_cpu_list({1, 2, 4, 5, 9}) == "1,2,4,5,9", "format: irregular");
        expect(cpu::format_cpu_list({}) == "none", "format: none");

        // Windows-style numbering of 16 cores / 32 threads: core k = logical 2k and 2k+1
        std::vector<cpu::LogicalCpuInfo> win;
        for (int i = 0; i < 32; ++i) win.push_back({i, i / 2});
        std::vector<int> w;
        for (int c = 1; c < 16; ++c) w.push_back(2 * c);
        const std::string line = cpu::describe_worker_placement(w, 0, win, false);
        std::printf("  %s\n", line.c_str());
        expect(line == "CPU workers on logical processors 2,4,...,30 (15 workers, one per physical core; host on 0)",
               "the default line on 16c/32t");
        // the mistake the person worried about: workers on logical 0..7 of an adjacent-numbering SMT PC
        const std::string bad = cpu::describe_worker_placement({1, 2, 3, 4, 5, 6, 7}, 0, win, false);
        std::printf("  %s\n", bad.c_str());
        expect(bad.find("one per physical core") == std::string::npos && bad.find("carry more than one worker") != std::string::npos,
               "workers on logical 1..7 of 16c/32t are reported as sharing cores");
        expect(bad.find("shares the host's core") != std::string::npos, "... and the worker on the host's core is named");
        const std::string unk = cpu::describe_worker_placement({1, 2, 3}, 0, {}, false);
        expect(unk.find("did not say") != std::string::npos && unk.find("one per physical core") == std::string::npos,
               "unknown layout: no claim");
        expect(cpu::describe_worker_placement({2, 4}, -1, win, true).find("your --pool-cores list") != std::string::npos &&
               cpu::describe_worker_placement({2, 4}, -1, win, true).find("host not pinned") != std::string::npos,
               "a given list and an unpinned host are said");

        // check_pool_cores: drop what cannot be used, warn about siblings and the host's processor, never refuse
        cpu::PoolCoresCheck c = cpu::check_pool_cores({2, 4, 6, 8}, win, 0);
        expect(c.cpus == std::vector<int>({2, 4, 6, 8}) && c.warnings.empty(), "check: one per core, no warning");
        c = cpu::check_pool_cores({2, 3, 6}, win, 0);
        expect(c.cpus == std::vector<int>({2, 3, 6}) && c.warnings.size() == 1 && c.warnings[0].find("two hardware threads") != std::string::npos,
               "check: SMT siblings are kept with one warning");
        c = cpu::check_pool_cores({0, 2}, win, 0);
        expect(c.cpus == std::vector<int>({0, 2}) && c.warnings.size() == 1 && c.warnings[0].find("host thread's") != std::string::npos,
               "check: the host's processor is kept with a warning");
        c = cpu::check_pool_cores({1, 2}, win, 0);
        expect(c.cpus == std::vector<int>({1, 2}) && c.warnings.size() == 1 && c.warnings[0].find("shares a core with the host") != std::string::npos,
               "check: the host's SMT sibling is kept with a warning");
        c = cpu::check_pool_cores({2, 40, 99}, win, 0);
        expect(c.cpus == std::vector<int>({2}) && c.warnings.size() == 1 && c.warnings[0].find("40,99") != std::string::npos,
               "check: processors this process may not use are left out and named");
        c = cpu::check_pool_cores({40}, win, 0);
        expect(c.cpus.empty() && c.warnings.size() == 1, "check: nothing usable");
        c = cpu::check_pool_cores({2, 3}, {{2, -1}, {3, -1}}, 0);
        expect(c.cpus.size() == 2 && c.warnings.empty(), "check: an unknown layout cannot tell siblings: no warning");
    }

    // ---- Unified hybrid core ordering & dynamic/static worker planning ----
    {
        auto contains = [](const std::vector<int>& v, int x) {
            return std::find(v.begin(), v.end(), x) != v.end();
        };

        // Linux-style 6P+8E (i9-13900H): P-cores 0..5 with SMT (0,1)..(10,11), cap 1024; E-cores 12..19, cap 600
        std::vector<cpu::HybridCoreDesc> linux_6p8e;
        for (int p = 0; p < 6; ++p) linux_6p8e.push_back({{2 * p, 2 * p + 1}, 1024, false, false});
        for (int e = 0; e < 8; ++e) linux_6p8e.push_back({{12 + e}, 600, true, false});

        {
            const auto r_all = cpu::order_hybrid_cores(linux_6p8e, true, cpu::PoolAffinity::All);
            expect(r_all.host_core == 0 && r_all.host_sibling == 1, "Linux 6P+8E All: host 0, sibling 1");
            expect(!contains(r_all.worker_cores, 0) && !contains(r_all.worker_cores, 1),
                   "Linux 6P+8E All: host and host_sibling excluded");
            expect(r_all.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19}),
                   "Linux 6P+8E All: 5 non-host P primaries then 8 E primaries");
        }
        {
            const auto r_auto = cpu::order_hybrid_cores(linux_6p8e, true, cpu::PoolAffinity::Auto);
            expect(r_auto.host_core == 0 && r_auto.host_sibling == 1, "Linux 6P+8E Auto: host 0, sibling 1");
            expect(!contains(r_auto.worker_cores, 0) && !contains(r_auto.worker_cores, 1),
                   "Linux 6P+8E Auto: host and host_sibling excluded");
            expect(r_auto.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 3, 5, 7, 9, 11}),
                   "Linux 6P+8E Auto: non-host P primaries, then E primaries, then non-host P SMT siblings");
        }
        {
            const auto r_p = cpu::order_hybrid_cores(linux_6p8e, true, cpu::PoolAffinity::PCores);
            expect(r_p.host_core == 0 && r_p.host_sibling == 1, "Linux 6P+8E PCores: host 0, sibling 1");
            expect(!contains(r_p.worker_cores, 0) && !contains(r_p.worker_cores, 1),
                   "Linux 6P+8E PCores: host and host_sibling excluded");
            expect(r_p.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 3, 5, 7, 9, 11}),
                   "Linux 6P+8E PCores: non-host P primaries then non-host P SMT siblings, no E-cores");
        }
        {
            const auto r_noskip = cpu::order_hybrid_cores(linux_6p8e, false, cpu::PoolAffinity::Auto);
            expect(r_noskip.host_core == -1 && r_noskip.host_sibling == -1, "skip_first=false: no host reserved");
            expect(r_noskip.worker_cores.size() == 20 && r_noskip.worker_cores[0] == 0 && r_noskip.worker_cores[14] == 1,
                   "skip_first=false Auto: all 6 P primaries, 8 E primaries, 6 P SMT siblings");
        }

        // Windows-style 6P+8E+2LP-E (EfficiencyClass 2=P, 1=E, 0=LP-E) with LP-E listed BEFORE standard E-cores
        std::vector<cpu::HybridCoreDesc> win_6p8e2lp;
        for (int p = 0; p < 6; ++p) win_6p8e2lp.push_back({{2 * p, 2 * p + 1}, 2, false, false});
        // Put LP-E cores (20, 21) ahead of standard E-cores (12..19) to verify descending efficiency / LP-E sorting
        win_6p8e2lp.push_back({{20}, 0, true, true});
        win_6p8e2lp.push_back({{21}, 0, true, true});
        for (int e = 0; e < 8; ++e) win_6p8e2lp.push_back({{12 + e}, 1, true, false});

        for (cpu::PoolAffinity aff : {cpu::PoolAffinity::All, cpu::PoolAffinity::Auto, cpu::PoolAffinity::PCores}) {
            const auto r = cpu::order_hybrid_cores(win_6p8e2lp, true, aff);
            expect(r.host_core == 0 && r.host_sibling == 1, "Windows 6P+8E+2LP-E: host 0, sibling 1");
            expect(!contains(r.worker_cores, 0) && !contains(r.worker_cores, 1),
                   "Windows 6P+8E+2LP-E: host and host_sibling excluded across all affinity modes");
        }
        {
            const auto r_auto = cpu::order_hybrid_cores(win_6p8e2lp, true, cpu::PoolAffinity::Auto);
            expect(r_auto.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 3, 5, 7, 9, 11}),
                   "Windows 6P+8E+2LP-E Auto: P primaries -> standard E -> LP-E -> non-host P SMT siblings");
            const auto r_all = cpu::order_hybrid_cores(win_6p8e2lp, true, cpu::PoolAffinity::All);
            expect(r_all.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}),
                   "Windows 6P+8E+2LP-E All: P primaries -> standard E -> LP-E");
            const auto r_p = cpu::order_hybrid_cores(win_6p8e2lp, true, cpu::PoolAffinity::PCores);
            expect(r_p.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 3, 5, 7, 9, 11}),
                   "Windows 6P+8E+2LP-E PCores: only non-host P primaries and siblings");
        }

        // Linux LP-E detection helper (pmu_lowpower list and capacity fallback)
        {
            const std::vector<int> lp = {14, 15};
            expect(cpu::hybrid_cpu_is_lowpower(14, 312, 774, lp), "LP-E 14 detected via pmu_lowpower");
            expect(!cpu::hybrid_cpu_is_lowpower(6, 774, 774, lp), "standard E 6 is not LP-E");
            expect(cpu::hybrid_cpu_is_lowpower(14, 312, 774, {}), "LP-E 14 detected via capacity fallback");
            expect(!cpu::hybrid_cpu_is_lowpower(12, 600, 600, {}), "uniform E-cores have no LP-E");
        }

        // Windows LP-E detection helper (three-tier efficiency classes and two-tier L3-less fallback)
        {
            expect(cpu::windows_hybrid_core_is_lowpower(0, 0, 1, false, false),
                   "Windows 3-tier: LP-E (eff 0 < max_e_eff 1) is lowpower");
            expect(!cpu::windows_hybrid_core_is_lowpower(1, 0, 1, false, false),
                   "Windows 3-tier: standard E (eff 1 == max_e_eff 1) is not lowpower");
            expect(cpu::windows_hybrid_core_is_lowpower(0, 0, 0, true, false),
                   "Windows 2-tier P+LP-E: E-core without L3 while P-cores have L3 is lowpower");
            expect(!cpu::windows_hybrid_core_is_lowpower(0, 0, 0, true, true),
                   "Windows 2-tier P+E: E-core with L3 is not lowpower");
            expect(!cpu::windows_hybrid_core_is_lowpower(0, 0, 0, false, false),
                   "Windows 2-tier VM/no-L3: missing P-core L3 never misclassifies E-cores as lowpower");
        }

        // Dynamic vs static E-core planning under PoolAffinity::All
        {
            auto h68 = cpu_of(20, {14});
            h68.p_cores = 6;
            h68.e_cores = 8;
            h68.lp_e_cores = 0;
            h68.affinity = cpu::PoolAffinity::All;
            h68.dynamic_dep = true;
            const auto p_dyn = cpu::plan_pool_workers(h68);
            expect(p_dyn.workers == 13 && p_dyn.limit[0] != '\0', "6P+8E dynamic_dep=true -> 13 workers");

            h68.dynamic_dep = false;
            const auto p_stat = cpu::plan_pool_workers(h68);
            expect(p_stat.workers == 9 && p_stat.limit[0] != '\0', "6P+8E dynamic_dep=false -> 9 workers (e_cores / 2)");

            auto h255 = cpu_of(16, {16});
            h255.p_cores = 6;
            h255.e_cores = 10;
            h255.lp_e_cores = 2;
            h255.affinity = cpu::PoolAffinity::All;
            h255.dynamic_dep = true;
            const auto p255_dyn = cpu::plan_pool_workers(h255);
            expect(p255_dyn.workers == 13 && p255_dyn.limit[0] != '\0',
                   "6P+8E+2LP-E dynamic_dep=true -> 13 non-LP-E workers");

            h255.dynamic_dep = false;
            const auto p255_stat = cpu::plan_pool_workers(h255);
            expect(p255_stat.workers == 10 && p255_stat.limit[0] != '\0',
                   "6P+8E+2LP-E dynamic_dep=false -> 10 workers (e_cores / 2)");

            // 4P+4LP-E (e.g. Lunar Lake): e_cores <= p_cores, all E-cores are LP-E -> 3 workers in both modes
            auto h44 = cpu_of(8, {8});
            h44.p_cores = 4;
            h44.e_cores = 4;
            h44.lp_e_cores = 4;
            h44.affinity = cpu::PoolAffinity::All;
            for (bool dyn : {false, true}) {
                h44.dynamic_dep = dyn;
                const auto p44 = cpu::plan_pool_workers(h44);
                expect(p44.workers == 3 && std::string(p44.limit) == "the performance and non-LP efficiency cores",
                       "4P+4LP-E -> 3 non-LP workers");
            }

            // 6P+4E+2LP-E: e_cores <= p_cores -> 9 workers (5 P + 4 E, excluding 2 LP-E)
            auto h642 = cpu_of(12, {12});
            h642.p_cores = 6;
            h642.e_cores = 6;
            h642.lp_e_cores = 2;
            h642.affinity = cpu::PoolAffinity::All;
            for (bool dyn : {false, true}) {
                h642.dynamic_dep = dyn;
                const auto p642 = cpu::plan_pool_workers(h642);
                expect(p642.workers == 9 && std::string(p642.limit) == "the performance and non-LP efficiency cores",
                       "6P+4E+2LP-E -> 9 non-LP workers");
            }

            // 2P+2E+4LP-E: e_cores > p_cores and e_cores / 2 (3) > usable_e (2) -> 3 workers in both modes
            auto h224 = cpu_of(8, {8});
            h224.p_cores = 2;
            h224.e_cores = 6;
            h224.lp_e_cores = 4;
            h224.affinity = cpu::PoolAffinity::All;
            h224.dynamic_dep = false;
            const auto p224_stat = cpu::plan_pool_workers(h224);
            expect(p224_stat.workers == 3 &&
                       std::string(p224_stat.limit) == "the performance and non-LP efficiency cores",
                   "2P+2E+4LP-E dynamic_dep=false -> 3 non-LP workers");
            h224.dynamic_dep = true;
            const auto p224_dyn = cpu::plan_pool_workers(h224);
            expect(p224_dyn.workers == 3 &&
                       std::string(p224_dyn.limit) == "the performance and non-LP efficiency cores (STRATA_POOL_HYBRID_WORKERS=1)",
                   "2P+2E+4LP-E dynamic_dep=true -> 3 non-LP workers");

            // Edge cases: 1P + all LP-E floors at 1 worker; malformed lp_e_cores > e_cores clamps safely
            auto h14 = cpu_of(5, {5});
            h14.p_cores = 1;
            h14.e_cores = 4;
            h14.lp_e_cores = 4;
            expect(cpu::plan_pool_workers(h14).workers == 1, "1P+4LP-E -> 1 worker (never 0)");
            auto hbad = cpu_of(8, {8});
            hbad.p_cores = 4;
            hbad.e_cores = 4;
            hbad.lp_e_cores = 99;
            expect(cpu::plan_pool_workers(hbad).workers == 3, "malformed lp_e_cores > e_cores clamps safely to 3");
        }

        // Hybrid All / Auto / PCores: cpu_quota, kPoolReserve, kPoolWorkersCap, and non-empty limit
        {
            for (cpu::PoolAffinity aff : {cpu::PoolAffinity::All, cpu::PoolAffinity::Auto, cpu::PoolAffinity::PCores}) {
                auto h = cpu_of(20, {14});
                h.p_cores = 6;
                h.e_cores = 8;
                h.affinity = aff;
                h.dynamic_dep = true;
                const auto base = cpu::plan_pool_workers(h);
                expect(base.limit[0] != '\0', "hybrid plan sets non-empty limit");
                if (aff == cpu::PoolAffinity::All) expect(base.workers == 13, "6P+8E All dynamic -> 13");
                else expect(base.workers == 5, "6P+8E Auto/PCores -> p_cores - 1 = 5");

                h.cpu_quota = 4.0;
                const auto clamped = cpu::plan_pool_workers(h);
                expect(clamped.workers == 3, "hybrid quota 4.0 -> 3 workers in all affinity modes");
                expect(std::string(clamped.limit) == "the container's CPU quota",
                       "hybrid quota names the container's CPU quota");
            }

            // Large hypothetical hybrid CPU: the reserve comes first (as in the default plan), so Auto keeps p_cores - 1;
            // kPoolWorkersCap applies to Auto and PCores too
            auto big = cpu_of(64, {48});
            big.p_cores = 20;
            big.e_cores = 28;
            big.affinity = cpu::PoolAffinity::Auto;
            const auto big_auto = cpu::plan_pool_workers(big);
            expect(big_auto.workers == 19 && big_auto.limit[0] != '\0',
                   "20P+28E Auto: p_cores - 1 = 19, as before the planner took --pool-affinity auto");

            auto huge = cpu_of(128, {80});
            huge.p_cores = 48;
            huge.e_cores = 32;
            huge.affinity = cpu::PoolAffinity::PCores;
            const auto huge_p = cpu::plan_pool_workers(huge);
            expect(huge_p.workers == cpu::kPoolWorkersCap && std::string(huge_p.limit) == "the measured cap",
                   "48P+32E PCores: clamped by kPoolWorkersCap");
        }
    }

    // ---- The opt-in that allows the larger hybrid count: STRATA_POOL_HYBRID_WORKERS=1 and STRATA_POOL_STATIC=0, both
    //      written out, STRATA_POOL_DEP on.  STRATA_POOL_STATIC=0 alone (the 8 GB profile's scheduling choice) is not it. ----
    {
        // STRATA_POOL_HYBRID_WORKERS=1 with the dynamic scheduling conditions
        const char* H = "1";
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, nullptr, H), "opt-in: hybrid=1, STATIC unset -> off");
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "", H), "opt-in: hybrid=1, STRATA_POOL_STATIC empty -> off");
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "abc", H), "opt-in: hybrid=1, STRATA_POOL_STATIC unparseable -> off");
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "0abc", H), "opt-in: hybrid=1, STRATA_POOL_STATIC '0abc' -> off");
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "0 ", H), "opt-in: hybrid=1, STRATA_POOL_STATIC '0 ' -> off");
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "1", H), "opt-in: hybrid=1, STRATA_POOL_STATIC=1 -> off");
        expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "2", H), "opt-in: hybrid=1, STRATA_POOL_STATIC=2 -> off");
        expect(cpu::pool_dynamic_dep_opt_in(nullptr, "0", H), "opt-in: hybrid=1, STATIC=0, STRATA_POOL_DEP unset -> on");
        expect(cpu::pool_dynamic_dep_opt_in(nullptr, "00", H), "opt-in: hybrid=1, STRATA_POOL_STATIC=00 -> on");
        expect(cpu::pool_dynamic_dep_opt_in("1", "0", H), "opt-in: hybrid=1, STATIC=0, STRATA_POOL_DEP=1 -> on");
        expect(cpu::pool_dynamic_dep_opt_in("", "0", H), "opt-in: hybrid=1, STATIC=0, STRATA_POOL_DEP empty -> on");
        expect(!cpu::pool_dynamic_dep_opt_in("0", "0", H), "opt-in: hybrid=1, STATIC=0, STRATA_POOL_DEP=0 -> off");
        expect(!cpu::pool_dynamic_dep_opt_in("0", nullptr, H), "opt-in: hybrid=1, STRATA_POOL_DEP=0, STATIC unset -> off");
        // the dynamic scheduling conditions without STRATA_POOL_HYBRID_WORKERS=1: never on
        for (const char* h : {(const char*) nullptr, "", "0", "2", "-1", "abc", "1x", "1 ", "true", "yes", "on"}) {
            expect(!cpu::pool_dynamic_dep_opt_in(nullptr, "0", h), "opt-in: STATIC=0 without STRATA_POOL_HYBRID_WORKERS=1 -> off");
            expect(!cpu::pool_dynamic_dep_opt_in("1", "0", h), "opt-in: STATIC=0, DEP=1 without STRATA_POOL_HYBRID_WORKERS=1 -> off");
            expect(!cpu::pool_dynamic_dep_opt_in(nullptr, nullptr, h), "opt-in: nothing but an invalid hybrid value -> off");
        }
        expect(cpu::pool_dynamic_dep_opt_in(nullptr, "0", "01"), "opt-in: STRATA_POOL_HYBRID_WORKERS=01 (a whole 1) -> on");
        expect(cpu::pool_env_is_int("0", 0) && cpu::pool_env_is_int("1", 1) && !cpu::pool_env_is_int("", 0) &&
                   !cpu::pool_env_is_int(nullptr, 0) && !cpu::pool_env_is_int("1.0", 1),
               "pool_env_is_int: whole integers only");
    }

    // ---- The default plan is the plan before the hybrid planner work, on every shape (affinity All, no opt-in) ----
    {
        // a copy of plan_pool_workers as it was before (main 73dd2dc95): the default must not move
        auto before = [](const cpu::PoolPlanInput& in) {
            cpu::PoolPlan p;
            int cores = 0;
            for (int c : in.cores_per_package) cores += std::max(0, c);
            int local = in.cores_per_package.empty() ? 0 : std::max(0, in.cores_per_package.front());
            p.packages = std::max<int>(1, (int) in.cores_per_package.size());
            p.topology_known = !in.cores_per_package.empty() && cores > 0;
            if (!p.topology_known) {
                cores = in.logical >= 16 ? in.logical / 2 : in.logical;
                local = cores;
                p.packages = 1;
            }
            const bool span = in.span_packages && p.topology_known && p.packages > 1;
            if (span) local = cores;
            p.cores = cores;
            p.cores_local = local;
            p.limit = "every physical core but the host's";
            int n = std::max(1, local - 1);
            if (!p.topology_known) p.limit = "half the logical processors (the OS gave no core layout)";
            else if (span) p.limit = "every CPU socket (STRATA_NUMA_SPLIT)";
            else if (p.packages > 1) p.limit = "the host's CPU socket";
            if (n >= cpu::kPoolReserveFrom) {
                n -= cpu::kPoolReserve;
                if (p.topology_known && p.packages == 1) p.limit = "physical cores, one kept free";
            }
            if (in.p_cores > 0 && in.e_cores > in.p_cores) {
                const int h = std::max(1, in.p_cores - 1 + in.e_cores / 2);
                if (h < n) {
                    n = h;
                    p.limit = "the performance cores and half of the efficiency cores";
                }
            }
            if (in.cpu_quota > 0.0) {
                const int q = std::max(1, (int) in.cpu_quota - 1);
                if (q < n) {
                    n = q;
                    p.limit = "the container's CPU quota";
                }
            }
            if (n > cpu::kPoolWorkersCap) {
                n = cpu::kPoolWorkersCap;
                p.limit = "the measured cap";
            }
            p.workers = std::max(1, n);
            return p;
        };
        int checked = 0, differ = 0, lp_checked = 0, lp_exceed = 0;
        for (int pc = 0; pc <= 24; ++pc)
            for (int ec = 0; ec <= 40; ec += (ec < 20 ? 1 : 4))
                for (int lp = 0; lp <= 2; lp += 2)
                    for (double quota : {0.0, 6.0, 13.6})
                        for (int pkgs = 1; pkgs <= 2; ++pkgs)
                            for (bool span : {false, true}) {
                                if (lp > ec) continue;
                                const int per = std::max(1, pc + ec);
                                auto in = cpu_of(2 * per * pkgs, std::vector<int>((size_t) pkgs, per), quota);
                                in.p_cores = pc > 0 && ec > 0 ? pc : 0;
                                in.e_cores = pc > 0 && ec > 0 ? ec : 0;
                                in.lp_e_cores = pc > 0 && ec > 0 ? lp : 0;
                                in.span_packages = span;
                                in.affinity = cpu::PoolAffinity::All;
                                in.dynamic_dep = false;
                                const cpu::PoolPlan a = cpu::plan_pool_workers(in), b = before(in);
                                if (in.lp_e_cores == 0) {
                                    ++checked;
                                    if (a.workers != b.workers || std::string(a.limit) != b.limit) ++differ;
                                } else {
                                    ++lp_checked;
                                    const int non_lp = std::max(1, pc - 1 + (ec - lp));
                                    if (a.workers > non_lp) ++lp_exceed;
                                }
                            }
        std::printf("  default plan against the plan before (lp_e_cores == 0): %d shapes, %d differ; lp_e_cores > 0: %d shapes, %d exceed\n",
                    checked, differ, lp_checked, lp_exceed);
        expect(differ == 0, "default plan (All, no opt-in, lp_e_cores == 0): the same count and limit as before on every shape");
        expect(lp_exceed == 0, "default plan (All, no opt-in, lp_e_cores > 0): workers <= max(1, p_cores - 1 + (e_cores - lp_e_cores))");

        // the counts named in the review, without the opt-in
        struct Shape { const char* name; int p, e, lp, workers; };
        for (const Shape& sh : {Shape{"6P+8E", 6, 8, 0, 9}, Shape{"8P+12E", 8, 12, 0, 13}, Shape{"8P+16E", 8, 16, 0, 15},
                                Shape{"4P+8E", 4, 8, 0, 7}, Shape{"6P+8E+2LP-E", 6, 10, 2, 10}}) {
            auto in = cpu_of(2 * (sh.p + sh.e), {sh.p + sh.e});
            in.p_cores = sh.p;
            in.e_cores = sh.e;
            in.lp_e_cores = sh.lp;
            const int got = cpu::plan_pool_workers(in).workers;
            if (got != sh.workers) std::fprintf(stderr, "  %s: %d workers, want %d\n", sh.name, got, sh.workers);
            expect(got == sh.workers, "hybrid default count unchanged (6P+8E 9, 8P+12E 13, 8P+16E 15, 4P+8E 7, 6P+8E+2LP-E 10)");
        }
        // with the opt-in: every non-LP-E core but the host's (then the reserve on 16+): 13, 19, 22, 11, 13
        for (const Shape& sh : {Shape{"6P+8E", 6, 8, 0, 13}, Shape{"8P+12E", 8, 12, 0, 18}, Shape{"8P+16E", 8, 16, 0, 22},
                                Shape{"4P+8E", 4, 8, 0, 11}, Shape{"6P+8E+2LP-E", 6, 10, 2, 13}}) {
            auto in = cpu_of(2 * (sh.p + sh.e), {sh.p + sh.e});
            in.p_cores = sh.p;
            in.e_cores = sh.e;
            in.lp_e_cores = sh.lp;
            in.dynamic_dep = true;
            const int got = cpu::plan_pool_workers(in).workers;
            if (got != sh.workers) std::fprintf(stderr, "  %s opt-in: %d workers, want %d\n", sh.name, got, sh.workers);
            expect(got == sh.workers, "hybrid opt-in count (STRATA_POOL_HYBRID_WORKERS=1, STRATA_POOL_STATIC=0)");
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "pool_plan_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("pool_plan_test: OK\n");
    return 0;
}
