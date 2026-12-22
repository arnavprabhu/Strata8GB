#include "strata/core/conversation_memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "strata/platform/commit.hpp"
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#if defined(__linux__)
#include <unistd.h>   // sysconf(_SC_PAGESIZE): cma_total_bytes
#endif

namespace strata::core {

namespace fs = std::filesystem;

CacheCredit cache_credit_from_stat(const std::string& stat, uint64_t current, bool v1) {
    const char* inactive_key = v1 ? "total_inactive_file" : "inactive_file";
    const char* active_key = v1 ? "total_active_file" : "active_file";
    const char* dirty_key = v1 ? "total_dirty" : "file_dirty";
    const char* writeback_key = v1 ? "total_writeback" : "file_writeback";
    std::optional<uint64_t> inactive, active;
    bool active_bad = false;
    uint64_t dirty = 0, writeback = 0;
    std::istringstream in(stat);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key, value, extra;
        if (!(fields >> key >> value) || (fields >> extra)) continue;
        uint64_t* target = key == dirty_key ? &dirty : key == writeback_key ? &writeback : nullptr;
        uint64_t n = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
        const bool ok = parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
        if (key == inactive_key) { if (!ok || inactive) return {}; inactive = n; }
        else if (key == active_key) { if (!ok || active) active_bad = true; else active = n; }
        else if (target != nullptr) { if (!ok) return {}; *target = n; }
    }
    if (!inactive) return {};
    auto clean = [&](uint64_t cached) {
        uint64_t credit = std::min(cached, current);
        credit = dirty >= credit ? 0 : credit - dirty;
        credit = writeback >= credit ? 0 : credit - writeback;
        return credit;
    };
    CacheCredit c;
    c.inactive = clean(*inactive);
    // an active_file that is missing or cannot be read adds nothing: the lists figure is then the inactive one
    const uint64_t both = active && !active_bad ? (*active > UINT64_MAX - *inactive ? UINT64_MAX : *inactive + *active) : *inactive;
    c.lists = clean(both);
    return c;
}

bool mem_credit_inactive_only(const char* env_value) {
    return env_value != nullptr && env_value[0] == '1';
}

uint64_t cache_credit_for_limit(const CacheCredit& credit, uint64_t limit, std::optional<uint64_t> mem_total, bool inactive_only,
                                std::optional<uint64_t> own_mapped) {
    if (inactive_only || !mem_total || limit >= *mem_total || !own_mapped) return credit.inactive;
    return credit.lists > *own_mapped ? credit.lists - *own_mapped : 0;
}

ArenaCgroupRoom arena_cgroup_room(uint64_t limit, uint64_t current, const std::string& stat_text, std::optional<uint64_t> mem_total,
                                  bool inactive_only) {
    ArenaCgroupRoom r;
    if (!inactive_only && (!mem_total || limit >= *mem_total)) return r;
    r.applies = true;
    const CacheCredit c = cache_credit_from_stat(stat_text, current, false);
    uint64_t credit = inactive_only ? c.inactive : c.lists;   // <= current
    credit -= std::min(credit / 2, limit / 64);
    r.credit = credit;
    const uint64_t used = current - credit;
    r.room = used < limit ? limit - used : 0;
    return r;
}

ArenaCgroupRoom arena_cgroup_room_v1(uint64_t limit, uint64_t usage, const std::string& stat_text, bool inactive_only) {
    ArenaCgroupRoom r;
    r.applies = true;
    const CacheCredit c = cache_credit_from_stat(stat_text, usage, true);
    uint64_t credit = inactive_only ? c.inactive : c.lists;   // <= usage
    credit -= std::min(credit / 2, limit / 64);
    r.credit = credit;
    const uint64_t used = usage - credit;
    r.room = used < limit ? limit - used : 0;
    return r;
}

namespace {
std::atomic<uint64_t> g_locked_own_file_bytes{0};
}

void set_locked_own_file_bytes(uint64_t bytes) { g_locked_own_file_bytes.store(bytes, std::memory_order_relaxed); }
uint64_t locked_own_file_bytes() { return g_locked_own_file_bytes.load(std::memory_order_relaxed); }

std::optional<uint64_t> own_evictable_mapped_bytes(const std::string& status_text, uint64_t locked_file_bytes) {
    std::istringstream in(status_text);
    std::string line;
    std::optional<uint64_t> rss;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || key != "RssFile:") continue;
        if (rss || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || kb > UINT64_MAX / 1024) return {};
        rss = kb * 1024;
    }
    if (!rss) return {};
    return *rss > locked_file_bytes ? *rss - locked_file_bytes : 0;
}

namespace {

std::atomic<uint64_t> g_memory_limit_bytes{0};

// "<key> <n> kB", exactly once, nothing else on the line; the value in bytes.  Anything else is unknown.
std::optional<uint64_t> meminfo_kb_bytes(std::istream& meminfo, const char* wanted) {
    std::optional<uint64_t> result;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || key != wanted) continue;
        if (result || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            kb > std::numeric_limits<uint64_t>::max() / 1024) return {};
        result = kb * 1024;
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    return result;
}

// One cgroup control file: absent (no such file), a number, "max", or unusable (unreadable, empty, not a number).
struct Value {
    enum Kind { absent, bad, max, number } kind = absent;
    uint64_t n = 0;
};

Value read_value(const fs::path& path) {
    std::error_code ec;
    const bool there = fs::exists(path, ec);
    if (ec) return {Value::bad, 0};
    if (!there) return {};
    std::ifstream file(path);
    if (!file) return {Value::bad, 0};
    char buf[64];
    file.read(buf, sizeof buf);
    if (file.bad()) return {Value::bad, 0};
    size_t len = (size_t) file.gcount();
    if (len == sizeof buf) return {Value::bad, 0};
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ' || buf[len - 1] == '\t')) --len;
    if (len == 0) return {Value::bad, 0};
    if (len == 3 && std::string(buf, 3) == "max") return {Value::max, 0};
    Value v{Value::number, 0};
    const auto parsed = std::from_chars(buf, buf + len, v.n);
    if (parsed.ec != std::errc{} || parsed.ptr != buf + len) return {Value::bad, 0};
    return v;
}

// The reclaimable file cache of one group, from its memory.stat, in the two forms the guard uses
// (cache_credit_from_stat in the header has the rules).  A memory.stat that is missing gives no credit - not an
// unknown sample.
CacheCredit reclaimable_cache(const fs::path& dir, uint64_t current, bool v1) {
    std::ifstream stat(dir / "memory.stat");
    if (!stat) return {};
    std::ostringstream text;
    text << stat.rdbuf();
    return cache_credit_from_stat(text.str(), current, v1);
}

// What the cgroup files say: every finite limit with the usage charged against it (and the cache credits of that
// group), and the usage and credit of the topmost visible group (the root of this namespace - what a container's own
// limit is measured over).
struct CgroupScan {
    struct Limit { uint64_t limit, current; CacheCredit credit; bool hard = true; };
    std::vector<Limit> limits;
    std::optional<uint64_t> root_current;
    uint64_t root_credit = 0;
    bool any_files = false;
};

// `dirs` runs from the top visible group down to the process's own.  False when a file that is there cannot be used.
bool scan_levels(const std::vector<fs::path>& dirs, const char* const* limit_names, size_t n_limits,
                 const char* current_name, bool v1, CgroupScan& out) {
    for (size_t i = 0; i < dirs.size(); ++i) {
        const Value current = read_value(dirs[i] / current_name);
        std::vector<Value> limits;
        for (size_t k = 0; k < n_limits; ++k) limits.push_back(read_value(dirs[i] / limit_names[k]));
        bool unusable = current.kind == Value::bad || current.kind == Value::max;
        bool finite_limit = false;
        for (const Value& v : limits) {
            unusable = unusable || v.kind == Value::bad;
            finite_limit = finite_limit || v.kind == Value::number;
        }
        if (unusable) return false;
        if (current.kind == Value::absent) {
            if (finite_limit) return false;   // a limit with no usage beside it: the room cannot be told
            continue;                          // no memory controller at this level (e.g. the host's root group)
        }
        out.any_files = true;
        const CacheCredit credit = reclaimable_cache(dirs[i], current.n, v1);
        if (i == 0) { out.root_current = current.n; out.root_credit = credit.inactive; }
        for (size_t k = 0; k < limits.size(); ++k) {
            const Value& v = limits[k];
            if (v.kind != Value::number) continue;
            if (v1 && v.n >= (1ull << 62)) continue;   // v1's "unlimited" is a number near 2^63
            const bool is_hard = v1 || k == 0;          // v2 index 0 is memory.max; index 1 is memory.high (soft)
            out.limits.push_back({v.n, current.n, credit, is_hard});
        }
    }
    return true;
}

// "/a/b/c" -> root, root/a, root/a/b, root/a/b/c, cut at the first one that is not a directory here: a container
// without its own cgroup namespace sees its group's host path in /proc/self/cgroup, but only its own subtree under
// the mount, so the deepest one that exists (at worst the mount itself) is the nearest group we can read.
bool group_dirs(const fs::path& root, const std::string& group, std::vector<fs::path>& dirs) {
    dirs.clear();
    std::vector<std::string> names;
    std::istringstream parts(group);
    for (std::string part; std::getline(parts, part, '/');) {
        if (part.empty()) continue;
        if (part == "." || part == "..") return false;   // never walk out of the mount, nor trust a path that tries
        names.push_back(part);
    }
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return true;   // nothing mounted: no cgroup terms
    dirs.push_back(root);
    fs::path at = root;
    for (const std::string& part : names) {
        at /= part;
        if (!fs::is_directory(at, ec)) break;
        dirs.push_back(at);
    }
    return true;
}

bool scan_cgroups(const MemoryProbePaths& paths, CgroupScan& out) {
    std::optional<std::string> v2_group, v1_group;
    std::ifstream groups(paths.self_cgroup);
    if (!groups) {
        v2_group = "/";   // no /proc/self/cgroup: the mount's own top group is still readable
    } else {
        std::string line;
        while (std::getline(groups, line)) {
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1), group = line.substr(c2 + 1);
            if (line.compare(0, c1, "0") == 0 && controllers.empty()) { v2_group = group; continue; }
            std::istringstream names(controllers);
            for (std::string name; std::getline(names, name, ',');)
                if (name == "memory") v1_group = group;
        }
    }
    std::vector<fs::path> dirs;
    if (v2_group) {
        if (!group_dirs(paths.cgroup_root, *v2_group, dirs)) return false;
        static const char* const names[] = {"memory.max", "memory.high"};
        if (!scan_levels(dirs, names, 2, "memory.current", false, out)) return false;
    }
    if (!out.any_files && v1_group) {   // cgroup v1: the memory controller's own tree
        if (!group_dirs(fs::path(paths.cgroup_root) / "memory", *v1_group, dirs)) return false;
        static const char* const names[] = {"memory.limit_in_bytes"};
        if (!scan_levels(dirs, names, 1, "memory.usage_in_bytes", true, out)) return false;
    }
    return true;
}

struct StartupCgroupStat {
    uint64_t current = 0;
    uint64_t inactive_file = 0;
    uint64_t file_dirty = 0;
    uint64_t file_writeback = 0;
    uint64_t file = 0;
    bool valid = false;
};

bool read_startup_cgroup_stat(const fs::path& path, uint64_t current, StartupCgroupStat& stat, std::string& raw_text) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;
    std::ostringstream buf;
    buf << input.rdbuf();
    raw_text = buf.str();

    std::istringstream text(raw_text);
    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    std::string line;
    while (std::getline(text, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;
        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        } else if (key == "file") {
            if (file) return false;
            file = true;
            stat.file = value;
        }
    }
    if (!text.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}

bool startup_cgroup_fallback_room(uint64_t limit, const StartupCgroupStat& stat, uint64_t& bytes, uint64_t& credit_out) {
    bytes = 0;
    credit_out = 0;
    if (!stat.valid) return false;
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);
    credit_out = reclaimable;
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

bool apply_explicit_limit(HostMemoryReading& r, std::optional<uint64_t> available, std::optional<uint64_t> total,
                          std::optional<uint64_t> root_current, uint64_t root_credit, uint64_t explicit_limit) {
    if (explicit_limit == 0) return true;
    uint64_t used = 0, credit = 0;
    if (root_current) { used = *root_current; credit = root_credit; }
    else if (total && available && *total >= *available) used = *total - *available;
    else { r.why = "cannot determine memory usage for --memory-limit-mib"; return false; }
    const uint64_t net = used - credit;
    const uint64_t room = explicit_limit > net ? explicit_limit - net : 0;
    if (room <= r.available) {   // a tie goes to the operator's number: it is the one that names the real cap
        r.available = room;
        r.source = MemorySource::flag;
        r.limit = explicit_limit;
        r.current = used;
        r.credit = credit;
    }
    r.cgroup_limit = std::min(r.cgroup_limit, explicit_limit);
    return true;
}

bool combine(std::optional<uint64_t> available, std::optional<uint64_t> total,
             const CgroupScan& cg, uint64_t explicit_limit, bool inactive_only,
             std::optional<uint64_t> own_mapped, HostMemoryReading& r,
             uint64_t commit = ~uint64_t{0}) {
    r = HostMemoryReading{};
    r.commit = commit;
    if (!available) { r.why = "MemAvailable is not in /proc/meminfo"; return false; }
    r.mem_available = *available;
    r.available = *available;
    r.source = MemorySource::meminfo;
    r.limit = total.value_or(0);
    r.current = total && *total >= *available ? *total - *available : 0;
    for (const CgroupScan::Limit& l : cg.limits) {
        if (l.hard) r.cgroup_limit = std::min(r.cgroup_limit, l.limit);
        const uint64_t credit = cache_credit_for_limit(l.credit, l.limit, total, inactive_only, own_mapped);
        const uint64_t used = l.current - credit;   // credit <= current
        const uint64_t room = l.limit > used ? l.limit - used : 0;
        if (room < r.available) {
            r.available = room;
            r.source = MemorySource::cgroup;
            r.limit = l.limit;
            r.current = l.current;
            r.credit = credit;
        }
    }
    return apply_explicit_limit(r, available, total, cg.root_current, cg.root_credit, explicit_limit);
}

bool sample_startup_linux(const MemoryProbePaths& paths, uint64_t explicit_limit, HostMemoryReading& m) {
    m = HostMemoryReading{};
    std::ifstream info(paths.meminfo);
    std::string line;
    uint64_t bytes = 0;
    std::optional<uint64_t> mem_total;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
        else if (key == "MemTotal:" && unit == "kB" && value <= std::numeric_limits<uint64_t>::max() / 1024) mem_total = value * 1024;
    }
    if (bytes == 0) { m.why = "MemAvailable is not in /proc/meminfo"; return false; }
    const uint64_t raw_available = bytes;
    if (const uint64_t arc = zfs_arc_reclaimable_bytes(paths.zfs_arcstats); arc > 0)
        bytes = bytes > std::numeric_limits<uint64_t>::max() - arc ? std::numeric_limits<uint64_t>::max() : bytes + arc;

    m.mem_available = bytes;
    m.available = bytes;
    m.source = MemorySource::meminfo;
    m.limit = mem_total.value_or(0);
    m.current = mem_total && *mem_total >= raw_available ? *mem_total - raw_available : 0;

    const bool inactive_only = mem_credit_inactive_only(std::getenv("STRATA_MEM_CREDIT_INACTIVE"));
    std::ifstream groups(paths.self_cgroup);
    if (!groups) { m.why = "/proc/self/cgroup cannot be read"; return false; }
    const fs::path root(paths.cgroup_root);
    bool v2 = false;
    std::string v1_path;
    std::optional<uint64_t> root_current;
    uint64_t root_credit = 0;

    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        if (!fs::exists(root / "cgroup.controllers")) continue;
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0) {
            m.why = "the process's cgroup path leaves the cgroup mount";
            return false;
        }
        if (!fs::is_directory(path)) path = root;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            const Value max_val = read_value(path / "memory.max");
            const Value high_val = read_value(path / "memory.high");
            if (max_val.kind == Value::bad) {
                m.why = "a cgroup's memory.max cannot be read or parsed";
                return false;
            }
            if (high_val.kind == Value::bad) {
                m.why = "a cgroup's memory.high cannot be read or parsed";
                return false;
            }
            if (max_val.kind == Value::absent && high_val.kind == Value::absent) {
                if (path == root) break;
                path = path.parent_path();
                continue;
            }
            const Value current_val = read_value(path / "memory.current");
            const bool has_finite_limit = max_val.kind == Value::number || high_val.kind == Value::number;
            if (current_val.kind == Value::bad || current_val.kind == Value::max ||
                (current_val.kind == Value::absent && has_finite_limit)) {
                m.why = "a cgroup's memory.current cannot be read";
                return false;
            }
            if (current_val.kind == Value::absent) {
                if (path == root) break;
                path = path.parent_path();
                continue;
            }
            const uint64_t current = current_val.n;
            if (path == root) {
                root_current = current;
                root_credit = reclaimable_cache(path, current, false).inactive;
            }
            if (has_finite_limit) {
                StartupCgroupStat stat;
                std::string stat_text;
                if (!read_startup_cgroup_stat(path, current, stat, stat_text)) {
                    m.why = "a cgroup's memory.stat has no counters";
                    return false;
                }
                auto apply_limit = [&](uint64_t cap, bool is_hard) -> bool {
                    uint64_t cgroup_available = 0;
                    uint64_t credit = 0;
                    if (!startup_cgroup_fallback_room(cap, stat, cgroup_available, credit)) {
                        m.why = "a cgroup's counters do not add up";
                        return false;
                    }
                    const ArenaCgroupRoom room = arena_cgroup_room(cap, current, stat_text, mem_total, inactive_only);
                    if (room.applies) {
                        cgroup_available = room.room;
                        credit = room.credit;
                    }
                    if (cgroup_available < m.available) {
                        m.available = cgroup_available;
                        m.source = MemorySource::cgroup;
                        m.limit = cap;
                        m.current = current;
                        m.credit = credit;
                    }
                    if (is_hard) m.cgroup_limit = std::min(m.cgroup_limit, cap);
                    return true;
                };
                if (max_val.kind == Value::number && !apply_limit(max_val.n, true)) return false;
                if (high_val.kind == Value::number && !apply_limit(high_val.n, false)) return false;
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        const fs::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage) {
                if (path == mroot) {
                    root_current = usage;
                    root_credit = reclaimable_cache(path, usage, true).inactive;
                }
                if (cap < (1ull << 62)) {
                    std::ifstream stat_file(path / "memory.stat");
                    std::ostringstream stat_text;
                    if (stat_file) stat_text << stat_file.rdbuf();
                    const ArenaCgroupRoom room = arena_cgroup_room_v1(cap, usage, stat_text.str(), inactive_only);
                    if (room.room < m.available) {
                        m.available = room.room;
                        m.source = MemorySource::cgroup;
                        m.limit = cap;
                        m.current = usage;
                        m.credit = room.credit;
                    }
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                }
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    return apply_explicit_limit(m, std::optional<uint64_t>(raw_available), mem_total, root_current, root_credit, explicit_limit);
}

} // namespace

const char* memory_source_name(MemorySource source) {
    switch (source) {
    case MemorySource::flag: return "flag";
    case MemorySource::cgroup: return "cgroup";
    default: return "meminfo";
    }
}

uint64_t zfs_arc_reclaimable_from_text(const std::string& arcstats) {
    std::istringstream in(arcstats);
    std::string line;
    std::optional<uint64_t> size, c_min;
    while (std::getline(in, line)) {
        std::istringstream f(line);
        std::string name, type, data;
        if (!(f >> name >> type >> data) || (name != "size" && name != "c_min")) continue;
        uint64_t v = 0;
        const auto r = std::from_chars(data.data(), data.data() + data.size(), v);
        if (r.ec != std::errc{} || r.ptr != data.data() + data.size()) return 0;   // a malformed number: no credit
        (name == "size" ? size : c_min) = v;
    }
    if (!size || !c_min || *size <= *c_min) return 0;
    return *size - *c_min;
}

uint64_t zfs_arc_reclaimable_bytes(const std::string& path) {
    // the file is read on every system: only Linux has it (no file: 0), and memory_guard_test's fixture gives its own path
    // on Windows too (a Linux-only read failed that test there)
    std::ifstream in(path);
    if (!in) return 0;
    std::ostringstream text;
    text << in.rdbuf();
    const uint64_t b = zfs_arc_reclaimable_from_text(text.str());
    static std::atomic<bool> said{false};
    if (b >= (uint64_t(1) << 30) && !said.exchange(true))
        std::fprintf(stderr, "[strata] memory: %.1f GiB of the ZFS ARC is counted as available RAM (ZFS gives it back when "
                             "programs need it; #5519)\n", (double) b / (double) (uint64_t(1) << 30));
    return b;
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo) {
    return meminfo_kb_bytes(meminfo, "MemAvailable:");
}

uint64_t cma_pages_from_zoneinfo(std::istream& zoneinfo) {
    uint64_t pages = 0;
    std::string line;
    while (std::getline(zoneinfo, line)) {
        std::istringstream fields(line);
        std::string key, value, extra;
        if (!(fields >> key) || key != "cma") continue;
        uint64_t n = 0;
        if (!(fields >> value) || (fields >> extra)) return 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || n > std::numeric_limits<uint64_t>::max() - pages)
            return 0;
        pages += n;
    }
    return pages;
}

uint64_t cma_total_bytes(const std::string& zoneinfo_path, const std::string& meminfo_path) {
    // read on every system, like the ZFS figure: only Linux has the files (none: 0)
    uint64_t bytes = 0;
    if (std::ifstream zi(zoneinfo_path); zi) {
#if defined(__linux__)
        const long page = sysconf(_SC_PAGESIZE);
        const uint64_t page_bytes = page > 0 ? (uint64_t) page : 4096;
#else
        const uint64_t page_bytes = 4096;
#endif
        const uint64_t pages = cma_pages_from_zoneinfo(zi);
        bytes = pages > std::numeric_limits<uint64_t>::max() / page_bytes ? 0 : pages * page_bytes;
    }
    if (std::ifstream mi(meminfo_path); mi)
        bytes = std::max<uint64_t>(bytes, meminfo_kb_bytes(mi, "CmaTotal:").value_or(0));
    return bytes;
}

void set_memory_limit_bytes(uint64_t bytes) { g_memory_limit_bytes.store(bytes, std::memory_order_relaxed); }
uint64_t memory_limit_bytes() { return g_memory_limit_bytes.load(std::memory_order_relaxed); }

bool sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit, HostMemoryReading& out,
                        HostMemoryPolicy policy) {
    out = HostMemoryReading{};
    if (policy == HostMemoryPolicy::Startup) {
        return sample_startup_linux(paths, explicit_limit, out);
    }
    std::ifstream avail_file(paths.meminfo);
    if (!avail_file) { out.why = "/proc/meminfo cannot be read"; return false; }
    std::optional<uint64_t> available = conversation_mem_available(avail_file);
    if (!available) { out.why = "MemAvailable is not in /proc/meminfo"; return false; }
    if (const uint64_t arc = zfs_arc_reclaimable_bytes(paths.zfs_arcstats); arc > 0)   // #5519: the ZFS ARC gives its share back
        available = *available > std::numeric_limits<uint64_t>::max() - arc ? std::numeric_limits<uint64_t>::max() : *available + arc;
    std::ifstream total_file(paths.meminfo);
    std::optional<uint64_t> total;
    if (total_file) total = meminfo_kb_bytes(total_file, "MemTotal:");
    CgroupScan cg;
    if (!scan_cgroups(paths, cg)) {
        // Without an operator cap the cgroup files are only an extra: the guard falls back to MemAvailable alone (what
        // 0.1.41 used), once-warned.  With a cap the usage cannot be told, so the sample stays unknown.
        if (explicit_limit != 0) { out.why = "cgroup memory files could not be read or parsed"; return false; }
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "[strata] memory guard: the cgroup memory files could not be read or parsed, using "
                                 "MemAvailable; set --memory-limit-mib to the container's limit\n");
        cg = CgroupScan{};
    }
    std::optional<uint64_t> own_mapped;
    if (!cg.limits.empty()) {   // only a limit can use it
        std::ifstream status(paths.self_status);
        if (status) {
            std::ostringstream text;
            text << status.rdbuf();
            own_mapped = own_evictable_mapped_bytes(text.str(), locked_own_file_bytes());
        }
    }
    return combine(available, total, cg, explicit_limit, mem_credit_inactive_only(std::getenv("STRATA_MEM_CREDIT_INACTIVE")), own_mapped, out);
}

bool sample_host_memory(HostMemoryReading& out, HostMemoryPolicy policy) {
    out = HostMemoryReading{};
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    // #1607: the commit limit (RAM + page file) refuses an allocation while physical RAM is still free
    if (!GlobalMemoryStatusEx(&status)) { out.why = "GlobalMemoryStatusEx failed"; return false; }
    // #5742: the commit with the room the page files may still grow by (a page file set to 8 GB initial and 32 GB
    // maximum read as 8 GB turned the automatic conversation cache off on a 40 GB machine)
    const uint64_t commit = strata::platform::commit_available((uint64_t) status.ullAvailPageFile,
                                                               strata::platform::commit_growth((uint64_t) status.ullTotalPhys));
    const uint64_t base_avail = policy == HostMemoryPolicy::Startup
        ? (uint64_t) status.ullAvailPhys
        : std::min<uint64_t>((uint64_t) status.ullAvailPhys, commit);
    return combine(base_avail, (uint64_t) status.ullTotalPhys, CgroupScan{}, memory_limit_bytes(), true, std::nullopt, out, commit);
#elif defined(__linux__)
    return sample_host_memory(MemoryProbePaths{}, memory_limit_bytes(), out, policy);
#elif defined(__APPLE__)
    (void) policy;
    // The rule of metal/src/engine/arena_budget.h's arena_avail(): free + purgeable pages, plus the inactive and speculative
    // ones only up to the file-backed page count (other programs' inactive anonymous memory is what compresses or swaps).
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) {
        out.why = "host_statistics64 failed";
        return false;
    }
    uint64_t total = 0;
    size_t len = sizeof total;
    if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) != 0 || total == 0) {
        out.why = "sysctlbyname(hw.memsize) failed";
        return false;
    }
    const uint64_t pg = (uint64_t) vm_page_size;
    const uint64_t available = ((uint64_t) vs.free_count + vs.purgeable_count) * pg +
                               std::min<uint64_t>(((uint64_t) vs.inactive_count + vs.speculative_count) * pg,
                                                  (uint64_t) vs.external_page_count * pg);
    return combine(available, total, CgroupScan{}, memory_limit_bytes(), true, std::nullopt, out);
#else
    (void) policy;
    out.why = "host memory sampling is unsupported on this platform";
    return false;
#endif
}

std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit) {
    HostMemoryReading r;
    if (!sample_host_memory(paths, explicit_limit, r, HostMemoryPolicy::Guard)) return {};
    return r;
}

std::optional<HostMemoryReading> sample_host_memory() {
    HostMemoryReading r;
    if (!sample_host_memory(r, HostMemoryPolicy::Guard)) return {};
    return r;
}

std::optional<uint64_t> available_host_bytes() {
    const auto reading = sample_host_memory();
    if (!reading) return {};
    return reading->available;
}

} // namespace strata::core
