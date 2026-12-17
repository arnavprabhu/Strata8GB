// #6744: the Hy4-Flash work arena's score buffer and pure memory planner arithmetic (no GPU, no model).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "hy4_plan_math.h"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {

bool extract_field(const std::string& obj, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = obj.find(pat);
    if (pos == std::string::npos) return false;
    pos = obj.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < obj.size() && (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) ++pos;
    size_t end = pos;
    while (end < obj.size() && obj[end] != ',' && obj[end] != '}' && obj[end] != '\n' && obj[end] != '\r') ++end;
    out = obj.substr(pos, end - pos);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return !out.empty();
}

bool parse_double(const std::string& obj, const std::string& key, double& val) {
    std::string s;
    if (!extract_field(obj, key, s)) return false;
    val = std::strtod(s.c_str(), nullptr);
    return true;
}

bool parse_int(const std::string& obj, const std::string& key, int& val) {
    std::string s;
    if (!extract_field(obj, key, s)) return false;
    val = (int)std::strtol(s.c_str(), nullptr, 10);
    return true;
}

bool parse_long(const std::string& obj, const std::string& key, long& val) {
    std::string s;
    if (!extract_field(obj, key, s)) return false;
    val = std::strtol(s.c_str(), nullptr, 10);
    return true;
}

bool parse_bool(const std::string& obj, const std::string& key, bool& val) {
    std::string s;
    if (!extract_field(obj, key, s)) return false;
    val = (s == "true");
    return true;
}

void run_parity_fixture() {
#ifdef STRATA_SOURCE_DIR
    const std::string path = std::string(STRATA_SOURCE_DIR) + "/../terminal/tests/data/memory_fit_parity_cases.json";
#else
    const std::string path = "../terminal/tests/data/memory_fit_parity_cases.json";
#endif
    std::ifstream ifs(path);
    CHECK(ifs.is_open());
    if (!ifs.is_open()) return;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    const size_t key_pos = text.find("\"hy4_plan_cases\"");
    CHECK(key_pos != std::string::npos);
    if (key_pos == std::string::npos) return;
    const size_t arr_start = text.find('[', key_pos);
    CHECK(arr_start != std::string::npos);
    if (arr_start == std::string::npos) return;

    int count = 0;
    size_t pos = arr_start + 1;
    while (pos < text.size()) {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == ',')) ++pos;
        if (pos >= text.size() || text[pos] == ']') break;
        if (text[pos] != '{') break;
        int depth = 0;
        size_t end = pos;
        for (; end < text.size(); ++end) {
            if (text[end] == '{') ++depth;
            else if (text[end] == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        const std::string case_obj = text.substr(pos, end - pos + 1);
        pos = end + 1;

        const size_t exp_key = case_obj.find("\"expected\"");
        CHECK(exp_key != std::string::npos);
        if (exp_key == std::string::npos) continue;
        const size_t exp_start = case_obj.find('{', exp_key);
        const size_t exp_end = case_obj.find('}', exp_start);
        const std::string head_obj = case_obj.substr(0, exp_key);
        const std::string exp_obj = case_obj.substr(exp_start, exp_end - exp_start + 1);

        double vram_gib = 0.0, dense_gb = 5.80;
        int ctx = 131072;
        bool kv_q8 = false, is_win = false;
        CHECK(parse_double(head_obj, "vram_gib", vram_gib));
        CHECK(parse_int(head_obj, "ctx", ctx));
        CHECK(parse_double(head_obj, "dense_gb", dense_gb));
        CHECK(parse_bool(head_obj, "kv_q8", kv_q8));
        CHECK(parse_bool(head_obj, "windows", is_win));

        int exp_chunk = 0, exp_init = 0, exp_mask = 0;
        long exp_dev_pos = 0;
        double exp_floor = 0.0, exp_reserve = 0.0, exp_host = 0.0;
        CHECK(parse_int(exp_obj, "chunk", exp_chunk));
        CHECK(parse_int(exp_obj, "init_slots", exp_init));
        CHECK(parse_int(exp_obj, "mask", exp_mask));
        CHECK(parse_long(exp_obj, "dev_pos", exp_dev_pos));
        CHECK(parse_double(exp_obj, "wddm_floor_gb", exp_floor));
        CHECK(parse_double(exp_obj, "reserve_gb", exp_reserve));
        CHECK(parse_double(exp_obj, "host_need_gb", exp_host));

        hy4::PlanInput in;
        in.max_ctx = ctx;
        in.chunk = 0;
        in.total_bytes = (uint64_t)(vram_gib * 1073741824.0);
        in.trunk_gb = dense_gb + 0.12;
        in.is_windows = is_win;
        in.is_cuda = true;
        in.has_draft = true;
        in.kv_q8 = kv_q8;

        const hy4::PlanResult r = hy4::compute_plan_memory(in);
        if (r.chunk != exp_chunk || r.init_slots != exp_init || r.mask != exp_mask || r.dev_pos != exp_dev_pos ||
            std::fabs(r.wddm_floor_gb - exp_floor) > 0.002 ||
            std::fabs(r.reserve_gb - exp_reserve) > 0.002 ||
            std::fabs(r.host_need_gb - exp_host) > 0.002) {
            std::fprintf(stderr,
                         "MISMATCH case %d (vram=%.1f ctx=%d win=%d q8=%d): "
                         "got(chunk=%d init=%d mask=%d dev_pos=%ld floor=%.3f res=%.3f host=%.3f) "
                         "exp(chunk=%d init=%d mask=%d dev_pos=%ld floor=%.3f res=%.3f host=%.3f)\n",
                         count, vram_gib, ctx, (int)is_win, (int)kv_q8,
                         r.chunk, r.init_slots, r.mask, r.dev_pos, r.wddm_floor_gb, r.reserve_gb, r.host_need_gb,
                         exp_chunk, exp_init, exp_mask, exp_dev_pos, exp_floor, exp_reserve, exp_host);
            ++failed;
        }
        ++count;
    }
    CHECK(count >= 24);
}

}  // namespace

int main() {
    using namespace hy4;
    // the trace on an RTX A6000 at --max-context 1048576, chunk 8192: dalloc of 8,590,196,736 bytes right after the experts
    CHECK(score_buffer_bytes(8192, 1048576) == 8590196736ull);
    CHECK(score_buffer_bytes(8192, 524288) == 4295229440ull);                  // 512K: 4,295,229,440 (also in the trace)
    CHECK(score_buffer_bytes(4096, 1048576) == 4295098368ull);                 // the R9700's chunk of 4096 at 1M
    // at 128K it is small, so the old plan was right there: the activation scratch is the larger term
    const uint64_t act = 2ull * 8192 * 16384 * 4, moe = 8192ull * 16 * 1536 * 6;
    CHECK(score_buffer_bytes(8192, 131072) < moe);
    CHECK(work_arena_bytes(act, 8192, 131072, moe) == moe);
    // from 256K up the score buffer is the arena and the plan has to reserve it: 1M at chunk 8192 adds 7.4 GB over the old estimate
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) == 8590196736ull);
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) > moe + 7000000000ull);
    CHECK(work_arena_bytes(act, 8192, 262144, moe) == 2147745792ull);

    run_parity_fixture();

    if (failed) return 1;
    std::printf("hy4_plan_math_test: ok\n");
    return 0;
}
