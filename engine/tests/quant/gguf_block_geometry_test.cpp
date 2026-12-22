// tests/quant/gguf_block_geometry_test.cpp - container-level GGUF geometry checks for strata::block_geometry()
// and strata::gguf_type_name() in include/strata/artifact/gguf_reader.hpp.
//
// Kept separate from type_geometry_oracle.cpp: strata::quant::type_info tracks inference kernel support,
// whereas strata::block_geometry() covers every GGUF container tensor type Strata's parsers validate.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace {

int g_fail = 0;

#define CHECK(c, ...)                                  \
    do {                                               \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::printf("FAIL line %d: ", __LINE__);   \
            std::printf(__VA_ARGS__);                  \
            std::printf("\n");                         \
        }                                              \
    } while (0)

struct ContractEntry {
    uint32_t id = 0;
    std::string name;
    int block_elements = 0;
    int block_bytes = 0;
};

bool parse_uint_field(const std::string& line, const char* key, uint32_t& out) {
    const std::string needle = std::string("\"") + key + "\":";
    const size_t pos = line.find(needle);
    if (pos == std::string::npos) return false;
    const char* p = line.c_str() + pos + needle.size();
    while (*p == ' ' || *p == '\t') ++p;
    char* end = nullptr;
    const unsigned long v = std::strtoul(p, &end, 10);
    if (end == p) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_string_field(const std::string& line, const char* key, std::string& out) {
    const std::string needle = std::string("\"") + key + "\":";
    const size_t pos = line.find(needle);
    if (pos == std::string::npos) return false;
    size_t q1 = line.find('"', pos + needle.size());
    if (q1 == std::string::npos) return false;
    size_t q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = line.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

std::vector<ContractEntry> load_contract(const char* path) {
    std::ifstream in(path);
    CHECK(in.is_open(), "could not open canonical GGUF geometry contract: %s", path);
    std::vector<ContractEntry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find("\"id\"") == std::string::npos) continue;
        ContractEntry e;
        uint32_t elems = 0, bytes = 0;
        const bool ok = parse_uint_field(line, "id", e.id) &&
                        parse_string_field(line, "name", e.name) &&
                        parse_uint_field(line, "block_elements", elems) &&
                        parse_uint_field(line, "block_bytes", bytes);
        CHECK(ok, "failed to parse contract line: %s", line.c_str());
        if (ok) {
            e.block_elements = static_cast<int>(elems);
            e.block_bytes = static_cast<int>(bytes);
            entries.push_back(std::move(e));
        }
    }
    return entries;
}

}  // namespace

int main() {
    const std::vector<ContractEntry> contract = load_contract(STRATA_GGUF_TYPE_GEOMETRY_JSON);
    CHECK(contract.size() == 43, "expected 43 contract types, got %zu", contract.size());

    std::set<uint32_t> known_ids;
    for (const auto& entry : contract) {
        known_ids.insert(entry.id);

        const char* name = strata::gguf_type_name(entry.id);
        CHECK(std::strcmp(name, entry.name.c_str()) == 0,
              "gguf_type_name(%u): got '%s', expected '%s'", entry.id, name, entry.name.c_str());

        int elems = -1, bytes = -1;
        const bool ok = strata::block_geometry(entry.id, elems, bytes);
        CHECK(ok, "block_geometry(%u / %s) returned false", entry.id, entry.name.c_str());
        CHECK(elems == entry.block_elements && bytes == entry.block_bytes,
              "block_geometry(%u / %s): got (%d, %d), expected (%d, %d)",
              entry.id, entry.name.c_str(), elems, bytes, entry.block_elements, entry.block_bytes);

        strata::TensorInfo t;
        t.name = "blk.0.weight";
        t.shape = {static_cast<uint64_t>(entry.block_elements), 2};
        t.type = entry.id;
        t.offset = 0;
        const uint64_t expected_payload = static_cast<uint64_t>(entry.block_bytes) * 2;
        CHECK(strata::tensor_payload_bytes(t) == expected_payload,
              "tensor_payload_bytes(%u / %s): got %llu, expected %llu",
              entry.id, entry.name.c_str(),
              static_cast<unsigned long long>(strata::tensor_payload_bytes(t)),
              static_cast<unsigned long long>(expected_payload));
    }

    // Verify no extra/stray IDs outside the 43-type contract are accepted in [0..200] or high IDs.
    for (uint32_t tid = 0; tid <= 200; ++tid) {
        if (known_ids.count(tid)) continue;
        int elems = 0, bytes = 0;
        CHECK(!strata::block_geometry(tid, elems, bytes),
              "unexpected block_geometry(%u) == true (%d, %d)", tid, elems, bytes);
        CHECK(std::strcmp(strata::gguf_type_name(tid), "?") == 0,
              "unexpected gguf_type_name(%u) == '%s'", tid, strata::gguf_type_name(tid));
    }
    for (uint32_t tid : {999u, 0xFFFFFFFFu}) {
        int elems = 0, bytes = 0;
        CHECK(!strata::block_geometry(tid, elems, bytes), "unexpected block_geometry(%u) == true", tid);
        CHECK(std::strcmp(strata::gguf_type_name(tid), "?") == 0,
              "unexpected gguf_type_name(%u) == '%s'", tid, strata::gguf_type_name(tid));
    }

    std::printf("gguf_block_geometry_test: %zu contract types checked, %d failures\n", contract.size(), g_fail);
    return g_fail == 0 ? 0 : 1;
}
