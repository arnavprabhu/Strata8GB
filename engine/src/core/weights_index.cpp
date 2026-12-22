// src/core/weights_index.cpp - CUDA-free pack index.txt metadata queries (WeightTable::pool_bytes,
// index_shape_only, index_code_bits).
#include "strata/core/weights.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>

namespace strata::core {

bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                             const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, tensors = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) == 3) { pool = p; align = a; }
            continue;
        }
        if (skip == nullptr) continue;
        char name[256] = {0};
        unsigned long long dst_bytes = 0, dummy = 0;
        int i1 = 0, i2 = 0;
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
            continue;
        if (skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        compact += (dst_bytes + a - 1) / a * a;
    }
    std::fclose(f);
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = skip ? compact : pool;
    return true;
}

namespace {

/// The index's version from its header line, or 3 when it has none (every index before v4).
int index_version(std::FILE* f) {
    char line[1024];
    const long at = std::ftell(f);
    int version = 3;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] != '#') break;
        int v = 0;
        if (std::sscanf(line, "# strata pack index v%d", &v) == 1) { version = v; break; }
    }
    std::fseek(f, at, SEEK_SET);
    return version;
}

/// `name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 [ne2] code_bits` - the leading fields of a row,
/// which is as far as the callers below need to read. v4 put ne2 between ne1 and code_bits, so a reader that
/// stops at a fixed column has to know the version or it takes one field for another.
bool row_head(const char* line, int version, char (&name)[256], int64_t& dst_bytes, int& code_bits) {
    unsigned long long dummy = 0, dst = 0;
    long long ne = 0, ne2 = 0;
    int i1 = 0, i2 = 0, bits = 0;
    const int want = version >= 4 ? 11 : 10;
    const int got = version >= 4
        ? std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %lld %d", name, &i1, &i2, &dummy, &dummy,
                      &dummy, &dst, &ne, &ne, &ne2, &bits)
        : std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %d", name, &i1, &i2, &dummy, &dummy,
                      &dummy, &dst, &ne, &ne, &bits);
    if (got != want) return false;
    dst_bytes = (int64_t) dst;
    code_bits = bits;
    return true;
}

bool index_code_bits_impl(const std::string& pack_dir, const std::string& name, int& code_bits,
                          std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    const int version = index_version(f);
    char line[1024];
    code_bits = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char row[256] = {0};
        int64_t dst_bytes = 0;
        int bits = 0;
        if (!row_head(line, version, row, dst_bytes, bits)) continue;
        if (name == row) { code_bits = bits; break; }
    }
    std::fclose(f);
    return true;
}

}  // namespace

bool WeightTable::index_shape_only(const std::string& pack_dir, std::set<std::string>& out, std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    const int version = index_version(f);
    char line[1024];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char name[256] = {0};
        int64_t dst_bytes = 0;
        int bits = 0;
        if (!row_head(line, version, name, dst_bytes, bits)) continue;
        // The rows `load` refuses unless the caller skips them: a quantized tensor the pack carries as a shape
        // only, because the GGUF form is what serves it.
        if (bits != 0 && dst_bytes == 0) out.insert(name);
    }
    std::fclose(f);
    return true;
}

bool WeightTable::index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits,
                                  std::string& err) {
    return index_code_bits_impl(pack_dir, name, code_bits, err);
}

}  // namespace strata::core
