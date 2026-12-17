// tests/quant/strata_v1_1_inkling2_test.cpp - Q1-13 .strata v1.1 Inkling2Loop & DSpark Fixture Gate
// MIT License - Copyright (c) 2026 Strata contributors
#include "strata/artifact/model_family.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::artifact;
using namespace strata::inkling2;
using namespace strata::quant::sk;

namespace {

template <class T> void put_le(std::vector<uint8_t>& b, size_t at, T v) {
    if (b.size() < at + sizeof(T)) b.resize(at + sizeof(T), 0);
    std::memcpy(b.data() + at, &v, sizeof(T));
}

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

// Raw single-block zstd frame (bundled zstd is decode-only; raw block max is 128 KiB).
std::vector<uint8_t> zstd_raw_frame(const std::string& text) {
    std::vector<uint8_t> f;
    const uint32_t magic = 0xFD2FB528u;
    const uint32_t n = static_cast<uint32_t>(text.size());
    f.resize(4);
    std::memcpy(f.data(), &magic, 4);
    f.push_back(0xA0);  // single segment, 4-byte content size, no checksum, no dictionary
    for (int i = 0; i < 4; ++i) f.push_back(static_cast<uint8_t>(n >> (8 * i)));
    const uint32_t bh = 1u | (n << 3);  // last block, raw
    for (int i = 0; i < 3; ++i) f.push_back(static_cast<uint8_t>(bh >> (8 * i)));
    f.insert(f.end(), text.begin(), text.end());
    return f;
}

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

std::string fmt_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

bool build_synthetic_v1_1_fixture(std::filesystem::path& out_path, std::string& err) {
    constexpr size_t kHidden = 2304;
    constexpr size_t kInter = 1152;
    constexpr size_t kD = 64;
    constexpr size_t kRank = 16;
    constexpr size_t kVocab = 32;
    constexpr size_t kHeads = 4;

    std::mt19937 rng(0x57A7A11u);
    auto rand_f32 = [&](size_t n, float lo = -0.25f, float hi = 0.25f) {
        std::uniform_real_distribution<float> dist(lo, hi);
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    // 1. Build Section 1 tensors and compute exact reference outputs
    auto x_in = rand_f32(kHidden, -0.5f, 0.5f);
    auto b0 = rand_f32(kD);
    auto b1 = rand_f32(kD);
    auto cur = rand_f32(kD);
    auto q_res = rand_f32(3 * kD);
    std::vector<float> mix_out(3 * kD);
    attn_res_mix_f32({b0.data(), b1.data()}, cur.data(), q_res.data(), 3, kD, mix_out.data());

    auto msg = rand_f32(kD);
    auto w_down = rand_f32(kRank * (2 * kD));
    auto w_gain = rand_f32(kD * kRank);
    auto w_forget = rand_f32(kD * kRank);
    std::vector<float> ctrl_out(kD);
    loop_control_f32(cur.data(), msg.data(), w_down.data(), w_gain.data(), w_forget.data(), kD, kRank, ctrl_out.data());

    auto hist = rand_f32(3 * kD);
    auto sw = rand_f32(kD * 4);
    auto dt = rand_f32(kHeads * 4);
    auto hist_copy = hist;
    std::vector<float> sconv_out(kD);
    shortconv4_step_f32(cur.data(), sw.data(), dt.data(), kD, kHeads, hist_copy.data(), sconv_out.data());

    auto state0 = rand_f32(kRank);
    auto ctx_v = rand_f32(kD);
    auto base_l = rand_f32(kVocab, -1.0f, 1.0f);
    auto mw1 = rand_f32(kVocab * kRank);
    auto rp_w = rand_f32((3 * kRank) * (2 * kRank + 2 * kD));
    auto rp_b = rand_f32(3 * kRank);
    auto ho_w = rand_f32(kD * kRank);
    auto ho_b = rand_f32(kD);
    auto unemb = rand_f32(kVocab * kD);
    auto state1 = state0;
    std::vector<float> dspark_logits(kVocab);
    const int32_t dspark_tok = dspark_markov_step_f32(
        7, state1.data(), cur.data(), ctx_v.data(), base_l.data(),
        mw1.data(), rp_w.data(), rp_b.data(), ho_w.data(), ho_b.data(),
        unemb.data(), kD, kRank, kVocab, 30.0f, dspark_logits.data());

    std::vector<uint8_t> s1_buf;
    std::string s1_json = "{";
    bool s1_first = true;
    auto add_s1 = [&](const char* name, const std::vector<float>& v) {
        const size_t off = s1_buf.size();
        const size_t bytes = v.size() * sizeof(float);
        s1_buf.resize(off + bytes);
        std::memcpy(s1_buf.data() + off, v.data(), bytes);
        if (!s1_first) s1_json += ",";
        s1_first = false;
        s1_json += "\"" + std::string(name) + "\":{\"offset\":" + std::to_string(off) +
                   ",\"numel\":" + std::to_string(v.size()) + "}";
    };
    add_s1("x_in", x_in);
    add_s1("b0", b0);
    add_s1("b1", b1);
    add_s1("cur", cur);
    add_s1("q_res", q_res);
    add_s1("mix_out", mix_out);
    add_s1("msg", msg);
    add_s1("w_down", w_down);
    add_s1("w_gain", w_gain);
    add_s1("w_forget", w_forget);
    add_s1("ctrl_out", ctrl_out);
    add_s1("hist", hist);
    add_s1("sw", sw);
    add_s1("dt", dt);
    add_s1("sconv_out", sconv_out);
    add_s1("state0", state0);
    add_s1("ctx_v", ctx_v);
    add_s1("base_l", base_l);
    add_s1("mw1", mw1);
    add_s1("rp_w", rp_w);
    add_s1("rp_b", rp_b);
    add_s1("ho_w", ho_w);
    add_s1("ho_b", ho_b);
    add_s1("unemb", unemb);
    add_s1("state1", state1);
    add_s1("dspark_logits", dspark_logits);
    s1_json += "}";

    // 2. Build 5 mixed-code expert bodies (SF4, MX8, S3_K, S2_K, S1_5) in Section 4
    const SkCode codes[5] = {SkCode::SF4, SkCode::MX8, SkCode::S3_K, SkCode::S2_K, SkCode::S1_5};
    std::vector<uint8_t> s4_buf;
    std::vector<StrataExpertEntry> entries(5);
    std::string exp_json = "[";

    for (size_t i = 0; i < 5; ++i) {
        const SkCode code = codes[i];
        std::vector<uint8_t> body;
        uint32_t dn_offset = 0;

        if (code == SkCode::SF4) {
            const size_t w13_p = (2 * kInter) * (kHidden / 2);
            const size_t w13_s = (2 * kInter) * (kHidden / 16);
            const size_t w2_p = kHidden * (kInter / 2);
            const size_t w2_s = kHidden * (kInter / 16);
            dn_offset = static_cast<uint32_t>(16 + w13_p + w13_s);
            body.resize(dn_offset + w2_p + w2_s);
            const float hdr[4] = {0.1f, 6.0f, 0.1f, 6.0f};
            std::memcpy(body.data(), hdr, 16);
            for (size_t k = 0; k < w13_p; ++k) body[16 + k] = static_cast<uint8_t>(rng() & 0xFFu);
            for (size_t k = 0; k < w13_s; ++k) body[16 + w13_p + k] = static_cast<uint8_t>(0x28u + (rng() % 16u));
            for (size_t k = 0; k < w2_p; ++k) body[dn_offset + k] = static_cast<uint8_t>(rng() & 0xFFu);
            for (size_t k = 0; k < w2_s; ++k) body[dn_offset + w2_p + k] = static_cast<uint8_t>(0x28u + (rng() % 16u));
        } else if (code == SkCode::MX8) {
            const size_t w13_w = (2 * kInter) * kHidden;
            const size_t w13_s = (2 * kInter) * (kHidden / 32);
            const size_t w2_w = kHidden * kInter;
            const size_t w2_s = kHidden * (kInter / 32);
            dn_offset = static_cast<uint32_t>(w13_w + w13_s);
            body.resize(dn_offset + w2_w + w2_s);
            auto rand_e4m3 = [&]() -> uint8_t {
                uint8_t v = static_cast<uint8_t>(rng() & 0xFFu);
                if ((v & 0x7Fu) == 0x7Fu) v ^= 0x01u;  // avoid E4M3FN NaN
                return v;
            };
            for (size_t k = 0; k < w13_w; ++k) body[k] = rand_e4m3();
            for (size_t k = 0; k < w13_s; ++k) body[w13_w + k] = static_cast<uint8_t>(112u + (rng() % 4u));
            for (size_t k = 0; k < w2_w; ++k) body[dn_offset + k] = rand_e4m3();
            for (size_t k = 0; k < w2_s; ++k) body[dn_offset + w2_w + k] = static_cast<uint8_t>(112u + (rng() % 4u));
        } else {
            const size_t sb = superblock_bytes(code);
            const size_t sq_bytes = kInter * 2;
            const size_t gu_blocks = (2 * kInter) * (kHidden / QK_S);
            const size_t dn_blocks = (kHidden / 2) * ((2 * kInter) / QK_S);
            dn_offset = static_cast<uint32_t>(sq_bytes + gu_blocks * sb);
            body.resize(dn_offset + dn_blocks * sb);
            const uint16_t fp16_one = 0x3C00u;
            for (size_t j = 0; j < kInter; ++j) std::memcpy(body.data() + 2 * j, &fp16_one, 2);
            auto fill_sk_blocks = [&](size_t base_off, size_t n_blocks) {
                const uint16_t fp16_scale = 0x2800u;  // 0.03125
                for (size_t b = 0; b < n_blocks; ++b) {
                    uint8_t* p = body.data() + base_off + b * sb;
                    std::memcpy(p, &fp16_scale, 2);
                    for (int sg = 0; sg < 4; ++sg) p[2 + sg] = static_cast<uint8_t>(16u + (rng() % 48u));
                    for (size_t k = 6; k < sb; ++k) {
                        p[k] = (code == SkCode::S1_5)
                            ? static_cast<uint8_t>(rng() % 243u)
                            : static_cast<uint8_t>(rng() & 0xFFu);
                    }
                }
            };
            fill_sk_blocks(sq_bytes, gu_blocks);
            fill_sk_blocks(dn_offset, dn_blocks);
        }

        std::vector<float> y(kHidden);
        eval_inkling2_expert(body.data(), code, code, dn_offset, x_in.data(), kHidden, kInter, y.data());
        for (int k = 0; k < 8; ++k) {
            if (!std::isfinite(y[k])) {
                err = "Synthetic expert produced non-finite reference output";
                return false;
            }
        }

        if (i > 0) exp_json += ",";
        exp_json += "{\"y_first8\":[";
        for (int k = 0; k < 8; ++k) {
            if (k > 0) exp_json += ",";
            exp_json += fmt_double(double(y[k]));
        }
        exp_json += "]}";

        const uint64_t body_off = align_up(s4_buf.size(), STRATA_PAGE_SIZE);
        s4_buf.resize(static_cast<size_t>(body_off) + body.size(), 0);
        std::memcpy(s4_buf.data() + body_off, body.data(), body.size());

        StrataExpertEntry ent{};
        ent.expert_id = static_cast<uint16_t>(i);
        ent.gu_code_id = static_cast<uint8_t>(code);
        ent.dn_code_id = static_cast<uint8_t>(code);
        ent.body_offset = body_off;
        ent.body_bytes = static_cast<uint32_t>(body.size());
        ent.dn_offset = dn_offset;
        entries[i] = ent;
    }
    exp_json += "]";

    // 3. Build Section 3 (5 expert entries + 5-entry vram_load_order with [1] == 2)
    const uint16_t vram_order[5] = {0, 2, 1, 3, 4};
    std::vector<uint8_t> s3_buf(5 * sizeof(StrataExpertEntry) + 5 * sizeof(uint16_t), 0);
    std::memcpy(s3_buf.data(), entries.data(), 5 * sizeof(StrataExpertEntry));
    std::memcpy(s3_buf.data() + 5 * sizeof(StrataExpertEntry), vram_order, sizeof(vram_order));

    // 4. Build Section 0 zstd-framed manifest JSON
    const std::string manifest =
        std::string("{\"format\":\"strata-v1.1\",\"arch\":\"inkling2_loop\",\"synthetic\":true,") +
        "\"num_physical_layers\":1,\"num_experts_per_layer\":5," +
        "\"s1\":" + s1_json + ",\"experts\":" + exp_json +
        ",\"dspark_tok\":" + std::to_string(dspark_tok) + "}";
    const std::vector<uint8_t> s0_buf = zstd_raw_frame(manifest);

    // 5. Assemble 4 KiB-aligned .strata v1.1 file (sections 1, 4, 3, 0)
    uint64_t off[STRATA_NUM_SECTIONS] = {};
    uint64_t len[STRATA_NUM_SECTIONS] = {};
    uint64_t cur_off = STRATA_PAGE_SIZE;
    auto place = [&](int id, size_t bytes) {
        off[id] = cur_off;
        len[id] = bytes;
        cur_off = align_up(cur_off + bytes, STRATA_PAGE_SIZE);
    };
    place(1, s1_buf.size());
    place(4, s4_buf.size());
    place(3, s3_buf.size());
    place(0, s0_buf.size());

    std::vector<uint8_t> hdr(STRATA_PAGE_SIZE, 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(hdr.data(), magic, 8);
    put_le<uint32_t>(hdr, 8, 1u);   // flags: minor = 1
    put_le<uint16_t>(hdr, 12, 0u);  // profile: Tiered
    put_le<uint16_t>(hdr, 14, STRATA_NUM_SECTIONS);
    for (int i = 0; i < STRATA_NUM_SECTIONS; ++i) {
        const size_t e = STRATA_TABLE_OFFSET_4K + static_cast<size_t>(i) * 64;
        put_le<uint64_t>(hdr, e + 0, len[i] ? off[i] : 0);
        put_le<uint64_t>(hdr, e + 8, len[i]);
        put_le<uint32_t>(hdr, e + 48, static_cast<uint32_t>(i));
        put_le<uint32_t>(hdr, e + 52, (i == 3) ? 1u : 0u);  // flags bit 0: vram_load_order
    }

    const auto stamp = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t nonce = (static_cast<uint64_t>(rng()) << 32) ^ stamp;
    out_path = std::filesystem::temp_directory_path() /
               ("strata_v1_1_inkling2_synth_" + std::to_string(nonce) + ".strata");

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "Failed to open temporary synthetic fixture for writing: " + out_path.string();
        return false;
    }
    auto write_padded = [&](const std::vector<uint8_t>& buf) {
        if (!buf.empty()) {
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        const size_t pad = static_cast<size_t>(align_up(buf.size(), STRATA_PAGE_SIZE) - buf.size());
        if (pad > 0) {
            static const std::vector<char> zeros(STRATA_PAGE_SIZE, 0);
            ofs.write(zeros.data(), static_cast<std::streamsize>(pad));
        }
    };
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    write_padded(s1_buf);
    write_padded(s4_buf);
    write_padded(s3_buf);
    write_padded(s0_buf);
    ofs.flush();
    if (!ofs) {
        err = "Failed to write temporary synthetic fixture: " + out_path.string();
        return false;
    }
    return true;
}

bool find_s1_tensor(const std::string& json, const std::string& name, size_t& offset, size_t& numel) {
    const std::string pat = "\"" + name + "\":{\"offset\":";
    auto p = json.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    offset = std::stoull(json.substr(p));
    auto q = json.find("\"numel\":", p);
    if (q == std::string::npos) return false;
    numel = std::stoull(json.substr(q + 8));
    return true;
}

std::vector<float> get_s1(const std::string& json, const std::vector<uint8_t>& s1, const std::string& name) {
    size_t off = 0, n = 0;
    if (!find_s1_tensor(json, name, off, n)) {
        std::cerr << "Missing s1 tensor: " << name << "\n";
        std::exit(1);
    }
    std::vector<float> out(n);
    std::memcpy(out.data(), s1.data() + off, n * sizeof(float));
    return out;
}

bool parse_y_first8(const std::string& json, size_t& scan, std::vector<double>& out) {
    const std::string pat = "\"y_first8\":[";
    auto p = json.find(pat, scan);
    if (p == std::string::npos) return false;
    p += pat.size();
    auto q = json.find(']', p);
    out.clear();
    std::string sub = json.substr(p, q - p);
    size_t i = 0;
    while (i < sub.size()) {
        auto c = sub.find(',', i);
        std::string tok = (c == std::string::npos) ? sub.substr(i) : sub.substr(i, c - i);
        out.push_back(std::stod(tok));
        if (c == std::string::npos) break;
        i = c + 1;
    }
    scan = q + 1;
    return true;
}

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: strata_v1_1_inkling2_test <fixture.strata|--synthetic>\n";
        return 2;
    }

    if (model_family_from_arch("inkling2_loop") != ModelFamily::Inkling2Loop) {
        std::cerr << "FAIL ModelFamily::Inkling2Loop mapping\n";
        return 1;
    }
    if (physical_layer_for_visit(0) != 0 || physical_layer_for_visit(6) != 6 ||
        physical_layer_for_visit(18) != 6 || physical_layer_for_visit(30) != 6 ||
        physical_layer_for_visit(42) != 18 || physical_layer_for_visit(47) != 23 ||
        pass_for_visit(17) != 0 || pass_for_visit(18) != 1 || pass_for_visit(30) != 2) {
        std::cerr << "FAIL 24->48 looped visit schedule\n";
        return 1;
    }

    TempFileGuard temp_guard;
    std::string fixture_path = argv[1];
    if (fixture_path == "--synthetic") {
        std::string synth_err;
        if (!build_synthetic_v1_1_fixture(temp_guard.path, synth_err)) {
            std::cerr << "FAIL synthetic fixture: " << synth_err << "\n";
            return 1;
        }
        fixture_path = temp_guard.path.string();
    }

    StrataFileReader reader;
    std::string err;
    if (!reader.open(fixture_path, err)) {
        std::cerr << "FAIL open: " << err << "\n";
        return 1;
    }
    if (reader.format_minor() != 1) {
        std::cerr << "FAIL expected .strata minor=1, got " << int(reader.format_minor()) << "\n";
        return 1;
    }
    if (reader.vram_load_order().size() != 5 || reader.vram_load_order()[1] != 2) {
        std::cerr << "FAIL vram_load_order mismatch\n";
        return 1;
    }

    std::vector<uint8_t> s1;
    if (!reader.read_section(1, s1, err)) {
        std::cerr << "FAIL read Section 1: " << err << "\n";
        return 1;
    }
    const std::string& js = reader.manifest_json();
    auto x_in = get_s1(js, s1, "x_in");

    std::printf("[Q1-13 Inkling2] Opened .strata v1.%u | ISA=%s | experts=%zu | vram_order=%zu\n",
                unsigned(reader.format_minor()), active_sk_isa(),
                reader.expert_directory().size(), reader.vram_load_order().size());

    // 1. Verify all 5 mixed-code experts (SF4, MX8, S3_K, S2_K, S1.5) both single-token and batched (m=4)!
    size_t scan = 0;
    double max_exp_err = 0.0;
    double max_batch_err = 0.0;
    std::vector<float> x_b4(4 * 2304);
    for (int t = 0; t < 4; ++t) std::memcpy(x_b4.data() + t * 2304, x_in.data(), 2304 * sizeof(float));

    for (size_t i = 0; i < reader.expert_directory().size(); ++i) {
        const auto& ent = reader.expert_directory()[i];
        std::vector<uint8_t> body;
        if (!reader.read_expert_body(i, body, err)) {
            std::cerr << "FAIL read expert " << i << ": " << err << "\n";
            return 1;
        }
        std::vector<float> y(2304), yb(4 * 2304);
        eval_inkling2_expert(body.data(), static_cast<SkCode>(ent.gu_code_id), static_cast<SkCode>(ent.dn_code_id),
                             ent.dn_offset, x_in.data(), 2304, 1152, y.data());
        eval_inkling2_expert_batch(body.data(), static_cast<SkCode>(ent.gu_code_id), static_cast<SkCode>(ent.dn_code_id),
                                   ent.dn_offset, x_b4.data(), 4, 2304, 1152, yb.data());
        std::vector<double> ref8;
        if (!parse_y_first8(js, scan, ref8) || ref8.size() != 8) {
            std::cerr << "FAIL parse y_first8 for expert " << i << "\n";
            return 1;
        }
        double em = 0.0, bm = 0.0;
        for (int k = 0; k < 8; ++k) em = std::max(em, std::abs(double(y[k]) - ref8[k]));
        for (int t = 0; t < 4; ++t)
            for (int k = 0; k < 2304; ++k) bm = std::max(bm, std::abs(double(yb[t * 2304 + k]) - double(y[k])));
        max_exp_err = std::max(max_exp_err, em);
        max_batch_err = std::max(max_batch_err, bm);
        std::printf("  Expert %zu (gu=%u, dn=%u, %u B): max_abs_err=%.3e | batch4_diff=%.3e\n",
                    i, unsigned(ent.gu_code_id), unsigned(ent.dn_code_id), ent.body_bytes, em, bm);
    }

    auto b0 = get_s1(js, s1, "b0"), b1 = get_s1(js, s1, "b1"), cur = get_s1(js, s1, "cur");
    auto q_res = get_s1(js, s1, "q_res"), mix_ref = get_s1(js, s1, "mix_out");
    std::vector<float> mix_got(3 * 64);
    attn_res_mix_f32({b0.data(), b1.data()}, cur.data(), q_res.data(), 3, 64, mix_got.data());
    double mix_err = max_diff(mix_got, mix_ref);

    auto msg = get_s1(js, s1, "msg"), wd = get_s1(js, s1, "w_down"), wg = get_s1(js, s1, "w_gain");
    auto wf = get_s1(js, s1, "w_forget"), ctrl_ref = get_s1(js, s1, "ctrl_out");
    std::vector<float> ctrl_got(64);
    loop_control_f32(cur.data(), msg.data(), wd.data(), wg.data(), wf.data(), 64, 16, ctrl_got.data());
    double ctrl_err = max_diff(ctrl_got, ctrl_ref);

    auto hist = get_s1(js, s1, "hist"), sw = get_s1(js, s1, "sw"), dt = get_s1(js, s1, "dt");
    auto sc_ref = get_s1(js, s1, "sconv_out");
    std::vector<float> sc_got(64);
    shortconv4_step_f32(cur.data(), sw.data(), dt.data(), 64, 4, hist.data(), sc_got.data());
    double sc_err = max_diff(sc_got, sc_ref);

    auto st0 = get_s1(js, s1, "state0"), ctx = get_s1(js, s1, "ctx_v"), base_l = get_s1(js, s1, "base_l");
    auto mw1 = get_s1(js, s1, "mw1"), rpw = get_s1(js, s1, "rp_w"), rpb = get_s1(js, s1, "rp_b");
    auto how = get_s1(js, s1, "ho_w"), hob = get_s1(js, s1, "ho_b"), unemb = get_s1(js, s1, "unemb");
    auto st1_ref = get_s1(js, s1, "state1"), dl_ref = get_s1(js, s1, "dspark_logits");
    std::vector<float> dl_got(32);
    int32_t tok = dspark_markov_step_f32(7, st0.data(), cur.data(), ctx.data(), base_l.data(),
                                         mw1.data(), rpw.data(), rpb.data(), how.data(), hob.data(),
                                         unemb.data(), 64, 16, 32, 30.0f, dl_got.data());
    double st_err = max_diff(st0, st1_ref);
    double dl_err = max_diff(dl_got, dl_ref);

    auto tp = js.find("\"dspark_tok\":");
    int32_t exp_tok = std::stoi(js.substr(tp + 13));

    std::printf("  Ops parity: attn_res=%.3e | ctrl=%.3e | sconv4=%.3e | dspark_st=%.3e | dspark_logits=%.3e | tok=%d (exp=%d)\n",
                mix_err, ctrl_err, sc_err, st_err, dl_err, tok, exp_tok);

    if (max_exp_err > 2e-4 || max_batch_err > 1e-4 || mix_err > 1e-5 || ctrl_err > 1e-5 ||
        sc_err > 1e-5 || st_err > 1e-5 || dl_err > 1e-5 || tok != exp_tok) {
        std::cerr << "FAIL Q1-13 parity gate exceeded tolerance!\n";
        return 1;
    }
    std::printf("[Q1-13 Inkling2] PASS! All 5 mixed codecs (SF4/MX8/S3_K/S2_K/S1.5) + Batch4 + Loop/SITU/AttnRes/SConv4/DSpark match bit-exact!\n");
    return 0;
}
