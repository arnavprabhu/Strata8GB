// q4_attn_sizing_test: CPU-only regression test for attention scratch sizing (sel_batch / attn_batch
// clamped to max_n) and elastic ix_pooled state / KV pool specs. No GPU required.
#include "q4_attn_sizing.hpp"
#include "q4_halo.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

namespace {

size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

void test_scratch_sizing() {
    const AttnShape s{};
    const bool halo = halo_q4_on();
    const int ctxs[] = {8192, 131072, 262144};
    const int max_ns[] = {1, 16, 256, 512};

    CHECK(attn_set_kv_format(kKvFp16));
    {
        AttnScratch sc{};
        CHECK(!attn_scratch_assign(s, 1, 8192, nullptr, sc));
    }

    for (int max_ctx : ctxs) {
        size_t prev_bytes = 0;
        for (int max_n : max_ns) {
            const size_t bytes = attn_scratch_bytes(s, max_n, max_ctx);
            CHECK(bytes > 0);
            if (prev_bytes > 0) CHECK(bytes > prev_bytes);
            prev_bytes = bytes;

            const uintptr_t base_addr = 0x100000u;
            void* base = reinterpret_cast<void*>(base_addr);
            AttnScratch sc{};
            CHECK(attn_scratch_assign(s, max_n, max_ctx, base, sc));

            const int exp_sel = std::max(1, std::min(256, max_n));
            CHECK(sc.max_n == max_n);
            CHECK(sc.max_blocks == max_ctx / 4 + 2);
            CHECK(sc.cap > 0);
            CHECK(sc.sel_batch == exp_sel);
            if (!halo) {
                CHECK(sc.attn_batch == std::max(1, std::min(32, max_n)));
            } else {
                CHECK(sc.attn_batch >= 1 && sc.attn_batch <= max_n);
                if (max_n <= 32) CHECK(sc.attn_batch == max_n);
            }

            // All carved pointers must lie strictly inside [base, base + bytes) and stay monotonic.
            const uintptr_t end_addr = base_addr + bytes;
            auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
            CHECK(addr(sc.q) == base_addr);
            CHECK(addr(sc.attn) > addr(sc.q));
            CHECK(addr(sc.k) > addr(sc.attn));
            CHECK(addr(sc.qi) > addr(sc.k));
            CHECK(addr(sc.raw) > addr(sc.qi));
            CHECK(addr(sc.pos) > addr(sc.raw));
            CHECK(addr(sc.steps) > addr(sc.pos));
            CHECK(addr(sc.sel_scores) > addr(sc.steps));
            CHECK(addr(sc.sel_ids) > addr(sc.sel_scores));
            CHECK(addr(sc.attn_scratch) > addr(sc.sel_ids));
            CHECK(addr(sc.attn_scratch) < end_addr);

            // Verify sel_scores stride matches sel_batch * max_blocks * sizeof(float) (16-byte aligned).
            const size_t sel_span = addr(sc.sel_ids) - addr(sc.sel_scores);
            CHECK(sel_span == al16(static_cast<size_t>(exp_sel) * static_cast<size_t>(sc.max_blocks) * 4));

            // Single-token worker scratch (max_n = 1) must stay tight (< 2 MiB even at 256K ctx;
            // previously 27 MiB at 8K and 89 MiB at 256K due to hardcoded sel_batch=256 / attn_batch=32).
            if (max_n == 1) {
                CHECK(bytes < 2u * 1024u * 1024u);
            }
        }
    }

    // Verify k8v4 / q4_0 allocate v_rot within attn_scratch_bytes as well.
    for (int fmt : {kKvK8V4, kKvQ4}) {
        CHECK(attn_set_kv_format(fmt));
        const size_t bytes = attn_scratch_bytes(s, 1, 262144);
        CHECK(bytes < 2u * 1024u * 1024u);
        const uintptr_t base_addr = 0x100000u;
        AttnScratch sc{};
        CHECK(attn_scratch_assign(s, 1, 262144, reinterpret_cast<void*>(base_addr), sc));
        CHECK(sc.v_rot != nullptr);
        CHECK(reinterpret_cast<uintptr_t>(sc.v_rot) > reinterpret_cast<uintptr_t>(sc.attn_scratch));
        CHECK(reinterpret_cast<uintptr_t>(sc.v_rot) + al16(static_cast<size_t>(s.kv_width()) * 4) <= base_addr + bytes);
    }
    CHECK(attn_set_kv_format(kKvFp16));
}

void test_elastic_ix_state_and_pools() {
    const AttnShape s{};
    const int ctxs[] = {8192, 131072, 262144};
    const int fmts[] = {kKvFp16, kKvInt8, kKvFp8, kKvK8V4, kKvQ4, kKvSeal4, kKvSeal2};
    const bool two_pass = attn_halo_two_pass_on();

    for (int fmt : fmts) {
        if (!attn_set_kv_format(fmt)) {
            CHECK(fmt == kKvFp8);
            continue;
        }
        for (int max_ctx : ctxs) {
            const size_t pages = static_cast<size_t>(max_ctx) / 4;
            const size_t ix_inline_bytes = al16((pages + 1) * static_cast<size_t>(s.ixd) * 4);
            const size_t ext_b = attn_state_bytes_ext(s, max_ctx);
            const size_t ext_ix_b = attn_state_bytes_ext_ix(s, max_ctx);

            CHECK(ext_b > ext_ix_b);
            if (!two_pass) {
                CHECK(ext_b - ext_ix_b == ix_inline_bytes);
            } else {
                CHECK(ext_b - ext_ix_b >= ix_inline_bytes);
            }

            KvPoolSpec sp_base[4] = {};
            KvPoolSpec sp_no_ix[5] = {};
            KvPoolSpec sp_ix[5] = {};
            const int n_base = attn_kv_pool_specs(s, max_ctx, sp_base);
            const int n_no_ix = attn_kv_pool_specs_ext(s, max_ctx, sp_no_ix, false);
            const int n_ix = attn_kv_pool_specs_ext(s, max_ctx, sp_ix, true);

            CHECK(n_base >= 2 && n_base <= 4);
            CHECK(n_no_ix == n_base);
            CHECK(n_ix == n_base + 1);
            for (int i = 0; i < n_base; ++i) {
                CHECK(sp_no_ix[i].per_cell == sp_base[i].per_cell);
                CHECK(sp_no_ix[i].full == sp_base[i].full);
                CHECK(sp_no_ix[i].extra == sp_base[i].extra);
                CHECK(sp_ix[i].per_cell == sp_base[i].per_cell);
                CHECK(sp_ix[i].full == sp_base[i].full);
                CHECK(sp_ix[i].extra == sp_base[i].extra);
            }
            const KvPoolSpec& ix_spec = sp_ix[n_ix - 1];
            CHECK(ix_spec.per_cell == static_cast<uint64_t>(s.ixd));
            CHECK(ix_spec.full == (static_cast<uint64_t>(max_ctx) / 4 + 1) * static_cast<uint64_t>(s.ixd) * 4);
            CHECK(ix_spec.extra == 64ull * static_cast<uint64_t>(s.ixd) * 4);
        }
    }
    CHECK(attn_set_kv_format(kKvFp16));
}

}  // namespace

int main() {
    test_scratch_sizing();
    test_elastic_ix_state_and_pools();
    if (g_bad == 0) {
        const AttnShape s{};
        std::printf("q4_attn_sizing_test: ok (worker 8K=%zu B, 128K=%zu B, 256K=%zu B; 256K ext=%zu B, ext_ix=%zu B)\n",
                    attn_scratch_bytes(s, 1, 8192), attn_scratch_bytes(s, 1, 131072), attn_scratch_bytes(s, 1, 262144),
                    attn_state_bytes_ext(s, 262144), attn_state_bytes_ext_ix(s, 262144));
    }
    return g_bad == 0 ? 0 : 1;
}
