// tests/core/exchange_prefetch_drain_test.cpp - CPU-only TSan/ASan regression test for draining
// ExpertPool L3 prefetch workers before ExchangeStorage::commit recycles resident expert buffers.
#include "strata/core/exchange_storage.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
using strata::core::detail::ExchangeStorage;

namespace {

constexpr uint64_t kAbsent = ~uint64_t{0};

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

uint16_t float_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

void exercise_exchange_prefetch_drain(int n_workers, size_t rounds) {
    constexpr int n_embd = 64;
    constexpr int n_ff = 256;
    constexpr int n_expert = 8;
    constexpr int n_resident = 4;
    constexpr size_t spare_count = 2;
    constexpr int nt = 2;
    constexpr int k = 4;
    constexpr int top = 4;
    constexpr size_t guard = 64;

    cpu::NativeFmt fmt{};
    fmt.n_embd = n_embd;
    fmt.n_ff = n_ff;
    fmt.gu_row = 64;
    fmt.d_row = 256;
    fmt.up_off = static_cast<size_t>(n_ff) * fmt.gu_row;
    fmt.down_off = fmt.up_off + static_cast<size_t>(n_ff) * fmt.gu_row;
    fmt.bytes = fmt.down_off + static_cast<size_t>(n_embd) * fmt.d_row;
    const size_t blob_bytes = fmt.bytes;

    std::vector<uint8_t> arena(guard + static_cast<size_t>(n_resident) * blob_bytes + guard, 0xcd);
    std::vector<uint8_t> spare(guard + spare_count * blob_bytes + guard, 0xef);
    std::vector<uint8_t> aliases(static_cast<size_t>(n_resident) * blob_bytes, 0);
    std::vector<uint8_t> spare_aliases(spare_count * blob_bytes, 0);

    std::vector<std::vector<uint8_t>> reference(n_expert, std::vector<uint8_t>(blob_bytes));
    std::mt19937 rng(2026);
    for (int e = 0; e < n_expert; ++e) {
        for (size_t i = 0; i < blob_bytes; ++i) {
            reference[static_cast<size_t>(e)][i] = static_cast<uint8_t>((e * 37u + i * 13u) & 0xffu);
        }
    }

    std::vector<uint64_t> offsets(n_expert, kAbsent);
    for (int e = 0; e < n_resident; ++e) {
        offsets[static_cast<size_t>(e)] = static_cast<uint64_t>(e) * blob_bytes;
        std::memcpy(arena.data() + guard + offsets[static_cast<size_t>(e)],
                    reference[static_cast<size_t>(e)].data(), blob_bytes);
    }

    ExchangeStorage storage;
    std::string err;
    require(storage.initialize(offsets, arena.data() + guard, aliases.data(),
                               static_cast<uint64_t>(n_resident) * blob_bytes,
                               spare.data() + guard, spare_aliases.data(),
                               spare_count, blob_bytes, err),
            err.c_str());

    std::set<uint8_t*> original;
    for (int e = 0; e < n_expert; ++e) {
        if (auto* p = storage.resident(static_cast<size_t>(e)).host) original.insert(p);
    }
    for (size_t q = 0; q < spare_count; ++q) {
        original.insert(storage.spare(q).host);
    }

    cpu::ExpertPool pool(n_workers, /*pin=*/false, /*host_works=*/false);
    require(pool.l3_prefetch_ready(), "expected pool with >1 workers to support L3 prefetch");

    // Draining an idle pool must be a safe no-op.
    pool.drain_prefetch();

    // Positive router weights and inputs so all RAM-resident (res_row[e] < 0) experts are picked.
    std::vector<uint16_t> router(static_cast<size_t>(n_expert) * static_cast<size_t>(n_embd));
    for (int e = 0; e < n_expert; ++e) {
        const uint16_t w = float_to_bf16(1.0f + 0.05f * static_cast<float>(e));
        for (int c = 0; c < n_embd; ++c) {
            router[static_cast<size_t>(e) * static_cast<size_t>(n_embd) + static_cast<size_t>(c)] = w;
        }
    }
    std::vector<float> x(static_cast<size_t>(nt) * static_cast<size_t>(n_embd), 1.0f);

    cpu::ExpertPool::L3Prefetch pfq{};
    pfq.router = router.data();
    pfq.n_embd = n_embd;
    pfq.n_expert = n_expert;
    pfq.nt = nt;
    pfq.k = k;
    pfq.top = top;
    pfq.fmt = fmt;
    pfq.blob = [&storage](int e) -> const uint8_t* {
        return storage.resident(static_cast<size_t>(e)).host;
    };

    for (size_t round = 0; round < rounds; ++round) {
        std::vector<size_t> ins;
        std::vector<size_t> outs;
        std::vector<int32_t> res_row(n_expert, -1);
        int32_t vram_slot = 0;
        for (size_t e = 0; e < static_cast<size_t>(n_expert); ++e) {
            if (storage.resident(e).host != nullptr) {
                ins.push_back(e);
                res_row[e] = -1;          // RAM-resident: eligible for CPU L3 prefetch
            } else {
                outs.push_back(e);
                res_row[e] = vram_slot++; // VRAM-resident
            }
        }
        std::shuffle(ins.begin(), ins.end(), rng);
        std::shuffle(outs.begin(), outs.end(), rng);

        ExchangeStorage::View before[spare_count];
        ExchangeStorage::View staged[spare_count];
        for (size_t q = 0; q < spare_count; ++q) {
            before[q] = storage.resident(ins[q]);
            staged[q] = storage.spare(q);
            require(before[q].host != nullptr && staged[q].host != nullptr, "missing swap buffer");
            // Simulate completed D2H eviction into spare(q).
            std::memcpy(staged[q].host, reference[outs[q]].data(), blob_bytes);
        }

        // Launch asynchronous L3 prefetch reading all RAM-resident buffers, including ins[q].
        pool.prefetch_next(pfq, x.data(), res_row.data());

        // Enforce the ExchangeStorage::commit completion contract: drain L3 prefetch before
        // committing ownership flips and reusing the recycled spare buffers.
        pool.drain_prefetch();

        for (size_t q = 0; q < spare_count; ++q) {
            require(storage.commit(ins[q], outs[q], q, staged[q].host, blob_bytes),
                    "exchange rotation commit failed");
            const ExchangeStorage::View recycled = storage.spare(q);
            require(recycled.host == before[q].host && recycled.device == before[q].device,
                    "incoming buffer was not recycled as spare");
            // Immediately overwrite the recycled spare (simulating the next round's D2H write).
            // Under TSan, any undrained prefetch worker still reading before[q].host races here.
            std::memset(recycled.host, static_cast<int>((round + q) ^ 0xa5u), blob_bytes);
        }

        // Verify ownership uniqueness and integrity of all resident buffers.
        std::set<uint8_t*> live;
        for (size_t e = 0; e < static_cast<size_t>(n_expert); ++e) {
            if (auto* p = storage.resident(e).host) {
                require(live.insert(p).second, "two experts share storage");
                require(std::memcmp(p, reference[e].data(), blob_bytes) == 0,
                        "resident expert bytes corrupted");
            }
        }
        for (size_t q = 0; q < spare_count; ++q) {
            require(live.insert(storage.spare(q).host).second, "spare aliases live expert");
        }
        require(live == original, "storage leaked or duplicated");
    }

    pool.drain_prefetch();
    require(storage.exchanges() == rounds * spare_count, "unexpected exchange count");
    require(std::all_of(arena.begin(), arena.begin() + guard, [](uint8_t b) { return b == 0xcd; }) &&
            std::all_of(arena.end() - guard, arena.end(), [](uint8_t b) { return b == 0xcd; }) &&
            std::all_of(spare.begin(), spare.begin() + guard, [](uint8_t b) { return b == 0xef; }) &&
            std::all_of(spare.end() - guard, spare.end(), [](uint8_t b) { return b == 0xef; }),
            "guard bytes overwritten");
}

}  // namespace

int main() {
    try {
        exercise_exchange_prefetch_drain(/*n_workers=*/2, /*rounds=*/128);
        exercise_exchange_prefetch_drain(/*n_workers=*/4, /*rounds=*/128);
        std::printf("exchange_prefetch_drain_test: PASS (256 rounds across 2 and 4 workers)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exchange_prefetch_drain_test: FAIL: %s\n", e.what());
        return 1;
    }
}
