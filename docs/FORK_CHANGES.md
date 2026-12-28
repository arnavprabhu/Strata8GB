# Strata8GB Fork Changes (Over Upstream `Niko1221/Strata`)

This page collects the fork-specific behavioral notes that differ from upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`main` at `1503ce9f3`, source version `0.1.85`) so upstream documentation pages under `docs/` stay clean and merge-conflict-free.

- **Install, update, and `strata launch` registration:** [docs/FORK_INSTALL.md](FORK_INSTALL.md)
- **Qwen4 8 GB benchmarks, build presets, and `iq4-256k` profile:** [docs/QWEN4_8GB.md](QWEN4_8GB.md)
- **NemoChonk 8 GB notes and `NCX_*` switches:** [docs/NEMOCHONK_8GB.md](NEMOCHONK_8GB.md)
- **Generated fork settings reference (all non-retired fork switches):** [docs/SETTINGS_FORK.md](SETTINGS_FORK.md)

---

## Default-on fork behaviors (and `=0` opt-outs)

Four engine behaviors are enabled by default in Strata8GB relative to upstream `1503ce9f3`; each can be disabled with `=0`:

1. **`STRATA_KQ256` multi-token AVX2 CPU expert kernels** (`engine/src/kernels/cpu/native_expert.cpp`, `engine/src/kernels/cpu/kq_dots_avx2.cpp`)
   - Upstream keeps `STRATA_KQ256` opt-in (`STRATA_KQ256=1`) for `Q4_K` / `Q5_1` / `Q8_0`.
   - Strata8GB replaces `kq_dots_avx2.cpp` with register-tiled `NT=1..4` multi-token AVX2 kernels covering all five formats (`Q4_K`, `Q5_K`, `Q6_K`, `Q5_1`, `Q8_0`) and enables them **by default** from `STRATA_KQ256_MIN` tokens per expert (default `2`).
   - They are bit-exact against ggml's per-token dot; setting **`STRATA_KQ256=0`** turns them off and restores the per-token `dot_x4`/`dot` path.
   - Measured with `kq_cpu_bench` on an i9-13900H: 1.1–1.4× expert-row throughput at 2 tokens per expert and 1.1–1.75× at 4 tokens (one thread). One token per expert (most of decode) does not use them.

2. **`STRATA_SLOT_VRAM_RESERVE_MIB` pre-carve `--batch` VRAM admission clamping** (`engine/include/strata/core/batch_vram_budget.hpp`, `engine/src/program/generate.cpp`)
   - Enabled **by default** when `--batch` is active (`o.batch > 0`; single-session runs with `o.batch == 0` are unchanged).
   - Clamps `--batch` slot counts before `cudaMalloc` using per-stage free VRAM, the Windows WDDM safety floor / `--vram-reserve-mib`, late-allocation allowance, and downstream drafter/output-head/prefill estimates so multi-session startups clamp cleanly instead of OOMing or paging.
   - Setting `STRATA_SLOT_VRAM_RESERVE_MIB=<MiB>` overrides the base reserve floor in MiB; setting **`STRATA_SLOT_VRAM_RESERVE_MIB=0`** disables the pre-carve check.

3. **`STRATA_L32_SAFE_LOW_VRAM` low-VRAM safety reserve in `strata-ling32`** (`engine/include/strata/ling32/ling32_tier_planner.hpp`, `engine/src/ling32/ling32_main.cpp`)
   - Enabled **by default** on `<= 9 GiB` GPUs: retains the 600 MiB VRAM safety reserve, full `vram_fixed`, and 2.5% allocator margin, and propagates `plan.vram_reserve` to runtime `make_room()` / `kv_grow_staged()` on Linux (`> 9 GiB` GPUs retain tight-pool mode).
   - Setting **`STRATA_L32_SAFE_LOW_VRAM=0`** restores tight-pool planning and a 0 MiB default Linux runtime reserve; `STRATA_L32_ALLOC_MARGIN_MB` remains the highest-precedence runtime override.

4. **`STRATA_L32_CGROUP_RAM_LIMIT` Linux cgroup RAM clamping in `strata-ling32`** (`engine/include/strata/ling32/ling32_tier_planner.hpp`, `engine/src/ling32/ling32_main.cpp`)
   - Enabled **by default** on Linux: clamps `/proc/meminfo` `MemAvailable` to cgroup v2/v1 available memory headroom when a container or slice limit is active (unlimited cgroups fall back to host `MemAvailable`).
   - Setting **`STRATA_L32_CGROUP_RAM_LIMIT=0`** disables cgroup clamping.

---

## Engine & tuning changes (relocated from `docs/DETAILS.md`)

### Expert cache adaptation precedence (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`, `STRATA_TINY_CACHE`, `STRATA_ADAPT_MID`)

- `STRATA_TINY_CACHE=1` restores two rules for a VRAM expert cache below **25%** of the experts: dampened swaps (16 below 12.5%, 32 for 12.5–25%, instead of 96) and the top quarter of the resident profile pinned against eviction (or `STRATA_CACHE_PIN_FRAC=<f>`, where `0` disables pinning). Off by default.
- Precedence is resolved once at startup for both `strata serve` and standalone `strata generate` (including blocking/async swaps and PCIe fetch admission):
  1. The three CLI flags (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`) always win.
  2. Below 25% coverage, `STRATA_TINY_CACHE=1` overrides default CUDA `STRATA_ADAPT_MID` unless `STRATA_ADAPT_MID=1` is also set explicitly (in which case `STRATA_ADAPT_MID=1` wins for swaps and a warning is logged).

### Low-RAM arena & GGUF file-cache drop-behind (`STRATA_ARENA_CACHE_DROP_HEADROOM=1`)

- Linux, opt-in (`engine/include/strata/core/page_cache_drop.hpp`, `engine/src/core/expert_source.cpp`): gives the OS file cache of model files back when RAM is short.
- When available RAM at startup is less than the arena and the file cache of the files it reads (about twice the arena) plus 4 GiB, or is unknown, the engine drops pages behind its reads while loading experts (both the expert arena and GGUF expert loads) and releases each model file's cache afterward.
- `STRATA_NO_ARENA_CACHE_DROP=1` still wins and turns it off. Unmeasured, so off by default on every device class (`STRATA_UNBUFFERED_LOAD` does not enable it).

### Decoupled shared-L3 prefetch & hybrid CPU worker count (`STRATA_L3_PF`, `STRATA_POOL_STATIC`, `STRATA_POOL_HYBRID_WORKERS`)

- Setting `STRATA_POOL_STATIC=0` with `STRATA_L3_PF=1` decouples shared-L3 prefetch from static row slices and keeps dynamic `STRATA_POOL_DEP` scheduling so fast P-cores do not stall behind E-cores. `STRATA_POOL_STATIC=0` alone does not change the number of CPU workers.
- Opt-in `STRATA_POOL_HYBRID_WORKERS=1` (`engine/src/kernels/cpu/pool.cpp`, `engine/include/strata/kernels/cpu/pool_plan.hpp`): on a hybrid CPU with more E-cores than P-cores, when set together with `STRATA_POOL_STATIC=0` (both written as numbers) and `STRATA_POOL_DEP` on, raises the default worker count from half of the E-cores to every non-LP E-core (for example, `6P+8E`: `9` to `13` workers). Any other value, or `STRATA_POOL_DEP=0`, keeps the usual count. The 8 GB setup profile never sets it, and `--pool-workers` or `--pool-cores` always take precedence.

### DFlash2 draft-head trim (`STRATA_DF2_MAX_DRAFTS`) and mapped ring (`STRATA_DF2_MAPPED_RING`)

- Opt-in `STRATA_DF2_MAX_DRAFTS=N` (`engine/include/strata/core/dflash2_draft_limit.hpp`): caps the number of DFlash2 draft rows run through the draft head, top-k, and candidate selector to `N` when `1 <= N < ndraft` on non-tree runs. Tree mode ignores it and keeps the full draft count.
- Opt-in `STRATA_DF2_MAPPED_RING=1` (`engine/src/core/dflash2.cpp`): maps the DFlash2 deferred-rows ring in pinned host memory and replays it in contiguous batched runs in `catch_up()`, falling back to the default 8-row replay if mapping fails.

### Linux native kernel AIO for unbuffered reads (`STRATA_DIRECT_FILE_AIO=1`)

- Opt-in on Linux (`engine/src/platform/direct_file.cpp`, `engine/sycl/src/platform/direct_file.cpp`): uses Linux native kernel AIO (`io_setup`/`io_submit`/`io_getevents`/`io_destroy` + `eventfd`) instead of the blocking `pread` thread pool for `O_DIRECT` asynchronous reads (PLE table, SSD expert tiers), with automatic fallback to the POSIX thread pool if `io_setup` fails (for example `EAGAIN` or `ENOSYS`).
- Closing a file takes about 24 ms with it on (`io_destroy`), against 0.1 ms without.
- Measured with a small `DirectFile` benchmark only (no model run): random 4 KiB reads from a 1 GiB file at queue depth 32 on an i9-13900H laptop with a Samsung 990 EVO Plus (ext4, Linux 7.0), two runs on a busy machine: 324K and 359K reads/s against 193K and 176K for the thread pool, at about a quarter of the CPU time. Off by default.

---

## Server & security changes (relocated from `docs/DETAILS.md` and `docs/SAFETY.md`)

### Image source safety and `allow_local_images`

Two checks guard image sources on every request to `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` (`terminal/serve/server.py`, `_no_local_images`):

- **Local files are refused by default.** A plain file path (`C:\pics\a.png`, `/home/me/a.png`) or a `file://` URL returns HTTP 400 (`local image file paths are not allowed: send a data: or http(s):// image URL`) with the same error whether the file exists, is unreadable, or is missing. Terminal chat (`/image <path>`) and the desktop app read files client-side and send `data:` URLs.
- **Image URLs must point to the public internet.** Before connecting, the server resolves the target address and refuses loopback, private-network, link-local, and cloud-metadata addresses (`169.254.169.254`) — including when any resolved address of a hostname is private (`the image URL is not allowed`). It connects to the checked address, re-checks up to 3 redirects, uses no proxy, and returns `the image URL could not be read` on fetch failure. `--offline` refuses every `http(s)` image link.
- **Opt-in local file paths (`--allow-local-images` / `"allow_local_images": true`):**
  - Run config key `allow_local_images` defaults to `false`; only `true` or `false` is accepted (any other value, including `null`, stops startup).
  - Even when enabled, a local path is read only if the client address is `127.0.0.1` or `::1`, the request carries no cross-origin `Origin` header (unless listed in `trusted_origins`), and it carries no proxy/forwarding header (`X-Strata-Remote`, `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `CF-Connecting-IP`, `CF-Ray`, `True-Client-IP`, `X-Real-IP`; empty headers count too). Network paths (`\\host\share`, `//host/share`, `file://host/...`) are never read, and the opt-in does not relax the `http(s)` image-URL check.
  - The desktop app host also checks incoming requests before forwarding to the engine, refuses non-`data:` / non-`http(s):` image sources on remote/shared/tunnel/proxied/cross-origin requests, and tags forwarded remote requests with `X-Strata-Remote: 1`.

### Concurrent MCP tool calls (`"mcp": {"max_concurrency": N}`)

- By default, MCP tool calls in a round run sequentially.
- Opt-in `"mcp": {"max_concurrency": 4}` lets up to `N` calls (`1` to `16`; invalid values stop startup, `1` matches the default) run concurrently. Every call in the round is shown first and each result appears as it finishes, while the model still receives results in its original call order. Stop cancels running calls and skips queued ones. Only enable for tools safe to run side by side.
- Measured with the test server's `sleep` tool (stdio, eight 0.25 s calls in one round, Linux, i9-13900H, three runs): 2.09–2.11 s sequentially vs. 0.30–0.34 s at `max_concurrency: 8`.

---

## Qwen3.6 changes (relocated from `docs/QWEN36.md`)

- **Sampled & penalized MTP drafting (`STRATA_Q36_MTP_SAMPLED=1`):** By default, sampled (`temperature > 0`) and penalized requests on `strata-q36` decode one token per window without MTP proposals. Setting opt-in `STRATA_Q36_MTP_SAMPLED=1` enables MTP drafts for both single-request (`--mtp N`) and batch (`--batch-mtp`) serving while preserving exact host-verified output distributions: single-request decoding verifies each row against host logits and the rolling reply history (penalized greedy when `temperature <= 0`, exact speculative rejection sampling via `spec_row()` when `temperature > 0`), and batch `--batch-mtp` verifies row `r0` on the host and samples the accepted bonus token at row `r0 + 1` with the updated reply history. Unpenalized greedy requests stay on the zero-copy GPU argmax path either way.

---

## Docker image publishing (relocated from `docs/DOCKER.md`)

- Strata8GB does not ship an automated GHCR image-publishing workflow (`.github/workflows/docker-images.yml` is intentionally removed). Maintainers build and publish release images manually with [tools/docker/publish.sh](../tools/docker/publish.sh) — see [docs/FORK_INSTALL.md](FORK_INSTALL.md#building-and-publishing-docker-images-maintainers).
