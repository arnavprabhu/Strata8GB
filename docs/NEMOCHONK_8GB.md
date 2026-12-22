# NemoChonk-Nano-95B-A7B on an 8 GB Laptop (`Strata8GB`)

`Strata8GB` tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`main` at `1503ce9f3`, source version `0.1.85` in `engine/CMakeLists.txt`). Upstream engine documentation lives in [docs/NEMOCHONK.md](NEMOCHONK.md); this page covers 8 GB laptop measurements, the default upstream engine vs. opt-in local fork `--build`, and the opt-in `NCX_*` prefill switches added in commit `c1166b04f`.

---

## Upstream Baseline on an 8 GB Laptop

NemoChonk Nano runs on an 8 GB graphics card. It is slow, because most of the model cannot fit in video memory: the
Compact pack is 35.5 GiB, the card holds the 4.3 GiB trunk and a few hundred experts, RAM holds most of the rest,
and the remainder is read from the SSD while it runs.

Measured on 2026-12-19 on an RTX 4070 Laptop GPU (8 GB, `sm_89`), Intel Core i9-13900H, 30 GiB RAM and a Samsung
990 EVO Plus SSD (NVIDIA driver `595.112.07`). The engine was the signed `strata-nemochonk` `0.1.85` and a local build
of the same source (both gave the same speed: 12.93 and 12.94 tok/s). The Compact pack and its tokenizer came from
`strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` (all SHA-256 sums matched). 21.7 GiB of experts were pinned in
RAM; the rest of the pack (about 9.5 GiB) was read from the SSD. The page cache was emptied before every run.

### Default install (signed upstream `strata-nemochonk`)

By default, setup downloads the signed upstream `strata-nemochonk` component and writes
`"engine_origin": "upstream_prebuilt"` to `strata-nemochonk-<model>.json`:

```sh
./setup.sh --family nemochonk --model Compact --context 64k --vision off --yes
```

Or with the Terminal launcher:

```sh
python terminal/strata.py launch --family nemochonk --model compact --context 64k --vision off --yes --no-tui
```

Use `--model-path FOLDER` (or `--gguf-dir FOLDER` with `setup.sh`) if you already have the files.

### Speed (upstream baseline)

Server numbers: four chat prompts × 256 tokens, greedy, reasoning off, each run started with an empty page cache.

| Context | Decode (tok/s) | Prefill, 5.4K-token prompt (tok/s) | Experts in video memory |
| --- | ---: | ---: | ---: |
| 128K (the default) | 11.4 / 12.0 / 12.1 | 84.8 / 87.8 / 86.5 | 156 |
| **64K** | **13.3** | **89.6** | **347** |

Engine bench (`ncx bench`, one prompt, 512-token prefill then 256 decoded tokens):

| Context | Decode (tok/s) | Runs |
| --- | ---: | ---: |
| 128K | 15.5 median (13.8–16.0) | 9 |
| **64K** | **17.75 median (17.6–18.0)** | 3 |
| 32K | 17.1 median (16.1–18.0) | 4 |

A shorter context leaves more video memory for experts, so fewer are computed on the CPU or read from the SSD. **64K
is the best setting on an 8 GB card**: about 10% faster in the server and 14% in the engine bench than 128K. 32K
holds more experts but is no faster than 64K. Use 128K only if you need prompts longer than about 64K tokens.

First token of a long prompt: a 32K-token prompt took about 6 minutes to read (90 tok/s), a 62K-token prompt about
12 minutes (86–91 tok/s). The SSD sets this speed.

### Long prompts (upstream baseline)

At 64K, with two hidden facts in a long document (at 25% and 75% of its length):

| Prompt | Found |
| --- | --- |
| 32,373 tokens (50% of 64K) | 2 of 2 |
| 61,666 tokens (95% of 64K) | 1 of 2 |

The same 61,666-token document at 128K gave the same answer (1 of 2, the same wrong value), so the miss comes from
the model or the Compact pack at that length, not from the 64K setting. The larger Ultra pack (47.2 GiB) was not
tested on this machine.

### What did not help (8 GB card, same machine)

| Setting | Result |
| --- | --- |
| DMTP5 drafter (`--dmtp5 FILE --spec 1`) | Does not start: with the drafter there is no video memory left for experts (8.49 GiB needed at 128K, 7.86 GiB at 64K, of 7.62 GiB). Setup already leaves it off on small cards. |
| 16 CPU expert threads (`NCX_CPU_EXPERTS=16`, default 10) | No change (inside run-to-run noise, two tries). |
| Never moving CPU experts to video memory (`NCX_CPU_ADMIT=1000`) | No change. |
| Reading cold experts ahead of time with `madvise(MADV_WILLNEED)` (a test build, not kept) | Decode: no change. Prefill: 3–11% slower, every run. |

With more free RAM than the 21.7 GiB used here, less is read from the SSD and it should run faster; that was not
measured.

---

## Opt-In Local Fork Build (`--build`) & `NCX_*` Prefill Switches

Commit `c1166b04f` adds six opt-in `NCX_*` environment switches to `engine/src/nemochonk/ncx/` for parallel SSD prefill reads and compact/aliased borrowed-arena prefill scratch.

> **Unverified gate status:** Commit `c1166b04f` was measured only with `ncx bench` on CUDA (`sm_89`). The server harness, 32K/62K needle gate, greedy token diff vs. baseline, HIP/SYCL builds, and Qwen4 check were **not run**. Because those validation gates have not passed yet:
> - `setup.sh` keeps the signed upstream `strata-nemochonk` binary (`"engine_origin": "upstream_prebuilt"`) as the default unless `--build` is passed.
> - All six `NCX_*` switches stay **opt-in and off by default** and are never written into generated NemoChonk run configs.
> - Local NemoChonk fork builds are **CUDA-only** (HIP and SYCL local builds are out of scope).

### Building the local fork binary

Pass `--build` to compile `engine/src/nemochonk/CMakeLists.txt` (target `ncx`, installed as `strata-nemochonk`) into `terminal/engine-nemochonk/`, write `BUILD.json`, and record `"engine_origin": "fork_local"` in `strata-nemochonk-<model>.json`:

```sh
./setup.sh --family nemochonk --model Compact --context 64k --vision off --build
```

When an installed NemoChonk run config points to `engine-nemochonk/`, `./setup.sh --update` checks `engine/src/nemochonk/` and rebuilds `engine-nemochonk/` only when sources changed (or when `--build` is passed), without installing build tools automatically. If no installed config points to `engine-nemochonk/`, `--update` skips rebuilding it.

### Opt-in `NCX_*` switches (`engine/src/nemochonk/ncx/ncx_main.cu`)

| Switch | Type / Default | Effect |
| --- | --- | --- |
| `NCX_SSD_PAR` | int, off (`0`, range `0..64`) | Worker thread count for parallel SSD slab `pread`s in pool prefill (`pf_issue`); queues pinned-RAM H2D copies first, then reads SSD-resident slabs in parallel into the pinned staging ring (`h_stage`). |
| `NCX_NSTAGE` | int, unset (`32` when `NCX_SSD_PAR > 0`, clamped `16..NSTAGE_MAX`) | Overrides the pinned host staging ring slot count (`tier.nstage`) used for SSD expert slab reads. |
| `NCX_SSD_NOSORT` | flag, off (unset = sort on) | Disables file-offset sorting of SSD prefill reads within each `NCX_SSD_PAR` wave (sorting is enabled by default when `NCX_SSD_PAR > 0` to reduce NVMe seek/FTL churn). |
| `NCX_PP_COMPACT` | flag, off (`0`) | With borrowed big-chunk prefill (`NCX_PP_CHUNK`) and `grouped_i8`, skips `xs.a` and sizes `xs.h`/`aq`/`as` to the group pair cap, indexing compactly by `[0, np)`. |
| `NCX_PP_GRPCAP` | int, `2048` (min `512`, used when `NCX_PP_COMPACT=1`) | Group pair cap for compact `grouped_i8` prefill scratch allocation. |
| `NCX_PP_ALIAS` | flag, off (`0`) | Aliases mutually exclusive borrowed-arena prefill scratch buffers (`d_shared_inter`, `d_dense_inter`, `d_gdp_*`, `d_dsa_*/d_idx_*/d_split_*`, `xs.y`) and steps chunk size down by 256 above 2048. |

### Preliminary `ncx bench` measurements (`c1166b04f`, unverified gates)

Measured on the same RTX 4070 Laptop 8 GB (`sm_89`, i9-13900H, 30 GiB RAM, Samsung 990 EVO Plus, Compact `.strata`, `CTX=65536`, `--ram-gib 21.5`, cold page cache, `ncx bench` only):

- 4K prefill baseline (`Tmax=512`, QD1): `79.6–84.1 tok/s` (`48.73–51.45 s`)
- `+ NCX_PP_CHUNK=1024 NCX_PP_STAGE=16 NCX_PP_FRAC=0.95`: `126.2–134.5 tok/s`
- `+ NCX_SSD_PAR=16`: `177.2–178.3 tok/s` (`22.97–23.11 s`)
- `+ NCX_PP_COMPACT=1 NCX_PP_CHUNK=2048`: `290.7–291.3 tok/s` (`14.06–14.09 s`)
- `+ NCX_PP_ALIAS=1 NCX_PP_CHUNK=4096 NCX_PP_GRPCAP=1024 NCX_PP_STAGE=16`: `467.8 tok/s` (`8.76 s`, 5.6× baseline); 8K prefill with `NCX_PP_STAGE=0`: `472.8 tok/s` (`17.32 s`)
