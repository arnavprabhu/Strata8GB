# Install and Update Strata8GB (Fork Guide)

Strata8GB publishes its 8 GB VRAM engine patches as source code in [arnavprabhu/Strata8GB](https://github.com/arnavprabhu/Strata8GB). It does not publish signed binary releases.

> **Important:** The upstream desktop app installers (`Niko1221/Strata/releases`), one-line installers (`install.sh` / `install.ps1`), and `strata update` feed serve unoptimized upstream `Niko1221/Strata` binaries that **omit Strata8GB's 8 GB engine patches**. To get Strata8GB's optimizations, install and update from a source checkout using the steps below.

---

## First-time install (Linux & Windows)

### Linux

```bash
git clone https://github.com/arnavprabhu/Strata8GB.git
cd Strata8GB
./setup.sh
```

To target an 8 GB model directly:

```bash
# Qwen4-35B-A3B UD-IQ4_XS (auto-compiles engine-q4_lite/ on 8 GB NVIDIA GPUs)
./setup.sh --family qwen4-35b-a3b --model UD-IQ4_XS

# Qwen3.6-35B-A3B UD-Q4_K_XL (auto-compiles engine/ on 8 GB NVIDIA GPUs)
./setup.sh --family qwen36 --model UD-Q4_K_XL
```

NemoChonk-Nano-95B-A7B (Compact, 35.5 GiB) also runs on an 8 GB card, slowly: about 13 tok/s at 64K context on
an RTX 4070 Laptop with 30 GiB RAM. By default, setup downloads the signed upstream `strata-nemochonk` engine
(`"engine_origin": "upstream_prebuilt"`); pass `--build` on CUDA to compile Strata8GB's local fork binary
(`engine-nemochonk/`, `"engine_origin": "fork_local"`) with the opt-in `ncx` prefill switches (`NCX_SSD_PAR`,
`NCX_NSTAGE`, `NCX_SSD_NOSORT`, `NCX_PP_COMPACT`, `NCX_PP_GRPCAP`, `NCX_PP_ALIAS`, off by default pending full gate
validation). Use 64K context on an 8 GB card (about 10% faster than 128K). See
[docs/NEMOCHONK_8GB.md](NEMOCHONK_8GB.md).

```bash
# Default (signed upstream strata-nemochonk):
./setup.sh --family nemochonk --model Compact --context 64k --vision off --yes

# Opt-in local fork build (CUDA only, compiles engine-nemochonk/):
./setup.sh --family nemochonk --model Compact --context 64k --vision off --build
```

### Windows

```bat
git clone https://github.com/arnavprabhu/Strata8GB.git
cd Strata8GB
START-HERE.bat
```

To target an 8 GB model directly from Command Prompt (in PowerShell, prefix with `.\`):

```bat
START-HERE.bat --family qwen4-35b-a3b --model UD-IQ4_XS
START-HERE.bat --family qwen36 --model UD-Q4_K_XL
```

---

## Automatic local builds, `--build`, and `--use-upstream-prebuilt`

On an 8 GB class discrete NVIDIA CUDA GPU (6.0–9.5 GiB VRAM), source setup compiles the local fork engine automatically when `cmake`, a C++ compiler, and a compatible `nvcc` CUDA toolkit are already installed:

- **Qwen4 `UD-IQ4_XS`** compiles into `terminal/engine-q4_lite/` and applies the 8 GB tuning profile ([docs/QWEN4_8GB.md](QWEN4_8GB.md)). Optional: you can swap `--ple-gguf` to the public `Qwen4-35B-A3B-PLE-Q8_0.gguf` table (`20.27 GiB`) without re-packing for higher PLE precision at 0 extra VRAM — see [Optional: Higher-Precision `Q8_0` PLE Table](QWEN4_8GB.md#optional-higher-precision-q8_0-ple-table-drop-in-swap).
- **Qwen3.6 `UD-Q4_K_XL`** compiles into `terminal/engine/` (or `terminal/engine-cuda12/` for CUDA 12 builds).
- **NemoChonk** defaults to the signed upstream `strata-nemochonk` component (`"engine_origin": "upstream_prebuilt"`). Pass `--build` on CUDA to compile `engine/src/nemochonk/` into `terminal/engine-nemochonk/` (`"engine_origin": "fork_local"`) for the opt-in `ncx` prefill switches ([docs/NEMOCHONK_8GB.md](NEMOCHONK_8GB.md)); HIP and SYCL local builds are not supported.
- **`.strata` builds** (`Compact`, `Balanced`, `Ultra`) and GGUF builds both run on the unified `strata` engine (the legacy `strata-q4-lite` binary was retired upstream; see [docs/QWEN4_35B.md](QWEN4_35B.md)).

Setup records `engine_origin` (`"fork_local"` or `"upstream_prebuilt"`) in the generated `strata-<model>.json` run config so you can always see which engine a model starts.

### When build tools are missing

Setup never installs 8–10 GB of build tools automatically without your consent, and it never silently falls back to an unoptimized upstream binary:

- **Interactive terminal:** Setup lists the exact missing tools (`cmake`, C++ compiler, or `nvcc` version) and asks you to choose:
  1. Install missing build tools and compile locally (`--build`).
  2. Exit so you can install the tools manually.
  3. Continue with the unoptimized upstream prebuilt binary (`--use-upstream-prebuilt`).
- **Non-interactive / `--yes`:** Setup stops with the list of missing tools. Pass `--build` to install build tools and compile locally, or pass `--use-upstream-prebuilt` to explicitly opt into the upstream prebuilt binary.

`--build` and `--use-upstream-prebuilt` cannot be combined.

---

## Updating Strata8GB

Stop any running model first, then pull fork commits and rebuild stale local engines:

- **Linux:** `./setup.sh --update`
- **Windows:** `UPDATE.bat`

`--update` pulls from `arnavprabhu/Strata8GB` and automatically recompiles `engine-q4_lite/` (Qwen4), `engine/` (Qwen3.6), and `engine-nemochonk/` (NemoChonk, only when an installed NemoChonk config points to it) whenever engine sources changed (or when `--build` is passed), without installing build tools automatically.

> **Note about `strata update`:** Running `strata update` or `strata update --check` reads the upstream `Niko1221/Strata` signed release feed (`DEFAULT_FEED`), which does **not** include Strata8GB's engine patches. Use `./setup.sh --update` or `UPDATE.bat` to update a Strata8GB checkout.

---

## Using your local Strata8GB build with `strata launch`

`strata launch` runs engines from Strata's component directory rather than your checkout folder. To use a locally compiled Strata8GB engine with `strata launch` (and the terminal monitor), register your build folder with `strata components add-build`:

```bash
# Register the main engine build (e.g. Qwen3.6 UD-Q4_K_XL)
strata components add-build terminal/engine

# Or register a custom/q4_lite build folder containing strata and BUILD.json
strata components add-build terminal/engine-q4_lite
```

`strata components add-build` verifies that the binary runs on this machine (`strata --version`), copies it into your components folder as an unsigned local build, and sets it as the active engine.

- Check active engines: `strata components engines`
- Switch back to signed upstream engines: `strata components use newest`
- Remove a local build (after switching away): `strata components remove <folder>`

---

## Building and publishing Docker images (maintainers)

Strata8GB does not run an automated GHCR publishing workflow (`docker-images.yml` is upstream-only). Maintainers build and publish release images manually from a release's signed engine packages using [tools/docker/publish.sh](../tools/docker/publish.sh):

1. Make the release first (its `strata-feed.json`, `strata-feed.json.sig`, and engine archives must be on the GitHub release, or in a local release folder passed via `--source`).
2. Run a dry run first without `--push` so every flavor is verified and built locally without publishing:
   ```bash
   tools/docker/publish.sh --release-tag v0.2.20 --image ghcr.io/<owner>/strata
   ```
   Omit `--flavors` to build every flavor the release has a package for, or pass `--flavors cuda13,cuda12` to select specific flavors.
3. Log in to the registry (`docker login ghcr.io`) and run `tools/docker/publish.sh` again with `--push` to publish `ghcr.io/<owner>/strata:0.2.20-<flavor>` and `latest-<flavor>`. Pass `--no-latest` for a pre-release.
4. On the first push, change each package's visibility to Public in repository Packages settings and verify it is linked to the repository.
5. Check a pull from an unauthenticated host: `docker pull ghcr.io/<owner>/strata:0.2.20-cuda13`.

For each flavor, the script runs [tools/docker/fetch-engines.py](../tools/docker/fetch-engines.py) to verify archive size, SHA-256, manifest hash, signature, and file hashes before calling [tools/docker/build.sh](../tools/docker/build.sh) and smoke-checking the built image.

---

## Related fork documentation

- **[docs/FORK_CHANGES.md](FORK_CHANGES.md)** — summary of all Strata8GB behavioral differences over upstream `Niko1221/Strata`.
- **[docs/SETTINGS_FORK.md](SETTINGS_FORK.md)** — generated reference of all non-retired fork environment settings and default overrides.
- **[docs/QWEN4_8GB.md](QWEN4_8GB.md)** — Qwen4-35B-A3B 8 GB benchmarks, build preset, and `iq4-256k` launch settings.
- **[docs/NEMOCHONK_8GB.md](NEMOCHONK_8GB.md)** — NemoChonk 8 GB notes and opt-in `NCX_*` switches.

---

## Reporting Strata8GB issues

Please report bugs or regressions in Strata8GB at [arnavprabhu/Strata8GB/issues](https://github.com/arnavprabhu/Strata8GB/issues) (rather than upstream `Niko1221/Strata`). Include your `engine_origin` value from `strata-<model>.json` and your GPU/RAM specs.
