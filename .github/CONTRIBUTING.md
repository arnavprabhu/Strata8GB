# Contributing to Strata

**AI assistance is welcome only when a human contributor understands every changed line, ran the checks themselves, and supplies real evidence.**

These rules apply to issues, pull requests, benchmark reports, and any coding agents helping prepare them. You must be able to explain every changed line and answer review questions directly.

## Fast-Track Checklist

Small, well-evidenced PRs get reviewed and merged fast:

- [ ] **Title prefix:** Starts with `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, or `[Other]`.
- [ ] **Focused scope:** One problem, one engine or component (`<= 15` files and `<= 600` lines, or linked to a maintainer-approved issue).
- [ ] **Cleanroom verified:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or non-commercial (`MITNC-1.0`) code (`tools/check_no_ggml.py`, `tools/check_no_mmq.py`).
- [ ] **Before/after proof:** Exact commands, commit SHAs, hardware/OS, and observed results (including both decode and prefill for performance changes, and Golden-36 KLD/parity for quant/numerics changes).
- [ ] **Full PR template:** [.github/pull_request_template.md](pull_request_template.md) filled in completely and in order — never deleted or replaced with a custom summary.

## Hard Scope and Architecture Guardrails

- **Single-Engine Fence:** One problem, one area or model engine per PR (`engine/src/<family>`). Never modify unrelated engines or regress their speed, memory behavior, or outputs.
- **100% Cleanroom:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or non-commercial (`MITNC-1.0`) code. Check sources with `python tools/check_no_ggml.py --sources`, and check built binaries with `python tools/check_no_ggml.py <binary>` and `python tools/check_no_mmq.py <binary>`.
- **No Unapproved Mega-Refactors or New Backends:** Multi-PR architectural rewrites, new model families, new GPU backends, or changes to defaults require maintainer scope approval in an issue **before** writing code. PRs touching more than **15 files** or **600 lines** without a linked, scope-approved issue will be flagged by the intake bot or closed without review.
- **One Clean Fast Path:** Keep one clear path per target architecture. No env-var tuning soup, dead code, speculative abstractions, or compatibility shims. Defaults change only with measured multi-run proof. Experimental or KLD-changing paths stay strictly opt-in.
- **Decode Comes First:** Every prefill or scheduling optimization must also report decode numbers on the same hardware so decode never silently regresses.

## Before starting

> **Strata8GB fork routing:** For issues, pull requests, and benchmark reports affecting **Strata8GB** (its 8 GB optimizations, fork build scripts, or fork docs), open them on **[arnavprabhu/Strata8GB](https://github.com/arnavprabhu/Strata8GB/issues)** rather than upstream `Niko1221/Strata`. File upstream only when you have reproduced the problem on an unmodified upstream build.

1. Search [issues](https://github.com/arnavprabhu/Strata8GB/issues) and
   [pull requests](https://github.com/arnavprabhu/Strata8GB/pulls), including closed discussions. Add new evidence to an
   existing thread when it covers your problem.
2. Read [AGENTS.md](../AGENTS.md) and the documentation for the component you want to change.
3. Get maintainer agreement on scope in an issue before substantial features, refactors, new backends, architecture
   changes, or changes to defaults. Describe the user problem, proposed behavior, and tradeoffs first. Agreement on
   scope does not guarantee a merge. Focused bug fixes and benchmark reports can go straight to a PR.
4. Keep one problem per PR. Update the existing PR after feedback — do not open competing attempts for the same change,
   and do not force-push or rewrite history after review begins.

Do not resubmit a declined proposal under a different title or through another agent. If new evidence changes
the situation, bring it to the original discussion and let a maintainer decide whether to reopen it.

## Report a problem people can investigate

Use the matching [issue form](https://github.com/arnavprabhu/Strata8GB/issues/new/choose). A bug report should include:

- The affected area and model/engine family.
- The smallest steps or command that reproduce the problem, and the expected vs. actual behavior.
- Strata version or commit SHA, OS, GPU and VRAM, system RAM, and relevant model, quantization, and configuration.
- The exact error and sanitized logs (remove API keys, passwords, and private content).
- Honest reproduction status. Label a finding based only on reading code or running a scanner as
  **unconfirmed static analysis**, and explain the suspected path without presenting it as an observed failure.

Do not invent reproduction steps, errors, affected hardware, or severity. Do not file batch issue dumps from automated
repository scans. Consolidate related findings, confirm their real-world effect, and submit only useful, verified
evidence. Feature requests should explain a concrete user need and the current workaround. Questions should say what
you tried and where you got stuck.

Example structure, with placeholders replaced by actual observations:

```text
Problem: <one observed behavior>
Environment: <commit or Strata version, OS, GPU/VRAM, RAM, model/quant, relevant settings>
Reproduce: <exact command or short sequence>
Expected: <documented or intended behavior>
Actual: <observed behavior and exact error>
Evidence: <sanitized log attachment>
Reproduction status: <reproduced locally OR unconfirmed static analysis>
```

## Titles

Every issue and pull request title starts with its area in square brackets, then a short description: `[Engine]`, `[GUI]`, `[TUI]`,
`[Benchmark]`, `[Docs]` or `[Other]`. For example `[Engine] fix decode stop on long prompts` or `[GUI] keep the model list after a tab
switch`. The issue forms ask for the area and a CI check fails when the prefix is missing.

## Prepare a focused pull request

Fill out [pull_request_template.md](pull_request_template.md) **in full and in order**. Lead with the problem and resulting
behavior, not a file-by-file narration or an AI-generated diff summary. For sections that truly do not apply, keep the
heading and write `n/a — <reason>` (never bare `n/a` or deleted headings).

- Keep unrelated formatting, cleanup, dependency changes, and speculative helper scripts or abstractions out of the PR.
- Add documentation only where it changes what a user or developer needs to know. Avoid repeated summaries,
  speculative roadmaps, and generated documentation with no actionable information.
- Preserve existing behavior outside the intended change. New features are opt-in and must leave the default path
  unchanged unless explicitly approved and proven faster.
- Read the complete diff, including generated files, before submitting. Remove debugging output, secrets,
  private paths, and accidental files.
- Prefer a small, targeted regression check over tests that merely restate the implementation. Documentation-only
  changes need link, manifest, and consistency checks (`python tools/check --only docs`); they do not require GPU builds.

## Strict Evidence and Quality Standards

- **Exact validation records:** List exact commands, the commit SHA or Strata version, OS, GPU/VRAM, and observed
  outcomes. Keep **Passed**, **Failed**, and **Not run** separate. Include relevant output or a log attachment. A
  suggested command is not proof it passed, and a CI run on an earlier revision does not validate new commits.
- **Performance PRs (ABBA required):** Performance claims require same-hardware, same-day before/after (**ABBA**) runs
  naming the exact baseline commit SHA and candidate commit SHA, exact commands, GPU/VRAM/OS, **both decode and prefill
  numbers**, and raw output/logs. Sanity-check results against GPU memory bandwidth and report run-to-run variance and
  any failed runs. One fast run does not justify changing a default or claiming a speedup for other hardware. Follow
  [COMMUNITY_BENCHMARKS.md](../docs/COMMUNITY_BENCHMARKS.md) (and the draft
  [BENCHMARK_PROTOCOL.md](../docs/BENCHMARK_PROTOCOL.md) once activated).
- **Numerics and Quantization PRs (Golden-36 + parity required):** Any change affecting quantization, dequantization,
  kernels, sampling, or numerical precision requires full **Golden-36** KLD/top-1 results vs. BF16 plus greedy and
  speculative-drafting lossless parity checks — smoke tests alone are not sufficient. Anything that materially hurts
  Golden-36 KLD/top-1 vs. BF16 stays strictly opt-in.
- **Real Hardware vs. Compile:** Build every backend a code change touches (CUDA, HIP, SYCL, Metal) before asking for
  review. Report compilation separately from real-hardware execution. A mock, static check, or clean compile does not
  prove GPU correctness. If you cannot build every touched backend or run on real target GPU hardware, keep the PR as
  a **Draft**, list every missing build or hardware check under **Not run**, and ask for targeted testing in the thread.

Example PR body (replace every placeholder with real observations):

```text
## Problem and result
<trigger; exact behavior before and after the change>

## Related discussion
<issue URL or #number and scope agreement, or "n/a — standalone bug fix">

## Scope and cleanroom
<touched engine/area only; check_no_ggml.py --sources and check_no_mmq.py results; AI assistance and human review>

## Approach
<why this fix; compatibility effects; why no unrelated engines were touched>

## Validation
**Passed:** <exact command, commit SHA, GPU/VRAM/OS, observed result/log>
**Failed:** <exact command and failure, or "none observed">
**Not run:** <check, reason, and what remains unverified>

## Quality and parity
<Golden-36 KLD/top-1 and greedy/speculative parity results, or "n/a — docs only">

## Limits
<known limitations or remaining work, or "n/a — self-contained docs update">
```

## Run the whole check before you merge

`python tools/check` runs what GitHub's **Checks** workflow runs (Linux, Windows and macOS), one step at a time, and prints one table of
passed, failed, skipped and not run. Run the **whole** step set, or at least every step your change can reach, on the platforms that differ:

| Step | What it runs |
|---|---|
| `py-tests` | `pytest terminal/tests` (without `snapshot`) |
| `py-serve` | `pytest terminal/serve` |
| `py-tools` | `pytest terminal/tools/test_*.py tools/test_*.py`, `terminal/strata_control`, `tools/packaging/release`, `terminal/tools/image/gate`, `tools/hy4_flash/test_clean_gate.py` |
| `rust-test` | `cargo test` in `terminal/crates/strata-gguf-preflight` and `app/desktop/src-tauri` (needs Rust; on Linux also the GTK and WebKit2GTK dev packages) |
| `host-typecheck`, `host-test`, `host-build` | `npm run typecheck`, `npm test`, `npm run build` in `app/host` |
| `cmake-cpu` | the CPU CMake preset (MSVC on Windows), build and CTest |
| `cmake-metal`, `cuda-compile`, `hip-compile` | the engine without the Qwen4 shape for Metal (macOS), CUDA and AMD: compile and link only; "not run" (with the reason) where the toolkit is missing |
| `snapshot`, `docs` | the config snapshot (needs Node 24) and the documentation checks (including `tools/check_no_ggml.py --sources`) |

- Running only the test folder next to the code you changed is not enough. A switch, a default, a model table or a data file
  (for example a model's release word) changes tests in `terminal/tools`, `terminal/serve` and `app/host` too. A red check on `main` that
  nobody looks at is worse than none: when a push goes red, fix the cause or the wrong test in the next change.
- A test that is wrong for one platform is fixed for that platform (a fixture that describes the Linux PC pins it, a Windows
  checkout reads its files with CRLF line ends). Never delete or skip a test to get green, and say in the commit why a test changed.
- Windows: use a checkout with `core.autocrlf=true` (GitHub's runner has it) and the MSVC compiler; `python tools/check --only py-tests --shard 1/4`
  runs a quarter of the test files for a machine that only allows short jobs. macOS: `py-tools` and the host steps (Chrome or Edge installed).
- Report what you ran: the command, the platform and the table it printed.

## GitHub Actions in the Strata8GB fork

This section is about the Strata8GB fork only. Two things decide what runs on GitHub, and they are separate:

- **The workflow files** in `.github/workflows/` are tracked in git. A pull request changes them like any
  other file, and the contract test below checks them.
- **The repository setting** (Settings → Actions → General) decides whether GitHub runs any of them. It is not in git, and a pull
  request cannot change it. **Actions are turned off for this repository** (checked through the GitHub API on 2026-12-12). While
  they are off, no workflow runs, a pull request shows no checks, and the per-workflow "active" state in the Actions list changes
  nothing. Run `python tools/check` yourself and put its table in the pull request.

The fork keeps two workflows. Both run on pushes to `main`, on every pull request (no path filter) and by hand
(`workflow_dispatch`). Both have `permissions: contents: read`, run on GitHub-hosted `ubuntu-24.04`, check out with
`persist-credentials: false`, read no secrets, publish no image or release (a failed job keeps its logs as a run artifact for 7 days), and call `python tools/check --strict`, so a step that cannot start
fails instead of passing quietly.

| Workflow | Name | Runs |
|---|---|---|
| [`check.yml`](workflows/check.yml) ([#34](https://github.com/arnavprabhu/Strata8GB/pull/34)) | Checks | One job per entry: `docs`, `cmake-cpu`, `py-tests`, `py-serve`, `py-tools`, `rust-test`, `app-gate`, and `host-typecheck,host-test,host-build,snapshot` together. That is every step plain `python tools/check` runs, except `py-optional` (it needs torch, which is several GB). Linux only: the Windows and macOS notes above describe upstream's Checks. |
| `ci.yml` ([#33](https://github.com/arnavprabhu/Strata8GB/pull/33)) | Sanitizers | `cmake-tsan` and `cmake-asan-ubsan`, one job each. These steps are opt-in: plain `python tools/check` does not run them; `--only` does. The job installs `ninja-build` and `ccache`. |

Upstream's other workflows are not in the fork: the triage bots (`intake.yml`, `reopen.yml`, `title-area.yml`), the self-hosted
Intel runner (`intel-runner.yml`), the GHCR image publisher (`docker-images.yml`), and the Windows, macOS, GPU and other matrices
(`backends.yml`, `docs.yml`, `metal-build.yml`, `scripts-test.yml`, `snapshot.yml`, `terminal-minimal-server.yml`,
`terminal-portable-monitor.yml`). Without `title-area.yml`, nothing checks the title area here; the [title rule](#titles) still applies.

`terminal/tests/terminal/test_fork_ci_contract.py` pins this. It reads the YAML and runs nothing on GitHub, and it is part of the
`py-tests` step. It fails when:

- `check.yml` is missing, or `intake.yml`, `reopen.yml`, `title-area.yml`, `intel-runner.yml` or `docker-images.yml` exists (the
  other upstream files are not named; a workflow added back must pass every rule below);
- any workflow has a trigger other than `push` to `main`, `pull_request` or `workflow_dispatch`, permissions other than
  `contents: read` (job-level permissions may only be `read` or `none`), a runner that is not `ubuntu-<n>` or is self-hosted, the text
  `secrets.`, a publishing command, or a checkout that keeps its credentials;
- `check.yml` leaves out a default `tools/check` step other than `py-optional`, runs a step twice, drops `--strict`, uses `--skip`,
  `--shard` or `continue-on-error`, or lacks the Python, pip packages, Node or time a step needs;
- any `tools/check` call in any workflow drops `--strict`, or a sanitizer step (`cmake-tsan`, `cmake-asan-ubsan`) does not run in exactly
  one job across all workflows;
- where `tools/check` has the GPU steps `cmake-cuda` and `cmake-hip` ([#37](https://github.com/arnavprabhu/Strata8GB/pull/37)): a workflow
  runs one of them or passes `--device-tests`, or `check.yml` runs a sanitizer step. The GPU steps are opt-in and local-only: they need
  `nvcc` or `hipcc` (and a GPU for `--device-tests`), which a GitHub-hosted runner does not have.

Run it alone with `python -m pytest terminal/tests/terminal/test_fork_ci_contract.py`. Run a sanitizer step with
`python tools/check --strict --only cmake-tsan` or `--only cmake-asan-ubsan` (they use GCC or Clang `-fsanitize` flags, so not MSVC).
Where they exist, run the GPU steps on your own machine with `python tools/check --only cmake-cuda` or `--only cmake-hip`.

## AI-Assisted Work and Anti-Slop Policy

AI coding tools are welcome **only** when the human contributor:

1. Reads and understands every changed line in the diff.
2. Runs the build, test, and benchmark commands themselves on real hardware (or marks the PR **Draft** when hardware is unavailable).
3. Fills out [pull_request_template.md](pull_request_template.md) **in full and in order** (writing `n/a — <reason>` for untouched sections; never deleting headings or replacing the template with a custom AI summary).
4. Verifies every claim against source code, actual command output, or a cited primary reference.

The following are strictly prohibited and may be closed without review:

- **Unconfirmed batch static-analysis issue dumps** generated by scanning the repository and filing speculative issues one by one.
- **Fabricated logs, invented measurements, or unverified pass claims**, including presenting an agent's confidence or another model's approval as validation.
- **Unsolicited mega-PRs or speculative rewrites** touching many files/engines without prior scope agreement in an issue.
- **Resubmitting declined ideas** under new titles, new accounts, or another agent.

Maintainers may request a smaller change, convert a PR to draft, or close a submission that lacks evidence,
duplicates existing work, violates the single-engine fence, or ignores agreed scope. A small, understandable
contribution with honest limits is far easier to review and merge.

## Share a benchmark

A results-only PR should contain the human report, raw measurements, sanitized configuration, and supporting
logs. Keep it separate from engine changes and include poor results and failed requests.

The [current community benchmark guide](../docs/COMMUNITY_BENCHMARKS.md) remains available for measurements made
with today's tools. The [new protocol](../docs/BENCHMARK_PROTOCOL.md) defines the draft standard and future approval
workflow. Its draft status must remain visible: existing reports are not automatically standard or approved.
