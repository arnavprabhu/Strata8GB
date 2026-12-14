# Contributing to Strata

**AI assistance is welcome. The contributor is responsible for understanding the change and supplying real evidence.**

These rules apply to issues, pull requests, benchmark reports, and the agents helping prepare them.
You should be able to explain every changed line and answer review questions about it.

## Before starting

1. Search [issues](https://github.com/Niko1221/Strata/issues) and
   [pull requests](https://github.com/Niko1221/Strata/pulls), including closed discussions. Add new evidence to an
   existing thread when it covers your problem.
2. Read [AGENTS.md](../AGENTS.md) and the documentation for the component you want to change.
3. Get maintainer agreement on scope before substantial features, refactors, architecture changes, or changes to
   defaults. Describe the user problem, proposed behavior, and tradeoffs in an issue first. Agreement on scope
   does not guarantee a merge. Focused fixes and benchmark reports can go straight to a PR.
4. Keep one problem per PR. Update that PR after feedback; do not open competing attempts for the same change.

Do not resubmit a declined proposal under a different title or through another agent. If new evidence changes
the situation, bring it to the original discussion and let a maintainer decide whether to reopen it.

## Report a problem people can investigate

Use the matching [issue form](https://github.com/Niko1221/Strata/issues/new/choose). A bug report should include:

- The smallest steps or command that reproduce the problem, and the expected and actual behavior.
- Strata version or commit, OS, GPU and VRAM, and relevant model, quantization, and configuration.
- The exact error and relevant logs, with credentials and private content removed.
- Whether you reproduced it yourself. Label a finding based only on reading code or a scanner as
  **unconfirmed static analysis**, and explain the suspected path without presenting it as an observed failure.

Do not invent reproduction steps, errors, affected hardware, or severity. If you cannot reproduce something,
say what you inspected and what would verify the hypothesis. Feature requests should explain a concrete user
need and the current workaround. Questions should say what you tried and where you got stuck.

Example structure, with placeholders to replace with actual observations:

```text
Problem: <one observed behavior>
Environment: <commit, OS, GPU/VRAM, model/quant, relevant settings>
Reproduce: <exact command or short sequence>
Expected: <documented or intended behavior>
Actual: <observed behavior and exact error>
Evidence: <sanitized log attachment>
Reproduction status: <reproduced locally OR unconfirmed static analysis>
```

## Titles

Every issue and pull request title starts with its area in square brackets, then a short description: `[Engine]`, `[GUI]`, `[TUI]`,
`[Benchmark]`, `[Docs]` or `[Other]`. For example `[Engine] fix decode stop on long prompts` or `[GUI] keep the model list after a tab
switch`. The issue forms ask for the area and a check on the title fails when the prefix is missing.

## Prepare a focused pull request

Lead with the problem and resulting behavior. Explain why the approach is needed, the important limits, and
any compatibility effects. Link the issue and scope agreement when applicable. A file-by-file narration or
an AI-generated summary of the diff is not a substitute for this explanation.

- Keep unrelated formatting, cleanup, dependency changes, and speculative abstractions out of the PR.
- Add documentation where it changes what a user or developer needs to know. Avoid repeated summaries,
  speculative roadmaps, and generated documentation with no actionable information.
- Preserve existing behavior outside the intended change. New features are opt-in; follow the default-path
  and performance requirements in [AGENTS.md](../AGENTS.md).
- Read the complete diff, including generated files, before submitting. Remove debugging output, secrets,
  private paths, and accidental files.
- Prefer a small relevant regression check over tests that only restate the implementation. Documentation-only
  changes need link, example, and consistency checks; they do not require GPU builds.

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
| `snapshot`, `docs` | the config snapshot (needs Node 24) and the documentation checks |

- Running only the test folder next to the code you changed is not enough. A switch, a default, a model table or a data file
  (for example a model's release word) changes tests in `terminal/tools`, `terminal/serve` and `app/host` too. A red check on `main` that
  nobody looks at is worse than none: when a push goes red, fix the cause or the wrong test in the next change.
- A test that is wrong for one platform is fixed for that platform (a fixture that describes the Linux PC pins it, a Windows
  checkout reads its files with CRLF line ends). Never delete or skip a test to get green, and say in the commit why a test changed.
- Windows: use a checkout with `core.autocrlf=true` (GitHub's runner has it) and the MSVC compiler; `python tools/check --only py-tests --shard 1/4`
  runs a third of the test files for a machine that only allows short jobs. macOS: `py-tools` and the host steps (Chrome or Edge installed).
- Report what you ran: the command, the platform and the table it printed.

## GitHub Actions in the Strata8GB fork

This section is about the Strata8GB fork only. Two things decide what runs on GitHub, and they are separate:

- **The workflow files** in `.github/workflows/` are tracked in git. A pull request changes them like any
  other file, and the contract test below checks them.
- **The repository setting** (Settings → Actions → General) decides whether GitHub runs any of them. It is not in git, and a pull
  request cannot change it. **Actions are turned off for this repository** (checked through the GitHub API on 2026-12-12). While
  they are off, no workflow runs, a pull request shows no checks, and the per-workflow "active" state in the Actions list changes
  nothing. Run `python tools/check` yourself and put its table in the pull request.

The fork keeps two active workflows: `fork-check.yml` and `fork-sanitizers.yml`. Both run on pushes to `main`, on every pull request (no path filter) and by hand
(`workflow_dispatch`). Both have `permissions: contents: read`, run on GitHub-hosted `ubuntu-24.04`, check out with
`persist-credentials: false`, read no secrets, publish no image or release (a failed job keeps its logs as a run artifact for 7 days), and call `python tools/check --strict`, so a step that cannot start
fails instead of passing quietly.

| Workflow | Name | Runs |
|---|---|---|
| [`fork-check.yml`](workflows/fork-check.yml) | Checks | One job per entry: `docs`, `cmake-cpu`, `py-tests`, `py-serve`, `py-tools`, `rust-test`, `app-gate`, and `host-typecheck,host-test,host-build,snapshot` together. That is every step plain `python tools/check` runs, except `py-optional` (it needs torch, which is several GB). Linux only: the Windows and macOS notes above describe upstream's Checks. |
| [`fork-sanitizers.yml`](workflows/fork-sanitizers.yml) | Sanitizers | `cmake-tsan`, `cmake-asan-ubsan`, `cmake-tsan-offload`, and `cmake-asan-ubsan-offload`, one job each. These steps are opt-in: plain `python tools/check` does not run them; `--only` does. The job installs `ninja-build` and `ccache`. |

Upstream's 13 workflows (`check.yml`, `backends.yml`, `docker-images.yml`, `docs.yml`, `intake.yml`, `intel-runner.yml`,
`metal-build.yml`, `reopen.yml`, `scripts-test.yml`, `snapshot.yml`, `terminal-minimal-server.yml`,
`terminal-portable-monitor.yml`, `title-area.yml`) are kept in git history to avoid modify/delete conflicts during upstream
syncs, with every job strictly gated by `if: github.repository == 'Niko1221/Strata'` (and `.gitattributes` `merge=ours`
rules) so none of them can execute in the fork. Without `title-area.yml` running here, nothing checks the title area; the
[title rule](#titles) still applies.

Fork-specific test gates and tooling extensions live in stdlib-only overlay modules under `tools/` so upstream scripts stay
minimal-diff:

- `tools/fork_check_overlay.py` (loaded optionally by `tools/check`): adds `cmake-cuda`, `cmake-q4lite-sm89`, `cmake-hip`, sanitizer steps, `rust-test`, `check_8gb_metadata.py`, extra `py-tools` paths, and `--device-tests`.
- `tools/fork_cuda_spills_overlay.py` and `tools/cuda_spill_baseline_fork.json` (loaded optionally by `tools/check_cuda_spills.py`): adds `sm_89` toolkit-scoped baselines (`ptxas` `.note.nv.tkinfo` checks) and multi-library stub handling. Fork-only unit tests live in `tools/test_fork_cuda_spills.py`.
- `tools/fork_settings_register_overlay.py` (loaded optionally by `tools/settings_register.py`): adds `terminal/data/settings-register-fork.json` merging, `--fork` mode, and fork register freshness/docs checks. Fork-only unit tests live in `tools/test_fork_settings_register.py`.

`terminal/tests/terminal/test_fork_ci_contract.py` pins the CI contract. It reads the YAML and runs nothing on GitHub, and it is part of the
`py-tests` step. It fails when:

- `fork-check.yml` or `fork-sanitizers.yml` is missing, or any upstream workflow in `.github/workflows/` has a job without a strict `if: github.repository == 'Niko1221/Strata'` guard;
- any active fork workflow has a trigger other than `push` to `main`, `pull_request` or `workflow_dispatch`, permissions other than
  `contents: read` (job-level permissions may only be `read` or `none`), a runner that is not `ubuntu-<n>` or is self-hosted, the text
  `secrets.`, a publishing command, or a checkout that keeps its credentials;
- `fork-check.yml` leaves out a default `tools/check` step other than `py-optional`, runs a step twice, drops `--strict`, uses `--skip`,
  `--shard` or `continue-on-error`, or lacks the Python, pip packages, Node or time a step needs;
- any `tools/check` call in any active fork workflow drops `--strict`, or a sanitizer step (`cmake-tsan`, `cmake-asan-ubsan`, `cmake-tsan-offload`, `cmake-asan-ubsan-offload`) does not run in exactly
  one job across all fork workflows;
- where `tools/check` has the GPU steps `cmake-cuda`, `cmake-q4lite-sm89`, and `cmake-hip`: a fork workflow
  runs one of them or passes `--device-tests`, or `fork-check.yml` runs a sanitizer step. The GPU steps are opt-in and local-only: they need
  `nvcc` or `hipcc` (and a GPU for `--device-tests`), which a GitHub-hosted runner does not have.

Run it alone with `python -m pytest terminal/tests/terminal/test_fork_ci_contract.py`. Run a sanitizer step with
`python tools/check --strict --only cmake-tsan` or `--only cmake-asan-ubsan` (they use GCC or Clang `-fsanitize` flags, so not MSVC).
Where they exist, run the GPU steps on your own machine with `python tools/check --only cmake-cuda`, `--only cmake-q4lite-sm89`, or `--only cmake-hip`.

## Show the validation you actually performed

List exact commands, the revision and environment tested, and observed outcomes. Keep **passed**, **failed**,
and **not run** separate. Include relevant output or a log attachment. A command you suggest running is not
evidence that it passed; a CI run on a different revision is not validation of the submitted code.

Build every backend a code change touches, including CUDA, HIP, and SYCL where applicable, before requesting
review. For changes that need hardware execution, report that execution separately from compilation. A mock,
static check, or successful build does not establish hardware correctness. If you lack a required environment,
keep the PR as a draft, identify the missing checks, and ask for targeted help in the same thread. Do not claim
compatibility you have not tested.

Performance claims need before/after runs on the same hardware and workload, with every changed setting
identified. Preserve the individual runs, failures, and variability. Follow the
[community measurement guide](../docs/COMMUNITY_BENCHMARKS.md); standard submissions will use the
[benchmark protocol](../docs/BENCHMARK_PROTOCOL.md) once it is activated. One fast run does not justify changing a
default or claiming a speedup for other machines.

Example PR body; placeholders are not test results:

```text
Problem and result: <trigger; behavior before and after the change>
Related discussion: <issue URL and scope agreement, when required>
Approach: <why this fix; relevant compatibility effects>
Validation:
  Passed: <exact command, revision/environment, observed result, log>
  Failed: <exact command and failure, or none observed>
  Not run: <check, reason, and what remains unverified>
Limits: <known limitations or remaining work>
```

## Rules for AI-assisted work

Use agents to help investigate, implement, and explain work that you can review. Before submitting, verify
their claims against the source, actual command output, or a cited primary reference.

Never submit fabricated measurements, invented test results, fake logs, or copied claims you have not checked.
Do not turn a repository scan into a batch of speculative issues or PRs. Consolidate related findings, establish
their effect, and submit the useful evidence. Do not present an agent's confidence or another model's approval
as validation. Keep review replies concise and address the requested change or evidence directly.

Maintainers may request a smaller change, return a PR to draft, or close a submission that lacks evidence,
duplicates existing work, or ignores agreed scope. A smaller, understandable contribution with honest limits
is easier to review and maintain.

## Share a benchmark

A results-only PR should contain the human report, raw measurements, sanitized configuration, and supporting
logs. Keep it separate from engine changes and include poor results and failed requests.

The [current community benchmark guide](../docs/COMMUNITY_BENCHMARKS.md) remains available for measurements made
with today's tools. The [new protocol](../docs/BENCHMARK_PROTOCOL.md) defines the draft standard and future approval
workflow. Its draft status must remain visible: existing reports are not automatically standard or approved.
