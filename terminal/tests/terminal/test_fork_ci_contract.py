"""Strata8GB's CI contract: what the fork's GitHub Actions workflows may and must do.

The fork owns its Linux workflows (.github/workflows/fork-check.yml and .github/workflows/fork-sanitizers.yml),
which call `python tools/check --strict` on ubuntu-24.04. Upstream workflows (triage bots, self-hosted Intel runner,
GHCR image publishing, Windows/macOS/GPU backend matrices, upstream check.yml) remain in git history to prevent
modify/delete sync conflicts, with every job strictly gated to `github.repository == 'Niko1221/Strata'` so they
never execute in the fork.

These tests pin both halves of that:

- nothing the fork runs can publish, write to the repository, read a secret or need a self-hosted machine;
- every upstream workflow present in .github/workflows/ has every job strictly gated to `Niko1221/Strata`;
- fork-check.yml runs every step of tools/check that a GitHub-hosted Linux runner can run, with --strict so a step
  that cannot start (no Node, no cmake, no pytest) fails the job instead of passing quietly, and installs what those
  steps need.

Plain checks of the YAML; nothing is run on GitHub.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import re
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO / ".github" / "workflows"
CHECK = WORKFLOWS / "fork-check.yml"
SANITIZERS = WORKFLOWS / "fork-sanitizers.yml"
FORK_WORKFLOWS = {CHECK.name, SANITIZERS.name}
# tools/check steps the Linux job does not run, and why (anything else in tools/check must be in the matrix)
NOT_IN_CI = {"py-optional": "needs torch (requirements-nvfp4-local.txt), several GB for a CPU wheel; skipped without it, so --strict would fail"}
ALLOWED_TRIGGERS = {"push", "pull_request", "workflow_dispatch"}
UPSTREAM_REPO = "Niko1221/Strata"
_UPSTREAM_GUARD_RE = re.compile(
    r"^(?:\$\{\{\s*)?"
    r"github\.repository\s*==\s*['\"]Niko1221/Strata['\"]"
    r"(?:\s*&&\s*\(.*\))?"
    r"(?:\s*\}\})?$"
)


def tools_check():
    loader = importlib.machinery.SourceFileLoader("strata_tools_check", str(REPO / "tools" / "check"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def all_workflows():
    return sorted(WORKFLOWS.glob("*.y*ml")) if WORKFLOWS.is_dir() else []


def fork_workflows():
    return [p for p in all_workflows() if p.name in FORK_WORKFLOWS]


def upstream_workflows():
    return [p for p in all_workflows() if p.name not in FORK_WORKFLOWS]


def load(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["on"] = data.pop("on", data.pop(True, None))       # YAML 1.1 reads a bare `on` as True
    return data


def steps(job):
    return job.get("steps") or []


def is_strictly_gated_to_upstream(cond) -> bool:
    """Return True iff a job's `if:` expression strictly restricts execution to Niko1221/Strata.

    Rejects missing guards, guards combined with top-level `||`, and any expression not
    anchored on `github.repository == 'Niko1221/Strata'` (optionally `&& (<inner>)`).
    """
    if not isinstance(cond, str):
        return False
    text = " ".join(cond.strip().split())
    if not _UPSTREAM_GUARD_RE.match(text):
        return False
    # If there is an `&& (...)` suffix, verify balanced parentheses so `) || true` cannot escape the group.
    if "&&" in text:
        after = text.split("&&", 1)[1].strip()
        if after.endswith("}}"):
            after = after[:-2].strip()
        if not (after.startswith("(") and after.endswith(")")):
            return False
        depth = 0
        for idx, ch in enumerate(after):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(after) - 1:
                    return False
        if depth != 0:
            return False
    return True


def unguarded_upstream_jobs(data: dict) -> list[str]:
    """Return job names in a workflow dict that are NOT strictly gated to Niko1221/Strata."""
    jobs = data.get("jobs") or {}
    if not jobs:
        return ["<no jobs>"]
    return [name for name, job in jobs.items() if not is_strictly_gated_to_upstream((job or {}).get("if"))]


class EveryWorkflow(unittest.TestCase):
    def test_the_fork_has_its_workflows_and_every_upstream_workflow_is_strictly_gated(self):
        self.assertTrue(CHECK.is_file(), ".github/workflows/fork-check.yml is missing")
        self.assertTrue(SANITIZERS.is_file(), ".github/workflows/fork-sanitizers.yml is missing")
        for path in upstream_workflows():
            data = load(path)
            bad = unguarded_upstream_jobs(data)
            with self.subTest(workflow=path.name):
                self.assertEqual(
                    bad, [],
                    f"{path.name} has unguarded job(s) {bad}; every upstream workflow job must set "
                    f"`if: github.repository == '{UPSTREAM_REPO}'` so it never runs in the fork",
                )

    def test_upstream_guard_rejects_unguarded_and_loosely_guarded_jobs(self):
        self.assertEqual(unguarded_upstream_jobs({"jobs": {"a": {"runs-on": "ubuntu-latest"}}}), ["a"])
        self.assertEqual(
            unguarded_upstream_jobs({"jobs": {"a": {"if": "github.event_name == 'push'"}}}),
            ["a"],
        )
        self.assertEqual(
            unguarded_upstream_jobs({"jobs": {"a": {"if": "github.repository == 'Niko1221/Strata' || true"}}}),
            ["a"],
        )
        self.assertEqual(
            unguarded_upstream_jobs({"jobs": {"a": {"if": "github.repository == 'Niko1221/Strata' && (a == b) || true"}}}),
            ["a"],
        )
        self.assertEqual(
            unguarded_upstream_jobs({"jobs": {"a": {"if": "github.repository == 'Niko1221/Strata'"}}}),
            [],
        )
        self.assertEqual(
            unguarded_upstream_jobs({"jobs": {"a": {"if": "${{ github.repository == 'Niko1221/Strata' && (a || b) }}"}}}),
            [],
        )

    def test_triggers_are_pushes_to_main_pull_requests_and_manual_runs_only(self):
        for path in fork_workflows():
            on = load(path)["on"]
            triggers = {on} if isinstance(on, str) else set(on)
            with self.subTest(workflow=path.name):
                self.assertLessEqual(triggers, ALLOWED_TRIGGERS)    # no pull_request_target, schedule, release, issues, workflow_run
                if isinstance(on, dict) and isinstance(on.get("push"), dict):
                    self.assertEqual(on["push"].get("branches"), ["main"])

    def test_permissions_are_read_only(self):
        for path in fork_workflows():
            data = load(path)
            with self.subTest(workflow=path.name):
                self.assertEqual(data.get("permissions"), {"contents": "read"})
                for name, job in (data.get("jobs") or {}).items():
                    perms = job.get("permissions")
                    if perms is None:
                        continue
                    self.assertIsInstance(perms, dict, f"{name}: permissions must be a map, not {perms!r}")
                    self.assertFalse({k for k, v in perms.items() if v != "read" and v != "none"}, f"{name} asks for write access: {perms}")

    def test_runners_are_github_hosted_linux(self):
        for path in fork_workflows():
            for name, job in (load(path).get("jobs") or {}).items():
                runs_on = job.get("runs-on")
                labels = runs_on if isinstance(runs_on, list) else [runs_on]
                with self.subTest(workflow=path.name, job=name):
                    self.assertNotIn("self-hosted", labels)
                    for label in labels:
                        self.assertRegex(str(label), r"^ubuntu-\d")

    def test_no_secrets_no_publishing_and_checkout_keeps_no_credentials(self):
        for path in fork_workflows():
            text = path.read_text(encoding="utf-8")
            with self.subTest(workflow=path.name):
                self.assertNotIn("secrets.", text)
                for needle in ("docker push", "docker login", "docker/login-action", "docker/build-push-action", "ghcr.io", "publish.sh",
                               "gh release", "npm publish", "twine upload", "pypa/gh-action-pypi-publish", "softprops/action-gh-release"):
                    self.assertNotIn(needle, text, f"{path.name}: {needle}")
                for name, job in (load(path).get("jobs") or {}).items():
                    for step in steps(job):
                        if str(step.get("uses", "")).startswith("actions/checkout@"):
                            self.assertIs((step.get("with") or {}).get("persist-credentials"), False, f"{name}: checkout keeps the token")


class CheckWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(CHECK)
        cls.tc = tools_check()
        cls.job = cls.data["jobs"]["linux"]
        cls.matrix = cls.job["strategy"]["matrix"]["include"]

    def run_step(self):
        return next(s for s in steps(self.job) if "tools/check" in str(s.get("run", "")))

    def test_runs_on_every_pull_request_and_push_to_main_without_path_filters(self):
        on = self.data["on"]
        self.assertIn("pull_request", on)
        self.assertIn("workflow_dispatch", on)
        self.assertEqual(on["push"], {"branches": ["main"]})
        self.assertFalse(on["pull_request"], "a path filter would let a change outside the list merge without checks")

    def test_every_matrix_entry_names_real_steps(self):
        for entry in self.matrix:
            for step in entry["only"].split(","):
                self.assertIn(step, self.tc.STEPS, f"{entry['name']}: tools/check has no step {step!r}")

    def test_the_matrix_covers_every_step_tools_check_has(self):
        """Every step `python tools/check` runs by default. A tools/check that marks some steps opt-in (run only with --only, such as
        sanitizer builds) lists the default ones as DEFAULT_STEPS; those opt-in steps may run in fork-check.yml or in a workflow of their own."""
        covered = {s for e in self.matrix for s in e["only"].split(",")}
        default = set(getattr(self.tc, "DEFAULT_STEPS", self.tc.STEPS))
        self.assertEqual(default - covered, set(NOT_IN_CI), "a tools/check step is neither run nor listed in NOT_IN_CI with its reason")
        self.assertFalse(covered & set(NOT_IN_CI))
        self.assertEqual(len(covered), sum(len(e["only"].split(",")) for e in self.matrix), "a step runs in two jobs")

    def test_tools_check_runs_strict_with_the_matrix_steps_and_keeps_its_logs(self):
        run = self.run_step()["run"]
        self.assertRegex(run, r"^python tools/check --strict --only \"\$\{\{ matrix\.only \}\}\"")
        self.assertIn("--json", run)
        self.assertNotIn("--skip", run)
        self.assertNotIn("--shard", run)
        self.assertNotIn("continue-on-error", self.job)
        self.assertNotIn("continue-on-error", self.run_step())
        self.assertFalse(self.job["strategy"]["fail-fast"])

    def test_a_job_has_time_for_its_steps(self):
        """The job's limit is above the sum of tools/check's own step timeouts, so tools/check reports a slow step instead of the runner killing it silently."""
        limit = self.job["timeout-minutes"]
        for entry in self.matrix:
            need = sum(self.tc.TIMEOUTS[s] for s in entry["only"].split(",")) / 60 + 15    # + checkout, pip and npm ci (900 s at most)
            with self.subTest(entry=entry["name"]):
                self.assertLessEqual(need, limit, f"{entry['name']}: tools/check may take {need:.0f} min, the job allows {limit}")

    def test_the_tools_each_step_needs_are_installed(self):
        names = [str(s.get("uses", "")) for s in steps(self.job)]
        self.assertTrue(any(n.startswith("actions/setup-python@") for n in names))
        py = next(s for s in steps(self.job) if str(s.get("uses", "")).startswith("actions/setup-python@"))
        self.assertEqual(str(py["with"]["python-version"]), "3.12")
        pip = next(s for s in steps(self.job) if "pip install" in str(s.get("run", "")))
        for req in ("terminal/requirements.txt", "terminal/requirements-dev.txt", "terminal/requirements-build.txt"):   # runtime, pytest, cmake + ninja
            self.assertIn(req, pip["run"])
            self.assertTrue((REPO / req).is_file(), req)
        for tool in ("cmake", "ninja"):
            self.assertRegex((REPO / "terminal" / "requirements-build.txt").read_text(encoding="utf-8"), rf"(?m)^{tool}==")
        self.assertRegex((REPO / "terminal" / "requirements-dev.txt").read_text(encoding="utf-8"), r"(?m)^pytest==")
        # the docs and rust-test steps use stdlib Python only; every other step needs the Python packages
        self.assertEqual(pip.get("if"), "${{ matrix.only != 'docs' && matrix.only != 'rust-test' }}")

    def test_rust_toolchain_cache_and_gtk_libs_are_set_up_for_rust_test(self):
        rust_entries = [e for e in self.matrix if "rust-test" in e["only"].split(",")]
        self.assertEqual(len(rust_entries), 1, "rust-test must have a dedicated matrix entry")
        job_steps = steps(self.job)
        toolchain = next((s for s in job_steps if str(s.get("uses", "")).startswith("dtolnay/rust-toolchain@")), None)
        self.assertIsNotNone(toolchain, "fork-check.yml must set up the Rust toolchain for rust-test")
        self.assertEqual(toolchain.get("if"), "${{ matrix.only == 'rust-test' }}")
        cache = next((s for s in job_steps if str(s.get("uses", "")).startswith("actions/cache@") and "cargo" in str((s.get("with") or {}).get("key", "")).lower()), None)
        self.assertIsNotNone(cache, "fork-check.yml must cache Cargo dependencies for rust-test")
        self.assertEqual(cache.get("if"), "${{ matrix.only == 'rust-test' }}")
        gtk_step = next((s for s in job_steps if "libwebkit2gtk-4.1-dev" in str(s.get("run", ""))), None)
        self.assertIsNotNone(gtk_step, "fork-check.yml must install Linux GTK and WebKit2GTK dev packages for app/desktop/src-tauri")
        self.assertEqual(gtk_step.get("if"), "${{ matrix.only == 'rust-test' }}")
        self.assertIn("libgtk-3-dev", str(gtk_step.get("run", "")))

    def test_chromium_is_set_up_for_host_tests(self):
        job_steps = steps(self.job)
        chrome = next((s for s in job_steps if str(s.get("uses", "")).startswith("browser-actions/setup-chrome@")), None)
        self.assertIsNotNone(chrome, "fork-check.yml must provision Chrome/Chromium for host headless CDP tests")
        self.assertEqual(chrome.get("if"), "${{ startsWith(matrix.only, 'host') }}")

    def test_node_is_set_up_for_every_entry_that_needs_it(self):
        node = next(s for s in steps(self.job) if str(s.get("uses", "")).startswith("actions/setup-node@"))
        major = int(re.match(r"\d+", str(node["with"]["node-version"])).group())
        self.assertGreaterEqual(major, self.tc.NODE_MIN[0])
        self.assertEqual(node["with"].get("cache-dependency-path"), "app/host/package-lock.json")
        cond = node.get("if", "")
        needs_node = {"host-typecheck", "host-test", "host-build", "snapshot"}
        for entry in self.matrix:
            wants = bool(needs_node & set(entry["only"].split(",")))
            gets = entry["only"].startswith("host") if "startsWith(matrix.only, 'host')" in cond else True
            self.assertEqual(wants, gets, f"{entry['name']}: Node is {'missing' if wants else 'set up for nothing'}")

    def test_snapshot_runs_after_the_host_steps_have_installed_the_packages(self):
        """tools/check's snapshot step does not run `npm ci` itself (the app's Load runs in Node from app/host/node_modules); the host steps do."""
        for entry in self.matrix:
            only = entry["only"].split(",")
            if "snapshot" in only:
                self.assertTrue(any(s.startswith("host-") for s in only[:only.index("snapshot")]), entry["name"])


def check_runs():
    """(workflow, job, line, steps) for every tools/check call in every fork workflow; `--only "${{ matrix.X }}"` expands to the matrix's values."""
    out = []
    for path in fork_workflows():
        for name, job in (load(path).get("jobs") or {}).items():
            matrix = (job.get("strategy") or {}).get("matrix") or {}
            for step in steps(job):
                run = str(step.get("run", ""))
                for line in run.splitlines():
                    if "tools/check" not in line:
                        continue
                    m = re.search(r'--only "?\$\{\{ matrix\.(\w+) \}\}"?', line)
                    if m:
                        key = m.group(1)
                        values = [e[key] for e in matrix.get("include", []) if key in e] + list(matrix.get(key, []))
                    else:
                        m = re.search(r'--only "?([\w,-]+)"?', line)
                        values = [m.group(1)] if m else []
                    out.append((path.name, name, line.strip(), [s for v in values for s in str(v).split(",")]))
    return out


# opt-in tools/check steps no GitHub-hosted runner can run, and why: under --strict they would exit 2 on every pull request
LOCAL_ONLY = {"cmake-cuda": "needs nvcc (and for --device-tests an NVIDIA device the runtime can use); a hosted runner has neither",
              "cmake-q4lite-sm89": "needs nvcc (no GPU needed, but a hosted runner has no CUDA toolkit)",
              "cmake-hip": "needs hipcc (and for --device-tests an AMD device the runtime can use); a hosted runner has neither"}


class OptInSteps(unittest.TestCase):
    """The opt-in tools/check steps: the sanitizer builds run in CI once each, with --strict like every other tools/check call;
    the GPU steps (LOCAL_ONLY) never run on a hosted runner."""

    def test_every_tools_check_call_is_strict(self):
        for wf, job, line, _ in check_runs():
            with self.subTest(workflow=wf, job=job):
                self.assertIn("--strict", line.split(), f"{wf}/{job}: a step that cannot start would pass quietly")

    def test_each_opt_in_step_runs_in_exactly_one_job(self):
        tc = tools_check()
        runs = [s for _, _, _, steps_ in check_runs() for s in steps_]
        for step in sorted(set(getattr(tc, "OPT_IN_STEPS", ())) - set(LOCAL_ONLY)):
            with self.subTest(step=step):
                self.assertEqual(runs.count(step), 1, f"{step} must run once across the fork's workflows")

    def test_gpu_steps_are_opt_in_and_never_run_on_a_hosted_runner(self):
        tc = tools_check()
        opt_in = set(getattr(tc, "OPT_IN_STEPS", ()))
        self.assertLessEqual(set(LOCAL_ONLY), set(tc.STEPS), "LOCAL_ONLY names a step tools/check does not have")
        self.assertLessEqual(set(LOCAL_ONLY), opt_in, "a GPU step in the default run would make every plain --strict run exit 2")
        self.assertEqual(set(getattr(tc, "GPU_STEPS", ())) | set(getattr(tc, "GPU_HOST_STEPS", ())), set(LOCAL_ONLY))
        runs = [s for _, _, _, steps_ in check_runs() for s in steps_]
        for step in sorted(LOCAL_ONLY):
            with self.subTest(step=step):
                self.assertEqual(runs.count(step), 0, f"{step}: {LOCAL_ONLY[step]}")
        for wf, job, line, _ in check_runs():
            with self.subTest(workflow=wf, job=job):
                self.assertNotIn("--device-tests", line.split(), f"{wf}/{job}: no hosted runner has a GPU")

    def test_sanitizer_steps_run_in_their_own_workflow_not_in_fork_check_yml(self):
        tc = tools_check()
        sanitizers = set(getattr(tc, "SANITIZER_STEPS", set(getattr(tc, "OPT_IN_STEPS", ())) - set(LOCAL_ONLY)))
        self.assertTrue(sanitizers, "tools/check has no sanitizer steps")
        for wf, job, _, steps_ in check_runs():
            with self.subTest(workflow=wf, job=job):
                if wf == CHECK.name:
                    self.assertFalse(sanitizers & set(steps_), f"{wf}/{job}: the sanitizer builds run in {SANITIZERS.name}")


if __name__ == "__main__":
    unittest.main()
