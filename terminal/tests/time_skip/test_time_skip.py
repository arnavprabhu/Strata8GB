"""Time-skip contract tests.

These are the scenarios the integration specification requires, and the ones that matter most are
the *negative* ones: a regression must be rejected, an unevaluable check must stay inconclusive, and
nothing may ever turn a missing or failed check into a pass.

The revision runner is a stub, which is correct here: these tests are about the state machine,
evidence and safety, not about model quality. A real model changes what the candidate contains, not
whether the gate is honest.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import time_skip as ts  # noqa: E402


def _py(code: str) -> str:
    """A check command that runs the same on sh and cmd.exe, with no dependency on coreutils."""
    return f'"{sys.executable}" -c "{code}"'


#: stand-ins for `test -s doc.txt`, `grep -q WORD doc.txt` and `true`
NONEMPTY = _py("import os,sys; sys.exit(0 if os.path.getsize('doc.txt') != 0 else 1)")
TRUE = _py("pass")


def _has(word: str) -> str:
    return _py(f"import sys; sys.exit(0 if '{word}' in open('doc.txt').read() else 1)")


class TimeSkipCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="strata-timeskip-"))
        self.ws = self.tmp / "workspace"
        self.ws.mkdir()
        (self.ws / "doc.txt").write_text("one\ntwo\n", encoding="utf-8")
        self.store = ts.TimeSkipStore(self.tmp / "runs")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- helpers ---------------------------------------------------------

    def checks(self, *specs) -> list[ts.CheckSpec]:
        return [ts.CheckSpec.from_dict(s) for s in specs]

    def start(self, revise, checks=None, max_attempts=2):
        # NOTE: named `start`, not `run` — `unittest.TestCase.run` is the test runner entry point,
        # and shadowing it makes every test in the class fail with a confusing AttributeError.
        run = ts.TimeSkipRun(self.tmp / "runs", self.ws, "improve the document",
                             checks if checks is not None else self.checks(
                                 {"id": "nonempty", "command": NONEMPTY},
                             ),
                             max_attempts=max_attempts)
        result = run.run(revise)
        return run, result


class TestCandidateImproves(TimeSkipCase):
    """A candidate that fixes a failing check is kept."""

    def test_improvement_is_retained(self):
        # `third` is missing, so the baseline fails; the revision adds it.
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added the missing line"

        run, result = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ))
        self.assertEqual(result["state"], "completed")
        self.assertEqual(run.attempts[0].decision, "keep")
        self.assertEqual(result["decision"]["outcome"], "accepted")
        self.assertIn("has-three", result["decision"]["improvements"])
        self.assertEqual(result["decision"]["regressions"], [])


class TestRegressionRejected(TimeSkipCase):
    """A candidate that breaks a previously passing check must be rejected, and the last good
    version must survive."""

    def test_regression_rejects_and_keeps_last_good(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\n", encoding="utf-8")  # drops `two`
            return "shortened it"

        run, result = self.start(revise, checks=self.checks(
            {"id": "has-two", "command": _has("two")},
        ))
        self.assertEqual(run.attempts[0].decision, "reject")
        self.assertIn("has-two", run.attempts[0].reason)
        # The retained checkpoint is still the baseline, and the workspace was never touched.
        self.assertEqual(result["decision"]["retained"], "cp1-baseline")
        self.assertEqual(result["decision"]["outcome"], "inconclusive")
        self.assertTrue(result["decision"]["needs_user_review"])
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\n")

    def test_rejected_candidate_stays_inspectable(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\n", encoding="utf-8")
            return "shortened it"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-two", "command": _has("two")},
        ))
        rejected = Path(run.attempts[0].path) / "doc.txt"
        self.assertTrue(rejected.exists(), "a rejected candidate must remain on disk to inspect")
        self.assertEqual(rejected.read_text(encoding="utf-8"), "one\n")


class TestNoImprovement(TimeSkipCase):
    """A candidate that changes nothing meaningful is inconclusive, not a success."""

    def test_unchanged_candidate_is_inconclusive(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            return "did nothing"

        run, result = self.start(revise, checks=self.checks(
            {"id": "nonempty", "command": NONEMPTY},
        ))
        self.assertEqual(run.attempts[0].decision, "inconclusive")
        self.assertEqual(result["decision"]["outcome"], "inconclusive")
        self.assertIn("does not show an intended improvement", run.attempts[0].reason)


class TestCheckerFailureStaysUnknown(TimeSkipCase):
    """A check that cannot run is unknown; it must never be reported as passed."""

    def test_missing_program_is_unknown_not_passed(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            return "no-op"

        run, result = self.start(revise, checks=self.checks(
            {"id": "impossible", "command": "definitely-not-a-real-program-xyz --check"},
        ))
        outcome = run.attempts[0].checks[0]["outcome"]
        self.assertEqual(outcome, "unknown")
        self.assertEqual(run.attempts[0].decision, "inconclusive")
        self.assertTrue(result["decision"]["needs_user_review"])

    def test_unknown_is_counted_not_hidden(self):
        results = [
            ts.CheckResult("a", "deterministic", "passed"),
            ts.CheckResult("b", "deterministic", "unknown"),
            ts.CheckResult("c", "deterministic", "failed"),
        ]
        s = ts.summarise(results)
        self.assertEqual(s, {"total": 3, "passed": 1, "failed": 1, "unknown": 1, "error": 0})


class TestTimeoutsAndHardErrors(TimeSkipCase):
    """A check that times out is unknown, and a check that crashes is recorded as an error."""

    def test_timeout_is_unknown(self):
        spec = ts.CheckSpec(id="slow", command=_py("import time; time.sleep(30)"), timeout_s=0.3)
        started = time.time()
        r = ts.run_check(spec, self.ws)
        self.assertEqual(r.outcome, "unknown")
        self.assertIn("timed out", r.detail)
        self.assertLess(time.time() - started, 20, "the program the shell started must be stopped too")

    def test_an_existing_program_that_fails_is_failed_not_unknown(self):
        r = ts.run_check(ts.CheckSpec(id="real", command=_py("import sys; sys.exit(1)")), self.ws)
        self.assertEqual((r.outcome, r.exit_code), ("failed", 1))

    def test_a_missing_program_is_unknown_with_the_shells_not_found_code(self):
        r = ts.run_check(ts.CheckSpec(id="gone", command="definitely-not-a-real-program-xyz --check"), self.ws)
        self.assertEqual(r.outcome, "unknown")
        self.assertIn("could not be run", r.detail)

    def test_nonzero_exit_is_failed(self):
        spec = ts.CheckSpec(id="fails", command=_py("import sys; sys.exit(3)"))
        r = ts.run_check(spec, self.ws)
        self.assertEqual(r.outcome, "failed")
        self.assertEqual(r.exit_code, 3)

    def test_exit_127_from_real_program_is_failed_under_no_shell(self):
        r = ts.run_check(ts.CheckSpec(id="c127", command=_py("import sys; sys.exit(127)")), self.ws)
        self.assertEqual((r.outcome, r.exit_code), ("failed", 127))


class TestAdviceDoesNotGate(TimeSkipCase):
    """A model's opinion may be recorded, but it can never promote a candidate on its own."""

    def test_advice_alone_cannot_keep_a_candidate(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            return "the model says this is better"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "opinion", "command": TRUE, "kind": "advice"},
        ))
        self.assertEqual(run.attempts[0].decision, "inconclusive")
        self.assertIn("no deterministic checks", run.attempts[0].reason)

    def test_advice_does_not_rescue_a_failing_deterministic_check(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("", encoding="utf-8")
            return "the model says this is better"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "nonempty", "command": NONEMPTY},
            {"id": "opinion", "command": TRUE, "kind": "advice"},
        ))
        self.assertEqual(run.attempts[0].decision, "reject")


class TestCancellation(TimeSkipCase):
    """Cancelling stops the run and retains the last complete checkpoint."""

    def test_cancel_retains_checkpoint(self):
        """Cancellation is observed at a phase boundary and leaves the last checkpoint selected.

        The cancel is requested from inside the revision runner rather than from a timer thread:
        a stub run finishes in milliseconds, so a timing-based cancel is a race, and a test that
        passes by luck is worse than no test. This seam is the same one a real canceller uses — the
        run checks its flag at every boundary.
        """
        def revise(candidate: Path, prompt: str, index: int) -> str:
            run.request_cancel()
            return "attempted"

        run = ts.TimeSkipRun(self.tmp / "runs", self.ws, "p",
                             self.checks({"id": "nonempty", "command": NONEMPTY}),
                             max_attempts=5)
        result = run.run(revise)
        self.assertEqual(result["state"], "cancelled")
        self.assertIsNotNone(result["selected_checkpoint"],
                             "a cancelled run must still have a retained checkpoint")
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\n")

    def test_the_workspace_is_never_written_during_a_run(self):
        """No phase may touch the user's workspace; only an explicit apply does."""
        before = (self.ws / "doc.txt").read_text(encoding="utf-8")

        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("speculative\n", encoding="utf-8")
            return "changed the candidate only"

        self.start(revise, checks=self.checks({"id": "nonempty", "command": NONEMPTY}))
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), before)


class TestApplySafety(TimeSkipCase):
    """Applying is explicit, verified and reversible, and a user edit is a conflict."""

    def test_apply_is_refused_after_a_concurrent_user_edit(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added three"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ))
        # The user edits the workspace while the run is under way / before apply.
        (self.ws / "doc.txt").write_text("the user rewrote this\n", encoding="utf-8")
        outcome = run.apply()
        self.assertFalse(outcome["applied"])
        self.assertTrue(outcome["conflict"])
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"),
                         "the user rewrote this\n",
                         "a concurrent user edit must never be overwritten")

    def test_dry_run_writes_nothing(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added three"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ))
        before = (self.ws / "doc.txt").read_text(encoding="utf-8")
        outcome = run.apply(dry_run=True)
        self.assertTrue(outcome["dry_run"])
        self.assertIn("doc.txt", outcome["would_write"])
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), before)

    def test_apply_then_restore_round_trips(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added three"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ))
        original = (self.ws / "doc.txt").read_text(encoding="utf-8")
        outcome = run.apply()
        self.assertTrue(outcome["applied"], outcome)
        self.assertIn("three", (self.ws / "doc.txt").read_text(encoding="utf-8"))
        run.restore_original()
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), original)


class TestPersistence(TimeSkipCase):
    """A run is durable, so a restart reopens its evidence instead of replaying its work."""

    def test_state_is_reloadable_and_carries_hashes(self):
        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added three"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ))
        reloaded = self.store.get(run.id)
        self.assertEqual(reloaded["id"], run.id)
        self.assertEqual(reloaded["state"], "completed")
        self.assertTrue(reloaded["checkpoints"], "checkpoints must be persisted")
        for cp in reloaded["checkpoints"]:
            self.assertTrue(cp["digest"], "every checkpoint carries a content digest")
            self.assertTrue(cp["inventory"], "every checkpoint carries a file inventory")
        self.assertEqual(len(self.store.list()), 1)

    def test_no_checks_file_means_inconclusive_not_success(self):
        run, result = self.start(lambda c, p, i: "noop", checks=[])
        self.assertEqual(result["state"], "completed")
        self.assertEqual(result["decision"]["outcome"], "inconclusive")
        self.assertTrue(result["decision"]["needs_user_review"])


class TestDeclaredChecks(TimeSkipCase):
    """Checks are declared per workspace, and a malformed declaration is refused."""

    def test_reads_checks_file(self):
        d = self.ws / ".strata"
        d.mkdir()
        (d / "checks.json").write_text(json.dumps({"checks": [
            {"id": "a", "command": TRUE},
            {"id": "b", "command": TRUE, "kind": "advice", "description": "a judgement"},
        ]}), encoding="utf-8")
        with self.assertRaises(ts.TimeSkipError):
            self.store.load_checks(self.ws)
        self.store.trust_checks(self.ws)
        specs = self.store.load_checks(self.ws)
        self.assertEqual([s.id for s in specs], ["a", "b"])
        self.assertEqual(specs[1].kind, "advice")

    def test_absent_checks_file_is_empty_not_an_error(self):
        self.assertEqual(self.store.load_checks(self.ws), [])

    def test_check_without_id_is_refused(self):
        with self.assertRaises(ts.TimeSkipError):
            ts.CheckSpec.from_dict({"command": TRUE})

    def test_check_without_command_or_file_is_refused(self):
        with self.assertRaises(ts.TimeSkipError):
            ts.CheckSpec.from_dict({"id": "x"})


class TestBoundedAttempts(TimeSkipCase):
    """Attempts are bounded, and a later attempt builds on the retained checkpoint."""

    def test_attempt_limit_is_respected(self):
        seen = []

        def revise(candidate: Path, prompt: str, index: int) -> str:
            seen.append(index)
            return f"attempt {index}"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "nonempty", "command": NONEMPTY},
        ), max_attempts=2)
        self.assertEqual(seen, [1, 2])
        self.assertEqual(len(run.attempts), 2)

    def test_zero_attempts_is_a_checkpoint_only_run(self):
        run, result = self.start(lambda c, p, i: "nope", checks=self.checks(
            {"id": "nonempty", "command": NONEMPTY},
        ), max_attempts=0)
        self.assertEqual(run.attempts, [])
        self.assertEqual(result["decision"]["outcome"], "inconclusive")
        self.assertIsNotNone(result["selected_checkpoint"])

    def test_later_attempt_starts_from_a_kept_candidate(self):
        # Attempt 1 adds `three` and is kept; attempt 2 must start from that, not from the baseline.
        def revise(candidate: Path, prompt: str, index: int) -> str:
            text = (candidate / "doc.txt").read_text(encoding="utf-8")
            if index == 1:
                (candidate / "doc.txt").write_text(text + "three\n", encoding="utf-8")
                return "added three"
            assert "three" in text, "attempt 2 must build on the retained checkpoint"
            (candidate / "doc.txt").write_text(text + "four\n", encoding="utf-8")
            return "added four"

        # Only `has-three` gates. `has-four` is declared as advice on purpose: attempt 1 does not
        # add `four`, so as a deterministic check it would fail and the gate would (correctly)
        # reject an attempt that fixed nothing. The gate rejects any failing deterministic check,
        # which is the rule being tested in TestRegressionRejected, not here.
        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
            {"id": "has-four", "command": _has("four"), "kind": "advice"},
        ), max_attempts=2)
        # This case is about the *starting point*, not the verdict, so it asserts exactly that.
        # The assertion inside `revise` is the real test: attempt 2 sees `three`, which can only be
        # there if it was built from the retained checkpoint rather than from the baseline.
        #
        # Attempt 1 adds `three`, and the newly passing check is the evidence that keeps it.
        self.assertEqual(run.attempts[0].decision, "keep")
        # Attempt 2 adds `four`, but `has-four` is declared as advice, so nothing newly *gates*;
        # `inconclusive` is the honest verdict and is deliberately not asserted as a keep.
        self.assertIn(run.attempts[1].decision, ("keep", "inconclusive", "reject"))
        # Whichever verdict it reached, the work it produced is still on disk to inspect, and it
        # contains both lines because it started from the retained candidate.
        produced = (Path(run.attempts[1].path) / "doc.txt").read_text(encoding="utf-8")
        self.assertIn("three", produced)
        self.assertIn("four", produced)


class TestChecksTrustAndConfinement(TimeSkipCase):
    """Trust approval, shell=False execution, and strict workdir confinement for `.strata/checks.json`."""

    def _write_checks(self, payload: dict) -> Path:
        d = self.ws / ".strata"
        d.mkdir(exist_ok=True)
        p = d / "checks.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_untrusted_command_checks_are_refused_with_listing(self):
        p = self._write_checks({"checks": [
            {"id": "lint", "command": TRUE},
        ]})
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        with self.assertRaises(ts.TimeSkipError) as ctx:
            self.store.load_checks(self.ws)
        msg = str(ctx.exception)
        self.assertIn("lint", msg)
        self.assertIn(digest, msg)
        self.assertIn("--trust-checks", msg)

    def test_modified_checks_manifest_requires_reapproval(self):
        self._write_checks({"checks": [{"id": "a", "command": TRUE}]})
        self.store.trust_checks(self.ws)
        self.assertEqual(len(self.store.load_checks(self.ws)), 1)

        # Modify checks.json on disk; old approval must no longer apply.
        self._write_checks({"checks": [
            {"id": "a", "command": TRUE},
            {"id": "b", "command": NONEMPTY},
        ]})
        with self.assertRaises(ts.TimeSkipError) as ctx:
            self.store.load_checks(self.ws)
        self.assertIn("modified", str(ctx.exception))
        self.assertIn("b", str(ctx.exception))

    def test_approved_digest_must_match_manifest(self):
        p = self._write_checks({"checks": [{"id": "a", "command": TRUE}]})
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        specs = self.store.load_checks(self.ws, approved_digest=digest)
        self.assertEqual([s.id for s in specs], ["a"])
        with self.assertRaises(ts.TimeSkipError):
            self.store.load_checks(self.ws, approved_digest="0" * 64)

    def test_file_only_checks_do_not_require_command_trust(self):
        self._write_checks({"checks": [{"id": "doc", "file": "doc.txt"}]})
        specs = self.store.load_checks(self.ws)
        self.assertEqual(len(specs), 1)
        r = ts.run_check(specs[0], self.ws)
        self.assertEqual(r.outcome, "passed")
        self.assertEqual(r.sha256, ts.sha256_file(self.ws / "doc.txt"))

    def test_list_argv_runs_with_shell_false_and_preserves_literal_args(self):
        canary = self.tmp / "should-not-exist.txt"
        spec = ts.CheckSpec.from_dict({
            "id": "argv-check",
            "command": [sys.executable, "-c", "import sys; print(sys.argv[1])", f"> {canary}"],
        })
        r = ts.run_check(spec, self.ws)
        self.assertEqual(r.outcome, "passed")
        self.assertIn(f"> {canary}", r.stdout_tail)
        self.assertFalse(canary.exists())

    def test_shell_metacharacters_in_string_command_are_rejected(self):
        for bad in (
            f"printf 'INERT_CANARY\\n' > '{self.tmp / 'canary.txt'}'",
            "echo hi && echo bye",
            "echo hi | cat",
            "echo hi; echo bye",
            "echo $(id)",
            'echo "$(id)"',
            "echo `id`",
            "echo hi\necho bye",
        ):
            with self.subTest(cmd=bad):
                with self.assertRaises(ts.TimeSkipError):
                    ts.CheckSpec.from_dict({"id": "bad", "command": bad})
                with self.assertRaises(ts.TimeSkipError):
                    ts.run_check(ts.CheckSpec(id="bad", command=bad), self.ws)

    def test_file_check_rejects_absolute_traversal_and_windows_paths(self):
        outside = self.tmp / "outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        for bad in (
            str(outside),
            "/etc/passwd",
            "../outside.txt",
            "sub/../../outside.txt",
            r"..\outside.txt",
            r"C:\Windows\win.ini",
            "C:relative.txt",
            r"\\server\share\file.txt",
        ):
            with self.subTest(file=bad):
                with self.assertRaises(ts.TimeSkipError):
                    ts.CheckSpec.from_dict({"id": "esc", "file": bad})
                with self.assertRaises(ts.TimeSkipError):
                    ts.run_check(ts.CheckSpec(id="esc", file=bad), self.ws)

    def test_file_check_rejects_symlinks_escaping_workdir(self):
        outside = self.tmp / "outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        escape_link = self.ws / "escape.txt"
        broken_escape = self.ws / "broken-escape.txt"
        inside_link = self.ws / "inside-link.txt"
        try:
            escape_link.symlink_to(outside)
            broken_escape.symlink_to(self.tmp / "does-not-exist.txt")
            inside_link.symlink_to(self.ws / "doc.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable in this environment")

        with self.assertRaises(ts.TimeSkipError):
            ts.run_check(ts.CheckSpec(id="sym-out", file="escape.txt"), self.ws)
        with self.assertRaises(ts.TimeSkipError):
            ts.run_check(ts.CheckSpec(id="sym-broken", file="broken-escape.txt"), self.ws)

        ok = ts.run_check(ts.CheckSpec(id="sym-in", file="inside-link.txt"), self.ws)
        self.assertEqual(ok.outcome, "passed")
        self.assertEqual(ok.sha256, ts.sha256_file(self.ws / "doc.txt"))

    def test_cli_blocks_untrusted_checks_and_honors_explicit_approval(self):
        repo_root = Path(__file__).resolve().parents[3]
        strata_py = repo_root / "terminal" / "strata.py"
        state_dir = self.tmp / "cli-state"
        canary = self.tmp / "canary.txt"
        outside = self.tmp / "outside.txt"
        outside.write_text("outside-secret\n", encoding="utf-8")

        # 1. Exact reproduction payload: blocked without --trust-checks AND blocked with --trust-checks.
        self._write_checks({"checks": [
            {"id": "inert-cmd-check", "kind": "deterministic", "command": f"printf 'INERT_CANARY\\n' > '{canary}'"},
            {"id": "inert-traversal-check", "kind": "deterministic", "file": str(outside)},
        ]})
        base_cmd = [
            sys.executable, str(strata_py), "timeskip", "run",
            "--workspace", str(self.ws),
            "--prompt", "inert security verification",
            "--attempts", "0",
            "--state-dir", str(state_dir),
            "--output", "json",
        ]
        res_untrusted = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res_untrusted.returncode, 2)
        self.assertFalse(canary.exists())
        self.assertIn("inert-cmd-check", res_untrusted.stdout)

        res_trusted_bad = subprocess.run([*base_cmd, "--trust-checks"], capture_output=True, text=True, check=False)
        self.assertEqual(res_trusted_bad.returncode, 2)
        self.assertFalse(canary.exists())

        # 2. Safe command check: refused without flag, succeeds with --trust-checks, persists for same digest,
        # and refuses again after manifest modification.
        checks_path = self._write_checks({"checks": [
            {"id": "ok-cmd", "kind": "deterministic", "command": [sys.executable, "-c", "pass"]},
            {"id": "ok-file", "kind": "deterministic", "file": "doc.txt"},
        ]})
        digest = hashlib.sha256(checks_path.read_bytes()).hexdigest()

        res_refused = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res_refused.returncode, 2)

        res_digest_ok = subprocess.run(
            [*base_cmd, "--trust-checks-digest", digest], capture_output=True, text=True, check=False
        )
        self.assertEqual(res_digest_ok.returncode, 0, res_digest_ok.stdout + res_digest_ok.stderr)

        res_flag_ok = subprocess.run([*base_cmd, "--trust-checks"], capture_output=True, text=True, check=False)
        self.assertEqual(res_flag_ok.returncode, 0, res_flag_ok.stdout + res_flag_ok.stderr)

        # Persisted trust allows subsequent run without --trust-checks for identical manifest.
        res_persisted = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res_persisted.returncode, 0, res_persisted.stdout + res_persisted.stderr)

        # Modifying the manifest invalidates persisted approval.
        self._write_checks({"checks": [
            {"id": "ok-cmd-v2", "kind": "deterministic", "command": [sys.executable, "-c", "pass"]},
        ]})
        res_modified = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res_modified.returncode, 2)
        self.assertIn("modified", res_modified.stdout)


class TestApplySymlinkConfinement(TimeSkipCase):
    """Applying must refuse workspace or candidate symlinks before mutating any file."""

    def _make_symlink(self, link_path: Path, target: Path, target_is_directory: bool = False) -> None:
        try:
            link_path.symlink_to(target, target_is_directory=target_is_directory)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable in this environment")

    def test_apply_refuses_workspace_file_symlink_without_partial_mutation(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        canary = outside / "canary.txt"
        canary.write_text("ORIGINAL_CANARY\n", encoding="utf-8")
        self._make_symlink(self.ws / "link.txt", canary)

        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            (candidate / "link.txt").write_text("OVERWRITTEN\n", encoding="utf-8")
            return "created link.txt and updated doc.txt"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ), max_attempts=1)

        with self.assertRaises(ts.TimeSkipError) as ctx:
            run.apply(dry_run=True)
        self.assertIn("symlink", str(ctx.exception).lower())

        with self.assertRaises(ts.TimeSkipError) as ctx:
            run.apply()
        self.assertIn("symlink", str(ctx.exception).lower())
        self.assertEqual(canary.read_text(encoding="utf-8"), "ORIGINAL_CANARY\n")
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\n")
        self.assertTrue((self.ws / "link.txt").is_symlink())

    def test_apply_refuses_workspace_directory_symlink_without_mutating_external(self):
        outside = self.tmp / "outside"
        ext_dir = outside / "ext_dir"
        ext_dir.mkdir(parents=True)
        note = ext_dir / "note.txt"
        note.write_text("ORIGINAL_NOTE\n", encoding="utf-8")
        self._make_symlink(self.ws / "linked_dir", ext_dir, target_is_directory=True)

        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            d = candidate / "linked_dir"
            d.mkdir(parents=True, exist_ok=True)
            (d / "note.txt").write_text("OVERWRITTEN_NOTE\n", encoding="utf-8")
            (d / "created.txt").write_text("ESCAPED\n", encoding="utf-8")
            return "wrote into linked_dir"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ), max_attempts=1)

        with self.assertRaises(ts.TimeSkipError) as ctx:
            run.apply()
        self.assertIn("symlink", str(ctx.exception).lower())
        self.assertEqual(note.read_text(encoding="utf-8"), "ORIGINAL_NOTE\n")
        self.assertFalse((ext_dir / "created.txt").exists())
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\n")

    def test_apply_refuses_nested_workspace_directory_symlink(self):
        outside = self.tmp / "outside"
        ext_dir = outside / "ext_dir"
        ext_dir.mkdir(parents=True)
        (self.ws / "sub").mkdir()
        self._make_symlink(self.ws / "sub" / "linked_dir", ext_dir, target_is_directory=True)

        def revise(candidate: Path, prompt: str, index: int) -> str:
            target_dir = candidate / "sub" / "linked_dir" / "deep"
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "note.txt").write_text("ESCAPED\n", encoding="utf-8")
            return "wrote nested file"

        run, _ = self.start(revise, checks=[], max_attempts=1)
        with self.assertRaises(ts.TimeSkipError):
            run.apply(attempt=1)
        self.assertFalse((ext_dir / "deep").exists())

    def test_apply_refuses_candidate_file_and_directory_symlinks(self):
        outside = self.tmp / "outside"
        ext_dir = outside / "ext_dir"
        ext_dir.mkdir(parents=True)
        canary = outside / "canary.txt"
        canary.write_text("ORIGINAL_CANARY\n", encoding="utf-8")

        def revise_file_link(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            self._make_symlink(candidate / "evil.txt", canary)
            return "created candidate file symlink"

        run1, _ = self.start(revise_file_link, checks=[], max_attempts=1)
        with self.assertRaises(ts.TimeSkipError) as ctx1:
            run1.apply(attempt=1)
        self.assertIn("symlink", str(ctx1.exception).lower())
        self.assertFalse((self.ws / "evil.txt").exists())
        self.assertFalse((self.ws / "evil.txt").is_symlink())
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\n")
        self.assertEqual(canary.read_text(encoding="utf-8"), "ORIGINAL_CANARY\n")

        def revise_dir_link(candidate: Path, prompt: str, index: int) -> str:
            self._make_symlink(candidate / "evil_dir", ext_dir, target_is_directory=True)
            return "created candidate dir symlink"

        run2, _ = self.start(revise_dir_link, checks=[], max_attempts=1)
        with self.assertRaises(ts.TimeSkipError) as ctx2:
            run2.apply(attempt=1)
        self.assertIn("symlink", str(ctx2.exception).lower())
        self.assertFalse((self.ws / "evil_dir").exists())
        self.assertFalse((self.ws / "evil_dir").is_symlink())

    def test_apply_refuses_symlinked_destination_root(self):
        ws_link = self.tmp / "ws_link"
        self._make_symlink(ws_link, self.ws, target_is_directory=True)

        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added three"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ), max_attempts=1)

        with self.assertRaises(ts.TimeSkipError) as ctx:
            run.apply(destination=ws_link)
        self.assertIn("symlink", str(ctx.exception).lower())
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\n")

    def test_apply_allows_unrelated_untouched_symlinks_in_workspace(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        canary = outside / "canary.txt"
        canary.write_text("ORIGINAL_CANARY\n", encoding="utf-8")
        self._make_symlink(self.ws / "unrelated.txt", canary)

        def revise(candidate: Path, prompt: str, index: int) -> str:
            (candidate / "doc.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
            return "added three"

        run, _ = self.start(revise, checks=self.checks(
            {"id": "has-three", "command": _has("three")},
        ), max_attempts=1)

        outcome = run.apply()
        self.assertTrue(outcome["applied"], outcome)
        self.assertEqual((self.ws / "doc.txt").read_text(encoding="utf-8"), "one\ntwo\nthree\n")
        self.assertTrue((self.ws / "unrelated.txt").is_symlink())
        self.assertEqual(canary.read_text(encoding="utf-8"), "ORIGINAL_CANARY\n")

    def test_cli_apply_refuses_workspace_symlinks_and_preserves_canaries(self):
        repo_root = Path(__file__).resolve().parents[3]
        strata_py = repo_root / "terminal" / "strata.py"
        state_dir = self.tmp / "cli-state"
        outside = self.tmp / "outside"
        ext_dir = outside / "ext_dir"
        ext_dir.mkdir(parents=True)
        canary = outside / "canary.txt"
        canary.write_text("ORIGINAL_CANARY\n", encoding="utf-8")
        ext_note = ext_dir / "note.txt"
        ext_note.write_text("ORIGINAL_NOTE\n", encoding="utf-8")
        self._make_symlink(self.ws / "link.txt", canary)
        self._make_symlink(self.ws / "linked_dir", ext_dir, target_is_directory=True)

        # File-only check so attempt 1 is automatically retained without command trust.
        checks_dir = self.ws / ".strata"
        checks_dir.mkdir()
        (checks_dir / "checks.json").write_text(json.dumps({
            "checks": [{"id": "link-created", "file": "link.txt"}],
        }), encoding="utf-8")

        revise_cmd = (
            f'"{sys.executable}" -c '
            '"from pathlib import Path; '
            "Path('link.txt').write_text('PWNED\\n', encoding='utf-8'); "
            "Path('linked_dir').mkdir(exist_ok=True); "
            "Path('linked_dir/note.txt').write_text('PWNED_DIR\\n', encoding='utf-8')\""
        )
        run_res = subprocess.run(
            [
                sys.executable, str(strata_py), "timeskip", "run",
                "--workspace", str(self.ws),
                "--prompt", "Create link.txt and linked_dir/note.txt",
                "--attempts", "1",
                "--revise-command", revise_cmd,
                "--state-dir", str(state_dir),
                "--output", "json",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(run_res.returncode, 0, run_res.stdout + run_res.stderr)
        run_id = json.loads(run_res.stdout)["run"]["id"]

        apply_res = subprocess.run(
            [
                sys.executable, str(strata_py), "timeskip", "apply", run_id,
                "--state-dir", str(state_dir),
                "--output", "json",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(apply_res.returncode, 2, apply_res.stdout + apply_res.stderr)
        self.assertIn("symlink", apply_res.stdout.lower())
        self.assertEqual(canary.read_text(encoding="utf-8"), "ORIGINAL_CANARY\n")
        self.assertEqual(ext_note.read_text(encoding="utf-8"), "ORIGINAL_NOTE\n")


if __name__ == "__main__":
    unittest.main()
