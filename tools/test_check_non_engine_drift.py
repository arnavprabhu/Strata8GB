"""Unit tests for tools/check_non_engine_drift.py and tools/non_engine_diff_budget.json.

    python3 -m unittest tools/test_check_non_engine_drift.py
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import check_non_engine_drift as drift  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_temp_repo(tmp: Path) -> tuple[Path, str]:
    repo = tmp / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "app" / "host").mkdir(parents=True)
    (repo / "terminal" / "strata_control").mkdir(parents=True)
    (repo / "tools").mkdir(parents=True)
    (repo / "app" / "host" / "existing.mjs").write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")
    (repo / "terminal" / "setup.py").write_text("a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n", encoding="utf-8")
    (repo / "terminal" / "clean.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream base")
    base = _git(repo, "rev-parse", "--short=9", "HEAD")
    return repo, base


def _sample_budget(base: str, files: dict) -> dict:
    return {
        "schema_version": 1,
        "upstream_repo": "Niko1221/Strata",
        "upstream_base_commit": base,
        "tracked_prefixes": ["app/", "terminal/"],
        "owner_categories": {
            "fork_overlay": "fork overlay",
            "upstream_pending": "upstream pending",
            "retained_security": "retained security",
        },
        "upstream_pr_batches": {
            "batch_1_security_hardening": {"title": "Batch 1", "scope": "security"},
        },
        "ratchet_procedure": ["1. Run with --report-slack and lower max_hunks."],
        "files": files,
    }


class LiveRepoBudgetTests(unittest.TestCase):
    def test_script_imports_only_stdlib_at_load_time(self):
        src = (ROOT / "tools" / "check_non_engine_drift.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        stdlib = sys.stdlib_module_names | {"__future__"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], stdlib)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], stdlib)

    def test_live_budget_manifest_classifies_all_112_files_and_passes(self):
        budget_path = ROOT / "tools" / "non_engine_diff_budget.json"
        data = json.loads(budget_path.read_text(encoding="utf-8"))
        self.assertEqual(drift.validate_budget_data(data), [])
        self.assertEqual(len(data["files"]), 112)
        self.assertEqual(
            set(data["upstream_pr_batches"]),
            {"batch_1_security_hardening", "batch_2_reliability_parser_perf", "batch_3_ui_telemetry_slimming"},
        )
        problems, _notes, stats = drift.check_repo(ROOT, budget_path, require_upstream=True)
        self.assertEqual(problems, [])
        self.assertEqual(stats["actual_files"], 112)
        self.assertLessEqual(stats["actual_hunks"], stats["budgeted_hunks"])


class DriftEnforcementTests(unittest.TestCase):
    def test_unbudgeted_upstream_file_fails_with_remediation(self):
        with tempfile.TemporaryDirectory() as td:
            repo, base = _init_temp_repo(Path(td))
            budget_path = repo / "tools" / "non_engine_diff_budget.json"
            budget_path.write_text(json.dumps(_sample_budget(base, {})), encoding="utf-8")
            (repo / "terminal" / "clean.py").write_text("x = 10\ny = 2\n", encoding="utf-8")
            problems, _notes, _stats = drift.check_repo(repo, budget_path, require_upstream=True)
            self.assertEqual(len(problems), 1)
            self.assertIn("unbudgeted upstream file `terminal/clean.py`", problems[0])
            self.assertIn("overlay module", problems[0])
            self.assertIn("Niko1221/Strata", problems[0])

    def test_over_budget_hunk_fails_with_owner_specific_remediation(self):
        with tempfile.TemporaryDirectory() as td:
            repo, base = _init_temp_repo(Path(td))
            budget = _sample_budget(base, {
                "terminal/setup.py": {
                    "max_hunks": 1,
                    "owner": "fork_overlay",
                    "batch": "fork_setup_overlay",
                    "rationale": "dispatch hooks",
                },
                "app/host/existing.mjs": {
                    "max_hunks": 1,
                    "owner": "upstream_pending",
                    "batch": "batch_1_security_hardening",
                    "rationale": "security fix",
                },
            })
            budget_path = repo / "tools" / "non_engine_diff_budget.json"
            budget_path.write_text(json.dumps(budget), encoding="utf-8")
            # Two non-adjacent edits create 2 -U0 hunks in each file (> budget 1)
            (repo / "terminal" / "setup.py").write_text("a = 99\nb = 2\nc = 3\nd = 4\ne = 99\n", encoding="utf-8")
            (repo / "app" / "host" / "existing.mjs").write_text("line1_mod\nline2\nline3\nline4\nline5_mod\n", encoding="utf-8")
            problems, _notes, _stats = drift.check_repo(repo, budget_path, require_upstream=True)
            self.assertEqual(len(problems), 2)
            by_file = {p.split("`")[1]: p for p in problems}
            self.assertIn("fork_setup_overlay.py", by_file["terminal/setup.py"])
            self.assertIn("Niko1221/Strata", by_file["app/host/existing.mjs"])
            self.assertIn("batch_1_security_hardening", by_file["app/host/existing.mjs"])

    def test_new_fork_owned_file_is_allowed_outside_modified_budget(self):
        with tempfile.TemporaryDirectory() as td:
            repo, base = _init_temp_repo(Path(td))
            budget_path = repo / "tools" / "non_engine_diff_budget.json"
            budget_path.write_text(json.dumps(_sample_budget(base, {})), encoding="utf-8")
            (repo / "terminal" / "strata_control" / "fork_new_overlay.py").write_text("VALUE = 1\n", encoding="utf-8")
            _git(repo, "add", "terminal/strata_control/fork_new_overlay.py")
            _git(repo, "commit", "-m", "add fork overlay")
            problems, _notes, stats = drift.check_repo(repo, budget_path, require_upstream=True)
            self.assertEqual(problems, [])
            self.assertEqual(stats["actual_files"], 0)
            self.assertEqual(stats["actual_hunks"], 0)

    def test_missing_upstream_commit_handles_shallow_clone_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            repo, _base = _init_temp_repo(Path(td))
            budget_path = repo / "tools" / "non_engine_diff_budget.json"
            budget_path.write_text(json.dumps(_sample_budget("deadbeef0", {})), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = drift.main(["--root", str(repo), "--budget", str(budget_path)])
            self.assertEqual(rc, 0)
            self.assertIn("note: upstream deadbeef0", buf.getvalue())
            buf_req = io.StringIO()
            with contextlib.redirect_stdout(buf_req):
                rc_req = drift.main(["--root", str(repo), "--budget", str(budget_path), "--require-upstream"])
            self.assertEqual(rc_req, 1)
            self.assertIn("FAIL upstream deadbeef0", buf_req.getvalue())


if __name__ == "__main__":
    unittest.main()
