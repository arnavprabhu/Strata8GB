"""Unit tests for tools/check_fork_isolation.py.

Run:  python -m unittest tools.test_check_fork_isolation   (or pytest tools/test_check_fork_isolation.py)
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_fork_isolation as cfi  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _write(repo: Path, rel: str, text: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")


def _commit_all(repo: Path, msg: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _make_fixture_repo(tmp: str) -> tuple[Path, str, str]:
    """Create a synthetic git repo with:
      - commit 1 (upstream): upstream files including settings-register.json and C++ engine files
      - commit 2 (main): grandfathered fork edits + fork-owned files + allowlist
    Returns (repo_path, upstream_sha, main_sha).
    """
    repo = Path(tmp)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    _write(repo, "terminal/data/settings-register.json", '{"version": 1, "settings": []}\n')
    _write(
        repo,
        "engine/src/core/conversation_snapshot.cpp",
        (
            "bool park_host_memcpy_on() {\n"
            "    static const bool on = [] {\n"
            '        const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
            "        return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
            "    }();\n"
            "    return on;\n"
            "}\n"
        ),
    )
    _write(
        repo,
        "engine/src/q4lite/q4_mixers_fn.cu",
        (
            "void init_mixers(bool ke, int dev) {\n"
            "    bool use_fast = false;\n"
            "    elastic_ix_ = (ke_ != nullptr) && (bw::elastic_on(opt.device) || q4_elastic_ix_enabled());\n"
            "}\n"
        ),
    )
    _write(repo, "engine/src/untouched_upstream.cpp", "int untouched() { return 1; }\n")
    _write(repo, "engine/src/grandfathered.cpp", "int grandfathered() { return 1; }\n")
    upstream_sha = _commit_all(repo, "upstream v0.2.35")

    # Fork baseline on main: modify grandfathered.cpp and add fork-owned files
    _write(repo, "engine/src/grandfathered.cpp", "int grandfathered() { return 2; }\n")
    _write(repo, "terminal/data/settings-register-fork.json", '{"version": 1, "settings": []}\n')
    _write(repo, "README.md", f"Strata8GB tracks upstream [Niko1221/Strata](https://example.com) (`{upstream_sha[:9]}`).\n")
    _write(
        repo,
        "tools/fork_isolation_allowlist.json",
        json.dumps(
            {
                "version": 1,
                "sync_labels": ["upstream-sync"],
                "allowed_upstream_files": [],
                "allowed_default_flips": [],
            },
            indent=2,
        ) + "\n",
    )
    main_sha = _commit_all(repo, "fork baseline")
    return repo, upstream_sha, main_sha


class ForkIsolationTests(unittest.TestCase):
    def test_fork_only_changes_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            _git(repo, "checkout", "-b", "pr/fork-only")
            _write(repo, "tools/new_fork_helper.py", "def helper(): return True\n")
            _write(repo, "terminal/data/settings-register-fork.json", '{"version": 1, "settings": [{"name": "STRATA_FORK_NEW"}]}\n')
            head_sha = _commit_all(repo, "add fork helper")

            summary_file = repo / "summary.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                    "--summary-file", str(summary_file),
                ])
            self.assertEqual(rc, 0, buf.getvalue())
            summary_text = summary_file.read_text(encoding="utf-8")
            self.assertIn("Fork Isolation Gate: PASS", summary_text)
            self.assertIn("**Fork-owned files**: 2", summary_text)

    def test_grandfathered_upstream_edit_without_default_flip_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            _git(repo, "checkout", "-b", "pr/grandfathered")
            _write(repo, "engine/src/grandfathered.cpp", "int grandfathered() { return 3; }\n")
            head_sha = _commit_all(repo, "update grandfathered")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("engine/src/grandfathered.cpp", buf.getvalue())
            self.assertIn("grandfathered upstream", buf.getvalue())

    def test_newly_touched_upstream_file_fails_unless_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            _git(repo, "checkout", "-b", "pr/new-upstream")
            _write(repo, "engine/src/untouched_upstream.cpp", "int untouched() { return 42; }\n")
            head_sha = _commit_all(repo, "edit untouched upstream file")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 1)
            self.assertIn("engine/src/untouched_upstream.cpp", buf.getvalue())
            self.assertIn("fork_isolation_allowlist.json", buf.getvalue())

            # Adding an allowlist entry makes it pass
            _write(
                repo,
                "tools/fork_isolation_allowlist.json",
                json.dumps(
                    {
                        "version": 1,
                        "sync_labels": ["upstream-sync"],
                        "allowed_upstream_files": [
                            {"path": "engine/src/untouched_upstream.cpp", "reason": "reviewed exception", "owner": "test"}
                        ],
                        "allowed_default_flips": [],
                    },
                    indent=2,
                ) + "\n",
            )
            head_sha2 = _commit_all(repo, "allowlist untouched upstream file")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha2,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc2, 0, buf2.getvalue())

    def test_editing_upstream_settings_register_fails_and_explains_remediation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            _git(repo, "checkout", "-b", "pr/edit-register")
            _write(repo, "terminal/data/settings-register.json", '{"version": 1, "settings": [{"name": "X"}]}\n')
            head_sha = _commit_all(repo, "edit upstream register")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 1)
            out = buf.getvalue()
            self.assertIn("terminal/data/settings-register.json", out)
            self.assertIn("settings-register-fork.json", out)

    def test_env_default_flip_fails_unless_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            # Grandfather conversation_snapshot.cpp on main so only default-flip triggers
            _write(
                repo,
                "engine/src/core/conversation_snapshot.cpp",
                (
                    "// fork comment\n"
                    "bool park_host_memcpy_on() {\n"
                    "    static const bool on = [] {\n"
                    '        const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
                    "        return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                    "    }();\n"
                    "    return on;\n"
                    "}\n"
                ),
            )
            main_sha = _commit_all(repo, "grandfather conversation_snapshot.cpp")

            _git(repo, "checkout", "-b", "pr/flip-env-default")
            _write(
                repo,
                "engine/src/core/conversation_snapshot.cpp",
                (
                    "// fork comment\n"
                    "bool park_host_memcpy_on() {\n"
                    "    static const bool on = [] {\n"
                    '        const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
                    "        return v == nullptr || v[0] != '0';\n"
                    "    }();\n"
                    "    return on;\n"
                    "}\n"
                ),
            )
            head_sha = _commit_all(repo, "flip STRATA_PARK_HOST_MEMCPY default to on")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 1)
            self.assertIn("STRATA_PARK_HOST_MEMCPY", buf.getvalue())

            # Allowlist the default flip -> passes
            _write(
                repo,
                "tools/fork_isolation_allowlist.json",
                json.dumps(
                    {
                        "version": 1,
                        "sync_labels": ["upstream-sync"],
                        "allowed_upstream_files": [],
                        "allowed_default_flips": [
                            {
                                "path": "engine/src/core/conversation_snapshot.cpp",
                                "symbol": "STRATA_PARK_HOST_MEMCPY",
                                "reason": "benchmarked",
                                "owner": "test",
                            }
                        ],
                    },
                    indent=2,
                ) + "\n",
            )
            head_sha2 = _commit_all(repo, "allowlist default flip")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha2,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc2, 0, buf2.getvalue())

    def test_feature_gate_removal_and_bool_default_flip_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            # Grandfather q4_mixers_fn.cu on main
            _write(
                repo,
                "engine/src/q4lite/q4_mixers_fn.cu",
                (
                    "// fork comment\n"
                    "void init_mixers(bool ke, int dev) {\n"
                    "    bool use_fast = false;\n"
                    "    elastic_ix_ = (ke_ != nullptr) && (bw::elastic_on(opt.device) || q4_elastic_ix_enabled());\n"
                    "}\n"
                ),
            )
            main_sha = _commit_all(repo, "grandfather q4_mixers_fn.cu")

            _git(repo, "checkout", "-b", "pr/gate-removal")
            _write(
                repo,
                "engine/src/q4lite/q4_mixers_fn.cu",
                (
                    "// fork comment\n"
                    "void init_mixers(bool ke, int dev) {\n"
                    "    bool use_fast = true;\n"
                    "    elastic_ix_ = (ke_ != nullptr);\n"
                    "}\n"
                ),
            )
            head_sha = _commit_all(repo, "enable elastic_ix_ and use_fast by default")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 1)
            out = buf.getvalue()
            self.assertIn("elastic_ix_", out)
            self.assertIn("use_fast", out)

    def test_upstream_sync_label_bypasses_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            _git(repo, "checkout", "-b", "pr/upstream-sync")
            _write(repo, "terminal/data/settings-register.json", '{"version": 1, "settings": [{"name": "UPSTREAM_NEW"}]}\n')
            _write(repo, "engine/src/untouched_upstream.cpp", "int untouched() { return 99; }\n")
            head_sha = _commit_all(repo, "sync upstream v0.2.37")

            summary_file = repo / "gh_summary.md"
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_file)}), redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                    "--pr-labels", "enhancement,upstream-sync",
                ])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("BYPASSED (upstream-sync)", summary_file.read_text(encoding="utf-8"))

    def test_pinned_baseline_blocks_bypassed_commit_between_baseline_and_merge_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, baseline_sha = _make_fixture_repo(tmp)
            # Pin baseline_commit to baseline_sha before a bypassed commit lands on main
            _write(
                repo,
                "tools/fork_isolation_allowlist.json",
                json.dumps(
                    {
                        "version": 1,
                        "baseline_commit": baseline_sha,
                        "sync_labels": ["upstream-sync"],
                        "allowed_upstream_files": [],
                        "allowed_default_flips": [],
                    },
                    indent=2,
                ) + "\n",
            )
            _commit_all(repo, "pin baseline_commit")

            # Bypassed commit directly on main touches an untouched upstream file
            _write(repo, "engine/src/untouched_upstream.cpp", "int untouched() { return 2; }\n")
            main_after_bypass = _commit_all(repo, "bypassed emergency edit to untouched_upstream.cpp")

            # A subsequent PR based on main_after_bypass touches untouched_upstream.cpp again:
            # it must NOT be grandfathered because baseline_commit is pinned before the bypass.
            _git(repo, "checkout", "-b", "pr/after-bypass")
            _write(repo, "engine/src/untouched_upstream.cpp", "int untouched() { return 3; }\n")
            head_sha = _commit_all(repo, "pr edit to untouched_upstream.cpp")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_after_bypass,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 1, buf.getvalue())
            self.assertIn("engine/src/untouched_upstream.cpp", buf.getvalue())
            self.assertIn(baseline_sha[:12], buf.getvalue())

            # Drift check on main_after_bypass also flags the bypassed commit directly
            buf_drift = io.StringIO()
            with redirect_stdout(buf_drift):
                rc_drift = cfi.main([
                    "--root", str(repo),
                    "--check-drift",
                    "--head", main_after_bypass,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_drift, 1, buf_drift.getvalue())
            self.assertIn("Mode**: `drift`", buf_drift.getvalue())
            self.assertIn("engine/src/untouched_upstream.cpp", buf_drift.getvalue())

            # Allowlisting the file makes both PR and drift checks pass
            _write(
                repo,
                "tools/fork_isolation_allowlist.json",
                json.dumps(
                    {
                        "version": 1,
                        "baseline_commit": baseline_sha,
                        "sync_labels": ["upstream-sync"],
                        "allowed_upstream_files": [
                            {"path": "engine/src/untouched_upstream.cpp", "reason": "reviewed", "owner": "test"}
                        ],
                        "allowed_default_flips": [],
                    },
                    indent=2,
                ) + "\n",
            )
            head_allowlisted = _commit_all(repo, "allowlist untouched_upstream.cpp")

            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = cfi.main([
                    "--root", str(repo),
                    "--base", main_after_bypass,
                    "--head", head_allowlisted,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_ok, 0, buf_ok.getvalue())

            buf_drift_ok = io.StringIO()
            with redirect_stdout(buf_drift_ok):
                rc_drift_ok = cfi.main([
                    "--root", str(repo),
                    "--check-drift",
                    "--head", head_allowlisted,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_drift_ok, 0, buf_drift_ok.getvalue())

    def test_include_worktree_flags_uncommitted_upstream_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            # Clean working tree passes
            buf_clean = io.StringIO()
            with redirect_stdout(buf_clean):
                rc_clean = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", "HEAD",
                    "--upstream-commit", upstream_sha,
                    "--include-worktree",
                ])
            self.assertEqual(rc_clean, 0, buf_clean.getvalue())

            # Uncommitted local edit to an untouched upstream file fails with exit 1
            _write(repo, "engine/src/untouched_upstream.cpp", "int untouched() { return 999; }\n")
            buf_dirty = io.StringIO()
            with redirect_stdout(buf_dirty):
                rc_dirty = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", "HEAD",
                    "--upstream-commit", upstream_sha,
                    "--include-worktree",
                ])
            self.assertEqual(rc_dirty, 1, buf_dirty.getvalue())
            self.assertIn("engine/src/untouched_upstream.cpp", buf_dirty.getvalue())

    def test_drift_check_requires_pinned_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--check-drift",
                    "--head", main_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
