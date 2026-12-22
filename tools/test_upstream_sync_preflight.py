"""Unit tests for tools/upstream_sync_preflight.py (offline, temp git repos)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upstream_sync_preflight as preflight  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    return repo


def _write(repo: Path, rel: str, text: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class UpstreamSyncPreflightTests(unittest.TestCase):
    def test_clean_ancestor_sync_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_repo(Path(td))
            _write(repo, "engine/CMakeLists.txt", "project(strata VERSION 0.1.89 LANGUAGES CXX)\n")
            _write(repo, ".github/workflows/check.yml", "name: check\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")
            upstream_sha = _git(repo, "rev-parse", "HEAD")

            _write(repo, "README.md", "fork readme\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "fork change")

            report = preflight.run_preflight(repo, upstream_sha, run_metadata_script=False)
            self.assertTrue(report.ok)
            self.assertTrue(report.is_ancestor)
            self.assertEqual(report.total_collisions, 0)
            self.assertEqual(report.workflow_conflicts, [])
            self.assertEqual(report.metadata_errors, [])
            self.assertEqual(preflight.main(["--repo", str(repo), "--upstream", upstream_sha, "--no-metadata-script"]), 0)

    def test_groups_colliding_paths_and_flags_modify_delete_workflow_and_version_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_repo(Path(td))
            _write(repo, "engine/CMakeLists.txt", "project(strata VERSION 0.1.85 LANGUAGES CXX)\n")
            _write(repo, "engine/src/a.cpp", "int a = 1;\n")
            _write(repo, "engine/src/b.cpp", "int b = 1;\n")
            _write(repo, "terminal/setup.py", "x = 1\n")
            _write(repo, "README.md", "base\n")
            _write(repo, ".github/workflows/intake.yml", "name: intake\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")

            # Upstream branch modifies intake.yml, bumps engine version, and touches engine/ + terminal/ + README.md
            _git(repo, "checkout", "-b", "upstream-branch")
            _write(repo, "engine/CMakeLists.txt", "project(strata VERSION 0.1.89 LANGUAGES CXX)\n")
            _write(repo, "engine/src/a.cpp", "int a = 2;\n")
            _write(repo, "engine/src/b.cpp", "int b = 2;\n")
            _write(repo, "terminal/setup.py", "x = 2\n")
            _write(repo, "README.md", "upstream\n")
            _write(repo, ".github/workflows/intake.yml", "name: intake v2\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "upstream v0.2.37")
            upstream_sha = _git(repo, "rev-parse", "HEAD")

            # Fork main deletes intake.yml and edits the same engine/terminal/README files
            _git(repo, "checkout", "main")
            _git(repo, "rm", ".github/workflows/intake.yml")
            _write(repo, "engine/src/a.cpp", "int a = 3;\n")
            _write(repo, "engine/src/b.cpp", "int b = 3;\n")
            _write(repo, "terminal/setup.py", "x = 3\n")
            _write(repo, "README.md", "fork\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "fork changes")

            report = preflight.run_preflight(repo, upstream_sha, run_metadata_script=False)
            self.assertFalse(report.ok)
            self.assertFalse(report.is_ancestor)
            self.assertEqual(report.total_collisions, 5)
            self.assertEqual(report.collisions_by_dir["engine/"], ["engine/src/a.cpp", "engine/src/b.cpp"])
            self.assertEqual(report.collisions_by_dir["terminal/"], ["terminal/setup.py"])
            self.assertEqual(report.collisions_by_dir["README.md"], ["README.md"])
            self.assertEqual(report.collisions_by_dir[".github/"], [".github/workflows/intake.yml"])
            self.assertTrue(any("intake.yml" in m and "modify-delete" in m for m in report.workflow_conflicts))
            self.assertTrue(any("0.1.85" in m and "0.1.89" in m for m in report.metadata_errors))

            # CLI exits 1 on conflict/mismatch
            rc = preflight.main(["--repo", str(repo), "--upstream", upstream_sha, "--no-metadata-script", "--json"])
            self.assertEqual(rc, 1)

    def test_real_repo_passes_against_merged_upstream(self) -> None:
        try:
            preflight._rev_parse(preflight.ROOT, "7c98495a3")
        except ValueError as exc:
            self.skipTest(f"upstream commit unavailable in shallow checkout: {exc}")
        report = preflight.run_preflight(preflight.ROOT, "7c98495a3")
        self.assertTrue(report.ok, f"preflight failed:\n{preflight.format_report(report)}")
        self.assertTrue(report.is_ancestor)
        self.assertEqual(report.head_engine_version, "0.1.89")
        self.assertEqual(report.upstream_engine_version, "0.1.89")
        # JSON round-trip check
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertTrue(payload["ok"])


if __name__ == "__main__":
    unittest.main()
