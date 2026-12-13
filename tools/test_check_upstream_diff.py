"""Unit tests for tools/check_upstream_diff.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "tools" / "check_upstream_diff.py"

sys.path.insert(0, str(REPO / "tools"))
import check_upstream_diff as cud  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


class TestCheckUpstreamDiff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        _git(self.repo, "init")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")

        (self.repo / "engine" / "src").mkdir(parents=True)
        (self.repo / "engine" / "src" / "a.cpp").write_text("int a = 1;\nint b = 2;\nint c = 3;\n", encoding="utf-8")
        (self.repo / "engine" / "src" / "b.cpp").write_text("int x = 10;\nint y = 20;\n", encoding="utf-8")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-m", "upstream base")
        self.base_sha = _git(self.repo, "rev-parse", "HEAD")

        # Fork commit modifies a.cpp (1 hunk, 2 lines) and adds a new fork-only file (ignored by budget)
        (self.repo / "engine" / "src" / "a.cpp").write_text("int a = 1;\nint b = 22;\nint c = 3;\n", encoding="utf-8")
        (self.repo / "engine" / "include" / "strata" / "fork").mkdir(parents=True)
        (self.repo / "engine" / "include" / "strata" / "fork" / "ext.hpp").write_text("#pragma once\n", encoding="utf-8")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-m", "fork change")

        measured = cud.measure_upstream_diff(self.repo, self.base_sha, "engine/")
        self.baseline_path = Path(self.tmp.name) / "baseline.json"
        self.baseline_path.write_text(json.dumps(cud.make_baseline_dict(measured), indent=2), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_passes_at_baseline_and_ignores_added_fork_files(self):
        (self.repo / "engine" / "include" / "strata" / "fork" / "more.hpp").write_text("// fork\n", encoding="utf-8")
        rc = cud.main(["--repo", str(self.repo), "--baseline", str(self.baseline_path)])
        self.assertEqual(rc, 0)

    def test_fails_when_hunk_grows_on_tracked_file(self):
        (self.repo / "engine" / "src" / "a.cpp").write_text("int a = 9;\nint b = 22;\nint c = 3;\n", encoding="utf-8")
        rc = cud.main(["--repo", str(self.repo), "--baseline", str(self.baseline_path)])
        self.assertEqual(rc, 1)

    def test_fails_when_unlisted_upstream_file_is_modified(self):
        (self.repo / "engine" / "src" / "b.cpp").write_text("int x = 99;\nint y = 20;\n", encoding="utf-8")
        rc = cud.main(["--repo", str(self.repo), "--baseline", str(self.baseline_path)])
        self.assertEqual(rc, 1)

    def test_fails_when_upstream_file_is_deleted(self):
        (self.repo / "engine" / "src" / "b.cpp").unlink()
        rc = cud.main(["--repo", str(self.repo), "--baseline", str(self.baseline_path)])
        self.assertEqual(rc, 1)

    def test_passes_when_diff_shrinks_below_baseline(self):
        (self.repo / "engine" / "src" / "a.cpp").write_text("int a = 1;\nint b = 2;\nint c = 3;\n", encoding="utf-8")
        rc = cud.main(["--repo", str(self.repo), "--baseline", str(self.baseline_path)])
        self.assertEqual(rc, 0)

    def test_exits_2_on_invalid_baseline(self):
        bad = Path(self.tmp.name) / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        rc = cud.main(["--repo", str(self.repo), "--baseline", str(bad)])
        self.assertEqual(rc, 2)

    def test_exits_2_on_missing_base_commit(self):
        rc = cud.main([
            "--repo", str(self.repo),
            "--baseline", str(self.baseline_path),
            "--base", "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        ])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
