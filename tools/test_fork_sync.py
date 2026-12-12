#!/usr/bin/env python3
"""Unit and integration tests for tools/fork_sync.py."""
import os
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import fork_sync  # noqa: E402


def git(cwd, *args):
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def write_file(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def make_manifest(pin, rows, upstream="https://github.com/Niko1221/Strata.git"):
    lines = [
        "# Test Fork Manifest",
        "",
        "upstream: %s" % upstream,
        "pin: %s" % pin,
        "",
        "<!-- fork-patches:begin -->",
        "```",
        "# policy status patch-id path",
        *rows,
        "```",
        "<!-- fork-patches:end -->",
        "",
    ]
    return "\n".join(lines)


class ForkSyncTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = os.path.join(self.tmp.name, "fork")
        os.makedirs(self.repo)
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.name", "Test User")
        git(self.repo, "config", "user.email", "test@example.com")

        # Upstream base commit
        write_file(os.path.join(self.repo, "README.md"), "upstream readme\n")
        write_file(os.path.join(self.repo, "engine.cpp"), "int v() { return 1; }\n")
        write_file(os.path.join(self.repo, ".github/workflows/check.yml"), "name: check\n")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "upstream base")
        self.base_sha = git(self.repo, "rev-parse", "HEAD")

        # Fork commits
        write_file(os.path.join(self.repo, "engine.cpp"), "int v() { return 2; }\n")
        git(self.repo, "add", "engine.cpp")
        git(self.repo, "commit", "-m", "[Engine] fork optimization")

        git(self.repo, "rm", ".github/workflows/check.yml")
        git(self.repo, "commit", "-m", "[Other] strip workflow")

        write_file(
            os.path.join(self.repo, "FORK_PATCHES.md"),
            make_manifest(
                self.base_sha,
                [
                    "delete D strip-workflows .github/workflows/check.yml",
                    "patch A fork-sync FORK_PATCHES.md",
                    "patch M engine-opt engine.cpp",
                ],
            ),
        )
        git(self.repo, "add", "FORK_PATCHES.md")
        git(self.repo, "commit", "-m", "[Other] add fork manifest")

    def tearDown(self):
        self.tmp.cleanup()

    def test_check_passes_when_clean(self):
        rc = fork_sync.main(["--root", self.repo, "check"])
        self.assertEqual(rc, 0)

    def test_check_fails_on_unlisted_modification(self):
        write_file(os.path.join(self.repo, "README.md"), "modified unlisted\n")
        rc = fork_sync.main(["--root", self.repo, "check"])
        self.assertEqual(rc, 1)

    def test_check_fails_on_status_mismatch(self):
        write_file(
            os.path.join(self.repo, "FORK_PATCHES.md"),
            make_manifest(
                self.base_sha,
                [
                    "delete D strip-workflows .github/workflows/check.yml",
                    "patch M fork-sync FORK_PATCHES.md",
                    "patch M engine-opt engine.cpp",
                ],
            ),
        )
        rc = fork_sync.main(["--root", self.repo, "check"])
        self.assertEqual(rc, 1)

    def test_init_upstream_sets_remote_and_drivers_without_modifying_tracked_files(self):
        rc = fork_sync.main(["--root", self.repo, "init-upstream"])
        self.assertEqual(rc, 0)
        self.assertEqual(git(self.repo, "remote", "get-url", "upstream"), "https://github.com/Niko1221/Strata.git")
        self.assertEqual(git(self.repo, "config", "--local", "merge.fork-ours.driver"), "true")
        self.assertEqual(git(self.repo, "config", "--local", "merge.fork-delete.driver"), "rm -f %A")
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")

        # Idempotent re-run
        rc2 = fork_sync.main(["--root", self.repo, "init-upstream"])
        self.assertEqual(rc2, 0)

    def test_sync_replays_fork_commits_and_resolves_deleted_workflow_conflict(self):
        # Create a bare upstream repo with a new commit that edits the deleted workflow and adds a new file
        upstream_work = os.path.join(self.tmp.name, "upstream-work")
        git(self.tmp.name, "clone", self.repo, upstream_work)
        git(upstream_work, "config", "user.name", "Upstream Dev")
        git(upstream_work, "config", "user.email", "up@example.com")
        git(upstream_work, "checkout", "-B", "main", self.base_sha)
        write_file(os.path.join(upstream_work, ".github/workflows/check.yml"), "name: check v2\n")
        write_file(os.path.join(upstream_work, "upstream_new.txt"), "hello upstream\n")
        git(upstream_work, "add", ".")
        git(upstream_work, "commit", "-m", "upstream update modifying workflow")
        new_upstream_sha = git(upstream_work, "rev-parse", "HEAD")

        # Configure upstream remote pointing to upstream_work
        rc = fork_sync.main(["--root", self.repo, "init-upstream", "--url", upstream_work])
        self.assertEqual(rc, 0)

        # Dry-run succeeds and leaves HEAD unchanged
        head_before = git(self.repo, "rev-parse", "HEAD")
        rc_dry = fork_sync.main(["--root", self.repo, "sync", "--dry-run"])
        self.assertEqual(rc_dry, 0)
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), head_before)

        # Real sync fetches upstream/main, resolves workflow modify/delete conflict, updates pin
        rc_sync = fork_sync.main(["--root", self.repo, "sync"])
        self.assertEqual(rc_sync, 0)

        self.assertTrue(os.path.isfile(os.path.join(self.repo, "upstream_new.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.repo, ".github/workflows/check.yml")))
        with open(os.path.join(self.repo, "engine.cpp"), encoding="utf-8") as f:
            self.assertIn("return 2;", f.read())

        manifest = fork_sync.parse_manifest(os.path.join(self.repo, "FORK_PATCHES.md"))
        self.assertEqual(manifest["pin"], new_upstream_sha)
        self.assertEqual(fork_sync.main(["--root", self.repo, "check"]), 0)


if __name__ == "__main__":
    unittest.main()
