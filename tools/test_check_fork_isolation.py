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

    def test_moving_upstream_switch_into_fork_header_detects_default_flip(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            # Grandfather engine/src/grandfathered.cpp with an opt-in upstream env switch
            _write(
                repo,
                "engine/src/grandfathered.cpp",
                (
                    "#include <cstdlib>\n"
                    "bool slot_copy_direct_on() {\n"
                    '    const char* v = std::getenv("STRATA_SLOT_COPY_DIRECT");\n'
                    "    return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                    "}\n"
                ),
            )
            main_sha = _commit_all(repo, "add opt-in switch to grandfathered file")

            # 1. Extract into a fork-owned header preserving the same default (off) -> PASS
            _git(repo, "checkout", "-b", "pr/extract-same-default")
            _write(
                repo,
                "engine/include/strata/core/slot_copy_defaults.hpp",
                (
                    "#pragma once\n"
                    "#include <cstdlib>\n"
                    "namespace strata::core {\n"
                    "inline bool slot_copy_direct_resolve(const char* v) noexcept {\n"
                    "    return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                    "}\n"
                    "inline bool slot_copy_direct_env() noexcept {\n"
                    '    return slot_copy_direct_resolve(std::getenv("STRATA_SLOT_COPY_DIRECT"));\n'
                    "}\n"
                    "}  // namespace strata::core\n"
                ),
            )
            _write(
                repo,
                "engine/src/grandfathered.cpp",
                (
                    '#include "strata/core/slot_copy_defaults.hpp"\n'
                    "bool slot_copy_direct_on() {\n"
                    "    return strata::core::slot_copy_direct_env();\n"
                    "}\n"
                ),
            )
            head_same = _commit_all(repo, "extract switch into fork header with same default")
            buf_same = io.StringIO()
            with redirect_stdout(buf_same):
                rc_same = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_same,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_same, 0, buf_same.getvalue())

            # 2. Flip default inside the fork-owned header (off -> on) -> FAIL
            _write(
                repo,
                "engine/include/strata/core/slot_copy_defaults.hpp",
                (
                    "#pragma once\n"
                    "#include <cstdlib>\n"
                    "namespace strata::core {\n"
                    "inline bool slot_copy_direct_resolve(const char* v) noexcept {\n"
                    "    return v == nullptr || v[0] == '\\0' || v[0] != '0';\n"
                    "}\n"
                    "inline bool slot_copy_direct_env() noexcept {\n"
                    '    return slot_copy_direct_resolve(std::getenv("STRATA_SLOT_COPY_DIRECT"));\n'
                    "}\n"
                    "}  // namespace strata::core\n"
                ),
            )
            head_flip = _commit_all(repo, "flip default in fork-owned header")
            buf_flip = io.StringIO()
            with redirect_stdout(buf_flip):
                rc_flip = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_flip,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_flip, 1, buf_flip.getvalue())
            self.assertIn("STRATA_SLOT_COPY_DIRECT", buf_flip.getvalue())
            self.assertIn("slot_copy_defaults.hpp", buf_flip.getvalue())

            # 3. Allowlist the flip -> PASS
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
                                "path": "engine/include/strata/core/slot_copy_defaults.hpp",
                                "symbol": "STRATA_SLOT_COPY_DIRECT",
                                "reason": "benchmarked",
                                "owner": "test",
                            }
                        ],
                    },
                    indent=2,
                ) + "\n",
            )
            head_allow = _commit_all(repo, "allowlist cross-file default flip")
            buf_allow = io.StringIO()
            with redirect_stdout(buf_allow):
                rc_allow = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_allow,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_allow, 0, buf_allow.getvalue())

    def test_new_default_on_switches_in_engine_and_non_engine_fail_unless_allowlisted(self):
        cases = [
            (
                "engine-header",
                "engine/include/strata/core/fork_new_switch.hpp",
                'inline bool new_opt() { const char* v = std::getenv("STRATA_NEW_ENG_OFF"); return v != nullptr && v[0] != \'0\'; }\n',
                'inline bool new_opt() { const char* v = std::getenv("STRATA_NEW_ENG_ON"); return v == nullptr || v[0] != \'0\'; }\n',
                "STRATA_NEW_ENG_ON",
            ),
            (
                "terminal-py",
                "terminal/strata_cli/fork_flags.py",
                'import os\nNEW_OPT = os.environ.get("STRATA_NEW_TERM_OFF") == "1"\n',
                'import os\nNEW_OPT = os.environ.get("STRATA_NEW_TERM_ON") != "0"\n',
                "STRATA_NEW_TERM_ON",
            ),
            (
                "app-mjs",
                "app/host/server/fork_flags.mjs",
                "export const newOpt = process.env.STRATA_NEW_APP_OFF === '1';\n",
                "export const newOpt = process.env.STRATA_NEW_APP_ON !== '0';\n",
                "STRATA_NEW_APP_ON",
            ),
            (
                "cmake",
                "engine/CMakeLists.txt",
                'option(STRATA_NEW_CMAKE_OFF "opt-in build flag" OFF)\n',
                'option(STRATA_NEW_CMAKE_ON "default-on build flag" ON)\n',
                "STRATA_NEW_CMAKE_ON",
            ),
        ]
        for label, rel_path, off_content, on_content, symbol in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
                    # Opt-in (default off) switch passes
                    _git(repo, "checkout", "-b", f"pr/{label}-off")
                    _write(repo, rel_path, off_content)
                    head_off = _commit_all(repo, f"add default-off {label}")
                    buf_off = io.StringIO()
                    with redirect_stdout(buf_off):
                        rc_off = cfi.main([
                            "--root", str(repo),
                            "--base", main_sha,
                            "--head", head_off,
                            "--upstream-commit", upstream_sha,
                        ])
                    self.assertEqual(rc_off, 0, buf_off.getvalue())

                    # Default-on switch fails
                    _write(repo, rel_path, on_content)
                    head_on = _commit_all(repo, f"add default-on {label}")
                    buf_on = io.StringIO()
                    with redirect_stdout(buf_on):
                        rc_on = cfi.main([
                            "--root", str(repo),
                            "--base", main_sha,
                            "--head", head_on,
                            "--upstream-commit", upstream_sha,
                        ])
                    self.assertEqual(rc_on, 1, buf_on.getvalue())
                    self.assertIn(symbol, buf_on.getvalue())

                    # Allowlisting the new default-on switch passes
                    _write(
                        repo,
                        "tools/fork_isolation_allowlist.json",
                        json.dumps(
                            {
                                "version": 1,
                                "sync_labels": ["upstream-sync"],
                                "allowed_upstream_files": [],
                                "allowed_default_flips": [
                                    {"path": rel_path, "symbol": symbol, "reason": "approved", "owner": "test"}
                                ],
                            },
                            indent=2,
                        ) + "\n",
                    )
                    head_allow = _commit_all(repo, f"allowlist {symbol}")
                    buf_allow = io.StringIO()
                    with redirect_stdout(buf_allow):
                        rc_allow = cfi.main([
                            "--root", str(repo),
                            "--base", main_sha,
                            "--head", head_allow,
                            "--upstream-commit", upstream_sha,
                        ])
                    self.assertEqual(rc_allow, 0, buf_allow.getvalue())

    def test_non_engine_cmake_and_python_default_flip_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            _write(repo, "engine/CMakeLists.txt", 'option(STRATA_BUILD_EXTRA "extra" OFF)\n')
            _write(repo, "terminal/strata_cli/flags.py", 'import os\nENABLED = os.environ.get("STRATA_TERM_FAST") == "1"\n')
            main_sha = _commit_all(repo, "add baseline cmake and python flags")

            _git(repo, "checkout", "-b", "pr/flip-non-engine")
            _write(repo, "engine/CMakeLists.txt", 'option(STRATA_BUILD_EXTRA "extra" ON)\n')
            _write(repo, "terminal/strata_cli/flags.py", 'import os\nENABLED = os.environ.get("STRATA_TERM_FAST") != "0"\n')
            head_sha = _commit_all(repo, "flip cmake and python defaults")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_sha,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc, 1, buf.getvalue())
            out = buf.getvalue()
            self.assertIn("STRATA_BUILD_EXTRA", out)
            self.assertIn("STRATA_TERM_FAST", out)

    def test_single_hop_helper_wrapped_gate_passes_and_removed_gate_inside_helper_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, upstream_sha, main_sha = _make_fixture_repo(tmp)
            # Grandfather conversation_snapshot.cpp with an inline park_host_memcpy_on() gate
            _write(
                repo,
                "engine/src/core/conversation_snapshot.cpp",
                (
                    "// fork baseline\n"
                    "bool park_host_memcpy_on() {\n"
                    '    const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
                    "    return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                    "}\n"
                    "void save_kv(int kv_mode) {\n"
                    "    const bool fast_host = park_host_memcpy_on() && kv_mode != 0;\n"
                    "    (void)fast_host;\n"
                    "}\n"
                ),
            )
            main_sha = _commit_all(repo, "grandfather conversation_snapshot.cpp with inline gate")

            # 1. Refactor inline gate into resolve_host_planes in same file -> PASS
            _git(repo, "checkout", "-b", "pr/helper-wrapped-gate")
            wrapped_src = (
                "// fork baseline\n"
                "bool park_host_memcpy_on() {\n"
                '    const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
                "    return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                "}\n"
                "bool resolve_host_planes(int kv_mode) {\n"
                "    if (!park_host_memcpy_on() || kv_mode == 0) return false;\n"
                "    return true;\n"
                "}\n"
                "void save_kv(int kv_mode) {\n"
                "    const bool fast_host = resolve_host_planes(kv_mode);\n"
                "    (void)fast_host;\n"
                "}\n"
            )
            _write(repo, "engine/src/core/conversation_snapshot.cpp", wrapped_src)
            head_wrapped = _commit_all(repo, "wrap park_host_memcpy_on inside resolve_host_planes")
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_wrapped,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_ok, 0, buf_ok.getvalue())

            # 2. Same refactor when resolve_host_planes lives in an included local header -> PASS
            _write(
                repo,
                "engine/include/strata/core/host_plane_helper.hpp",
                (
                    "#pragma once\n"
                    "bool park_host_memcpy_on();\n"
                    "inline bool resolve_host_planes_hdr(int kv_mode) {\n"
                    "    if (!park_host_memcpy_on() || kv_mode == 0) return false;\n"
                    "    return true;\n"
                    "}\n"
                ),
            )
            _write(
                repo,
                "engine/src/core/conversation_snapshot.cpp",
                (
                    '#include "strata/core/host_plane_helper.hpp"\n'
                    "bool park_host_memcpy_on() {\n"
                    '    const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
                    "    return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                    "}\n"
                    "void save_kv(int kv_mode) {\n"
                    "    const bool fast_host = resolve_host_planes_hdr(kv_mode);\n"
                    "    (void)fast_host;\n"
                    "}\n"
                ),
            )
            head_hdr = _commit_all(repo, "wrap park_host_memcpy_on inside included header helper")
            buf_hdr = io.StringIO()
            with redirect_stdout(buf_hdr):
                rc_hdr = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_hdr,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_hdr, 0, buf_hdr.getvalue())

            # 3. Genuinely omit park_host_memcpy_on() inside resolve_host_planes during refactor -> FAIL
            _write(
                repo,
                "engine/src/core/conversation_snapshot.cpp",
                (
                    "// fork baseline\n"
                    "bool park_host_memcpy_on() {\n"
                    '    const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");\n'
                    "    return v != nullptr && v[0] != '\\0' && v[0] != '0';\n"
                    "}\n"
                    "bool resolve_host_planes(int kv_mode) {\n"
                    "    if (kv_mode == 0) return false;\n"
                    "    return true;\n"
                    "}\n"
                    "void save_kv(int kv_mode) {\n"
                    "    const bool fast_host = resolve_host_planes(kv_mode);\n"
                    "    (void)fast_host;\n"
                    "}\n"
                ),
            )
            head_removed = _commit_all(repo, "drop park_host_memcpy_on from resolve_host_planes")
            buf_removed = io.StringIO()
            with redirect_stdout(buf_removed):
                rc_removed = cfi.main([
                    "--root", str(repo),
                    "--base", main_sha,
                    "--head", head_removed,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_removed, 1, buf_removed.getvalue())
            self.assertIn("fast_host", buf_removed.getvalue())

            # 4. Follow-up PR removing park_host_memcpy_on() from inside an existing resolve_host_planes -> FAIL
            buf_followup = io.StringIO()
            with redirect_stdout(buf_followup):
                rc_followup = cfi.main([
                    "--root", str(repo),
                    "--base", head_wrapped,
                    "--head", head_removed,
                    "--upstream-commit", upstream_sha,
                ])
            self.assertEqual(rc_followup, 1, buf_followup.getvalue())
            self.assertIn("park_host_memcpy_on", buf_followup.getvalue())


if __name__ == "__main__":
    unittest.main()
