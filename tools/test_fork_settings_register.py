"""Fork-only tests for tools/settings_register.py and tools/fork_settings_register_overlay.py.

Covers fork overlay separation (settings-register-fork.json), top-level register key checks,
docs/SETTINGS.md drift checks, reads[].file existence checks, and fork register freshness.

Run: python3 -m unittest tools/test_fork_settings_register.py
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr  # noqa: E402


class ForkSettingsRegister(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = sr.load_register_entries()
        cls.registered = {e["name"] for e in cls.entries}

    def test_register_has_no_unexpected_top_level_keys(self):
        self.assertEqual(sr.register_key_problems(), [])
        with tempfile.TemporaryDirectory() as tmp:
            bad_reg = Path(tmp) / "settings-register.json"
            bad_reg.write_text(json.dumps({"version": 1, "settings": [], "count": 1961}), encoding="utf-8")
            problems = sr.register_key_problems(register_path=bad_reg, fork_path=Path(tmp) / "missing.json")
            self.assertEqual(len(problems), 1)
            self.assertIn("count", problems[0])

    def test_fork_overlay_entries_are_separate_from_upstream_register(self):
        base = json.loads(sr.REGISTER.read_text(encoding="utf-8"))
        self.assertNotIn("count", base)
        base_names = {e["name"] for e in base["settings"]}
        self.assertNotIn("STRATA_DF2_MAX_DRAFTS", base_names)
        self.assertNotIn("STRATA_DF2_MAPPED_RING", base_names)
        self.assertNotIn("STRATA_PLE_TOKEN_MADVISE", base_names)
        self.assertTrue(sr.FORK_REGISTER.exists())
        fork_names = {e["name"] for e in json.loads(sr.FORK_REGISTER.read_text(encoding="utf-8"))["settings"]}
        self.assertIn("STRATA_DF2_MAX_DRAFTS", fork_names)
        self.assertIn("STRATA_DF2_MAPPED_RING", fork_names)
        self.assertIn("STRATA_PLE_TOKEN_MADVISE", fork_names)
        self.assertIn("STRATA_DF2_MAX_DRAFTS", self.registered)
        self.assertIn("STRATA_DF2_MAPPED_RING", self.registered)
        self.assertIn("STRATA_PLE_TOKEN_MADVISE", self.registered)

    def test_settings_page_is_up_to_date(self):
        self.assertEqual(sr.settings_page_problems(self.entries), [])
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "SETTINGS.md"
            stale.write_text("stale content\n", encoding="utf-8")
            problems = sr.settings_page_problems(self.entries, page_path=stale)
            self.assertEqual(len(problems), 1)
            self.assertIn("out of date", problems[0])

    def test_reads_files_exist(self):
        self.assertEqual(sr.read_path_problems(self.entries), [])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            present = root / "engine" / "src" / "present.cpp"
            present.parent.mkdir(parents=True)
            present.write_text("// ok\n", encoding="utf-8")
            entries = [
                {
                    "name": "STRATA_PRESENT",
                    "status": "opt-in",
                    "reads": [{"file": "engine/src/present.cpp", "line": 1}],
                },
                {
                    "name": "STRATA_RETIRED",
                    "status": "retired",
                    "retired_in": "0.1.0",
                    "reads": [{"file": "engine/src/gone_retired.cpp", "line": 1}],
                },
            ]
            self.assertEqual(sr.read_path_problems(entries, root=root), [])

            missing_entry = {
                "name": "STRATA_STALE",
                "status": "opt-in",
                "reads": [{"file": "engine/src/missing_pool.cpp", "line": 42}],
            }
            problems = sr.read_path_problems(entries + [missing_entry], root=root)
            self.assertEqual(len(problems), 1)
            self.assertIn("STRATA_STALE", problems[0])
            self.assertIn("engine/src/missing_pool.cpp", problems[0])

    def test_check_cli_fails_on_missing_reads_file(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(sr.main(["--check"]), 0)

        patched_entries = list(self.entries) + [
            {
                "name": "STRATA_POOL_SPIN_US",
                "status": "opt-in",
                "reads": [{"file": "engine/src/does_not_exist.cpp", "line": 1}],
            }
        ]
        buf = io.StringIO()
        with mock.patch.object(sr, "load_register_entries", return_value=patched_entries), \
             mock.patch.object(sr, "settings_page_problems", return_value=[]), \
             redirect_stdout(buf):
            rc = sr.main(["--check"])
        self.assertEqual(rc, 1)
        self.assertIn("engine/src/does_not_exist.cpp", buf.getvalue())

    def test_arena_cache_drop_headroom_is_documented(self):
        fork = {e["name"]: e for e in json.loads(sr.FORK_REGISTER.read_text(encoding="utf-8"))["settings"]}
        entry = fork["STRATA_ARENA_CACHE_DROP_HEADROOM"]
        self.assertEqual(entry["status"], "opt-in")
        self.assertIn("docs/DETAILS.md", {m.rsplit(":", 1)[0] for m in entry["doc_mentions"]})
        page = (sr.ROOT / "docs" / "SETTINGS.md").read_text(encoding="utf-8")
        row = next(l for l in page.splitlines() if l.startswith("| `STRATA_ARENA_CACHE_DROP_HEADROOM`"))
        self.assertIn("DETAILS.md", row)
        self.assertNotRegex(row, r"\|\s*-\s*\|\s*$")

    def test_fork_register_freshness_and_doc_mentions(self):
        self.assertEqual(sr.fork_register_problems(), [])
        base_reads = {
            "STRATA_DEMO_FORK": [{"file": "engine/src/core/dflash2.cpp", "line": 901, "backend": "cuda-hip", "fn": "getenv"}],
        }
        base_docs = {
            "STRATA_DEMO_FORK": ["docs/QWEN4_8GB.md:60"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            fork_path = Path(tmp) / "settings-register-fork.json"
            # 1. Fresh and documented -> ok
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_FORK",
                    "status": "opt-in",
                    "reads": base_reads["STRATA_DEMO_FORK"],
                    "doc_mentions": base_docs["STRATA_DEMO_FORK"],
                }],
            }), encoding="utf-8")
            self.assertEqual(sr.fork_register_problems(fork_path, engine_reads=base_reads, doc_mentions=base_docs), [])

            # 2. Only the line numbers moved (an unrelated edit above them) -> ok
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_FORK",
                    "status": "opt-in",
                    "reads": [{"file": "engine/src/core/dflash2.cpp", "line": 866, "backend": "cuda-hip", "fn": "getenv"}],
                    "doc_mentions": ["docs/QWEN4_8GB.md:124"],
                }],
            }), encoding="utf-8")
            self.assertEqual(sr.fork_register_problems(fork_path, engine_reads=base_reads, doc_mentions=base_docs), [])

            # 3. A read moved to another file, a mention to another doc -> caught
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_FORK",
                    "status": "opt-in",
                    "reads": [{"file": "engine/src/core/mtp.cpp", "line": 901, "backend": "cuda-hip", "fn": "getenv"}],
                    "doc_mentions": ["docs/DETAILS.md:60"],
                }],
            }), encoding="utf-8")
            problems = sr.fork_register_problems(fork_path, engine_reads=base_reads, doc_mentions=base_docs)
            self.assertTrue(any("stale reads" in p for p in problems), problems)
            self.assertTrue(any("stale doc_mentions" in p for p in problems), problems)

            # 4. Empty doc_mentions on non-retired fork setting -> caught
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_FORK",
                    "status": "opt-in",
                    "reads": base_reads["STRATA_DEMO_FORK"],
                    "doc_mentions": [],
                }],
            }), encoding="utf-8")
            problems = sr.fork_register_problems(fork_path, engine_reads=base_reads, doc_mentions={"STRATA_DEMO_FORK": []})
            self.assertTrue(any("empty doc_mentions" in p for p in problems), problems)

            # 5. Retired fork setting may have empty doc_mentions
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_RETIRED",
                    "status": "retired",
                    "retired_in": "0.2.29",
                    "reads": [],
                    "doc_mentions": [],
                }],
            }), encoding="utf-8")
            self.assertEqual(sr.fork_register_problems(fork_path, engine_reads={}, doc_mentions={}), [])


if __name__ == "__main__":
    unittest.main()
