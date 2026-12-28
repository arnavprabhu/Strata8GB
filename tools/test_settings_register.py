"""The settings register must list exactly the STRATA_* settings the engine reads (tools/settings_register.py, terminal/data/settings-register.json).

Fails when
  * the engine reads a setting that is not in the register (add it: python tools/settings_register.py, then set its status);
  * the register lists a setting that no engine code reads, unless its status is "retired" and it names the version in "retired_in";
  * an entry has no status, an unknown status, or a retire-candidate / unsure entry without a note that cites its evidence.

Run:  python -m unittest tools.test_settings_register   (or pytest tools/test_settings_register.py)
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr   # noqa: E402


def _register():
    return sr.load_register_entries()


class SettingsRegister(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sr.engine_names()
        cls.entries = _register()
        cls.registered = {e["name"] for e in cls.entries}

    def test_engine_reads_nothing_unregistered(self):
        missing = sorted(self.engine - self.registered)
        self.assertEqual(missing, [], "the engine reads settings that are not in terminal/data/settings-register.json "
                                      "(run python tools/settings_register.py and give each a status): " + ", ".join(missing[:20]))

    def test_register_has_no_orphans(self):
        retired = {e["name"] for e in self.entries if e.get("status") == "retired" and e.get("retired_in")}
        orphans = sorted(self.registered - self.engine - retired)
        self.assertEqual(orphans, [], "listed in the register but read by no engine code (remove them, or mark them "
                                      "status=retired with retired_in=<version>): " + ", ".join(orphans[:20]))

    def test_names_are_unique_and_sorted(self):
        names = [e["name"] for e in self.entries]
        self.assertEqual(names, sorted(set(names)))

    def test_every_entry_has_a_valid_status(self):
        bad = [e["name"] for e in self.entries if e.get("status") not in sr.STATUSES]
        self.assertEqual(bad, [], "entries without a valid status: " + ", ".join(bad[:20]))

    def test_judgement_entries_cite_evidence(self):
        bad = [e["name"] for e in self.entries
               if e.get("status") in ("retire-candidate", "unsure", "rollback") and not str(e.get("note", "")).strip()]
        self.assertEqual(bad, [], "retire-candidate, unsure and rollback entries need a note with the evidence: " + ", ".join(bad[:20]))

    def test_retire_candidates_cite_a_file_and_line(self):
        import re
        bad = [e["name"] for e in self.entries
               if e.get("status") == "retire-candidate" and not re.search(r"[\w./\\-]+\.\w+:\d+", str(e.get("note", "")))]
        self.assertEqual(bad, [], "retire-candidate notes must cite file:line: " + ", ".join(bad[:20]))

    def test_retired_entries_name_a_version(self):
        bad = [e["name"] for e in self.entries if e.get("status") == "retired" and not e.get("retired_in")]
        self.assertEqual(bad, [], "retired entries need retired_in: " + ", ".join(bad))

    def test_the_kqp_parallel_switches_are_labelled_experimental(self):
        # 0.2.34 X4: a draining-batch drafter-graph crash (stale MtpDrafter prefill graph-exec handle) can stop the engine when many parallel chats finish together; X5 packages
        # marked kqp_fix carry the fix, so the NVIDIA names say where it is fixed and stay experimental on older packages
        fixed = "fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: can stop the engine when many parallel chats finish together"
        names = ("STRATA_KQP_PARALLEL", "STRATA_KQP_PARALLEL_EXACT", "STRATA_KQP_R9700", "STRATA_KQP_R9700_EXACT")
        found = {e["name"]: e for e in _register() if e["name"] in names}
        self.assertEqual(sorted(found), sorted(names))
        for name, entry in found.items():
            self.assertTrue(str(entry.get("note", "")).startswith(fixed if name.startswith("STRATA_KQP_PARALLEL") else "experimental: off by default in 0.2.34"), name)
        strata = "turning it on yourself for a Compact / Balanced / Ultra tier can stop the engine when parallel chats start"     # the Q4S drafter exit (FIX-GRAPH, 2026-12-17)
        nvidia = {e["name"]: e for e in _register() if e["name"] in ("STRATA_KQP_PARALLEL", "STRATA_KQP_CUDA")}
        for name, entry in nvidia.items():
            self.assertIn(strata, str(entry.get("note", "")), name)
            self.assertIn("K-quant GGUF tiers", str(entry.get("note", "")), name)
        self.assertEqual(found["STRATA_KQP_R9700"]["status"], "opt-in")                     # 0.2.34 X5 fallback: the default is off
        self.assertEqual(found["STRATA_KQP_R9700_EXACT"]["status"], "opt-in")

    def test_the_b70_kqp_switches_say_where_they_are_fixed(self):
        # X4: on devcloud2 KQP on with the Control's default draft layer made the engine exit at the first request (fused_gr_read_multi: invalid arguments); X5 kqp_fix packages carry the fix
        fixed = "fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: with the draft layer on, the engine stops at the first request"
        names = ("STRATA_KQP_B70", "STRATA_KQP_B70_EXACT")
        found = {e["name"]: e for e in _register() if e["name"] in names}
        self.assertEqual(sorted(found), sorted(names))
        for name, entry in found.items():
            self.assertTrue(str(entry.get("note", "")).startswith(fixed), name)
        self.assertEqual(found["STRATA_KQP_B70"]["status"], "rollback")                     # X5: the Control's default is on (Windows, kqp_fix packages); =0 turns it off
        self.assertEqual(found["STRATA_KQP_B70_EXACT"]["status"], "opt-in")

    def test_green_context_numbers(self):
        reads, _ = sr.scan_engine()
        for name, default in (("STRATA_GREEN_PREFILL_SMS", "0"), ("STRATA_GREEN_PREFILL_MIN_TOKENS", "512")):
            entry = next(e for e in self.entries if e["name"] == name)
            self.assertEqual(sr._merge_parse(reads[name]), ("int", None, default))
            self.assertEqual({site["backend"] for site in reads[name]}, {"cuda"})
            self.assertEqual((entry["parse"], entry["code_default"], entry["backends"]), ("int", default, ["cuda"]))

    def test_scan_sees_the_known_shapes(self):
        # guards the scanner itself: a plain getenv, a helper, and an off-switch
        self.assertIn("STRATA_HIPBLASLT_TUNING", self.engine)
        self.assertIn("STRATA_KVA", self.engine)
        self.assertGreater(len(self.engine), 900)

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

    def test_fork_ncx_switches_are_in_fork_overlay_only(self):
        ncx_fork = ("NCX_NSTAGE", "NCX_PP_ALIAS", "NCX_PP_COMPACT", "NCX_PP_GRPCAP", "NCX_SSD_NOSORT", "NCX_SSD_PAR")
        base_names = {e["name"] for e in json.loads(sr.REGISTER.read_text(encoding="utf-8"))["settings"]}
        fork_entries = {e["name"]: e for e in json.loads(sr.FORK_REGISTER.read_text(encoding="utf-8"))["settings"]}
        for name in ncx_fork:
            self.assertNotIn(name, base_names)
            self.assertIn(name, fork_entries)
            self.assertIn(name, self.engine)
            self.assertEqual(fork_entries[name]["status"], "opt-in")
            self.assertTrue(fork_entries[name]["first_commit"].startswith("c1166b04"))
            self.assertIn("docs/NEMOCHONK_8GB.md", {m.rsplit(":", 1)[0] for m in fork_entries[name]["doc_mentions"]})
        # Upstream NCX_* names stay out of both registers and engine_names()
        self.assertNotIn("NCX_CPU_EXPERTS", base_names)
        self.assertNotIn("NCX_CPU_EXPERTS", fork_entries)
        self.assertNotIn("NCX_CPU_EXPERTS", self.engine)

    def test_unregistered_ncx_read_in_nemochonk_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ncx_file = root / "engine" / "src" / "nemochonk" / "ncx" / "ncx_main.cu"
            ncx_file.parent.mkdir(parents=True)
            ncx_file.write_text(
                'const bool up = std::getenv("NCX_CPU_EXPERTS") != nullptr;\n'
                'const bool extra = std::getenv("NCX_UNREGISTERED_TEST") != nullptr;\n',
                encoding="utf-8",
            )
            with mock.patch.object(sr, "ROOT", root), mock.patch.object(sr, "ENGINE_DIRS", ("engine/src/nemochonk",)):
                reads, _ = sr.scan_engine()
            self.assertIn("NCX_UNREGISTERED_TEST", reads)
            self.assertNotIn("NCX_CPU_EXPERTS", reads)

    def test_settings_page_is_up_to_date(self):
        base_entries = sr.load_base_register_entries()
        fork_entries = sr.load_fork_register_entries()
        self.assertEqual(sr.settings_page_problems(base_entries, fork_entries=fork_entries), [])

        fork_page = (sr.ROOT / sr.FORK_SETTINGS_PAGE).read_text(encoding="utf-8")
        self.assertIn("`STRATA_SLOT_VRAM_RESERVE_MIB`", fork_page)
        self.assertIn("`STRATA_KQ256_MIN`", fork_page)
        self.assertIn("`STRATA_KQ256`", fork_page)
        self.assertIn("`STRATA_L32_ALLOC_MARGIN_MB`", fork_page)
        for entry in fork_entries:
            if entry.get("status") != "retired":
                self.assertIn(f"`{entry['name']}`", fork_page)
        for ov in sr.load_fork_default_overrides():
            self.assertIn(f"`{ov['symbol']}`", fork_page)

        base_page = (sr.ROOT / sr.SETTINGS_PAGE).read_text(encoding="utf-8")
        base_names = {e["name"] for e in base_entries}
        for entry in fork_entries:
            if entry["name"] not in base_names:
                self.assertNotIn(f"`{entry['name']}`", base_page)

        with tempfile.TemporaryDirectory() as tmp:
            stale_base = Path(tmp) / "SETTINGS.md"
            stale_base.write_text("stale content\n", encoding="utf-8")
            fresh_fork = Path(tmp) / "SETTINGS_FORK.md"
            fresh_fork.write_text(sr.render_fork_page(fork_entries), encoding="utf-8")
            problems = sr.settings_page_problems(
                base_entries, page_path=stale_base, fork_entries=fork_entries, fork_page_path=fresh_fork
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("docs/SETTINGS.md is out of date", problems[0])

            missing_base = Path(tmp) / "MISSING_SETTINGS.md"
            problems = sr.settings_page_problems(
                base_entries, page_path=missing_base, fork_entries=fork_entries, fork_page_path=fresh_fork
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("docs/SETTINGS.md is missing", problems[0])

            leaked_base = Path(tmp) / "LEAKED_SETTINGS.md"
            leaked_base.write_text(sr.render_page(base_entries) + "\n| `STRATA_DF2_MAX_DRAFTS` |\n", encoding="utf-8")
            problems = sr.settings_page_problems(
                base_entries, page_path=leaked_base, fork_entries=fork_entries, fork_page_path=fresh_fork,
                check_upstream_exact=False,
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("fork-only setting", problems[0])
            self.assertIn("STRATA_DF2_MAX_DRAFTS", problems[0])

            stale_fork = Path(tmp) / "STALE_FORK.md"
            stale_fork.write_text("stale fork content\n", encoding="utf-8")
            problems = sr.settings_page_problems(
                base_entries, fork_entries=fork_entries, fork_page_path=stale_fork
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("docs/SETTINGS_FORK.md is out of date", problems[0])

            missing_fork = Path(tmp) / "MISSING_FORK.md"
            problems = sr.settings_page_problems(
                base_entries, fork_entries=fork_entries, fork_page_path=missing_fork
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("docs/SETTINGS_FORK.md is missing", problems[0])

            # Allowlist drift: adding a new override to allowlist without regenerating SETTINGS_FORK.md fails
            drifted_allowlist = Path(tmp) / "allowlist.json"
            drifted_allowlist.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "sync_labels": ["upstream-sync"],
                        "allowed_upstream_files": [],
                        "allowed_default_flips": sr.load_fork_default_overrides()
                        + [
                            {
                                "path": "engine/src/example.cpp",
                                "symbol": "STRATA_DRIFT_EXAMPLE",
                                "reason": "test drift",
                                "owner": "test",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            problems = sr.settings_page_problems(
                base_entries,
                fork_entries=fork_entries,
                fork_page_path=fresh_fork,
                allowlist_path=drifted_allowlist,
            )
            self.assertEqual(len(problems), 1)
            self.assertIn("docs/SETTINGS_FORK.md is out of date", problems[0])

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
        mentions = {m.rsplit(":", 1)[0] for m in entry["doc_mentions"]}
        self.assertIn("docs/FORK_CHANGES.md", mentions)
        self.assertIn("docs/QWEN4_8GB.md", mentions)
        self.assertNotIn("docs/DETAILS.md", mentions)
        page = (sr.ROOT / sr.FORK_SETTINGS_PAGE).read_text(encoding="utf-8")
        row = next(l for l in page.splitlines() if l.startswith("| `STRATA_ARENA_CACHE_DROP_HEADROOM`"))
        self.assertIn("FORK_CHANGES.md", row)
        self.assertNotRegex(row, r"\|\s*-\s*\|\s*$")

    def test_fork_register_freshness_and_doc_mentions(self):
        self.assertEqual(sr.fork_register_problems(), [])
        base_reads = {
            "STRATA_DEMO_FORK": [{"file": "engine/src/core/dflash2.cpp", "line": 901, "backend": "cuda-hip", "fn": "getenv"}],
        }
        base_docs = {
            "STRATA_DEMO_FORK": ["docs/QWEN4_8GB.md:60"],
        }
        valid_prov = {
            "first_commit": "abcdef1234",
            "first_date": "2026-12-12",
            "last_commit": "abcdef1234",
            "last_date": "2026-12-12",
        }
        with tempfile.TemporaryDirectory() as tmp:
            fork_path = Path(tmp) / "settings-register-fork.json"
            # 1. Fresh, documented, and with git provenance -> ok
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_FORK",
                    "status": "opt-in",
                    "reads": base_reads["STRATA_DEMO_FORK"],
                    "doc_mentions": base_docs["STRATA_DEMO_FORK"],
                    **valid_prov,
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
                    **valid_prov,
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
                    **valid_prov,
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
                    **valid_prov,
                }],
            }), encoding="utf-8")
            problems = sr.fork_register_problems(fork_path, engine_reads=base_reads, doc_mentions={"STRATA_DEMO_FORK": []})
            self.assertTrue(any("empty doc_mentions" in p for p in problems), problems)

            # 5. Null or missing commit/date provenance on active fork setting -> caught with --fork hint
            for field in ("first_commit", "first_date", "last_commit", "last_date"):
                bad_prov = dict(valid_prov)
                bad_prov[field] = None
                fork_path.write_text(json.dumps({
                    "version": 1,
                    "settings": [{
                        "name": "STRATA_DEMO_FORK",
                        "status": "opt-in",
                        "reads": base_reads["STRATA_DEMO_FORK"],
                        "doc_mentions": base_docs["STRATA_DEMO_FORK"],
                        **bad_prov,
                    }],
                }), encoding="utf-8")
                problems = sr.fork_register_problems(fork_path, engine_reads=base_reads, doc_mentions=base_docs)
                self.assertEqual(len(problems), 1, (field, problems))
                self.assertIn(field, problems[0])
                self.assertIn("python tools/settings_register.py --fork", problems[0])

            # 6. Retired fork setting may have empty doc_mentions and null provenance
            fork_path.write_text(json.dumps({
                "version": 1,
                "settings": [{
                    "name": "STRATA_DEMO_RETIRED",
                    "status": "retired",
                    "retired_in": "0.2.29",
                    "reads": [],
                    "doc_mentions": [],
                    "first_commit": None,
                    "first_date": None,
                    "last_commit": None,
                    "last_date": None,
                }],
            }), encoding="utf-8")
            self.assertEqual(sr.fork_register_problems(fork_path, engine_reads={}, doc_mentions={}), [])

    def test_default_cli_updates_fork_register_only_when_fork_overlay_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_reg = Path(tmp) / "settings-register.json"
            fork_reg = Path(tmp) / "settings-register-fork.json"
            base_sentinel = json.dumps({
                "version": 1,
                "settings": [{"name": "STRATA_BASE_ONLY", "status": "opt-in", "since": "v0.2.30"}],
            }, indent=1) + "\n"
            base_reg.write_text(base_sentinel, encoding="utf-8")
            fork_reg.write_text(json.dumps({
                "version": 1,
                "settings": [{"name": "STRATA_FORK_ONLY", "status": "opt-in"}],
            }, indent=1) + "\n", encoding="utf-8")
            fake_doc = {
                "version": 1,
                "scanned": [],
                "launch": [],
                "statuses": list(sr.STATUSES),
                "settings": [
                    {"name": "STRATA_BASE_ONLY", "status": "opt-in", "since": "v0.2.30"},
                    {"name": "STRATA_FORK_ONLY", "status": "opt-in", "since": None},
                ],
            }
            buf = io.StringIO()
            with mock.patch.object(sr, "REGISTER", base_reg), \
                 mock.patch.object(sr, "FORK_REGISTER", fork_reg), \
                 mock.patch.object(sr, "build", return_value=fake_doc), \
                 redirect_stdout(buf):
                rc = sr.main(["--no-git"])
            self.assertEqual(rc, 0)
            self.assertEqual(base_reg.read_text(encoding="utf-8"), base_sentinel)
            fork_written = json.loads(fork_reg.read_text(encoding="utf-8"))
            self.assertEqual([e["name"] for e in fork_written["settings"]], ["STRATA_FORK_ONLY"])

    def test_upstream_cli_flag_rewrites_base_register_and_splits_fork(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_reg = Path(tmp) / "settings-register.json"
            fork_reg = Path(tmp) / "settings-register-fork.json"
            base_reg.write_text(json.dumps({
                "version": 1,
                "settings": [{"name": "STRATA_BASE_ONLY", "status": "opt-in", "since": "v0.2.30"}],
            }), encoding="utf-8")
            fork_reg.write_text(json.dumps({
                "version": 1,
                "settings": [{"name": "STRATA_FORK_ONLY", "status": "opt-in"}],
            }), encoding="utf-8")
            fake_doc = {
                "version": 1,
                "scanned": [],
                "launch": [],
                "statuses": list(sr.STATUSES),
                "settings": [
                    {"name": "STRATA_BASE_ONLY", "status": "opt-in", "since": "v0.2.30"},
                    {"name": "STRATA_FORK_ONLY", "status": "opt-in", "since": None},
                ],
            }
            buf = io.StringIO()
            with mock.patch.object(sr, "REGISTER", base_reg), \
                 mock.patch.object(sr, "FORK_REGISTER", fork_reg), \
                 mock.patch.object(sr, "build", return_value=fake_doc), \
                 redirect_stdout(buf):
                rc = sr.main(["--upstream", "--no-git"])
            self.assertEqual(rc, 0)
            base_written = json.loads(base_reg.read_text(encoding="utf-8"))
            fork_written = json.loads(fork_reg.read_text(encoding="utf-8"))
            self.assertEqual([e["name"] for e in base_written["settings"]], ["STRATA_BASE_ONLY"])
            self.assertEqual([e["name"] for e in fork_written["settings"]], ["STRATA_FORK_ONLY"])

    def test_fork_and_upstream_flags_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit) as cm:
            with mock.patch("sys.stderr", new=io.StringIO()):
                sr.main(["--fork", "--upstream"])
        self.assertEqual(cm.exception.code, 2)

    def test_build_preserves_existing_since_when_local_git_tags_are_absent(self):
        fake_reads = {
            "STRATA_TAGGED": [{"file": "engine/src/x.cpp", "line": 1, "backend": "cpu", "fn": "getenv", "parse": "flag", "default_state": "off", "code_default": None}],
        }
        fake_git = {
            "STRATA_TAGGED": {
                "first_commit": "abcdef1234",
                "first_date": "2026-12-01",
                "since": None,
                "last_commit": "abcdef1234",
                "last_date": "2026-12-01",
            },
        }
        old_entries = [{
            "name": "STRATA_TAGGED",
            "status": "opt-in",
            "owner": "core",
            "note": "kept",
            "retire_after": "",
            "retired_in": "",
            "since": "v0.2.31",
        }]
        with mock.patch.object(sr, "scan_engine", return_value=(fake_reads, {})), \
             mock.patch.object(sr, "scan_launch", return_value=({}, {}, {})), \
             mock.patch.object(sr, "scan_engine_defaults", return_value={}), \
             mock.patch.object(sr, "scan_docs", return_value={}), \
             mock.patch.object(sr, "scan_git", return_value=fake_git), \
             mock.patch.object(sr, "load_register_entries", return_value=old_entries), \
             mock.patch.object(sr, "launch_settings", return_value=[]):
            doc = sr.build(with_git=True)
        entry = next(e for e in doc["settings"] if e["name"] == "STRATA_TAGGED")
        self.assertEqual(entry["since"], "v0.2.31")


class LaunchSettings(unittest.TestCase):
    """The hand-kept launch_settings of a model family (Ling-3.2-Air): every flag and Python-side variable the family adds is in the register, and each is still defined where it says."""

    def test_entries_are_whole_and_still_defined(self):
        self.assertEqual(sr.launch_setting_problems(), [])

    def test_ling_options_are_all_there(self):
        names = {e["name"] for e in sr.launch_settings() if e.get("family") == "ling-3.2-air"}
        for want in ("--thinking on|off", "--tier auto|A|B|C", "--vram-budget-gib N", "--ram-budget-gib N", "--turbo-ssd", "--cpu-coexec N", "--mtp auto/on/off", "--map-experts",
                     "STRATA_LING32_SOURCE", "STRATA_LING32_SHOW"):
            self.assertIn(want, names)
        self.assertFalse([n for n in names if "dfly" in n.lower()])                       # no DFly for Ling

    def test_every_ling_flag_of_the_launcher_is_registered(self):
        import re
        cmd = (sr.ROOT / "terminal" / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        flags = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', cmd))
        text = " ".join(e["name"] for e in sr.launch_settings())
        for flag in ("--thinking", "--tier", "--vram-budget-gib", "--ram-budget-gib", "--turbo-ssd", "--cpu-coexec"):
            self.assertIn(flag, flags)
            self.assertIn(flag, text)

    def test_a_dead_entry_is_caught(self):
        bad = sr.launch_setting_problems([{"name": "--gone", "kind": "launcher-flag", "family": "x", "status": "opt-in", "note": "n", "where": {"terminal/setup.py": "--no-such-flag-anywhere"}}])
        self.assertEqual(len(bad), 1)
        self.assertIn("does not contain", bad[0])
        self.assertTrue(sr.launch_setting_problems([{"name": "x"}]))

    def test_the_scan_keeps_them(self):
        doc = sr.build(with_git=False)
        self.assertEqual(doc[sr.LAUNCH_KEY], sr.launch_settings())

    def test_qwen4_options_are_all_there(self):
        names = {e["name"] for e in sr.launch_settings() if e.get("family") == "qwen4-35b-a3b"}
        for want in ("--effort off|low|high|xhigh", "--thinking on|off", "--loop on|off", "--ple q4|q8", "--model Compact|Balanced|Ultra|UD-Q4_K_XL", "--mtp auto/on/off", "--vision on/off/gpu/cpu", "STRATA_QWEN4_SOURCE",
                     "STRATA_QWEN4_SHOW", "qwen4_mtp (run config key)", "qwen4_loop (run config key)", "effort (run config key)"):
            self.assertIn(want, names)

    def test_every_qwen4_flag_of_the_launcher_is_registered(self):
        import re
        cmd = (sr.ROOT / "terminal" / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        flags = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', cmd))
        text = " ".join(e["name"] for e in sr.launch_settings() if e.get("family") == "qwen4-35b-a3b")
        for flag in ("--effort", "--loop", "--ple"):
            self.assertIn(flag, flags)
            self.assertIn(flag, text)

    def test_the_page_names_the_qwen4_options(self):
        page = sr.render_page(_register())
        self.assertIn("## Qwen4-35B-A3B options", page)
        self.assertIn("--effort", page)

    def test_the_page_names_the_ling_options(self):
        page = sr.render_page(_register())
        self.assertIn("## Ling-3.2-Air options", page)
        self.assertIn("--turbo-ssd", page)


if __name__ == "__main__":
    unittest.main()
