"""Tests for tools/check_8gb_metadata.py.

    python -m unittest tools.test_check_8gb_metadata
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_8gb_metadata as M  # noqa: E402

V = "0.1.75.2"
DOC = """# Qwen4 8 GB
`Strata8GB` tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`main` at `7f7dda380`, source version `{v}`) and adds.
> rebased onto upstream `{v}` (`7f7dda380`), which already merged.

```bash
cd engine
cmake --preset q4lite-sm89-check
cmake --build --preset q4lite-sm89-check
ctest --preset q4lite-sm89-check
```

- `cuda_spill_guard`: CUDA 13.1.115 builds 15 `sm_89` kernels. A new spill, or one of the 15 with more bytes, still fails.
- The 15 were measured only with this preset.

### 3. Production Launch Settings (`iq4-256k`, 8 GB VRAM + 30 GB RAM)

Key engine flags:
```text
--expert-cache auto --vram-reserve-mib 64 --kv int8 --max-context 262144 --kv-resident 16384
--prefill 8192 --pool-cores 2,4,6 --pcie-frac 0.0
--ple-inflight 512 --ple-row-cache 4194304 --draft dflash2 --draft-tap block-input
--spec 6 --draft-conf 0.25
```

Key environment variables:
```bash
STRATA_ADAPT_FETCH=0
STRATA_L3_PF=1
STRATA_POOL_STATIC=0
STRATA_L3_PF_TOP=8
STRATA_DF2_GEMM_TC=1
STRATA_L2_PF=1
STRATA_L2_PF_MIB=24
STRATA_PREFILL_CPU_SHARE=auto
STRATA_PREFILL_CPU_SHARE_MAX=16384
STRATA_PREFILL_CPU_SHARE_NT=256
```

### 4. Two-Tier Regression Gate

- **Tier 1:** the `{v}` version metadata
- Opt-in `STRATA_DEMO_FORK=1`
"""
README = (
    '<a href="#install--update-strata8gb-required-for-8-gb-optimizations">'
    '<img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>\n'
    "**Strata8GB** tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`7f7dda380`, source version `{v}`) with `STRATA_DEMO_FORK=1` and `NCX_DEMO_FORK=1`.\n"
    "[Report a bug](https://github.com/arnavprabhu/Strata8GB/issues/new/choose)\n"
)
NEMOCHONK_UPSTREAM_DOC = "# Mistral 5 NemoChonk (`strata-nemochonk`)\n\nUpstream doc.\n"
NEMOCHONK_8GB_DOC = (
    "# NemoChonk on 8 GB\n"
    "`Strata8GB` tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`main` at `7f7dda380`, source version `{v}`).\n"
    "Opt-in `NCX_DEMO_FORK=1`.\n"
)
ISSUE_CONFIG = (
    "blank_issues_enabled: true\n"
    "contact_links:\n"
    "  - name: Troubleshooting and known issues\n"
    "    url: https://github.com/arnavprabhu/Strata8GB/blob/main/docs/TROUBLESHOOTING.md\n"
    "    about: Symptom-to-fix table.\n"
)
DEFAULT_FORK_SETTINGS = [
    {"name": "STRATA_DEMO_FORK", "status": "opt-in"},
    {"name": "NCX_DEMO_FORK", "status": "opt-in"},
    {"name": "STRATA_DEMO_RETIRED", "status": "retired", "retired_in": "0.2.29"},
]
ASSETS = ["strata-control-{v}-linux-aarch64.tar.gz", "strata-control-{v}-linux-x86_64.tar.gz",
          "strata-control-{v}-macos-arm64.tar.gz", "strata-control-{v}-windows-x86_64.zip",
          "strata-engine-0.1.74-linux-x86_64-cuda-cuda13.tar.gz"]

FORK_PROFILE_SRC = (ROOT / "terminal" / "strata_control" / "fork_profile.py").read_text(encoding="utf-8")


def write_repo(r: Path, cmake=V, control=V, asset_v=V, doc_v=V, readme_v=V, doc=DOC, readme=README, parity=True,
               fork_profile_src=FORK_PROFILE_SRC, sm89_131_count=15,
               fork_settings=DEFAULT_FORK_SETTINGS, issue_config=ISSUE_CONFIG,
               nemochonk_upstream_doc=NEMOCHONK_UPSTREAM_DOC, nemochonk_8gb_doc=NEMOCHONK_8GB_DOC, nemochonk_v=None):
    (r / "engine").mkdir()
    (r / "docs" / "data").mkdir(parents=True)
    (r / "tools").mkdir()
    (r / "terminal" / "strata_control").mkdir(parents=True)
    (r / "terminal" / "strata_control" / "__init__.py").write_text("", encoding="utf-8")
    (r / "terminal" / "strata_control" / "fork_profile.py").write_text(fork_profile_src, encoding="utf-8")
    if fork_settings is not None:
        (r / "terminal" / "data").mkdir(parents=True, exist_ok=True)
        (r / "terminal" / "data" / "settings-register-fork.json").write_text(
            json.dumps({"version": 1, "settings": fork_settings}), encoding="utf-8"
        )
    if issue_config is not None:
        (r / ".github" / "ISSUE_TEMPLATE").mkdir(parents=True, exist_ok=True)
        (r / ".github" / "ISSUE_TEMPLATE" / "config.yml").write_text(issue_config, encoding="utf-8")
    (r / "engine" / "CMakeLists.txt").write_text(f"project(strata VERSION {cmake} LANGUAGES CXX)\n", encoding="utf-8")
    (r / "docs" / "QWEN4_8GB.md").write_text(doc.format(v=doc_v), encoding="utf-8")
    if nemochonk_upstream_doc is not None:
        (r / "docs" / "NEMOCHONK.md").write_text(nemochonk_upstream_doc, encoding="utf-8")
    if nemochonk_8gb_doc is not None:
        (r / "docs" / "NEMOCHONK_8GB.md").write_text(nemochonk_8gb_doc.format(v=doc_v if nemochonk_v is None else nemochonk_v), encoding="utf-8")
    (r / "README.md").write_text(readme.format(v=readme_v), encoding="utf-8")
    (r / "docs" / "data" / "release.json").write_text(json.dumps({
        "control_version": control, "assets": [a.format(v=asset_v) for a in ASSETS]}), encoding="utf-8")
    cv = {"STRATA_GEOMETRY": "q4_lite", "STRATA_CUDA_SPILL_GUARD": "ON"}
    if parity:
        cv["STRATA_Q4_8GB_PARITY_TEST"] = "ON"
    (r / "engine" / "CMakePresets.json").write_text(json.dumps({
        "configurePresets": [{"name": M.PRESET, "cacheVariables": cv}],
        "buildPresets": [{"name": M.PRESET, "targets": ["strata"] + (["q4_8gb_budget_parity_test"] if parity else [])}],
        "testPresets": [{"name": M.PRESET, "filter": {"include": {"name": "cuda_spill_guard|check_cuda_spills_unit" +
                                                                   ("|q4_8gb_budget_parity_test" if parity else "")}}}],
    }), encoding="utf-8")
    (r / "tools" / "cuda_spill_baseline.json").write_text(json.dumps({
        "sm_89": {
            "instances": [],
            "toolkits": {"13.1.115": {"instances": [{"name": f"k{i}", "stack": 16, "local": 0} for i in range(sm89_131_count)]}},
        }
    }), encoding="utf-8")
    (r / "tools" / "exp_runner.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")


class Check8GbMetadata(unittest.TestCase):
    def check(self, require_upstream=False, upstream=(V, ""), **kw):
        with tempfile.TemporaryDirectory() as d:
            write_repo(Path(d), **kw)
            with mock.patch.object(M, "upstream_cmake_version", return_value=upstream):
                return M.check_repo(Path(d), require_upstream=require_upstream)

    def test_shipped_repo_passes(self):
        problems = M.check_repo(ROOT)
        self.assertEqual(problems, [], "\n".join(problems))

    def test_a_consistent_fixture_passes(self):
        self.assertEqual(self.check(), [])

    def test_control_ahead_of_the_release_assets_and_upstream_is_caught(self):
        """The finding: CMake and control_version at 0.1.76 while the release's four Control packages are 0.1.75.2 and
        the cited upstream commit is 0.1.75.2."""
        problems = self.check(cmake="0.1.76", control="0.1.76", doc_v="0.1.76", readme_v="0.1.76")
        self.assertEqual(sum("is Control 0.1.75.2, control_version is 0.1.76" in p for p in problems), 4, problems)
        self.assertTrue(any("the cited upstream 7f7dda380 is 0.1.75.2" in p for p in problems), problems)

    def test_cmake_and_control_version_must_agree(self):
        problems = self.check(cmake="0.1.76")
        self.assertTrue(any("control_version is 0.1.75.2" in p for p in problems), problems)

    def test_doc_and_readme_claims_are_checked(self):
        problems = self.check(doc_v="0.1.76")
        self.assertTrue(any("docs/QWEN4_8GB.md documents 0.1.76" in p for p in problems), problems)
        problems = self.check(readme_v="0.1.76")
        self.assertTrue(any("README.md documents 0.1.76" in p for p in problems), problems)
        problems = self.check(doc=DOC.replace("source version `{v}`", "engine `{v}`"), doc_v="0.1.76")
        self.assertTrue(any("docs/QWEN4_8GB.md documents 0.1.76" in p for p in problems), problems)

    def test_different_cited_commits_fail(self):
        problems = self.check(readme=README.replace("7f7dda380", "1234567ab"))
        self.assertTrue(any("cite different upstream commits" in p for p in problems), problems)

    def test_no_control_package_fails(self):
        with tempfile.TemporaryDirectory() as d:
            write_repo(Path(d))
            rel = Path(d, "docs", "data", "release.json")
            rel.write_text(json.dumps({"control_version": V, "assets": []}), encoding="utf-8")
            with mock.patch.object(M, "upstream_cmake_version", return_value=(V, "")):
                problems = M.check_repo(Path(d))
        self.assertTrue(any("no strata-control" in p for p in problems), problems)

    def test_upstream_object_missing_is_a_note_unless_required(self):
        missing = (None, "commit 7f7dda380 is not in this clone")
        self.assertEqual(self.check(upstream=missing), [])
        self.assertTrue(any("cannot read" in n for n in M.check_repo.notes))
        problems = self.check(upstream=missing, require_upstream=True)
        self.assertTrue(any("not in this clone" in p for p in problems), problems)

    def test_preset_commands_must_run_from_engine(self):
        bad = DOC.replace("cd engine\ncmake --preset", "cmake -S engine --preset")
        problems = self.check(doc=bad)
        self.assertTrue(any("cmake -S engine --preset" in p for p in problems), problems)
        self.assertTrue(any("`ctest --preset q4lite-sm89-check` must run in engine/" in p for p in problems), problems)

    def test_the_parity_test_must_be_built_and_run(self):
        problems = self.check(parity=False)
        self.assertTrue(any("STRATA_Q4_8GB_PARITY_TEST=ON" in p for p in problems), problems)
        self.assertTrue(any("must build q4_8gb_budget_parity_test" in p for p in problems), problems)
        self.assertTrue(any("must run q4_8gb_budget_parity_test" in p for p in problems), problems)

    def test_the_real_upstream_lookup(self):
        v, why = M.upstream_cmake_version(ROOT, "1503ce9f3")
        if v is None:
            self.skipTest(why)
        self.assertEqual(v, M.parse_cmake_version((ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")))
        self.assertEqual(M.upstream_cmake_version(ROOT, "0000000000")[0], None)

    def test_profile_flag_drift_is_caught(self):
        problems = self.check(doc=DOC.replace("--prefill 8192", "--prefill 4096"))
        self.assertTrue(any("profile flag drift" in p and "--prefill" in p for p in problems), problems)

    def test_profile_env_drift_is_caught(self):
        problems = self.check(doc=DOC.replace("STRATA_L2_PF_MIB=24", "STRATA_L2_PF_MIB=32"))
        self.assertTrue(any("profile env drift" in p and "STRATA_L2_PF_MIB" in p for p in problems), problems)

    def test_noop_df2_max_drafts_is_rejected(self):
        # 1. Injected into docs/QWEN4_8GB.md alongside --spec 6
        bad_doc = DOC.replace("STRATA_DF2_GEMM_TC=1", "STRATA_DF2_GEMM_TC=1\nSTRATA_DF2_MAX_DRAFTS=5")
        problems = self.check(doc=bad_doc)
        self.assertTrue(any("STRATA_DF2_MAX_DRAFTS=5 is a no-op with --spec 6" in p for p in problems), problems)

        # 2. Injected into fork_profile.py alongside DFLASH2_SPEC = "6"
        bad_fp = FORK_PROFILE_SRC.replace('"STRATA_DF2_GEMM_TC": "1",', '"STRATA_DF2_GEMM_TC": "1",\n    "STRATA_DF2_MAX_DRAFTS": "5",')
        problems = self.check(doc=bad_doc, fork_profile_src=bad_fp)
        self.assertTrue(any("fork_profile.py: STRATA_DF2_MAX_DRAFTS=5 is a no-op with --spec 6" in p for p in problems), problems)

        # 3. Valid cap below spec - 1 is allowed by check_noop_df2_max_drafts
        self.assertEqual(M.check_noop_df2_max_drafts({"STRATA_DF2_MAX_DRAFTS": "4"}, "6", "test"), [])
        self.assertTrue(M.check_noop_df2_max_drafts({"STRATA_DF2_MAX_DRAFTS": "6"}, "6", "test"))

    def test_stale_sm89_spill_count_is_caught(self):
        problems = self.check(doc=DOC.replace("one of the 15 with more bytes", "one of the 14 with more bytes"))
        self.assertTrue(any("documents 14 sm_89 spill kernels for CUDA 13.1.115" in p for p in problems), problems)
        problems = self.check(sm89_131_count=16)
        self.assertTrue(any("baseline.json lists 16" in p for p in problems), problems)

    def test_fork_settings_must_appear_in_qwen4_doc_and_readme(self):
        # Missing from docs/QWEN4_8GB.md -> caught
        problems = self.check(doc=DOC.replace("STRATA_DEMO_FORK", "STRATA_OTHER"))
        self.assertTrue(any("docs/QWEN4_8GB.md: missing fork setting STRATA_DEMO_FORK" in p for p in problems), problems)

        # Missing from README.md -> caught
        problems = self.check(readme=README.replace("STRATA_DEMO_FORK", "STRATA_OTHER"))
        self.assertTrue(any("README.md: missing fork setting STRATA_DEMO_FORK" in p for p in problems), problems)

        # Retired fork setting is skipped even though absent from both docs
        self.assertEqual(self.check(fork_settings=[{"name": "STRATA_ONLY_RETIRED", "status": "retired", "retired_in": "0.2.29"}]), [])

        # Missing fork register file is handled cleanly
        self.assertEqual(self.check(fork_settings=None), [])

    def test_upstream_routing_links_are_rejected(self):
        bad_badge = README.replace(
            "#install--update-strata8gb-required-for-8-gb-optimizations",
            "https://github.com/Niko1221/Strata/releases/latest",
        )
        problems = self.check(readme=bad_badge)
        self.assertTrue(any("Download Strata badge" in p for p in problems), problems)

        bad_bug = README.replace(
            "https://github.com/arnavprabhu/Strata8GB/issues/new/choose",
            "https://github.com/Niko1221/Strata/issues/new/choose",
        )
        problems = self.check(readme=bad_bug)
        self.assertTrue(any("Report a bug" in p for p in problems), problems)

        bad_cfg = ISSUE_CONFIG.replace("arnavprabhu/Strata8GB", "Niko1221/Strata")
        problems = self.check(issue_config=bad_cfg)
        self.assertTrue(any("ISSUE_TEMPLATE/config.yml" in p for p in problems), problems)

    def test_nemochonk_docs_isolation_and_ncx_parity(self):
        # 1. Inline Strata8GB section in upstream docs/NEMOCHONK.md -> caught
        problems = self.check(nemochonk_upstream_doc=NEMOCHONK_UPSTREAM_DOC + "\n## On an 8 GB laptop (Strata8GB)\n")
        self.assertTrue(any("docs/NEMOCHONK.md: contains an inline Strata8GB section" in p for p in problems), problems)

        # 2. Missing docs/NEMOCHONK_8GB.md -> caught
        problems = self.check(nemochonk_8gb_doc=None)
        self.assertTrue(any("docs/NEMOCHONK_8GB.md: missing" in p for p in problems), problems)

        # 3. Active NCX_* fork switch missing from docs/NEMOCHONK_8GB.md -> caught
        problems = self.check(nemochonk_8gb_doc=NEMOCHONK_8GB_DOC.replace("NCX_DEMO_FORK", "NCX_OTHER"))
        self.assertTrue(any("docs/NEMOCHONK_8GB.md: missing fork setting NCX_DEMO_FORK" in p for p in problems), problems)

        # 4. Version or commit divergence in docs/NEMOCHONK_8GB.md -> caught
        problems = self.check(nemochonk_v="0.1.76")
        self.assertTrue(any("docs/NEMOCHONK_8GB.md documents 0.1.76" in p for p in problems), problems)
        problems = self.check(nemochonk_8gb_doc=NEMOCHONK_8GB_DOC.replace("7f7dda380", "deadbeef0"))
        self.assertTrue(any("cite different upstream commits" in p for p in problems), problems)

    def test_upstream_docs_isolation_guard(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            git = ["git", "-C", str(repo)]
            env = {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
                "PATH": "/usr/bin:/bin:/usr/local/bin",
            }
            subprocess.run([*git, "init", "-q"], check=True, env=env)
            (repo / "docs").mkdir()
            (repo / "docs" / "DETAILS.md").write_text("# Details\nUpstream text.\n", encoding="utf-8")
            (repo / "docs" / "SETTINGS.md").write_text("# Engine settings\nUpstream.\n", encoding="utf-8")
            (repo / "docs" / "NEMOCHONK.md").write_text("# NemoChonk\nUpstream.\n", encoding="utf-8")
            subprocess.run([*git, "add", "docs/"], check=True, env=env)
            subprocess.run([*git, "commit", "-q", "-m", "upstream"], check=True, env=env)
            upstream_sha = subprocess.check_output([*git, "rev-parse", "--short=9", "HEAD"], text=True, env=env).strip()

            # 1. Adding fork-owned docs does not trigger the guard
            (repo / "docs" / "FORK_CHANGES.md").write_text("# Fork changes\n", encoding="utf-8")
            (repo / "docs" / "SETTINGS_FORK.md").write_text("# Fork settings\n", encoding="utf-8")
            probs, note = M.check_upstream_docs_isolation(repo, upstream_sha)
            self.assertEqual(probs, [])
            self.assertIsNone(note)

            # 2. Inline edit to allowlist-excluded upstream doc under docs/ fails the guard
            (repo / "docs" / "DETAILS.md").write_text("# Details\nUpstream text.\nFork edit.\n", encoding="utf-8")
            probs, note = M.check_upstream_docs_isolation(repo, upstream_sha)
            self.assertEqual(len(probs), 1, probs)
            self.assertIn("docs/DETAILS.md", probs[0])
            self.assertIsNone(note)

            # 3. Restore DETAILS.md and edit docs/NEMOCHONK.md -> fails under default allowlist,
            #    passes only when explicitly listed in the allowlist argument
            (repo / "docs" / "DETAILS.md").write_text("# Details\nUpstream text.\n", encoding="utf-8")
            (repo / "docs" / "NEMOCHONK.md").write_text("# NemoChonk\nFork edit.\n", encoding="utf-8")
            probs, note = M.check_upstream_docs_isolation(repo, upstream_sha)
            self.assertEqual(len(probs), 1, probs)
            self.assertIn("docs/NEMOCHONK.md", probs[0])
            self.assertIsNone(note)
            probs, note = M.check_upstream_docs_isolation(repo, upstream_sha, allowlist=frozenset({"docs/NEMOCHONK.md"}))
            self.assertEqual(probs, [])
            self.assertIsNone(note)

            # 4. Missing commit (shallow clone) returns a note rather than a failure
            probs, note = M.check_upstream_docs_isolation(repo, "000000000")
            self.assertEqual(probs, [])
            self.assertIsNotNone(note)
            self.assertIn("not in this clone", note)


if __name__ == "__main__":
    unittest.main()
