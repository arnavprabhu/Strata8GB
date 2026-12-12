"""Tests for tools/check_8gb_metadata.py.

    python -m unittest tools.test_check_8gb_metadata
"""
from __future__ import annotations

import json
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

- **Tier 1:** the `{v}` version metadata
"""
README = "**Strata8GB** tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`7f7dda380`, source version `{v}`) with.\n"
ASSETS = ["strata-control-{v}-linux-aarch64.tar.gz", "strata-control-{v}-linux-x86_64.tar.gz",
          "strata-control-{v}-macos-arm64.tar.gz", "strata-control-{v}-windows-x86_64.zip",
          "strata-engine-0.1.74-linux-x86_64-cuda-cuda13.tar.gz"]


def write_repo(r: Path, cmake=V, control=V, asset_v=V, doc_v=V, readme_v=V, doc=DOC, readme=README, parity=True):
    (r / "engine").mkdir()
    (r / "docs" / "data").mkdir(parents=True)
    (r / "tools").mkdir()
    (r / "engine" / "CMakeLists.txt").write_text(f"project(strata VERSION {cmake} LANGUAGES CXX)\n", encoding="utf-8")
    (r / "docs" / "QWEN4_8GB.md").write_text(doc.format(v=doc_v), encoding="utf-8")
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
    (r / "tools" / "cuda_spill_baseline.json").write_text(json.dumps({"sm_89": {"instances": []}}), encoding="utf-8")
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
        v, why = M.upstream_cmake_version(ROOT, "7f7dda380")
        if v is None:
            self.skipTest(why)
        self.assertEqual(v, M.parse_cmake_version((ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")))
        self.assertEqual(M.upstream_cmake_version(ROOT, "0000000000")[0], None)


if __name__ == "__main__":
    unittest.main()
