"""Tests for tools/check_8gb_metadata.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_8gb_metadata as M  # noqa: E402


class Check8GbMetadata(unittest.TestCase):
    def test_shipped_repo_passes(self):
        problems = M.check_repo(ROOT)
        self.assertEqual(problems, [], "\n".join(problems))

    def test_version_mismatch_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            (r / "engine").mkdir()
            (r / "docs" / "data").mkdir(parents=True)
            (r / "tools").mkdir()
            (r / "engine" / "CMakeLists.txt").write_text("project(strata VERSION 0.1.75.2 LANGUAGES CXX)\n", encoding="utf-8")
            (r / "docs" / "QWEN4_8GB.md").write_text("tracks upstream (engine `0.1.76`)\n", encoding="utf-8")
            (r / "docs" / "data" / "release.json").write_text(json.dumps({"control_version": "0.1.76"}), encoding="utf-8")
            (r / "engine" / "CMakePresets.json").write_text(json.dumps({
                "configurePresets": [{"name": "q4lite-sm89-check", "cacheVariables": {"STRATA_GEOMETRY": "q4_lite", "STRATA_CUDA_SPILL_GUARD": "ON"}}],
                "buildPresets": [{"name": "q4lite-sm89-check"}],
                "testPresets": [{"name": "q4lite-sm89-check"}],
            }), encoding="utf-8")
            (r / "tools" / "cuda_spill_baseline.json").write_text(json.dumps({"sm_89": {"instances": []}}), encoding="utf-8")
            (r / "tools" / "exp_runner.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            problems = M.check_repo(r)
            self.assertTrue(any("docs/QWEN4_8GB.md documents 0.1.76" in p for p in problems), problems)
            self.assertTrue(any("control_version is 0.1.76" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
