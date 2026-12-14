"""Unit tests for tools/check host-test skip-budget reporting and --strict enforcement."""
from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def _load_tools_check():
    loader = importlib.machinery.SourceFileLoader("strata_tools_check_budget", str(REPO / "tools" / "check"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def test_allowlisted_harness_and_platform_skips_pass_under_strict():
    tc = _load_tools_check()
    res = tc.Result("host-test")
    res.status = "passed"
    res.skip_cases = [
        ("agent-bridge.test.mjs", "A01", "STRATA_HARNESS_DIR is not set to a built Harness"),
        ("model-folder.test.mjs", "Windows drive path", "drive-letter paths: Windows only"),
    ]
    tc.check_host_skip_budget(res, strict=True, is_win=False)
    assert res.status == "passed"
    assert res.unexpected_skips == []
    assert res.skip_budget == {
        "allowlisted_harness": 1,
        "allowlisted_platform": 1,
        "unexpected": 0,
    }


def test_unallowlisted_skip_fails_under_strict_and_warns_without_strict():
    tc = _load_tools_check()
    res_strict = tc.Result("host-test")
    res_strict.status = "passed"
    res_strict.skip_cases = [
        ("agent-bridge.test.mjs", "A01", "STRATA_HARNESS_DIR is not set to a built Harness"),
        ("fake-harness-bridge.test.mjs", "new skipped test", "temporarily skipped"),
    ]
    tc.check_host_skip_budget(res_strict, strict=True, is_win=False)
    assert res_strict.status == "failed"
    assert res_strict.skip_budget["unexpected"] == 1
    assert len(res_strict.unexpected_skips) == 1
    assert "fake-harness-bridge.test.mjs" in res_strict.unexpected_skips[0]
    assert any("unexpected skip:" in f for f in res_strict.failures)

    res_nonstrict = tc.Result("host-test")
    res_nonstrict.status = "passed"
    res_nonstrict.skip_cases = list(res_strict.skip_cases)
    tc.check_host_skip_budget(res_nonstrict, strict=False, is_win=False)
    assert res_nonstrict.status == "passed"
    assert res_nonstrict.skip_budget["unexpected"] == 1


def test_py_tools_includes_engine_python_guards():
    tc = _load_tools_check()
    src = (REPO / "tools" / "check").read_text(encoding="utf-8")
    assert "engine/tests/hy4flash_gguf/test_quantize_mtp.py" in src
    assert "engine/bench/test_gfx906_qsa_query_swizzle_guard.py" in src
    assert "py-tools" in tc.STEP_FUNCS
