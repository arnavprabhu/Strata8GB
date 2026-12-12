"""Unit tests for the Strata8GB fork overlay (`strata_control/fork_profile.py`) and its installer hooks.

    python -m unittest terminal/tools/test_fork_profile.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from strata_cli import update_cmd  # noqa: E402
from strata_control import drafting, engine_component, fork_profile, qwen4_family, shape_engine  # noqa: E402

NVCC = "/usr/local/cuda-13.0/bin/nvcc"

EXPECTED_11_ENV_KEYS = {
    "STRATA_ADAPT_FETCH",
    "STRATA_L3_PF",
    "STRATA_POOL_STATIC",
    "STRATA_L3_PF_TOP",
    "STRATA_DF2_GEMM_TC",
    "STRATA_DF2_MAX_DRAFTS",
    "STRATA_L2_PF",
    "STRATA_L2_PF_MIB",
    "STRATA_PREFILL_CPU_SHARE",
    "STRATA_PREFILL_CPU_SHARE_MAX",
    "STRATA_PREFILL_CPU_SHARE_NT",
}


class ForkUrlsAndConstants(unittest.TestCase):
    def test_url_constants_come_from_fork_profile(self):
        self.assertEqual(fork_profile.FORK_REPO, "arnavprabhu/Strata8GB")
        self.assertEqual(fork_profile.ARCHIVE_URL, "https://github.com/arnavprabhu/Strata8GB/archive/refs/heads/main.zip")
        self.assertEqual(setup.PREBUILT_URL, fork_profile.PREBUILT_URL)
        self.assertEqual(setup.REPO, fork_profile.REPO)
        self.assertEqual(setup.PREBUILT_TAG_URL, fork_profile.PREBUILT_TAG_URL)
        self.assertEqual(update_cmd.DEFAULT_FEED, fork_profile.DEFAULT_FEED)
        self.assertEqual(engine_component.RELEASES_URL, fork_profile.RELEASES_URL)

    def test_non_git_update_prints_fork_archive_url(self):
        buf = io.StringIO()
        with mock.patch.object(setup, "CONTROL", False), \
                mock.patch.object(setup, "source_checkout", return_value=None), \
                mock.patch.object(setup, "source_download", return_value=True), \
                mock.patch.dict(setup.os.environ, {}, clear=False), \
                contextlib.redirect_stdout(buf):
            setup.os.environ.pop(setup.PULLED_ENV, None)
            rc = setup.update_pull(["--update"])
        self.assertIsNone(rc)
        out = buf.getvalue()
        self.assertIn("https://github.com/arnavprabhu/Strata8GB/archive/refs/heads/main.zip", out)
        self.assertNotIn("https://github.com/Niko1221/Strata/archive/refs/heads/main.zip", out)


class Q4LiteLocalBuild(unittest.TestCase):
    def _run_build(self, gpu, *, hip=False, cards=None, nvcc=NVCC):
        cards = cards if cards is not None else [gpu]
        tools = mock.Mock(return_value=(nvcc, None))
        cmds = []
        with tempfile.TemporaryDirectory() as tmp:
            src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
            src.mkdir()
            home.mkdir()
            (src / "CMakeLists.txt").write_text("", encoding="utf-8")

            def fake_run(cmd, *args, **kw):
                cmds.append([str(c) for c in cmd])
                if "--build" in cmd:
                    exe = src / "build-q4_lite" / shape_engine.exe_name("q4_lite")
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    exe.write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.object(setup, "engine_src", return_value=src), \
                    mock.patch.object(setup, "home", return_value=home), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "gpus", return_value=list(cards)), \
                    mock.patch.object(setup, "install_build_tools", tools), \
                    mock.patch.object(setup.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                    mock.patch.object(setup.sys, "platform", "linux"), \
                    contextlib.redirect_stdout(io.StringIO()):
                out_dir = setup.build_shape_engine("q4_lite", gpu, hip, 13, True)
                self.assertEqual(out_dir, home / "engine-q4_lite")
                self.assertTrue((out_dir / shape_engine.exe_name("q4_lite")).is_file())
                meta = json.loads((out_dir / "BUILD.json").read_text(encoding="utf-8"))
        return cmds, meta, tools

    def test_build_shape_engine_accepts_q4_lite_with_documented_cmake_flags(self):
        gpu = {"index": 0, "arch": 89, "archs": [89], "vram_gb": 8.0, "name": "RTX 4070 Laptop GPU"}
        cmds, meta, tools = self._run_build(gpu)
        cfg_cmd, build_cmd = cmds[0], cmds[1]
        for flag in (
            "-DSTRATA_GEOMETRY=q4_lite",
            "-DSTRATA_NATIVE_EXPERTS=ON",
            "-DSTRATA_Q6K_EXPERTS=ON",
            "-DSTRATA_PORTABLE=OFF",
            "-DSTRATA_BUILD_TESTS=OFF",
            "-DSTRATA_ENABLE_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
            f"-DCMAKE_CUDA_COMPILER={NVCC}",
        ):
            self.assertIn(flag, cfg_cmd)
        self.assertIn("--target", build_cmd)
        self.assertEqual(build_cmd[build_cmd.index("--target") + 1], "strata")
        self.assertEqual(meta["shape"], "q4_lite")
        self.assertEqual(meta["source"], "local")
        self.assertEqual(meta["backend"], "cuda")
        tools.assert_called_once()

    def test_shape_engine_step_auto_builds_q4_lite_on_8gb_cuda_and_writes_local_exe(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng_dir = Path(tmp) / "engine-q4_lite"
            eng_dir.mkdir()
            (eng_dir / "BUILD.json").write_text(json.dumps({"version": "local", "backend": "cuda", "source": "local", "shape": "q4_lite"}), encoding="utf-8")
            a = argparse.Namespace(build=False, yes=True, use_upstream_prebuilt=False)
            gpu = {"index": 0, "arch": 89, "vram_gb": 8.0, "name": "RTX 4070 Laptop GPU"}
            with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "q4_lite", "title": "Qwen4-35B-A3B"}, clear=True), \
                    mock.patch.object(setup, "CONTROL", False), \
                    mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                    mock.patch.object(setup, "find_nvcc", return_value=(NVCC, (13, 0))), \
                    mock.patch.object(setup.shutil, "which", return_value="/usr/bin/cmake"), \
                    mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), \
                    mock.patch.object(setup, "build_shape_engine", return_value=eng_dir) as bmock, \
                    mock.patch.object(setup, "shape_engine_fetch") as fmock:
                _llama, eng, meta, _libs, _gpu, _vis = setup.shape_engine_step(a, gpu, "none", hip=False)
                self.assertEqual(eng, eng_dir)
                self.assertEqual(meta["shape"], "q4_lite")
                self.assertEqual(setup.engine_exe(eng), str(eng_dir / shape_engine.exe_name("q4_lite")))
                bmock.assert_called_once()
                fmock.assert_not_called()

    def test_shape_engine_step_missing_prereqs_fails_with_fallback_hint(self):
        a = argparse.Namespace(build=False, yes=True, use_upstream_prebuilt=False)
        gpu = {"index": 0, "arch": 89, "vram_gb": 8.0, "name": "RTX 4070 Laptop GPU"}
        buf = io.StringIO()
        with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "q4_lite", "title": "Qwen4-35B-A3B"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), \
                mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                mock.patch.object(setup, "find_nvcc", return_value=(None, None)), \
                mock.patch.object(setup.shutil, "which", return_value=None), \
                contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                setup.shape_engine_step(a, gpu, "none", hip=False)
        out = buf.getvalue()
        self.assertIn("--use-upstream-prebuilt", out)
        self.assertIn("cmake", out)

    def test_shape_engine_step_use_upstream_prebuilt_falls_back_with_warning(self):
        a = argparse.Namespace(build=False, yes=True, use_upstream_prebuilt=True)
        gpu = {"index": 0, "arch": 89, "vram_gb": 8.0, "name": "RTX 4070 Laptop GPU"}
        found = argparse.Namespace(root="/tmp/prebuilt", version="0.1.76", backend="cuda")
        buf = io.StringIO()
        with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "q4_lite", "title": "Qwen4-35B-A3B"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), \
                mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                mock.patch.object(setup, "build_shape_engine") as bmock, \
                mock.patch.object(setup, "shape_engine_fetch", return_value=found) as fmock, \
                contextlib.redirect_stdout(buf):
            _llama, eng, meta, _libs, _gpu, _vis = setup.shape_engine_step(a, gpu, "none", hip=False)
        bmock.assert_not_called()
        fmock.assert_called_once()
        self.assertEqual(eng, Path("/tmp/prebuilt"))
        self.assertEqual(meta["version"], "0.1.76")
        self.assertIn("--use-upstream-prebuilt", buf.getvalue())

    def test_shape_engine_step_non_8gb_without_build_uses_upstream_fetch(self):
        a = argparse.Namespace(build=False, yes=True, use_upstream_prebuilt=False)
        gpu = {"index": 0, "arch": 89, "vram_gb": 24.0, "name": "RTX 4090"}
        found = argparse.Namespace(root="/tmp/prebuilt", version="0.1.76", backend="cuda")
        with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "q4_lite", "title": "Qwen4-35B-A3B"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), \
                mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                mock.patch.object(setup, "build_shape_engine") as bmock, \
                mock.patch.object(setup, "shape_engine_fetch", return_value=found) as fmock:
            setup.shape_engine_step(a, gpu, "none", hip=False)
        bmock.assert_not_called()
        fmock.assert_called_once()


class Qwen4EightGbEnvAndConfig(unittest.TestCase):
    def test_gguf_run_env_returns_all_11_vars_for_ud_iq4_xs_on_8gb_cuda(self):
        env = qwen4_family.gguf_run_env("UD-IQ4_XS", backend="cuda", vram_gib=8.0, avail_ram_gib=30.0)
        self.assertEqual(set(env), EXPECTED_11_ENV_KEYS)
        self.assertEqual(len(env), 11)
        self.assertEqual(env["STRATA_ADAPT_FETCH"], "0")
        self.assertEqual(env["STRATA_L3_PF"], "1")
        self.assertEqual(env["STRATA_POOL_STATIC"], "0")
        self.assertEqual(env["STRATA_L3_PF_TOP"], "8")
        self.assertEqual(env["STRATA_DF2_GEMM_TC"], "1")
        self.assertEqual(env["STRATA_DF2_MAX_DRAFTS"], "5")
        self.assertEqual(env["STRATA_L2_PF"], "1")
        self.assertEqual(env["STRATA_L2_PF_MIB"], "24")
        self.assertEqual(env["STRATA_PREFILL_CPU_SHARE"], "auto")
        self.assertEqual(env["STRATA_PREFILL_CPU_SHARE_MAX"], "16384")
        self.assertEqual(env["STRATA_PREFILL_CPU_SHARE_NT"], "256")

    def test_low_ram_below_24_gib_sets_prefill_cpu_share_to_zero(self):
        env = qwen4_family.gguf_run_env("UD-IQ4_XS", backend="cuda", vram_gib=8.0, avail_ram_gib=16.0)
        self.assertEqual(set(env), EXPECTED_11_ENV_KEYS)
        self.assertEqual(env["STRATA_PREFILL_CPU_SHARE"], "0")

    def test_non_8gb_and_other_backends_and_models_stay_unchanged(self):
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS"), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS", backend="cuda", vram_gib=24.0, avail_ram_gib=32.0), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS", backend="cuda", vram_gib=12.0, avail_ram_gib=32.0), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS", backend="hip", vram_gib=8.0, avail_ram_gib=32.0), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS", backend="sycl", vram_gib=8.0, avail_ram_gib=32.0), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS", backend="metal", vram_gib=8.0, avail_ram_gib=32.0), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-IQ4_XS", backend="cuda", vram_gib=8.0, avail_ram_gib=32.0, unified=True), {})
        self.assertEqual(qwen4_family.gguf_run_env("UD-Q4_K_XL", backend="cuda", vram_gib=8.0, avail_ram_gib=32.0), {})

    def test_apply_qwen4_setup_config_emits_dflash2_and_8gb_flags_and_omits_mtp(self):
        cfg = {
            "exe": "/tmp/engine-q4_lite/strata",
            "args": ["--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", "int8", "--spec", "2", "--max-context", "32768"],
            "model_name": "qwen4-35b-a3b-ud-iq4_xs",
            "drafting": "off",
            qwen4_family.MTP_CONFIG_KEY: "/tmp/mtp-rt",
            qwen4_family.MTP_MODE_KEY: "auto",
            qwen4_family.MTP_SPEC_CONFIG_KEY: 3,
        }
        fork_profile.apply_qwen4_setup_config(
            cfg,
            model="UD-IQ4_XS",
            backend="cuda",
            vram_gib=8.0,
            avail_ram_gib=30.0,
            data_dir="/tmp/Strata-data",
            pool_cores="2,4,6,8,10,12,13,14,15,16,17,18,19",
        )
        self.assertEqual(set(cfg["env"]), EXPECTED_11_ENV_KEYS)
        self.assertEqual(cfg["drafting"], "dflash2")
        self.assertEqual(cfg["dflash2"]["tap"], "block-input")
        self.assertTrue(cfg["dflash2"]["pack"].endswith("qwen4-35b-a3b-dflash2-q4_0.df2p"))
        self.assertEqual(drafting.custom_tap(cfg), "block-input")
        self.assertEqual(drafting.custom_pack(cfg), Path(cfg["dflash2"]["pack"]))
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, cfg)
        self.assertNotIn(qwen4_family.MTP_MODE_KEY, cfg)
        self.assertNotIn(qwen4_family.MTP_SPEC_CONFIG_KEY, cfg)
        args = cfg["args"]
        for flag, val in (
            ("--vram-reserve-mib", "64"),
            ("--kv", "int8"),
            ("--max-context", "262144"),
            ("--kv-resident", "16384"),
            ("--prefill", "8192"),
            ("--pool-cores", "2,4,6,8,10,12,13,14,15,16,17,18,19"),
            ("--pcie-frac", "0.0"),
            ("--ple-inflight", "512"),
            ("--ple-row-cache", "4194304"),
            ("--draft", "dflash2"),
            ("--draft-tap", "block-input"),
            ("--spec", "6"),
            ("--draft-conf", "0.25"),
        ):
            self.assertIn(flag, args)
            self.assertEqual(args[args.index(flag) + 1], val, flag)

    def test_carry_over_preserves_user_overrides_on_8gb_env(self):
        new = {
            "model_name": "qwen4-35b-a3b-ud-iq4_xs",
            "env": fork_profile.qwen4_8gb_env(avail_ram_gib=30.0),
        }
        old = {
            "env": {
                "STRATA_PREFILL_CPU_SHARE": "0",
                "STRATA_DF2_MAX_DRAFTS": "4",
                "STRATA_CUSTOM_USER_VAR": "hello",
            }
        }
        kept = setup.carry_over(old, new)
        self.assertEqual(new["env"]["STRATA_PREFILL_CPU_SHARE"], "0")
        self.assertEqual(new["env"]["STRATA_DF2_MAX_DRAFTS"], "4")
        self.assertEqual(new["env"]["STRATA_CUSTOM_USER_VAR"], "hello")
        self.assertEqual(new["env"]["STRATA_L3_PF"], "1")
        self.assertIn("env STRATA_PREFILL_CPU_SHARE", kept)
        self.assertIn("env STRATA_DF2_MAX_DRAFTS", kept)


class DynamicPoolCores(unittest.TestCase):
    def test_heterogeneous_intel_topology_matches_one_cpu_per_physical_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 6 P-cores (SMT pairs 0-1 .. 10-11) + 8 E-cores (12 .. 19)
            groups = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)] + [(c,) for c in range(12, 20)]
            for grp in groups:
                sibs = f"{grp[0]}-{grp[-1]}" if len(grp) > 1 else str(grp[0])
                for c in grp:
                    tdir = root / f"cpu{c}" / "topology"
                    tdir.mkdir(parents=True)
                    (tdir / "thread_siblings_list").write_text(sibs + "\n", encoding="utf-8")
            self.assertEqual(
                fork_profile.compute_pool_cores(sysfs_root=root, cpuinfo_path=root / "none"),
                "2,4,6,8,10,12,13,14,15,16,17,18,19",
            )

    def test_symmetric_smt_and_non_smt_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            self.assertEqual(
                fork_profile.compute_pool_cores(sysfs_root=missing, cpuinfo_path=missing, cpu_count_logical=16, cpu_count_physical=8),
                "2,4,6,8,10,12,14",
            )
            self.assertEqual(
                fork_profile.compute_pool_cores(sysfs_root=missing, cpuinfo_path=missing, cpu_count_logical=4, cpu_count_physical=4),
                "1,2,3",
            )


if __name__ == "__main__":
    unittest.main()
