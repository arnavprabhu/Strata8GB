"""Tests of the Strata8GB fork overlay (`strata_control/fork_profile.py`) and its setup.py hooks, run without a GPU, a compiler or downloads.

    python -m unittest terminal/tools/test_fork_profile.py

The scenarios follow the PR #25 review: an 8 GB NVIDIA card with 30.5 GiB RAM (RTX 4070 Laptop GPU), the .strata builds on the signed
strata-q4-lite, the GGUF build on the q4_lite engine compiled here, the DFlash2 pack, the person's own choices, a setup run again with less
RAM, `--update` of the compiled engine, and the signed feed.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import struct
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
from strata_control import engine_component, fork_profile, qwen4_family, qwen4_fit, shape_engine  # noqa: E402

NVCC = "/usr/local/cuda-13.0/bin/nvcc"
GPU_8GB = {"index": 0, "arch": 89, "archs": [89], "vram_gb": 8.0, "name": "NVIDIA GeForce RTX 4070 Laptop GPU", "count": 1}
GPU_24GB = {"index": 0, "arch": 89, "archs": [89], "vram_gb": 24.0, "name": "NVIDIA GeForce RTX 4090", "count": 1}
RAM_GIB = 30.5
POOL = "2,4,6,8,10,12,13,14,15,16,17,18,19"
EXPECTED_ENV_KEYS = set(fork_profile.QWEN4_8GB_ENV)


def ns(**kw) -> argparse.Namespace:
    """A setup.py command line: every attribute the Qwen4 path reads, at its default."""
    base = dict(build=False, use_upstream_prebuilt=False, yes=True, model=None, family="qwen4-35b-a3b", context=None, kv=None, mtp=None, drafting=None,
                effort=None, thinking=None, ple=None, loop=None, vision=None, backend=None, gguf_dir=None, prebuilt=None, custom_label=None)
    base.update(kw)
    return argparse.Namespace(**base)


def parsed_args(*argv: str) -> argparse.Namespace:
    """setup.py's own argparse result for `argv` (its real defaults, STRATA_PREBUILT_URL unset); main() stops right after parsing."""
    class Parsed(Exception):
        pass
    got = {}
    real = argparse.ArgumentParser.parse_args

    def spy(self, *args, **kw):
        got["a"] = real(self, *args, **kw)
        raise Parsed

    env = {k: v for k, v in os.environ.items() if k != "STRATA_PREBUILT_URL"}
    with mock.patch.object(sys, "argv", ["setup.py", *argv]), mock.patch.object(argparse.ArgumentParser, "parse_args", spy), \
            mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
        with contextlib.suppress(Parsed):
            setup.main()
    return got["a"]


def write_pack(path: Path, *, hidden: int, taps: tuple, size: int = 2 << 20) -> Path:
    """A whole DF2P v1 pack (tools/dflash2_pack.py's layout) whose header says `hidden` and `taps`: what the checks read, nothing more."""
    lines = [f"cfg hidden {hidden}", f"cfg taps {','.join(str(t) for t in taps)}", "t fc.weight q4_0 1 32 0 4096", "end"]
    index = ("\n".join(lines) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"DF2P" + struct.pack("<II", 1, len(index)) + index)
        f.truncate(size)
    return path


QWEN4_TAPS = fork_profile.DFLASH2_QWEN4_TAPS
FLASH_NEXT_TAPS = (1, 12, 23, 34, 45)          # any other geometry: not a Qwen4-35B-A3B pack


class SignedFeedAndArchive(unittest.TestCase):
    def test_signed_feed_and_release_sources_stay_upstream(self):
        self.assertEqual(update_cmd.DEFAULT_FEED, "https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json")
        self.assertEqual(setup.REPO, "Niko1221/Strata")
        self.assertEqual(setup.PREBUILT_URL, "https://github.com/Niko1221/Strata/releases/latest/download/")
        self.assertEqual(setup.PREBUILT_TAG_URL, "https://github.com/Niko1221/Strata/releases/download/v{version}/")
        self.assertEqual(engine_component.RELEASES_URL, "https://github.com/Niko1221/Strata/releases")
        for name in ("PREBUILT_REPO", "DEFAULT_FEED", "PREBUILT_URL", "REPO"):
            self.assertFalse(hasattr(fork_profile, name), name)      # no environment switch can move the signed feed or the hash source

    def test_non_git_update_prints_fork_archive_url(self):
        buf = io.StringIO()
        with mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "source_checkout", return_value=None), \
                mock.patch.object(setup, "source_download", return_value=True), mock.patch.dict(setup.os.environ, {}, clear=False), \
                contextlib.redirect_stdout(buf):
            setup.os.environ.pop(setup.PULLED_ENV, None)
            self.assertIsNone(setup.update_pull(["--update"]))
        self.assertIn("https://github.com/arnavprabhu/Strata8GB/archive/refs/heads/main.zip", buf.getvalue())
        self.assertNotIn("https://github.com/Niko1221/Strata/archive/refs/heads/main.zip", buf.getvalue())


class BuildAndPrebuiltFlags(unittest.TestCase):
    def test_build_with_use_upstream_prebuilt_is_refused(self):
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["setup.py", "--family", "qwen4-35b-a3b", "--model", "UD-IQ4_XS", "--build", "--use-upstream-prebuilt"]), \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                setup.main()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("pass one of them, not both", err.getvalue())


class LocalBuildMode(unittest.TestCase):
    def mode(self, a, gpu=GPU_8GB, build="UD-IQ4_XS", program=None, **kw):
        return fork_profile.local_build_mode(a, gpu, build=build, program=program, gguf_builds=qwen4_family.GGUF_BUILDS, platform_name="linux", **kw)

    def test_strata_builds_never_compile_locally(self):
        for build in qwen4_family.BUILDS:
            for a in (ns(), ns(build=True)):
                self.assertIsNone(self.mode(a, build=build), build)
                self.assertIsNone(self.mode(a, build=build, program=qwen4_family.STRATA_PROGRAM), build)

    def test_automatic_compile_is_the_8gb_profile_build_only(self):
        self.assertEqual(self.mode(ns()), "auto")
        for build in qwen4_family.GGUF_BUILDS:
            if build not in fork_profile.FORK_AUTO_BUILDS:
                self.assertIsNone(self.mode(ns(), build=build), build)
                self.assertEqual(self.mode(ns(build=True), build=build), "explicit", build)
        self.assertIsNone(self.mode(ns(), gpu=GPU_24GB))
        self.assertIsNone(self.mode(ns(), gpu={**GPU_8GB, "uma": True}))
        self.assertIsNone(self.mode(ns(), hip=True))

    def test_control_and_upstream_prebuilt_never_compile(self):
        self.assertIsNone(self.mode(ns(), control=True))
        self.assertIsNone(self.mode(ns(build=True), control=True))
        self.assertIsNone(self.mode(ns(use_upstream_prebuilt=True)))

    def test_missing_tools_and_old_toolkit(self):
        which = lambda name: None if name == "cmake" else f"/usr/bin/{name}"  # noqa: E731
        self.assertEqual(fork_profile.missing_cuda_build_prereqs(which=which, find_nvcc=lambda: (None, None), has_cxx=lambda: False),
                         ["cmake", "a C++ compiler", "nvcc (NVIDIA CUDA toolkit)"])
        ok_which = lambda name: f"/usr/bin/{name}"  # noqa: E731
        self.assertEqual(fork_profile.missing_cuda_build_prereqs(which=ok_which, find_nvcc=lambda: (NVCC, (13, 0)), has_cxx=lambda: True, archs=[89]), [])
        self.assertEqual(len(fork_profile.missing_cuda_build_prereqs(which=ok_which, find_nvcc=lambda: (NVCC, (12, 8)), has_cxx=lambda: True, archs=[120])), 1)


class AutomaticBuildTools(unittest.TestCase):
    """The automatic q4_lite compile checks every card's toolkit and never installs anything (--build is the installer path)."""

    def missing(self, gpu, cards, nvcc):
        def which(name):
            return f"/usr/bin/{name}" if name in ("cmake", "g++") else None

        def find(below=None):
            return nvcc(below)
        with mock.patch.object(setup, "gpus", return_value=cards), mock.patch.object(setup, "find_nvcc", side_effect=find), \
                mock.patch.object(setup.shutil, "which", side_effect=which), mock.patch.object(setup, "WIN", False):
            return setup.fork_q4_lite_missing_tools(gpu)

    def test_an_rtx50_beside_the_8gb_card_needs_cuda_13(self):
        rtx50 = {**GPU_8GB, "index": 1, "arch": 120, "archs": [120], "vram_gb": 24.0, "name": "NVIDIA GeForce RTX 5090"}
        missing = self.missing(GPU_8GB, [GPU_8GB, rtx50], lambda below: (NVCC, (12, 8)))
        self.assertTrue(any("13.0 or newer" in m for m in missing), missing)
        self.assertEqual(self.missing(GPU_8GB, [GPU_8GB, rtx50], lambda below: (NVCC, (13, 0))), [])

    def test_a_pascal_card_selects_the_cuda_12_toolkit_and_checks_it(self):
        mixed = {**GPU_8GB, "archs": [61, 89]}
        self.assertTrue(any("nvcc" in m for m in self.missing(mixed, [], lambda below: (None, None))), "no CUDA 12 toolkit")
        self.assertEqual(self.missing(mixed, [], lambda below: (NVCC, (12, 9)) if below else (NVCC, (13, 0))), [])
        pascal_and_rtx50 = {**GPU_8GB, "archs": [61, 120]}                 # the CUDA 12 build needs 12.8 for sm_120
        self.assertTrue(any("12.8 or newer" in m for m in self.missing(pascal_and_rtx50, [], lambda below: (NVCC, (12, 7)))), "CUDA 12.7 is too old")
        self.assertEqual(self.missing(pascal_and_rtx50, [], lambda below: (NVCC, (12, 9)) if below else (NVCC, (13, 0))), [])

    def test_the_automatic_path_never_installs_even_with_yes(self):
        with mock.patch.object(setup, "find_nvcc", return_value=(None, None)), mock.patch.object(setup.shutil, "which", return_value=None), \
                mock.patch.object(setup, "WIN", False), mock.patch.object(setup, "ask") as ask, mock.patch.object(setup, "run") as run, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                setup.install_build_tools({"archs": [89], "arch": 89}, True, install=False)
        ask.assert_not_called()
        run.assert_not_called()

    def test_auto_passes_install_tools_false_and_missing_tools_skip_the_build(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-IQ4_XS"}
        with mock.patch.dict(setup.SHAPE_ENGINE, state, clear=True), mock.patch.object(setup, "fork_q4_lite_fresh", return_value=None), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=[]), \
                mock.patch.object(setup, "fork_q4_lite_try_build", return_value=(Path("/eng"), "")) as try_build, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(setup.fork_q4_lite_engine(ns(), GPU_8GB, False), Path("/eng"))
        self.assertIs(try_build.call_args.kwargs.get("install_tools"), False)
        with mock.patch.dict(setup.SHAPE_ENGINE, state, clear=True), mock.patch.object(setup, "fork_q4_lite_fresh", return_value=None), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=["CUDA toolkit 13.0 or newer (found 12.8)"]), \
                mock.patch.object(setup, "fork_interactive", return_value=False), \
                mock.patch.object(setup, "fork_q4_lite_try_build") as try_build, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                setup.fork_q4_lite_engine(ns(), GPU_8GB, False)
        try_build.assert_not_called()


class ShapeEngineRouting(unittest.TestCase):
    """setup.shape_engine_step with SHAPE_ENGINE as install_qwen4 / install_qwen4_gguf set it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "terminal"
        self.home.mkdir()
        self.found = argparse.Namespace(root=str(Path(self.tmp.name) / "component"), version="0.1.76", backend="cuda")

    def tearDown(self):
        self.tmp.cleanup()

    def step(self, a, shape_engine_state, *, missing=(), gpu=GPU_8GB, control=False, build_side_effect=None):
        out = io.StringIO()
        builder = mock.Mock(side_effect=build_side_effect if build_side_effect is not None else self.fake_build)
        with mock.patch.dict(setup.SHAPE_ENGINE, shape_engine_state, clear=True), mock.patch.object(setup, "CONTROL", control), \
                mock.patch.object(setup, "home", return_value=self.home), mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=list(missing)), mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), \
                mock.patch.object(setup, "build_shape_engine", builder) as bmock, \
                mock.patch.object(setup, "shape_engine_fetch", return_value=self.found) as fmock, contextlib.redirect_stdout(out):
            got = setup.shape_engine_step(a, gpu, "none", hip=False)
            exe = setup.engine_exe(got[1])
        return got, exe, bmock, fmock, out.getvalue()

    def fake_build(self, shape, gpu, hip, cuda_tk=None, yes=False, *, install_tools=True):
        eng = self.home / fork_profile.ENGINE_DIR_NAME
        eng.mkdir(exist_ok=True)
        (eng / shape_engine.exe_name(shape)).write_text("", encoding="utf-8")
        (eng / "BUILD.json").write_text(json.dumps({"version": setup.source_version(), "backend": "cuda", "source": "local", "shape": shape,
                                                    "src": setup.source_hash(setup.ENGINE_SOURCES)}), encoding="utf-8")
        return eng

    def test_recommended_compact_on_8gb_30gib_keeps_the_signed_strata_q4_lite(self):
        rec = qwen4_fit.recommend(setup.effective_vram_gb(GPU_8GB), RAM_GIB, backend="cuda")
        self.assertIn(rec["build"], qwen4_family.BUILDS)          # the reviewer's PC is offered a .strata build (Compact)
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "program": qwen4_family.STRATA_PROGRAM}
        for a in (ns(), ns(build=True)):
            _got, exe, bmock, fmock, _out = self.step(a, state)
            bmock.assert_not_called()
            fmock.assert_called_once()
            self.assertEqual(exe, "component:strata-q4-lite/strata-q4-lite")      # the engine that takes --model, never the local `strata`
        self.assertFalse(setup.fork_q4_lite_planned(ns(), GPU_8GB, False, rec["build"]))

    def test_8gb_ud_iq4_xs_compiles_and_reuses_the_local_engine(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-IQ4_XS"}
        got, exe, bmock, fmock, _ = self.step(ns(), state)
        bmock.assert_called_once()
        fmock.assert_not_called()
        self.assertEqual(exe, str(self.home / fork_profile.ENGINE_DIR_NAME / shape_engine.exe_name("q4_lite")))
        self.assertEqual(got[2]["shape"], "q4_lite")
        _got, exe2, bmock2, _f, out = self.step(ns(), state, missing=["cmake"])     # built from this source already: no tools needed, nothing compiled
        bmock2.assert_not_called()
        self.assertEqual(exe2, exe)
        self.assertIn("built from this source", out)
        _got, _exe, bmock3, _f, _ = self.step(ns(build=True), state)                 # --build compiles it again
        bmock3.assert_called_once()

    def test_automatic_compile_without_tools_guards_fallback(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-IQ4_XS"}
        # Non-interactive without --use-upstream-prebuilt: stops rather than silently falling back
        buf = io.StringIO()
        with mock.patch.object(setup, "fork_interactive", return_value=False), mock.patch.dict(setup.SHAPE_ENGINE, state, clear=True), \
                mock.patch.object(setup, "home", return_value=self.home), mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=["nvcc (NVIDIA CUDA toolkit)"]), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            with self.assertRaises(SystemExit):
                setup.fork_q4_lite_engine(ns(), GPU_8GB, False)
        self.assertIn("nvcc", buf.getvalue())
        self.assertIn("--use-upstream-prebuilt", buf.getvalue())
        # Interactive choice 3: explicit confirmation falls back to upstream signed component
        with mock.patch.object(setup, "fork_interactive", return_value=True), mock.patch.object(setup, "ask", return_value="3") as ask:
            _got, exe, bmock, fmock, out = self.step(ns(yes=False), state, missing=["nvcc (NVIDIA CUDA toolkit)"])
        ask.assert_called_once()
        bmock.assert_not_called()
        fmock.assert_called_once()
        self.assertEqual(exe, "component:strata-q4-lite")
        self.assertIn("nvcc", out)
        self.assertIn("--build", out)
        # Interactive choice 2 (default): exits cleanly so user can install tools manually
        with mock.patch.object(setup, "fork_interactive", return_value=True), mock.patch.object(setup, "ask", return_value="2"), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.step(ns(yes=False), state, missing=["nvcc (NVIDIA CUDA toolkit)"])
        # Interactive choice 1: installs tools and compiles locally
        with mock.patch.object(setup, "fork_interactive", return_value=True), mock.patch.object(setup, "ask", return_value="1"):
            _got, exe, bmock, fmock, _out = self.step(ns(yes=False), state, missing=["nvcc (NVIDIA CUDA toolkit)"])
        bmock.assert_called_once()
        fmock.assert_not_called()
        self.assertEqual(exe, str(self.home / fork_profile.ENGINE_DIR_NAME / shape_engine.exe_name("q4_lite")))

    def test_automatic_compile_failure_guards_fallback(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-IQ4_XS"}

        def broken_build(*_args, **_kw):
            setup.fail("nvcc exited 1 while compiling the q4_lite engine")

        # Non-interactive without --use-upstream-prebuilt: stops rather than silently falling back
        with mock.patch.object(setup, "fork_interactive", return_value=False), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.step(ns(), state, build_side_effect=broken_build)
        # Interactive choice 2: explicit confirmation falls back to upstream signed component
        with mock.patch.object(setup, "fork_interactive", return_value=True), mock.patch.object(setup, "ask", return_value="2") as ask:
            _got, exe, bmock, fmock, out = self.step(ns(yes=False), state, build_side_effect=broken_build)
        ask.assert_called_once()
        bmock.assert_called_once()
        fmock.assert_called_once()
        self.assertEqual(exe, "component:strata-q4-lite")
        self.assertIn("could not be compiled automatically", out)
        self.assertIn("nvcc exited 1", out)
        self.assertIn("--use-upstream-prebuilt", out)

    def test_explicit_build_failure_still_stops_setup(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-IQ4_XS"}

        def broken_build(*_args, **_kw):
            setup.fail("nvcc exited 1 while compiling the q4_lite engine")

        with self.assertRaises(SystemExit):
            self.step(ns(build=True), state, build_side_effect=broken_build)

    def test_other_gguf_builds_compile_only_with_build(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-Q4_K_XL"}
        _got, exe, bmock, _f, _ = self.step(ns(), state)
        bmock.assert_not_called()
        self.assertEqual(exe, "component:strata-q4-lite")
        _got, exe, bmock, _f, _ = self.step(ns(build=True), state, gpu=GPU_24GB)
        bmock.assert_called_once()
        self.assertTrue(exe.endswith(shape_engine.exe_name("q4_lite")) and not exe.startswith("component:"))

    def test_control_and_upstream_prebuilt_use_the_signed_component(self):
        state = {"shape": "q4_lite", "title": "Qwen4-35B-A3B", "build": "UD-IQ4_XS"}
        _got, exe, bmock, _f, _ = self.step(ns(build=True), state, control=True)
        bmock.assert_not_called()
        self.assertEqual(exe, "component:strata-q4-lite")
        _got, exe, bmock, _f, out = self.step(ns(use_upstream_prebuilt=True), state)
        bmock.assert_not_called()
        self.assertEqual(exe, "component:strata-q4-lite")
        self.assertIn("--use-upstream-prebuilt", out)


class Q4LiteCompile(unittest.TestCase):
    def test_build_shape_engine_q4_lite_flags_and_stamp(self):
        tools = mock.Mock(return_value=(NVCC, None))
        cmds = []
        with tempfile.TemporaryDirectory() as tmp:
            src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
            src.mkdir()
            home.mkdir()
            (src / "CMakeLists.txt").write_text("project(strata VERSION 0.1.76 LANGUAGES CXX)\n", encoding="utf-8")

            def fake_run(cmd, *args, **kw):
                cmds.append([str(c) for c in cmd])
                if "--build" in cmd:
                    exe = src / "build-q4_lite" / shape_engine.exe_name("q4_lite")
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    exe.write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.object(setup, "engine_src", return_value=src), mock.patch.object(setup, "home", return_value=home), \
                    mock.patch.object(setup, "run", side_effect=fake_run), mock.patch.object(setup, "gpus", return_value=[GPU_8GB]), \
                    mock.patch.object(setup, "install_build_tools", tools), mock.patch.object(setup.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                    mock.patch.object(setup.sys, "platform", "linux"), contextlib.redirect_stdout(io.StringIO()):
                out_dir = setup.build_shape_engine("q4_lite", GPU_8GB, False, 13, True)
                meta = json.loads((out_dir / "BUILD.json").read_text(encoding="utf-8"))
                src_hash = setup.source_hash(setup.ENGINE_SOURCES)
        cfg_cmd, build_cmd = cmds[0], cmds[1]
        for flag in (*fork_profile.Q4_LITE_CMAKE_DEFS, "-DSTRATA_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=89", f"-DCMAKE_CUDA_COMPILER={NVCC}"):
            self.assertIn(flag, cfg_cmd)
        self.assertEqual(build_cmd[build_cmd.index("--target") + 1], "strata")
        self.assertEqual((meta["shape"], meta["source"], meta["backend"], meta["version"]), ("q4_lite", "local", "cuda", "0.1.76"))
        self.assertEqual(meta["src"], src_hash)                    # --update compares it with the source (fork_q4_lite_update)


class DFlash2Pack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data, self.prep, self.folder = self.root / "Strata-data", self.root / "prepared", self.root / "models"

    def tearDown(self):
        self.tmp.cleanup()

    def dirs(self):
        return fork_profile.dflash2_search_dirs(self.data, folder=self.folder, prep=self.prep)

    def test_fresh_setup_without_a_pack_enables_nothing(self):
        self.assertIsNone(fork_profile.find_qwen4_dflash2_pack(self.dirs()))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(setup.fork_qwen4_dflash2(ns(), self.data, self.folder, self.prep))
        self.assertIn("stays the MTP", out.getvalue())
        self.assertIn(fork_profile.DFLASH2_DEFAULT_PACK_NAME, out.getvalue())

    def test_flash_next_pack_in_an_earlier_folder_is_not_taken_before_the_exact_qwen4_pack(self):
        write_pack(self.data / "dflash2" / "qwen3.8-flash-next-dflash2.q4_0.pack", hidden=2048, taps=FLASH_NEXT_TAPS)
        write_pack(self.data / "dflash2" / "qwen3.8-flash-next-dflash2.df2p", hidden=2048, taps=FLASH_NEXT_TAPS)
        exact = write_pack(self.prep / "dflash2" / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
        self.assertEqual(fork_profile.find_qwen4_dflash2_pack(self.dirs()), exact)

    def test_only_flash_next_packs_mean_no_dflash2(self):
        write_pack(self.data / "dflash2" / "qwen3.8-flash-next-dflash2.df2p", hidden=2048, taps=FLASH_NEXT_TAPS)
        write_pack(self.prep / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=4096, taps=FLASH_NEXT_TAPS)     # the right name, the wrong model
        self.assertIsNone(fork_profile.find_qwen4_dflash2_pack(self.dirs()))

    def test_a_cut_qwen4_pack_is_refused_and_a_renamed_whole_one_is_taken(self):
        cut = write_pack(self.data / "dflash2" / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS, size=4000)
        self.assertFalse(fork_profile.is_qwen4_dflash2_pack(cut))
        renamed = write_pack(self.folder / "my-qwen4-drafter.df2p", hidden=2048, taps=QWEN4_TAPS)
        self.assertEqual(fork_profile.find_qwen4_dflash2_pack(self.dirs()), renamed)

    def test_a_named_drafter_choice_keeps_the_mtp(self):
        write_pack(self.data / "dflash2" / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
        for a in (ns(mtp="on"), ns(mtp="off"), ns(drafting="mtp"), ns(drafting="off")):
            self.assertIsNone(setup.fork_qwen4_dflash2(a, self.data, self.folder, self.prep))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNotNone(setup.fork_qwen4_dflash2(ns(mtp="auto"), self.data, self.folder, self.prep))


def gguf_cfg(*, ctx=131072, kv="int8", ram=RAM_GIB) -> dict:
    """The run config install_qwen4_gguf writes before the overlay: setup's own arguments for this context and K/V format."""
    args = qwen4_family.gguf_engine_args("/p/trunk40.gguf", "/m/shard2.gguf", pack="/d/packs/x", profile="/p/profile.bin", ctx=ctx, kv=kv, vram_gb=8.0, ram_gb=ram, backend="cuda")
    return {"exe": "/home/u/terminal/engine-q4_lite/strata", "args": args, "model_name": qwen4_family.model_key("UD-IQ4_XS"), "arch": qwen4_family.ARCH,
            "drafting": "off", qwen4_family.MTP_CONFIG_KEY: "/p/mtp-rt", qwen4_family.MTP_MODE_KEY: "auto", qwen4_family.MTP_SPEC_CONFIG_KEY: 3}


MTP_KEYS = (qwen4_family.MTP_CONFIG_KEY, qwen4_family.MTP_MODE_KEY, qwen4_family.MTP_SPEC_CONFIG_KEY)


def flag(args, name):
    return args[args.index(name) + 1] if name in args else None


def serve_argv(cfg: dict) -> list[str]:
    """The real start arguments server.engine_args builds for this run config on an 8 GB CUDA card (no GPU or engine needed)."""
    from serve import server
    with mock.patch.object(server.qwen4_kind, "probe", return_value={"arch": "qwen4exp_q4_lite", "images": "1", "mtp": "1"}), \
            mock.patch.object(server.drafting, "hardware_for", return_value=("cuda", ["sm_89"])), \
            mock.patch.object(server, "drafting_vram_mib", return_value=8192):
        return server.engine_args(cfg, "/tmp/engine-q4_lite/strata", announce=False)


class EightGbOverlay(unittest.TestCase):
    def overlay(self, cfg, *, local_engine=True, pack=None, avail=30.0, model="UD-IQ4_XS", vram=8.0, backend="cuda"):
        return fork_profile.apply_qwen4_setup_config(cfg, model=model, backend=backend, vram_gib=vram, local_engine=local_engine, ram_gib=RAM_GIB, avail_ram_gib=avail,
                                                     dflash2_pack=pack, pool_cores=POOL, mtp_keys=MTP_KEYS)

    def test_signed_component_control_and_other_pcs_get_nothing(self):
        for kw in ({"local_engine": False}, {"vram": 24.0}, {"backend": "hip"}, {"model": "UD-Q4_K_XL"}):
            cfg = gguf_cfg()
            before = json.loads(json.dumps(cfg))
            self.overlay(cfg, **kw)
            self.assertEqual(cfg, before, kw)

    def test_choices_stand_and_measured_flags_are_written(self):
        cfg = self.overlay(gguf_cfg(ctx=131072, kv="k8v4"))
        args = cfg["args"]
        self.assertEqual(flag(args, "--max-context"), "131072")       # the context the person saw and chose
        self.assertEqual(flag(args, "--kv"), "k8v4")                   # --kv k8v4 stays k8v4
        self.assertEqual(flag(args, "--kv-resident"), "16384")         # setup's own elastic K/V on this PC (the documented value)
        for name, value in (("--vram-reserve-mib", "64"), ("--prefill", "8192"), ("--pool-cores", POOL), ("--pcie-frac", "0.0"), ("--ple-inflight", "512"),
                            ("--ple-row-cache", "4194304")):
            self.assertEqual(flag(args, name), value, name)
            self.assertEqual(args.count(name), 1, name)
        self.assertEqual(set(cfg["env"]), EXPECTED_ENV_KEYS)
        self.assertEqual(cfg["env"]["STRATA_PREFILL_CPU_SHARE"], "auto")
        self.assertEqual(cfg[fork_profile.AUTO_KEY]["env"], cfg["env"])
        self.assertEqual(cfg["drafting"], "off")                         # no pack: setup's drafter (the MTP) stays
        self.assertEqual(cfg[qwen4_family.MTP_CONFIG_KEY], "/p/mtp-rt")
        self.assertNotIn("--draft", args)

    def test_low_available_ram_turns_off_the_prefill_cpu_share(self):
        self.assertEqual(self.overlay(gguf_cfg(), avail=10.0)["env"]["STRATA_PREFILL_CPU_SHARE"], "0")

    def test_no_topology_writes_no_pool_cores(self):
        with mock.patch.object(fork_profile, "compute_pool_cores", return_value=""):
            cfg = fork_profile.apply_qwen4_setup_config(gguf_cfg(), model="UD-IQ4_XS", backend="cuda", vram_gib=8.0, local_engine=True,
                                                        ram_gib=RAM_GIB, avail_ram_gib=30.0, mtp_keys=MTP_KEYS)
        self.assertNotIn("--pool-cores", cfg["args"])
        self.assertNotIn("--pool-cores", cfg[fork_profile.AUTO_KEY]["args"])

    def test_the_profile_never_turns_on_the_larger_hybrid_worker_count(self):
        # STRATA_POOL_STATIC=0 is the profile's scheduling choice; the larger hybrid worker count needs its own switch,
        # STRATA_POOL_HYBRID_WORKERS=1 (engine/include/strata/kernels/cpu/pool_plan.hpp), which only the person sets.
        # Without a --pool-cores list (no topology: Windows, a container) the engine's default plan picks the count.
        self.assertEqual(fork_profile.QWEN4_8GB_ENV.get("STRATA_POOL_STATIC"), "0")
        self.assertNotIn("STRATA_POOL_HYBRID_WORKERS", fork_profile.QWEN4_8GB_ENV)
        for pool_cores in ("", POOL):
            for avail in (30.0, 10.0):
                with mock.patch.object(fork_profile, "compute_pool_cores", return_value=pool_cores):
                    cfg = fork_profile.apply_qwen4_setup_config(gguf_cfg(), model="UD-IQ4_XS", backend="cuda", vram_gib=8.0, local_engine=True,
                                                                ram_gib=RAM_GIB, avail_ram_gib=avail, mtp_keys=MTP_KEYS)
                self.assertNotIn("STRATA_POOL_HYBRID_WORKERS", cfg["env"])
                self.assertNotIn("STRATA_POOL_HYBRID_WORKERS", cfg[fork_profile.AUTO_KEY]["env"])
                self.assertNotIn("--pool-workers", cfg["args"])
        # the person's own opt-in is kept, and never recorded as the profile's
        cfg = gguf_cfg()
        cfg.setdefault("env", {})["STRATA_POOL_HYBRID_WORKERS"] = "1"
        with mock.patch.object(fork_profile, "compute_pool_cores", return_value=""):
            self.overlay(cfg)
            self.overlay(cfg)
        self.assertEqual(cfg["env"]["STRATA_POOL_HYBRID_WORKERS"], "1")
        self.assertNotIn("STRATA_POOL_HYBRID_WORKERS", cfg[fork_profile.AUTO_KEY]["env"])

    def test_the_engine_test_checks_this_profile_env(self):
        # engine/src/kernels/cpu/pool_cores_test.cpp sets exactly this env (kProfile) and expects the default worker count
        src = ROOT.parent / "engine" / "src" / "kernels" / "cpu" / "pool_cores_test.cpp"
        if not src.is_file():
            self.skipTest("no engine source in this checkout")
        import re
        text = src.read_text(encoding="utf-8")
        block = text[text.index("kProfile[][2] = {"):]
        block = block[:block.index("};")]
        pairs = dict(re.findall(r'\{"(STRATA_[A-Z0-9_]+)", "([^"]*)"\}', block))
        self.assertEqual(pairs, fork_profile.QWEN4_8GB_ENV)

    def test_a_pool_cores_list_already_there_is_the_persons(self):
        cfg = gguf_cfg()
        cfg["args"] += ["--pool-cores", "0-3"]
        with mock.patch.object(fork_profile, "compute_pool_cores", return_value=POOL):
            fork_profile.apply_qwen4_setup_config(cfg, model="UD-IQ4_XS", backend="cuda", vram_gib=8.0, local_engine=True,
                                                  ram_gib=RAM_GIB, avail_ram_gib=30.0, mtp_keys=MTP_KEYS)
        self.assertEqual(flag(cfg["args"], "--pool-cores"), "0-3")
        self.assertNotIn("--pool-cores", cfg[fork_profile.AUTO_KEY]["args"])
        cfg = gguf_cfg()
        cfg["args"] += ["--pool-cores", "0-3"]
        fork_profile.apply_qwen4_setup_config(cfg, model="UD-IQ4_XS", backend="cuda", vram_gib=8.0, local_engine=True,
                                              ram_gib=RAM_GIB, avail_ram_gib=30.0, pool_cores=POOL, mtp_keys=MTP_KEYS)
        self.assertEqual(flag(cfg["args"], "--pool-cores"), POOL)      # an explicit caller value (the person's) still wins

    def test_dflash2_with_a_checked_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = write_pack(Path(tmp) / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
            cfg = self.overlay(gguf_cfg(), pack=pack)
        args = cfg["args"]
        self.assertEqual(cfg["drafting"], "dflash2")
        self.assertEqual(cfg["dflash2"], {"pack": str(pack), "tap": "block-input", "family": "qwen4"})
        for key in MTP_KEYS:
            self.assertNotIn(key, cfg)
        for name, value in (("--draft", "dflash2"), ("--draft-model", str(pack)), ("--draft-tap", "block-input"), ("--spec", "6"), ("--draft-conf", "0.25")):
            self.assertEqual(flag(args, name), value, name)
            self.assertEqual(args.count(name), 1, name)
        self.assertNotIn("--spec-min-p", args)
        self.assertNotIn("--mtp", args)

    def test_context_default_is_256k_only_for_the_profile_on_its_engine(self):
        dc = fork_profile.default_context
        self.assertEqual(dc("UD-IQ4_XS", backend="cuda", vram_gib=8.0, ram_gib=RAM_GIB, unified=False, local_engine=True), 262144)
        self.assertIsNone(dc("UD-IQ4_XS", backend="cuda", vram_gib=8.0, ram_gib=RAM_GIB, unified=False, local_engine=False))
        self.assertIsNone(dc("UD-IQ4_XS", backend="cuda", vram_gib=8.0, ram_gib=16.0, unified=False, local_engine=True))
        self.assertIsNone(dc("Compact", backend="cuda", vram_gib=8.0, ram_gib=RAM_GIB, unified=False, local_engine=True))


class InstallQwen4Choices(unittest.TestCase):
    """install_qwen4 up to the GGUF install: what context and K/V format it hands on, as shown to the person."""

    def run_install(self, a, *, planned=True):
        seen = {}

        def capture(*args, **kw):
            seen.update(kw)
            return 0
        out = io.StringIO()
        with mock.patch.object(setup, "install_qwen4_gguf", side_effect=capture), mock.patch.object(setup, "fork_q4_lite_planned", return_value=planned), \
                mock.patch.object(setup, "run_tag", return_value="QWEN4-UD-IQ4_XS"), mock.patch.object(setup, "qwen4_folder", return_value=Path("/tmp/m")), \
                mock.patch.object(setup.sys, "platform", "linux"), mock.patch.object(setup, "CONTROL", False), contextlib.redirect_stdout(out):
            setup.install_qwen4(a, "qwen4-35b-a3b", GPU_8GB, False, [], 13, False, 8080, RAM_GIB, None)
        return seen, out.getvalue()

    def test_default_context_is_shown_and_written_the_same(self):
        seen, out = self.run_install(ns(model="UD-IQ4_XS"))
        self.assertEqual(seen["ctx"], 262144)
        self.assertIn("context: 262144 tokens", out)
        seen, out = self.run_install(ns(model="UD-IQ4_XS"), planned=False)        # the signed engine: upstream's default
        self.assertEqual(seen["ctx"], qwen4_family.DEFAULT_CONTEXT)
        self.assertIn(f"context: {qwen4_family.DEFAULT_CONTEXT} tokens", out)

    def test_explicit_context_and_kv_are_kept(self):
        seen, out = self.run_install(ns(model="UD-IQ4_XS", context=131072, kv="k8v4"))
        self.assertEqual(seen["ctx"], 131072)
        self.assertEqual(seen["kv"], "k8v4")
        self.assertIn("context: 131072 tokens", out)

    def test_interactive_menu_recommends_and_keeps_the_answer(self):
        ctxs = qwen4_fit.contexts_for("UD-IQ4_XS")
        with mock.patch.object(setup, "ask", return_value=str(ctxs.index(131072) + 1)) as ask:
            seen, out = self.run_install(ns(model="UD-IQ4_XS", yes=False))
        self.assertEqual(seen["ctx"], 131072)
        self.assertEqual(ask.call_args[0][2], str(ctxs.index(262144) + 1))     # the default offered is the profile's 256K
        self.assertIn("256K tokens   (recommended)", out)

    def test_a_failed_automatic_build_restores_the_signed_engines_128k_context(self):
        with mock.patch.object(setup, "fork_q4_lite_running", return_value=False):
            self.assertEqual(setup.fork_q4_lite_context(fork_profile.QWEN4_8GB_CONTEXT, None), qwen4_family.DEFAULT_CONTEXT)
            self.assertEqual(setup.fork_q4_lite_context(fork_profile.QWEN4_8GB_CONTEXT, fork_profile.QWEN4_8GB_CONTEXT), fork_profile.QWEN4_8GB_CONTEXT)
            self.assertEqual(setup.fork_q4_lite_context(qwen4_family.DEFAULT_CONTEXT, None), qwen4_family.DEFAULT_CONTEXT)
        with mock.patch.object(setup, "fork_q4_lite_running", return_value=True):
            self.assertEqual(setup.fork_q4_lite_context(fork_profile.QWEN4_8GB_CONTEXT, None), fork_profile.QWEN4_8GB_CONTEXT)


def eight_gb_config(*, avail, local_engine=True, pack=None, ctx=131072) -> dict:
    cfg = gguf_cfg(ctx=ctx)
    return fork_profile.apply_qwen4_setup_config(cfg, model="UD-IQ4_XS", backend="cuda", vram_gib=8.0, local_engine=local_engine, ram_gib=RAM_GIB, avail_ram_gib=avail,
                                                 dflash2_pack=pack, pool_cores=POOL, mtp_keys=MTP_KEYS)


class SetupAgain(unittest.TestCase):
    """A setup run again over an earlier run config (setup.write_setup_config: carry_over, then the stamp)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "strata-qwen4-ud-iq4_xs.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write_at(self, path: Path, cfg):
        with mock.patch.dict(setup.SHAPE_ENGINE, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            setup.write_setup_config(path, cfg, None, [])
        return json.loads(path.read_text(encoding="utf-8"))

    def write(self, cfg):
        return self.write_at(self.path, cfg)

    def test_mtp_to_dflash2_drops_the_sidecar_keys_and_serves_one_drafter(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mtp = tmp / "mtp-rt"
            mtp.mkdir()
            (mtp / "dense.bin").write_bytes(b"m")
            pack = write_pack(tmp / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
            first = self.write({**eight_gb_config(avail=31.0), qwen4_family.MTP_CONFIG_KEY: str(mtp)})
            self.assertEqual(first[qwen4_family.MTP_CONFIG_KEY], str(mtp))
            again = self.write(eight_gb_config(avail=31.0, pack=pack))
            repeated = self.write(eight_gb_config(avail=31.0, pack=pack))
            fresh = self.write_at(tmp / "strata-qwen4-ud-iq4_xs-fresh.json", eight_gb_config(avail=31.0, pack=pack))
            self.assertEqual(serve_argv(again), serve_argv(fresh))                 # the run again starts exactly like a fresh DFlash2 setup
        for cfg in (again, repeated, fresh):
            for key in MTP_KEYS:
                self.assertNotIn(key, cfg)
            self.assertEqual(cfg["drafting"], "dflash2")
            self.assertEqual(cfg[fork_profile.AUTO_KEY]["dropped"], list(MTP_KEYS))
            self.assertEqual(flag(cfg["args"], "--spec"), fork_profile.DFLASH2_SPEC)
        argv = serve_argv(again)
        self.assertEqual(argv.count("--spec"), 1)
        self.assertEqual(flag(argv, "--spec"), fork_profile.DFLASH2_SPEC)        # --spec 6: not the MTP's 3
        self.assertNotIn("--mtp", argv)
        self.assertNotIn("--spec-min-p", argv)

    def test_dflash2_to_mtp_drops_the_old_block_and_serves_only_the_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mtp = tmp / "mtp-rt"
            mtp.mkdir()
            (mtp / "dense.bin").write_bytes(b"m")
            pack = write_pack(tmp / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
            first = self.write(eight_gb_config(avail=31.0, pack=pack))
            self.assertEqual(first["drafting"], "dflash2")
            again = self.write({**eight_gb_config(avail=31.0), qwen4_family.MTP_CONFIG_KEY: str(mtp)})
            self.assertNotIn("dflash2", again)
            argv = serve_argv(again)
            re_added = self.write(eight_gb_config(avail=31.0, pack=pack))      # DFlash2 -> MTP -> DFlash2 again
            re_argv = serve_argv(re_added)
        self.assertEqual(again["drafting"], "off")
        self.assertEqual(again[qwen4_family.MTP_CONFIG_KEY], str(mtp))
        self.assertEqual(flag(argv, "--mtp"), str(mtp))
        self.assertEqual(flag(argv, "--spec"), "3")
        self.assertNotIn("--draft", argv)
        for key in MTP_KEYS:
            self.assertNotIn(key, re_added)
        self.assertEqual(flag(re_argv, "--spec"), fork_profile.DFLASH2_SPEC)
        self.assertNotIn("--mtp", re_argv)

    def test_a_named_mtp_or_drafting_choice_keeps_the_pack_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, folder, prep = tmp / "data", tmp / "models", tmp / "prepared"
            pack = write_pack(data / "dflash2" / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
            mtp = tmp / "mtp-rt"
            mtp.mkdir()
            (mtp / "dense.bin").write_bytes(b"m")
            self.assertTrue(fork_profile.is_qwen4_dflash2_pack(pack))
            for a in (ns(mtp="on"), ns(mtp="off"), ns(drafting="mtp"), ns(drafting="off")):
                self.assertIsNone(setup.fork_qwen4_dflash2(a, data, folder, prep))
            for a in (ns(mtp="on"), ns(drafting="mtp")):
                cfg = self.write({**eight_gb_config(avail=31.0), qwen4_family.MTP_CONFIG_KEY: str(mtp)})
                self.assertNotIn("dflash2", cfg)
                self.assertEqual(cfg["drafting"], "off")
                argv = serve_argv(cfg)
                self.assertNotIn("--draft", argv)
                self.assertEqual(flag(argv, "--mtp"), str(mtp))

    def test_ram_drop_from_31_to_10_gib_refreshes_the_automatic_prefill_share(self):
        self.write(eight_gb_config(avail=31.0))
        again = self.write(eight_gb_config(avail=10.0))
        self.assertEqual(again["env"]["STRATA_PREFILL_CPU_SHARE"], "0")
        self.assertEqual(again[fork_profile.AUTO_KEY]["env"]["STRATA_PREFILL_CPU_SHARE"], "0")

    def test_a_full_unmarked_profile_is_the_persons_and_is_kept_on_the_signed_engine(self):
        old = gguf_cfg()
        old["exe"] = "component:strata-q4-lite"                       # a signed-engine config with the profile's values set by hand
        old["env"] = dict(fork_profile.QWEN4_8GB_ENV)
        manual = dict(old["env"])
        self.assertEqual(set(manual), EXPECTED_ENV_KEYS)
        self.path.write_text(json.dumps(old), encoding="utf-8")        # no AUTO_KEY: none of them is setup's
        cfg = gguf_cfg()
        cfg["exe"] = "component:strata-q4-lite"                       # a signed-engine re-setup: no overlay this run
        again = self.write(cfg)
        self.assertEqual(again["env"], manual)
        self.assertNotIn(fork_profile.AUTO_KEY, again)

    def test_one_changed_value_in_an_unmarked_profile_is_kept_over_the_new_overlay(self):
        old = self.write(eight_gb_config(avail=31.0))
        old.pop(fork_profile.AUTO_KEY)
        old["env"]["STRATA_L2_PF_MIB"] = "32"                         # the one value the person changed
        manual = dict(old["env"])
        self.path.write_text(json.dumps(old), encoding="utf-8")
        again = self.write(eight_gb_config(avail=10.0))               # the overlay applies with its own 24 / 0 this run
        self.assertEqual(again["env"], manual)
        self.assertNotIn("STRATA_L2_PF_MIB", again[fork_profile.AUTO_KEY]["env"])       # not claimed as automatic for a later run
        self.assertNotIn("STRATA_PREFILL_CPU_SHARE", again[fork_profile.AUTO_KEY]["env"])

    def test_the_persons_values_survive(self):
        first = self.write(eight_gb_config(avail=31.0))
        self.assertNotIn("STRATA_DF2_MAX_DRAFTS", first["env"])
        first["env"]["STRATA_L2_PF_MIB"] = "32"                                       # edited by hand
        first["env"]["STRATA_DF2_MAX_DRAFTS"] = "4"                                   # opt-in added by hand
        first["env"]["STRATA_PREFILL_CPU_SHARE"] = "auto"
        first[fork_profile.AUTO_KEY]["env"]["STRATA_PREFILL_CPU_SHARE"] = "0"         # ... over a value setup had written as 0
        first["args"][first["args"].index("--prefill") + 1] = "4096"
        self.path.write_text(json.dumps(first), encoding="utf-8")
        again = self.write(eight_gb_config(avail=10.0))
        self.assertEqual(again["env"]["STRATA_L2_PF_MIB"], "32")
        self.assertEqual(again["env"]["STRATA_DF2_MAX_DRAFTS"], "4")
        self.assertEqual(again["env"]["STRATA_PREFILL_CPU_SHARE"], "auto")
        self.assertEqual(flag(again["args"], "--prefill"), "4096")
        self.assertNotIn("STRATA_L2_PF_MIB", again[fork_profile.AUTO_KEY]["env"])     # the person's value, not this run's 24
        self.assertNotIn("STRATA_DF2_MAX_DRAFTS", again[fork_profile.AUTO_KEY]["env"])
        self.assertNotIn("STRATA_PREFILL_CPU_SHARE", again[fork_profile.AUTO_KEY]["env"])

    def test_iq4_256k_flags_and_no_noop_df2_max_drafts(self):
        self.assertNotIn("STRATA_DF2_MAX_DRAFTS", fork_profile.QWEN4_8GB_ENV)
        flags = fork_profile.iq4_256k_flags(pool_cores=POOL)
        self.assertIn("--pool-cores", flags)
        self.assertEqual(flags[flags.index("--pool-cores") + 1], POOL)
        self.assertEqual(flags[flags.index("--spec") + 1], fork_profile.DFLASH2_SPEC)
        self.assertEqual(flags[flags.index("--max-context") + 1], str(fork_profile.QWEN4_8GB_CONTEXT))
        no_df2 = fork_profile.iq4_256k_flags(include_dflash2=False)
        self.assertNotIn("--draft", no_df2)
        self.assertNotIn("--pool-cores", no_df2)

    def test_a_hand_set_pool_cores_survives_a_run_again(self):
        first = self.write(eight_gb_config(avail=31.0))
        first["args"][first["args"].index("--pool-cores") + 1] = "0-3"               # edited by hand
        self.path.write_text(json.dumps(first), encoding="utf-8")
        again = self.write(eight_gb_config(avail=31.0))
        self.assertEqual(flag(again["args"], "--pool-cores"), "0-3")

    def test_moving_to_the_signed_engine_drops_the_automatic_settings_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = write_pack(Path(tmp) / fork_profile.DFLASH2_DEFAULT_PACK_NAME, hidden=2048, taps=QWEN4_TAPS)
            first = self.write(eight_gb_config(avail=31.0, pack=pack))
        self.assertEqual(first["drafting"], "dflash2")
        first["env"]["STRATA_L2_PF_MIB"] = "32"                                       # the person's own
        self.path.write_text(json.dumps(first), encoding="utf-8")
        cfg = gguf_cfg()
        cfg["exe"] = "component:strata-q4-lite"                                        # --use-upstream-prebuilt / the app: no overlay this time
        again = self.write(cfg)
        self.assertEqual(again.get("env"), {"STRATA_L2_PF_MIB": "32"})
        self.assertNotIn("dflash2", again)
        self.assertNotIn(fork_profile.AUTO_KEY, again)
        self.assertEqual(again["drafting"], "off")
        for name in ("--pool-cores", "--ple-inflight", "--ple-row-cache", "--pcie-frac", "--draft"):
            self.assertNotIn(name, again["args"], name)
        self.assertEqual(flag(again["args"], "--prefill"), "4096")
        self.assertEqual(flag(again["args"], "--vram-reserve-mib"), "512")

    def test_explicit_vram_reserve_wins_over_the_profile(self):
        with mock.patch.dict(setup.SHAPE_ENGINE, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            setup.write_setup_config(self.path, eight_gb_config(avail=31.0), None, setup.explicit_args(argparse.Namespace(vram_reserve_mib=1024)))
        self.assertEqual(flag(json.loads(self.path.read_text(encoding="utf-8"))["args"], "--vram-reserve-mib"), "1024")


class OtherModels(unittest.TestCase):
    """The reconcile hook runs on every model's re-setup: only the 8 GB profile's own env may be guessed away."""

    def test_a_hand_set_env_on_another_model_is_kept(self):
        old = {"model_name": "qwen3.8-flash-next-ud-iq3_s", "env": {"STRATA_L2_PF": "1"}}
        new = {"model_name": "qwen3.8-flash-next-ud-iq3_s", "env": {}}
        kept = setup.carry_over(old, new)
        self.assertEqual(new["env"], {"STRATA_L2_PF": "1"})
        self.assertIn("env STRATA_L2_PF", kept)


class UpdateLocalEngine(unittest.TestCase):
    """`setup.py --update` (update_install) for a model that starts the q4_lite engine compiled here."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "terminal"
        self.eng = self.home / fork_profile.ENGINE_DIR_NAME
        self.eng.mkdir(parents=True)
        self.exe = self.eng / shape_engine.exe_name("q4_lite")
        self.exe.write_text("", encoding="utf-8")
        self.cfg_path = self.home / "strata-qwen4-ud-iq4_xs.json"
        self.cfg_path.write_text(json.dumps({"exe": str(self.exe), "args": [], "model_name": qwen4_family.model_key("UD-IQ4_XS")}), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def stamp(self, **meta):
        (self.eng / "BUILD.json").write_text(json.dumps({"backend": "cuda", "source": "local", "shape": "q4_lite", **meta}), encoding="utf-8")

    def update(self, a, *, build_error=None, missing=()):
        calls = []

        def fake_build(shape, gpu, hip, cuda_tk=None, yes=False, *, install_tools=True):
            calls.append((shape, gpu.get("arch"), hip, yes))
            if build_error is not None:
                raise build_error
            self.stamp(version=setup.source_version(), src=setup.source_hash(setup.ENGINE_SOURCES))
            return self.eng
        out = io.StringIO()
        with mock.patch.object(setup, "home", return_value=self.home), mock.patch.object(setup, "pip_install"), \
                mock.patch.object(setup, "update_installed_engine") as upstream, mock.patch.object(setup, "upgrade_config", side_effect=lambda p, c: c), \
                mock.patch.object(setup, "refresh_shared_draft_vocab"), mock.patch.object(setup, "inkling_dflash2_for_config"), \
                mock.patch.object(setup.state_epoch, "status", return_value={"stale": False}), mock.patch.object(setup, "update_engine_gpu", return_value=dict(GPU_8GB)), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=list(missing)), mock.patch.object(setup, "build_shape_engine", side_effect=fake_build), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = setup.update_install([self.cfg_path], a)
        upstream.assert_called_once()
        return rc, calls, out.getvalue()

    def test_a_build_stamped_local_is_compiled_again(self):
        self.stamp(version="local")                     # what the first overlay wrote: no source hash
        rc, calls, out = self.update(ns(yes=False))
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [("q4_lite", 89, False, False)])
        self.assertIn("Strata is updated", out)

    def test_up_to_date_is_left_and_build_compiles_anyway(self):
        self.stamp(version=setup.source_version(), src=setup.source_hash(setup.ENGINE_SOURCES))
        rc, calls, out = self.update(ns(yes=False))
        self.assertEqual(calls, [])
        self.assertIn("up to date", out)
        rc, calls, out = self.update(ns(yes=False, build=True))
        self.assertEqual(len(calls), 1)
        self.assertIn("Strata is updated", out)

    def test_a_failed_or_impossible_compile_is_not_reported_as_updated(self):
        self.stamp(version="local")
        for kw in ({"build_error": RuntimeError("nvcc exited 1")}, {"build_error": SystemExit("nvcc stopped the build")},
                   {"missing": ["nvcc (NVIDIA CUDA toolkit)"]}):
            rc, _calls, out = self.update(ns(yes=False, build=True), **kw)
            self.assertNotIn("Strata is updated", out, kw)
            self.assertIn("not the engine named above", out, kw)
            self.assertIn("engine-q4_lite", out, kw)

    def test_upstream_prebuilt_on_update_says_the_engine_was_left(self):
        self.stamp(version="local")
        rc, calls, out = self.update(ns(yes=False, use_upstream_prebuilt=True))
        self.assertEqual(calls, [])
        self.assertNotIn("Strata is updated", out)
        self.assertIn("--use-upstream-prebuilt", out)

    def test_a_model_on_the_signed_component_is_not_touched(self):
        self.stamp(version="local")
        self.cfg_path.write_text(json.dumps({"exe": "component:strata-q4-lite", "args": []}), encoding="utf-8")
        rc, calls, out = self.update(ns(yes=False, build=True))
        self.assertEqual(calls, [])
        self.assertIn("Strata is updated", out)


class Qwen36AutoBuildAndOrigin(unittest.TestCase):
    """Qwen3.6 UD-Q4_K_XL automatic local builds, fallback guard, engine_origin, and --update rebuilds."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "terminal"
        self.home.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_engine_local_build_mode_for_qwen36_ud_q4_k_xl(self):
        mode = fork_profile.engine_local_build_mode
        self.assertEqual(mode(ns(), GPU_8GB, family="qwen36", build="UD-Q4_K_XL", platform_name="linux"), "auto")
        self.assertIsNone(mode(ns(), GPU_8GB, family="qwen36", build="UD-Q6_K_XL", platform_name="linux"))
        self.assertIsNone(mode(ns(), GPU_24GB, family="qwen36", build="UD-Q4_K_XL", platform_name="linux"))
        self.assertIsNone(mode(ns(), {**GPU_8GB, "uma": True}, family="qwen36", build="UD-Q4_K_XL", platform_name="linux"))
        self.assertIsNone(mode(ns(), GPU_8GB, family="qwen36", build="UD-Q4_K_XL", hip=True, platform_name="linux"))
        self.assertIsNone(mode(ns(use_upstream_prebuilt=True), GPU_8GB, family="qwen36", build="UD-Q4_K_XL", platform_name="linux"))
        self.assertIsNone(mode(ns(), GPU_8GB, family="qwen36", build="UD-Q4_K_XL", control=True, platform_name="linux"))
        self.assertIsNone(mode(ns(build=True), GPU_8GB, family="qwen36", build="UD-Q4_K_XL", control=True, platform_name="linux"))
        self.assertEqual(mode(ns(build=True), GPU_24GB, family="qwen36", build="UD-Q6_K_XL", platform_name="linux"), "explicit")

    def _fake_main_build(self, gpu, vision, yes, llama, toolkit=None, *, install_tools=True):
        eng = self.home / ("engine-cuda12" if toolkit == 12 else "engine")
        eng.mkdir(parents=True, exist_ok=True)
        (eng / setup.EXE).write_text("", encoding="utf-8")
        (eng / "BUILD.json").write_text(json.dumps({
            "source": "local", "version": setup.source_version(), "archs": [89], "vision": vision,
            "src": setup.source_hash(setup.ENGINE_SOURCES), "vision_src": None,
        }), encoding="utf-8")
        return eng

    def _fake_prebuilt(self, prebuilt, gpu, vision, **kw):
        eng = self.home / "engine"
        eng.mkdir(parents=True, exist_ok=True)
        (eng / setup.EXE).write_text("", encoding="utf-8")
        (eng / "BUILD.json").write_text(json.dumps({"source": "prebuilt", "version": "0.1.75.2"}), encoding="utf-8")
        return eng

    def test_engine_step_auto_compiles_and_reuses_qwen36_local_build(self):
        bmock = mock.Mock(side_effect=self._fake_main_build)
        pmock = mock.Mock(side_effect=self._fake_prebuilt)
        a = ns(family="qwen36", model="UD-Q4_K_XL", prebuilt=parsed_args("--family", "qwen36", "--model", "UD-Q4_K_XL").prebuilt)
        self.assertEqual(a.prebuilt, setup.PREBUILT_URL)                # the real default: the upstream URL, not None
        with mock.patch.dict(setup.SHAPE_ENGINE, {}, clear=True), mock.patch.dict(setup.FORK_ENGINE_TARGET, {"family": "qwen36", "model": "UD-Q4_K_XL"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "ROOT", self.home), mock.patch.object(setup, "home", return_value=self.home), \
                mock.patch.object(setup, "llama_override", return_value=Path("/tmp/llama")), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=[]), \
                mock.patch.object(setup, "stale_binary", return_value=False), \
                mock.patch.object(setup, "build_engine", bmock), mock.patch.object(setup, "get_prebuilt", pmock), \
                mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
            _llama, eng, meta, _libs, _gpu, _vis = setup.engine_step(a, GPU_8GB, False, False, 13, "none")
        bmock.assert_called_once()
        self.assertIs(bmock.call_args.kwargs.get("install_tools"), False)
        pmock.assert_not_called()
        self.assertEqual(fork_profile.engine_origin_for(eng / setup.EXE, meta), fork_profile.ENGINE_ORIGIN_FORK_LOCAL)
        # Second call reuses fresh build without needing build tools
        bmock.reset_mock()
        with mock.patch.dict(setup.SHAPE_ENGINE, {}, clear=True), mock.patch.dict(setup.FORK_ENGINE_TARGET, {"family": "qwen36", "model": "UD-Q4_K_XL"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "ROOT", self.home), mock.patch.object(setup, "home", return_value=self.home), \
                mock.patch.object(setup, "llama_override", return_value=Path("/tmp/llama")), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=["cmake"]), \
                mock.patch.object(setup, "stale_binary", return_value=False), \
                mock.patch.object(setup, "build_engine", bmock), mock.patch.object(setup, "get_prebuilt", pmock), \
                mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), contextlib.redirect_stdout(io.StringIO()) as out:
            setup.engine_step(a, GPU_8GB, False, False, 13, "none")
        bmock.assert_not_called()
        self.assertIn("built from this source", out.getvalue())

    def test_engine_step_qwen36_missing_tools_prompts_and_records_origin(self):
        bmock = mock.Mock(side_effect=self._fake_main_build)
        pmock = mock.Mock(side_effect=self._fake_prebuilt)
        a = ns(family="qwen36", model="UD-Q4_K_XL", yes=False, prebuilt=parsed_args("--family", "qwen36", "--model", "UD-Q4_K_XL").prebuilt)
        with mock.patch.dict(setup.SHAPE_ENGINE, {}, clear=True), mock.patch.dict(setup.FORK_ENGINE_TARGET, {"family": "qwen36", "model": "UD-Q4_K_XL"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "ROOT", self.home), mock.patch.object(setup, "home", return_value=self.home), \
                mock.patch.object(setup, "llama_override", return_value=Path("/tmp/llama")), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=["cmake", "nvcc (NVIDIA CUDA toolkit)"]), \
                mock.patch.object(setup, "fork_interactive", return_value=True), mock.patch.object(setup, "ask", return_value="3") as ask, \
                mock.patch.object(setup, "pip_cuda_libs"), mock.patch.object(setup, "prebuilt_vision", return_value="none"), \
                mock.patch.object(setup, "build_engine", bmock), mock.patch.object(setup, "get_prebuilt", pmock), \
                mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
            _llama, eng, meta, _libs, _gpu, _vis = setup.engine_step(a, GPU_8GB, False, False, 13, "none")
        ask.assert_called_once()
        bmock.assert_not_called()
        pmock.assert_called_once()
        self.assertEqual(fork_profile.engine_origin_for(eng / setup.EXE, meta), fork_profile.ENGINE_ORIGIN_UPSTREAM_PREBUILT)
        self.assertIn(fork_profile.ENGINE_ORIGIN_KEY, setup.SETUP_KEYS)

    def test_engine_step_explicit_prebuilt_skips_the_fork_build(self):
        """Only a --prebuilt the person passed (or STRATA_PREBUILT_URL) takes the ready-made engine; the default does not."""
        self.assertFalse(setup.prebuilt_explicit(setup.PREBUILT_URL))
        self.assertFalse(setup.prebuilt_explicit(setup.PREBUILT_URL.rstrip("/")))
        self.assertFalse(setup.prebuilt_explicit(None))
        mirror = str(self.home / "mirror")
        a = parsed_args("--family", "qwen36", "--model", "UD-Q4_K_XL", "--prebuilt", mirror)
        self.assertTrue(setup.prebuilt_explicit(a.prebuilt))
        bmock = mock.Mock(side_effect=self._fake_main_build)
        pmock = mock.Mock(side_effect=self._fake_prebuilt)
        with mock.patch.dict(setup.SHAPE_ENGINE, {}, clear=True), mock.patch.dict(setup.FORK_ENGINE_TARGET, {"family": "qwen36", "model": "UD-Q4_K_XL"}, clear=True), \
                mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "ROOT", self.home), mock.patch.object(setup, "home", return_value=self.home), \
                mock.patch.object(setup, "llama_override", return_value=Path("/tmp/llama")), \
                mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=[]), \
                mock.patch.object(setup, "pip_cuda_libs"), mock.patch.object(setup, "prebuilt_vision", return_value="none"), \
                mock.patch.object(setup, "build_engine", bmock), mock.patch.object(setup, "get_prebuilt", pmock), \
                mock.patch.object(setup, "cuda_lib_dirs", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
            setup.engine_step(a, GPU_8GB, False, False, 13, "none")
        bmock.assert_not_called()
        pmock.assert_called_once()
        self.assertEqual(pmock.call_args.args[0], mirror)

    def test_update_never_compiles_the_main_engine_a_second_time(self):
        """update_installed_engine (called first by update_install) already compiles engine/ when its source changed or with
        --build: fork_q4_lite_update only checks it, so `--update --build` does not compile engine/ twice."""
        eng = self.home / "engine"
        with mock.patch.object(setup, "ROOT", self.home), mock.patch.object(setup, "home", return_value=self.home):
            exe = self._fake_main_build(dict(GPU_8GB), "none", False, None, 13) / setup.EXE
        cfg_path = self.home / "strata-qwen36-ud-q4_k_xl.json"
        cfg_path.write_text(json.dumps({"exe": str(exe), "args": [], "model_name": "qwen3.6-35b-a3b-ud-q4_k_xl",
                                        fork_profile.ENGINE_ORIGIN_KEY: fork_profile.ENGINE_ORIGIN_FORK_LOCAL}), encoding="utf-8")
        bmock = mock.Mock(side_effect=self._fake_main_build)
        patches = lambda: (mock.patch.object(setup, "ROOT", self.home), mock.patch.object(setup, "home", return_value=self.home),  # noqa: E731
                           mock.patch.object(setup, "update_engine_gpu", return_value=dict(GPU_8GB)),
                           mock.patch.object(setup, "fork_q4_lite_missing_tools", return_value=[]),
                           mock.patch.object(setup, "stale_binary", return_value=False), mock.patch.object(setup, "build_engine", bmock))
        for build in (False, True):                                     # fresh: up to date, with or without --build
            out = io.StringIO()
            with contextlib.ExitStack() as st:
                for p in patches():
                    st.enter_context(p)
                st.enter_context(contextlib.redirect_stdout(out))
                self.assertEqual(setup.fork_q4_lite_update([cfg_path], ns(yes=False, build=build)), [])
            self.assertIn("up to date", out.getvalue())
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        (eng / "BUILD.json").write_text(json.dumps({**meta, "src": "stale-hash"}), encoding="utf-8")
        with contextlib.ExitStack() as st:                              # still stale (the compile above failed): said, not compiled again
            for p in patches():
                st.enter_context(p)
            st.enter_context(contextlib.redirect_stdout(io.StringIO()))
            problems = setup.fork_q4_lite_update([cfg_path], ns(yes=False))
        self.assertEqual(len(problems), 1)
        self.assertIn("older than this source", problems[0])
        bmock.assert_not_called()

class UpstreamFeedAndComponentNotices(unittest.TestCase):
    """`strata update --check` upstream feed notice and `engine_component` fork source-build note."""

    def test_upstream_feed_notice_for_fork_checkout(self):
        note = fork_profile.upstream_feed_notice(update_cmd.DEFAULT_FEED, is_windows=False)
        self.assertIsNotNone(note)
        self.assertIn("Niko1221/Strata", note)
        self.assertIn("./setup.sh --update", note)
        self.assertIn("strata components add-build", note)
        win_note = fork_profile.upstream_feed_notice(update_cmd.DEFAULT_FEED, is_windows=True)
        self.assertIn("UPDATE.bat", win_note)
        self.assertIsNone(fork_profile.upstream_feed_notice("https://example.invalid/feed.json", is_windows=False))

    def test_update_cmd_check_prints_upstream_feed_notice_in_human_mode(self):
        fake_report = {
            "feed": {"sequence": 1, "channel": "stable", "key_id": "k1", "trusted_by": "built-in"},
            "engine": {"installed": {"version": "0.1.75.2"}, "offered": {"version": "0.1.75.2"}, "status": "current", "download_bytes": 0},
            "control": {"installed": "0.1.75.2", "offered": None, "status": "current"},
            "app": {"status": "not-in-feed"},
        }
        a = argparse.Namespace(
            feed=None, components_dir=None, backend=None, wait=None, force=False, model_config=None,
            output="human", check=True, app=False, app_version=None, no_engine=False, want_engine=False,
            no_control=False, yes=False, stop_model=False, start_again=False, components_command=None,
        )
        out = io.StringIO()
        with mock.patch("strata_control.acquisition.require"), mock.patch("strata_control.signing.load_trusted_keys", return_value={}), \
                mock.patch("strata_control.signing.extra_keys_in_effect", return_value=False), \
                mock.patch("strata_control.updater.detect_hardware", return_value={}), \
                mock.patch("strata_control.updater.check", return_value=fake_report), \
                mock.patch.object(update_cmd, "_feed_source", return_value=update_cmd.DEFAULT_FEED), \
                contextlib.redirect_stdout(out):
            rc = update_cmd.run(a)
        self.assertEqual(rc, 0)
        self.assertIn("Niko1221/Strata", out.getvalue())
        self.assertIn("--update", out.getvalue())

    def test_engine_component_notices_mention_fork_source_build(self):
        self.assertTrue(fork_profile.is_fork_checkout())         # this test runs from a Strata8GB checkout
        wrong = engine_component.wrong_make_notice("hip", ("gfx1201",), "cuda")
        self.assertIn(engine_component.RELEASES_URL, wrong)
        self.assertIn("docs/FORK_INSTALL.md", wrong)
        self.assertIn("--build", wrong)
        missing = engine_component.EngineMissing("no engine", Path("/tmp/c"))
        self.assertIn("docs/FORK_INSTALL.md", str(missing))
        self.assertIn("strata components add-build", str(missing))

    def test_engine_component_notices_skip_source_build_outside_a_fork_checkout(self):
        """An app or release install (no Strata8GB checkout) is never told to run setup.sh / START-HERE.bat."""
        with mock.patch.object(fork_profile, "is_fork_checkout", return_value=False):
            wrong = engine_component.wrong_make_notice("hip", ("gfx1201",), "cuda")
            missing = str(engine_component.EngineMissing("no engine", Path("/tmp/c")))
        for text in (wrong, missing):
            self.assertNotIn("--build", text)
            self.assertNotIn("setup.sh", text)
            self.assertNotIn(".bat", text)
            self.assertNotIn("docs/FORK_INSTALL.md", text)
        self.assertIn(engine_component.RELEASES_URL, wrong)
        self.assertIn("strata update", missing)

    def test_build_engine_stand_ins_with_the_old_signature_still_work(self):
        """build_engine passes install= to install_build_tools; the setup tests' (gpu, yes) stand-ins must accept it."""
        import inspect
        tools = Path(__file__).resolve().parent
        for name in ("test_setup_stale_stamp.py", "test_setup_choices.py"):
            src = (tools / name).read_text(encoding="utf-8")
            self.assertNotIn('"install_build_tools", lambda gpu, yes:', src, name)
        self.assertIn("install", inspect.signature(setup.install_build_tools).parameters)


class DynamicPoolCores(unittest.TestCase):
    def test_heterogeneous_intel_topology_matches_one_cpu_per_physical_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)] + [(c,) for c in range(12, 20)]       # 6 P-cores (SMT) + 8 E-cores
            for grp in groups:
                sibs = f"{grp[0]}-{grp[-1]}" if len(grp) > 1 else str(grp[0])
                for c in grp:
                    tdir = root / f"cpu{c}" / "topology"
                    tdir.mkdir(parents=True)
                    (tdir / "thread_siblings_list").write_text(sibs + "\n", encoding="utf-8")
            self.assertEqual(fork_profile.compute_pool_cores(sysfs_root=root, cpuinfo_path=root / "none"), POOL)

    def test_no_topology_means_no_guess(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            # A Windows laptop (no sysfs, no /proc/cpuinfo): 6 P-cores with SMT + 8 E-cores = 14 cores / 20 threads.
            self.assertEqual(fork_profile.compute_pool_cores(sysfs_root=missing, cpuinfo_path=missing, cpu_count_logical=20, cpu_count_physical=14), "")
            self.assertEqual(fork_profile.compute_pool_cores(sysfs_root=missing, cpuinfo_path=missing, cpu_count_logical=16, cpu_count_physical=8), "")
            self.assertEqual(fork_profile.compute_pool_cores(sysfs_root=missing, cpuinfo_path=missing, cpu_count_logical=4, cpu_count_physical=4), "")


class ForkSetupOverlayIsolation(unittest.TestCase):
    """`terminal/strata_control/fork_setup_overlay.py` stays stdlib-only and handles setup.py fork orchestration."""

    def test_fork_setup_overlay_imports_only_stdlib_at_load_time(self):
        import ast
        path = ROOT / "strata_control" / "fork_setup_overlay.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        stdlib = sys.stdlib_module_names | {"__future__"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], stdlib, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], stdlib, node.module)

    def test_setup_py_delegates_extracted_fork_helpers_to_fork_setup_overlay(self):
        import inspect
        from strata_control import fork_setup_overlay
        extracted = (
            "fork_q4_lite_dir",
            "fork_q4_lite_fresh",
            "fork_q4_lite_missing_tools",
            "fork_q4_lite_planned",
            "fork_q4_lite_running",
            "fork_q4_lite_context",
            "fork_q4_lite_try_build",
            "fork_interactive",
            "fork_fallback_guard",
            "fork_engine_fresh",
            "fork_engine_try_build",
            "fork_q4_lite_engine",
            "fork_q4_lite_update",
        )
        for name in extracted:
            self.assertTrue(hasattr(fork_setup_overlay, name), name)
            src = inspect.getsource(getattr(setup, name))
            self.assertIn(f"fork_setup_overlay.{name}(", src, name)
        self.assertIn("fork_setup_overlay.fork_engine_step_select(", inspect.getsource(setup.engine_step))


if __name__ == "__main__":
    unittest.main()
