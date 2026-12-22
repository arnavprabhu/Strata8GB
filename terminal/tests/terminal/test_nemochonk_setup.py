"""setup.py for NemoChonk-Nano-95B-A7B: the family table (the two packs offered, the community files known), the menu gate, the run config the installer writes for a community GGUF and for
our packs on 8 GB / 24 GB / 96 GB machines (strata_control/nemochonk_fit.py), and `choices_from_config` reading them back.  PR #10138's tests of the same names pass here too."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import unittest
from sparse_sized import sparse_sized
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as strata_setup
from strata_control import nemochonk_family as F
from strata_control import shape_engine


@contextlib.contextmanager
def unreleased_sources():
    """The shipped sources file says released:true in 0.2.35; the tests about the unreleased state (no source, no menu entry) use a file that says false."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "nemochonk-sources-unreleased.json"
        p.write_text(json.dumps({"released": False, "sources": []}), encoding="utf-8")
        with mock.patch.object(F, "SOURCES_FILE", p):
            yield


def ns(**kw):
    base = dict(yes=True, build=False, model=None, gguf_dir=None, models_dir=None, backend=None, context=None, vision=None, kv=None, tier=None, mtp=None, effort=None, parallel=None,
                rope_scaling=None, rope_scale=None, resident_budget_gib=None, low_ram=None, vram_budget_gib=None, cpu_coexec=None, host=None, api_key=None, browser=None, gpu=None, gpus=None,
                custom_label=None, data_dir=None, port=None, family=None)
    base.update(kw)
    return argparse.Namespace(**base)


class Table(unittest.TestCase):
    def test_the_two_builds_are_offered_and_the_community_files_are_known(self):
        fam = strata_setup.NEMOCHONK_FAMILIES[F.FAMILY]
        self.assertEqual(list(fam["models"]), ["Ultra", "Compact"])
        sizes = strata_setup.sizes_of_family(fam)
        for name in ("Ultra", "Compact", "BF16-MXFP4", "Q4_K_M"):
            self.assertIn(name, sizes)
        self.assertTrue(fam["nemochonk"])
        self.assertEqual(fam["tag"], F.TAG)

    def test_the_family_is_in_every_table_setup_merges(self):
        self.assertIn(F.FAMILY, strata_setup.NEMOCHONK_FAMILIES)
        for text in ("**LING32_FAMILIES, **NEMOCHONK_FAMILIES, **QWEN4_FAMILIES",):
            self.assertIn(text, (ROOT / "setup.py").read_text(encoding="utf-8"))

    def test_the_menu_gate_follows_the_release_switch(self):
        with unreleased_sources(), mock.patch.dict("os.environ", {}, clear=False) as env:
            env.pop(F.SHOW_ENV, None)
            env.pop(F.SOURCE_ENV, None)
            self.assertFalse(strata_setup.nemochonk_offered(ns(gguf_dir=None, models_dir=tempfile.gettempdir() + "/nowhere-nc")))
            env[F.SHOW_ENV] = "1"
            self.assertTrue(strata_setup.nemochonk_offered(ns()))
            self.assertTrue(strata_setup.nemochonk_offered(ns(), hip=True, gpu={"name": "x"}))      # PR #10138's keyword arguments are accepted

    def test_cards_for_the_plan(self):
        cards, unified, mac = strata_setup.nemochonk_cards({"index": 0, "name": "x", "vram_gb": 24.0}, [])
        self.assertEqual((len(cards), unified, mac), (1, False, False))
        self.assertEqual(strata_setup.nemochonk_cards({"unified_gb": 64.0, "uma": True}, [])[1:], (True, True))
        self.assertEqual(strata_setup.nemochonk_cards({"uma": True, "vram_gb": 64.0}, [])[1:], (True, False))

    def test_kv_words(self):
        self.assertEqual(strata_setup.nemochonk_kv(ns(kv="q8_0")), "q8_0")
        self.assertEqual(strata_setup.nemochonk_kv(ns(kv="int8")), F.DEFAULT_KV)
        self.assertEqual(strata_setup.nemochonk_kv(ns()), F.DEFAULT_KV)


class ChoicesFromConfig(unittest.TestCase):
    def read(self, name: str, cfg: dict) -> dict:
        with tempfile.TemporaryDirectory(prefix="strata-nemo-cfg-") as td:
            p = Path(td) / name
            p.write_text(json.dumps(cfg), encoding="utf-8")
            return strata_setup.choices_from_config(p)

    def test_a_pack_config(self):
        pack = "C:/m/" + F.MODEL_FILES["Compact"]
        ch = self.read("strata-nemochonk-compact.json", {"arch": "nemochonk", "args": ["--model", pack, "--ctx", "65536", "--mtp", "1", "--mtp-dir", "C:/m/" + F.DMTP5_FILE],
                                                            F.DMTP5_CONFIG_KEY: "C:/m/" + F.DMTP5_FILE, F.VISION_CONFIG_KEY: "C:/m/v", "port": 8080})
        self.assertEqual((ch["family"], ch["model"], ch["context"], ch["mtp"], ch["vision"]), (F.FAMILY, "Compact", 65536, "on", "yes"))
        off = self.read("strata-nemochonk-ultra.json", {"arch": "nemochonk", "args": ["--model", "C:/m/x", "--ctx", "8192"], "port": 8080})
        self.assertEqual((off["model"], off["mtp"], off["vision"]), ("Ultra", "off", "none"))

    def test_a_community_gguf_config(self):
        ch = self.read("strata-nemochonk-q4_k_m.json", {"arch": "nemochonk", "args": ["--model", "/models/NemoChonk-Q4_K_M.gguf", "--ctx", "16384"], "port": 8080})
        self.assertEqual((ch["family"], ch["model"], ch["context"]), (F.FAMILY, "Q4_K_M", 16384))


class Install(unittest.TestCase):
    """install_nemochonk with the engine and the network stubbed: what it writes."""

    def run_install(self, a, gpu, ram, home_dir, cuda=13):
        engine_dir = home_dir / "engine-nemochonk"
        engine_dir.mkdir(exist_ok=True)
        exe = engine_dir / shape_engine.exe_name(shape_engine.NEMOCHONK_SHAPE)
        exe.write_bytes(b"stub")
        with mock.patch.object(strata_setup, "home", return_value=home_dir), \
                mock.patch.object(strata_setup, "pip_install"), \
                mock.patch.object(strata_setup, "engine_step", return_value=(None, engine_dir, {"version": "1", "component": "strata-nemochonk"}, [], gpu, "none")), \
                mock.patch.object(strata_setup, "engine_exe", return_value=str(exe)), \
                mock.patch.object(strata_setup, "data_folder_for", return_value=(home_dir / "data", False)), \
                mock.patch.object(strata_setup, "free_gb", return_value=900.0), \
                mock.patch.object(strata_setup, "hy4_pc", return_value=(gpu.get("vram_gb"), ram, False)), \
                mock.patch("builtins.input", side_effect=AssertionError("input() must not be called with --yes")):
            return strata_setup.install_nemochonk(a, F.FAMILY, gpu, False, [], cuda, [], 8080, ram, None)

    def test_a_community_gguf_with_yes_writes_the_tagged_config(self):
        nv = {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": "86"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            gguf = home_dir / "NemoChonk-Nano-95B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            a = ns(gguf_dir=str(gguf), models_dir=str(home_dir / "models"))
            self.assertEqual(self.run_install(a, nv, 64.0, home_dir), 0)
            written = home_dir / "strata-nemochonk-q4_k_m.json"
            self.assertTrue(written.is_file())
            cfg = json.loads(written.read_text(encoding="utf-8"))
            self.assertEqual((cfg["arch"], cfg["exe"].endswith("strata-nemochonk") or cfg["exe"].endswith("strata-nemochonk.exe")), ("nemochonk", True))
            self.assertEqual(cfg["args"][:2], ["--model", str(gguf)])
            self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
            ch = strata_setup.choices_from_config(written)
            self.assertEqual((ch["family"], ch["model"]), (F.FAMILY, "Q4_K_M"))

    def test_nothing_to_install_without_a_source_stops_plainly(self):
        nv = {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": "86"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=32768)
            with unreleased_sources(), mock.patch.dict("os.environ", {}, clear=False) as env:
                env.pop(F.SOURCE_ENV, None)
                with self.assertRaises(SystemExit):
                    self.run_install(a, nv, 64.0, home_dir)

    def test_our_pack_files_in_the_folder_are_used_and_the_config_follows_the_plan(self):
        for vram, ram, tier in ((8.0, 32.0, "C"), (24.0, 64.0, "B"), (96.0, 128.0, "A")):
            nv = {"index": 0, "name": f"{vram:g} GB card", "vram_gb": vram, "arch": "86"}
            with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                with open(folder / F.MODEL_FILES["Compact"], "wb") as f:
                    sparse_sized(f, F.FILES[F.MODEL_FILES["Compact"]][0])
                for n in (F.DMTP5_FILE, F.VISION_FILE):
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True):
                    self.assertEqual(self.run_install(a, nv, ram, home_dir), 0, (vram, ram))
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                args = cfg["args"]
                self.assertEqual(args[args.index("--ctx") + 1], "65536")
                self.assertEqual(cfg["nemochonk_plan"]["tier_mode"], tier, (vram, ram))
                self.assertEqual(cfg["model_name"], "nemochonk-compact")
                self.assertNotIn("--dmtp5", args)                                   # drafting is opt-in: no shard flag (F.DEFAULT_DMTP5 is False)
                self.assertNotIn("--mtp", args)
                self.assertEqual(args[args.index("--vision") + 1], str(folder / F.VISION_FILE))        # ncx's flags: --vision PACK --vision-mode cpu|gpu
                self.assertEqual(args[args.index("--vision-mode") + 1], "gpu" if vram >= 24.0 else "cpu", vram)
                self.assertNotIn("--mmproj", args)
                self.assertEqual(cfg[F.VISION_DEVICE_KEY], "gpu" if vram >= 24.0 else "cpu", vram)          # the owner rule: under 24 GB pictures are read on the processor
                self.assertEqual(cfg[F.VISION_RAM_KEY], 0.0 if vram >= 24.0 else 1.62, vram)
                self.assertEqual(cfg[F.VISION_CONFIG_KEY], str(folder / F.VISION_FILE))
                self.assertTrue(cfg["tokenizer"].endswith(F.SERVE_TOKENIZER_DIR))          # serve converts into its own folder, not into the download folder tokenizer/
                for bad in ("--tier", "--max-running", "--kv-host", "--ep", "--tokenizer", "--max-context", "--promote", "--elastic", "--gpus", "--kv"):
                    self.assertNotIn(bad, args)


    def test_drafting_is_fetched_and_written_only_when_asked_for(self):
        nv = {"index": 0, "name": "24 GB card", "vram_gb": 24.0, "arch": "86"}
        for mtp, want in ((None, False), ("off", False), ("on", True)):
            with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                for n in (F.MODEL_FILES["Compact"], F.VISION_FILE) + ((F.DMTP5_FILE,) if want else ()):          # the shard is on the disk only for the opt-in run: nothing is downloaded otherwise
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, mtp=mtp)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True),                         mock.patch.object(strata_setup, "download", side_effect=AssertionError("the DMTP5 shard must not be downloaded unless drafting is on")):
                    self.assertEqual(self.run_install(a, nv, 64.0, home_dir), 0, mtp)
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertEqual("--dmtp5" in cfg["args"], want, mtp)
                self.assertNotIn("--mtp", cfg["args"])
                self.assertEqual(F.DMTP5_CONFIG_KEY in cfg, want, mtp)

    def test_engine_origin_defaults_to_upstream_prebuilt_and_leaves_ncx_switches_off(self):
        nv = {"index": 0, "name": "RTX 4070 Laptop", "vram_gb": 8.0, "arch": "89"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-origin-") as td:
            home_dir = Path(td)
            gguf = home_dir / "NemoChonk-Nano-95B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            a = ns(gguf_dir=str(gguf), models_dir=str(home_dir / "models"), build=False)
            self.assertEqual(self.run_install(a, nv, 30.0, home_dir), 0)
            cfg = json.loads((home_dir / "strata-nemochonk-q4_k_m.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg.get("engine_origin"), "upstream_prebuilt")
            env = cfg.get("env") or {}
            for sw in ("NCX_PP_COMPACT", "NCX_PP_GRPCAP", "NCX_PP_ALIAS", "NCX_NSTAGE", "NCX_SSD_PAR", "NCX_SSD_NOSORT"):
                self.assertNotIn(sw, env)

    def test_opt_in_build_compiles_engine_nemochonk_and_records_fork_local(self):
        from strata_control import fork_profile
        nv = {"index": 0, "name": "RTX 4070 Laptop", "vram_gb": 8.0, "arch": 89, "archs": [89]}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-build-") as td:
            home_dir = Path(td)
            src_root = home_dir / "engine"
            (src_root / "src" / "nemochonk").mkdir(parents=True)
            (src_root / "src" / "nemochonk" / "CMakeLists.txt").write_text("# stub\n", encoding="utf-8")
            (src_root / "CMakeLists.txt").write_text("project(strata VERSION 0.1.85 LANGUAGES CXX)\n", encoding="utf-8")
            gguf = home_dir / "NemoChonk-Nano-95B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            target_exe = fork_profile.NEMOCHONK_TARGET + (".exe" if strata_setup.WIN else "")
            cmds = []

            def fake_run(cmd, *args, **kwargs):
                cmds.append(list(cmd))
                if "--build" in cmd:
                    bdir = Path(cmd[cmd.index("--build") + 1])
                    bdir.mkdir(parents=True, exist_ok=True)
                    (bdir / target_exe).write_bytes(b"ncx-binary")

            a = ns(gguf_dir=str(gguf), models_dir=str(home_dir / "models"), build=True)
            with mock.patch.object(strata_setup, "home", return_value=home_dir), \
                    mock.patch.object(strata_setup, "engine_src", return_value=src_root), \
                    mock.patch.object(strata_setup, "source_version", return_value="0.1.85"), \
                    mock.patch.object(strata_setup, "fork_nemochonk_source_hash", return_value="abcdef0123456789"), \
                    mock.patch.object(strata_setup, "shape_engine_cuda_defs", return_value=["-DCMAKE_CUDA_ARCHITECTURES=89"]), \
                    mock.patch.object(strata_setup, "cuda_lib_dirs", return_value=[]), \
                    mock.patch.object(strata_setup, "llama_cpp_if_here", return_value=None), \
                    mock.patch.object(strata_setup, "pip_install"), \
                    mock.patch.object(strata_setup, "run", side_effect=fake_run), \
                    mock.patch.object(strata_setup, "data_folder_for", return_value=(home_dir / "data", False)), \
                    mock.patch.object(strata_setup, "free_gb", return_value=900.0), \
                    mock.patch.object(strata_setup, "hy4_pc", return_value=(8.0, 30.0, False)), \
                    mock.patch("shutil.which", side_effect=lambda x: f"/usr/bin/{x}" if x in ("cmake", "ninja") else None), \
                    mock.patch("builtins.input", side_effect=AssertionError("input() must not be called with --yes")):
                self.assertEqual(strata_setup.install_nemochonk(a, F.FAMILY, nv, False, [], 13, [], 8080, 30.0, None), 0)

            eng_dir = home_dir / "engine-nemochonk"
            exe = eng_dir / F.EXE
            self.assertTrue(exe.is_file())
            meta = json.loads((eng_dir / "BUILD.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["source"], "local")
            self.assertEqual(meta["shape"], "nemochonk")
            self.assertEqual(meta["backend"], "cuda")
            self.assertEqual(meta["target"], "ncx")
            self.assertEqual(meta["src"], "abcdef0123456789")
            self.assertEqual(meta["version"], "0.1.85")
            cfg = json.loads((home_dir / "strata-nemochonk-q4_k_m.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["exe"], str(exe))
            self.assertEqual(cfg["engine_origin"], "fork_local")
            self.assertTrue(any("--target" in c and "ncx" in c for c in cmds))

    def test_nemochonk_local_build_mode_skips_hip_and_sycl(self):
        from strata_control import fork_profile
        self.assertEqual(fork_profile.nemochonk_local_build_mode(ns(build=True), backend="cuda"), "explicit")
        self.assertIsNone(fork_profile.nemochonk_local_build_mode(ns(build=False), backend="cuda"))
        self.assertIsNone(fork_profile.nemochonk_local_build_mode(ns(build=True), backend="hip"))
        self.assertIsNone(fork_profile.nemochonk_local_build_mode(ns(build=True), backend="sycl"))
        self.assertIsNone(fork_profile.nemochonk_local_build_mode(ns(build=True), backend="cuda", control=True))

    def test_update_skips_when_unused_and_rebuilds_when_stale_without_installing_tools(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-upd-") as td:
            home_dir = Path(td)
            eng_dir = home_dir / "engine-nemochonk"
            eng_dir.mkdir()
            exe = eng_dir / F.EXE
            exe.write_bytes(b"old-bin")
            (eng_dir / "BUILD.json").write_text(json.dumps({
                "version": "0.1.85", "backend": "cuda", "source": "local",
                "shape": "nemochonk", "entrypoint": F.EXE, "src": "oldhash",
            }), encoding="utf-8")

            # 1. Config pointing to upstream component -> skips rebuild entirely
            upstream_cfg = home_dir / "strata-nemochonk-compact.json"
            upstream_cfg.write_text(json.dumps({"exe": "component:strata-nemochonk"}), encoding="utf-8")
            with mock.patch.object(strata_setup, "home", return_value=home_dir), \
                    mock.patch.object(strata_setup, "fork_nemochonk_try_build") as try_build:
                self.assertEqual(strata_setup.fork_nemochonk_update([upstream_cfg], ns(build=False)), [])
                try_build.assert_not_called()

            # 2. Config pointing to engine-nemochonk/ with stale source hash -> rebuilds with install_tools=False
            local_cfg = home_dir / "strata-nemochonk-compact.json"
            local_cfg.write_text(json.dumps({"exe": str(exe)}), encoding="utf-8")
            with mock.patch.object(strata_setup, "home", return_value=home_dir), \
                    mock.patch.object(strata_setup, "fork_nemochonk_source_hash", return_value="newhash"), \
                    mock.patch.object(strata_setup, "source_version", return_value="0.1.85"), \
                    mock.patch.object(strata_setup, "update_engine_gpu", return_value={"name": "RTX 4070", "arch": 89}), \
                    mock.patch.object(strata_setup, "fork_q4_lite_missing_tools", return_value=[]), \
                    mock.patch.object(strata_setup, "fork_nemochonk_try_build", return_value=(eng_dir, "")) as try_build:
                self.assertEqual(strata_setup.fork_nemochonk_update([local_cfg], ns(build=False)), [])
                try_build.assert_called_once()
                self.assertFalse(try_build.call_args.kwargs.get("install_tools", True))

            # 3. Missing build tools during --update -> reports problem without calling build
            with mock.patch.object(strata_setup, "home", return_value=home_dir), \
                    mock.patch.object(strata_setup, "fork_nemochonk_source_hash", return_value="newhash"), \
                    mock.patch.object(strata_setup, "source_version", return_value="0.1.85"), \
                    mock.patch.object(strata_setup, "update_engine_gpu", return_value={"name": "RTX 4070", "arch": 89}), \
                    mock.patch.object(strata_setup, "fork_q4_lite_missing_tools", return_value=["cmake"]), \
                    mock.patch.object(strata_setup, "fork_nemochonk_try_build") as try_build:
                probs = strata_setup.fork_nemochonk_update([local_cfg], ns(build=False))
                self.assertEqual(len(probs), 1)
                self.assertIn("cmake", probs[0])
                try_build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
