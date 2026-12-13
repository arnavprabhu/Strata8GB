"""Tests for tools/exp_runner.py: the launch through terminal/serve/server.py, the telemetry sources, the coverage rules.

    python -m unittest tools.test_exp_runner

The live lifecycle test starts the real server.py with a stand-in engine (a Python script that speaks the engine's
line protocol); it needs Linux (/proc) and runs without a GPU, a model or the network.
"""
from __future__ import annotations

import http.server
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import exp_runner as ER  # noqa: E402

LINUX = sys.platform.startswith("linux")
GOOD_TEL = {"peak_vram_mib": 7642.0, "peak_rss_gib": 23.13, "expert_slots": 2028, "vram_samples_in_request": 12}


def good_probes(needles=True):
    p = {
        "decode": [{"name": f"decode_{i}", "completion_tokens": 64, "decode_tok_s": 109.5} for i in (1, 2, 3)],
        "prefill": [{"name": f"prefill_{n}", "target_tokens": n, "prompt_tokens": n + 12, "prefill_tok_s": 2100.0}
                    for n in ER.REQUIRED_PREFILL_LENGTHS],
        "needles": [],
    }
    if needles:
        p["needles"] = [{"depth_pct": 50, "prompt_tokens": 205600, "found": True, "word": "a-b-1"},
                        {"depth_pct": 94, "prompt_tokens": 205600, "found": True, "word": "c-d-2"}]
    return p


def count(text: str) -> int:
    """The mock server's tokenizer: one token per three characters."""
    return max(1, len(text) // 3)


class _MockServer:
    """GET /metrics (the server's real shape: "engine", "hardware", "history"), POST /v1/chat/completions and
    /v1/messages/count_tokens."""

    def __init__(self, metrics_payload: dict, fail_needle: bool = False, needle_tokens: int | None = None):
        self.metrics_payload = metrics_payload
        self.fail_needle = fail_needle
        self.needle_tokens = needle_tokens
        self.server = None

    def __enter__(self):
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def reply(self, obj, code=200):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/metrics":
                    self.reply(parent.metrics_payload)
                else:
                    self.reply({}, 404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                content = req["messages"][0]["content"]
                if self.path == "/v1/messages/count_tokens":
                    self.reply({"input_tokens": count(content)})
                    return
                if self.path != "/v1/chat/completions":
                    self.reply({}, 404)
                    return
                m = re.search(r"secret code word for this text is:\s*([a-z0-9-]+)\.", content)
                ptok = count(content)
                if m:
                    reply = "wrong-word" if parent.fail_needle else m.group(1)
                    if parent.needle_tokens is not None:
                        ptok = parent.needle_tokens
                else:
                    reply = "ok"
                self.reply({
                    "choices": [{"message": {"content": reply}}],
                    "usage": {"prompt_tokens": ptok, "completion_tokens": 32},
                    "timings": {"prompt_per_second": 2100.0, "predicted_per_second": 109.5},
                })

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, exc_type, exc, tb):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


METRICS = {
    "engine": {"expert_slots": 2028, "experts": 10240, "expert_cache_mib": 3297, "max_context": 262144, "version": "0.1.75.2"},
    "hardware": {"gpu_mem_used": int(7500 * ER.MIB), "gpu_mem_total": int(8188 * ER.MIB), "ram_used": int(3 * ER.GIB)},
    "history": {"gpu_mem_used": [int(7400 * ER.MIB), int(7642 * ER.MIB), int(7500 * ER.MIB)]},
}


class LaunchProfile(unittest.TestCase):
    """Finding 1: the runner never starts the engine itself (`strata serve --model --host` is not a command the engine
    has); it starts terminal/serve/server.py with a run config, and the server starts `<exe> --serve <args>`."""

    BASE = {
        "exe": "component:strata-q4-lite",
        "args": ["--pack", "/p/pack", "--native", "/p/trunk.gguf", "--native-dense-gguf", "/p/trunk.gguf", "--ple-gguf", "/p/ple.gguf",
                 "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", "int8", "--spec", "2",
                 "--max-context", "131072", "--kv-resident", "16384", "--mtp", "/p/mtp-rt", "--spec-min-p", "0.5"],
        "args_written": ["--pack", "/p/pack"], "user_args": ["--prefill", "2048"],
        "cwd": "/somewhere", "tokenizer": "/p/pack/tokenizer", "model_name": "qwen4-35b-a3b-ud-iq4_xs", "arch": "qwen4exp_q4_lite",
        "drafting": "off", "qwen4_mtp": "/p/mtp-rt", "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 3, "env": {"MY_OWN": "1"},
        "port": 8080, "gpu": 0,
    }

    def test_overlay_replaces_flags_and_keeps_one_value_each(self):
        out = ER.overlay_args(["--a", "1", "--b", "x", "y", "--c"], ["--b", "z", "--d", "4"], drop=("--c",))
        self.assertEqual(out, ["--a", "1", "--b", "z", "--d", "4"])
        self.assertEqual(ER.arg_groups(["--serve", "--pack", "/p", "--x"]), [["--serve"], ["--pack", "/p"], ["--x"]])

    def test_profile_args(self):
        a = ER.profile_args("0,1,2", "/d/pack", ["--prefill", "4096"])
        v = ER.last_values(a)
        self.assertEqual(v["--pool-cores"], ["0,1,2"])
        self.assertEqual(v["--draft-model"], ["/d/pack"])
        self.assertEqual(v["--prefill"], ["4096"])
        self.assertEqual(v["--max-context"], ["262144"])
        self.assertEqual(v["--kv-resident"], ["16384"])
        no_draft = ER.last_values(ER.profile_args())
        for flag in ("--draft", "--draft-tap", "--draft-conf", "--draft-model"):
            self.assertNotIn(flag, no_draft)

    def test_launch_config(self):
        cfg = ER.build_launch_config(self.BASE, exe="engine/build/q4lite-sm89-check/strata", draft_model="/d/pack",
                                     port=8123, log_path="/tmp/run/engine.log")
        v = ER.last_values(cfg["args"])
        self.assertEqual(v["--pack"], ["/p/pack"])                     # the model files of the config stay
        self.assertEqual(v["--vram-reserve-mib"], ["64"])              # the profile wins over the config's own values
        self.assertEqual(v["--max-context"], ["262144"])
        self.assertEqual(v["--spec"], ["6"])
        self.assertNotIn("--mtp", v)                                   # DFlash2 alone
        self.assertNotIn("--spec-min-p", v)
        self.assertEqual(cfg["args"].count("--max-context"), 1)
        self.assertEqual(cfg["user_args"], ER.profile_args(draft_model="/d/pack"))
        self.assertEqual(cfg["args_written"], cfg["args"])
        self.assertEqual(cfg["drafting"], "manual")
        for k in ER.MTP_CONFIG_KEYS:
            self.assertNotIn(k, cfg)
        self.assertEqual(cfg["env"]["MY_OWN"], "1")
        self.assertEqual(cfg["env"]["STRATA_DF2_GEMM_TC"], "1")
        self.assertNotIn("STRATA_DF2_MAX_DRAFTS", cfg["env"])
        self.assertTrue(Path(cfg["exe"]).is_absolute())
        self.assertEqual((cfg["port"], cfg["host"], cfg["log"], cfg["open_browser"]), (8123, "127.0.0.1", "/tmp/run/engine.log", False))
        self.assertEqual(self.BASE["args_written"], ["--pack", "/p/pack"])   # the person's config is not changed
        with self.assertRaises(ValueError):
            ER.build_launch_config({"exe": "x"})

    def test_profile_constants_match_fork_profile(self):
        sys.path.insert(0, str(ROOT / "terminal"))
        from strata_control import fork_profile
        self.assertEqual(ER.IQ4_256K_ENV, fork_profile.QWEN4_8GB_ENV)
        self.assertEqual(ER.IQ4_256K_FLAGS, fork_profile.iq4_256k_flags(pool_cores=ER.DEFAULT_POOL_CORES))
        self.assertNotIn("STRATA_DF2_MAX_DRAFTS", ER.IQ4_256K_ENV)

    def test_server_command_uses_flags_server_py_has(self):
        cmd = ER.build_server_command("/usr/bin/python3", "/r/run-config.json", "127.0.0.1", 8123, "/r/ready.json")
        self.assertEqual(cmd[1], str(ER.SERVER_SCRIPT))
        self.assertTrue(ER.SERVER_SCRIPT.is_file())
        self.assertNotIn("serve", cmd[2:])                              # no `strata serve ...` subcommand
        self.assertNotIn("--model", cmd)
        src = ER.SERVER_SCRIPT.read_text(encoding="utf-8")
        for flag in [c for c in cmd if c.startswith("--")]:
            self.assertIn(f'ap.add_argument("{flag}"', src, flag)
        self.assertEqual(cmd[cmd.index("--engine") + 1], "strata")
        self.assertIn('choices=["mock", "strata"]', src)

    def test_profile_survives_the_servers_own_argument_rules(self):
        """The arguments the real server builds for the engine (serve/server.py engine_args) carry the whole profile."""
        sys.path.insert(0, str(ROOT / "terminal"))
        try:
            from serve import server
        except Exception as e:  # noqa: BLE001 - the server's import needs the terminal's requirements
            self.skipTest(f"serve.server does not import here ({e})")
        with tempfile.TemporaryDirectory() as d:
            cfg = ER.build_launch_config(self.BASE, exe=str(Path(d, "strata")), draft_model=str(Path(d, "dflash2")),
                                         log_path=str(Path(d, "engine.log")))
            with mock.patch.dict(os.environ, {"STRATA_DATA_DIR": d}):
                args = server.engine_args(cfg, None, announce=False)
        self.assertEqual(ER.profile_mismatches(args, cfg["user_args"]), [], args)
        self.assertNotIn("--mtp", args)

    def test_profile_and_env_mismatches(self):
        want = ER.profile_args(draft_model="/d")
        argv = ["--serve", "--pack", "/p", *want]
        self.assertEqual(ER.profile_mismatches(argv, want), [])
        bad = ER.profile_mismatches(["--serve", *ER.overlay_args(want, ["--kv", "fp16"], drop=("--spec",))], want)
        self.assertIn("--kv is fp16, expected int8", bad)
        self.assertIn("--spec missing", bad)
        self.assertEqual(ER.env_mismatches({**ER.IQ4_256K_ENV}, ER.IQ4_256K_ENV), [])
        self.assertEqual(len(ER.env_mismatches({}, ER.IQ4_256K_ENV)), len(ER.IQ4_256K_ENV))


class Telemetry(unittest.TestCase):
    """Finding 2: the server reports "hardware" (not "hw"); RSS is the engine's VmHWM, never the system's RAM; GPU
    memory is sampled during the requests; a metric not observed fails."""

    def test_metrics_shape_is_the_servers(self):
        snap = ER.extract_metrics_snapshot(METRICS)
        self.assertEqual(snap["expert_slots"], 2028)
        self.assertAlmostEqual(snap["vram_used_mib"], 7500.0)
        self.assertAlmostEqual(snap["vram_history_peak_mib"], 7642.0)
        self.assertNotIn("ram_used_gib", snap)
        old = ER.extract_metrics_snapshot({"engine": {}, "hw": {"gpu_mem_used": int(7000 * ER.MIB)}})
        self.assertIsNone(old["vram_used_mib"])                         # "hw" is not a key the server writes

    def test_system_ram_is_never_the_rss(self):
        t = ER.TelemetryTracker(engine_pid=None, use_smi=False)
        with t.request():
            t.ingest_metrics(METRICS, t.in_request())
        t.sample_rss()
        snap = t.snapshot()
        self.assertIsNone(snap["peak_rss_gib"])
        self.assertAlmostEqual(snap["peak_vram_mib"], 7642.0)          # the history's transient peak, not the last reading
        res = ER.evaluate_gate("screen", snap, good_probes(False), ER.DEFAULT_BUDGET)
        self.assertFalse(res["passed"])
        self.assertTrue(any(f.startswith("peak_rss_gib not observed") for f in res["failures"]), res)

    @unittest.skipUnless(LINUX, "/proc")
    def test_rss_is_the_engine_vmhwm(self):
        t = ER.TelemetryTracker(engine_pid=os.getpid(), use_smi=False)
        t.sample_rss()
        want = ER.parse_proc_vmhwm_gib(Path("/proc/self/status").read_text())
        self.assertIsNotNone(t.snapshot()["peak_rss_gib"])
        self.assertAlmostEqual(t.snapshot()["peak_rss_gib"], want, places=2)
        self.assertIn(str(os.getpid()), t.snapshot()["rss_source"])

    def test_parse_proc_vmhwm_gib(self):
        status = "Name:\tstrata\nVmPeak:\t25000000 kB\nVmHWM:\t24253562 kB\nVmRSS:\t24000000 kB\n"
        self.assertAlmostEqual(ER.parse_proc_vmhwm_gib(status), 24253562 / ER.MIB, places=5)
        self.assertIsNone(ER.parse_proc_vmhwm_gib("Name:\tx\n"))

    def test_gpu_sampler_keeps_transient_peaks_inside_requests(self):
        busy = {"on": False}
        g = ER.GpuSampler(0, 250, lambda: busy["on"])
        for mib, on in ((7300, False), (7400, True), (7801, True), (7450, True), (7350, False)):
            busy["on"] = on
            g.ingest(float(mib), g.in_request())
        s = g.snapshot()
        self.assertEqual((s["samples"], s["samples_in_request"]), (5, 3))
        self.assertEqual(s["peak_in_request_mib"], 7801.0)
        t = ER.TelemetryTracker(use_smi=False)
        t.gpu = g
        snap = t.snapshot()
        self.assertEqual(snap["peak_vram_mib"], 7801.0)
        self.assertEqual(snap["vram_samples_in_request"], 3)
        res = ER.evaluate_gate("screen", {**GOOD_TEL, **{k: snap[k] for k in ("peak_vram_mib", "vram_samples_in_request")}},
                               good_probes(False), ER.DEFAULT_BUDGET)
        self.assertTrue(any("peak_vram_mib 7801.0" in f for f in res["failures"]), res)
        self.assertEqual(ER.parse_smi_mib(" 7642\n"), 7642.0)
        self.assertIsNone(ER.parse_smi_mib("[N/A]"))

    def test_no_vram_sample_during_requests_fails(self):
        res = ER.evaluate_gate("screen", {**GOOD_TEL, "vram_samples_in_request": 0}, good_probes(False), ER.DEFAULT_BUDGET)
        self.assertFalse(res["passed"])
        self.assertTrue(any("no VRAM sample" in f for f in res["failures"]), res)

    def test_each_missing_metric_fails(self):
        for key in ("peak_vram_mib", "peak_rss_gib", "expert_slots"):
            res = ER.evaluate_gate("screen", {**GOOD_TEL, key: None}, good_probes(False), ER.DEFAULT_BUDGET)
            self.assertFalse(res["passed"], key)


class Coverage(unittest.TestCase):
    """Finding 6: the gate needs every decode probe, both cold prefill lengths, and both 205K+ needles."""

    def test_full_coverage_passes(self):
        self.assertTrue(ER.evaluate_gate("gate-256k", GOOD_TEL, good_probes(), ER.DEFAULT_BUDGET)["passed"])
        self.assertTrue(ER.evaluate_gate("screen", GOOD_TEL, good_probes(False), ER.DEFAULT_BUDGET)["passed"])

    def test_one_needle_at_200001_fails(self):
        p = good_probes()
        p["needles"] = [{"depth_pct": 50, "prompt_tokens": 200001, "found": True, "word": "a-b-1"}]
        res = ER.evaluate_gate("gate-256k", GOOD_TEL, p, {**ER.DEFAULT_BUDGET, "min_needle_tokens": 200000})
        self.assertFalse(res["passed"])
        self.assertTrue(any("94% depth is required" in f for f in res["failures"]), res)
        self.assertTrue(any("prompt_tokens 200001 < min 205000" in f for f in res["failures"]), res)

    def test_no_needles_and_a_missed_needle_fail(self):
        p = good_probes()
        p["needles"] = []
        self.assertFalse(ER.evaluate_gate("gate-256k", GOOD_TEL, p, ER.DEFAULT_BUDGET)["passed"])
        p = good_probes()
        p["needles"][1]["found"] = False
        res = ER.evaluate_gate("gate-256k", GOOD_TEL, p, ER.DEFAULT_BUDGET)
        self.assertTrue(any("needle depth 94% missed" in f for f in res["failures"]), res)

    def test_no_prefill_probes_fails(self):
        for mode in ("screen", "gate-256k"):
            p = good_probes(mode == "gate-256k")
            p["prefill"] = []
            res = ER.evaluate_gate(mode, GOOD_TEL, p, ER.DEFAULT_BUDGET)
            self.assertFalse(res["passed"], mode)
            self.assertEqual(sum("prefill probe at" in f for f in res["failures"]), 2, res)

    def test_short_or_unmeasured_prefill_fails(self):
        p = good_probes(False)
        p["prefill"][1]["prompt_tokens"] = 300                       # the "24K" probe read 300 tokens
        p["prefill"][0]["prefill_tok_s"] = None
        res = ER.evaluate_gate("screen", GOOD_TEL, p, ER.DEFAULT_BUDGET)
        self.assertTrue(any("prefill_24576 read 300" in f for f in res["failures"]), res)
        self.assertTrue(any("prefill_4096: prefill speed not reported" in f for f in res["failures"]), res)

    def test_decode_coverage(self):
        p = good_probes(False)
        p["decode"] = p["decode"][:1]
        self.assertFalse(ER.evaluate_gate("screen", GOOD_TEL, p, ER.DEFAULT_BUDGET)["passed"])
        p = good_probes(False)
        p["decode"][0]["completion_tokens"] = 0
        self.assertFalse(ER.evaluate_gate("screen", GOOD_TEL, p, ER.DEFAULT_BUDGET)["passed"])

    def test_lifecycle_problems_fail(self):
        res = ER.evaluate_gate("screen", GOOD_TEL, good_probes(False), ER.DEFAULT_BUDGET, {"problems": ["no ready file"]})
        self.assertEqual(res["failures"], ["lifecycle: no ready file"])

    def test_fit_prompt_reaches_the_target_in_the_servers_count(self):
        prompt, counted = ER.fit_prompt(lambda n: "x" * n, 24576, count)
        self.assertGreaterEqual(counted, 24576)
        self.assertLessEqual(counted, int(24576 * 1.02))
        self.assertEqual(counted, count(prompt))
        prompt, counted = ER.fit_prompt(lambda n: "x" * n, 4096, None)
        self.assertIsNone(counted)


@unittest.skipUnless(LINUX, "the engine's VmHWM is read from /proc")
class AttachEndToEnd(unittest.TestCase):
    """main() against a mock server with --engine-pid (this process stands in for the engine)."""

    def run_main(self, d, name, **kw):
        out = Path(d) / f"{name}.json"
        argv = ["--mode", "gate-256k", "--url", kw.pop("url"), "--engine-pid", str(os.getpid()), "--out", str(out),
                "--metrics-interval", "0.05", *kw.pop("extra", [])]
        with mock.patch.object(ER.GpuSampler, "start", return_value=False):   # this machine's card is not the test's
            rc = ER.main(argv)
        return rc, json.loads(out.read_text(encoding="utf-8"))

    def test_pass_and_needle_miss(self):
        with tempfile.TemporaryDirectory() as d:
            with _MockServer(METRICS) as url:
                rc, rep = self.run_main(d, "ok", url=url)
            self.assertEqual(rc, 0, rep["gate"])
            self.assertEqual(rep["summary"]["needles_passed"], 2)
            self.assertEqual(rep["telemetry"]["expert_slots"], 2028)
            self.assertAlmostEqual(rep["telemetry"]["peak_vram_mib"], 7642.0)
            self.assertGreater(rep["telemetry"]["vram_samples_in_request"], 0)
            for p in rep["probes"]["prefill"]:
                self.assertGreaterEqual(p["prompt_tokens"], p["target_tokens"])
            for n in rep["probes"]["needles"]:
                self.assertGreaterEqual(n["prompt_tokens"], ER.GATE_MIN_NEEDLE_TOKENS)
            with _MockServer(METRICS, fail_needle=True) as url:
                rc, rep = self.run_main(d, "miss", url=url)
            self.assertEqual(rc, 1)
            self.assertTrue(any("missed" in f for f in rep["gate"]["failures"]))

    def test_a_lower_needle_minimum_and_one_depth_still_fail(self):
        with tempfile.TemporaryDirectory() as d, _MockServer(METRICS, needle_tokens=200001) as url:
            rc, rep = self.run_main(d, "low", url=url, extra=["--min-needle-tokens", "200000", "--needle-depths", "50",
                                                              "--prefill-lengths", "4096"])
        self.assertEqual(rc, 1)
        self.assertEqual(rep["thresholds"]["min_needle_tokens"], ER.GATE_MIN_NEEDLE_TOKENS)
        fails = "\n".join(rep["gate"]["failures"])
        self.assertIn("needle at 94% depth is required", fails)
        self.assertIn("prompt_tokens 200001 < min 205000", fails)
        self.assertIn("prefill probe at 24576 tokens is required", fails)

    def test_without_an_engine_pid_rss_is_not_observed(self):
        with tempfile.TemporaryDirectory() as d, _MockServer(METRICS) as url:
            out = Path(d) / "nopid.json"
            with mock.patch.object(ER.GpuSampler, "start", return_value=False):
                rc = ER.main(["--mode", "screen", "--url", url, "--out", str(out), "--metrics-interval", "0.05"])
            rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rc, 1)
        self.assertIsNone(rep["telemetry"]["peak_rss_gib"])
        self.assertTrue(any("peak_rss_gib not observed" in f for f in rep["gate"]["failures"]))


FAKE_ENGINE = r'''import os, sys, time
ballast = bytearray(48 << 20)                    # a VmHWM of its own, above the interpreter's
for i in range(0, len(ballast), 4096):
    ballast[i] = 1
print("INFO expert_slots=2028 experts=10240 expert_cache_mib=3297 context=262144 kv=int8 kv_resident=16384 engine=fake-0", flush=True)
print("READY 262144 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        ids = line.split()[-1].split(",")
        for t in (104, 105, 33):
            print(f"T {t}", flush=True)
        print(f"DONE 3 {len(ids)} {max(1.0, len(ids) / 2000.0):.1f} 25.0 length", flush=True)
    elif line.startswith("STOP"):
        print("DONE 0 0 1.0 1.0 stop", flush=True)
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(LINUX, "the engine is found and checked through /proc")
class LiveServerLifecycle(unittest.TestCase):
    """The real terminal/serve/server.py, started by main() --config, with a stand-in engine: ready file, the engine under
    the server with the profile's flags and environment, probes over HTTP, SIGTERM, the engine and the ready file gone."""

    def test_launch_probe_and_stop(self):
        sys.path.insert(0, str(ROOT / "terminal"))
        sys.path.insert(0, str(ROOT / "terminal" / "tools"))
        try:
            from serve.test_qwen4_serve_e2e import small_tokenizer
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"the server's test tokenizer helper does not import here ({e})")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            tok_dir, _tok, _ids = small_tokenizer(tmp / "tok")
            engine = tmp / "strata"
            script = tmp / "fake_engine.py"
            script.write_text(FAKE_ENGINE, encoding="utf-8")
            engine.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            engine.chmod(0o755)
            base = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "tokenizer": str(tok_dir),
                    "model_name": "qwen4-35b-a3b-ud-iq4_xs", "cwd": str(tmp), "drafting": "off",
                    "args": ["--pack", str(tmp / "pack"), "--native", str(tmp / "trunk.gguf"), "--kv", "int8", "--spec", "2",
                             "--max-context", "131072"]}
            cfg_path = tmp / "strata-qwen4.json"
            cfg_path.write_text(json.dumps(base), encoding="utf-8")
            out = tmp / "report.json"
            env = {"STRATA_DATA_DIR": str(tmp / "data"), "STRATA_API_KEY": ""}
            env.pop("STRATA_API_KEY")
            with mock.patch.dict(os.environ, env), mock.patch.object(ER.GpuSampler, "start", return_value=False):
                os.environ.pop("STRATA_API_KEY", None)
                rc = ER.main(["--mode", "screen", "--config", str(cfg_path), "--exe", str(engine), "--draft-model", str(tmp / "df2"),
                              "--port", str(_free_port()), "--out", str(out), "--startup-timeout", "120", "--shutdown-timeout", "60",
                              "--metrics-interval", "0.2", "--request-timeout", "120"])
            rep = json.loads(out.read_text(encoding="utf-8"))
            life = rep["lifecycle"]
            server_log = Path(life["server_log"]).read_text(encoding="utf-8", errors="replace")
            self.assertEqual(life["problems"], [], server_log[-3000:])
            self.assertIn("server.py", " ".join(life["command"]))
            self.assertNotEqual(life["engine_pid"], life["server_pid"])
            self.assertIn("--serve", life["engine_argv"])                # (argv[0..1]: the stand-in's interpreter and script)
            self.assertEqual(ER.profile_mismatches(life["engine_argv"][1:], rep["launch_config"]["user_args"]), [])
            self.assertEqual(life["stop"], "clean")
            self.assertTrue(life["engine_gone"])
            self.assertTrue(life["ready_file_removed"])
            self.assertFalse(ER.proc_alive(life["engine_pid"]))
            tel = rep["telemetry"]
            self.assertEqual(tel["engine_pid"], life["engine_pid"])
            self.assertIsNotNone(tel["peak_rss_gib"])
            self.assertGreater(tel["peak_rss_gib"], 0.04)                # the stand-in's 48 MiB ballast
            self.assertLess(tel["peak_rss_gib"], 2.0)                    # the engine's own, not the machine's RAM
            self.assertEqual(tel["expert_slots"], 2028)
            self.assertEqual(len(rep["probes"]["decode"]), 3)
            self.assertEqual([p.get("error") for p in rep["probes"]["decode"] + rep["probes"]["prefill"]], [None] * 5)
            for p in rep["probes"]["prefill"]:
                self.assertGreaterEqual(p["prompt_tokens"], int(p["target_tokens"] * ER.PREFILL_MIN_FRACTION))
            # the gate's verdict on this machine depends on its card (VRAM); the lifecycle part of it must be clean
            self.assertFalse(any(f.startswith("lifecycle:") for f in rep["gate"]["failures"]), rep["gate"])
            self.assertIn(rc, (0, 1))


@unittest.skipUnless(LINUX, "/proc")
class Processes(unittest.TestCase):
    def test_find_engine_pid_under_a_parent(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "--serve", "--pack", "/p"])
        try:
            deadline = time.time() + 10
            pid = None
            while time.time() < deadline and pid is None:
                pid = ER.find_engine_pid(os.getpid())
                time.sleep(0.05)
            self.assertEqual(pid, child.pid)
            self.assertTrue(ER.proc_alive(child.pid))
            self.assertEqual(ER.proc_parent(child.pid), os.getpid())
        finally:
            child.kill()
            child.wait()
        self.assertFalse(ER.proc_alive(child.pid))


if __name__ == "__main__":
    unittest.main()
