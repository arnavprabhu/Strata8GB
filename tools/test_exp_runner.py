"""Tests for tools/exp_runner.py (parsers, launch profile, threshold gates, mock HTTP server)."""
from __future__ import annotations

import http.server
import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import exp_runner as ER  # noqa: E402


class _MockServer:
    def __init__(self, metrics_payload: dict, fail_needle: bool = False, prompt_tokens: int = 205600):
        self.metrics_payload = metrics_payload
        self.fail_needle = fail_needle
        self.prompt_tokens = prompt_tokens
        self.server = None
        self.thread = None

    def __enter__(self):
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/metrics":
                    body = json.dumps(parent.metrics_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    content = req["messages"][0]["content"]
                    m = re.search(r"secret code word for this text is:\s*([a-z0-9-]+)\.", content)
                    if m:
                        reply = "wrong-word" if parent.fail_needle else m.group(1)
                        ptok = parent.prompt_tokens
                    else:
                        reply = "ok"
                        ptok = max(64, len(content) // 4)
                    body = json.dumps({
                        "choices": [{"message": {"content": reply}}],
                        "usage": {"prompt_tokens": ptok, "completion_tokens": 32},
                        "timings": {"prompt_per_second": 2100.0, "predicted_per_second": 109.5},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, exc_type, exc, tb):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class ExpRunnerUnitTests(unittest.TestCase):
    def test_parse_info_and_vram_lines(self):
        info_line = (
            "INFO logit_bias=1 context=262144 kv=int8 kv_resident=16384 expert_slots=2028 "
            "experts=10240 expert_cache_mib=3297 spec=6 vram_free_mib=165 engine=0.1.76"
        )
        vram_line = (
            "VRAM reserve_mib=64 expert_slots=2028 expert_slots_full=10240 "
            "expert_cache_mib=3297 expert_cache_full_mib=16640 vram_free_mib=165 prompt_chunk=8192"
        )
        t = ER.TelemetryTracker()
        t.ingest_log_line(info_line)
        t.ingest_log_line(vram_line)
        snap = t.snapshot()
        self.assertEqual(snap["expert_slots"], 2028)
        self.assertEqual(snap["experts_total"], 10240)
        self.assertEqual(snap["max_context"], 262144)
        self.assertEqual(snap["engine_version"], "0.1.76")

    def test_parse_proc_vmhwm_gib(self):
        status = "Name:\tstrata\nVmPeak:\t25000000 kB\nVmHWM:\t24253562 kB\nVmRSS:\t24000000 kB\n"
        gib = ER.parse_proc_vmhwm_gib(status)
        self.assertIsNotNone(gib)
        self.assertAlmostEqual(gib, 24253562 / (1024.0 * 1024.0), places=5)

    def test_launch_command_and_env_match_iq4_256k_profile(self):
        cmd = ER.build_launch_command("/bin/strata", "/models/qwen4", draft_model="/models/dflash2")
        self.assertIn("--max-context", cmd)
        self.assertIn("262144", cmd)
        self.assertIn("--kv-resident", cmd)
        self.assertIn("16384", cmd)
        self.assertIn("--vram-reserve-mib", cmd)
        self.assertIn("64", cmd)
        self.assertIn("--draft-model", cmd)
        env = ER.build_launch_env(base_env={})
        self.assertEqual(env["STRATA_ADAPT_FETCH"], "0")
        self.assertEqual(env["STRATA_DF2_MAX_DRAFTS"], "5")
        self.assertEqual(env["STRATA_PREFILL_CPU_SHARE"], "auto")

    def test_gate_thresholds_pass_and_breaches_fail(self):
        good_tel = {"peak_vram_mib": 7642.0, "peak_rss_gib": 23.13, "expert_slots": 2028}
        good_probes = {
            "decode": [{"name": "decode_1"}],
            "prefill": [{"name": "prefill_4096"}],
            "needles": [
                {"depth_pct": 50, "prompt_tokens": 205600, "found": True, "word": "a-b-1"},
                {"depth_pct": 94, "prompt_tokens": 205600, "found": True, "word": "c-d-2"},
            ],
        }
        res = ER.evaluate_gate("gate-256k", good_tel, good_probes, ER.DEFAULT_BUDGET)
        self.assertTrue(res["passed"], res)

        # VRAM breach
        bad_vram = dict(good_tel, peak_vram_mib=7744.0)
        res = ER.evaluate_gate("gate-256k", bad_vram, good_probes, ER.DEFAULT_BUDGET)
        self.assertFalse(res["passed"])
        self.assertTrue(any("peak_vram_mib" in f for f in res["failures"]))

        # RSS breach
        bad_rss = dict(good_tel, peak_rss_gib=24.1)
        res = ER.evaluate_gate("gate-256k", bad_rss, good_probes, ER.DEFAULT_BUDGET)
        self.assertFalse(res["passed"])
        self.assertTrue(any("peak_rss_gib" in f for f in res["failures"]))

        # Expert slots breach
        bad_slots = dict(good_tel, expert_slots=1999)
        res = ER.evaluate_gate("gate-256k", bad_slots, good_probes, ER.DEFAULT_BUDGET)
        self.assertFalse(res["passed"])
        self.assertTrue(any("expert_slots" in f for f in res["failures"]))

        # Needle miss breach
        bad_needles = dict(good_probes, needles=[
            {"depth_pct": 50, "prompt_tokens": 205600, "found": True, "word": "a-b-1"},
            {"depth_pct": 94, "prompt_tokens": 205600, "found": False, "word": "c-d-2"},
        ])
        res = ER.evaluate_gate("gate-256k", good_tel, bad_needles, ER.DEFAULT_BUDGET)
        self.assertFalse(res["passed"])
        self.assertTrue(any("needle depth 94% missed" in f for f in res["failures"]))

    def test_end_to_end_mock_server_gate_256k_pass_and_fail(self):
        metrics = {
            "engine": {
                "expert_slots": 2028,
                "experts": 10240,
                "expert_cache_mib": 3297,
                "max_context": 262144,
                "engine_version": "0.1.76",
            },
            "hw": {
                "gpu_mem_used": int(7642 * 1024 * 1024),
                "gpu_mem_total": int(8188 * 1024 * 1024),
                "ram_used": int(23.13 * 1024 * 1024 * 1024),
            },
        }
        with tempfile.TemporaryDirectory() as d:
            out_ok = Path(d) / "ok.json"
            with _MockServer(metrics, fail_needle=False, prompt_tokens=205600) as url, \
                 mock.patch.object(ER, "query_nvidia_smi_vram_mib", return_value=None):
                rc = ER.main([
                    "--mode", "gate-256k",
                    "--url", url,
                    "--prefill-lengths", "256",
                    "--needle-tokens", "512",
                    "--min-needle-tokens", "200000",
                    "--out", str(out_ok),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(out_ok.read_text(encoding="utf-8"))
            self.assertTrue(rep["gate"]["passed"])
            self.assertEqual(rep["summary"]["needles_passed"], 2)
            self.assertEqual(rep["telemetry"]["expert_slots"], 2028)

            out_fail = Path(d) / "fail.json"
            with _MockServer(metrics, fail_needle=True, prompt_tokens=205600) as url, \
                 mock.patch.object(ER, "query_nvidia_smi_vram_mib", return_value=None):
                rc = ER.main([
                    "--mode", "gate-256k",
                    "--url", url,
                    "--prefill-lengths", "256",
                    "--needle-tokens", "512",
                    "--min-needle-tokens", "200000",
                    "--out", str(out_fail),
                ])
            self.assertEqual(rc, 1)
            rep_fail = json.loads(out_fail.read_text(encoding="utf-8"))
            self.assertFalse(rep_fail["gate"]["passed"])


if __name__ == "__main__":
    unittest.main()
