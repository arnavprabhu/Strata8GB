"""serve/test_security.py - the Host check (DNS rebinding) and the Origin check for requests without an API key,
against the mock engine (no GPU, no pack).

    python -m unittest serve.test_security -v
"""
from __future__ import annotations

import contextlib
import errno
import http.client
import io
import json
import socket
import sys
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Server, Service, allowed_hosts_of, host_allowed,  # noqa: E402
                          host_name, host_names_for, origin_allowed, serve)

ROOT = Path(__file__).resolve().parents[1]
LOCAL = {"localhost", "127.0.0.1", "::1"}


class HostNames(unittest.TestCase):
    def test_host_name(self):
        self.assertEqual(host_name("Example.COM:8080"), "example.com")
        self.assertEqual(host_name("localhost"), "localhost")
        self.assertEqual(host_name("[::1]:8095"), "::1")
        self.assertEqual(host_name("[::1]"), "::1")
        self.assertEqual(host_name("strata.example.com."), "strata.example.com")
        for bad in ("", "a:b", "[::1", "[::1]x", "a b", "evil.com/x"):
            self.assertEqual(host_name(bad), "", bad)

    def test_allowed_hosts_of(self):
        self.assertEqual(allowed_hosts_of(None), [])
        self.assertEqual(allowed_hosts_of("Strata.Example.com"), ["strata.example.com"])
        self.assertEqual(allowed_hosts_of(["https://a.example.com:8443/x", ".example.org", "*"], "box, nas.lan "),
                         ["a.example.com", ".example.org", "*", "box", "nas.lan"])
        for bad in (["bad name"], 5, [3], "http://"):
            with self.assertRaises(ValueError):
                allowed_hosts_of(bad)

    def test_names_from_the_bind_address(self):
        with mock.patch("serve.server.lan_addresses", return_value=["192.168.1.20"]):
            self.assertEqual(host_names_for("127.0.0.1"), LOCAL)                 # this PC only: nothing else
            self.assertEqual(host_names_for("localhost"), LOCAL)
            names = host_names_for("0.0.0.0")                                    # other devices too
            self.assertIn(socket.gethostname().lower(), names)
            self.assertIn(socket.gethostname().lower() + ".local", names)
            self.assertIn("192.168.1.20", names)
            self.assertIn("10.0.0.7", host_names_for("10.0.0.7"))
            names = host_names_for("127.0.0.1", ["strata.example.com", "*"], ["https://chat.example.net"])
            self.assertTrue({"strata.example.com", "chat.example.net"} <= names)
            self.assertNotIn("*", names)


class ListenAddress(unittest.TestCase):
    def test_bind_does_not_look_up_a_host_name(self):
        """http.server's own server_bind asks socket.getfqdn for the address: on a Mac whose reverse lookup stalls (GitHub's macOS runner:
        35 s for the first lookup of every new process) a start listened that much later. No network answer may delay a start."""
        with mock.patch.object(socket, "getfqdn", side_effect=AssertionError("server_bind looked up a host name")), \
                mock.patch.object(socket, "gethostbyaddr", side_effect=AssertionError("server_bind looked up a host name")):
            with Server(("127.0.0.1", 0), BaseHTTPRequestHandler) as s:
                self.assertNotEqual(s.server_address[1], 0)

    def test_bind_sets_server_name_to_the_address_and_server_port(self):
        # (http.server set server_name to the looked-up name, "localhost" for 127.0.0.1; no Strata code reads it)
        with Server(("127.0.0.1", 0), BaseHTTPRequestHandler) as s:
            self.assertEqual((s.server_name, s.server_port), ("127.0.0.1", s.server_address[1]))
            self.assertGreater(s.server_port, 0)

    def test_ipv4_address_family(self):
        with Server(("127.0.0.1", 0), BaseHTTPRequestHandler, bind_and_activate=False) as s:
            self.assertEqual(s.address_family, socket.AF_INET)

    @unittest.skipUnless(socket.has_ipv6, "IPv6 is not available")
    def test_ipv6_loopback(self):
        for host in ("::1", "2001:db8::7"):
            try:
                with Server((host, 0), BaseHTTPRequestHandler, bind_and_activate=False) as s:
                    self.assertEqual(s.address_family, socket.AF_INET6)
            except OSError as e:
                self.skipTest(f"IPv6 socket is not available: {e}")
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        try:
            httpd = serve(svc, host="::", port=0)
        except OSError as e:
            self.skipTest(f"IPv6 loopback is not available: {e}")
        try:
            self.assertEqual(httpd.address_family, socket.AF_INET6)
            c = http.client.HTTPConnection("::1", httpd.server_address[1], timeout=10)
            try:
                try:
                    c.connect()
                except PermissionError as e:
                    self.skipTest(f"the OS refuses a connection to IPv6 loopback (::1) on this computer: {e}")
                except OSError as e:
                    # a box whose loopback has no ::1 (IPv6 off for lo: Boston) can listen on :: but not reach ::1
                    if e.errno in (errno.EADDRNOTAVAIL, errno.ENETUNREACH, errno.EAFNOSUPPORT):
                        self.skipTest(f"no IPv6 loopback address (::1) on this computer: {e}")
                    raise
                c.request("GET", "/health")
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                r.read()
            finally:
                c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_ipv6_loopback_denied_connect_skips(self):
        """The bind works and the OS then refuses the connect to ::1 with PermissionError (Windows WinError 10013). That skips, as a refused bind does."""
        result = unittest.TestResult()
        with mock.patch.object(http.client.HTTPConnection, "connect", side_effect=PermissionError(errno.EACCES, "denied")):
            ListenAddress("test_ipv6_loopback").run(result)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.skipped), 1)


class HostCheck(unittest.TestCase):
    def test_accepted(self):
        for host in ("localhost:8095", "LOCALHOST", "127.0.0.1:1", "[::1]:8095", "192.168.1.20:8095", "[fe80::1]",
                     "app.localhost:8095", None, "", "box:8095", "a.example.org", "example.org:443"):
            self.assertTrue(host_allowed(host, LOCAL | {"box", ".example.org"}), host)

    def test_refused(self):
        # a rebinding page sends its own name; lookalikes of allowed names stay out
        for host in ("evil.example.com", "evil.example.com:8095", "localhost.evil.com", "127.0.0.1.nip.io",
                     "box.evil.com", "xexample.org", "bad host", "a:b:c:d:e:f:g:h:i"):
            self.assertFalse(host_allowed(host, LOCAL | {"box", ".example.org"}), host)

    def test_any_host(self):
        self.assertTrue(host_allowed("evil.example.com", LOCAL, any_host=True))


class OriginCheck(unittest.TestCase):
    def test_accepted(self):
        names = LOCAL | {"box"}
        self.assertTrue(origin_allowed("http://127.0.0.1:8095", "127.0.0.1:8095", names))      # Strata's own page
        self.assertTrue(origin_allowed("http://192.168.1.20:8095", "192.168.1.20:8095", names))  # ... by LAN IP
        self.assertTrue(origin_allowed("http://localhost:3000", "127.0.0.1:8095", names))      # a local app
        self.assertTrue(origin_allowed("http://[::1]:3000/", "127.0.0.1:8095", names))
        self.assertTrue(origin_allowed("https://box", "127.0.0.1:8095", names))
        self.assertTrue(origin_allowed("https://chat.example.com", "x", names, ["https://chat.example.com"]))
        self.assertTrue(origin_allowed("https://any.example.com", "x", names, ["*"]))           # cors_origins ["*"]
        # browser extensions and desktop apps: no web site can send another scheme than http(s) (or "null")
        for origin in ("chrome-extension://abcdef", "moz-extension://1234-5678", "app://."):
            self.assertTrue(origin_allowed(origin, "127.0.0.1:8095", names), origin)

    def test_refused(self):
        names = LOCAL | {"box"}
        for origin in ("http://evil.example.com", "http://1.2.3.4", "http://192.168.1.99:8095", "null", "",
                       "http://localhost.evil.com", "https://box.evil.com", "://x"):
            self.assertFalse(origin_allowed(origin, "127.0.0.1:8095", names, ["https://chat.example.com"]), origin)


class OverHttp(unittest.TestCase):
    """The checks in the running server, as a browser and as curl/the SDKs send their requests."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = None

    def start(self, **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def req(self, method, path, body=None, headers=None, host=None):
        """(status, JSON, what the server printed); `host` replaces the Host header http.client sends."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = dict(headers or {})
        if host is not None:
            h["Host"] = host
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                c.request(method, path, body=data, headers=h)
                r = c.getresponse()
                raw = r.read()
            return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw, out.getvalue()
        finally:
            c.close()

    def chat_body(self):
        return {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}

    # --- Host
    def test_rebinding_name_is_refused_everywhere(self):
        self.start()
        for method, path in (("GET", "/status"), ("GET", "/metrics"), ("GET", "/"), ("GET", "/health"),
                             ("POST", "/settings"), ("POST", "/v1/chat/completions"), ("OPTIONS", "/v1/models")):
            code, body, log = self.req(method, path, {} if method == "POST" else None,
                                       {"Content-Type": "application/json"}, host=f"evil.example.com:{self.port}")
            self.assertEqual(code, 403, path)
            if method != "OPTIONS":
                self.assertIn("allowed_hosts", body["error"]["message"])
            self.assertEqual(log.count("\n"), 1, path)                          # one log line each
            self.assertIn("evil.example.com", log)

    def test_local_names_and_ips_pass(self):
        self.start()
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}",
                     f"192.168.1.20:{self.port}"):
            self.assertEqual(self.req("GET", "/status", host=host)[0], 200, host)

    def test_no_host_header_passes(self):
        self.start()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:      # an HTTP/1.0 client
            s.sendall(b"GET /health HTTP/1.0\r\n\r\n")
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        self.assertTrue(raw.startswith(b"HTTP/1.0 200"), raw[:40])

    def test_allowed_hosts_and_wildcard(self):
        self.start(allowed_hosts=["strata.example.com", ".home.arpa"])
        self.assertEqual(self.req("GET", "/status", host="strata.example.com")[0], 200)
        self.assertEqual(self.req("GET", "/status", host="nas.home.arpa:8095")[0], 200)
        self.assertEqual(self.req("GET", "/status", host="evil.example.com")[0], 403)
        self.svc.allowed_hosts = ["*"]
        self.assertEqual(self.req("GET", "/status", host="evil.example.com")[0], 200)

    def test_refusal_names_both_ways_out(self):
        self.start()
        message = self.req("GET", "/status", host="evil.example.com")[1]["error"]["message"]
        self.assertIn("allowed_hosts", message)
        self.assertIn("api_key", message)

    def test_with_a_key_the_host_check_is_off(self):
        # a rebinding page cannot authenticate; tunnels and proxies that pass their own name on keep working
        self.start(api_key="s3cret")
        tunnel = "random-words.trycloudflare.com"
        self.assertEqual(self.req("GET", "/status", host=tunnel)[0], 401)
        self.assertEqual(self.req("GET", "/status", headers={"Authorization": "Bearer s3cret"}, host=tunnel)[0], 200)
        self.assertEqual(self.req("GET", "/health", host=tunnel)[0], 200)
        code, _, log = self.req("POST", "/v1/chat/completions", self.chat_body(),
                                {"Content-Type": "application/json", "Authorization": "Bearer s3cret"}, host=tunnel)
        self.assertEqual(code, 200)
        self.assertNotIn("refused", log)

    def test_a_trusted_origin_s_host_is_allowed(self):
        self.start(trusted_origins=["https://strata.example.com"])
        self.assertEqual(self.req("GET", "/status", host="strata.example.com")[0], 200)

    # --- Origin on /v1 without an API key
    def test_curl_and_sdks_without_origin(self):
        self.start()
        for ctype in ("application/json", "text/plain", None):              # curl -d sends a form type
            code, body, _ = self.req("POST", "/v1/chat/completions", self.chat_body(),
                                     {"Content-Type": ctype} if ctype else {})
            self.assertEqual(code, 200, ctype)
            self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_cross_site_page_is_refused(self):
        self.start()
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
            for ctype in ("text/plain", "application/json"):
                code, body, log = self.req("POST", path, self.chat_body(),
                                           {"Content-Type": ctype, "Origin": "http://evil.example.com"})
                self.assertEqual(code, 403, (path, ctype))
                self.assertIn("api_key", body["error"]["message"])
                self.assertIn("evil.example.com", log)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "text/plain", "Origin": "null"})[0], 403)

    def test_own_and_local_pages_pass(self):
        self.start()
        json_type = {"Content-Type": "application/json"}
        for origin in (f"http://127.0.0.1:{self.port}", "http://localhost:3000", "chrome-extension://abcdef"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                      {**json_type, "Origin": origin})[0], 200, origin)
        # a browser page sends JSON; text/plain from a page is the cross-site "simple request" shape
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "text/plain", "Origin": f"http://127.0.0.1:{self.port}"})[0], 415)

    def test_configured_origins_pass(self):
        self.start(cors_origins=["https://chat.example.com"], trusted_origins=["https://strata.example.com"],
                   allowed_hosts=["webui.lan"])
        for origin in ("https://chat.example.com", "https://strata.example.com", "http://webui.lan:3000"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                      {"Content-Type": "application/json", "Origin": origin})[0], 200, origin)

    def test_with_a_key_the_key_decides(self):
        self.start(api_key="s3cret")
        headers = {"Content-Type": "text/plain", "Origin": "http://evil.example.com"}
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(), headers)[0], 401)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {**headers, "Authorization": "Bearer s3cret"})[0], 200)

    def test_terminal_telemetry_requires_the_existing_key(self):
        self.start(api_key="s3cret")
        self.assertEqual(self.req("GET", "/v1/telemetry")[0], 401)
        code, body, _ = self.req("GET", "/v1/telemetry", headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(code, 200)
        self.assertEqual(body["schema_version"], 1)
        self.assertNotIn("input", json.dumps(body))

    def test_read_only_telemetry_key_does_not_authorize_inference_or_management(self):
        self.start(api_key="inference-secret", telemetry_key="read-secret")
        header = {"Authorization": "Bearer read-secret"}
        self.assertEqual(self.req("GET", "/v1/telemetry", headers=header)[0], 200)
        self.assertEqual(self.req("GET", "/metrics", headers=header)[0], 401)
        self.assertEqual(self.req("GET", "/v1/models", headers=header)[0], 401)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {**header, "Content-Type": "application/json"})[0], 401)
        self.assertEqual(self.req("POST", "/unload", {},
                                  {**header, "Content-Type": "application/json"})[0], 401)

    def test_read_only_key_gets_bounded_redacted_request_activity(self):
        self.start(api_key="inference-secret", telemetry_key="read-secret")
        prompt = "DO_NOT_LEAK_PROMPT_ACTIVITY"
        request = {**self.chat_body(), "messages": [{"role": "user", "content": prompt}]}
        self.assertEqual(self.req("POST", "/v1/chat/completions", request,
                                  {"Authorization": "Bearer inference-secret",
                                   "Content-Type": "application/json"})[0], 200)
        code, body, _ = self.req("GET", "/v1/telemetry",
                                 headers={"Authorization": "Bearer read-secret"})
        self.assertEqual(code, 200)
        activity = body["activity"]
        self.assertEqual(activity["last_seq"], len(activity["events"]))
        self.assertLessEqual(len(activity["events"]), 32)
        self.assertEqual(activity["events"][0]["event"], "queued")
        self.assertEqual(activity["events"][-1]["event"], "finished")
        self.assertEqual([e["seq"] for e in activity["events"]],
                         list(range(1, activity["last_seq"] + 1)))
        self.assertEqual(len({e["request_id"] for e in activity["events"]}), 1)
        serialized = json.dumps(activity)
        for secret in (prompt, "inference-secret", "read-secret", "</think>"):
            self.assertNotIn(secret, serialized)
        overview_block = body.get("overview")
        self.assertIsInstance(overview_block, dict)
        self.assertIn("live", overview_block)
        self.assertLessEqual(len(overview_block.get("requests") or []), 6)
        overview_serialized = json.dumps(overview_block)
        for secret in (prompt, "inference-secret", "read-secret", "</think>"):
            self.assertNotIn(secret, overview_serialized)
        with self.svc.status_lock:
            for i in range(140):
                self.svc._terminal_event_locked(f"{i:012x}", "queued")
        bounded = self.req("GET", "/v1/telemetry",
                           headers={"Authorization": "Bearer read-secret"})[1]["activity"]
        self.assertEqual(len(self.svc.terminal_events), 128)
        self.assertEqual(len(bounded["events"]), 32)
        self.assertEqual(bounded["events"][-1]["seq"], bounded["last_seq"])

    # --- /unload and /load
    def test_control_body_arrives_before_the_operation_and_reply(self):
        self.start()
        for body, expected in ((b"{}", 200), (b"{", 400)):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                with mock.patch.object(self.svc, "unload", return_value="unloaded") as unload:
                    c.putrequest("POST", "/unload")
                    c.putheader("Content-Type", "application/json")
                    c.putheader("Content-Length", "2")
                    c.endheaders()
                    c.sock.settimeout(0.1)
                    with self.assertRaises(socket.timeout):
                        c.sock.recv(1)
                    unload.assert_not_called()
                    c.sock.settimeout(5)
                    c.send(body)
                    if len(body) < 2:
                        c.sock.shutdown(socket.SHUT_WR)
                    r = c.getresponse()
                    self.assertEqual(r.status, expected)
                    r.read()
                    self.assertEqual(unload.call_count, int(expected == 200))
            finally:
                c.close()

    def test_unload_and_load_need_json_from_the_own_page(self):
        self.start()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        for path in ("/unload", "/load"):
            self.assertEqual(self.req("POST", path, b"a=1", form)[0], 415, path)
            self.assertEqual(self.req("POST", path, b"", {})[0], 415, path)
            self.assertEqual(self.req("POST", path, {}, {"Content-Type": "application/json",
                                                         "Origin": "http://evil.example.com"})[0], 403, path)
        self.assertEqual(self.req("POST", "/unload", {}, {"Content-Type": "application/json"})[0], 200)
        self.assertEqual(self.req("POST", "/load", {}, {"Content-Type": "application/json",
                                                        "Origin": f"http://127.0.0.1:{self.port}"})[0], 200)

    # --- /slots/0?action=save|restore (session files)
    def test_slots_need_json_from_the_own_page(self):
        self.start()
        body = {"filename": "a.bin"}
        for action in ("save", "restore"):
            path = f"/slots/0?action={action}"
            self.assertEqual(self.req("POST", path, b"filename=a.bin",
                                      {"Content-Type": "application/x-www-form-urlencoded"})[0], 415, path)
            self.assertEqual(self.req("POST", path, body, {"Content-Type": "text/plain"})[0], 415, path)
            for origin in ("http://evil.example.com", "null"):
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json",
                                                               "Origin": origin})[0], 403, (path, origin))
            # JSON without an Origin (curl, scripts) or from the own page reaches the slot API: off here, so 501
            self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json"})[0], 501, path)
            self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json",
                                                           "Origin": f"http://127.0.0.1:{self.port}"})[0], 501, path)
        self.assertEqual(self.req("POST", "/slots/0?action=save", body, {"Content-Type": "application/json"},
                                  host="rebind.example.com")[0], 403)


class NoApiKey(unittest.TestCase):
    """A key is recommended on a network, never required (owner decision 2026-10-20)."""

    def test_none_means_no_key_on_purpose(self):
        from serve.server import explicit_no_key
        for v in ("none", " None ", "NONE"):
            self.assertTrue(explicit_no_key(v))
        for v in ("", None, "sk-none", ["none"], "none,x"):
            self.assertFalse(explicit_no_key(v))

    def test_the_warning_is_plain(self):
        from serve.server import open_server_warning
        w = open_server_warning(8080)
        self.assertIn("anyone who can reach port 8080 can use the model", w)
        self.assertNotIn("tools", w)
        self.assertIn("and its tools", open_server_warning(8080, tools=True))
        self.assertIn("public internet", open_server_warning(8080, public=True))


class LocalImagePaths(unittest.TestCase):
    """Local filesystem image paths are refused by default across /v1/chat/completions, /v1/messages and /v1/responses,
    with identical generic 400 errors for existing, unreadable and missing paths."""

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.canary_png = self.tmp / "canary.png"
        self.canary_png.write_bytes(b"\x89PNG\r\n\x1a\n")
        self.canary_txt = self.tmp / "canary.txt"
        self.canary_txt.write_text("not an image", encoding="utf-8")
        self.missing_png = self.tmp / "missing.png"

        class FakeVision:
            def __init__(self, d):
                self.dir = Path(d)
                self.seen = []

            def encode(self, source):
                self.seen.append(source)
                p = self.dir / "img.sve"
                p.write_bytes(b"rows")
                return p, 1

        self.vision = FakeVision(self.tmp)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self._tmp.cleanup()

    def post(self, path, body, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Content-Type": "application/json", **(headers or {})}
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers=h)
            r = c.getresponse()
            raw = r.read()
            return r.status, json.loads(raw)
        finally:
            c.close()

    def payload(self, path, src):
        if path == "/v1/chat/completions":
            return {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": src}}]}]}
        if path == "/v1/messages":
            return {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"}, {"type": "image", "source": {"type": "url", "url": src}}]}]}
        return {"model": "m", "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "describe"}, {"type": "input_image", "image_url": src}]}]}

    def test_local_paths_and_file_urls_rejected_without_origin_by_default(self):
        from serve.server import LOCAL_IMAGE_REFUSED
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            for src in (str(self.canary_png), "file://" + str(self.canary_png)):
                with self.subTest(path=path, src=src):
                    status, body = self.post(path, self.payload(path, src))
                    self.assertEqual(status, 400, body)
                    self.assertEqual(body["error"]["message"], LOCAL_IMAGE_REFUSED)
        self.assertEqual(self.vision.seen, [])

    def test_existing_non_image_and_missing_paths_produce_identical_400(self):
        def strip_req_id(d):
            return {k: v for k, v in d.items() if k != "request_id"}

        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            with self.subTest(path=path):
                st_txt, body_txt = self.post(path, self.payload(path, str(self.canary_txt)))
                st_png, body_png = self.post(path, self.payload(path, str(self.canary_png)))
                st_miss, body_miss = self.post(path, self.payload(path, str(self.missing_png)))
                self.assertEqual((st_txt, st_png, st_miss), (400, 400, 400))
                self.assertEqual(strip_req_id(body_txt), strip_req_id(body_miss))
                self.assertEqual(strip_req_id(body_png), strip_req_id(body_miss))

    def test_data_url_and_valid_tool_media_pass_while_malformed_tool_media_fails(self):
        data_url = "data:image/png;base64,iVBORw0KGgo="
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", data_url))
        self.assertEqual(st, 200, body)

        valid_ref = "strata-tool-media:" + ("a" * 64) + ".png"
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", valid_ref))
        self.assertEqual(st, 200, body)

        bad_ref = "strata-tool-media:../../etc/passwd"
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", bad_ref))
        self.assertEqual(st, 400, body)

    def test_opt_in_allow_local_images_requires_direct_loopback_without_foreign_origin_or_proxy_headers(self):
        self.svc.allow_local_images = True
        self.svc.cors_origins = ["*"]
        # Direct loopback without Origin succeeds
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", str(self.canary_png)))
        self.assertEqual(st, 200, body)
        # Foreign Origin still rejected
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", str(self.canary_png)),
                             {"Origin": "https://untrusted.example"})
        self.assertEqual(st, 400, body)
        # Proxy / remote forwarding headers still rejected
        for hdr in ({"X-Strata-Remote": "1"}, {"X-Forwarded-For": "203.0.113.5"}, {"CF-Ray": "abc123"}):
            with self.subTest(hdr=hdr):
                st, body = self.post("/v1/chat/completions",
                                     self.payload("/v1/chat/completions", str(self.canary_png)), hdr)
                self.assertEqual(st, 400, body)

    def test_opt_in_refuses_every_proxy_header_and_the_gateway_forwarded_shape(self):
        """Every header in _PROXY_FORWARD_HEADERS (the list the app's native-gateway.mjs mirrors) makes a loopback
        request proxied, and so does the exact shape the app's gateway forwards for one (its own Origin, another
        port than the engine, plus X-Strata-Remote: 1).  Strata's own page (Origin equals Host) and a trusted_origins
        entry are not another site."""
        from serve.server import _PROXY_FORWARD_HEADERS, LOCAL_IMAGE_REFUSED
        self.svc.allow_local_images = True
        src = str(self.canary_png)
        for name in _PROXY_FORWARD_HEADERS:
            for value in ("1", ""):
                for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    with self.subTest(header=name, value=value, path=path):
                        st, body = self.post(path, self.payload(path, src), {name: value})
                        self.assertEqual(st, 400, body)
                        self.assertIn(LOCAL_IMAGE_REFUSED, json.dumps(body))
        gateway = {"Origin": "http://127.0.0.1:5173", "X-Strata-Remote": "1"}
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", src), gateway)
        self.assertEqual(st, 400, body)
        # A browser page of the app on another loopback port is another origin to the engine, even without the header.
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", src),
                             {"Origin": "http://localhost:5173"})
        self.assertEqual(st, 400, body)
        # The server's own page (Origin host:port equals Host) is not another site.
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", src),
                             {"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(st, 200, body)
        self.svc.trusted_origins = ["https://strata.example"]
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", src),
                             {"Origin": "https://strata.example"})
        self.assertEqual(st, 200, body)
        st, body = self.post("/v1/chat/completions", self.payload("/v1/chat/completions", src),
                             {"Origin": "https://strata.example", "X-Forwarded-For": "203.0.113.5"})
        self.assertEqual(st, 400, body)


class CombinedImageGuards(unittest.TestCase):
    """The two image guards together, through the real loader (Vision.load / Vision.download): the local-path guard
    (default off, opt-in only for direct loopback) and the image-URL guard (no loopback, private or metadata address).
    Turning the local-path opt-in on must not relax the URL guard, and the URL guard must not let a file through."""

    PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses")
    PNG = b"\x89PNG\r\n\x1a\nlocal-file-marker"           # not the data: picture's bytes

    def setUp(self):
        import http.server
        import tempfile
        import threading
        from serve.server import Vision
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.png = self.tmp / "local.png"
        self.png.write_bytes(self.PNG)

        hits = self.hits = []

        class Canary(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                hits.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"\x89PNG\r\n\x1a\n")

        self.canary = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Canary)
        threading.Thread(target=self.canary.serve_forever, daemon=True).start()

        class LoadingVision:                  # encode() reads the source the way the real reader does
            def __init__(self, d):
                self.dir = Path(d)
                self.read = []

            def encode(self, source):
                data = source if isinstance(source, bytes) else Vision.load(source)
                self.read.append(data)
                p = self.dir / "img.sve"
                p.write_bytes(b"rows")
                return p, 1

        self.vision = LoadingVision(self.tmp)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.canary.shutdown()
        self.canary.server_close()
        self._tmp.cleanup()

    post = LocalImagePaths.post
    payload = LocalImagePaths.payload

    def sources(self):
        loopback_url = f"http://127.0.0.1:{self.canary.server_address[1]}/marker.png"
        return {"path": str(self.png), "file_url": "file://" + str(self.png), "loopback_url": loopback_url,
                "metadata_url": "http://169.254.169.254/latest/meta-data/x.png", "network_path": "//host/share/x.png",
                "data": "data:image/png;base64,iVBORw0KGgo="}

    def outcome(self, path, src, headers=None):
        status, body = self.post(path, self.payload(path, src), headers)
        return status, (body.get("error") or {}).get("message", "")

    def test_default_refuses_files_and_internal_urls_and_takes_data(self):
        from serve.server import LOCAL_IMAGE_REFUSED
        src = self.sources()
        for path in self.PATHS:
            for name in ("path", "file_url", "network_path"):
                with self.subTest(path=path, src=name):
                    self.assertEqual(self.outcome(path, src[name]), (400, LOCAL_IMAGE_REFUSED))
            for name in ("loopback_url", "metadata_url"):
                with self.subTest(path=path, src=name):
                    status, msg = self.outcome(path, src[name])
                    self.assertEqual(status, 400, msg)
                    self.assertEqual(msg, "the image URL is not allowed")
            with self.subTest(path=path, src="data"):
                self.assertEqual(self.outcome(path, src["data"])[0], 200)
        self.assertEqual(self.hits, [])
        self.assertNotIn(self.PNG, self.vision.read)            # only the data: picture was read

    def test_opt_in_reads_a_local_file_but_keeps_the_url_guard(self):
        self.svc.allow_local_images = True
        src = self.sources()
        for path in self.PATHS:
            for name in ("path", "file_url"):
                with self.subTest(path=path, src=name):
                    self.assertEqual(self.outcome(path, src[name])[0], 200)
            with self.subTest(path=path, src="network_path"):
                status, msg = self.outcome(path, src["network_path"])
                self.assertEqual(status, 400, msg)
                self.assertIn("network paths", msg)
            for name in ("loopback_url", "metadata_url"):
                with self.subTest(path=path, src=name):
                    self.assertEqual(self.outcome(path, src[name]), (400, "the image URL is not allowed"))
        self.assertEqual(self.hits, [])
        self.assertEqual(self.vision.read.count(self.PNG), 2 * len(self.PATHS))

    def test_opt_in_still_refuses_files_for_remote_or_proxied_requests(self):
        from serve.server import LOCAL_IMAGE_REFUSED
        self.svc.allow_local_images = True
        self.svc.cors_origins = ["*"]
        src = self.sources()
        for headers in ({"Origin": "https://untrusted.example"}, {"X-Strata-Remote": "1"},
                        {"X-Forwarded-For": "203.0.113.5"}, {"CF-Connecting-IP": "203.0.113.5"}):
            for path in self.PATHS:
                with self.subTest(path=path, headers=headers):
                    self.assertEqual(self.outcome(path, src["path"], headers), (400, LOCAL_IMAGE_REFUSED))
                    self.assertEqual(self.outcome(path, src["loopback_url"], headers),
                                     (400, "the image URL is not allowed"))
        self.assertEqual(self.hits, [])
        self.assertNotIn(self.PNG, self.vision.read)


class AllowLocalImagesConfig(unittest.TestCase):
    """--allow-local-images and "allow_local_images" in the config reach the service; a value that is not true or false
    stops the start with a line instead of staying off without a word."""

    def run_main(self, cfg, argv=()):
        import tempfile
        import serve.server as S
        seen = {}

        class Reached(Exception):
            pass

        def fake_serve(svc, host=None, port=None):
            seen["allow"] = svc.allow_local_images
            raise Reached

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(S, "serve", fake_serve), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            try:
                S.main(["--engine", "mock", "--port", "0", "--config", str(p), *argv])
            except Reached:
                pass
        return seen.get("allow"), out.getvalue()

    def test_off_by_default_and_on_by_config_or_flag(self):
        self.assertEqual(self.run_main({})[0], False)
        self.assertEqual(self.run_main({"allow_local_images": False})[0], False)
        allow, out = self.run_main({"allow_local_images": True})
        self.assertIs(allow, True)
        self.assertIn("allow_local_images", out)
        self.assertIs(self.run_main({}, ["--allow-local-images"])[0], True)

    def test_a_value_that_is_not_true_or_false_stops(self):
        for value in ("true", 1, "yes", None, 0, [], {}):
            with self.subTest(value=value), self.assertRaises(SystemExit) as cm:
                self.run_main({"allow_local_images": value})
            self.assertIn("allow_local_images", str(cm.exception.code))


if __name__ == "__main__":
    unittest.main()
