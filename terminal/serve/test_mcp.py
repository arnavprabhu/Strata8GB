"""serve/test_mcp.py - tools from MCP servers (serve/mcp.py) and the web app's tool loop, against the mock engine and
the fake MCP server in serve/mcp_fake_server.py (no GPU, no pack, no MCP SDK).

    python -m unittest serve.test_mcp -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mcp_fake_server as fake  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import MAX_CONCURRENCY_LIMIT, McpCancelled, McpHub, hub_from_config, settings_from  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, mcp_round_workers, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "serve" / "mcp_fake_server.py")
CTX = 8192


def stdio(*args, **extra):
    return {"command": sys.executable, "args": [FAKE, *args], **extra}


def call_script(name, **params):
    """The model's text for one tool call, as Qwen's template asks for it."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"</think>\n\nLet me check.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def multi_call_script(*calls):
    """The model's text for multiple tool calls in a single round."""
    parts = []
    for name, params in calls:
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
        parts.append(f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    return "</think>\n\nLet me check.\n\n" + "\n".join(parts)


class ScriptedEngine(MockEngine):
    """A mock engine with one script per call (the last one repeats): a tool call first, then the answer."""

    def __init__(self, tok, scripts, max_context=CTX, delay_s=0.0):
        super().__init__(tok, list(scripts), max_context=max_context, delay_s=delay_s)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def prompt_text(self, i):
        return bytes(t for t in self.prompts[i] if t < 256).decode("utf-8", "replace")


# ------------------------------------------------------------------------------------------------ the client
class Client(unittest.TestCase):
    """The stdio client against the fake server: start, pagination, calls, errors, crashes, timeouts, the cap."""

    @classmethod
    def setUpClass(cls):
        cls.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        cls.log.close()
        os.environ["FAKE_MCP_LOG"] = cls.log.name
        cls.hub = McpHub({"fake": stdio(), "paged": stdio("--page", "4"), "broken": stdio("--crash-at-start"),
                          "missing": {"command": "strata-no-such-program"}},
                         {"timeout_s": 1.5, "max_result_chars": 1000})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(cls.log.name)

    def test_initialize_and_list_every_page(self):
        s = self.hub.servers["fake"]
        self.assertEqual(s.status, "ready")
        self.assertEqual(s.info["name"], "fake")
        self.assertEqual(s.info["protocol"], "2025-06-18")
        want = [t["name"] for t in fake.TOOLS]
        self.assertEqual([t["name"] for t in s.tools], want)         # 3 pages of 2
        self.assertEqual([t["name"] for t in self.hub.servers["paged"].tools], want)   # 2 pages of 4

    def test_namespaced_openai_tools(self):
        tools = self.hub.openai_tools()
        names = [t["function"]["name"] for t in tools]
        self.assertIn("fake__echo", names)
        self.assertIn("paged__echo", names)
        echo = next(t for t in tools if t["function"]["name"] == "fake__echo")
        self.assertEqual(echo["type"], "function")
        self.assertEqual(echo["function"]["parameters"]["properties"]["text"]["type"], "string")

    def test_a_server_that_fails_is_left_out(self):
        for name, why in (("broken", "missing configuration"), ("missing", "could not start")):
            with self.subTest(name=name):
                s = self.hub.servers[name]
                self.assertEqual(s.status, "failed")
                self.assertIn(why, s.error)
                self.assertFalse([t for t in self.hub.template_tools() if t["name"].startswith(name + "__")])
        st = {s["name"]: s for s in self.hub.status()["servers"]}
        self.assertEqual(st["broken"]["status"], "failed")
        self.assertEqual(st["fake"]["status"], "ready")

    def test_call(self):
        self.hub.routes()
        r = self.hub.call("fake__echo", {"text": "hello wörld"})
        self.assertEqual((r["ok"], r["text"], r["server"], r["tool"]), (True, "hello wörld", "fake", "echo"))
        self.assertEqual(self.hub.call("fake__add", {"a": 2, "b": 40})["text"], "42")

    def test_errors_become_text(self):
        self.hub.routes()
        r = self.hub.call("fake__fail", {})                         # the tool's own error (isError)
        self.assertFalse(r["ok"])
        self.assertEqual(r["text"], "error: it failed on purpose")
        r = self.hub.call("nobody__nothing", {})                    # not a tool at all
        self.assertTrue(r["text"].startswith("error: there is no tool"))
        # a JSON-RPC error from the server
        s = self.hub.servers["fake"]
        with self.assertRaises(Exception) as ctx:
            s.call("no-such-tool", {}, 5)
        self.assertIn("unknown tool", str(ctx.exception))

    def test_timeout(self):
        self.hub.routes()
        t0 = time.monotonic()
        r = self.hub.call("fake__sleep", {"seconds": 5})
        self.assertLess(time.monotonic() - t0, 4)
        self.assertFalse(r["ok"])
        self.assertIn("timed out after 1.5 s", r["text"])
        self.assertEqual(self.hub.call("fake__echo", {"text": "still here"})["text"], "still here")

    def test_truncation(self):
        self.hub.routes()
        r = self.hub.call("fake__big", {"n": 50000})
        self.assertTrue(r["ok"])
        self.assertTrue(r["truncated"])
        self.assertEqual(r["chars"], 50000)
        self.assertTrue(r["text"].startswith("y" * 1000 + "\n\n[... truncated"))
        self.assertIn("50,000 characters", r["text"])
        self.assertLess(len(r["text"]), 1200)

    def test_crash_mid_call_then_restart(self):
        hub = McpHub({"solo": stdio()}, {"timeout_s": 5})
        hub.start(wait=True)
        try:
            hub.routes()
            r = hub.call("solo__die", {})
            self.assertFalse(r["ok"])
            self.assertIn("the server stopped", r["text"])
            self.assertIn("dying on purpose", r["text"])
            self.assertEqual(hub.servers["solo"].status, "stopped")
            self.assertIn("solo__echo", hub.routes())                # its tools stay: the next call restarts it
            self.assertEqual(hub.call("solo__echo", {"text": "back"})["text"], "back")
            self.assertEqual(hub.servers["solo"].status, "ready")
        finally:
            hub.close()

    def test_cancel(self):
        self.hub.routes()
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.monotonic()
        with self.assertRaises(McpCancelled):
            self.hub.call("fake__sleep", {"seconds": 1.2}, cancel)
        self.assertLess(time.monotonic() - t0, 1.0)
        time.sleep(0.3)
        seen = [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]
        self.assertTrue(any("cancelled" in e for e in seen), seen)   # notifications/cancelled reached the server


class HttpClient(unittest.TestCase):
    """Streamable HTTP: JSON answers, an event-stream answer, the session id."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = fake.http_server(0)
        url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/mcp"
        cls.hub = McpHub({"web": {"url": url}, "down": {"url": "http://127.0.0.1:9/mcp"}}, {"timeout_s": 1.5})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_list_and_call(self):
        s = self.hub.servers["web"]
        self.assertEqual(s.status, "ready", s.error)
        self.assertEqual(len(s.tools), len(fake.TOOLS))             # pages, with the session id on each request
        self.assertEqual(s.transport.session, "s-1")
        self.hub.routes()
        self.assertEqual(self.hub.call("web__echo", {"text": "over http"})["text"], "over http")   # event stream
        self.assertEqual(self.hub.call("web__fail", {})["text"], "error: it failed on purpose")

    def test_timeout_and_unreachable(self):
        self.hub.routes()
        r = self.hub.call("web__sleep", {"seconds": 4})
        self.assertIn("timed out", r["text"])
        self.assertEqual(self.hub.servers["down"].status, "failed")
        self.assertIn("could not reach", self.hub.servers["down"].error)


class HttpSessionRestart(unittest.TestCase):
    """#6014: an HTTP server restarted under a running engine (UE5's editor) forgets the session.  The next call starts
    a new session (initialize + initialized) and runs once, whether the server says so with a 404 or with a JSON-RPC
    "-32600 Unknown session id ...; client should reinitialize" in a 400 or a 200.  Nothing runs twice."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        self.old_log = os.environ.get("FAKE_MCP_LOG")
        os.environ["FAKE_MCP_LOG"] = self.log.name

    def tearDown(self):
        if self.old_log is None:
            os.environ.pop("FAKE_MCP_LOG", None)
        else:
            os.environ["FAKE_MCP_LOG"] = self.old_log
        os.unlink(self.log.name)

    def events(self):
        return [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]

    def hub_for(self, mode, timeout_s=5.0):
        httpd = fake.http_server(0, unknown_session=mode)
        hub = McpHub({"web": {"url": f"http://127.0.0.1:{httpd.server_address[1]}/mcp"}}, {"timeout_s": timeout_s})
        hub.start(wait=True)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(hub.close)
        hub.routes()
        return httpd, hub

    def test_a_restarted_server_gets_a_new_session_and_the_call_runs_once(self):
        for mode in ("404", "jsonrpc-400", "jsonrpc-200"):
            with self.subTest(mode=mode):
                httpd, hub = self.hub_for(mode)
                self.assertEqual(hub.call("web__echo", {"text": "before"})["text"], "before")
                first = hub.servers["web"].transport.session
                httpd.restart()
                open(self.log.name, "w").close()
                r = hub.call("web__echo", {"text": "after"})
                self.assertTrue(r["ok"], r["text"])
                self.assertEqual(r["text"], "after")
                self.assertNotEqual(hub.servers["web"].transport.session, first)
                self.assertEqual(hub.servers["web"].status, "ready")
                seen = self.events()
                self.assertEqual(sum(1 for e in seen if e.get("call") == "echo"), 1, seen)
                self.assertEqual(sum(1 for e in seen if "initialize" in e), 1, seen)

    def test_two_callers_at_once_start_one_session(self):
        httpd, hub = self.hub_for("jsonrpc-200")
        httpd.restart()
        open(self.log.name, "w").close()
        out = {}
        threads = [threading.Thread(target=lambda k=k: out.__setitem__(k, hub.call("web__echo", {"text": k})))
                   for k in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        self.assertEqual({k: v["text"] for k, v in out.items()}, {"a": "a", "b": "b"})
        seen = self.events()
        self.assertEqual(sum(1 for e in seen if "initialize" in e), 1, seen)
        self.assertEqual(sum(1 for e in seen if e.get("call") == "echo"), 2, seen)

    def test_a_server_that_keeps_forgetting_is_not_retried_for_ever(self):
        httpd, hub = self.hub_for("jsonrpc-200")
        httpd.restart()
        httpd.forget_sessions = True
        open(self.log.name, "w").close()
        r = hub.call("web__echo", {"text": "x"})
        self.assertFalse(r["ok"])
        seen = self.events()
        self.assertEqual(sum(1 for e in seen if e.get("call") == "echo"), 0, seen)
        self.assertLessEqual(sum(1 for e in seen if "initialize" in e), 1, seen)

    def test_other_errors_do_not_start_a_new_session_or_run_again(self):
        httpd, hub = self.hub_for("jsonrpc-200", timeout_s=1.0)
        first = hub.servers["web"].transport.session
        open(self.log.name, "w").close()
        self.assertEqual(hub.call("web__fail", {})["text"], "error: it failed on purpose")
        self.assertIn("timed out", hub.call("web__sleep", {"seconds": 2})["text"])     # an answer lost after the work
        time.sleep(1.2)                                                                # let the slow call finish
        seen = self.events()
        self.assertEqual([e.get("call") for e in seen if "call" in e], ["fail", "sleep"], seen)
        self.assertFalse(any("initialize" in e for e in seen), seen)
        self.assertEqual(hub.servers["web"].transport.session, first)


class Config(unittest.TestCase):
    def test_both_spellings_and_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claude_desktop_config.json")
            Path(path).write_text(json.dumps({"mcpServers": {"b": {"url": "http://x/mcp"}, "a": stdio()}}),
                                  encoding="utf-8")
            hub = hub_from_config({"mcp_servers": {"a": {"command": "old"}},
                                   "mcpServers": {"c": stdio(), "off": {"command": "x", "disabled": True}},
                                   "mcp": {"timeout_s": 5, "max_result_chars": 100, "max_rounds": 3}}, path)
            self.assertEqual(sorted(hub.servers), ["a", "b", "c"])
            self.assertEqual(hub.servers["a"].cfg["command"], sys.executable)   # the file wins a name clash
            self.assertEqual(hub.servers["b"].kind, "http")
            self.assertEqual((hub.settings["timeout_s"], hub.settings["max_result_chars"], hub.settings["max_rounds"]),
                             (5.0, 100, 3))
        self.assertIsNone(hub_from_config({}))
        self.assertEqual(McpHub({}).settings["max_result_chars"], 20000)

    def test_bad_entries_stop_the_start(self):
        for cfg in ({"mcp_servers": {"x": {}}}, {"mcp_servers": {"x": {"command": "a", "args": "b"}}},
                    {"mcp_servers": ["x"]}, {"mcpServers": {"x": {"url": "http://a", "type": "sse"}}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"timeout_s": 0}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"max_rounds": 1.5}}):
            with self.subTest(cfg=cfg), self.assertRaises(SystemExit):
                hub_from_config(cfg)
        with self.assertRaises(SystemExit):
            hub_from_config({}, os.path.join(tempfile.gettempdir(), "strata-no-such-mcp.json"))

    def test_max_concurrency(self):
        """mcp.max_concurrency reaches the hub (it used to be dropped as an unknown key); unset means 1, sequential."""
        servers = {"mcp_servers": {"x": {"command": "a"}}}
        self.assertEqual(hub_from_config(servers).settings["max_concurrency"], 1)
        self.assertEqual(McpHub({}).settings["max_concurrency"], 1)
        for value, want in ((1, 1), (4, 4), (4.0, 4), (MAX_CONCURRENCY_LIMIT, MAX_CONCURRENCY_LIMIT)):
            with self.subTest(value=value):
                self.assertEqual(settings_from({"mcp": {"max_concurrency": value}}), {"max_concurrency": want})
                hub = hub_from_config({**servers, "mcp": {"max_concurrency": value}})
                self.assertEqual(hub.settings["max_concurrency"], want)
                self.assertIs(type(hub.settings["max_concurrency"]), int)
        for value in (0, -1, 1.5, MAX_CONCURRENCY_LIMIT + 1, 1000, True, False, "4", None, [2]):
            with self.subTest(value=value), self.assertRaises(SystemExit) as ctx:
                hub_from_config({**servers, "mcp": {"max_concurrency": value}})
            self.assertIn("mcp.max_concurrency", str(ctx.exception))

    def test_round_workers(self):
        """The pool size: the setting, never more than the round's calls or the limit; anything odd runs sequentially."""
        self.assertEqual(mcp_round_workers({}, 5), 1)
        self.assertEqual(mcp_round_workers({"max_concurrency": 1}, 5), 1)
        self.assertEqual(mcp_round_workers({"max_concurrency": 4}, 8), 4)
        self.assertEqual(mcp_round_workers({"max_concurrency": 4}, 2), 2)
        self.assertEqual(mcp_round_workers({"max_concurrency": 4}, 1), 1)
        self.assertEqual(mcp_round_workers({"max_concurrency": 999}, 999), MAX_CONCURRENCY_LIMIT)
        for odd in (None, 0, -3, 2.5, True, "8"):
            self.assertEqual(mcp_round_workers({"max_concurrency": odd}, 8), 1, odd)


# ------------------------------------------------------------------------------------------------ the tool loop
class ToolLoop(unittest.TestCase):
    """The web app's chat (`"strata_mcp": true`): the model calls an MCP tool, the server runs it and the model
    answers with its result; plain API requests never see the MCP tools."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio(), "broken": stdio("--crash-at-start")},
                          {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]

    def use_config(self, **mcp):
        """Replace the hub with one built the way `strata serve` builds it: a run config's mcp_servers and mcp block."""
        self.hub.close()
        self.hub = hub_from_config({"mcp_servers": {"fake": stdio(), "broken": stdio("--crash-at-start")},
                                    "mcp": {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2, **mcp}})
        self.hub.start(wait=True)

    def logged(self):
        return [json.loads(line) for line in Path(self.log.name).read_text().splitlines() if line.strip()]
        os.unlink(self.log.name)

    def start(self, *scripts, delay_s=0.0):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts), delay_s=delay_s)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body, headers=None, stream=True):
        body = {"model": "m", "messages": [{"role": "user", "content": "check it"}], "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode()
                return r.status, text
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    @staticmethod
    def chunks(text):
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]

    def test_tool_call_then_answer(self):
        self.start(call_script("fake__echo", text="hello from the tool"), "</think>\n\nThe tool said hello.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start", "call", "result"])
        self.assertEqual(mcp[1]["arguments"], {"text": "hello from the tool"})
        self.assertEqual((mcp[1]["server"], mcp[1]["tool"]), ("fake", "echo"))
        self.assertEqual((mcp[2]["ok"], mcp[2]["text"]), (True, "hello from the tool"))
        self.assertEqual(len({m["id"] for m in mcp}), 1)
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in cs)
        self.assertEqual(content, "Let me check.The tool said hello.")
        self.assertFalse([c for c in cs if c["choices"][0]["delta"].get("tool_calls")])   # nothing for the client to run
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.prompts), 2)
        first, second = self.engine.prompt_text(0), self.engine.prompt_text(1)
        self.assertIn('"name": "fake__echo"', first)                 # the MCP tools are in the prompt
        self.assertNotIn("broken__", first)                          # the server that failed is left out
        self.assertIn("<function=fake__echo>\n<parameter=text>\nhello from the tool\n</parameter>", second)
        self.assertIn("<tool_response>\nhello from the tool\n</tool_response>", second)
        self.assertEqual(cs[-1]["usage"]["prompt_tokens"], len(self.engine.prompts[1]))

    def test_a_call_the_output_ends_inside_is_not_run(self):
        """#211: the model's turn ends inside an MCP call: nothing runs (it used to run with no arguments)."""
        script = call_script("fake__echo", text="hello from the tool")
        self.start(script[:script.index("from the tool")], "</think>\n\nnever")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start"])        # the web app shows it as "Not run" at the end
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn('"call"', Path(self.log.name).read_text())    # nothing ran
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")

    def test_non_stream(self):
        self.start(call_script("fake__add", a=2, b=3), "</think>\n\n5.")
        code, text = self.post({"strata_mcp": True}, stream=False)
        self.assertEqual(code, 200, text)
        msg = json.loads(text)["choices"][0]["message"]
        self.assertEqual(msg["content"], "Let me check.5.")
        self.assertEqual(msg["strata_mcp"][-1]["text"], "5")

    def test_plain_requests_get_no_mcp_tools(self):
        self.start(call_script("fake__echo", text="x"), "</think>\n\nnever")
        code, text = self.post({})
        self.assertEqual(code, 200, text)
        self.assertNotIn("fake__echo", self.engine.prompt_text(0))
        cs = self.chunks(text)
        self.assertFalse([c for c in cs if "strata_mcp" in c])
        # #3075: a request that declared no tools gets no tool call back; the call is the text it was written as
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertFalse([tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []])
        self.assertIn("<function=fake__echo>", "".join(c["choices"][0]["delta"].get("content") or "" for c in cs))
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn('"call"', Path(self.log.name).read_text())    # nothing ran
        for req in ({"strata_mcp": "yes"}, {"strata_mcp": 1}):         # only a real true opts in
            self.post(req)
            self.assertNotIn("fake__echo", self.engine.prompt_text(-1))

    def test_own_tools_still_go_to_the_client(self):
        own = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
            "q": {"type": "string"}}}}}]
        self.start(call_script("lookup", q="x"), "</think>\n\nnever")
        code, text = self.post({"strata_mcp": True, "tools": own})
        cs = self.chunks(text)
        calls = [tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []]
        self.assertEqual(calls[0]["function"]["name"], "lookup")
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn('"name": "lookup"', self.engine.prompt_text(0))
        self.assertIn('"name": "fake__echo"', self.engine.prompt_text(0))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_tool_error_is_a_result(self):
        self.start(call_script("fake__fail"), "</think>\n\nIt failed.")
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual((mcp[-1]["ok"], mcp[-1]["text"]), (False, "error: it failed on purpose"))
        self.assertIn("<tool_response>\nerror: it failed on purpose\n</tool_response>", self.engine.prompt_text(1))
        self.assertEqual(self.chunks(text)[-1]["choices"][0]["finish_reason"], "stop")

    def test_truncated_for_the_model(self):
        self.start(call_script("fake__big", n=3000), "</think>\n\nLong.")
        self.post({"strata_mcp": True})
        second = self.engine.prompt_text(1)
        self.assertIn("y" * 500 + "\n\n[... truncated: the tool returned 3,000 characters", second)
        self.assertNotIn("y" * 501, second)

    def test_max_rounds(self):
        self.start(call_script("fake__echo", text="first result"),
                   call_script("fake__echo", text="second result"), "</think>\n\nSummary of both results.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [chunk["strata_mcp"] for chunk in chunks if "strata_mcp" in chunk]
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertEqual(sum(m["event"] == "call" for m in mcp), 2)
        self.assertIn({"event": "limit", "max_rounds": 2}, mcp)
        self.assertFalse(any(m.get("skipped") for m in mcp))
        self.assertIn("Summary of both results.", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                        for chunk in chunks))
        final_prompt = self.engine.prompt_text(2)
        self.assertIn("<tool_response>\nfirst result\n</tool_response>", final_prompt)
        self.assertIn("<tool_response>\nsecond result\n</tool_response>", final_prompt)
        self.assertIn("No tools are available for this final reply", final_prompt)
        self.assertNotIn("<tools>", final_prompt)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens"], len(self.engine.prompts[2]))

    def test_max_rounds_non_stream_with_existing_system(self):
        self.hub.settings["max_rounds"] = 1
        self.start(call_script("fake__add", a=2, b=3), "</think>\n\nThe result is 5.")
        code, text = self.post({"strata_mcp": True, "messages": [
            {"role": "system", "content": "Keep answers concise."},
            {"role": "developer", "content": "Use the provided evidence."},
            {"role": "user", "content": "Add 2 and 3."}]}, stream=False)
        self.assertEqual(code, 200, text)
        response = json.loads(text)
        self.assertIn("The result is 5.", response["choices"][0]["message"]["content"])
        final_prompt = self.engine.prompt_text(1)
        self.assertIn("Keep answers concise.", final_prompt)
        self.assertIn("Use the provided evidence.", final_prompt)
        self.assertIn("<tool_response>\n5\n</tool_response>", final_prompt)
        self.assertNotIn("<tools>", final_prompt)

    def test_max_rounds_counts_rounds_with_multiple_calls(self):
        self.hub.settings["max_rounds"] = 1
        self.start(call_script("fake__echo", text="source A") + "\n" +
                   call_script("fake__echo", text="source B"), "</think>\n\nBoth sources agree.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [chunk["strata_mcp"] for chunk in chunks if "strata_mcp" in chunk]
        calls = [event for event in mcp if event["event"] == "call"]
        self.assertEqual([event["round"] for event in calls], [1, 1])
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn("<tool_response>\nsource A\n</tool_response>", self.engine.prompt_text(1))
        self.assertIn("<tool_response>\nsource B\n</tool_response>", self.engine.prompt_text(1))
        self.assertIn("Both sources agree.", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                  for chunk in chunks))

    def test_sixteen_rounds_then_final_answer(self):
        self.hub.settings["max_rounds"] = 16
        scripts = [call_script("fake__echo", text=f"source {index}") for index in range(16)]
        self.start(*scripts, "</think>\n\nSummary after sixteen rounds.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [chunk["strata_mcp"] for chunk in chunks if "strata_mcp" in chunk]
        self.assertEqual(sum(event["event"] == "call" for event in mcp), 16)
        self.assertIn({"event": "limit", "max_rounds": 16}, mcp)
        self.assertEqual(len(self.engine.prompts), 17)
        final_prompt = self.engine.prompt_text(16)
        self.assertIn("<tool_response>\nsource 0\n</tool_response>", final_prompt)
        self.assertIn("<tool_response>\nsource 15\n</tool_response>", final_prompt)
        self.assertNotIn("<tools>", final_prompt)
        self.assertIn("Summary after sixteen rounds.", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                              for chunk in chunks))

    def test_max_rounds_preserves_errors_and_disables_client_tools(self):
        self.hub.settings["max_rounds"] = 1
        own = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        self.start(call_script("fake__fail"), "</think>\n\nThe source failed; here is what is known.")
        code, text = self.post({"strata_mcp": True, "tools": own})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        self.assertFalse(any(chunk["choices"][0]["delta"].get("tool_calls") for chunk in chunks))
        self.assertIn("error: it failed on purpose", self.engine.prompt_text(1))
        self.assertNotIn("<tools>", self.engine.prompt_text(1))
        self.assertIn("here is what is known", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                     for chunk in chunks))

    def test_max_rounds_does_not_execute_more_calls(self):
        self.hub.settings["max_rounds"] = 1
        self.start(call_script("fake__echo", text="known"), call_script("fake__echo", text="must not run"))
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        self.assertEqual(len(self.engine.prompts), 2)
        mcp = [chunk["strata_mcp"] for chunk in self.chunks(text) if "strata_mcp" in chunk]
        self.assertEqual(sum(event["event"] == "call" for event in mcp), 1)
        self.assertNotIn("must not run", Path(self.log.name).read_text())

    def test_stop_during_a_tool(self):
        """Closing the connection while a slow tool runs stops the tool (notifications/cancelled) and the loop."""
        self.start(call_script("fake__sleep", seconds=8), "</think>\n\nnever")
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True, "strata_mcp": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        for raw in r:
            if b'"event": "call"' in raw:
                break
        r.close()                                                    # the web app's Stop aborts the fetch
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and "cancelled" not in Path(self.log.name).read_text():
            time.sleep(0.1)
        self.assertIn("cancelled", Path(self.log.name).read_text())
        self.assertLess(time.monotonic() - t0, 6)
        time.sleep(0.5)
        self.assertEqual(len(self.engine.prompts), 1)                # no second round
        self.assertFalse(self.svc.status["busy"])

    def test_default_runs_a_round_sequentially(self):
        """No mcp.max_concurrency: a round's calls run one after another, each call announced right before its result,
        exactly as before the setting existed."""
        self.use_config()
        self.assertEqual(self.hub.settings["max_concurrency"], 1)
        script = multi_call_script(("fake__sleep", {"seconds": 0.3}), ("fake__echo", {"text": "second"}),
                                   ("fake__sleep", {"seconds": 0.3}))
        self.start(script, "</think>\n\nIn order.")
        t0 = time.monotonic()
        code, text = self.post({"strata_mcp": True})
        elapsed = time.monotonic() - t0
        self.assertEqual(code, 200, text)
        self.assertGreaterEqual(elapsed, 0.6, "two 0.3 s sleeps ran at the same time")
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp],
                         ["start", "start", "start", "call", "result", "call", "result", "call", "result"])
        ids = [m["id"] for m in mcp if m["event"] == "start"]
        self.assertEqual([m["id"] for m in mcp if m["event"] in ("call", "result")],
                         [ids[0], ids[0], ids[1], ids[1], ids[2], ids[2]])
        self.assertEqual([e["call"] for e in self.logged() if "call" in e], ["sleep", "echo", "sleep"])
        second = self.engine.prompt_text(1)
        self.assertLess(second.index("<tool_response>\nslept\n</tool_response>"),
                        second.index("<tool_response>\nsecond\n</tool_response>"))

    def test_default_stop_skips_the_rest_of_the_round(self):
        """No mcp.max_concurrency: Stop during the first of two calls cancels it and the second never starts."""
        self.use_config()
        self.start(multi_call_script(("fake__sleep", {"seconds": 8}), ("fake__echo", {"text": "never"})),
                   "</think>\n\nnever")
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True, "strata_mcp": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        calls = 0
        for raw in r:
            calls += b'"event": "call"' in raw
            if calls:
                break
        r.close()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and not any("cancelled" in e for e in self.logged()):
            time.sleep(0.1)
        self.assertTrue(any("cancelled" in e for e in self.logged()))
        time.sleep(0.5)
        self.assertEqual([e["call"] for e in self.logged() if "call" in e], ["sleep"])
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertFalse(self.svc.status["busy"])

    def test_parallel_errors_keep_their_place(self):
        """mcp.max_concurrency 4: failing tools give error results in their own place while the other calls succeed;
        the model reads all of them in call order and the turn goes on."""
        self.use_config(max_concurrency=4)
        script = multi_call_script(("fake__sleep", {"seconds": 0.3}), ("fake__fail", {}),
                                   ("fake__fail", {}), ("fake__echo", {"text": "fine"}))
        self.start(script, "</think>\n\nMixed.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        call_ids = [m["id"] for m in mcp if m["event"] == "call"]
        results = {m["id"]: m for m in mcp if m["event"] == "result"}
        self.assertEqual(len(call_ids), 4)
        self.assertEqual([results[i]["ok"] for i in call_ids], [True, False, False, True])
        self.assertIn("failed on purpose", results[call_ids[1]]["text"])
        self.assertIn("failed on purpose", results[call_ids[2]]["text"])
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        second = self.engine.prompt_text(1)
        self.assertEqual(second.count("<tool_response>\nerror: it failed on purpose"), 2)
        order = [second.index("<tool_response>\nslept"), second.index("<tool_response>\nerror: it failed on purpose"),
                 second.rindex("<tool_response>\nerror: it failed on purpose"), second.index("<tool_response>\nfine")]
        self.assertEqual(order, sorted(order))
        self.assertIn("Mixed.", "".join(c["choices"][0]["delta"].get("content") or "" for c in cs))

    def test_parallel_tool_calls_speedup_stdio_and_http(self):
        """mcp.max_concurrency 8: eight 0.25 s calls in one round run concurrently (well under sequential ~2.0 s) on
        stdio and HTTP."""
        self.use_config(max_concurrency=8)
        script = multi_call_script(*[("fake__sleep", {"seconds": 0.25}) for _ in range(8)])
        self.start(script, "</think>\n\nAll eight finished.")
        t0 = time.monotonic()
        code, text = self.post({"strata_mcp": True})
        elapsed = time.monotonic() - t0
        self.assertEqual(code, 200, text)
        self.assertLess(elapsed, 1.3, f"expected parallel speedup over ~2.0 s sequential, took {elapsed:.3f} s")
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        events = [m["event"] for m in mcp]
        first_result = events.index("result")
        self.assertEqual(events[:first_result].count("call"), 8)     # all calls announced before first result
        self.assertEqual(events.count("result"), 8)

        # Also verify Streamable HTTP transport runs the 8 calls in parallel.
        http_mcp = fake.http_server(0)
        http_hub = hub_from_config({"mcp_servers": {"web": {"url": f"http://127.0.0.1:{http_mcp.server_address[1]}/mcp"}},
                                    "mcp": {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2,
                                            "max_concurrency": 8}})
        http_hub.start(wait=True)
        http_srv = None
        try:
            tok = ByteTokenizer()
            http_script = multi_call_script(*[("web__sleep", {"seconds": 0.25}) for _ in range(8)])
            svc = Service(ScriptedEngine(tok, [http_script, "</think>\n\nDone."]), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
            svc.mcp = http_hub
            http_srv = serve(svc, port=0)
            req = urllib.request.Request(
                f"http://127.0.0.1:{http_srv.server_address[1]}/v1/chat/completions",
                data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}],
                                 "stream": True, "strata_mcp": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=30) as r:
                http_text = r.read().decode()
            http_elapsed = time.monotonic() - t0
            self.assertLess(http_elapsed, 1.3,
                            f"expected HTTP parallel speedup over ~2.0 s sequential, took {http_elapsed:.3f} s")
            http_mcp_events = [c["strata_mcp"] for c in self.chunks(http_text) if "strata_mcp" in c]
            self.assertEqual(sum(m["event"] == "result" and m["ok"] for m in http_mcp_events), 8)
        finally:
            if http_srv:
                http_srv.shutdown()
                http_srv.server_close()
            http_hub.close()
            http_mcp.shutdown()
            http_mcp.server_close()

    def test_parallel_tool_results_preserve_call_order(self):
        """mcp.max_concurrency 3: fast calls finish and stream their result first, while the model sees
        <tool_response> in original call order."""
        self.use_config(max_concurrency=3)
        script = multi_call_script(
            ("fake__sleep", {"seconds": 0.35}),
            ("fake__echo", {"text": "fast-second"}),
            ("fake__add", {"a": 20, "b": 22}),
        )
        self.start(script, "</think>\n\nOrdered answer.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        call_ids = [m["id"] for m in mcp if m["event"] == "call"]
        result_events = [m for m in mcp if m["event"] == "result"]
        self.assertEqual(len(call_ids), 3)
        self.assertEqual(len(result_events), 3)
        # The fast calls finish before the 0.35 s sleep call.
        self.assertNotEqual(result_events[0]["id"], call_ids[0])
        self.assertEqual(result_events[-1]["id"], call_ids[0])
        # The model prompt still receives tool_response blocks in exact positional call order.
        second = self.engine.prompt_text(1)
        pos_sleep = second.index("<tool_response>\nslept\n</tool_response>")
        pos_echo = second.index("<tool_response>\nfast-second\n</tool_response>")
        pos_add = second.index("<tool_response>\n42\n</tool_response>")
        self.assertLess(pos_sleep, pos_echo)
        self.assertLess(pos_echo, pos_add)

    def test_stop_during_parallel_tools(self):
        """mcp.max_concurrency 2: closing SSE during parallel slow calls cancels active calls, skips queued ones, and
        stops the loop."""
        self.use_config(max_concurrency=2)
        script = multi_call_script(*[("fake__sleep", {"seconds": 8}) for _ in range(4)])
        self.start(script, "</think>\n\nnever")
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True, "strata_mcp": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        seen_calls = 0
        for raw in r:
            if b'"event": "call"' in raw:
                seen_calls += 1
                if seen_calls == 4:
                    break
        self.assertEqual(seen_calls, 4)
        # Give the 2 active workers a brief moment to send tools/call before disconnecting.
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 2.0:
            logged = [json.loads(line) for line in Path(self.log.name).read_text().splitlines() if line.strip()]
            if sum(1 for e in logged if e.get("call") == "sleep") >= 2:
                break
            time.sleep(0.05)
        r.close()
        t0 = time.monotonic()
        cancelled_count = 0
        while time.monotonic() - t0 < 6:
            logged = [json.loads(line) for line in Path(self.log.name).read_text().splitlines() if line.strip()]
            cancelled_count = sum(1 for e in logged if "cancelled" in e)
            if cancelled_count >= 2:
                break
            time.sleep(0.1)
        self.assertGreaterEqual(cancelled_count, 2)
        self.assertLess(time.monotonic() - t0, 6)
        time.sleep(0.5)
        logged = [json.loads(line) for line in Path(self.log.name).read_text().splitlines() if line.strip()]
        self.assertLessEqual(sum(1 for e in logged if e.get("call") == "sleep"), 2)  # queued calls were skipped
        self.assertEqual(len(self.engine.prompts), 1)                                # no second round
        self.assertFalse(self.svc.status["busy"])

    def test_parallel_heartbeat_and_event_ids(self):
        """mcp.max_concurrency 2: slow parallel tools emit : keep-alive comments and match start/call/result IDs in
        stream & non-stream."""
        self.use_config(max_concurrency=2)
        script = multi_call_script(
            ("fake__sleep", {"seconds": 1.35}),
            ("fake__sleep", {"seconds": 1.35}),
        )
        self.start(script, "</think>\n\nBoth slept.")
        t0 = time.monotonic()
        code, text = self.post({"strata_mcp": True}, stream=True)
        elapsed = time.monotonic() - t0
        self.assertEqual(code, 200, text)
        self.assertLess(elapsed, 2.3, f"expected parallel execution of two 1.35 s sleeps, took {elapsed:.3f} s")
        self.assertIn(": keep-alive\n\n", text)
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        start_ids = [m["id"] for m in mcp if m["event"] == "start"]
        call_ids = [m["id"] for m in mcp if m["event"] == "call"]
        result_ids = [m["id"] for m in mcp if m["event"] == "result"]
        self.assertEqual(len(start_ids), 2)
        self.assertEqual(start_ids, call_ids)
        self.assertEqual(set(start_ids), set(result_ids))

        # Non-streaming mode collects all strata_mcp events with matching IDs and preserves prompt order.
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd = None
        ns_script = multi_call_script(
            ("fake__sleep", {"seconds": 0.25}),
            ("fake__echo", {"text": "nonstream-fast"}),
        )
        self.start(ns_script, "</think>\n\nCollected.")
        code, text = self.post({"strata_mcp": True}, stream=False)
        self.assertEqual(code, 200, text)
        msg = json.loads(text)["choices"][0]["message"]
        ns_mcp = msg["strata_mcp"]
        ns_starts = [m["id"] for m in ns_mcp if m["event"] == "start"]
        ns_calls = [m["id"] for m in ns_mcp if m["event"] == "call"]
        ns_results = [m["id"] for m in ns_mcp if m["event"] == "result"]
        self.assertEqual(len(ns_starts), 2)
        self.assertEqual(ns_starts, ns_calls)
        self.assertEqual(set(ns_starts), set(ns_results))
        second = self.engine.prompt_text(1)
        self.assertLess(second.index("<tool_response>\nslept\n</tool_response>"),
                        second.index("<tool_response>\nnonstream-fast\n</tool_response>"))

    def test_only_from_the_app_s_own_page(self):
        self.start("</think>\n\nhi")
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
            headers={"Content-Type": "text/plain"})                  # a cross-site "simple" request
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 415)
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.engine.prompts, [])
        host = self.base.split("://", 1)[1]
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://" + host})
        self.assertEqual(code, 200)

    def test_get_mcp(self):
        self.start("</think>\n\nhi")
        with urllib.request.urlopen(self.base + "/mcp", timeout=10) as r:
            st = json.loads(r.read())
        servers = {s["name"]: s for s in st["servers"]}
        self.assertEqual(servers["fake"]["status"], "ready")
        self.assertEqual(servers["fake"]["transport"], "stdio")
        self.assertIn("fake__echo", [t["name"] for t in servers["fake"]["tools"]])
        self.assertEqual(servers["broken"]["status"], "failed")
        self.assertIn("missing configuration", servers["broken"]["error"])
        self.assertEqual(st["tools"], len(fake.TOOLS))
        self.assertEqual(st["settings"]["max_rounds"], 2)
        self.svc.api_key = "k"
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/mcp", timeout=10)
        self.svc.api_key = ""


class NoServers(unittest.TestCase):
    def test_opt_in_without_servers_is_a_plain_chat(self):
        tok = ByteTokenizer()
        svc = Service(ScriptedEngine(tok, ["</think>\n\nhi"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            with urllib.request.urlopen(base + "/mcp", timeout=10) as r:
                self.assertEqual(json.loads(r.read()), {"servers": [], "tools": 0})
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(
                {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "hi")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
