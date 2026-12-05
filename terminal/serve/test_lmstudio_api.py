"""serve/test_lmstudio_api.py - LM Studio's routes (opt-in "lmstudio_api") and the request monitor kept to this PC.

With the run config's "lmstudio_api" the server also answers LM Studio's own addresses (GET /api/v0/models,
POST /api/v0/chat/completions, /api/v0/completions) and the plain text completion route (/v1/completions); without it
those paths stay 404, as before. "api_monitor_local" keeps /api-monitor and /api/requests to requests from this PC.

Runs against the mock engine: no GPU, no model, no network.

    python -m unittest serve.test_lmstudio_api -v
"""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, make_handler, serve  # noqa: E402
from serve.server_parts import lmstudio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INFO = {"arch": "qwen4exp", "quantization": "Q4_K_M", "publisher": "OpenUncensored", "max_context_length": 262144}


class Running(unittest.TestCase):
    lm = None                                   # the Service's lmstudio_api for this class

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello there", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.lmstudio_api = cls.lm
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def call(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            c.request(method, path, body=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            return r.status, r.getheader("Content-Type") or "", raw
        finally:
            c.close()

    def json_call(self, method, path, body=None):
        code, _, raw = self.call(method, path, body)
        return code, json.loads(raw or b"{}")

    def events(self, path, body):
        code, kind, raw = self.call("POST", path, {**body, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", kind)
        lines = [x[6:] for x in raw.decode().split("\n") if x.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        return [json.loads(x) for x in lines[:-1]]


class Off(Running):
    """Without the key nothing changes: LM Studio's paths and /v1/completions are 404."""

    def test_the_paths_are_not_there(self):
        self.assertEqual(self.json_call("GET", "/api/v0/models")[0], 404)
        chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        self.assertEqual(self.json_call("POST", "/api/v0/chat/completions", chat)[0], 404)
        self.assertEqual(self.json_call("POST", "/v1/completions", {"prompt": "hi"})[0], 404)
        self.assertEqual(self.json_call("POST", "/v1/embeddings", {"input": "hi"})[0], 404)

    def test_chat_has_no_stats(self):
        code, body = self.json_call("POST", "/v1/chat/completions",
                                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32})
        self.assertEqual(code, 200)
        self.assertNotIn("stats", body)


class On(Running):
    lm = dict(INFO)

    def test_models_list(self):
        code, body = self.json_call("GET", "/api/v0/models")
        self.assertEqual(code, 200)
        self.assertEqual(body["object"], "list")
        m = body["data"][0]
        self.assertEqual((m["id"], m["type"], m["arch"], m["quantization"], m["publisher"], m["compatibility_type"]),
                         (self.svc.model, "llm", "qwen4exp", "Q4_K_M", "OpenUncensored", "gguf"))
        self.assertEqual(m["max_context_length"], 262144)
        self.assertEqual(m["loaded_context_length"], self.svc.reported_ctx())
        self.assertIn(m["state"], ("loaded", "not-loaded"))
        code, one = self.json_call("GET", "/api/v0/models/" + self.svc.model)
        self.assertEqual((code, one["id"]), (200, self.svc.model))
        self.assertEqual(self.json_call("GET", "/api/v0/models/nope")[0], 404)

    def test_chat_completion_with_stats(self):
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64,
               "chat_template_kwargs": {"enable_thinking": False}}       # the mock's words are then the answer
        code, body = self.json_call("POST", "/api/v0/chat/completions", req)
        self.assertEqual(code, 200)
        self.assertEqual(body["object"], "chat.completion")
        self.assertIn("hello there", body["choices"][0]["message"]["content"])
        stats = body["stats"]
        self.assertEqual(stats["stop_reason"], "eosFound")
        self.assertGreaterEqual(stats["time_to_first_token"], 0)
        self.assertGreaterEqual(stats["tokens_per_second"], 0)
        self.assertEqual(body["model_info"], {"arch": "qwen4exp", "quant": "Q4_K_M", "format": "gguf",
                                              "context_length": self.svc.reported_ctx()})
        self.assertEqual(body["runtime"]["name"], "strata")
        code, plain = self.json_call("POST", "/v1/chat/completions", req)        # the OpenAI route stays as it was
        self.assertEqual(code, 200)
        self.assertNotIn("stats", plain)
        self.assertEqual(plain["choices"][0]["message"]["content"], body["choices"][0]["message"]["content"])

    def test_chat_completion_streams(self):
        chunks = self.events("/api/v0/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                           "max_tokens": 64})
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        # (the mock writes no </think>, so with thinking on its words arrive as reasoning_content)
        text = "".join((c["choices"][0]["delta"].get("content") or "") + (c["choices"][0]["delta"].get("reasoning_content") or "")
                       for c in chunks)
        self.assertIn("hello there", text)

    def test_text_completion(self):
        for path in ("/v1/completions", "/api/v0/completions"):
            with self.subTest(path=path):
                code, body = self.json_call("POST", path, {"prompt": "Once upon a time", "max_tokens": 32})
                self.assertEqual(code, 200, body)
                self.assertEqual(body["object"], "text_completion")
                self.assertTrue(body["id"].startswith("cmpl-"))
                self.assertEqual(body["choices"][0]["text"], "hello there")
                self.assertEqual(body["choices"][0]["finish_reason"], "stop")
                prompt_len = len(ByteTokenizer().encode("Once upon a time", parse_special=True))
                self.assertEqual(body["usage"]["prompt_tokens"], prompt_len)
        # the prompt reaches the engine as written: no chat template around it
        self.assertEqual(self.engine.last_prompt, ByteTokenizer().encode("Once upon a time", parse_special=True))

    def test_text_completion_streams(self):
        chunks = self.events("/v1/completions", {"prompt": ["Once"], "max_tokens": 32})
        self.assertTrue(all(c["object"] == "text_completion" for c in chunks))
        self.assertEqual("".join(c["choices"][0]["text"] for c in chunks), "hello there")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_text_completion_max_tokens(self):
        code, body = self.json_call("POST", "/v1/completions", {"prompt": "x", "max_tokens": 3})
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["text"], "hel")
        self.assertEqual(body["choices"][0]["finish_reason"], "length")

    def test_what_a_text_completion_cannot_do_is_a_400(self):
        for extra in ({"prompt": ["a", "b"]}, {"prompt": ""}, {"prompt": "a", "suffix": "b"}, {"prompt": "a", "n": 2},
                      {"prompt": "a", "echo": True}, {"prompt": "a", "logprobs": 2}, {"prompt": 5},
                      {"prompt": "x" * 5000}):
            with self.subTest(body=str(extra)[:40]):
                code, body = self.json_call("POST", "/v1/completions", extra)
                self.assertEqual(code, 400, body)
                self.assertEqual(body["error"]["type"], "invalid_request_error")

    def test_embeddings_say_why_not(self):
        for path in ("/v1/embeddings", "/api/v0/embeddings"):
            code, body = self.json_call("POST", path, {"input": "hi"})
            self.assertEqual(code, 501)
            self.assertIn("no embedding model", body["error"]["message"])


class MonitorHere(unittest.TestCase):
    """"api_monitor_local": the monitor answers loopback addresses only; without it, everyone (as before)."""

    def handler(self, address, local):
        svc = Service(MockEngine(ByteTokenizer(), "ok", max_context=4096), ByteTokenizer(),
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.api_monitor, svc.api_monitor_local = True, local
        H = make_handler(svc)
        h = H.__new__(H)
        h.client_address = (address, 5000)
        return h

    def test_addresses(self):
        for address, local, here in (("127.0.0.1", True, True), ("::1", True, True), ("::ffff:127.0.0.1", True, True),
                                     ("192.168.1.20", True, False), ("fe80::1%eth0", True, False),
                                     ("192.168.1.20", False, True), ("garbage", True, False)):
            with self.subTest(address=address, local=local):
                self.assertIs(self.handler(address, local)._monitor_here(), here)


class Helpers(unittest.TestCase):
    def test_settings_of(self):
        self.assertIsNone(lmstudio.settings_of(None))
        self.assertIsNone(lmstudio.settings_of(False))
        self.assertIsNone(lmstudio.settings_of("yes"))
        self.assertEqual(lmstudio.settings_of(True), {})
        self.assertEqual(lmstudio.settings_of({"arch": "qwen4exp", "max_context_length": True, "x": 1, "quantization": ""}),
                         {"arch": "qwen4exp"})

    def test_stats_from_the_engine_timings(self):
        body = {"choices": [{"finish_reason": "length"}], "usage": {"completion_tokens": 100},
                "timings": {"predicted_per_second": 87.5, "draft_n": 40, "draft_n_accepted": 30}}
        out = lmstudio.with_stats(body, INFO, context=65536, started=10.0, first_at=10.5, ended=11.5,
                                  engine_version="0.1.74")
        self.assertEqual(out["stats"]["tokens_per_second"], 87.5)
        self.assertEqual(out["stats"]["time_to_first_token"], 0.5)
        self.assertEqual(out["stats"]["generation_time"], 1.0)
        self.assertEqual(out["stats"]["stop_reason"], "maxPredictedTokensReached")
        self.assertEqual((out["stats"]["accepted_draft_tokens_count"], out["stats"]["rejected_draft_tokens_count"]), (30, 10))
        self.assertEqual(out["runtime"]["version"], "0.1.74")
        no_clock = lmstudio.with_stats({"choices": [{}], "usage": {"completion_tokens": 50}}, {}, context=1,
                                       started=0.0, first_at=1.0, ended=3.0, engine_version=None)
        self.assertEqual(no_clock["stats"]["tokens_per_second"], 25.0)

    def test_room(self):
        self.assertEqual(lmstudio.completion_room(100, 0, 1000, fit=True), 1000 - 8 - 100)
        self.assertEqual(lmstudio.completion_room(100, 50, 1000, fit=False), 50)
        self.assertEqual(lmstudio.completion_room(100, 5000, 1000, fit=True), 892)
        with self.assertRaises(ValueError):
            lmstudio.completion_room(100, 5000, 1000, fit=False)
        with self.assertRaises(ValueError):
            lmstudio.completion_room(995, 0, 1000, fit=True)


if __name__ == "__main__":
    unittest.main()
