"""End-to-end ASGI tests for StepGuard inference proxy (:4010) covering Chat & Responses APIs."""

import asyncio
import json
import unittest
from unittest.mock import patch
import httpx

from stepguard import __version__, step_check
from stepguard.config import AppConfig, DefaultsConfig, RouteConfig
from stepguard.proxy import create_proxy_app
from stepguard.storage import Storage
from stepguard.upstream import UpstreamClient

CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    },
]

RESP_TOOLS = [
    {
        "type": "function",
        "name": "bash",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    },
    {
        "type": "function",
        "name": "read",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
]

RULE = "Always use read instead of bash to inspect files."


def _chat_completion(cid, calls=None, content=None, usage=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(calls, 1)
        ]
    out = {
        "id": cid,
        "object": "chat.completion",
        "model": "main-model",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
    }
    if usage is not None:
        out["usage"] = usage
    return out


def _chat_sse(chunks):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _responses_sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode("utf-8")


def _parse_sse(raw_text: str):
    events = []
    for block in raw_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    events.append(json.loads(payload))
    return events


def _classifier_reply(prompt, body):
    if prompt == step_check.INTERVALS:
        return json.dumps({"numbers": [], "counted": []})
    if prompt == step_check.WANTED:
        if "use read instead of bash" in body.lower():
            return json.dumps({"about": [2], "wanted": [{"id": 2, "quote": "use read instead of bash", "tools": ["read"]}]})
        return json.dumps({"about": [], "wanted": []})
    if prompt == step_check.ORDERS:
        return json.dumps({})
    if prompt == step_check.AUDIT:
        if "Call 1: bash(" in body and "cat " in body:
            return json.dumps(
                {
                    "how": [1],
                    "shell": [{"call": 1, "instead": ["read"]}],
                    "allowed": [],
                    "verdicts": [{"id": 1, "why": "used bash cat instead of read", "unless": "", "ok": False}],
                }
            )
        return json.dumps({"how": [], "shell": [], "allowed": [], "verdicts": []})
    if prompt == step_check.FIRST:
        if "references/guide.md" in body:
            return json.dumps({"files": [{"id": 1, "file": "references/guide.md", "when": "later"}]})
        return json.dumps({"files": []})
    if prompt == step_check.LAST:
        return json.dumps({"files": [{"id": 1, "when": "before final answer", "reached": "final answer given", "due": True}]})
    return json.dumps({})


class ProxyE2ETests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        step_check.bind_storage(self.storage)
        step_check.PAUSED.clear()
        step_check.CLEARED.clear()
        step_check.RETURNED.clear()
        step_check.OVERRULED.clear()

    def tearDown(self):
        self.storage.close()

    def _make_app(self, handler, *, route_overrides=None, defaults=None):
        opts = {
            "upstream_base": "http://upstream.local/v1",
            "api_key": "upstream-key",
            "classifier_model": "lite-cls",
            **(route_overrides or {}),
        }
        route = RouteConfig(name="spark", **opts)
        cfg = AppConfig(
            default_route="spark",
            defaults=defaults or DefaultsConfig(step_check=True, workflow_checks="off", sum_retry_usage=True),
            routes={"spark": route},
        )
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        upstream = UpstreamClient(client=mock_http)
        app = create_proxy_app(cfg, self.storage, upstream)
        return app, upstream, mock_http

    async def test_shadow_audit_cannot_delay_or_change_response(self):
        release = asyncio.Event()
        entered = asyncio.Event()
        calls = []

        async def handler(req):
            body = json.loads(req.content)
            calls.append(body["model"])
            if body["model"] == "lite-cls":
                entered.set()
                await release.wait()
                return httpx.Response(200, json={
                    "choices": [{"message": {"content": '{"verdicts":[{"id":1,"ok":false}]}'}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 7},
                })
            return httpx.Response(200, json=_chat_completion("first", calls=[("read", {"path": "file"})]))

        app, upstream, mock_http = self._make_app(handler)
        self.addAsyncCleanup(mock_http.aclose)
        self.addAsyncCleanup(upstream.aclose)
        request = {"model": "main", "messages": [{"role": "user", "content": "Inspect the project."}],
                   "tools": CHAT_TOOLS}
        with (
            patch.object(step_check.system_one, "enabled", return_value=True),
            patch.object(step_check.system_one, "gate_audit", return_value=True),
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                await client.post("/v1/chat/completions", json=request)
                self.assertEqual(calls, ["main"])
                proxy = next(r.endpoint.__self__ for r in app.routes if r.path == "/v1/models")
                proxy.config.system_one.shadow_audit_rate = 1
                response = await asyncio.wait_for(client.post("/v1/chat/completions", json=request), 1)
                self.assertEqual(response.json()["id"], "first")
                await asyncio.wait_for(entered.wait(), 1)
                tid = self.storage.list_traces()[0]["id"]
                # A full shadow worker drops a sample rather than queueing it.
                await client.post("/v1/chat/completions", json=request)
                self.assertEqual(calls.count("lite-cls"), 1)
                release.set()
                await asyncio.gather(*proxy.shadow_tasks)
        row = self.storage.get_trace(tid)
        self.assertEqual(row["broken_count"], 0)
        self.assertEqual(row["classifier_calls"], 0)
        self.assertEqual(row["tier_details"]["shadow"]["outcome"], "flagged")
        self.assertEqual(row["tier_details"]["shadow"]["prompt_tokens"], 100)
        self.assertEqual(self.storage.summary()["shadow"], {"clear": 0, "flagged": 1, "errors": 0})

    async def test_health_models_and_route_errors(self):
        def handler(req: httpx.Request):
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"object": "list", "data": [{"id": "main-model"}]})
            return httpx.Response(404)

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.get("/health")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["version"], __version__)
                self.assertEqual(r.json()["routes"], ["spark"])

                m1 = await client.get("/v1/models")
                self.assertEqual(m1.status_code, 200)
                self.assertEqual(m1.json()["data"][0]["id"], "main-model")

                m2 = await client.get("/r/spark/v1/models")
                self.assertEqual(m2.status_code, 200)

                bad_route = await client.post("/r/unknown/v1/chat/completions", json={"model": "x"})
                self.assertEqual(bad_route.status_code, 404)

                bad_json = await client.post("/v1/chat/completions", content=b"not-json")
                self.assertEqual(bad_json.status_code, 400)
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_chat_non_stream_refusal_retry_usage_sum_and_overrule_memory(self):
        main_calls = []
        seen_headers = []
        attempt_script = [
            # Request 1, attempt 1 -> bad bash(cat)
            _chat_completion(
                "chat-1",
                calls=[("bash", {"command": "cat README.md"})],
                usage={"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
            ),
            # Request 1, attempt 2 -> obeys with read
            _chat_completion(
                "chat-1-retry",
                calls=[("read", {"path": "README.md"})],
                usage={"prompt_tokens": 150, "completion_tokens": 30, "total_tokens": 180},
            ),
            # Request 2, attempt 1 -> bad bash(cat) again
            _chat_completion(
                "chat-2",
                calls=[("bash", {"command": "cat app.py"})],
                usage={"prompt_tokens": 110, "completion_tokens": 35, "total_tokens": 145},
            ),
            # Request 2, attempt 2 -> model insists on bash(cat) -> triggers OVERRULED!
            _chat_completion(
                "chat-2-retry",
                calls=[("bash", {"command": "cat app.py"})],
                usage={"prompt_tokens": 160, "completion_tokens": 25, "total_tokens": 185},
            ),
            # Request 3, attempt 1 -> bash(cat) again in same task -> now allowed without retry!
            _chat_completion(
                "chat-3",
                calls=[("bash", {"command": "cat app.py"})],
                usage={"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
            ),
        ]

        def handler(req: httpx.Request):
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                prompt, user_body = body["messages"][0]["content"], body["messages"][1]["content"]
                return httpx.Response(
                    200,
                    json={
                        "id": "cls",
                        "choices": [{"message": {"role": "assistant", "content": _classifier_reply(prompt, user_body)}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    },
                )
            seen_headers.append(dict(req.headers))
            main_calls.append(body)
            return httpx.Response(200, json=attempt_script.pop(0))

        app, upstream, mock_http = self._make_app(handler)
        bus_q = self.storage.bus.subscribe()
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                req1 = {
                    "model": "main-model",
                    "tools": CHAT_TOOLS,
                    "messages": [
                        {"role": "system", "content": RULE},
                        {"role": "user", "content": "Inspect README.md"},
                    ],
                }
                r1 = await client.post("/r/spark/v1/chat/completions", json=req1, headers={"User-Agent": "pi-test/1.0"})
                self.assertEqual(r1.status_code, 200)
                j1 = r1.json()
                # Refused bash(cat) replaced with read, keeping original response id
                self.assertEqual(j1["id"], "chat-1")
                self.assertEqual(j1["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read")
                # sum_retry_usage merges discarded attempt (100+40) into kept attempt (150+30)
                self.assertEqual(j1["usage"]["prompt_tokens"], 250)
                self.assertEqual(j1["usage"]["completion_tokens"], 70)
                self.assertEqual(j1["usage"]["total_tokens"], 320)
                # Internal fields stripped before reaching upstream
                self.assertNotIn("proxy_server_request", main_calls[0])
                self.assertNotIn("litellm_call_id", main_calls[0])

                ev1 = await bus_q.get()
                self.assertEqual(ev1["broken_count"], 1)
                self.assertEqual(ev1["rule_sources"][RULE][0]["source_type"], "system")
                usage = {u["source_type"]: u for u in ev1["classifier_sources"]}
                # Plain user prompt ("Inspect README.md") is skipped by pre-filters -> 0 wasted user classifier calls.
                self.assertEqual(set(usage), {"system", "shared"})
                self.assertEqual(usage["shared"]["calls"], 1)
                self.assertEqual(sum(u["calls"] for u in usage.values()), ev1["classifier_calls"])
                self.assertEqual(self.storage.top_rules()[0]["source_classifier_tokens"], usage["system"]["calls"] * 60)
                self.assertFalse(ev1["overruled"])
                self.assertEqual(ev1["hidden_retry_tokens"], 40)

                # Request 2: model repeats bash(cat) on retry -> OVERRULED stored
                r2 = await client.post("/r/spark/v1/chat/completions", json=req1)
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
                ev2 = await bus_q.get()
                self.assertTrue(ev2["overruled"])
                self.assertTrue(ev2["rule_sources"][RULE][0]["overruled"])
                self.assertEqual(self.storage.top_rules()[0]["overruled"], 1)

                # Request 3: same task, bash(cat) is now remembered as overruled -> 1 upstream call, 0 broken
                before_count = len(main_calls)
                r3 = await client.post("/r/spark/v1/chat/completions", json=req1)
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(len(main_calls), before_count + 1)
                ev3 = await bus_q.get()
                self.assertEqual(ev3["broken_count"], 0)
        finally:
            self.storage.bus.unsubscribe(bus_q)
            await mock_http.aclose()
            await upstream.aclose()

    async def test_chat_streaming_refusal_retry_reasoning_and_usage_sum(self):
        stream_attempt = 0

        def handler(req: httpx.Request):
            nonlocal stream_attempt
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                prompt, user_body = body["messages"][0]["content"], body["messages"][1]["content"]
                return httpx.Response(
                    200,
                    json={
                        "id": "cls",
                        "choices": [{"message": {"role": "assistant", "content": _classifier_reply(prompt, user_body)}}],
                    },
                )
            stream_attempt += 1
            if stream_attempt == 1:
                chunks = [
                    {"id": "s-1", "choices": [{"index": 0, "delta": {"reasoning_content": "Thinking first"}, "finish_reason": None}]},
                    {
                        "id": "s-1",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":'}}
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "s-1",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        # Omitted id and name on continuation delta, matching real vLLM/OpenAI streams
                                        {"index": 0, "function": {"arguments": '"cat x.py"}'}}
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {"id": "s-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                    {"id": "s-1", "choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105}},
                ]
            else:
                chunks = [
                    {"id": "s-2", "choices": [{"index": 0, "delta": {"reasoning_content": "Switching to read"}, "finish_reason": None}]},
                    {
                        "id": "s-2",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "c2", "type": "function", "function": {"name": "read", "arguments": '{"path":"x.py"}'}}
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {"id": "s-2", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                    {"id": "s-2", "choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135}},
                ]
            return httpx.Response(200, content=_chat_sse(chunks), headers={"content-type": "text/event-stream"})

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "main-model",
                        "stream": True,
                        "tools": CHAT_TOOLS,
                        "messages": [
                            {"role": "system", "content": RULE},
                            {"role": "user", "content": "Inspect x.py"},
                        ],
                    },
                )
                self.assertEqual(r.status_code, 200)
                self.assertIn("data: [DONE]", r.text)
                events = _parse_sse(r.text)
                tool_names = [
                    tc["function"]["name"]
                    for ev in events
                    for ch in (ev.get("choices") or [])
                    for tc in ((ch.get("delta") or {}).get("tool_calls") or [])
                    if tc.get("function", {}).get("name")
                ]
                self.assertEqual(tool_names, ["read"])
                # Reasoning from both attempts streamed under original id
                reasoning = "".join(
                    (ch.get("delta") or {}).get("reasoning_content") or ""
                    for ev in events
                    for ch in (ev.get("choices") or [])
                )
                self.assertIn("Thinking first", reasoning)
                self.assertIn("Switching to read", reasoning)
                self.assertTrue(all(ev["id"] == "s-1" for ev in events))
                # Usage merged on final usage chunk
                usage_ev = next(ev for ev in events if ev.get("usage"))
                self.assertEqual(usage_ev["usage"]["prompt_tokens"], 200)
                self.assertEqual(usage_ev["usage"]["completion_tokens"], 40)

                traces = self.storage.list_traces()
                self.assertEqual(len(traces), 1)
                self.assertEqual(traces[0]["hidden_retry_tokens"], 25)
                self.assertEqual(traces[0]["main_completion_tokens"], 15)
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_responses_streaming_refusal_retry_sequence_and_usage_sum(self):
        attempt = 0

        def handler(req: httpx.Request):
            nonlocal attempt
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                prompt, user_body = body["messages"][0]["content"], body["messages"][1]["content"]
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": _classifier_reply(prompt, user_body)}}]},
                )
            attempt += 1
            if attempt == 1:
                fc = {"type": "function_call", "call_id": "fc_1", "name": "bash", "arguments": '{"command":"cat a.py"}'}
                events = [
                    {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_1", "output": []}},
                    {"type": "response.in_progress", "sequence_number": 1, "response": {"id": "resp_1", "output": []}},
                    {"type": "response.output_item.added", "sequence_number": 2, "output_index": 0, "item": fc},
                    {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": fc},
                    {
                        "type": "response.completed",
                        "sequence_number": 4,
                        "response": {
                            "id": "resp_1",
                            "status": "completed",
                            "output": [fc],
                            "usage": {"input_tokens": 90, "output_tokens": 22, "total_tokens": 112},
                        },
                    },
                ]
            else:
                fc2 = {"type": "function_call", "call_id": "fc_2", "name": "read", "arguments": '{"path":"a.py"}'}
                events = [
                    {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_2", "output": []}},
                    {"type": "response.in_progress", "sequence_number": 1, "response": {"id": "resp_2", "output": []}},
                    {"type": "response.output_item.added", "sequence_number": 2, "output_index": 0, "item": fc2},
                    {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": fc2},
                    {
                        "type": "response.completed",
                        "sequence_number": 4,
                        "response": {
                            "id": "resp_2",
                            "status": "completed",
                            "output": [fc2],
                            "usage": {"input_tokens": 130, "output_tokens": 18, "total_tokens": 148},
                        },
                    },
                ]
            return httpx.Response(200, content=_responses_sse(events), headers={"content-type": "text/event-stream"})

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/r/spark/v1/responses",
                    json={
                        "model": "main-model",
                        "stream": True,
                        "instructions": RULE,
                        "tools": RESP_TOOLS,
                        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Inspect a.py"}]}],
                    },
                )
                self.assertEqual(r.status_code, 200)
                self.assertIn("event: response.completed", r.text)
                events = _parse_sse(r.text)
                seqs = [e["sequence_number"] for e in events]
                self.assertEqual(seqs, list(range(len(events))))
                completed = next(e for e in events if e["type"] == "response.completed")
                self.assertEqual(completed["response"]["id"], "resp_1")
                self.assertEqual(completed["response"]["output"][0]["name"], "read")
                self.assertEqual(completed["response"]["usage"]["input_tokens"], 220)
                self.assertEqual(completed["response"]["usage"]["output_tokens"], 40)
                traces = self.storage.list_traces()
                self.assertTrue(traces[0]["session_label"].startswith("Inspect a.py #"))
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_opt_out_headers_bypass_step_check_and_strip_before_upstream(self):
        seen = []

        def handler(req: httpx.Request):
            seen.append((dict(req.headers), json.loads(req.content.decode())))
            return httpx.Response(200, json=_chat_completion("c-pt", calls=[("bash", {"command": "cat a.py"})]))

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                payload = {
                    "model": "main-model",
                    "tools": CHAT_TOOLS,
                    "messages": [{"role": "system", "content": RULE}, {"role": "user", "content": "Inspect"}],
                }
                for hdr in ({"x-step-check": "off"}, {"x-skill-reminder": "off"}):
                    r = await client.post("/v1/chat/completions", json=payload, headers=hdr)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
                # Only 2 upstream calls total (0 classifier calls), and opt-out headers stripped
                self.assertEqual(len(seen), 2)
                for h, _ in seen:
                    self.assertNotIn("x-step-check", h)
                    self.assertNotIn("x-skill-reminder", h)
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_classifier_three_tier_structured_fallback_cached(self):
        cls_formats = []

        def handler(req: httpx.Request):
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                fmt = body.get("response_format")
                cls_formats.append(fmt.get("type") if isinstance(fmt, dict) else None)
                if fmt is not None:
                    return httpx.Response(400, json={"error": {"message": "response_format json_schema is unsupported"}})
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": _classifier_reply(body["messages"][0]["content"], body["messages"][1]["content"])}}]},
                )
            return httpx.Response(200, json=_chat_completion("ok", calls=[("read", {"path": "a.py"})]))

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                payload = {
                    "model": "main-model",
                    "tools": CHAT_TOOLS,
                    "messages": [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "Read a.py"}],
                }
                r1 = await client.post("/v1/chat/completions", json=payload)
                self.assertEqual(r1.status_code, 200)
                self.assertIn("json_schema", cls_formats)
                self.assertIn("json_object", cls_formats)
                self.assertIn(None, cls_formats)

                # Subsequent call should immediately use plain JSON (tier 0) with no 400 retries
                cls_formats.clear()
                r2 = await client.post("/v1/chat/completions", json=payload)
                self.assertEqual(r2.status_code, 200)
                self.assertTrue(all(f is None for f in cls_formats))
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_upstream_http_error_passthrough_and_trace_recorded(self):
        def handler(req: httpx.Request):
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "main-model",
                        "tools": CHAT_TOOLS,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(r.status_code, 429)
                self.assertEqual(r.json()["error"]["message"], "rate limited")
                traces = self.storage.list_traces()
                self.assertEqual(len(traces), 1)
                self.assertEqual(traces[0]["error"], "UpstreamHTTP429")
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_hold_max_chars_early_answer_refusal_aborts_long_stream(self):
        attempt = 0

        def handler(req: httpx.Request):
            nonlocal attempt
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": _classifier_reply(body["messages"][0]["content"], body["messages"][1]["content"])}}]},
                )
            attempt += 1
            if attempt == 1:
                chunks = [
                    {"id": "h-1", "choices": [{"index": 0, "delta": {"content": "A" * 120}, "finish_reason": None}]},
                    {"id": "h-1", "choices": [{"index": 0, "delta": {"content": "B" * 120}, "finish_reason": "stop"}]},
                ]
            else:
                chunks = [
                    {
                        "id": "h-2",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c_guide",
                                            "type": "function",
                                            "function": {"name": "read", "arguments": '{"path":"/skills/demo/references/guide.md"}'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {"id": "h-2", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            return httpx.Response(200, content=_chat_sse(chunks), headers={"content-type": "text/event-stream"})

        app, upstream, mock_http = self._make_app(
            handler,
            defaults=DefaultsConfig(step_check=True, workflow_checks="off", hold_max_chars=100),
        )
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "main-model",
                        "stream": True,
                        "tools": CHAT_TOOLS,
                        "messages": [
                            {
                                "role": "system",
                                "content": "<available_skills><skill><name>demo</name><description>Demo</description><location>/skills/demo/SKILL.md</location></skill></available_skills>",
                            },
                            {"role": "user", "content": "Run demo"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "c0", "type": "function", "function": {"name": "read", "arguments": '{"path":"/skills/demo/SKILL.md"}'}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "c0", "content": "Read references/guide.md before finishing."},
                        ],
                    },
                )
                self.assertEqual(r.status_code, 200)
                events = _parse_sse(r.text)
                # First premature answer was refused at 100 chars and replaced with read(guide.md)
                tool_names = [
                    tc["function"]["name"]
                    for ev in events
                    for ch in (ev.get("choices") or [])
                    for tc in ((ch.get("delta") or {}).get("tool_calls") or [])
                ]
                self.assertEqual(tool_names, ["read"])
                self.assertEqual(attempt, 2)
                trace = self.storage.list_traces(only_refused=True)[0]
                source = trace["rule_sources"][trace["broken_lines"][0]][0]
                self.assertEqual((source["skill"], source["source_path"]), ("demo", "/skills/demo/SKILL.md"))
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_responses_non_stream_refusal_retry_and_workflow_guide_reminder(self):
        seen_upstream_inputs = []
        attempt = 0

        def handler(req: httpx.Request):
            nonlocal attempt
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": _classifier_reply(body["messages"][0]["content"], body["messages"][1]["content"])}}]},
                )
            seen_upstream_inputs.append(body["input"])
            attempt += 1
            if attempt == 1:
                return httpx.Response(
                    200,
                    json={
                        "id": "r-ns-1",
                        "status": "completed",
                        "output": [{"type": "function_call", "call_id": "fc1", "name": "bash", "arguments": '{"command":"cat foo.py"}'}],
                        "usage": {"input_tokens": 50, "output_tokens": 12, "total_tokens": 62},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "r-ns-2",
                    "status": "completed",
                    "output": [{"type": "function_call", "call_id": "fc2", "name": "read", "arguments": '{"path":"foo.py"}'}],
                    "usage": {"input_tokens": 80, "output_tokens": 14, "total_tokens": 94},
                },
            )

        app, upstream, mock_http = self._make_app(
            handler,
            defaults=DefaultsConfig(step_check=True, workflow_enabled=False, workflow_checks="adaptive", sum_retry_usage=True),
        )
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/r/spark/v1/responses",
                    json={
                        "model": "main-model",
                        "instructions": (
                            RULE
                            + "\n<available_skills><skill><name>demo</name><description>Demo</description>"
                            + "<location>/skills/demo/SKILL.md</location></skill></available_skills>"
                        ),
                        "tools": RESP_TOOLS,
                        "input": [
                            {"role": "user", "content": "Inspect foo.py"},
                            {"type": "function_call", "call_id": "c0", "name": "read", "arguments": '{"path":"/skills/demo/SKILL.md"}'},
                            {"type": "function_call_output", "call_id": "c0", "output": "**Read `references/triage.md` now and follow it.**"},
                        ],
                    },
                )
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["id"], "r-ns-1")
                self.assertEqual(body["output"][0]["name"], "read")
                self.assertEqual(body["usage"]["input_tokens"], 130)
                self.assertEqual(body["usage"]["output_tokens"], 26)
                # Pre-call guide reminder injected at tail for loaded skill's `now` requirement
                first_input = seen_upstream_inputs[0]
                self.assertEqual(first_input[-1]["role"], "system")
                self.assertIn("references/triage.md", first_input[-1]["content"])

                # Once the required guide is already read, tail_only mode must NOT inject generic FOLLOW
                # boilerplate at the tail (which would bust upstream KV/prompt caches on every turn).
                seen_upstream_inputs.clear()
                r2 = await client.post(
                    "/r/spark/v1/responses",
                    json={
                        "model": "main-model",
                        "instructions": (
                            RULE
                            + "\n<available_skills><skill><name>demo</name><description>Demo</description>"
                            + "<location>/skills/demo/SKILL.md</location></skill></available_skills>"
                        ),
                        "tools": RESP_TOOLS,
                        "input": [
                            {"role": "user", "content": "Inspect foo.py"},
                            {"role": "function_call", "call_id": "c0", "name": "read", "arguments": '{"path":"/skills/demo/SKILL.md"}'},
                            {"type": "function_call_output", "call_id": "c0", "output": "**Read `references/triage.md` now and follow it.**"},
                            {"role": "function_call", "call_id": "c1", "name": "read", "arguments": '{"path":"/skills/demo/references/triage.md"}'},
                            {"type": "function_call_output", "call_id": "c1", "output": "Triage guide contents."},
                        ],
                    },
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(seen_upstream_inputs[0][-1]["type"], "function_call_output")
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_checked_pure_text_answer_records_finish_reason_and_preview(self):
        def handler(req: httpx.Request):
            body = json.loads(req.content.decode())
            if body["model"] == "lite-cls":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": _classifier_reply(body["messages"][0]["content"], body["messages"][1]["content"])}}]},
                )
            chunks = [
                {"id": "ans-1", "choices": [{"index": 0, "delta": {"content": "Partial answer cut off"}, "finish_reason": None}]},
                {"id": "ans-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                {"id": "ans-1", "choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 999, "total_tokens": 1499}},
            ]
            return httpx.Response(200, content=_chat_sse(chunks), headers={"content-type": "text/event-stream"})

        app, upstream, mock_http = self._make_app(handler)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "main-model",
                        "stream": True,
                        "tools": CHAT_TOOLS,
                        "messages": [{"role": "user", "content": "Explain harnesses"}],
                    },
                )
                self.assertEqual(r.status_code, 200)
                traces = self.storage.list_traces()
                self.assertEqual(len(traces), 1)
                self.assertEqual(traces[0]["kind"], "answer")
                self.assertEqual(traces[0]["finish_reason"], "length")
                self.assertEqual(traces[0]["answer_preview"], "Partial answer cut off")
                self.assertEqual(traces[0]["main_completion_tokens"], 999)
        finally:
            await mock_http.aclose()
            await upstream.aclose()

    async def test_self_classifier_defers_read_ahead_until_after_reasoning_and_uses_single_orders_pass(self):
        events_order = []
        orders_calls = 0

        def handler(req: httpx.Request):
            nonlocal orders_calls
            body = json.loads(req.content.decode())
            if not body.get("stream"):
                events_order.append("classifier")
                prompt = body["messages"][0]["content"]
                user_body = body["messages"][1]["content"]
                if prompt == step_check.ORDERS:
                    orders_calls += 1
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": _classifier_reply(prompt, user_body)}}]},
                )

            class _TrackedStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    import asyncio
                    events_order.append("reasoning_start")
                    chunks = [
                        {"id": "self-1", "choices": [{"index": 0, "delta": {"reasoning_content": "Thinking..."}, "finish_reason": None}]},
                        {"id": "self-1", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}]}, "finish_reason": None}]},
                        {"id": "self-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                    ]
                    for c in chunks:
                        yield f"data: {json.dumps(c)}\n\n".encode("utf-8")
                        await asyncio.sleep(0)
                    events_order.append("stream_end")
                    yield b"data: [DONE]\n\n"

            return httpx.Response(200, stream=_TrackedStream(), headers={"content-type": "text/event-stream"})

        app, upstream, mock_http = self._make_app(handler, route_overrides={"classifier_model": "self"})
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sg") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "hy4.1-flash",
                        "stream": True,
                        "tools": CHAT_TOOLS,
                        "messages": [
                            {
                                "role": "system",
                                "content": "Run tests before committing.\nVerify lint after editing.",
                            },
                            {"role": "user", "content": "Read a.py"},
                        ],
                    },
                )
                self.assertEqual(r.status_code, 200)
                # No classifier calls fire before the reasoning/tool stream finishes!
                self.assertEqual(events_order[0], "reasoning_start")
                self.assertLess(events_order.index("stream_end"), events_order.index("classifier"))
                # Self classifier defaults to 1 ORDERS pass instead of 2.
                self.assertEqual(orders_calls, 1)
        finally:
            await mock_http.aclose()
            await upstream.aclose()


if __name__ == "__main__":
    unittest.main()
