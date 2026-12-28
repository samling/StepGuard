"""ASGI tests for StepGuard Admin API, Web UI, Prometheus /metrics, Cache Inspector, and live SSE."""

import asyncio
import json
import unittest
import httpx

from stepguard.admin import create_admin_app
from stepguard.config import AppConfig, RouteConfig
from stepguard.storage import Storage, stable_digest


class AdminAppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.cfg = AppConfig(
            default_route="spark",
            routes={
                "spark": RouteConfig(
                    name="spark",
                    upstream_base="http://127.0.0.1:8000/v1",
                    api_key="top-secret-key",
                    classifier_model="lite-cls",
                )
            },
        )
        self.app = create_admin_app(self.cfg, self.storage)

    def tearDown(self):
        self.storage.close()

    async def test_ui_health_config_metrics_and_trace_endpoints(self):
        tid = self.storage.record_trace(
            {
                "session_id": "s1",
                "session_label": "Refactor cache #1111",
                "route": "spark",
                "model": "ds-ultra",
                "api": "chat",
                "stream": True,
                "client": "pi",
                "step_num": 1,
                "kind": "step",
                "calls": [["bash", '{"command":"cat a.py"}']],
                "broken_lines": ["Use read instead of cat."],
                "second_calls": [["read", '{"path":"a.py"}']],
                "check_ms": 420,
                "total_ms": 1500,
                "hidden_retry_tokens": 85,
            }
        )
        k1 = stable_digest("v1", "wanted", "Use read instead of cat.")
        self.storage.known.set_with_meta(k1, [{"tools": ["read"]}], kind="wanted", preview="Use read instead of cat.")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://admin") as client:
            # Web UI HTML (subpath-safe for reverse proxies like Caddy /stepguard/*)
            ui = await client.get("/")
            self.assertEqual(ui.status_code, 200)
            self.assertIn("StepGuard", ui.text)
            self.assertIn('api("/api/stream")', ui.text)
            self.assertNotIn('fetch("/api/', ui.text)
            self.assertNotIn("fetch(`/api/", ui.text)

            # Health
            h = await client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["status"], "ok")

            # Redacted config
            cfg = await client.get("/api/config")
            self.assertEqual(cfg.status_code, 200)
            self.assertNotIn("top-secret-key", cfg.text)
            self.assertIn("spark", cfg.json()["routes"])

            # Summary / rules / sessions / traces / detail
            summary = (await client.get("/api/summary?window=3600")).json()
            self.assertEqual(summary["total_requests"], 1)
            self.assertEqual(summary["refused"], 1)

            rules = (await client.get("/api/rules?window=3600")).json()["rules"]
            self.assertEqual(rules[0]["rule"], "Use read instead of cat.")
            self.assertEqual(rules[0]["fires"], 1)

            sessions = (await client.get("/api/sessions?window=3600")).json()["sessions"]
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["session_id"], "s1")

            traces = (await client.get("/api/traces?only_refused=true")).json()["traces"]
            self.assertEqual(len(traces), 1)
            self.assertEqual(traces[0]["id"], tid)

            detail = await client.get(f"/api/traces/{tid}")
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(detail.json()["second_calls"], [["read", '{"path":"a.py"}']])

            missing = await client.get("/api/traces/999999")
            self.assertEqual(missing.status_code, 404)

            # Cache inspector + per-key delete + clear
            cache = (await client.get("/api/cache?kind=wanted&non_empty=true")).json()
            self.assertEqual(len(cache["entries"]), 1)
            self.assertEqual(cache["entries"][0]["key"], k1)

            d1 = (await client.delete(f"/api/cache/{k1}")).json()
            self.assertTrue(d1["deleted"])
            d2 = (await client.delete(f"/api/cache/{k1}")).json()
            self.assertFalse(d2["deleted"])

            self.storage.known.set_with_meta(k1, [{"tools": ["read"]}], kind="wanted", preview="Use read")
            cleared = (await client.delete("/api/cache")).json()
            self.assertEqual(cleared["cleared"], 1)
            self.assertEqual(len(self.storage.known), 0)

            # Prometheus metrics
            prom = await client.get("/metrics")
            self.assertEqual(prom.status_code, 200)
            self.assertIn("stepguard_refusals_total 1", prom.text)

    async def test_live_sse_stream_receives_connected_and_trace_event(self):
        received = []
        disconnect = asyncio.Event()

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                text = message.get("body", b"").decode("utf-8", "replace")
                for line in text.splitlines():
                    if line.startswith("data:"):
                        received.append(json.loads(line[5:].strip()))
                        if len(received) >= 2:
                            disconnect.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/stream",
            "raw_path": b"/api/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 4011),
        }
        task = asyncio.create_task(self.app(scope, receive, send))
        for _ in range(50):
            if self.storage.bus.subscriber_count > 0:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(self.storage.bus.subscriber_count, 1)
        self.storage.record_trace({"session_id": "live", "session_label": "Live #1", "route": "spark", "model": "m"})
        await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(received[0]["type"], "connected")
        self.assertEqual(received[1]["type"], "trace")
        self.assertEqual(received[1]["session_id"], "live")
        self.assertEqual(self.storage.bus.subscriber_count, 0)


if __name__ == "__main__":
    unittest.main()
