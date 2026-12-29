"""ASGI tests for StepGuard Admin API, Web UI, Prometheus /metrics, Cache Inspector, and live SSE."""

import asyncio
import json
import unittest
import httpx

from stepguard import __version__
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
                "check_tier": "s1_to_s2",
                "tier_details": {
                    "s1": [{"hook": "audit_gate", "outcome": "escalate", "p_viol": 0.44, "cap": 0.15, "ms": 310, "prompt_tokens": 5200}],
                    "s2": ["audit"],
                },
            }
        )
        tid_s1 = self.storage.record_trace(
            {
                "session_id": "s1",
                "session_label": "Refactor cache #1111",
                "route": "spark",
                "model": "ds-ultra",
                "api": "chat",
                "stream": True,
                "client": "pi",
                "step_num": 2,
                "kind": "step",
                "calls": [["read", '{"path":"a.py"}']],
                "broken_lines": [],
                "check_ms": 180,
                "total_ms": 900,
                "check_tier": "s1",
                "tier_details": {
                    "s1": [{"hook": "audit_gate", "outcome": "pass", "p_viol": 0.003, "cap": 0.15, "ms": 175, "prompt_tokens": 5200}],
                    "s2": [],
                },
            }
        )
        k1 = stable_digest("v1", "wanted", "Use read instead of cat.")
        self.storage.known.set_with_meta(k1, [{"tools": ["read"]}], kind="wanted", preview="Use read instead of cat.")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://admin") as client:
            # Web UI HTML (subpath-safe for reverse proxies like Caddy /stepguard/*)
            ui = await client.get("/")
            self.assertEqual(ui.status_code, 200)
            self.assertIn("StepGuard", ui.text)
            self.assertRegex(__version__, r"^\d+\.\d+\.\d+")
            self.assertIn(f'id="app-version" title="StepGuard version">v{__version__}</span>', ui.text)
            self.assertNotIn("__STEPGUARD_VERSION__", ui.text)
            self.assertIn('api("/api/stream")', ui.text)
            self.assertIn('rel="icon"', ui.text)
            self.assertIn("favicon.svg", ui.text)
            self.assertIn("Auto-refresh", ui.text)
            self.assertIn("Ignored Instructions", ui.text)
            self.assertNotIn("Broken Instructions", ui.text)
            self.assertIn('callSection("Proposed Calls", t.calls)', ui.text)
            self.assertIn('callSection("Replacement Calls", t.second_calls)', ui.text)
            self.assertIn("Raw JSON", ui.text)
            self.assertIn("System-1 Fast-Pass", ui.text)
            self.assertIn("Check Tier Breakdown", ui.text)
            self.assertIn('id="live-tier"', ui.text)
            self.assertIn('id="trace-tier"', ui.text)
            self.assertIn('id="refresh-interval"', ui.text)
            self.assertIn('<option value="live">Live</option>', ui.text)
            self.assertIn('<option value="30">Every 30s</option>', ui.text)
            self.assertNotIn('fetch("/api/', ui.text)
            self.assertNotIn("fetch(`/api/", ui.text)

            # Favicon routes
            ico = await client.get("/favicon.ico")
            self.assertEqual(ico.status_code, 200)
            self.assertEqual(ico.headers["content-type"].split(";")[0], "image/x-icon")
            self.assertTrue(ico.content.startswith(b"\x00\x00\x01\x00"))
            svg = await client.get("/favicon.svg")
            self.assertEqual(svg.status_code, 200)
            self.assertIn("image/svg+xml", svg.headers["content-type"])
            self.assertIn("<svg", svg.text)

            # Health
            h = await client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["status"], "ok")
            self.assertEqual(h.json()["version"], __version__)

            # Redacted config
            cfg = await client.get("/api/config")
            self.assertEqual(cfg.status_code, 200)
            self.assertEqual(cfg.json()["version"], __version__)
            self.assertNotIn("top-secret-key", cfg.text)
            self.assertIn("spark", cfg.json()["routes"])

            # Summary / rules / sessions / traces / detail
            summary = (await client.get("/api/summary?window=3600")).json()
            self.assertEqual(summary["total_requests"], 2)
            self.assertEqual(summary["refused"], 1)
            self.assertEqual(summary["tiers"]["s1"], 1)
            self.assertEqual(summary["tiers"]["s1_to_s2"], 1)
            self.assertEqual(summary["tiers"]["s2"], 0)
            self.assertEqual(summary["tiers"]["s1_fast_pass_rate"], 0.5)

            s1_only_traces = (await client.get("/api/traces?tier=s1")).json()["traces"]
            self.assertEqual([t["id"] for t in s1_only_traces], [tid_s1])
            self.assertEqual(s1_only_traces[0]["check_tier"], "s1")
            self.assertEqual(s1_only_traces[0]["tier_details"]["s1"][0]["p_viol"], 0.003)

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
            self.assertEqual(detail.json()["broken_lines"], ["Use read instead of cat."])
            self.assertEqual(detail.json()["calls"], [["bash", '{"command":"cat a.py"}']])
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
            self.assertIn('stepguard_checks_by_tier_total{tier="s1"} 1', prom.text)
            self.assertIn('stepguard_checks_by_tier_total{tier="s1_to_s2"} 1', prom.text)

    async def test_pagination_metadata_and_data_exports(self):
        for i in range(3):
            self.storage.record_trace(
                {
                    "session_id": f"s{i % 2}",
                    "session_label": f"Session {i % 2} #{i}",
                    "route": "spark",
                    "model": "ds-ultra",
                    "api": "chat",
                    "client": "pi",
                    "step_num": i + 1,
                    "calls": [["read", '{"path":"a.py"}']],
                    "broken_lines": ["Use grep instead of shell."] if i == 1 else [],
                    "check_ms": 10 + i,
                    "total_ms": 100 + i,
                }
            )
        self.storage.known.set_with_meta("k1", [{"tools": ["read"]}], kind="wanted", preview="Use read.")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://admin") as client:
            p1 = (await client.get("/api/sessions?window=3600&limit=1&offset=0")).json()
            self.assertEqual(p1["total"], 2)
            self.assertEqual(len(p1["sessions"]), 1)
            self.assertEqual(p1["offset"], 0)
            self.assertTrue(p1["has_more"])
            p2 = (await client.get("/api/sessions?window=3600&limit=1&offset=1")).json()
            self.assertEqual(len(p2["sessions"]), 1)
            self.assertEqual(p2["offset"], 1)
            self.assertFalse(p2["has_more"])

            t1 = (await client.get("/api/traces?window=3600&limit=2&offset=0")).json()
            self.assertEqual(t1["total"], 3)
            self.assertEqual(len(t1["traces"]), 2)
            self.assertTrue(t1["has_more"])
            t2 = (await client.get("/api/traces?window=3600&limit=2&offset=2")).json()
            self.assertEqual(len(t2["traces"]), 1)
            self.assertFalse(t2["has_more"])

            traces_csv = await client.get("/api/export/traces?window=3600&format=csv")
            self.assertEqual(traces_csv.status_code, 200)
            self.assertTrue(traces_csv.headers["content-type"].startswith("text/csv"))
            self.assertIn("attachment;", traces_csv.headers["content-disposition"])
            import csv
            import io as _io

            rows = list(csv.DictReader(_io.StringIO(traces_csv.text)))
            self.assertEqual(len(rows), 3)
            self.assertIn("session_id", rows[0])
            self.assertIn("broken_lines", rows[0])

            sessions_csv = await client.get("/api/export/sessions.csv?window=3600")
            self.assertEqual(sessions_csv.status_code, 200)
            srows = list(csv.DictReader(_io.StringIO(sessions_csv.text)))
            self.assertEqual(len(srows), 2)

            sessions_json = await client.get("/api/export/sessions?window=3600&format=json")
            data = sessions_json.json()
            self.assertEqual(data["dataset"], "sessions")
            self.assertEqual(len(data["sessions"]), 2)

            alias = await client.get("/api/traces/export?window=3600&format=json")
            self.assertEqual(alias.json()["dataset"], "traces")
            self.assertEqual(alias.json()["count"], 3)

            cache_csv = await client.get("/api/export/cache?format=csv")
            self.assertEqual(cache_csv.status_code, 200)
            self.assertIn("wanted", cache_csv.text)
            self.assertEqual((await client.get("/api/export/nope?format=csv")).status_code, 404)
            self.assertEqual((await client.get("/api/export/traces?format=xml")).status_code, 400)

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

    async def test_cache_mutations_publish_live_cache_event(self):
        self.storage.known.set_with_meta("k1", [1], kind="orders", preview="rule")
        q = self.storage.bus.subscribe()
        try:
            removed = self.storage.known.pop("k1")
            self.assertEqual(removed, [1])
            event = await asyncio.wait_for(q.get(), timeout=1.0)
            self.assertEqual(event["type"], "cache")
            self.assertEqual(event["action"], "delete")
            self.assertEqual(event["stats"]["size"], 0)

            self.storage.known.set_with_meta("k2", [2], kind="orders", preview="rule2")
            self.storage.known.clear()
            cleared = await asyncio.wait_for(q.get(), timeout=1.0)
            self.assertEqual(cleared["action"], "clear")
            self.assertEqual(cleared["stats"]["size"], 0)
        finally:
            self.storage.bus.unsubscribe(q)


if __name__ == "__main__":
    unittest.main()
