"""Tests for unified SQLite WAL storage: KnownCache, trace recording, rollups, pruning, EventBus, Prometheus."""

import json
import os
import tempfile
import time
import unittest

from stepguard.storage import EventBus, Storage, stable_digest


class StorageTests(unittest.IsolatedAsyncioTestCase):
    def test_known_cache_persists_across_reopen_with_lru_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "state.sqlite3")
            st = Storage(db, known_capacity=3)
            k1 = stable_digest("v1", "orders", "r1")
            k2 = stable_digest("v1", "wanted", "r2")
            k3 = stable_digest("v1", "intervals", "r3")
            k4 = stable_digest("v1", "orders", "r4")

            st.known.set_with_meta(k1, [{"when": "before", "do": "read"}], kind="orders", preview="Read guide before edit")
            st.known.set_with_meta(k2, [], kind="wanted", preview="Empty prose line")
            st.known.set_with_meta(k3, [{"tool": "status", "every": 5}], kind="intervals", preview="Call status every 5")

            # Touch k1 so k2 is evicted when k4 arrives
            self.assertIn(k1, st.known)
            _ = st.known[k1]
            st.known.set_with_meta(k4, [{"when": "after", "do": "test"}], kind="orders", preview="Run tests after edit")

            self.assertEqual(len(st.known), 3)
            self.assertNotIn(k2, st.known)
            self.assertEqual(st.known.hits, 1)
            self.assertEqual(st.known.misses, 1)

            # Search filters
            orders = st.known.search(kind="orders")
            self.assertEqual(len(orders), 2)
            matched = st.known.search(query="tests")
            self.assertEqual([e["key"] for e in matched], [k4])
            non_empty = st.known.search(non_empty_only=True)
            self.assertEqual(len(non_empty), 3)
            st.close()

            # Reopen and verify persistence
            st2 = Storage(db, known_capacity=3)
            self.assertEqual(len(st2.known), 3)
            self.assertEqual(st2.known.get(k1), [{"when": "before", "do": "read"}])
            self.assertEqual(st2.known.get(k4), [{"when": "after", "do": "test"}])
            self.assertEqual(st2.known.pop(k1, None), [{"when": "before", "do": "read"}])
            self.assertEqual(len(st2.known), 2)
            st2.close()

            # Verify deletion persisted
            st3 = Storage(db, known_capacity=3)
            self.assertNotIn(k1, st3.known)
            st3.known.clear()
            self.assertEqual(len(st3.known), 0)
            st3.close()

    def test_prune_unused_and_stale_cache_entries_bumps_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "state.sqlite3")
            st = Storage(db, trace_retention_days=7, cache_unused_days=1)
            self.addCleanup(st.close)
            now = time.time()
            old_unused = stable_digest("prune", "old-unused")
            old_used = stable_digest("prune", "old-used")
            recent_used = stable_digest("prune", "recent-used")
            fresh_unused = stable_digest("prune", "fresh-unused")
            for key in (old_unused, old_used, recent_used, fresh_unused):
                st.known.set_with_meta(key, [], kind="wanted", preview=key)
            conn = st._conn
            assert conn is not None
            conn.execute("UPDATE known_cache SET touched=?, hits=0 WHERE key=?",
                         (now - 2 * 86400, old_unused))
            conn.execute("UPDATE known_cache SET touched=?, last_used=?, hits=1 WHERE key=?",
                         (now - 8 * 86400, now - 8 * 86400, old_used))
            conn.execute("UPDATE known_cache SET touched=?, last_used=?, hits=1 WHERE key=?",
                         (now - 2 * 86400, now - 2 * 86400, recent_used))
            conn.commit()
            revision = st._read_cache_revision()

            st.prune()

            self.assertGreater(st._read_cache_revision(), revision)
            self.assertFalse(st.known.has_quiet(old_unused))
            self.assertFalse(st.known.has_quiet(old_used))
            self.assertTrue(st.known.has_quiet(recent_used))
            self.assertTrue(st.known.has_quiet(fresh_unused))
            reopened = Storage(db, trace_retention_days=7, cache_unused_days=1)
            self.addCleanup(reopened.close)
            self.assertFalse(reopened.known.has_quiet(old_unused))
            self.assertFalse(reopened.known.has_quiet(old_used))
            self.assertTrue(reopened.known.has_quiet(recent_used))

    def test_lookup_keys_updates_many_hit_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = Storage(os.path.join(tmp, "state.sqlite3"))
            self.addCleanup(st.close)
            keys = [stable_digest("many", i) for i in range(450)]
            for index, key in enumerate(keys):
                st.known.set_with_meta(key, [], kind="wanted", preview=str(index))

            self.assertEqual(st.known.lookup_keys(keys), set(keys))
            entries = st.known.search(limit=5000)
            self.assertEqual(len(entries), len(keys))
            self.assertTrue(all(e["hits"] == 1 and e["last_used"] for e in entries))
            self.assertEqual(st.known.lookup_keys(keys), set(keys))
            self.assertTrue(all(e["hits"] == 2 for e in st.known.search(limit=5000)))

    def test_traces_summary_sessions_top_rules_prune_and_prometheus(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "state.sqlite3")
            mirror = os.path.join(tmp, "mirror.jsonl")
            st = Storage(db, trace_retention_days=7, max_traces=100, jsonl_mirror_path=mirror)
            now = time.time()

            id1 = st.record_trace(
                {
                    "created_at": now - 120,
                    "session_id": "sess-a",
                    "session_label": "Fix auth bug #aaaa",
                    "route": "spark",
                    "model": "ds-ultra",
                    "api": "chat",
                    "stream": True,
                    "client": "pi/1.0",
                    "step_num": 1,
                    "kind": "step",
                    "calls": [["bash", '{"command":"cat app.py"}']],
                    "broken_lines": ["Use read instead of cat."],
                    "reasons": {"Use read instead of cat.": "shell does read work"},
                    "second_calls": [["read", '{"path":"app.py"}']],
                    "overruled": False,
                    "check_ms": 500,
                    "total_ms": 1800,
                    "classifier_calls": 2,
                    "classifier_prompt_tokens": 1000,
                    "classifier_completion_tokens": 80,
                    "classifier_cached_tokens": 700,
                    "main_prompt_tokens": 4000,
                    "main_completion_tokens": 200,
                    "hidden_retry_tokens": 120,
                    "known_hits": 15,
                    "known_misses": 1,
                }
            )
            id2 = st.record_trace(
                {
                    "created_at": now - 60,
                    "session_id": "sess-a",
                    "session_label": "Fix auth bug #aaaa",
                    "route": "spark",
                    "model": "ds-ultra",
                    "api": "chat",
                    "stream": True,
                    "client": "pi/1.0",
                    "step_num": 2,
                    "kind": "step",
                    "calls": [["bash", '{"command":"cat app.py"}']],
                    "broken_lines": ["Use read instead of cat."],
                    "second_calls": [["bash", '{"command":"cat app.py"}']],
                    "overruled": True,
                    "check_ms": 300,
                    "total_ms": 1100,
                    "main_prompt_tokens": 4200,
                    "main_completion_tokens": 180,
                    "hidden_retry_tokens": 90,
                    "known_hits": 16,
                    "known_misses": 0,
                }
            )
            st.record_trace(
                {
                    "created_at": now - 10,
                    "session_id": "sess-b",
                    "session_label": "Check tests #bbbb",
                    "route": "remote",
                    "model": "gpt-mini",
                    "api": "responses",
                    "stream": False,
                    "client": "codex",
                    "step_num": 1,
                    "kind": "answer",
                    "answer_preview": "All done",
                    "broken_lines": [],
                    "check_ms": 200,
                    "total_ms": 900,
                    "main_prompt_tokens": 500,
                    "main_completion_tokens": 50,
                }
            )
            # Old trace beyond retention window
            st.record_trace(
                {
                    "created_at": now - 10 * 86400,
                    "session_id": "sess-old",
                    "session_label": "Old #0000",
                    "route": "spark",
                    "model": "ds-ultra",
                }
            )

            # Detail lookup
            detail = st.get_trace(id1)
            assert detail is not None
            self.assertEqual(detail["id"], id1)
            self.assertEqual(detail["broken_lines"], ["Use read instead of cat."])
            self.assertTrue(detail["stream"])
            self.assertIsNone(st.get_trace(999999))

            # Filtering
            only_refused = st.list_traces(window_s=3600, only_refused=True)
            self.assertEqual([r["id"] for r in only_refused], [id2, id1])
            by_route = st.list_traces(window_s=3600, route="remote")
            self.assertEqual(len(by_route), 1)
            by_rule = st.list_traces(window_s=3600, rule_query="instead of cat")
            self.assertEqual(len(by_rule), 2)

            # Top rules
            rules = st.top_rules(window_s=3600)
            self.assertEqual(len(rules), 1)
            self.assertEqual(rules[0]["fires"], 2)
            self.assertEqual(rules[0]["obeyed"], 1)
            self.assertEqual(rules[0]["overruled"], 1)
            self.assertEqual(rules[0]["overrule_rate"], 0.5)
            self.assertEqual(rules[0]["hidden_tokens"], 210)

            # Sessions
            sessions = st.list_sessions(window_s=3600)
            self.assertEqual(len(sessions), 2)
            sess_a = next(s for s in sessions if s["session_id"] == "sess-a")
            self.assertEqual(sess_a["checks"], 2)
            self.assertEqual(sess_a["refused"], 2)
            self.assertEqual(sess_a["overruled"], 1)
            self.assertEqual(sess_a["hidden_retry_tokens"], 210)

            # Summary
            summary = st.summary(window_s=3600)
            self.assertEqual(summary["total_requests"], 3)
            self.assertEqual(summary["checked_steps"], 3)
            self.assertEqual(summary["refused"], 2)
            self.assertEqual(summary["overruled"], 1)
            self.assertEqual(summary["check_ms"]["p50"], 300)
            self.assertEqual(summary["check_ms"]["max"], 500)
            self.assertEqual(summary["tokens"]["hidden_retry"], 210)
            self.assertEqual(len(summary["series"]), 24)
            self.assertIn("spark", summary["facets"]["routes"])
            self.assertIn("ds-ultra", summary["facets"]["models"])

            # JSONL mirror
            with open(mirror, encoding="utf-8") as fh:
                mirrored = [json.loads(line) for line in fh]
            self.assertEqual(len(mirrored), 4)

            # Pruning removes old trace
            st.prune()
            all_rows = st.list_traces(window_s=0)
            self.assertEqual(len(all_rows), 3)

            # Prometheus exposition
            prom = st.prometheus_text()
            self.assertIn("stepguard_requests_total 3", prom)
            self.assertIn("stepguard_refusals_total 2", prom)
            self.assertIn('stepguard_tokens_total{kind="hidden_retry"} 210', prom)
            st.close()

    async def test_event_bus_fans_out_and_drops_oldest_on_slow_subscriber(self):
        bus = EventBus(max_queue=2)
        q1 = bus.subscribe()
        q2 = bus.subscribe()
        self.assertEqual(bus.subscriber_count, 2)

        bus.publish({"id": 1})
        bus.publish({"id": 2})
        bus.publish({"id": 3})  # drops oldest (1) without blocking

        self.assertEqual(await q1.get(), {"id": 2})
        self.assertEqual(await q1.get(), {"id": 3})
        bus.unsubscribe(q1)
        bus.unsubscribe(q2)
        self.assertEqual(bus.subscriber_count, 0)

    def test_auto_migrates_legacy_db_missing_finish_reason(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "legacy.sqlite3")
            conn = sqlite3.connect(db)
            conn.execute(
                """
                CREATE TABLE traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    session_label TEXT NOT NULL,
                    route TEXT NOT NULL,
                    model TEXT NOT NULL,
                    api TEXT NOT NULL,
                    stream INTEGER NOT NULL DEFAULT 0,
                    client TEXT NOT NULL DEFAULT '',
                    step_num INTEGER NOT NULL DEFAULT 1,
                    kind TEXT NOT NULL DEFAULT 'step',
                    calls_json TEXT NOT NULL DEFAULT '[]',
                    answer_preview TEXT,
                    broken_count INTEGER NOT NULL DEFAULT 0,
                    broken_lines_json TEXT NOT NULL DEFAULT '[]',
                    why_json TEXT NOT NULL DEFAULT '[]',
                    reasons_json TEXT NOT NULL DEFAULT '{}',
                    second_calls_json TEXT,
                    second_text_preview TEXT,
                    overruled INTEGER NOT NULL DEFAULT 0,
                    check_ms INTEGER NOT NULL DEFAULT 0,
                    total_ms INTEGER NOT NULL DEFAULT 0,
                    classifier_calls INTEGER NOT NULL DEFAULT 0,
                    classifier_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    classifier_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    classifier_cached_tokens INTEGER NOT NULL DEFAULT 0,
                    main_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    main_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    hidden_retry_tokens INTEGER NOT NULL DEFAULT 0,
                    known_hits INTEGER NOT NULL DEFAULT 0,
                    known_misses INTEGER NOT NULL DEFAULT 0,
                    workflow_stage TEXT NOT NULL DEFAULT '',
                    workflow_notices INTEGER NOT NULL DEFAULT 0,
                    error TEXT
                )
                """
            )
            conn.commit()
            conn.close()

            st = Storage(db)
            tid = st.record_trace({"session_id": "s", "session_label": "S", "route": "r", "model": "m", "finish_reason": "length"})
            row = st.get_trace(tid)
            assert row is not None
            self.assertEqual(row["finish_reason"], "length")
            st.close()


    def test_shared_sqlite_cross_process_events_and_cache_revision(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "state.sqlite3")
            proxy = Storage(path)
            admin = Storage(path)
            try:
                tid = proxy.record_trace(
                    {"session_id": "shared", "session_label": "Shared #1", "route": "spark", "model": "m"}
                )
                events = admin.poll_events(0)
                self.assertTrue(any(e.get("type") == "trace" and e.get("id") == tid for e in events))
                self.assertGreaterEqual(admin.latest_event_id(), 1)

                proxy.known.set_with_meta("k1", ["v"], kind="orders", preview="rule")
                self.assertEqual(admin.known.stats()["size"], 1)
                self.assertEqual(admin.known.search()[0]["key"], "k1")

                self.assertEqual(admin.known.pop("k1"), ["v"])
                self.assertTrue(proxy.sync_known())
                self.assertNotIn("k1", proxy.known)
                self.assertEqual(proxy.known.stats()["size"], 0)
            finally:
                proxy.close()
                admin.close()


if __name__ == "__main__":
    unittest.main()
