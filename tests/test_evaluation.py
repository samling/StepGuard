import unittest
from unittest.mock import AsyncMock

from benchmarks.replay import benchmark_routing, report
from stepguard.config import AppConfig, SystemOneConfig
from stepguard.proxy import StepGuardProxy
from stepguard.storage import Storage


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Storage(":memory:")
        self.addCleanup(self.store.close)

    def test_fast_pass_excludes_static_ingestion_errors_and_refusals(self):
        for fields in ({}, {"classifier_calls": 2}, {"broken_count": 1}, {"error": "TimeoutError"}):
            self.store.record_trace({"check_tier": "s1", **fields})
        self.store.record_trace({"check_tier": "s1_to_s2"})
        self.store.record_trace({"check_tier": "local"})
        tiers = self.store.summary()["tiers"]
        self.assertEqual(tiers["s1_only_rate"], 0.8)
        self.assertEqual(tiers["s1_fast_passes"], 1)
        self.assertEqual(tiers["s1_fast_pass_rate"], 0.2)

    async def test_shadow_failures_are_separate_from_production_errors(self):
        upstream = AsyncMock()
        proxy = StepGuardProxy(AppConfig(), self.store, upstream)
        for result in ("{}", '{"verdicts":[{"id":9,"ok":false}]}', "invalid"):
            upstream.classify.return_value = result
            tid = self.store.record_trace({"check_tier": "s1", "tier_details": {"s2": []}})
            await proxy._shadow_audit(tid, None, "audit input", 1)
            details = self.store.get_trace(tid)["tier_details"]
            self.assertEqual(details["shadow"]["outcome"], "error")
            self.assertEqual(details["s2"], [])
        self.assertEqual(self.store.summary()["errors"], 0)
        self.assertEqual(self.store.summary()["shadow"]["errors"], 3)
        self.assertEqual(SystemOneConfig().shadow_audit_rate, 0)
        for bad in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                SystemOneConfig(shadow_audit_rate=bad)

    def test_report_tracks_bypasses_without_fabricating_gate_scores(self):
        self.store.record_trace({
            "route": "test", "check_tier": "s2", "check_ms": 317,
            "tier_details": {"s1": [], "s2": ["audit"], "bypassed": [
                {"hook": "audit_gate", "outcome": "bypass", "estimated_tokens": 9000, "reason": "token_budget"}
            ]},
        })
        data = report(self.store.list_traces(), {"1": True})
        self.assertEqual(data["bypasses"], {"audit_gate": 1})
        self.assertEqual(data["profiles"][0]["context"], "8k+")
        self.assertEqual(data["profiles"][0]["audit_gate"], "bypass")
        self.assertEqual(data["labeled"], 0)

    def test_threshold_sweep_uses_reviewed_labels_and_both_shell_scores(self):
        for p_shell in (0.1, 0.2, 0.9):
            self.store.record_trace({
                "route": "test", "calls": [["bash", "{}"]], "known_hits": 1, "check_ms": 123,
                "tier_details": {"s1": [{"hook": "step_gate", "p_viol": 0.01, "p_shell": p_shell,
                                         "prompt_tokens": 5000}]},
            })
        rows = self.store.list_traces()
        data = report(rows, {"1": True, "2": False})
        self.assertEqual(data["labeled"], 2)
        self.assertEqual(data["profiles"][0]["n"], 3)
        self.assertEqual(data["profiles"][0]["context"], "4k-8k")
        self.assertEqual(data["thresholds"][2], {"cap": 0.15, "missed_violations": 1, "clean_escalations": 1})
        self.assertEqual(report(rows, {})["thresholds"], [])
        with self.assertRaises(ValueError):
            report(rows, {"1": "violation"})

    async def test_routing_benchmark_is_deterministic_and_reports_kv_metrics(self):
        first = await benchmark_routing(repeats=1)
        second = await benchmark_routing(repeats=1)
        self.assertEqual(first, second)
        self.assertEqual(first["steps"], 16)
        self.assertGreater(first["s1_calls"], 0)
        self.assertIn("s2_cache_hit_rate", first)
        self.assertEqual(len(first["per_step"]), 16)
