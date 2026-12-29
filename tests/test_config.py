"""Tests for YAML + environment configuration loading, routing, overrides, and secret redaction."""

import os
import tempfile
import unittest
from unittest.mock import patch

from stepguard.config import SystemOneConfig, load_config


class ConfigTests(unittest.TestCase):
    def test_yaml_env_resolution_model_overrides_and_redaction(self):
        yaml_text = """
inference:
  host: "127.0.0.1"
  port: 4110
admin:
  host: "127.0.0.1"
  port: 4111
storage:
  db_path: "/tmp/sg.sqlite3"
  trace_retention_days: 7
  max_traces: 5000
  known_cache_capacity: 1024
reranker:
  url: "${TEST_RERANKER_URL:-}"
  model: "bge-test"
defaults:
  step_check: true
  workflow_enabled: false
  workflow_checks: "adaptive"
  structured: "auto"
  sum_retry_usage: true
  hold_max_chars: 4000
  concurrency: 3
default_route: "spark"
routes:
  spark:
    upstream_base: "http://127.0.0.1:8000/v1/"
    api_key: "os.environ/TEST_SPARK_KEY"
    classifier_model: "lite-model"
    classifier_api_key: "secret-cls-key"
    classifier_params:
      temperature: 0
    models:
      lite-model:
        step_check: false
        workflow_checks: "off"
      custom-model:
        classifier_model: "self"
        classifier_params:
          max_tokens: 256
  remote:
    upstream_base: "https://api.example.com/v1"
    api_key: "${TEST_REMOTE_KEY:-fallback-key}"
    forward_auth: true
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            tf.write(yaml_text)
            cfg_path = tf.name
        try:
            env = {
                "TEST_SPARK_KEY": "super-secret-spark",
                "TEST_RERANKER_URL": "http://127.0.0.1:8005/v1/rerank",
            }
            with patch.dict(os.environ, env, clear=False):
                cfg = load_config(cfg_path)

            self.assertEqual(cfg.inference_port, 4110)
            self.assertEqual(cfg.admin_port, 4111)
            self.assertEqual(cfg.storage.trace_retention_days, 7)
            self.assertEqual(cfg.reranker.url, "http://127.0.0.1:8005/v1/rerank")

            # Route resolution
            default_route = cfg.resolve_route(None)
            assert default_route is not None
            self.assertEqual(default_route.name, "spark")
            remote_route = cfg.resolve_route("remote")
            assert remote_route is not None
            self.assertEqual(remote_route.name, "remote")
            self.assertIsNone(cfg.resolve_route("nonexistent"))

            spark = cfg.resolve_route("spark")
            assert spark is not None
            self.assertEqual(spark.upstream_base, "http://127.0.0.1:8000/v1")
            self.assertEqual(spark.api_key, "super-secret-spark")

            # Default model inherits route + defaults
            eff_main = cfg.effective(spark, "main-model")
            self.assertTrue(eff_main.step_check)
            self.assertFalse(eff_main.workflow_enabled)
            self.assertEqual(eff_main.workflow_checks, "adaptive")
            self.assertEqual(eff_main.classifier_model, "lite-model")
            self.assertEqual(eff_main.classifier_api_key, "secret-cls-key")
            self.assertEqual(eff_main.classifier_params, {"temperature": 0})
            self.assertEqual(eff_main.hold_max_chars, 4000)

            # Model override disables step_check
            eff_lite = cfg.effective(spark, "lite-model")
            self.assertFalse(eff_lite.step_check)
            self.assertEqual(eff_lite.workflow_checks, "off")

            # "self" resolves classifier_model to requested model and merges params,
            # automatically deferring read_ahead and using 1 orders pass on same upstream.
            eff_custom = cfg.effective(spark, "custom-model")
            self.assertEqual(eff_custom.classifier_model, "custom-model")
            self.assertEqual(eff_custom.classifier_params, {"temperature": 0, "max_tokens": 256})
            self.assertEqual(eff_custom.read_ahead, "auto")
            self.assertFalse(eff_custom.eager_read_ahead)
            self.assertEqual(eff_custom.orders_passes, 1)
            # Dedicated classifier model keeps eager read_ahead and 2 orders passes.
            self.assertTrue(eff_main.eager_read_ahead)
            self.assertEqual(eff_main.orders_passes, 2)

            # Remote fallback env default
            remote = cfg.resolve_route("remote")
            assert remote is not None
            self.assertEqual(remote.api_key, "fallback-key")
            self.assertTrue(remote.forward_auth)

            # Sanitized output never exposes secrets
            safe = str(cfg.sanitized_dict())
            self.assertNotIn("super-secret-spark", safe)
            self.assertNotIn("secret-cls-key", safe)
            self.assertNotIn("fallback-key", safe)
        finally:
            os.unlink(cfg_path)

    def test_cache_sources_and_pruning_config(self):
        yaml_text = """
storage:
  cache_unused_days: 2
defaults:
  cache_line_sources:
    user: false
routes:
  chat:
    upstream_base: "http://127.0.0.1:8000/v1"
    cache_line_sources:
      user: true
      reference: false
    models:
      small:
        cache_line_sources: [system, developer, skill]
  disabled:
    upstream_base: "http://127.0.0.1:8001/v1"
    cache_line_sources: false
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            tf.write(yaml_text)
            cfg_path = tf.name
        try:
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.storage.cache_unused_days, 2)
            self.assertEqual(cfg.defaults.cache_line_sources, {"system", "developer", "skill", "reference"})
            chat = cfg.resolve_route("chat")
            assert chat is not None
            self.assertEqual(chat.cache_line_sources, {"system", "developer", "user", "skill"})
            self.assertEqual(cfg.effective(chat, "main").cache_line_sources,
                             {"system", "developer", "user", "skill"})
            self.assertEqual(cfg.effective(chat, "small").cache_line_sources,
                             {"system", "developer", "skill"})
            disabled = cfg.resolve_route("disabled")
            assert disabled is not None
            self.assertEqual(disabled.cache_line_sources, frozenset())
            safe = cfg.sanitized_dict()
            self.assertIn("cache_line_sources", safe["defaults"])
            self.assertIn("cache_unused_days", safe["storage"])
            self.assertEqual(safe["defaults"]["read_ahead"], "auto")
            self.assertEqual(safe["defaults"]["orders_passes"], "auto")
        finally:
            os.unlink(cfg_path)

    def test_read_ahead_and_orders_passes_overrides(self):
        yaml_text = """
defaults:
  read_ahead: deferred
  orders_passes: 1
routes:
  same:
    upstream_base: "http://127.0.0.1:8000/v1"
    classifier_model: "self"
    models:
      eager-self:
        read_ahead: eager
        orders_passes: 2
  split:
    upstream_base: "http://127.0.0.1:8000/v1"
    classifier_base: "http://127.0.0.1:8001/v1"
    classifier_model: "self"
    read_ahead: auto
    orders_passes: auto
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            tf.write(yaml_text)
            cfg_path = tf.name
        try:
            cfg = load_config(cfg_path)
            same = cfg.resolve_route("same")
            split = cfg.resolve_route("split")
            assert same is not None and split is not None
            self.assertFalse(cfg.effective(same, "m1").eager_read_ahead)
            self.assertEqual(cfg.effective(same, "m1").orders_passes, 1)
            self.assertTrue(cfg.effective(same, "eager-self").eager_read_ahead)
            self.assertEqual(cfg.effective(same, "eager-self").orders_passes, 2)
            # Same model name on a separate classifier_base server is not GPU-contended -> eager & 2 passes.
            self.assertTrue(cfg.effective(split, "m1").eager_read_ahead)
            self.assertEqual(cfg.effective(split, "m1").orders_passes, 2)
        finally:
            os.unlink(cfg_path)

    def test_routing_limits_must_be_positive_and_ordered(self):
        for single, batch in ((0, 6000), (3000, 2999), (-1, -1)):
            with self.assertRaises(ValueError):
                SystemOneConfig(single_max_tokens=single, batch_max_tokens=batch)

    def test_system_one_config_and_secret_redaction(self):
        yaml_text = """
system_one:
  url: "http://127.0.0.1:8005"
  model: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
  api_key: "super-secret-s1"
  timeout_s: 2.5
  audit_pass_max_prob: 0.12
  choice_min_prob: 0.8
  shadow_audit_rate: 0.02
  adaptive_routing: "false"
  single_max_tokens: 1500
  batch_max_tokens: 4500
  gate_answers: false
defaults:
  system_one: true
routes:
  main:
    upstream_base: "http://127.0.0.1:8000/v1"
    models:
      no-s1:
        system_one: false
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            tf.write(yaml_text)
            cfg_path = tf.name
        try:
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.system_one.url, "http://127.0.0.1:8005")
            self.assertEqual(cfg.system_one.audit_pass_max_prob, 0.12)
            self.assertEqual(cfg.system_one.choice_min_prob, 0.8)
            self.assertFalse(cfg.system_one.gate_answers)
            route = cfg.resolve_route("main")
            assert route is not None
            self.assertTrue(cfg.effective(route, "m1").system_one)
            self.assertFalse(cfg.effective(route, "no-s1").system_one)
            safe = cfg.sanitized_dict()
            self.assertTrue(safe["system_one"]["enabled"])
            self.assertEqual(safe["system_one"]["shadow_audit_rate"], 0.02)
            self.assertFalse(safe["system_one"]["adaptive_routing"])
            self.assertEqual(safe["system_one"]["single_max_tokens"], 1500)
            self.assertEqual(safe["system_one"]["batch_max_tokens"], 4500)
            self.assertNotIn("super-secret-s1", str(safe))
        finally:
            os.unlink(cfg_path)

    def test_env_only_single_route(self):
        with patch.dict(
            os.environ,
            {
                "STEPGUARD_UPSTREAM_BASE": "http://127.0.0.1:9000/v1/",
                "STEPGUARD_UPSTREAM_API_KEY": "k",
                "STEPGUARD_CLASSIFIER_MODEL": "small",
            },
            clear=False,
        ):
            cfg = load_config("/nonexistent/path.yaml")
        route = cfg.resolve_route(None)
        assert route is not None
        self.assertEqual(route.upstream_base, "http://127.0.0.1:9000/v1")
        self.assertEqual(route.classifier_model, "small")


if __name__ == "__main__":
    unittest.main()
