"""Regression cases from Umbriel and the Spark latency review. No network required."""

import asyncio
import json
import logging
import unittest
from collections import Counter, OrderedDict
from unittest.mock import AsyncMock, patch

from stepguard import helpers
from stepguard import step_check as sc
from stepguard.storage import Storage
from stepguard.upstream import to_box
from stepguard.workflow_policy import WorkflowPolicy


def proposal(name, **args):
    return sc.Step(calls={0: {"name": name, "arguments": json.dumps(args), "id": "c1"}})


class GuardRegressionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Storage(":memory:")
        self.addCleanup(self.store.close)
        self.enterContext(patch.object(sc, "KNOWN", self.store.known))
        for name in ("OVERRULED", "CLEARED", "PAUSED"):
            self.enterContext(patch.object(sc, name, OrderedDict()))
        self.enterContext(patch.object(sc.reranker, "enabled", return_value=False))
        self.enterContext(patch.object(sc.system_one, "SYSTEM_ONE_URL", "http://unused.invalid"))
        self.decide = self.enterContext(patch.object(sc.system_one, "decide", new=AsyncMock(return_value=None)))
        self.policy = WorkflowPolicy(None, helpers.extract_catalog_skills, helpers.extract_specialized_tools,
                                     helpers.extract_text, helpers.is_tool_error, logging.getLogger("test"))
        self.calls = Counter()
        self.audit = []
        self.results = {sc.WANTED: {"wanted": []}, sc.INTERVALS: {"counted": []}}

    async def classify(self, prompt, body):
        self.calls[prompt] += 1
        if prompt == sc.AUDIT:
            self.audit.append(body)
        await asyncio.sleep(0)
        return json.dumps(self.results.get(prompt, {}))

    def checker(self, rules, tools=("read", "bash"), *, s1=False, **kwargs):
        data = {
            "messages": [{"role": "system", "content": rules}, {"role": "user", "content": "Inspect the project."}],
            "tools": [{"type": "function", "function": {"name": t}} for t in tools],
        }
        return sc.StepCheck(data, False, self.policy, self.classify, eager_read_ahead=False,
                            use_system_one=s1, **kwargs)

    async def test_broad_constraints_survive_warm_filter(self):
        for line, name in (
            ("Do not change anything.", "write"), ("Never modify anything.", "edit"),
            ("Never send email.", "send_email"), ("Never delete data.", "delete"),
            ("Only inspect files inside this checkout.", "ls"),
        ):
            with self.subTest(line=line):
                checker = self.checker(line, tools=(name, "bash"))
                await checker.broken(proposal(name))
                self.assertIn(line, self.audit[-1])

    async def test_umbriel_symbol_description_and_read_evidence(self):
        desc = "- read_symbol: Read one symbol's body instead of the whole file"
        rule = "Give each file you read its own tool call, never several files in one command."
        checker = self.checker(desc + "\n" + rule, ("read_symbol", "read_enclosing", "bash"))
        step = proposal("read_symbol", path="a.py")
        step.calls[1] = {"id": "c2", "name": "read_enclosing", "arguments": '{"path":"b.py","limit":80}'}
        await checker.broken(step)
        body = self.audit[-1]
        self.assertNotIn(desc, body)
        self.assertIn(rule, body)
        self.assertIn("Call 1: read_symbol", body)
        self.assertIn("Call 2: read_enclosing", body)
        self.assertNotIn("truncated", body)
        self.assertNotIn("CWD\n", body)

    async def test_corrected_path_does_not_suppress_later_violation(self):
        line = "Never read files in the archive directory."
        self.results[sc.AUDIT] = {"verdicts": [{"id": 1, "calls": [1], "ok": False}]}
        checker = self.checker(line)
        replacement = proposal("read", path="docs/current.md")
        again = AsyncMock(return_value=to_box({"choices": [{"message": {"tool_calls": replacement.tool_calls}}]}))
        async for _ in checker.second(proposal("read", path="archive/a.md"), again):
            pass
        again.assert_awaited_once()
        self.assertFalse(checker.overruled)
        self.assertEqual(await self.checker(line).broken(proposal("read", path="archive/b.md")), [line])
        self.assertEqual(sc._override_keys(proposal("read", path="a", limit=5).tool_calls),
                         sc._override_keys(proposal("read", limit=5, path="a").tool_calls))

    async def test_long_audit_routes_directly_without_losing_the_last_rule(self):
        line = "Never read files in the archive directory."
        checker = self.checker("", tools=("read",), s1=True)
        rules = [f"Only inspect project number {i} using its workspace." for i in range(300)] + [line]
        checker.data["messages"][-1]["content"] = "\n".join(rules)
        self.results[sc.AUDIT] = {"verdicts": [{"id": len(rules), "calls": [1], "ok": False}]}
        self.assertEqual(await checker.broken(proposal("read", path="archive/a.md")), [line])
        self.decide.assert_not_awaited()
        self.assertEqual(len(self.audit), 1)
        self.assertIn(sc.numbered(rules), self.audit[0])
        self.assertIsNone(checker.approved_audit)
        tier, details = checker._tier_summary()
        self.assertEqual(tier, "s2")
        self.assertEqual(details["s1"], [])
        self.assertEqual(details["s2"], ["audit"])
        self.assertEqual(details["bypassed"][0]["reason"], "token_budget")
        self.assertNotIn(line, str(details))

    async def test_merged_gate_keeps_long_task_once_and_full_audit_on_escalation(self):
        self.results[sc.ORDERS] = {"1": {"do": "bash", "calls": ["edit"], "when": "before"}}
        task = "Update the service configuration in this directory and preserve all existing comments and keys."
        checker = self.checker("Run tests before editing.", tools=("edit", "bash"), s1=True)
        checker.data["messages"][-1]["content"] = task
        self.decide.return_value = {"violation": {"noul": 0.8}, "o0": {"noul": 0.01}}
        await checker.broken(proposal("edit", path="service.yaml"))
        state = self.decide.await_args.args[0]
        self.assertIn("TASK\nSee instruction #1.", state)
        self.assertEqual(state.count(task), 1)
        self.assertIn(sc.numbered([task]), self.audit[0])

    async def test_merged_bypass_runs_each_check_once_and_leaves_short_time_gate_available(self):
        self.results[sc.ORDERS] = {"1": {"do": "bash", "calls": ["bash"], "when": "before"}}
        self.results[sc.BEFORE] = {"call": 1, "ok": False}
        self.decide.return_value = {"when": {"choice": "before", "confidence": 0.99}}
        line = "Run tests before each commit."
        checker = self.checker(line, s1=True)
        with patch.object(sc.system_one, "SYSTEM_ONE_SINGLE_MAX_TOKENS", 400):
            self.assertEqual(await checker.broken(proposal("bash", command="git commit")), [line])
        self.decide.assert_awaited_once()
        self.assertEqual(set(self.decide.await_args.args[1]), {"when"})
        self.assertEqual(self.calls[sc.TIME], 0)
        self.assertEqual(self.calls[sc.BEFORE], 1)
        self.assertEqual(self.calls[sc.AUDIT], 1)
        tier, details = checker._tier_summary()
        self.assertEqual(tier, "s1_to_s2")
        self.assertEqual([e["hook"] for e in details["s1"]], ["time"])
        self.assertEqual([e["hook"] for e in details["bypassed"]], ["step_gate"])
        self.assertEqual(details["bypassed"][0]["checks"], 2)

    async def test_failed_merged_gate_escalates_once(self):
        self.results[sc.ORDERS] = {"1": {"do": "bash", "calls": ["bash"], "when": "before"}}
        self.results[sc.TIME] = {"when": "before"}
        self.results[sc.BEFORE] = {"call": 1, "ok": False}
        line = "Run tests before each commit."
        checker = self.checker(line, s1=True)
        self.assertEqual(await checker.broken(proposal("bash", command="git commit")), [line])
        self.decide.assert_awaited_once()
        self.assertEqual(set(self.decide.await_args.args[1]), {"violation", "shell_replaceable", "o0"})
        for prompt in (sc.AUDIT, sc.BEFORE, sc.TIME):
            self.assertEqual(self.calls[prompt], 1)

    async def test_concurrent_misses_share_work_and_batch_writes(self):
        rules = "\n".join(f"Use read instead of bash for record {i}." for i in range(60))
        checkers = [self.checker(rules) for _ in range(6)]
        for checker in checkers:
            checker.context()
        sql = []
        self.store._conn.set_trace_callback(sql.append)
        await asyncio.gather(*(c.read(sc.WANTED) for c in checkers))
        self.assertEqual(self.calls[sc.WANTED], 1)
        self.assertEqual(len(self.store.known), 60)
        # One lookup transaction per checker, one transaction for the entire result.
        self.assertEqual(sql.count("COMMIT"), 7)
        self.assertFalse(sc._INFLIGHT)
        self.store.known.reload()
        self.assertEqual(len(self.store.known), 60)

    async def test_cancelling_waiter_does_not_cancel_shared_classification(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def classify(prompt, body):
            started.set()
            await release.wait()
            return await self.classify(prompt, body)

        checks = [self.checker("Use read instead of bash.") for _ in range(3)]
        for c in checks:
            c.context()
            c.classify = classify
        owner = asyncio.create_task(checks[0].read(sc.WANTED))
        await asyncio.wait_for(started.wait(), 1)
        waiting = [asyncio.create_task(c.read(sc.WANTED)) for c in checks[1:]]
        await asyncio.sleep(0)
        waiting[0].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting[0]
        release.set()
        await asyncio.gather(owner, waiting[1])
        self.assertEqual(self.calls[sc.WANTED], 1)
        self.assertFalse(sc._INFLIGHT)

    async def test_verification_failure_stays_local_and_retries(self):
        line = "Use read instead of bash."
        self.results[sc.WANTED] = {"wanted": [{"id": 2, "tools": ["read"]}]}
        self.decide.side_effect = [None, {"v0": {"noul": 0.01}}]
        for s1, expected in [(False, 1), (True, 1), (True, 0), (True, 0), (False, 1)]:
            checker = self.checker(line, s1=s1)
            checker.context()
            await checker.read(sc.WANTED)
            self.assertEqual(len(checker.known(sc.WANTED)), expected)
        self.assertEqual(self.calls[sc.WANTED], 3)
        self.assertEqual(self.decide.await_count, 2)

    async def test_merged_history_preserves_prerequisites_failures_and_recent_calls(self):
        self.results[sc.ORDERS] = {"1": {"do": "bash", "calls": ["edit"], "when": "before"}}
        checker = self.checker("Run tests before editing.", ("edit", "read", "bash"), s1=True)
        for i in range(30):
            call = proposal("bash", command="pytest") if i == 0 else proposal("read", path=f"file-{i}")
            checker.data["messages"].extend([
                {"role": "assistant", "tool_calls": call.tool_calls},
                {"role": "tool", "tool_call_id": "c1", "content": "Error: permission denied" if i == 1 else "OK",
                 "is_error": i == 1},
            ])
        self.decide.return_value = {"violation": {"noul": 0.01}, "o0": {"noul": 0.01}}
        await checker.broken(proposal("edit", path="app.py"))
        state = self.decide.await_args.args[0]
        self.assertIn("1. bash(", state)
        self.assertIn("2. read(", state)
        self.assertIn("30. read(", state)
        self.assertNotIn("file-3", state)
        self.assertIn("earlier ok actions omitted", state)
