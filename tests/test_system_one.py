"""Unit and integration tests for the System-1 decision gate/router client (/v1/systemone)."""

import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from stepguard import helpers, step_check, system_one
from stepguard.storage import Storage


class SystemOneTests(unittest.IsolatedAsyncioTestCase):
    async def test_routing_boundary_and_opt_out(self):
        decider = AsyncMock(return_value={"violation": {"noul": 0.01}})
        events = []
        body = "Inspect the checkout.\n" * 12
        self.assertTrue(await system_one.gate_audit(body, decider=decider, telemetry=events))
        estimate = events[-1]["estimated_tokens"]
        with patch.object(system_one, "SYSTEM_ONE_SINGLE_MAX_TOKENS", estimate):
            self.assertTrue(await system_one.gate_audit(body, decider=decider))
        decider.reset_mock()
        with patch.object(system_one, "SYSTEM_ONE_SINGLE_MAX_TOKENS", estimate - 1):
            self.assertIsNone(await system_one.gate_audit(body, decider=decider, telemetry=events))
            decider.assert_not_awaited()
            self.assertEqual(events[-1]["outcome"], "bypass")
            self.assertNotIn("prompt_tokens", events[-1])
            with patch.object(system_one, "SYSTEM_ONE_ADAPTIVE_ROUTING", False):
                self.assertTrue(await system_one.gate_audit(body, decider=decider, telemetry=events))
                self.assertNotIn("estimated_tokens", events[-1])
            decider.assert_awaited_once()

    async def test_cost_counts_repeated_state_but_budget_counts_generative_calls(self):
        state = "Read " * 1200
        decider = AsyncMock(return_value={"violation": {"noul": 0.01}, "o0": {"noul": 0.01}})
        events = []
        kwargs = {"decider": decider, "telemetry": events}
        # Shell and multiple unread files each still replace just one generative check.
        self.assertIsNone(await system_one.gate_audit(state, has_shell=True, **kwargs))
        files = [("f1", "a.md", []), ("f2", "b.md", [])]
        self.assertIsNone(await system_one.gate_answer(state, files, **kwargs))
        decider.assert_not_awaited()
        for event in events:
            self.assertEqual(event["checks"], 1)
            self.assertGreater(event["estimated_tokens"], event["limit_tokens"])
        orders = [("o0", "Test before deploying.", False)]
        self.assertEqual(await system_one.gate_step(state, order_items=orders, **kwargs), (True, {"o0": True}))
        self.assertEqual(events[-1]["checks"], 2)
        self.assertEqual(events[-1]["limit_tokens"], 4125)
        self.assertGreater(events[-1]["estimated_tokens"], events[0]["limit_tokens"])
        self.assertIsNone(await system_one.gate_orders(state, [(f"o{i}", "Test first.", False) for i in range(5)],
                                                       **kwargs))
        self.assertEqual(events[-1]["limit_tokens"], 6000)
        decider.assert_awaited_once()

    async def test_large_choices_and_dense_inputs_skip_decision_http(self):
        decider = AsyncMock()
        events = []
        skills = {f"skill{i}": "read files " * 25 for i in range(80)}
        self.assertIsNone(await system_one.route_skill("Inspect", skills, decider=decider, telemetry=events))
        for body in ("a/" * 2000, "路径" * 1600, "abc " * 10000):
            self.assertIsNone(await system_one.gate_audit(body, decider=decider, telemetry=events))
        self.assertTrue(all(e["reason"] == "token_budget" for e in events))
        decider.assert_not_awaited()

    async def test_verification_keeps_its_own_context_budget(self):
        decider = AsyncMock(return_value={"v0": {"noul": 0.91}})
        with patch.object(system_one, "SYSTEM_ONE_SINGLE_MAX_TOKENS", 1):
            items = [("v0", "Use read instead of bash.", {"tools": ["read"]})]
            self.assertEqual(await system_one.verify_rules("wanted", items, decider=decider), {"v0": True})
            huge = [("v0", "read " * 9000, {"tools": ["read"]})]
            self.assertIsNone(await system_one.verify_rules("wanted", huge, decider=decider))
        decider.assert_awaited_once()

    def test_endpoint_url_and_answer_parsers(self):
        self.assertEqual(system_one._endpoint_url("http://127.0.0.1:8005"), "http://127.0.0.1:8005/v1/systemone")
        self.assertEqual(system_one._endpoint_url("http://127.0.0.1:8005/v1/"), "http://127.0.0.1:8005/v1/systemone")
        self.assertEqual(
            system_one._endpoint_url("http://127.0.0.1:8005/v1/systemone"),
            "http://127.0.0.1:8005/v1/systemone",
        )
        self.assertEqual(
            system_one._endpoint_url("http://127.0.0.1:8005/v1/decisions"),
            "http://127.0.0.1:8005/v1/decisions",
        )
        self.assertEqual(system_one._parse_noul({"type": "noul", "noul": 0.04}), 0.04)
        self.assertEqual(system_one._parse_noul({"probabilities": {"true": 0.91}}), 0.91)
        self.assertIsNone(system_one._parse_noul({"noul": "bad"}))
        self.assertEqual(
            system_one._parse_choice({"choice": "s1", "probabilities": {"s1": 0.92, "none": 0.08}}),
            ("s1", 0.92),
        )
        self.assertEqual(
            system_one._parse_choice({"choice": "before", "confidence": 0.88}),
            ("before", 0.88),
        )

    async def test_gate_audit_pass_escalate_and_shell_check(self):
        # Clean pass on non-shell step.
        decider = AsyncMock(return_value={"violation": {"type": "noul", "noul": 0.02}})
        self.assertTrue(await system_one.gate_audit("audit body", has_shell=False, max_pass_prob=0.15, decider=decider))
        _, questions = decider.call_args[0]
        self.assertEqual(set(questions.keys()), {"violation"})

        # Shell step includes shell_replaceable question; high p_shell escalates even if p_viol is low.
        decider_shell = AsyncMock(
            return_value={
                "violation": {"type": "noul", "noul": 0.05},
                "shell_replaceable": {"type": "noul", "noul": 0.72},
            }
        )
        self.assertFalse(
            await system_one.gate_audit("audit body", has_shell=True, max_pass_prob=0.15, decider=decider_shell)
        )
        _, shell_qs = decider_shell.call_args[0]
        self.assertEqual(set(shell_qs.keys()), {"violation", "shell_replaceable"})

        # Fail-open on network/timeout error.
        with patch.object(system_one, "_post_json", AsyncMock(side_effect=TimeoutError)):
            self.assertIsNone(await system_one.decide("state", {"q": {"type": "noul"}}, url="http://127.0.0.1:8005"))

    async def test_route_skill_and_classify_time(self):
        skills = {"ce-debug": "Debug failing tests", "docs": "Write docs"}
        decider = AsyncMock(return_value={"skill": {"choice": "s1", "probabilities": {"s1": 0.91, "s2": 0.05, "none": 0.04}}})
        self.assertEqual(await system_one.route_skill("Fix failing test", skills, min_prob=0.75, decider=decider), ("ce-debug",))

        abstain = AsyncMock(return_value={"skill": {"choice": "none", "probabilities": {"none": 0.88, "s1": 0.12}}})
        self.assertEqual(await system_one.route_skill("Hi", skills, min_prob=0.75, decider=abstain), ())

        uncertain = AsyncMock(return_value={"skill": {"choice": "s1", "probabilities": {"s1": 0.55, "none": 0.45}}})
        self.assertIsNone(await system_one.route_skill("Maybe", skills, min_prob=0.75, decider=uncertain))

        time_before = AsyncMock(return_value={"when": {"choice": "before", "probabilities": {"before": 0.93}}})
        self.assertTrue(await system_one.classify_time("TOOLS\nread, edit", "LINE\nRead before edit.", True, min_prob=0.75, decider=time_before))

        time_open = AsyncMock(return_value={"when": {"choice": "open", "probabilities": {"open": 0.90}}})
        self.assertFalse(await system_one.classify_time("TOOLS\nread, edit", "LINE\nBe helpful.", True, min_prob=0.75, decider=time_open))

    async def test_gate_orders_and_gate_answer_batching(self):
        order_decider = AsyncMock(
            return_value={
                "o0": {"type": "noul", "noul": 0.03},
                "o1": {"type": "noul", "noul": 0.82},
            }
        )
        res = await system_one.gate_orders(
            "state",
            [("o0", "Run tests before commit.", False), ("o1", "Lint after edit.", True)],
            max_pass_prob=0.15,
            decider=order_decider,
        )
        self.assertEqual(res, {"o0": True, "o1": False})

        ans_decider = AsyncMock(
            return_value={
                "f1": {"type": "noul", "noul": 0.04},
                "f2": {"type": "noul", "noul": 0.65},
            }
        )
        ans_res = await system_one.gate_answer(
            "state",
            [("f1", "guide1.md", ["Read guide1 before deploy."]), ("f2", "guide2.md", ["Read guide2 before answering."])],
            max_pass_prob=0.15,
            decider=ans_decider,
        )
        self.assertEqual(ans_res, {"f1": True, "f2": False})

    async def test_step_check_skips_generative_audit_and_skill_route_when_system_one_passes(self):
        st = Storage(":memory:")
        old_known = step_check.KNOWN
        step_check.bind_storage(st)
        policy = SimpleNamespace(
            text=helpers.extract_text,
            catalog=helpers.extract_catalog_skills,
            failed=lambda _m: False,
            strip_catalogs=lambda t: t,
            log=logging.getLogger("test"),
        )
        gen_prompts = []

        async def classify(prompt, _body):
            gen_prompts.append(prompt)
            if prompt == step_check.WANTED:
                return json.dumps({"about": [], "wanted": []})
            if prompt == step_check.INTERVALS:
                return json.dumps({"numbers": [], "counted": []})
            if prompt == step_check.AUDIT:
                return json.dumps({"how": [], "shell": [], "allowed": [], "verdicts": []})
            return "{}"

        data = {
            "model": "m",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Use read instead of bash.\n"
                        "<available_skills><skill><name>ce-debug</name>"
                        "<description>Debug failing tests</description></skill></available_skills>"
                    ),
                },
                {"role": "user", "content": "Inspect README.md"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }
        try:
            # Pre-warm static rule cache so only AUDIT + unloaded run.
            with patch.object(system_one, "SYSTEM_ONE_URL", "http://127.0.0.1:8005"):
                warm = step_check.StepCheck(data, False, policy, classify, use_system_one=True)
                warm.context()
                for p in step_check.SINGLE:
                    await warm.read(p)
            gen_prompts.clear()

            with (
                patch.object(system_one, "SYSTEM_ONE_URL", "http://127.0.0.1:8005"),
                patch.object(system_one, "gate_audit", AsyncMock(return_value=True)) as mock_gate,
                patch.object(system_one, "route_skill", AsyncMock(return_value=())) as mock_route,
            ):
                checker = step_check.StepCheck(data, False, policy, classify, use_system_one=True)
                step = step_check.Step(calls={0: {"id": "c1", "name": "read", "arguments": '{"path":"README.md"}'}})
                self.assertEqual(await checker.broken(step), [])
                mock_gate.assert_awaited_once()
                mock_route.assert_awaited_once()
                # Zero generative AUDIT or PICK_SKILL calls needed on clean System-1 pass!
                self.assertEqual(gen_prompts, [])
                tier, details = checker._tier_summary()
                self.assertEqual(tier, "s1")
                self.assertEqual({ev["hook"] for ev in details["s1"]}, {"audit_gate", "skill_route"})
                self.assertEqual(details["s2"], [])

            # When System-1 flags a potential violation (returns False), generative AUDIT runs normally.
            with (
                patch.object(system_one, "SYSTEM_ONE_URL", "http://127.0.0.1:8005"),
                patch.object(system_one, "gate_audit", AsyncMock(return_value=False)),
                patch.object(system_one, "route_skill", AsyncMock(return_value=())),
            ):
                checker2 = step_check.StepCheck(data, False, policy, classify, use_system_one=True)
                step = step_check.Step(calls={0: {"id": "c1", "name": "read", "arguments": '{"path":"README.md"}'}})
                self.assertEqual(await checker2.broken(step), [])
                self.assertEqual(gen_prompts, [step_check.AUDIT])
                tier2, details2 = checker2._tier_summary()
                self.assertEqual(tier2, "s1_to_s2")
                self.assertEqual(details2["s2"], ["audit"])

            # Direct System-2 check when System-1 is disabled on the route.
            gen_prompts.clear()
            checker3 = step_check.StepCheck(data, False, policy, classify, use_system_one=False)
            step = step_check.Step(calls={0: {"id": "c1", "name": "read", "arguments": '{"path":"README.md"}'}})
            self.assertEqual(await checker3.broken(step), [])
            tier3, details3 = checker3._tier_summary()
            self.assertEqual(tier3, "s2")
            self.assertEqual(details3["s1"], [])
            self.assertIn("audit", details3["s2"])
        finally:
            step_check.KNOWN = old_known
            st.close()

    async def test_telemetry_captures_probabilities_and_prompt_tokens(self):
        events = []
        poster = AsyncMock(
            return_value={
                "answers": {"violation": {"type": "noul", "noul": 0.012}},
                "usage": {"input_tokens": 4200, "output_tokens": 1},
            }
        )
        with (
            patch.object(system_one, "SYSTEM_ONE_URL", "http://127.0.0.1:8005"),
            patch.object(system_one, "_post_json", poster),
        ):
            passed = await system_one.gate_audit("body", has_shell=False, max_pass_prob=0.15, telemetry=events)
        self.assertTrue(passed)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["hook"], "audit_gate")
        self.assertEqual(events[0]["outcome"], "pass")
        self.assertEqual(events[0]["p_viol"], 0.012)
        self.assertEqual(events[0]["prompt_tokens"], 4200)
        self.assertGreaterEqual(events[0]["ms"], 0)

    async def test_gate_step_merges_audit_and_orders_into_single_request(self):
        events = []
        poster = AsyncMock(
            return_value={
                "answers": {
                    "violation": {"type": "noul", "noul": 0.01},
                    "shell_replaceable": {"type": "noul", "noul": 0.02},
                    "o0": {"type": "noul", "noul": 0.03},
                    "o1": {"type": "noul", "noul": 0.78},
                },
                "usage": {"input_tokens": 1850, "output_tokens": 1},
            }
        )
        with (
            patch.object(system_one, "SYSTEM_ONE_URL", "http://127.0.0.1:8005"),
            patch.object(system_one, "_post_json", poster),
        ):
            audit_ok, order_res = await system_one.gate_step(
                "combined state",
                has_shell=True,
                check_audit=True,
                order_items=[("o0", "Run tests before commit.", False), ("o1", "Lint after edit.", True)],
                max_pass_prob=0.15,
                telemetry=events,
            )
        poster.assert_awaited_once()
        sent_questions = poster.call_args[0][1]["questions"]
        self.assertEqual(set(sent_questions.keys()), {"violation", "shell_replaceable", "o0", "o1"})
        self.assertTrue(audit_ok)
        self.assertEqual(order_res, {"o0": True, "o1": False})
        self.assertEqual(events[0]["hook"], "step_gate")
        self.assertEqual(events[0]["outcome"], "escalate")
        self.assertEqual(events[0]["prompt_tokens"], 1850)

    async def test_step_aware_audit_pruning_and_compact_log(self):
        st = Storage(":memory:")
        old_known = step_check.KNOWN
        step_check.bind_storage(st)
        policy = SimpleNamespace(
            text=helpers.extract_text,
            catalog=helpers.extract_catalog_skills,
            failed=lambda _m: False,
            strip_catalogs=lambda t: t,
            log=logging.getLogger("test"),
        )

        async def classify(prompt, body):
            if prompt == step_check.WANTED:
                wanted = []
                for row in body.splitlines():
                    num, _, txt = row.partition(". ")
                    if num.isdigit() and "instead of bash" in txt:
                        wanted.append({"id": int(num), "quote": "instead of bash", "tools": ["read"]})
                return json.dumps({"about": [], "wanted": wanted})
            if prompt == step_check.INTERVALS:
                return json.dumps({"numbers": [], "counted": []})
            if prompt == step_check.ORDERS:
                return "{}"
            return "{}"

        # Build 20 historical tool actions (1 early failure + 19 ok reads) to test _audit_log compaction.
        msgs = [
            {
                "role": "system",
                "content": "\n".join([
                    "Use read instead of bash to inspect files.",
                    "- When using bg_run, always set name to a short human-readable label.",
                    "- Use edit for targeted changes. Batch changes to one file in a single call.",
                    "- bg_run: Launch a background process.",
                    "| Pattern | Diagnosis | Next move |",
                    "|---|---|---|",
                    "| Works locally | Environment problem | Check env |",
                    "Give each file you read its own tool call, never several files in one command.",
                    "Never commit directly to main.",
                ]),
            },
            {"role": "user", "content": "Inspect README.md"},
        ]
        for idx in range(20):
            cid = f"tc{idx}"
            msgs.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read", "arguments": f'{{"path":"f{idx}.py"}}'}}],
            })
            msgs.append({
                "role": "tool",
                "tool_call_id": cid,
                "content": "Error: permission denied" if idx == 1 else "ok line 1",
                "is_error": idx == 1,
            })

        data = {
            "model": "m",
            "messages": msgs,
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "edit"}},
                {"type": "function", "function": {"name": "bash"}},
                {"type": "function", "function": {"name": "bg_run"}},
            ],
        }
        try:
            checker = step_check.StepCheck(data, False, policy, classify, use_system_one=False)
            checker.context()
            for p in step_check.SINGLE:
                await checker.read(p)

            # For a read() call: unrelated bg_run/edit/commit/table/tool-desc lines are pruned;
            # user line and read-specific rule stay.
            read_call = [{"id": "c1", "function": {"name": "read", "arguments": '{"path":"README.md"}'}}]
            read_ids = checker._audit_candidates(read_call)
            read_lines = [checker.rules[i - 1] for i in read_ids]
            self.assertTrue(any("own tool call" in l for l in read_lines))
            self.assertTrue(any("Inspect README.md" in l for l in read_lines))
            self.assertFalse(any("bg_run" in l for l in read_lines))
            self.assertFalse(any("Never commit" in l for l in read_lines))
            self.assertFalse(any("Works locally" in l for l in read_lines))

            # For a bash() call: shell-vs-tool WANTED rule and commit rule ARE kept.
            bash_call = [{"id": "c2", "function": {"name": "bash", "arguments": '{"command":"cat README.md"}'}}]
            bash_ids = checker._audit_candidates(bash_call)
            bash_lines = [checker.rules[i - 1] for i in bash_ids]
            self.assertTrue(any("Use read instead of bash" in l for l in bash_lines))
            self.assertTrue(any("Never commit" in l for l in bash_lines))

            # Compact audit log preserves earlier failure (#2) plus last 15 actions, omitting older ok actions.
            compact = checker._audit_log(max_recent=10)
            self.assertIn("2. read(", compact)
            self.assertIn("earlier ok actions omitted", compact)
            self.assertIn("20. read(", compact)
        finally:
            step_check.KNOWN = old_known
            st.close()

    async def test_verify_rules_blocks_hallucinated_intervals_and_wanted(self):
        # Deterministic guard rejects hallucinated interval numbers/tools even without System-1.
        self.assertTrue(step_check._valid_interval_item("After every 10 tool calls, call status.", {"tool": "status", "every": 10}, {"status"}))
        self.assertFalse(step_check._valid_interval_item("After every 10 tool calls, call status.", {"tool": "status", "every": 3}, {"status"}))
        self.assertFalse(step_check._valid_interval_item("After every 10 tool calls, call status.", {"tool": "missing", "every": 10}, {"status"}))

        # System-1 second opinion filters hallucinated extractions before caching.
        decider = AsyncMock(
            return_value={
                "v0": {"type": "noul", "noul": 0.94},
                "v1": {"type": "noul", "noul": 0.08},
            }
        )
        verdicts = await system_one.verify_rules(
            "wanted",
            [
                ("v0", "Use read instead of bash.", {"tools": ["read"]}),
                ("v1", "Read references/fix.md before editing.", {"tools": ["read"]}),
            ],
            decider=decider,
        )
        self.assertEqual(verdicts, {"v0": True, "v1": False})


if __name__ == "__main__":
    unittest.main()
