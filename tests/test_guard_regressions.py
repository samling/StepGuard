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
        # Make TASK large enough (< 1200 chars so it stays a candidate rule) that standalone
        # order_gate also exceeds the 400-token budget, while the short LINE-only time gate fits.
        checker.data["messages"][-1]["content"] = "Inspect the project carefully. " * 35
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

    async def test_merged_bypass_decouples_order_gate_when_instructions_blow_budget(self):
        order_line = "Run tests before editing."
        pad_rules = [f"Never touch forbidden target {i} inside this workspace." for i in range(260)]
        base_classify = self.classify

        async def classify_orders_once(prompt, body):
            if prompt == sc.ORDERS:
                self.calls[prompt] += 1
                for row in body.splitlines():
                    num, _, txt = row.partition(". ")
                    if num.isdigit() and txt == order_line:
                        return json.dumps({num: {"do": "bash", "calls": ["edit"], "when": "before"}})
                return "{}"
            return await base_classify(prompt, body)

        self.decide.return_value = {"o0": {"noul": 0.01}}
        checker = self.checker("\n".join([order_line, *pad_rules]), tools=("edit", "bash"), s1=True)
        checker.classify = classify_orders_once
        self.assertEqual(await checker.broken(proposal("edit", path="app.py")), [])
        # Merged step_gate and audit_gate exceed budget due to instructions, but standalone
        # order_gate (without instructions) fits System-1 and clears the order with 0 BEFORE calls.
        self.decide.assert_awaited_once()
        sent_state, sent_questions = self.decide.await_args.args
        self.assertEqual(set(sent_questions), {"o0"})
        self.assertNotIn("INSTRUCTIONS\n", sent_state)
        self.assertEqual(self.calls[sc.AUDIT], 1)
        self.assertEqual(self.calls[sc.BEFORE], 0)
        tier, details = checker._tier_summary()
        self.assertEqual(tier, "s1_to_s2")
        self.assertEqual([e["hook"] for e in details["s1"]], ["order_gate"])
        self.assertEqual([e["hook"] for e in details["bypassed"]], ["audit_gate"])
        self.assertEqual(details["s2"], ["audit"])

    async def test_merged_bypass_decouples_both_gates_when_each_fits_separately(self):
        order_line = "Run tests before editing."
        pad_rules = [f"Never touch forbidden target {i} inside this workspace." for i in range(60)]
        base_classify = self.classify

        async def classify_orders_once(prompt, body):
            if prompt == sc.ORDERS:
                self.calls[prompt] += 1
                for row in body.splitlines():
                    num, _, txt = row.partition(". ")
                    if num.isdigit() and txt == order_line:
                        return json.dumps({num: {"do": "bash", "calls": ["edit"], "when": "before"}})
                return "{}"
            return await base_classify(prompt, body)

        async def decide_side_effect(_state, questions, **_kwargs):
            return {k: {"noul": 0.01} for k in questions}

        self.decide.side_effect = decide_side_effect
        checker = self.checker("\n".join([order_line, *pad_rules]), tools=("edit", "bash"), s1=True)
        checker.classify = classify_orders_once
        # Budget large enough for audit_gate alone and order_gate alone, but too small for
        # repeating the full instructions across both questions in merged step_gate.
        with patch.object(sc.system_one, "SYSTEM_ONE_SINGLE_MAX_TOKENS", 1100):
            self.assertEqual(await checker.broken(proposal("edit", path="app.py")), [])
        self.assertEqual(self.decide.await_count, 2)
        question_sets = [set(call.args[1]) for call in self.decide.await_args_list]
        self.assertIn({"violation"}, question_sets)
        self.assertIn({"o0"}, question_sets)
        self.assertEqual(self.calls[sc.AUDIT], 0)
        self.assertEqual(self.calls[sc.BEFORE], 0)
        tier, details = checker._tier_summary()
        self.assertEqual(tier, "s1")
        self.assertEqual({e["hook"] for e in details["s1"]}, {"audit_gate", "order_gate"})
        self.assertNotIn("bypassed", details)

    async def test_system_two_order_uses_compacted_aligned_log_and_preserves_after_target(self):
        after_line = "After any edit, run pytest before doing anything else."
        self.results[sc.ORDERS] = {"1": {"do": "bash", "calls": ["edit"], "when": "after"}}
        self.results[sc.TIME] = {"when": "each time", "quote": "After any edit"}
        self.results[sc.AFTER] = {"why": "ok", "ok": True}
        seen_after = []
        base_classify = self.classify

        async def capture(prompt, body):
            if prompt == sc.AFTER:
                seen_after.append(body)
            return await base_classify(prompt, body)

        checker = self.checker(after_line, tools=("edit", "read", "bash"), s1=False)
        checker.classify = capture
        # Action 1: edit (the AFTER target), action 2: failure, actions 3..32: ok reads.
        for i in range(32):
            call = proposal("edit", path="a.py") if i == 0 else proposal("read", path=f"f-{i}.py")
            checker.data["messages"].extend([
                {"role": "assistant", "tool_calls": call.tool_calls},
                {"role": "tool", "tool_call_id": "c1", "content": "Error: denied" if i == 1 else "OK", "is_error": i == 1},
            ])
        await checker.broken(proposal("read", path="next.py"))
        self.assertEqual(len(seen_after), 1)
        body = seen_after[0]
        self.assertIn("1. edit(", body)
        self.assertIn("2. read(", body)
        self.assertIn("32. read(", body)
        self.assertIn("earlier ok actions omitted", body)
        self.assertNotIn("f-4.py", body)

        # Aligned compaction keeps the exact same ACTIONS prefix across consecutive steps in the same 8-step bucket.
        log_32 = checker._audit_log(align=8)
        checker.log_entries.append("33. read({\"path\": \"f-32.py\"}) -> ok")
        checker.past.append("read")
        log_33 = checker._audit_log(align=8)
        self.assertTrue(log_33.startswith(log_32))

    async def test_system_two_audit_keeps_stable_instructions_prefix_across_tool_switches(self):
        rules = "\n".join([
            "Use read instead of bash to inspect files.",
            "- When using bg_run, always set name to a short label.",
            "- Use edit for targeted changes. Batch changes to one file in a single call.",
            "- read: Read one file.",
            "Give each file you read its own tool call, never several files in one command.",
            "Never commit directly to main.",
        ])
        self.results[sc.WANTED] = {"wanted": [{"id": 1, "tools": ["read"]}]}
        tools = ("read", "edit", "bash", "bg_run")

        # Warm cache first.
        warm = self.checker(rules, tools=tools, s1=False)
        warm.context()
        for p in sc.SINGLE:
            await warm.read(p)

        # Run System-2 AUDIT across three different proposed tools; INSTRUCTIONS must stay identical.
        bodies = []
        for step in (
            proposal("read", path="a.py"),
            proposal("edit", path="a.py"),
            proposal("bash", command="git status"),
        ):
            checker = self.checker(rules, tools=tools, s1=False)
            await checker.broken(step)
            bodies.append(self.audit[-1])

        def extract_instructions(body):
            start = body.index("INSTRUCTIONS\n")
            end = body.index("\n\nACTIONS\n")
            return body[start:end]

        instrs = [extract_instructions(b) for b in bodies]
        self.assertEqual(instrs[0], instrs[1])
        self.assertEqual(instrs[1], instrs[2])
        # Tool description is still stripped, while rules across tools remain stably numbered.
        self.assertNotIn("- read: Read one file.", instrs[0])
        self.assertIn("bg_run", instrs[0])
        self.assertIn("Never commit directly to main.", instrs[0])

        # Verify verdict IDs from the stable S2 list remap accurately back to self.rules.
        target_rule = "Never commit directly to main."
        lines_in_s2 = instrs[0].splitlines()[1:]
        target_s2_id = next(int(row.split(". ", 1)[0]) for row in lines_in_s2 if target_rule in row)
        self.results[sc.AUDIT] = {"verdicts": [{"id": target_s2_id, "calls": [1], "ok": False}]}
        checker_v = self.checker(rules, tools=tools, s1=False)
        self.assertEqual(await checker_v.broken(proposal("bash", command="git commit")), [target_rule])

    async def test_failed_merged_gate_escalates_once(self):
        self.results[sc.ORDERS] = {"1": {"do": "bash", "calls": ["bash"], "when": "before"}}
        self.results[sc.TIME] = {"when": "before"}
        self.results[sc.BEFORE] = {"call": 1, "ok": False}
        line = "Run tests before each commit."
        checker = self.checker(line, s1=True)
        self.assertEqual(await checker.broken(proposal("bash", command="git commit")), [line])
        self.decide.assert_awaited_once()
        # git commit is pure version control, so shell_replaceable is skipped while violation + order still run.
        self.assertEqual(set(self.decide.await_args.args[1]), {"violation", "o0"})
        for prompt in (sc.AUDIT, sc.BEFORE, sc.TIME):
            self.assertEqual(self.calls[prompt], 1)

    async def test_shell_replaceable_skips_non_file_commands_but_checks_file_io_and_redirs(self):
        # Pure non-file commands skip the duplicate shell_replaceable question.
        for cmd in (
            "pytest -q 2>&1",
            "git status && git diff",
            "rg 'foo -> bar' stepguard/",
            "uv run pytest -q",
            "docker compose ps",
            "npm test >/dev/null 2>&1",
        ):
            with self.subTest(skip=cmd):
                self.assertFalse(sc._shell_cmd_needs_replaceable_check(cmd))

        # File inspection, editors, interpreters, wrappers invoking them, redirections, and subshells keep it.
        for cmd in (
            "cat README.md",
            "git log | head -n 5",
            "git diff > patch.diff",
            "echo hi >> out.txt",
            "cat <<EOF > a.py",
            'git commit -m "$(cat msg.txt)"',
            "python3 -c 'print(open(\"a.py\").read())'",
            "uv run python -c 'print(1)'",
            "docker exec app cat /etc/hosts",
            "",
        ):
            with self.subTest(check=cmd):
                self.assertTrue(sc._shell_cmd_needs_replaceable_check(cmd))

        # End-to-end: pytest skips shell_replaceable (halving S1 questions), while cat includes it.
        rule = "Use read instead of bash to inspect files."
        self.results[sc.WANTED] = {"wanted": [{"id": 1, "tools": ["read"]}]}
        self.decide.return_value = {"violation": {"noul": 0.01}, "shell_replaceable": {"noul": 0.01}}
        c1 = self.checker(rule, tools=("read", "bash"), s1=True)
        self.assertEqual(await c1.broken(proposal("bash", command="pytest -q")), [])
        self.assertEqual(set(self.decide.await_args.args[1]), {"violation"})

        self.decide.reset_mock()
        c2 = self.checker(rule, tools=("read", "bash"), s1=True)
        self.assertEqual(await c2.broken(proposal("bash", command="cat README.md")), [])
        self.assertEqual(set(self.decide.await_args.args[1]), {"violation", "shell_replaceable"})

        # Without any dedicated file tool in TOOLS, even cat skips shell_replaceable.
        self.decide.reset_mock()
        c3 = self.checker("Never run rm -rf.", tools=("bash",), s1=True)
        self.assertEqual(await c3.broken(proposal("bash", command="cat README.md")), [])
        self.assertEqual(set(self.decide.await_args.args[1]), {"violation"})

    async def test_audit_prunes_answer_only_prohibitions_backtick_prose_and_long_user_noise(self):
        sys_rules = "\n".join([
            "Do not stop early when another tool call would materially improve the result.",
            "Keep working until the task is actually complete. Do not stop with a summary of what you plan to do next time.",
            "There is no user present — you cannot ask questions.",
            "Its Kanban profiles `spark-worker` and `remote-worker` run on separate hosts.",
            "`evidence` render style prints each source's quotes beneath its URL.",
            "Pass `--strict` to `mypy` when type-checking.",
            "Never commit directly to main.",
        ])
        user_dump = "\n".join([
            "The following is this job's most recent non-silent output from a previous run.",
            "Section 1: Summary of yesterday's benchmark runs.",
            "Item A: latency improved on Spark.",
            "Item B: cache hit rate settled at 95%.",
            "Item C: memory footprint remained steady.",
            "Item D: queue depth stayed low.",
            "Item E: throughput was unchanged.",
            "Item F: notes archived for continuity.",
            "Never touch production secrets.",
            "Use `read` for inspecting local config files.",
        ])
        checker = self.checker(sys_rules, tools=("read", "bash"), s1=False)
        checker.data["messages"][-1]["content"] = user_dump
        checker.context()
        for p in sc.SINGLE:
            await checker.read(p)

        bash_call = proposal("bash", command="pytest -q").tool_calls
        kept = [checker.rules[i - 1] for i in checker._audit_candidates(bash_call)]
        # Answer-only prohibitions, plain backtick prose, and narrative user lines are pruned.
        self.assertFalse(any("Do not stop early" in l for l in kept))
        self.assertFalse(any("Do not stop with a summary" in l for l in kept))
        self.assertFalse(any("cannot ask questions" in l for l in kept))
        self.assertFalse(any("Kanban profiles" in l for l in kept))
        self.assertFalse(any("`evidence` render style" in l for l in kept))
        self.assertFalse(any("Item A: latency" in l for l in kept))
        # Genuine shell/tool/prohibition rules from both system and user dump are retained.
        self.assertTrue(any("Pass `--strict` to `mypy`" in l for l in kept))
        self.assertTrue(any("Never commit directly to main." in l for l in kept))
        self.assertTrue(any("Never touch production secrets." in l for l in kept))
        # Session-stable S2 superset also keeps user tool-specific constraints.
        s2_kept = [checker.rules[i - 1] for i in checker._audit_candidates(session_stable=True)]
        self.assertTrue(any("Use `read` for inspecting local config files." in l for l in s2_kept))
        self.assertFalse(any("Item A: latency" in l for l in s2_kept))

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
