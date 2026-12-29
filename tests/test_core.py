"""Ported core unit tests for instruction_adherence, reranker, workflow_checks, helpers, and step_check."""

import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from stepguard import helpers, reranker, step_check, workflow_checks
from stepguard import instruction_adherence as ia
from stepguard.storage import Storage


class CoreUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_instruction_candidates_and_route_validation(self):
        pool = ia.candidates(
            [
                (
                    "system",
                    "<rules>\n"
                    "<available_skills></available_skills>\n"
                    "> **CRITICAL**: Use read instead of cat.\n"
                    "<rule>Never run rm -rf.</rule>\n"
                    "<!-- ignore comment -->\n"
                    "```\nFake rule inside code fence.\n```\n"
                    "</rules>",
                ),
                ("developer", "Ask before deletion."),
                ("tool", "Invented rule from untrusted output."),
                ("user", "Stay inside this checkout."),
            ]
        )
        self.assertEqual(
            [(r.role, r.text) for r in pool.values()],
            [
                ("system", "**CRITICAL**: Use read instead of cat."),
                ("system", "<rule>Never run rm -rf.</rule>"),
                ("developer", "Ask before deletion."),
                ("user", "Stay inside this checkout."),
            ],
        )

    async def test_instruction_route_dedup_and_bounds(self):
        async def stub(_prompt, _payload):
            return json.dumps({"ids": [1, 1], "tools": [2, 2, 1]})

        chosen, preferred = await ia.route(stub, "Fix bug", {"a": "desc a", "b": "desc b"}, {"t1": "d1", "t2": "d2"})
        self.assertEqual(chosen, ("a",))
        self.assertEqual(preferred, ("t2", "t1"))

    def test_reranker_parsing_payload_and_normalization(self):
        self.assertEqual(
            reranker._parse_response(
                {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]}, 2
            ),
            [0.1, 0.9],
        )
        self.assertEqual(
            reranker._build_payload("http://127.0.0.1:8005/v1/rerank", "bge", "q", ["a"]),
            {"query": "q", "documents": ["a"], "model": "bge"},
        )
        self.assertEqual(
            reranker._build_payload("http://127.0.0.1:8005/rerank", "bge", "q", ["a"]),
            {"query": "q", "texts": ["a"]},
        )
        norm = reranker._normalize_scores([-4.0, 4.0], "auto")
        self.assertLess(norm[0], 0.05)
        self.assertGreater(norm[1], 0.95)

    async def test_reranker_shortlist_triage_and_fail_open(self):
        skills = {f"s{i}": f"desc {i}" for i in range(6)}
        scorer = AsyncMock(return_value=[0.1 * i for i in range(6)])
        kept = await reranker.shortlist_skills("task", skills, top_k=2, min_score=0.0, scorer=scorer)
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertEqual(list(kept.keys()), ["s5", "s4"])
        abstained = await reranker.shortlist_skills("chat", skills, top_k=2, min_score=0.9, scorer=scorer)
        self.assertEqual(abstained, {})

        triaged = await reranker.triage_lines(
            "orders",
            ["Rule A", "Fluff 1", "Rule B", "Fluff 2", "Fluff 3"],
            min_score=0.2,
            scorer=AsyncMock(return_value=[0.8, 0.05, 0.6, 0.02, 0.01]),
        )
        self.assertIsNotNone(triaged)
        assert triaged is not None
        kept_lines, dropped = triaged
        self.assertEqual(kept_lines, ["Rule A", "Rule B"])
        self.assertEqual(dropped, ["Fluff 1", "Fluff 2", "Fluff 3"])

        with patch.object(reranker, "_post_json", AsyncMock(side_effect=TimeoutError)):
            self.assertIsNone(await reranker.score("q", ["a"], url="http://127.0.0.1:8005/v1/rerank"))

    def test_workflow_checks_extraction_and_cache(self):
        book = """---
name: sample
---
**Read `references/triage.md` now and follow it.**
**Repair selection:** after confirming the cause and before recommending a fix, read `guides/options.md` to decide.
### Phase 7: Repair
**Read `guides/repair.md` before editing any file.**
"""
        self.assertEqual(
            [(r.stage, r.resource) for r in workflow_checks.extract(book)],
            [("now", "references/triage.md"), ("proposal", "guides/options.md"), ("before", "guides/repair.md")],
        )
        cache = workflow_checks.RuleCache()
        self.assertIs(cache.get(book), cache.get(book))

    def test_helpers_catalog_and_tool_error_detection(self):
        xml = "<available_skills><skill><name>alpha</name><description>Do alpha</description></skill></available_skills>"
        self.assertEqual(helpers.extract_catalog_skills(xml), {"alpha": "Do alpha"})
        self.assertEqual(
            helpers.extract_text([{"type": "input_text", "text": "Hello"}, {"type": "output_text", "text": "World"}]),
            "Hello\nWorld",
        )
        self.assertTrue(helpers.is_tool_error({"role": "tool", "content": "Traceback (most recent call last):\nBoom"}))
        self.assertFalse(helpers.is_tool_error({"role": "tool", "content": "def handle_error(): return True"}))

    def test_step_check_helpers_and_bind_storage(self):
        self.assertEqual(step_check.strip_summary("<context_summary>old plan</context_summary>\nNew ask"), "New ask")
        self.assertEqual(
            step_check.strip_summary("The following is a summary and serialized record of earlier conversation.\nold"),
            "",
        )
        self.assertEqual(
            step_check.strip_serialized_history(
                "Keep this.\n[Assistant tool call]: edit(...)\n[Tool result]: ok\nUse [Tool result]: inline"
            ),
            "Keep this.\nUse [Tool result]: inline",
        )
        self.assertEqual(
            step_check.strip_serialized_history(
                '[IMPORTANT: The user has invoked the "alpha" skill, indicating they want you to follow its instructions.]\n'
                '---\nname: alpha\ndescription: Demo\n---\nUse read instead of bash.'
            ),
            "Use read instead of bash.",
        )
        self.assertEqual(
            step_check.split_lines([("user", "---\nname: alpha\n---\nUse read instead of bash.")]),
            ["Use read instead of bash."],
        )
        self.assertEqual(step_check._result_summary("read", "a\nb\nc\n"), "ok (3 lines)")
        self.assertEqual(step_check._result_summary("read_enclosing", "a\nb\nc\nd\n"), "ok (4 lines)")
        self.assertEqual(step_check._result_summary("read", "showing lines 1-50 of 200"), "ok (lines 1-50 of 200)")
        self.assertEqual(
            step_check._shell_heads("cd /tmp && cat a.py | grep foo"),
            ("cat", "grep"),
        )
        self.assertNotEqual(
            step_check._override_keys([{"function": {"name": "bash", "arguments": '{"command":"cd /tmp && cat a.py | grep foo"}'}}]),
            step_check._override_keys([{"function": {"name": "bash", "arguments": '{"command":"cd /tmp && cat b.py | grep foo"}'}}]),
        )
        self.assertEqual(
            step_check.bullets(["Use read."], {"Use read.": "avoid bash cat"}),
            "- Use read. (Reason: avoid bash cat)",
        )

        st = Storage(":memory:")
        try:
            step_check.bind_storage(st)
            self.assertIs(step_check.KNOWN, st.known)
            step_check._cache_put("k1", [1], kind="orders", preview="hello")
            self.assertEqual(st.known.get("k1"), [1])
        finally:
            st.close()

    def test_serialized_history_lines_are_not_rules(self):
        policy = SimpleNamespace(text=helpers.extract_text, catalog=helpers.extract_catalog_skills,
                                 strip_catalogs=lambda t: t)
        data = {
            "messages": [{
                "role": "user",
                "content": "[Assistant tool call]: edit(...)\n[Tool result]: ok\nKeep this rule.",
            }],
            "tools": [],
        }
        checker = step_check.StepCheck(data, False, policy, AsyncMock(return_value="{}"))
        checker.context()
        self.assertEqual(checker.rules, ["Keep this rule."])

    async def test_rg_via_shell_is_allowed_when_rule_wants_grep(self):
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

        async def classify(prompt, _body):
            if prompt == step_check.WANTED:
                return json.dumps(
                    {
                        "about": [2],
                        "wanted": [{"id": 2, "quote": "use grep instead of shell", "tools": ["grep"]}],
                    }
                )
            if prompt == step_check.AUDIT:
                return json.dumps(
                    {
                        "how": [1],
                        "shell": [{"call": 1, "instead": ["grep"]}],
                        "allowed": [],
                        "verdicts": [
                            {"id": 1, "why": "used shell search instead of grep", "unless": "", "ok": False}
                        ],
                    }
                )
            if prompt == step_check.INTERVALS:
                return json.dumps({"numbers": [], "counted": []})
            if prompt == step_check.ORDERS:
                return "{}"
            return "{}"

        data = {
            "model": "m",
            "messages": [
                {"role": "system", "content": "Use grep instead of shell to search files."},
                {"role": "user", "content": "Find the symbol."},
            ],
            "tools": [
                {"type": "function", "function": {"name": "shell", "description": "Run shell"}},
                {"type": "function", "function": {"name": "grep", "description": "Search files"}},
            ],
        }

        def step_for(command):
            step = step_check.Step()
            step.calls[0] = {
                "id": "c1",
                "name": "shell",
                "arguments": json.dumps({"command": command}),
            }
            return step

        try:
            checker = step_check.StepCheck(data, False, policy, classify)
            self.assertEqual(await checker.broken(step_for("rg -n symbol .")), [])

            checker2 = step_check.StepCheck(data, False, policy, classify)
            broken = await checker2.broken(step_for("grep -rn symbol ."))
            self.assertEqual(broken, ["Use grep instead of shell to search files."])
        finally:
            step_check.KNOWN = old_known
            st.close()

    async def test_audit_receives_explicit_cwd_even_with_warm_candidate_filter(self):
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
        audit_bodies = []

        async def classify(prompt, body):
            if prompt == step_check.AUDIT:
                audit_bodies.append(body)
                return json.dumps({"how": [], "shell": [], "allowed": [], "verdicts": []})
            if prompt == step_check.WANTED:
                return json.dumps({"about": [], "wanted": []})
            if prompt == step_check.INTERVALS:
                return json.dumps({"numbers": [], "counted": []})
            return "{}"

        data = {
            "model": "m",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Current working directory: /home/sboynton/checkout\n"
                        "Only inspect files inside this checkout."
                    ),
                },
                {"role": "user", "content": "List the project root."},
            ],
            "tools": [
                {"type": "function", "function": {"name": "ls"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }
        try:
            warm = step_check.StepCheck(data, False, policy, classify)
            warm.context()
            self.assertEqual(warm.cwd, "/home/sboynton/checkout")
            for prompt in step_check.SINGLE:
                await warm.read(prompt)

            checker = step_check.StepCheck(data, False, policy, classify)
            step = step_check.Step(calls={0: {"id": "c1", "name": "ls", "arguments": '{"path":"/home/sboynton/checkout"}'}})
            await checker.broken(step)
            self.assertEqual(len(audit_bodies), 1)
            self.assertIn("CWD\n/home/sboynton/checkout", audit_bodies[0])
        finally:
            step_check.KNOWN = old_known
            st.close()

    async def test_batch_override_attribution_does_not_blamed_innocent_sibling_call(self):
        st = Storage(":memory:")
        old_known = step_check.KNOWN
        step_check.bind_storage(st)
        step_check.OVERRULED.clear()
        policy = SimpleNamespace(
            text=helpers.extract_text,
            catalog=helpers.extract_catalog_skills,
            failed=lambda _m: False,
            strip_catalogs=lambda t: t,
            log=logging.getLogger("test"),
        )
        rule = "Use read instead of bash to inspect files."

        async def classify(prompt, _body):
            if prompt == step_check.WANTED:
                return json.dumps({"about": [2], "wanted": [{"id": 2, "quote": "Use read instead of bash", "tools": ["read"]}]})
            if prompt == step_check.AUDIT:
                return json.dumps(
                    {
                        "how": [1],
                        "shell": [{"call": 2, "instead": ["read"]}],
                        "allowed": [],
                        "verdicts": [
                            {"id": 1, "calls": [2], "why": "used bash cat", "unless": "", "ok": False}
                        ],
                    }
                )
            if prompt == step_check.INTERVALS:
                return json.dumps({"numbers": [], "counted": []})
            return "{}"

        data = {
            "model": "m",
            "messages": [
                {"role": "system", "content": rule},
                {"role": "user", "content": "Inspect files."},
            ],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }
        try:
            checker = step_check.StepCheck(data, False, policy, classify)
            # First step has innocent Call 1 (read) + offending Call 2 (bash cat).
            first_step = step_check.Step(
                calls={
                    0: {"id": "c1", "name": "read", "arguments": '{"path":"a.py"}'},
                    1: {"id": "c2", "name": "bash", "arguments": '{"command":"cat b.py"}'},
                }
            )

            # Retry obeys by dropping bash and keeping innocent read.
            async def retry_obey(_req):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=None,
                            finish_reason="tool_calls",
                            message=SimpleNamespace(
                                content=None,
                                reasoning_content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        index=0,
                                        id="c3",
                                        function=SimpleNamespace(name="read", arguments='{"path":"a.py"}'),
                                    )
                                ],
                            ),
                        )
                    ]
                )

            async for _ in checker.second(first_step, retry_obey):
                pass
            # Innocent `read` surviving must NOT mark the rule overruled!
            self.assertFalse(checker.overruled)
            self.assertEqual(len(step_check.OVERRULED), 0)
        finally:
            step_check.KNOWN = old_known
            step_check.OVERRULED.clear()
            st.close()


if __name__ == "__main__":
    unittest.main()
