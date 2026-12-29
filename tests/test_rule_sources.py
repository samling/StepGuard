"""Source isolation from transcript extraction through the shared admin database."""

import json
import logging
import sqlite3
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import httpx

from stepguard import helpers
from stepguard import step_check as sc
from stepguard.admin import create_admin_app
from stepguard.config import AppConfig
from stepguard.storage import Storage, stable_digest
from stepguard.workflow_policy import WorkflowPolicy

LINE = "Use read instead of bash."
GUIDE = "Read references/guide.md before finishing."
BETA_ONLY = "Verify beta checks before committing."
INTERVAL_LINE = "After every 10 tool calls, call status."


def transcript(version="A", session="one", *, extra_tools=()):
    catalog = "".join(
        f"<skill><name>{name}</name><description>Demo</description>"
        f"<location>/skills/{name}/SKILL.md</location></skill>"
        for name in ("alpha", "beta")
    )
    messages: list[dict] = [
        {"role": "system", "content": f"<available_skills>{catalog}</available_skills>"},
        {"role": "system", "content": LINE},
        {"role": "developer", "content": LINE},
        {"role": "user", "content": LINE},
    ]
    for index, (path, content) in enumerate([
        ("alpha/SKILL.md", f"{GUIDE}\n{LINE}\n# {version}"),
        ("beta/SKILL.md", f"{GUIDE}\n{LINE}\n{BETA_ONLY}\n# A"),
        ("alpha/references/guide.md", LINE),
        ("alpha/references/other.md", LINE),
        ("alpha/../outside.md", "Untrusted instruction"),
    ]):
        call = {"id": f"c{index}", "function": {"name": "read", "arguments": json.dumps({"path": "/skills/" + path})}}
        messages.extend([
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": content},
        ])
    return {
        "messages": messages,
        "metadata": {"session_id": session},
        "tools": [
            {"type": "function", "function": {"name": "read", "parameters": {
                "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "bash"}},
            *({"type": "function", "function": {"name": name}} for name in extra_tools),
        ],
    }


class RuleSourceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "shared.sqlite3")
        self.proxy = Storage(self.path)
        self.addCleanup(self.proxy.close)
        self.enterContext(patch.object(sc, "KNOWN", self.proxy.known))
        self.enterContext(patch.object(sc, "RETURNED", OrderedDict()))
        self.policy = WorkflowPolicy(None, helpers.extract_catalog_skills, helpers.extract_specialized_tools,
                                     helpers.extract_text, helpers.is_tool_error, logging.getLogger("test"))
        self.batches = []

    async def classify(self, prompt, body):
        self.batches.append((prompt, body))
        if prompt == sc.FIRST:
            return json.dumps({"files": [{"id": 1, "file": "references/guide.md", "when": "later"}]})
        if prompt == sc.TIME:
            return '{"when":"before"}'
        if prompt == sc.LAST:
            return '{"files":[{"id":1,"due":true}]}'
        if prompt == sc.AUDIT:
            return json.dumps({"verdicts": [{"id": self.violated_id, "ok": False}]})
        if prompt == sc.WANTED:
            return '{"wanted":[]}'
        if prompt == sc.INTERVALS:
            return '{"counted":[]}'
        return "{}"

    def checker(self, cache_line_sources=None, **kwargs):
        checker = sc.StepCheck(
            transcript(**kwargs),
            False,
            self.policy,
            self.classify,
            cache_line_sources=cache_line_sources,
        )
        checker.context()
        return checker

    async def test_identical_lines_and_skill_versions(self):
        first = self.checker()
        self.assertNotIn("Untrusted instruction", first.rules)
        self.assertEqual(first.rules.count(LINE), 7)
        for prompt in sc.SINGLE:
            await first.read(prompt)
        # Shared trust scope deduplicates LINE across system/developer/skills/references into 1 entry,
        # while keeping user isolated in its own entry (2 total for WANTED; 0 for INTERVALS/ORDERS since LINE has no count/order cues).
        wanted_entries = self.proxy.known.search(kind="wanted", query=LINE)
        self.assertEqual(len({e["key"] for e in wanted_entries}), 2)
        self.assertEqual(len(self.proxy.known.search(kind="intervals", query=LINE)), 0)
        self.assertEqual(len(self.proxy.known.search(kind="orders", query=LINE)), 0)
        self.assertEqual(len(self.proxy.known.search(kind="orders", query=GUIDE)), 1)
        self.assertEqual(len(self.proxy.known.search(kind="orders", query=BETA_ONLY)), 1)
        self.assertTrue(all(body.count(LINE) <= 1 for _, body in self.batches))
        for guide in first.guides:
            await first.files(guide)
            await first.meant("same claim", True, guide[0])
        # Same claim across alpha and beta shares 1 canonical TIME entry; alpha and beta guides differ (BETA_ONLY) -> 2 FIRST entries.
        self.assertEqual(len(self.proxy.known.search(kind="time")), 1)
        self.assertEqual(len(self.proxy.known.search(kind="first")), 2)
        self.batches.clear()
        again = self.checker()
        await again.read(sc.WANTED)
        self.assertFalse(self.batches)
        self.assertEqual(again.known_hits, 3)
        edited = self.checker(version="B", session="two")
        await edited.read(sc.WANTED)
        # Unchanged line text keeps its canonical key across session and guide-version changes.
        self.assertEqual(edited.known_misses, 0)
        self.assertEqual(edited.known_hits, 3)
        # Provenance links still expose alpha, beta, and user entries in Cache Inspector queries.
        self.assertEqual(len(self.proxy.known.search(kind="wanted", skill="beta")), 2)
        self.assertEqual(len(self.proxy.known.search(kind="wanted", skill="alpha")), 2)
        self.assertEqual(len(self.proxy.known.search(kind="wanted", source_type="user")), 1)

    async def test_canonical_keys_share_across_paths_inline_and_unrelated_tools(self):
        # Warm cache with Pi-style catalog skill + core tools.
        pi_checker = self.checker()
        for prompt in sc.SINGLE:
            await pi_checker.read(prompt)
        for guide in pi_checker.guides:
            await pi_checker.files(guide)
        self.batches.clear()

        # Adding unrelated MCP / non-core tools produces 0 cache misses on existing rules.
        mcp_checker = self.checker(extra_tools=("mcp__github__list_prs", "mcp__linear__create_issue", "todo_write"))
        for prompt in sc.SINGLE:
            await mcp_checker.read(prompt)
        self.assertEqual(mcp_checker.known_misses, 0)
        self.assertFalse(self.batches)

        # Same skill loaded inline (role="user", different path, with frontmatter) hits the exact same cache entries!
        hermes_body = (
            '[IMPORTANT: The user has invoked the "alpha" skill, indicating they want you to follow its instructions.]\n\n'
            f"---\nname: alpha\n---\n{GUIDE}\n{LINE}\n# Different heading"
        )
        hermes_checker = sc.StepCheck(
            {
                "messages": [{"role": "user", "content": hermes_body}],
                "tools": [
                    {"type": "function", "function": {"name": "read"}},
                    {"type": "function", "function": {"name": "bash"}},
                    {"type": "function", "function": {"name": "mcp__slack__post"}},
                ],
            },
            False,
            self.policy,
            self.classify,
        )
        hermes_checker.context()
        for prompt in sc.SINGLE:
            await hermes_checker.read(prompt)
        for guide in hermes_checker.guides:
            await hermes_checker.files(guide)
        self.assertEqual(hermes_checker.known_misses, 0)
        self.assertFalse(self.batches)

        # A line that explicitly mentions an extra tool includes it in its tool projection, without busting other lines.
        mention_data = {
            "messages": [
                {"role": "system", "content": f"{LINE}\nAlways use investigation before editing."},
            ],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
                {"type": "function", "function": {"name": "investigation"}},
            ],
        }
        mention_checker = sc.StepCheck(mention_data, False, self.policy, self.classify)
        mention_checker.context()
        self.assertEqual(mention_checker._line_tools(LINE), ("bash", "read"))
        self.assertEqual(mention_checker._line_tools("Always use investigation before editing."), ("bash", "investigation", "read"))
        await mention_checker.read(sc.WANTED)
        # LINE was a cache hit; only the new line referencing `investigation` missed.
        self.assertEqual(mention_checker.known_hits, 1)
        self.assertEqual(mention_checker.known_misses, 1)

    async def test_prefilters_skip_non_matching_lines_and_keep_real_rules(self):
        data = {
            "messages": [
                {
                    "role": "system",
                    "content": "\n".join([
                        "Alpha is a helpful design companion.",
                        LINE,
                        GUIDE,
                        "2. Verify that the test fails after step 3 for each guard.",
                        "**On a failed fix:** 3 failed attempts = smart escalation.",
                        INTERVAL_LINE,
                    ]),
                },
                {"role": "user", "content": "Inspect README.md"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
                {"type": "function", "function": {"name": "status"}},
            ],
        }
        checker = sc.StepCheck(data, False, self.policy, self.classify)
        checker.context()
        for prompt in sc.SINGLE:
            await checker.read(prompt)
        # Only INTERVAL_LINE matches INTERVALS; numbered steps, failure caps, and plain prose trigger 0 calls.
        self.assertEqual(len(self.proxy.known.search(kind="intervals")), 1)
        self.assertIn(INTERVAL_LINE, self.proxy.known.search(kind="intervals")[0]["preview"])
        self.assertFalse(self.proxy.known.search(source_type="user"))
        self.assertFalse(self.proxy.known.search(query="Alpha is a helpful"))

    async def test_check_reads_all_prompts_and_guides_in_one_cache_lookup(self):
        checker = self.checker()
        calls = []
        lookup = self.proxy.known.lookup_keys

        def measured(keys, sources_by_key=None):
            calls.append(set(keys))
            return lookup(keys, sources_by_key=sources_by_key)

        with patch.object(self.proxy.known, "lookup_keys", side_effect=measured):
            checker.read_ahead()
            ahead = checker.ahead
            assert ahead is not None
            await ahead
        self.assertEqual(len(calls), 1)
        line_keys = {checker._line_key(prompt, source, line)
                     for prompt in sc.SINGLE
                     for source, line in zip(checker.sources, checker.rules, strict=True)
                     if checker._line_eligible(prompt, line)}
        guide_keys = {checker._files_key(source, sc.split_lines([("system", text)]))
                      for source, text in checker.arrived}
        self.assertEqual(calls[0], line_keys | guide_keys)

    async def test_audit_prompt_uses_warm_cached_candidates_and_maps_ids(self):
        data = {
            "messages": [{"role": "system", "content": "Alpha is a design helper.\nUse read instead of bash."}],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }
        seen = []

        async def classify(prompt, body):
            seen.append((prompt, body))
            if prompt == sc.WANTED:
                for line in body.splitlines():
                    number, _, text = line.partition(". ")
                    if number.isdigit() and text == "Use read instead of bash.":
                        return json.dumps({"wanted": [{"id": int(number), "quote": "Use read", "tools": ["read"]}]})
                return json.dumps({"wanted": []})
            if prompt == sc.INTERVALS:
                return json.dumps({"counted": []})
            if prompt == sc.AUDIT:
                if "1. Alpha is a design helper." in body:
                    return json.dumps({"verdicts": [{"id": 2, "ok": False, "why": "used bash"}]})
                return json.dumps({"how": [1], "verdicts": [{"id": 1, "ok": False, "why": "used bash"}]})
            return "{}"

        warm = sc.StepCheck(data, False, self.policy, classify)
        warm.context()
        self.assertEqual(warm.rules, ["Alpha is a design helper.", "Use read instead of bash."])
        for prompt in sc.SINGLE:
            await warm.read(prompt)

        checker = sc.StepCheck(data, False, self.policy, classify)
        checker.context()
        step = sc.Step(calls={0: {"name": "bash", "arguments": "{}", "id": "call"}})
        self.assertEqual(await checker.broken(step), ["Use read instead of bash."])
        audit_body = next(body for prompt, body in seen if prompt == sc.AUDIT)
        self.assertIn("1. Use read instead of bash.", audit_body)
        self.assertNotIn("Alpha is a design helper.", audit_body)

        self.proxy.known.clear()
        seen.clear()
        cold = sc.StepCheck(data, False, self.policy, classify)
        cold.context()
        self.assertEqual(await cold.broken(step), ["Use read instead of bash."])
        audit_body = next(body for prompt, body in seen if prompt == sc.AUDIT)
        self.assertIn("1. Alpha is a design helper.", audit_body)
        self.assertIn("2. Use read instead of bash.", audit_body)

    async def test_disabled_source_cache_is_not_read_or_written(self):
        enabled = frozenset({"system", "developer", "skill", "reference"})
        calls = []

        async def classify_source(prompt, _body, source):
            calls.append((prompt, source.source_type))
            if prompt == sc.WANTED and source.source_type == "user":
                return '{"wanted":[{"id":2,"quote":"Use read","tools":["read"]}]}'
            return '{"wanted":[]}'

        first = self.checker(cache_line_sources=enabled)
        first.classify_source = classify_source
        await first.read(sc.WANTED)
        self.assertFalse(self.proxy.known.search(kind="wanted", source_type="user"))
        self.assertTrue(self.proxy.known.search(kind="wanted", source_type="system"))
        self.assertEqual(len(first.known(sc.WANTED)), 1)
        # 2 unique shared eligible lines (LINE, GUIDE) + 1 uncached user line (LINE) = 3 misses.
        self.assertEqual(first.known_misses, 3)

        calls.clear()
        second = self.checker(cache_line_sources=enabled)
        second.classify_source = classify_source
        await second.read(sc.WANTED)
        self.assertEqual(second.known_hits, 2)
        self.assertEqual(second.known_misses, 1)
        self.assertEqual([source_type for _, source_type in calls], ["user"])
        self.assertFalse(self.proxy.known.search(kind="wanted", source_type="user"))
        self.assertEqual(len(second.known(sc.WANTED)), 1)

    async def test_duplicate_line_attribution_and_guide_file_isolation(self):
        checker = self.checker()
        self.violated_id = next(i for i, (s, line) in enumerate(zip(checker.sources, checker.rules, strict=True), 1)
                                if s.skill == "beta" and line == LINE)
        step = sc.Step(calls={0: {"name": "bash", "arguments": "{}", "id": "call"}})
        self.assertEqual(await checker.broken(step), [LINE])
        self.assertEqual([s.skill for s in checker.rule_sources[LINE]], ["beta"])
        # Only alpha's guide.md was read.
        self.assertEqual(await checker.overdue("Done"), [GUIDE])
        self.assertEqual([s.skill for s in checker.rule_sources[GUIDE]], ["beta"])
        self.assertEqual(await self.checker().overdue("Done"), [])
        self.assertEqual(await self.checker(session="two").overdue("Done"), [GUIDE])

    async def test_line_classifications_reuse_unchanged_text_and_follow_changes(self):
        first = self.checker()

        async def classify_source(prompt, body, _source):
            for row in body.splitlines():
                number, _, text = row.partition(". ")
                if number.isdigit() and text == LINE:
                    return json.dumps({"wanted": [{"id": int(number), "tools": ["read"]}]})
            return '{"wanted":[]}'

        first.classify_source = classify_source
        await first.read(sc.WANTED)
        edited = self.checker()
        # Changing only ignored headings keeps the same canonical cache entries.
        edited.data["messages"][1]["content"] += "\n# Different context"
        edited.data["messages"][9]["content"] += "\n# Revised guide"
        edited.context()
        await edited.read(sc.WANTED)
        self.assertEqual(edited.known_misses, 0)
        self.assertEqual(edited.known_hits, 3)
        wanted = edited.known(sc.WANTED)
        self.assertEqual(len(wanted), 7)
        self.assertTrue(all(edited.rules[item["id"] - 1] == LINE for item in wanted))

        changed = self.checker()
        changed.data["messages"][1]["content"] = "Use read_file instead of bash."
        changed.context()
        await changed.read(sc.WANTED)
        self.assertEqual(changed.known_misses, 1)
        self.assertEqual(changed.known_hits, 3)

        # Adding a core tool (grep) invalidates canonical WANTED keys for the updated core toolset.
        tools = self.checker()
        tools.data["tools"].append({"type": "function", "function": {"name": "grep"}})
        tools.context()
        await tools.read(sc.WANTED)
        self.assertEqual(tools.known_misses, 3)
        self.assertEqual(tools.known_hits, 0)

    async def test_inline_skill_retains_user_authority(self):
        checker = self.checker()
        checker.data["messages"] = [{"role": "user", "content": f'<skill name="alpha">{LINE}</skill>\nDo this.'}]
        checker.context()
        self.assertEqual(checker.rules, [LINE, "Do this."])
        self.assertEqual(checker.sources[0].role, "user")
        self.assertEqual(checker.sources[0].skill, "alpha")
        self.assertEqual(checker.sources[1].source_type, "user")

    async def test_skill_content_wrappers_and_trailing_request(self):
        body = (f'<skill_content name="alpha">\n{LINE}\n'
                'Base directory for this skill: file:///skills/alpha\n</skill_content>\n'
                f'<skill_content name="beta">{LINE}</skill_content>\nInspect the file.')
        checker = sc.StepCheck(
            {
                "input": body,
                "tools": [
                    {"type": "function", "name": "read"},
                    {"type": "function", "name": "bash"},
                ],
            },
            True,
            self.policy,
            self.classify,
        )
        checker.context()
        self.assertEqual([s.skill for s, line in zip(checker.sources, checker.rules, strict=True) if line == LINE],
                         ["alpha", "beta"])
        self.assertEqual(checker.guides[0][0].source_path, "/skills/alpha/SKILL.md")
        self.assertTrue(all(s.role == "user" for s in checker.sources))
        self.assertEqual(checker.sources[-1].source_type, "user")
        await checker.read(sc.WANTED)
        self.assertEqual(self.proxy.known.skills(), ["alpha", "beta"])
        self.assertFalse(self.proxy.known.search(source_type="user", query=LINE))

    async def test_hermes_inline_skill_splits_skill_and_user_instruction(self):
        body = (
            '[IMPORTANT: The user has invoked the "alpha" skill, indicating they want you to follow its instructions. '
            'The full skill content is loaded below.]\n\n'
            '# Alpha\n\nUse read instead of bash.\n\n'
            '[Skill directory: /skills/alpha]\n'
            'Resolve any relative paths in this skill (e.g. `scripts/foo.js`) against that directory, '
            'then run them with the terminal tool using the absolute path.\n\n'
            'The user has provided the following instruction alongside the skill invocation: Inspect app.py\n\n'
            '[Runtime note: in a subagent]'
        )
        checker = sc.StepCheck({
            "messages": [{"role": "user", "content": body}],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }, False, self.policy, self.classify)
        checker.context()
        self.assertEqual(checker.task, "Inspect app.py")
        self.assertTrue(checker.fresh)
        rules = "\n".join(checker.rules)
        self.assertNotIn("[IMPORTANT:", rules)
        self.assertNotIn("Skill directory", rules)
        self.assertNotIn("Runtime note", rules)
        skill_lines = [s for s, line in zip(checker.sources, checker.rules, strict=True)
                       if line == "Use read instead of bash."]
        self.assertEqual([(s.source_type, s.skill, s.role) for s in skill_lines], [("skill", "alpha", "user")])
        user_lines = [line for s, line in zip(checker.sources, checker.rules, strict=True)
                      if s.source_type == "user"]
        self.assertEqual(user_lines, ["Inspect app.py"])
        self.assertEqual([s.skill for s, _ in checker.guides], ["alpha"])

    async def test_hermes_inline_skill_bundle_separates_skills_and_instruction(self):
        body = (
            '[IMPORTANT: The user has invoked the "backend-dev" skill bundle, loading 2 skills together. '
            'Treat every skill below as active guidance for this turn.]\n\n'
            'Bundle: backend-dev\nSkills loaded: test-driven-development, code-review\n\n'
            'User instruction: Fix the failing retrieval test\n\n'
            '[Loaded as part of the "backend-dev" skill bundle.]\n\n'
            '# Test Driven\n\nUse read instead of bash.\n\n'
            '[Loaded as part of the "backend-dev" skill bundle.]\n\n'
            '# Code Review\n\nAsk before deletion.'
        )
        checker = sc.StepCheck({
            "messages": [{"role": "user", "content": body}],
            "tools": [
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }, False, self.policy, self.classify)
        checker.context()
        self.assertEqual(checker.task, "Fix the failing retrieval test")
        skills = [(s.skill, line) for s, line in zip(checker.sources, checker.rules, strict=True)
                  if s.source_type == "skill"]
        self.assertIn(("test-driven-development", "Use read instead of bash."), skills)
        self.assertIn(("code-review", "Ask before deletion."), skills)
        self.assertNotIn("[Loaded as part of", "\n".join(checker.rules))
        self.assertEqual([line for s, line in zip(checker.sources, checker.rules, strict=True)
                          if s.source_type == "user"], ["Fix the failing retrieval test"])

    async def test_hermes_bare_skill_message_has_no_user_instruction(self):
        body = (
            '[IMPORTANT: The user has invoked the "alpha" skill, indicating they want you to follow its instructions. '
            'The full skill content is loaded below.]\n\n'
            '# Alpha\n\nUse read instead of bash.'
        )
        checker = sc.StepCheck({"messages": [{"role": "user", "content": body}], "tools": []},
                                False, self.policy, self.classify)
        checker.context()
        self.assertEqual(checker.task, "")
        self.assertFalse(checker.fresh)
        self.assertEqual([(s.source_type, s.skill, line)
                          for s, line in zip(checker.sources, checker.rules, strict=True)],
                         [("skill", "alpha", "Use read instead of bash.")])

    async def test_manual_label_is_reversible_and_specific_to_one_legacy_record(self):
        st = self.proxy
        st.known.set_with_meta("old", [], "wanted", LINE)
        st.known.set_with_meta("other", [], "orders", LINE)
        await self.checker().read(sc.WANTED)
        automatic = st.known.search(skill="alpha")[0]
        tid = st.record_trace({"broken_lines": [LINE, GUIDE]})
        st.record_trace({"broken_lines": [LINE]})
        tracked = st.record_trace({"broken_lines": [LINE], "rule_sources": {LINE: [
            {"source_type": "skill", "skill": "alpha"}]}})
        app = create_admin_app(AppConfig(), st)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://admin") as client:
            trace_url = f"/api/traces/{tid}/skill"
            cache_url = "/api/cache/old/skill"
            label = {"skill": "docs", "line": LINE}
            for url in [trace_url, cache_url]:
                self.assertEqual((await client.put(url, json={"skill": "<bad>", "line": LINE})).status_code, 400)
                self.assertEqual((await client.put(url, json=label)).status_code, 200)
            self.assertEqual((await client.put(trace_url, json={"skill": "docs", "line": "wrong"})).status_code, 409)
            for url in [f"/api/traces/{tracked}/skill", f"/api/cache/{automatic['key']}/skill"]:
                self.assertEqual((await client.put(url, json=label)).status_code, 409)
            self.assertEqual([r["key"] for r in st.known.search(skill="docs")], ["old"])
            self.assertEqual(st.known.search(skill="docs")[0]["source_type"], "legacy")
            self.assertEqual(st.count_traces(source_id="legacy", rule_query=GUIDE), 1)
            self.assertEqual(st.count_traces(source_id="legacy", rule_query=LINE), 1)
            self.assertEqual(st.count_traces(skill="docs", rule_query=GUIDE), 0)
            self.assertEqual(st.top_rules(skill="docs", by_skill=True)[0]["fires"], 1)
            exported = (await client.get("/api/export/traces.json?skill=docs")).json()["traces"]
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["rule_sources"][LINE][0]["source_type"], "manual")
            for url in [trace_url, cache_url]:
                self.assertEqual((await client.put(url, json={**label, "skill": ""})).status_code, 200)
            self.assertEqual(st.count_traces(source_id="legacy", rule_query=LINE), 2)
            self.assertFalse(st.known.search(skill="docs"))
            self.assertFalse(st.top_rules(skill="docs"))

    async def test_admin_filter_usage_export_and_skill_invalidation(self):
        admin = Storage(self.path)
        self.addCleanup(admin.close)
        await self.checker().read(sc.WANTED)
        await self.checker().read(sc.ORDERS)
        await self.checker().read(sc.WANTED)
        await self.checker(version="B").read(sc.WANTED)
        app = create_admin_app(AppConfig(), admin)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://admin") as client:
            query = "?skill=alpha&source_type=reference"
            data = (await client.get("/api/cache" + query)).json()
            self.assertEqual(data["skills"], ["alpha", "beta"])
            # Both alpha reference files share the single canonical entry for LINE.
            self.assertEqual(len(data["entries"]), 1)
            used = [e for e in data["entries"] if e["last_used"]]
            self.assertEqual([e["hits"] for e in used], [2])
            self.assertTrue(all(e["source_path"].startswith("/skills/alpha/") for e in used))
            exported = (await client.get("/api/export/cache.json" + query)).json()
            self.assertEqual(exported["cache"], data["entries"])
            self.assertEqual((await client.delete("/api/cache/skill?skill=")).status_code, 400)
            result = (await client.delete("/api/cache/skill?skill=alpha")).json()
            # Clears alpha's 2 WANTED entries + 1 ORDERS entry (GUIDE), keeping beta's unique BETA_ONLY entry.
            self.assertEqual(result["cleared"], 3)
        self.assertTrue(self.proxy.sync_known())
        self.assertTrue(all(e["key"] not in self.proxy.known for e in data["entries"]))
        self.assertEqual(self.proxy.known.skills(), ["beta"])
        event = self.proxy.poll_events()[-1]
        self.assertEqual((event["action"], event["skill"]), ("invalidate_skill", "alpha"))
        reopened = Storage(self.path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.known.skills(), ["beta"])

    async def test_cache_dropdown_includes_trace_only_skills_across_services(self):
        admin = Storage(self.path)
        self.addCleanup(admin.close)
        app = create_admin_app(AppConfig(), admin)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://admin") as client:
            self.assertEqual((await client.get("/api/cache")).json()["skills"], [])
            catalog = {"source_type": "catalog", "skill": "canvas-design"}
            tid = 0
            for _ in range(2):
                tid = self.proxy.record_trace({"broken_lines": [LINE], "rule_sources": {LINE: [catalog]}})
            result = (await client.get("/api/cache?skill=canvas-design&non_empty=1")).json()
            self.assertEqual(result["skills"], ["canvas-design"])
            self.assertEqual(result["skill_counts"], {})
            self.assertEqual(result["trace_only"], {"canvas-design": {"id": tid, "source_type": "catalog"}})
            self.assertEqual(result["entries"], [])
            self.assertEqual((await client.get(f"/api/traces/{tid}")).json()["broken_lines"], [LINE])

            await self.checker().read(sc.WANTED)
            await self.checker().read(sc.ORDERS)
            sid = self.proxy.record_trace({"classifier_sources": [
                {"source_type": "reference", "skill": "alpha", "calls": 1, "prompt_tokens": 2,
                 "completion_tokens": 1, "cached_tokens": 0}]})
            legacy = self.proxy.record_trace({"broken_lines": [LINE]})
            self.assertTrue(self.proxy.label_legacy_rule(legacy, LINE, "docs"))
            data = (await client.get("/api/cache?q=missing&limit=1")).json()
            self.assertEqual(data["skills"], ["alpha", "beta", "canvas-design", "docs"])
            self.assertEqual(set(data["trace_only"]), {"canvas-design", "docs"})
            self.assertEqual(data["trace_only"]["docs"]["source_type"], "manual")
            self.assertTrue(self.proxy.label_legacy_rule(legacy, LINE, ""))
            await client.delete("/api/cache/skill?skill=alpha")
            data = (await client.get("/api/cache")).json()
            self.assertEqual(data["skills"], ["alpha", "beta", "canvas-design"])
            self.assertEqual(data["trace_only"]["alpha"], {"id": sid, "source_type": "reference"})

    async def test_current_cache_and_legacy_cleanup_are_independent(self):
        admin = Storage(self.path)
        self.addCleanup(admin.close)
        app = create_admin_app(AppConfig(), admin)
        st = self.proxy
        await self.checker().read(sc.WANTED)
        await self.checker().read(sc.ORDERS)
        st.known.set_with_meta("old", [{"tools": ["bash"]}], "wanted", LINE)
        st.known.set_with_meta("empty", [], "orders", LINE)
        st.known.label_legacy("old", "alpha")
        st.known.label_legacy("empty", "docs")
        tid = st.record_trace({"broken_lines": [LINE]})
        st.label_legacy_rule(tid, LINE, "alpha")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://admin") as client:
            data = (await client.get("/api/cache?source_type=current")).json()
            # 3 WANTED (shared LINE, shared GUIDE, user LINE) + 2 ORDERS (GUIDE, BETA_ONLY) = 5 canonical rows.
            self.assertEqual(len(data["entries"]), 5)
            self.assertEqual(data["stats"]["legacy"], 2)
            self.assertEqual(data["stats"]["current_non_empty"], 0)
            self.assertEqual(data["stats"]["non_empty"], 1)
            self.assertEqual(data["skill_counts"], {"alpha": 3, "beta": 4, "docs": 0})
            exported = (await client.get("/api/export/cache.json?source_type=current")).json()["cache"]
            self.assertEqual(exported, data["entries"])
            result = (await client.delete("/api/cache/skill?skill=alpha")).json()
            self.assertEqual(result["cleared"], 3)
            self.assertTrue(st.sync_known())
            self.assertEqual(st.known.search(skill="alpha")[0]["key"], "old")
            again = self.checker()
            await again.read(sc.WANTED)
            # Shared LINE and GUIDE were cleared with alpha; user LINE stayed cached.
            self.assertEqual(again.known_misses, 2)
            self.assertEqual(again.known_hits, 1)
            legacy = (await client.get("/api/cache?source_type=legacy&non_empty=1")).json()
            self.assertEqual([e["key"] for e in legacy["entries"]], ["old"])
            self.assertEqual(legacy["entries"][0]["hits"], 0)
            before = st.known.search(source_type="current")
            url = "/api/cache/legacy/all"
            self.assertEqual((await client.delete(url + "?skill=alpha")).status_code, 400)
            self.assertEqual((await client.delete(url)).json(), {"cleared": 2})
            self.assertTrue(st.sync_known())
            self.assertFalse(st.known.has_quiet("old"))
            self.assertFalse(st.known.search(source_type="legacy"))
            self.assertEqual(st.known.search(source_type="current"), before)
            self.assertEqual(st.count_traces(skill="alpha"), 1)
            self.assertEqual((await client.delete(url)).json(), {"cleared": 0})
            self.assertFalse(st.sync_known())

    async def test_trace_sources_survive_cache_changes(self):
        for name in ("alpha", "beta"):
            source = {"source_type": "skill", "skill": name, "version": "v"}
            self.proxy.record_trace({"broken_lines": [LINE], "rule_sources": {LINE: [source]},
                                     "classifier_prompt_tokens": 20, "overruled": name == "beta"})
        self.proxy.known.clear()
        self.assertEqual(len(self.proxy.top_rules()), 2)
        self.assertEqual(self.proxy.top_rules(skill="beta")[0]["overruled"], 1)
        self.assertEqual(self.proxy.top_rules(skill="beta")[0]["classifier_tokens"], 20)
        self.assertEqual(self.proxy.count_traces(skill="alpha", rule_query="use read"), 1)
        source_id = self.proxy.top_rules(skill="beta")[0]["source_id"]
        self.assertEqual(self.proxy.count_traces(source_id=source_id), 1)
        expected = {LINE: [{**source, "source_id": source_id}]}
        self.assertEqual(self.proxy.list_traces(skill="beta")[0]["rule_sources"], expected)
        self.assertEqual(self.proxy.poll_events()[1]["rule_sources"], expected)

    async def test_mixed_refusal_attributes_overrides_and_direct_classifier_costs(self):
        one = {"source_type": "skill", "skill": "alpha", "version": "v"}
        two = {"source_type": "skill", "skill": "beta", "version": "v"}
        usage = [
            {**source, "calls": 1, "prompt_tokens": tokens, "completion_tokens": 1, "cached_tokens": 0}
            for source, tokens in [(one, 10), (two, 20), ({"source_type": "shared"}, 30)]
        ]
        self.proxy.record_trace({
            "broken_lines": [LINE, GUIDE], "overruled": True, "classifier_sources": usage,
            "rule_sources": {
                LINE: [{**one, "overruled": True, "reason": "Tool repeated"}, {**two, "overruled": False}],
                GUIDE: [{**one, "overruled": False}],
            },
        })
        app = create_admin_app(AppConfig(), self.proxy)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://admin") as client:
            grouped = (await client.get("/api/rules?group_by=skill")).json()["rules"]
            self.assertEqual([r["skill"] for r in grouped], ["alpha", "beta"])
            self.assertEqual([r["fires"] for r in grouped], [1, 1])
            self.assertEqual([r["overruled"] for r in grouped], [1, 0])
            self.assertEqual([r["source_classifier_tokens"] for r in grouped], [11, 21])
            self.assertEqual([r["source_classifier_calls"] for r in grouped], [1, 1])
            self.assertEqual(grouped[0]["classifier_tokens"], 63)
            export = (await client.get("/api/export/rules.json?group_by=skill")).json()
            self.assertEqual(export["rules"], grouped)
            self.assertEqual((await client.get("/api/traces?skill=beta&rule=finishing")).json()["total"], 0)
            self.assertEqual((await client.get("/api/traces?skill=alpha&rule=finishing")).json()["total"], 1)
        self.assertEqual(len(self.proxy.top_rules()), 3)

    async def test_legacy_cache_migration(self):
        path = self.path + ".legacy"
        key = stable_digest("v1", sc.WANTED, "bash, read", LINE)
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE known_cache(key TEXT PRIMARY KEY, value TEXT, kind TEXT, preview TEXT, touched REAL)")
        conn.execute("INSERT INTO known_cache VALUES (?, '[]', 'wanted', ?, 10)", (key, LINE))
        conn.commit()
        conn.close()
        storage = Storage(path)
        self.addCleanup(storage.close)
        with patch.object(sc, "KNOWN", storage.known):
            await self.checker().read(sc.WANTED)
        self.assertEqual(storage.known.search(source_type="legacy")[0]["key"], key)
        self.assertEqual(storage.known.search(source_type="system")[0]["hits"], 0)
        # 1 legacy row + 1 canonical shared row + 1 user row = 3 rows total for LINE.
        self.assertEqual(len(storage.known.search(query=LINE)), 3)
