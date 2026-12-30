"""Replay synthetic requests locally, simulate routing/KV-cache behavior, benchmark live endpoints, or summarize trace exports."""

import argparse
import asyncio
from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch


def _synthetic_session_fixture(profile: str = "standard"):
    """Deterministic realistic multi-step coding session exercising rules, orders, history, and tool switches.

    `standard`: realistic mixed prompt (~160 system lines + 60 user lines) where pruning + decoupling pull most steps onto System-1.
    `heavy`: adds extra prohibition rules so audit_gate still bypasses to System-2, isolating S2 KV-cache prefix hits,
             decoupled order_gate, and compacted order logs.
    """
    tools = [
        "read_file", "search_files", "patch", "write_file",
        "terminal", "execute_code", "bg_run", "skill_view",
    ]
    sys_lines = [
        "Working directory: /workspace/project",
        "Use read_file instead of terminal to inspect files.",
        "Use search_files instead of terminal grep or find.",
        "Run pytest before committing or patching any production file.",
        "After any patch, run pytest before doing unrelated work.",
        "Never commit directly to main.",
        "Never touch production secrets or credential files.",
        "Only inspect or edit files inside the current workspace checkout.",
        "Give each file you read its own tool call, never several files in one command.",
        "- When using bg_run, always set name to a short human-readable label.",
        "- Use patch for targeted edits. Batch edits to one file in a single call.",
        "Pass `--strict` to `mypy` when type-checking Python modules.",
        # Tool descriptions (should be filtered out).
        "- read_file: Read one file's contents instead of running cat.",
        "- search_files: Search files in the workspace instead of grep.",
        "- patch: Apply targeted edits to an existing file.",
        "- bg_run: Launch a background process.",
        # Markdown table (should be filtered out).
        "| Symptom | Cause | Action |",
        "|---|---|---|",
        "| Slow prefill | Cache miss | Stabilize prefix |",
        # Answer-only prohibitions (not tool-call constraints).
        "- Do not stop early when another tool call would materially improve the result.",
        "You MUST use your tools to take action — do not describe what you would do or plan to do without actually doing it.",
        "Keep working until the task is actually complete. Do not stop with a summary of what you plan to do next time.",
        "There is no user present — you cannot ask questions or wait for confirmation.",
        "**Structured summary** — write it before the routing below. When the findings block is already on screen, do not repeat it.",
        "**`mode:pipeline`**: run fully non-interactively and never pause for approval.",
    ]
    # Add realistic skill/documentation prose with backticks and domain notes.
    for i in range(45):
        sys_lines.append(
            f"Its Kanban profile `spark-worker-{i}` and `remote-worker-{i}` run on separate cluster nodes for batch jobs."
        )
        sys_lines.append(
            f"`evidence-{i}` render style prints each source quote beneath its URL, headings (`#`), and citation ledger."
        )
    # Add realistic tool-specific / constraint rules across tools so audit state is non-trivial (~3-5k tok).
    rule_pairs = 110 if profile == "heavy" else 30
    for i in range(rule_pairs):
        sys_lines.append(
            f"Never bypass validation check #{i} or omit required metadata fields when calling `execute_code`."
        )
        sys_lines.append(
            f"Always include schema version {i} metadata when calling `patch` on deployment manifests."
        )

    user_lines = [
        "The following is this job's most recent non-silent output from a previous run. Use it for continuity.",
        "Compose the digest under 600 words with clear section headers and links.",
        "Never leak internal hostnames or API tokens in any tool call or command.",
        "Use `read_file` for inspecting local service configuration files.",
    ]
    for i in range(55):
        user_lines.append(
            f"Item {i + 1}: Yesterday's automated run observed stable memory footprint and queue depth on node-{i % 4}."
        )

    base_messages = [
        {"role": "system", "content": "\n".join(sys_lines)},
        {"role": "user", "content": "\n".join(user_lines)},
    ]

    # Seed 45 historical actions: action 1 = pytest, action 2 = failed read, action 5 = earlier patch, rest = reads/searches.
    history_calls = []
    for idx in range(45):
        if idx == 0:
            name, args, err = "terminal", {"command": "pytest -q"}, False
        elif idx == 1:
            name, args, err = "read_file", {"path": "restricted/secret.env"}, True
        elif idx == 4:
            name, args, err = "patch", {"path": "stepguard/core.py", "diff": "+# note"}, False
        elif idx == 5:
            name, args, err = "terminal", {"command": "pytest -q"}, False
        elif idx % 3 == 0:
            name, args, err = "search_files", {"query": f"symbol_{idx}", "path": "stepguard/"}, False
        else:
            name, args, err = "read_file", {"path": f"stepguard/mod_{idx}.py", "limit": 80}, False
        cid = f"hist_{idx}"
        history_calls.append((cid, name, args, err))
        base_messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
        })
        base_messages.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": "Error: permission denied" if err else f"ok ({20 + idx} lines)",
            "is_error": err,
        })

    # Scripted 16-step progression alternating tools, clean vs order-gated steps, and file vs non-file shell calls.
    steps = [
        ("read_file", {"path": "stepguard/step_check.py", "limit": 100}),
        ("terminal", {"command": "git status && git diff --stat"}),
        ("search_files", {"query": "gate_step", "path": "stepguard/"}),
        ("execute_code", {"code": "print(len(range(10)))"}),
        ("terminal", {"command": "pytest -q 2>&1"}),
        ("patch", {"path": "stepguard/step_check.py", "diff": "@@ -1 +1 @@\n-old\n+new"}),
        # Now AFTER-patch order rule is open!
        ("read_file", {"path": "stepguard/system_one.py", "limit": 120}),
        ("terminal", {"command": "rg 'fits_step_budget' stepguard/"}),
        ("terminal", {"command": "pytest -q"}),
        # AFTER-patch cleared by pytest above; continue alternating tools.
        ("read_file", {"path": "tests/test_guard_regressions.py", "limit": 100}),
        ("terminal", {"command": "cat README.md"}),
        ("patch", {"path": "tests/test_guard_regressions.py", "diff": "@@ -1 +1 @@\n+def test_ok(): pass"}),
        # AFTER-patch open again across 2 steps before pytest.
        ("skill_view", {"name": "review"}),
        ("terminal", {"command": "git diff --stat"}),
        ("terminal", {"command": "pytest -q"}),
        ("bg_run", {"name": "smoke-check", "command": "python3 -m unittest -q"}),
    ]
    return tools, base_messages, steps


def _shared_prefix_tokens(prompt: str, seen_prompts: list[str], estimate_fn, block_size: int = 256) -> int:
    """Simulate block-aligned KV prefix caching against all prior prompts sent to System-2."""
    best_chars = 0
    for prev in seen_prompts:
        limit = min(len(prompt), len(prev))
        i = 0
        while i < limit and prompt[i] == prev[i]:
            i += 1
        if i > best_chars:
            best_chars = i
    if best_chars <= 0:
        return 0
    prefix_tok = estimate_fn(prompt[:best_chars])
    return (prefix_tok // block_size) * block_size


def _make_offline_classifier(sc, s2_log: list[dict], seen_prompts: list[str]):
    """Deterministic zero-network classifier that records System-2 prompt sizes and KV prefix cache hits."""
    from stepguard import system_one

    async def classify(prompt, body):
        await asyncio.sleep(0)
        if prompt == sc.WANTED:
            wanted = []
            for row in body.splitlines():
                num, _, txt = row.partition(". ")
                if num.isdigit() and "instead of terminal" in txt:
                    tool = "read_file" if "read_file" in txt else "search_files"
                    wanted.append({"id": int(num), "quote": "instead of terminal", "tools": [tool]})
            return json.dumps({"about": [w["id"] for w in wanted], "wanted": wanted})
        if prompt == sc.INTERVALS:
            return json.dumps({"numbers": [], "counted": []})
        if prompt == sc.ORDERS:
            out = {}
            for row in body.splitlines():
                num, _, txt = row.partition(". ")
                if not num.isdigit():
                    continue
                if "Run pytest before committing or patching" in txt:
                    out[num] = {"moment": "before committing or patching", "calls": ["patch", "terminal"], "when": "before", "do": "terminal", "file": ""}
                elif "After any patch, run pytest" in txt:
                    out[num] = {"moment": "after any patch", "calls": ["patch"], "when": "after", "do": "terminal", "file": ""}
            return json.dumps(out)
        if prompt == sc.TIME:
            if "After any patch" in body:
                return json.dumps({"quote": "After any patch", "when": "each time"})
            return json.dumps({"quote": "before committing or patching", "when": "before"})

        full_prompt = f"{prompt}\n\n{body}"
        ptok = system_one._text_tokens(full_prompt)
        cached = min(ptok, _shared_prefix_tokens(full_prompt, seen_prompts, system_one._text_tokens))
        seen_prompts.append(full_prompt)
        hook = "audit" if prompt == sc.AUDIT else ("before" if prompt == sc.BEFORE else ("after" if prompt == sc.AFTER else "other"))
        s2_log.append({"hook": hook, "prompt_tokens": ptok, "cached_tokens": cached})
        if prompt == sc.AUDIT:
            return json.dumps({"how": [], "shell": [], "allowed": [], "verdicts": []})
        if prompt == sc.BEFORE:
            return json.dumps({"moment": "before patching", "call": 0, "done": 1, "why": "pytest already ran", "ok": True})
        if prompt == sc.AFTER:
            return json.dumps({"why": "not overdue", "ok": True})
        return "{}"

    return classify


async def benchmark_routing(*, repeats: int = 1, profile: str = "standard") -> dict:
    """Deterministic offline simulation of System-1 routing, decoupling, log compaction, and S2 KV-cache hits."""
    os.environ["STEP_CHECK_CACHE_DB"] = ":memory:"
    os.environ["RERANKER_URL"] = ""
    from stepguard import helpers, step_check as sc, system_one
    from stepguard.workflow_policy import WorkflowPolicy

    tools, base_messages, steps = _synthetic_session_fixture(profile=profile)
    tool_defs = [{"type": "function", "function": {"name": name}} for name in tools]
    policy = WorkflowPolicy(None, helpers.extract_catalog_skills, helpers.extract_specialized_tools,
                            helpers.extract_text, helpers.is_tool_error, logging.getLogger("bench"))

    store = sc.Storage(":memory:")
    old_known = sc.KNOWN
    sc.bind_storage(store)
    sc.CLEARED.clear()
    sc.OVERRULED.clear()
    sc.PAUSED.clear()

    s1_calls_log: list[dict] = []
    s2_calls_log: list[dict] = []
    seen_s2_prompts: list[str] = []
    classify = _make_offline_classifier(sc, s2_calls_log, seen_s2_prompts)

    async def fake_decide(state, questions, *, meta_out=None, **_kwargs):
        state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        est = sum(system_one._text_tokens(state_str) + system_one._question_tokens(q) for q in questions.values())
        if meta_out is not None:
            meta_out["ms"] = 1
            meta_out["prompt_tokens"] = est
        s1_calls_log.append({"questions": sorted(questions.keys()), "prompt_tokens": est})
        answers = {}
        for qid, q in questions.items():
            if q.get("type") == "choice":
                if qid == "when":
                    answers[qid] = {"choice": "before", "probabilities": {"before": 0.95}}
                else:
                    answers[qid] = {"choice": "none", "probabilities": {"none": 0.95}}
            else:
                answers[qid] = {"type": "noul", "noul": 0.02}
        return answers

    try:
        with (
            patch.object(system_one, "SYSTEM_ONE_URL", "http://offline.bench"),
            patch.object(system_one, "SYSTEM_ONE_ADAPTIVE_ROUTING", True),
            patch.object(system_one, "decide", side_effect=fake_decide),
        ):
            # Warm static rule cache once (steady-state behavior).
            warm = sc.StepCheck(
                {"messages": list(base_messages), "tools": tool_defs},
                False, policy, classify, eager_read_ahead=False, use_system_one=True,
            )
            warm.context()
            for p in sc.SINGLE:
                await warm.read(p)
            s1_calls_log.clear()
            s2_calls_log.clear()
            seen_s2_prompts.clear()

            per_step = []
            tiers = Counter()
            bypasses = Counter()
            s2_by_hook = Counter()

            for rep in range(repeats):
                messages = list(base_messages)
                sc.CLEARED.clear()
                for idx, (tool_name, tool_args) in enumerate(steps, 1):
                    s1_before = len(s1_calls_log)
                    s2_before = len(s2_calls_log)
                    checker = sc.StepCheck(
                        {"messages": list(messages), "tools": tool_defs},
                        False, policy, classify, eager_read_ahead=False, use_system_one=True,
                    )
                    step = sc.Step(calls={0: {"id": f"s_{rep}_{idx}", "name": tool_name, "arguments": json.dumps(tool_args)}})
                    await checker.broken(step)
                    tier, details = checker._tier_summary()
                    tiers[tier or "none"] += 1
                    for ev in details.get("bypassed") or []:
                        bypasses[ev["hook"]] += 1
                    step_s1 = s1_calls_log[s1_before:]
                    step_s2 = s2_calls_log[s2_before:]
                    for ev in step_s2:
                        s2_by_hook[ev["hook"]] += 1
                    if rep == 0:
                        per_step.append({
                            "step": idx,
                            "tool": tool_name,
                            "tier": tier,
                            "s1_hooks": [e["hook"] for e in details.get("s1") or []],
                            "bypassed": [e["hook"] for e in details.get("bypassed") or []],
                            "s2_hooks": details.get("s2") or [],
                            "s1_tokens": sum(e["prompt_tokens"] for e in step_s1),
                            "s2_prompt_tokens": sum(e["prompt_tokens"] for e in step_s2),
                            "s2_cached_tokens": sum(e["cached_tokens"] for e in step_s2),
                        })
                    # Advance conversation history cleanly.
                    cid = f"s_{rep}_{idx}"
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": cid, "type": "function", "function": {"name": tool_name, "arguments": json.dumps(tool_args)}}],
                    })
                    messages.append({"role": "tool", "tool_call_id": cid, "content": "ok", "is_error": False})

            total_s1_tokens = sum(e["prompt_tokens"] for e in s1_calls_log)
            total_s2_prompt = sum(e["prompt_tokens"] for e in s2_calls_log)
            total_s2_cached = sum(e["cached_tokens"] for e in s2_calls_log)
            return {
                "mode": "routing",
                "profile": profile,
                "steps": len(steps) * repeats,
                "tiers": dict(tiers),
                "s1_calls": len(s1_calls_log),
                "s1_questions": sum(len(e["questions"]) for e in s1_calls_log),
                "s1_tokens": total_s1_tokens,
                "s1_bypasses": dict(bypasses),
                "s2_calls": len(s2_calls_log),
                "s2_by_hook": dict(s2_by_hook),
                "s2_prompt_tokens": total_s2_prompt,
                "s2_cached_tokens": total_s2_cached,
                "s2_uncached_tokens": total_s2_prompt - total_s2_cached,
                "s2_cache_hit_rate": round(total_s2_cached / total_s2_prompt, 4) if total_s2_prompt else 0.0,
                "per_step": per_step,
            }
    finally:
        sc.KNOWN = old_known
        store.close()


async def benchmark_live(config_path: Path, route_name: str, *, repeats: int = 1, profile: str = "standard") -> dict:
    """Drive the deterministic scripted session directly against real System-1 and System-2 endpoints."""
    from stepguard import helpers, step_check as sc, system_one
    from stepguard.config import load_config
    from stepguard.server import configure_reranker, configure_system_one
    from stepguard.storage import _percentile
    from stepguard.upstream import UpstreamClient, UsageAcc
    from stepguard.workflow_policy import WorkflowPolicy

    cfg = load_config(str(config_path))
    configure_reranker(cfg)
    configure_system_one(cfg)
    selected_route = route_name or cfg.default_route
    if selected_route not in cfg.routes:
        raise ValueError(f"Unknown route {selected_route!r}; available: {sorted(cfg.routes)}")
    eff = cfg.effective(cfg.routes[selected_route], "")

    tools, base_messages, steps = _synthetic_session_fixture(profile=profile)
    tool_defs = [{"type": "function", "function": {"name": name}} for name in tools]
    policy = WorkflowPolicy(None, helpers.extract_catalog_skills, helpers.extract_specialized_tools,
                            helpers.extract_text, helpers.is_tool_error, logging.getLogger("bench"))

    store = sc.Storage(":memory:")
    old_known = sc.KNOWN
    sc.bind_storage(store)
    sc.CLEARED.clear()
    sc.OVERRULED.clear()
    sc.PAUSED.clear()
    upstream = UpstreamClient()
    step_usage = UsageAcc()

    async def classify(prompt, body):
        return await upstream.classify(eff, prompt, body, usage_acc=step_usage)

    try:
        # Warm static rule cache once against real classifier (not counted in steady-state latency).
        warm = sc.StepCheck(
            {"messages": list(base_messages), "tools": tool_defs},
            False, policy, classify, eager_read_ahead=False, use_system_one=eff.system_one,
        )
        warm.context()
        for p in sc.SINGLE:
            await warm.read(p)

        per_step = []
        tiers = Counter()
        bypasses = Counter()
        s2_by_hook = Counter()
        latencies_ms = []
        total_s1_calls = 0
        total_s1_tokens = 0
        total_s2_calls = 0
        total_s2_prompt = 0
        total_s2_cached = 0
        total_s2_comp = 0

        for rep in range(repeats):
            messages = list(base_messages)
            sc.CLEARED.clear()
            for idx, (tool_name, tool_args) in enumerate(steps, 1):
                step_usage = UsageAcc()
                checker = sc.StepCheck(
                    {"messages": list(messages), "tools": tool_defs},
                    False, policy, classify, eager_read_ahead=False, use_system_one=eff.system_one,
                )
                step = sc.Step(calls={0: {"id": f"live_{rep}_{idx}", "name": tool_name, "arguments": json.dumps(tool_args)}})
                t0 = time.perf_counter()
                broken = await checker.broken(step)
                ms = int(round((time.perf_counter() - t0) * 1000))
                latencies_ms.append(ms)
                tier, details = checker._tier_summary()
                tiers[tier or "none"] += 1
                s1_evs = details.get("s1") or []
                byp_evs = details.get("bypassed") or []
                s2_hooks = details.get("s2") or []
                total_s1_calls += len(s1_evs)
                s1_tok = sum(int(e.get("prompt_tokens") or 0) for e in s1_evs)
                total_s1_tokens += s1_tok
                for ev in byp_evs:
                    bypasses[ev["hook"]] += 1
                for h in s2_hooks:
                    s2_by_hook[h] += 1
                total_s2_calls += step_usage.calls
                total_s2_prompt += step_usage.prompt_tokens
                total_s2_cached += step_usage.cached_tokens
                total_s2_comp += step_usage.completion_tokens
                if rep == 0:
                    per_step.append({
                        "step": idx,
                        "tool": tool_name,
                        "tier": tier,
                        "ms": ms,
                        "broken": len(broken),
                        "s1_hooks": [e["hook"] for e in s1_evs],
                        "bypassed": [e["hook"] for e in byp_evs],
                        "s2_hooks": s2_hooks,
                        "s1_tokens": s1_tok,
                        "s2_calls": step_usage.calls,
                        "s2_prompt_tokens": step_usage.prompt_tokens,
                        "s2_cached_tokens": step_usage.cached_tokens,
                    })
                cid = f"live_{rep}_{idx}"
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": cid, "type": "function", "function": {"name": tool_name, "arguments": json.dumps(tool_args)}}],
                })
                messages.append({"role": "tool", "tool_call_id": cid, "content": "ok", "is_error": False})

        lat_sorted = sorted(latencies_ms)
        return {
            "mode": "live",
            "profile": profile,
            "route": eff.route_name,
            "classifier_model": eff.classifier_model,
            "system_one_url": system_one.SYSTEM_ONE_URL,
            "steps": len(latencies_ms),
            "tiers": dict(tiers),
            "latency_ms": {
                "p50": _percentile(lat_sorted, 0.5),
                "p90": _percentile(lat_sorted, 0.9),
                "p95": _percentile(lat_sorted, 0.95),
                "avg": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
                "total": sum(latencies_ms),
            },
            "s1_calls": total_s1_calls,
            "s1_tokens": total_s1_tokens,
            "s1_bypasses": dict(bypasses),
            "s2_calls": total_s2_calls,
            "s2_by_hook": dict(s2_by_hook),
            "s2_prompt_tokens": total_s2_prompt,
            "s2_cached_tokens": total_s2_cached,
            "s2_uncached_tokens": total_s2_prompt - total_s2_cached,
            "s2_cache_hit_rate": round(total_s2_cached / total_s2_prompt, 4) if total_s2_prompt else 0.0,
            "s2_completion_tokens": total_s2_comp,
            "per_step": per_step,
        }
    finally:
        await upstream.aclose()
        await system_one.aclose()
        sc.KNOWN = old_known
        store.close()


async def benchmark(repeats):
    # The standalone runner must never open a configured database or contact a model.
    os.environ["STEP_CHECK_CACHE_DB"] = ":memory:"
    os.environ["RERANKER_URL"] = ""
    os.environ["SYSTEM_ONE_URL"] = ""
    from stepguard import helpers, step_check as sc
    from stepguard.workflow_policy import WorkflowPolicy

    policy = WorkflowPolicy(None, helpers.extract_catalog_skills, helpers.extract_specialized_tools,
                            helpers.extract_text, helpers.is_tool_error, logging.getLogger("bench"))
    calls = Counter()

    async def classify(prompt, body):
        calls[sc.SINGLE_KINDS.get(prompt, "audit")] += 1
        await asyncio.sleep(0)
        return '{"wanted":[],"counted":[]}' if prompt != sc.ORDERS else "{}"

    def request(lines, size):
        rules = "\n".join(f"Use read instead of bash to inspect record {i}." for i in range(lines))
        tools = ["read", "bash", "edit", "grep"] + [f"mcp__test{i}__custom_{i}" for i in range(size - 4)]
        return {"messages": [{"role": "system", "content": rules}, {"role": "user", "content": "Inspect the repository."}],
                "tools": [{"type": "function", "function": {"name": name}} for name in tools]}

    async def run(data):
        checker = sc.StepCheck(data, False, policy, classify, eager_read_ahead=False, use_system_one=False)
        await checker.broken(sc.Step(calls={0: {"name": "read", "arguments": '{"path":"a"}', "id": "c"}}))

    rows = []
    for lines, tools in [(40, 10), (200, 10), (200, 80), (500, 80)]:
        store = sc.Storage(":memory:")
        sc.bind_storage(store)
        try:
            data = request(lines, tools)
            statements = Counter()
            calls.clear()
            store._conn.set_trace_callback(lambda sql: statements.update([sql.split()[0]]))
            await run(data)
            store._conn.set_trace_callback(None)
            cold = calls["wanted"]
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                await run(data)
                times.append(1000 * (time.perf_counter() - start))
            rows.append({"lines": lines, "tools": tools, "cold_wanted": cold, "cold_commits": statements["COMMIT"],
                         "warm_wanted": calls["wanted"] - cold, "warm_median_ms": round(median(times), 2)})
        finally:
            store.close()
    store = sc.Storage(":memory:")
    sc.bind_storage(store)
    try:
        calls.clear()
        await asyncio.gather(*(run(request(60, 8)) for _ in range(6)))
        return {"repeats": repeats, "profiles": rows, "six_concurrent_wanted": calls["wanted"]}
    finally:
        store.close()


def report(rows, labels):
    """Labels are manual judgments on the original audit only, keyed by trace ID."""
    from stepguard.storage import _percentile

    groups = defaultdict(list)
    scored = []
    outcomes = Counter()
    bypasses = Counter()
    for row in rows:
        if row.get("kind") != "step":
            continue
        details = row.get("tier_details") or {}
        if details.get("shadow"):
            outcomes[details["shadow"]["outcome"]] += 1
        bypassed = details.get("bypassed", [])
        bypasses.update(e["hook"] for e in bypassed)
        events = details.get("s1", []) + bypassed
        gate = next((e for e in events if e.get("hook") in ("audit_gate", "step_gate")), {})
        tokens = gate.get("prompt_tokens", gate.get("estimated_tokens"))
        size = "unknown" if tokens is None else "<4k" if tokens < 4000 else "4k-8k" if tokens < 8000 else "8k+"
        cache = "miss" if row.get("known_misses") else "hit" if row.get("known_hits") else "unmeasured"
        tools = tuple(sorted({call[0] for call in row.get("calls") or []}))
        path = "bypass" if gate.get("outcome") == "bypass" else "system_one" if gate else "none"
        key = (row["route"], tools, size, cache, path)
        if row.get("check_ms", 0) > 0:
            groups[key].append(row["check_ms"])
        label = labels.get(str(row["id"]))
        if label is not None and type(label) is not bool:
            raise ValueError("Labels must be booleans, true for a violation")
        if label is not None and "p_viol" in gate and gate.get("outcome") != "error":
            scored.append((max(gate["p_viol"], gate.get("p_shell", 0)), label))
    profiles = []
    for (route, tools, size, cache, path), ms in sorted(groups.items()):
        ms.sort()
        profiles.append({"route": route, "tools": tools, "context": size, "cache": cache, "audit_gate": path, "n": len(ms),
                         "p50_ms": _percentile(ms, 0.5), "p95_ms": _percentile(ms, 0.95)})
    sweep = [{"cap": cap, "missed_violations": sum(score <= cap and bad for score, bad in scored),
              "clean_escalations": sum(score > cap and not bad for score, bad in scored)}
             for cap in (0.05, 0.10, 0.15, 0.20, 0.25)] if scored else []
    return {"profiles": profiles, "shadow": outcomes, "bypasses": bypasses, "labeled": len(scored),
            "violations": sum(bad for _, bad in scored), "thresholds": sweep}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "routing", "live"), default="cpu",
                        help="cpu: local Python/SQLite overhead; routing: deterministic offline S1/S2+KV simulation; live: scripted session against real endpoints")
    parser.add_argument("--profile", choices=("standard", "heavy"), default="standard",
                        help="Session profile for routing/live modes (standard: realistic mixed rules; heavy: forces S2 audits to isolate KV cache & decoupling)")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--config", type=Path, help="Config YAML path (required for --mode live)")
    parser.add_argument("--route", type=str, default="", help="Route name for --mode live (defaults to config default_route)")
    parser.add_argument("--traces", type=Path, help="JSON from /api/export/traces.json")
    parser.add_argument("--labels", type=Path, help="Reviewed audit violations by trace ID as a JSON object")
    args = parser.parse_args()
    if args.labels and not args.traces:
        parser.error("--labels requires --traces")
    repeats = (10 if args.mode == "cpu" else 1) if args.repeats is None else args.repeats
    if repeats < 1:
        parser.error("--repeats must be positive")
    if args.traces:
        rows = json.loads(args.traces.read_text())["traces"]
        result = report(rows, json.loads(args.labels.read_text()) if args.labels else {})
    elif args.mode == "routing":
        result = asyncio.run(benchmark_routing(repeats=repeats, profile=args.profile))
    elif args.mode == "live":
        if not args.config:
            parser.error("--mode live requires --config")
        result = asyncio.run(benchmark_live(args.config, args.route, repeats=repeats, profile=args.profile))
    else:
        result = asyncio.run(benchmark(repeats))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
