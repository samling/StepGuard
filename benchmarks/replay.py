"""Replay synthetic requests locally or summarize an existing admin trace export."""

import argparse
import asyncio
from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
from statistics import median
import time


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
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--traces", type=Path, help="JSON from /api/export/traces.json")
    parser.add_argument("--labels", type=Path, help="Reviewed audit violations by trace ID as a JSON object")
    args = parser.parse_args()
    if args.labels and not args.traces:
        parser.error("--labels requires --traces")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.traces:
        rows = json.loads(args.traces.read_text())["traces"]
        result = report(rows, json.loads(args.labels.read_text()) if args.labels else {})
    else:
        result = asyncio.run(benchmark(args.repeats))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
