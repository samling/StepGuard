"""Admin, Web UI, Trace/Metrics JSON API, Live SSE stream, and Prometheus /metrics ASGI app (:4011)."""

import asyncio
import csv
import io
import json
from pathlib import Path
import time
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from . import __version__
from .config import AppConfig
from .storage import Storage
from .workflow_policy import NAME

UI_DIR = Path(__file__).parent / "ui"
UI_FILE = UI_DIR / "index.html"
FAVICON_SVG = UI_DIR / "favicon.svg"
FAVICON_ICO = UI_DIR / "favicon.ico"


def _int_param(request: Request, name: str, default: int) -> int:
    raw = request.query_params.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _truthy_param(request: Request, name: str) -> bool:
    return request.query_params.get(name, "").lower() in ("1", "true", "yes")


def _csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value if isinstance(value, (int, float, str)) else str(value)


def create_admin_app(config: AppConfig, storage: Storage, started_at: float | None = None) -> Starlette:
    boot_ts = started_at or time.time()

    async def index(_request: Request):
        if UI_FILE.exists():
            html = UI_FILE.read_text(encoding="utf-8").replace("__STEPGUARD_VERSION__", __version__)
            return HTMLResponse(html)
        return HTMLResponse("<h1>StepGuard UI not found</h1>", status_code=500)

    async def favicon_svg(_request: Request):
        if FAVICON_SVG.exists():
            return Response(
                FAVICON_SVG.read_bytes(),
                media_type="image/svg+xml",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        return Response(status_code=404)

    async def favicon_ico(_request: Request):
        if FAVICON_ICO.exists():
            return Response(
                FAVICON_ICO.read_bytes(),
                media_type="image/x-icon",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        if FAVICON_SVG.exists():
            return Response(
                FAVICON_SVG.read_bytes(),
                media_type="image/svg+xml",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        return Response(status_code=404)

    async def health(_request: Request):
        return JSONResponse(
            {
                "status": "ok",
                "service": "admin",
                "version": __version__,
                "uptime_s": round(time.time() - boot_ts, 1),
                "routes": sorted(config.routes.keys()),
                "cache": storage.known.stats(),
                "sse_clients": storage.bus.subscriber_count,
            }
        )

    async def get_config(_request: Request):
        return JSONResponse({"version": __version__, **config.sanitized_dict()})

    async def get_summary(request: Request):
        qp = request.query_params
        window_s = _int_param(request, "window", 86400)
        return JSONResponse(
            storage.summary(
                window_s=window_s,
                route=qp.get("route", ""),
                model=qp.get("model", ""),
                client=qp.get("client", ""),
            )
        )

    async def get_rules(request: Request):
        qp = request.query_params
        return JSONResponse(
            {
                "rules": storage.top_rules(
                    by_skill=qp.get("group_by") == "skill",
                    window_s=_int_param(request, "window", 86400),
                    route=qp.get("route", ""),
                    model=qp.get("model", ""),
                    client=qp.get("client", ""),
                    skill=qp.get("skill", ""),
                    limit=_int_param(request, "limit", 25),
                )
            }
        )

    async def get_sessions(request: Request):
        qp = request.query_params
        window_s = _int_param(request, "window", 86400)
        limit = max(1, min(200, _int_param(request, "limit", 60)))
        offset = max(0, _int_param(request, "offset", 0))
        filters = {
            "window_s": window_s,
            "route": qp.get("route", ""),
            "model": qp.get("model", ""),
            "client": qp.get("client", ""),
            "search": qp.get("search", ""),
        }
        sessions = storage.list_sessions(**filters, limit=limit, offset=offset)
        total = storage.count_sessions(**filters)
        return JSONResponse(
            {
                "sessions": sessions,
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(sessions) < total,
            }
        )

    async def get_traces(request: Request):
        qp = request.query_params
        window_s = _int_param(request, "window", 86400)
        limit = max(1, min(500, _int_param(request, "limit", 100)))
        offset = max(0, _int_param(request, "offset", 0))
        filters = {
            "window_s": window_s,
            "route": qp.get("route", ""),
            "model": qp.get("model", ""),
            "client": qp.get("client", ""),
            "session_id": qp.get("session_id", ""),
            "only_refused": _truthy_param(request, "only_refused"),
            "rule_query": qp.get("rule", ""),
            "skill": qp.get("skill", ""),
            "source_id": qp.get("source_id", ""),
            "check_tier": qp.get("tier", ""),
        }
        traces = storage.list_traces(**filters, limit=limit, offset=offset)
        total = storage.count_traces(**filters)
        return JSONResponse(
            {
                "traces": traces,
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(traces) < total,
            }
        )

    async def get_trace_detail(request: Request):
        trace_id = int(request.path_params["trace_id"])
        row = storage.get_trace(trace_id)
        if row is None:
            return JSONResponse({"error": "trace not found"}, status_code=404)
        return JSONResponse(row)

    def cache_filters(request: Request):
        qp = request.query_params
        return {
            "query": qp.get("q", ""),
            "kind": qp.get("kind", ""),
            "skill": qp.get("skill", ""),
            "source_type": qp.get("source_type", ""),
            "non_empty_only": _truthy_param(request, "non_empty"),
        }

    async def get_cache(request: Request):
        cached = storage.known.skill_counts()
        traces = storage.latest_skill_traces()
        return JSONResponse(
            {
                "stats": storage.known.stats(),
                "skills": sorted(cached.keys() | traces.keys()),
                "skill_counts": cached,
                "trace_only": {name: trace for name, trace in traces.items() if name not in cached},
                "entries": storage.known.search(
                    **cache_filters(request),
                    limit=_int_param(request, "limit", 100),
                ),
            }
        )

    def _export_dataset(request: Request, dataset: str):
        qp = request.query_params
        window_s = _int_param(request, "window", 86400)
        route, model, client = qp.get("route", ""), qp.get("model", ""), qp.get("client", "")
        if dataset == "traces":
            rows = storage.list_traces(
                window_s=window_s,
                route=route,
                model=model,
                client=client,
                session_id=qp.get("session_id", ""),
                only_refused=_truthy_param(request, "only_refused"),
                rule_query=qp.get("rule", qp.get("rule_query", "")),
                skill=qp.get("skill", ""),
                source_id=qp.get("source_id", ""),
                check_tier=qp.get("tier", ""),
                limit=None,
                offset=0,
            )
            return "traces", rows
        if dataset == "sessions":
            rows = storage.list_sessions(
                window_s=window_s,
                route=route,
                model=model,
                client=client,
                search=qp.get("search", ""),
                limit=None,
                offset=0,
            )
            return "sessions", rows
        if dataset == "cache":
            rows = storage.known.search(**cache_filters(request), limit=None)
            return "cache", rows
        if dataset == "rules":
            rows = storage.top_rules(
                by_skill=qp.get("group_by") == "skill",
                skill=qp.get("skill", ""),
                window_s=window_s,
                route=route,
                model=model,
                client=client,
                limit=max(1, min(100, _int_param(request, "limit", 100))),
            )
            return "rules", rows
        if dataset == "summary":
            rows = storage.summary(window_s=window_s, route=route, model=model, client=client)
            return "summary", rows
        raise KeyError(dataset)

    async def export_data(request: Request):
        spec = request.path_params.get("spec") or ""
        dataset = request.path_params.get("dataset") or ""
        fmt = request.path_params.get("fmt") or ""
        if spec:
            if "." in spec:
                base, ext = spec.rsplit(".", 1)
                dataset = dataset or base
                fmt = fmt or ext
            else:
                dataset = dataset or spec
        qp = request.query_params
        path = request.url.path.rstrip("/")
        if not dataset and path.endswith("/sessions/export"):
            dataset = "sessions"
        elif not dataset and path.endswith("/traces/export"):
            dataset = "traces"
        dataset = (
            dataset or qp.get("dataset") or qp.get("kind") or qp.get("type") or "traces"
        ).lower()
        dataset = {"trace": "traces", "session": "sessions", "rule": "rules"}.get(dataset, dataset)
        fmt = (fmt or qp.get("format") or qp.get("fmt") or "json").lower()
        if fmt in ("jsonl", "ndjson"):
            fmt = "jsonl"
        elif fmt not in ("csv", "json"):
            return JSONResponse({"error": f"Unknown export format: {fmt}"}, status_code=400)
        try:
            name, rows = _export_dataset(request, dataset)
        except KeyError:
            return JSONResponse({"error": f"Unknown export dataset: {dataset}"}, status_code=404)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"stepguard-{name}-{stamp}.{fmt}"
        headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
        if fmt == "csv":
            records = rows if isinstance(rows, list) else [rows]
            fieldnames = []
            for row in records:
                if isinstance(row, dict):
                    for key in row:
                        if key not in fieldnames:
                            fieldnames.append(key)
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
            if fieldnames:
                writer.writeheader()
            for row in records:
                if isinstance(row, dict):
                    writer.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})
            return Response(buf.getvalue(), media_type="text/csv; charset=utf-8", headers=headers)
        if fmt == "jsonl":
            records = rows if isinstance(rows, list) else [rows]
            body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
            return Response(body, media_type="application/x-ndjson", headers=headers)
        payload = {
            "exported_at": time.time(),
            "dataset": name,
            "count": len(rows) if isinstance(rows, list) else 1,
            name: rows,
        }
        return Response(
            json.dumps(payload, ensure_ascii=False, indent=2),
            media_type="application/json",
            headers=headers,
        )

    async def label_skill(request: Request):
        try:
            payload = await request.json()
        except ValueError:
            payload = None
        skill = payload.get("skill") if isinstance(payload, dict) else None
        if not isinstance(skill, str) or (skill and not NAME.fullmatch(skill)):
            return JSONResponse({"error": "Enter a valid skill name or an empty string to remove the label."},
                                status_code=400)
        if "trace_id" in request.path_params:
            line = payload.get("line")
            if not isinstance(line, str) or not line:
                return JSONResponse({"error": "An instruction is required."}, status_code=400)
            ok = storage.label_legacy_rule(request.path_params["trace_id"], line, skill)
        else:
            ok = storage.known.label_legacy(request.path_params["key"], skill)
        if not ok:
            return JSONResponse({"error": "This instruction is missing or already has a recorded source."},
                                status_code=409)
        return JSONResponse({"skill": skill})

    async def delete_cache_key(request: Request):
        key = request.path_params["key"]
        existed = storage.known.pop(key, None) is not None
        return JSONResponse({"deleted": existed, "key": key})

    async def invalidate_skill(request: Request):
        skill = request.query_params.get("skill", "")
        if not skill.strip():
            return JSONResponse({"error": "A skill name is required"}, status_code=400)
        count = storage.known.invalidate_skill(skill)
        return JSONResponse({"skill": skill, "cleared": count})

    async def clear_cache(_request: Request):
        if _request.query_params:
            return JSONResponse({"error": "Use /api/cache/skill?skill=NAME for a skill"}, status_code=400)
        before = storage.known.stats().get("size", 0)
        storage.known.clear()
        return JSONResponse({"cleared": before})

    async def clear_legacy(request: Request):
        if request.query_params:
            return JSONResponse({"error": "Legacy cleanup always covers all legacy entries."}, status_code=400)
        return JSONResponse({"cleared": storage.known.clear_legacy()})

    async def metrics(_request: Request):
        return PlainTextResponse(storage.prometheus_text(), media_type="text/plain; version=0.0.4; charset=utf-8")

    async def stream_events(request: Request):
        cursor = storage.latest_event_id()
        q = storage.bus.subscribe()
        seen: set[int] = set()
        last_keepalive = time.monotonic()

        def encode(event: dict) -> bytes:
            clean = {k: v for k, v in event.items() if k != "_eid"}
            return f"data: {json.dumps(clean, ensure_ascii=False)}\n\n".encode("utf-8")

        async def gen():
            nonlocal cursor, last_keepalive
            try:
                yield encode({"type": "connected", "ts": time.time()})
                while True:
                    if await request.is_disconnected():
                        break
                    event = None
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    if event is not None:
                        eid = event.get("_eid")
                        if isinstance(eid, int):
                            if eid in seen:
                                continue
                            seen.add(eid)
                            if eid > cursor:
                                cursor = eid
                        yield encode(event)
                        last_keepalive = time.monotonic()
                        continue
                    emitted = False
                    for persisted in storage.poll_events(cursor):
                        eid = persisted.get("_eid")
                        if not isinstance(eid, int):
                            continue
                        if eid > cursor:
                            cursor = eid
                        if eid in seen:
                            continue
                        seen.add(eid)
                        yield encode(persisted)
                        emitted = True
                        last_keepalive = time.monotonic()
                    if emitted:
                        continue
                    if time.monotonic() - last_keepalive >= 15.0:
                        yield b": keepalive\n\n"
                        last_keepalive = time.monotonic()
            finally:
                storage.bus.unsubscribe(q)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return Starlette(
        routes=[
            Route("/", index, methods=["GET"]),
            Route("/favicon.ico", favicon_ico, methods=["GET"]),
            Route("/favicon.svg", favicon_svg, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/metrics", metrics, methods=["GET"]),
            Route("/api/config", get_config, methods=["GET"]),
            Route("/api/summary", get_summary, methods=["GET"]),
            Route("/api/rules", get_rules, methods=["GET"]),
            Route("/api/sessions", get_sessions, methods=["GET"]),
            Route("/api/traces", get_traces, methods=["GET"]),
            Route("/api/traces/{trace_id:int}", get_trace_detail, methods=["GET"]),
            Route("/api/traces/{trace_id:int}/skill", label_skill, methods=["PUT"]),
            Route("/api/cache", get_cache, methods=["GET"]),
            Route("/api/cache/{key:str}/skill", label_skill, methods=["PUT"]),
            Route("/api/cache/skill", invalidate_skill, methods=["DELETE"]),
            Route("/api/cache/legacy/all", clear_legacy, methods=["DELETE"]),
            Route("/api/cache/{key:str}", delete_cache_key, methods=["DELETE"]),
            Route("/api/cache", clear_cache, methods=["DELETE"]),
            Route("/api/export", export_data, methods=["GET"]),
            Route("/api/export/{spec:str}", export_data, methods=["GET"]),
            Route("/api/export/{dataset:str}/{fmt:str}", export_data, methods=["GET"]),
            Route("/api/traces/export", export_data, methods=["GET"]),
            Route("/api/sessions/export", export_data, methods=["GET"]),
            Route("/api/stream", stream_events, methods=["GET"]),
        ]
    )
