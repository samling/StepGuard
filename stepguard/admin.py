"""Admin, Web UI, Trace/Metrics JSON API, Live SSE stream, and Prometheus /metrics ASGI app (:4011)."""

import asyncio
import json
from pathlib import Path
import time
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

from .config import AppConfig
from .storage import Storage

UI_FILE = Path(__file__).parent / "ui" / "index.html"


def _int_param(request: Request, name: str, default: int) -> int:
    raw = request.query_params.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def create_admin_app(config: AppConfig, storage: Storage, started_at: float | None = None) -> Starlette:
    boot_ts = started_at or time.time()

    async def index(_request: Request):
        if UI_FILE.exists():
            return HTMLResponse(UI_FILE.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>StepGuard UI not found</h1>", status_code=500)

    async def health(_request: Request):
        return JSONResponse(
            {
                "status": "ok",
                "uptime_s": round(time.time() - boot_ts, 1),
                "routes": sorted(config.routes.keys()),
                "cache": storage.known.stats(),
                "sse_clients": storage.bus.subscriber_count,
            }
        )

    async def get_config(_request: Request):
        return JSONResponse(config.sanitized_dict())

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
                    window_s=_int_param(request, "window", 86400),
                    route=qp.get("route", ""),
                    model=qp.get("model", ""),
                    client=qp.get("client", ""),
                    limit=_int_param(request, "limit", 25),
                )
            }
        )

    async def get_sessions(request: Request):
        qp = request.query_params
        return JSONResponse(
            {
                "sessions": storage.list_sessions(
                    window_s=_int_param(request, "window", 86400),
                    route=qp.get("route", ""),
                    model=qp.get("model", ""),
                    client=qp.get("client", ""),
                    search=qp.get("search", ""),
                    limit=_int_param(request, "limit", 60),
                )
            }
        )

    async def get_traces(request: Request):
        qp = request.query_params
        only_refused = qp.get("only_refused", "").lower() in ("1", "true", "yes")
        return JSONResponse(
            {
                "traces": storage.list_traces(
                    window_s=_int_param(request, "window", 86400),
                    route=qp.get("route", ""),
                    model=qp.get("model", ""),
                    client=qp.get("client", ""),
                    session_id=qp.get("session_id", ""),
                    only_refused=only_refused,
                    rule_query=qp.get("rule", ""),
                    limit=_int_param(request, "limit", 100),
                    offset=_int_param(request, "offset", 0),
                )
            }
        )

    async def get_trace_detail(request: Request):
        trace_id = int(request.path_params["trace_id"])
        row = storage.get_trace(trace_id)
        if row is None:
            return JSONResponse({"error": "trace not found"}, status_code=404)
        return JSONResponse(row)

    async def get_cache(request: Request):
        qp = request.query_params
        non_empty = qp.get("non_empty", "").lower() in ("1", "true", "yes")
        return JSONResponse(
            {
                "stats": storage.known.stats(),
                "entries": storage.known.search(
                    query=qp.get("q", ""),
                    kind=qp.get("kind", ""),
                    non_empty_only=non_empty,
                    limit=_int_param(request, "limit", 100),
                ),
            }
        )

    async def delete_cache_key(request: Request):
        key = request.path_params["key"]
        existed = storage.known.pop(key, None) is not None
        return JSONResponse({"deleted": existed, "key": key})

    async def clear_cache(_request: Request):
        before = len(storage.known)
        storage.known.clear()
        return JSONResponse({"cleared": before})

    async def metrics(_request: Request):
        return PlainTextResponse(storage.prometheus_text(), media_type="text/plain; version=0.0.4; charset=utf-8")

    async def stream_events(request: Request):
        q = storage.bus.subscribe()

        async def gen():
            try:
                yield f"data: {json.dumps({'type': 'connected', 'ts': time.time()})}\n\n".encode("utf-8")
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    except asyncio.TimeoutError:
                        yield b": keepalive\n\n"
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
            Route("/health", health, methods=["GET"]),
            Route("/metrics", metrics, methods=["GET"]),
            Route("/api/config", get_config, methods=["GET"]),
            Route("/api/summary", get_summary, methods=["GET"]),
            Route("/api/rules", get_rules, methods=["GET"]),
            Route("/api/sessions", get_sessions, methods=["GET"]),
            Route("/api/traces", get_traces, methods=["GET"]),
            Route("/api/traces/{trace_id:int}", get_trace_detail, methods=["GET"]),
            Route("/api/cache", get_cache, methods=["GET"]),
            Route("/api/cache/{key:str}", delete_cache_key, methods=["DELETE"]),
            Route("/api/cache", clear_cache, methods=["DELETE"]),
            Route("/api/stream", stream_events, methods=["GET"]),
        ]
    )
