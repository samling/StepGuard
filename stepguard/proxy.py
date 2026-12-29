"""Inference ASGI proxy (:4010) handling OpenAI Chat Completions and Responses APIs."""

import asyncio
import json
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import __version__, step_check
from .config import AppConfig, EffectivePolicy
from .helpers import (
    extract_catalog_skills,
    extract_specialized_tools,
    extract_text,
    is_tool_error,
)
from .storage import RuleSource, Storage
from .upstream import (
    UpstreamClient,
    UpstreamError,
    UsageAcc,
    merge_usage_into,
    to_plain,
)
from .workflow_policy import WorkflowPolicy, digest

logger = logging.getLogger("stepguard")


def _header_off(headers: dict, name: str) -> bool:
    return str(headers.get(name, "")).strip().lower() in ("false", "off")


def _opted_out_step_check(data: dict, headers: dict) -> bool:
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    wishes = (
        meta.get("step_check"),
        meta.get("skill_reminder"),
        headers.get("x-step-check"),
        headers.get("x-skill-reminder"),
    )
    return any(str(w).strip().lower() in ("false", "off") for w in wishes)


def _opted_out_reminders(data: dict, headers: dict) -> bool:
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    return (
        str(meta.get("skill_reminder", "")).strip().lower() in ("false", "off")
        or _header_off(headers, "x-skill-reminder")
    )


def _eligible_for_step_check(data: dict, responses: bool) -> bool:
    tools = data.get("tools") or []
    return bool(
        any(isinstance(t, dict) and t.get("name" if responses else "function") for t in tools)
        and data.get("tool_choice") in (None, "auto")
        and data.get("n") in (None, 1)
        and not (responses and (data.get("previous_response_id") or data.get("conversation")))
    )


def _session_info(data: dict, responses: bool) -> tuple[str, str]:
    items = data.get("input") if responses else data.get("messages")
    if isinstance(items, str):
        first = " ".join(items.split())
    elif isinstance(items, list):
        users = [extract_text(m.get("content")) for m in items if isinstance(m, dict) and m.get("role") == "user"]
        first = " ".join((users[0] if users else "").split())
    else:
        first = ""
    sid = digest(first)
    return sid, f"{first[:60]} #{sid[:4]}"


def _response_finish_reason(resp, *, responses: bool) -> str:
    if not isinstance(resp, dict):
        return ""
    if responses:
        status = str(resp.get("status") or "")
        if status == "incomplete":
            details = resp.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else ""
            return f"incomplete:{reason}" if reason else "incomplete"
        return status
    choices = resp.get("choices") or []
    if choices and isinstance(choices[0], dict):
        return str(choices[0].get("finish_reason") or "")
    return ""


def _response_answer_text(resp, *, responses: bool) -> str | None:
    if not isinstance(resp, dict):
        return None
    if responses:
        text = step_check.items_step(resp.get("output") or ()).text
        return text[:3000] if text else None
    choices = resp.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        text = msg.get("content") if isinstance(msg, dict) else None
        return str(text)[:3000] if text else None
    return None


def _sse_line(obj, *, responses: bool = False) -> bytes:
    plain = to_plain(obj)
    payload = json.dumps(plain, ensure_ascii=False)
    if responses and isinstance(plain, dict) and plain.get("type"):
        return f"event: {plain['type']}\ndata: {payload}\n\n".encode("utf-8")
    return f"data: {payload}\n\n".encode("utf-8")


async def _iter_with_keepalive(gen, keepalive_s: float):
    """Yield items from an async iterator while emitting None on keepalive intervals."""
    it = gen.__aiter__()
    pending = asyncio.ensure_future(it.__anext__())
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=keepalive_s)
            if done:
                try:
                    item = pending.result()
                except StopAsyncIteration:
                    return
                pending = asyncio.ensure_future(it.__anext__())
                yield item
            else:
                yield None
    finally:
        if not pending.done():
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass
        if hasattr(gen, "aclose"):
            try:
                await gen.aclose()
            except Exception:
                pass


class StepGuardProxy:
    """Core request controller for Chat Completions and Responses APIs."""

    def __init__(self, config: AppConfig, storage: Storage, upstream: UpstreamClient):
        self.config = config
        self.storage = storage
        self.upstream = upstream
        self.shadow_tasks: set[asyncio.Task] = set()

        async def _fallback_match(_user_message, _skills, _tools, model=None):
            return '{"skills": [], "tools": []}'

        self.policy = WorkflowPolicy(
            _fallback_match,
            extract_catalog_skills,
            extract_specialized_tools,
            extract_text,
            is_tool_error,
            logger,
        )

    def _sample_shadow(self, trace_id, eff, approved):
        # Drop samples while busy. Never queue long prompts behind inference traffic.
        if not approved or not trace_id or self.shadow_tasks:
            return
        if random.random() >= self.config.system_one.shadow_audit_rate:
            return
        task = asyncio.create_task(self._shadow_audit(trace_id, eff, *approved))
        self.shadow_tasks.add(task)
        task.add_done_callback(self.shadow_tasks.discard)

    async def _shadow_audit(self, trace_id, eff, body, rule_count):
        """Independent raw AUDIT comparison. Never call StepCheck or update its decision caches."""
        usage = UsageAcc()
        start = time.monotonic()
        try:
            result = await self.upstream.classify(eff, step_check.AUDIT, body, usage_acc=usage)
            verdicts = json.loads(result)["verdicts"]
            if not isinstance(verdicts, list) or any(
                not isinstance(v, dict) or type(v.get("ok")) is not bool
                or type(v.get("id")) is not int or not 1 <= v["id"] <= rule_count for v in verdicts
            ):
                raise ValueError("Invalid audit verdicts")
            flagged = any(not v["ok"] for v in verdicts)
            details = {"outcome": "flagged" if flagged else "clear"}
        except Exception as exc:
            details = {"outcome": "error", "error": type(exc).__name__}
        details.update(ms=round((time.monotonic() - start) * 1000), **asdict(usage))
        try:
            await asyncio.to_thread(self.storage.record_shadow, trace_id, details)
        except Exception as exc:
            logger.warning("shadow=write_failed cause=%s", type(exc).__name__)

    async def handle_inference(self, request: Request, *, responses: bool) -> Response:
        t0 = time.monotonic()
        # The admin UI is a separate service. Pick up its cache invalidations from the shared DB.
        self.storage.sync_known()
        route_param = request.path_params.get("route")
        route = self.config.resolve_route(route_param)
        if route is None:
            return JSONResponse({"error": {"message": f"Unknown route: {route_param}"}}, status_code=404)

        try:
            data = await request.json()
        except ValueError:
            return JSONResponse({"error": {"message": "Invalid JSON body"}}, status_code=400)
        if not isinstance(data, dict):
            return JSONResponse({"error": {"message": "Request body must be a JSON object"}}, status_code=400)

        headers = {k.lower(): v for k, v in request.headers.items()}
        incoming_auth = request.headers.get("authorization")
        client_ua = headers.get("user-agent", "").split(" ")[0]
        model_name = str(data.get("model") or "")
        eff = self.config.effective(route, model_name)
        endpoint = "/responses" if responses else "/chat/completions"
        upstream_url = f"{eff.upstream_base}{endpoint}"
        is_stream = bool(data.get("stream"))
        api_kind = "responses" if responses else "chat"

        call_id = uuid.uuid4().hex
        # Expose headers & call_id to StepCheck/WorkflowPolicy (stripped before upstream calls).
        data["proxy_server_request"] = {"headers": headers}
        data["litellm_call_id"] = call_id

        cls_usage = UsageAcc()
        attempt_usages: list[UsageAcc] = []

        async def classify(prompt, body):
            return await self.upstream.classify(eff, prompt, body, usage_acc=cls_usage)

        # Pre-call workflow reminders (loaded-skill guide tracking + progress checkpoints).
        workflow_active = (
            (eff.workflow_enabled or (eff.step_check and eff.workflow_checks not in ("", "off")))
            and not _opted_out_reminders(data, headers)
        )
        if workflow_active:
            guide_only = eff.step_check and not eff.workflow_enabled
            disabled = ("skill_selection", "specialized_tools") if guide_only else ()
            try:
                await self.policy.apply(
                    data,
                    None,
                    checks=eff.workflow_checks,
                    responses=responses,
                    tail_only=guide_only,
                    classify=classify,
                    target=eff.classifier_model,
                    disabled=disabled,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("workflow=skipped cause=%s", type(exc).__name__)

        check_active = (
            eff.step_check
            and not _opted_out_step_check(data, headers)
            and _eligible_for_step_check(data, responses)
        )

        # Passthrough path when step_check is inactive or request has no tools.
        if not check_active:
            first_usage = UsageAcc()
            return await self._handle_passthrough(
                data,
                call_id=call_id,
                eff=eff,
                upstream_url=upstream_url,
                incoming_auth=incoming_auth,
                is_stream=is_stream,
                responses=responses,
                api_kind=api_kind,
                model_name=model_name,
                client_ua=client_ua,
                t0=t0,
                first_usage=first_usage,
                cls_usage=cls_usage,
            )

        records: list[dict] = []
        shared = RuleSource("shared")
        usage_by_source = {shared: cls_usage}

        async def classify_step(prompt, body, source=shared):
            # Accumulate only completed calls. Concurrent requests can finish on
            # opposite sides of a trace boundary (a step followed by an answer).
            usage = UsageAcc()
            try:
                return await self.upstream.classify(eff, prompt, body, usage_acc=usage)
            finally:
                bucket = usage_by_source.setdefault(source, UsageAcc())
                bucket.calls += usage.calls
                bucket.prompt_tokens += usage.prompt_tokens
                bucket.completion_tokens += usage.completion_tokens
                bucket.cached_tokens += usage.cached_tokens

        def take_usage():
            rows = [{**asdict(source), **asdict(u)} for source, u in usage_by_source.items() if u.calls]
            usage_by_source.clear()
            return rows

        def on_record(rec: dict):
            rec["classifier_sources"] = take_usage()
            records.append(rec)

        checker = step_check.StepCheck(
            data,
            responses,
            self.policy,
            classify_step,
            classify_source=classify_step,
            on_record=on_record,
            hold_max_chars=eff.hold_max_chars,
            concurrency=eff.concurrency,
            cache_line_sources=eff.cache_line_sources,
            eager_read_ahead=eff.eager_read_ahead,
            orders_passes=eff.orders_passes,
            use_system_one=eff.system_one,
        )

        def usage_split() -> tuple[UsageAcc, UsageAcc]:
            if not attempt_usages:
                return UsageAcc(), UsageAcc()
            if checker.rest is not None and len(attempt_usages) > 1:
                kept = attempt_usages[-1]
                discarded = UsageAcc(
                    calls=sum(u.calls for u in attempt_usages[:-1]),
                    prompt_tokens=sum(u.prompt_tokens for u in attempt_usages[:-1]),
                    completion_tokens=sum(u.completion_tokens for u in attempt_usages[:-1]),
                    cached_tokens=sum(u.cached_tokens for u in attempt_usages[:-1]),
                )
                return kept, discarded
            kept = attempt_usages[0]
            discarded = UsageAcc(
                calls=sum(u.calls for u in attempt_usages[1:]),
                prompt_tokens=sum(u.prompt_tokens for u in attempt_usages[1:]),
                completion_tokens=sum(u.completion_tokens for u in attempt_usages[1:]),
                cached_tokens=sum(u.cached_tokens for u in attempt_usages[1:]),
            )
            return kept, discarded

        def flush_traces(
            error_override: str | None = None,
            *,
            finish_reason: str = "",
            answer_preview: str | None = None,
        ):
            total_ms = int((time.monotonic() - t0) * 1000)
            kept_u, discarded_u = usage_split()
            main_p = kept_u.prompt_tokens
            main_c = kept_u.completion_tokens
            hidden = discarded_u.completion_tokens
            if records:
                records[-1]["classifier_sources"].extend(take_usage())
                for idx, rec in enumerate(records):
                    is_last = idx == len(records) - 1
                    is_ans = rec.get("answer") is not None
                    trace_id = self.storage.record_trace(
                        {
                            "created_at": rec.get("at") or time.time(),
                            "session_id": rec.get("session_id") or _session_info(data, responses)[0],
                            "session_label": rec.get("session") or _session_info(data, responses)[1],
                            "route": eff.route_name,
                            "model": model_name,
                            "api": api_kind,
                            "stream": is_stream,
                            "client": client_ua,
                            "step_num": rec.get("step") or 1,
                            "kind": "answer" if is_ans else "step",
                            "calls": rec.get("calls") or [],
                            "answer_preview": rec.get("answer"),
                            "broken_count": len(rec.get("lines") or []),
                            "broken_lines": rec.get("lines") or [],
                            "rule_sources": rec.get("rule_sources") or {},
                            "why": rec.get("why") or [],
                            "reasons": rec.get("reasons") or {},
                            "second_calls": rec.get("second"),
                            "second_text_preview": rec.get("said"),
                            "overruled": bool(rec.get("overruled")),
                            "check_ms": int(round((rec.get("seconds") or 0) * 1000)),
                            "total_ms": total_ms if is_last else 0,
                            "classifier_sources": rec["classifier_sources"],
                            "check_tier": rec.get("check_tier") or "",
                            "tier_details": rec.get("tier_details") or {},
                            "main_prompt_tokens": main_p if is_last else 0,
                            "main_completion_tokens": main_c if is_last else 0,
                            "hidden_retry_tokens": hidden if is_last else 0,
                            "known_hits": rec.get("known_hits", 0) if is_last else 0,
                            "known_misses": rec.get("known_misses", 0) if is_last else 0,
                            "finish_reason": finish_reason if is_last else "",
                            "error": rec.get("error") or (error_override if is_last else None),
                        }
                    )
                    if (self.config.system_one.shadow_audit_rate and rec.get("calls")
                            and not (rec.get("lines") or rec.get("error") or error_override)):
                        self._sample_shadow(trace_id, eff, checker.approved_audit)
            elif error_override or self.config.defaults.record_answers or self.config.defaults.record_passthrough:
                sid, slabel = _session_info(data, responses)
                self.storage.record_trace(
                    {
                        "session_id": sid,
                        "session_label": slabel,
                        "route": eff.route_name,
                        "model": model_name,
                        "api": api_kind,
                        "stream": is_stream,
                        "client": client_ua,
                        "step_num": len(getattr(checker, "used", ())) + 1,
                        "kind": "answer",
                        "answer_preview": answer_preview,
                        "total_ms": total_ms,
                        "classifier_sources": take_usage(),
                        "main_prompt_tokens": main_p,
                        "main_completion_tokens": main_c,
                        "hidden_retry_tokens": hidden,
                        "known_hits": getattr(checker, "known_hits", 0),
                        "known_misses": getattr(checker, "known_misses", 0),
                        "finish_reason": finish_reason,
                        "error": error_override,
                    }
                )

        if not is_stream:
            async def again_complete(req):
                u = UsageAcc()
                attempt_usages.append(u)
                return await self.upstream.complete(
                    upstream_url,
                    eff.api_key,
                    req,
                    incoming_auth=incoming_auth,
                    forward_auth=eff.forward_auth,
                    usage_acc=u,
                )

            try:
                if eff.eager_read_ahead:
                    checker.read_ahead()
                first_u = UsageAcc()
                attempt_usages.append(first_u)
                first_resp = await self.upstream.complete(
                    upstream_url,
                    eff.api_key,
                    data,
                    incoming_auth=incoming_auth,
                    forward_auth=eff.forward_auth,
                    usage_acc=first_u,
                )
                settled = await checker.settle(first_resp, again_complete)
                final_resp = settled if settled is not None else first_resp
                _, discarded_u = usage_split()
                if settled is not None and eff.sum_retry_usage:
                    merge_usage_into(final_resp, discarded_u, responses=responses)
                self.policy.observe({"litellm_call_id": call_id}, final_resp)
                flush_traces(
                    finish_reason=_response_finish_reason(final_resp, responses=responses),
                    answer_preview=_response_answer_text(final_resp, responses=responses),
                )
                return JSONResponse(to_plain(final_resp))
            except UpstreamError as exc:
                self.policy.pending.pop(call_id, None)
                flush_traces(f"UpstreamHTTP{exc.status_code}")
                return Response(exc.body, status_code=exc.status_code, media_type=exc.content_type)
            except Exception as exc:
                self.policy.pending.pop(call_id, None)
                flush_traces(type(exc).__name__)
                logger.exception("stepguard=error")
                return JSONResponse({"error": {"message": str(exc)}}, status_code=502)

        # Streaming path
        async def again_stream(req):
            u = UsageAcc()
            attempt_usages.append(u)
            return self.upstream.stream_sse(
                upstream_url,
                eff.api_key,
                req,
                incoming_auth=incoming_auth,
                forward_auth=eff.forward_auth,
                usage_acc=u,
            )

        async def sse_body():
            err_name = None
            stream_step = step_check.Step()
            stream_final_resp = None
            stream_finish_reason = ""
            try:
                first_u = UsageAcc()
                attempt_usages.append(first_u)
                upstream_gen = self.upstream.stream_sse(
                    upstream_url,
                    eff.api_key,
                    data,
                    incoming_auth=incoming_auth,
                    forward_auth=eff.forward_auth,
                    usage_acc=first_u,
                )
                checked_gen = (
                    checker.stream_items(upstream_gen, again_stream)
                    if responses
                    else checker.stream(upstream_gen, again_stream)
                )
                async for item in _iter_with_keepalive(checked_gen, eff.keepalive_s):
                    if item is None:
                        yield b": keepalive\n\n"
                        continue
                    if responses and item.get("type") in step_check.FINAL:
                        stream_final_resp = item.get("response")
                        stream_finish_reason = _response_finish_reason(stream_final_resp, responses=True)
                    elif not responses and getattr(item, "choices", None):
                        ch0 = item.choices[0]
                        delta = getattr(ch0, "delta", None)
                        if delta is not None:
                            stream_step.add(delta)
                        fr = getattr(ch0, "finish_reason", None)
                        if fr:
                            stream_finish_reason = str(fr)
                    if eff.sum_retry_usage and checker.rest is not None and len(attempt_usages) > 1:
                        if (responses and item.get("type") in step_check.FINAL) or (
                            not responses and isinstance(item.get("usage"), dict)
                        ):
                            _, discarded_u = usage_split()
                            merge_usage_into(item, discarded_u, responses=responses)
                    yield _sse_line(item, responses=responses)
                if not responses:
                    yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                err_name = "ClientDisconnected"
                raise
            except UpstreamError as exc:
                err_name = f"UpstreamHTTP{exc.status_code}"
                err_payload = {"error": {"message": exc.body.decode("utf-8", "replace")[:500], "code": exc.status_code}}
                yield f"data: {json.dumps(err_payload)}\n\n".encode("utf-8")
            except Exception as exc:
                err_name = type(exc).__name__
                logger.exception("stepguard=stream_error")
                yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n".encode("utf-8")
            finally:
                if err_name is None:
                    kept_u, _ = usage_split()
                    if responses and stream_final_resp is not None:
                        self.policy.observe({"litellm_call_id": call_id}, stream_final_resp)
                    elif not responses:
                        synth = {
                            "choices": [
                                {
                                    "message": {"tool_calls": stream_step.tool_calls or None},
                                    "finish_reason": stream_finish_reason or ("tool_calls" if stream_step.calls else "stop"),
                                }
                            ],
                            "usage": {"completion_tokens": kept_u.completion_tokens},
                        }
                        self.policy.observe({"litellm_call_id": call_id}, synth)
                else:
                    self.policy.pending.pop(call_id, None)
                ans_prev = (
                    _response_answer_text(stream_final_resp, responses=True)
                    if responses
                    else (stream_step.text[:3000] if stream_step.text else None)
                )
                flush_traces(err_name, finish_reason=stream_finish_reason, answer_preview=ans_prev)

        return StreamingResponse(
            sse_body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _handle_passthrough(
        self,
        data: dict,
        *,
        call_id: str,
        eff: EffectivePolicy,
        upstream_url: str,
        incoming_auth: str | None,
        is_stream: bool,
        responses: bool,
        api_kind: str,
        model_name: str,
        client_ua: str,
        t0: float,
        first_usage: UsageAcc,
        cls_usage: UsageAcc,
    ) -> Response:
        def record_pt(err=None):
            if not self.config.defaults.record_passthrough and not err:
                return
            sid, slabel = _session_info(data, responses)
            self.storage.record_trace(
                {
                    "session_id": sid,
                    "session_label": slabel,
                    "route": eff.route_name,
                    "model": model_name,
                    "api": api_kind,
                    "stream": is_stream,
                    "client": client_ua,
                    "step_num": 0,
                    "kind": "passthrough",
                    "total_ms": int((time.monotonic() - t0) * 1000),
                    "classifier_calls": cls_usage.calls,
                    "classifier_prompt_tokens": cls_usage.prompt_tokens,
                    "classifier_completion_tokens": cls_usage.completion_tokens,
                    "main_prompt_tokens": first_usage.prompt_tokens,
                    "main_completion_tokens": first_usage.completion_tokens,
                    "error": err,
                }
            )

        if not is_stream:
            try:
                out = await self.upstream.complete(
                    upstream_url,
                    eff.api_key,
                    data,
                    incoming_auth=incoming_auth,
                    forward_auth=eff.forward_auth,
                    usage_acc=first_usage,
                )
                self.policy.observe({"litellm_call_id": call_id}, out)
                record_pt()
                return JSONResponse(to_plain(out))
            except UpstreamError as exc:
                self.policy.pending.pop(call_id, None)
                record_pt(f"UpstreamHTTP{exc.status_code}")
                return Response(exc.body, status_code=exc.status_code, media_type=exc.content_type)

        async def pt_stream():
            err = None
            try:
                async for item in self.upstream.stream_sse(
                    upstream_url,
                    eff.api_key,
                    data,
                    incoming_auth=incoming_auth,
                    forward_auth=eff.forward_auth,
                    usage_acc=first_usage,
                ):
                    yield _sse_line(item, responses=responses)
                if not responses:
                    yield b"data: [DONE]\n\n"
            except UpstreamError as exc:
                err = f"UpstreamHTTP{exc.status_code}"
                yield f"data: {json.dumps({'error': {'message': exc.body.decode('utf-8', 'replace')[:500]}})}\n\n".encode("utf-8")
            finally:
                self.policy.pending.pop(call_id, None)
                record_pt(err)

        return StreamingResponse(
            pt_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def handle_models(self, request: Request) -> Response:
        route_param = request.path_params.get("route")
        route = self.config.resolve_route(route_param)
        if route is None:
            return JSONResponse({"error": {"message": f"Unknown route: {route_param}"}}, status_code=404)
        status, body, ct = await self.upstream.passthrough_get(
            f"{route.upstream_base}/models",
            route.api_key,
            incoming_auth=request.headers.get("authorization"),
            forward_auth=route.forward_auth,
        )
        return Response(body, status_code=status, media_type=ct)


def create_proxy_app(config: AppConfig, storage: Storage, upstream: UpstreamClient) -> Starlette:
    proxy = StepGuardProxy(config, storage, upstream)

    async def health(_request: Request):
        return JSONResponse({"status": "ok", "version": __version__, "routes": sorted(config.routes.keys())})

    async def chat(request: Request):
        return await proxy.handle_inference(request, responses=False)

    async def responses_ep(request: Request):
        return await proxy.handle_inference(request, responses=True)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            tasks = tuple(proxy.shadow_tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", proxy.handle_models, methods=["GET"]),
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/responses", responses_ep, methods=["POST"]),
            Route("/r/{route:str}/v1/models", proxy.handle_models, methods=["GET"]),
            Route("/r/{route:str}/v1/chat/completions", chat, methods=["POST"]),
            Route("/r/{route:str}/v1/responses", responses_ep, methods=["POST"]),
        ]
    )
