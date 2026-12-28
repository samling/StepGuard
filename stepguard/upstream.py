"""Async OpenAI-compatible upstream client, Box object adapter, streaming SSE, and classifier fallback."""

import asyncio
from dataclasses import dataclass
import json
import logging
import httpx

from . import step_check
from .config import EffectivePolicy

logger = logging.getLogger("stepguard")

_STRUCTURED_RANK = {"none": 0, "off": 0, "false": 0, "json_object": 1, "auto": 2, "true": 2, "json_schema": 2}
_STRUCTURED_TIER = {0: "none", 1: "json_object", 2: "json_schema"}


class Box(dict):
    """Dict with attribute access, shallow copy support, and model_dump() for StepCheck compatibility."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __copy__(self):
        return Box(self)

    def model_dump(self, exclude_none=False):
        return to_plain(self, exclude_none=exclude_none)


def to_box(obj):
    if isinstance(obj, Box):
        return obj
    if isinstance(obj, dict):
        return Box({k: to_box(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_box(v) for v in obj]
    return obj


def to_plain(obj, *, exclude_none=False):
    if isinstance(obj, dict):
        return {
            k: to_plain(v, exclude_none=exclude_none)
            for k, v in obj.items()
            if not (exclude_none and v is None)
        }
    if isinstance(obj, list):
        return [to_plain(v, exclude_none=exclude_none) for v in obj]
    return obj


@dataclass
class UsageAcc:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    def add_usage(self, usage):
        if not isinstance(usage, dict):
            return
        pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.cached_tokens += cached


def merge_usage_into(obj, extra: UsageAcc, *, responses: bool = False):
    """Add discarded first-attempt tokens into the final response/chunk usage when sum_retry_usage is on."""
    if not extra.prompt_tokens and not extra.completion_tokens:
        return
    if responses:
        target = obj.get("response") if isinstance(obj, dict) and isinstance(obj.get("response"), dict) else obj
        usage = target.get("usage") if isinstance(target, dict) else None
        if isinstance(usage, dict):
            usage["input_tokens"] = int(usage.get("input_tokens") or 0) + extra.prompt_tokens
            usage["output_tokens"] = int(usage.get("output_tokens") or 0) + extra.completion_tokens
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    else:
        usage = obj.get("usage") if isinstance(obj, dict) else None
        if isinstance(usage, dict):
            usage["prompt_tokens"] = int(usage.get("prompt_tokens") or 0) + extra.prompt_tokens
            usage["completion_tokens"] = int(usage.get("completion_tokens") or 0) + extra.completion_tokens
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]


def _structured_limit(setting) -> int:
    if isinstance(setting, bool):
        return 2 if setting else 0
    return _STRUCTURED_RANK.get(str(setting or "auto").strip().lower(), 2)


def _is_structured_unsupported(status_code: int, detail: str) -> bool:
    if status_code not in (400, 422):
        return False
    msg = detail.lower()
    return any(
        needle in msg
        for needle in (
            "response_format",
            "json_schema",
            "json_object",
            "structured output",
            "guided_json",
            "grammar",
            "schema",
            "not supported",
            "unsupported",
            "extra_forbidden",
            "unknown field",
            "unrecognized",
            "invalid parameter",
            "not allowed",
        )
    )


class UpstreamError(Exception):
    def __init__(self, status_code: int, body: bytes, content_type: str = "application/json"):
        super().__init__(f"Upstream HTTP {status_code}")
        self.status_code = status_code
        self.body = body
        self.content_type = content_type


class UpstreamClient:
    """Pooled async HTTP client for main-model inference and classifier calls."""

    def __init__(self, client: httpx.AsyncClient | None = None):
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=64),
        )
        self._structured_cap: dict[str, int] = {}

    async def aclose(self):
        if self._owns_client:
            await self._client.aclose()

    def _headers(self, api_key: str, incoming_auth: str | None = None, forward_auth: bool = False) -> dict:
        headers = {"Content-Type": "application/json"}
        if forward_auth and incoming_auth:
            headers["Authorization"] = incoming_auth
        elif api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def complete(
        self,
        url: str,
        api_key: str,
        body: dict,
        *,
        incoming_auth: str | None = None,
        forward_auth: bool = False,
        usage_acc: UsageAcc | None = None,
    ) -> Box:
        payload = {k: v for k, v in body.items() if k not in step_check.PRIVATE and not k.startswith("_")}
        resp = await self._client.post(
            url,
            json=payload,
            headers=self._headers(api_key, incoming_auth, forward_auth),
        )
        if resp.status_code >= 400:
            raise UpstreamError(resp.status_code, resp.content, resp.headers.get("content-type", "application/json"))
        data = to_box(resp.json())
        if usage_acc is not None:
            usage_acc.calls += 1
            usage_acc.add_usage(data.get("usage"))
        return data

    async def stream_sse(
        self,
        url: str,
        api_key: str,
        body: dict,
        *,
        incoming_auth: str | None = None,
        forward_auth: bool = False,
        usage_acc: UsageAcc | None = None,
    ):
        payload = {k: v for k, v in body.items() if k not in step_check.PRIVATE and not k.startswith("_")}
        if usage_acc is not None:
            usage_acc.calls += 1
        async with self._client.stream(
            "POST",
            url,
            json=payload,
            headers=self._headers(api_key, incoming_auth, forward_auth),
        ) as resp:
            if resp.status_code >= 400:
                err_body = await resp.aread()
                raise UpstreamError(resp.status_code, err_body, resp.headers.get("content-type", "application/json"))
            data_lines: list[str] = []
            async for line in resp.aiter_lines():
                if not line:
                    if data_lines:
                        raw = "\n".join(data_lines).strip()
                        data_lines.clear()
                        if raw == "[DONE]":
                            break
                        try:
                            parsed = to_box(json.loads(raw))
                        except ValueError:
                            continue
                        if usage_acc is not None:
                            u = parsed.get("usage")
                            if not u and isinstance(parsed.get("response"), dict):
                                u = parsed["response"].get("usage")
                            if u:
                                usage_acc.add_usage(u)
                        yield parsed
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
            if data_lines:
                raw = "\n".join(data_lines).strip()
                if raw and raw != "[DONE]":
                    try:
                        parsed = to_box(json.loads(raw))
                        if usage_acc is not None:
                            u = parsed.get("usage") or (parsed.get("response") or {}).get("usage")
                            if u:
                                usage_acc.add_usage(u)
                        yield parsed
                    except ValueError:
                        pass

    async def classify(
        self,
        policy: EffectivePolicy,
        prompt: str,
        body: str,
        *,
        usage_acc: UsageAcc | None = None,
        budget: dict | None = None,
        timeout_s: float | None = None,
    ) -> str:
        """Call the configured OpenAI-compatible classifier with 3-tier structured JSON fallback."""
        target_key = f"{policy.classifier_base}|{policy.classifier_model}"
        schema = step_check.SCHEMAS.get(prompt)
        limit = min(_structured_limit(policy.structured), self._structured_cap.get(target_key, 2))
        attempts: list[tuple[int, dict | None]] = []
        if schema and limit > 0:
            if schema.get("type") == "json_schema" and limit >= 2:
                attempts.append((2, schema))
            attempts.append((1, {"type": "json_object"}))
        attempts.append((0, None))

        base_options = {
            **policy.classifier_params,
            **(budget or step_check.BUDGET),
            "model": policy.classifier_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": body},
            ],
        }
        url = f"{policy.classifier_base}/chat/completions"
        headers = self._headers(policy.classifier_api_key)
        effective_timeout = timeout_s or policy.timeout_s

        for idx, (tier, fmt) in enumerate(attempts):
            payload = {**base_options, "response_format": fmt} if fmt is not None else dict(base_options)
            try:
                resp = await asyncio.wait_for(
                    self._client.post(url, json=payload, headers=headers),
                    timeout=effective_timeout,
                )
            except Exception:
                raise
            if resp.status_code >= 400:
                detail = resp.text[:400]
                if fmt is not None and idx + 1 < len(attempts) and _is_structured_unsupported(resp.status_code, detail):
                    next_tier = attempts[idx + 1][0]
                    self._structured_cap[target_key] = min(self._structured_cap.get(target_key, 2), next_tier)
                    logger.warning(
                        "classifier=%s structured_fallback=%s->%s",
                        policy.classifier_model,
                        _STRUCTURED_TIER[tier],
                        _STRUCTURED_TIER[next_tier],
                    )
                    continue
                raise UpstreamError(resp.status_code, resp.content, resp.headers.get("content-type", "application/json"))
            data = resp.json()
            if usage_acc is not None:
                usage_acc.calls += 1
                usage_acc.add_usage(data.get("usage"))
            return (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return ""

    async def passthrough_get(
        self,
        url: str,
        api_key: str,
        *,
        incoming_auth: str | None = None,
        forward_auth: bool = False,
    ) -> tuple[int, bytes, str]:
        resp = await self._client.get(url, headers=self._headers(api_key, incoming_auth, forward_auth))
        return resp.status_code, resp.content, resp.headers.get("content-type", "application/json")
