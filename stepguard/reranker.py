"""Optional CPU-only /v1/rerank HTTP client for skill shortlisting and ingestion rule triage.

Supports standard Cohere/Jina/vLLM/llama.cpp `/v1/rerank` endpoints as well as HuggingFace
TEI `/rerank` endpoints, with automatic logit-to-probability normalization and fail-open fallback.
Uses pooled `httpx.AsyncClient` inside the LiteLLM container and stdlib `urllib.request` on hosts
without `httpx`.
"""

import asyncio
import json
import logging
import math
import os
import urllib.request

try:
    import httpx
except ImportError:
    httpx = None

logger = logging.getLogger("stepguard")

RERANKER_URL = os.environ.get("RERANKER_URL", "").strip()
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "bge-reranker-v2-m3").strip()
RERANKER_API_KEY = os.environ.get("RERANKER_API_KEY", "").strip()
RERANKER_TIMEOUT_S = float(os.environ.get("RERANKER_TIMEOUT_S", "2.0"))
RERANKER_NORMALIZE = os.environ.get("RERANKER_NORMALIZE", "auto").strip().lower()
RERANKER_SKILL_TOP_K = max(0, int(os.environ.get("RERANKER_SKILL_TOP_K", "6")))
RERANKER_SKILL_MIN_SCORE = float(os.environ.get("RERANKER_SKILL_MIN_SCORE", "0.0"))
RERANKER_RULE_MIN_SCORE = float(os.environ.get("RERANKER_RULE_MIN_SCORE", "0.0"))

# Canonical queries used once per uncached line during ingestion triage (APC-safe).
RULE_QUERIES = {
    "intervals": (
        "Instruction requiring a specific tool to be called periodically after every N tool calls or steps."
    ),
    "wanted": (
        "Instruction requiring a dedicated tool instead of a shell or bash command for reading, "
        "searching, listing, or editing files."
    ),
    "orders": (
        "Mandatory prerequisite or follow-up gate requiring a tool call or file read immediately "
        "before or after another tool call such as editing or committing."
    ),
}

_CLIENT = None


def enabled():
    return bool(RERANKER_URL)


def _sigmoid(x):
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _normalize_scores(scores, mode=None):
    mode = (mode or RERANKER_NORMALIZE or "auto").strip().lower()
    if not scores or mode in ("none", "off", "false"):
        return list(scores)
    if mode == "sigmoid" or (mode == "auto" and any(s < 0.0 or s > 1.0 for s in scores)):
        return [_sigmoid(s) for s in scores]
    return list(scores)


def _parse_response(data, count):
    """Parse llama.cpp/Cohere/vLLM (`results`), OpenAI-list (`data`), or TEI (`[...]`) shapes."""
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("results")
        if not isinstance(items, list):
            items = data.get("data")
    else:
        return None
    if not isinstance(items, list):
        return None
    scores = [None] * count
    for item in items:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        raw = item.get("relevance_score")
        if raw is None:
            raw = item.get("score")
        if type(idx) is int and 0 <= idx < count and isinstance(raw, (int, float)) and not isinstance(raw, bool):
            scores[idx] = float(raw)
    if any(s is None for s in scores):
        return None
    return scores


def _build_payload(url, model, query, documents):
    path = url.rstrip("/").lower()
    if path.endswith("/rerank") and not path.endswith("/v1/rerank"):
        return {"query": query, "texts": list(documents)}
    payload = {"query": query, "documents": list(documents)}
    if model:
        payload["model"] = model
    return payload


def _post_urllib(url, headers, payload, timeout_s):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _post_json(url, payload, *, api_key="", timeout_s=None):
    global _CLIENT
    timeout_s = RERANKER_TIMEOUT_S if timeout_s is None else float(timeout_s)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if httpx is not None:
        if _CLIENT is None or _CLIENT.is_closed:
            _CLIENT = httpx.AsyncClient()
        resp = await _CLIENT.post(url, json=payload, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json()
    return await asyncio.wait_for(
        asyncio.to_thread(_post_urllib, url, headers, payload, timeout_s),
        timeout=timeout_s + 0.25,
    )


async def aclose():
    """Close the pooled reranker HTTP client on service shutdown."""
    global _CLIENT
    client, _CLIENT = _CLIENT, None
    if client is not None and not client.is_closed:
        await client.aclose()


async def score(
    query,
    documents,
    *,
    url=None,
    model=None,
    api_key=None,
    timeout_s=None,
    normalize=None,
):
    """Score each document against `query`, returning normalized floats in document order or None on failure."""
    target_url = (RERANKER_URL if url is None else url).strip()
    if not target_url or not query or not documents:
        return None
    target_model = RERANKER_MODEL if model is None else model
    target_key = RERANKER_API_KEY if api_key is None else api_key
    payload = _build_payload(target_url, target_model, query, documents)
    try:
        data = await _post_json(target_url, payload, api_key=target_key, timeout_s=timeout_s)
        raw = _parse_response(data, len(documents))
        if raw is None:
            logger.warning("reranker=skipped cause=BadResponse")
            return None
        return _normalize_scores(raw, normalize)
    except Exception as exc:  # noqa: BLE001 - reranker is strictly an advisory accelerator
        logger.warning("reranker=skipped cause=%s", type(exc).__name__)
        return None


async def shortlist_skills(task, skills, *, top_k=None, min_score=None, scorer=None):
    """Return a narrowed {name: desc} mapping, {} to abstain, or None to fail-open to full catalog."""
    k = RERANKER_SKILL_TOP_K if top_k is None else top_k
    floor = RERANKER_SKILL_MIN_SCORE if min_score is None else min_score
    if not skills or (k <= 0 and floor <= 0.0):
        return None
    if k > 0 and len(skills) <= k and floor <= 0.0:
        return None
    items = list(skills.items())
    docs = [f"{name}: {desc[:400]}" if desc else name for name, desc in items]
    fn = scorer or score
    scores = await fn(task[:2000], docs)
    if scores is None or len(scores) != len(items):
        return None
    ranked = sorted(zip(items, scores), key=lambda pair: pair[1], reverse=True)
    if floor > 0.0 and ranked[0][1] < floor:
        logger.info("reranker=skill_abstain top=%.3f floor=%.3f total=%d", ranked[0][1], floor, len(items))
        return {}
    limit = k if k > 0 else len(ranked)
    kept = [pair for pair in ranked[:limit] if floor <= 0.0 or pair[1] >= floor]
    logger.info(
        "reranker=skill_shortlist total=%d kept=%d top=%.3f",
        len(items), len(kept), ranked[0][1],
    )
    return {name: desc for (name, desc), _ in kept}


async def triage_lines(kind, lines, *, min_score=None, scorer=None):
    """Split new instruction lines into (keep, drop) using a single batched CPU rerank call.

    Returns None on disabled/error so callers fail-open to full LLM classification.
    """
    floor = RERANKER_RULE_MIN_SCORE if min_score is None else min_score
    query = RULE_QUERIES.get(kind)
    if floor <= 0.0 or not query or len(lines) < 4:
        return None
    fn = scorer or score
    scores = await fn(query, lines)
    if scores is None or len(scores) != len(lines):
        return None
    keep, drop = [], []
    for line, val in zip(lines, scores):
        (keep if val >= floor else drop).append(line)
    logger.info("reranker=rule_triage kind=%s total=%d kept=%d dropped=%d", kind, len(lines), len(keep), len(drop))
    return keep, drop
