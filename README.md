# StepGuard

Standalone instruction-adherence proxy, unified SQLite WAL trace/cache store, Prometheus metrics exporter, and real-time Web UI for any OpenAI-compatible LLM (Chat Completions and Responses APIs).

## Topology

StepGuard works either **between LiteLLM and your model engine(s)** or **directly in front of any OpenAI-compatible endpoint**:

```text
Client ──▶ LiteLLM (:4000) ──▶ StepGuard (:4010 /r/{route}/v1) ──▶ vLLM / OpenAI API
                                   │
                                   ├── Admin & Web UI (:4011 /)
                                   ├── Live SSE Stream (:4011 /api/stream)
                                   ├── Prometheus Metrics (:4011 /metrics)
                                   └── SQLite WAL (/var/lib/stepguard/state.sqlite3)
```

- **Named routes:** `/r/{route}/v1/chat/completions`, `/r/{route}/v1/responses`, `/r/{route}/v1/models`
- **Default route:** `/v1/chat/completions`, `/v1/responses`, `/v1/models` (uses `default_route` or the sole configured route)
- **LiteLLM integration:** Keep LiteLLM completely stock (no custom Python callback mounts). Set `general_settings.forward_client_headers_to_llm_api: true` in LiteLLM's `config.yaml` so per-request opt-out headers (`x-step-check: off`, `x-skill-reminder: off`) reach StepGuard, and point model `api_base` URLs at `http://127.0.0.1:4010/r/<route>/v1`.

## Key Features

- **Step & Answer Auditing (`step_check`):** Audits proposed tool calls and premature answers against the instructions already present in the request (system/developer prompts, loaded skills, and user directives). Refuses and grants the model one clean retry with specific failure reasons, while remembering explicit per-task model overrides (`OVERRULED`).
- **Workflow Reminders (`workflow_checks`):** Tracks loaded-skill file requirements and adaptive progress checkpoints without rewriting prior conversation history (`guide_only` + `tail_only` when paired with `step_check`).
- **3-Tier Structured Classifier Fallback:** Automatically downgrades `json_schema` -> `json_object` -> plain JSON per `(classifier_base, classifier_model)` when an upstream server does not support strict JSON schemas.
- **True Token Accounting:** `sum_retry_usage: true` adds discarded attempt tokens into the response `usage` while separately tracking `hidden_retry_tokens` and classifier token cost in traces and metrics.
- **Unified SQLite WAL Persistence:** Single file (`/var/lib/stepguard/state.sqlite3`) stores both the LRU `known_cache` (persistent static rule classifications across restarts) and indexed `traces` (auto-pruned by `trace_retention_days` and `max_traces`).
- **Built-in Web UI (`:4011`):** Zero-build dark console with Overview KPIs & SVG time-series charts, Top Refused Rules analytics, Live SSE stream, Sessions & Traces explorer with full slide-over trace details, and Cache Inspector with live per-key invalidation.
- **Optional CPU Reranker:** Disabled by default (`reranker.url: ""`); set `RERANKER_URL` to enable cross-encoder skill shortlisting and rule triage.

## Per-Request Opt-Out Headers

Clients (or LiteLLM with `forward_client_headers_to_llm_api: true`) can bypass checks per request:

- `x-step-check: off` (or `false`) — skips `step_check` auditing
- `x-skill-reminder: off` (or `false`) — skips both workflow reminders and `step_check`

StepGuard strips internal opt-out headers before forwarding requests upstream.

## Running with Docker

```bash
cp config.example.yaml config.yaml
docker build -t stepguard:local .
docker run --rm --network host \
  -v "$PWD/config.yaml:/app/config.yaml:ro" \
  -v stepguard_data:/var/lib/stepguard \
  stepguard:local --config /app/config.yaml
```

- Inference proxy: `http://127.0.0.1:4010`
- Web UI & Admin API: `http://0.0.0.0:4011`
- Prometheus metrics: `http://0.0.0.0:4011/metrics`

## Admin HTTP API (`:4011`)

| Endpoint | Description |
| --- | --- |
| `GET /` | Real-time Web UI console |
| `GET /health` | Liveness, uptime, route list, cache stats, SSE client count |
| `GET /metrics` | Prometheus text exposition metrics |
| `GET /api/config` | Sanitized active configuration (secrets redacted) |
| `GET /api/summary` | Windowed KPIs, latency percentiles, tokens, cache stats, 24-bucket series |
| `GET /api/rules` | Top refused rules with fire/obey/overrule counts and hidden token cost |
| `GET /api/sessions` | Grouped session rollups |
| `GET /api/traces` | Filterable trace list (`route`, `model`, `client`, `session_id`, `only_refused`, `rule`) |
| `GET /api/traces/{id}` | Full trace detail (calls, broken rules, reasons, classifier verdicts, retry output) |
| `GET /api/cache` | Search/inspect persistent `known_cache` entries |
| `DELETE /api/cache/{key}` | Evict one cached rule classification |
| `DELETE /api/cache` | Clear the entire `known_cache` |
| `GET /api/stream` | Server-Sent Events stream of live traces |

## Testing

```bash
python3 -B -m unittest discover -s tests -q
```
