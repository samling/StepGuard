# StepGuard

StepGuard is a standalone proxy that checks tool calls and answers for any OpenAI-compatible LLM. It supports the Chat Completions and Responses APIs. It includes a SQLite WAL store for traces and cached rules, a Prometheus metrics endpoint, and a live Web UI.

## Why StepGuard Exists

Tool-using models often ignore rules that already appear in their system prompt, developer prompt, or loaded skills. They run shell commands instead of dedicated file tools, skip required guide files, or miss prerequisite steps.

StepGuard sits on the inference path and checks each proposed tool call before the client executes it. It also holds an answer when a loaded skill requires an unread file first. When a step breaks a rule, StepGuard refuses it with the rule and reason, and gives the model one retry.

StepGuard acts only at inference time. It requires no weight updates, no fine-tuning, and no changes to your agent client.

## Deployment Topologies

StepGuard runs in front of any OpenAI-compatible model server or proxy (such as vLLM, SGLang, llama.cpp, OpenAI, OpenRouter, or LiteLLM). It can also sit between a gateway proxy and its upstream model engines.

```text
Direct in front of a model server or proxy:
Client ──▶ StepGuard (:4010 /v1 or /r/{route}/v1) ──▶ vLLM / OpenAI / Proxy

Behind a gateway or router (such as LiteLLM):
Client ──▶ Gateway (:4000) ──▶ StepGuard (:4010 /r/{route}/v1) ──▶ Model Engine
                                   │
                                   ├── Admin & Web UI (:4011 /)
                                   ├── Live SSE Stream (:4011 /api/stream)
                                   ├── Prometheus Metrics (:4011 /metrics)
                                   └── SQLite WAL (/var/lib/stepguard/state.sqlite3)
```

- **Named routes:** `/r/{route}/v1/chat/completions`, `/r/{route}/v1/responses`, and `/r/{route}/v1/models`.
- **Default route:** `/v1/chat/completions`, `/v1/responses`, and `/v1/models`. StepGuard selects `default_route`, or the only configured route when one route exists.

### LiteLLM Setup Notes

When you place StepGuard behind LiteLLM, keep LiteLLM stock with no custom Python callbacks. Set `general_settings.forward_client_headers_to_llm_api: true` in LiteLLM's `config.yaml` so per-request opt-out headers reach StepGuard. Point each checked model `api_base` URL to `http://127.0.0.1:4010/r/<route>/v1`.

You can also place StepGuard in front of LiteLLM by pointing clients at StepGuard and setting a route `upstream_base` to LiteLLM's `/v1` endpoint.

## Key Features

- **Step and Answer Checks (`step_check`):** StepGuard checks proposed tool calls and premature answers against instructions in the request. It reads system prompts, developer prompts, loaded skills, and user messages. When a step breaks a rule, StepGuard refuses it with specific reasons and gives the model one retry. StepGuard also remembers explicit per-task overrides (`OVERRULED`).
- **Workflow Reminders (`workflow_checks`):** StepGuard tracks required file reads from loaded skills and adaptive progress checkpoints. When paired with `step_check`, it runs in `guide_only` and `tail_only` mode so earlier conversation turns stay unchanged.
- **Three-Tier Classifier Fallback:** StepGuard downgrades structured output from `json_schema` to `json_object` and then to plain JSON per `(classifier_base, classifier_model)` when an upstream server does not support strict schemas.
- **Retry Token Accounting:** With `sum_retry_usage: true`, StepGuard adds discarded attempt tokens to the response `usage` object. It tracks `hidden_retry_tokens` and classifier token counts separately in traces and metrics.
- **SQLite WAL Storage:** A single SQLite file (`/var/lib/stepguard/state.sqlite3`) stores both the LRU `known_cache` and indexed `traces`. StepGuard keeps cached rule classifications across restarts and prunes old traces by `trace_retention_days` and `max_traces`.
- **Built-in Web UI (`:4011`):** StepGuard serves a zero-build dark console directly from port `4011`. The console includes an Overview dashboard with KPIs, SVG charts, and a Top Refused Rules table. It also includes a live SSE stream, a Sessions and Traces explorer with a detail drawer, and a Cache Inspector for per-key invalidation.
- **Optional CPU Reranker:** The reranker is off by default (`reranker.url: ""`). Set `RERANKER_URL` to enable cross-encoder skill shortlisting and rule triage.

## Per-Request Opt-Out Headers

Clients can bypass checks on any request. Any intermediate proxy must forward these headers to StepGuard:

- `x-step-check: off` (or `false`): skips `step_check` checks.
- `x-skill-reminder: off` (or `false`): skips both workflow reminders and `step_check`.

StepGuard removes internal opt-out headers before sending requests upstream.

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
- Web UI and Admin API: `http://0.0.0.0:4011`
- Prometheus metrics: `http://0.0.0.0:4011/metrics`

## Admin HTTP API (`:4011`)

| Endpoint | Description |
| --- | --- |
| `GET /` | Live Web UI console |
| `GET /health` | Liveness, uptime, route list, cache stats, and SSE client count |
| `GET /metrics` | Prometheus text exposition metrics |
| `GET /api/config` | Sanitized active configuration with secrets removed |
| `GET /api/summary` | Windowed KPIs, latency percentiles, tokens, cache stats, and 24-bucket series |
| `GET /api/rules` | Top refused rules with fire, obey, and overrule counts plus hidden token cost |
| `GET /api/sessions` | Grouped session rollups |
| `GET /api/traces` | Filterable trace list (`route`, `model`, `client`, `session_id`, `only_refused`, `rule`) |
| `GET /api/traces/{id}` | Full trace detail (calls, broken rules, reasons, classifier verdicts, and retry output) |
| `GET /api/cache` | Search and inspect persistent `known_cache` entries |
| `DELETE /api/cache/{key}` | Remove one cached rule classification |
| `DELETE /api/cache` | Clear the entire `known_cache` |
| `GET /api/stream` | Server-Sent Events stream of live traces |

## Testing

```bash
python3 -B -m unittest discover -s tests -q
```
