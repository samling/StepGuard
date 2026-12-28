# StepGuard

StepGuard checks a model’s proposed tool calls **before your agent can execute them**. If the model ignores an instruction, StepGuard shows it the rule and asks it to try again.

StepGuard runs between your agent and an OpenAI-compatible model server. It supports Chat Completions and Responses, with or without streaming.

[See an example](#a-tool-call-before-and-after-a-retry) · [Follow the stream](#how-streaming-works) · [Start StepGuard](#quick-start) · [Inspect a trace](#inspect-a-trace) · [Admin API](#admin-api)

## Motivation

A model can complete the right task in the wrong way. Your project’s `AGENTS.md` file may say, “Use `read` to inspect files.” The model may still choose `cat` in a shell. Both tools can return the same text, but your agent may require permission for one and allow the other automatically.

We saw what looked like **momentum** in one DeepSeek session. The model kept proposing shell commands for searches. When StepGuard flagged a batch of four shell searches, DeepSeek switched all four to the dedicated `grep` tool on retry. It then used that tool in each of the next three steps without another reminder.

One possible explanation is that earlier calls serve as examples. If your agent sends back a history full of `bash` calls, the model may reach for `bash` again. When a retry succeeds, the agent records the corrected call, giving the model a different example to follow.

Timing also matters for **skills**, sets of instructions for specific tasks. Consider a skill that says, “Read the release checklist before you recommend a version.” The model may load the skill, inspect several files, and then recommend a version without reading the checklist. A reminder at the start of the task can be easy to miss by the time the rule applies.

StepGuard checks the proposed action when the rule matters: just before the agent receives the call or answer. It uses the instructions and tool history in the request. Your agent must include the relevant instructions, such as the contents of `AGENTS.md`. You can keep the model you already use without retraining it.

**Keep your tool permissions in place.** The model can repeat a refused call. If a check or retry fails, StepGuard can also return the original proposal.

## A tool call before and after a retry

Suppose you ask, **“Inspect `README.md`.”** Your agent offers both `bash` and `read`. The `review` skill says, “Use read instead of bash to inspect files.”

| What happens | What the agent receives |
| --- | --- |
| The model proposes `bash({"command":"cat README.md"})`. | StepGuard holds the call. The agent has no command to run yet. |
| StepGuard identifies the rule and tells the model why the call conflicts with it. | The same request stays open. |
| The model proposes `read({"path":"README.md"})` on its retry. | The agent receives only the `read` call and can execute it. |

The console records the check as a **trace**. In this example, **REFUSED (1)** means the model ignored one instruction in its first proposal. The replacement appears below the reason.

![Sample trace showing the refused bash call, the rule from the review skill, and the replacement read call.](docs/images/retry.png)

### Other checks

| Instruction in the request | What StepGuard can catch |
| --- | --- |
| “Use the release skill for version changes.” | The model starts work without loading a matching skill from the available skills. |
| “Run the tests before you commit.” | The model proposes a commit before the tool history shows a test run. |
| “Read `references/checklist.md` before you recommend a version.” | The model starts an answer while the required file still appears unread. |

## How streaming works

With `stream: true`, the server uses **Server-Sent Events (SSE)** to send small messages over one HTTP connection. A tool name can arrive in one event and its arguments in several more.

StepGuard collects the parts of the tool call before it decides what to send. It uses a **classifier** to interpret the instructions and the proposed action. The same model can serve both roles.

```mermaid
sequenceDiagram
    participant A as Agent
    participant S as StepGuard
    participant M as Model
    participant C as Classifier
    A->>S: Request with tools<br/>stream: true
    S->>M: Start the response
    S->>C: Interpret uncached rules
    M-->>S: Reasoning, if present
    S-->>A: Forward reasoning
    M-->>S: Tool name and<br/>argument fragments
    Note over S: Hold the tool call
    C-->>S: Rules for this request
    S->>C: Check the complete proposal
    C-->>S: Return findings
    alt StepGuard finds no violation
        S-->>A: Original tool call
    else StepGuard finds a violation
        S->>M: Retry with rule and reason
        M-->>S: Replacement tool call
        S-->>A: Replacement on<br/>the same stream
    end
    S-->>A: End the response
    S->>S: Save the trace
```

The diagram shows a successful tool call or retry. The agent sees one response ID. Reasoning from both attempts can appear in that response.

| What arrives from the model | What StepGuard does |
| --- | --- |
| Ordinary answer text | StepGuard streams the text unless a skill may require a file first. |
| An answer with a possible missing prerequisite | StepGuard holds the text until the answer ends or reaches `hold_max_chars` (default: 6,000). It then checks whether the file is due. |
| A replacement tool call | StepGuard forwards the replacement without another tool check. If the model repeats a refused tool choice, StepGuard can remember that override for the task. |
| An answer instead of a replacement call | StepGuard can still check whether a skill requires an unread file before the answer. |

During a pause, StepGuard can send `: keepalive` comments. Chat Completions ends a successful stream with `data: [DONE]`. The Responses API uses named events such as `response.completed`.

**The console uses a separate SSE connection.** Its Live Stream shows traces and cache changes. It does not replay the model’s text as the model writes it.

## Quick start

This example uses Docker Compose with host networking on Linux. It assumes you already run an OpenAI-compatible model server at `http://127.0.0.1:8000/v1`. The model must support tool calls and Chat Completions for this example.

If you already run StepGuard, see [Upgrade an existing installation](#upgrade-an-existing-installation) first.

### 1. Configure a local route

A **route** tells StepGuard which server to contact. For a new installation, save this example as `config.yaml` in the repository root.

```yaml
admin:
  host: "127.0.0.1"

default_route: local
routes:
  local:
    upstream_base: "http://127.0.0.1:8000/v1"
    classifier_model: "self"
    step_check: true
```

`self` uses the model from the request for classification. The example assumes the server accepts a placeholder API key. For other servers, see [config.example.yaml](config.example.yaml) for credentials, separate classifier models, and settings for individual models.

Keep the admin service on a trusted network. Traces can contain tool arguments, instructions, and answer text. The full example configuration listens on all interfaces for admin requests.

### 2. Start both services

The [Compose file](docker-compose.yml) defaults to ARM64. On an x86-64 host, set `STEPGUARD_PLATFORM=linux/amd64` in `.env` first.

```bash
docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:4010/r/local/v1/models
```

Both services should report `healthy`. The last command should return the models that your server offers. It checks the route without asking the model to generate a response.

### 3. Connect your agent

Set the agent’s OpenAI base URL to `http://127.0.0.1:4010/v1`. Keep the model ID that your server provides.

Ask the agent to inspect a file with both `read` and `bash` available. Open [Sessions & Traces](http://127.0.0.1:4011/) in the console. A **PASS** is a valid result if the model follows the instruction on its first attempt.

<details>
<summary>Try a streaming request with curl instead of an agent</summary>

Replace `YOUR_MODEL_ID` with an ID from the model list. This request describes two tools. `curl` shows the events without executing either tool.

```bash
curl -N http://127.0.0.1:4010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "YOUR_MODEL_ID",
    "stream": true,
    "messages": [
      {"role": "system", "content": "Use read instead of bash to inspect files."},
      {"role": "user", "content": "Inspect README.md."}
    ],
    "tools": [
      {"type": "function", "function": {
        "name": "read", "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
      }},
      {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
      }}
    ]
  }'
```

Look for `tool_calls` in the `data:` events. The console shows whether StepGuard requested a retry. This example places the rule in the system message, so the trace shows **System** as its source.

</details>

## Inspect a trace

The console defaults to **Live**. It updates on new events and checks for changes every five seconds. For a steadier view, choose an interval from **Every 2s** to **Every 5m** beside **Auto-refresh**. The browser remembers the interval. Click **Auto-refresh** to pause or resume updates. Use **Refresh** at any time for an immediate update.

1. Open the [admin console](http://127.0.0.1:4011/).
2. In **Overview → Top Refusals**, choose **By rule and source** or **By skill**. The **Skill** column names the skill that supplied each rule.
3. Select a row to see the matching traces.
4. Select **Inspect**. **Ignored Instructions** lists the rules the model missed in its original proposal. Compare that proposal with the replacement to see what changed.

**Proposed Calls** and **Replacement Calls** show each tool’s arguments with the original line breaks and indentation. Select **Raw JSON** to see the stored call list. StepGuard saves up to 1,500 characters of arguments per call.

| Status | Meaning |
| --- | --- |
| **PASS** | The check found no violation. |
| **REFUSED** | StepGuard asked the model to replace a proposed step. |
| **ANSWER HELD** | StepGuard asked the model to address a missing prerequisite before answering. |
| **OVERRULED** | The model repeated a refused tool choice on its retry. |

The skill view counts each refused trace once per affected skill. If the model overrides any rule from that skill, the trace counts as an override for the skill.

### Identify the skill behind an instruction

Look for **Skill:** beside the instruction in **Sessions & Traces** or **Cache Inspector**. StepGuard records the name from a recognized skill load, a reference file, or a leading `<skill>` or `<skill_content>` block. A skill catalog alone does not tell StepGuard which skill supplied a particular instruction.

**Legacy · Unknown source** on a trace means StepGuard recorded that event before it tracked sources. If you know the skill, select **Assign skill** beside that instruction. Enter the skill name. Select **Save**. Use **Edit skill** to change or remove the label.

- A trace label applies to one instruction in one trace. It appears in **Top Refusals** and trace exports.
- A cache label lets you find one inactive legacy entry by skill.
- Manual labels never change enforcement or assign a skill to other records with identical text.

**How much did the check cost?** The trace shows classifier calls and tokens by source. **Shared** covers checks across sources, such as the review of the complete proposal. Hidden retry tokens come from the discarded attempt. Use **Overview** for totals because several rules can share a trace or classifier call.

### Why the same instruction can appear twice

The `docs` and `review` skills below contain the same instruction. StepGuard stores a separate result for each skill. In this sample, it reused the `docs` result three times and the `review` result seven times.

![Cache Inspector with separate docs and review entries for the same instruction, with three and seven hits respectively.](docs/images/cache.png)

In **Cache Inspector**, the **Skill** column shows which skill supplied each instruction. Identical instructions from different skills appear as separate rows with separate hit counts. Select a skill to see its guide and reference files. Clear **Non-empty rules only** to include lines where the classifier found no rule. Hover over a version to see its full identifier. A dash under **Last used** means the cache entry has no hits.

**Traces only** lists skills that appear in retained traces but have no cached entries. For example, StepGuard can request a skill from the catalog before the model loads the guide. Select the skill to inspect its latest trace.

### When to clear a cached result

If StepGuard misreads an instruction, select **Invalidate** on that row. If the problem affects several instructions in a skill, select its name under **Cached skills** and choose **Clear skill cache**. The count includes all versions and references, even those outside the current filters. StepGuard classifies each instruction again on next use. Editing the guide already gives it a new cache key.

**Clear skill cache** appears only for skills with current entries. A catalog request, a trace or a manual label alone gives StepGuard nothing to refresh.

**Current sources** hides legacy entries by default. StepGuard never uses legacy results for checks or reclassifies them in place. If the instruction appears again, StepGuard uses its source to look up or create a separate result. To free space, select **Legacy (inactive)** and **All skills**, then **Remove all legacy entries**. This optional cleanup removes legacy cache labels too. It keeps current entries, traces and trace labels.

A cache-key version change makes older entries unreachable without affecting enforcement. After deployment, clear the cache once through **Clear cache** or `DELETE /api/cache` to remove them; checks rebuild as traffic arrives, and traces and trace labels are preserved.

<details>
<summary>What makes a cache entry distinct?</summary>

StepGuard checks only instructions in the current request. The cache saves the classifier’s interpretation of those instructions across requests and restarts.

| Source | What identifies it |
| --- | --- |
| System or developer | The role and message content |
| Skill | The skill name, instruction role, location when available, and guide content for whole-guide results |
| Reference file | The parent skill, file path, and file content for whole-guide results |
| User | The user role and message content |

Single-line rule questions (`intervals`, `wanted`, `orders`, and `time`) use the source identity, the tool list, and the line text. Unchanged lines keep their cached result when an unrelated part of a guide, prompt, or session changes. Changing the line text or the tool list creates a new entry. Whole-guide `first` results and trace source IDs still use the source content version.

Set `cache_line_sources` under `defaults`, a route, or a model override to control line caching for each source. The value can be a map of booleans for `system`, `developer`, `user`, `skill`, and `reference`, a list of enabled source names, or a boolean for all sources. The default enables all five. A disabled source is still classified and enforced on each request, but StepGuard does not read or write its cache rows.

StepGuard removes serialized conversation summaries, `[Assistant tool call]:` and `[Tool result]:` lines, leading YAML frontmatter, and the inline skill invocation wrapper from rule extraction. Hermes inline-skill messages are split into skill guides and the trailing user instruction; bundle messages keep each skill's name.

Supply a session ID to keep task state, overrides, and returned-file tracking separate between otherwise identical conversations. A guide that a user includes directly retains the user’s authority.

</details>

## Deployment options

The proxy handles model requests on port `4010`. The admin service reads traces and manages the cache on port `4011`. They share a SQLite database, so you can restart the console while the proxy continues to serve requests.

```mermaid
flowchart LR
    A[Agent] -->|Direct| P[StepGuard proxy :4010]
    A -->|Optional| G[LiteLLM]
    G --> P
    P <--> M[Model server]
    P <-->|Traces and rules| D[(SQLite)]
    U[Admin service :4011] <--> D
    B[Browser] <-->|Live events| U
```

The default route uses `/v1`. To select a route by name, use `/r/{route}/v1`. Both support `/chat/completions`, `/responses`, and `/models`.

<details>
<summary>Connect LiteLLM</summary>

- **LiteLLM before StepGuard:** Set the model’s `api_base` in LiteLLM to `http://127.0.0.1:4010/r/local/v1`. Replace `local` with your route name. Set `general_settings.forward_client_headers_to_llm_api: true` to forward the opt-out headers. This setup needs no custom Python callbacks.
- **StepGuard before LiteLLM:** Set `upstream_base` in StepGuard to the `/v1` URL of your LiteLLM server.

</details>

<details>
<summary>Run the services with Python instead of Docker</summary>

Use Python 3.11 or later. Set `storage.db_path` in `config.yaml` to a file that both services can write, such as `./state.sqlite3`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Start the proxy and admin service in separate terminals from the same directory.

```bash
.venv/bin/stepguard --config config.yaml
```

```bash
.venv/bin/stepguard-admin --config config.yaml
```

For development, `.venv/bin/stepguard --with-admin --config config.yaml` runs both services in one process.

</details>

<details>
<summary>Run two containers without Compose</summary>

Build the image once. Start the two containers in separate terminals on a host that supports Docker host networking.

```bash
docker build -t stepguard:local .
docker run --rm --network host \
  -v "$PWD/config.yaml:/app/config.yaml:ro" \
  -v stepguard_data:/var/lib/stepguard \
  stepguard:local --config /app/config.yaml
```

```bash
docker run --rm --network host --entrypoint stepguard-admin \
  -v "$PWD/config.yaml:/app/config.yaml:ro" \
  -v stepguard_data:/var/lib/stepguard \
  stepguard:local --config /app/config.yaml
```

</details>

### Upgrade an existing installation

Keep the route names that your clients use. Reuse the original configuration and data volume to retain traces and cached rules.

1. Identify the current configuration file, Docker volume, and route name.
2. Set these values in the repository’s `.env` file before you stop the old service. Replace the example values below.

   ```dotenv
   STEPGUARD_CONFIG=/absolute/path/to/stepguard.yaml
   STEPGUARD_VOLUME=existing_stepguard_data
   STEPGUARD_VOLUME_EXTERNAL=true
   STEPGUARD_REQUIRED_ROUTE=local
   ```

3. Check the mounts with `docker compose config`. The external volume must already exist. The proxy health check fails if the required route is missing.
4. Stop the old service to free its ports. Keep the data volume.
5. Start both services with `docker compose up -d --build --wait`.
6. Check `/r/{route}/v1/models` on port `4010`. Send a test request through your usual client or gateway.

StepGuard updates the database schema at startup. It labels older entries without source information **Legacy**.

**You don’t need to clear or rebuild the cache.** StepGuard skips legacy entries and caches new results as it checks incoming requests. It does not replay old traces. When the cache reaches capacity, new entries replace the least recently used ones.

To restart only the console, run `docker compose restart stepguard-admin`.

## Settings and limits

| Question | Answer |
| --- | --- |
| Which requests qualify for a step check? | Enable `step_check`. Supply named tools. Omit `tool_choice` or use `auto`. Request one result. For Responses, send the history directly without `previous_response_id` or `conversation`. |
| Can StepGuard remind the model earlier? | `workflow_checks: adaptive` lets StepGuard track required file reads and add progress reminders. |
| Can the answer check wait for the full stream? | Set `hold_max_chars: 0`. The classifier still examines at most the first 6,000 characters of the answer. |
| Does a retry affect token counts? | With `sum_retry_usage: true`, StepGuard adds usage from discarded attempts when the server supplies usage data. It tracks classifier tokens separately. |
| What if the classifier rejects a JSON schema? | With `structured: auto`, StepGuard tries `json_object` next. It can then request JSON without a format setting. |
| Why did a shell search pass? | For rules that prefer a grep tool, StepGuard allows shell searches with `rg` or `ripgrep`. |
| Can I reduce the number of rules the classifier reads? | An optional reranker scores skills and lines for relevance. Set `reranker.url` to enable it. |
| How long does StepGuard keep data? | `trace_retention_days` and `max_traces` limit trace history. Never-hit cache entries older than `cache_unused_days` (default: 1) are pruned with trace pruning. Entries unused for longer than `trace_retention_days` are also pruned. `known_cache_capacity` limits the number of cached results. |

### Skip checks for one request

| HTTP header | Effect |
| --- | --- |
| `x-step-check: off` | Skip step and answer checks. Workflow reminders can still run. |
| `x-skill-reminder: off` | Skip both workflow reminders and step checks. |

Both headers also accept `false`. Any gateway before StepGuard must forward these headers. StepGuard omits them from requests to the model server.

## Admin API

The default local URL is `http://127.0.0.1:4011`. These examples show refusals by skill, the ten latest refused traces, and a live stream of new events.

```bash
curl -sS 'http://127.0.0.1:4011/api/rules?group_by=skill'
curl -sS 'http://127.0.0.1:4011/api/traces?only_refused=1&limit=10'
curl -N http://127.0.0.1:4011/api/stream
```

<details>
<summary>Endpoints, filters, and exports</summary>

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Open the console. |
| `GET /health` | Check uptime, routes, cache statistics, and live connections. |
| `GET /metrics` | Read Prometheus metrics. |
| `GET /api/config` | Read the active configuration without secrets. |
| `GET /api/summary` | Review totals, response times, token counts, and trends. |
| `GET /api/rules` | Group refusals by rule and source, or use `group_by=skill`. Use `skill=NAME` for one skill. |
| `GET /api/sessions` | List sessions. Use `search` to filter the results. |
| `GET /api/traces` | Filter by `route`, `model`, `client`, `session_id`, `only_refused`, `rule`, `skill`, or `source_id`. |
| `GET /api/traces/{id}` | Inspect the proposal, rule sources, classifier results, and retry. |
| `PUT /api/traces/{id}/skill` | Label one legacy instruction with `{"line":"exact instruction","skill":"review"}`. Use an empty skill name to remove the label. |
| `GET /api/cache` | Filter entries with `q`, `kind`, `skill`, `source_type`, `non_empty`, or `limit`. Use `source_type=current` to exclude legacy entries or `source_type=legacy` to see only those entries. |
| `PUT /api/cache/{key}/skill` | Label one legacy cache entry with `{"skill":"review"}`. Use an empty skill name to remove the label. |
| `DELETE /api/cache/{key}` | Remove one cached result. |
| `DELETE /api/cache/skill?skill=NAME` | Remove all versions and references for one skill. Keep legacy entries. |
| `DELETE /api/cache/legacy/all` | Remove all inactive legacy cache entries and their cache labels. Keep current entries and trace history. |
| `DELETE /api/cache` | Clear the entire cache. |
| `GET /api/export/{dataset}` | Export `traces`, `sessions`, `cache`, `rules`, or `summary`. Choose `format=csv`, `format=json`, or `format=jsonl`. |
| `GET /api/stream` | Receive new trace and cache events over SSE. |

Sessions and traces accept `limit` and `offset`. Both return `total` and `has_more`. Exports also accept file extensions, such as `/api/export/traces.csv`, and the paths `/api/traces/export` and `/api/sessions/export`.

For each refusal group, `source_classifier_calls` and `source_classifier_tokens` count only work for that source. `classifier_tokens`, `hidden_tokens`, and check time cover the entire matching trace.

</details>

## Run the tests

Run this command from the repository root after you install StepGuard in `.venv`.

```bash
.venv/bin/python -B -m unittest discover -s tests -q
```
