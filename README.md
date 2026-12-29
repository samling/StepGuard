# StepGuard

StepGuard checks a model's proposed tool calls **before your agent runs them**. If a proposed step breaks an instruction in the request, StepGuard shows the model that rule and asks for one replacement step.

StepGuard sits between your agent and any OpenAI-compatible model server. It supports Chat Completions and the Responses API, with or without streaming.

[How it works](#how-stepguard-works) · [Two-tier System-1 gate](#two-tier-checking-system-1-gate-and-system-2-audit) · [Example](#a-tool-call-before-and-after-a-retry) · [Streaming](#how-streaming-works) · [Caching and speed](#caching-and-classifier-setup) · [Quick start](#quick-start) · [Console](#inspect-a-trace) · [Research](#research-and-design-references)

```mermaid
flowchart LR
    A["Agent"] -->|"OpenAI API"| P["StepGuard Proxy (:4010)"]
    P <-->|"Main response & retry"| M["Main Model"]
    P <-->|"Fast pass/route (/v1/systemone)"| S1["System-1 Decision Model (optional)"]
    P <-->|"Detailed audit & rule ingestion"| C["Generative Classifier"]
    P <-->|"Traces & v4 cache"| D[("SQLite WAL")]
    U["Admin Console (:4011)"] <--> D
    B["Browser"] <-->|"Live SSE"| U
```

## Why StepGuard exists

An agent can solve the right task in the wrong way. Your project's `AGENTS.md` file may say, "Use `read` to inspect files." The model may still propose `cat` in a shell. Both calls return the same text, but your agent may allow `read` automatically and prompt for shell approval.

Two problems make this behavior common in long agent sessions:

1. **Tool-choice momentum.** Earlier calls in the transcript act as examples for later turns. If the history fills with `bash` calls, the model often reaches for `bash` again. In one DeepSeek session, StepGuard flagged a batch of four shell searches. DeepSeek switched all four calls to `grep` on retry and kept using `grep` on the next three steps without another reminder.
2. **Rule timing.** A loaded skill may say, "Read the release checklist before you recommend a version." After several tool steps, the model can start an answer and miss that early rule.

StepGuard checks each proposed action at the moment the rule applies: right before your agent receives the tool call or answer. You keep your existing model without retraining it.

> **Keep your tool permissions in place.** A model can repeat a refused call on its retry. If a check or retry fails, StepGuard returns the original proposal so your client never hangs.

## How StepGuard works

StepGuard reads only the instructions, tool list, working directory, and action history already present in the request. It checks proposed steps through a four-stage pipeline.

```mermaid
flowchart TD
    R["Incoming request (instructions, tools, CWD, history)"] --> F["1. Instruction pre-filters"]
    F -->|"No count, tool, or order cues"| SKIP["Skip line (0 LLM calls, 0 cache rows)"]
    F -->|"Candidate line"| K["2. Canonical v4 cache"]
    K -->|"Hit"| READY["Rule metadata ready"]
    K -->|"Miss"| CLS["Classify line with projected tools"]
    CLS --> READY
    READY -->|"Enabled and within budget"| S1["3. Optional System-1 gate (/v1/systemone)"]
    S1 -->|"High-confidence PASS"| OUT["Forward original calls to agent"]
    S1 -->|"Flagged, uncertain, or unavailable"| AUD["4. Generative System-2 audit"]
    READY -->|"Disabled or over budget"| AUD
    AUD -->|"No violation"| OUT
    AUD -->|"Violation found"| RETRY["Ask main model for one replacement"]
    RETRY --> OUT2["Forward replacement on same stream"]
```

### What StepGuard can catch

| Check type | Example instruction | What StepGuard catches |
| --- | --- | --- |
| **Tool preference** | "Use `read` instead of `bash` to inspect files." | A shell command doing work that a dedicated tool handles. |
| **Ordering gate** | "Run the tests before each commit." | A commit call before the action log shows a test run. |
| **Periodic interval** | "Save notes after every 10 tool calls." | A step that passes the call count without calling the required tool. |
| **Skill selection** | "Use the release skill for version changes." | A new task that starts work without loading the matching catalog skill. |
| **Unread guide file** | "Read `references/checklist.md` before you recommend a version." | An answer that starts while the required file stays unread. |

## Two-tier checking (System-1 gate and System-2 audit)

Most agent tool calls follow every instruction. Running a generative LLM audit on every passing step wastes latency and burns tokens. When the classifier shares a server, those audits can also evict the main model's KV cache.

StepGuard supports an optional **two-tier architecture**. It pairs a fast **System-1 decision model** (such as `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` over `/v1/systemone`) with a **System-2 generative classifier**:

- The **System-1 decision model** returns probabilities for binary (`noul`) and categorical (`choice`) questions. A single request can include several questions about the same state.
- The **System-2 generative classifier** handles large requests directly and checks possible violations, uncertain decisions and gate failures. It extracts the violated rule ID, offending call index, quoted `"unless"` exception and retry reason.

```mermaid
flowchart LR
    P["Proposed calls + rules + CWD + history"] -->|"Within budget"| G["System-1 Gate (/v1/systemone)"]
    G -->|"P(violation) <= 0.15 and P(shell_replaceable) <= 0.15"| PASS["Fast PASS (0 generative calls)"]
    G -->|"P > 0.15 or timeout/error"| S2["Generative AUDIT (System-2)"]
    P -->|"Over budget"| S2
    S2 -->|"No violation or written exception"| PASS2["Forward original calls"]
    S2 -->|"Violation (rule ID, call #, reason)"| RETRY["One-shot retry with rule feedback"]
```

### How StepGuard uses System-1 across checks

| Check | `/v1/systemone` question | Fast path (0 generative calls) | Escalation to generative classifier |
| --- | --- | --- | --- |
| **Step `AUDIT`** (`gate_audit`) | `violation` (`noul`) plus `shell_replaceable` (`noul`) when calling a shell tool | Both probabilities `<= audit_pass_max_prob` (default `0.15`) pass immediately | Probability `> 0.15` runs generative `AUDIT` for rule IDs, call indices, and reasons |
| **Open `BEFORE`/`AFTER` orders** (`gate_orders`) | One `noul` per open rule in one request | Rules with probability `<= 0.15` clear immediately | Rules with probability `> 0.15` escalate to generative `BEFORE`/`AFTER` |
| **Unread `LAST` files** (`gate_answers`) | One `noul` per unread file in one request | Files with probability `<= 0.15` clear as not due | Files with probability `> 0.15` escalate to generative `LAST` |
| **Skill routing** (`route_skills`) | One `choice` over catalog skills plus `none` (up to 255 skills) | Winning probability `>= choice_min_prob` (default `0.75`) returns directly | Probability `< 0.75` escalates to generative `PICK_SKILL` |
| **`TIME` gate confirmation** (`classify_time`) | One 4-way `choice` (`before`, `each_time`, `later`, `open`) | Winning probability `>= 0.75` caches and returns directly | Probability `< 0.75` escalates to generative `TIME` |

All System-1 hooks **fail open**: if `/v1/systemone` times out or returns an error, StepGuard automatically escalates to the generative classifier so clients never stall.

### Adaptive routing

With System-1 enabled, StepGuard estimates the input size locally before sending a decision request. The estimate includes the state, question text, criteria and template overhead. Nemotron processes the state for each question, so an audit with a shell question can cost about twice as much as a basic audit.

| Generative calls the gate could save | Default token budget | Example |
| --- | ---: | --- |
| 1 | 2,750 | An audit with or without a shell check, one skill selection, one TIME check or one guide's unread files |
| 2 | 4,125 | An audit and one open order |
| 3 | 5,500 | An audit and two open orders |
| 4 or more | 6,000 | Several independent order checks |

Each extra call adds half of `single_max_tokens` up to `batch_max_tokens`. Above the budget, the route's configured classifier receives the usual check input. StepGuard keeps all selected rules and the existing probability thresholds. Set `adaptive_routing: false` to try every enabled gate regardless of size. The defaults reflect Nemotron and DeepSeek Lite timings on Spark. Tune them for the models and hardware you use. Estimates can differ from server token counts.

Second opinions on extracted cache entries use `batch_max_tokens` per question because they have no generative fallback. Unverified entries stay local to the request.

### Enable a System-1 decision server

Run a single replica of `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` with vLLM (ARM64 and x86-64 images exist). On a single NVIDIA Blackwell GPU, the mixed NVFP4/FP8/BF16 weights load in ~6.7 GiB. Total GPU memory settles near **~8.2 GiB** with 0 GiB KV cache.

```bash
docker run -d \
  --name nemotron-decision-8b \
  --restart unless-stopped \
  --gpus all \
  --shm-size=2g \
  --network host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  vllm/vllm-openai:nemotron-3.5-decision-8b \
  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 \
  --port 8815 \
  --max-model-len 32768 \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.12
```

Then configure `system_one` in `config.yaml` (or pass `SYSTEM_ONE_URL`):

```yaml
system_one:
  url: "http://127.0.0.1:8815"
  model: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
  timeout_s: 5.0
  audit_pass_max_prob: 0.15
  choice_min_prob: 0.75
  gate_audit: true
  gate_orders: true
  gate_answers: true
  route_skills: true
  classify_time: true
  adaptive_routing: true
  single_max_tokens: 2750
  batch_max_tokens: 6000
  shadow_audit_rate: 0.0
```

You can also disable System-1 on a specific route or model with `system_one: false`.

## A tool call before and after a retry

Suppose you ask, **"Inspect `README.md`."** Your agent offers `bash` and `read`. The `review` skill says, "Use `read` instead of `bash` to inspect files."

| Stage | What happens | What the agent sees |
| --- | --- | --- |
| **1. Proposal** | The model proposes `bash({"command":"cat README.md"})`. | StepGuard holds the call. Nothing executes yet. |
| **2. Audit** | System-1 flags the violation (`P > 0.15`) and generative `AUDIT` explains the conflict to the model. | The original HTTP stream stays open. |
| **3. Retry** | The model proposes `read({"path":"README.md"})`. | The agent receives only the `read` call and runs it. |

The console saves each check as a **trace**. In the sample below, **REFUSED (1)** means the first proposal broke one rule. The replacement call appears below the reason.

![Sample trace showing the refused bash call, the rule from the review skill, and the replacement read call.](docs/images/retry.png)

## How streaming works

With `stream: true`, the model sends small Server-Sent Events (SSE) chunks over one connection. A tool name can arrive in one event and its arguments in later events.

StepGuard streams reasoning live while holding tool-call fragments until the full proposal arrives.

```mermaid
sequenceDiagram
    participant A as Agent
    participant S as StepGuard
    participant M as Main Model
    participant S1 as System-1 Gate
    participant C as Generative Classifier
    A->>S: Request with tools (stream: true)
    S->>M: Start response stream
    opt read_ahead is eager (separate classifier)
        S->>C: Classify uncached rules in background
    end
    M-->>S: Reasoning chunks
    S-->>A: Forward reasoning live
    M-->>S: Tool name and argument fragments
    Note over S: Hold complete tool call
    opt read_ahead is deferred (self classifier)
        S->>C: Classify uncached rules now
    end
    alt System-1 gate enabled and within budget
        S->>S1: Fast pass check (state + rules + CWD + calls)
        S1-->>S: P(violation) and P(shell_replaceable)
    end
    alt System-1 high-confidence PASS
        S-->>A: Forward original tool call immediately
    else System-1 flagged, uncertain, unavailable or skipped
        S->>C: Generative AUDIT against rules, CWD, and history
        C-->>S: Return findings (rule IDs, call #, reasons)
        alt No violation
            S-->>A: Forward original tool call
        else Violation found
            S->>M: Retry once with rule and reason
            M-->>S: Replacement reasoning and tool call
            S-->>A: Forward replacement on same stream
        end
    end
    S-->>A: End stream
    S->>S: Save trace to SQLite
```

The agent always sees one response ID. Reasoning from both attempts can appear in that single response.

| Stream content | StepGuard behavior |
| --- | --- |
| **Reasoning** | Forwards chunks live to the client. |
| **Ordinary answer text** | Streams live unless a loaded skill may require an unread file first. |
| **Answer with unread prerequisite** | Holds text until stream end or `hold_max_chars` (default `6000`), then checks whether the file is due. |
| **Replacement tool call** | Forwards the replacement without a second tool check. |
| **Repeated refused call** | Records an override when the retry repeats an identified offender with the same tool and JSON arguments. Object key order and call IDs can change. |

During a pause, StepGuard sends `: keepalive` comments so clients do not time out. Chat Completions ends with `data: [DONE]`. The Responses API uses named events such as `response.completed`.

## Caching and classifier setup

Running a classifier on every rule line would slow down sessions and waste tokens. StepGuard uses three design choices to keep overhead low.

### 1. Canonical shared cache (`v4`)

Single-line classifications (`intervals`, `wanted`, `orders`, and `time`) use a canonical key shared across models, install paths, and trusted sources (`system`, `developer`, `skill`, and `reference`). Raw `user` prompts stay in an isolated trust scope so user text cannot affect cached skill rules.

Instead of hashing the entire tool list, each line hashes only the core file and shell tools plus extra tools mentioned in that line. Adding or removing unrelated MCP tools causes zero misses on existing rules. Whole-guide `first` results key on the extracted guide lines rather than file paths or YAML frontmatter.

| What changes | Line rules (`intervals`, `wanted`, `orders`, `time`) | Whole-guide files (`first`) |
| --- | --- | --- |
| **Model name, route, or classifier model** | **Hit** | **Hit** |
| **Skill install path or catalog vs inline loading** | **Hit** (new source link saved in `known_cache_sources`) | **Hit** |
| **Unrelated MCP or extension tools added/removed** | **Hit** (per-line tool projection excludes them) | **Hit** |
| **YAML frontmatter, headings (`#`), or HTML comments** | **Hit** (stripped before extraction) | **Hit** |
| **Editing one rule line in `SKILL.md`** | **Unchanged lines hit.** Only the edited line misses. | **Miss** (re-scans required files once) |
| **Adding/removing a core file/shell tool (e.g. `grep`)** | **Miss** (core tool projection changes) | **Hit** |

Concurrent requests on one proxy worker share in-flight classifications for identical cacheable lines. Each classifier batch writes its results and source links in one SQLite transaction. When System-1 is enabled, `wanted` and `intervals` use a separate cache scope for that verifier model. The first request can incur extra misses. An unavailable verifier leaves nonempty extractions usable for that request and eligible for verification on the next request.

### 2. Instruction pre-filters

Before calling the classifier, deterministic filters select lines by the cues below. Unusual phrasing can escape these filters.

- **`intervals`** skips lines without both a number and a cadence cue.
- **`wanted`** skips sessions without a shell tool and lines without tool or shell cues.
- **`orders`** skips lines without temporal or gating cues.

Skipped lines resolve immediately to `[]` with zero LLM calls and zero SQLite rows.

### 3. Avoiding GPU contention (`read_ahead` and `orders_passes`)

A dedicated fast classifier (such as `deepseek-v4.1-flash-lite` or a small sidecar on another node) can classify uncached lines while the main model thinks (`eager`). When `classifier_model` is `self` on the same upstream server, background calls compete with live reasoning on the same GPU.

| Mode | `read_ahead` | `orders_passes` | When to use |
| --- | --- | --- | --- |
| **Dedicated classifier on separate server** | `auto` selects `eager` | `auto` selects `2` | Separate classifier model or separate host. |
| **Same-server `self` classifier** | `auto` selects `deferred` | `auto` selects `1` | Main model checks itself with no reasoning stall. |
| **Co-located sidecar on same GPU** | Set `deferred` | Set `1` or `2` | Two local servers sharing one GPU or unified memory bus. |

You can override `read_ahead` (`auto`, `eager`, or `deferred`) and `orders_passes` (`auto`, `1`, or `2`) under `defaults`, a route, or a model override.

Generative `AUDIT` prompts also instruct the classifier to omit passing rules without written exceptions, keeping output short (`verdicts: []` on clean steps) and avoiding `max_tokens: 600` truncation retries.

## Quick start

This example uses Docker Compose with host networking on Linux. It assumes an OpenAI-compatible model server runs at `http://127.0.0.1:8000/v1` and supports tool calls.

If you already run StepGuard, read [Upgrade an existing installation](#upgrade-an-existing-installation) first.

### 1. Configure a local route

A **route** tells StepGuard which server to call. Save this file as `config.yaml` in the repository root.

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

`self` uses the requested model for classification and defaults to deferred read-ahead so reasoning stays smooth. See [config.example.yaml](config.example.yaml) for System-1 decision gates, separate classifier models, credentials, and per-model overrides.

Keep the admin service on a trusted network. Traces store tool arguments, instructions, and answer previews.

### 2. Start both services

The [Compose file](docker-compose.yml) defaults to ARM64. On an x86-64 host, add `STEPGUARD_PLATFORM=linux/amd64` to `.env` first.

```bash
docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:4010/r/local/v1/models
```

Both containers should report `healthy`. The last command lists the models on your upstream server without running inference.

### 3. Connect your agent

Point your agent's OpenAI base URL to `http://127.0.0.1:4010/v1` and keep your normal model ID.

Ask the agent to inspect a file with both `read` and `bash` available. Open [Sessions & Traces](http://127.0.0.1:4011/) to inspect the check. A **PASS** means the model followed every instruction on its first attempt.

<details>
<summary>Try a streaming request with curl</summary>

Replace `YOUR_MODEL_ID` with an ID from `/v1/models`. This request sends two tools and shows the SSE events without running any tool.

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

Inspect `tool_calls` in the `data:` events. Open the console to see whether StepGuard requested a retry.

</details>

## Inspect a trace

The admin console header shows the active SemVer release (for example `v0.3.0`) alongside the live SSE status. The console defaults to **Live** mode, receives new traces over SSE, and polls summary totals every five seconds. You can choose an interval from **Every 2s** to **Every 5m** beside **Auto-refresh**, pause updates, or click **Refresh** at any time.

1. Open the [admin console](http://127.0.0.1:4011/).
2. In **Overview → Top Refusals**, select **By rule and source** or **By skill**.
3. Select a row to filter the matching traces.
4. Select **Inspect**. **Ignored Instructions** lists every missed rule. Compare **Proposed Calls** and **Replacement Calls** to see what changed.

StepGuard formats decoded tool arguments with original line breaks and saves up to 1,500 characters per call. Select **Raw JSON** to view the raw call list.

| Status | Meaning |
| --- | --- |
| **PASS** | The check found no violation. |
| **REFUSED** | StepGuard asked the model to replace a proposed step. |
| **ANSWER HELD** | StepGuard held an answer because a required file stayed unread. |
| **OVERRULED** | The model repeated the refused tool call on its retry. |

### Measuring the gate

The trace breakdown shows each skipped gate under `tier_details.bypassed` with its estimated tokens, limit and number of generative checks. Only actual attempts appear in `tier_details.s1`. A direct generative audit with no other decision calls counts as `s2`.

The dashboard reports **System-1 Fast-Pass** as the share of gated traces that stayed in System-1, recorded zero generative classifier calls, and had no refusal or error. The summary API exposes this as `tiers.s1_fast_pass_rate`. The previous measure remains available as `tiers.s1_only_rate`, which includes rule ingestion and local refusals. Latency percentiles use positive recorded check durations.

For long sessions the combined gate keeps the latest 15 actions, older failures and denials, and earlier actions by tools involved in the open order checks. Generative order checks still receive the full action log.

Set `system_one.shadow_audit_rate` to a fraction such as `0.01` to sample approved tool steps for a second opinion. The default is zero. This sends the audit prompt to the configured generative classifier and consumes extra tokens. A worker runs one background audit at a time and skips samples while busy. It never retries the model or changes the returned action. A restart can cancel an unfinished sample.

After the background task finishes, refresh the trace to see `tier_details.shadow` with the raw verdict outcome, latency and separate usage. The summary groups results under `shadow`. A flagged result indicates disagreement with the raw generative audit. Review the original call before treating it as a missed violation.

### Source attribution and Cache Inspector

Traces record which skill, reference file, system prompt, or user message supplied each rule. In **Cache Inspector**, you can filter shared `v4` cache entries by skill, source type, or check kind.

![Cache Inspector showing skill filtering, hit counts, and cached rule interpretations.](docs/images/cache.png)

- **Shared entries with per-skill visibility:** Identical rules from different skills share one cached result in `known_cache` while recording every linked skill in `known_cache_sources` for filtering and invalidation.
- **Traces only:** Lists skills seen in retained traces that have no cached entries, such as a catalog refusal before the skill loads.
- **Clear skill cache:** Removes every current entry linked to that skill so StepGuard classifies those lines again on next use.
- **Legacy entries:** Older pre-source entries stay hidden under **Current sources** and never affect enforcement. Remove them from **Legacy (inactive)** without removing traces or current entries.

A cache-key version bump (such as `v3` to `v4`) makes older rows unreachable without breaking enforcement. After deploying, clear the cache once through **Clear All Cache** or `DELETE /api/cache`. StepGuard rebuilds cache rows as traffic arrives and keeps all traces and trace labels.

<details>
<summary>Details: cache controls and text normalization</summary>

- **Source cache switches:** Set `cache_line_sources` under `defaults`, a route, or a model override. Pass a boolean, a list of source names, or a map for `system`, `developer`, `user`, `skill`, and `reference`. All five default to enabled. Disabled sources still run and enforce rules on each request, but StepGuard skips reading and writing their cache rows.
- **Noise stripping:** StepGuard strips serialized conversation summaries, `[Assistant tool call]:` and `[Tool result]:` lines, leading YAML frontmatter, and inline skill invocation wrappers before rule extraction. Hermes inline-skill messages split cleanly into skill guides and the trailing user instruction.
- **Working directory grounding:** StepGuard reads trusted working directory lines from leading system or developer messages. It passes that `CWD` to step audits and System-1 gates.
- **Session isolation:** Supply `session_id` to separate task state, overrides, and returned-file tracking across otherwise identical conversations.

</details>

## Deployment options

The proxy listens on port `4010` and the admin console listens on port `4011`. Both services share one SQLite WAL database, so you can restart the console while inference traffic continues.

The default route uses `/v1`. Select a named route with `/r/{route}/v1`. Both paths support `/chat/completions`, `/responses`, and `/models`.

<details>
<summary>Connect LiteLLM</summary>

- **LiteLLM before StepGuard:** Set the model's `api_base` in LiteLLM to `http://127.0.0.1:4010/r/local/v1`. Replace `local` with your route name. Set `general_settings.forward_client_headers_to_llm_api: true` so opt-out headers reach StepGuard.
- **StepGuard before LiteLLM:** Set `upstream_base` in StepGuard to your LiteLLM `/v1` URL.

</details>

<details>
<summary>Run with Python instead of Docker</summary>

Use Python 3.11 or later. Set `storage.db_path` in `config.yaml` to a shared writable path such as `./state.sqlite3`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Start the proxy and admin service in separate terminals from the repository root:

```bash
.venv/bin/stepguard --config config.yaml
.venv/bin/stepguard-admin --config config.yaml
```

For local development, `.venv/bin/stepguard --with-admin --config config.yaml` runs both services in one process.

</details>

<details>
<summary>Run two containers without Compose</summary>

Build the image once, then start both containers on a host that supports host networking:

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

Keep your existing route names, configuration file, and Docker volume to retain traces and cached rules.

1. Set these values in `.env` before stopping the old service:

   ```dotenv
   STEPGUARD_CONFIG=/absolute/path/to/stepguard.yaml
   STEPGUARD_VOLUME=existing_stepguard_data
   STEPGUARD_VOLUME_EXTERNAL=true
   STEPGUARD_REQUIRED_ROUTE=local
   ```

2. Check the mounts with `docker compose config`.
3. Stop the old service while keeping the data volume.
4. Start both services with `docker compose up -d --build --wait`.
5. Check `/r/{route}/v1/models` on port `4010` and send a test request.

StepGuard migrates the SQLite schema automatically at startup. To restart only the console, run `docker compose restart stepguard-admin`.

## Settings and limits

| Question | Answer |
| --- | --- |
| Which requests get a step check? | Enable `step_check`. Supply named tools. Omit `tool_choice` or use `auto`. Request one result (`n=1`). For Responses, send direct history without `previous_response_id` or `conversation`. |
| Can StepGuard remind the model earlier? | `workflow_checks: adaptive` tracks required file reads and adds progress reminders. |
| Can answer checks wait for the full stream? | Set `hold_max_chars: 0`. The classifier still inspects at most the first 6,000 characters. |
| Does a retry affect reported token counts? | With `sum_retry_usage: true`, StepGuard adds discarded attempt usage to the final response usage. Classifier tokens stay separate. |
| What if the classifier rejects JSON schemas? | With `structured: auto`, StepGuard tries `json_schema`, then `json_object`, then plain JSON. |
| Why did a shell search pass? | For rules that prefer a grep tool, StepGuard allows shell commands that run `rg` or `ripgrep`. |
| Can I add a reranker for large catalogs? | Set `reranker.url` to shortlist large skill catalogs or triage uncached lines. |
| Can I add a System-1 decision gate? | Set `system_one.url` to a `/v1/systemone` server such as `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`. Clean steps pass in one forward pass and uncertain or broken steps escalate to the generative classifier. |
| How long does StepGuard keep data? | `trace_retention_days` and `max_traces` cap trace history. StepGuard prunes never-hit cache rows older than `cache_unused_days` (default `1`) and rows unused past `trace_retention_days`. `known_cache_capacity` caps total cached entries. |

### Skip checks for one request

| HTTP header | Effect |
| --- | --- |
| `x-step-check: off` | Skip step and answer checks. Workflow reminders can still run. |
| `x-skill-reminder: off` | Skip both workflow reminders and step checks. |

Both headers also accept `false`. Any gateway before StepGuard must forward these headers. StepGuard removes both headers before calling the upstream model.

## Admin API

The admin API defaults to `http://127.0.0.1:4011`.

```bash
curl -sS 'http://127.0.0.1:4011/api/rules?group_by=skill'
curl -sS 'http://127.0.0.1:4011/api/traces?only_refused=1&limit=10'
curl -N http://127.0.0.1:4011/api/stream
```

<details>
<summary>All endpoints, filters, and exports</summary>

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Open the console. |
| `GET /health` | Check service status, SemVer `version`, uptime, routes, cache stats, and live SSE clients. |
| `GET /metrics` | Read Prometheus metrics. |
| `GET /api/config` | Read active `version` and configuration without secrets, including `system_one`, `reranker`, and route settings. |
| `GET /api/summary` | Read totals, check latencies, token counts, and time-bucket trends. |
| `GET /api/rules` | Group refusals by rule and source, or pass `group_by=skill` or `skill=NAME`. |
| `GET /api/sessions` | List sessions. Filter with `search`, `limit`, and `offset`. |
| `GET /api/traces` | Filter by `route`, `model`, `client`, `session_id`, `only_refused`, `rule`, `skill`, or `source_id`. |
| `GET /api/traces/{id}` | Inspect one trace, including rule sources, classifier usage, and retry calls. |
| `PUT /api/traces/{id}/skill` | Label one legacy trace rule with `{"line":"exact instruction","skill":"review"}`. |
| `GET /api/cache` | Filter entries with `q`, `kind`, `skill`, `source_type`, `non_empty`, or `limit`. |
| `PUT /api/cache/{key}/skill` | Label one legacy cache entry with `{"skill":"review"}`. |
| `DELETE /api/cache/{key}` | Remove one cached result. |
| `DELETE /api/cache/skill?skill=NAME` | Remove all current entries linked to one skill. Keep legacy entries. |
| `DELETE /api/cache/legacy/all` | Remove all inactive legacy cache entries. Keep current entries and traces. |
| `DELETE /api/cache` | Clear the entire cache. |
| `GET /api/export/{dataset}` | Export `traces`, `sessions`, `cache`, `rules`, or `summary` as `csv`, `json`, or `jsonl`. |
| `GET /api/stream` | Stream live trace and cache events over SSE. |

</details>

## Research and design references

StepGuard combines ideas from empirical studies on long-context attention, multi-turn agent reliability, external feedback, and instruction privilege boundaries:

| Study | Core finding | How it informs StepGuard |
| --- | --- | --- |
| **Liu et al. (2024)**, *Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024, [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)) | Models use information best at the start or end of a prompt and miss details buried in the middle. | StepGuard surfaces the exact violated rule right at the end of the context, when the model proposes a call or answer. |
| **Laban et al. (2025)**, *LLMs Get Lost in Multi-Turn Conversation* ([arXiv:2505.06120](https://arxiv.org/abs/2505.06120)) | Models drop ~39% in multi-turn conversations and struggle to recover after taking an early wrong turn. | Intercepting bad tool choices before execution prevents wrong examples from entering history and setting bad momentum. |
| **Yao et al. (2024)**, *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains* ([arXiv:2406.12045](https://arxiv.org/abs/2406.12045)) | Frontier tool-use agents frequently break explicit written policies and show low consistency across repeated trials. | Runtime checking catches policy drift on every step without retraining the agent model. |
| **Huang et al. (2024)**, *Large Language Models Cannot Self-Correct Reasoning Yet* (ICLR 2024, [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)) | Unaided intrinsic self-correction fails without external feedback and can turn right answers into wrong ones. | StepGuard never asks for generic self-critique. It triggers a retry only with an external rule match and concrete reason. |
| **Shinn et al. (2023)**, *Reflexion: Language Agents with Verbal Reinforcement Learning* (NeurIPS 2023, [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)) | Targeted verbal feedback on a failed action improves the next attempt without weight updates. | StepGuard feeds the broken instruction and reason back as tool feedback so the model corrects the step in context. |
| **Wallace et al. (2024)**, *The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions* ([arXiv:2404.13208](https://arxiv.org/abs/2404.13208)) | Treating system prompts, user text, and tool output equally enables prompt injection. | StepGuard never promotes arbitrary tool output into rules, isolates `user` cache keys from trusted sources, and marks transcript blocks as data. |

## Run the tests

Run the unit and end-to-end test suite from the repository root:

```bash
.venv/bin/python -B -m unittest discover -s tests -q
```

## Offline evaluation

Run a reproducible synthetic workload with in-memory SQLite and mocked model calls. It measures local processing, transaction counts and concurrent classification reuse.

```bash
.venv/bin/python -B -m benchmarks.replay --repeats 20
```

To analyze a trace export, save the JSON from `/api/export/traces.json` privately and pass its path to the same command. The report groups check latency by route, tool set, audit path, System-1 input size and cache status. It uses estimated size when the server supplied no token count and reports bypasses by hook. Exports contain sensitive session data. Keep them outside the repository.

```bash
.venv/bin/python -B -m benchmarks.replay --traces /private/traces.json --labels /private/labels.json
```

The optional labels file maps trace IDs to manual audit judgments, for example `{"123": true, "124": false}`. Use `true` when the original proposal violated an audited instruction. Review both approved and escalated steps. Omit uncertain cases. The report compares candidate thresholds against the recorded violation and shell probabilities, using the larger score. It excludes errors and unscored traces. Scores are rounded in telemetry. The sweep leaves the configured threshold unchanged.
