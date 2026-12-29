"""Request-local workflow guidance. The caller retains ownership of all tool execution."""

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from html import unescape

from . import instruction_adherence as ia
from .workflow_checks import (
    RuleCache,
    Tracker,
    incomplete,
    is_observation,
    lens_result,
    tool_action,
)

MARK = "[Workflow guidance] "
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,127}")
CATALOG = re.compile(r"<(available_skills|litellm_skills)>(.*?)</\1>", re.DOTALL)
URI_CATALOG = re.compile(r"<skills>(.*?)</skills>", re.DOTALL)
URI_SKILL = re.compile(r"^[ \t]*-[ \t]+([A-Za-z0-9_][A-Za-z0-9_.-]{0,127}):[ \t]+(.+)$", re.MULTILINE)
BULLET = re.compile(r"^[ \t]*[-*][ \t].*$", re.MULTILINE)
BLOCK = re.compile(r"<skill\b([^>]*)>(.*?)</skill>", re.DOTALL)
INLINE = re.compile(
    r"""\s*<(?P<tag>skill|skill_content)\b[^>]*?\sname=["'](?P<name>[^"']+)["'][^>]*>"""
    r"""(?P<body>.*?)</(?P=tag)>""", re.DOTALL,
)
CONTINUE = re.compile(
    r"(?:yes(?:,? please)?|please do|go ahead|continue|keep going|proceed|yes,? go ahead)[.! ]*",
    re.IGNORECASE,
)
DENIED = re.compile(
    r"^(?:\[pi-permission-system\] The user denied|permission denied|access denied|forbidden|"
    r"operation not permitted|approval (?:denied|rejected)|tool (?:blocked|denied))\b",
    re.IGNORECASE,
)
ERROR = re.compile(r"^(?:error\b|not found\b|failed\b|no such (?:file|skill)\b)", re.IGNORECASE)
FOLLOW = (
    "Follow the applicable loaded workflow. Check the last results against its required steps, "
    "branches, verification and stop conditions. Do the next unmet step with its specified tool, "
    "waiting for prerequisites. If complete, give the requested output now in the required format. "
    "Skip extra exploration. Respect user limits and approvals."
)
# Recognize loader protocols, never individual skill names.
READERS = {"read", "read_file", "read_text_file"}
VIEWERS = {"skill", "skill_view", "view_skill", "load_skill", "skills_view"}
MEDIA_TYPES = frozenset({"image", "image_url", "input_image", "audio", "input_audio", "file", "input_file"})
SECRET = os.urandom(16)


def has_media(content):
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in MEDIA_TYPES for part in content
    )


def _string_schema(prop):
    if not isinstance(prop, dict):
        return False
    if prop.get("type") == "string":
        return True
    return any(
        isinstance(branch, dict) and branch.get("type") == "string"
        for branch in (prop.get("anyOf") or prop.get("oneOf") or ())
    )


def digest(*items):
    serialized = json.dumps(items, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.blake2s(serialized.encode(), key=SECRET, digest_size=12).hexdigest()


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def remember(store, key, value, most=2048):
    store[key] = value
    store.move_to_end(key)
    while len(store) > most:
        store.popitem(last=False)


def locations(text):
    """Only trust addresses in a leading catalog. Do not read these paths on the proxy."""
    for catalog in CATALOG.finditer(text):
        for block in BLOCK.finditer(catalog[2]):
            name = re.search(r"<name>\s*([^<]+?)\s*</name>", block[2])
            if not name:
                name = re.search(r"""\bname=["']([^"']+)["']""", block[1])
            path = re.search(r"<location>\s*([^<]+?)\s*</location>", block[2])
            if not path:
                path = re.search(r"""\b(?:location|path)=["']([^"']+)["']""", block[1])
            if name and path:
                value = unescape(path[1])
                if re.fullmatch(r"[\w./~ @+():-]{1,768}/SKILL\.md", value) and ".." not in value.split("/"):
                    yield name[1], value


def skill_catalog(sources, extract):
    """Bind each description, location and message role to the same leading source."""
    skills, paths, roles = {}, {}, {}
    uri_guides = set()
    for role, text in sources:
        local = dict(locations(text))
        for name, desc in extract(text).items():
            if NAME.fullmatch(name) and name not in skills:
                skills[name], roles[name] = desc, role
                if name in local:
                    paths[name] = local[name]
        if "skill://<name>" in text:
            for catalog in URI_CATALOG.finditer(text):
                for name, desc in URI_SKILL.findall(catalog[1]):
                    if name in skills:
                        continue
                    skills[name], roles[name] = desc.strip(), role
                    paths[name] = "skill://" + name
                    if "append /<path>" in text:
                        uri_guides.add(name)
    return skills, paths, uri_guides, roles


def intent_required(fn):
    params = fn.get("parameters") or {}
    prop = (params.get("properties") or {}).get("i") or {}
    return (
        "i" in (params.get("required") or [])
        and _string_schema(prop)
        and "intent" in prop.get("description", "").lower()
        and not any(k in prop for k in ("enum", "const"))
    )


def loaders(tools, skills, paths, intents):
    """Bind only arguments supported by the caller's loader schema."""
    bindings = {}
    for fn in tools:
        name = fn["name"]
        kind = name.lower().split("__")[-1]
        if kind not in VIEWERS | READERS:
            continue
        params = fn.get("parameters") or {}
        props, required = params.get("properties") or {}, params.get("required") or []
        keys = (
            ("path", "file_path", "filePath", "filename")
            if kind in READERS
            else ("name", "skill", "skill_name", "id", *required)
        )
        key = next((k for k in keys if k in props and _string_schema(props[k])), None)
        allowed = {key, "i"} if name in intents else {key}
        if not key or set(required) - allowed:
            continue
        for skill in skills:
            value = paths.get(skill) if kind in READERS else skill
            if not value or ("enum" in props[key] and value not in props[key]["enum"]):
                continue
            bindings[(name, key, value)] = skill
    return bindings


def failure_flags(m, content, skill, failed):
    denied = bool(DENIED.match(content))
    bad = failed(m) or content.startswith("Validation failed") or bool(ERROR.match(content))
    bad = bad or bool(skill and content in ("", "{}", "null", "[]"))
    if content.startswith("{") and len(content) < 16384:
        try:
            obj = json.loads(content)
        except ValueError:
            obj = {}
        if isinstance(obj, dict):
            status = str(obj.get("status", "")).lower()
            denied = denied or status in {"denied", "forbidden", "blocked"}
            bad = (
                bad or obj.get("ok") is False or obj.get("success") is False or status in {"error", "failed"}
            )
    return bad or denied, denied


def arguments(call):
    args = field(field(call, "function"), "arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return {}
    return args if isinstance(args, dict) else {}


def load_name(call, bindings):
    name = field(field(call, "function"), "name")
    if not name or name.lower().split("__")[-1] not in VIEWERS | READERS:
        return None
    for key, value in arguments(call).items():
        if isinstance(value, str) and (name, key, value) in bindings:
            return bindings[name, key, value]
    return None


def response_text(content):
    if not isinstance(content, list):
        return content if isinstance(content, str) else ""
    return "\n".join(
        part["text"] for part in content
        if isinstance(part, dict) and part.get("type") in ("input_text", "output_text", "text")
        and isinstance(part.get("text"), str)
    )


def response_call(item):
    return {
        "id": field(item, "call_id"),
        "function": {"name": field(item, "name"), "arguments": field(item, "arguments")},
    }


def response_messages(items):
    """Keep a one-to-one view for placing guidance without rewriting native input items."""
    messages = []
    calls = None
    for item in items:
        kind = item.get("type", "message")
        message = {}
        if kind == "message":
            raw_content = item.get("content")
            message = {"role": item.get("role"), "content": response_text(raw_content)}
            if has_media(raw_content):
                message["has_media"] = True
            calls = None
        elif kind in ("function_call", "custom_tool_call"):
            if calls is None:
                calls = []
                message = {"role": "assistant", "tool_calls": calls}
            calls.append(response_call(item))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            calls = None
            message = {
                "role": "tool",
                "tool_call_id": item.get("call_id"),
                "content": response_text(item.get("output")),
                "is_error": item.get("status") in ("failed", "incomplete"),
            }
        messages.append(message)
    return messages


def paired_calls(messages, start):
    """Only complete batches with distinct IDs can contribute evidence."""
    raw = messages[start].get("tool_calls") or []
    calls = {c["id"]: c for c in raw if isinstance(c, dict) and c.get("id")}
    if not calls or len(calls) != len(raw):
        return {}
    pending = set(calls)
    for index in range(start + 1, len(messages)):
        item = messages[index]
        if not item.get("role"):
            continue
        if item["role"] != "tool":
            break
        ident = item.get("tool_call_id")
        if ident not in pending:
            return {}
        pending.remove(ident)
    return {} if pending else calls


@dataclass(frozen=True)
class Route:
    status: str
    skills: tuple = ()
    tools: tuple = ()


def parse(raw, skills, tools):
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return Route("invalid")
    if not isinstance(parsed, dict):
        return Route("invalid")
    for k, available in (("skills", skills), ("tools", tools)):
        names = parsed.get(k)
        if (
            not isinstance(names, list)
            or len(names) > 2
            or not all(isinstance(n, str) and n in available for n in names)
        ):
            return Route("invalid")
    chosen = tuple(dict.fromkeys(parsed["skills"]))
    preferred = tuple(dict.fromkeys(parsed["tools"]))
    return Route("selected" if chosen or preferred else "none", chosen, preferred)


def first_hint(route, active, bindings, intents):
    if active:
        return FOLLOW
    if route.skills:
        skill = route.skills[0]
        calls = [key for key, v in bindings.items() if v == skill]
        action = ""
        if calls:
            name, key, value = min(calls, key=lambda c: c[0].lower().split("__")[-1] not in VIEWERS)
            action = " with " + tool_action(name, key, value, intents)
        then = f" After that, prefer {', '.join(route.tools)} where relevant." if route.tools else ""
        return (
            f"Load {skill}{action} as your only first call and wait for its instructions before continuing. "
            f"Skip if already loaded.{then}"
        )
    if route.tools:
        return f"Prefer {', '.join(route.tools)} where relevant."
    if route.status in {"invalid", "timeout", "error"}:
        return "If a catalog skill applies, load it alone first and wait for its instructions. Otherwise proceed normally."
    return ""


def after_hint(active, failed, denied, missed, problem, unused):
    if denied:
        return "A tool was denied. Respect that decision. Do not retry or bypass it. Report any blocking limitation."
    if failed:
        return (
            "The skill load failed. Do not assume its instructions. Check the catalog for an allowed "
            "alternative or explain the blocker. Do not repeat the identical failed call."
        )
    if missed:
        return "If still applicable, load the suggested skill alone before further work. Wait for its instructions."
    if active:
        if problem:
            return "A step failed. Follow the loaded workflow's recovery or stop rule before continuing. Avoid blind retries."
        return FOLLOW
    if unused:
        return f"If still needed, prefer {', '.join(unused)} before more generic exploration."
    return ""


MODULES = frozenset({"skill_selection", "skill_guides", "progress", "specialized_tools"})


@dataclass(frozen=True)
class Features:
    checks: str
    tail_only: bool
    disabled: frozenset

    def enabled(self, name):
        return name not in self.disabled

    @classmethod
    def resolve(cls, metadata, checks, disabled, *, tail_only=False):
        blocked = set()
        for names in (disabled, field(metadata, "guidance_disable", ())):
            if not isinstance(names, (list, tuple)) or not set(names) <= MODULES:
                raise ValueError("Unknown guidance module")
            blocked.update(names)
        return cls(checks or "off", tail_only, frozenset(blocked))


class WorkflowPolicy:
    """Shared controller for catalog routing, transcript evidence and loaded-skill guides."""
    def __init__(self, match, catalog, specialized, text, failed, logger):
        self.match = match
        self.catalog = catalog
        self.specialized = specialized
        self.text = text
        self.failed = failed
        self.log = logger
        self.routes = OrderedDict()
        self.pending = OrderedDict()
        self.rule_cache = RuleCache()
        self.costs = OrderedDict()
        self.boundaries = OrderedDict()

    @staticmethod
    def strip_catalogs(text):
        """Drop catalog entries. Prose directions around them stay."""
        for catalog in (CATALOG, URI_CATALOG):
            text = catalog.sub(lambda m: BULLET.sub("", BLOCK.sub("", m[m.lastindex])), text)
        return text

    async def choose(self, query, skills, tools, *, model=None, classify=None):
        if not query or not (skills or tools):
            return Route("none")
        try:
            if classify:
                selected, preferred = await ia.route(classify, query, skills, tools)
                return Route("selected" if selected or preferred else "none", selected, preferred)
            return parse(await self.match(query, skills, tools, model=model), skills, tools)
        except TimeoutError:
            return Route("timeout")
        except Exception as exc:  # noqa: BLE001 - provider failures are advisory
            self.log.warning("workflow=route_failed cause=%s", type(exc).__name__)
            return Route("error")

    async def apply(
        self, data, auth, *, checks="off", responses=False, tail_only=False, classify=None, target=None, disabled=(),
    ):
        request = data.get("proxy_server_request")
        headers = (request.get("headers") if isinstance(request, dict) else None) or {}
        if (
            data.get("tool_choice") not in (None, "auto")
            or not data.get("tools")
            or data.get("previous_response_id")
            or data.get("conversation")
            or str(field(data.get("metadata"), "skill_reminder")).lower() in ("false", "off")
            or str(headers.get("x-skill-reminder", "")).strip().lower() in ("false", "off")
        ):
            return
        key = "input" if responses else "messages"
        items = data.get(key)
        if responses and isinstance(items, str):
            items = [{"role": "user", "content": items}]
        if not isinstance(items, list) or not items or not all(isinstance(m, dict) for m in items):
            return
        try:
            features = Features.resolve(data.get("metadata"), checks, disabled, tail_only=tail_only)
            if not features:
                return
            ms = response_messages(items) if responses else items
            if ms[-1].get("role") not in ("tool", "user"):
                return
            if responses:
                tools = [
                    {"type": "function", "function": t} for t in data["tools"]
                    if isinstance(t, dict) and t.get("type") == "function"
                ]
                if not tools:
                    return
                view = {**data, "tools": tools}
                instructions = data.get("instructions")
            else:
                view, instructions = data, None
            hints = await self._apply(view, auth, ms, features, instructions, classify, target)
            if hints:
                output = []
                for idx, item in enumerate(items):
                    output.append(item)
                    if idx in hints:
                        output.extend(hints[idx])
                data[key] = output
        except Exception as exc:  # noqa: BLE001 - isolate optional policy from serving
            # Optional policy must not break the underlying request. No payloads in logs.
            self.log.warning("workflow=skipped cause=%s", type(exc).__name__)

    async def _apply(self, data, auth, ms, features, instructions, classify, target):
        checks, tail_only = features.checks, features.tail_only
        start = time.monotonic()
        sources = [("system", instructions)] if isinstance(instructions, str) else []
        for m in ms:
            if m.get("role") not in ("system", "developer"):
                break
            sources.append((m["role"], self.text(m.get("content"))))
        skills, paths, uri_guides, roles = skill_catalog(sources, self.catalog)
        functions = [
            t["function"]
            for t in data["tools"]
            if isinstance(t, dict)
            and isinstance(t.get("function"), dict)
            and NAME.fullmatch(t["function"].get("name", ""))
        ]
        if not functions:
            return
        offered = {fn["name"] for fn in functions}
        specialized = {
            k: v
            for k, v in self.specialized(data["tools"]).items()
            if k in offered and k.lower().split("__")[-1] not in VIEWERS
        }
        if not features.enabled("specialized_tools"):
            specialized = {}
        if not skills and not specialized and not any(
            n.lower().split("__")[-1] in VIEWERS for n in offered
        ):
            return
        investigation = any(
            fn["name"] == "investigation"
            and {"hypothesisAction", "insufficientEvidence", "objective"}.issubset(
                (fn.get("parameters") or {}).get("properties") or {}
            )
            for fn in functions
        )
        intents = {fn["name"] for fn in functions if intent_required(fn)}
        bindings = loaders(functions, skills, paths, intents)
        selectable = skills if features.enabled("skill_selection") else {}
        tracker = (
            Tracker(
                self.rule_cache, paths, bindings, functions, adaptive=checks != "guide",
                intents=intents, uri_guides=uri_guides, checkpoints=features.enabled("progress"),
            )
            if checks in ("observe", "guide", "adaptive")
            else None
        )
        scope = digest(
            field(auth, "api_key"),
            field(auth, "team_id"),
            data.get("model"),
            field(data.get("metadata"), "session_id"),
            skills,
            paths,
            functions,
            target,
            tail_only,
            sorted(features.disabled),
        )
        # Only replay frozen historical decisions. Missing history never triggers new model calls.
        hints = {}
        task_index = None
        attempted = set()
        loaded = set()
        referenced = {}
        followed = set()
        active = set()
        failures = set()
        calls = {}
        route = Route("none")
        turn = scope
        steps = 0
        success = set()
        load_errors = set()
        events = []
        cached = False
        prior_task = ""
        evidence = []
        through = -1
        lens = False
        notices = 0
        batch_tokens = 0
        for idx, m in enumerate(ms):
            if idx <= through:
                continue
            role = m.get("role")
            hint = ""
            hint_role = "system"
            if role == "user":
                q = self.text(m.get("content")).strip()
                if q.startswith((ia.MARK, MARK)):
                    continue
                if not q and (bool(m.get("has_media")) or has_media(m.get("content"))):
                    # Keep the active task and guide tracker alive across image/audio-only user turns.
                    task_index = idx
                    continue
                if tail_only and not q:
                    return
                # Close the previous batch before a genuine follow-up resets the plan.
                # Dedupe historical boundaries across replays of the same transcript.
                if tracker and steps and (prior := tracker.checks(active)):
                    signature = (turn, steps, checks)
                    if signature not in self.boundaries:
                        self._report("boundary", turn, steps, checks, tracker, prior, notices)
                        remember(self.boundaries, signature, True)
                lens = False
                notices = 0
                batch_tokens = 0
                task_index = idx
                failures.clear()
                cached = False
                turn = digest(turn, q)
                previous = route
                steps = 0
                events = []
                followed = set()
                success = set()
                load_errors = set()
                calls = {}
                inline = []
                if tracker and not CONTINUE.fullmatch(q):
                    tracker.reset()
                while block := INLINE.match(q):
                    name, body = block["name"], block["body"].strip()
                    if name in skills and body:
                        inline.append(name)
                        if tracker and features.enabled("skill_guides"):
                            tracker.load(name, body, inline=True)
                        referenced[name] = offered.intersection(
                            re.findall(r"[A-Za-z0-9_-]+", body[:65536])
                        )
                    q = q[block.end() :].strip()
                if inline:
                    loaded.update(inline)
                    attempted.update(inline)
                    route = Route("inline", tuple(inline))
                elif CONTINUE.fullmatch(q) and (active or previous.skills or previous.tools):
                    route = Route("continue", tuple(sorted(active)) or previous.skills, previous.tools)
                else:
                    eligible = selectable
                    route = self.routes.get(turn)
                    cached = route is not None
                    if cached:
                        self.routes.move_to_end(turn)
                    elif idx == len(ms) - 1:
                        # Reconnect a short approval even when the prior turn missed the cache.
                        query = prior_task if prior_task and CONTINUE.fullmatch(q) else q
                        route = await self.choose(
                            query, eligible, specialized, model=data.get("model"),
                            classify=classify,
                        )
                        remember(self.routes, turn, route)
                    else:
                        route = Route("history")
                if q and not CONTINUE.fullmatch(q):
                    prior_task = q
                active = loaded.intersection(route.skills)
                if route.status in ("selected", "inline", "continue") or (not tail_only and selectable):
                    hint = first_hint(route, active, bindings, intents)
                if tail_only and route.skills:
                    hint_role = roles.get(route.skills[0], "system")
            elif role == "assistant":
                failures.clear()
                calls = paired_calls(ms, idx)
                events = []
                evidence = []
                notices = 0
                batch_tokens = self.costs.get((turn, steps, digest(list(calls))), 0) if calls else 0
            elif role == "tool":
                call = calls.get(m.get("tool_call_id"))
                if not call:
                    continue
                name = field(call.get("function"), "name")
                skill = load_name(call, bindings)
                content = self.text(m.get("content")).strip()
                bad, denied = failure_flags(m, content, skill, self.failed)
                if bad:
                    failures.add(m["tool_call_id"])
                if skill:
                    attempted.add(skill)
                    if bad:
                        load_errors.add(skill)
                    else:
                        referenced[skill] = offered.intersection(
                            re.findall(r"[A-Za-z0-9_-]+", content[:65536])
                        )
                        if tracker and features.enabled("skill_guides"):
                            reader = name if name.lower().split("__")[-1] in READERS else None
                            args = arguments(call)
                            if not reader or (args.get("offset", 1) in (0, 1) and "limit" not in args):
                                tracker.load(skill, content, reader)
                        loaded.add(skill)
                        active.add(skill)
                        load_errors.discard(skill)
                elif not bad and any(name in referenced.get(s, ()) for s in active):
                    followed.add(name)
                if not bad:
                    success.add(name)
                events.append((skill, bad, denied))
                if isinstance(name, str):
                    lens |= lens_result(name, content)
                if tracker and isinstance(name, str):
                    evidence.append((name, arguments(call), bad, incomplete(content)))
                if len(events) < len(calls):
                    continue
                # Some clients deliver automatic feedback in the user role.
                # Keep each observation in place and put the hint after the full batch.
                through = idx
                while through + 1 < len(ms) and is_observation(
                    ms[through + 1], lens=lens, investigation=investigation
                ):
                    through += 1
                    notices += 1
                steps += 1
                missing = not tail_only and route.skills and not active and not load_errors and steps == 1
                unused = [t for t in route.tools if t not in success] if steps == 1 else []
                hint = after_hint(
                    active,
                    any(s and err for s, err, _ in events),
                    any(e[2] for e in events),
                    missing,
                    any(e[1] for e in events),
                    unused,
                )
                if tail_only and len(active) == 1:
                    hint_role = roles.get(next(iter(active)), "system")
                if tracker:
                    tracker.observe(
                        active,
                        evidence,
                        tokens=batch_tokens,
                        loaded=any(skill and not bad for skill, bad, _ in events),
                    )
            if tracker and hint == FOLLOW:
                next_read = tracker.hint(active)
                if next_read and checks in ("guide", "adaptive"):
                    hint = next_read
            # In guide-only (tail_only) mode, never inject generic FOLLOW boilerplate at the tail:
            # an ephemeral message after the last tool result shifts the prefix on every turn and
            # busts upstream KV/prompt caches. Only emit concrete unread-guide reminders.
            if hint == FOLLOW and (tail_only or not features.enabled("skill_guides")):
                hint = ""
            if hint:
                end = max(idx, through)
                guidance = {"role": hint_role, "content": MARK + hint}
                current = end + 1 == len(ms)
                if current or (not tail_only and ms[end + 1] != guidance):
                    hints[end] = [guidance]
        if tail_only:
            if task_index is None:
                return
            opening = task_index == len(ms) - 1
            if not opening and (not calls or through != len(ms) - 1):
                return
            if failures and not active and not load_errors:
                hints.clear()
        elapsed = round((time.monotonic() - start) * 1000)
        self.log.info(
            "workflow=state turn=%s step=%d route=%s cache=%d suggested=%d preferred=%d active=%d failed_loads=%d preferred_ok=%d mentioned_tools_ok=%d errors=%d notices=%d completion_tokens=%d ms=%d",
            turn,
            steps,
            route.status,
            cached,
            len(route.skills),
            len(route.tools),
            len(active),
            len(load_errors),
            len(success.intersection(route.tools)),
            len(followed),
            sum(e[1] for e in events),
            notices,
            batch_tokens,
            elapsed,
        )
        if tracker and (tracker.checks(active) or tracker.stage == "checkpoint"):
            self._report("checks", turn, steps, checks, tracker, tracker.checks(active), notices)
        call_id = data.get("litellm_call_id")
        if call_id:
            remember(self.pending, call_id, (turn, steps, route, bindings, start))
        return hints

    def _report(self, event, turn, steps, checks, tracker, tracked, notices):
        self.log.info(
            "workflow=%s turn=%s step=%d mode=%s requirements=%d seen=%d missed=%d blocked=%d stage=%s "
            "trigger=%s checkpoints=%d notices=%d",
            event,
            turn,
            steps,
            checks,
            len(tracked),
            sum(c.seen for c in tracked),
            sum(c.missed for c in tracked),
            sum(c.blocked for c in tracked),
            tracker.stage,
            tracker.progress.trigger if tracker.stage == "checkpoint" else "none",
            tracker.progress.sent,
            notices,
        )

    def observe(self, kwargs, response):
        """Aggregate observations only. A requested call is not evidence of successful execution."""
        state = self.pending.pop(kwargs.get("litellm_call_id"), None)
        if not state:
            return
        turn, step, route, bindings, start = state
        choices = field(response, "choices") or []
        usage = field(response, "usage")
        if choices:
            calls = field(field(choices[0], "message"), "tool_calls") or []
            tokens = field(usage, "completion_tokens")
            final = field(choices[0], "finish_reason") == "stop"
        elif field(response, "output") is not None:
            calls = [response_call(c) for c in field(response, "output") if field(c, "type") == "function_call"]
            # LiteLLM can normalize Responses usage to Chat Completions keys before logging.
            tokens = field(usage, "output_tokens", field(usage, "completion_tokens"))
            final = not calls and field(response, "status") == "completed"
        else:
            return
        # Store only a count against this exact assistant batch. A later request
        # can use it only if it contains matching tool-call IDs in this task.
        ids = [field(c, "id") for c in calls]
        if ids and all(ids) and type(tokens) is int and tokens > 0:
            remember(self.costs, (turn, step, digest(ids)), tokens)
        requested = {load_name(c, bindings) for c in calls} - {None}
        used = {field(field(c, "function"), "name") for c in calls}
        self.log.info(
            "workflow=response turn=%s step=%d calls=%d loads=%d selected=%d preferred=%d final=%d ms=%d",
            turn,
            step,
            len(calls),
            len(requested),
            len(requested.intersection(route.skills)),
            len(used.intersection(route.tools)),
            final,
            round((time.monotonic() - start) * 1000),
        )
