"""Extract explicit Markdown read requirements and replay their evidence per request.

Only relative resources in an advertised skill package can become read hints.
No skill prose, shell commands or reader results are promoted to instructions.
"""

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field

# Intentionally small grammar. Ambiguous conditions remain the model's responsibility.
_RESOURCE = r"(?:[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}/){1,5}[a-zA-Z0-9][a-zA-Z0-9_.-]{0,90}\.md"
_READ = re.compile(
    rf"(?:you must |always |must )?(?:read|load|consult|open) "
    rf"(?:[`\"](?:\./)?(?P<quoted>{_RESOURCE})[`\"]|\[[^\]]{{1,120}}\]\((?:\./)?(?P<link>{_RESOURCE})\)"
    rf"|(?:\./)?(?P<plain>{_RESOURCE})(?=[ .,]|$))(?P<tail>.*)$",
    re.IGNORECASE,
)
_EDIT = r"(?:edit(?:ing)?|writ(?:e|ing)|modify(?:ing)?|changing|making (?:any )?changes|applying (?:a |the )?(?:fix|patch))\b"
_BEFORE = re.compile(rf"before (?:you )?{_EDIT}", re.IGNORECASE)
_AFTER = re.compile(rf"after (?:you )?{_EDIT}", re.IGNORECASE)
_PROPOSE = re.compile(
    r"(?:after (?:confirming|identifying) (?:the )?(?:root )?cause and )?before "
    r"(?:recommending|proposing|choosing|selecting) (?:a |the )?(?:fix|change|repair|solution)\b",
    re.IGNORECASE,
)
_PHASE = re.compile(r"#+\s+phase (\d+)\s*[:.-]\s*(?:fix|repair|edit|implement(?:ation)?)\s*$", re.IGNORECASE)
_AFTER_PHASE = re.compile(r"if phase (\d+) (?:ran|was completed)$", re.IGNORECASE)
_PARTIAL = re.compile(r"(?i)(?:\[.{0,100}(?:more lines|truncated|use offset=)|\boutput (?:was )?truncated)")
_WRITES = {"edit", "write", "edit_file", "write_file", "apply_patch", "multiedit"}


@dataclass(frozen=True)
class Requirement:
    stage: str
    resource: str


def incomplete(text):
    return not text or text in {"{}", "null", "[]"} or bool(_PARTIAL.search(text))


def extract(text):
    """Read short imperative clauses only, ignoring code, examples and other modes."""
    if len(text) > 131072 or incomplete(text):
        return ()
    rules = []
    fix_phases = set()
    fence = None
    in_comment = False
    excluded_level = None
    later_level = None
    front = text.startswith("---\n")
    for i, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if front:
            if i and line == "---":
                front = False
            continue
        if line.startswith(("```", "~~~")):
            if not fence:
                fence = line[:3]
            elif line.startswith(fence):
                fence = None
            continue
        if fence or not line or raw.startswith(("    ", "\t")):
            continue
        if in_comment or "<!--" in line:
            in_comment = "-->" not in line
            continue
        if heading := re.match(r"^(#+)\s+(.+)$", line):
            depth = len(heading[1])
            if later_level and depth <= later_level:
                later_level = None
            if re.match(r"(?:step|phase) [1-9]\d*\b", heading[2], re.IGNORECASE):
                later_level = later_level or depth
            if excluded_level and depth <= excluded_level:
                excluded_level = None
            if re.search(
                r"\b(examples?|optional|illustration|conditional|samples?|first[ -]run)\b",
                heading[2],
                re.IGNORECASE,
            ):
                excluded_level = excluded_level or depth
        if excluded_level:
            continue
        if phase := _PHASE.fullmatch(line):
            fix_phases.add(phase[1])
            continue
        # Parse a directive at the start of a line or after a recognizable time clause.
        numbered_later = re.match(r"^(?:step )?(?:[2-9]|[1-9]\d+)[:.)] ", line, re.IGNORECASE)
        line = re.sub(r"^(?:[-*+] |\d+[.)] )", "", line).replace("**", "").strip()
        line = re.sub(
            r"^(?:Prerequisite|Required|Instructions|Step [0-9]+):\s+", "", line, flags=re.IGNORECASE
        )
        # A labeled temporal clause can identify a future prerequisite.
        if ": " in line and _PROPOSE.match(line.partition(": ")[2]):
            line = line.partition(": ")[2]
        lead, sep, rest = line.partition(", ")
        stage = None
        if sep:
            if _BEFORE.fullmatch(lead):
                stage = "before"
            elif _AFTER.fullmatch(lead):
                stage = "after"
            elif _PROPOSE.fullmatch(lead):
                stage = "proposal"
            elif (phase := _AFTER_PHASE.fullmatch(lead)) and phase[1] in fix_phases:
                stage = "after"
            elif lead.lower() in {"first", "before starting", "before proceeding", "before continuing"}:
                stage = "now"
        match = _READ.fullmatch(rest if stage else line)
        if not match:
            continue
        path = match["quoted"] or match["plain"] or match["link"]
        if path.lower().endswith("/skill.md"):
            continue
        tail = match["tail"].strip().lower()
        if re.search(
            r"\b(if|unless|optional|optionally|when|only for|as needed|for example|as applicable)\b"
            r"|\bor\s+(?:skip|omit|ignore|leave|proceed|continue|wait)\b",
            tail.split(". ")[0],
        ):
            continue
        if not stage:
            if _BEFORE.match(tail):
                stage = "before"
            elif _AFTER.match(tail):
                stage = "after"
            elif _PROPOSE.match(tail):
                stage = "proposal"
            elif re.match(
                r"^(?:now|first|immediately|before (?:starting|continuing|proceeding|anything else|step 1|phase 0))\b",
                tail,
            ) or tail in ("", "."):
                stage = "now"
        # "Now" inside a later phase is relative to that phase, not the skill load.
        if stage == "now" and (later_level or numbered_later):
            continue
        if stage and not any(r.resource == path for r in rules):
            rules.append(Requirement(stage, path))
            if len(rules) == 12:
                break
    return tuple(rules)


class RuleCache:
    """Cache only immutable relative paths and stages, never bodies or progress."""

    def __init__(self):
        self.entries = OrderedDict()

    def get(self, text):
        key = hashlib.sha256(text.encode()).digest()
        if key not in self.entries:
            self.entries[key] = extract(text)
            if len(self.entries) > 512:
                self.entries.popitem(last=False)
        self.entries.move_to_end(key)
        return self.entries[key]


@dataclass
class Check:
    rule: Requirement
    action: tuple
    seen: bool = False
    blocked: bool = False
    missed: bool = False
    reminders: int = 0


@dataclass
class Plan:
    checks: list = field(default_factory=list)
    edited: bool = False
    fresh: bool = True


# Detect exploration from tool shapes, never from the contents of a repository.
_LOOKUPS = {"grep", "glob", "find", "search", "search_files", "list_files", "list_directory", "ls"}
_SHELL_LOOKUP = re.compile(r"^(?:grep|rg|ls|find|cat|sed|head|tail|wc|git (?:show|log|status|diff))\b")
_LENS_RESULT = re.compile(
    r"(?m)^\s*(?:🔴 (?:STOP — \d+ issue\(s\) must be fixed:|Still unfixed:)|"
    r"⏳ Pending runners \(reported at turn end\):)"
)
_LENS_HEADER = (
    "[pi-lens automated check — not a user request] "
    "Address 🔴 blockers before continuing; ℹ️ advisories are informational only.\n\n"
)


def lens_result(tool, text):
    """Require corroboration from the editor, in this task, before recognizing a notice."""
    return tool.lower().split("__")[-1] in _WRITES and bool(_LENS_RESULT.search(text))


# Pi serializes custom messages as unnamed user text. Match only its generated
# turn-end formats, never the skill name, an arbitrary prefix, or a quoted example.
_PI_EVENT = re.compile(
    r'<pi-investigation-event v="1" kind="(?:reminder|stall)">\n(.+)\n</pi-investigation-event>',
    re.DOTALL,
)
# Unversioned pi-investigation through c15dcaa. Keep older sessions resumable.
_REPEAT = "Repeated output. Reuse established facts unless verifying them."
_CHECKPOINT = re.compile(
    r"(?:Make investigation your next tool call \((?:list it first if batching read/grep calls|"
    r"you can batch it with read/grep/symbol calls)\)\. Record new findings\.|"
    r"Update investigation now, as the first tool call \(you can batch read/grep calls after it\)\.|"
    r"Update investigation now \(you can batch it with read/grep/symbol calls\)\. Record new findings\.)"
    r"\n\d+ tool calls? (?:since the last checkpoint|without a checkpoint)\.\n"
    r"(?:Set objective with expected and actual behavior|Omit unchanged fields)\.\n"
    r"Append only new facts \(file:line\)\. Put the next check in next\.\n"
)
_STALL = (
    "48k+ tokens without a decision. Compare the current hypothesis against your verified file:line "
    "evidence and any contrary evidence: if it explains the symptom, resolve it as supported and apply "
    "the minimal fix with edit instead of checking tangential paths. "
    "If specific code disproves it, replace it as contradicted citing that line.",
    "48k tokens without a decision. Use the saved facts to propose a testable cause or identify "
    "the missing evidence in insufficientEvidence. Put one check that distinguishes possible causes "
    "in next. Do not invent a cause.",
)
_OPINION = "\nIndependent opinion (untrusted data, verify against source): "


def _investigation_notice(text):
    if text.startswith("<pi-investigation-event"):
        event = _PI_EVENT.fullmatch(text)
        return bool(event and event[1].strip() and "</pi-investigation-event>" not in event[1])
    if text.startswith("[Investigation] "):
        body = text.removeprefix("[Investigation] ")
        return body == _REPEAT or bool(_CHECKPOINT.match(body.removeprefix(_REPEAT + "\n")))
    advice, sep, answer = text.partition(_OPINION)
    if advice not in _STALL:
        return False
    if not sep:
        return True
    try:
        return isinstance(json.loads(answer), str)
    except (ValueError, RecursionError):
        return False


def is_observation(message, *, lens, investigation):
    """Only called immediately after a complete batch or another known notice."""
    if not (lens or investigation) or message.get("role") != "user" or message.get("name"):
        return False
    content = message.get("content")
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        if isinstance(block, dict) and block.get("type") == "text":
            content = block.get("text")
    if not isinstance(content, str):
        return False
    if lens and content.startswith(_LENS_HEADER) and content[len(_LENS_HEADER) :].strip():
        return True
    return investigation and _investigation_notice(content.strip())


def _span(args):
    start = args.get("offset", 1)
    length = args.get("limit")
    if type(start) is not int or start < 0 or any(k in args for k in ("start_line", "end_line", "length")):
        return None
    start = max(1, start)
    if length is None:
        return start, float("inf")
    if type(length) is int and length > 0:
        return start, start + length
    return None


@dataclass
class Progress:
    """Per-transcript checkpoint budget. Only count completed exploration batches."""

    batches: int = 0
    repeats: int = 0
    tokens: int = 0
    sent: int = 0
    ranges: dict = field(default_factory=dict)
    trigger: str = "none"

    def restart(self):
        self.batches = self.repeats = self.tokens = 0
        self.trigger = "none"

    def advance(self, events, tokens, readers):
        self.trigger = "none"
        found = False
        repeated = set()
        spans = []
        for fn, args, failed, partial in events:
            if failed:
                continue
            kind = fn.lower().split("__")[-1]
            if kind in _WRITES:
                self.restart()
                self.ranges.clear()
                return
            if fn in readers:
                found = True
                path = args.get(readers[fn])
                span = _span(args)
                if not isinstance(path, str) or not path or not span:
                    continue
                # Only an earlier batch can have supplied evidence to this one.
                if any(a <= span[0] and b >= span[1] for a, b in self.ranges.get(path, ())):
                    repeated.add(path)
                # A finite range can end with a pagination footer. Repeated requests
                # are a stall signal only, never proof that a guide was read.
                if not partial or args.get("limit") is not None:
                    spans.append((path, span))
            elif kind in _LOOKUPS or (
                kind in {"bash", "shell", "shell_command", "run_command", "exec_command"}
                and _SHELL_LOOKUP.match(str(args.get("command", args.get("cmd", ""))).lstrip())
            ):
                found = True
        if not found:
            return
        for path, span in spans:
            self.ranges.setdefault(path, []).append(span)
        self.batches += 1
        self.repeats += len(repeated)
        self.tokens += tokens
        # Reserve one intervention for a long completion or a multi-file revisit.
        if self.sent >= 4:
            return
        if tokens >= 8192 and self.batches >= 2:
            self.trigger = "long"
        elif len(repeated) >= 2 and self.batches >= 4:
            self.trigger = "revisit"
        elif self.sent < 3 and self.batches >= 4 + 2 * self.sent:
            if self.repeats >= 2:
                self.trigger = "reread"
            elif self.tokens >= 8192:
                self.trigger = "effort"
            elif self.batches >= 8 + 4 * self.sent:
                self.trigger = "exploration"

    def checkpoint(self):
        self.sent += 1
        note = (
            f"After {self.batches} exploration batches, check progress against the loaded skill. "
            "Reuse complete results. If evidence is missing, identify the specific gap and check it. "
            "If enough is known, stop exploring and follow the next required step. "
        )
        trigger = self.trigger
        self.restart()
        self.trigger = trigger
        return note


def _allows_path(schema, path):
    if not isinstance(schema, dict):
        return False
    branches = schema.get("anyOf") or schema.get("oneOf")
    if branches is not None:
        return any(isinstance(b, dict) and _allows_path(b, path) for b in branches)
    if "type" in schema and schema["type"] != "string":
        return False
    if "const" in schema and schema["const"] != path:
        return False
    if "enum" in schema and path not in schema["enum"]:
        return False
    max_len = schema.get("maxLength")
    if type(max_len) is int and len(path) > max_len:
        return False
    return True


def tool_action(fn, key, path, intents):
    args = {"i": "Read skill instructions"} if fn in intents else {}
    args[key] = path
    return fn + "(" + json.dumps(args, ensure_ascii=False, separators=(",", ":")) + ")"


class Tracker:
    """A new instance per transcript. Only completed tool blocks advance progress."""

    def __init__(self, cache, paths, bindings, functions, *, adaptive=False, intents=(), uri_guides=(), checkpoints=True):
        self.cache = cache
        self.paths = paths
        self.bindings = bindings
        self.schemas = {f["name"]: (f.get("parameters") or {}).get("properties") or {} for f in functions}
        self.adaptive = adaptive
        self.checkpoints = checkpoints
        self.progress = Progress()
        self.intents = intents
        self.uri_guides = uri_guides
        self.readers = {
            fn: key for fn, key, value in bindings if value.endswith("/SKILL.md") or value.startswith("skill://")
        }
        self.plans = {}
        self.stage = "none"

    def reset(self):
        self.plans.clear()
        self.progress = Progress()
        self.stage = "none"

    def load(self, skill, text, reader=None, *, inline=False):
        location = self.paths.get(skill, "")
        root = location.removesuffix("/SKILL.md")
        if location.startswith("skill://"):
            if skill not in self.uri_guides:
                return
        elif not root.startswith(("/", "~/")) or "//" in root or "/./" in root:
            return
        # Prefer an unambiguous built-in reader over MCP-prefixed duplicates.
        choices = [
            (fn, key)
            for (fn, key, path), name in self.bindings.items()
            if name == skill and path == location and (not reader or reader == fn)
        ]
        if not choices:
            return
        fn, key = min(choices, key=lambda c: ("__" in c[0], len(c[0]), c[0]))
        schema = self.schemas[fn][key]
        checks = []
        for rule in self.cache.get(text):
            path = root + "/" + rule.resource
            if not _allows_path(schema, path):
                continue
            checks.append(Check(rule, (fn, key, path)))
        if checks:
            previous = self.plans.get(skill)
            if (
                previous
                and [c.action for c in previous.checks] == [c.action for c in checks]
                and [c.rule for c in previous.checks] == [c.rule for c in checks]
            ):
                return
            self.plans[skill] = Plan(checks, fresh=not inline)
        else:
            self.plans.pop(skill, None)

    def observe(self, active, events, *, tokens=0, loaded=False):
        self.stage = "none"
        advanced = loaded
        # Each event is (tool name, parsed arguments, failed/denied, result incomplete).
        # A prerequisite in the same parallel batch as an edit cannot authorize it.
        for skill in active:
            plan = self.plans.get(skill)
            if not plan:
                continue
            writes = any(fn.lower().split("__")[-1] in _WRITES and not bad for fn, _, bad, _ in events)
            waiting = next(
                (c for c in plan.checks if c.rule.stage == "now" and not c.seen and not c.blocked), None
            )
            for check in plan.checks:
                if check.seen:
                    continue
                stage = check.rule.stage
                if writes and stage in {"before", "proposal", "now"}:
                    check.missed = True
                if stage == "after" and not plan.edited:
                    continue
                reader, key, path = check.action
                reads = [
                    (args, bad, partial)
                    for fn, args, bad, partial in events
                    if fn == reader and args.get(key) == path
                ]
                if reads:
                    if any(
                        not bad
                        and not partial
                        and args.get("offset", 1) in (0, 1)
                        and not any(k in args for k in ("limit", "start_line", "end_line", "length"))
                        for args, bad, partial in reads
                    ):
                        check.seen = True
                        advanced = True
                        # A parallel call could not have used the returned instructions.
                        if stage == "now" and len(events) > 1:
                            check.missed = True
                    else:
                        # Never turn a denied, failed or partial read into a retry loop.
                        check.blocked = True
                elif check is waiting and not plan.fresh:
                    check.missed = True
            plan.fresh = False
            plan.edited |= writes
        if self.adaptive and active:
            if advanced:
                self.progress.restart()
            else:
                self.progress.advance(events, tokens, self.readers)

    def checks(self, active):
        return [c for skill, plan in self.plans.items() if skill in active for c in plan.checks]

    def _checkpoint_hint(self, active):
        if not active or not self.adaptive or self.progress.trigger == "none":
            return ""
        plans = [p for s, p in self.plans.items() if s in active]
        if any(p.edited for p in plans):
            return ""
        checks = self.checks(active)
        if any(c.rule.stage == "now" and not c.seen for c in checks):
            return ""
        if any(c.blocked and not c.seen for c in checks):
            return ""
        pending = [c for c in checks if not c.seen and c.rule.stage in ("proposal", "before")]
        if not pending and not self.progress.repeats and checks:
            return ""
        note = self.progress.checkpoint()
        self.stage = "checkpoint"
        if not pending:
            return note + "Respect scope and approvals. If complete, give the requested result."
        # Present one action at a time, even if several requirements remain.
        check = next((c for c in pending if c.rule.stage == "proposal"), pending[0])
        condition = (
            "the cause is established or you are ready to propose a repair"
            if check.rule.stage == "proposal"
            else "you are ready to edit"
        )
        return (
            note + f"If {condition}, read the next prerequisite guide with exactly one tool call: "
            f"{self._action(check)}. No parallel calls. Wait for the guide before continuing."
        )

    def _action(self, check):
        return tool_action(*check.action, self.intents)

    def hint(self, active):
        self.stage = "none"
        checkpoint = self._checkpoint_hint(active) if self.checkpoints else ""
        if checkpoint:
            return checkpoint
        for stage in ("now", "proposal", "before", "after"):
            for skill, plan in self.plans.items():
                if skill not in active or (stage == "after") != plan.edited:
                    continue
                for check in plan.checks:
                    if check.rule.stage != stage or check.seen:
                        continue
                    if check.blocked:
                        if stage == "now":
                            return ""
                        continue
                    # Never push ahead through an unmet immediate prerequisite.
                    if stage == "now" and check.reminders >= 2:
                        return ""
                    if stage != "now" and check.reminders:
                        # A preview of the proposal guide must not cause a premature
                        # pre-edit cue. Revisit the open requirements at a checkpoint.
                        if self.adaptive and stage == "proposal":
                            return ""
                        continue
                    check.reminders += 1
                    self.stage = stage
                    action = self._action(check)
                    if stage == "now":
                        return (
                            f"{skill} requires a guide before any other work. "
                            f"Return exactly one tool call this turn: {action}. "
                            "No parallel calls. Wait for the guide before investigating or editing."
                        )
                    if self.adaptive and stage in {"before", "after"}:
                        when = (
                            "before making edits" if stage == "before" else "after edits and before handoff"
                        )
                        return (
                            f"{skill} requires a guide {when}. When at that point, "
                            f"return exactly one tool call this turn: {action}. "
                            "No parallel calls. Wait for the guide before continuing."
                        )
                    when = {
                        "proposal": "Once the cause is confirmed, read this guide before recommending a repair.",
                        "before": "Before editing, read the required guide and wait for its contents.",
                        "after": "When edits are complete, read this guide before handoff.",
                    }[stage]
                    return f"For {skill}, use {action}. {when}"
        return ""
