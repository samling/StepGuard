"""Pure-Python request/tool/catalog helpers shared by workflow policy and step checking."""

import json
import logging
import re

logger = logging.getLogger("stepguard")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [stepguard] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

BASELINE_TOOLS = frozenset(
    {
        "read",
        "write",
        "edit",
        "bash",
        "grep",
        "find",
        "ls",
        "glob",
        "apply_patch",
        "multiedit",
        "read_file",
        "write_file",
        "edit_file",
        "run_command",
        "shell",
        "execute_bash",
    }
)

SKILL_ROUTER_SYSTEM_PROMPT = (
    "You are a strict skill and specialized-tool router. Given available skills, specialized tools, "
    'and a user request, return ONLY a JSON object: {"skills": [...], "tools": [...]}.\n'
    "- skills: 0 to 2 exact names from Available skills that clearly match the user's task intent. "
    "Respect explicit 'Prefer X over Y', 'Use when ...', and 'Skip for ...' rules in descriptions. "
    "Return [] for simple lookups, chat, greetings, or straightforward single-file edits.\n"
    "- tools: 0 to 2 exact names from Specialized tools that are clearly better suited than generic "
    "read/grep/bash for this request (e.g., symbol/AST tools for finding definitions or inspecting symbols, "
    "diagnostics tools for type/lint errors, web search for external/current info, subagent/delegation tools "
    "when delegating or parallelizing, domain MCP tools for external systems). "
    "Return [] when generic file/shell tools or a direct answer suffice.\n"
    "Output valid JSON only with exact names from the provided lists. No markdown fences or prose."
)

_XML_SKILL_BLOCK_RE = re.compile(r"<skill\b([^>]*)>(.*?)</skill>", re.S)
_XML_NAME_TAG_RE = re.compile(r"<name>\s*(.*?)\s*</name>", re.S)
_XML_DESC_TAG_RE = re.compile(r"<description>\s*(.*?)\s*</description>", re.S)
_XML_NAME_ATTR_RE = re.compile(r'\bname=["\']([^"\']+)["\']')
_BULLET_SKILL_RE = re.compile(r"^\s*-\s+([A-Za-z0-9_.:/-]+)(?:\s*:\s*(.*))?$", re.M)

_TOOL_ERROR_HEAD_RE = re.compile(
    r"^\s*(?:"
    r"(?:tool\s+)?error\s*:|"
    r"traceback \(most recent call last\):|"
    r"fatal\s*:|"
    r"exception\s*:|"
    r"command failed\b|"
    r"enoent\b|"
    r"eacces\b|"
    r"permission denied\b"
    r")",
    re.I,
)
_TOOL_ERROR_BODY_RE = re.compile(
    r"(?:"
    r"(?:exit(?:ed with)?\s+code|return\s*code|exit\s+status)\s*[:=]?\s*[1-9]\d*\b|"
    r":\s*command not found\b|"
    r"no such file or directory\b|"
    r"permission denied\b|"
    r'"isError"\s*:\s*true\b'
    r")",
    re.I,
)


def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") in ("text", "input_text", "output_text")
                and isinstance(part.get("text"), str)
            ):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


def is_tool_error(message):
    """Detect failed tool results without false-positiving on source code containing 'error'."""
    if not isinstance(message, dict) or message.get("role") != "tool":
        return False
    if message.get("is_error") is True or message.get("isError") is True:
        return True
    text = extract_text(message.get("content")).strip()
    if not text:
        return False
    head = text[:400]
    tail = text[-300:] if len(text) > 400 else head
    if _TOOL_ERROR_HEAD_RE.search(head):
        return True
    if _TOOL_ERROR_BODY_RE.search(head) or _TOOL_ERROR_BODY_RE.search(tail):
        return True
    if text.startswith("{") and len(text) <= 2000:
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and (obj.get("error") or obj.get("isError") is True or obj.get("is_error") is True):
                return True
        except Exception:
            pass
    return False


def extract_specialized_tools(tools):
    """Extract {name: description} for non-baseline tools exposed in data['tools']."""
    result = {}
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if name.lower() in BASELINE_TOOLS:
            continue
        desc = fn.get("description") if isinstance(fn.get("description"), str) else ""
        compact = " ".join(desc.split())[:220]
        result.setdefault(name, compact)
    return result


def extract_catalog_skills(text):
    """Extract {name: description} directly from the request's <available_skills> or <litellm_skills>."""
    catalog = {}
    for open_tag, close_tag in (
        ("<available_skills>", "</available_skills>"),
        ("<litellm_skills>", "</litellm_skills>"),
    ):
        rest = text
        while open_tag in rest:
            _, _, after = rest.partition(open_tag)
            if close_tag not in after:
                break
            inner, _, rest = after.partition(close_tag)
            found_xml = False
            for m in _XML_SKILL_BLOCK_RE.finditer(inner):
                found_xml = True
                attrs, body = m.group(1), m.group(2).strip()
                nm = _XML_NAME_TAG_RE.search(body)
                dm = _XML_DESC_TAG_RE.search(body)
                if nm:
                    name = nm.group(1).strip()
                    desc = dm.group(1).strip() if dm else ""
                else:
                    am = _XML_NAME_ATTR_RE.search(attrs)
                    if am:
                        name = am.group(1).strip()
                        desc = re.sub(r"<[^>]+>", " ", body).strip()
                    else:
                        name = re.sub(r"<[^>]+>", " ", body).strip()
                        desc = ""
                if name and name not in catalog:
                    catalog[name] = desc
            if not found_xml:
                for m in _BULLET_SKILL_RE.finditer(inner):
                    name = m.group(1).strip()
                    desc = (m.group(2) or "").strip()
                    if name and name not in catalog:
                        catalog[name] = desc
    return catalog
