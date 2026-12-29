"""YAML + environment configuration for StepGuard."""

import os
import re
from dataclasses import dataclass, field

import yaml

_ENV_EXPR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
LINE_SOURCE_TYPES = ("system", "developer", "user", "skill", "reference")
DEFAULT_CACHE_LINE_SOURCES = frozenset(LINE_SOURCE_TYPES)


def _bool_flag(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _cache_line_sources(value, base: frozenset[str] = DEFAULT_CACHE_LINE_SOURCES) -> frozenset[str]:
    """Normalize a yaml/list/map switch into the enabled line-cache source names."""
    base = frozenset(base)
    if value is None:
        return base
    if isinstance(value, bool):
        return DEFAULT_CACHE_LINE_SOURCES if value else frozenset()
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "0", "false", "no", "off"):
            return frozenset()
        if text in ("1", "true", "yes", "on"):
            return DEFAULT_CACHE_LINE_SOURCES
        value = [part.strip() for part in text.split(",")]
    if isinstance(value, dict):
        enabled = set(base)
        for raw_name, raw_on in value.items():
            name = str(raw_name).strip().lower()
            if name in DEFAULT_CACHE_LINE_SOURCES:
                if _bool_flag(raw_on):
                    enabled.add(name)
                else:
                    enabled.discard(name)
        return frozenset(enabled)
    if isinstance(value, (list, tuple, set)):
        return frozenset(
            name for raw in value
            if (name := str(raw).strip().lower()) in DEFAULT_CACHE_LINE_SOURCES
        )
    return base


def _read_ahead_mode(value, default: str = "auto") -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "eager" if value else "deferred"
    mode = str(value).strip().lower()
    if mode in ("auto", "eager", "deferred"):
        return mode
    if mode in ("1", "true", "yes", "on"):
        return "eager"
    if mode in ("0", "false", "no", "off", "lazy"):
        return "deferred"
    return default


def _orders_passes_val(value, default: str | int | None = None) -> str | int | None:
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "":
            return default
        if text == "auto":
            return "auto"
        try:
            value = int(text)
        except ValueError:
            return default
    if isinstance(value, bool):
        return 2 if value else 1
    if isinstance(value, int):
        return max(1, min(2, value))
    return default


def _resolve_env(val):
    if not isinstance(val, str):
        return val
    if val.startswith("os.environ/"):
        return os.environ.get(val.split("/", 1)[1], "")
    return _ENV_EXPR.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), val)


def _walk_env(obj):
    if isinstance(obj, dict):
        return {k: _walk_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_env(v) for v in obj]
    return _resolve_env(obj)


@dataclass
class StorageConfig:
    db_path: str = "/var/lib/stepguard/state.sqlite3"
    trace_retention_days: int = 14
    max_traces: int = 100000
    known_cache_capacity: int = 32768
    cache_unused_days: int = 1
    jsonl_mirror_path: str = ""


@dataclass
class RerankerConfig:
    url: str = ""
    model: str = "bge-reranker-v2-m3"
    api_key: str = ""
    timeout_s: float = 2.0
    normalize: str = "auto"
    skill_top_k: int = 6
    skill_min_score: float = 0.0
    rule_min_score: float = 0.0


@dataclass
class SystemOneConfig:
    url: str = ""
    model: str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
    api_key: str = ""
    timeout_s: float = 3.0
    audit_pass_max_prob: float = 0.15
    choice_min_prob: float = 0.75
    gate_audit: bool = True
    gate_orders: bool = True
    gate_answers: bool = True
    route_skills: bool = True
    classify_time: bool = True
    shadow_audit_rate: float = 0.0
    adaptive_routing: bool = True
    single_max_tokens: int = 2750
    batch_max_tokens: int = 6000

    def __post_init__(self):
        if not 0 <= self.shadow_audit_rate <= 1:
            raise ValueError("system_one.shadow_audit_rate must be between 0 and 1")
        if not 0 < self.single_max_tokens <= self.batch_max_tokens:
            raise ValueError("system_one requires 0 < single_max_tokens <= batch_max_tokens")


@dataclass
class EffectivePolicy:
    route_name: str
    upstream_base: str
    api_key: str
    forward_auth: bool
    step_check: bool
    workflow_enabled: bool
    workflow_checks: str
    classifier_base: str
    classifier_model: str
    classifier_api_key: str
    classifier_params: dict
    structured: str | bool
    sum_retry_usage: bool
    hold_max_chars: int
    concurrency: int
    timeout_s: float
    router_timeout_s: float
    keepalive_s: float
    cache_line_sources: frozenset[str]
    read_ahead: str = "auto"
    eager_read_ahead: bool = True
    orders_passes: int = 2
    system_one: bool = True


@dataclass
class RouteConfig:
    name: str
    upstream_base: str
    api_key: str = "dummy"
    forward_auth: bool = False
    step_check: bool | None = None
    workflow_enabled: bool | None = None
    workflow_checks: str | None = None
    classifier_base: str = ""
    classifier_model: str = "self"
    classifier_api_key: str = ""
    classifier_params: dict = field(default_factory=dict)
    structured: str | bool | None = None
    sum_retry_usage: bool | None = None
    hold_max_chars: int | None = None
    concurrency: int | None = None
    timeout_s: float | None = None
    read_ahead: str | None = None
    orders_passes: str | int | None = None
    system_one: bool | None = None
    cache_line_sources: frozenset[str] = field(default_factory=lambda: DEFAULT_CACHE_LINE_SOURCES)
    models: dict[str, dict] = field(default_factory=dict)


@dataclass
class DefaultsConfig:
    step_check: bool = True
    workflow_enabled: bool = False
    workflow_checks: str = "adaptive"
    structured: str | bool = "auto"
    sum_retry_usage: bool = True
    hold_max_chars: int = 6000
    concurrency: int = 4
    timeout_s: float = 20.0
    router_timeout_s: float = 8.0
    keepalive_s: float = 15.0
    record_answers: bool = True
    record_passthrough: bool = False
    read_ahead: str = "auto"
    orders_passes: str | int = "auto"
    system_one: bool = True
    cache_line_sources: frozenset[str] = field(default_factory=lambda: DEFAULT_CACHE_LINE_SOURCES)


@dataclass
class AppConfig:
    inference_host: str = "127.0.0.1"
    inference_port: int = 4010
    # pi-lens-ignore: S104
    admin_host: str = "0.0.0.0"
    admin_port: int = 4011
    default_route: str = ""
    storage: StorageConfig = field(default_factory=StorageConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    system_one: SystemOneConfig = field(default_factory=SystemOneConfig)
    defaults: DefaultsConfig = field(default_factory=DefaultsConfig)
    routes: dict[str, RouteConfig] = field(default_factory=dict)

    def resolve_route(self, route_name: str | None) -> RouteConfig | None:
        if route_name:
            return self.routes.get(route_name)
        if self.default_route and self.default_route in self.routes:
            return self.routes[self.default_route]
        if len(self.routes) == 1:
            return next(iter(self.routes.values()))
        return None

    def effective(self, route: RouteConfig, model_name: str) -> EffectivePolicy:
        ov = route.models.get(model_name, {}) if isinstance(route.models, dict) else {}
        d = self.defaults

        def pick(key, route_val, default_val):
            if key in ov and ov[key] is not None:
                return ov[key]
            if route_val is not None:
                return route_val
            return default_val

        upstream = str(ov.get("upstream_base") or route.upstream_base).rstrip("/")
        api_key = str(ov.get("api_key") if "api_key" in ov else route.api_key)
        c_base = str(ov.get("classifier_base") or route.classifier_base or upstream).rstrip("/")
        c_model = str(ov.get("classifier_model") or route.classifier_model or "self")
        if c_model == "self":
            c_model = model_name
        c_key = str(
            ov.get("classifier_api_key")
            if "classifier_api_key" in ov
            else (route.classifier_api_key or api_key)
        )
        c_params = {**route.classifier_params, **(ov.get("classifier_params") or {})}
        cache_sources = route.cache_line_sources
        if "cache_line_sources" in ov and ov["cache_line_sources"] is not None:
            cache_sources = _cache_line_sources(ov["cache_line_sources"], cache_sources)
        is_self = bool(model_name) and c_model == model_name and c_base == upstream
        raw_ra = ov["read_ahead"] if "read_ahead" in ov and ov["read_ahead"] is not None else (
            route.read_ahead if route.read_ahead is not None else d.read_ahead
        )
        ra_mode = _read_ahead_mode(raw_ra, "auto")
        eager_ra = (not is_self) if ra_mode == "auto" else (ra_mode == "eager")
        if "orders_passes" in ov and ov["orders_passes"] is not None:
            raw_op = _orders_passes_val(ov["orders_passes"], "auto")
        elif route.orders_passes is not None:
            raw_op = route.orders_passes
        else:
            raw_op = d.orders_passes
        eff_orders_passes = (1 if is_self else 2) if raw_op in (None, "auto") else int(raw_op)
        return EffectivePolicy(
            route_name=route.name,
            upstream_base=upstream,
            api_key=api_key,
            forward_auth=bool(pick("forward_auth", route.forward_auth, False)),
            step_check=bool(pick("step_check", route.step_check, d.step_check)),
            workflow_enabled=bool(pick("workflow_enabled", route.workflow_enabled, d.workflow_enabled)),
            workflow_checks=str(pick("workflow_checks", route.workflow_checks, d.workflow_checks)),
            classifier_base=c_base,
            classifier_model=c_model,
            classifier_api_key=c_key,
            classifier_params=c_params,
            structured=pick("structured", route.structured, d.structured),
            sum_retry_usage=bool(pick("sum_retry_usage", route.sum_retry_usage, d.sum_retry_usage)),
            hold_max_chars=max(0, int(pick("hold_max_chars", route.hold_max_chars, d.hold_max_chars))),
            concurrency=max(1, int(pick("concurrency", route.concurrency, d.concurrency))),
            timeout_s=float(pick("timeout_s", route.timeout_s, d.timeout_s)),
            router_timeout_s=float(d.router_timeout_s),
            keepalive_s=float(d.keepalive_s),
            cache_line_sources=cache_sources,
            read_ahead=ra_mode,
            eager_read_ahead=eager_ra,
            orders_passes=eff_orders_passes,
            system_one=bool(pick("system_one", route.system_one, d.system_one)),
        )

    def sanitized_dict(self) -> dict:
        return {
            "inference": {"host": self.inference_host, "port": self.inference_port},
            "admin": {"host": self.admin_host, "port": self.admin_port},
            "default_route": self.default_route,
            "storage": {
                "db_path": self.storage.db_path,
                "trace_retention_days": self.storage.trace_retention_days,
                "max_traces": self.storage.max_traces,
                "known_cache_capacity": self.storage.known_cache_capacity,
                "cache_unused_days": self.storage.cache_unused_days,
            },
            "defaults": {
                "step_check": self.defaults.step_check,
                "workflow_enabled": self.defaults.workflow_enabled,
                "workflow_checks": self.defaults.workflow_checks,
                "structured": self.defaults.structured,
                "sum_retry_usage": self.defaults.sum_retry_usage,
                "hold_max_chars": self.defaults.hold_max_chars,
                "concurrency": self.defaults.concurrency,
                "timeout_s": self.defaults.timeout_s,
                "record_answers": self.defaults.record_answers,
                "record_passthrough": self.defaults.record_passthrough,
                "read_ahead": self.defaults.read_ahead,
                "orders_passes": self.defaults.orders_passes if self.defaults.orders_passes is not None else "auto",
                "cache_line_sources": sorted(self.defaults.cache_line_sources),
            },
            "reranker": {
                "enabled": bool(self.reranker.url),
                "model": self.reranker.model if self.reranker.url else "",
            },
            "system_one": {
                "enabled": bool(self.system_one.url),
                "model": self.system_one.model if self.system_one.url else "",
                "audit_pass_max_prob": self.system_one.audit_pass_max_prob,
                "choice_min_prob": self.system_one.choice_min_prob,
                "gate_audit": self.system_one.gate_audit,
                "gate_orders": self.system_one.gate_orders,
                "gate_answers": self.system_one.gate_answers,
                "route_skills": self.system_one.route_skills,
                "classify_time": self.system_one.classify_time,
                "shadow_audit_rate": self.system_one.shadow_audit_rate,
                "adaptive_routing": self.system_one.adaptive_routing,
                "single_max_tokens": self.system_one.single_max_tokens,
                "batch_max_tokens": self.system_one.batch_max_tokens,
            },
            "routes": {
                name: {
                    "upstream_base": r.upstream_base,
                    "forward_auth": r.forward_auth,
                    "step_check": r.step_check if r.step_check is not None else self.defaults.step_check,
                    "workflow_enabled": r.workflow_enabled if r.workflow_enabled is not None else self.defaults.workflow_enabled,
                    "workflow_checks": r.workflow_checks or self.defaults.workflow_checks,
                    "classifier_base": r.classifier_base or r.upstream_base,
                    "classifier_model": r.classifier_model,
                    "read_ahead": r.read_ahead or self.defaults.read_ahead,
                    "orders_passes": (
                        r.orders_passes if r.orders_passes is not None
                        else (self.defaults.orders_passes if self.defaults.orders_passes is not None else "auto")
                    ),
                    "cache_line_sources": sorted(r.cache_line_sources),
                    "models": sorted(r.models.keys()),
                }
                for name, r in self.routes.items()
            },
        }


def load_config(path: str | None = None) -> AppConfig:
    cfg_path = (path or os.environ.get("STEPGUARD_CONFIG", "")).strip()
    raw: dict = {}
    if cfg_path and os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
            normalized = _walk_env(loaded)
            raw = normalized if isinstance(normalized, dict) else {}

    inf = raw.get("inference") or {}
    adm = raw.get("admin") or {}
    sto = raw.get("storage") or {}
    rr = raw.get("reranker") or {}
    s1 = raw.get("system_one") or {}
    df = raw.get("defaults") or {}

    storage = StorageConfig(
        db_path=str(os.environ.get("STEPGUARD_DB_PATH") or sto.get("db_path", "/var/lib/stepguard/state.sqlite3")),
        trace_retention_days=int(sto.get("trace_retention_days", 14)),
        max_traces=int(sto.get("max_traces", 100000)),
        known_cache_capacity=int(sto.get("known_cache_capacity", 32768)),
        cache_unused_days=int(sto.get("cache_unused_days", os.environ.get("STEPGUARD_CACHE_UNUSED_DAYS", "1"))),
        jsonl_mirror_path=str(sto.get("jsonl_mirror_path", "") or ""),
    )
    reranker_cfg = RerankerConfig(
        url=str(rr.get("url", os.environ.get("RERANKER_URL", "")) or "").strip(),
        model=str(rr.get("model", os.environ.get("RERANKER_MODEL", "bge-reranker-v2-m3")) or "").strip(),
        api_key=str(rr.get("api_key", os.environ.get("RERANKER_API_KEY", "")) or "").strip(),
        timeout_s=float(rr.get("timeout_s", os.environ.get("RERANKER_TIMEOUT_S", "2.0"))),
        normalize=str(rr.get("normalize", os.environ.get("RERANKER_NORMALIZE", "auto")) or "auto").strip().lower(),
        skill_top_k=max(0, int(rr.get("skill_top_k", os.environ.get("RERANKER_SKILL_TOP_K", "6")))),
        skill_min_score=float(rr.get("skill_min_score", os.environ.get("RERANKER_SKILL_MIN_SCORE", "0.0"))),
        rule_min_score=float(rr.get("rule_min_score", os.environ.get("RERANKER_RULE_MIN_SCORE", "0.0"))),
    )
    system_one_cfg = SystemOneConfig(
        url=str(s1.get("url", os.environ.get("SYSTEM_ONE_URL", "")) or "").strip(),
        model=str(
            s1.get("model", os.environ.get("SYSTEM_ONE_MODEL", "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4")) or ""
        ).strip(),
        api_key=str(s1.get("api_key", os.environ.get("SYSTEM_ONE_API_KEY", "")) or "").strip(),
        timeout_s=float(s1.get("timeout_s", os.environ.get("SYSTEM_ONE_TIMEOUT_S", "3.0"))),
        audit_pass_max_prob=float(
            s1.get("audit_pass_max_prob", os.environ.get("SYSTEM_ONE_AUDIT_PASS_MAX_PROB", "0.15"))
        ),
        choice_min_prob=float(
            s1.get("choice_min_prob", os.environ.get("SYSTEM_ONE_CHOICE_MIN_PROB", "0.75"))
        ),
        gate_audit=bool(s1.get("gate_audit", True)),
        gate_orders=bool(s1.get("gate_orders", True)),
        gate_answers=bool(s1.get("gate_answers", True)),
        route_skills=bool(s1.get("route_skills", True)),
        classify_time=bool(s1.get("classify_time", True)),
        shadow_audit_rate=float(s1.get("shadow_audit_rate", 0)),
        adaptive_routing=_bool_flag(s1.get("adaptive_routing", True)),
        single_max_tokens=int(s1.get("single_max_tokens", SystemOneConfig.single_max_tokens)),
        batch_max_tokens=int(s1.get("batch_max_tokens", SystemOneConfig.batch_max_tokens)),
    )
    defaults = DefaultsConfig(
        step_check=bool(df.get("step_check", True)),
        workflow_enabled=bool(df.get("workflow_enabled", False)),
        workflow_checks=str(df.get("workflow_checks", "adaptive")),
        structured=df.get("structured", os.environ.get("STEP_CHECK_STRUCTURED", "auto")),
        sum_retry_usage=bool(df.get("sum_retry_usage", True)),
        hold_max_chars=max(0, int(df.get("hold_max_chars", os.environ.get("STEP_CHECK_HOLD_MAX_CHARS", "6000")))),
        concurrency=max(1, int(df.get("concurrency", os.environ.get("STEP_CHECK_CONCURRENCY", "4")))),
        timeout_s=float(df.get("timeout_s", os.environ.get("STEP_CHECK_TIMEOUT_S", "20.0"))),
        router_timeout_s=float(df.get("router_timeout_s", os.environ.get("SKILL_ROUTER_TIMEOUT_S", "8.0"))),
        keepalive_s=float(df.get("keepalive_s", 15.0)),
        record_answers=bool(df.get("record_answers", True)),
        record_passthrough=bool(df.get("record_passthrough", False)),
        read_ahead=_read_ahead_mode(df.get("read_ahead", os.environ.get("STEP_CHECK_READ_AHEAD")), "auto"),
        orders_passes=_orders_passes_val(df.get("orders_passes", os.environ.get("STEP_CHECK_ORDERS_PASSES")), "auto") or "auto",
        system_one=bool(df.get("system_one", True)),
        cache_line_sources=_cache_line_sources(df.get("cache_line_sources")),
    )

    routes: dict[str, RouteConfig] = {}
    for name, item in (raw.get("routes") or {}).items():
        if not isinstance(item, dict) or not item.get("upstream_base"):
            continue
        routes[str(name)] = RouteConfig(
            name=str(name),
            upstream_base=str(item["upstream_base"]).rstrip("/"),
            api_key=str(item.get("api_key", "dummy")),
            forward_auth=bool(item.get("forward_auth", False)),
            step_check=item.get("step_check"),
            workflow_enabled=item.get("workflow_enabled"),
            workflow_checks=item.get("workflow_checks"),
            classifier_base=str(item.get("classifier_base", "") or "").rstrip("/"),
            classifier_model=str(item.get("classifier_model", "self") or "self"),
            classifier_api_key=str(item.get("classifier_api_key", "") or ""),
            classifier_params=dict(item.get("classifier_params") or {}),
            structured=item.get("structured"),
            sum_retry_usage=item.get("sum_retry_usage"),
            hold_max_chars=item.get("hold_max_chars"),
            concurrency=item.get("concurrency"),
            timeout_s=item.get("timeout_s"),
            read_ahead=_read_ahead_mode(item.get("read_ahead"), None) if "read_ahead" in item and item["read_ahead"] is not None else None,
            orders_passes=_orders_passes_val(item.get("orders_passes"), None) if "orders_passes" in item else None,
            system_one=item.get("system_one"),
            cache_line_sources=_cache_line_sources(item.get("cache_line_sources"), defaults.cache_line_sources),
            models=dict(item.get("models") or {}),
        )

    if not routes and os.environ.get("STEPGUARD_UPSTREAM_BASE"):
        routes["default"] = RouteConfig(
            name="default",
            upstream_base=os.environ["STEPGUARD_UPSTREAM_BASE"].rstrip("/"),
            api_key=os.environ.get("STEPGUARD_UPSTREAM_API_KEY", "dummy"),
            forward_auth=os.environ.get("STEPGUARD_FORWARD_AUTH", "").lower() in ("1", "true", "yes"),
            classifier_base=os.environ.get("STEPGUARD_CLASSIFIER_BASE", "").rstrip("/"),
            classifier_model=os.environ.get("STEPGUARD_CLASSIFIER_MODEL", "self"),
            classifier_api_key=os.environ.get("STEPGUARD_CLASSIFIER_API_KEY", ""),
        )

    # pi-lens-ignore: no-server-bind-wildcard, S104
    return AppConfig(
        inference_host=os.environ.get("STEPGUARD_HOST", str(inf.get("host", "127.0.0.1"))),
        inference_port=int(os.environ.get("STEPGUARD_PORT") or inf.get("port", 4010)),
        # pi-lens-ignore: no-server-bind-wildcard, S104
        admin_host=os.environ.get("STEPGUARD_UI_HOST") or str(adm.get("host", "0.0.0.0")),
        admin_port=int(os.environ.get("STEPGUARD_UI_PORT") or adm.get("port", 4011)),
        default_route=str(raw.get("default_route", "") or (next(iter(routes)) if routes else "")),
        storage=storage,
        reranker=reranker_cfg,
        system_one=system_one_cfg,
        defaults=defaults,
        routes=routes,
    )
