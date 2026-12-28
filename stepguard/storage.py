"""Unified SQLite WAL storage for persistent KNOWN cache, traces, metrics, and live SSE pub/sub."""

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from collections import Counter, OrderedDict
from contextlib import suppress

logger = logging.getLogger("stepguard")


def stable_digest(*parts):
    """Deterministic SHA-256 prefix safe for persistence across restarts."""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:32]


class EventBus:
    """Best-effort async fan-out bus for live Web UI SSE streams. Slow subscribers never block inference."""

    def __init__(self, max_queue=200):
        self._max_queue = max_queue
        self._subs: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._max_queue)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        self._subs.discard(q)

    def publish(self, event: dict):
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                with suppress(asyncio.QueueEmpty):
                    q.get_nowait()
                with suppress(asyncio.QueueFull):
                    q.put_nowait(event)

    @property
    def subscriber_count(self) -> int:
        return len(self._subs)


class KnownCache:
    """In-memory LRU backed by SQLite WAL `known_cache` table, compatible with OrderedDict calls."""

    def __init__(self, conn_fn, lock: threading.RLock, capacity=32768):
        self._conn_fn = conn_fn
        self._lock = lock
        self.capacity = max(1, int(capacity))
        self._mem: OrderedDict[str, object] = OrderedDict()
        self._meta: dict[str, tuple[str, str]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self):
        conn = self._conn_fn()
        if conn is None:
            return
        with self._lock:
            try:
                rows = conn.execute(
                    "SELECT key, value, kind, preview FROM known_cache ORDER BY touched ASC"
                ).fetchall()
                for k, raw, kind, preview in rows[-self.capacity:]:
                    try:
                        self._mem[k] = json.loads(raw)
                        self._meta[k] = (kind or "", preview or "")
                    except ValueError:
                        continue
            except sqlite3.Error as exc:
                logger.warning("known_cache=load_failed cause=%s", type(exc).__name__)

    def __contains__(self, key):
        with self._lock:
            hit = key in self._mem
            if hit:
                self.hits += 1
            else:
                self.misses += 1
            return hit

    def has_quiet(self, key) -> bool:
        with self._lock:
            return key in self._mem

    def __len__(self):
        with self._lock:
            return len(self._mem)

    def __iter__(self):
        with self._lock:
            return iter(list(self._mem))

    def __getitem__(self, key):
        with self._lock:
            val = self._mem[key]
            self._mem.move_to_end(key)
            return val

    def get(self, key, default=None):
        with self._lock:
            if key not in self._mem:
                return default
            self._mem.move_to_end(key)
            return self._mem[key]

    def set_with_meta(self, key, value, kind="", preview=""):
        self._put(key, value, kind=kind, preview=preview)

    def __setitem__(self, key, value):
        kind, preview = self._meta.get(key, ("", ""))
        self._put(key, value, kind=kind, preview=preview)

    def _put(self, key, value, kind="", preview=""):
        now = time.time()
        clean_preview = " ".join(str(preview or "").split())[:200]
        with self._lock:
            self._mem[key] = value
            self._mem.move_to_end(key)
            if kind or clean_preview:
                self._meta[key] = (kind or self._meta.get(key, ("", ""))[0], clean_preview or self._meta.get(key, ("", ""))[1])
            evicted = []
            while len(self._mem) > self.capacity:
                old_k, _ = self._mem.popitem(last=False)
                self._meta.pop(old_k, None)
                evicted.append(old_k)
            conn = self._conn_fn()
            if conn is not None:
                try:
                    raw = json.dumps(value, ensure_ascii=False)
                    k_meta, p_meta = self._meta.get(key, ("", ""))
                    conn.execute(
                        "INSERT OR REPLACE INTO known_cache (key, value, kind, preview, touched) VALUES (?, ?, ?, ?, ?)",
                        (key, raw, k_meta, p_meta, now),
                    )
                    if evicted:
                        conn.executemany("DELETE FROM known_cache WHERE key = ?", [(k,) for k in evicted])
                    conn.commit()
                except (sqlite3.Error, TypeError, ValueError) as exc:
                    logger.warning("known_cache=write_failed cause=%s", type(exc).__name__)

    def move_to_end(self, key, last=True):
        with self._lock:
            self._mem.move_to_end(key, last=last)

    def popitem(self, last=True):
        with self._lock:
            key, val = self._mem.popitem(last=last)
            self._meta.pop(key, None)
            self._delete_db(key)
            return key, val

    def pop(self, key, *args):
        with self._lock:
            existed = key in self._mem
            val = self._mem.pop(key, *args)
            self._meta.pop(key, None)
            if existed:
                self._delete_db(key)
            return val

    def _delete_db(self, key):
        conn = self._conn_fn()
        if conn is not None:
            with suppress(sqlite3.Error):
                conn.execute("DELETE FROM known_cache WHERE key = ?", (key,))
                conn.commit()

    def clear(self):
        with self._lock:
            self._mem.clear()
            self._meta.clear()
            conn = self._conn_fn()
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.execute("DELETE FROM known_cache")
                    conn.commit()

    def search(self, query="", kind="", non_empty_only=False, limit=100):
        q = (query or "").strip().lower()
        kfilter = (kind or "").strip().lower()
        conn = self._conn_fn()
        items = []
        with self._lock:
            if conn is not None:
                sql = "SELECT key, value, kind, preview, touched FROM known_cache WHERE 1=1"
                params = []
                if kfilter:
                    sql += " AND lower(kind) = ?"
                    params.append(kfilter)
                if q:
                    sql += " AND (lower(preview) LIKE ? OR lower(value) LIKE ? OR key LIKE ?)"
                    like = f"%{q}%"
                    params.extend([like, like, like])
                if non_empty_only:
                    sql += " AND value NOT IN ('[]', '{}', 'false', 'null')"
                sql += " ORDER BY touched DESC LIMIT ?"
                params.append(max(1, min(500, int(limit))))
                for k, raw, knd, prev, touched in conn.execute(sql, params).fetchall():
                    with suppress(ValueError):
                        items.append(
                            {
                                "key": k,
                                "kind": knd or "",
                                "preview": prev or "",
                                "value": json.loads(raw),
                                "touched": touched,
                            }
                        )
            else:
                for k in reversed(list(self._mem.keys())):
                    val = self._mem[k]
                    knd, prev = self._meta.get(k, ("", ""))
                    if kfilter and knd.lower() != kfilter:
                        continue
                    if non_empty_only and val in ([], {}, False, None):
                        continue
                    raw = json.dumps(val, ensure_ascii=False)
                    if q and q not in prev.lower() and q not in raw.lower() and q not in k:
                        continue
                    items.append({"key": k, "kind": knd, "preview": prev, "value": val, "touched": 0.0})
                    if len(items) >= limit:
                        break
        return items

    def stats(self):
        with self._lock:
            total = len(self._mem)
            non_empty = sum(1 for v in self._mem.values() if v not in ([], {}, False, None))
            by_kind = Counter(knd or "unlabeled" for knd, _ in self._meta.values())
            lookups = self.hits + self.misses
            return {
                "size": total,
                "capacity": self.capacity,
                "non_empty": non_empty,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / lookups, 4) if lookups else None,
                "by_kind": dict(by_kind),
            }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS known_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    touched REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_known_touched ON known_cache(touched);
CREATE INDEX IF NOT EXISTS idx_known_kind ON known_cache(kind);

CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    session_id TEXT NOT NULL,
    session_label TEXT NOT NULL,
    route TEXT NOT NULL,
    model TEXT NOT NULL,
    api TEXT NOT NULL,
    stream INTEGER NOT NULL DEFAULT 0,
    client TEXT NOT NULL DEFAULT '',
    step_num INTEGER NOT NULL DEFAULT 1,
    kind TEXT NOT NULL DEFAULT 'step',
    calls_json TEXT NOT NULL DEFAULT '[]',
    answer_preview TEXT,
    broken_count INTEGER NOT NULL DEFAULT 0,
    broken_lines_json TEXT NOT NULL DEFAULT '[]',
    why_json TEXT NOT NULL DEFAULT '[]',
    reasons_json TEXT NOT NULL DEFAULT '{}',
    second_calls_json TEXT,
    second_text_preview TEXT,
    overruled INTEGER NOT NULL DEFAULT 0,
    check_ms INTEGER NOT NULL DEFAULT 0,
    total_ms INTEGER NOT NULL DEFAULT 0,
    classifier_calls INTEGER NOT NULL DEFAULT 0,
    classifier_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    classifier_completion_tokens INTEGER NOT NULL DEFAULT 0,
    classifier_cached_tokens INTEGER NOT NULL DEFAULT 0,
    main_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    main_completion_tokens INTEGER NOT NULL DEFAULT 0,
    hidden_retry_tokens INTEGER NOT NULL DEFAULT 0,
    known_hits INTEGER NOT NULL DEFAULT 0,
    known_misses INTEGER NOT NULL DEFAULT 0,
    workflow_stage TEXT NOT NULL DEFAULT '',
    workflow_notices INTEGER NOT NULL DEFAULT 0,
    finish_reason TEXT NOT NULL DEFAULT '',
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_traces_model ON traces(model, created_at);
CREATE INDEX IF NOT EXISTS idx_traces_broken ON traces(broken_count, created_at);
"""


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * pct))))
    return sorted_vals[idx]


class Storage:
    """SQLite WAL state store for StepGuard: KNOWN cache + indexed traces + dashboard queries + EventBus."""

    def __init__(
        self,
        db_path="",
        *,
        known_capacity=32768,
        trace_retention_days=14,
        max_traces=100000,
        jsonl_mirror_path="",
    ):
        self.db_path = (db_path or "").strip()
        self.trace_retention_days = max(1, int(trace_retention_days))
        self.max_traces = max(100, int(max_traces))
        self.jsonl_mirror_path = (jsonl_mirror_path or "").strip()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self.bus = EventBus()
        self._writes_since_prune = 0
        self._open()
        self.known = KnownCache(lambda: self._conn, self._lock, capacity=known_capacity)

    def _open(self):
        target = self.db_path or ":memory:"
        if target != ":memory:":
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
        try:
            conn = sqlite3.connect(target, check_same_thread=False, timeout=10.0)
            if target != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.executescript(_SCHEMA)
            self._migrate(conn)
            conn.commit()
            self._conn = conn
        except (OSError, sqlite3.Error) as exc:
            logger.warning("storage=fallback_memory cause=%s", type(exc).__name__)
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.executescript(_SCHEMA)
            self._migrate(conn)
            conn.commit()
            self._conn = conn

    def _migrate(self, conn: sqlite3.Connection):
        cols = {row[1] for row in conn.execute("PRAGMA table_info(traces)").fetchall()}
        if "finish_reason" not in cols:
            conn.execute("ALTER TABLE traces ADD COLUMN finish_reason TEXT NOT NULL DEFAULT ''")

    def close(self):
        with self._lock:
            if self._conn is not None:
                with suppress(sqlite3.Error):
                    self._conn.close()
                self._conn = None

    def record_trace(self, row: dict) -> int:
        now = float(row.get("created_at") or time.time())
        calls = row.get("calls") or []
        broken_lines = row.get("broken_lines") or []
        why = row.get("why") or []
        reasons = row.get("reasons") or {}
        second_calls = row.get("second_calls")
        payload = (
            now,
            str(row.get("session_id") or ""),
            str(row.get("session_label") or "")[:120],
            str(row.get("route") or "default"),
            str(row.get("model") or ""),
            str(row.get("api") or "chat"),
            1 if row.get("stream") else 0,
            str(row.get("client") or "")[:80],
            int(row.get("step_num") or 1),
            str(row.get("kind") or "step"),
            json.dumps(calls, ensure_ascii=False),
            (str(row["answer_preview"])[:3000] if row.get("answer_preview") is not None else None),
            int(row.get("broken_count") if row.get("broken_count") is not None else len(broken_lines)),
            json.dumps(broken_lines, ensure_ascii=False),
            json.dumps(why, ensure_ascii=False),
            json.dumps(reasons, ensure_ascii=False),
            (json.dumps(second_calls, ensure_ascii=False) if second_calls is not None else None),
            (str(row["second_text_preview"])[:3000] if row.get("second_text_preview") is not None else None),
            1 if row.get("overruled") else 0,
            int(row.get("check_ms") or 0),
            int(row.get("total_ms") or 0),
            int(row.get("classifier_calls") or 0),
            int(row.get("classifier_prompt_tokens") or 0),
            int(row.get("classifier_completion_tokens") or 0),
            int(row.get("classifier_cached_tokens") or 0),
            int(row.get("main_prompt_tokens") or 0),
            int(row.get("main_completion_tokens") or 0),
            int(row.get("hidden_retry_tokens") or 0),
            int(row.get("known_hits") or 0),
            int(row.get("known_misses") or 0),
            str(row.get("workflow_stage") or ""),
            int(row.get("workflow_notices") or 0),
            str(row.get("finish_reason") or "")[:40],
            (str(row["error"])[:200] if row.get("error") else None),
        )
        trace_id = 0
        with self._lock:
            if self._conn is not None:
                cur = self._conn.execute(
                    """
                    INSERT INTO traces (
                        created_at, session_id, session_label, route, model, api, stream, client,
                        step_num, kind, calls_json, answer_preview, broken_count, broken_lines_json,
                        why_json, reasons_json, second_calls_json, second_text_preview, overruled,
                        check_ms, total_ms, classifier_calls, classifier_prompt_tokens,
                        classifier_completion_tokens, classifier_cached_tokens, main_prompt_tokens,
                        main_completion_tokens, hidden_retry_tokens, known_hits, known_misses,
                        workflow_stage, workflow_notices, finish_reason, error
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    payload,
                )
                trace_id = cur.lastrowid or 0
                self._conn.commit()
                self._writes_since_prune += 1
                if self._writes_since_prune >= 250:
                    self._writes_since_prune = 0
                    self.prune()

        if self.jsonl_mirror_path:
            with suppress(OSError):
                with open(self.jsonl_mirror_path, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "id": trace_id,
                                "at": now,
                                "client": payload[7],
                                "session": payload[2],
                                "step": payload[8],
                                "calls": calls,
                                "answer": payload[11],
                                "lines": broken_lines,
                                "why": why,
                                "seconds": round(payload[19] / 1000.0, 2),
                                "second": second_calls,
                                "said": payload[17],
                                "finish_reason": payload[32],
                                "error": payload[33],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        event = {
            "type": "trace",
            "id": trace_id,
            "created_at": now,
            "session_id": payload[1],
            "session_label": payload[2],
            "route": payload[3],
            "model": payload[4],
            "api": payload[5],
            "stream": bool(payload[6]),
            "client": payload[7],
            "step_num": payload[8],
            "kind": payload[9],
            "calls": calls,
            "broken_count": payload[12],
            "broken_lines": broken_lines,
            "second_calls": second_calls,
            "overruled": bool(payload[18]),
            "check_ms": payload[19],
            "total_ms": payload[20],
            "classifier_calls": payload[21],
            "hidden_retry_tokens": payload[27],
            "finish_reason": payload[32],
            "error": payload[33],
        }
        self.bus.publish(event)
        return trace_id

    def prune(self):
        cutoff = time.time() - self.trace_retention_days * 86400
        with self._lock:
            if self._conn is None:
                return
            with suppress(sqlite3.Error):
                self._conn.execute("DELETE FROM traces WHERE created_at < ?", (cutoff,))
                self._conn.execute(
                    "DELETE FROM traces WHERE id NOT IN (SELECT id FROM traces ORDER BY id DESC LIMIT ?)",
                    (self.max_traces,),
                )
                self._conn.commit()

    def _where(self, window_s=None, route="", model="", client="", session_id="", only_refused=False):
        clauses, params = ["1=1"], []
        if window_s and window_s > 0:
            clauses.append("created_at >= ?")
            params.append(time.time() - window_s)
        if route:
            clauses.append("route = ?")
            params.append(route)
        if model:
            clauses.append("model = ?")
            params.append(model)
        if client:
            clauses.append("client = ?")
            params.append(client)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if only_refused:
            clauses.append("broken_count > 0")
        return " AND ".join(clauses), params

    def _decode_row(self, cols, vals):
        rec = dict(zip(cols, vals))
        for src, dst in (
            ("calls_json", "calls"),
            ("broken_lines_json", "broken_lines"),
            ("why_json", "why"),
            ("reasons_json", "reasons"),
            ("second_calls_json", "second_calls"),
        ):
            raw = rec.pop(src, None)
            if raw is None:
                rec[dst] = None
            else:
                try:
                    rec[dst] = json.loads(raw)
                except ValueError:
                    rec[dst] = raw
        rec["stream"] = bool(rec.get("stream"))
        rec["overruled"] = bool(rec.get("overruled"))
        return rec

    def list_traces(
        self,
        *,
        window_s=None,
        route="",
        model="",
        client="",
        session_id="",
        only_refused=False,
        rule_query="",
        limit=100,
        offset=0,
    ):
        where, params = self._where(window_s, route, model, client, session_id, only_refused)
        if rule_query:
            where += " AND lower(broken_lines_json) LIKE ?"
            params.append(f"%{rule_query.lower()}%")
        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))
        with self._lock:
            cur = self._conn.execute(
                f"SELECT * FROM traces WHERE {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                [*params, lim, off],
            )
            cols = [d[0] for d in cur.description]
            return [self._decode_row(cols, row) for row in cur.fetchall()]

    def get_trace(self, trace_id: int):
        with self._lock:
            cur = self._conn.execute("SELECT * FROM traces WHERE id = ?", (int(trace_id),))
            row = cur.fetchone()
            if not row:
                return None
            return self._decode_row([d[0] for d in cur.description], row)

    def list_sessions(self, *, window_s=None, route="", model="", client="", search="", limit=60):
        where, params = self._where(window_s, route, model, client)
        if search:
            where += " AND (lower(session_label) LIKE ? OR lower(model) LIKE ? OR lower(client) LIKE ?)"
            like = f"%{search.lower()}%"
            params.extend([like, like, like])
        lim = max(1, min(200, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    session_id,
                    MAX(session_label) AS session_label,
                    MAX(route) AS route,
                    MAX(model) AS model,
                    MAX(client) AS client,
                    MIN(created_at) AS started_at,
                    MAX(created_at) AS last_at,
                    COUNT(*) AS checks,
                    SUM(CASE WHEN broken_count > 0 THEN 1 ELSE 0 END) AS refused,
                    SUM(overruled) AS overruled,
                    SUM(CASE WHEN kind = 'answer' AND broken_count > 0 THEN 1 ELSE 0 END) AS answer_holds,
                    SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) AS errors,
                    SUM(check_ms) AS total_check_ms,
                    SUM(main_completion_tokens) AS main_completion_tokens,
                    SUM(hidden_retry_tokens) AS hidden_retry_tokens,
                    SUM(classifier_prompt_tokens + classifier_completion_tokens) AS classifier_tokens
                FROM traces
                WHERE {where}
                GROUP BY session_id
                ORDER BY last_at DESC
                LIMIT ?
                """,
                [*params, lim],
            ).fetchall()
        cols = [
            "session_id", "session_label", "route", "model", "client", "started_at", "last_at",
            "checks", "refused", "overruled", "answer_holds", "errors", "total_check_ms",
            "main_completion_tokens", "hidden_retry_tokens", "classifier_tokens",
        ]
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            d["duration_s"] = round(max(0.0, (d["last_at"] or 0) - (d["started_at"] or 0)), 1)
            out.append(d)
        return out

    def top_rules(self, *, window_s=None, route="", model="", client="", limit=25):
        where, params = self._where(window_s, route, model, client, only_refused=True)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT broken_lines_json, overruled, hidden_retry_tokens, check_ms FROM traces WHERE {where}",
                params,
            ).fetchall()
        agg: dict[str, dict] = {}
        for raw, overruled, hidden, check_ms in rows:
            with suppress(ValueError):
                for rule in json.loads(raw or "[]"):
                    entry = agg.setdefault(
                        rule,
                        {"rule": rule, "fires": 0, "overruled": 0, "obeyed": 0, "hidden_tokens": 0, "total_check_ms": 0},
                    )
                    entry["fires"] += 1
                    if overruled:
                        entry["overruled"] += 1
                    else:
                        entry["obeyed"] += 1
                    entry["hidden_tokens"] += int(hidden or 0)
                    entry["total_check_ms"] += int(check_ms or 0)
        ranked = sorted(agg.values(), key=lambda x: (-x["fires"], -x["overruled"]))[: max(1, min(100, int(limit)))]
        for e in ranked:
            e["overrule_rate"] = round(e["overruled"] / e["fires"], 3) if e["fires"] else 0.0
            e["avg_check_ms"] = round(e["total_check_ms"] / e["fires"]) if e["fires"] else 0
        return ranked

    def summary(self, *, window_s=86400, route="", model="", client=""):
        where, params = self._where(window_s, route, model, client)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT created_at, kind, broken_count, overruled, check_ms, total_ms,
                       classifier_calls, classifier_prompt_tokens, classifier_completion_tokens,
                       classifier_cached_tokens, main_prompt_tokens, main_completion_tokens,
                       hidden_retry_tokens, known_hits, known_misses, error
                FROM traces
                WHERE {where}
                ORDER BY created_at ASC
                """,
                params,
            ).fetchall()
            facets = {
                "routes": [r[0] for r in self._conn.execute("SELECT DISTINCT route FROM traces ORDER BY route").fetchall() if r[0]],
                "models": [r[0] for r in self._conn.execute("SELECT DISTINCT model FROM traces ORDER BY model").fetchall() if r[0]],
                "clients": [r[0] for r in self._conn.execute("SELECT DISTINCT client FROM traces ORDER BY client").fetchall() if r[0]],
            }

        total = len(rows)
        checked = [r for r in rows if r[1] != "passthrough"]
        refused = sum(1 for r in checked if r[2] > 0)
        overruled = sum(1 for r in checked if r[3])
        answer_holds = sum(1 for r in checked if r[1] == "answer" and r[2] > 0)
        errors = sum(1 for r in rows if r[15])
        check_dts = sorted(r[4] for r in checked if r[4] > 0)
        known_hits = sum(r[13] for r in rows)
        known_misses = sum(r[14] for r in rows)
        known_total = known_hits + known_misses

        # Build ~24 time buckets across window
        buckets = []
        if rows:
            t_end = max(time.time(), rows[-1][0])
            span = window_s if (window_s and window_s > 0) else max(60.0, t_end - rows[0][0])
            t_start = t_end - span
            n_buckets = 24
            step = max(1.0, span / n_buckets)
            grid = [{"ts": t_start + i * step, "checks": 0, "refused": 0, "overruled": 0, "dts": []} for i in range(n_buckets)]
            for r in rows:
                idx = int((r[0] - t_start) / step)
                idx = max(0, min(n_buckets - 1, idx))
                g = grid[idx]
                g["checks"] += 1
                if r[2] > 0:
                    g["refused"] += 1
                if r[3]:
                    g["overruled"] += 1
                if r[4] > 0:
                    g["dts"].append(r[4])
            for g in grid:
                dts = sorted(g.pop("dts"))
                g["p50_ms"] = _percentile(dts, 0.5)
                g["p90_ms"] = _percentile(dts, 0.9)
            buckets = grid

        return {
            "window_s": window_s,
            "total_requests": total,
            "checked_steps": len(checked),
            "refused": refused,
            "refusal_rate": round(refused / len(checked), 4) if checked else 0.0,
            "overruled": overruled,
            "overrule_rate": round(overruled / refused, 4) if refused else 0.0,
            "answer_holds": answer_holds,
            "errors": errors,
            "check_ms": {
                "p50": _percentile(check_dts, 0.5),
                "p90": _percentile(check_dts, 0.9),
                "max": check_dts[-1] if check_dts else 0,
                "avg": round(sum(check_dts) / len(check_dts)) if check_dts else 0,
            },
            "tokens": {
                "main_prompt": sum(r[10] for r in rows),
                "main_completion": sum(r[11] for r in rows),
                "hidden_retry": sum(r[12] for r in rows),
                "classifier_calls": sum(r[6] for r in rows),
                "classifier_prompt": sum(r[7] for r in rows),
                "classifier_completion": sum(r[8] for r in rows),
                "classifier_cached": sum(r[9] for r in rows),
            },
            "cache": {
                **self.known.stats(),
                "window_hits": known_hits,
                "window_misses": known_misses,
                "window_hit_rate": round(known_hits / known_total, 4) if known_total else None,
            },
            "series": buckets,
            "facets": facets,
            "sse_clients": self.bus.subscriber_count,
        }

    def prometheus_text(self) -> str:
        s = self.summary(window_s=0)
        lines = [
            "# HELP stepguard_requests_total Total requests handled by StepGuard.",
            "# TYPE stepguard_requests_total counter",
            f"stepguard_requests_total {s['total_requests']}",
            "# HELP stepguard_checks_total Total checked steps and answers.",
            "# TYPE stepguard_checks_total counter",
            f"stepguard_checks_total {s['checked_steps']}",
            "# HELP stepguard_refusals_total Total steps or answers refused.",
            "# TYPE stepguard_refusals_total counter",
            f"stepguard_refusals_total {s['refused']}",
            "# HELP stepguard_overrules_total Total tool-rule refusals overruled by model.",
            "# TYPE stepguard_overrules_total counter",
            f"stepguard_overrules_total {s['overruled']}",
            "# HELP stepguard_errors_total Total failed/skipped checks.",
            "# TYPE stepguard_errors_total counter",
            f"stepguard_errors_total {s['errors']}",
            "# HELP stepguard_check_latency_ms Check latency percentiles in milliseconds.",
            "# TYPE stepguard_check_latency_ms gauge",
            f'stepguard_check_latency_ms{{quantile="0.5"}} {s["check_ms"]["p50"]}',
            f'stepguard_check_latency_ms{{quantile="0.9"}} {s["check_ms"]["p90"]}',
            f'stepguard_check_latency_ms{{quantile="1.0"}} {s["check_ms"]["max"]}',
            "# HELP stepguard_tokens_total Cumulative tokens by category.",
            "# TYPE stepguard_tokens_total counter",
            f'stepguard_tokens_total{{kind="main_prompt"}} {s["tokens"]["main_prompt"]}',
            f'stepguard_tokens_total{{kind="main_completion"}} {s["tokens"]["main_completion"]}',
            f'stepguard_tokens_total{{kind="hidden_retry"}} {s["tokens"]["hidden_retry"]}',
            f'stepguard_tokens_total{{kind="classifier_prompt"}} {s["tokens"]["classifier_prompt"]}',
            f'stepguard_tokens_total{{kind="classifier_completion"}} {s["tokens"]["classifier_completion"]}',
            "# HELP stepguard_known_cache_entries Number of cached static rule classifications.",
            "# TYPE stepguard_known_cache_entries gauge",
            f"stepguard_known_cache_entries {s['cache']['size']}",
        ]
        return "\n".join(lines) + "\n"
