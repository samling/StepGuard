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
from dataclasses import asdict, dataclass

logger = logging.getLogger("stepguard")


def stable_digest(*parts):
    """Deterministic SHA-256 prefix safe for persistence across restarts."""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:32]


@dataclass(frozen=True)
class RuleSource:
    source_type: str = "legacy"
    role: str = ""
    skill: str = ""
    source_path: str = ""
    version: str = ""

    def cache_key(self, *parts):
        return stable_digest(self.source_type, self.role, self.skill, self.source_path, self.version, *parts)

    def identity_key(self, *parts):
        """Source identity without its content version, for classifications that depend only on the line."""
        return stable_digest(self.source_type, self.role, self.skill, self.source_path, *parts)

    @classmethod
    def from_record(cls, record):
        """Select the stable identity, excluding per-trace reasons, outcomes and costs."""
        return cls(record.get("source_type", "legacy"), record.get("role", ""), record.get("skill", ""),
                   record.get("source_path", ""), record.get("version", ""))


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

    def __init__(self, conn_fn, lock: threading.RLock, capacity=32768, on_change=None):
        self._conn_fn = conn_fn
        self._lock = lock
        self.capacity = max(1, int(capacity))
        self._on_change = on_change
        self._mem: OrderedDict[str, object] = OrderedDict()
        self._meta: dict[str, tuple[str, str, RuleSource]] = {}
        self._source_links: dict[str, dict[tuple[str, str], tuple[str, str]]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _notify(self, action: str, key: str = ""):
        callback = self._on_change
        if callback is not None:
            with suppress(Exception):
                callback(action, key)

    def _load(self):
        conn = self._conn_fn()
        if conn is None:
            return
        with self._lock:
            try:
                rows = conn.execute(
                    "SELECT key, value, kind, preview, source_type, role, skill, source_path, version "
                    "FROM known_cache ORDER BY touched ASC"
                ).fetchall()
                for k, raw, kind, preview, *source in rows[-self.capacity:]:
                    try:
                        self._mem[k] = json.loads(raw)
                        self._meta[k] = (kind or "", preview or "", RuleSource(*source))
                    except ValueError:
                        continue
                with suppress(sqlite3.Error):
                    for k, stype, role, skill, spath in conn.execute(
                        "SELECT key, source_type, role, skill, source_path FROM known_cache_sources"
                    ).fetchall():
                        if k in self._mem:
                            self._source_links.setdefault(k, {})[(stype or "", skill or "")] = (
                                role or "",
                                spath or "",
                            )
            except sqlite3.Error as exc:
                logger.warning("known_cache=load_failed cause=%s", type(exc).__name__)

    def reload(self):
        """Reload entries after another process invalidates or clears the cache."""
        with self._lock:
            self._mem.clear()
            self._meta.clear()
            self._source_links.clear()
            self._load()

    def _collect_new_links_locked(self, pairs) -> list[tuple[str, str, str, str, str]]:
        """Record new (key, source_type, skill) associations in memory and return rows to persist."""
        to_insert = []
        for k, source in pairs:
            if not source or source.source_type == "legacy" or k not in self._mem:
                continue
            links = self._source_links.setdefault(k, {})
            link_key = (source.source_type, source.skill)
            if link_key not in links:
                links[link_key] = (source.role, source.source_path)
                to_insert.append((k, source.source_type, source.role, source.skill, source.source_path))
        return to_insert

    def __contains__(self, key):
        return key in self.lookup_keys([key])

    def lookup_keys(self, keys, sources_by_key=None):
        """Count one probe per classification. Batch the disk writes for a prompt."""
        keys = set(keys)
        with self._lock:
            hits = {k for k in keys if k in self._mem}
            for k in hits:
                self._mem.move_to_end(k)
            misses = len(keys) - len(hits)
            self.hits += len(hits)
            self.misses += misses
            new_links = []
            if sources_by_key and hits:
                pairs = [
                    (k, src)
                    for k in hits
                    for src in (sources_by_key.get(k) or ())
                ]
                new_links = self._collect_new_links_locked(pairs)
            conn = self._conn_fn()
            if keys and conn is not None:
                now = time.time()
                try:
                    with conn:
                        hit_keys = list(hits)
                        conn.execute(
                            "UPDATE known_cache SET hits=hits+1, last_used=?, touched=? "
                            "WHERE key IN (SELECT value FROM json_each(?))",
                            (now, now, json.dumps(hit_keys)),
                        )
                        conn.execute("UPDATE cache_revision SET hits=hits+?, misses=misses+? WHERE id=1",
                                     (len(hits), misses))
                        if new_links:
                            conn.executemany(
                                "INSERT OR IGNORE INTO known_cache_sources "
                                "(key, source_type, role, skill, source_path) VALUES (?, ?, ?, ?, ?)",
                                new_links,
                            )
                except sqlite3.Error as exc:
                    logger.warning("known_cache=usage_failed cause=%s", type(exc).__name__)
            return hits

    def prune_stale(self, stale_cutoff, unused_cutoff=None):
        """Remove entries unused since stale_cutoff, and never-hit entries older than unused_cutoff."""
        unused_cutoff = stale_cutoff if unused_cutoff is None else unused_cutoff
        with self._lock:
            conn = self._conn_fn()
            if conn is None:
                return 0
            try:
                rows = conn.execute(
                    "SELECT key FROM known_cache "
                    "WHERE (hits = 0 AND touched < ?) OR (COALESCE(last_used, touched) < ?)",
                    (unused_cutoff, stale_cutoff),
                ).fetchall()
                if not rows:
                    return 0
                keys = [row[0] for row in rows]
                with conn:
                    conn.execute(
                        "DELETE FROM known_cache "
                        "WHERE (hits = 0 AND touched < ?) OR (COALESCE(last_used, touched) < ?)",
                        (unused_cutoff, stale_cutoff),
                    )
                    conn.execute(
                        "DELETE FROM known_cache_sources WHERE key IN (SELECT value FROM json_each(?))",
                        (json.dumps(keys),),
                    )
                for key in keys:
                    self._mem.pop(key, None)
                    self._meta.pop(key, None)
                    self._source_links.pop(key, None)
            except sqlite3.Error as exc:
                logger.warning("known_cache=prune_failed cause=%s", type(exc).__name__)
                return 0
        removed = len(keys)
        self._notify("prune", str(removed))
        return removed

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

    def set_with_meta(self, key, value, kind="", preview="", source=RuleSource()):
        self._put(key, value, kind, preview, source)

    def __setitem__(self, key, value):
        self._put(key, value, *self._meta.get(key, ("", "", RuleSource())))

    def _put(self, key, value, kind, preview, source):
        self.set_many([(key, value, kind, preview, source)])

    def set_many(self, entries, sources_by_key=None):
        """Persist one classifier batch, including provenance and evictions, atomically."""
        if not entries:
            return
        with self._lock:
            rows, links, evicted = [], [], []
            for key, value, kind, preview, source in entries:
                clean_preview = " ".join(str(preview or "").split())[:200]
                self._mem[key] = value
                self._mem.move_to_end(key)
                self._meta[key] = (kind, clean_preview, source)
                sources = (sources_by_key or {}).get(key) or [source]
                links.extend(self._collect_new_links_locked((key, src) for src in sources))
                rows.append((key, value, kind, clean_preview, time.time(), source.source_type,
                             source.role, source.skill, source.source_path, source.version))
            while len(self._mem) > self.capacity:
                old_k, _ = self._mem.popitem(last=False)
                self._meta.pop(old_k, None)
                self._source_links.pop(old_k, None)
                evicted.append((old_k,))
            conn = self._conn_fn()
            if conn is None:
                return
            try:
                with conn:
                    conn.executemany(
                        """INSERT INTO known_cache
                           (key, value, kind, preview, touched, source_type, role, skill, source_path, version)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                           ON CONFLICT(key) DO UPDATE SET value=excluded.value, kind=excluded.kind,
                           preview=excluded.preview, touched=excluded.touched""",
                        ((key, json.dumps(value, ensure_ascii=False), *rest) for key, value, *rest in rows),
                    )
                    if links:
                        conn.executemany(
                            "INSERT OR IGNORE INTO known_cache_sources "
                            "(key, source_type, role, skill, source_path) VALUES (?, ?, ?, ?, ?)",
                            links,
                        )
                    if evicted:
                        conn.executemany("DELETE FROM known_cache WHERE key = ?", evicted)
                        conn.executemany("DELETE FROM known_cache_sources WHERE key = ?", evicted)
            except (sqlite3.Error, TypeError, ValueError) as exc:
                logger.warning("known_cache=write_failed cause=%s", type(exc).__name__)

    def move_to_end(self, key, last=True):
        with self._lock:
            self._mem.move_to_end(key, last=last)

    def popitem(self, last=True):
        with self._lock:
            key, val = self._mem.popitem(last=last)
            self._meta.pop(key, None)
            self._source_links.pop(key, None)
            self._delete_db(key)
        self._notify("delete", key)
        return key, val

    def pop(self, key, *args):
        missing = object()
        with self._lock:
            existed = key in self._mem
            if existed:
                val = self._mem.pop(key)
            else:
                val = args[0] if args else missing
                # The admin service may not have this key in memory yet when the proxy wrote it.
                conn = self._conn_fn()
                if conn is not None:
                    with suppress(sqlite3.Error):
                        row = conn.execute("SELECT value FROM known_cache WHERE key = ?", (key,)).fetchone()
                        if row is not None:
                            existed = True
                            try:
                                val = json.loads(row[0])
                            except (TypeError, ValueError):
                                val = row[0]
            self._meta.pop(key, None)
            self._source_links.pop(key, None)
            if existed:
                self._delete_db(key)
        if existed:
            self._notify("delete", key)
        if val is missing:
            raise KeyError(key)
        return val

    def _delete_db(self, key):
        conn = self._conn_fn()
        if conn is not None:
            with suppress(sqlite3.Error):
                conn.execute("DELETE FROM known_cache WHERE key = ?", (key,))
                conn.execute("DELETE FROM known_cache_sources WHERE key = ?", (key,))
                conn.commit()

    def clear(self):
        with self._lock:
            self._mem.clear()
            self._meta.clear()
            self._source_links.clear()
            conn = self._conn_fn()
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.execute("DELETE FROM known_cache")
                    conn.execute("DELETE FROM known_cache_sources")
                    conn.commit()
        self._notify("clear")

    def skills(self):
        return list(self.skill_counts())

    def skill_counts(self):
        """Count entries a skill reset can remove. A legacy label alone gives a count of zero."""
        with self._lock:
            conn = self._conn_fn()
            if conn is None:
                counts: Counter = Counter()
                seen: set[str] = set()
                for key, (_, _, src) in self._meta.items():
                    if src.skill:
                        seen.add(src.skill)
                        if src.source_type != "legacy":
                            counts[src.skill] += 1
                    if src.source_type != "legacy":
                        for _, sk in self._source_links.get(key, ()):
                            if sk and sk != src.skill:
                                seen.add(sk)
                                counts[sk] += 1
                return {sk: counts[sk] for sk in sorted(seen)}
            return dict(conn.execute(
                "SELECT skill, COUNT(DISTINCT CASE WHEN is_current THEN key END) FROM ("
                "  SELECT skill, key, (source_type != 'legacy') AS is_current "
                "  FROM known_cache WHERE skill != '' "
                "  UNION "
                "  SELECT s.skill, s.key, 1 AS is_current "
                "  FROM known_cache_sources s "
                "  JOIN known_cache k ON k.key = s.key "
                "  WHERE s.skill != '' AND k.source_type != 'legacy'"
                ") GROUP BY skill ORDER BY skill"
            ))

    def label_legacy(self, key, skill):
        """Annotate one pre-upgrade entry. Its old key can never satisfy a current lookup."""
        with self._lock:
            conn = self._conn_fn()
            with conn:
                changed = conn.execute(
                    "UPDATE known_cache SET skill=? WHERE key=? AND source_type='legacy'", (skill, key)
                ).rowcount
                if not changed:
                    return False
                conn.execute("UPDATE cache_revision SET rev=rev+1 WHERE id=1")
            if key in self._meta:
                kind, preview, _ = self._meta[key]
                self._meta[key] = kind, preview, RuleSource(skill=skill)
        self._notify("label", key)
        return True

    def invalidate_skill(self, skill):
        """Keep historical labels separate from the skill's guide and reference cache."""
        if not skill or not skill.strip():
            raise ValueError("A skill name is required")
        with self._lock:
            conn = self._conn_fn()
            with conn:
                rows = conn.execute(
                    "SELECT DISTINCT k.key FROM known_cache k "
                    "LEFT JOIN known_cache_sources s ON s.key = k.key "
                    "WHERE k.source_type != 'legacy' AND (k.skill = ? OR s.skill = ?)",
                    (skill, skill),
                ).fetchall()
                keys = [row[0] for row in rows]
                count = len(keys)
                if keys:
                    encoded = json.dumps(keys)
                    conn.execute(
                        "DELETE FROM known_cache WHERE key IN (SELECT value FROM json_each(?))",
                        (encoded,),
                    )
                    conn.execute(
                        "DELETE FROM known_cache_sources WHERE key IN (SELECT value FROM json_each(?))",
                        (encoded,),
                    )
                    conn.execute("UPDATE cache_revision SET rev=rev+1 WHERE id=1")
            if count:
                self.reload()
        if count:
            self._notify("invalidate_skill", skill)
        return count

    def clear_legacy(self):
        return self._remove_entries("DELETE FROM known_cache WHERE source_type = 'legacy'", (), "clear_legacy")

    def _remove_entries(self, statement, params, action, skill=""):
        with self._lock:
            conn = self._conn_fn()
            with conn:
                count = conn.execute(statement, params).rowcount
                if count:
                    conn.execute("UPDATE cache_revision SET rev=rev+1 WHERE id=1")
            if count:
                self.reload()
        if count:
            self._notify(action, skill)
        return count

    def search(self, query="", kind="", non_empty_only=False, limit=100, *, skill="", source_type=""):
        q = (query or "").strip().lower()
        kfilter = (kind or "").strip().lower()
        conn = self._conn_fn()
        items = []
        with self._lock:
            if conn is not None:
                sql = ("SELECT k.key, k.value, k.kind, k.preview, k.touched, k.hits, k.last_used, "
                       "k.source_type, k.role, k.skill, k.source_path, k.version FROM known_cache k WHERE 1=1")
                params = []
                if source_type == "legacy":
                    sql += " AND k.source_type = 'legacy'"
                    if skill:
                        sql += " AND k.skill = ?"
                        params.append(skill)
                else:
                    if source_type == "current":
                        sql += " AND k.source_type != 'legacy'"
                    if skill or (source_type and source_type != "current"):
                        direct_parts = []
                        direct_params = []
                        link_parts = ["s.key = k.key"]
                        link_params = []
                        if skill:
                            direct_parts.append("k.skill = ?")
                            direct_params.append(skill)
                            link_parts.append("s.skill = ?")
                            link_params.append(skill)
                        if source_type and source_type != "current":
                            direct_parts.append("k.source_type = ?")
                            direct_params.append(source_type)
                            link_parts.append("s.source_type = ?")
                            link_params.append(source_type)
                        sql += (
                            f" AND (({' AND '.join(direct_parts)}) OR "
                            f"(k.source_type != 'legacy' AND EXISTS (SELECT 1 FROM known_cache_sources s "
                            f"WHERE {' AND '.join(link_parts)})))"
                        )
                        params.extend(direct_params)
                        params.extend(link_params)
                if kfilter:
                    sql += " AND lower(k.kind) = ?"
                    params.append(kfilter)
                if q:
                    like = f"%{q}%"
                    sql += (
                        " AND (lower(k.preview) LIKE ? OR lower(k.value) LIKE ? OR k.key LIKE ? "
                        "OR lower(k.skill) LIKE ? OR lower(k.source_path) LIKE ? "
                        "OR EXISTS (SELECT 1 FROM known_cache_sources s WHERE s.key = k.key "
                        "AND (lower(s.skill) LIKE ? OR lower(s.source_path) LIKE ?)))"
                    )
                    params.extend([like] * 7)
                if non_empty_only:
                    sql += " AND k.value NOT IN ('[]', '{}', 'false', 'null')"
                sql += " ORDER BY k.touched DESC"
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(max(1, min(5000, int(limit))))
                rows = conn.execute(sql, params).fetchall()
                link_overrides = {}
                if rows and (skill or (source_type and source_type not in ("", "current", "legacy"))):
                    l_sql = "SELECT key, source_type, role, skill, source_path FROM known_cache_sources WHERE key IN (SELECT value FROM json_each(?))"
                    l_params = [json.dumps([r[0] for r in rows])]
                    if skill:
                        l_sql += " AND skill = ?"
                        l_params.append(skill)
                    if source_type and source_type not in ("", "current", "legacy"):
                        l_sql += " AND source_type = ?"
                        l_params.append(source_type)
                    for lk, lstype, lrole, lskill, lspath in conn.execute(l_sql, l_params).fetchall():
                        link_overrides.setdefault(lk, (lstype, lrole, lskill, lspath))
                for k, raw, knd, prev, touched, hits, last_used, *source in rows:
                    with suppress(ValueError):
                        src = RuleSource(*source)
                        if k in link_overrides and src.source_type != "legacy":
                            lstype, lrole, lskill, lspath = link_overrides[k]
                            src = RuleSource(lstype, lrole, lskill, lspath, src.version)
                        items.append(
                            {
                                "key": k,
                                "kind": knd or "",
                                "preview": prev or "",
                                "value": json.loads(raw),
                                "touched": touched,
                                "hits": hits,
                                "last_used": last_used,
                                **asdict(src),
                            }
                        )
            else:
                for k in reversed(list(self._mem.keys())):
                    val = self._mem[k]
                    knd, prev, source = self._meta[k]
                    if source_type == "legacy":
                        if source.source_type != "legacy" or (skill and source.skill != skill):
                            continue
                        display = source
                    else:
                        if source_type == "current" and source.source_type == "legacy":
                            continue
                        display = source
                        if skill or (source_type and source_type != "current"):
                            direct_ok = (not skill or source.skill == skill) and (
                                source_type in ("", "current") or source.source_type == source_type
                            )
                            if not direct_ok:
                                matched_link = None
                                if source.source_type != "legacy":
                                    for (lstype, lskill), (lrole, lspath) in self._source_links.get(k, {}).items():
                                        if (not skill or lskill == skill) and (
                                            source_type in ("", "current") or lstype == source_type
                                        ):
                                            matched_link = RuleSource(lstype, lrole, lskill, lspath, source.version)
                                            break
                                if matched_link is None:
                                    continue
                                display = matched_link
                    if kfilter and knd.lower() != kfilter:
                        continue
                    if non_empty_only and val in ([], {}, False, None):
                        continue
                    raw = json.dumps(val, ensure_ascii=False)
                    if q and q not in prev.lower() and q not in raw.lower() and q not in k:
                        continue
                    items.append({"key": k, "kind": knd, "preview": prev, "value": val,
                                  "touched": 0.0, "hits": 0, "last_used": None, **asdict(display)})
                    if limit is not None and len(items) >= limit:
                        break
        return items

    def stats(self):
        with self._lock:
            hits, misses = self.hits, self.misses
            # In the separate admin process the DB is the source of truth for cache contents.
            conn = self._conn_fn()
            groups = None
            if conn is not None:
                with suppress(sqlite3.Error):
                    hits, misses = conn.execute("SELECT hits, misses FROM cache_revision WHERE id=1").fetchone()
                    groups = conn.execute(
                        "SELECT kind, source_type = 'legacy' AS is_legacy, COUNT(*), "
                        "COUNT(CASE WHEN value NOT IN ('[]', '{}', 'false', 'null') THEN 1 END) "
                        "FROM known_cache GROUP BY kind, is_legacy"
                    ).fetchall()
            if groups is None:
                groups = (
                    (kind, source.source_type == "legacy", 1, self._mem[key] not in ([], {}, False, None))
                    for key, (kind, _, source) in self._meta.items()
                )
            by_kind = Counter()
            total = non_empty = legacy = current_non_empty = 0
            for kind, is_legacy, count, results in groups:
                by_kind[kind or "unlabeled"] += count
                total += count
                non_empty += results
                if is_legacy:
                    legacy += count
                else:
                    current_non_empty += results
            lookups = hits + misses
            return {
                "size": total,
                "capacity": self.capacity,
                "non_empty": non_empty,
                "legacy": legacy,
                "current_non_empty": current_non_empty,
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hits / lookups, 4) if lookups else None,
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

CREATE TABLE IF NOT EXISTS known_cache_sources (
    key TEXT NOT NULL,
    source_type TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    skill TEXT NOT NULL DEFAULT '',
    source_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (key, source_type, skill)
);
CREATE INDEX IF NOT EXISTS idx_kcs_skill ON known_cache_sources(skill);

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
    error TEXT,
    rule_sources_json TEXT NOT NULL DEFAULT '{}',
    classifier_sources_json TEXT NOT NULL DEFAULT '[]',
    check_tier TEXT NOT NULL DEFAULT '',
    tier_details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_traces_model ON traces(model, created_at);
CREATE INDEX IF NOT EXISTS idx_traces_broken ON traces(broken_count, created_at);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_created ON events(created_at);

CREATE TABLE IF NOT EXISTS cache_revision (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    rev INTEGER NOT NULL
);
INSERT OR IGNORE INTO cache_revision (id, rev) VALUES (1, 0);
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
        cache_unused_days=1,
    ):
        self.db_path = (db_path or "").strip()
        self.trace_retention_days = max(1, int(trace_retention_days))
        self.max_traces = max(100, int(max_traces))
        self.cache_unused_days = max(1, int(cache_unused_days))
        self.jsonl_mirror_path = (jsonl_mirror_path or "").strip()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self.bus = EventBus()
        self._writes_since_prune = 0
        self._open()
        self._cache_rev = self._read_cache_revision()
        self.known = KnownCache(
            lambda: self._conn,
            self._lock,
            capacity=known_capacity,
            on_change=self._on_cache_change,
        )

    def _read_cache_revision(self) -> int:
        with self._lock:
            if self._conn is None:
                return 0
            with suppress(sqlite3.Error):
                row = self._conn.execute("SELECT rev FROM cache_revision WHERE id = 1").fetchone()
                if row:
                    return int(row[0] or 0)
        return 0

    def _bump_cache_revision(self) -> None:
        with self._lock:
            if self._conn is None:
                return
            with suppress(sqlite3.Error):
                self._conn.execute(
                    "INSERT INTO cache_revision (id, rev) VALUES (1, 1) "
                    "ON CONFLICT(id) DO UPDATE SET rev = rev + 1"
                )
                self._conn.commit()
                self._cache_rev = self._read_cache_revision()

    def sync_known(self) -> bool:
        """Reload the in-memory KNOWN cache when an admin process changed it."""
        rev = self._read_cache_revision()
        if rev != self._cache_rev:
            self._cache_rev = rev
            self.known.reload()
            return True
        return False

    def _on_cache_change(self, action: str, key: str = "") -> None:
        if action in ("delete", "clear", "prune"):
            self._bump_cache_revision()
        self._publish(
            {
                "type": "cache",
                "action": action,
                ("skill" if action == "invalidate_skill" else "key"): key,
                "ts": time.time(),
                "stats": self.known.stats(),
            }
        )

    def _publish(self, event: dict) -> None:
        """Publish to local subscribers and persist for admin processes watching the same DB."""
        event_id = None
        with self._lock:
            if self._conn is not None:
                try:
                    cur = self._conn.execute(
                        "INSERT INTO events (created_at, payload) VALUES (?, ?)",
                        (time.time(), json.dumps(event, ensure_ascii=False)),
                    )
                    event_id = cur.lastrowid
                    self._conn.commit()
                except (sqlite3.Error, TypeError, ValueError) as exc:
                    logger.warning("events=write_failed cause=%s", type(exc).__name__)
        local = {**event, "_eid": int(event_id)} if event_id is not None else event
        self.bus.publish(local)

    def latest_event_id(self) -> int:
        with self._lock:
            if self._conn is None:
                return 0
            with suppress(sqlite3.Error):
                row = self._conn.execute("SELECT MAX(id) FROM events").fetchone()
                if row:
                    return int(row[0] or 0)
        return 0

    def poll_events(self, after_id: int = 0, limit: int = 200) -> list[dict]:
        with self._lock:
            if self._conn is None:
                return []
            with suppress(sqlite3.Error):
                rows = self._conn.execute(
                    "SELECT id, payload FROM events WHERE id > ? ORDER BY id ASC LIMIT ?",
                    (int(after_id), max(1, min(1000, int(limit)))),
                ).fetchall()
                out = []
                for eid, raw in rows:
                    with suppress(ValueError):
                        event = json.loads(raw)
                        if isinstance(event, dict):
                            event["_eid"] = int(eid)
                            out.append(event)
                return out
        return []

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
        # Both services can start against the same pre-upgrade database.
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            for table, fields in {
                "traces": {
                    "finish_reason": "TEXT NOT NULL DEFAULT ''",
                    "rule_sources_json": "TEXT NOT NULL DEFAULT '{}'",
                    "classifier_sources_json": "TEXT NOT NULL DEFAULT '[]'",
                    "check_tier": "TEXT NOT NULL DEFAULT ''",
                    "tier_details_json": "TEXT NOT NULL DEFAULT '{}'",
                },
                "known_cache": {
                    "source_type": "TEXT NOT NULL DEFAULT 'legacy'",
                    "role": "TEXT NOT NULL DEFAULT ''",
                    "skill": "TEXT NOT NULL DEFAULT ''",
                    "source_path": "TEXT NOT NULL DEFAULT ''",
                    "version": "TEXT NOT NULL DEFAULT ''",
                    "hits": "INTEGER NOT NULL DEFAULT 0",
                    "last_used": "REAL",
                },
                "cache_revision": {"hits": "INTEGER NOT NULL DEFAULT 0", "misses": "INTEGER NOT NULL DEFAULT 0"},
            }.items():
                cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
                for name, definition in fields.items():
                    if name not in cols:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_known_skill ON known_cache(skill)")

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
        rule_sources = {
            line: [{**s, "source_id": RuleSource.from_record(s).cache_key()} for s in sources]
            for line, sources in (row.get("rule_sources") or {}).items()
        }
        classifier_sources = row.get("classifier_sources") or []
        if classifier_sources:
            row = dict(row)
            for field in ("calls", "prompt_tokens", "completion_tokens", "cached_tokens"):
                row[f"classifier_{field}"] = sum(u[field] for u in classifier_sources)
        why = row.get("why") or []
        reasons = row.get("reasons") or {}
        second_calls = row.get("second_calls")
        raw_broken = row.get("broken_count")
        broken_count = len(broken_lines) if raw_broken is None else int(raw_broken)
        check_tier = str(row.get("check_tier") or "")[:20]
        tier_details = row.get("tier_details") or {}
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
            broken_count,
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
            json.dumps(rule_sources, ensure_ascii=False),
            json.dumps(classifier_sources, ensure_ascii=False),
            check_tier,
            json.dumps(tier_details, ensure_ascii=False),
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
                        workflow_stage, workflow_notices, finish_reason, error, rule_sources_json,
                        classifier_sources_json, check_tier, tier_details_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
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
            with suppress(OSError), open(self.jsonl_mirror_path, "a", encoding="utf-8") as fh:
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
                                "rule_sources": rule_sources,
                                "classifier_sources": classifier_sources,
                                "check_tier": check_tier,
                                "tier_details": tier_details,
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
            "rule_sources": rule_sources,
            "second_calls": second_calls,
            "overruled": bool(payload[18]),
            "check_ms": payload[19],
            "total_ms": payload[20],
            "classifier_calls": payload[21],
            "classifier_sources": classifier_sources,
            "check_tier": check_tier,
            "tier_details": tier_details,
            "hidden_retry_tokens": payload[27],
            "finish_reason": payload[32],
            "error": payload[33],
        }
        self._publish(event)
        return trace_id

    def record_shadow(self, trace_id: int, details: dict):
        """Attach the background verdict only to the original retained trace."""
        with self._lock:
            if self._conn is not None:
                with self._conn:
                    self._conn.execute(
                        "UPDATE traces SET tier_details_json=json_set(tier_details_json, '$.shadow', json(?)) "
                        "WHERE id=?",
                        (json.dumps(details), trace_id),
                    )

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
                self._conn.execute("DELETE FROM events WHERE created_at < ?", (cutoff,))
                self._conn.execute(
                    "DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 5000)"
                )
                self._conn.commit()
        now = time.time()
        self.known.prune_stale(cutoff, now - self.cache_unused_days * 86400)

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
        rec = dict(zip(cols, vals, strict=True))
        for src, dst in (
            ("calls_json", "calls"),
            ("broken_lines_json", "broken_lines"),
            ("rule_sources_json", "rule_sources"),
            ("classifier_sources_json", "classifier_sources"),
            ("why_json", "why"),
            ("reasons_json", "reasons"),
            ("second_calls_json", "second_calls"),
            ("tier_details_json", "tier_details"),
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

    def latest_skill_traces(self):
        """Include catalog, manually labeled and classifier sources even after cache eviction."""
        with self._lock:
            conn = self._conn
            if conn is None:
                return {}
            rows = conn.execute("""
                WITH sources AS (
                    SELECT t.id, s.value AS source
                    FROM traces t, json_each(t.rule_sources_json) line, json_each(line.value) s
                    WHERE t.rule_sources_json != '{}'
                    UNION ALL
                    SELECT t.id, s.value AS source
                    FROM traces t, json_each(t.classifier_sources_json) s
                    WHERE t.classifier_sources_json != '[]'
                )
                SELECT json_extract(source, '$.skill') AS skill, max(id),
                       json_extract(source, '$.source_type')
                FROM sources WHERE json_extract(source, '$.skill') != ''
                GROUP BY skill
            """)
            # SQLite takes the other columns from a row with the maximum id.
            return {name: {"id": tid, "source_type": kind} for name, tid, kind in rows}

    def label_legacy_rule(self, trace_id, line, skill):
        """A label belongs to one occurrence, never to every rule with the same wording."""
        with self._lock:
            conn = self._conn
            if conn is None:
                return False
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT broken_lines_json, rule_sources_json FROM traces WHERE id=?", (trace_id,)
                ).fetchone()
                if not row:
                    return False
                try:
                    broken = json.loads(row[0])
                    sources = json.loads(row[1])
                except (TypeError, ValueError):
                    return False
                if line not in broken:
                    return False
                if any(s.get("source_type") != "manual" for s in sources.get(line, [])):
                    return False
                if skill:
                    source = RuleSource("manual", skill=skill)
                    sources[line] = [{**asdict(source), "source_id": source.cache_key()}]
                else:
                    sources.pop(line, None)
                conn.execute("UPDATE traces SET rule_sources_json=? WHERE id=?",
                             (json.dumps(sources, ensure_ascii=False), trace_id))
        self._publish({"type": "attribution", "id": trace_id})
        return True

    def _trace_filter(
        self,
        *,
        window_s=None,
        route="",
        model="",
        client="",
        session_id="",
        only_refused=False,
        rule_query="",
        skill="",
        source_id="",
        check_tier="",
    ):
        where, params = self._where(window_s, route, model, client, session_id, only_refused)
        if check_tier:
            where += " AND check_tier = ?"
            params.append(check_tier)
        if source_id == "legacy":
            # A single trace may contain both labeled and unlabeled legacy rules.
            where += """ AND EXISTS (SELECT 1 FROM json_each(broken_lines_json) AS rule
                         WHERE instr(lower(rule.value), ?) > 0 AND NOT EXISTS (
                           SELECT 1 FROM json_each(rule_sources_json) AS line
                           WHERE line.key=rule.value AND json_array_length(line.value)>0))"""
            params.append(rule_query.lower())
            if skill:
                where += " AND 0"
        elif skill or source_id:
            where += """ AND EXISTS (SELECT 1 FROM json_each(rule_sources_json) AS line,
                         json_each(line.value) AS src WHERE instr(lower(line.key), ?) > 0"""
            params.append(rule_query.lower())
            if skill:
                where += " AND json_extract(src.value, '$.skill') = ?"
                params.append(skill)
            if source_id:
                where += " AND json_extract(src.value, '$.source_id') = ?"
                params.append(source_id)
            where += ")"
        elif rule_query:
            where += " AND EXISTS (SELECT 1 FROM json_each(broken_lines_json) WHERE instr(lower(value), ?) > 0)"
            params.append(rule_query.lower())
        return where, params

    def count_traces(
        self,
        *,
        window_s=None,
        route="",
        model="",
        client="",
        session_id="",
        only_refused=False,
        rule_query="",
        skill="",
        source_id="",
        check_tier="",
    ) -> int:
        where, params = self._trace_filter(
            window_s=window_s,
            route=route,
            model=model,
            client=client,
            session_id=session_id,
            only_refused=only_refused,
            rule_query=rule_query,
            skill=skill,
            source_id=source_id,
            check_tier=check_tier,
        )
        with self._lock:
            conn = self._conn
            if conn is None:
                return 0
            # pi-lens-ignore: python-sql-injection
            row = conn.execute(f"SELECT COUNT(*) FROM traces WHERE {where}", params).fetchone()  # noqa: S608
        return int(row[0] or 0) if row else 0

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
        skill="",
        source_id="",
        check_tier="",
        limit=100,
        offset=0,
    ):
        where, params = self._trace_filter(
            window_s=window_s,
            route=route,
            model=model,
            client=client,
            session_id=session_id,
            only_refused=only_refused,
            rule_query=rule_query,
            skill=skill,
            source_id=source_id,
            check_tier=check_tier,
        )
        off = max(0, int(offset))
        sql = f"SELECT * FROM traces WHERE {where} ORDER BY created_at DESC, id DESC"  # noqa: S608
        query_params = [*params]
        if limit is None:
            if off:
                sql += " LIMIT -1 OFFSET ?"
                query_params.append(off)
        else:
            lim = max(1, min(500, int(limit)))
            sql += " LIMIT ? OFFSET ?"
            query_params.extend([lim, off])
        with self._lock:
            conn = self._conn
            if conn is None:
                return []
            # pi-lens-ignore: python-sql-injection
            cur = conn.execute(sql, query_params)
            cols = [d[0] for d in cur.description]
            return [self._decode_row(cols, row) for row in cur.fetchall()]

    def get_trace(self, trace_id: int):
        with self._lock:
            conn = self._conn
            if conn is None:
                return None
            cur = conn.execute("SELECT * FROM traces WHERE id = ?", (int(trace_id),))
            row = cur.fetchone()
            if not row:
                return None
            return self._decode_row([d[0] for d in cur.description], row)

    def _session_filter(self, *, window_s=None, route="", model="", client="", search=""):
        where, params = self._where(window_s, route, model, client)
        if search:
            where += " AND (lower(session_label) LIKE ? OR lower(model) LIKE ? OR lower(client) LIKE ?)"
            like = f"%{search.lower()}%"
            params.extend([like, like, like])
        return where, params

    def count_sessions(self, *, window_s=None, route="", model="", client="", search="") -> int:
        where, params = self._session_filter(
            window_s=window_s, route=route, model=model, client=client, search=search
        )
        with self._lock:
            conn = self._conn
            if conn is None:
                return 0
            # pi-lens-ignore: python-sql-injection
            row = conn.execute(
                # pi-lens-ignore: S608
                f"SELECT COUNT(DISTINCT session_id) FROM traces WHERE {where}", params
            ).fetchone()
        return int(row[0] or 0) if row else 0

    def list_sessions(
        self, *, window_s=None, route="", model="", client="", search="", limit=60, offset=0
    ):
        where, params = self._session_filter(
            window_s=window_s, route=route, model=model, client=client, search=search
        )
        off = max(0, int(offset))
        # pi-lens-ignore: S608
        sql = f"""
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
                """
        query_params = [*params]
        if limit is None:
            if off:
                sql += " LIMIT -1 OFFSET ?"
                query_params.append(off)
        else:
            lim = max(1, min(200, int(limit)))
            sql += " LIMIT ? OFFSET ?"
            query_params.extend([lim, off])
        with self._lock:
            conn = self._conn
            if conn is None:
                return []
            # pi-lens-ignore: python-sql-injection
            rows = conn.execute(sql, query_params).fetchall()
        cols = [
            "session_id", "session_label", "route", "model", "client", "started_at", "last_at",
            "checks", "refused", "overruled", "answer_holds", "errors", "total_check_ms",
            "main_completion_tokens", "hidden_retry_tokens", "classifier_tokens",
        ]
        out = []
        for r in rows:
            d = dict(zip(cols, r, strict=True))
            d["duration_s"] = round(max(0.0, (d["last_at"] or 0) - (d["started_at"] or 0)), 1)
            out.append(d)
        return out

    def top_rules(self, *, window_s=None, route="", model="", client="", limit=25, skill="", by_skill=False):
        where, params = self._where(window_s, route, model, client, only_refused=True)
        with self._lock:
            conn = self._conn
            # pi-lens-ignore: python-sql-injection
            rows = [] if conn is None else conn.execute(
                # pi-lens-ignore: S608
                f"""SELECT broken_lines_json, rule_sources_json, overruled, hidden_retry_tokens, check_ms,
                    classifier_prompt_tokens + classifier_completion_tokens, classifier_sources_json
                    FROM traces WHERE {where}""",
                params,
            ).fetchall()
        agg = {}
        for raw, sources, overruled, hidden, check_ms, tokens, usage in rows:
            with suppress(ValueError):
                by_line = json.loads(sources)
                direct_tokens = Counter()
                direct_calls = Counter()
                for u in json.loads(usage):
                    identity = u.get("skill") if by_skill else RuleSource.from_record(u)
                    direct_tokens[identity] += u["prompt_tokens"] + u["completion_tokens"]
                    direct_calls[identity] += u["calls"]
                # Count a trace once for each affected skill, even if several rules fired.
                groups = {}
                overrides = set()
                for rule in json.loads(raw or "[]"):
                    for outcome in by_line.get(rule) or [{}]:
                        source = RuleSource.from_record(outcome)
                        if (skill and source.skill != skill) or (by_skill and not source.skill):
                            continue
                        identity = source.skill if by_skill else source
                        key = identity if by_skill else (rule, identity)
                        groups[key] = identity
                        if outcome.get("overruled", overruled):
                            overrides.add(key)
                for key, identity in groups.items():
                    if key not in agg:
                        labels = {"skill": key} if by_skill else {"rule": key[0], **asdict(identity)}
                        if not by_skill:
                            labels["source_id"] = "legacy" if identity.source_type == "legacy" else identity.cache_key()
                        agg[key] = {**labels, "fires": 0, "overruled": 0, "obeyed": 0,
                                    "hidden_tokens": 0, "total_check_ms": 0, "classifier_tokens": 0,
                                    "source_classifier_tokens": 0, "source_classifier_calls": 0}
                    entry = agg[key]
                    entry["fires"] += 1
                    entry["overruled" if key in overrides else "obeyed"] += 1
                    entry["hidden_tokens"] += hidden
                    entry["total_check_ms"] += check_ms
                    entry["classifier_tokens"] += tokens
                    entry["source_classifier_tokens"] += direct_tokens[identity]
                    entry["source_classifier_calls"] += direct_calls[identity]
        ranked = sorted(agg.values(), key=lambda x: (-x["fires"], -x["overruled"]))[: max(1, min(100, int(limit)))]
        for e in ranked:
            e["overrule_rate"] = round(e["overruled"] / e["fires"], 3) if e["fires"] else 0.0
            e["avg_check_ms"] = round(e["total_check_ms"] / e["fires"]) if e["fires"] else 0
        return ranked

    def summary(self, *, window_s=86400, route="", model="", client=""):
        where, params = self._where(window_s, route, model, client)
        with self._lock:
            conn = self._conn
            # pi-lens-ignore: python-sql-injection
            rows = [] if conn is None else conn.execute(
                # pi-lens-ignore: S608
                f"""
                SELECT created_at, kind, broken_count, overruled, check_ms, total_ms,
                       classifier_calls, classifier_prompt_tokens, classifier_completion_tokens,
                       classifier_cached_tokens, main_prompt_tokens, main_completion_tokens,
                       hidden_retry_tokens, known_hits, known_misses, error, check_tier,
                       CASE WHEN tier_details_json LIKE '%"shadow"%'
                            THEN json_extract(tier_details_json, '$.shadow.outcome') END
                FROM traces
                WHERE {where}
                ORDER BY created_at ASC
                """,
                params,
            ).fetchall()
            facets = {
                "routes": [], "models": [], "clients": [],
            } if conn is None else {
                "routes": [r[0] for r in conn.execute("SELECT DISTINCT route FROM traces ORDER BY route").fetchall() if r[0]],
                "models": [r[0] for r in conn.execute("SELECT DISTINCT model FROM traces ORDER BY model").fetchall() if r[0]],
                "clients": [r[0] for r in conn.execute("SELECT DISTINCT client FROM traces ORDER BY client").fetchall() if r[0]],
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
        tier_counts = Counter(r[16] for r in checked if r[16])
        local_only = tier_counts.get("local", 0)
        s1_only = tier_counts.get("s1", 0)
        s1_to_s2 = tier_counts.get("s1_to_s2", 0)
        s2_only = tier_counts.get("s2", 0)
        s1_gated = s1_only + s1_to_s2
        fast = sum(1 for r in checked if r[16] == "s1" and not (r[2] or r[6] or r[15]))
        shadow = Counter(r[17] for r in checked if r[17])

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
                "p95": _percentile(check_dts, 0.95),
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
            "tiers": {
                "local": local_only,
                "s1": s1_only,
                "s1_to_s2": s1_to_s2,
                "s2": s2_only,
                "s1_only_rate": round(s1_only / s1_gated, 4) if s1_gated else None,
                "s1_fast_passes": fast,
                "s1_fast_pass_rate": round(fast / s1_gated, 4) if s1_gated else None,
            },
            "shadow": {
                "clear": shadow["clear"], "flagged": shadow["flagged"], "errors": shadow["error"],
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
            f'stepguard_check_latency_ms{{quantile="0.95"}} {s["check_ms"]["p95"]}',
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
            "# HELP stepguard_checks_by_tier_total Checked steps by execution tier (local, s1, s1_to_s2, s2).",
            "# TYPE stepguard_checks_by_tier_total counter",
            f'stepguard_checks_by_tier_total{{tier="local"}} {s["tiers"]["local"]}',
            f'stepguard_checks_by_tier_total{{tier="s1"}} {s["tiers"]["s1"]}',
            f'stepguard_checks_by_tier_total{{tier="s1_to_s2"}} {s["tiers"]["s1_to_s2"]}',
            f'stepguard_checks_by_tier_total{{tier="s2"}} {s["tiers"]["s2"]}',
        ]
        return "\n".join(lines) + "\n"
