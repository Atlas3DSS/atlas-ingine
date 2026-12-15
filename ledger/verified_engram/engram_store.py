#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""O(1) Exact + Normalized N-Gram Mutable Verified Engram SQLite CAS Ledger.

Provides:
- Exact-match Verified Ledger storage keyed on (namespace, entity_key) for O(1) lookup,
  strictly separating exact typed variables (kind="var", e.g., ports 443 vs 8443 — zero
  n-gram collision, immutable kind) from mutable factual/prose slots (kind in {"fact", "prose"})
  that may register normalized n-gram aliases.
- Atomic multi-connection optimistic CAS versioning (explicit BEGIN IMMEDIATE transactions,
  strict INSERT for v0->v1 and UPDATE ... WHERE version=? checking rowcount==1 for vN->vN+1)
  with zero silent overwrites (CASConflictError).
- Immutable SHA-256 hash-chained append-only rollback journal with instant version rollback
  (monotonic version bump preserving full history and restoring persisted n-gram aliases),
  field-level diff, whole-ledger + full-column live-row tamper verification, and fail-closed
  TamperDetectedError enforcement on read/write boundaries.
- Mandatory provenance fields, volatility-tiered TTL expiry, and bounded LRU eviction.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Iterator


VOLATILITY_DEFAULT_TTL_S: dict[str, int] = {
    "realtime": 60,
    "hourly": 3600,
    "daily": 86400,
    "weekly": 604800,
    "static": 31536000,
}

VALID_STATUSES = frozenset({"provisional", "verified"})
VALID_KINDS = frozenset({"fact", "var", "prose"})
VALID_VALUE_TYPES = frozenset({"str", "int", "float", "bool", "json", "prose"})
GENESIS_HASH = "0" * 64
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EngramStoreError(Exception):
    """Base error for Mutable Verified Engram ledger operations."""


class CASConflictError(EngramStoreError):
    """Raised when expected_version does not match the current CAS version."""


class ProvenanceError(EngramStoreError):
    """Raised when mandatory provenance or schema invariants are violated."""


class TamperDetectedError(EngramStoreError):
    """Raised when whole-ledger SHA-256 journal or live-row integrity verification fails."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def parse_utc_iso(ts: str) -> float:
    """Parse strict ISO-8601 UTC timestamp to UNIX epoch seconds."""
    if not isinstance(ts, str) or not ts.strip():
        raise ProvenanceError("fetched_utc must be a non-empty ISO-8601 UTC string")
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError as exc:
        raise ProvenanceError(f"Invalid ISO-8601 fetched_utc: {ts!r}") from exc
    if dt.tzinfo is None:
        raise ProvenanceError(f"fetched_utc must include timezone/Z suffix: {ts!r}")
    return dt.astimezone(timezone.utc).timestamp()


def format_utc_iso(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_ngram_key(text: str) -> str:
    """Normalize a query or alias into a deterministic canonical n-gram lookup key."""
    tokens = _TOKEN_RE.findall(text.lower())
    return " ".join(tokens)


def extract_ngrams(text: str, min_n: int = 2, max_n: int = 8) -> list[str]:
    """Generate deterministic normalized token n-grams (longest/most-specific first)."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return []
    out: list[str] = [" ".join(tokens)]
    seen = {out[0]}
    hi = min(len(tokens), max_n)
    for n in range(hi, min_n - 1, -1):
        for i in range(len(tokens) - n + 1):
            gram = " ".join(tokens[i : i + n])
            if gram not in seen:
                seen.add(gram)
                out.append(gram)
    return out


def validate_typed_value(canonical_value: str, value_type: str) -> Any:
    """Validate and decode canonical_value according to its declared value_type."""
    if value_type not in VALID_VALUE_TYPES:
        raise ProvenanceError(f"Invalid value_type: {value_type!r}")
    if not isinstance(canonical_value, str) or not canonical_value.strip():
        raise ProvenanceError("canonical_value must be a non-empty string")
    raw = canonical_value.strip()
    if value_type == "int":
        if not re.fullmatch(r"[+-]?[0-9]+", raw):
            raise ProvenanceError(f"Invalid int canonical_value: {canonical_value!r}")
        return int(raw)
    if value_type == "float":
        try:
            val = float(raw)
        except ValueError as exc:
            raise ProvenanceError(f"Invalid float canonical_value: {canonical_value!r}") from exc
        if val != val or val in (float("inf"), float("-inf")):
            raise ProvenanceError(f"Non-finite float canonical_value: {canonical_value!r}")
        return val
    if value_type == "bool":
        low = raw.lower()
        if low not in ("true", "false"):
            raise ProvenanceError(f"Invalid bool canonical_value: {canonical_value!r}")
        return low == "true"
    if value_type == "json":
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProvenanceError(f"Invalid json canonical_value: {canonical_value!r}") from exc
    return raw


@dataclass(frozen=True)
class EngramRecord:
    entity_key: str
    namespace: str
    kind: str
    canonical_value: str
    value_type: str
    source_url: str
    fetched_utc: str
    volatility_class: str
    ttl_s: int
    excerpt_sha256: str
    corroboration_count: int
    status: str
    version: int
    headline: str
    story_group: str
    pinned: bool
    access_seq: int
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def typed_value(self) -> Any:
        return validate_typed_value(self.canonical_value, self.value_type)

    def age_seconds(self, now_s: float) -> float:
        return max(0.0, now_s - parse_utc_iso(self.fetched_utc))

    def ttl_remaining_s(self, now_s: float) -> float:
        return float(self.ttl_s) - self.age_seconds(now_s)

    def is_expired(self, now_s: float) -> bool:
        return self.age_seconds(now_s) >= float(self.ttl_s)


@dataclass(frozen=True)
class LookupResult:
    hit: bool
    fresh: bool
    expired: bool
    match_mode: str  # "exact" | "ngram_alias" | "miss"
    record: EngramRecord | None
    latency_ms: float


class EngramStore:
    """SQLite CAS Verified Ledger with atomic BEGIN IMMEDIATE, tamper checks, TTL, and LRU."""

    def __init__(
        self,
        db_path: str | Path,
        max_entries: int = 2048,
        now_fn: Callable[[], float] | None = None,
        busy_timeout_ms: int = 5000,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = int(max_entries)
        self._now = now_fn if now_fn is not None else time.time
        # Explicit isolation_level=None guarantees BEGIN IMMEDIATE acquires write lock before SELECT.
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=max(1.0, busy_timeout_ms / 1000.0),
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "EngramStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def _read_tx(self) -> Iterator[None]:
        if self._conn.in_transaction:
            yield
            return
        self._conn.execute("BEGIN DEFERRED")
        try:
            yield
        finally:
            if self._conn.in_transaction:
                self._conn.execute("COMMIT")

    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def _init_schema(self) -> None:
        with self._write_tx():
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS engrams (
                    namespace TEXT NOT NULL,
                    entity_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    canonical_value TEXT NOT NULL,
                    value_type TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    fetched_utc TEXT NOT NULL,
                    volatility_class TEXT NOT NULL,
                    ttl_s INTEGER NOT NULL,
                    excerpt_sha256 TEXT NOT NULL,
                    corroboration_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    headline TEXT NOT NULL,
                    story_group TEXT NOT NULL,
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    access_seq INTEGER NOT NULL,
                    entry_hash TEXT NOT NULL,
                    PRIMARY KEY (namespace, entity_key)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_engrams_lru
                    ON engrams (pinned, access_seq)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ngram_aliases (
                    namespace TEXT NOT NULL,
                    ngram_key TEXT NOT NULL,
                    entity_key TEXT NOT NULL,
                    PRIMARY KEY (namespace, ngram_key),
                    FOREIGN KEY (namespace, entity_key)
                        REFERENCES engrams(namespace, entity_key)
                        ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS journal (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    op TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    entity_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    prev_version INTEGER NOT NULL,
                    new_version INTEGER NOT NULL,
                    canonical_value TEXT NOT NULL,
                    value_type TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    fetched_utc TEXT NOT NULL,
                    volatility_class TEXT NOT NULL,
                    ttl_s INTEGER NOT NULL,
                    excerpt_sha256 TEXT NOT NULL,
                    corroboration_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    story_group TEXT NOT NULL,
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    pinned INTEGER NOT NULL,
                    recorded_utc TEXT NOT NULL,
                    prev_entry_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            self._conn.execute("INSERT OR IGNORE INTO meta (k, v) VALUES ('access_counter', '0')")

    def _next_access_seq(self) -> int:
        row = self._conn.execute("SELECT v FROM meta WHERE k='access_counter'").fetchone()
        nxt = int(row["v"]) + 1
        self._conn.execute("UPDATE meta SET v=? WHERE k='access_counter'", (str(nxt),))
        return nxt

    def _tail_hash(self) -> str:
        row = self._conn.execute("SELECT entry_hash FROM journal ORDER BY seq DESC LIMIT 1").fetchone()
        return str(row["entry_hash"]) if row is not None else GENESIS_HASH

    @staticmethod
    def _compute_journal_hash(payload: dict[str, Any]) -> str:
        return sha256_text(canonical_json(payload))

    @staticmethod
    def _normalized_aliases(key_clean: str, kind: str, aliases: list[str] | None) -> list[str]:
        if kind == "var":
            return []
        alias_keys: set[str] = set()
        base_norm = normalize_ngram_key(key_clean)
        if base_norm:
            alias_keys.add(base_norm)
        for al in aliases or []:
            al_norm = normalize_ngram_key(al)
            if al_norm:
                alias_keys.add(al_norm)
        return sorted(alias_keys)

    def _sync_ngram_aliases(self, namespace: str, entity_key: str, kind: str, alias_keys: list[str]) -> None:
        self._conn.execute(
            "DELETE FROM ngram_aliases WHERE namespace=? AND entity_key=?",
            (namespace, entity_key),
        )
        if kind not in ("fact", "prose"):
            return
        for ak in alias_keys:
            self._conn.execute(
                """
                INSERT INTO ngram_aliases (namespace, ngram_key, entity_key)
                VALUES (?, ?, ?)
                ON CONFLICT(namespace, ngram_key) DO UPDATE SET entity_key=excluded.entity_key
                """,
                (namespace, ak, entity_key),
            )

    def _append_journal(
        self,
        *,
        op: str,
        namespace: str,
        entity_key: str,
        kind: str,
        prev_version: int,
        new_version: int,
        canonical_value: str,
        value_type: str,
        source_url: str,
        fetched_utc: str,
        volatility_class: str,
        ttl_s: int,
        excerpt_sha256: str,
        corroboration_count: int,
        status: str,
        headline: str,
        story_group: str,
        aliases_json: str,
        pinned: int,
    ) -> str:
        prev_hash = self._tail_hash()
        recorded_utc = format_utc_iso(self._now())
        body = {
            "op": op,
            "namespace": namespace,
            "entity_key": entity_key,
            "kind": kind,
            "prev_version": prev_version,
            "new_version": new_version,
            "canonical_value": canonical_value,
            "value_type": value_type,
            "source_url": source_url,
            "fetched_utc": fetched_utc,
            "volatility_class": volatility_class,
            "ttl_s": ttl_s,
            "excerpt_sha256": excerpt_sha256,
            "corroboration_count": corroboration_count,
            "status": status,
            "headline": headline,
            "story_group": story_group,
            "aliases_json": aliases_json,
            "pinned": pinned,
            "recorded_utc": recorded_utc,
            "prev_entry_hash": prev_hash,
        }
        entry_hash = self._compute_journal_hash(body)
        self._conn.execute(
            """
            INSERT INTO journal (
                op, namespace, entity_key, kind, prev_version, new_version,
                canonical_value, value_type, source_url, fetched_utc,
                volatility_class, ttl_s, excerpt_sha256, corroboration_count,
                status, headline, story_group, aliases_json, pinned, recorded_utc,
                prev_entry_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                op, namespace, entity_key, kind, prev_version, new_version,
                canonical_value, value_type, source_url, fetched_utc,
                volatility_class, ttl_s, excerpt_sha256, corroboration_count,
                status, headline, story_group, aliases_json, pinned, recorded_utc,
                prev_hash, entry_hash,
            ),
        )
        return entry_hash

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> EngramRecord:
        return EngramRecord(
            entity_key=str(row["entity_key"]),
            namespace=str(row["namespace"]),
            kind=str(row["kind"]),
            canonical_value=str(row["canonical_value"]),
            value_type=str(row["value_type"]),
            source_url=str(row["source_url"]),
            fetched_utc=str(row["fetched_utc"]),
            volatility_class=str(row["volatility_class"]),
            ttl_s=int(row["ttl_s"]),
            excerpt_sha256=str(row["excerpt_sha256"]),
            corroboration_count=int(row["corroboration_count"]),
            status=str(row["status"]),
            version=int(row["version"]),
            headline=str(row["headline"]),
            story_group=str(row["story_group"]),
            pinned=bool(row["pinned"]),
            access_seq=int(row["access_seq"]),
            entry_hash=str(row["entry_hash"]),
        )

    @staticmethod
    def _validate_provenance(
        *,
        entity_key: str,
        namespace: str,
        kind: str,
        canonical_value: str,
        value_type: str,
        source_url: str,
        fetched_utc: str,
        volatility_class: str,
        ttl_s: int | None,
        excerpt_sha256: str,
        corroboration_count: int,
        status: str,
    ) -> int:
        if not entity_key or not entity_key.strip():
            raise ProvenanceError("entity_key must be non-empty")
        if not namespace or not re.fullmatch(r"[a-zA-Z0-9_.-]+", namespace):
            raise ProvenanceError(f"Invalid namespace: {namespace!r}")
        if kind not in VALID_KINDS:
            raise ProvenanceError(f"Invalid kind: {kind!r}")
        validate_typed_value(canonical_value, value_type)
        if not isinstance(source_url, str) or not (
            source_url.startswith("https://")
            or source_url.startswith("http://")
            or source_url.startswith("local://")
        ):
            raise ProvenanceError(f"Invalid source_url scheme: {source_url!r}")
        parse_utc_iso(fetched_utc)
        if volatility_class not in VOLATILITY_DEFAULT_TTL_S:
            raise ProvenanceError(f"Invalid volatility_class: {volatility_class!r}")
        eff_ttl = VOLATILITY_DEFAULT_TTL_S[volatility_class] if ttl_s is None else int(ttl_s)
        if eff_ttl <= 0:
            raise ProvenanceError(f"ttl_s must be positive, got {eff_ttl}")
        if not _HEX64_RE.fullmatch(excerpt_sha256):
            raise ProvenanceError(f"excerpt_sha256 must be 64 lowercase hex chars: {excerpt_sha256!r}")
        if corroboration_count < 1:
            raise ProvenanceError(f"corroboration_count must be >= 1, got {corroboration_count}")
        if status not in VALID_STATUSES:
            raise ProvenanceError(f"Invalid status: {status!r}")
        return eff_ttl

    def _evict_lru_if_needed(self) -> list[str]:
        """Evict least-recently-used unpinned entries when live count exceeds max_entries."""
        evicted: list[str] = []
        while True:
            cnt = int(self._conn.execute("SELECT COUNT(*) FROM engrams").fetchone()[0])
            if cnt <= self.max_entries:
                break
            victim = self._conn.execute(
                "SELECT * FROM engrams WHERE pinned=0 ORDER BY access_seq ASC LIMIT 1"
            ).fetchone()
            if victim is None:
                victim = self._conn.execute(
                    "SELECT * FROM engrams ORDER BY access_seq ASC LIMIT 1"
                ).fetchone()
            rec = self._row_to_record(victim)
            self._append_journal(
                op="evict",
                namespace=rec.namespace,
                entity_key=rec.entity_key,
                kind=rec.kind,
                prev_version=rec.version,
                new_version=rec.version,
                canonical_value=rec.canonical_value,
                value_type=rec.value_type,
                source_url=rec.source_url,
                fetched_utc=rec.fetched_utc,
                volatility_class=rec.volatility_class,
                ttl_s=rec.ttl_s,
                excerpt_sha256=rec.excerpt_sha256,
                corroboration_count=rec.corroboration_count,
                status=rec.status,
                headline=rec.headline,
                story_group=rec.story_group,
                aliases_json=str(victim["aliases_json"]),
                pinned=int(rec.pinned),
            )
            self._conn.execute(
                "DELETE FROM engrams WHERE namespace=? AND entity_key=?",
                (rec.namespace, rec.entity_key),
            )
            evicted.append(f"{rec.namespace}/{rec.entity_key}")
        return evicted

    def assert_chain_intact(self) -> None:
        """Fail closed with TamperDetectedError on any journal or live-row integrity violation."""
        res = self.verify_chain()
        if not res["valid"]:
            raise TamperDetectedError(str(res["error"]))

    def commit(
        self,
        *,
        entity_key: str,
        canonical_value: str,
        source_url: str,
        fetched_utc: str,
        volatility_class: str,
        excerpt_sha256: str,
        corroboration_count: int = 1,
        status: str = "provisional",
        expected_version: int = 0,
        namespace: str = "default",
        kind: str = "fact",
        value_type: str = "str",
        ttl_s: int | None = None,
        aliases: list[str] | None = None,
        headline: str = "",
        story_group: str = "",
        pinned: bool = False,
    ) -> tuple[EngramRecord, list[str]]:
        """Atomic multi-connection CAS commit (BEGIN IMMEDIATE) with immutable kind & journal."""
        eff_ttl = self._validate_provenance(
            entity_key=entity_key,
            namespace=namespace,
            kind=kind,
            canonical_value=canonical_value,
            value_type=value_type,
            source_url=source_url,
            fetched_utc=fetched_utc,
            volatility_class=volatility_class,
            ttl_s=ttl_s,
            excerpt_sha256=excerpt_sha256,
            corroboration_count=corroboration_count,
            status=status,
        )
        if kind == "var" and aliases:
            raise ProvenanceError("Exact-match var bindings cannot register fuzzy n-gram aliases")

        key_clean = entity_key.strip()
        val_clean = canonical_value.strip()
        alias_keys = self._normalized_aliases(key_clean, kind, aliases)
        aliases_json = canonical_json(alias_keys)

        with self._write_tx():
            self.assert_chain_intact()
            cur_row = self._conn.execute(
                "SELECT version, kind FROM engrams WHERE namespace=? AND entity_key=?",
                (namespace, key_clean),
            ).fetchone()
            cur_ver = int(cur_row["version"]) if cur_row is not None else 0
            if cur_row is not None and str(cur_row["kind"]) != kind:
                raise ProvenanceError(
                    f"Immutable kind mismatch for {namespace}/{key_clean}: "
                    f"existing={cur_row['kind']!r}, requested={kind!r}"
                )
            if cur_row is None:
                prev_hist = self._conn.execute(
                    "SELECT kind FROM journal WHERE namespace=? AND entity_key=? ORDER BY seq DESC LIMIT 1",
                    (namespace, key_clean),
                ).fetchone()
                if prev_hist is not None and str(prev_hist["kind"]) != kind:
                    raise ProvenanceError(
                        f"Immutable kind mismatch for previously evicted {namespace}/{key_clean}: "
                        f"historical={prev_hist['kind']!r}, requested={kind!r}"
                    )
            if cur_ver != expected_version:
                raise CASConflictError(
                    f"CAS conflict for {namespace}/{key_clean}: expected v{expected_version}, found v{cur_ver}"
                )
            new_ver = cur_ver + 1
            acc_seq = self._next_access_seq()
            entry_hash = self._append_journal(
                op="commit",
                namespace=namespace,
                entity_key=key_clean,
                kind=kind,
                prev_version=cur_ver,
                new_version=new_ver,
                canonical_value=val_clean,
                value_type=value_type,
                source_url=source_url,
                fetched_utc=fetched_utc,
                volatility_class=volatility_class,
                ttl_s=eff_ttl,
                excerpt_sha256=excerpt_sha256,
                corroboration_count=corroboration_count,
                status=status,
                headline=headline.strip(),
                story_group=story_group.strip(),
                aliases_json=aliases_json,
                pinned=int(pinned),
            )
            if expected_version == 0:
                self._conn.execute(
                    """
                    INSERT INTO engrams (
                        namespace, entity_key, kind, canonical_value, value_type,
                        source_url, fetched_utc, volatility_class, ttl_s,
                        excerpt_sha256, corroboration_count, status, version,
                        headline, story_group, aliases_json, pinned, access_seq, entry_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        namespace, key_clean, kind, val_clean, value_type,
                        source_url, fetched_utc, volatility_class, eff_ttl,
                        excerpt_sha256, corroboration_count, status, new_ver,
                        headline.strip(), story_group.strip(), aliases_json, int(pinned), acc_seq, entry_hash,
                    ),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE engrams SET
                        canonical_value=?,
                        value_type=?,
                        source_url=?,
                        fetched_utc=?,
                        volatility_class=?,
                        ttl_s=?,
                        excerpt_sha256=?,
                        corroboration_count=?,
                        status=?,
                        version=?,
                        headline=?,
                        story_group=?,
                        aliases_json=?,
                        pinned=?,
                        access_seq=?,
                        entry_hash=?
                    WHERE namespace=? AND entity_key=? AND version=? AND kind=?
                    """,
                    (
                        val_clean, value_type, source_url, fetched_utc,
                        volatility_class, eff_ttl, excerpt_sha256, corroboration_count,
                        status, new_ver, headline.strip(), story_group.strip(),
                        aliases_json, int(pinned), acc_seq, entry_hash,
                        namespace, key_clean, expected_version, kind,
                    ),
                )
                if cur.rowcount != 1:
                    raise CASConflictError(
                        f"Atomic CAS UPDATE rejected for {namespace}/{key_clean} at v{expected_version}"
                    )
            self._sync_ngram_aliases(namespace, key_clean, kind, alias_keys)
            evicted = self._evict_lru_if_needed()

        row = self._conn.execute(
            "SELECT * FROM engrams WHERE namespace=? AND entity_key=?",
            (namespace, key_clean),
        ).fetchone()
        return self._row_to_record(row), evicted

    def lookup(
        self,
        query_or_key: str,
        *,
        namespace: str = "default",
        allow_ngram: bool = True,
        require_kind: str | None = None,
    ) -> LookupResult:
        """Fail-closed O(1) exact lookup first, then optional normalized n-gram alias lookup."""
        t0 = time.perf_counter()
        self.assert_chain_intact()
        key_clean = query_or_key.strip()
        row = self._conn.execute(
            "SELECT * FROM engrams WHERE namespace=? AND entity_key=?",
            (namespace, key_clean),
        ).fetchone()
        match_mode = "exact"

        if row is None and allow_ngram and require_kind != "var":
            for gram in extract_ngrams(key_clean, min_n=2, max_n=8):
                al = self._conn.execute(
                    "SELECT entity_key FROM ngram_aliases WHERE namespace=? AND ngram_key=?",
                    (namespace, gram),
                ).fetchone()
                if al is not None:
                    cand = self._conn.execute(
                        "SELECT * FROM engrams WHERE namespace=? AND entity_key=?",
                        (namespace, str(al["entity_key"])),
                    ).fetchone()
                    if cand is not None and str(cand["kind"]) != "var":
                        row = cand
                        match_mode = "ngram_alias"
                        break

        if row is None or (require_kind is not None and str(row["kind"]) != require_kind):
            return LookupResult(
                hit=False,
                fresh=False,
                expired=False,
                match_mode="miss",
                record=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        rec = self._row_to_record(row)
        now_s = self._now()
        expired = rec.is_expired(now_s)
        with self._write_tx():
            new_seq = self._next_access_seq()
            self._conn.execute(
                "UPDATE engrams SET access_seq=? WHERE namespace=? AND entity_key=?",
                (new_seq, rec.namespace, rec.entity_key),
            )
        rec = EngramRecord(**{**rec.to_dict(), "access_seq": new_seq})
        return LookupResult(
            hit=True,
            fresh=not expired,
            expired=expired,
            match_mode=match_mode,
            record=rec,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def rollback(
        self,
        entity_key: str,
        target_version: int,
        *,
        namespace: str = "default",
    ) -> EngramRecord:
        """Instantly restore an exact historical version (including n-gram aliases) as a new CAS version."""
        key_clean = entity_key.strip()
        with self._write_tx():
            self.assert_chain_intact()
            target = self._conn.execute(
                """
                SELECT * FROM journal
                WHERE namespace=? AND entity_key=? AND new_version=? AND op IN ('commit', 'rollback')
                ORDER BY seq DESC LIMIT 1
                """,
                (namespace, key_clean, int(target_version)),
            ).fetchone()
            if target is None:
                raise EngramStoreError(f"Version v{target_version} not found for {namespace}/{key_clean}")

            target_kind = str(target["kind"])
            cur_row = self._conn.execute(
                "SELECT version, kind FROM engrams WHERE namespace=? AND entity_key=?",
                (namespace, key_clean),
            ).fetchone()
            cur_ver = int(cur_row["version"]) if cur_row is not None else 0
            max_row = self._conn.execute(
                "SELECT COALESCE(MAX(new_version), 0) AS max_ver FROM journal WHERE namespace=? AND entity_key=?",
                (namespace, key_clean),
            ).fetchone()
            max_hist_ver = int(max_row["max_ver"])
            prev_ver = cur_ver if cur_row is not None else max_hist_ver
            new_ver = max(cur_ver, max_hist_ver) + 1
            acc_seq = self._next_access_seq()
            saved_aliases = json.loads(str(target["aliases_json"]))
            alias_keys = self._normalized_aliases(key_clean, target_kind, saved_aliases)
            aliases_json = canonical_json(alias_keys)

            entry_hash = self._append_journal(
                op="rollback",
                namespace=namespace,
                entity_key=key_clean,
                kind=target_kind,
                prev_version=prev_ver,
                new_version=new_ver,
                canonical_value=str(target["canonical_value"]),
                value_type=str(target["value_type"]),
                source_url=str(target["source_url"]),
                fetched_utc=str(target["fetched_utc"]),
                volatility_class=str(target["volatility_class"]),
                ttl_s=int(target["ttl_s"]),
                excerpt_sha256=str(target["excerpt_sha256"]),
                corroboration_count=int(target["corroboration_count"]),
                status=str(target["status"]),
                headline=str(target["headline"]),
                story_group=str(target["story_group"]),
                aliases_json=aliases_json,
                pinned=int(target["pinned"]),
            )
            if cur_row is None:
                self._conn.execute(
                    """
                    INSERT INTO engrams (
                        namespace, entity_key, kind, canonical_value, value_type,
                        source_url, fetched_utc, volatility_class, ttl_s,
                        excerpt_sha256, corroboration_count, status, version,
                        headline, story_group, aliases_json, pinned, access_seq, entry_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        namespace, key_clean, target_kind, str(target["canonical_value"]),
                        str(target["value_type"]), str(target["source_url"]), str(target["fetched_utc"]),
                        str(target["volatility_class"]), int(target["ttl_s"]), str(target["excerpt_sha256"]),
                        int(target["corroboration_count"]), str(target["status"]), new_ver,
                        str(target["headline"]), str(target["story_group"]), aliases_json, int(target["pinned"]),
                        acc_seq, entry_hash,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE engrams SET
                        canonical_value=?,
                        value_type=?,
                        source_url=?,
                        fetched_utc=?,
                        volatility_class=?,
                        ttl_s=?,
                        excerpt_sha256=?,
                        corroboration_count=?,
                        status=?,
                        version=?,
                        headline=?,
                        story_group=?,
                        aliases_json=?,
                        pinned=?,
                        access_seq=?,
                        entry_hash=?
                    WHERE namespace=? AND entity_key=? AND version=? AND kind=?
                    """,
                    (
                        str(target["canonical_value"]), str(target["value_type"]), str(target["source_url"]),
                        str(target["fetched_utc"]), str(target["volatility_class"]), int(target["ttl_s"]),
                        str(target["excerpt_sha256"]), int(target["corroboration_count"]), str(target["status"]),
                        new_ver, str(target["headline"]), str(target["story_group"]), aliases_json,
                        int(target["pinned"]), acc_seq, entry_hash,
                        namespace, key_clean, cur_ver, target_kind,
                    ),
                )
            self._sync_ngram_aliases(namespace, key_clean, target_kind, alias_keys)
            self._evict_lru_if_needed()

        row = self._conn.execute(
            "SELECT * FROM engrams WHERE namespace=? AND entity_key=?",
            (namespace, key_clean),
        ).fetchone()
        return self._row_to_record(row)

    def diff_versions(
        self,
        entity_key: str,
        v_from: int,
        v_to: int,
        *,
        namespace: str = "default",
    ) -> dict[str, Any]:
        """Compute exact field-by-field diff between two journaled versions."""
        self.assert_chain_intact()

        def _get(ver: int) -> sqlite3.Row:
            row = self._conn.execute(
                """
                SELECT * FROM journal
                WHERE namespace=? AND entity_key=? AND new_version=? AND op IN ('commit', 'rollback')
                ORDER BY seq DESC LIMIT 1
                """,
                (namespace, entity_key.strip(), int(ver)),
            ).fetchone()
            if row is None:
                raise EngramStoreError(f"Version v{ver} not found for {namespace}/{entity_key}")
            return row

        a = _get(v_from)
        b = _get(v_to)
        fields = (
            "canonical_value", "value_type", "source_url", "fetched_utc",
            "volatility_class", "ttl_s", "excerpt_sha256", "corroboration_count",
            "status", "headline", "story_group", "aliases_json",
        )
        changes: dict[str, dict[str, Any]] = {}
        for f in fields:
            if a[f] != b[f]:
                changes[f] = {"from": a[f], "to": b[f]}
        return {
            "namespace": namespace,
            "entity_key": entity_key.strip(),
            "v_from": int(v_from),
            "v_to": int(v_to),
            "changes": changes,
            "changed_field_count": len(changes),
        }

    def list_entries(
        self,
        *,
        namespace: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        include_expired: bool = True,
    ) -> list[EngramRecord]:
        self.assert_chain_intact()
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace=?")
            params.append(namespace)
        if kind is not None:
            clauses.append("kind=?")
            params.append(kind)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM engrams {where} ORDER BY namespace ASC, entity_key ASC",
            params,
        ).fetchall()
        now_s = self._now()
        recs = [self._row_to_record(r) for r in rows]
        if not include_expired:
            recs = [r for r in recs if not r.is_expired(now_s)]
        return recs

    def read_journal(
        self,
        *,
        namespace: str | None = None,
        entity_key: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        self.assert_chain_intact()
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace=?")
            params.append(namespace)
        if entity_key is not None:
            clauses.append("entity_key=?")
            params.append(entity_key.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        rows = self._conn.execute(
            f"SELECT * FROM journal {where} ORDER BY seq DESC LIMIT ?",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def verify_chain(self) -> dict[str, Any]:
        """Verify whole-ledger SHA-256 chain AND full-column live-row & alias integrity."""
        with self._read_tx():
            rows = self._conn.execute("SELECT * FROM journal ORDER BY seq ASC").fetchall()
            live_rows = self._conn.execute("SELECT * FROM engrams").fetchall()
            alias_rows = self._conn.execute("SELECT namespace, ngram_key, entity_key FROM ngram_aliases").fetchall()

        expected_prev = GENESIS_HASH
        latest_live: dict[tuple[str, str], dict[str, Any] | None] = {}
        expected_aliases: dict[tuple[str, str], str] = {}

        for row in rows:
            if str(row["prev_entry_hash"]) != expected_prev:
                return {
                    "valid": False,
                    "error": f"Broken prev_entry_hash at seq={row['seq']}",
                    "journal_entries": len(rows),
                    "certifies_zero_unknowns": False,
                }
            body = {
                "op": str(row["op"]),
                "namespace": str(row["namespace"]),
                "entity_key": str(row["entity_key"]),
                "kind": str(row["kind"]),
                "prev_version": int(row["prev_version"]),
                "new_version": int(row["new_version"]),
                "canonical_value": str(row["canonical_value"]),
                "value_type": str(row["value_type"]),
                "source_url": str(row["source_url"]),
                "fetched_utc": str(row["fetched_utc"]),
                "volatility_class": str(row["volatility_class"]),
                "ttl_s": int(row["ttl_s"]),
                "excerpt_sha256": str(row["excerpt_sha256"]),
                "corroboration_count": int(row["corroboration_count"]),
                "status": str(row["status"]),
                "headline": str(row["headline"]),
                "story_group": str(row["story_group"]),
                "aliases_json": str(row["aliases_json"]),
                "pinned": int(row["pinned"]),
                "recorded_utc": str(row["recorded_utc"]),
                "prev_entry_hash": str(row["prev_entry_hash"]),
            }
            recomputed = self._compute_journal_hash(body)
            if recomputed != str(row["entry_hash"]):
                return {
                    "valid": False,
                    "error": f"Hash mismatch at seq={row['seq']}",
                    "journal_entries": len(rows),
                    "certifies_zero_unknowns": False,
                }
            ns = str(row["namespace"])
            ek = str(row["entity_key"])
            key = (ns, ek)
            # Clear prior alias ownership for this entity before applying op transition.
            for ak_pair in [p for p, owner in expected_aliases.items() if p[0] == ns and owner == ek]:
                del expected_aliases[ak_pair]
            if str(row["op"]) == "evict":
                latest_live[key] = None
            else:
                latest_live[key] = {**body, "entry_hash": recomputed}
                if str(row["kind"]) in ("fact", "prose"):
                    for ak in json.loads(str(row["aliases_json"])):
                        expected_aliases[(ns, str(ak))] = ek
            expected_prev = recomputed

        expected_live = {k: v for k, v in latest_live.items() if v is not None}
        live_map: dict[tuple[str, str], sqlite3.Row] = {
            (str(lr["namespace"]), str(lr["entity_key"])): lr for lr in live_rows
        }

        # Check exact symmetric key-set equality (catches silent live DELETE and unjournaled INSERT).
        for k in expected_live:
            if k not in live_map:
                return {
                    "valid": False,
                    "error": f"Silent live-row deletion detected for {k[0]}/{k[1]}",
                    "journal_entries": len(rows),
                    "certifies_zero_unknowns": False,
                }
        for k, lr in live_map.items():
            exp = expected_live.get(k)
            if exp is None:
                return {
                    "valid": False,
                    "error": f"Unjournaled live row detected for {k[0]}/{k[1]}",
                    "journal_entries": len(rows),
                    "certifies_zero_unknowns": False,
                }
            # Verify EVERY live payload and provenance column matches its journaled state.
            live_checks = (
                ("kind", str(lr["kind"]), exp["kind"]),
                ("canonical_value", str(lr["canonical_value"]), exp["canonical_value"]),
                ("value_type", str(lr["value_type"]), exp["value_type"]),
                ("source_url", str(lr["source_url"]), exp["source_url"]),
                ("fetched_utc", str(lr["fetched_utc"]), exp["fetched_utc"]),
                ("volatility_class", str(lr["volatility_class"]), exp["volatility_class"]),
                ("ttl_s", int(lr["ttl_s"]), exp["ttl_s"]),
                ("excerpt_sha256", str(lr["excerpt_sha256"]), exp["excerpt_sha256"]),
                ("corroboration_count", int(lr["corroboration_count"]), exp["corroboration_count"]),
                ("status", str(lr["status"]), exp["status"]),
                ("version", int(lr["version"]), exp["new_version"]),
                ("headline", str(lr["headline"]), exp["headline"]),
                ("story_group", str(lr["story_group"]), exp["story_group"]),
                ("aliases_json", str(lr["aliases_json"]), exp["aliases_json"]),
                ("pinned", int(lr["pinned"]), exp["pinned"]),
                ("entry_hash", str(lr["entry_hash"]), exp["entry_hash"]),
            )
            for col_name, got_val, exp_val in live_checks:
                if got_val != exp_val:
                    return {
                        "valid": False,
                        "error": f"Live-row tamper on {k[0]}/{k[1]} column {col_name}",
                        "journal_entries": len(rows),
                        "certifies_zero_unknowns": False,
                    }

        actual_aliases = {
            (str(ar["namespace"]), str(ar["ngram_key"])): str(ar["entity_key"]) for ar in alias_rows
        }
        if actual_aliases != expected_aliases:
            return {
                "valid": False,
                "error": "Live ngram_aliases table diverges from journaled alias state",
                "journal_entries": len(rows),
                "certifies_zero_unknowns": False,
            }

        return {
            "valid": True,
            "error": None,
            "journal_entries": len(rows),
            "live_entries": len(live_rows),
            "head_hash": expected_prev,
            "certifies_zero_unknowns": False,
        }

    def stats(self) -> dict[str, Any]:
        """Return store health and tamper status without throwing on tampered DBs."""
        now_s = self._now()
        rows = self._conn.execute("SELECT * FROM engrams").fetchall()
        entries = [self._row_to_record(r) for r in rows]
        verified_fresh = sum(1 for e in entries if e.status == "verified" and not e.is_expired(now_s))
        provisional_fresh = sum(1 for e in entries if e.status == "provisional" and not e.is_expired(now_s))
        expired = sum(1 for e in entries if e.is_expired(now_s))
        chain = self.verify_chain()
        return {
            "live_entries": len(entries),
            "max_entries": self.max_entries,
            "verified_fresh": verified_fresh,
            "provisional_fresh": provisional_fresh,
            "expired": expired,
            "var_count": sum(1 for e in entries if e.kind == "var"),
            "fact_count": sum(1 for e in entries if e.kind == "fact"),
            "prose_count": sum(1 for e in entries if e.kind == "prose"),
            "journal_entries": chain["journal_entries"],
            "chain_valid": chain["valid"],
            "chain_error": chain["error"],
            "head_hash": chain.get("head_hash"),
            "certifies_zero_unknowns": False,
        }
