#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bridge between the SQLite CAS Verified Ledger (engram_store) and atlas-ingine.

Provides:
- Fail-closed SQLite -> canonical JSON snapshot export (runs store.verify_chain()
  and ASSUME_DEFAULT_CRAP injection scan before emitting any record).
- Loopback HTTP sync to `ingine-serve` (`POST /v1/ledger/sync`, `GET /v1/ledger/status`,
  `POST /v1/ledger/query`).
- Model-agnostic OpenAI-compatible client (`IngineRecallClient`) carrying tri-state
  `X-Ingine-Recall: auto|on|off` headers across Inkling-2, Qwen, DeepSeek, and GLM,
  integrated with the free 1.0x 8-feature logprob miss-gate router (`engram_router`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from engram_ingest import scan_for_injection  # noqa: E402
from engram_router import (  # noqa: E402
    LogprobUncertaintyFeatures,
    ModelLogprobResponse,
    compute_logprob_uncertainty,
)
from engram_store import (  # noqa: E402
    GENESIS_HASH,
    TamperDetectedError,
    canonical_json,
    parse_utc_iso,
    sha256_text,
)

VALID_RECALL_MODES = frozenset({"auto", "on", "off"})


def _verify_sqlite_readonly(conn: sqlite3.Connection) -> tuple[str, list[sqlite3.Row], list[sqlite3.Row]]:
    """Verify journal SHA-256 chain + full-column live engrams + ngram_aliases over a read-only connection."""
    jrows = conn.execute("SELECT * FROM journal ORDER BY seq ASC").fetchall()
    live_rows = conn.execute("SELECT * FROM engrams ORDER BY namespace ASC, entity_key ASC").fetchall()
    alias_rows = conn.execute(
        "SELECT namespace, ngram_key, entity_key FROM ngram_aliases "
        "ORDER BY namespace ASC, entity_key ASC, ngram_key ASC"
    ).fetchall()

    expected_prev = GENESIS_HASH
    latest_live: dict[tuple[str, str], dict[str, Any] | None] = {}
    expected_aliases: dict[tuple[str, str], str] = {}

    for row in jrows:
        if str(row["prev_entry_hash"]) != expected_prev:
            raise TamperDetectedError(f"Broken prev_entry_hash at seq={row['seq']}")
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
        recomputed = sha256_text(canonical_json(body))
        if recomputed != str(row["entry_hash"]):
            raise TamperDetectedError(f"Hash mismatch at seq={row['seq']}")
        ns = str(row["namespace"])
        ek = str(row["entity_key"])
        key = (ns, ek)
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
    for k in expected_live:
        if k not in live_map:
            raise TamperDetectedError(f"Silent live-row deletion detected for {k[0]}/{k[1]}")
    for k, lr in live_map.items():
        exp = expected_live.get(k)
        if exp is None:
            raise TamperDetectedError(f"Unjournaled live row detected for {k[0]}/{k[1]}")
        for col_name, got_val, exp_val in (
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
        ):
            if got_val != exp_val:
                raise TamperDetectedError(f"Live-row tamper on {k[0]}/{k[1]} column {col_name}")

    actual_aliases = {(str(ar["namespace"]), str(ar["ngram_key"])): str(ar["entity_key"]) for ar in alias_rows}
    if actual_aliases != expected_aliases:
        raise TamperDetectedError("Live ngram_aliases table diverges from journaled alias state")

    return expected_prev, live_rows, alias_rows


def _open_sqlite_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only, supporting WAL DBs on chmod 555 read-only directories."""
    resolved = str(Path(db_path).resolve())
    quoted = urllib_parse.quote(resolved, safe="/:")
    conn = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError:
        conn.close()
        wal_path = Path(resolved + "-wal")
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise
        conn = sqlite3.connect(f"file:{quoted}?mode=ro&immutable=1", uri=True)
        conn.row_factory = sqlite3.Row
        return conn


def export_verified_snapshot(
    db_path: str | Path,
    *,
    include_provisional: bool = False,
    default_namespace: str = "default",
) -> dict[str, Any]:
    """Verify the SQLite CAS journal + live rows strictly read-only (mode=ro) and export a snapshot dict.

    Works on read-only databases (e.g. chmod 444 inside chmod 555 directories) and paths containing
    URI-reserved characters ('?', '#', '%'). Raises TamperDetectedError if journal/row verification
    fails, or ValueError if any stored value violates ASSUME_DEFAULT_CRAP injection rules or
    kind="var" zero-alias isolation.
    """
    conn = _open_sqlite_readonly(db_path)
    try:
        journal_head_hash, rows, alias_rows = _verify_sqlite_readonly(conn)

        aliases_by_key: dict[tuple[str, str], list[str]] = {}
        for arow in alias_rows:
            aliases_by_key.setdefault((str(arow["namespace"]), str(arow["entity_key"])), []).append(
                str(arow["ngram_key"])
            )

        entries: list[dict[str, Any]] = []
        for row in rows:
            status = str(row["status"])
            if not include_provisional and status != "verified":
                continue
            ns = str(row["namespace"])
            key = str(row["entity_key"])
            kind = str(row["kind"])
            val = str(row["canonical_value"])
            matched = scan_for_injection(f"{key}\n{val}")
            if matched:
                raise ValueError(
                    f"ASSUME_DEFAULT_CRAP quarantine blocked export of {ns}:{key} ({matched})"
                )
            aliases = aliases_by_key.get((ns, key), [])
            if kind == "var" and aliases:
                raise ValueError(f"kind='var' entry {ns}:{key} must have zero n-gram aliases")
            fetched_utc = str(row["fetched_utc"])
            fetched_epoch_s = int(parse_utc_iso(fetched_utc))
            entries.append(
                {
                    "namespace": ns,
                    "entity_key": key,
                    "kind": kind,
                    "canonical_value": val,
                    "value_type": str(row["value_type"]),
                    "status": status,
                    "version": int(row["version"]),
                    "source_url": str(row["source_url"]),
                    "fetched_utc": fetched_utc,
                    "fetched_epoch_s": fetched_epoch_s,
                    "ttl_s": int(row["ttl_s"]),
                    "corroboration_count": int(row["corroboration_count"]),
                    "excerpt_sha256": str(row["excerpt_sha256"]),
                    "aliases": aliases,
                }
            )

        ledger_sha256 = hashlib.sha256(canonical_json(entries).encode("utf-8")).hexdigest()
        return {
            "schema_version": 1,
            "verified_chain": True,
            "journal_head_hash": journal_head_hash,
            "ledger_sha256": ledger_sha256,
            "default_namespace": default_namespace,
            "entries": entries,
        }
    finally:
        conn.close()


def write_verified_snapshot_file(
    db_path: str | Path,
    out_path: str | Path,
    *,
    include_provisional: bool = False,
    default_namespace: str = "default",
) -> dict[str, Any]:
    """Export and atomically write a verified JSON snapshot for `ingine-serve --verified-ledger`."""
    snap = export_verified_snapshot(
        db_path,
        include_provisional=include_provisional,
        default_namespace=default_namespace,
    )
    out = Path(out_path)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(snap, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    return snap


def sync_snapshot_to_ingine(
    db_path: str | Path,
    base_url: str,
    *,
    include_provisional: bool = False,
    default_namespace: str = "default",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Push a verified SQLite CAS snapshot to a running `ingine-serve` via POST /v1/ledger/sync."""
    snap = export_verified_snapshot(
        db_path,
        include_provisional=include_provisional,
        default_namespace=default_namespace,
    )
    url = base_url.rstrip("/") + "/v1/ledger/sync"
    req = urllib_request.Request(
        url,
        data=json.dumps(snap).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass(frozen=True)
class IngineRecallResponse:
    """OpenAI chat completion response paired with X-Ingine-Recall transparency headers."""

    status: int
    body: dict[str, Any]
    recall_mode: str
    recall_source: str
    recall_hits: int
    recall_quarantined: int
    root_prefix_preserved: bool
    latency_ms: float
    uncertainty: LogprobUncertaintyFeatures | None = None


class IngineRecallClient:
    """Model-agnostic client for `ingine-serve` supporting tri-state X-Ingine-Recall + 1.0x logprob gate."""

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        *,
        api_key: str = "",
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        recall_mode: str = "auto",
        temperature: float = 0.0,
        max_tokens: int = 128,
        logprobs: bool = False,
        top_logprobs: int = 5,
        extra_headers: dict[str, str] | None = None,
    ) -> IngineRecallResponse:
        if recall_mode not in VALID_RECALL_MODES:
            raise ValueError(f"Invalid recall_mode {recall_mode!r}; expected one of {sorted(VALID_RECALL_MODES)}")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        headers = {
            "Content-Type": "application/json",
            "X-Ingine-Recall": recall_mode,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra_headers:
            headers.update(extra_headers)
        req = urllib_request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_text = resp.read().decode("utf-8")
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                status = int(resp.status)
        except urllib_error.HTTPError as exc:
            raw_text = exc.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in exc.headers.items()}
            status = int(exc.code)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        body = json.loads(raw_text) if raw_text else {}
        uncertainty: LogprobUncertaintyFeatures | None = None
        if status == 200 and body.get("choices"):
            lp_obj = body["choices"][0].get("logprobs")
            if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list) and lp_obj["content"]:
                uncertainty = compute_logprob_uncertainty(lp_obj["content"])
        return IngineRecallResponse(
            status=status,
            body=body,
            recall_mode=hdrs.get("x-ingine-recall-mode", ""),
            recall_source=hdrs.get("x-ingine-recall-source", ""),
            recall_hits=int(hdrs.get("x-ingine-recall-hits", "0") or "0"),
            recall_quarantined=int(hdrs.get("x-ingine-recall-quarantined", "0") or "0"),
            root_prefix_preserved=hdrs.get("x-ingine-recall-root-preserved", "true").lower() == "true",
            latency_ms=elapsed_ms,
            uncertainty=uncertainty,
        )

    def complete_with_logprobs(self, query: str, *, system_prompt: str = "") -> ModelLogprobResponse:
        """CompletionClient adapter for EngramRouter using X-Ingine-Recall: off on the miss probe."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})
        res = self.chat(messages, recall_mode="off", temperature=0.0, max_tokens=128, logprobs=True)
        if res.status != 200:
            raise RuntimeError(f"ingine-serve returned HTTP {res.status}: {res.body}")
        choice = res.body["choices"][0]
        content = str(choice["message"].get("content") or "").strip()
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        return ModelLogprobResponse(
            model=str(res.body.get("model", self.model)),
            answer_text=content,
            token_logprobs=list(lp_content),
            latency_ms=res.latency_ms,
        )

    def ledger_status(self) -> dict[str, Any]:
        req = urllib_request.Request(f"{self.base_url}/v1/ledger/status", method="GET")
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def ledger_query(self, query: str, *, namespace: str = "") -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query}
        if namespace:
            payload["namespace"] = namespace
        req = urllib_request.Request(
            f"{self.base_url}/v1/ledger/query",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def pack_status(self) -> dict[str, Any]:
        req = urllib_request.Request(f"{self.base_url}/v1/pack", method="GET")
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def pack_load_path(self, path: str | Path) -> dict[str, Any]:
        payload = {"path": str(path)}
        req = urllib_request.Request(
            f"{self.base_url}/v1/pack",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def pack_load_inline(self, pack_manifest: dict[str, Any]) -> dict[str, Any]:
        req = urllib_request.Request(
            f"{self.base_url}/v1/pack",
            data=json.dumps(pack_manifest).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def pack_delete(self) -> dict[str, Any]:
        req = urllib_request.Request(f"{self.base_url}/v1/pack", method="DELETE")
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verified Ledger <-> atlas-ingine bridge")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Verify SQLite CAS ledger and export canonical JSON snapshot")
    p_exp.add_argument("--db", required=True, help="Path to SQLite Verified Ledger DB")
    p_exp.add_argument("--out", default="-", help="Output JSON path or '-' for stdout")
    p_exp.add_argument("--include-provisional", action="store_true")
    p_exp.add_argument("--namespace", default="default")

    p_sync = sub.add_parser("sync", help="Verify SQLite CAS ledger and sync to running ingine-serve")
    p_sync.add_argument("--db", required=True, help="Path to SQLite Verified Ledger DB")
    p_sync.add_argument("--url", required=True, help="Base URL of ingine-serve (e.g. http://127.0.0.1:8000)")
    p_sync.add_argument("--include-provisional", action="store_true")
    p_sync.add_argument("--namespace", default="default")

    p_pstat = sub.add_parser("pack-status", help="Query GET /v1/pack on running ingine-serve")
    p_pstat.add_argument("--url", required=True, help="Base URL of ingine-serve")

    p_pload = sub.add_parser("pack-load", help="Hot-load a local dir or .ong pack via POST /v1/pack")
    p_pload.add_argument("--url", required=True, help="Base URL of ingine-serve")
    p_pload.add_argument("--pack", required=True, help="Local repo/docs directory or .ong file path")

    p_pdel = sub.add_parser("pack-delete", help="Detach active drop-in pack via DELETE /v1/pack")
    p_pdel.add_argument("--url", required=True, help="Base URL of ingine-serve")

    args = parser.parse_args(argv)
    if args.cmd == "export":
        if args.out == "-":
            snap = export_verified_snapshot(
                args.db,
                include_provisional=args.include_provisional,
                default_namespace=args.namespace,
            )
            sys.stdout.write(json.dumps(snap, sort_keys=False) + "\n")
        else:
            write_verified_snapshot_file(
                args.db,
                args.out,
                include_provisional=args.include_provisional,
                default_namespace=args.namespace,
            )
        return 0
    if args.cmd == "sync":
        res = sync_snapshot_to_ingine(
            args.db,
            args.url,
            include_provisional=args.include_provisional,
            default_namespace=args.namespace,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return 0
    if args.cmd == "pack-status":
        client = IngineRecallClient(args.url)
        sys.stdout.write(json.dumps(client.pack_status(), indent=2) + "\n")
        return 0
    if args.cmd == "pack-load":
        client = IngineRecallClient(args.url)
        sys.stdout.write(json.dumps(client.pack_load_path(args.pack), indent=2) + "\n")
        return 0
    if args.cmd == "pack-delete":
        client = IngineRecallClient(args.url)
        sys.stdout.write(json.dumps(client.pack_delete(), indent=2) + "\n")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
