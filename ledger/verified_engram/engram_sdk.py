#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Power-User Coder SDK over the Mutable Verified Engram CAS/n-gram engine.

Cleanly separated from the Zero-Chrome surface (ask/digest) while sharing the exact same
SQLite CAS ledger and SHA-256 append-only journal:
- Exact-match typed variable bindings (kind='var', namespaced, CAS-versioned, zero n-gram
  fuzzing so exact numbers/ports like 443 vs 8443 never collide).
- Mutable prose slot bindings (kind='prose') with optional normalized n-gram aliases.
- Fail-closed deterministic template interpolation {{vl:key}} and {{vl:namespace/key}}.
- Programmatic diff, instant CAS rollback, journal inspection, and SHA-256 snapshot export.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Any
from urllib.parse import unquote_plus

from engram_ingest import scan_for_injection
from engram_store import (
    EngramRecord,
    EngramStore,
    EngramStoreError,
    ProvenanceError,
    canonical_json,
    format_utc_iso,
    sha256_text,
)


_TEMPLATE_VAR_RE = re.compile(r"\{\{vl:([a-zA-Z0-9_./:-]+)\}\}")
_VALID_PLACEHOLDER_KEY_RE = re.compile(r"^[a-zA-Z0-9_./:-]+$")


class UnresolvedVariableError(EngramStoreError):
    """Raised when a {{vl:...}} placeholder is missing, expired, or unverified."""


@dataclass(frozen=True)
class TemplateResolution:
    rendered: str
    bindings_used: dict[str, Any]
    versions_used: dict[str, int]
    certifies_zero_unknowns: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EngramCoderSDK:
    """Power-User Coder API for exact typed vars, mutable prose slots, and templates."""

    def __init__(self, store: EngramStore, *, default_namespace: str = "prod") -> None:
        self.store = store
        self.default_namespace = default_namespace

    def bind_var(
        self,
        key: str,
        value: Any,
        *,
        value_type: str = "str",
        namespace: str | None = None,
        expected_version: int = 0,
        source_url: str = "local://coder-sdk",
        volatility_class: str = "static",
        ttl_s: int | None = None,
        pinned: bool = True,
    ) -> dict[str, Any]:
        """Bind an exact-match typed variable (zero n-gram fuzzing, strict CAS versioning)."""
        ns = namespace or self.default_namespace
        if value_type == "json" and not isinstance(value, str):
            val_str = canonical_json(value)
        elif value_type == "bool" and isinstance(value, bool):
            val_str = "true" if value else "false"
        else:
            val_str = str(value)

        url_dec = unquote_plus(unquote_plus(source_url))
        hits = scan_for_injection(f"{key} {val_str} {source_url} {url_dec}")
        if hits:
            raise ProvenanceError(f"Rejected unsafe payload in bind_var: {hits}")

        fetched_utc = format_utc_iso(self.store._now())
        rec, evicted = self.store.commit(
            entity_key=key,
            canonical_value=val_str,
            value_type=value_type,
            source_url=source_url,
            fetched_utc=fetched_utc,
            volatility_class=volatility_class,
            ttl_s=ttl_s,
            excerpt_sha256=sha256_text(f"{ns}/{key}={val_str}"),
            corroboration_count=1,
            status="verified",
            expected_version=expected_version,
            namespace=ns,
            kind="var",
            aliases=None,
            pinned=pinned,
        )
        return {
            "op": "bind_var",
            "record": rec.to_dict(),
            "typed_value": rec.typed_value(),
            "evicted": evicted,
            "certifies_zero_unknowns": False,
        }

    def get_var(self, key: str, *, namespace: str | None = None, allow_expired: bool = False) -> dict[str, Any]:
        """Exact-match variable lookup (never fuzzy n-gram matched)."""
        ns = namespace or self.default_namespace
        lk = self.store.lookup(key, namespace=ns, allow_ngram=False, require_kind="var")
        if not lk.hit or lk.record is None:
            raise UnresolvedVariableError(f"Variable not found: {ns}/{key}")
        if lk.expired and not allow_expired:
            raise UnresolvedVariableError(f"Variable expired: {ns}/{key} (v{lk.record.version})")
        return {
            "namespace": ns,
            "entity_key": lk.record.entity_key,
            "typed_value": lk.record.typed_value(),
            "value_type": lk.record.value_type,
            "version": lk.record.version,
            "expired": lk.expired,
            "entry_hash": lk.record.entry_hash,
            "certifies_zero_unknowns": False,
        }

    def list_vars(self, *, namespace: str | None = None, include_expired: bool = False) -> list[dict[str, Any]]:
        ns = namespace if namespace is not None else self.default_namespace
        recs = self.store.list_entries(namespace=ns, kind="var", include_expired=include_expired)
        return [
            {
                "namespace": r.namespace,
                "entity_key": r.entity_key,
                "typed_value": r.typed_value(),
                "value_type": r.value_type,
                "version": r.version,
                "source_url": r.source_url,
                "entry_hash": r.entry_hash,
            }
            for r in recs
        ]

    def bind_prose(
        self,
        key: str,
        prose_text: str,
        *,
        aliases: list[str] | None = None,
        namespace: str | None = None,
        expected_version: int = 0,
        source_url: str = "local://coder-sdk",
        volatility_class: str = "daily",
        ttl_s: int | None = None,
        headline: str = "",
    ) -> dict[str, Any]:
        """Bind a mutable verified prose slot with optional normalized n-gram aliases."""
        ns = namespace or self.default_namespace
        alias_text = " ".join(aliases or [])
        url_dec = unquote_plus(unquote_plus(source_url))
        hits = scan_for_injection(
            f"{key} {prose_text} {headline} {source_url} {url_dec} {alias_text}"
        )
        if hits:
            raise ProvenanceError(f"Rejected unsafe payload in bind_prose: {hits}")
        fetched_utc = format_utc_iso(self.store._now())
        rec, evicted = self.store.commit(
            entity_key=key,
            canonical_value=prose_text,
            value_type="prose",
            source_url=source_url,
            fetched_utc=fetched_utc,
            volatility_class=volatility_class,
            ttl_s=ttl_s,
            excerpt_sha256=sha256_text(prose_text),
            corroboration_count=1,
            status="verified",
            expected_version=expected_version,
            namespace=ns,
            kind="prose",
            aliases=aliases,
            headline=headline,
        )
        return {
            "op": "bind_prose",
            "record": rec.to_dict(),
            "aliases": list(aliases or []),
            "evicted": evicted,
            "certifies_zero_unknowns": False,
        }

    def resolve_prose(self, query_or_alias: str, *, namespace: str | None = None) -> dict[str, Any]:
        """Resolve a mutable prose slot by exact key or registered normalized n-gram alias."""
        ns = namespace or self.default_namespace
        lk = self.store.lookup(query_or_alias, namespace=ns, allow_ngram=True, require_kind="prose")
        if not lk.hit or lk.record is None or lk.expired:
            raise UnresolvedVariableError(f"Prose slot not found or expired: {ns}/{query_or_alias}")
        return {
            "namespace": ns,
            "entity_key": lk.record.entity_key,
            "match_mode": lk.match_mode,
            "text": lk.record.canonical_value,
            "version": lk.record.version,
            "entry_hash": lk.record.entry_hash,
            "certifies_zero_unknowns": False,
        }

    def resolve_template(self, template: str, *, namespace: str | None = None) -> TemplateResolution:
        """Fail-closed interpolation of {{vl:key}} and {{vl:ns/key}} from exact verified entries."""
        self.store.assert_chain_intact()
        default_ns = namespace or self.default_namespace
        bindings_used: dict[str, Any] = {}
        versions_used: dict[str, int] = {}

        # Fail closed on ANY malformed, empty, whitespace-containing, nested, or unclosed {{vl:...}} token.
        for m in re.finditer(r"\{\{\s*vl\s*:", template, re.IGNORECASE):
            idx = m.start()
            if template[idx : idx + 5] != "{{vl:":
                raise UnresolvedVariableError(f"Malformed template placeholder prefix at index {idx}")
            end_idx = template.find("}}", idx + 5)
            if end_idx == -1:
                raise UnresolvedVariableError(f"Unclosed template placeholder starting at index {idx}")
            token = template[idx + 5 : end_idx]
            if not _VALID_PLACEHOLDER_KEY_RE.fullmatch(token):
                raise UnresolvedVariableError(f"Malformed template placeholder: '{{{{vl:{token}}}}}'")

        def _replace(match: re.Match[str]) -> str:
            token = match.group(1)
            if "/" in token:
                ns, key = token.split("/", 1)
            else:
                ns, key = default_ns, token
            lk = self.store.lookup(key, namespace=ns, allow_ngram=False)
            if not lk.hit or lk.record is None:
                raise UnresolvedVariableError(f"Missing verified ledger key: {ns}/{key}")
            if lk.expired:
                raise UnresolvedVariableError(f"Expired verified ledger key: {ns}/{key} (v{lk.record.version})")
            if lk.record.status != "verified":
                raise UnresolvedVariableError(f"Unverified ledger key: {ns}/{key} (status={lk.record.status})")
            full_id = f"{ns}/{key}"
            bindings_used[full_id] = lk.record.typed_value()
            versions_used[full_id] = lk.record.version
            return lk.record.canonical_value

        rendered = _TEMPLATE_VAR_RE.sub(_replace, template)
        return TemplateResolution(
            rendered=rendered,
            bindings_used=bindings_used,
            versions_used=versions_used,
            certifies_zero_unknowns=False,
        )

    def diff(self, key: str, v_from: int, v_to: int, *, namespace: str | None = None) -> dict[str, Any]:
        ns = namespace or self.default_namespace
        out = self.store.diff_versions(key, v_from, v_to, namespace=ns)
        out["certifies_zero_unknowns"] = False
        return out

    def rollback(self, key: str, target_version: int, *, namespace: str | None = None) -> dict[str, Any]:
        ns = namespace or self.default_namespace
        rec = self.store.rollback(key, target_version, namespace=ns)
        return {
            "op": "rollback",
            "namespace": ns,
            "entity_key": rec.entity_key,
            "restored_from_version": int(target_version),
            "new_version": rec.version,
            "canonical_value": rec.canonical_value,
            "entry_hash": rec.entry_hash,
            "certifies_zero_unknowns": False,
        }

    def journal(self, *, key: str | None = None, namespace: str | None = None, limit: int = 50) -> dict[str, Any]:
        chain = self.store.verify_chain()
        entries = self.store.read_journal(namespace=namespace, entity_key=key, limit=limit)
        return {
            "chain_valid": chain["valid"],
            "head_hash": chain.get("head_hash"),
            "count": len(entries),
            "entries": entries,
            "certifies_zero_unknowns": False,
        }

    def export_snapshot(self, *, namespace: str | None = None, include_expired: bool = False) -> dict[str, Any]:
        """Export deterministic verified namespace snapshot with whole-bundle SHA-256 digest."""
        recs = self.store.list_entries(namespace=namespace, include_expired=include_expired)
        chain = self.store.verify_chain()
        entries_payload = [r.to_dict() for r in recs]
        digest = sha256_text(canonical_json(entries_payload))
        return {
            "exported_utc": format_utc_iso(self.store._now()),
            "namespace_filter": namespace,
            "entry_count": len(entries_payload),
            "chain_valid": chain["valid"],
            "bundle_sha256": digest,
            "entries": entries_payload,
            "certifies_zero_unknowns": False,
        }


def dumps_receipt(obj: dict[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True)
