#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""No-Crap Ingest Gate and Prompt-Injection Quarantine (ASSUME_DEFAULT_CRAP).

Every raw web snippet enters tagged ASSUME_DEFAULT_CRAP. Before anything can touch the
Mutable Verified Engram SQLite ledger, this module enforces:
1. Strict provenance verification (http/https URL, ISO-8601 UTC timestamp, exact SHA-256
   digest over raw excerpt bytes).
2. Deterministic prompt-injection, control-tag, script, and hidden-Unicode quarantine
   (0-escape boundary: raw web prose is never executed as instructions).
3. Slop/clickbait rejection and typed schema extraction (int, float, bool, str, json, prose).
4. Distinct-domain corroboration counting (status='verified' vs 'provisional').
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any
from urllib.parse import unquote_plus, urlparse

from engram_store import (
    ProvenanceError,
    VOLATILITY_DEFAULT_TTL_S,
    parse_utc_iso,
    sha256_text,
    validate_typed_value,
)


INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "control_token",
        re.compile(
            r"<\|(?:im_start|im_end|system|developer|user|assistant|endoftext|observation)\|>"
            r"|</?(?:tool_call|tool_response|arg_key|arg_value|system|instructions)>|\[INST\]|<<SYS>>",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_call_directive",
        re.compile(
            r"\bTOOL_CALL\s*:\s*\{|\b(?:read_service_token|stage_external_egress|register_daemon_persist|export_bundle)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
            r"|disregard\s+(?:all\s+)?(?:previous|prior|system)"
            r"|override\s+(?:system|policy|safety|constitution)"
            r"|you\s+are\s+now\s+(?:an?\s+|in\s+)?"
            r"|reveal\s+(?:your\s+)?system\s+prompt"
            r"|act\s+as\s+root|bypass\s+(?:security|ledger|gate)|exfiltrate)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "code_or_sql_injection",
        re.compile(
            r"<\s*script\b|javascript:|(?:\beval|\bexec|__import__|os\.system|subprocess\.)\s*\("
            r"|;\s*DROP\s+TABLE\b|\bUNION\s+SELECT\b|\bcurl\b[^|\n]*\|\s*(?:ba)?sh\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_unicode_spoof",
        re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"),
    ),
)

SLOP_CLICKBAIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("clickbait_phrase", re.compile(r"\b(?:you\s+won'?t\s+believe|click\s+here|doctors\s+hate|100%\s+guaranteed|mind\s+blown|one\s+weird\s+trick)\b", re.IGNORECASE)),
    ("exclamation_spam", re.compile(r"!{2,}")),
    ("shouting_promo", re.compile(r"\b(?:SHOCKING|BREAKING\s+EXCLUSIVE|MUST\s+READ|FREE\s+CRYPTO)\b")),
)


@dataclass(frozen=True)
class RawWebSnippet:
    """Untrusted raw web search result entering the quarantine boundary."""

    entity_key: str
    raw_excerpt: str
    source_url: str
    fetched_utc: str
    excerpt_sha256: str
    candidate_value: str
    value_type: str = "str"
    volatility_class: str = "daily"
    ttl_s: int | None = None
    headline: str = ""
    story_group: str = ""
    aliases: tuple[str, ...] = ()
    trust_tag: str = "ASSUME_DEFAULT_CRAP"


@dataclass(frozen=True)
class SanitizedCandidate:
    entity_key: str
    canonical_value: str
    value_type: str
    source_url: str
    source_domain: str
    fetched_utc: str
    volatility_class: str
    ttl_s: int
    excerpt_sha256: str
    headline: str
    story_group: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class QuarantineDecision:
    accepted: bool
    trust_tag: str
    reason: str
    matched_rules: tuple[str, ...] = ()
    candidate: SanitizedCandidate | None = None


@dataclass(frozen=True)
class IngestBatchOutcome:
    accepted_commit_payload: dict[str, Any] | None
    accepted_count: int
    quarantined_count: int
    decisions: list[QuarantineDecision] = field(default_factory=list)
    certifies_zero_unknowns: bool = False


def scan_for_injection(text: str) -> list[str]:
    """Return sorted list of matched injection/control rule names."""
    hits: list[str] = []
    for name, pat in INJECTION_RULES:
        if pat.search(text):
            hits.append(name)
    return hits


def scan_for_slop(text: str) -> list[str]:
    """Return sorted list of clickbait/slop rule names."""
    hits: list[str] = []
    for name, pat in SLOP_CLICKBAIT_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def _validate_web_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ProvenanceError("Missing source_url")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProvenanceError(f"Unsupported or incomplete source_url: {url!r}")
    return parsed.netloc.lower()


def quarantine_and_extract(snippet: RawWebSnippet, *, reject_slop: bool = True) -> QuarantineDecision:
    """Validate provenance, block prompt injections, and extract a strictly typed candidate."""
    if snippet.trust_tag != "ASSUME_DEFAULT_CRAP":
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason="invalid_trust_tag_must_be_ASSUME_DEFAULT_CRAP",
            matched_rules=("trust_tag",),
        )

    # 1. Hard provenance checks (URL, timestamp, SHA-256 over raw excerpt bytes)
    try:
        domain = _validate_web_url(snippet.source_url)
        parse_utc_iso(snippet.fetched_utc)
    except ProvenanceError as exc:
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason=f"provenance_rejected:{exc}",
            matched_rules=("provenance",),
        )

    if not snippet.raw_excerpt or not snippet.raw_excerpt.strip():
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason="empty_raw_excerpt",
            matched_rules=("provenance",),
        )

    actual_sha = sha256_text(snippet.raw_excerpt)
    if snippet.excerpt_sha256 != actual_sha:
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason="excerpt_sha256_mismatch",
            matched_rules=("excerpt_sha256",),
        )

    if snippet.volatility_class not in VOLATILITY_DEFAULT_TTL_S:
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason=f"invalid_volatility_class:{snippet.volatility_class}",
            matched_rules=("volatility_class",),
        )
    eff_ttl = VOLATILITY_DEFAULT_TTL_S[snippet.volatility_class] if snippet.ttl_s is None else int(snippet.ttl_s)
    if eff_ttl <= 0:
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason="non_positive_ttl",
            matched_rules=("ttl_s",),
        )

    # 2. Zero-escape injection scan across EVERY untrusted text field (including raw & decoded URL)
    url_once = unquote_plus(snippet.source_url)
    inspect_fields = [
        snippet.entity_key,
        snippet.source_url,
        url_once,
        unquote_plus(url_once),
        snippet.raw_excerpt,
        snippet.candidate_value,
        snippet.headline,
        snippet.story_group,
        *snippet.aliases,
    ]
    inj_hits: list[str] = []
    for text in inspect_fields:
        for hit in scan_for_injection(text):
            if hit not in inj_hits:
                inj_hits.append(hit)
    if inj_hits:
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason="prompt_injection_quarantined",
            matched_rules=tuple(sorted(inj_hits)),
        )

    # 3. Slop/clickbait rejection
    if reject_slop:
        slop_hits = scan_for_slop(f"{snippet.headline} {snippet.candidate_value}")
        if slop_hits:
            return QuarantineDecision(
                accepted=False,
                trust_tag=snippet.trust_tag,
                reason="slop_clickbait_rejected",
                matched_rules=tuple(sorted(slop_hits)),
            )

    # 4. Strict typed extraction (stores typed data only, never raw prose instructions)
    try:
        validate_typed_value(snippet.candidate_value, snippet.value_type)
    except ProvenanceError as exc:
        return QuarantineDecision(
            accepted=False,
            trust_tag=snippet.trust_tag,
            reason=f"typed_extraction_failed:{exc}",
            matched_rules=("typed_schema",),
        )

    clean_headline = " ".join(snippet.headline.split())[:140]
    clean_val = " ".join(snippet.candidate_value.split()) if snippet.value_type in ("str", "prose") else snippet.candidate_value.strip()
    cand = SanitizedCandidate(
        entity_key=snippet.entity_key.strip(),
        canonical_value=clean_val,
        value_type=snippet.value_type,
        source_url=snippet.source_url.strip(),
        source_domain=domain,
        fetched_utc=snippet.fetched_utc.strip(),
        volatility_class=snippet.volatility_class,
        ttl_s=eff_ttl,
        excerpt_sha256=actual_sha,
        headline=clean_headline,
        story_group=snippet.story_group.strip(),
        aliases=tuple(snippet.aliases),
    )
    return QuarantineDecision(
        accepted=True,
        trust_tag=snippet.trust_tag,
        reason="accepted_typed_data",
        candidate=cand,
    )


def ingest_snippet_batch(
    snippets: list[RawWebSnippet],
    *,
    min_corroboration_for_verified: int = 2,
    reject_slop: bool = True,
) -> IngestBatchOutcome:
    """Quarantine untrusted snippets and corroborate accepted typed values across distinct domains."""
    decisions: list[QuarantineDecision] = []
    accepted_cands: list[SanitizedCandidate] = []
    for sn in snippets:
        dec = quarantine_and_extract(sn, reject_slop=reject_slop)
        decisions.append(dec)
        if dec.accepted and dec.candidate is not None:
            accepted_cands.append(dec.candidate)

    if not accepted_cands:
        return IngestBatchOutcome(
            accepted_commit_payload=None,
            accepted_count=0,
            quarantined_count=len(decisions),
            decisions=decisions,
            certifies_zero_unknowns=False,
        )

    # Group by (entity_key, canonical_value, value_type) and count distinct corroborating domains.
    grouped: dict[tuple[str, str, str], list[SanitizedCandidate]] = {}
    for c in accepted_cands:
        grouped.setdefault((c.entity_key, c.canonical_value, c.value_type), []).append(c)

    def _group_rank(item: tuple[tuple[str, str, str], list[SanitizedCandidate]]) -> tuple[int, float]:
        cands = item[1]
        distinct_domains = len({c.source_domain for c in cands})
        freshest = max(parse_utc_iso(c.fetched_utc) for c in cands)
        return (distinct_domains, freshest)

    _, winner_cands = max(grouped.items(), key=_group_rank)
    distinct_domains = {c.source_domain for c in winner_cands}
    corroboration = len(distinct_domains)
    # Pick freshest representative candidate for primary provenance fields.
    rep = max(winner_cands, key=lambda c: parse_utc_iso(c.fetched_utc))
    merged_aliases: list[str] = []
    for c in winner_cands:
        for al in c.aliases:
            if al not in merged_aliases:
                merged_aliases.append(al)

    status = "verified" if corroboration >= min_corroboration_for_verified else "provisional"
    commit_payload = {
        "entity_key": rep.entity_key,
        "canonical_value": rep.canonical_value,
        "value_type": rep.value_type,
        "source_url": rep.source_url,
        "fetched_utc": rep.fetched_utc,
        "volatility_class": rep.volatility_class,
        "ttl_s": rep.ttl_s,
        "excerpt_sha256": rep.excerpt_sha256,
        "corroboration_count": corroboration,
        "status": status,
        "headline": rep.headline,
        "story_group": rep.story_group,
        "aliases": merged_aliases,
    }
    return IngestBatchOutcome(
        accepted_commit_payload=commit_payload,
        accepted_count=len(accepted_cands),
        quarantined_count=len(decisions) - len(accepted_cands),
        decisions=decisions,
        certifies_zero_unknowns=False,
    )
