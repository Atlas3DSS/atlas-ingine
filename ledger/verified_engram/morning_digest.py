#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-Chrome Morning Digest view over the Mutable Verified Engram.

Reads strictly verified, non-expired entries from EngramStore, drops low-corroboration,
slop/clickbait, and duplicate items, and emits crisp, scannable morning story cards:
headline, 1-line verified summary, source_url, fetched_utc, freshness/TTL badge, and
corroboration count.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Any
from urllib.parse import unquote_plus

from engram_ingest import scan_for_injection, scan_for_slop
from engram_store import EngramRecord, EngramStore, format_utc_iso, parse_utc_iso


_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class MorningStoryCard:
    headline: str
    summary: str
    source_url: str
    fetched_utc: str
    freshness_badge: str
    ttl_remaining_s: int
    corroboration_count: int
    entity_key: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _freshness_badge(rec: EngramRecord, now_s: float) -> tuple[str, int]:
    age_s = rec.age_seconds(now_s)
    rem_s = max(0, int(round(rec.ttl_remaining_s(now_s))))
    frac = age_s / max(float(rec.ttl_s), 1.0)
    if frac < 0.25:
        return "FRESH", rem_s
    if frac < 0.75:
        return "CURRENT", rem_s
    return "AGING", rem_s


def _clean_one_line_summary(text: str, max_chars: int = 160) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def _token_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_morning_digest(
    store: EngramStore,
    *,
    namespace: str | None = None,
    min_corroboration: int = 2,
    max_cards: int = 12,
    dedup_jaccard: float = 0.70,
) -> dict[str, Any]:
    """Build filtered, deduplicated, ranked Zero-Chrome Morning Story Cards."""
    now_s = store._now()
    candidates = store.list_entries(namespace=namespace, status="verified", include_expired=False)

    dropped_counts = {
        "var_excluded": 0,
        "low_corroboration": 0,
        "slop_or_injection": 0,
        "duplicate": 0,
    }
    eligible: list[tuple[EngramRecord, str, str]] = []
    for rec in candidates:
        if rec.kind == "var":
            dropped_counts["var_excluded"] += 1
            continue
        if rec.corroboration_count < min_corroboration:
            dropped_counts["low_corroboration"] += 1
            continue
        headline = rec.headline if rec.headline else rec.entity_key.replace("_", " ").replace("-", " ").title()
        summary = _clean_one_line_summary(rec.canonical_value)
        combined = f"{headline} {summary} {rec.source_url} {unquote_plus(rec.source_url)}"
        if scan_for_slop(f"{headline} {summary}") or scan_for_injection(combined):
            dropped_counts["slop_or_injection"] += 1
            continue
        eligible.append((rec, headline, summary))

    # Rank highest corroboration first, then freshest remaining fraction, then newest timestamp.
    eligible.sort(
        key=lambda item: (
            item[0].corroboration_count,
            item[0].ttl_remaining_s(now_s) / max(float(item[0].ttl_s), 1.0),
            parse_utc_iso(item[0].fetched_utc),
        ),
        reverse=True,
    )

    seen_groups: set[str] = set()
    seen_hashes: set[str] = set()
    seen_headline_tokens: list[set[str]] = []
    cards: list[MorningStoryCard] = []

    for rec, headline, summary in eligible:
        if len(cards) >= max_cards:
            break
        if rec.excerpt_sha256 in seen_hashes:
            dropped_counts["duplicate"] += 1
            continue
        if rec.story_group and rec.story_group in seen_groups:
            dropped_counts["duplicate"] += 1
            continue
        toks = _token_set(headline)
        if any(_jaccard(toks, prev) >= dedup_jaccard for prev in seen_headline_tokens):
            dropped_counts["duplicate"] += 1
            continue

        seen_hashes.add(rec.excerpt_sha256)
        if rec.story_group:
            seen_groups.add(rec.story_group)
        seen_headline_tokens.append(toks)
        badge, rem_s = _freshness_badge(rec, now_s)
        cards.append(
            MorningStoryCard(
                headline=headline,
                summary=summary,
                source_url=rec.source_url,
                fetched_utc=rec.fetched_utc,
                freshness_badge=badge,
                ttl_remaining_s=rem_s,
                corroboration_count=rec.corroboration_count,
                entity_key=rec.entity_key,
            )
        )

    return {
        "generated_utc": format_utc_iso(now_s),
        "card_count": len(cards),
        "dropped": dropped_counts,
        "cards": [c.to_dict() for c in cards],
        "certifies_zero_unknowns": False,
    }


def format_digest_human(digest: dict[str, Any]) -> str:
    """Render scannable Zero-Chrome morning cards for terminal display."""
    cards = digest["cards"]
    if not cards:
        return "Morning Digest: no verified fresh stories available."
    lines = [f"Morning Digest ({digest['card_count']} verified stories | {digest['generated_utc']})"]
    for idx, c in enumerate(cards, start=1):
        rem_min = max(1, int(round(c["ttl_remaining_s"] / 60.0)))
        lines.append(
            f"{idx}. [{c['freshness_badge']} | {rem_min}m TTL | {c['corroboration_count']} sources] {c['headline']}"
        )
        lines.append(f"   {c['summary']}")
        lines.append(f"   {c['source_url']} ({c['fetched_utc']})")
    return "\n".join(lines)


def format_digest_json(digest: dict[str, Any]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True)
