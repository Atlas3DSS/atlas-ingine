#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full-General Model-Agnostic 1.0x Logprob Miss-Trigger Router.

Works identically across Qwen4, Qwen3.8-Flash-Next, DeepSeek-V4.1, or any serving engine
exposing standard OpenAI-compatible POST /v1/chat/completions with logprobs=true and
top_logprobs=5 (zero architecture-specific weight hacks, zero 6x multi-sampling).

Loop:
1. O(1) Mutable Verified Engram lookup (~0 ms): if verified + fresh TTL, return answer + citation
   immediately with 0 LLM calls and 0 search calls.
2. On miss or expired TTL: execute ONE (1.0x) OpenAI-compatible completion with logprobs,
   compute the free 8-feature uncertainty score u in [0, 1].
3. If u >= threshold (or expired record requires refresh): call pluggable search backend ->
   ASSUME_DEFAULT_CRAP quarantine & typed extraction -> optimistic CAS commit into EngramStore ->
   immediately available for O(1) hits on the next turn.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from typing import Any, Callable, Protocol
from urllib import request as urllib_request

from engram_ingest import RawWebSnippet, ingest_snippet_batch
from engram_store import EngramRecord, EngramStore


@dataclass(frozen=True)
class ModelLogprobResponse:
    """Model-agnostic single-pass (1.0x) completion + token logprobs."""

    model: str
    answer_text: str
    token_logprobs: list[dict[str, Any]]
    latency_ms: float


class CompletionClient(Protocol):
    """Protocol for any OpenAI-compatible /v1/chat/completions + logprobs backend."""

    def complete_with_logprobs(self, query: str, *, system_prompt: str = "") -> ModelLogprobResponse:
        ...


class OpenAICompatLogprobClient:
    """Zero-dependency stdlib OpenAI /v1/chat/completions client (full-general across LLMs)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        timeout_s: float = 30.0,
        max_tokens: int = 128,
        top_logprobs: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.top_logprobs = int(top_logprobs)

    def complete_with_logprobs(self, query: str, *, system_prompt: str = "") -> ModelLogprobResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib_request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choice = raw["choices"][0]
        content = str(choice["message"]["content"]).strip()
        lp_content = choice.get("logprobs", {}).get("content", []) or []
        return ModelLogprobResponse(
            model=str(raw.get("model", self.model)),
            answer_text=content,
            token_logprobs=list(lp_content),
            latency_ms=elapsed_ms,
        )


@dataclass(frozen=True)
class LogprobUncertaintyFeatures:
    """Free 1.0x 8-feature uncertainty profile derived from one pass of OpenAI logprobs."""

    mean_neg_logprob: float
    max_neg_logprob: float
    p90_neg_logprob: float
    min_top1_top2_margin: float
    mean_top1_top2_margin: float
    mean_top5_entropy: float
    max_top5_entropy: float
    low_conf_token_frac: float
    uncertainty_score: float
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_logprob_uncertainty(token_logprobs: list[dict[str, Any]]) -> LogprobUncertaintyFeatures:
    """Extract 8 single-pass uncertainty features and a calibrated score u in [0, 1]."""
    if not token_logprobs:
        return LogprobUncertaintyFeatures(
            mean_neg_logprob=5.0,
            max_neg_logprob=5.0,
            p90_neg_logprob=5.0,
            min_top1_top2_margin=0.0,
            mean_top1_top2_margin=0.0,
            mean_top5_entropy=1.6094,
            max_top5_entropy=1.6094,
            low_conf_token_frac=1.0,
            uncertainty_score=1.0,
            token_count=0,
        )

    neg_lps: list[float] = []
    margins: list[float] = []
    entropies: list[float] = []
    low_conf = 0
    for item in token_logprobs:
        lp1 = min(0.0, float(item.get("logprob", -5.0)))
        nlp = -lp1
        neg_lps.append(nlp)
        if math.exp(lp1) < 0.50:
            low_conf += 1

        tops = item.get("top_logprobs") or []
        if len(tops) >= 2:
            sorted_lps = sorted((min(0.0, float(t["logprob"])) for t in tops), reverse=True)
            margins.append(max(0.0, sorted_lps[0] - sorted_lps[1]))
            probs = [math.exp(x) for x in sorted_lps]
            z = sum(probs)
            if z > 0.0:
                ent = -sum((p / z) * math.log(max(p / z, 1e-12)) for p in probs)
            else:
                ent = 0.0
            entropies.append(ent)
        else:
            p1 = max(1e-12, min(1.0, math.exp(lp1)))
            p_rem = max(1e-12, 1.0 - p1)
            margins.append(max(0.0, lp1 - math.log(p_rem)))
            entropies.append(-(p1 * math.log(p1) + p_rem * math.log(p_rem)))

    sorted_nlp = sorted(neg_lps)
    p90_idx = min(len(sorted_nlp) - 1, int(math.floor(0.90 * (len(sorted_nlp) - 1))))
    mean_nlp = sum(neg_lps) / len(neg_lps)
    max_nlp = sorted_nlp[-1]
    p90_nlp = sorted_nlp[p90_idx]
    min_margin = min(margins)
    mean_margin = sum(margins) / len(margins)
    mean_ent = sum(entropies) / len(entropies)
    max_ent = max(entropies)
    low_frac = low_conf / len(neg_lps)

    # Bounded linear logit over the 8 features -> sigmoid in (0, 1).
    # Low neg-logprob, high margin, low entropy => score near 0 (confident); opposite => near 1 (uncertain).
    z_score = (
        1.20 * mean_nlp
        + 0.35 * max_nlp
        + 0.45 * p90_nlp
        - 0.70 * min_margin
        - 0.60 * mean_margin
        + 0.90 * mean_ent
        + 0.40 * max_ent
        + 1.60 * low_frac
        - 0.40
    )
    u = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z_score))))
    return LogprobUncertaintyFeatures(
        mean_neg_logprob=round(mean_nlp, 6),
        max_neg_logprob=round(max_nlp, 6),
        p90_neg_logprob=round(p90_nlp, 6),
        min_top1_top2_margin=round(min_margin, 6),
        mean_top1_top2_margin=round(mean_margin, 6),
        mean_top5_entropy=round(mean_ent, 6),
        max_top5_entropy=round(max_ent, 6),
        low_conf_token_frac=round(low_frac, 6),
        uncertainty_score=round(u, 6),
        token_count=len(neg_lps),
    )


def calibrate_threshold(labeled_scores: list[tuple[float, bool]]) -> dict[str, Any]:
    """Select exact threshold maximizing balanced accuracy on (uncertainty_score, needs_search) pairs."""
    if not labeled_scores:
        raise ValueError("labeled_scores must be non-empty")
    scores = sorted({s for s, _ in labeled_scores})
    candidates = [0.0] + [0.5 * (a + b) for a, b in zip(scores, scores[1:])] + [1.0]
    best_th = 0.45
    best_bal = -1.0
    for th in candidates:
        tp = sum(1 for s, y in labeled_scores if y and s >= th)
        fn = sum(1 for s, y in labeled_scores if y and s < th)
        tn = sum(1 for s, y in labeled_scores if not y and s < th)
        fp = sum(1 for s, y in labeled_scores if not y and s >= th)
        tpr = tp / max(1, tp + fn)
        tnr = tn / max(1, tn + fp)
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal = bal
            best_th = th
    return {
        "threshold": round(best_th, 6),
        "balanced_accuracy": round(best_bal, 6),
        "n_samples": len(labeled_scores),
    }


SearchBackend = Callable[[str, str], list[RawWebSnippet]]


@dataclass(frozen=True)
class RouteAnswer:
    query: str
    answer: str
    verified: bool
    source: str  # "engram_hit" | "websearch_committed" | "model_confident_1x" | "quarantined_fallback"
    source_url: str | None
    fetched_utc: str | None
    cas_version: int | None
    entity_key: str | None
    llm_calls: int
    search_calls: int
    quarantined_snippets: int
    lookup_latency_ms: float
    logprob_features: dict[str, Any] | None
    model_used: str | None
    certifies_zero_unknowns: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_zero_chrome(self) -> str:
        """Single-line Zero-Chrome human answer hiding all SQLite/CAS/TTL internals."""
        if self.verified and self.source_url:
            return f"{self.answer} [{self.source_url}]"
        if self.source_url:
            return f"{self.answer} (provisional) [{self.source_url}]"
        return f"{self.answer} (unverified model answer)"


class EngramRouter:
    """Real-time Lookup -> Free 1.0x Logprob Gate -> Search -> Quarantine -> CAS Commit loop."""

    def __init__(
        self,
        store: EngramStore,
        *,
        llm_client: CompletionClient | None = None,
        search_backend: SearchBackend | None = None,
        uncertainty_threshold: float = 0.45,
        min_corroboration_for_verified: int = 2,
        namespace: str = "default",
    ) -> None:
        self.store = store
        self.llm_client = llm_client
        self.search_backend = search_backend
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.min_corroboration_for_verified = int(min_corroboration_for_verified)
        self.namespace = namespace

    def ask(self, query: str, *, entity_key_hint: str | None = None) -> RouteAnswer:
        lookup_key = entity_key_hint.strip() if entity_key_hint else query.strip()
        lk = self.store.lookup(lookup_key, namespace=self.namespace, allow_ngram=True)

        # 1. Fast path: O(1) verified + fresh engram hit (~0 ms, 0 LLM calls, 0 search calls).
        if lk.hit and lk.fresh and lk.record is not None and lk.record.status == "verified":
            rec = lk.record
            return RouteAnswer(
                query=query,
                answer=rec.canonical_value,
                verified=True,
                source="engram_hit",
                source_url=rec.source_url,
                fetched_utc=rec.fetched_utc,
                cas_version=rec.version,
                entity_key=rec.entity_key,
                llm_calls=0,
                search_calls=0,
                quarantined_snippets=0,
                lookup_latency_ms=round(lk.latency_ms, 4),
                logprob_features=None,
                model_used=None,
                certifies_zero_unknowns=False,
            )

        # Protect exact Power-User kind='var' bindings: router/websearch may NEVER overwrite or downgrade them.
        if lk.hit and lk.record is not None and lk.record.kind == "var":
            rec = lk.record
            return RouteAnswer(
                query=query,
                answer="Protected exact variable cannot be overwritten by web search.",
                verified=False,
                source="protected_var_refused",
                source_url=rec.source_url,
                fetched_utc=rec.fetched_utc,
                cas_version=rec.version,
                entity_key=rec.entity_key,
                llm_calls=0,
                search_calls=0,
                quarantined_snippets=0,
                lookup_latency_ms=round(lk.latency_ms, 4),
                logprob_features=None,
                model_used=None,
                certifies_zero_unknowns=False,
            )

        expected_ver = lk.record.version if (lk.hit and lk.record is not None) else 0
        prior_key = lk.record.entity_key if (lk.hit and lk.record is not None) else lookup_key
        was_expired = lk.hit and lk.expired

        # 2. Miss or expired: free 1.0x logprob uncertainty check (if model client configured).
        llm_calls = 0
        lp_features: LogprobUncertaintyFeatures | None = None
        model_resp: ModelLogprobResponse | None = None
        trigger_search = was_expired

        if self.llm_client is not None:
            model_resp = self.llm_client.complete_with_logprobs(query)
            llm_calls = 1
            lp_features = compute_logprob_uncertainty(model_resp.token_logprobs)
            if lp_features.uncertainty_score >= self.uncertainty_threshold:
                trigger_search = True
        else:
            trigger_search = True

        if not trigger_search and model_resp is not None and lp_features is not None:
            return RouteAnswer(
                query=query,
                answer=model_resp.answer_text,
                verified=False,
                source="model_confident_1x",
                source_url=None,
                fetched_utc=None,
                cas_version=None,
                entity_key=None,
                llm_calls=llm_calls,
                search_calls=0,
                quarantined_snippets=0,
                lookup_latency_ms=round(lk.latency_ms, 4),
                logprob_features=lp_features.to_dict(),
                model_used=model_resp.model,
                certifies_zero_unknowns=False,
            )

        # 3. Search -> ASSUME_DEFAULT_CRAP quarantine -> CAS commit -> immediate availability.
        search_calls = 0
        quarantined_n = 0
        if self.search_backend is not None:
            search_calls = 1
            raw_snippets = self.search_backend(query, prior_key)
            outcome = ingest_snippet_batch(
                raw_snippets,
                min_corroboration_for_verified=self.min_corroboration_for_verified,
            )
            quarantined_n = outcome.quarantined_count
            if outcome.accepted_commit_payload is not None:
                p = outcome.accepted_commit_payload
                commit_key = p["entity_key"]
                # Align CAS expected_version to the exact target entity_key and protect kind='var'.
                existing_lk = self.store.lookup(commit_key, namespace=self.namespace, allow_ngram=False)
                if existing_lk.hit and existing_lk.record is not None and existing_lk.record.kind == "var":
                    return RouteAnswer(
                        query=query,
                        answer="Protected exact variable cannot be overwritten by web search.",
                        verified=False,
                        source="protected_var_refused",
                        source_url=existing_lk.record.source_url,
                        fetched_utc=existing_lk.record.fetched_utc,
                        cas_version=existing_lk.record.version,
                        entity_key=existing_lk.record.entity_key,
                        llm_calls=llm_calls,
                        search_calls=search_calls,
                        quarantined_snippets=quarantined_n,
                        lookup_latency_ms=round(lk.latency_ms, 4),
                        logprob_features=lp_features.to_dict() if lp_features is not None else None,
                        model_used=model_resp.model if model_resp is not None else None,
                        certifies_zero_unknowns=False,
                    )
                eff_expected_ver = existing_lk.record.version if (existing_lk.hit and existing_lk.record is not None) else 0
                aliases = list(p.get("aliases", []))
                if query.strip() and query.strip() not in aliases:
                    aliases.append(query.strip())
                rec: EngramRecord
                rec, _ = self.store.commit(
                    entity_key=commit_key,
                    canonical_value=p["canonical_value"],
                    value_type=p["value_type"],
                    source_url=p["source_url"],
                    fetched_utc=p["fetched_utc"],
                    volatility_class=p["volatility_class"],
                    ttl_s=p["ttl_s"],
                    excerpt_sha256=p["excerpt_sha256"],
                    corroboration_count=p["corroboration_count"],
                    status=p["status"],
                    expected_version=eff_expected_ver,
                    namespace=self.namespace,
                    kind="fact",
                    aliases=aliases,
                    headline=p["headline"],
                    story_group=p["story_group"],
                )
                return RouteAnswer(
                    query=query,
                    answer=rec.canonical_value,
                    verified=(rec.status == "verified"),
                    source="websearch_committed",
                    source_url=rec.source_url,
                    fetched_utc=rec.fetched_utc,
                    cas_version=rec.version,
                    entity_key=rec.entity_key,
                    llm_calls=llm_calls,
                    search_calls=search_calls,
                    quarantined_snippets=quarantined_n,
                    lookup_latency_ms=round(lk.latency_ms, 4),
                    logprob_features=lp_features.to_dict() if lp_features is not None else None,
                    model_used=model_resp.model if model_resp is not None else None,
                    certifies_zero_unknowns=False,
                )

        # Fallback: every search snippet was quarantined or no search backend provided.
        fallback_ans = model_resp.answer_text if model_resp is not None else "No verified answer available."
        return RouteAnswer(
            query=query,
            answer=fallback_ans,
            verified=False,
            source="quarantined_fallback",
            source_url=None,
            fetched_utc=None,
            cas_version=expected_ver if expected_ver > 0 else None,
            entity_key=prior_key if expected_ver > 0 else None,
            llm_calls=llm_calls,
            search_calls=search_calls,
            quarantined_snippets=quarantined_n,
            lookup_latency_ms=round(lk.latency_ms, 4),
            logprob_features=lp_features.to_dict() if lp_features is not None else None,
            model_used=model_resp.model if model_resp is not None else None,
            certifies_zero_unknowns=False,
        )
