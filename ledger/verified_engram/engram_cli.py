#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dual-Lane CLI for the Mutable Verified Engram prototype.

Cleanly separates two surfaces over the exact same SQLite CAS/n-gram ledger:
- Zero-Chrome Lane: ask, digest, status, rollback, audit
- Power-User Coder Lane: var (set|get|list|diff), resolve, journal, export
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from engram_ingest import RawWebSnippet
from engram_router import EngramRouter, OpenAICompatLogprobClient
from engram_sdk import EngramCoderSDK, dumps_receipt
from engram_store import EngramStore
from morning_digest import build_morning_digest, format_digest_human, format_digest_json


def load_fixture_search_backend(fixture_path: Path) -> Any:
    """Load a deterministic local JSON search index [{query_match, snippets: [...]}] for CLI runs."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))

    def _search(query: str, entity_key: str) -> list[RawWebSnippet]:
        q_low = query.lower()
        k_low = entity_key.lower()
        out: list[RawWebSnippet] = []
        for entry in raw:
            needle = str(entry.get("match", "")).lower()
            if needle and (needle in q_low or needle in k_low):
                for sn in entry.get("snippets", []):
                    out.append(
                        RawWebSnippet(
                            entity_key=str(sn["entity_key"]),
                            raw_excerpt=str(sn["raw_excerpt"]),
                            source_url=str(sn["source_url"]),
                            fetched_utc=str(sn["fetched_utc"]),
                            excerpt_sha256=str(sn["excerpt_sha256"]),
                            candidate_value=str(sn["candidate_value"]),
                            value_type=str(sn.get("value_type", "str")),
                            volatility_class=str(sn.get("volatility_class", "daily")),
                            ttl_s=sn.get("ttl_s"),
                            headline=str(sn.get("headline", "")),
                            story_group=str(sn.get("story_group", "")),
                            aliases=tuple(sn.get("aliases", [])),
                            trust_tag=str(sn.get("trust_tag", "ASSUME_DEFAULT_CRAP")),
                        )
                    )
        return out

    return _search


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="engram", description="Mutable Verified Engram Dual-Lane CLI")
    ap.add_argument("--db", required=True, help="Path to SQLite Verified Ledger file")
    ap.add_argument("--max-entries", type=int, default=2048)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --- Zero-Chrome Lane ---
    p_ask = sub.add_parser("ask", help="Zero-Chrome single-line verified answer")
    p_ask.add_argument("query")
    p_ask.add_argument("--namespace", default="default")
    p_ask.add_argument("--llm-url", default="")
    p_ask.add_argument("--model", default="Qwen4-35B-A3B")
    p_ask.add_argument("--search-fixture", default="")
    p_ask.add_argument("--threshold", type=float, default=0.45)
    p_ask.add_argument("--min-corroboration", type=int, default=2)
    p_ask.add_argument("--json", action="store_true", dest="as_json")

    p_dig = sub.add_parser("digest", help="Zero-Chrome Morning Digest verified story cards")
    p_dig.add_argument("--namespace", default=None)
    p_dig.add_argument("--min-corroboration", type=int, default=2)
    p_dig.add_argument("--max-cards", type=int, default=12)
    p_dig.add_argument("--json", action="store_true", dest="as_json")

    p_st = sub.add_parser("status", help="Concise store health and chain integrity summary")
    p_st.add_argument("--json", action="store_true", dest="as_json")

    p_rb = sub.add_parser("rollback", help="Instant monotonic CAS rollback to a historical version")
    p_rb.add_argument("entity_key")
    p_rb.add_argument("--to-version", type=int, required=True)
    p_rb.add_argument("--namespace", default="default")
    p_rb.add_argument("--json", action="store_true", dest="as_json")

    p_aud = sub.add_parser("audit", help="Whole-ledger SHA-256 chain audit receipt")
    p_aud.add_argument("--json", action="store_true", dest="as_json")

    # --- Power-User Coder Lane ---
    p_var = sub.add_parser("var", help="Power-User exact typed variable bindings (443 vs 8443 safe)")
    var_sub = p_var.add_subparsers(dest="var_cmd", required=True)

    pv_set = var_sub.add_parser("set", help="CAS-versioned exact typed variable set")
    pv_set.add_argument("key")
    pv_set.add_argument("value")
    pv_set.add_argument("--type", dest="value_type", default="str")
    pv_set.add_argument("--namespace", default="prod")
    pv_set.add_argument("--expected-version", type=int, default=0)
    pv_set.add_argument("--source-url", default="local://coder-cli")
    pv_set.add_argument("--volatility", default="static")
    pv_set.add_argument("--ttl", type=int, default=None)
    pv_set.add_argument("--json", action="store_true", dest="as_json")

    pv_get = var_sub.add_parser("get", help="Exact-match variable lookup")
    pv_get.add_argument("key")
    pv_get.add_argument("--namespace", default="prod")
    pv_get.add_argument("--json", action="store_true", dest="as_json")

    pv_ls = var_sub.add_parser("list", help="List exact variables in namespace")
    pv_ls.add_argument("--namespace", default="prod")
    pv_ls.add_argument("--json", action="store_true", dest="as_json")

    pv_diff = var_sub.add_parser("diff", help="Field-by-field version diff")
    pv_diff.add_argument("key")
    pv_diff.add_argument("--v-from", type=int, required=True)
    pv_diff.add_argument("--v-to", type=int, required=True)
    pv_diff.add_argument("--namespace", default="prod")
    pv_diff.add_argument("--json", action="store_true", dest="as_json")

    p_res = sub.add_parser("resolve", help="Fail-closed {{vl:key}} template interpolation")
    p_res.add_argument("template")
    p_res.add_argument("--namespace", default="prod")
    p_res.add_argument("--json", action="store_true", dest="as_json")

    p_jrn = sub.add_parser("journal", help="Inspect immutable append-only rollback journal")
    p_jrn.add_argument("--key", default=None)
    p_jrn.add_argument("--namespace", default=None)
    p_jrn.add_argument("--limit", type=int, default=50)
    p_jrn.add_argument("--json", action="store_true", dest="as_json")

    p_exp = sub.add_parser("export", help="Export verified namespace snapshot with SHA-256 digest")
    p_exp.add_argument("--namespace", default=None)
    p_exp.add_argument("--out", default="")
    p_exp.add_argument("--json", action="store_true", dest="as_json")

    return ap


def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with EngramStore(args.db, max_entries=args.max_entries) as store:
        if args.cmd == "ask":
            llm = OpenAICompatLogprobClient(args.llm_url, args.model) if args.llm_url else None
            search_fn = load_fixture_search_backend(Path(args.search_fixture)) if args.search_fixture else None
            router = EngramRouter(
                store,
                llm_client=llm,
                search_backend=search_fn,
                uncertainty_threshold=args.threshold,
                min_corroboration_for_verified=args.min_corroboration,
                namespace=args.namespace,
            )
            ans = router.ask(args.query)
            print(dumps_receipt(ans.to_dict()) if args.as_json else ans.format_zero_chrome())
            return 0

        if args.cmd == "digest":
            dig = build_morning_digest(
                store,
                namespace=args.namespace,
                min_corroboration=args.min_corroboration,
                max_cards=args.max_cards,
            )
            print(format_digest_json(dig) if args.as_json else format_digest_human(dig))
            return 0

        if args.cmd == "status":
            st = store.stats()
            if args.as_json:
                print(dumps_receipt(st))
            else:
                chain_str = "OK" if st["chain_valid"] else "TAMPERED"
                print(
                    f"Engram: {st['verified_fresh']} verified, {st['provisional_fresh']} provisional, "
                    f"{st['expired']} expired ({st['live_entries']}/{st['max_entries']} LRU) | chain={chain_str}"
                )
            return 0 if st["chain_valid"] else 2

        if args.cmd == "rollback":
            sdk = EngramCoderSDK(store, default_namespace=args.namespace)
            rec = sdk.rollback(args.entity_key, args.to_version, namespace=args.namespace)
            if args.as_json:
                print(dumps_receipt(rec))
            else:
                print(
                    f"Rolled back {rec['namespace']}/{rec['entity_key']} to v{rec['restored_from_version']} "
                    f"-> v{rec['new_version']}: {rec['canonical_value']}"
                )
            return 0

        if args.cmd == "audit":
            chain = store.verify_chain()
            st = store.stats()
            receipt = {"audit_chain": chain, "stats": st, "certifies_zero_unknowns": False}
            if args.as_json:
                print(dumps_receipt(receipt))
            else:
                state = "VALID" if chain["valid"] else f"TAMPERED ({chain['error']})"
                print(f"Audit: {state} | journal={chain['journal_entries']} | head={chain.get('head_hash', 'none')}")
            return 0 if chain["valid"] else 2

        sdk = EngramCoderSDK(store)
        if args.cmd == "var":
            if args.var_cmd == "set":
                res = sdk.bind_var(
                    args.key,
                    args.value,
                    value_type=args.value_type,
                    namespace=args.namespace,
                    expected_version=args.expected_version,
                    source_url=args.source_url,
                    volatility_class=args.volatility,
                    ttl_s=args.ttl,
                )
                if args.as_json:
                    print(dumps_receipt(res))
                else:
                    r = res["record"]
                    print(f"{r['namespace']}/{r['entity_key']}={r['canonical_value']} ({r['value_type']}, v{r['version']})")
                return 0
            if args.var_cmd == "get":
                res = sdk.get_var(args.key, namespace=args.namespace)
                print(dumps_receipt(res) if args.as_json else str(res["typed_value"]))
                return 0
            if args.var_cmd == "list":
                rows = sdk.list_vars(namespace=args.namespace)
                if args.as_json:
                    print(dumps_receipt({"namespace": args.namespace, "vars": rows, "certifies_zero_unknowns": False}))
                else:
                    for r in rows:
                        print(f"{r['namespace']}/{r['entity_key']}={r['typed_value']} ({r['value_type']}, v{r['version']})")
                return 0
            if args.var_cmd == "diff":
                res = sdk.diff(args.key, args.v_from, args.v_to, namespace=args.namespace)
                print(dumps_receipt(res) if args.as_json else f"diff {args.key} v{args.v_from}->v{args.v_to}: {res['changes']}")
                return 0

        if args.cmd == "resolve":
            res = sdk.resolve_template(args.template, namespace=args.namespace)
            print(dumps_receipt(res.to_dict()) if args.as_json else res.rendered)
            return 0

        if args.cmd == "journal":
            res = sdk.journal(key=args.key, namespace=args.namespace, limit=args.limit)
            if args.as_json:
                print(dumps_receipt(res))
            else:
                for e in res["entries"]:
                    print(
                        f"#{e['seq']} {e['op']} {e['namespace']}/{e['entity_key']} "
                        f"v{e['prev_version']}->v{e['new_version']} [{e['status']}] {e['canonical_value']}"
                    )
            return 0

        if args.cmd == "export":
            snap = sdk.export_snapshot(namespace=args.namespace)
            txt = dumps_receipt(snap)
            if args.out:
                Path(args.out).write_text(txt + "\n", encoding="utf-8")
            if args.as_json or not args.out:
                print(txt)
            else:
                print(f"Exported {snap['entry_count']} entries -> {args.out} (sha256={snap['bundle_sha256']})")
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
