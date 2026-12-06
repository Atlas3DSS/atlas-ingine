# Mutable Verified Engram Prototype (Zero-Chrome and Power-User Coder Lanes)

Standalone pure-Python + stdlib SQLite prototype of the real-time `Lookup -> Free 1.0x Logprob Gate -> WebSearch -> Quarantine Ingest -> CAS Commit` loop. Runs entirely on CPU with zero third-party packages and zero GPU requirements.

**Scope boundary:** Strictly outside closed-book benchmarks. `certifies_zero_unknowns = false`.

---

## 1. Dual-Lane Architecture Over One Verified CAS/N-Gram Engine

Both user surfaces share the exact same SQLite CAS ledger (`engram_store.py`), SHA-256 hash-chained append-only rollback journal, TTL expiry clock, and bounded LRU eviction policy, while keeping their interfaces cleanly separated:

| Dimension | Zero-Chrome Lane (Everyday / Morning Briefing) | Power-User Coder Lane (Typed Config / Templates) |
|---|---|---|
| **Modules** | `engram_router.py`, `morning_digest.py`, `engram_cli.py` | `engram_sdk.py`, `engram_cli.py` |
| **CLI Subcommands** | `ask`, `digest`, `status`, `rollback`, `audit` | `var set\|get\|list\|diff`, `resolve`, `journal`, `export` |
| **Output Surface** | Single-line verified answer + URL citation (`ask`); scannable morning story cards (`digest`: headline, 1-line summary, URL, timestamp, freshness/TTL badge, corroboration count); zero raw web chrome | Exact typed values (`int`, `float`, `bool`, `str`, `json`), fail-closed `{{vl:key}}` / `{{vl:namespace/key}}` template rendering, field-level version diffs, and machine-readable JSON receipts (`--json`) |
| **Lookup Semantics** | O(1) exact key first, then normalized token n-gram alias match (`fact` / `prose` only) | Exact-match Verified Ledger ONLY for `kind="var"` (zero n-gram fuzzing: `443` vs `8443` never collide); optional normalized n-gram aliases exclusively for `kind="prose"` slots |
| **Freshness & Hygiene** | Automatic TTL expiry; `digest` drops unverified, expired, low-corroboration (`< 2` domains), clickbait/slop, and duplicate items (`story_group`, `excerpt_sha256`, headline Jaccard `>= 0.70`) | Optimistic CAS (`expected_version`) blocks silent overwrites; fail-closed `resolve` aborts on missing, expired, or provisional keys |

---

## 2. Honest Architectural Boundary (Full-General vs Partial-General)

- **Full-general external layer (this prototype):** The SQLite CAS Verified Ledger, mutable n-gram alias table, `ASSUME_DEFAULT_CRAP` quarantine, and `1.0x` 8-feature logprob miss-trigger router operate strictly over standard OpenAI-compatible `POST /v1/chat/completions` (`logprobs=true`, `top_logprobs=5`). It is model-agnostic across `Qwen4`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1`, and any other OpenAI-compatible serving backend, with zero architecture-specific weight modifications and zero `6x` multi-sampling overhead.
- **Partial-general in-weight patching (out of scope here):** In-weight `~23 KB` PLE table patching applies only to model architectures shipping native PLE/Engram lookup tables and must never be used for exact numeric or configuration keys (such as ports `443` vs `8443`), where hash or subspace collisions break exactness. Exact keys stay permanently in the external Verified Ledger.

---

## 3. Core Invariants and Module Map

| File | Role |
|---|---|
| `engram_store.py` | O(1) SQLite CAS ledger (`engrams`, `ngram_aliases`, `journal`), mandatory provenance (`entity_key`, `canonical_value`, `source_url`, `fetched_utc`, `volatility_class`, `ttl_s`, `excerpt_sha256`, `corroboration_count`, `status`), multi-connection atomic `BEGIN IMMEDIATE` optimistic CAS (`UPDATE ... WHERE version=? AND kind=?`, `CASConflictError`), immutable `kind` enforcement, instant monotonic rollback restoring persisted n-gram aliases, field diff, automatic TTL expiry, bounded LRU working-set eviction, and whole-ledger SHA-256 chain + full-column live-row + alias verification raising `TamperDetectedError` fail-closed on read/write boundaries |
| `engram_ingest.py` | Every raw snippet enters tagged `ASSUME_DEFAULT_CRAP`; enforces HTTP/HTTPS URL, ISO-8601 UTC timestamp, and exact `excerpt_sha256` match; deterministic prompt-injection quarantine across every text field including raw and URL-decoded `source_url` and aliases, blocking chat control tags (`<\|im_start\|>`, `</tool_call>`), `TOOL_CALL:` directives, instruction overrides, script/SQL payloads, and zero-width/bidi Unicode spoofing (0-escape boundary, never executes raw web prose); clickbait/slop filter; typed schema validation; distinct-domain corroboration counting |
| `engram_router.py` | Model-agnostic `OpenAICompatLogprobClient` (`POST /v1/chat/completions`), single-pass (`1.0x`) 8-feature logprob uncertainty scorer (`mean/max/p90` negative logprob, `min/mean` top-1/top-2 margin, `mean/max` top-5 entropy, low-confidence token fraction), empirical threshold calibrator, and full `Lookup -> 1.0x Logprob Gate -> Search -> Quarantine -> CAS Commit` loop with immediate next-turn O(1) hits and strict refusal to overwrite or downgrade Power-User `kind="var"` bindings |
| `morning_digest.py` | Zero-Chrome Morning Digest builder and formatter: verified non-expired non-var stories only, minimum corroboration filter, slop/injection screen (including URLs), 3-way deduplication, and `FRESH` / `CURRENT` / `AGING` TTL badges |
| `engram_sdk.py` | Power-User Coder API: `bind_var`, `get_var`, `list_vars`, `bind_prose`, `resolve_prose`, fail-closed `resolve_template` (`{{vl:key}}` / `{{vl:ns/key}}`, rejecting malformed/unclosed/empty/missing/expired/provisional placeholders), `diff`, `rollback`, `journal`, and SHA-256 `export_snapshot` |
| `engram_cli.py` | Dual-lane CLI exposing both Zero-Chrome (`ask`, `digest`, `status`, `rollback`, `audit`) and Power-User Coder (`var`, `resolve`, `journal`, `export`) subcommands |
| `test_engram_proto.py` | Zero-mock test suite using real temporary SQLite files, 50-trial multi-connection concurrent CAS barrier races, live-row/delete/unjournaled-insert/alias/journal tamper probes with fail-closed `TamperDetectedError` assertions, protected `kind="var"` immutability probes, URL/alias/template quarantine probes, LRU-eviction rollback alias restoration, real loopback `ThreadingHTTPServer` OpenAI endpoints (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`), deterministic clocks, and full CLI coverage |

---

## 4. Usage Examples

### Zero-Chrome Lane

```bash
python3 -B engram_cli.py --db state.sqlite3 ask "What is the cluster uptime?" --llm-url http://127.0.0.1:8000 --model Qwen4-35B-A3B
python3 -B engram_cli.py --db state.sqlite3 digest
python3 -B engram_cli.py --db state.sqlite3 status
python3 -B engram_cli.py --db state.sqlite3 rollback cluster_uptime --to-version 1
python3 -B engram_cli.py --db state.sqlite3 audit --json
```

### Power-User Coder Lane

```bash
python3 -B engram_cli.py --db state.sqlite3 var set https_port 443 --type int --namespace prod
python3 -B engram_cli.py --db state.sqlite3 var set alt_port 8443 --type int --namespace prod
python3 -B engram_cli.py --db state.sqlite3 var set https_port 444 --type int --namespace prod --expected-version 1
python3 -B engram_cli.py --db state.sqlite3 var diff https_port --v-from 1 --v-to 2 --namespace prod
python3 -B engram_cli.py --db state.sqlite3 resolve "listen={{vl:https_port}} alt={{vl:alt_port}}" --namespace prod --json
python3 -B engram_cli.py --db state.sqlite3 journal --key https_port --namespace prod
python3 -B engram_cli.py --db state.sqlite3 export --namespace prod --out prod_snapshot.json
```

---

## 5. Verification

Run the zero-mock test suite and strict stdlib `trace` line coverage (`>= 95.0%` per file, `0` pragmas, `0` mocks):

```bash
python3 -B test_engram_proto.py
```

Verified strict executable line coverage (`COVERAGE_OK`, all 7 files `>= 95.0%`, `0` pragmas via `tokenize`, `0` AST mocks):

| Module | Covered / Active Lines | Strict Coverage |
|---|---:|---:|
| `engram_store.py` | `426 / 427` | `99.8%` |
| `engram_ingest.py` | `133 / 133` | `100.0%` |
| `engram_router.py` | `192 / 195` | `98.5%` |
| `morning_digest.py` | `96 / 97` | `99.0%` |
| `engram_sdk.py` | `117 / 118` | `99.2%` |
| `engram_cli.py` | `174 / 176` | `98.9%` |
| `test_engram_proto.py` | `608 / 629` | `96.7%` |
