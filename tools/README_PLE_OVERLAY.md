# `atlas_ple_overlay.py`

Zero-dependency, pure-stdlib Python CLI (Apache-2.0) for building, inspecting, applying, exporting, and clearing live Paged-PLE n-gram overlays against `Atlas3DSS/atlas-ingine` (`main @ af0ea3cd`).

Base model weights are never opened for write (`base_ple_edits == 0`). Overlays live in an immutable in-memory snapshot checked ahead of the paged PLE cache and peel off bit-for-bit on `DELETE /v1/ple-overlay`.

## Three-Line Quickstart

Start `ingine-serve` on a `qwen4exp` checkpoint with paged PLE (`--ple-cache-mb 256`, optional startup `--ple-overlay overlay.pleovl`), then run:

```bash
python3 atlas_ple_overlay.py build --from-json overlay.json --out overlay.pleovl
python3 atlas_ple_overlay.py apply --url http://127.0.0.1:8080 --overlay overlay.pleovl
python3 atlas_ple_overlay.py clear --url http://127.0.0.1:8080
```

Run an end-to-end SHA-256 parity check (`status -> apply -> export == disk SHA-256 -> clear -> status=inactive`):

```bash
python3 atlas_ple_overlay.py demo-roundtrip --url http://127.0.0.1:8080 --overlay overlay.pleovl
```

## Subcommands

All subcommands support `--json` for structured output and exit `0` on success or `2` on validation, transport, or protocol error.

| Subcommand | Description |
| --- | --- |
| `inspect <file>` | Offline verification of `PLOVL01` header, row dimension, dtype (`f32`/`bf16`), uniqueness of `row_idx`, finiteness, `<= 64 MiB` bounds, and SHA-256. Optional `--max-rows N`. |
| `build --from-json <in.json> --out <out.pleovl>` | Validates explicit `rows` JSON, sorts `row_idx` ascending, packs canonical `PLOVL01` binary (`--dtype f32` default or `bf16`), writes atomically, and prints SHA-256. |
| `status --url <http://...>` | `GET /v1/ple-overlay` summary showing `active`, `entry_count`, `overlay_bytes`, `serialized_bytes`, `overlay_hits`, `ple_cache_evictions`, and `base_ple_edits`. |
| `apply --url <http://...> (--overlay <file> \| --from-json <in.json>) [--dry-run]` | Validates locally before network I/O, then sends `POST /v1/ple-overlay` as `application/octet-stream` or `application/json` with explicit `Content-Length`. |
| `export --url <http://...> --out <backup.pleovl>` | `GET /v1/ple-overlay/export`, verifies the returned `PLOVL01` payload before writing, writes atomically to `--out`, and prints SHA-256. |
| `clear --url <http://...>` | `DELETE /v1/ple-overlay` and verifies `active == false` and `base_ple_edits == 0`. |
| `demo-roundtrip --url <http://...> --overlay <file>` | Executes `status -> apply -> export` SHA-256 parity check `-> clear -> status=inactive`. |

## Wire Format (`PLOVL01`, `main @ af0ea3cd`)

- **Header (`24` bytes, little-endian `<8sIIQ`):**
  - `magic`: `b"PLOVL01\x00"` (8 bytes)
  - `ple_head_dim`: `uint32` (`> 0`; `128` on `Qwen4-35B-A3B`)
  - `dtype`: `uint32` (`1` = `f32`, `2` = `bf16`; server `/v1/ple-overlay/export` emits canonical sorted `f32`)
  - `row_count`: `uint64` (`>= 1`)
- **Row record (`8 + ple_head_dim * elem_bytes`):** little-endian `uint64` `row_idx` followed by `ple_head_dim` finite `float32` (`4` bytes each) or `bf16` (`uint16`, `2` bytes each) values. For `ple_head_dim = 128` in `f32`, `32` / `64` / `128` rows serialize to `16,664` / `33,304` / `66,584` bytes.
- **JSON input (`apply --from-json`):** Accepts `"rows"` (`row_idx` plus either `"values"` or `"bf16"`) and/or `"edits"` (`target_text`/`target_tokens`, `donor_text`/`donor_tokens`, optional `scale` with `|scale| <= 100`, optional `heads` in `all|bigram|trigram`). Rejects `"path"` and `"save_path"` locally, matching the server HTTP contract.

## Scope Boundary: Raw N-Gram Overlays vs. Verified Ledger

Paged-PLE overlays patch hashed n-gram embedding rows cleanly in memory without touching base weights, which is suited for routing activation experiments and reversible row swaps. They are not an exact key-value store for canonical mutable facts. On `Qwen4-35B-A3B`, digit trigrams collide: `"443"` (`[19, 19, 18]`) and `"8443"` (`[23, 19, 19, 18]`) hash to the same `16/16` PLE rows (`0 / 248,320` first-step logit differences in live `ingine-serve`). Route exact mutable numeric facts (such as `443 -> 8443`, ports, balances, and audit records) to the external SQLite Verified Ledger rather than raw n-gram overlays.

## Security Defaults

- **Strict URL allowlist:** Only `http://` and `https://` base URLs are accepted. Embedded credentials, fragments, query strings on base URLs, whitespace, and control/CRLF characters are rejected.
- **Redirect hardening:** `_SafeRedirectHandler` rejects redirects to non-HTTP(S) schemes (`file://`, `ftp://`, `gopher://`, `data:`), CRLF/whitespace `Location` headers, `https://` to `http://` downgrades, redirect loops (`> 3` hops), and redirects on `POST` or `DELETE`. Cross-origin `GET` redirects strip `Authorization`.
- **Hard 64 MiB cap:** Local file reads (`O_NOFOLLOW`, regular files only), JSON parses (strict finite numbers, rejecting `NaN`/`Infinity`), HTTP request bodies, and HTTP responses (declared `Content-Length` and chunked stream reads) enforce a strict `67,108,864`-byte upper bound.
- **Timeouts and headers:** `--timeout` must be finite in `(0, 300]` seconds. No `Origin` header is ever sent (the server rejects cross-origin `/v1/ple-overlay` mutations with HTTP `403`). Optional bearer authentication reads `ATLAS_API_KEY` from the environment and never prints or serializes the token.
- **Atomic writes:** `build` and `export` refuse symlinks (including dangling symlinks) and directories, sync to a sibling temporary file, and atomically rename via `os.replace`.

## Testing

```bash
python3 -B -m unittest discover -s . -p 'test_atlas_ple_overlay.py' -v
```
