# Open N-Gram v2 (`.ong`) Tokenizer-Portable Standard and Lazy Local Compiler

Tokenizer-agnostic open binary format (`.ong`, version `2.0`) storing canonical UTF-8 byte spans, SHA-256 provenance, and optional UTF-8 negative bans, paired with a lazy local compiler and `.ongc` cache keyed strictly by `(pack_sha256, tokenizer_sha256)`.

## Wire Format Summary (`ONG2` v2.0)

Both C++20 (`native/include/ingine/open_ngram_format.h`) and Python (`ledger/open_ngram/ong_format.py`) read and write identical bytes:

- **Header (`80` bytes fixed):**
  - `magic[8]`: `ONG2\r\n\x1a\n`
  - `version_major` (`uint16 = 2`), `version_minor` (`uint16 = 0`), `flags` (`uint32`: bit 0 `HAS_NEGATIVE_BANS`, bit 1 `NFC_NORMALIZED`; unknown bits fail closed)
  - `span_count`, `ban_count`, `meta_len`, `spans_len`, `bans_len`, `reserved = 0` (`uint32` each)
  - `payload_sha256[32]` over `meta || spans || bans`
  - `header_sha256_prefix[8]` over bytes `0..72`
- **Metadata (`meta_len` bytes):** Compact sorted-key UTF-8 JSON (strictly rejecting `NaN`/`Infinity`, duplicate keys, and boolean/float coercion on `min_n`/`max_n` in both C++20 and Python) holding `pack_id`, `domain`, `created_utc`, `license`, `min_n`, `max_n`, `bpe_boundary_prefixes`, and sorted `source_provenance` SHA-256 records.
- **Canonical Spans (`spans_len` bytes):** Records sorted strictly by `(span_id_utf8, span_sha256)`, each carrying `weight_milli`, exact `span_sha256`, and NUL-free strict UTF-8 bytes.
- **Optional Negative Bans (`bans_len` bytes):** Records sorted strictly by `(ban_id_utf8, ban_sha256)`. `BAN_FLAG_EXACT_SPAN` (`1`) suppresses matching spans at compile time; `BAN_FLAG_CONTINUATION_PREFIX` (`2`) enforces runtime continuation suppression over a dynamic tail window (`max(10, max_n, max_ban_token_len, max_ban_utf8_bytes)`) using joint `tail_ids + candidate_ids` UTF-8 decoding so mid-character UTF-8 splits cannot bypass bans.

## Boundary-Safe BPE Suffix Matching (Study 1363 Defense)

1. **Multi-context boundary-variant compilation:** Each non-banned canonical UTF-8 span is compiled across canonical boundary prefixes (`""`, `" "`, `"\n"`, `"."`, `"("`, `"\""`) into a sentinel-delimited (`-1`) token ring keyed by `tokenizer_sha256`, defeating Study 1363 AT_O03 leading-space and punctuation BPE shattering in O(1) lookup.
2. **Byte-boundary resync fallback:** On token-ring miss caused by arbitrary prefix glue, the matcher decodes a bounded trailing context window, matches the longest canonical UTF-8 suffix (`6..32` bytes), re-encodes under the live tokenizer with prefix-alignment checking, and enforces the negative-ban guard before emitting draft token IDs.
3. **Fail-closed containment & caching:** Both `.ong` and `.ongc` loaders check `lstat` (`S_ISREG` and `st_nlink == 1`) before reading, verify header/payload SHA-256 and `(pack_sha256, tokenizer_sha256)` pins, and atomically recompile on cache miss or corruption.

## CLI Usage

```bash
python3 -B -m ledger.open_ngram.ong_cli pack --spec spec.json --out pack.ong
python3 -B -m ledger.open_ngram.ong_cli inspect --pack pack.ong
python3 -B -m ledger.open_ngram.ong_cli compile --pack pack.ong --tokenizer /path/to/tokenizer.json --cache-dir ./cache
python3 -B -m ledger.open_ngram.ong_cli query --pack pack.ong --tokenizer /path/to/tokenizer.json --cache-dir ./cache --prompt " bpy.ops.mesh."
```
