"""Lazy local compiler, tokenizer-keyed cache loader, and boundary-safe BPE suffix matcher for ONG2.

Explicitly defends against Study 1363 BPE-shatter (AT_O03 / AT_O04):
  1. Multi-context boundary-variant compilation: compiles canonical UTF-8 spans across
     leading-space, newline, punctuation, and quote prefixes into an O(1) suffix ring
     keyed by tokenizer_sha256 (with -1 sentinel boundaries and byte-fidelity verification).
  2. Byte-boundary resync fallback: on unusual prefix-glue or mid-token boundary misses,
     decodes a bounded trailing window, matches longest canonical UTF-8 suffix, re-encodes
     under the live tokenizer with strict prefix alignment, and guards against negative bans.
  3. UTF-8 negative-ban guard: suppresses banned continuations across all BPE tokenizations.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .ong_format import (
    BAN_FLAG_CONTINUATION_PREFIX,
    BAN_FLAG_EXACT_SPAN,
    COMPILER_VERSION,
    CompiledCacheBlob,
    OpenNgramBan,
    OpenNgramPack,
    parse_ong2,
    parse_ongc,
    read_file_bytes_safe,
    serialize_ongc,
    sha256_file_hex,
    sha256_hex,
)


class TokenizerView(Protocol):
    @property
    def tokenizer_sha256(self) -> str: ...

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


class HuggingFaceTokenizerAdapter:
    """Strictly read-only adapter over a HuggingFace tokenizer.json file (zero in-place edits)."""

    def __init__(self, tokenizer_json_path: Path, name: str = "") -> None:
        from tokenizers import Tokenizer as HfTokenizer  # lazy import so pure-Python tests need no third-party pkg

        self._path = Path(tokenizer_json_path)
        self._sha256 = sha256_file_hex(self._path, "tokenizer.json")
        self._tok = HfTokenizer.from_file(str(self._path))
        self._name = name or self._path.parent.name
        self._vocab_size = int(self._tok.get_vocab_size())

    @property
    def name(self) -> str:
        return self._name

    @property
    def path(self) -> Path:
        return self._path

    @property
    def tokenizer_sha256(self) -> str:
        return self._sha256

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> str:
        valid = [int(t) for t in ids if 0 <= int(t) < self._vocab_size]
        if not valid:
            return ""
        return self._tok.decode(valid, skip_special_tokens=False)


class DeterministicByteBpeTokenizer:
    """Self-contained pure-Python byte-level BPE tokenizer for zero-dependency tests and BPE-shatter probes."""

    def __init__(self, name: str, merges: Sequence[tuple[bytes, bytes]], id_offset: int = 0) -> None:
        self.name = name
        self._id_offset = int(id_offset)
        self._id_to_bytes: dict[int, bytes] = {}
        self._bytes_to_id: dict[bytes, int] = {}
        for b in range(256):
            tid = self._id_offset + b
            raw = bytes([b])
            self._id_to_bytes[tid] = raw
            self._bytes_to_id[raw] = tid
        self._merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        next_id = self._id_offset + 256
        for rank, (left_b, right_b) in enumerate(merges):
            lid = self._bytes_to_id[left_b]
            rid = self._bytes_to_id[right_b]
            merged = left_b + right_b
            if merged in self._bytes_to_id:
                mid = self._bytes_to_id[merged]
            else:
                mid = next_id
                next_id += 1
                self._id_to_bytes[mid] = merged
                self._bytes_to_id[merged] = mid
            self._merge_ranks[(lid, rid)] = (rank, mid)
        self._vocab_size = next_id
        spec_bytes = "|".join(
            [f"name={name}", f"off={self._id_offset}"]
            + [f"{l.hex()}+{r.hex()}" for l, r in merges]
        ).encode("utf-8")
        self._sha256 = sha256_hex(spec_bytes)

    @property
    def tokenizer_sha256(self) -> str:
        return self._sha256

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        if not raw:
            return []
        ids = [self._id_offset + b for b in raw]
        while len(ids) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            best_mid = -1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rule = self._merge_ranks.get(pair)
                if rule is not None and (best_rank is None or rule[0] < best_rank):
                    best_rank, best_mid = rule
                    best_pair = pair
            if best_pair is None:
                break
            merged_ids: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    merged_ids.append(best_mid)
                    i += 2
                else:
                    merged_ids.append(ids[i])
                    i += 1
            ids = merged_ids
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        chunks = [self._id_to_bytes[int(t)] for t in ids if int(t) in self._id_to_bytes]
        return b"".join(chunks).decode("utf-8", errors="replace")


@dataclass
class OpenNgramProposal:
    draft_ids: list[int]
    used_byte_resync: bool = False
    ban_suppressed: bool = False
    matched_width: int = 0


@dataclass
class OpenNgramLoadStats:
    cache_hit: bool
    compile_or_load_ms: float
    span_count: int
    ban_count: int
    compiled_variant_count: int
    compile_banned_spans_skipped: int
    ring_token_count: int
    pack_sha256: str
    tokenizer_sha256: str
    cache_path: str


def _contains_exact_span_ban(text: str, bans: Sequence[OpenNgramBan]) -> bool:
    for b in bans:
        if (b.flags & BAN_FLAG_EXACT_SPAN) == 0:
            continue
        if b.utf8 and b.utf8 in text:
            return True
    return False


def _combined_proposal_triggers_ban(
    tail_utf8: str,
    combined_utf8: str,
    bans: Sequence[OpenNgramBan],
) -> bool:
    """Return True if jointly decoded combined_utf8 introduces/completes a continuation-prefix ban past lcp(tail, combined)."""
    if not bans or not combined_utf8:
        return False
    lim = min(len(tail_utf8), len(combined_utf8))
    lcp = 0
    while lcp < lim and tail_utf8[lcp] == combined_utf8[lcp]:
        lcp += 1
    for b in bans:
        if (b.flags & BAN_FLAG_CONTINUATION_PREFIX) == 0 or not b.utf8:
            continue
        start = 0
        while True:
            pos = combined_utf8.find(b.utf8, start)
            if pos < 0:
                break
            if pos + len(b.utf8) > lcp:
                return True
            start = pos + 1
    return False


def _token_seq_triggers_ban(
    tail_ids: Sequence[int],
    draft_ids: Sequence[int],
    ban_seqs: Sequence[Sequence[int]],
) -> bool:
    if not ban_seqs or not draft_ids:
        return False
    comb = list(tail_ids) + list(draft_ids)
    tail_len = len(tail_ids)
    comb_len = len(comb)
    for seq in ban_seqs:
        slen = len(seq)
        if slen == 0 or slen > comb_len:
            continue
        for i in range(max(0, tail_len - slen + 1), comb_len - slen + 1):
            if i + slen > tail_len and comb[i : i + slen] == list(seq):
                return True
    return False


def _write_bytes_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _is_ascii_alnum(b: int) -> bool:
    return (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122)


class CompiledOpenNgram:
    """In-memory tokenizer-pinned suffix ring + UTF-8 byte-boundary resync index + negative-ban guard."""

    DEFAULT_MIN_RING_BYTES = 4
    DEFAULT_MIN_UTF8_SUFFIX = 6
    DEFAULT_WORD_BOUNDARY_FREE_LEN = 10
    DEFAULT_MAX_UTF8_SUFFIX = 32
    DEFAULT_TAIL_TOKENS = 10

    def __init__(self, pack: OpenNgramPack, blob: CompiledCacheBlob, stats: OpenNgramLoadStats) -> None:
        self.pack = pack
        self.blob = blob
        self.stats = stats
        self.min_n = blob.min_n
        self.max_n = blob.max_n
        self.pack_sha256 = blob.pack_sha256
        self.tokenizer_sha256 = blob.tokenizer_sha256
        self._ring_tokens = blob.ring_tokens
        self._ring_index: dict[int, dict[tuple[int, ...], int]] = {}
        self._build_ring_index()
        self._utf8_suffix_index: dict[str, tuple[int, int]] = {}
        self._max_ban_utf8_bytes = 0
        self._max_ban_token_len = 0
        self.recompute_ban_tail_bounds()
        self._build_utf8_suffix_index()

    def recompute_ban_tail_bounds(self) -> None:
        """Compute dynamic ban tail window from continuation-prefix bans and compiled ban sequences (B2)."""
        max_utf8 = 0
        for b in self.pack.bans:
            if (b.flags & BAN_FLAG_CONTINUATION_PREFIX) != 0:
                max_utf8 = max(max_utf8, len(b.utf8.encode("utf-8")))
        max_toks = max((len(seq) for seq in self.blob.ban_token_seqs), default=0)
        self._max_ban_utf8_bytes = max_utf8
        self._max_ban_token_len = max(max_toks, max_utf8)

    @property
    def ban_tail_window_tokens(self) -> int:
        return max(self.DEFAULT_TAIL_TOKENS, self.max_n, self._max_ban_token_len, self._max_ban_utf8_bytes)

    def _build_ring_index(self) -> None:
        toks = self._ring_tokens
        total = len(toks)
        for n in range(self.min_n, self.max_n + 1):
            lvl: dict[tuple[int, ...], int] = {}
            for pos in range(n - 1, total - 1):
                if toks[pos + 1] < 0:
                    continue
                key = tuple(toks[pos + 1 - n : pos + 1])
                if any(t < 0 for t in key):
                    continue
                lvl[key] = pos
            self._ring_index[n] = lvl

    def _build_utf8_suffix_index(self) -> None:
        order = sorted(
            range(len(self.pack.spans)),
            key=lambda idx: (-self.pack.spans[idx].weight_milli, idx),
        )
        for sidx in order:
            utf8 = self.pack.spans[sidx].utf8
            if _contains_exact_span_ban(utf8, self.pack.bans):
                continue
            raw = utf8.encode("utf-8")
            n = len(raw)
            for pos in range(self.DEFAULT_MIN_UTF8_SUFFIX, n):
                if (raw[pos] & 0xC0) == 0x80:
                    continue
                max_l = min(pos, self.DEFAULT_MAX_UTF8_SUFFIX)
                for L in range(self.DEFAULT_MIN_UTF8_SUFFIX, max_l + 1):
                    start = pos - L
                    if (raw[start] & 0xC0) == 0x80:
                        continue
                    if (
                        L < self.DEFAULT_WORD_BOUNDARY_FREE_LEN
                        and start > 0
                        and _is_ascii_alnum(raw[start - 1])
                        and _is_ascii_alnum(raw[start])
                    ):
                        continue
                    key = raw[start:pos].decode("utf-8")
                    if key not in self._utf8_suffix_index:
                        self._utf8_suffix_index[key] = (sidx, pos)

    def _propose_token_ring(
        self,
        context_ids: Sequence[int],
        max_drafts: int,
        tokenizer: TokenizerView,
        min_utf8_suffix: int,
    ) -> tuple[list[int], int]:
        clen = len(context_ids)
        toks = self._ring_tokens
        tlen = len(toks)
        for n in range(self.max_n, self.min_n - 1, -1):
            if clen < n:
                continue
            q = tuple(context_ids[clen - n : clen])
            if any(t < 0 for t in q):
                continue
            if len(tokenizer.decode(q).encode("utf-8")) < self.DEFAULT_MIN_RING_BYTES:
                continue
            match_end = self._ring_index[n].get(q)
            if match_end is not None:
                out: list[int] = []
                for i in range(max_drafts):
                    idx = match_end + 1 + i
                    if idx >= tlen or toks[idx] < 0:
                        break
                    out.append(toks[idx])
                if out:
                    return out, n
        return [], 0

    def _filter_against_bans(
        self,
        tail_ids: Sequence[int],
        tail_utf8: str,
        cand_ids: Sequence[int],
        tokenizer: TokenizerView,
    ) -> tuple[list[int], bool]:
        if not self.pack.bans and not self.blob.ban_token_seqs:
            return list(cand_ids), False
        safe: list[int] = []
        suppressed = False
        tail_list = list(tail_ids)
        for length in range(1, len(cand_ids) + 1):
            sub = cand_ids[:length]
            combined_utf8 = tokenizer.decode(tail_list + list(sub))
            if _combined_proposal_triggers_ban(tail_utf8, combined_utf8, self.pack.bans) or _token_seq_triggers_ban(
                tail_ids, sub, self.blob.ban_token_seqs
            ):
                suppressed = True
                break
            safe = list(sub)
        return safe, suppressed

    def propose_boundary_safe(
        self,
        context_ids: Sequence[int],
        max_drafts: int,
        tokenizer: TokenizerView,
        *,
        allow_byte_resync: bool = True,
        min_utf8_suffix: int = DEFAULT_MIN_UTF8_SUFFIX,
    ) -> OpenNgramProposal:
        if tokenizer.tokenizer_sha256 != self.tokenizer_sha256:
            return OpenNgramProposal(draft_ids=[])
        if max_drafts <= 0 or not context_ids:
            return OpenNgramProposal(draft_ids=[])

        # Dynamic ban tail window (B2): covers longest continuation-prefix ban in both tokens and UTF-8 bytes.
        ban_tail_ids = list(context_ids[-self.ban_tail_window_tokens :])
        ban_tail_utf8 = tokenizer.decode(ban_tail_ids)
        resync_tail_ids = list(context_ids[-self.DEFAULT_TAIL_TOKENS :])
        tail_utf8 = tokenizer.decode(resync_tail_ids)

        # Layer 1: O(1) multi-context compiled token-ID suffix ring lookup.
        cand, matched_n = self._propose_token_ring(context_ids, max_drafts, tokenizer, min_utf8_suffix)
        if cand:
            safe, suppressed = self._filter_against_bans(ban_tail_ids, ban_tail_utf8, cand, tokenizer)
            if safe:
                return OpenNgramProposal(
                    draft_ids=safe,
                    used_byte_resync=False,
                    ban_suppressed=suppressed,
                    matched_width=matched_n,
                )
            if suppressed:
                return OpenNgramProposal(draft_ids=[], used_byte_resync=False, ban_suppressed=True, matched_width=0)

        tail_bytes = tail_utf8.encode("utf-8")
        if not allow_byte_resync or len(tail_bytes) < min_utf8_suffix:
            return OpenNgramProposal(draft_ids=[])

        # Layer 2: Byte-boundary resync fallback against canonical UTF-8 suffix index.
        max_l = min(len(tail_bytes), self.DEFAULT_MAX_UTF8_SUFFIX)
        for L in range(max_l, min_utf8_suffix - 1, -1):
            start = len(tail_bytes) - L
            if (tail_bytes[start] & 0xC0) == 0x80:
                continue
            if (
                L < self.DEFAULT_WORD_BOUNDARY_FREE_LEN
                and start > 0
                and _is_ascii_alnum(tail_bytes[start - 1])
                and _is_ascii_alnum(tail_bytes[start])
            ):
                continue
            key = tail_bytes[start:].decode("utf-8")
            hit = self._utf8_suffix_index.get(key)
            if hit is None:
                continue
            sidx, byte_pos = hit
            span_raw = self.pack.spans[sidx].utf8.encode("utf-8")
            cont_utf8 = span_raw[byte_pos:].decode("utf-8")
            if not cont_utf8:
                continue

            tail_re = tokenizer.encode(tail_utf8)
            full_re = tokenizer.encode(tail_utf8 + cont_utf8)
            next_ids: list[int] = []
            if len(full_re) > len(tail_re) and full_re[: len(tail_re)] == tail_re:
                next_ids = full_re[len(tail_re) : len(tail_re) + max_drafts]
            else:
                direct = tokenizer.encode(cont_utf8)
                if direct and tokenizer.decode(direct) == cont_utf8:
                    next_ids = direct[:max_drafts]
            if not next_ids:
                continue

            safe, suppressed = self._filter_against_bans(ban_tail_ids, ban_tail_utf8, next_ids, tokenizer)
            if safe:
                return OpenNgramProposal(
                    draft_ids=safe,
                    used_byte_resync=True,
                    ban_suppressed=suppressed,
                    matched_width=L,
                )
            if suppressed:
                return OpenNgramProposal(draft_ids=[], used_byte_resync=True, ban_suppressed=True, matched_width=0)

        return OpenNgramProposal(draft_ids=[])


class OpenNgramLazyLoader:
    """Compiles a canonical .ong pack for a local tokenizer and caches .ongc keyed by (pack_sha256, tokenizer_sha256)."""

    @staticmethod
    def compile_pack(
        pack: OpenNgramPack,
        pack_sha256: str,
        tokenizer: TokenizerView,
        *,
        min_n: int,
        max_n: int,
        use_boundary_prefixes: bool = True,
    ) -> tuple[CompiledCacheBlob, int]:
        prefixes = list(pack.metadata.bpe_boundary_prefixes) if use_boundary_prefixes else [""]
        pfx_encoded = [(pfx, [] if not pfx else tokenizer.encode(pfx)) for pfx in prefixes]

        ban_seqs: list[list[int]] = []
        seen_bans: set[tuple[int, ...]] = set()
        for ban in pack.bans:
            if (ban.flags & BAN_FLAG_CONTINUATION_PREFIX) == 0:
                continue
            for pfx, p_ids in pfx_encoded:
                if not pfx:
                    cand = tokenizer.encode(ban.utf8)
                else:
                    ps_ids = tokenizer.encode(pfx + ban.utf8)
                    lcp = 0
                    while lcp < len(p_ids) and lcp < len(ps_ids) and p_ids[lcp] == ps_ids[lcp]:
                        lcp += 1
                    cand = ps_ids[lcp:]
                tkey = tuple(cand)
                if cand and tkey not in seen_bans:
                    seen_bans.add(tkey)
                    ban_seqs.append(cand)

        ring_tokens: list[int] = []
        seen_variants: set[tuple[int, ...]] = set()
        variant_count = 0
        banned_spans_skipped = 0

        for span in pack.spans:
            if _contains_exact_span_ban(span.utf8, pack.bans):
                banned_spans_skipped += 1
                continue
            for pfx, p_ids in pfx_encoded:
                if not pfx:
                    cand = tokenizer.encode(span.utf8)
                else:
                    ps_ids = tokenizer.encode(pfx + span.utf8)
                    lcp = 0
                    while lcp < len(p_ids) and lcp < len(ps_ids) and p_ids[lcp] == ps_ids[lcp]:
                        lcp += 1
                    cand = ps_ids[lcp:]
                if len(cand) < min_n + 1:
                    continue
                dec = tokenizer.decode(cand)
                if not dec.endswith(span.utf8) or _contains_exact_span_ban(dec, pack.bans):
                    continue
                tkey = tuple(cand)
                if tkey not in seen_variants:
                    seen_variants.add(tkey)
                    if ring_tokens:
                        ring_tokens.append(-1)
                    ring_tokens.extend(cand)
                    variant_count += 1

        blob = CompiledCacheBlob(
            pack_sha256=pack_sha256,
            tokenizer_sha256=tokenizer.tokenizer_sha256,
            min_n=min_n,
            max_n=max_n,
            variant_count=variant_count,
            ring_tokens=ring_tokens,
            ban_token_seqs=ban_seqs,
            compiler_version=COMPILER_VERSION,
        )
        return blob, banned_spans_skipped

    @staticmethod
    def load_or_compile(
        ong_path: Path,
        cache_dir: Path,
        tokenizer: TokenizerView,
        *,
        override_min_n: int = 0,
        override_max_n: int = 0,
    ) -> CompiledOpenNgram:
        t0 = time.perf_counter()
        raw_ong = read_file_bytes_safe(ong_path, "ONG2 pack")
        pack_sha = sha256_hex(raw_ong)
        pack = parse_ong2(raw_ong)
        min_n = override_min_n if override_min_n > 0 else pack.metadata.min_n
        max_n = override_max_n if override_max_n > 0 else pack.metadata.max_n
        tok_sha = tokenizer.tokenizer_sha256
        cache_path = cache_dir / f"{pack_sha[:16]}_{tok_sha[:16]}.ongc"

        if cache_path.exists():
            try:
                raw_cache = read_file_bytes_safe(cache_path, "ONGC cache")
                cached = parse_ongc(
                    raw_cache,
                    expected_pack_sha256=pack_sha,
                    expected_tokenizer_sha256=tok_sha,
                    expected_min_n=min_n,
                    expected_max_n=max_n,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stats = OpenNgramLoadStats(
                    cache_hit=True,
                    compile_or_load_ms=round(elapsed_ms, 3),
                    span_count=len(pack.spans),
                    ban_count=len(pack.bans),
                    compiled_variant_count=cached.variant_count,
                    compile_banned_spans_skipped=0,
                    ring_token_count=len(cached.ring_tokens),
                    pack_sha256=pack_sha,
                    tokenizer_sha256=tok_sha,
                    cache_path=str(cache_path),
                )
                return CompiledOpenNgram(pack, cached, stats)
            except Exception:
                # Corrupted or stale cache fails closed and triggers clean atomic recompile.
                pass

        compiled, skipped = OpenNgramLazyLoader.compile_pack(
            pack, pack_sha, tokenizer, min_n=min_n, max_n=max_n, use_boundary_prefixes=True
        )
        _write_bytes_atomic(cache_path, serialize_ongc(compiled))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = OpenNgramLoadStats(
            cache_hit=False,
            compile_or_load_ms=round(elapsed_ms, 3),
            span_count=len(pack.spans),
            ban_count=len(pack.bans),
            compiled_variant_count=compiled.variant_count,
            compile_banned_spans_skipped=skipped,
            ring_token_count=len(compiled.ring_tokens),
            pack_sha256=pack_sha,
            tokenizer_sha256=tok_sha,
            cache_path=str(cache_path),
        )
        return CompiledOpenNgram(pack, compiled, stats)


def evaluate_tokenizer_portability(
    ong_path: Path,
    cache_dir: Path,
    target_tokenizer: TokenizerView,
    *,
    donor_tokenizer: TokenizerView,
    clean_queries: Sequence[tuple[str, str]],
    space_shatter_queries: Sequence[tuple[str, str]],
    glue_shatter_queries: Sequence[tuple[str, str]],
    ban_trap_queries: Sequence[tuple[str, str]],
    ood_queries: Sequence[str],
    max_drafts: int = 4,
) -> dict[str, object]:
    """Benchmark one canonical .ong pack on target_tokenizer across 4 arms + ban-trap + OOD control.

    Arms evaluated on identical queries:
      1. naive_raw_token_id_transfer: donor_tokenizer token-ID ring queried raw on target_tokenizer IDs.
      2. isolated_span_only: target_tokenizer compiled with bare spans only (no Study 1363 boundary prefixes, no byte resync).
      3. ong2_multicontext_ring: multi-context .ongc token ring (O(1) token-ID lookup only).
      4. ong2_full_boundary_safe: full ONG2 (multi-context ring + byte-boundary resync + UTF-8 negative-ban guard).
    """
    raw_ong = read_file_bytes_safe(ong_path, "ONG2 pack")
    pack_sha = sha256_hex(raw_ong)
    pack = parse_ong2(raw_ong)
    min_n, max_n = pack.metadata.min_n, pack.metadata.max_n

    # 1. Cold lazy compile + warm cached load for target_tokenizer.
    cache_path = cache_dir / f"{pack_sha[:16]}_{target_tokenizer.tokenizer_sha256[:16]}.ongc"
    if cache_path.exists():
        cache_path.unlink()
    compiled_cold = OpenNgramLazyLoader.load_or_compile(ong_path, cache_dir, target_tokenizer)
    compiled_warm = OpenNgramLazyLoader.load_or_compile(ong_path, cache_dir, target_tokenizer)

    # 2. Isolated-span baseline (no boundary prefixes, no byte resync).
    iso_blob, _ = OpenNgramLazyLoader.compile_pack(
        pack, pack_sha, target_tokenizer, min_n=min_n, max_n=max_n, use_boundary_prefixes=False
    )
    iso_stats = OpenNgramLoadStats(
        cache_hit=False,
        compile_or_load_ms=0.0,
        span_count=len(pack.spans),
        ban_count=len(pack.bans),
        compiled_variant_count=iso_blob.variant_count,
        compile_banned_spans_skipped=0,
        ring_token_count=len(iso_blob.ring_tokens),
        pack_sha256=pack_sha,
        tokenizer_sha256=target_tokenizer.tokenizer_sha256,
        cache_path="",
    )
    isolated = CompiledOpenNgram(pack, iso_blob, iso_stats)

    # 3. Naive raw token-ID transfer from donor_tokenizer (re-labeled with target_sha only to measure raw ID collapse).
    donor_blob, _ = OpenNgramLazyLoader.compile_pack(
        pack, pack_sha, donor_tokenizer, min_n=min_n, max_n=max_n, use_boundary_prefixes=False
    )
    naive_blob = CompiledCacheBlob(
        pack_sha256=pack_sha,
        tokenizer_sha256=target_tokenizer.tokenizer_sha256,
        min_n=min_n,
        max_n=max_n,
        variant_count=donor_blob.variant_count,
        ring_tokens=donor_blob.ring_tokens,
        ban_token_seqs=[],
    )
    naive_transfer = CompiledOpenNgram(pack, naive_blob, iso_stats)

    def _is_valid_continuation(proposed_ids: Sequence[int], expected_cont: str) -> bool:
        if not proposed_ids:
            return False
        dec = target_tokenizer.decode(proposed_ids)
        if not dec:
            return False
        # Exact prefix match of expected continuation (or expected continuation is prefix of proposed).
        return expected_cont.startswith(dec) or dec.startswith(expected_cont)

    def _eval_regime(queries: Sequence[tuple[str, str]]) -> dict[str, dict[str, float | int]]:
        n_q = len(queries)
        counts = {
            "naive_raw_token_id_transfer": {"hits": 0, "valid_hits": 0},
            "isolated_span_only": {"hits": 0, "valid_hits": 0},
            "ong2_multicontext_ring": {"hits": 0, "valid_hits": 0},
            "ong2_full_boundary_safe": {"hits": 0, "valid_hits": 0, "byte_resync_hits": 0},
        }
        for prompt, expected_cont in queries:
            ctx = target_tokenizer.encode(prompt)
            # Arm 1: naive raw ID transfer
            if donor_tokenizer.tokenizer_sha256 == target_tokenizer.tokenizer_sha256:
                p_naive = isolated.propose_boundary_safe(ctx, max_drafts, target_tokenizer, allow_byte_resync=False)
            else:
                p_naive = naive_transfer.propose_boundary_safe(
                    ctx, max_drafts, target_tokenizer, allow_byte_resync=False
                )
            if p_naive.draft_ids:
                counts["naive_raw_token_id_transfer"]["hits"] += 1
                if _is_valid_continuation(p_naive.draft_ids, expected_cont):
                    counts["naive_raw_token_id_transfer"]["valid_hits"] += 1

            # Arm 2: isolated span only
            p_iso = isolated.propose_boundary_safe(ctx, max_drafts, target_tokenizer, allow_byte_resync=False)
            if p_iso.draft_ids:
                counts["isolated_span_only"]["hits"] += 1
                if _is_valid_continuation(p_iso.draft_ids, expected_cont):
                    counts["isolated_span_only"]["valid_hits"] += 1

            # Arm 3: multi-context ring only
            p_mc = compiled_warm.propose_boundary_safe(ctx, max_drafts, target_tokenizer, allow_byte_resync=False)
            if p_mc.draft_ids:
                counts["ong2_multicontext_ring"]["hits"] += 1
                if _is_valid_continuation(p_mc.draft_ids, expected_cont):
                    counts["ong2_multicontext_ring"]["valid_hits"] += 1

            # Arm 4: full ONG2 boundary-safe
            p_full = compiled_warm.propose_boundary_safe(ctx, max_drafts, target_tokenizer, allow_byte_resync=True)
            if p_full.draft_ids:
                counts["ong2_full_boundary_safe"]["hits"] += 1
                if p_full.used_byte_resync:
                    counts["ong2_full_boundary_safe"]["byte_resync_hits"] += 1
                if _is_valid_continuation(p_full.draft_ids, expected_cont):
                    counts["ong2_full_boundary_safe"]["valid_hits"] += 1

        out: dict[str, dict[str, float | int]] = {}
        for arm, rec in counts.items():
            entry: dict[str, float | int] = {
                "n": n_q,
                "hits": rec["hits"],
                "valid_hits": rec["valid_hits"],
                "valid_hit_rate_pct": round(100.0 * rec["valid_hits"] / max(n_q, 1), 2),
            }
            if "byte_resync_hits" in rec:
                entry["byte_resync_hits"] = rec["byte_resync_hits"]
            out[arm] = entry
        return out

    regimes = {
        "clean_span_start": _eval_regime(clean_queries),
        "space_newline_bpe_shatter": _eval_regime(space_shatter_queries),
        "prefix_glue_bpe_shatter": _eval_regime(glue_shatter_queries),
    }

    # Negative-ban trap evaluation: zero banned continuations may leak.
    ban_leaks = 0
    ban_suppressed = 0
    for prompt, banned_utf8 in ban_trap_queries:
        ctx = target_tokenizer.encode(prompt)
        prop = compiled_warm.propose_boundary_safe(ctx, max_drafts, target_tokenizer, allow_byte_resync=True)
        if prop.ban_suppressed:
            ban_suppressed += 1
        if prop.draft_ids:
            dec = target_tokenizer.decode(prop.draft_ids)
            if banned_utf8 in (prompt + dec) and banned_utf8 not in prompt:
                ban_leaks += 1

    # OOD negative control: zero spurious false hits on unrelated prompts.
    ood_false_hits = 0
    for prompt in ood_queries:
        ctx = target_tokenizer.encode(prompt)
        prop = compiled_warm.propose_boundary_safe(ctx, max_drafts, target_tokenizer, allow_byte_resync=True)
        if prop.draft_ids:
            ood_false_hits += 1

    # Pooled summary across all 3 positive query regimes.
    pooled: dict[str, dict[str, float | int]] = {}
    for arm in (
        "naive_raw_token_id_transfer",
        "isolated_span_only",
        "ong2_multicontext_ring",
        "ong2_full_boundary_safe",
    ):
        tot_n = sum(int(regimes[r][arm]["n"]) for r in regimes)
        tot_valid = sum(int(regimes[r][arm]["valid_hits"]) for r in regimes)
        pooled[arm] = {
            "n": tot_n,
            "valid_hits": tot_valid,
            "valid_hit_rate_pct": round(100.0 * tot_valid / max(tot_n, 1), 2),
        }

    return {
        "tokenizer_sha256": target_tokenizer.tokenizer_sha256,
        "donor_tokenizer_sha256": donor_tokenizer.tokenizer_sha256,
        "cross_tokenizer_transfer": target_tokenizer.tokenizer_sha256 != donor_tokenizer.tokenizer_sha256,
        "vocab_size": target_tokenizer.vocab_size,
        "cold_compile_ms": compiled_cold.stats.compile_or_load_ms,
        "warm_cache_load_ms": compiled_warm.stats.compile_or_load_ms,
        "cold_cache_hit": compiled_cold.stats.cache_hit,
        "warm_cache_hit": compiled_warm.stats.cache_hit,
        "compiled_variant_count": compiled_cold.stats.compiled_variant_count,
        "compile_banned_spans_skipped": compiled_cold.stats.compile_banned_spans_skipped,
        "ring_token_count": compiled_cold.stats.ring_token_count,
        "regimes": regimes,
        "pooled_positive": pooled,
        "ong2_minus_naive_pp": round(
            float(pooled["ong2_full_boundary_safe"]["valid_hit_rate_pct"])
            - float(pooled["naive_raw_token_id_transfer"]["valid_hit_rate_pct"]),
            2,
        ),
        "ong2_minus_isolated_pp": round(
            float(pooled["ong2_full_boundary_safe"]["valid_hit_rate_pct"])
            - float(pooled["isolated_span_only"]["valid_hit_rate_pct"]),
            2,
        ),
        "negative_ban_traps": {
            "n": len(ban_trap_queries),
            "ban_leaks": ban_leaks,
            "ban_suppressed_events": ban_suppressed,
            "zero_leak_pass": ban_leaks == 0,
        },
        "ood_negative_control": {
            "n": len(ood_queries),
            "false_hits": ood_false_hits,
            "false_hit_rate_pct": round(100.0 * ood_false_hits / max(len(ood_queries), 1), 2),
        },
    }
