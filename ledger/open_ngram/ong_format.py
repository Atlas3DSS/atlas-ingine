"""Bit-exact Open N-Gram v2 (.ong) UTF-8 binary format and (.ongc) local cache codec.

Matches native/include/ingine/open_ngram_format.h byte-for-byte.
Enforces fail-closed invariants:
  - Exact 8-byte magic, version 2.0, zero unknown flags or reserved bits.
  - Header SHA-256 prefix (8 bytes) and full payload SHA-256 (32 bytes).
  - Strict UTF-8 validation (zero surrogates, zero embedded NUL bytes).
  - Strict JSON parsing rejecting NaN/Infinity (FS-0041) and duplicate keys (FS-0161).
  - FS-0075 containment via os.lstat() requiring S_ISREG and st_nlink == 1 before open.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ONG2_MAGIC = b"ONG2\r\n\x1a\n"
ONGC_MAGIC = b"ONGC\r\n\x1a\n"
FORMAT_VERSION_MAJOR = 2
FORMAT_VERSION_MINOR = 0
COMPILER_VERSION = 2

ONG2_HEADER_BYTES = 80
ONGC_HEADER_BYTES = 144

ONG_FLAG_HAS_NEGATIVE_BANS = 1 << 0
ONG_FLAG_NFC_NORMALIZED = 1 << 1
ONG_KNOWN_FLAGS_MASK = ONG_FLAG_HAS_NEGATIVE_BANS | ONG_FLAG_NFC_NORMALIZED

BAN_FLAG_EXACT_SPAN = 1 << 0
BAN_FLAG_CONTINUATION_PREFIX = 1 << 1
BAN_KNOWN_FLAGS_MASK = BAN_FLAG_EXACT_SPAN | BAN_FLAG_CONTINUATION_PREFIX

DEFAULT_BPE_BOUNDARY_PREFIXES: tuple[str, ...] = ("", " ", "\n", ".", "(", '"')


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assert_safe_regular_file(path: Path, label: str = "file") -> os.stat_result:
    """FS-0075 containment: reject symlinks, FIFOs, sockets, devices, and hardlinks before open."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(f"{label}: lstat failed on {path}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label}: non-regular file or symlink rejected: {path}")
    if st.st_nlink != 1:
        raise ValueError(f"{label}: hard-linked file (st_nlink={st.st_nlink} != 1) rejected: {path}")
    return st


def read_file_bytes_safe(path: Path, label: str = "file") -> bytes:
    assert_safe_regular_file(path, label)
    return path.read_bytes()


def sha256_file_hex(path: Path, label: str = "file") -> str:
    assert_safe_regular_file(path, label)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key rejected: {k!r}")
        out[k] = v
    return out


def _assert_all_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {loc}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{loc}[{i}]")


def parse_strict_json(raw: str | bytes) -> Any:
    """Parse strict JSON rejecting NaN/Infinity and duplicate object keys at any depth."""
    if isinstance(raw, bytes):
        if b"\x00" in raw:
            raise ValueError("JSON payload contains embedded NUL byte")
        text = raw.decode("utf-8", errors="strict")
    else:
        if "\x00" in raw:
            raise ValueError("JSON payload contains embedded NUL byte")
        text = raw
    obj = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    _assert_all_finite(obj)
    return obj


def _validate_utf8_no_nul(value: str, label: str, *, allow_empty: bool = False) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be str")
    if not allow_empty and not value:
        raise ValueError(f"{label} must be non-empty")
    if "\x00" in value:
        raise ValueError(f"{label} must not contain NUL byte")
    try:
        return value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} contains invalid UTF-8 / surrogate: {exc}") from exc


def _validate_hex_sha256(val: str, label: str) -> bytes:
    if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
        raise ValueError(f"{label} must be 64 lowercase hex characters")
    return bytes.fromhex(val)


@dataclass
class OpenNgramSourceProvenance:
    source_id: str
    sha256: str
    license: str


@dataclass
class OpenNgramSpan:
    span_id: str
    utf8: str
    domain_tag: str = ""
    weight_milli: int = 1000
    span_sha256: bytes = b""


@dataclass
class OpenNgramBan:
    ban_id: str
    utf8: str
    reason: str = ""
    flags: int = BAN_FLAG_EXACT_SPAN | BAN_FLAG_CONTINUATION_PREFIX
    ban_sha256: bytes = b""


@dataclass
class OpenNgramMetadata:
    pack_id: str
    domain: str
    created_utc: str
    license: str
    min_n: int = 3
    max_n: int = 6
    bpe_boundary_prefixes: list[str] = field(default_factory=lambda: list(DEFAULT_BPE_BOUNDARY_PREFIXES))
    source_provenance: list[OpenNgramSourceProvenance] = field(default_factory=list)


@dataclass
class OpenNgramPack:
    metadata: OpenNgramMetadata
    spans: list[OpenNgramSpan]
    bans: list[OpenNgramBan] = field(default_factory=list)
    version_major: int = FORMAT_VERSION_MAJOR
    version_minor: int = FORMAT_VERSION_MINOR
    flags: int = 0


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_and_canonicalize_pack(pack: OpenNgramPack) -> OpenNgramPack:
    if pack.version_major != FORMAT_VERSION_MAJOR or pack.version_minor != FORMAT_VERSION_MINOR:
        raise ValueError(f"Unsupported ONG2 version {pack.version_major}.{pack.version_minor}")
    if not _is_strict_int(pack.flags) or (pack.flags & ~ONG_KNOWN_FLAGS_MASK):
        raise ValueError(f"Unknown ONG2 flags: {pack.flags!r}")

    meta = pack.metadata
    _validate_utf8_no_nul(meta.pack_id, "pack_id")
    _validate_utf8_no_nul(meta.domain, "domain")
    _validate_utf8_no_nul(meta.created_utc, "created_utc")
    _validate_utf8_no_nul(meta.license, "license")
    if not (_is_strict_int(meta.min_n) and _is_strict_int(meta.max_n)):
        raise ValueError("min_n and max_n must be strict integers (bool rejected)")
    if meta.min_n < 1 or meta.max_n < meta.min_n or meta.max_n > 8:
        raise ValueError(f"Invalid min_n/max_n bounds: {meta.min_n}..{meta.max_n}")
    if not meta.bpe_boundary_prefixes:
        raise ValueError("bpe_boundary_prefixes must be non-empty")
    dedup_pfx: list[str] = []
    seen_pfx: set[str] = set()
    for pfx in meta.bpe_boundary_prefixes:
        _validate_utf8_no_nul(pfx, "bpe_boundary_prefixes[]", allow_empty=True)
        if pfx not in seen_pfx:
            seen_pfx.add(pfx)
            dedup_pfx.append(pfx)
    meta.bpe_boundary_prefixes = dedup_pfx

    for sp in meta.source_provenance:
        _validate_utf8_no_nul(sp.source_id, "source_provenance.source_id")
        _validate_hex_sha256(sp.sha256, "source_provenance.sha256")
        _validate_utf8_no_nul(sp.license, "source_provenance.license")
    meta.source_provenance.sort(key=lambda sp: (sp.source_id.encode("utf-8"), sp.sha256.encode("utf-8")))

    if not pack.spans:
        raise ValueError("ONG2 pack must contain at least one canonical UTF-8 span")
    for s in pack.spans:
        id_b = _validate_utf8_no_nul(s.span_id, "span_id")
        dom_b = _validate_utf8_no_nul(s.domain_tag, "domain_tag", allow_empty=True)
        if len(id_b) > 65535 or len(dom_b) > 65535:
            raise ValueError("span_id or domain_tag exceeds uint16 length limit")
        if not _is_strict_int(s.weight_milli) or s.weight_milli <= 0 or s.weight_milli > 0xFFFFFFFF:
            raise ValueError(f"span weight_milli must be positive uint32: {s.weight_milli}")
        utf8_b = _validate_utf8_no_nul(s.utf8, "span.utf8")
        s.span_sha256 = sha256_bytes(utf8_b)
    pack.spans.sort(key=lambda s: (s.span_id.encode("utf-8"), s.span_sha256))
    for i in range(1, len(pack.spans)):
        if pack.spans[i].span_id == pack.spans[i - 1].span_id:
            raise ValueError(f"Duplicate span_id in ONG2 pack: {pack.spans[i].span_id!r}")

    for b in pack.bans:
        id_b = _validate_utf8_no_nul(b.ban_id, "ban_id")
        rsn_b = _validate_utf8_no_nul(b.reason, "ban.reason", allow_empty=True)
        if len(id_b) > 65535 or len(rsn_b) > 65535:
            raise ValueError("ban_id or reason exceeds uint16 length limit")
        if not _is_strict_int(b.flags) or b.flags == 0 or (b.flags & ~BAN_KNOWN_FLAGS_MASK):
            raise ValueError(f"Invalid ban flags: {b.flags!r}")
        utf8_b = _validate_utf8_no_nul(b.utf8, "ban.utf8")
        b.ban_sha256 = sha256_bytes(utf8_b)
    pack.bans.sort(key=lambda b: (b.ban_id.encode("utf-8"), b.ban_sha256))
    for i in range(1, len(pack.bans)):
        if pack.bans[i].ban_id == pack.bans[i - 1].ban_id:
            raise ValueError(f"Duplicate ban_id in ONG2 pack: {pack.bans[i].ban_id!r}")

    if pack.bans:
        pack.flags |= ONG_FLAG_HAS_NEGATIVE_BANS
    else:
        pack.flags &= ~ONG_FLAG_HAS_NEGATIVE_BANS
    return pack


def serialize_ong2(pack: OpenNgramPack) -> bytes:
    """Serialize OpenNgramPack into canonical deterministic ONG2 binary bytes."""
    validate_and_canonicalize_pack(pack)
    meta = pack.metadata
    meta_dict = {
        "bpe_boundary_prefixes": meta.bpe_boundary_prefixes,
        "created_utc": meta.created_utc,
        "domain": meta.domain,
        "license": meta.license,
        "max_n": meta.max_n,
        "min_n": meta.min_n,
        "pack_id": meta.pack_id,
        "source_provenance": [
            {"license": sp.license, "sha256": sp.sha256, "source_id": sp.source_id}
            for sp in meta.source_provenance
        ],
    }
    meta_bytes = json.dumps(meta_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    spans_parts: list[bytes] = []
    for s in pack.spans:
        id_b = s.span_id.encode("utf-8")
        dom_b = s.domain_tag.encode("utf-8")
        utf8_b = s.utf8.encode("utf-8")
        spans_parts.append(struct.pack("<HHII", len(id_b), len(dom_b), s.weight_milli, len(utf8_b)))
        spans_parts.append(s.span_sha256)
        spans_parts.append(id_b)
        spans_parts.append(dom_b)
        spans_parts.append(utf8_b)
    spans_bytes = b"".join(spans_parts)

    bans_parts: list[bytes] = []
    for b in pack.bans:
        id_b = b.ban_id.encode("utf-8")
        rsn_b = b.reason.encode("utf-8")
        utf8_b = b.utf8.encode("utf-8")
        bans_parts.append(struct.pack("<HHII", len(id_b), len(rsn_b), b.flags, len(utf8_b)))
        bans_parts.append(b.ban_sha256)
        bans_parts.append(id_b)
        bans_parts.append(rsn_b)
        bans_parts.append(utf8_b)
    bans_bytes = b"".join(bans_parts)

    payload = meta_bytes + spans_bytes + bans_bytes
    payload_sha = sha256_bytes(payload)
    hdr_prefix = (
        ONG2_MAGIC
        + struct.pack(
            "<HHIIIIIII",
            pack.version_major,
            pack.version_minor,
            pack.flags,
            len(pack.spans),
            len(pack.bans),
            len(meta_bytes),
            len(spans_bytes),
            len(bans_bytes),
            0,
        )
        + payload_sha
    )
    hdr_sha8 = sha256_bytes(hdr_prefix)[:8]
    return hdr_prefix + hdr_sha8 + payload


def parse_ong2(buf: bytes) -> OpenNgramPack:
    """Strictly parse and cryptographically verify ONG2 binary bytes."""
    if len(buf) < ONG2_HEADER_BYTES:
        raise ValueError("ONG2 buffer smaller than 80-byte header")
    if buf[:8] != ONG2_MAGIC:
        raise ValueError("ONG2 bad magic bytes")
    if sha256_bytes(buf[:72])[:8] != buf[72:80]:
        raise ValueError("ONG2 header SHA-256 checksum mismatch")

    (
        vmaj,
        vmin,
        flags,
        span_count,
        ban_count,
        meta_len,
        spans_len,
        bans_len,
        reserved,
    ) = struct.unpack_from("<HHIIIIIII", buf, 8)
    if vmaj != FORMAT_VERSION_MAJOR or vmin != FORMAT_VERSION_MINOR:
        raise ValueError(f"ONG2 unsupported format version {vmaj}.{vmin}")
    if (flags & ~ONG_KNOWN_FLAGS_MASK) != 0 or reserved != 0:
        raise ValueError("ONG2 unknown flags or non-zero reserved field")

    expected_total = ONG2_HEADER_BYTES + meta_len + spans_len + bans_len
    if len(buf) != expected_total:
        raise ValueError(f"ONG2 exact length mismatch: got {len(buf)} expected {expected_total}")
    if sha256_bytes(buf[ONG2_HEADER_BYTES:]) != buf[40:72]:
        raise ValueError("ONG2 payload SHA-256 checksum mismatch")

    meta_raw = buf[ONG2_HEADER_BYTES : ONG2_HEADER_BYTES + meta_len]
    mj = parse_strict_json(meta_raw)
    if not isinstance(mj, dict):
        raise ValueError("ONG2 metadata root must be a JSON object")
    required_meta = (
        "pack_id",
        "domain",
        "created_utc",
        "license",
        "min_n",
        "max_n",
        "bpe_boundary_prefixes",
        "source_provenance",
    )
    for rk in required_meta:
        if rk not in mj:
            raise ValueError(f"ONG2 metadata missing required key: {rk}")
    prov = [
        OpenNgramSourceProvenance(
            source_id=item["source_id"],
            sha256=item["sha256"],
            license=item["license"],
        )
        for item in mj["source_provenance"]
    ]
    meta = OpenNgramMetadata(
        pack_id=mj["pack_id"],
        domain=mj["domain"],
        created_utc=mj["created_utc"],
        license=mj["license"],
        min_n=mj["min_n"],
        max_n=mj["max_n"],
        bpe_boundary_prefixes=list(mj["bpe_boundary_prefixes"]),
        source_provenance=prov,
    )

    spans_buf = buf[ONG2_HEADER_BYTES + meta_len : ONG2_HEADER_BYTES + meta_len + spans_len]
    soff = 0
    spans: list[OpenNgramSpan] = []
    for i in range(span_count):
        if soff + 44 > len(spans_buf):
            raise ValueError("ONG2 span record header truncated")
        id_len, dom_len, weight_milli, utf8_len = struct.unpack_from("<HHII", spans_buf, soff)
        soff += 12
        span_sha = spans_buf[soff : soff + 32]
        soff += 32
        if soff + id_len + dom_len + utf8_len > len(spans_buf):
            raise ValueError("ONG2 span record exceeds spans section")
        id_b = spans_buf[soff : soff + id_len]
        soff += id_len
        dom_b = spans_buf[soff : soff + dom_len]
        soff += dom_len
        utf8_b = spans_buf[soff : soff + utf8_len]
        soff += utf8_len
        if sha256_bytes(utf8_b) != span_sha:
            raise ValueError("ONG2 span SHA-256 mismatch")
        if b"\x00" in id_b or b"\x00" in dom_b or b"\x00" in utf8_b:
            raise ValueError("ONG2 span contains NUL byte")
        span = OpenNgramSpan(
            span_id=id_b.decode("utf-8", errors="strict"),
            domain_tag=dom_b.decode("utf-8", errors="strict"),
            weight_milli=weight_milli,
            utf8=utf8_b.decode("utf-8", errors="strict"),
            span_sha256=span_sha,
        )
        if i > 0:
            prev = spans[-1]
            if not (
                prev.span_id.encode("utf-8") < id_b
                or (prev.span_id.encode("utf-8") == id_b and prev.span_sha256 < span_sha)
            ):
                raise ValueError("ONG2 spans section not in strict canonical sorted order")
        spans.append(span)
    if soff != len(spans_buf):
        raise ValueError("ONG2 trailing unread bytes in spans section")

    bans_buf = buf[ONG2_HEADER_BYTES + meta_len + spans_len :]
    boff = 0
    bans: list[OpenNgramBan] = []
    for i in range(ban_count):
        if boff + 44 > len(bans_buf):
            raise ValueError("ONG2 ban record header truncated")
        id_len, rsn_len, bflags, utf8_len = struct.unpack_from("<HHII", bans_buf, boff)
        boff += 12
        ban_sha = bans_buf[boff : boff + 32]
        boff += 32
        if boff + id_len + rsn_len + utf8_len > len(bans_buf):
            raise ValueError("ONG2 ban record exceeds bans section")
        id_b = bans_buf[boff : boff + id_len]
        boff += id_len
        rsn_b = bans_buf[boff : boff + rsn_len]
        boff += rsn_len
        utf8_b = bans_buf[boff : boff + utf8_len]
        boff += utf8_len
        if sha256_bytes(utf8_b) != ban_sha:
            raise ValueError("ONG2 ban SHA-256 mismatch")
        if b"\x00" in id_b or b"\x00" in rsn_b or b"\x00" in utf8_b:
            raise ValueError("ONG2 ban contains NUL byte")
        ban = OpenNgramBan(
            ban_id=id_b.decode("utf-8", errors="strict"),
            reason=rsn_b.decode("utf-8", errors="strict"),
            flags=bflags,
            utf8=utf8_b.decode("utf-8", errors="strict"),
            ban_sha256=ban_sha,
        )
        if i > 0:
            prev = bans[-1]
            if not (
                prev.ban_id.encode("utf-8") < id_b
                or (prev.ban_id.encode("utf-8") == id_b and prev.ban_sha256 < ban_sha)
            ):
                raise ValueError("ONG2 bans section not in strict canonical sorted order")
        bans.append(ban)
    if boff != len(bans_buf):
        raise ValueError("ONG2 trailing unread bytes in bans section")

    if bool(flags & ONG_FLAG_HAS_NEGATIVE_BANS) != bool(bans):
        raise ValueError("ONG2 HAS_NEGATIVE_BANS flag disagrees with ban_count")

    pack = OpenNgramPack(
        metadata=meta,
        spans=spans,
        bans=bans,
        version_major=vmaj,
        version_minor=vmin,
        flags=flags,
    )
    validate_and_canonicalize_pack(pack)
    return pack


@dataclass
class CompiledCacheBlob:
    pack_sha256: str
    tokenizer_sha256: str
    min_n: int
    max_n: int
    variant_count: int
    ring_tokens: list[int]
    ban_token_seqs: list[list[int]]
    compiler_version: int = COMPILER_VERSION


def serialize_ongc(blob: CompiledCacheBlob) -> bytes:
    pack_sha = _validate_hex_sha256(blob.pack_sha256, "pack_sha256")
    tok_sha = _validate_hex_sha256(blob.tokenizer_sha256, "tokenizer_sha256")
    parts: list[bytes] = []
    if blob.ring_tokens:
        parts.append(struct.pack(f"<{len(blob.ring_tokens)}i", *blob.ring_tokens))
    for seq in blob.ban_token_seqs:
        parts.append(struct.pack("<I", len(seq)))
        if seq:
            parts.append(struct.pack(f"<{len(seq)}i", *seq))
    payload = b"".join(parts)
    payload_sha = sha256_bytes(payload)
    hdr_prefix = (
        ONGC_MAGIC
        + struct.pack(
            "<HHIIIIIII",
            FORMAT_VERSION_MAJOR,
            FORMAT_VERSION_MINOR,
            blob.compiler_version,
            blob.min_n,
            blob.max_n,
            blob.variant_count,
            len(blob.ring_tokens),
            len(blob.ban_token_seqs),
            0,
        )
        + pack_sha
        + tok_sha
        + payload_sha
    )
    hdr_sha8 = sha256_bytes(hdr_prefix)[:8]
    return hdr_prefix + hdr_sha8 + payload


def parse_ongc(
    buf: bytes,
    *,
    expected_pack_sha256: str,
    expected_tokenizer_sha256: str,
    expected_min_n: int,
    expected_max_n: int,
) -> CompiledCacheBlob:
    if len(buf) < ONGC_HEADER_BYTES:
        raise ValueError("ONGC buffer smaller than 144-byte header")
    if buf[:8] != ONGC_MAGIC:
        raise ValueError("ONGC bad magic bytes")
    if sha256_bytes(buf[:136])[:8] != buf[136:144]:
        raise ValueError("ONGC header SHA-256 mismatch")
    vmaj, vmin, cver, min_n, max_n, var_cnt, tok_cnt, ban_cnt, reserved = struct.unpack_from("<HHIIIIIII", buf, 8)
    if vmaj != FORMAT_VERSION_MAJOR or vmin != FORMAT_VERSION_MINOR or cver != COMPILER_VERSION or reserved != 0:
        raise ValueError("ONGC version or reserved mismatch")
    if min_n != expected_min_n or max_n != expected_max_n:
        raise ValueError("ONGC n-gram bounds mismatch")
    pack_sha = buf[40:72].hex()
    tok_sha = buf[72:104].hex()
    if pack_sha != expected_pack_sha256:
        raise ValueError("ONGC pack_sha256 mismatch")
    if tok_sha != expected_tokenizer_sha256:
        raise ValueError("ONGC tokenizer_sha256 mismatch")
    if sha256_bytes(buf[ONGC_HEADER_BYTES:]) != buf[104:136]:
        raise ValueError("ONGC payload SHA-256 mismatch")

    poff = ONGC_HEADER_BYTES
    ring_bytes = tok_cnt * 4
    if poff + ring_bytes > len(buf):
        raise ValueError("ONGC ring_tokens truncated")
    ring_tokens = list(struct.unpack_from(f"<{tok_cnt}i", buf, poff)) if tok_cnt else []
    poff += ring_bytes

    ban_seqs: list[list[int]] = []
    for _ in range(ban_cnt):
        if poff + 4 > len(buf):
            raise ValueError("ONGC ban sequence header truncated")
        (slen,) = struct.unpack_from("<I", buf, poff)
        poff += 4
        sbytes = slen * 4
        if poff + sbytes > len(buf):
            raise ValueError("ONGC ban sequence truncated")
        seq = list(struct.unpack_from(f"<{slen}i", buf, poff)) if slen else []
        poff += sbytes
        ban_seqs.append(seq)
    if poff != len(buf):
        raise ValueError("ONGC trailing unread bytes")

    return CompiledCacheBlob(
        pack_sha256=pack_sha,
        tokenizer_sha256=tok_sha,
        min_n=min_n,
        max_n=max_n,
        variant_count=var_cnt,
        ring_tokens=ring_tokens,
        ban_token_seqs=ban_seqs,
        compiler_version=cver,
    )


def load_pack_spec_json(spec_path: Path) -> OpenNgramPack:
    """Author an OpenNgramPack from a strict canonical JSON specification file."""
    raw = read_file_bytes_safe(spec_path, "pack spec JSON")
    obj = parse_strict_json(raw)
    if not isinstance(obj, dict):
        raise ValueError("Pack spec JSON must be an object")
    prov = [
        OpenNgramSourceProvenance(
            source_id=p["source_id"],
            sha256=p["sha256"],
            license=p["license"],
        )
        for p in obj.get("source_provenance", [])
    ]
    min_n_raw = obj.get("min_n", 3)
    max_n_raw = obj.get("max_n", 6)
    if not (_is_strict_int(min_n_raw) and _is_strict_int(max_n_raw)):
        raise ValueError("Pack spec min_n and max_n must be strict integers (bool rejected)")
    meta = OpenNgramMetadata(
        pack_id=obj["pack_id"],
        domain=obj["domain"],
        created_utc=obj["created_utc"],
        license=obj["license"],
        min_n=min_n_raw,
        max_n=max_n_raw,
        bpe_boundary_prefixes=list(obj.get("bpe_boundary_prefixes", list(DEFAULT_BPE_BOUNDARY_PREFIXES))),
        source_provenance=prov,
    )
    spans = []
    for s in obj["spans"]:
        wm = s.get("weight_milli", 1000)
        if not _is_strict_int(wm):
            raise ValueError("Pack spec span weight_milli must be strict integer (bool rejected)")
        spans.append(
            OpenNgramSpan(
                span_id=s["span_id"],
                utf8=s["utf8"],
                domain_tag=s.get("domain_tag", ""),
                weight_milli=wm,
            )
        )
    bans = []
    for b in obj.get("bans", []):
        bf = b.get("flags", BAN_FLAG_EXACT_SPAN | BAN_FLAG_CONTINUATION_PREFIX)
        if not _is_strict_int(bf):
            raise ValueError("Pack spec ban flags must be strict integer (bool rejected)")
        bans.append(
            OpenNgramBan(
                ban_id=b["ban_id"],
                utf8=b["utf8"],
                reason=b.get("reason", ""),
                flags=bf,
            )
        )
    pack_flags = obj.get("flags", 0)
    if not _is_strict_int(pack_flags):
        raise ValueError("Pack spec flags must be strict integer (bool rejected)")
    pack = OpenNgramPack(metadata=meta, spans=spans, bans=bans, flags=pack_flags)
    return validate_and_canonicalize_pack(pack)
