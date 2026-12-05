#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency CLI for live Paged-PLE overlays on Atlas3DSS/atlas-ingine.

Targets the merged main@af0ea3cd binary/JSON contract:
- Magic: b"PLOVL01\\x00" (24-byte header: <8sIIQ -> magic, ple_head_dim, dtype, row_count)
- Dtypes: 1 = f32, 2 = bf16 (server export serializes canonical f32 sorted by row_idx)
- Endpoints: GET/POST/DELETE /v1/ple-overlay and GET /v1/ple-overlay/export
- Hard limits: 64 MiB cap on binary/JSON/HTTP reads, strict http/https URLs, no Origin header.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PLE_OVERLAY_MAGIC = b"PLOVL01\x00"
DTYPE_F32 = 1
DTYPE_BF16 = 2
DTYPE_NAMES: dict[int, str] = {DTYPE_F32: "f32", DTYPE_BF16: "bf16"}
HEADER_STRUCT = struct.Struct("<8sIIQ")
HEADER_BYTES = HEADER_STRUCT.size  # 24 bytes
MAX_OVERLAY_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap
MAX_URL_LENGTH = 2048
MAX_TIMEOUT_SECONDS = 300.0
MAX_REDIRECTS = 3
API_KEY_ENV_VAR = "ATLAS_API_KEY"
VALID_HEADS_MODES = frozenset({"all", "bigram", "trigram"})
HTTP_CHUNK_BYTES = 65536


class OverlayError(ValueError):
    """Fail-closed validation, transport, or protocol error."""


@dataclass(frozen=True)
class ParsedOverlay:
    ple_head_dim: int
    dtype: int
    row_count: int
    byte_size: int
    sha256: str
    rows: dict[int, tuple[float, ...]]
    min_row_idx: int
    max_row_idx: int
    min_value: float
    max_value: float
    is_sorted: bool

    def summary(self) -> dict[str, Any]:
        sample_keys = sorted(self.rows.keys())[:5]
        return {
            "magic": "PLOVL01",
            "ple_head_dim": self.ple_head_dim,
            "dtype": DTYPE_NAMES[self.dtype],
            "dtype_code": self.dtype,
            "row_count": self.row_count,
            "byte_size": self.byte_size,
            "unpacked_f32_bytes": self.row_count * self.ple_head_dim * 4,
            "sha256": self.sha256,
            "min_row_idx": self.min_row_idx,
            "max_row_idx": self.max_row_idx,
            "min_value": round(self.min_value, 6),
            "max_value": round(self.max_value, 6),
            "sorted_row_idx": self.is_sorted,
            "sample_row_idx": sample_keys,
        }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def bf16_u16_to_f32(raw_u16: int) -> float:
    val = struct.unpack("<f", struct.pack("<I", (raw_u16 & 0xFFFF) << 16))[0]
    if not math.isfinite(val):
        raise OverlayError(f"non-finite bf16 value (0x{raw_u16:04x})")
    return val


def f32_to_bf16_u16(val: float) -> int:
    if not math.isfinite(val):
        raise OverlayError("non-finite float cannot be converted to bf16")
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    rounded = (u32 + rounding_bias) >> 16
    if (rounded & 0x7F80) == 0x7F80:
        raise OverlayError(f"float value {val!r} overflows finite bf16 range")
    return rounded & 0xFFFF


def validate_timeout(timeout: float) -> float:
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        raise OverlayError("timeout must be a finite number in (0, 300]")
    t = float(timeout)
    if not math.isfinite(t) or t <= 0.0 or t > MAX_TIMEOUT_SECONDS:
        raise OverlayError(f"timeout must be finite and in (0, {MAX_TIMEOUT_SECONDS:g}] seconds")
    return t


def validate_http_url(url: str, *, allow_query: bool = False) -> str:
    if not isinstance(url, str) or not url or len(url) > MAX_URL_LENGTH:
        raise OverlayError(f"URL must be a non-empty string <= {MAX_URL_LENGTH} characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise OverlayError("URL must not contain whitespace or control/CRLF characters")
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise OverlayError(f"URL scheme {parts.scheme!r} is forbidden; only http:// and https:// are allowed")
    if parts.username is not None or parts.password is not None:
        raise OverlayError("embedded URL credentials are forbidden; use ATLAS_API_KEY env var")
    if not parts.hostname:
        raise OverlayError("URL must include a non-empty hostname")
    try:
        port = parts.port
    except ValueError as exc:
        raise OverlayError(f"invalid URL port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise OverlayError(f"URL port {port} out of valid range [1, 65535]")
    if parts.fragment:
        raise OverlayError("URL fragment is forbidden")
    if not allow_query and parts.query:
        raise OverlayError("base --url must not contain query parameters")
    return url


def build_endpoint_url(base_url: str, route: str) -> str:
    clean = validate_http_url(base_url, allow_query=False).rstrip("/")
    rel = route if route.startswith("/") else "/" + route
    return validate_http_url(clean + rel, allow_query=False)


def read_api_key_from_env() -> str | None:
    raw = os.environ.get(API_KEY_ENV_VAR)
    if raw is None or raw == "":
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise OverlayError(f"{API_KEY_ENV_VAR} contains forbidden control/CRLF characters")
    return raw


def read_file_bounded(path: str | Path, max_bytes: int = MAX_OVERLAY_BYTES) -> bytes:
    raw_path = str(path)
    if not raw_path or "\x00" in raw_path:
        raise OverlayError("file path must be non-empty and contain no NUL bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(raw_path, flags)
    except OSError as exc:
        raise OverlayError(f"failed to open regular file {raw_path!r}: {exc.strerror or exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OverlayError(f"path is not a regular file: {raw_path!r}")
        if st.st_size <= 0 or st.st_size > max_bytes:
            raise OverlayError(f"file size {st.st_size} bytes outside valid range [1, {max_bytes}]")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while True:
                chunk = fh.read(min(HTTP_CHUNK_BYTES, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise OverlayError(f"file exceeded {max_bytes} byte safety cap during read")
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    raw_path = str(path)
    if not raw_path or "\x00" in raw_path:
        raise OverlayError("output path must be non-empty and contain no NUL bytes")
    if len(data) > MAX_OVERLAY_BYTES:
        raise OverlayError(f"refusing to write {len(data)} bytes exceeding {MAX_OVERLAY_BYTES} byte cap")
    target = Path(raw_path)
    if target.is_symlink() or (target.exists() and target.is_dir()):
        raise OverlayError(f"output path must not be a directory or symlink: {raw_path!r}")
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
        return target
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def parse_ple_overlay_binary(raw: bytes, *, max_rows: int | None = None) -> ParsedOverlay:
    if len(raw) < HEADER_BYTES:
        raise OverlayError(f"binary payload truncated ({len(raw)} < {HEADER_BYTES} byte header)")
    if len(raw) > MAX_OVERLAY_BYTES:
        raise OverlayError(f"binary payload size {len(raw)} exceeds {MAX_OVERLAY_BYTES} byte cap")

    magic, ple_head_dim, dtype_code, row_count = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != PLE_OVERLAY_MAGIC:
        raise OverlayError(f"invalid binary magic {magic!r}; expected {PLE_OVERLAY_MAGIC!r}")
    if ple_head_dim == 0:
        raise OverlayError("ple_head_dim must be > 0")
    if dtype_code not in (DTYPE_F32, DTYPE_BF16):
        raise OverlayError(f"unsupported binary dtype code {dtype_code} (expected 1=f32 or 2=bf16)")
    if row_count == 0:
        raise OverlayError("binary overlay must contain at least 1 row")

    elem_bytes = 4 if dtype_code == DTYPE_F32 else 2
    rec_bytes = 8 + ple_head_dim * elem_bytes
    if row_count > (MAX_OVERLAY_BYTES - HEADER_BYTES) // rec_bytes:
        raise OverlayError("binary row_count exceeds 64 MiB serialized cap")
    if row_count * ple_head_dim * 4 > MAX_OVERLAY_BYTES:
        raise OverlayError("unpacked f32 overlay exceeds 64 MiB memory cap")

    expected_size = HEADER_BYTES + row_count * rec_bytes
    if len(raw) != expected_size:
        raise OverlayError(f"binary payload size mismatch (got {len(raw)}, expected {expected_size})")

    row_fmt = struct.Struct(f"<{ple_head_dim}{'f' if dtype_code == DTYPE_F32 else 'H'}")
    rows: dict[int, tuple[float, ...]] = {}
    off = HEADER_BYTES
    prev_idx: int | None = None
    is_sorted = True
    min_val = math.inf
    max_val = -math.inf

    for _ in range(row_count):
        (row_idx,) = struct.unpack_from("<Q", raw, off)
        off += 8
        if max_rows is not None and row_idx >= max_rows:
            raise OverlayError(f"row_idx {row_idx} >= max_rows {max_rows}")
        if row_idx in rows:
            raise OverlayError(f"duplicate row_idx {row_idx} in binary overlay")
        if prev_idx is not None and row_idx < prev_idx:
            is_sorted = False
        prev_idx = row_idx

        raw_vals = row_fmt.unpack_from(raw, off)
        off += row_fmt.size
        if dtype_code == DTYPE_F32:
            vals = raw_vals
            for v in vals:
                if not math.isfinite(v):
                    raise OverlayError(f"non-finite f32 value (NaN/Inf) in row_idx {row_idx}")
        else:
            vals = tuple(bf16_u16_to_f32(b) for b in raw_vals)

        row_min = min(vals)
        row_max = max(vals)
        if row_min < min_val:
            min_val = row_min
        if row_max > max_val:
            max_val = row_max
        rows[row_idx] = vals

    keys = list(rows.keys())
    return ParsedOverlay(
        ple_head_dim=ple_head_dim,
        dtype=dtype_code,
        row_count=row_count,
        byte_size=len(raw),
        sha256=sha256_bytes(raw),
        rows=rows,
        min_row_idx=min(keys),
        max_row_idx=max(keys),
        min_value=min_val,
        max_value=max_val,
        is_sorted=is_sorted,
    )


def serialize_ple_overlay_binary(
    rows: dict[int, tuple[float, ...]],
    ple_head_dim: int,
    dtype_code: int = DTYPE_F32,
) -> bytes:
    if ple_head_dim <= 0 or ple_head_dim > 0xFFFFFFFF:
        raise OverlayError(f"ple_head_dim {ple_head_dim} out of uint32 range")
    if dtype_code not in (DTYPE_F32, DTYPE_BF16):
        raise OverlayError(f"unsupported dtype code {dtype_code}")
    if not rows:
        raise OverlayError("cannot serialize empty overlay (requires >= 1 row)")

    sorted_keys = sorted(rows.keys())
    row_count = len(sorted_keys)
    elem_bytes = 4 if dtype_code == DTYPE_F32 else 2
    total_bytes = HEADER_BYTES + row_count * (8 + ple_head_dim * elem_bytes)
    if total_bytes > MAX_OVERLAY_BYTES or row_count * ple_head_dim * 4 > MAX_OVERLAY_BYTES:
        raise OverlayError("serialized overlay exceeds 64 MiB safety cap")

    out = bytearray(total_bytes)
    HEADER_STRUCT.pack_into(out, 0, PLE_OVERLAY_MAGIC, ple_head_dim, dtype_code, row_count)
    off = HEADER_BYTES
    row_fmt = struct.Struct(f"<{ple_head_dim}{'f' if dtype_code == DTYPE_F32 else 'H'}")

    for rk in sorted_keys:
        if not _is_strict_int(rk) or rk < 0 or rk > 0xFFFFFFFFFFFFFFFF:
            raise OverlayError(f"row_idx {rk!r} out of uint64 range")
        vec = rows[rk]
        if len(vec) != ple_head_dim:
            raise OverlayError(f"row_idx {rk} length {len(vec)} != ple_head_dim {ple_head_dim}")
        struct.pack_into("<Q", out, off, rk)
        off += 8
        if dtype_code == DTYPE_F32:
            for v in vec:
                if not math.isfinite(v):
                    raise OverlayError(f"non-finite f32 value in row_idx {rk}")
            try:
                row_fmt.pack_into(out, off, *vec)
            except OverflowError as exc:
                raise OverlayError(f"float value overflows finite float32 in row_idx {rk}") from exc
        else:
            bf_vals = [f32_to_bf16_u16(v) for v in vec]
            row_fmt.pack_into(out, off, *bf_vals)
        off += row_fmt.size

    return bytes(out)


def _reject_json_constant(token: str) -> Any:
    raise OverlayError(f"non-standard JSON numeric constant {token!r} is forbidden")


def parse_strict_json_bytes(raw: bytes) -> dict[str, Any]:
    if not raw or len(raw) > MAX_OVERLAY_BYTES:
        raise OverlayError(f"JSON payload must be in [1, {MAX_OVERLAY_BYTES}] bytes")
    try:
        text = raw.decode("utf-8")
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OverlayError(f"invalid UTF-8 JSON payload: {exc}") from exc
    if not isinstance(obj, dict):
        raise OverlayError("JSON payload top-level value must be an object")
    return obj


def _validate_json_rows(
    raw_rows: Any, expected_dim: int | None
) -> tuple[dict[int, tuple[float, ...]], int]:
    if not isinstance(raw_rows, list) or not raw_rows:
        raise OverlayError("'rows' must be a non-empty JSON array")
    dim = expected_dim
    rows: dict[int, tuple[float, ...]] = {}
    for idx, item in enumerate(raw_rows):
        if not isinstance(item, dict):
            raise OverlayError(f"rows[{idx}] must be a JSON object")
        row_idx = item.get("row_idx")
        if not _is_strict_int(row_idx) or row_idx < 0 or row_idx > 0xFFFFFFFFFFFFFFFF:
            raise OverlayError(f"rows[{idx}] missing non-negative integer 'row_idx'")
        if row_idx in rows:
            raise OverlayError(f"duplicate row_idx {row_idx} in 'rows'")

        has_vals = "values" in item and item["values"] is not None
        has_bf16 = "bf16" in item and item["bf16"] is not None
        if has_vals == has_bf16:
            raise OverlayError(f"rows[{idx}] must specify exactly one of 'values' or 'bf16'")

        if has_vals:
            arr = item["values"]
            if not isinstance(arr, list) or not arr:
                raise OverlayError(f"rows[{idx}].values must be a non-empty array")
            if dim is None:
                dim = len(arr)
            elif len(arr) != dim:
                raise OverlayError(f"rows[{idx}].values length {len(arr)} != {dim}")
            vec_list: list[float] = []
            for el in arr:
                if not _is_strict_number(el):
                    raise OverlayError(f"rows[{idx}].values elements must be finite numbers")
                fval = float(el)
                if not math.isfinite(fval):
                    raise OverlayError(f"rows[{idx}].values contains non-finite number")
                try:
                    f32 = struct.unpack("<f", struct.pack("<f", fval))[0]
                except OverflowError as exc:
                    raise OverlayError(f"rows[{idx}].values element overflows finite float32") from exc
                vec_list.append(f32)
            rows[row_idx] = tuple(vec_list)
        else:
            arr = item["bf16"]
            if not isinstance(arr, list) or not arr:
                raise OverlayError(f"rows[{idx}].bf16 must be a non-empty array")
            if dim is None:
                dim = len(arr)
            elif len(arr) != dim:
                raise OverlayError(f"rows[{idx}].bf16 length {len(arr)} != {dim}")
            bf_list: list[float] = []
            for el in arr:
                if not _is_strict_int(el) or el < 0 or el > 65535:
                    raise OverlayError(f"rows[{idx}].bf16 elements must be uint16 integers [0, 65535]")
                bf_list.append(bf16_u16_to_f32(el))
            rows[row_idx] = tuple(bf_list)

        if len(rows) * dim * 4 > MAX_OVERLAY_BYTES:
            raise OverlayError("rows payload exceeds 64 MiB unpacked memory cap")

    assert dim is not None
    return rows, dim


def _validate_json_edits(raw_edits: Any) -> int:
    if not isinstance(raw_edits, list) or not raw_edits:
        raise OverlayError("'edits' must be a non-empty JSON array")
    for idx, ed in enumerate(raw_edits):
        if not isinstance(ed, dict):
            raise OverlayError(f"edits[{idx}] must be a JSON object")
        for text_key, tok_key in (("target_text", "target_tokens"), ("donor_text", "donor_tokens")):
            has_text = text_key in ed and ed[text_key] is not None
            has_toks = tok_key in ed and ed[tok_key] is not None
            if has_text == has_toks:
                raise OverlayError(f"edits[{idx}] must specify exactly one of '{text_key}' or '{tok_key}'")
            if has_text:
                if not isinstance(ed[text_key], str) or not ed[text_key]:
                    raise OverlayError(f"edits[{idx}].{text_key} must be a non-empty string")
            else:
                toks = ed[tok_key]
                if not isinstance(toks, list) or not (2 <= len(toks) <= 256):
                    raise OverlayError(f"edits[{idx}].{tok_key} must be an integer list of length [2, 256]")
                if any((not _is_strict_int(t) or t < 0) for t in toks):
                    raise OverlayError(f"edits[{idx}].{tok_key} elements must be non-negative integers")
        if "scale" in ed and ed["scale"] is not None:
            sc = ed["scale"]
            if not _is_strict_number(sc) or not math.isfinite(float(sc)) or abs(float(sc)) > 100.0:
                raise OverlayError(f"edits[{idx}].scale must be finite with |scale| <= 100")
        if "heads" in ed and ed["heads"] is not None:
            if ed["heads"] not in VALID_HEADS_MODES:
                raise OverlayError(f"edits[{idx}].heads must be one of {sorted(VALID_HEADS_MODES)}")
    return len(raw_edits)


def validate_overlay_json(
    obj: dict[str, Any], *, require_rows_only: bool = False
) -> dict[str, Any]:
    if "path" in obj or "save_path" in obj:
        raise OverlayError("'path' and 'save_path' are forbidden over HTTP; use binary upload or export")
    has_rows = "rows" in obj and obj["rows"] is not None
    has_edits = "edits" in obj and obj["edits"] is not None
    if not has_rows and not has_edits:
        raise OverlayError("JSON payload must specify at least one of 'rows' or 'edits'")
    if require_rows_only and (has_edits or not has_rows):
        raise OverlayError("offline build requires explicit 'rows' and does not accept server-side 'edits'")

    expected_dim: int | None = None
    if "ple_head_dim" in obj and obj["ple_head_dim"] is not None:
        raw_dim = obj["ple_head_dim"]
        if not _is_strict_int(raw_dim) or raw_dim <= 0:
            raise OverlayError("'ple_head_dim' must be a positive integer")
        expected_dim = raw_dim

    rows: dict[int, tuple[float, ...]] = {}
    dim = expected_dim
    if has_rows:
        rows, dim = _validate_json_rows(obj["rows"], expected_dim)
    edit_count = _validate_json_edits(obj["edits"]) if has_edits else 0
    return {
        "rows": rows,
        "ple_head_dim": dim,
        "row_count": len(rows),
        "edit_count": edit_count,
    }


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks non-HTTP(S) schemes, CRLF, HTTPS downgrades, and mutating redirects."""

    def __init__(self, max_redirects: int = MAX_REDIRECTS) -> None:
        super().__init__()
        self._max_redirects = max_redirects

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request:
        method = req.get_method().upper()
        if method not in ("GET", "HEAD"):
            raise OverlayError(f"refusing HTTP {code} redirect on {method} request")
        hop = int(getattr(req, "_atlas_redirect_hops", 0)) + 1
        if hop > self._max_redirects:
            raise OverlayError(f"exceeded maximum redirect limit ({self._max_redirects})")
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in newurl):
            raise OverlayError("redirect Location contains whitespace or control/CRLF characters")
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_http_url(resolved, allow_query=True)

        old_p = urllib.parse.urlsplit(req.full_url)
        new_p = urllib.parse.urlsplit(resolved)
        if old_p.scheme.lower() == "https" and new_p.scheme.lower() != "https":
            raise OverlayError("refusing HTTPS-to-HTTP redirect downgrade")

        new_req = urllib.request.Request(resolved, method=method)
        same_origin = (
            old_p.scheme.lower() == new_p.scheme.lower()
            and (old_p.hostname or "").lower() == (new_p.hostname or "").lower()
            and old_p.port == new_p.port
        )
        for k, v in req.header_items():
            if k.lower() in ("origin", "host", "content-length"):
                continue
            if k.lower() == "authorization" and not same_origin:
                continue
            new_req.add_header(k, v)
        setattr(new_req, "_atlas_redirect_hops", hop)
        return new_req


def _read_stream_bounded(
    stream: Any, content_length_hdr: str | None, max_bytes: int = MAX_OVERLAY_BYTES
) -> bytes:
    if content_length_hdr is not None:
        try:
            declared = int(content_length_hdr.strip())
        except ValueError as exc:
            raise OverlayError(f"invalid Content-Length header {content_length_hdr!r}") from exc
        if declared < 0 or declared > max_bytes:
            raise OverlayError(f"HTTP response Content-Length {declared} exceeds {max_bytes} byte cap")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(min(HTTP_CHUNK_BYTES, max_bytes + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise OverlayError(f"HTTP response body exceeded {max_bytes} byte safety cap")
        chunks.append(chunk)
    return b"".join(chunks)


def http_request(
    method: str,
    base_url: str,
    route: str,
    *,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 30.0,
    max_response_bytes: int = MAX_OVERLAY_BYTES,
) -> tuple[int, bytes, str]:
    valid_timeout = validate_timeout(timeout)
    url = build_endpoint_url(base_url, route)
    api_key = read_api_key_from_env()

    headers: dict[str, str] = {"User-Agent": "atlas-ple-overlay-cli/1.0"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    if content_type is not None:
        headers["Content-Type"] = content_type
    if body is not None:
        if len(body) > MAX_OVERLAY_BYTES:
            raise OverlayError(f"request body size {len(body)} exceeds {MAX_OVERLAY_BYTES} byte cap")
        headers["Content-Length"] = str(len(body))

    req = urllib.request.Request(url=url, data=body, headers=headers, method=method.upper())
    opener = urllib.request.build_opener(_SafeRedirectHandler(MAX_REDIRECTS))
    try:
        with opener.open(req, timeout=valid_timeout) as resp:
            raw = _read_stream_bounded(resp, resp.headers.get("Content-Length"), max_response_bytes)
            ctype = str(resp.headers.get("Content-Type") or "")
            return int(resp.status), raw, ctype
    except urllib.error.HTTPError as exc:
        try:
            err_body = _read_stream_bounded(
                exc,
                exc.headers.get("Content-Length") if exc.headers else None,
                max_response_bytes,
            )
        except OverlayError:
            err_body = b""
        finally:
            exc.close()
        detail = err_body.decode("utf-8", errors="replace").strip()[:300]
        raise OverlayError(f"HTTP {exc.code} from {method.upper()} {route}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, OverlayError):
            raise exc.reason
        raise OverlayError(f"HTTP request failed for {method.upper()} {route}: {exc.reason}") from exc


def _expect_status_json(raw: bytes, route: str) -> dict[str, Any]:
    obj = parse_strict_json_bytes(raw)
    for req_key in ("supported", "active", "entry_count", "base_ple_edits"):
        if req_key not in obj:
            raise OverlayError(f"response from {route} missing required status field {req_key!r}")
    return obj


def cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    max_rows = args.max_rows
    if max_rows is not None and max_rows <= 0:
        raise OverlayError("--max-rows must be a positive integer")
    raw = read_file_bounded(args.file)
    parsed = parse_ple_overlay_binary(raw, max_rows=max_rows)
    return {"command": "inspect", "file": str(args.file), **parsed.summary()}


def cmd_build(args: argparse.Namespace) -> dict[str, Any]:
    raw_json = read_file_bounded(args.from_json)
    obj = parse_strict_json_bytes(raw_json)
    validated = validate_overlay_json(obj, require_rows_only=True)
    dtype_code = DTYPE_F32 if args.dtype == "f32" else DTYPE_BF16
    packed = serialize_ple_overlay_binary(
        validated["rows"], int(validated["ple_head_dim"]), dtype_code=dtype_code
    )
    verified = parse_ple_overlay_binary(packed)
    out_path = atomic_write_bytes(args.out, packed)
    return {"command": "build", "out": str(out_path), **verified.summary()}


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    _, raw, _ = http_request("GET", args.url, "/v1/ple-overlay", timeout=args.timeout)
    status = _expect_status_json(raw, "/v1/ple-overlay")
    return {"command": "status", "url": args.url.rstrip("/"), "status": status}


def cmd_apply(args: argparse.Namespace) -> dict[str, Any]:
    clean_url = validate_http_url(args.url, allow_query=False).rstrip("/")
    validate_timeout(args.timeout)
    if args.overlay:
        payload = read_file_bounded(args.overlay)
        parsed = parse_ple_overlay_binary(payload)
        ctype = "application/octet-stream"
        local_meta: dict[str, Any] = {
            "source_kind": "binary",
            "source": str(args.overlay),
            **parsed.summary(),
        }
    else:
        raw_json = read_file_bounded(args.from_json)
        obj = parse_strict_json_bytes(raw_json)
        validated = validate_overlay_json(obj, require_rows_only=False)
        payload = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload) > MAX_OVERLAY_BYTES:
            raise OverlayError("serialized JSON payload exceeds 64 MiB safety cap")
        ctype = "application/json"
        local_meta = {
            "source_kind": "json",
            "source": str(args.from_json),
            "row_count": validated["row_count"],
            "edit_count": validated["edit_count"],
            "ple_head_dim": validated["ple_head_dim"],
            "byte_size": len(payload),
            "sha256": sha256_bytes(payload),
        }

    if args.dry_run:
        return {
            "command": "apply",
            "url": clean_url,
            "dry_run": True,
            "content_type": ctype,
            "local": local_meta,
        }

    _, raw, _ = http_request(
        "POST",
        clean_url,
        "/v1/ple-overlay",
        body=payload,
        content_type=ctype,
        timeout=args.timeout,
    )
    status = _expect_status_json(raw, "POST /v1/ple-overlay")
    return {
        "command": "apply",
        "url": clean_url,
        "dry_run": False,
        "content_type": ctype,
        "local": local_meta,
        "status": status,
    }


def cmd_export(args: argparse.Namespace) -> dict[str, Any]:
    _, raw, _ = http_request("GET", args.url, "/v1/ple-overlay/export", timeout=args.timeout)
    parsed = parse_ple_overlay_binary(raw)
    out_path = atomic_write_bytes(args.out, raw)
    return {"command": "export", "url": args.url.rstrip("/"), "out": str(out_path), **parsed.summary()}


def cmd_clear(args: argparse.Namespace) -> dict[str, Any]:
    _, raw, _ = http_request("DELETE", args.url, "/v1/ple-overlay", timeout=args.timeout)
    status = _expect_status_json(raw, "DELETE /v1/ple-overlay")
    if status.get("active"):
        raise OverlayError("server reported active=true after DELETE /v1/ple-overlay")
    if int(status.get("base_ple_edits", -1)) != 0:
        raise OverlayError(f"unexpected base_ple_edits={status.get('base_ple_edits')} after clear")
    return {"command": "clear", "url": args.url.rstrip("/"), "status": status}


def cmd_demo_roundtrip(args: argparse.Namespace) -> dict[str, Any]:
    disk_bytes = read_file_bounded(args.overlay)
    parsed_disk = parse_ple_overlay_binary(disk_bytes)
    canonical_f32_bytes = serialize_ple_overlay_binary(
        parsed_disk.rows, parsed_disk.ple_head_dim, dtype_code=DTYPE_F32
    )
    expected_export_sha = sha256_bytes(canonical_f32_bytes)

    _, raw_before, _ = http_request("GET", args.url, "/v1/ple-overlay", timeout=args.timeout)
    st_before = _expect_status_json(raw_before, "GET /v1/ple-overlay")

    _, raw_applied, _ = http_request(
        "POST",
        args.url,
        "/v1/ple-overlay",
        body=disk_bytes,
        content_type="application/octet-stream",
        timeout=args.timeout,
    )
    st_applied = _expect_status_json(raw_applied, "POST /v1/ple-overlay")
    if not st_applied.get("active") or int(st_applied.get("entry_count", -1)) != parsed_disk.row_count:
        raise OverlayError("applied overlay status did not match uploaded row_count")
    if int(st_applied.get("base_ple_edits", -1)) != 0:
        raise OverlayError("server reported non-zero base_ple_edits after apply")

    _, exported_bytes, _ = http_request("GET", args.url, "/v1/ple-overlay/export", timeout=args.timeout)
    parsed_export = parse_ple_overlay_binary(exported_bytes)
    disk_exact_parity = parsed_export.sha256 == parsed_disk.sha256
    canonical_parity = parsed_export.sha256 == expected_export_sha
    if not canonical_parity:
        raise OverlayError(
            f"exported overlay SHA-256 mismatch (got {parsed_export.sha256}, expected {expected_export_sha})"
        )
    if parsed_disk.dtype == DTYPE_F32 and parsed_disk.is_sorted and not disk_exact_parity:
        raise OverlayError("canonical f32 disk-vs-export SHA-256 parity check failed")

    _, raw_cleared, _ = http_request("DELETE", args.url, "/v1/ple-overlay", timeout=args.timeout)
    st_cleared = _expect_status_json(raw_cleared, "DELETE /v1/ple-overlay")

    _, raw_after, _ = http_request("GET", args.url, "/v1/ple-overlay", timeout=args.timeout)
    st_after = _expect_status_json(raw_after, "GET /v1/ple-overlay")
    if st_after.get("active") or int(st_after.get("entry_count", -1)) != 0:
        raise OverlayError("overlay remained active after DELETE /v1/ple-overlay")
    if int(st_after.get("base_ple_edits", -1)) != 0:
        raise OverlayError("base_ple_edits non-zero after roundtrip peel-off")

    return {
        "command": "demo-roundtrip",
        "url": args.url.rstrip("/"),
        "overlay": str(args.overlay),
        "disk_sha256": parsed_disk.sha256,
        "export_sha256": parsed_export.sha256,
        "disk_exact_sha256_parity": disk_exact_parity,
        "canonical_f32_sha256_parity": canonical_parity,
        "row_count": parsed_disk.row_count,
        "ple_head_dim": parsed_disk.ple_head_dim,
        "before_active": bool(st_before.get("active")),
        "applied_active": bool(st_applied.get("active")),
        "cleared_active": bool(st_cleared.get("active")),
        "after_active": bool(st_after.get("active")),
        "base_ple_edits": int(st_after.get("base_ple_edits", 0)),
        "roundtrip_ok": True,
    }


def format_human_output(result: dict[str, Any]) -> str:
    cmd = result["command"]
    if cmd == "inspect":
        return (
            f"PLEO_INSPECT_OK file={result['file']} magic={result['magic']} "
            f"rows={result['row_count']} dim={result['ple_head_dim']} dtype={result['dtype']} "
            f"bytes={result['byte_size']} sorted={result['sorted_row_idx']} "
            f"range=[{result['min_row_idx']}, {result['max_row_idx']}] sha256={result['sha256']}"
        )
    if cmd == "build":
        return (
            f"PLEO_BUILD_OK out={result['out']} rows={result['row_count']} "
            f"dim={result['ple_head_dim']} dtype={result['dtype']} "
            f"bytes={result['byte_size']} sha256={result['sha256']}"
        )
    if cmd == "status":
        st = result["status"]
        return (
            f"PLEO_STATUS active={st.get('active')} supported={st.get('supported')} "
            f"entry_count={st.get('entry_count')} overlay_bytes={st.get('overlay_bytes')} "
            f"serialized_bytes={st.get('serialized_bytes')} overlay_hits={st.get('overlay_hits')} "
            f"ple_cache_evictions={st.get('ple_cache_evictions')} "
            f"base_ple_edits={st.get('base_ple_edits')} (base_weights_untouched={st.get('base_ple_edits') == 0})"
        )
    if cmd == "apply":
        loc = result["local"]
        if result["dry_run"]:
            return (
                f"PLEO_APPLY_DRY_RUN content_type={result['content_type']} "
                f"bytes={loc['byte_size']} sha256={loc['sha256']}"
            )
        st = result["status"]
        return (
            f"PLEO_APPLY_OK content_type={result['content_type']} sha256={loc['sha256']} "
            f"active={st.get('active')} entry_count={st.get('entry_count')} "
            f"overlay_bytes={st.get('overlay_bytes')} base_ple_edits={st.get('base_ple_edits')}"
        )
    if cmd == "export":
        return (
            f"PLEO_EXPORT_OK out={result['out']} rows={result['row_count']} "
            f"dim={result['ple_head_dim']} dtype={result['dtype']} "
            f"bytes={result['byte_size']} sha256={result['sha256']}"
        )
    if cmd == "clear":
        st = result["status"]
        return (
            f"PLEO_CLEAR_OK active={st.get('active')} entry_count={st.get('entry_count')} "
            f"base_ple_edits={st.get('base_ple_edits')} (base_weights_untouched=True)"
        )
    return (
        f"PLEO_ROUNDTRIP_OK rows={result['row_count']} dim={result['ple_head_dim']} "
        f"disk_sha256={result['disk_sha256']} export_sha256={result['export_sha256']} "
        f"disk_exact_parity={result['disk_exact_sha256_parity']} "
        f"after_active={result['after_active']} base_ple_edits={result['base_ple_edits']}"
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="atlas_ple_overlay.py",
        description="Zero-dependency CLI for live Paged-PLE overlays on Atlas3DSS/atlas-ingine.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Offline verify PLOVL01 binary header, rows, dtype, and SHA-256")
    p_ins.add_argument("file", help="Path to .pleovl / .pleo binary overlay")
    p_ins.add_argument("--max-rows", type=int, default=None, help="Optional upper bound on valid row_idx")
    p_ins.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_bld = sub.add_parser("build", help="Pack validated JSON rows into canonical PLOVL01 binary")
    p_bld.add_argument("--from-json", required=True, help="Input JSON file containing explicit 'rows'")
    p_bld.add_argument("--out", required=True, help="Destination .pleovl / .pleo file path")
    p_bld.add_argument("--dtype", choices=("f32", "bf16"), default="f32", help="Binary row dtype (default: f32)")
    p_bld.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_st = sub.add_parser("status", help="GET /v1/ple-overlay live status summary")
    p_st.add_argument("--url", required=True, help="Base http:// or https:// server URL")
    p_st.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in (0, 300] seconds")
    p_st.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_app = sub.add_parser("apply", help="Validate locally and POST overlay to /v1/ple-overlay")
    p_app.add_argument("--url", required=True, help="Base http:// or https:// server URL")
    src = p_app.add_mutually_exclusive_group(required=True)
    src.add_argument("--overlay", help="Binary PLOVL01 overlay file (.pleovl / .pleo)")
    src.add_argument("--from-json", help="JSON overlay file ('rows' and/or 'edits')")
    p_app.add_argument("--dry-run", action="store_true", help="Validate locally without sending HTTP POST")
    p_app.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in (0, 300] seconds")
    p_app.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_exp = sub.add_parser("export", help="GET /v1/ple-overlay/export, verify PLOVL01, and save atomically")
    p_exp.add_argument("--url", required=True, help="Base http:// or https:// server URL")
    p_exp.add_argument("--out", required=True, help="Output .pleovl / .pleo backup path")
    p_exp.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in (0, 300] seconds")
    p_exp.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_clr = sub.add_parser("clear", help="DELETE /v1/ple-overlay for bit-exact peel-off to base weights")
    p_clr.add_argument("--url", required=True, help="Base http:// or https:// server URL")
    p_clr.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in (0, 300] seconds")
    p_clr.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_rt = sub.add_parser(
        "demo-roundtrip",
        help="Run status -> apply -> export SHA-256 parity check -> clear -> status=inactive",
    )
    p_rt.add_argument("--url", required=True, help="Base http:// or https:// server URL")
    p_rt.add_argument("--overlay", required=True, help="Binary PLOVL01 overlay file")
    p_rt.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in (0, 300] seconds")
    p_rt.add_argument("--json", action="store_true", help="Emit structured JSON output")

    return ap


def run_cli(argv: list[str] | None = None) -> tuple[int, dict[str, Any] | None]:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "inspect": cmd_inspect,
        "build": cmd_build,
        "status": cmd_status,
        "apply": cmd_apply,
        "export": cmd_export,
        "clear": cmd_clear,
        "demo-roundtrip": cmd_demo_roundtrip,
    }
    try:
        result = dispatch[args.command](args)
    except OverlayError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2, None

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_human_output(result))
    return 0, result


def main(argv: list[str] | None = None) -> int:
    code, _ = run_cli(argv)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
