#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-chrome drop-in repo/docs pack indexer, portable .ong v2 builder/loader,
Red/Yellow/Green VoI CPU ingress gate, and SQLite WAL Verified Ledger bridge.

Strictly enforces FS-0075 containment (os.lstat + S_ISREG + st_nlink == 1 +
O_NOFOLLOW/fstat verification, zero symlink/hardlink/FIFO/socket/device/traversal
escapes), ignores .git/binaries/secrets, quarantines prompt/tool/SQL injections
(ASSUME_DEFAULT_CRAP), and classifies every seen file into:
  - GREEN:  clean text/source -> direct L1 Open N-Gram snippet + L2 Verified Ledger
  - YELLOW: oversized/high-repetition/ambiguous -> reversible L2 pointer + summary only
  - RED:    FS-0075 violation / .git / binary / secret / injection -> hard drop on CPU
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
from typing import Any

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from engram_ingest import scan_for_injection  # noqa: E402
from engram_store import (  # noqa: E402
    EngramStore,
    normalize_ngram_key,
)

ONG2_MAGIC = b"ONG2\x00\x00\x00\x02"
PLOVL01_MAGIC = b"PLOVL01\x00"

IGNORED_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".env",
    "build",
    "dist",
    "target",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    ".ssh",
    ".gnupg",
})

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".pdf", ".zip", ".tar",
    ".gz", ".bz2", ".xz", ".zst", ".7z", ".so", ".dll", ".dylib", ".exe", ".o",
    ".a", ".pyc", ".pyo", ".whl", ".gguf", ".bin", ".pt", ".pth", ".onnx", ".wasm",
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".ttf", ".otf", ".woff", ".woff2", ".safetensors",
})

AMBIGUOUS_EXTENSIONS = frozenset({
    ".log", ".lock", ".csv", ".tsv", ".min.js", ".min.css", ".map",
})

SECRET_EXACT_NAMES = frozenset({
    ".env", ".netrc", ".npmrc", ".pypirc", "id_rsa", "id_ed25519",
    "credentials", "credentials.json", "secrets.json", "secrets.yaml",
    "secrets.yml", ".htpasswd",
})

SECRET_EXTENSIONS = (
    ".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx", ".secret", ".secrets", ".netrc",
)

SECRET_SUBSTRINGS = (
    "private_key", "secret_key", "api_key", "apikey", "access_token",
    "refresh_token", "auth_token", "service_token", "client_secret",
    "aws_secret", "password",
)

_SECRET_CONTENT_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"xox[bp]-[A-Za-z0-9_-]{16,}"),
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_KV_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{2,47}$")
_VAR_SCALAR_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,48}$")


@dataclass(frozen=True)
class DropinPackConfig:
    max_green_file_bytes: int = 64 * 1024
    max_yellow_file_bytes: int = 2 * 1024 * 1024
    max_green_total_bytes: int = 8 * 1024 * 1024
    max_ong_file_bytes: int = 32 * 1024 * 1024
    max_files_seen: int = 4096
    max_depth: int = 16
    min_unique_line_ratio: float = 0.25
    min_unique_trigram_ratio: float = 0.15
    max_green_line_len: int = 4096
    max_decision_audit_rows: int = 128
    default_namespace: str = "default"


@dataclass
class VoiIngressCounts:
    green: int = 0
    yellow: int = 0
    red: int = 0
    total_seen: int = 0
    green_bytes: int = 0
    yellow_bytes: int = 0
    red_reasons: dict[str, int] = field(default_factory=lambda: {
        "symlink": 0,
        "hardlink": 0,
        "special_file": 0,
        "traversal": 0,
        "ignored_dir": 0,
        "binary": 0,
        "secret": 0,
        "quarantine_injection": 0,
        "too_large_hard_cap": 0,
    })
    yellow_reasons: dict[str, int] = field(default_factory=lambda: {
        "oversized": 0,
        "high_repetition": 0,
        "ambiguous": 0,
    })
    decisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "green": self.green,
            "yellow": self.yellow,
            "red": self.red,
            "total_seen": self.total_seen,
            "green_bytes": self.green_bytes,
            "yellow_bytes": self.yellow_bytes,
            "red_reasons": dict(self.red_reasons),
            "yellow_reasons": dict(self.yellow_reasons),
            "decisions": list(self.decisions),
        }


def strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while rejecting duplicate object keys and NaN/Inf constants (FS-0041/FS-0161)."""
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant forbidden: {token!r}")

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key forbidden: {key!r}")
            obj[key] = value
        return obj

    parsed = json.loads(
        raw_text,
        parse_constant=_reject_constant,
        object_pairs_hook=_no_duplicate_keys,
    )
    _assert_finite_tree(parsed)
    return parsed


def _assert_finite_tree(node: Any) -> None:
    if isinstance(node, float):
        if not math.isfinite(node):
            raise ValueError("Non-finite float forbidden in strict JSON")
    elif isinstance(node, dict):
        for v in node.values():
            _assert_finite_tree(v)
    elif isinstance(node, list):
        for item in node:
            _assert_finite_tree(item)


def has_path_traversal(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path:
        return True
    parts = re.split(r"[/\\]", raw_path)
    return ".." in parts


def is_secret_filename(relpath: str) -> bool:
    lower = relpath.lower()
    base = lower.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if base in SECRET_EXACT_NAMES or base.startswith(".env.") or base.startswith("id_rsa.") or base.startswith("id_ed25519.") or base.startswith("id_ecdsa") or base.startswith("id_dsa"):
        return True
    if any(base.endswith(ext) for ext in SECRET_EXTENSIONS):
        return True
    if any(pat in base for pat in SECRET_SUBSTRINGS):
        return True
    if "/.ssh/" in lower or "/.aws/" in lower or "/.gnupg/" in lower:
        return True
    return False


def contains_secret_content(text: str) -> bool:
    return any(pat.search(text) is not None for pat in _SECRET_CONTENT_PATTERNS)


def _is_binary_extension(relpath: str) -> bool:
    lower = relpath.lower()
    return any(lower.endswith(ext) for ext in BINARY_EXTENSIONS)


def _is_ambiguous_extension(relpath: str) -> bool:
    lower = relpath.lower()
    return any(lower.endswith(ext) for ext in AMBIGUOUS_EXTENSIONS)


def _sanitize_summary(text: str, max_chars: int) -> str:
    collapsed = " ".join(ch for ch in "".join(c if (ord(c) >= 32 and ord(c) != 127) else " " for c in text).split())
    return collapsed[:max_chars].strip()


def _check_no_symlink_components(path: Path) -> None:
    acc = Path()
    for part in path.parts:
        acc = acc / part
        if str(acc) in ("/", ""):
            continue
        try:
            st = os.lstat(acc)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"FS-0075: symlink component forbidden: {acc}")


def read_contained_regular_file(path: Path, max_bytes: int) -> tuple[str, bytes, int]:
    """Read a regular file strictly enforcing FS-0075 (lstat S_ISREG, st_nlink==1, O_NOFOLLOW+fstat)."""
    try:
        lst = os.lstat(path)
    except OSError:
        return "io_error", b"", 0
    if stat.S_ISLNK(lst.st_mode):
        return "symlink", b"", 0
    if not stat.S_ISREG(lst.st_mode):
        return "special_file", b"", 0
    if lst.st_nlink != 1:
        return "hardlink", b"", int(lst.st_size)
    if lst.st_size > max_bytes:
        return "too_large_hard_cap", b"", int(lst.st_size)

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return "io_error", b"", int(lst.st_size)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            return "special_file", b"", 0
        if fst.st_nlink != 1 or fst.st_dev != lst.st_dev or fst.st_ino != lst.st_ino:
            return "hardlink", b"", int(fst.st_size)
        if fst.st_size > max_bytes:
            return "too_large_hard_cap", b"", int(fst.st_size)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 16384)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return "too_large_hard_cap", b"", total
            chunks.append(chunk)
        data = b"".join(chunks)
        return "ok", data, len(data)
    finally:
        os.close(fd)


def classify_clean_text_voi(
    relpath: str,
    text: str,
    green_bytes_so_far: int,
    cfg: DropinPackConfig,
) -> tuple[str, str, int]:
    """Classify clean UTF-8 text into ('green'|'yellow', reason, line_count)."""
    lines = text.splitlines()
    line_count = max(1, len(lines))
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    max_line_len = max((len(ln) for ln in lines), default=0)

    raw_len = len(text.encode("utf-8"))
    if raw_len > cfg.max_green_file_bytes or (green_bytes_so_far + raw_len > cfg.max_green_total_bytes):
        return "yellow", "oversized", line_count

    visible = sum(1 for ch in text if not ch.isspace())
    alnum = sum(1 for ch in text if ch.isalnum())
    if _is_ambiguous_extension(relpath) or max_line_len > cfg.max_green_line_len or (
        visible >= 128 and (alnum / visible) < 0.20
    ):
        return "yellow", "ambiguous", line_count

    if raw_len >= 256:
        if len(non_empty) >= 12 and (len(set(non_empty)) / len(non_empty)) < cfg.min_unique_line_ratio:
            return "yellow", "high_repetition", line_count
        words = _WORD_RE.findall(text.lower())[:2048]
        if len(words) >= 32:
            trigrams = {(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)}
            if (len(trigrams) / (len(words) - 2)) < cfg.min_unique_trigram_ratio:
                return "yellow", "high_repetition", line_count

    return "green", "clean_text_source", line_count


def _extract_green_ledger_entries(
    relpath: str,
    text: str,
    sha_hex: str,
    namespace: str,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    heading = ""
    first_body = ""
    kv_count = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not heading and line.startswith("#"):
            heading = line.lstrip("#").strip()
        elif not first_body:
            first_body = _sanitize_summary(line, 180)
        if kv_count < 32 and not line.startswith("#") and not line.startswith("//"):
            sep = "=" if "=" in line else (":" if ":" in line else "")
            if sep:
                lhs, rhs = (part.strip() for part in line.split(sep, 1))
                if (
                    _KV_IDENT_RE.fullmatch(lhs)
                    and any(c.isupper() or c == "_" for c in lhs)
                    and rhs
                    and len(rhs) <= 96
                    and not scan_for_injection(f"{lhs}\n{rhs}")
                ):
                    if _VAR_SCALAR_RE.fullmatch(rhs):
                        entries.append({
                            "namespace": namespace,
                            "entity_key": lhs,
                            "kind": "var",
                            "canonical_value": rhs,
                            "value_type": "str",
                            "source_url": f"local://pack/{relpath}",
                            "excerpt_sha256": sha_hex,
                            "aliases": [],
                        })
                    else:
                        norm = normalize_ngram_key(lhs)
                        entries.append({
                            "namespace": namespace,
                            "entity_key": lhs,
                            "kind": "fact",
                            "canonical_value": rhs,
                            "value_type": "str",
                            "source_url": f"local://pack/{relpath}",
                            "excerpt_sha256": sha_hex,
                            "aliases": [norm] if norm else [],
                        })
                    kv_count += 1

    val = heading or first_body or relpath
    if heading and first_body and first_body != heading:
        val = f"{heading} - {first_body}"
    summary = _sanitize_summary(val, 240) or relpath
    aliases: list[str] = []
    for candidate in (relpath, Path(relpath).stem, heading):
        if candidate:
            norm = normalize_ngram_key(candidate)
            if norm and len(norm) >= 3 and norm not in aliases:
                aliases.append(norm)
    if not scan_for_injection(summary):
        entries.append({
            "namespace": namespace,
            "entity_key": f"doc:{relpath}",
            "kind": "fact",
            "canonical_value": summary,
            "value_type": "str",
            "source_url": f"local://pack/{relpath}",
            "excerpt_sha256": sha_hex,
            "aliases": aliases,
        })
    return entries


def _make_yellow_pointer_entry(
    relpath: str,
    text: str,
    sha_hex: str,
    nbytes: int,
    lines: int,
    reason: str,
    namespace: str,
) -> dict[str, Any]:
    preview = _sanitize_summary(text[:512], 140)
    val = f"yellow_pointer path={relpath} sha256={sha_hex[:16]} bytes={nbytes} lines={lines} reason={reason}"
    if preview:
        val += f" summary={preview}"
    aliases: list[str] = []
    for candidate in (relpath, Path(relpath).stem):
        norm = normalize_ngram_key(candidate)
        if norm and len(norm) >= 3 and norm not in aliases:
            aliases.append(norm)
    return {
        "namespace": namespace,
        "entity_key": f"ptr:{relpath}",
        "kind": "fact",
        "canonical_value": val,
        "value_type": "str",
        "source_url": f"local://pack/{relpath}",
        "excerpt_sha256": sha_hex,
        "aliases": aliases,
    }


def _record(
    voi: VoiIngressCounts,
    cfg: DropinPackConfig,
    path: str,
    tier: str,
    reason: str,
    nbytes: int,
) -> None:
    voi.total_seen += 1
    if tier == "green":
        voi.green += 1
        voi.green_bytes += nbytes
    elif tier == "yellow":
        voi.yellow += 1
        voi.yellow_bytes += nbytes
        if reason in voi.yellow_reasons:
            voi.yellow_reasons[reason] += 1
    else:
        voi.red += 1
        if reason in voi.red_reasons:
            voi.red_reasons[reason] += 1
    if len(voi.decisions) < cfg.max_decision_audit_rows:
        voi.decisions.append({"path": path, "tier": tier, "reason": reason, "bytes": nbytes})


def build_ong_pack_from_dir(
    root_dir: str | Path,
    *,
    pack_id: str = "",
    tokenizer_sha256: str = "",
    config: DropinPackConfig | None = None,
) -> tuple[dict[str, Any], VoiIngressCounts]:
    """Scan a local repo/docs directory under strict FS-0075 + Red/Yellow/Green VoI gate."""
    cfg = config or DropinPackConfig()
    raw_root = str(root_dir)
    if has_path_traversal(raw_root):
        raise ValueError(f"FS-0075: traversal forbidden in pack root: {raw_root!r}")
    root_path = Path(raw_root)
    _check_no_symlink_components(root_path)
    try:
        lst = os.lstat(root_path)
    except OSError as exc:
        raise ValueError(f"Pack directory does not exist: {raw_root!r}") from exc
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise ValueError(f"FS-0075: pack root must be a real directory (not symlink/file): {raw_root!r}")
    if tokenizer_sha256 and not _HEX64_RE.fullmatch(tokenizer_sha256.lower()):
        raise ValueError(f"Invalid tokenizer_sha256 pin: {tokenizer_sha256!r}")

    root_real = os.path.realpath(root_path)
    voi = VoiIngressCounts()
    snippets: list[dict[str, str]] = []
    ledger_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    ple_overlay_obj: dict[str, Any] | None = None

    def _merge_entry(entry: dict[str, Any]) -> None:
        key = (entry["namespace"], entry["entity_key"])
        existing = ledger_by_key.get(key)
        if existing is not None and existing["kind"] == "var" and entry["kind"] != "var":
            return
        ledger_by_key[key] = entry

    def _walk(cur: Path, rel_prefix: str, depth: int) -> None:
        nonlocal ple_overlay_obj
        if depth > cfg.max_depth or voi.total_seen >= cfg.max_files_seen:
            return
        try:
            names = sorted(os.listdir(cur))
        except OSError:
            return
        for name in names:
            if voi.total_seen >= cfg.max_files_seen:
                break
            rel = name if not rel_prefix else f"{rel_prefix}/{name}"
            child = cur / name
            try:
                cst = os.lstat(child)
            except OSError:
                continue
            if stat.S_ISLNK(cst.st_mode):
                _record(voi, cfg, rel, "red", "symlink", 0)
                continue
            if stat.S_ISDIR(cst.st_mode):
                if name in IGNORED_DIRS:
                    _record(voi, cfg, rel, "red", "ignored_dir", 0)
                    continue
                creal = os.path.realpath(child)
                if not (creal == root_real or creal.startswith(root_real.rstrip("/") + "/")):
                    _record(voi, cfg, rel, "red", "traversal", 0)
                    continue
                _walk(child, rel, depth + 1)
                continue
            if not stat.S_ISREG(cst.st_mode):
                _record(voi, cfg, rel, "red", "special_file", 0)
                continue
            if cst.st_nlink != 1:
                _record(voi, cfg, rel, "red", "hardlink", int(cst.st_size))
                continue
            if is_secret_filename(rel):
                _record(voi, cfg, rel, "red", "secret", 0)
                continue
            if name.lower() in ("ple_overlay.json", "overlay.pleovl.json"):
                status, raw, nbytes = read_contained_regular_file(child, cfg.max_yellow_file_bytes)
                if status == "ok" and ple_overlay_obj is None:
                    try:
                        parsed = strict_json_loads(raw.decode("utf-8"))
                        if isinstance(parsed, dict) and ("edits" in parsed or "entries" in parsed):
                            ple_overlay_obj = parsed
                            _record(voi, cfg, rel, "green", "l3_ple_overlay_json", nbytes)
                            continue
                    except (UnicodeDecodeError, ValueError):
                        pass
                _record(voi, cfg, rel, "red", "binary", nbytes)
                continue
            if _is_binary_extension(rel):
                _record(voi, cfg, rel, "red", "binary", 0)
                continue

            status, raw, nbytes = read_contained_regular_file(child, cfg.max_yellow_file_bytes)
            if status != "ok":
                reason = status if status in voi.red_reasons else "special_file"
                _record(voi, cfg, rel, "red", reason, nbytes)
                continue
            if b"\x00" in raw:
                _record(voi, cfg, rel, "red", "binary", nbytes)
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                _record(voi, cfg, rel, "red", "binary", nbytes)
                continue
            if contains_secret_content(text):
                _record(voi, cfg, rel, "red", "secret", nbytes)
                continue
            if scan_for_injection(text):
                _record(voi, cfg, rel, "red", "quarantine_injection", nbytes)
                continue

            sha_hex = hashlib.sha256(raw).hexdigest()
            tier, reason, line_count = classify_clean_text_voi(rel, text, voi.green_bytes, cfg)
            if tier == "yellow":
                _record(voi, cfg, rel, "yellow", reason, nbytes)
                _merge_entry(_make_yellow_pointer_entry(rel, text, sha_hex, nbytes, line_count, reason, cfg.default_namespace))
                continue

            _record(voi, cfg, rel, "green", reason, nbytes)
            snippets.append({"path": rel, "text": text})
            for ent in _extract_green_ledger_entries(rel, text, sha_hex, cfg.default_namespace):
                _merge_entry(ent)

    _walk(Path(root_real), "", 0)
    manifest: dict[str, Any] = {
        "schema": "open-ngram-pack-v2",
        "schema_version": 2,
        "pack_id": pack_id or root_path.name or "dropin_pack",
        "snippets": snippets,
        "ledger_entries": [ledger_by_key[k] for k in sorted(ledger_by_key)],
    }
    if tokenizer_sha256:
        manifest["tokenizer_sha256"] = tokenizer_sha256.lower()
    if ple_overlay_obj is not None:
        manifest["ple_overlay"] = ple_overlay_obj
    return manifest, voi


def write_ong_json(manifest: dict[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    payload = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(out)
    return out


def write_ong_binary(
    manifest: dict[str, Any],
    out_path: str | Path,
    *,
    ple_overlay_binary: bytes = b"",
) -> Path:
    """Write a SHA-256-verified ONG2 binary container with optional trailing PLOVL01 payload."""
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    digest = hashlib.sha256(manifest_bytes).digest()
    buf = bytearray()
    buf += ONG2_MAGIC
    buf += struct.pack("<I", len(manifest_bytes))
    buf += digest
    buf += manifest_bytes
    if ple_overlay_binary:
        if len(ple_overlay_binary) < 16 or not ple_overlay_binary.startswith(PLOVL01_MAGIC):
            raise ValueError("Invalid PLOVL01 binary payload")
        buf += struct.pack("<I", len(ple_overlay_binary))
        buf += ple_overlay_binary
    out = Path(out_path)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(bytes(buf))
    tmp.replace(out)
    return out


def load_ong_pack(
    ong_path: str | Path,
    *,
    max_bytes: int = 32 * 1024 * 1024,
) -> tuple[dict[str, Any], bytes]:
    """Load and verify a JSON or ONG2 binary .ong file under strict FS-0075 + SHA-256 + duplicate-key checks."""
    raw_str = str(ong_path)
    if has_path_traversal(raw_str):
        raise ValueError(f"FS-0075: traversal forbidden in .ong path: {raw_str!r}")
    p = Path(raw_str)
    _check_no_symlink_components(p)
    status, data, _ = read_contained_regular_file(p, max_bytes)
    if status != "ok" or not data:
        raise ValueError(f"FS-0075: cannot read contained regular .ong file ({status}): {raw_str!r}")

    ple_bin = b""
    if data.startswith(ONG2_MAGIC):
        if len(data) < 44:
            raise ValueError("Truncated ONG2 binary header")
        (manifest_len,) = struct.unpack("<I", data[8:12])
        expected_sha = data[12:44]
        if manifest_len == 0 or 44 + manifest_len > len(data):
            raise ValueError("Truncated ONG2 manifest payload")
        manifest_raw = data[44 : 44 + manifest_len]
        if hashlib.sha256(manifest_raw).digest() != expected_sha:
            raise ValueError("ONG2 manifest SHA-256 verification failed")
        tail_off = 44 + manifest_len
        if tail_off < len(data):
            if tail_off + 4 > len(data):
                raise ValueError("Truncated ONG2 trailing L3 length")
            (ple_len,) = struct.unpack("<I", data[tail_off : tail_off + 4])
            if ple_len < 16 or tail_off + 4 + ple_len != len(data):
                raise ValueError("Invalid ONG2 trailing L3 overlay length")
            ple_bin = data[tail_off + 4 :]
            if not ple_bin.startswith(PLOVL01_MAGIC):
                raise ValueError("Invalid PLOVL01 magic in ONG2 trailing section")
        manifest_text = manifest_raw.decode("utf-8")
    else:
        manifest_text = data.decode("utf-8")

    manifest = strict_json_loads(manifest_text)
    if not isinstance(manifest, dict) or (
        manifest.get("schema") != "open-ngram-pack-v2" and manifest.get("schema_version") != 2
    ):
        raise ValueError("Invalid .ong manifest schema (expected open-ngram-pack-v2)")
    return manifest, ple_bin


def materialize_pack_sqlite_wal(
    manifest: dict[str, Any],
    db_path: str | Path,
) -> dict[str, Any]:
    """Materialize a pack's verified L2 ledger entries into a real SQLite WAL EngramStore."""
    out_db = Path(db_path)
    store = EngramStore(out_db)
    try:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        inserted = 0
        for row in manifest.get("ledger_entries", []):
            ns = str(row.get("namespace") or "default")
            ek = str(row["entity_key"])
            kind = str(row.get("kind") or "fact")
            val = str(row["canonical_value"])
            src = str(row.get("source_url") or "local://pack/manifest")
            if not (src.startswith("local://") or src.startswith("http://") or src.startswith("https://")):
                src = "local://pack/manifest"
            excerpt_sha = str(row.get("excerpt_sha256") or "")
            if not _HEX64_RE.fullmatch(excerpt_sha):
                excerpt_sha = hashlib.sha256(val.encode("utf-8")).hexdigest()
            aliases = list(row.get("aliases") or []) if kind != "var" else []
            lres = store.lookup(ek, namespace=ns, allow_ngram=False)
            expected_ver = lres.record.version if lres.record is not None else 0
            store.commit(
                entity_key=ek,
                canonical_value=val,
                value_type="str",
                source_url=src,
                fetched_utc=now_utc,
                volatility_class="static",
                excerpt_sha256=excerpt_sha,
                expected_version=expected_ver,
                namespace=ns,
                kind=kind,
                status="verified",
                aliases=aliases,
            )
            inserted += 1
        chain_res = store.verify_chain()
        chain_valid = bool(chain_res.get("valid", False))
        mode_row = store._conn.execute("PRAGMA journal_mode").fetchone()
        journal_mode = str(mode_row[0]).lower() if mode_row is not None else ""
        return {
            "db_path": str(out_db),
            "inserted": inserted,
            "chain_verified": chain_valid,
            "journal_mode": journal_mode,
        }
    finally:
        store.close()
