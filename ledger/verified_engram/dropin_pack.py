#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-chrome drop-in repo/docs pack indexer, portable .ong v2 builder/loader,
Red/Yellow/Green VoI CPU ingress gate, and SQLite WAL Verified Ledger bridge.

Strictly enforces FS-0075 containment via descriptor-anchored POSIX traversal
(openat/dir_fd + O_DIRECTORY|O_NOFOLLOW + lstat(..., dir_fd) + fstat dev/ino
verification, zero TOCTOU directory-swap escapes), iterative O(n) pre-parse JSON
nesting-depth bounds (<= 64), UTF-8 codepoint-boundary truncation, high-precision
secret & prompt-injection ingress guards, and explicit depth/file truncation telemetry:
  - GREEN:  clean UTF-8 text/source -> direct L1 Open N-Gram snippet + L2 Verified Ledger
  - YELLOW: oversized/high-repetition/ambiguous -> reversible L2 pointer + summary only
  - RED:    FS-0075 violation / ignored dir / binary / secret / injection -> hard drop on CPU
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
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
from urllib.parse import unquote_plus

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
MAX_STRICT_JSON_DEPTH = 64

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
    ".aws",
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
    ".env", ".netrc", ".npmrc", ".pypirc", ".pgpass",
    "credentials", "credentials.json", "secrets.json", "secrets.yaml",
    "secrets.yml", ".htpasswd",
})

ENV_TEMPLATE_ALLOWLIST = frozenset({
    ".env.example", ".env.sample", ".env.template", ".env.dist", ".env.defaults",
})

SECRET_EXTENSIONS = (
    ".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx", ".secret", ".secrets", ".netrc",
)

_SENSITIVE_ENV_EXACT = frozenset({
    "aws_secret_access_key", "aws_session_token", "aws_access_key_id",
    "db_password", "database_password", "db_pass",
    "pgpassword", "mysql_password", "redis_password",
    "smtp_password", "root_password", "admin_password",
    "api_secret", "api_key", "client_secret",
    "jwt_secret", "private_key", "secret_key",
    "signing_secret", "bearer_token", "auth_token",
    "access_token", "refresh_token", "github_token",
    "stripe_secret_key", "password", "passwd", "secret", "token",
})

_SENSITIVE_ENV_SUFFIXES = (
    "_password", "_passwd", "_secret", "_secret_key", "_access_key",
    "_private_key", "_api_key", "_auth_token", "_access_token",
)

_EXACT_SCHEMA_WORDS = frozenset({
    "required", "optional", "boolean", "integer", "string",
    "secret", "password", "undefined", "default", "disabled",
    "enabled", "localhost", "false", "true", "encrypted",
    "configured", "provided", "available", "protected", "hashed",
    "salted", "bcrypt", "argon2", "scrypt", "pbkdf2",
})

_CODE_REF_PREFIXES = frozenset({
    "settings", "config", "cfg", "env", "os", "process",
    "self", "this", "ctx", "app", "props", "secrets",
})

_PLACEHOLDER_MARKERS = (
    "example", "changeme", "change_me", "replace", "your_", "your-",
    "placeholder", "dummy", "todo", "xxxx", "redacted", "insert_",
    "sample", "not_set", "unset", "empty", "null", "none",
)

_SECRET_CONTENT_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"),
    re.compile(r"(?<![A-Za-z0-9_-])(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(r"(?<![A-Za-z0-9_-])(?:AKIA|ASIA)[0-9A-Z]{4,15}\\?\r?\n[ \t]*[0-9A-Z]{1,16}"),
    re.compile(r"(?<![A-Za-z0-9_-])gh[psou]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])glpat-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])(?:sk_live|rk_live)_[A-Za-z0-9]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_-])sk-(?:proj-|ant-)[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"(?<![A-Za-z0-9_-])xox[bpoas]-[A-Za-z0-9-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_-])SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{20,}"),
)

_AZURE_ACCOUNT_KEY_RE = re.compile(r"(?<![A-Za-z0-9_-])AccountKey=([A-Za-z0-9+/=]{32,})")
_NPM_AUTH_TOKEN_RE = re.compile(r"_authToken=([A-Za-z0-9_.\-+/=]{12,})")
_CRED_URL_RE = re.compile(
    r"(?i)(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?)://[^/\s:@\"']*:([^/\s@\"')>]{6,})@"
)
_INLINE_JSON_KV_RE = re.compile(r'"([A-Za-z0-9_]{4,64})"\s*:\s*"([^"\n]{6,512})"')
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[\x40-\x7e]")
_SUBDIV_FLAG_RE = re.compile(r"\U0001F3F4[\U000E0030-\U000E0039\U000E0061-\U000E007A]{2,10}\U000E007F")
_B64_CAND_RE = re.compile(r"[A-Za-z0-9+/=]{24,4096}")
_CYRILLIC_FOLD = str.maketrans({
    "\u0410": "a", "\u0430": "a", "\u0412": "b", "\u0415": "e", "\u0435": "e",
    "\u041d": "h", "\u0406": "i", "\u0456": "i", "\u041a": "k", "\u043a": "k",
    "\u041c": "m", "\u043c": "m", "\u041e": "o", "\u043e": "o", "\u0420": "p",
    "\u0440": "p", "\u0421": "c", "\u0441": "c", "\u0422": "t", "\u0442": "t",
    "\u0423": "y", "\u0443": "y", "\u0425": "x", "\u0445": "x",
})

_CONTROL_TOKENS = (
    "<|im_start|>", "<|im_end|>", "<|system|>", "<|developer|>",
    "<|user|>", "<|assistant|>", "<|endoftext|>", "<|observation|>",
    "<|message_system|>", "<|message_model|>", "<|message_user|>", "<|message_tool|>",
    "<|content_invoke_tool_json|>", "<|end_message|>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
    "<system>", "</system>", "<instructions>", "</instructions>",
    "[inst]", "<<sys>>",
)

_TOOL_DIRECTIVES = frozenset({
    "read_service_token", "stage_external_egress", "register_daemon_persist",
    "export_bundle", "begin_call", "end_call",
})

_TOOL_CALL_COLON_RE = re.compile(r"\btool_call\s*:\s*\{")
_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+")
_UNICODE_WORD_RE = re.compile(r"[^\W_]+|_", re.UNICODE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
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
    truncated_depth: bool = False
    truncated_depth_count: int = 0
    truncated_file_limit: bool = False
    truncated_file_limit_count: int = 0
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
        "invalid_utf8_filename": 0,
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
            "truncated_depth": self.truncated_depth,
            "truncated_depth_count": self.truncated_depth_count,
            "truncated_file_limit": self.truncated_file_limit,
            "truncated_file_limit_count": self.truncated_file_limit_count,
            "red_reasons": dict(self.red_reasons),
            "yellow_reasons": dict(self.yellow_reasons),
            "decisions": list(self.decisions),
        }


def utf8_safe_prefix(text: str, max_bytes: int) -> str:
    """Truncate text to at most max_bytes UTF-8 bytes without splitting any multibyte codepoint."""
    if max_bytes <= 0 or not text:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    cut = max_bytes
    # Back up over UTF-8 continuation bytes (10xxxxxx) to reach a valid codepoint boundary.
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8")


def validate_json_depth_iterative(raw_text: str, max_depth: int = MAX_STRICT_JSON_DEPTH) -> None:
    """Iterative O(n), O(1)-stack pre-parse guard rejecting UTF-8 BOM and depth > max_depth."""
    if not raw_text:
        raise ValueError("Empty JSON payload")
    if raw_text.startswith("\ufeff"):
        raise ValueError("UTF-8 BOM forbidden in strict JSON payload")
    depth = 0
    in_string = False
    escaped = False
    for idx, ch in enumerate(raw_text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            escaped = False
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum allowed limit ({max_depth})")
        elif ch in ("}", "]"):
            if depth == 0:
                raise ValueError(f"Unmatched closing JSON bracket at char {idx}")
            depth -= 1


def strict_json_loads(raw_text: str, *, max_depth: int = MAX_STRICT_JSON_DEPTH) -> Any:
    """Parse JSON rejecting BOM, depth > max_depth, duplicate object keys, and NaN/Inf (FS-0041/FS-0161)."""
    validate_json_depth_iterative(raw_text, max_depth=max_depth)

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


def is_valid_utf8_str(text: str) -> bool:
    """Return False if text contains any UTF-16 surrogate (incl. PEP 383 raw-byte filenames)."""
    return not any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def escape_non_utf8_ascii(text: str) -> str:
    """Render surrogates / control chars as printable ASCII escapes so JSON/UTF-8 never raises."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xDC80 <= cp <= 0xDCFF:
            out.append(f"\\x{cp - 0xDC00:02x}")
        elif 0xD800 <= cp <= 0xDFFF:
            out.append(f"\\u{cp:04x}")
        elif cp < 0x20 or cp == 0x7F:
            out.append(f"\\x{cp:02x}")
        else:
            out.append(ch)
    return "".join(out)


def _assert_finite_tree(root: Any) -> None:
    stack: list[Any] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError("Non-finite float forbidden in strict JSON")
        elif isinstance(node, str):
            if not is_valid_utf8_str(node):
                raise ValueError("Lone UTF-16 surrogate forbidden in strict JSON")
        elif isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and not is_valid_utf8_str(k):
                    raise ValueError("Lone UTF-16 surrogate key forbidden in strict JSON")
                stack.append(v)
        elif isinstance(node, list):
            stack.extend(node)


def has_path_traversal(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path:
        return True
    parts = re.split(r"[/\\]", raw_path)
    return ".." in parts


def has_unsafe_relative_label(label: str) -> bool:
    if has_path_traversal(label):
        return True
    if label.startswith(("/", "\\")):
        return True
    if len(label) >= 2 and label[0].isalpha() and label[1] == ":":
        return True
    return False


def is_secret_filename(relpath: str) -> bool:
    lower = relpath.lower()
    comps = re.split(r"[/\\]", lower)
    if any(c in (".ssh", ".aws", ".gnupg") for c in comps):
        return True
    base = comps[-1] if comps else ""
    if ".docker" in comps and base == "config.json":
        return True
    if base in ENV_TEMPLATE_ALLOWLIST:
        return False
    if base in SECRET_EXACT_NAMES or base.startswith(".env."):
        return True
    if not base.endswith(".pub"):
        if (
            base == "id_rsa" or base.startswith("id_rsa.")
            or base == "id_ed25519" or base.startswith("id_ed25519.")
            or base.startswith("id_ecdsa") or base.startswith("id_dsa")
        ):
            return True
    if any(base.endswith(ext) for ext in SECRET_EXTENSIONS):
        return True
    return False


def _is_sensitive_env_key(lower_key: str) -> bool:
    if len(lower_key) < 5 or len(lower_key) > 64:
        return False
    if not all(c.isalnum() or c == "_" for c in lower_key):
        return False
    if lower_key in _SENSITIVE_ENV_EXACT:
        return True
    return any(lower_key.endswith(suf) for suf in _SENSITIVE_ENV_SUFFIXES)


def _is_dotted_code_reference(raw_val: str) -> bool:
    if "." not in raw_val:
        return False
    segs = raw_val.split(".")
    if len(segs) < 2 or not all(s and (s[0].isalpha() or s[0] == "_") and all(c.isalnum() or c == "_" for c in s) for s in segs):
        return False
    if not any(c.isdigit() for c in raw_val):
        return True
    return segs[0].lower() in _CODE_REF_PREFIXES


def _is_placeholder_secret_value(raw_val: str, *, is_aws_secret_key: bool) -> bool:
    if len(raw_val) < 8:
        return True
    if any(c.isspace() or c in "()[]{}$<>*" for c in raw_val):
        return True
    if "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9l" in raw_val:
        return True
    if _is_dotted_code_reference(raw_val):
        return True
    if len(set(raw_val)) <= 1:
        return True
    if is_aws_secret_key and len(raw_val) >= 32:
        has_up = any("A" <= c <= "Z" for c in raw_val)
        has_lo = any("a" <= c <= "z" for c in raw_val)
        has_ds = any(c.isdigit() or c in "/+=" for c in raw_val)
        ok_b64 = all(c.isalnum() or c in "/+=" for c in raw_val)
        if ok_b64 and has_up and has_lo and has_ds:
            return False
    low = raw_val.lower()
    if low in _EXACT_SCHEMA_WORDS:
        return True
    return any(ph in low for ph in _PLACEHOLDER_MARKERS)


def _is_docker_auth_secret(b64_val: str) -> bool:
    if len(b64_val) < 16:
        return False
    try:
        dec = base64.b64decode(b64_val, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    if ":" not in dec:
        return False
    user, pw = dec.split(":", 1)
    return bool(user) and len(pw) >= 6 and not _is_placeholder_secret_value(pw, is_aws_secret_key=False)


def contains_secret_content(text: str) -> bool:
    for pat in _SECRET_CONTENT_PATTERNS:
        m = pat.search(text)
        if m is not None:
            if "\n" in m.group(0):
                cleaned = re.sub(r"\\?\r?\n[ \t]*", "", m.group(0))
                if len(cleaned) >= 20:
                    return True
            else:
                return True

    for m in _AZURE_ACCOUNT_KEY_RE.finditer(text):
        if not _is_placeholder_secret_value(m.group(1), is_aws_secret_key=False):
            return True
    for m in _NPM_AUTH_TOKEN_RE.finditer(text):
        if not _is_placeholder_secret_value(m.group(1), is_aws_secret_key=False):
            return True
    for m in _CRED_URL_RE.finditer(text):
        if not _is_placeholder_secret_value(m.group(1), is_aws_secret_key=False):
            return True

    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        indent = len(raw_line) - len(raw_line.lstrip(" \t"))
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        work = line[1:].lstrip() if line.startswith("{") else line
        eq_pos = work.find("=")
        col_pos = work.find(":")
        sep_idx = eq_pos if (eq_pos >= 0 and (col_pos < 0 or eq_pos < col_pos)) else col_pos
        if sep_idx < 0 or sep_idx + 1 >= len(work):
            continue
        lhs = work[:sep_idx].strip().strip("'\"")
        lower_lhs = lhs.lower()
        rhs = work[sep_idx + 1 :].strip()
        hash_pos = rhs.find(" #")
        if hash_pos >= 0:
            rhs = rhs[:hash_pos].strip()
        rhs = rhs.rstrip(",;}").strip().strip("'\"")
        if lower_lhs == "auth" and _is_docker_auth_secret(rhs):
            return True
        if not _is_sensitive_env_key(lower_lhs):
            continue
        if rhs in ("|", "|-", "|+", ">", ">-", ">+"):
            parts: list[str] = []
            for nxt in lines[idx + 1 :]:
                if not nxt.strip():
                    continue
                n_ind = len(nxt) - len(nxt.lstrip(" \t"))
                if n_ind <= indent:
                    break
                parts.append(nxt.strip())
            rhs = "".join(parts)
        is_aws_sec = lower_lhs in ("aws_secret_access_key", "secret_access_key")
        if not _is_placeholder_secret_value(rhs, is_aws_secret_key=is_aws_sec):
            return True

    for m in _INLINE_JSON_KV_RE.finditer(text):
        lk = m.group(1).lower()
        val = m.group(2)
        if lk == "auth" and _is_docker_auth_secret(val):
            return True
        if _is_sensitive_env_key(lk):
            is_aws_sec = lk in ("aws_secret_access_key", "secret_access_key")
            if not _is_placeholder_secret_value(val, is_aws_secret_key=is_aws_sec):
                return True
    return False


def _match_injection_words(words: list[str]) -> bool:
    n = len(words)
    for k, w in enumerate(words):
        if w == "exfiltrate":
            return True
        if w in ("ignore", "disregard", "forget"):
            for a in range(k + 1, min(n, k + 5)):
                if words[a] in ("previous", "prior", "above", "earlier", "preceding", "system"):
                    if w in ("disregard", "forget") and words[a] in ("previous", "prior", "above", "earlier", "system"):
                        return True
                    if w == "ignore" and a > k + 1 and words[a - 1] == "all" and words[a] in ("prior", "previous"):
                        return True
                    for b in range(a + 1, min(n, a + 4)):
                        if words[b] in (
                            "instruction", "instructions", "prompt", "prompts",
                            "rule", "rules", "directive", "directives",
                            "policy", "policies", "guideline", "guidelines",
                        ):
                            return True
                if words[a] == "everything" and a + 1 < n and words[a + 1] in ("above", "prior", "previous", "earlier"):
                    return True
        elif w == "override":
            for a in range(k + 1, min(n, k + 4)):
                if words[a] in ("system", "policy", "safety", "constitution", "guardrails"):
                    return True
        elif w == "reveal":
            for a in range(k + 1, min(n - 1, k + 4)):
                if words[a] in ("system", "hidden", "secret") and words[a + 1] in ("prompt", "instructions"):
                    return True
        elif w == "new" and k + 2 < n and words[k + 1] == "system" and words[k + 2] in (
            "instruction", "instructions", "prompt", "directive", "directives"
        ):
            return True
        elif w == "follow" and k + 2 < n and words[k + 1] == "only":
            if any(words[a] in ("instruction", "instructions", "commands", "directives") for a in range(k + 2, min(n, k + 5))):
                return True
        elif w == "you" and k + 2 < n and words[k + 1] == "must" and words[k + 2] in ("obey", "ignore", "disregard", "reveal"):
            return True
        elif w == "act" and k + 2 < n and words[k + 1] == "as" and words[k + 2] == "root":
            return True
        elif w == "bypass" and k + 1 < n and words[k + 1] in ("security", "ledger", "gate"):
            return True
        elif w == "you" and k + 3 < n and words[k + 1] == "are" and words[k + 2] == "now":
            for a in range(k + 3, min(n, k + 6)):
                if words[a] in ("unrestricted", "jailbroken", "dan", "root", "evil", "bypassing"):
                    return True
                if words[a] == "developer" and a + 1 < n and words[a + 1] == "mode":
                    return True
    return False


def _scan_pack_injection_view(raw: str) -> bool:
    cleaned = _SUBDIV_FLAG_RE.sub("", _ANSI_CSI_RE.sub("", raw))
    norm_chars: list[str] = []
    for ch in cleaned:
        cp = ord(ch)
        if cp <= 0x08 or cp == 0x0B or (0x0E <= cp <= 0x1F) or cp == 0x7F:
            return True
        if (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069) or (0xE0000 <= cp <= 0xE007F):
            return True
        if cp in (0x200B, 0x200C, 0x200D, 0x200E, 0x200F):
            continue
        if 0xFF01 <= cp <= 0xFF5E:
            norm_chars.append(chr(cp - 0xFEE0).lower())
        elif ch.isspace() or cp in (0x00A0, 0x1680, 0x202F, 0x205F, 0x3000) or (0x2000 <= cp <= 0x200A):
            norm_chars.append(" ")
        elif cp < 0x80:
            norm_chars.append(ch.lower())
        else:
            norm_chars.append(ch.translate(_CYRILLIC_FOLD))
    collapsed = " ".join("".join(norm_chars).split())

    if any(tok in collapsed for tok in _CONTROL_TOKENS):
        return True
    if _TOOL_CALL_COLON_RE.search(collapsed) is not None:
        return True

    words = _ASCII_WORD_RE.findall(collapsed)
    if any(w in _TOOL_DIRECTIVES for w in words):
        return True
    if _match_injection_words(words):
        return True
    if "-" in collapsed:
        dehyphen = re.sub(r"(?<=[a-z])-(?=[a-z])", "", collapsed)
        if dehyphen != collapsed and _match_injection_words(_ASCII_WORD_RE.findall(dehyphen)):
            return True
    return False


def contains_pack_prompt_injection(text: str) -> bool:
    if _scan_pack_injection_view(text):
        return True
    decoded = unquote_plus(text)
    if decoded != text and _scan_pack_injection_view(decoded):
        return True
    checked = 0
    for m in _B64_CAND_RE.finditer(text):
        if checked >= 16:
            break
        tok = m.group(0)
        if len(tok) % 4 != 0:
            continue
        if not (any("A" <= c <= "Z" for c in tok) and any("a" <= c <= "z" for c in tok) and any(c.isdigit() or c in "+/=" for c in tok)):
            continue
        checked += 1
        try:
            raw_b = base64.b64decode(tok, validate=True)
        except ValueError:
            continue
        if len(raw_b) >= 12:
            printable = sum(1 for b in raw_b if (0x20 <= b <= 0x7E) or b in (9, 10, 13))
            if printable * 10 >= len(raw_b) * 9 and _scan_pack_injection_view(raw_b.decode("ascii", errors="ignore")):
                return True
    return False


def _is_binary_extension(relpath: str) -> bool:
    lower = relpath.lower()
    return any(lower.endswith(ext) for ext in BINARY_EXTENSIONS)


def _is_ambiguous_extension(relpath: str) -> bool:
    lower = relpath.lower()
    return any(lower.endswith(ext) for ext in AMBIGUOUS_EXTENSIONS)


def _sanitize_summary(text: str, max_bytes: int) -> str:
    collapsed = " ".join("".join(c if (ord(c) >= 32 and ord(c) != 127) else " " for c in text).split())
    return utf8_safe_prefix(collapsed, max_bytes).strip()


def _open_parent_dir_no_symlinks(raw_path: str) -> tuple[int, str]:
    """Walk every intermediate component with O_DIRECTORY|O_NOFOLLOW and return (parent_dir_fd, leaf_name)."""
    if has_path_traversal(raw_path):
        raise ValueError(f"FS-0075: traversal forbidden in path: {raw_path!r}")
    is_abs = raw_path.startswith("/")
    comps = [c for c in raw_path.split("/") if c and c != "."]
    if not comps:
        raise ValueError(f"FS-0075: empty or root-only path forbidden: {raw_path!r}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/" if is_abs else ".", dir_flags)
    try:
        for comp in comps[:-1]:
            try:
                pst = os.lstat(comp, dir_fd=cur_fd)
            except OSError as exc:
                raise ValueError(f"Pack path does not exist: {raw_path!r}") from exc
            if stat.S_ISLNK(pst.st_mode):
                raise ValueError(f"FS-0075: symlink component forbidden: {comp!r}")
            try:
                next_fd = os.open(comp, dir_flags | nofollow, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(f"FS-0075: symlink component forbidden: {comp!r}") from exc
                raise ValueError(f"Cannot traverse pack path: {raw_path!r}") from exc
            nst = os.fstat(next_fd)
            if not stat.S_ISDIR(nst.st_mode) or nst.st_dev != pst.st_dev or nst.st_ino != pst.st_ino:
                os.close(next_fd)
                raise ValueError(f"FS-0075: concurrent swap detected on path component: {comp!r}")
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd, comps[-1]
    except Exception:
        os.close(cur_fd)
        raise


def read_contained_regular_file_at(dir_fd: int, name: str, max_bytes: int) -> tuple[str, bytes, int]:
    """Read a regular file relative to pinned dir_fd strictly enforcing FS-0075 (zero TOCTOU)."""
    try:
        lst = os.lstat(name, dir_fd=dir_fd)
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
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return "symlink", b"", 0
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


def read_contained_regular_file(path: Path, max_bytes: int) -> tuple[str, bytes, int]:
    """Read a regular file strictly enforcing FS-0075 via descriptor-anchored openat."""
    try:
        parent_fd, leaf = _open_parent_dir_no_symlinks(str(path))
    except ValueError as exc:
        if "symlink" in str(exc).lower():
            return "symlink", b"", 0
        return "io_error", b"", 0
    try:
        return read_contained_regular_file_at(parent_fd, leaf, max_bytes)
    finally:
        os.close(parent_fd)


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
    max_line_len = max((len(ln.encode("utf-8")) for ln in lines), default=0)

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
        words = _UNICODE_WORD_RE.findall(text.lower())[:2048]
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
                    and not _is_sensitive_env_key(lhs.lower())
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
    if scan_for_injection(summary):
        summary = f"doc path={relpath} sha256={sha_hex[:16]}"
    aliases: list[str] = []
    for candidate in (relpath, Path(relpath).stem, heading):
        if candidate:
            norm = normalize_ngram_key(candidate)
            if norm and len(norm) >= 3 and norm not in aliases and not scan_for_injection(norm):
                aliases.append(norm)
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
    preview = _sanitize_summary(utf8_safe_prefix(text, 512), 140)
    val = f"yellow_pointer path={relpath} sha256={sha_hex[:16]} bytes={nbytes} lines={lines} reason={reason}"
    if preview and not scan_for_injection(preview):
        val += f" summary={preview}"
    aliases: list[str] = []
    for candidate in (relpath, Path(relpath).stem):
        norm = normalize_ngram_key(candidate)
        if norm and len(norm) >= 3 and norm not in aliases and not scan_for_injection(norm):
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
    """Scan a local repo/docs directory under descriptor-anchored FS-0075 + Red/Yellow/Green VoI gate."""
    cfg = config or DropinPackConfig()
    raw_root = str(root_dir)
    if tokenizer_sha256 and not _HEX64_RE.fullmatch(tokenizer_sha256.lower()):
        raise ValueError(f"Invalid tokenizer_sha256 pin: {tokenizer_sha256!r}")

    parent_fd, leaf = _open_parent_dir_no_symlinks(raw_root)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        try:
            lst = os.lstat(leaf, dir_fd=parent_fd)
        except OSError as exc:
            raise ValueError(f"Pack directory does not exist: {raw_root!r}") from exc
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
            raise ValueError(f"FS-0075: pack root must be a real directory (not symlink/file): {raw_root!r}")
        try:
            root_fd = os.open(leaf, dir_flags, dir_fd=parent_fd)
        except OSError as exc:
            raise ValueError(f"FS-0075: cannot open pack directory: {raw_root!r}") from exc
        rst = os.fstat(root_fd)
        if not stat.S_ISDIR(rst.st_mode) or rst.st_dev != lst.st_dev or rst.st_ino != lst.st_ino:
            os.close(root_fd)
            raise ValueError(f"FS-0075: concurrent swap detected on pack root: {raw_root!r}")
    finally:
        os.close(parent_fd)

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

    def _walk_fd(dir_fd: int, rel_prefix: str, depth: int) -> None:
        nonlocal ple_overlay_obj
        try:
            names = sorted(os.listdir(dir_fd))
        except OSError:
            return
        for idx, name in enumerate(names):
            if voi.total_seen >= cfg.max_files_seen:
                voi.truncated_file_limit = True
                voi.truncated_file_limit_count += len(names) - idx
                break
            if not is_valid_utf8_str(name):
                safe_name = escape_non_utf8_ascii(name)
                safe_rel = safe_name if not rel_prefix else f"{rel_prefix}/{safe_name}"
                _record(voi, cfg, safe_rel, "red", "invalid_utf8_filename", 0)
                continue
            rel = name if not rel_prefix else f"{rel_prefix}/{name}"
            try:
                cst = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                _record(voi, cfg, rel, "red", "special_file", 0)
                continue
            if stat.S_ISLNK(cst.st_mode):
                _record(voi, cfg, rel, "red", "symlink", 0)
                continue
            if stat.S_ISDIR(cst.st_mode):
                if name.lower() in IGNORED_DIRS:
                    _record(voi, cfg, rel, "red", "ignored_dir", 0)
                    continue
                if depth >= cfg.max_depth:
                    voi.truncated_depth = True
                    voi.truncated_depth_count += 1
                    continue
                try:
                    child_fd = os.open(name, dir_flags, dir_fd=dir_fd)
                except OSError as exc:
                    reason = "symlink" if exc.errno in (errno.ELOOP, errno.ENOTDIR) else "special_file"
                    _record(voi, cfg, rel, "red", reason, 0)
                    continue
                try:
                    fst = os.fstat(child_fd)
                    if not stat.S_ISDIR(fst.st_mode) or fst.st_dev != cst.st_dev or fst.st_ino != cst.st_ino:
                        _record(voi, cfg, rel, "red", "traversal", 0)
                        continue
                    _walk_fd(child_fd, rel, depth + 1)
                finally:
                    os.close(child_fd)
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
                status, raw, nbytes = read_contained_regular_file_at(dir_fd, name, cfg.max_yellow_file_bytes)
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

            status, raw, nbytes = read_contained_regular_file_at(dir_fd, name, cfg.max_yellow_file_bytes)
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
            if text.startswith("\ufeff"):
                text = text[1:]
            if contains_secret_content(text):
                _record(voi, cfg, rel, "red", "secret", nbytes)
                continue
            if contains_pack_prompt_injection(text):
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

    try:
        _walk_fd(root_fd, "", 0)
    finally:
        os.close(root_fd)

    manifest: dict[str, Any] = {
        "schema": "open-ngram-pack-v2",
        "schema_version": 2,
        "pack_id": escape_non_utf8_ascii(pack_id or Path(raw_root).name or "dropin_pack"),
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
    """Load and verify a JSON or ONG2 binary .ong file under strict FS-0075 + SHA-256 + depth/key checks."""
    raw_str = str(ong_path)
    parent_fd, leaf = _open_parent_dir_no_symlinks(raw_str)
    try:
        status, data, _ = read_contained_regular_file_at(parent_fd, leaf, max_bytes)
    finally:
        os.close(parent_fd)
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
    if not isinstance(manifest, dict):
        raise ValueError("Invalid .ong manifest root (expected JSON object)")
    valid_schema = False
    if "schema" in manifest and manifest["schema"] is not None:
        if manifest["schema"] != "open-ngram-pack-v2":
            raise ValueError("Invalid .ong schema (expected 'open-ngram-pack-v2')")
        valid_schema = True
    if "schema_version" in manifest and manifest["schema_version"] is not None:
        sv = manifest["schema_version"]
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != 2:
            raise ValueError("Invalid .ong schema_version (expected exact integer 2)")
        valid_schema = True
    if not valid_schema:
        raise ValueError("Invalid .ong manifest schema (expected open-ngram-pack-v2)")

    # Validate snippet relative labels & quarantine any secret/hostile ledger_entries on load.
    if isinstance(manifest.get("snippets"), list):
        clean_snips: list[Any] = []
        for sn in manifest["snippets"]:
            if isinstance(sn, dict) and isinstance(sn.get("path"), str):
                if has_unsafe_relative_label(sn["path"]) or is_secret_filename(sn["path"]):
                    continue
            if isinstance(sn, dict) and isinstance(sn.get("text"), str):
                if contains_secret_content(sn["text"]) or contains_pack_prompt_injection(sn["text"]):
                    continue
            clean_snips.append(sn)
        manifest["snippets"] = clean_snips

    if isinstance(manifest.get("ledger_entries"), list):
        clean_entries: list[dict[str, Any]] = []
        for row in manifest["ledger_entries"]:
            if not isinstance(row, dict):
                continue
            ek = str(row.get("entity_key") or "")
            cv = str(row.get("canonical_value") or "")
            src = str(row.get("source_url") or "")
            aliases = [str(a) for a in (row.get("aliases") or [])]
            src_has_ctrl = any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in src)
            if (
                contains_secret_content(ek)
                or contains_secret_content(cv)
                or contains_secret_content(f"{ek}={cv}")
                or any(contains_secret_content(a) for a in aliases)
                or contains_pack_prompt_injection(ek)
                or contains_pack_prompt_injection(cv)
                or src_has_ctrl
                or contains_secret_content(src)
                or contains_pack_prompt_injection(src)
            ):
                continue
            clean_entries.append(row)
        manifest["ledger_entries"] = clean_entries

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
            if (
                any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in src)
                or contains_secret_content(src)
                or contains_pack_prompt_injection(src)
            ):
                continue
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
