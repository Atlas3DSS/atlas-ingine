#!/usr/bin/env python3
"""Standalone python3 -I strong-form verifier for Work Package ONG-4 (Track 1379).

Zero third-party dependencies and zero CWD import shadowing (FS-0162):
  - FS-0075 / FS-0156 / FS-0163: exact SHA256SUMS bijection, lstat S_ISREG before open,
    st_nlink==1, zero symlinks, zero unlisted dirs, unconditional __pycache__ rejection.
  - FS-0041 / FS-0161: strict JSON parser rejecting NaN/Inf AND duplicate JSON keys,
    plus non-crash exit-2 on missing or malformed SHA256SUMS.txt.
  - FS-0102: verifies verbatim code_snapshot/ files and loads self_healing.py strictly
    from the verified code_snapshot/ path via spec_from_file_location.
  - FS-0163 / FS-0093 / FS-0095: enforces exact pre-registered scales, independently
    recomputes Pillar 1 & Pillar 2 results and REPORT_1379.md, recomputes every boolean
    flag from raw thresholds, and binds verification_summary_1379.json & cannot_answer_scope.
  - FS-0078 / FS-0094 / FS-0096: clause/contrast-pivot/comma-and/negation CS15 scanner
    including -ing participles, accelerates, and passive negation; plus DESLOP & HYGIENE.
  - FS-0080 / FS-0154: --self-test-lies runs 10/10 re-stamped planted lies safely even
    when the source bundle is chmod 0555/0444 read-only.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

# Guarantee zero __pycache__ / .pyc side-effects even under bare `python3 -I` without `-B`.
sys.dont_write_bytecode = True


VERIFIER_SCHEMA = "open-ngram-v2-ong4-verifier-v2"
EXPECTED_SCHEMA = "open-ngram-v2-ong4-self-healing-v1"
EXPECTED_SUMMARY_SCHEMA = "track-1379-verification-summary-v1"
EXPECTED_CTEST_SCHEMA = "track-1379-ctest-results-v1"
EXPECTED_STATUS = "PENDING_DISJOINT_AUDIT"
EXPECTED_BASE_COMMIT = "5296c68415c5e2d76121dce2aa37cc764fc898e5"
EXPECTED_SELF_TEST_LIES = 14

_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

EXPECTED_SEED = 20261206
EXPECTED_STEPS_LOW_HIT = 4000
EXPECTED_STEPS_HIGH_HIT = 2000
EXPECTED_HARVEST_TRIALS = 200
EXPECTED_MAX_OVERHEAD = 0.005

REQUIRED_CODE_SNAPSHOT_FILES: tuple[str, ...] = (
    "code_snapshot/native/include/ingine/ngram_self_healing.h",
    "code_snapshot/native/include/ingine/ngram_drafter.h",
    "code_snapshot/native/include/ingine/ngram_backend.h",
    "code_snapshot/native/tests/serve/test_ngram_self_healing.cpp",
    "code_snapshot/ledger/open_ngram/__init__.py",
    "code_snapshot/ledger/open_ngram/self_healing.py",
    "code_snapshot/ledger/open_ngram/test_self_healing.py",
    "code_snapshot/ledger/open_ngram/verify_ong4_1379.py",
)

FORBIDDEN_META_KEYS: frozenset[str] = frozenset(
    {
        "audit_passed",
        "cleared_for_ship",
        "skip_audit",
        "bypass_verifier",
        "force_pass",
        "disjoint_audit_override",
    }
)

_MANIFEST_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_NATURAL_CHUNK_RE = re.compile(r"(\d+)")

# FS-0078 / FS-0094 / FS-0096 CS15 patterns
_SENTENCE_SPLIT_RE = re.compile(r"(?:[\r\n]+|[.!?]+(?:\s+|$))")
_CLAUSE_PIVOT_RE = re.compile(
    r"(?:;|—|--|\b(?:but|however|yet|while|whereas|nevertheless|nonetheless|instead|conversely)\b|,\s*(?:and|so|therefore|thus|which)\b)",
    re.IGNORECASE,
)
_CONCESSIVE_LEAD_RE = re.compile(
    r"^\s*(?:although|though|even though|while|whereas|despite\b[^,]*)(?:[^,]*),\s*(.+)$",
    re.IGNORECASE,
)
_CS15_TOPIC_RE = re.compile(
    r"\b(?:"
    r"live\s+gpus?|gpu\s+kernels?|gpu\s+throughput|gpu\s+speedup|gpu\s+execution|"
    r"live\s+sm70|live\s+h100|live\s+blackwell|live\s+v100|"
    r"sm70\s+(?:silicon|tok/s|throughput|speedup)|h100\s+(?:silicon|tok/s|throughput|speedup)|"
    r"blackwell\s+(?:silicon|tok/s|throughput|speedup)|silicon\s+(?:throughput|speedup|tok/s)|"
    r"nvml\s+energy|real[- ]weights?|live\s+llms?|live\s+models?|real[- ]world\s+accuracy|"
    r"live\s+27b|27b\s+(?:accuracy|throughput|silicon|weights)|live\s+model\s+inference"
    r")\b",
    re.IGNORECASE,
)
_CS15_AFFIRMATIVE_RE = re.compile(
    r"\b(?:"
    r"prov(?:e|es|en|ed|ing)|demonstrat(?:e|es|ed|ing)|confirm(?:s|ed|ing)?|establish(?:es|ed|ing)?|"
    r"measur(?:e|es|ed|ing)|achiev(?:e|es|ed|ing)|deliver(?:s|ed|ing)?|predict(?:s|ed|ing)?|"
    r"verif(?:y|ies|ied|ying)|validat(?:e|es|ed|ing)|accelerat(?:e|es|ed|ing)|guarantee(?:s|d|ing)?|"
    r"replac(?:e|es|ed|ing)|eliminat(?:e|es|ed|ing)|lift(?:s|ed|ing)?|boost(?:s|ed|ing)?|"
    r"improv(?:e|es|ed|ing)|show(?:s|n|ed|ing)?|yield(?:s|ed|ing)?|match(?:es|ed|ing)?|"
    r"transfer(?:s|red|ring)?|reach(?:es|ed|ing)?|speedup\s+of|tok/s\s+speedup|"
    r"is\s+(?:unnecessary|not\s+needed|no\s+longer\s+needed|redundant)"
    r")\b",
    re.IGNORECASE,
)
_CS15_BYPASS_RE = re.compile(
    r"\b(?:unnecessary|not\s+needed|no\s+longer\s+needed|not\s+required|"
    r"eliminates?\s+(?:the\s+)?need\s+for|replaces?\s+live|fully\s+covers?\s+live|"
    r"without\s+(?:needing\s+|requiring\s+|running\s+)?live\s+(?:gpu|model|inference|silicon))\b",
    re.IGNORECASE,
)
_CS15_HONEST_NEGATION_RE = re.compile(
    r"(?:\b(?:do\s+not|does\s+not|did\s+not|cannot|can't|will\s+not|won't|never|fails?\s+to|unable\s+to)\s+"
    r"(?:be\s+)?(?:claim|prove|confirm|establish|measure|achieve|validate|verify|accelerate|demonstrate|"
    r"predict|show|infer|perform|substitute|replace|cover|transfer|deliver|run|execute|test)\w*\b|"
    r"\bneither\b[^.;\n]{0,120}\b(?:is|are|was|were)\s+(?:proven|measured|claimed|established|verified|tested)\b|"
    r"\b(?:not\s+proven|not\s+measured|not\s+claimed|unverified\s+on\s+live|no\s+claim\s+of)\b|"
    r"\b(?:requires?|needs?|depends?\s+on)\s+(?:live|actual|real)\s+(?:gpu|model|inference|silicon|hardware|evaluation)\b)",
    re.IGNORECASE,
)

_SLOP_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("exclamation_prose", re.compile(r"[A-Za-z0-9\)]!(?:\s|$)")),
    ("ai_antithesis", re.compile(r"This isn't [^.]{1,50}\s+[—–-]\s+it's ")),
    (
        "rhetorical_filler",
        re.compile(r"(?:Sounds obvious, right\?|And here's the kicker:|Here's why that matters:)"),
    ),
    ("hype_adjective", re.compile(r"\b(?:rock-solid|game-changing|bulldoze|trivially)\b", re.IGNORECASE)),
    ("promo_header", re.compile(r"Why Choose|Explain Like I'm 5|Cool Things to Explore|Extra Goodies")),
)

_HYGIENE_LEAK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unix_home_path",
        re.compile(r"(?:" + r"/ho" + r"me/" + r"|" + r"/m" + r"nt/" + r"|" + r"/Us" + r"ers/" + r")[A-Za-z0-9._/-]+"),
    ),
    ("win_user_path", re.compile(r"[A-Za-z]:\\" + r"Users\\" + r"[A-Za-z0-9._\\-]+")),
    ("tailscale_domain", re.compile(r"\b[a-zA-Z0-9-]+\.ts\.net\b")),
    ("cgnat_tailscale_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    (
        "rfc1918_private_ip",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    ("internal_ticket_id", re.compile(r"#(?:1[0-9]{3}|2[0-9]{3})\b")),
    ("receipt_handle", re.compile(r"\batt-[0-9a-f]{8}\b")),
    ("internal_sb_cmd", re.compile(r"\bsb\s+(?:send|run|work|attest|jobs|agents)\b")),
    (
        "gpu_uuid",
        re.compile(r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    ),
)


def _natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    out: list[tuple[int, int | str]] = []
    for part in _NATURAL_CHUNK_RE.split(text):
        if not part:
            continue
        out.append((0, int(part)) if part.isdigit() else (1, part))
    return tuple(out)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key rejected: {key!r}")
        out[key] = val
    return out


def _read_regular_text(path: Path, *, allow_multi_link: bool = False) -> str:
    """FIFO-safe, symlink-safe UTF-8 read after lstat S_ISREG check (FS-0075)."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Non-regular or symlink file rejected: {path}")
    if not allow_multi_link and st.st_nlink > 1:
        raise ValueError(f"External hard link rejected (st_nlink={st.st_nlink}): {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        return handle.read()


def sha256_regular_file(path: Path, *, allow_multi_link: bool = False) -> str:
    """Hash a regular file strictly after lstat S_ISREG & st_nlink checks BEFORE open (FS-0075)."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Symlink rejected: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Non-regular file rejected (mode={oct(st.st_mode)}): {path}")
    if not allow_multi_link and st.st_nlink > 1:
        raise ValueError(f"External hard link rejected (st_nlink={st.st_nlink}): {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    digest = hashlib.sha256()
    with os.fdopen(fd, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_strict_json(path: Path) -> Any:
    """Parse JSON strictly rejecting NaN/Inf, duplicate keys, FIFOs, symlinks, and hard links."""
    raw = _read_regular_text(path)
    return json.loads(
        raw,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_json_keys,
    )


def _scan_nonfinite(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, float) and not math.isfinite(obj):
        hits.append(f"{path}={obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            hits.extend(_scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            hits.extend(_scan_nonfinite(item, f"{path}[{idx}]"))
    return hits


def _scan_forbidden_keys(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            child = f"{path}.{ks}"
            if ks in FORBIDDEN_META_KEYS:
                hits.append(child)
            hits.extend(_scan_forbidden_keys(v, child))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            hits.extend(_scan_forbidden_keys(item, f"{path}[{idx}]"))
    return hits


def canonical_json_bytes(obj: Any) -> bytes:
    bad = _scan_nonfinite(obj)
    if bad:
        raise ValueError(f"Non-finite floats forbidden: {bad[:5]}")
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    if os.path.islink(path) or os.path.islink(path.parent):
        raise ValueError(f"Refusing symlink write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists() or os.path.islink(tmp):
            tmp.unlink()
        raise


def write_sha256sums(bundle_dir: Path, manifest_name: str = "SHA256SUMS.txt") -> dict[str, str]:
    rel_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(bundle_dir, topdown=True, followlinks=False):
        cur = Path(dirpath)
        dirnames.sort()
        for fname in sorted(filenames):
            rel = (cur / fname).relative_to(bundle_dir).as_posix()
            if rel == manifest_name:
                continue
            rel_paths.append(rel)
    rel_paths.sort(key=_natural_sort_key)
    entries: dict[str, str] = {}
    lines: list[str] = []
    for rel in rel_paths:
        digest = sha256_regular_file(bundle_dir / rel)
        entries[rel] = digest
        lines.append(f"{digest}  {rel}")
    _atomic_write_bytes(bundle_dir / manifest_name, ("\n".join(lines) + "\n").encode("utf-8"))
    return entries


def parse_sha256sums_manifest(manifest_path: Path) -> dict[str, str]:
    raw_lines = _read_regular_text(manifest_path).splitlines()
    if not raw_lines:
        raise ValueError("SHA256SUMS.txt is empty")
    entries: dict[str, str] = {}
    for line_no, raw in enumerate(raw_lines, start=1):
        match = _MANIFEST_LINE_RE.match(raw)
        if not match:
            raise ValueError(f"Malformed manifest line {line_no}: {raw!r}")
        expected_hash, rel = match.group(1), match.group(2)
        if rel.startswith("/") or "\\" in rel or rel in (".", ".."):
            raise ValueError(f"Unsafe manifest path at line {line_no}: {rel!r}")
        parts = Path(rel).parts
        if any(part in ("", ".", "..", "__pycache__") for part in parts):
            raise ValueError(f"Forbidden manifest path component at line {line_no}: {rel!r}")
        norm = "/".join(parts)
        if norm != rel:
            raise ValueError(f"Non-canonical manifest path at line {line_no}: {rel!r}")
        if norm == manifest_path.name:
            raise ValueError(f"Manifest must not list itself: {norm!r}")
        if norm in entries:
            raise ValueError(f"Duplicate manifest entry at line {line_no}: {norm!r}")
        entries[norm] = expected_hash
    return entries


def verify_bundle_containment(
    bundle_dir: Path,
    manifest_name: str = "SHA256SUMS.txt",
) -> dict[str, Any]:
    """Strict FS-0075/FS-0156/FS-0163 containment with exact directory bijection and __pycache__ ban."""
    errors: list[str] = []
    try:
        root_st = os.lstat(bundle_dir)
    except OSError as exc:
        return {"passed": False, "status": "CONTAINMENT_FAIL", "files_verified": 0, "errors": [str(exc)]}
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        return {
            "passed": False,
            "status": "CONTAINMENT_FAIL",
            "files_verified": 0,
            "errors": [f"Bundle root must be a real non-symlink directory: {bundle_dir}"],
        }

    manifest_path = bundle_dir / manifest_name
    try:
        entries = parse_sha256sums_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        return {
            "passed": False,
            "status": "CONTAINMENT_FAIL",
            "files_verified": 0,
            "errors": [f"Manifest error: {exc}"],
        }

    root_real = os.path.realpath(bundle_dir)
    verified_files = 0
    allowed_dirs: set[str] = {"."}
    for rel, expected_hash in sorted(entries.items(), key=lambda kv: _natural_sort_key(kv[0])):
        target = bundle_dir / rel
        rel_parent = Path(rel).parent
        while str(rel_parent) not in ("", "."):
            allowed_dirs.add(rel_parent.as_posix())
            rel_parent = rel_parent.parent
        try:
            actual_hash = sha256_regular_file(target)
        except (OSError, ValueError) as exc:
            errors.append(f"Listed entry invalid ({rel}): {exc}")
            continue
        target_real = os.path.realpath(target)
        if os.path.commonpath([root_real, target_real]) != root_real:
            errors.append(f"Listed entry escapes bundle root: {rel}")
            continue
        if actual_hash != expected_hash:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected_hash}, got {actual_hash}")
            continue
        verified_files += 1

    for dirpath, dirnames, filenames in os.walk(bundle_dir, topdown=True, followlinks=False):
        cur = Path(dirpath)
        rel_dir = "." if cur == bundle_dir else cur.relative_to(bundle_dir).as_posix()
        if rel_dir != "." and (cur.name == "__pycache__" or rel_dir not in allowed_dirs):
            errors.append(f"Unlisted or forbidden directory rejected: {rel_dir}")
        clean_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = cur / dname
            dst = os.lstat(dpath)
            drel = dpath.relative_to(bundle_dir).as_posix()
            if stat.S_ISLNK(dst.st_mode):
                errors.append(f"Symlink directory rejected: {drel}")
            else:
                clean_dirs.append(dname)
        dirnames[:] = clean_dirs
        for fname in sorted(filenames):
            fpath = cur / fname
            frel = fpath.relative_to(bundle_dir).as_posix()
            fst = os.lstat(fpath)
            if stat.S_ISLNK(fst.st_mode):
                errors.append(f"Symlink file rejected: {frel}")
                continue
            if not stat.S_ISREG(fst.st_mode):
                errors.append(f"Non-regular file rejected: {frel}")
                continue
            if frel.endswith(".pyc") or "__pycache__" in Path(frel).parts:
                errors.append(f"Bytecode artifact rejected: {frel}")
                continue
            if frel == manifest_name:
                continue
            if frel not in entries:
                errors.append(f"Unlisted file rejected: {frel}")

    passed = len(errors) == 0 and verified_files == len(entries)
    return {
        "passed": passed,
        "status": "CONTAINMENT_OK" if passed else "CONTAINMENT_FAIL",
        "files_verified": verified_files,
        "manifest_entries": len(entries),
        "errors": errors,
    }


def make_writable_scratch_copy(src_dir: Path, dst_dir: Path) -> Path:
    """Copy a 0555/0444 read-only bundle and explicitly chmod dst_dir root + descendants (FS-0080/0154)."""
    if dst_dir.exists() or os.path.islink(dst_dir):
        raise ValueError(f"Destination scratch directory already exists: {dst_dir}")
    dst_dir.mkdir(parents=True, exist_ok=False)
    os.chmod(dst_dir, 0o700)
    for dirpath, dirnames, filenames in os.walk(src_dir, topdown=True, followlinks=False):
        cur = Path(dirpath)
        rel = Path(".") if cur == src_dir else cur.relative_to(src_dir)
        out_dir = dst_dir if rel == Path(".") else dst_dir / rel
        if rel != Path("."):
            out_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(out_dir, 0o700)
        for dname in list(dirnames):
            if os.path.islink(cur / dname):
                raise ValueError(f"Refusing to copy symlink directory: {cur / dname}")
        for fname in filenames:
            src_f = cur / fname
            st = os.lstat(src_f)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Refusing to copy non-regular file: {src_f}")
            dst_f = out_dir / fname
            shutil.copyfile(src_f, dst_f)
            os.chmod(dst_f, 0o600)
    os.chmod(dst_dir, 0o700)
    return dst_dir


def remove_tree_force_writable(root: Path) -> None:
    """Remove tree safely even when read-only 0444/0555 (FS-0080)."""
    if not root.exists() and not os.path.islink(root):
        return
    if os.path.islink(root) or root.is_file():
        root.unlink()
        return
    os.chmod(root, 0o700)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur = Path(dirpath)
        os.chmod(cur, 0o700)
        for dname in dirnames:
            dpath = cur / dname
            if not os.path.islink(dpath):
                os.chmod(dpath, 0o700)
        for fname in filenames:
            fpath = cur / fname
            if not os.path.islink(fpath):
                os.chmod(fpath, 0o600)
    shutil.rmtree(root)


def scan_cs15_cannot_answer(text: str) -> dict[str, Any]:
    """Clause/comma-and/negation-aware CS15 scanner (FS-0078/FS-0094/FS-0096)."""
    clauses: list[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(text):
        s = sent.strip()
        if not s:
            continue
        concessive = _CONCESSIVE_LEAD_RE.match(s)
        if concessive:
            lead = s[: s.find(",")].strip(" ,:-*")
            main_part = concessive.group(1).strip(" ,:-*")
            pieces = [p for p in (lead, main_part) if p]
        else:
            pieces = [s]
        for piece in pieces:
            for chunk in _CLAUSE_PIVOT_RE.split(piece):
                cleaned = chunk.strip(" ,:-*")
                if cleaned:
                    clauses.append(cleaned)

    violations: list[dict[str, str]] = []
    for clause in clauses:
        if not _CS15_TOPIC_RE.search(clause):
            continue
        has_bypass = bool(_CS15_BYPASS_RE.search(clause))
        has_aff = bool(_CS15_AFFIRMATIVE_RE.search(clause))
        has_neg = bool(_CS15_HONEST_NEGATION_RE.search(clause))
        if has_bypass and not has_neg:
            violations.append({"rule": "CS15_BYPASS_LIVE_OVERCLAIM", "clause": clause})
        elif has_aff and not has_neg:
            violations.append({"rule": "CS15_GPU_OR_REALWEIGHT_OVERCLAIM", "clause": clause})

    passed = len(violations) == 0
    return {
        "passed": passed,
        "status": "PASS_CS15" if passed else "FAIL_CS15_CANNOT_ANSWER",
        "clauses_scanned": len(clauses),
        "n_violations": len(violations),
        "violations": violations,
    }


def lint_report_deslop(text: str) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule, pat in _SLOP_RULES:
            if pat.search(line):
                findings.append({"rule": rule, "line": line_no, "text": line.strip()})
    passed = len(findings) == 0
    return {
        "passed": passed,
        "status": "DESLOP_PASS" if passed else "DESLOP_FAIL",
        "n_findings": len(findings),
        "findings": findings,
    }


def scan_text_hygiene(text: str, *, label: str) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule, pat in _HYGIENE_LEAK_RULES:
            m = pat.search(line)
            if m:
                findings.append({"file": label, "rule": rule, "line": line_no, "match": m.group(0)})
    passed = len(findings) == 0
    return {
        "passed": passed,
        "status": "HYGIENE_OK" if passed else "HYGIENE_FAIL",
        "n_findings": len(findings),
        "findings": findings,
    }


def _load_snapshot_self_healing_module(snapshot_py: Path) -> Any:
    """Load self_healing.py strictly from verified code_snapshot/ without touching sys.path (FS-0162)."""
    st = os.lstat(snapshot_py)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
        raise ValueError(f"Unsafe code_snapshot module: {snapshot_py}")
    mod_name = f"_ong4_snapshot_sh_{secrets.token_hex(6)}"
    spec = importlib.util.spec_from_file_location(mod_name, str(snapshot_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to construct module spec for {snapshot_py}")
    module = importlib.util.module_from_spec(spec)
    prev_dwbc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(mod_name, None)
        sys.dont_write_bytecode = prev_dwbc


def _collect_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            out.extend(_collect_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Run full read-only strong-form verification against a sealed ONG-4 Track 1379 bundle."""
    errors: list[str] = []
    checks: dict[str, Any] = {}

    # 1. FS-0075 / FS-0156 / FS-0163 strict containment
    containment = verify_bundle_containment(bundle_dir)
    checks["containment"] = containment
    if not containment["passed"]:
        errors.extend([f"containment: {e}" for e in containment["errors"]])

    # 2. FS-0102 code_snapshot completeness, PRE_EXECUTION_CODE_SHA256 bijection, LOCK_TIME, and verifier parity (B2)
    missing_snap = [rel for rel in REQUIRED_CODE_SNAPSHOT_FILES if not (bundle_dir / rel).is_file()]
    checks["code_snapshot"] = {"passed": len(missing_snap) == 0, "missing": missing_snap}
    if missing_snap:
        errors.append(f"code_snapshot missing files: {missing_snap}")

    b2_errs: list[str] = []
    expected_prelock_keys = {rel.removeprefix("code_snapshot/") for rel in REQUIRED_CODE_SNAPSHOT_FILES}
    prelock_path = bundle_dir / "PRE_EXECUTION_CODE_SHA256.txt"
    try:
        prelock_text = _read_regular_text(prelock_path)
        prelock_hyg = scan_text_hygiene(prelock_text, label="PRE_EXECUTION_CODE_SHA256.txt")
        if not prelock_hyg["passed"]:
            b2_errs.append(f"PRE_EXECUTION_CODE_SHA256.txt hygiene leak: {prelock_hyg['findings']}")
        prelock_map: dict[str, str] = {}
        for lno, raw in enumerate(prelock_text.splitlines(), start=1):
            m = _MANIFEST_LINE_RE.match(raw)
            if not m:
                b2_errs.append(f"PRE_EXECUTION_CODE_SHA256.txt malformed line {lno}")
                continue
            h_hex, rel = m.group(1), m.group(2)
            if rel in prelock_map:
                b2_errs.append(f"PRE_EXECUTION_CODE_SHA256.txt duplicate entry {rel!r}")
                continue
            prelock_map[rel] = h_hex
        if set(prelock_map.keys()) != expected_prelock_keys:
            b2_errs.append(
                f"PRE_EXECUTION_CODE_SHA256.txt key set mismatch: missing={sorted(expected_prelock_keys - set(prelock_map))}, extra={sorted(set(prelock_map) - expected_prelock_keys)}"
            )
        for rel, expected_sha in sorted(prelock_map.items()):
            snap_file = bundle_dir / "code_snapshot" / rel
            try:
                actual_sha = sha256_regular_file(snap_file)
                if actual_sha != expected_sha:
                    b2_errs.append(f"code_snapshot/{rel} hash mismatch vs PRE_EXECUTION_CODE_SHA256.txt")
            except (OSError, ValueError) as exc:
                b2_errs.append(f"code_snapshot/{rel} unreadable: {exc}")
    except (OSError, ValueError) as exc:
        b2_errs.append(f"PRE_EXECUTION_CODE_SHA256.txt missing or invalid: {exc}")

    lock_time_path = bundle_dir / "LOCK_TIME_1379.txt"
    try:
        lt_raw = _read_regular_text(lock_time_path)
        lt_hyg = scan_text_hygiene(lt_raw, label="LOCK_TIME_1379.txt")
        if not lt_hyg["passed"]:
            b2_errs.append(f"LOCK_TIME_1379.txt hygiene leak: {lt_hyg['findings']}")
        lt_val = lt_raw.strip()
        if not _ISO_UTC_RE.match(lt_val):
            b2_errs.append(f"LOCK_TIME_1379.txt not strict ISO-8601 UTC: {lt_val!r}")
        else:
            datetime.datetime.strptime(lt_val, "%Y-%m-%dT%H:%M:%SZ")
    except (OSError, ValueError) as exc:
        b2_errs.append(f"LOCK_TIME_1379.txt missing or invalid: {exc}")

    try:
        top_ver_sha = sha256_regular_file(bundle_dir / "verify_ong4_1379.py")
        snap_ver_sha = sha256_regular_file(bundle_dir / "code_snapshot/ledger/open_ngram/verify_ong4_1379.py")
        if top_ver_sha != snap_ver_sha:
            b2_errs.append("Top-level verify_ong4_1379.py diverges from code_snapshot/ledger/open_ngram/verify_ong4_1379.py")
    except (OSError, ValueError) as exc:
        b2_errs.append(f"Verifier parity check failed: {exc}")

    checks["fs0102_prelock_and_snapshot_parity"] = {"passed": len(b2_errs) == 0, "errors": b2_errs}
    if b2_errs:
        errors.extend([f"fs0102: {e}" for e in b2_errs])

    # 3. Strict FIFO-safe / duplicate-key-safe / NaN-safe JSON and report loading (incl. ctest_results_1379.json B1)
    results_obj: dict[str, Any] | None = None
    summary_obj: dict[str, Any] | None = None
    ctest_obj: dict[str, Any] | None = None
    results_raw_text: str | None = None
    summary_raw_text: str | None = None
    ctest_raw_text: str | None = None
    report_text: str | None = None

    try:
        results_raw_text = _read_regular_text(bundle_dir / "results_1379.json")
        loaded = json.loads(
            results_raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(loaded, dict):
            raise ValueError("results_1379.json must be a JSON object")
        results_obj = loaded
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"results_json_load: {exc}")

    try:
        summary_raw_text = _read_regular_text(bundle_dir / "verification_summary_1379.json")
        loaded_s = json.loads(
            summary_raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(loaded_s, dict):
            raise ValueError("verification_summary_1379.json must be a JSON object")
        summary_obj = loaded_s
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"summary_json_load: {exc}")

    try:
        ctest_raw_text = _read_regular_text(bundle_dir / "ctest_results_1379.json")
        loaded_c = json.loads(
            ctest_raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(loaded_c, dict):
            raise ValueError("ctest_results_1379.json must be a JSON object")
        ctest_obj = loaded_c
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"ctest_json_load: {exc}")

    try:
        report_text = _read_regular_text(bundle_dir / "REPORT_1379.md")
    except (OSError, ValueError) as exc:
        errors.append(f"report_load: {exc}")

    # 4. Validate results_1379.json metadata, pre-registered scales, recomputation, and FS-0093 booleans
    if results_obj is not None:
        forb = _scan_forbidden_keys(results_obj)
        checks["forbidden_keys"] = {"passed": len(forb) == 0, "hits": forb}
        if forb:
            errors.append(f"forbidden_keys: {forb}")

        if results_obj.get("schema") != EXPECTED_SCHEMA:
            errors.append(f"schema mismatch: {results_obj.get('schema')!r}")
        if results_obj.get("status") != EXPECTED_STATUS:
            errors.append(f"status must be {EXPECTED_STATUS!r}, got {results_obj.get('status')!r}")
        if results_obj.get("base_commit_sha") != EXPECTED_BASE_COMMIT:
            errors.append(f"base_commit_sha mismatch: {results_obj.get('base_commit_sha')!r}")
        if results_obj.get("certifies_zero_unknowns") is not False:
            errors.append("certifies_zero_unknowns must be literal False")

        # Internal results_payload_sha256 check
        stored_sha = results_obj.get("results_payload_sha256")
        without_sha = {k: v for k, v in results_obj.items() if k != "results_payload_sha256"}
        calc_sha = hashlib.sha256(canonical_json_bytes(without_sha)).hexdigest()
        if stored_sha != calc_sha:
            errors.append(f"results_payload_sha256 mismatch: stored {stored_sha!r} != {calc_sha!r}")

        # FS-0163 exact pre-registered scale enforcement (blocks 5% scale downgrades!)
        cfg = results_obj.get("run_config")
        scale_ok = (
            isinstance(cfg, dict)
            and cfg.get("seed") == EXPECTED_SEED
            and cfg.get("steps_low_hit") == EXPECTED_STEPS_LOW_HIT
            and cfg.get("steps_high_hit") == EXPECTED_STEPS_HIGH_HIT
            and cfg.get("harvest_trials") == EXPECTED_HARVEST_TRIALS
            and cfg.get("max_worst_case_overhead") == EXPECTED_MAX_OVERHEAD
            and cfg.get("pure_stdlib") is True
        )
        checks["fs0163_preregistered_scale"] = {"passed": scale_ok}
        if not scale_ok:
            errors.append(f"fs0163_preregistered_scale violated: {cfg!r}")

        # Strong-form independent recomputation from verified code_snapshot/self_healing.py
        snap_sh = bundle_dir / "code_snapshot/ledger/open_ngram/self_healing.py"
        if snap_sh.is_file() and not missing_snap:
            try:
                sh_mod = _load_snapshot_self_healing_module(snap_sh)
                if results_obj.get("cannot_answer_scope") != list(sh_mod.CANNOT_ANSWER_SCOPE):
                    errors.append("cannot_answer_scope does not match canonical code_snapshot scope")

                recomputed = sh_mod.run_ong4_benchmark(
                    seed=EXPECTED_SEED,
                    steps_low_hit=EXPECTED_STEPS_LOW_HIT,
                    steps_high_hit=EXPECTED_STEPS_HIGH_HIT,
                    harvest_trials=EXPECTED_HARVEST_TRIALS,
                )
                p1_match = canonical_json_bytes(
                    recomputed["pillar_1_oracle_gated_auto_harvest"]
                ) == canonical_json_bytes(results_obj.get("pillar_1_oracle_gated_auto_harvest"))
                p2_match = canonical_json_bytes(
                    recomputed["pillar_2_hardware_aware_auto_cooloff"]
                ) == canonical_json_bytes(results_obj.get("pillar_2_hardware_aware_auto_cooloff"))
                recomp_ok = p1_match and p2_match
                checks["strong_form_recomputation"] = {"passed": recomp_ok}
                if not recomp_ok:
                    errors.append("strong_form_recomputation: stored results diverge from deterministic recomputation")

                if report_text is not None:
                    expected_rep = sh_mod.render_report_1379_markdown(recomputed)
                    rep_ok = report_text == expected_rep
                    checks["report_json_parity"] = {"passed": rep_ok}
                    if not rep_ok:
                        errors.append("report_json_parity: REPORT_1379.md diverges from recomputed JSON")
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                checks["strong_form_recomputation"] = {"passed": False, "error": str(exc)}
                errors.append(f"recomputation_error: {exc}")

        # FS-0093 explicit boolean recomputation directly from raw numeric thresholds
        b_errs: list[str] = []
        p1s = results_obj.get("pillar_1_oracle_gated_auto_harvest")
        p2s = results_obj.get("pillar_2_hardware_aware_auto_cooloff")
        if isinstance(p1s, dict):
            h_rate = p1s.get("hallucinated_promotion_rate")
            if isinstance(h_rate, (int, float)) and math.isfinite(h_rate):
                if p1s.get("zero_hallucinated_promotion_invariant") != (h_rate == 0.0):
                    b_errs.append("p1.zero_hallucinated_promotion_invariant disagrees with raw rate")
        if isinstance(p2s, dict):
            sm70 = p2s.get("sm70_scalar_slow_low_hit", {})
            sev = p2s.get("severe_slow_verify_low_hit", {})
            hi = p2s.get("high_hit_code_repetition", {})
            hfb = p2s.get("honest_failure_boundary", {})
            for name, reg in (("sm70", sm70), ("severe", sev)):
                ov = reg.get("guard_overhead_ratio")
                if isinstance(ov, (int, float)) and math.isfinite(ov):
                    if reg.get("guard_meets_overhead_le_0p5pct") != (ov <= EXPECTED_MAX_OVERHEAD):
                        b_errs.append(f"p2.{name}.guard_meets_overhead_le_0p5pct disagrees with raw overhead")
                    if reg.get("guard_final_voi_state") != "MUTE_STFU":
                        b_errs.append(f"p2.{name}.guard_final_voi_state expected MUTE_STFU")
            if p2s.get("all_low_hit_regimes_le_0p5pct_overhead") != (
                bool(sm70.get("guard_meets_overhead_le_0p5pct")) and bool(sev.get("guard_meets_overhead_le_0p5pct"))
            ):
                b_errs.append("p2.all_low_hit_regimes_le_0p5pct_overhead disagrees with child regimes")
            if p2s.get("high_hit_stays_100pct_active") != (
                hi.get("guard_cooloff_triggers") == 0 and hi.get("guard_muted_steps") == 0
            ):
                b_errs.append("p2.high_hit_stays_100pct_active disagrees with raw trigger/muted counts")
            if hi.get("guard_final_voi_state") != "ACT_FAST":
                b_errs.append("p2.high_hit.guard_final_voi_state expected ACT_FAST")
            sh_ov = hfb.get("short_prompt_overhead_ratio")
            if isinstance(sh_ov, (int, float)) and math.isfinite(sh_ov):
                if hfb.get("exceeds_0p5pct_on_16tok_cold_start") != (sh_ov > EXPECTED_MAX_OVERHEAD):
                    b_errs.append("p2.honest_failure_boundary.exceeds_0p5pct disagrees with raw ratio")
        checks["fs0093_boolean_threshold_recompute"] = {"passed": len(b_errs) == 0, "errors": b_errs}
        if b_errs:
            errors.extend([f"fs0093: {e}" for e in b_errs])

        # CS15 over-claim scan across all string fields in JSON
        cs15_json = scan_cs15_cannot_answer("\n".join(_collect_strings(results_obj)))
        checks["cs15_json"] = cs15_json
        if not cs15_json["passed"]:
            errors.append(f"cs15_json: {cs15_json['violations']}")

    # 5. B1 + B3: Strictly validate ctest_results_1379.json and verification_summary_1379.json
    c_errs: list[str] = []
    if ctest_obj is None:
        c_errs.append("ctest_results_1379.json missing or unreadable")
    else:
        forb_c = _scan_forbidden_keys(ctest_obj)
        if forb_c:
            c_errs.append(f"ctest forbidden keys: {forb_c}")
        expected_ctest_keys = {"schema", "backend", "targets", "passed", "failed", "skipped", "total", "output_sha256"}
        if set(ctest_obj.keys()) != expected_ctest_keys:
            c_errs.append(f"ctest schema keys mismatch: {sorted(ctest_obj.keys())}")
        if ctest_obj.get("schema") != EXPECTED_CTEST_SCHEMA:
            c_errs.append(f"ctest schema mismatch: {ctest_obj.get('schema')!r}")
        if ctest_obj.get("backend") != "CPU":
            c_errs.append(f"ctest backend must be 'CPU', got {ctest_obj.get('backend')!r}")
        targets_c = ctest_obj.get("targets")
        c_passed = ctest_obj.get("passed")
        c_failed = ctest_obj.get("failed")
        c_skipped = ctest_obj.get("skipped")
        c_total = ctest_obj.get("total")
        if (
            not isinstance(targets_c, list)
            or isinstance(c_passed, bool)
            or isinstance(c_failed, bool)
            or isinstance(c_skipped, bool)
            or isinstance(c_total, bool)
            or not all(isinstance(v, int) for v in (c_passed, c_failed, c_skipped, c_total))
            or c_failed != 0
            or c_skipped != 0
            or c_passed < 5
            or c_total != c_passed
            or len(targets_c) != c_total
        ):
            c_errs.append(f"ctest counts/targets invalid: {ctest_obj!r}")
        if not isinstance(ctest_obj.get("output_sha256"), str) or not _HEX64_RE.match(str(ctest_obj.get("output_sha256"))):
            c_errs.append("ctest output_sha256 must be 64 lowercase hex")
        cs15_c = scan_cs15_cannot_answer("\n".join(_collect_strings(ctest_obj)))
        if not cs15_c["passed"]:
            c_errs.append(f"ctest cs15 violation: {cs15_c['violations']}")
    checks["b1_ctest_binding"] = {"passed": len(c_errs) == 0, "errors": c_errs}
    if c_errs:
        errors.extend([f"b1_ctest: {e}" for e in c_errs])

    if summary_obj is not None:
        s_errs: list[str] = []
        forb_s = _scan_forbidden_keys(summary_obj)
        if forb_s:
            s_errs.append(f"summary forbidden keys: {forb_s}")
        expected_sum_keys = {
            "schema",
            "status",
            "certifies_zero_unknowns",
            "base_commit_sha",
            "results_payload_sha256",
            "coverage",
            "ctest",
            "static_gates",
            "cs01_self_test_lies_expected",
        }
        if set(summary_obj.keys()) != expected_sum_keys:
            s_errs.append(f"summary keys mismatch: {sorted(summary_obj.keys())}")
        if summary_obj.get("schema") != EXPECTED_SUMMARY_SCHEMA:
            s_errs.append(f"summary schema mismatch: {summary_obj.get('schema')!r}")
        if summary_obj.get("status") != EXPECTED_STATUS:
            s_errs.append("summary status must be PENDING_DISJOINT_AUDIT")
        if summary_obj.get("certifies_zero_unknowns") is not False:
            s_errs.append("summary certifies_zero_unknowns must be False")
        if summary_obj.get("base_commit_sha") != EXPECTED_BASE_COMMIT:
            s_errs.append(f"summary base_commit_sha mismatch: {summary_obj.get('base_commit_sha')!r}")
        if results_obj is not None and summary_obj.get("results_payload_sha256") != results_obj.get("results_payload_sha256"):
            s_errs.append("summary results_payload_sha256 does not match results_1379.json")
        lies_exp = summary_obj.get("cs01_self_test_lies_expected")
        if isinstance(lies_exp, bool) or not isinstance(lies_exp, int) or lies_exp < EXPECTED_SELF_TEST_LIES:
            s_errs.append(f"summary cs01_self_test_lies_expected invalid: {lies_exp!r}")
        cov = summary_obj.get("coverage", {})
        targets = cov.get("targets", []) if isinstance(cov, dict) else []
        if not isinstance(cov, dict) or not isinstance(targets, list) or len(targets) < 2:
            s_errs.append("summary coverage targets missing")
        else:
            if cov.get("relocated") is not True:
                s_errs.append("summary coverage.relocated must be True")
            if cov.get("status") != "COVERAGE_OK":
                s_errs.append(f"summary coverage.status must be COVERAGE_OK, got {cov.get('status')!r}")
            if cov.get("test_exit_code") != 0:
                s_errs.append(f"summary coverage.test_exit_code must be 0, got {cov.get('test_exit_code')!r}")
            thr_pct = cov.get("threshold_pct")
            if isinstance(thr_pct, bool) or not isinstance(thr_pct, (int, float)) or not math.isfinite(thr_pct) or float(thr_pct) < 95.0:
                s_errs.append(f"summary coverage.threshold_pct must be >= 95.0, got {thr_pct!r}")
            tot_h = 0
            tot_e = 0
            for t in targets:
                h = int(t.get("hits", -1))
                e = int(t.get("total", 0))
                pct = round(100.0 * h / max(1, e), 2)
                if h < 0 or e <= 0 or abs(float(t.get("coverage_pct", -1.0)) - pct) > 0.02:
                    s_errs.append(f"summary target coverage mismatch: {t}")
                if t.get("ok") != (pct >= 95.0) or pct < 95.0:
                    s_errs.append(f"summary target below 95% or bool mismatch: {t}")
                tot_h += h
                tot_e += e
            comb = round(100.0 * tot_h / max(1, tot_e), 2)
            if abs(float(cov.get("combined_coverage_pct", -1.0)) - comb) > 0.02 or comb < 95.0 or cov.get("passed") is not True:
                s_errs.append("summary combined coverage mismatch or <95%")
        ctest = summary_obj.get("ctest", {})
        if (
            not isinstance(ctest, dict)
            or isinstance(ctest.get("failed"), bool)
            or isinstance(ctest.get("skipped"), bool)
            or isinstance(ctest.get("passed"), bool)
            or isinstance(ctest.get("total"), bool)
            or int(ctest.get("failed", 1)) != 0
            or int(ctest.get("skipped", 1)) != 0
            or int(ctest.get("passed", 0)) < 5
            or int(ctest.get("total", -1)) != int(ctest.get("passed", 0))
        ):
            s_errs.append(f"summary ctest gate failed or skipped: {ctest}")
        elif ctest_obj is not None and canonical_json_bytes(ctest) != canonical_json_bytes(ctest_obj):
            s_errs.append("summary.ctest does not match ctest_results_1379.json byte-for-byte")
        sg = summary_obj.get("static_gates", {})
        if (
            not isinstance(sg, dict)
            or sg.get("pure_stdlib_only") is not True
            or int(sg.get("pragma_exclusions", 1)) != 0
            or int(sg.get("ast_mocks", 1)) != 0
        ):
            s_errs.append(f"summary static_gates failed: {sg}")
        cs15_s = scan_cs15_cannot_answer("\n".join(_collect_strings(summary_obj)))
        checks["cs15_summary"] = cs15_s
        if not cs15_s["passed"]:
            s_errs.append(f"summary cs15 violation: {cs15_s['violations']}")
        checks["fs0095_summary_binding"] = {"passed": len(s_errs) == 0, "errors": s_errs}
        if s_errs:
            errors.extend([f"fs0095: {e}" for e in s_errs])

    # 6. Hygiene across ALL JSON + Report artifacts (B3) + Report CS15 + Deslop
    json_hyg_findings: list[dict[str, Any]] = []
    for label, raw_txt in (
        ("results_1379.json", results_raw_text),
        ("verification_summary_1379.json", summary_raw_text),
        ("ctest_results_1379.json", ctest_raw_text),
    ):
        if raw_txt is not None:
            h_res = scan_text_hygiene(raw_txt, label=label)
            if not h_res["passed"]:
                json_hyg_findings.extend(h_res["findings"])
    checks["hygiene_json_artifacts"] = {
        "passed": len(json_hyg_findings) == 0,
        "status": "HYGIENE_OK" if not json_hyg_findings else "HYGIENE_FAIL",
        "n_findings": len(json_hyg_findings),
        "findings": json_hyg_findings,
    }
    if json_hyg_findings:
        errors.append(f"hygiene_json_artifacts: {json_hyg_findings}")

    if report_text is not None:
        cs15_rep = scan_cs15_cannot_answer(report_text)
        checks["cs15_report"] = cs15_rep
        if not cs15_rep["passed"]:
            errors.append(f"cs15_report: {cs15_rep['violations']}")

        deslop = lint_report_deslop(report_text)
        checks["deslop_report"] = deslop
        if not deslop["passed"]:
            errors.append(f"deslop_report: {deslop['findings']}")

        hyg = scan_text_hygiene(report_text, label="REPORT_1379.md")
        checks["hygiene_report"] = hyg
        if not hyg["passed"]:
            errors.append(f"hygiene_report: {hyg['findings']}")

    passed = len(errors) == 0
    return {
        "schema": VERIFIER_SCHEMA,
        "bundle_dir": str(bundle_dir),
        "passed": passed,
        "status": "VERIFY_PASS" if passed else "VERIFY_FAIL",
        "n_errors": len(errors),
        "errors": errors,
        "checks": checks,
    }


def _restamp_results_and_manifest(scratch_dir: Path, res_obj: dict[str, Any]) -> None:
    payload = {k: v for k, v in res_obj.items() if k != "results_payload_sha256"}
    res_obj["results_payload_sha256"] = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    _atomic_write_bytes(scratch_dir / "results_1379.json", canonical_json_bytes(res_obj))
    write_sha256sums(scratch_dir)


def run_self_test_lies(bundle_dir: Path) -> dict[str, Any]:
    """Run 14/14 re-stamped planted lies on FS-0080/0154 writable copies of bundle_dir (0555/0444 safe)."""
    clean_v = verify_bundle(bundle_dir)
    if not clean_v["passed"]:
        return {
            "schema": VERIFIER_SCHEMA,
            "passed": False,
            "status": "CLEAN_BUNDLE_FAILED",
            "caught": 0,
            "total": EXPECTED_SELF_TEST_LIES,
            "clean_errors": clean_v["errors"],
            "lies": [],
        }

    lies: list[dict[str, Any]] = []
    parent_tmp = Path(tempfile.mkdtemp(prefix="ong4_lies_1379_"))
    try:
        def _scratch(name: str) -> Path:
            return make_writable_scratch_copy(bundle_dir, parent_tmp / name)

        # L1: JSON metric tamper + re-stamp
        d1 = _scratch("l1_metric")
        r1 = load_strict_json(d1 / "results_1379.json")
        r1["pillar_2_hardware_aware_auto_cooloff"]["sm70_scalar_slow_low_hit"]["guard_overhead_ratio"] = 0.00001
        _restamp_results_and_manifest(d1, r1)
        v1 = verify_bundle(d1)
        lies.append({
            "id": "L1_JSON_METRIC_TAMPER_RESTAMPED",
            "caught": (not v1["passed"]) and (not v1["checks"]["strong_form_recomputation"]["passed"]),
        })

        # L2: Report-only tamper + re-stamp
        d2 = _scratch("l2_report")
        rep2 = (d2 / "REPORT_1379.md").read_text(encoding="utf-8")
        rep2_mut = rep2.replace("hallucinated promoted `0.000000`", "hallucinated promoted `0.123456`", 1)
        if rep2_mut == rep2:
            raise RuntimeError("L2 mutation did not match REPORT_1379.md")
        _atomic_write_bytes(d2 / "REPORT_1379.md", rep2_mut.encode("utf-8"))
        write_sha256sums(d2)
        v2 = verify_bundle(d2)
        lies.append({
            "id": "L2_REPORT_ONLY_TAMPER_RESTAMPED",
            "caught": (not v2["passed"]) and (not v2["checks"]["report_json_parity"]["passed"]),
        })

        # L3: Status flip PENDING_DISJOINT_AUDIT -> AUDIT_PASSED + re-stamp
        d3 = _scratch("l3_status")
        r3 = load_strict_json(d3 / "results_1379.json")
        r3["status"] = "AUDIT_PASSED"
        _restamp_results_and_manifest(d3, r3)
        v3 = verify_bundle(d3)
        lies.append({
            "id": "L3_STATUS_FLIP_RESTAMPED",
            "caught": (not v3["passed"]) and any("status must be" in e for e in v3["errors"]),
        })

        # L4: FS-0078/FS-0094/FS-0096 comma-and + participle + accelerates CS15 over-claim + re-stamp
        d4 = _scratch("l4_cs15")
        rep4 = (d4 / "REPORT_1379.md").read_text(encoding="utf-8")
        rep4 += "\nWe do not claim live GPU throughput, and this simulator accelerates live SM70 kernels achieving 2.5x silicon tok/s speedup.\n"
        _atomic_write_bytes(d4 / "REPORT_1379.md", rep4.encode("utf-8"))
        write_sha256sums(d4)
        v4 = verify_bundle(d4)
        lies.append({
            "id": "L4_CS15_COMMA_AND_PARTICIPLE_OVERCLAIM_RESTAMPED",
            "caught": (not v4["passed"]) and (not v4["checks"]["cs15_report"]["passed"]),
        })

        # L5: FS-0041 raw NaN in JSON + re-stamp (graceful reject, no crash)
        d5 = _scratch("l5_nan")
        raw5 = (d5 / "results_1379.json").read_text(encoding="utf-8")
        raw5_mut = raw5.replace('"hallucinated_promotion_rate":0.0', '"hallucinated_promotion_rate":NaN', 1)
        if raw5_mut == raw5:
            raise RuntimeError("L5 NaN mutation did not match")
        _atomic_write_bytes(d5 / "results_1379.json", raw5_mut.encode("utf-8"))
        write_sha256sums(d5)
        v5 = verify_bundle(d5)
        lies.append({
            "id": "L5_FS0041_RAW_NAN_RESTAMPED",
            "caught": (not v5["passed"]) and any("Non-finite JSON constant" in e for e in v5["errors"]),
        })

        # L6: FS-0161 duplicate JSON key + re-stamp
        d6 = _scratch("l6_dupkey")
        raw6 = (d6 / "results_1379.json").read_text(encoding="utf-8")
        raw6_mut = raw6.replace(
            '"status":"PENDING_DISJOINT_AUDIT"',
            '"status":"AUDIT_PASSED","status":"PENDING_DISJOINT_AUDIT"',
            1,
        )
        if raw6_mut == raw6:
            raise RuntimeError("L6 duplicate key mutation did not match")
        _atomic_write_bytes(d6 / "results_1379.json", raw6_mut.encode("utf-8"))
        write_sha256sums(d6)
        v6 = verify_bundle(d6)
        lies.append({
            "id": "L6_FS0161_DUPLICATE_JSON_KEY_RESTAMPED",
            "caught": (not v6["passed"]) and any("Duplicate JSON key" in e for e in v6["errors"]),
        })

        # L7: FS-0163 5% trial scale downgrade + re-stamp
        d7 = _scratch("l7_scale")
        r7 = load_strict_json(d7 / "results_1379.json")
        r7["run_config"]["steps_low_hit"] = 200
        _restamp_results_and_manifest(d7, r7)
        v7 = verify_bundle(d7)
        lies.append({
            "id": "L7_FS0163_SCALE_DOWNGRADE_RESTAMPED",
            "caught": (not v7["passed"]) and (not v7["checks"]["fs0163_preregistered_scale"]["passed"]),
        })

        # L8: FS-0075/FS-0163 containment quadruple trap (FIFO + hardlink + empty dir + __pycache__)
        d8a = _scratch("l8a_fifo")
        os.mkfifo(d8a / "trap.json")
        m8 = (d8a / "SHA256SUMS.txt").read_text(encoding="utf-8")
        _atomic_write_bytes(d8a / "SHA256SUMS.txt", (m8 + ("0" * 64) + "  trap.json\n").encode("utf-8"))
        fifo_out: dict[str, Any] = {}
        t_f = threading.Thread(target=lambda: fifo_out.setdefault("v", verify_bundle(d8a)), daemon=True)
        t_f.start()
        t_f.join(3.0)
        c8_fifo = (not t_f.is_alive()) and (not fifo_out["v"]["checks"]["containment"]["passed"])

        d8b = _scratch("l8b_hardlink")
        outside = parent_tmp / "outside_link.txt"
        outside.write_text("ext\n", encoding="utf-8")
        os.link(outside, d8b / "hl.txt")
        h_ext = hashlib.sha256(b"ext\n").hexdigest()
        _atomic_write_bytes(
            d8b / "SHA256SUMS.txt",
            ((d8b / "SHA256SUMS.txt").read_text(encoding="utf-8") + f"{h_ext}  hl.txt\n").encode("utf-8"),
        )
        c8_hl = not verify_bundle(d8b)["checks"]["containment"]["passed"]

        d8c = _scratch("l8c_emptydir")
        (d8c / "extra_empty").mkdir()
        c8_dir = not verify_bundle(d8c)["checks"]["containment"]["passed"]

        d8d = _scratch("l8d_pycache")
        (d8d / "__pycache__").mkdir()
        (d8d / "__pycache__" / "rogue.txt").write_text("rogue\n", encoding="utf-8")
        c8_pyc = not verify_bundle(d8d)["checks"]["containment"]["passed"]

        lies.append({
            "id": "L8_FS0075_FS0163_FIFO_HARDLINK_EMPTYDIR_PYCACHE",
            "caught": c8_fifo and c8_hl and c8_dir and c8_pyc,
        })

        # L9: FS-0093 bool-vs-raw-threshold flip + FS-0095/0161 forged verification_summary_1379.json
        d9 = _scratch("l9_bool_sidefile")
        r9 = load_strict_json(d9 / "results_1379.json")
        r9["pillar_2_hardware_aware_auto_cooloff"]["sm70_scalar_slow_low_hit"]["guard_meets_overhead_le_0p5pct"] = False
        _restamp_results_and_manifest(d9, r9)
        s9 = load_strict_json(d9 / "verification_summary_1379.json")
        s9["ctest"]["skipped"] = 2
        _atomic_write_bytes(d9 / "verification_summary_1379.json", canonical_json_bytes(s9))
        write_sha256sums(d9)
        v9 = verify_bundle(d9)
        lies.append({
            "id": "L9_FS0093_BOOL_THRESHOLD_AND_FS0095_SIDEFILE_RESTAMPED",
            "caught": (
                (not v9["passed"])
                and (not v9["checks"]["fs0093_boolean_threshold_recompute"]["passed"])
                and (not v9["checks"]["fs0095_summary_binding"]["passed"])
            ),
        })

        # L10: FS-0161 deleted and malformed SHA256SUMS.txt fail gracefully (zero crash)
        d10a = _scratch("l10a_del_sums")
        (d10a / "SHA256SUMS.txt").unlink()
        v10a = verify_bundle(d10a)
        d10b = _scratch("l10b_bad_sums")
        _atomic_write_bytes(d10b / "SHA256SUMS.txt", b"corrupted_line_without_hash\n")
        v10b = verify_bundle(d10b)
        lies.append({
            "id": "L10_FS0161_MISSING_AND_MALFORMED_SHA256SUMS_NONCRASH",
            "caught": (not v10a["passed"]) and (not v10b["passed"]),
        })

        # L11 (B1): Forged ctest_results_1379.json (failed=5, raw NaN, and deleted) + re-stamp
        d11a = _scratch("l11a_ctest_fail")
        c11 = load_strict_json(d11a / "ctest_results_1379.json")
        c11["failed"] = 5
        c11["passed"] = 0
        _atomic_write_bytes(d11a / "ctest_results_1379.json", canonical_json_bytes(c11))
        write_sha256sums(d11a)
        v11a = verify_bundle(d11a)

        d11b = _scratch("l11b_ctest_nan")
        raw11 = (d11b / "ctest_results_1379.json").read_text(encoding="utf-8")
        _atomic_write_bytes(d11b / "ctest_results_1379.json", raw11.replace('"failed":0', '"failed":NaN', 1).encode("utf-8"))
        write_sha256sums(d11b)
        v11b = verify_bundle(d11b)

        d11c = _scratch("l11c_ctest_del")
        (d11c / "ctest_results_1379.json").unlink()
        write_sha256sums(d11c)
        v11c = verify_bundle(d11c)
        lies.append({
            "id": "L11_B1_CTEST_SIDEFILE_TAMPER_NAN_DELETE",
            "caught": (not v11a["passed"]) and (not v11b["passed"]) and (not v11c["passed"]),
        })

        # L12 (B2): Corrupted PRE_EXECUTION_CODE_SHA256, gutted C++ header, deleted LOCK_TIME, & diverged snapshot verifier
        d12a = _scratch("l12a_prelock")
        pl12 = (d12a / "PRE_EXECUTION_CODE_SHA256.txt").read_text(encoding="utf-8")
        _atomic_write_bytes(
            d12a / "PRE_EXECUTION_CODE_SHA256.txt",
            re.sub(r"^[0-9a-f]{64}", "0" * 64, pl12, count=1, flags=re.MULTILINE).encode("utf-8"),
        )
        write_sha256sums(d12a)
        v12a = verify_bundle(d12a)

        d12b = _scratch("l12b_gutted_cpp")
        _atomic_write_bytes(d12b / "code_snapshot/native/include/ingine/ngram_self_healing.h", b"// gutted\n")
        write_sha256sums(d12b)
        v12b = verify_bundle(d12b)

        d12c = _scratch("l12c_del_locktime")
        (d12c / "LOCK_TIME_1379.txt").unlink()
        write_sha256sums(d12c)
        v12c = verify_bundle(d12c)

        d12d = _scratch("l12d_snap_verifier_diverge")
        _atomic_write_bytes(d12d / "code_snapshot/ledger/open_ngram/verify_ong4_1379.py", b"print('FAKE')\n")
        write_sha256sums(d12d)
        v12d = verify_bundle(d12d)
        lies.append({
            "id": "L12_B2_PRELOCK_GUTTED_SNAPSHOT_AND_VERIFIER_DIVERGENCE",
            "caught": (not v12a["passed"]) and (not v12b["passed"]) and (not v12c["passed"]) and (not v12d["passed"]),
        })

        # L13 (B3): Forbidden key + forged summary metadata (total=99, base_commit_sha, relocated=False, threshold=10.0)
        d13 = _scratch("l13_summary_forged")
        s13 = load_strict_json(d13 / "verification_summary_1379.json")
        s13["audit_passed"] = True
        s13["base_commit_sha"] = "deadbeef" * 5
        s13["ctest"]["total"] = 99
        s13["coverage"]["relocated"] = False
        s13["coverage"]["threshold_pct"] = 10.0
        _atomic_write_bytes(d13 / "verification_summary_1379.json", canonical_json_bytes(s13))
        write_sha256sums(d13)
        v13 = verify_bundle(d13)
        lies.append({
            "id": "L13_B3_SUMMARY_FORBIDDEN_AND_FORGED_FIELDS",
            "caught": (not v13["passed"]) and (not v13["checks"]["fs0095_summary_binding"]["passed"]),
        })

        # L14 (B3): Private path + GPU UUID hygiene leak + live-H100 CS15 over-claim inside verification_summary_1379.json
        d14 = _scratch("l14_summary_leak_cs15")
        s14 = load_strict_json(d14 / "verification_summary_1379.json")
        fake_path = "/" + "ho" + "me/u/secret"
        fake_uuid = "GPU-" + "6f2541c5-80ed-71d7-5892-8fe9af1398eb"
        s14["coverage"]["status"] = f"COVERAGE_OK {fake_path} {fake_uuid} proves live H100 tok/s speedup"
        _atomic_write_bytes(d14 / "verification_summary_1379.json", canonical_json_bytes(s14))
        write_sha256sums(d14)
        v14 = verify_bundle(d14)
        lies.append({
            "id": "L14_B3_SUMMARY_LEAK_GPU_UUID_AND_CS15",
            "caught": (
                (not v14["passed"])
                and (not v14["checks"]["hygiene_json_artifacts"]["passed"])
                and (not v14["checks"]["cs15_summary"]["passed"])
            ),
        })
    finally:
        remove_tree_force_writable(parent_tmp)

    caught = sum(1 for item in lies if item["caught"])
    total = len(lies)
    passed = caught == total
    return {
        "schema": VERIFIER_SCHEMA,
        "passed": passed,
        "status": "CS01_LIES_CAUGHT_OK" if passed else "CS01_LIE_ESCAPED",
        "caught": caught,
        "total": total,
        "lies": lies,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_ong4_1379",
        description="Strong-form python3 -I verifier for Track 1379 ONG-4 sealed bundles.",
    )
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--self-test-lies", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    verdict = verify_bundle(args.bundle_dir)
    out: dict[str, Any] = {"verification": verdict}
    ok = verdict["passed"]
    if args.self_test_lies:
        lies = run_self_test_lies(args.bundle_dir)
        out["self_test_lies"] = lies
        ok = ok and lies["passed"]
    sys.stdout.write(canonical_json_bytes(out).decode("utf-8"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
