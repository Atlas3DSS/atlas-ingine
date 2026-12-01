#!/usr/bin/env python3
"""Single-contract Vast.ai GPU runner for GLM-5.3-Flash Phase 2 (Stage 2A / #834).

Default mode is ``--dry-run`` ($0.00 spend): queries live Vast user credit and
80+ GB amd64 verified offers, applies exact itemized budget & host admission
controls capped at <= USD 3.50 all-in across a creation-anchored 60-minute
lifetime, emits the deterministic build/fixture inventory (including
``native/cmake/Dependencies.cmake`` and pinned Project Maya
``data/expert-profile-glm.bin``) and POSIX-quoted Stage 2A ``--diagnostic-smoke``
commands, and documents noninteractive teardown.

Live execution requires ``--execute --confirm-launch-review <attest_id>`` after
explicit launch approval from ``astartes-maxima``. Creation, signal handling,
unique-label orphan discovery, SHA-256 verified artifact collection, and
noninteractive destruction (``vastai destroy instance <ID> -y --raw`` + absence
polling via ``vastai show instances --raw``) are wrapped in ``try ... finally``.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import math
import os
import re
import shlex
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PIN_JSON_REL = "native/tests/glm5/fixtures/glm5_phase2_maya_xs_pin.json"
DEFAULT_TOOLS_REF_REL = "native/tests/glm5/fixtures/glm5_multi_tool_ordered_ref.json"
DEFAULT_TOOLS_TEMPLATE_REL = "native/tests/glm5/fixtures/glm5_tools_chat_template.jinja"
DEFAULT_STAGE2B_CONTRACT_REL = "native/tests/glm5/fixtures/glm5_stage2b_contract_pin.json"
DEFAULT_STAGE2B_EXPORTER_REL = "native/tests/glm5/glm5_stage2b_ref_export.cpp"
DEFAULT_STAGE2B_NL_TEXT_REL = "native/tests/glm5/fixtures/stage2b/nl_prompt.txt"
DEFAULT_STAGE2B_NL_IDS_REL = "native/tests/glm5/fixtures/stage2b/nl_prompt_ids.i32"
DEFAULT_STAGE2B_TT_TEXT_REL = "native/tests/glm5/fixtures/stage2b/tool_thinking_prompt.txt"
DEFAULT_STAGE2B_TT_IDS_REL = "native/tests/glm5/fixtures/stage2b/tool_thinking_prompt_ids.i32"
DEFAULT_STAGE2B_DIAG_PATCH_REL = "native/tests/glm5/fixtures/realugbun_diag_no_mmvq.patch"
EXPECTED_STAGE2B_DIAG_PATCH_SHA256 = "f7d1c82ddc916aa1c1d57bfd30940485d4dea96a7a84e65e9026d387276ce0ac"
EXPECTED_STAGE2B_DIAG_PATCH_BYTES = 10734
DEFAULT_RUNNER_REL = "scripts/glm5_phase2_vast_runner.py"
DEPENDENCIES_CMAKE_REL = "native/cmake/Dependencies.cmake"

DEFAULT_MAYA_DIR = Path(os.path.expanduser("~/dev_genius/engines/atlas-v6-refs/project-maya"))
EXPERT_PROFILE_REL = "data/expert-profile-glm.bin"
STAGED_MAYA_DIR_NAME = "maya-fixtures"
EXPECTED_EXPERT_PROFILE_SHA256 = "53b03a13482b6fedc599d149be2d69f88c38d9edc4611a740da46314ab1dc5a7"
EXPECTED_EXPERT_PROFILE_BYTES = 106008

DEFAULT_PROFILE_KEY = "maya_xs_iq1_s"

HARD_CAP_USD_DEFAULT = 3.50
MAX_LIFETIME_MINUTES_DEFAULT = 60
DISK_GB_DEFAULT = 200.0
OTHER_INGRESS_GB_DEFAULT = 6.0
EGRESS_GB_DEFAULT = 1.0
SAFETY_BUFFER_USD_DEFAULT = 0.25
CREDIT_HEADROOM_USD_DEFAULT = 1.00

MIN_VRAM_MB = 80000
MIN_CPU_RAM_MB = 110000
MIN_DISK_SPACE_GB = 250.0
MIN_INET_DOWN_MBPS = 500.0
MAX_INET_DOWN_COST_PER_GB = 0.01  # $10/TB max; strictly rejects $40/TB (0.04)
MAX_DOWNLOAD_MINUTES = 30.0
BOOT_WAIT_MAX_SECONDS = 600.0
TEARDOWN_RESERVE_SECONDS = 180.0
COLLECTION_RESERVE_SECONDS = 240.0
RECONCILE_MAX_POLLS = 12
RECONCILE_POLL_INTERVAL_S = 5.0
RECONCILE_CONSECUTIVE_CLEAN_REQUIRED = 3
DESTROY_CONSECUTIVE_ABSENT_REQUIRED = 2
_LOWER_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_HEX_64 = "0" * 64
DEFAULT_SSH_IDENTITY_FILE = Path.home() / ".ssh" / "id_ed25519"
DEFAULT_EXCLUDED_HOST_IPS: tuple[str, ...] = (
    "174.78.228.101",
    "162.43.170.108",
    "138.89.46.158",
)
DEFAULT_EXCLUDED_MACHINE_IDS: tuple[int, ...] = (42607, 144531, 154836)
DEFAULT_EXCLUDED_HOST_IDS: tuple[int, ...] = (93835, 540159, 582923, 464552, 151822)
SSH_PROBE_ROUNDS = 18
SSH_PROBE_MAX_ERRORS = 12
SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS = 6
SSH_AUTH_DIAG_MAX_CHARS = 1200
SSH_PROBE_STDERR_MAX_CHARS = 400
SSH_PROBE_STDOUT_MAX_CHARS = 200


def _is_valid_nonzero_sha256(value: Any) -> bool:
    s = str(value or "")
    return bool(_LOWER_HEX_64_RE.fullmatch(s)) and s != _ZERO_HEX_64


def _parse_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s or not re.fullmatch(r"[+-]?\d+", s):
            return None
        iv = int(s, 10)
        return iv if iv > 0 else None
    return None


def _parse_excluded_host_ips(
    raw_values: list[str] | None = None,
    *,
    include_defaults: bool = True,
) -> list[str]:
    """Build ordered deduplicated list of excluded Vast host public IPs."""
    out: list[str] = []
    seen: set[str] = set()
    sources: list[str] = []
    if include_defaults:
        sources.extend(DEFAULT_EXCLUDED_HOST_IPS)
    for item in raw_values or []:
        for part in str(item).split(","):
            ip = part.strip()
            if ip:
                sources.append(ip)
    for ip in sources:
        if ip not in seen:
            seen.add(ip)
            out.append(ip)
    return out


def _parse_excluded_int_ids(
    raw_values: list[str] | None = None,
    *,
    defaults: tuple[int, ...] = (),
    include_defaults: bool = True,
) -> list[int]:
    """Build ordered deduplicated list of positive integer IDs for offer exclusion."""
    out: list[int] = []
    seen: set[int] = set()
    candidates: list[int] = []
    if include_defaults:
        for d in defaults:
            iv = _parse_positive_int(d)
            if iv is None:
                raise ValueError(f"Default excluded ID must be a positive integer, got {d!r}")
            candidates.append(iv)
    for item in raw_values or []:
        for part in str(item).split(","):
            token = part.strip()
            if not token:
                continue
            iv = _parse_positive_int(token)
            if iv is None:
                raise ValueError(f"Excluded ID must be a positive integer, got {token!r}")
            candidates.append(iv)
    for iv in candidates:
        if iv not in seen:
            seen.add(iv)
            out.append(iv)
    return out

DEFAULT_SEARCH_QUERY = "verified=true external=false rentable=true cpu_arch=amd64 gpu_ram>=80"
CAUSAL_REPLAY_SEARCH_QUERY = (
    "verified=true external=false rentable=true rented=false cpu_arch=amd64 "
    "gpu_ram>=95 gpu_name in [RTX_PRO_6000_WS,RTX_PRO_6000_S] disk_space>=200 "
    "reliability>=0.98 inet_down>=1500"
)
ALLOWED_PRO6000_GPU_NAMES: tuple[str, ...] = ("RTX PRO 6000 WS", "RTX PRO 6000 S")
CAUSAL_REPLAY_MIN_INET_DOWN_MBPS = 1500.0
CAUSAL_REPLAY_PREFERRED_MACHINE_ID = 146922
CAUSAL_REPLAY_MIN_DOWNLOAD_BPS = 41943040  # 40 MiB/s (~335 Mbps); aborts unreachable links in <=90s
CAUSAL_REPLAY_MIN_DOWNLOAD_WINDOW_S = 90


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str


def default_exec(cmd: list[str], timeout: int = 120) -> CmdResult:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return CmdResult(proc.returncode, proc.stdout, proc.stderr)


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _default_maya_dir(maya_dir: Path | None = None) -> Path:
    if maya_dir is not None:
        return maya_dir
    env_dir = os.environ.get("GLM5_MAYA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_MAYA_DIR


def resolve_and_verify_expert_profile(maya_dir: Path) -> tuple[Path, str, int]:
    """Fail-closed check for the required Project Maya data/expert-profile-glm.bin fixture."""
    ep_path = maya_dir / EXPERT_PROFILE_REL
    if not ep_path.is_file():
        raise FileNotFoundError(
            f"Required Project Maya expert profile missing at {ep_path} "
            "(set --maya-dir or GLM5_MAYA_DIR to a valid checkout)"
        )
    digest, byte_size = sha256_file(ep_path)
    if byte_size != EXPECTED_EXPERT_PROFILE_BYTES or digest != EXPECTED_EXPERT_PROFILE_SHA256:
        raise ValueError(
            f"Project Maya {EXPERT_PROFILE_REL} digest/size mismatch at {ep_path}: "
            f"got {byte_size} B sha256={digest}, expected {EXPECTED_EXPERT_PROFILE_BYTES} B "
            f"sha256={EXPECTED_EXPERT_PROFILE_SHA256}"
        )
    return ep_path, digest, byte_size


def resolve_and_verify_diag_patch(repo_root: Path = REPO_ROOT) -> tuple[Path, str, int]:
    """Fail-closed check for the pinned realugbun diagnostic patch (never applied to primary oracle)."""
    patch_path = repo_root / DEFAULT_STAGE2B_DIAG_PATCH_REL
    if not patch_path.is_file():
        raise FileNotFoundError(f"Required diagnostic patch missing at {patch_path}")
    digest, byte_size = sha256_file(patch_path)
    if byte_size != EXPECTED_STAGE2B_DIAG_PATCH_BYTES or digest != EXPECTED_STAGE2B_DIAG_PATCH_SHA256:
        raise ValueError(
            f"Diagnostic patch digest/size mismatch at {patch_path}: "
            f"got {byte_size} B sha256={digest}, expected {EXPECTED_STAGE2B_DIAG_PATCH_BYTES} B "
            f"sha256={EXPECTED_STAGE2B_DIAG_PATCH_SHA256}"
        )
    return patch_path, digest, byte_size


def wrap_remote_bash(shell_cmd: str) -> str:
    """Wrap a remote shell command safely for ssh using POSIX single-quoting."""
    return f"bash -lc {shlex.quote('set -euo pipefail; ' + shell_cmd)}"


def build_unpack_command(bundle_sha: str, remote_root: str = "/workspace/phase2") -> str:
    bundle_path = f"{remote_root}/bundle.tar.gz"
    return (
        f"printf '%s  %s\\n' {shlex.quote(bundle_sha)} {shlex.quote(bundle_path)} | sha256sum -c - && "
        f"tar -xzf {shlex.quote(bundle_path)} -C {shlex.quote(remote_root)}"
    )


def compute_expected_manifest_sha256(shards: list[dict[str, Any]]) -> str:
    """Compute exact native INGINE_GLM5_GGUF_MANIFEST_V1 SHA-256 matching glm5_gguf.cpp."""
    if not shards:
        raise ValueError("Cannot compute GGUF manifest digest for empty shards list")
    h = hashlib.sha256()
    h.update(b"INGINE_GLM5_GGUF_MANIFEST_V1\n")
    h.update(struct.pack("<Q", len(shards)))
    for idx, shard in enumerate(shards):
        fname = str(shard.get("filename") or "")
        if not fname:
            raise ValueError(f"Shard {idx} is missing filename")
        fname_bytes = fname.encode("utf-8")
        file_size = int(shard.get("byte_size") or 0)
        if file_size <= 0:
            raise ValueError(f"Shard {idx} ({fname!r}) has non-positive byte_size={file_size}")
        sha_hex = str(shard.get("sha256") or "")
        if not _is_valid_nonzero_sha256(sha_hex):
            raise ValueError(f"Shard {idx} ({fname!r}) has invalid or all-zero sha256={sha_hex!r}")
        h.update(struct.pack("<Q", idx))
        h.update(struct.pack("<Q", len(fname_bytes)))
        h.update(fname_bytes)
        h.update(struct.pack("<Q", file_size))
        h.update(bytes.fromhex(sha_hex))
    return h.hexdigest()


def load_pinned_profile(pin_json_path: Path, profile_key: str = DEFAULT_PROFILE_KEY) -> dict[str, Any]:
    data = json.loads(pin_json_path.read_text(encoding="utf-8"))
    profiles = data.get("profiles", {})
    if profile_key not in profiles:
        raise ValueError(f"Profile {profile_key!r} not found in {pin_json_path}")
    prof = profiles[profile_key]
    shards = prof.get("shards", [])
    if not shards:
        raise ValueError(f"Profile {profile_key!r} has empty shards list")
    if not re.fullmatch(r"[0-9a-f]{40}", str(prof.get("revision", ""))):
        raise ValueError(f"Profile {profile_key!r} does not have a 40-hex pinned revision")
    shard_sum = sum(int(s["byte_size"]) for s in shards)
    total_bytes = int(prof["total_bytes"])
    if shard_sum != total_bytes:
        raise ValueError(
            f"Profile {profile_key!r} shard byte_size sum {shard_sum} != total_bytes {total_bytes}"
        )
    for s in shards:
        if not _is_valid_nonzero_sha256(s.get("sha256")):
            raise ValueError(f"Invalid or zero shard sha256 for {s.get('filename')!r}")
    expected_manifest_sha256 = compute_expected_manifest_sha256(shards)
    return {
        "profile_key": profile_key,
        "hf_repo": prof["hf_repo"],
        "hf_subdir": prof.get("hf_subdir", ""),
        "revision": prof["revision"],
        "architecture": prof["architecture"],
        "trunk_layers": int(prof["trunk_layers"]),
        "n_expert": int(prof["n_expert"]),
        "n_expert_used": int(prof["n_expert_used"]),
        "total_bytes": total_bytes,
        "expected_manifest_sha256": expected_manifest_sha256,
        "shards": shards,
    }


def _parse_driver_tuple(version_str: Any) -> tuple[int, ...] | None:
    s = str(version_str or "").strip()
    if not s:
        return None
    parts = s.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p, 10) for p in parts)


def _driver_exceeds_max(driver_version: Any, max_driver_version: str | None) -> tuple[bool, str | None]:
    if not max_driver_version or not str(max_driver_version).strip():
        return False, None
    max_t = _parse_driver_tuple(max_driver_version)
    if max_t is None:
        raise ValueError(f"Invalid --max-driver-version {max_driver_version!r} (expected dotted numeric like 610.57.99)")
    got_t = _parse_driver_tuple(driver_version)
    if got_t is None:
        return True, "missing_or_unparseable_driver_version"
    # Pad shorter tuple with 0s for comparison
    n = max(len(got_t), len(max_t))
    g_pad = got_t + (0,) * (n - len(got_t))
    m_pad = max_t + (0,) * (n - len(max_t))
    if g_pad > m_pad:
        return True, f"driver_version={driver_version} > max_driver_version={max_driver_version}"
    return False, None


def load_stage2b_contract(contract_pin_path: Path = REPO_ROOT / DEFAULT_STAGE2B_CONTRACT_REL) -> dict[str, Any]:
    """Load and fail-closed verify frozen Stage 2B model/tokenizer/oracle/prompt/routing pins."""
    if not contract_pin_path.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 2B contract pin: {contract_pin_path}")
    data = json.loads(contract_pin_path.read_text(encoding="utf-8"))
    base = contract_pin_path.parent
    model = data["model"]
    tok = data["tokenizer"]
    oracle = data["oracle"]
    for label, rev in (
        ("model.revision", model.get("revision")),
        ("tokenizer.revision", tok.get("revision")),
        ("oracle.revision", oracle.get("revision")),
    ):
        if not re.fullmatch(r"[0-9a-f]{40}", str(rev or "")):
            raise ValueError(f"Stage 2B contract {label} must be 40-hex commit SHA, got {rev!r}")
    if not _is_valid_nonzero_sha256(model.get("expected_manifest_sha256")):
        raise ValueError("Stage 2B contract invalid model.expected_manifest_sha256")
    if not _is_valid_nonzero_sha256(tok.get("tokenizer_json_sha256")):
        raise ValueError("Stage 2B contract invalid tokenizer.tokenizer_json_sha256")
    for sec in ("nl_case", "tool_thinking_case"):
        c = data[sec]
        for fk, sk in (("prompt_text_file", "prompt_text_sha256"), ("prompt_ids_file", "prompt_ids_sha256")):
            p = base / c[fk]
            if not p.is_file():
                raise FileNotFoundError(f"Stage 2B contract missing fixture file: {p}")
            got_sha, _ = sha256_file(p)
            if got_sha != c[sk]:
                raise ValueError(f"Stage 2B contract {sec}.{fk} SHA-256 mismatch: got={got_sha} expected={c[sk]}")
    return data


def _select_cuda_target(offer: dict[str, Any]) -> tuple[str, str]:
    compute_cap = int(float(offer.get("compute_cap") or 800))
    sm_num = max(80, compute_cap // 10)
    cuda_arch = "120a" if sm_num == 120 else ("90a" if sm_num == 90 else str(sm_num))
    cuda_max = float(offer.get("cuda_max_good") or 12.8)
    # Ubuntu 24.04 ships CMake 3.28.3+ required by native/CMakeLists.txt.
    if sm_num >= 100 or cuda_max >= 12.8:
        image = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
    else:
        image = "nvidia/cuda:12.6.3-devel-ubuntu24.04"
    return image, cuda_arch


def compute_contract_budget(
    offer: dict[str, Any],
    *,
    primary_weights_bytes: int,
    hard_cap_usd: float = HARD_CAP_USD_DEFAULT,
    max_lifetime_minutes: int = MAX_LIFETIME_MINUTES_DEFAULT,
    disk_gb: float = DISK_GB_DEFAULT,
    other_ingress_gb: float = OTHER_INGRESS_GB_DEFAULT,
    egress_gb: float = EGRESS_GB_DEFAULT,
    safety_buffer_usd: float = SAFETY_BUFFER_USD_DEFAULT,
    account_credit_usd: float | None = None,
    excluded_host_ips: tuple[str, ...] | list[str] | set[str] | None = DEFAULT_EXCLUDED_HOST_IPS,
    excluded_machine_ids: tuple[int, ...] | list[int] | set[int] | None = DEFAULT_EXCLUDED_MACHINE_IDS,
    excluded_host_ids: tuple[int, ...] | list[int] | set[int] | None = DEFAULT_EXCLUDED_HOST_IDS,
    max_driver_version: str | None = None,
    require_pro6000_sm120a: bool = False,
) -> dict[str, Any]:
    """Evaluate a Vast offer against host admission & hard all-in USD cap."""
    reject_reasons: list[str] = []

    offer_id = offer.get("id")
    public_ipaddr = str(offer.get("public_ipaddr") or "").strip()
    machine_id = _parse_positive_int(offer.get("machine_id"))
    host_id = _parse_positive_int(offer.get("host_id"))
    excluded_set = {str(ip).strip() for ip in (excluded_host_ips or ()) if str(ip).strip()}
    excluded_machine_set: set[int] = set()
    for mid in excluded_machine_ids or ():
        pm = _parse_positive_int(mid)
        if pm is not None:
            excluded_machine_set.add(pm)
    excluded_host_id_set: set[int] = set()
    for hid in excluded_host_ids or ():
        ph = _parse_positive_int(hid)
        if ph is not None:
            excluded_host_id_set.add(ph)
    cpu_arch = str(offer.get("cpu_arch") or "")
    verification = str(offer.get("verification") or "")
    verified_flag = bool(offer.get("verified")) or verification == "verified"
    external = bool(offer.get("external"))
    rentable = bool(offer.get("rentable", True))
    rented = bool(offer.get("rented", False))
    num_gpus = int(offer.get("num_gpus") or 0)
    gpu_ram_mb = float(offer.get("gpu_ram") or 0.0)
    cpu_ram_mb = float(offer.get("cpu_ram") or 0.0)
    disk_space_gb = float(offer.get("disk_space") or 0.0)
    inet_down_mbps = float(offer.get("inet_down") or 0.0)
    inet_down_cost = float(offer.get("inet_down_cost") if offer.get("inet_down_cost") is not None else 999.0)
    inet_up_cost = float(offer.get("inet_up_cost") if offer.get("inet_up_cost") is not None else 999.0)
    dph_base = float(offer.get("dph_base") if offer.get("dph_base") is not None else 999.0)
    storage_cost = float(offer.get("storage_cost") if offer.get("storage_cost") is not None else 999.0)
    compute_cap = int(float(offer.get("compute_cap") or 0))
    cuda_max_good = float(offer.get("cuda_max_good") or 0.0)
    duration_s = offer.get("duration")

    if excluded_set and not public_ipaddr:
        reject_reasons.append("missing_host_ip_for_exclusion")
    if public_ipaddr in excluded_set:
        reject_reasons.append(f"excluded_host_ip:{public_ipaddr}")
    if excluded_machine_set and machine_id is None:
        reject_reasons.append("missing_machine_id_for_exclusion")
    elif machine_id is not None and machine_id in excluded_machine_set:
        reject_reasons.append(f"excluded_machine_id:{machine_id}")
    if excluded_host_id_set and host_id is None:
        reject_reasons.append("missing_host_id_for_exclusion")
    elif host_id is not None and host_id in excluded_host_id_set:
        reject_reasons.append(f"excluded_host_id:{host_id}")
    drv_bad, drv_reason = _driver_exceeds_max(offer.get("driver_version"), max_driver_version)
    if drv_bad and drv_reason:
        reject_reasons.append(drv_reason)
    if any(not math.isfinite(value) or value < 0 for value in (
        gpu_ram_mb, cpu_ram_mb, disk_space_gb, inet_down_mbps, inet_down_cost, inet_up_cost,
        dph_base, storage_cost, cuda_max_good, hard_cap_usd, max_lifetime_minutes, disk_gb,
        other_ingress_gb, egress_gb, safety_buffer_usd,
    )):
        reject_reasons.append("nonfinite_or_negative_offer_or_budget")
    if cpu_arch != "amd64":
        reject_reasons.append(f"cpu_arch={cpu_arch!r} != 'amd64'")
    if not verified_flag:
        reject_reasons.append(f"unverified host (verification={verification!r})")
    if external:
        reject_reasons.append("external offer rejected")
    if not rentable or rented:
        reject_reasons.append(f"not available (rentable={rentable}, rented={rented})")
    if num_gpus < 1:
        reject_reasons.append(f"num_gpus={num_gpus} < 1")
    if require_pro6000_sm120a:
        gpu_name_str = str(offer.get("gpu_name") or "").strip()
        geo_str = str(offer.get("geolocation") or "").strip()
        geo_cc = geo_str.split(",")[-1].strip().upper() if geo_str else ""
        rel_val = float(offer.get("reliability") if offer.get("reliability") is not None else (offer.get("reliability2") or 0.0))
        rel2_val = float(offer.get("reliability2") if offer.get("reliability2") is not None else rel_val)
        if gpu_name_str not in ALLOWED_PRO6000_GPU_NAMES:
            reject_reasons.append(f"gpu_name={gpu_name_str!r} not in {ALLOWED_PRO6000_GPU_NAMES}")
        if num_gpus != 1:
            reject_reasons.append(f"num_gpus={num_gpus} != 1 for single PRO 6000 causal replay")
        if gpu_ram_mb < 95000.0:
            reject_reasons.append(f"gpu_ram={gpu_ram_mb:.0f} MB < 95000 MB for PRO 6000 96GB")
        if compute_cap != 1200:
            reject_reasons.append(f"compute_cap={compute_cap} != 1200 (sm_120a required)")
        if not math.isfinite(rel_val) or not math.isfinite(rel2_val) or min(rel_val, rel2_val) < 0.98:
            reject_reasons.append(f"reliability={min(rel_val, rel2_val):.4f} < 0.98")
        if geo_cc == "CN":
            reject_reasons.append(f"geolocation={geo_str!r} excluded (CN HF egress throttled)")
        if inet_down_mbps < CAUSAL_REPLAY_MIN_INET_DOWN_MBPS:
            reject_reasons.append(
                f"inet_down={inet_down_mbps:.1f} Mbps < {CAUSAL_REPLAY_MIN_INET_DOWN_MBPS:.1f} Mbps for causal-replay"
            )
        # Match guardian binder's 3780s (63m) affordable runtime floor under hard cap (85 GB in, 2 GB out, $0.25 margin)
        guard_hourly = max(float(offer.get("dph_total") or 0.0), dph_base + float(disk_gb) * storage_cost / 720.0)
        if guard_hourly <= 0.0 or int((hard_cap_usd - 85.0 * inet_down_cost - 2.0 * inet_up_cost - 0.25) * 3600.0 / guard_hourly) < 3780:
            reject_reasons.append("guardian_affordable_runtime_below_3780s")
    if gpu_ram_mb < MIN_VRAM_MB:
        reject_reasons.append(f"gpu_ram={gpu_ram_mb:.0f} MB < {MIN_VRAM_MB} MB")
    if cpu_ram_mb < MIN_CPU_RAM_MB:
        reject_reasons.append(f"cpu_ram={cpu_ram_mb:.0f} MB < {MIN_CPU_RAM_MB} MB")
    if disk_space_gb < max(MIN_DISK_SPACE_GB, disk_gb):
        reject_reasons.append(f"disk_space={disk_space_gb:.1f} GB < {max(MIN_DISK_SPACE_GB, disk_gb):.1f} GB")
    if inet_down_mbps < MIN_INET_DOWN_MBPS:
        reject_reasons.append(f"inet_down={inet_down_mbps:.1f} Mbps < {MIN_INET_DOWN_MBPS:.1f} Mbps")
    if inet_down_cost > MAX_INET_DOWN_COST_PER_GB:
        reject_reasons.append(
            f"inet_down_cost={inet_down_cost:.6f} $/GB (${inet_down_cost * 1000:.2f}/TB) > ${MAX_INET_DOWN_COST_PER_GB:.4f}/GB"
        )
    if compute_cap > 0 and compute_cap < 800:
        reject_reasons.append(f"compute_cap={compute_cap} < 800 (SM80+ required for BF16/Phase2)")
    if compute_cap >= 1000 and cuda_max_good > 0.0 and cuda_max_good < 12.8:
        reject_reasons.append(f"cuda_max_good={cuda_max_good:.1f} < 12.8 for sm_{compute_cap // 10}")
    elif cuda_max_good > 0.0 and cuda_max_good < 12.6:
        reject_reasons.append(f"cuda_max_good={cuda_max_good:.1f} < 12.6")
    if duration_s is not None and float(duration_s) < max_lifetime_minutes * 60:
        reject_reasons.append(f"remaining offer duration={float(duration_s):.0f}s < {max_lifetime_minutes * 60}s")

    primary_weights_gb = float(primary_weights_bytes) / 1e9
    total_ingress_gb = primary_weights_gb + float(other_ingress_gb)
    if inet_down_mbps > 0.0:
        # 1 GB = 8,000 megabits at Decimal GB/s accounting
        est_download_min = (total_ingress_gb * 8000.0) / (inet_down_mbps * 60.0)
    else:
        est_download_min = 9999.0
    if est_download_min > MAX_DOWNLOAD_MINUTES:
        reject_reasons.append(f"est_download_min={est_download_min:.2f}m > {MAX_DOWNLOAD_MINUTES:.1f}m")

    disk_hourly_usd = float(disk_gb) * storage_cost / 720.0
    hourly_usd = dph_base + disk_hourly_usd
    lifetime_hours = float(max_lifetime_minutes) / 60.0
    compute_and_disk_usd = hourly_usd * lifetime_hours
    ingress_usd = total_ingress_gb * inet_down_cost
    egress_usd = float(egress_gb) * inet_up_cost
    subtotal_usd = compute_and_disk_usd + ingress_usd + egress_usd
    worst_case_all_in_usd = subtotal_usd + float(safety_buffer_usd)

    if worst_case_all_in_usd > hard_cap_usd:
        reject_reasons.append(
            f"worst_case_all_in_usd=${worst_case_all_in_usd:.4f} > hard_cap=${hard_cap_usd:.2f}"
        )
    if account_credit_usd is not None and worst_case_all_in_usd > (account_credit_usd - CREDIT_HEADROOM_USD_DEFAULT):
        reject_reasons.append(
            f"worst_case_all_in_usd=${worst_case_all_in_usd:.4f} exceeds credit margin "
            f"(${account_credit_usd:.2f} - ${CREDIT_HEADROOM_USD_DEFAULT:.2f})"
        )

    docker_image, cuda_arch = _select_cuda_target(offer)
    return {
        "accepted": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
        "offer_id": offer_id,
        "public_ipaddr": public_ipaddr or None,
        "machine_id": offer.get("machine_id"),
        "host_id": offer.get("host_id"),
        "gpu_name": offer.get("gpu_name"),
        "num_gpus": num_gpus,
        "gpu_ram_mb": gpu_ram_mb,
        "cpu_ram_mb": cpu_ram_mb,
        "disk_space_gb": disk_space_gb,
        "requested_disk_gb": float(disk_gb),
        "compute_cap": compute_cap,
        "cuda_arch": cuda_arch,
        "docker_image": docker_image,
        "cuda_max_good": cuda_max_good,
        "driver_version": offer.get("driver_version"),
        "geolocation": offer.get("geolocation"),
        "reliability": offer.get("reliability"),
        "inet_down_mbps": inet_down_mbps,
        "inet_down_cost": inet_down_cost,
        "inet_up_cost": inet_up_cost,
        "dph_base": dph_base,
        "storage_cost": storage_cost,
        "disk_hourly_usd": disk_hourly_usd,
        "hourly_usd": hourly_usd,
        "max_lifetime_minutes": max_lifetime_minutes,
        "primary_weights_bytes": primary_weights_bytes,
        "primary_weights_gb": primary_weights_gb,
        "other_ingress_gb": float(other_ingress_gb),
        "total_ingress_gb": total_ingress_gb,
        "egress_gb": float(egress_gb),
        "est_download_min": est_download_min,
        "compute_and_disk_usd": compute_and_disk_usd,
        "ingress_usd": ingress_usd,
        "egress_usd": egress_usd,
        "safety_buffer_usd": float(safety_buffer_usd),
        "subtotal_usd": subtotal_usd,
        "worst_case_all_in_usd": worst_case_all_in_usd,
        "hard_cap_usd": float(hard_cap_usd),
    }


def _collect_source_bundle_files(repo_root: Path) -> list[Path]:
    """Deterministic clean-host file list packaged for CMake build & Phase 2 testing."""
    include_roots = [
        "native/CMakeLists.txt",
        "native/cmake",
        "native/include",
        "native/src",
        "native/third_party",
        "native/tests/CMakeLists.txt",
        "native/tests/common",
        "native/tests/glm5",
        "scripts/glm5_phase2_vast_runner.py",
    ]
    files: set[Path] = set()
    for rel in include_roots:
        p = repo_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Required bundle root missing from repository: {p}")
        if p.is_file():
            files.add(p)
        elif p.is_dir():
            for child in p.rglob("*"):
                if not child.is_file():
                    continue
                if (
                    "__pycache__" in child.parts
                    or ".pytest_cache" in child.parts
                    or child.suffix in {".pyc", ".o", ".a", ".so"}
                ):
                    continue
                files.add(child)
    dep_cmake = repo_root / DEPENDENCIES_CMAKE_REL
    if dep_cmake not in files:
        raise FileNotFoundError(f"Required CMake helper missing from bundle: {dep_cmake}")
    return sorted(files, key=lambda p: p.relative_to(repo_root).as_posix())


def build_deterministic_source_tarball(
    repo_root: Path,
    out_path: Path | None = None,
    *,
    maya_dir: Path | None = None,
) -> tuple[str, int, int]:
    """Create deterministic gzipped tar stream of native C++/CUDA + GLM-5 + Maya fixtures."""
    files = _collect_source_bundle_files(repo_root)
    ep_path, _, _ = resolve_and_verify_expert_profile(_default_maya_dir(maya_dir))

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for path in files:
            rel = path.relative_to(repo_root).as_posix()
            data = path.read_bytes()
            ti = tarfile.TarInfo(name=f"atlas-ingine-glm/{rel}")
            ti.size = len(data)
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            ti.mode = 0o755 if os.access(path, os.X_OK) else 0o644
            tf.addfile(ti, io.BytesIO(data))

        ep_data = ep_path.read_bytes()
        ep_ti = tarfile.TarInfo(name=f"{STAGED_MAYA_DIR_NAME}/{EXPERT_PROFILE_REL}")
        ep_ti.size = len(ep_data)
        ep_ti.mtime = 0
        ep_ti.uid = 0
        ep_ti.gid = 0
        ep_ti.uname = "root"
        ep_ti.gname = "root"
        ep_ti.mode = 0o644
        tf.addfile(ep_ti, io.BytesIO(ep_data))

    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, mtime=0) as gz:
        gz.write(tar_buf.getvalue())
    payload = gz_buf.getvalue()
    if out_path is not None:
        out_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest(), len(payload), len(files) + 1


def build_reproducible_inventory(
    repo_root: Path,
    *,
    maya_dir: Path | None = None,
    expert_profile_path: Path | None = None,
) -> dict[str, Any]:
    """Record git state, pinned fixture digests, and deterministic source archive SHA-256."""
    def _git_out(args: list[str]) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""

    git_head = _git_out(["rev-parse", "HEAD"])
    git_branch = _git_out(["rev-parse", "--abbrev-ref", "HEAD"])
    git_status = _git_out(["status", "--porcelain"])

    resolved_maya_dir = _default_maya_dir(maya_dir)
    if expert_profile_path is not None and maya_dir is None:
        # Backward-compatible override if caller passes explicit file path.
        if not expert_profile_path.is_file():
            raise FileNotFoundError(f"Required expert profile missing: {expert_profile_path}")
        ep_sha, ep_size = sha256_file(expert_profile_path)
        if ep_size != EXPECTED_EXPERT_PROFILE_BYTES or ep_sha != EXPECTED_EXPERT_PROFILE_SHA256:
            raise ValueError(f"Unexpected expert profile checksum at {expert_profile_path}: {ep_sha}")
        ep_path = expert_profile_path
    else:
        ep_path, ep_sha, ep_size = resolve_and_verify_expert_profile(resolved_maya_dir)

    pinned_rels = [
        DEPENDENCIES_CMAKE_REL,
        DEFAULT_PIN_JSON_REL,
        DEFAULT_TOOLS_REF_REL,
        DEFAULT_TOOLS_TEMPLATE_REL,
        DEFAULT_STAGE2B_CONTRACT_REL,
        DEFAULT_STAGE2B_EXPORTER_REL,
        DEFAULT_STAGE2B_NL_TEXT_REL,
        DEFAULT_STAGE2B_NL_IDS_REL,
        DEFAULT_STAGE2B_TT_TEXT_REL,
        DEFAULT_STAGE2B_TT_IDS_REL,
        DEFAULT_STAGE2B_DIAG_PATCH_REL,
        DEFAULT_RUNNER_REL,
    ]
    resolve_and_verify_diag_patch(repo_root)
    pinned_files: dict[str, Any] = {}
    for rel in pinned_rels:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required pinned repository file missing: {p}")
        digest, byte_size = sha256_file(p)
        pinned_files[rel] = {"present": True, "required": True, "sha256": digest, "byte_size": byte_size}

    pinned_files[EXPERT_PROFILE_REL] = {
        "present": True,
        "required": True,
        "staged_path": f"{STAGED_MAYA_DIR_NAME}/{EXPERT_PROFILE_REL}",
        "source_path": str(ep_path),
        "sha256": ep_sha,
        "byte_size": ep_size,
    }

    bundle_sha256, bundle_bytes, bundle_file_count = build_deterministic_source_tarball(
        repo_root, maya_dir=resolved_maya_dir
    )
    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "maya_dir": str(resolved_maya_dir),
        "git_head": git_head,
        "git_branch": git_branch,
        "git_clean": (git_status == ""),
        "pinned_files": pinned_files,
        "source_bundle": {
            "sha256": bundle_sha256,
            "byte_size": bundle_bytes,
            "file_count": bundle_file_count,
        },
    }


def build_remote_commands(
    *,
    pin_profile: dict[str, Any],
    cuda_arch: str,
    remote_root: str = "/workspace/phase2",
    stage: str = "2a",
    stage2b_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact POSIX-safe remote download (pinned shards + SHA-256), CMake/Ninja build, and Stage 2A/2B/2B-diag/causal-replay commands."""
    if stage not in ("2a", "2b", "2b-diag", "causal-replay"):
        raise ValueError(f"Unsupported stage {stage!r} (expected '2a', '2b', '2b-diag', or 'causal-replay')")
    repo_dir = f"{remote_root}/atlas-ingine-glm"
    maya_dir = f"{remote_root}/{STAGED_MAYA_DIR_NAME}"
    expert_profile = f"{maya_dir}/{EXPERT_PROFILE_REL}"
    model_dir = f"{remote_root}/models/{pin_profile['profile_key']}"
    build_dir = f"{repo_dir}/native/build-phase2"
    prep_bin_path = f"{build_dir}/tests/glm5/glm5_phase2_cpu_prep"
    bin_path = f"{build_dir}/tests/glm5/glm5_gpu_gate2"
    pin_json = f"{repo_dir}/{DEFAULT_PIN_JSON_REL}"
    tools_tpl = f"{repo_dir}/{DEFAULT_TOOLS_TEMPLATE_REL}"
    report_tag = "2a" if stage == "2a" else "2b"
    arm1_report = f"{remote_root}/glm5_stage{report_tag}_maya_xs_allhot.json"
    arm2_report = f"{remote_root}/glm5_stage{report_tag}_maya_xs_22g.json"

    download_steps = []
    for shard in pin_profile["shards"]:
        fname = shard["filename"]
        sha = shard["sha256"]
        size = int(shard["byte_size"])
        hub_path = "/".join(filter(None, (pin_profile.get("hf_subdir"), fname)))
        url = f"https://huggingface.co/{pin_profile['hf_repo']}/resolve/{pin_profile['revision']}/{quote(hub_path)}"
        dest = f"{model_dir}/{fname}"
        q_dest = shlex.quote(dest)
        q_url = shlex.quote(url)
        q_sha = shlex.quote(sha)
        if stage == "causal-replay":
            curl_flags = (
                f"--retry 1 --retry-delay 5 "
                f"--speed-limit {CAUSAL_REPLAY_MIN_DOWNLOAD_BPS} --speed-time {CAUSAL_REPLAY_MIN_DOWNLOAD_WINDOW_S}"
            )
        else:
            curl_flags = "--retry 5 --retry-delay 5"
        download_steps.append(
            f'curl -fL {curl_flags} -C - -o {q_dest} {q_url} && '
            f'test "$(stat -c%s {q_dest})" -eq {size} && '
            f"printf '%s  %s\\n' {q_sha} {q_dest} | sha256sum -c -"
        )

    extra_pkgs = " git python3" if stage == "causal-replay" else (" git" if stage in ("2b", "2b-diag") else "")
    install_deps = (
        "export DEBIAN_FRONTEND=noninteractive && "
        "apt-get update -qq && "
        f"apt-get install -y -qq cmake ninja-build g++ curl ca-certificates{extra_pkgs} >/dev/null && "
        "cmake --version"
    )
    cmake_configure = (
        f"cmake -G Ninja -S {shlex.quote(repo_dir + '/native')} -B {shlex.quote(build_dir)} "
        f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={shlex.quote(cuda_arch)} "
        f"-DINGINE_ACT_FP16=OFF -DINGINE_BUILD_TESTS=ON -DINGINE_BUILD_APPS=OFF"
    )
    cmake_build = (
        f"cmake --build {shlex.quote(build_dir)} --target glm5_phase2_cpu_prep glm5_gpu_gate2 "
        '-j"$(nproc)"'
    )
    cpu_prep_cmd = (
        f"CUDA_VISIBLE_DEVICES='' {shlex.quote(prep_bin_path)} "
        f"--maya-dir {shlex.quote(maya_dir)} --require-fixtures"
    )
    if stage == "2a":
        arm1_cmd = (
            f"{shlex.quote(bin_path)} --diagnostic-smoke --mode maya-xs "
            f"--model {shlex.quote(model_dir)} --pin-json {shlex.quote(pin_json)} "
            f"--maya-tools-template {shlex.quote(tools_tpl)} --expert-profile {shlex.quote(expert_profile)} "
            f"--kv-mode bf16 --vram-budget-mb 76000 --expect-tier-mode all-hot "
            f"--max-ctx 512 --decode-tokens 64 --output {shlex.quote(arm1_report)}"
        )
        arm2_cmd = (
            f"{shlex.quote(bin_path)} --diagnostic-smoke --mode maya-xs "
            f"--model {shlex.quote(model_dir)} --pin-json {shlex.quote(pin_json)} "
            f"--maya-tools-template {shlex.quote(tools_tpl)} --expert-profile {shlex.quote(expert_profile)} "
            f"--kv-mode bf16 --vram-budget-mb 22000 --warm-ram-mb 24576 --lru-vram-mb 256 "
            f"--expect-tier-mode constrained --max-ctx 512 --decode-tokens 64 "
            f"--compare-arm-report {shlex.quote(arm1_report)} --output {shlex.quote(arm2_report)}"
        )
        return {
            "stage": "2a",
            "remote_root": remote_root,
            "repo_dir": repo_dir,
            "maya_dir": maya_dir,
            "expert_profile": expert_profile,
            "model_dir": model_dir,
            "build_dir": build_dir,
            "download_commands": download_steps,
            "install_deps": install_deps,
            "cmake_configure": cmake_configure,
            "cmake_build": cmake_build,
            "cpu_prep": cpu_prep_cmd,
            "stage2a_arm1_allhot": arm1_cmd,
            "stage2a_arm2_constrained": arm2_cmd,
            "artifacts": [arm1_report, arm2_report],
        }

    contract = stage2b_contract if stage2b_contract is not None else load_stage2b_contract()
    tok = contract["tokenizer"]
    oracle = contract["oracle"]
    tok_url = f"https://huggingface.co/{tok['hf_repo']}/resolve/{tok['revision']}/{quote(tok['tokenizer_json_filename'])}"
    tok_dest = f"{remote_root}/tokenizer.json"
    download_tokenizer_cmd = (
        f"curl -fL --retry 5 --retry-delay 5 -o {shlex.quote(tok_dest)} {shlex.quote(tok_url)} && "
        f'test "$(stat -c%s {shlex.quote(tok_dest)})" -eq {int(tok["tokenizer_json_bytes"])} && '
        f"printf '%s  %s\\n' {shlex.quote(tok['tokenizer_json_sha256'])} {shlex.quote(tok_dest)} | sha256sum -c -"
    )

    oracle_dir = f"{remote_root}/oracle-llama"
    oracle_build = f"{oracle_dir}/build"
    exporter_src = f"{repo_dir}/{DEFAULT_STAGE2B_EXPORTER_REL}"
    exporter_bin = f"{remote_root}/glm5_stage2b_ref_export"
    contract_pin = f"{repo_dir}/{DEFAULT_STAGE2B_CONTRACT_REL}"
    ref_dir = f"{remote_root}/ref_bundle"
    ref_manifest = f"{ref_dir}/reference_manifest.json"
    ref_primary_tar = f"{remote_root}/ref_bundle_primary.tar.gz"
    native_dump_dir = f"{remote_root}/native_diag_dump"
    native_dump_artifacts = [
        f"{native_dump_dir}/native_dump_manifest.json",
        f"{native_dump_dir}/native_routing.i32",
        f"{native_dump_dir}/native_routing_scores.f32",
        f"{native_dump_dir}/native_greedy_tokens.i32",
        f"{native_dump_dir}/native_tool_thinking_tokens.i32",
    ]
    cmake_flags = " ".join(shlex.quote(f) for f in oracle["cmake_flags"])

    def _link_exporter_cmd(o_dir: str, o_build: str, out_bin: str) -> str:
        return (
            f'UTF8PROC_A="$(find {shlex.quote(build_dir)} -name "*utf8proc*.a" | head -n 1)" && '
            f"g++ -std=c++20 -O2 -Wno-deprecated-declarations {shlex.quote(exporter_src)} "
            f"-I{shlex.quote(repo_dir + '/native/src')} -I{shlex.quote(repo_dir + '/native/include')} "
            f"-I{shlex.quote(repo_dir + '/native/third_party/llama-jinja')} -I{shlex.quote(repo_dir + '/native/third_party')} "
            f"-I{shlex.quote(o_dir + '/include')} -I{shlex.quote(o_dir + '/ggml/include')} "
            f"{shlex.quote(build_dir + '/src/glm5/libingine_glm5_cpu.a')} "
            f"{shlex.quote(build_dir + '/src/text/libingine_text.a')} "
            f"{shlex.quote(build_dir + '/third_party/llama-jinja/libingine_jinja.a')} "
            f'"$UTF8PROC_A" '
            f"-L{shlex.quote(o_build + '/bin')} -Wl,-rpath,{shlex.quote(o_build + '/bin')} "
            f"-lllama -lggml -lggml-base -lggml-cpu -lpthread -o {shlex.quote(out_bin)}"
        )

    build_oracle_cmd = (
        f"rm -rf {shlex.quote(oracle_dir)} && mkdir -p {shlex.quote(oracle_dir)} && "
        f"git -C {shlex.quote(oracle_dir)} init -q && "
        f"git -C {shlex.quote(oracle_dir)} fetch --depth 1 {shlex.quote(oracle['repo'])} {shlex.quote(oracle['revision'])} && "
        f"git -C {shlex.quote(oracle_dir)} checkout -q --detach FETCH_HEAD && "
        f'test "$(git -C {shlex.quote(oracle_dir)} rev-parse HEAD)" = {shlex.quote(oracle["revision"])} && '
        f"cmake -G Ninja -S {shlex.quote(oracle_dir)} -B {shlex.quote(oracle_build)} "
        f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={shlex.quote(cuda_arch)} {cmake_flags} && "
        f'cmake --build {shlex.quote(oracle_build)} --target llama -j"$(nproc)" && '
        + _link_exporter_cmd(oracle_dir, oracle_build, exporter_bin)
    )
    ref_export_cmd = (
        f"env -u GGML_CUDA_CUBLAS_COMPUTE_TYPE -u GGML_CUDA_NO_MMVQ -u GGML_CUDA_DIAG_COUNTS_PATH "
        f"{shlex.quote(exporter_bin)} --contract-pin {shlex.quote(contract_pin)} "
        f"--model {shlex.quote(model_dir)} --output-dir {shlex.quote(ref_dir)} "
        f'--n-gpu-layers {int(oracle["eval_params"]["n_gpu_layers"])} --threads "$(nproc)" && '
        f"tar -czf {shlex.quote(ref_primary_tar)} -C {shlex.quote(remote_root)} ref_bundle"
    )
    if stage == "2b":
        arm1_cmd = (
            f"{shlex.quote(bin_path)} --mode maya-xs "
            f"--model {shlex.quote(model_dir)} --pin-json {shlex.quote(pin_json)} "
            f"--reference-manifest {shlex.quote(ref_manifest)} --tokenizer-json {shlex.quote(tok_dest)} "
            f"--maya-tools-template {shlex.quote(tools_tpl)} --expert-profile {shlex.quote(expert_profile)} "
            f"--kv-mode bf16 --vram-budget-mb 76000 --expect-tier-mode all-hot "
            f"--max-ctx 512 --decode-tokens 64 "
            f"--diag-dump-dir {shlex.quote(native_dump_dir)} --output {shlex.quote(arm1_report)}"
        )
        arm2_cmd = (
            f"{shlex.quote(bin_path)} --mode maya-xs "
            f"--model {shlex.quote(model_dir)} --pin-json {shlex.quote(pin_json)} "
            f"--reference-manifest {shlex.quote(ref_manifest)} --tokenizer-json {shlex.quote(tok_dest)} "
            f"--maya-tools-template {shlex.quote(tools_tpl)} --expert-profile {shlex.quote(expert_profile)} "
            f"--kv-mode bf16 --vram-budget-mb 22000 --warm-ram-mb 24576 --lru-vram-mb 256 "
            f"--expect-tier-mode constrained --max-ctx 512 --decode-tokens 64 "
            f"--compare-arm-report {shlex.quote(arm1_report)} --output {shlex.quote(arm2_report)}"
        )
        return {
            "stage": "2b",
            "remote_root": remote_root,
            "repo_dir": repo_dir,
            "maya_dir": maya_dir,
            "expert_profile": expert_profile,
            "model_dir": model_dir,
            "build_dir": build_dir,
            "oracle_dir": oracle_dir,
            "ref_manifest": ref_manifest,
            "ref_primary_tar": ref_primary_tar,
            "download_commands": download_steps,
            "install_deps": install_deps,
            "download_tokenizer": download_tokenizer_cmd,
            "cmake_configure": cmake_configure,
            "cmake_build": cmake_build,
            "cpu_prep": cpu_prep_cmd,
            "build_oracle": build_oracle_cmd,
            "stage2b_ref_export": ref_export_cmd,
            "stage2b_arm1_allhot": arm1_cmd,
            "stage2b_arm2_constrained": arm2_cmd,
            "artifacts": [arm1_report, arm2_report, ref_manifest, ref_primary_tar, *native_dump_artifacts],
        }

    # Stage 2B-diag: paired single-factor CUDA dispatch diagnostics (unpatched primary + 3 single-factor arms)
    _, patch_sha, _ = resolve_and_verify_diag_patch(REPO_ROOT)
    diag_patch_remote = f"{repo_dir}/{DEFAULT_STAGE2B_DIAG_PATCH_REL}"
    oracle_diag_dir = f"{remote_root}/oracle-llama-diag"
    oracle_diag_build = f"{oracle_diag_dir}/build"
    exporter_diag_bin = f"{remote_root}/glm5_stage2b_ref_export_diag"
    diag_compare_dir = f"{remote_root}/diag_compare"

    build_oracle_diag_cmd = (
        f"printf '%s  %s\\n' {shlex.quote(patch_sha)} {shlex.quote(diag_patch_remote)} | sha256sum -c - && "
        f"rm -rf {shlex.quote(oracle_diag_dir)} && mkdir -p {shlex.quote(oracle_diag_dir)} && "
        f"git -C {shlex.quote(oracle_diag_dir)} init -q && "
        f"git -C {shlex.quote(oracle_diag_dir)} fetch --depth 1 {shlex.quote(oracle['repo'])} {shlex.quote(oracle['revision'])} && "
        f"git -C {shlex.quote(oracle_diag_dir)} checkout -q --detach FETCH_HEAD && "
        f'test "$(git -C {shlex.quote(oracle_diag_dir)} rev-parse HEAD)" = {shlex.quote(oracle["revision"])} && '
        f"git -C {shlex.quote(oracle_diag_dir)} apply --check {shlex.quote(diag_patch_remote)} && "
        f"git -C {shlex.quote(oracle_diag_dir)} apply {shlex.quote(diag_patch_remote)} && "
        f"cmake -G Ninja -S {shlex.quote(oracle_diag_dir)} -B {shlex.quote(oracle_diag_build)} "
        f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={shlex.quote(cuda_arch)} {cmake_flags} && "
        f'cmake --build {shlex.quote(oracle_diag_build)} --target llama -j"$(nproc)" && '
        + _link_exporter_cmd(oracle_diag_dir, oracle_diag_build, exporter_diag_bin)
    )

    if stage == "causal-replay":
        c_ref_dir = f"{remote_root}/ref_f32_nommvq_ffn_norm"
        c_manifest = f"{c_ref_dir}/reference_manifest.json"
        c_counts = f"{remote_root}/oracle_counts_f32_nommvq.json"
        c_tar = f"{remote_root}/ref_f32_nommvq_ffn_norm_compact.tar.gz"
        c_report = f"{remote_root}/causal_replay_report.json"
        c_gate2_out = f"{remote_root}/gate2_causal_smoke.json"
        c_rt = f"{oracle['runtime_id']}+diag_f32_nommvq_vast_causal"
        c_c0_sha = "ce11111a9698c725c937525f1f8aa572687b7dd2e13627026c67fb7f3ccb6e3c"
        c_c0_counts = "637,2,33"
        step_a_validator_py = (
            "import hashlib,json,pathlib,sys\n"
            "def req(ok,m):\n"
            "  if not ok: raise SystemExit('STEP_A_VALIDATION_FAIL: '+m)\n"
            "cp,rd=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2])\n"
            "req(cp.is_file(),f'missing {cp}')\n"
            "c=json.load(open(cp))\n"
            "req(c.get('patch_id')=='realugbun_diag_no_mmvq_v1',str(c))\n"
            "req(c.get('force_cublas_compiled') is True,str(c))\n"
            "req(c.get('no_mmvq_env') is True,str(c))\n"
            "req(c.get('cublas_compute_type_env')=='f32',str(c))\n"
            "req(int(c.get('cublas_f32_quant_calls',0))>0,str(c))\n"
            "req(int(c.get('cublas_f16_calls',-1))==0 and int(c.get('cublas_f16_quant_calls',-1))==0,str(c))\n"
            "req(int(c.get('cublas_bf16_calls',-1))==0 and int(c.get('cublas_bf16_quant_calls',-1))==0,str(c))\n"
            "req(int(c.get('mmvq_total_calls',-1))==0 and int(c.get('mmvq_dense_calls',-1))==0 and int(c.get('mmvq_id_calls',-1))==0,str(c))\n"
            "req(int(c.get('mul_mat_id_fallback_calls',0))>0 and int(c.get('mul_mat_id_fallback_slices',0))>=int(c.get('mul_mat_id_fallback_calls',0)),str(c))\n"
            "mp=rd/'reference_manifest.json'\n"
            "req(mp.is_file(),f'missing {mp}')\n"
            "m=json.load(open(mp))\n"
            "req(m.get('positions_checked')==127,f\"pos={m.get('positions_checked')}\")\n"
            "req(m.get('moe_routing_probes_checked')==16,f\"probes={m.get('moe_routing_probes_checked')}\")\n"
            "req(m.get('greedy_decode_tokens')==64,f\"greedy={m.get('greedy_decode_tokens')}\")\n"
            "req(m.get('reference_ffn_norm_shape')==[16,42,4096],f\"shape={m.get('reference_ffn_norm_shape')}\")\n"
            "req(m.get('reference_routing_weights_paired_with_reference_routing') is True,'weights unpaired')\n"
            "def s256(p):\n"
            "  h=hashlib.sha256()\n"
            "  with open(p,'rb') as f:\n"
            "    for ch in iter(lambda:f.read(1<<20),b''): h.update(ch)\n"
            "  return h.hexdigest()\n"
            "reqs=[('prompt_ids_file','prompt_ids.i32','prompt_ids_sha256',512),"
            "('reference_logits_file','reference_logits.f32','reference_logits_sha256',78679040),"
            "('reference_routing_file','reference_routing.i32','reference_routing_sha256',21504),"
            "('reference_routing_scores_file','reference_routing_scores.f32','reference_routing_scores_sha256',774144),"
            "('reference_routing_logits_file','reference_routing_logits.f32','reference_routing_logits_sha256',774144),"
            "('reference_routing_weights_file','reference_routing_weights.f32','reference_routing_weights_sha256',21504),"
            "('reference_ffn_norm_file','reference_ffn_norm.f32','reference_ffn_norm_sha256',11010048),"
            "('reference_greedy_tokens_file','reference_greedy_tokens.i32','reference_greedy_tokens_sha256',256)]\n"
            "for fk,fn,sk,eb in reqs:\n"
            "  req(m.get(fk)==fn,f'{fk}!={fn}')\n"
            "  p=rd/fn\n"
            "  req(p.is_file(),f'missing {p}')\n"
            "  req(p.stat().st_size==eb,f'size {fn} got={p.stat().st_size} want={eb}')\n"
            "  req(s256(p)==m.get(sk),f'sha {fn}')\n"
            "print('F32_NOMMVQ_DISPATCH_AND_STEP_A_MANIFEST_VERIFIED')\n"
        )
        c_compact_files = (
            "reference_manifest.json prompt_ids.i32 reference_routing.i32 "
            "reference_routing_scores.f32 reference_routing_logits.f32 "
            "reference_routing_weights.f32 reference_ffn_norm.f32 reference_greedy_tokens.i32"
        )
        causal_step_a_cmd = (
            f"mkdir -p {shlex.quote(c_ref_dir)} && "
            f"env GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 GGML_CUDA_NO_MMVQ=1 "
            f"GGML_CUDA_DIAG_COUNTS_PATH={shlex.quote(c_counts)} "
            f"{shlex.quote(exporter_diag_bin)} --contract-pin {shlex.quote(contract_pin)} "
            f"--model {shlex.quote(model_dir)} --output-dir {shlex.quote(c_ref_dir)} "
            f"--runtime-id {shlex.quote(c_rt)} --oracle-revision {shlex.quote(oracle['revision'])} "
            f'--n-gpu-layers {int(oracle["eval_params"]["n_gpu_layers"])} --threads "$(nproc)" '
            f"--export-ffn-norm --skip-tool-thinking --no-mmap && "
            f"python3 -I -c {shlex.quote(step_a_validator_py)} {shlex.quote(c_counts)} {shlex.quote(c_ref_dir)} && "
            f"tar -czf {shlex.quote(c_tar)} -C {shlex.quote(c_ref_dir)} {c_compact_files}"
        )
        causal_step_b_cmd = (
            f"{shlex.quote(bin_path)} --mode maya-xs --diagnostic-smoke --decode-tokens 64 "
            f"--expect-tier-mode all-hot --model {shlex.quote(model_dir)} --pin-json {shlex.quote(pin_json)} "
            f"--expert-profile {shlex.quote(expert_profile)} --maya-tools-template {shlex.quote(tools_tpl)} "
            f"--tokenizer-json {shlex.quote(tok_dest)} "
            f"--causal-replay-manifest {shlex.quote(c_manifest)} "
            f"--causal-replay-out {shlex.quote(c_report)} "
            f"--causal-expect-c0-routing-sha256 {shlex.quote(c_c0_sha)} "
            f"--causal-expect-c0-counts {shlex.quote(c_c0_counts)} "
            f"--output {shlex.quote(c_gate2_out)}"
        )
        return {
            "stage": "causal-replay",
            "remote_root": remote_root,
            "repo_dir": repo_dir,
            "maya_dir": maya_dir,
            "expert_profile": expert_profile,
            "model_dir": model_dir,
            "build_dir": build_dir,
            "oracle_diag_dir": oracle_diag_dir,
            "diag_patch_sha256": patch_sha,
            "ref_manifest": c_manifest,
            "download_commands": download_steps,
            "install_deps": install_deps,
            "download_tokenizer": download_tokenizer_cmd,
            "cmake_configure": cmake_configure,
            "cmake_build": cmake_build,
            "cpu_prep": cpu_prep_cmd,
            "build_oracle_diag": build_oracle_diag_cmd,
            "causal_step_a_export": causal_step_a_cmd,
            "causal_step_b_replay": causal_step_b_cmd,
            "artifacts": [c_report, c_counts, c_gate2_out, c_manifest, c_tar],
        }

    compact_files = (
        "reference_manifest.json prompt_ids.i32 reference_routing.i32 "
        "reference_routing_scores.f32 reference_greedy_tokens.i32 "
        "tool_thinking_prompt_ids.i32 reference_tool_thinking_tokens.i32"
    )
    diag_arm_specs = [
        ("f32_cublas", "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 GGML_CUDA_NO_MMVQ=0"),
        ("default_nommvq", "-u GGML_CUDA_CUBLAS_COMPUTE_TYPE GGML_CUDA_NO_MMVQ=1"),
        ("f32_nommvq", "GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 GGML_CUDA_NO_MMVQ=1"),
    ]
    diag_export_cmds: dict[str, str] = {}
    diag_ref_flags: list[str] = []
    diag_artifacts: list[str] = []
    for arm_name, env_spec in diag_arm_specs:
        d_dir = f"{remote_root}/ref_bundle_{arm_name}"
        d_manifest = f"{d_dir}/reference_manifest.json"
        d_counts = f"{remote_root}/oracle_counts_{arm_name}.json"
        d_tar = f"{remote_root}/ref_bundle_{arm_name}_compact.tar.gz"
        d_cmp = f"{diag_compare_dir}/diag_compare_{arm_name}.json"
        d_rt = f"{oracle['runtime_id']}+diag_{arm_name}"
        diag_export_cmds[f"stage2b_ref_export_{arm_name}"] = (
            f"env {env_spec} GGML_CUDA_DIAG_COUNTS_PATH={shlex.quote(d_counts)} "
            f"{shlex.quote(exporter_diag_bin)} --contract-pin {shlex.quote(contract_pin)} "
            f"--model {shlex.quote(model_dir)} --output-dir {shlex.quote(d_dir)} "
            f"--runtime-id {shlex.quote(d_rt)} --oracle-revision {shlex.quote(oracle['revision'])} "
            f'--n-gpu-layers {int(oracle["eval_params"]["n_gpu_layers"])} --threads "$(nproc)" && '
            f"test -f {shlex.quote(d_counts)} && "
            f"tar -czf {shlex.quote(d_tar)} -C {shlex.quote(d_dir)} {compact_files}"
        )
        diag_ref_flags.append(f"--diag-reference {shlex.quote(f'{arm_name}={d_manifest}')}")
        diag_artifacts.extend([d_cmp, d_counts, d_tar])

    diag_arm1_cmd = (
        f"{shlex.quote(bin_path)} --mode maya-xs "
        f"--model {shlex.quote(model_dir)} --pin-json {shlex.quote(pin_json)} "
        f"--reference-manifest {shlex.quote(ref_manifest)} --tokenizer-json {shlex.quote(tok_dest)} "
        f"--maya-tools-template {shlex.quote(tools_tpl)} --expert-profile {shlex.quote(expert_profile)} "
        f"--kv-mode bf16 --vram-budget-mb 76000 --expect-tier-mode all-hot "
        f"--max-ctx 512 --decode-tokens 64 "
        f"--diag-dump-dir {shlex.quote(native_dump_dir)} "
        f"--diag-compare-dir {shlex.quote(diag_compare_dir)} "
        + " ".join(diag_ref_flags)
        + f" --output {shlex.quote(arm1_report)}"
    )
    return {
        "stage": "2b-diag",
        "remote_root": remote_root,
        "repo_dir": repo_dir,
        "maya_dir": maya_dir,
        "expert_profile": expert_profile,
        "model_dir": model_dir,
        "build_dir": build_dir,
        "oracle_dir": oracle_dir,
        "oracle_diag_dir": oracle_diag_dir,
        "diag_patch_sha256": patch_sha,
        "ref_manifest": ref_manifest,
        "ref_primary_tar": ref_primary_tar,
        "download_commands": download_steps,
        "install_deps": install_deps,
        "download_tokenizer": download_tokenizer_cmd,
        "cmake_configure": cmake_configure,
        "cmake_build": cmake_build,
        "cpu_prep": cpu_prep_cmd,
        "build_oracle": build_oracle_cmd,
        "build_oracle_diag": build_oracle_diag_cmd,
        "stage2b_ref_export_primary": ref_export_cmd,
        **diag_export_cmds,
        "stage2b_diag_arm1_allhot": diag_arm1_cmd,
        "artifacts": [arm1_report, ref_manifest, ref_primary_tar, *diag_artifacts, *native_dump_artifacts],
    }


def _extract_credit_usd_optional(user_json: dict[str, Any]) -> float | None:
    for key in ("credit", "balance"):
        val = user_json.get(key)
        if val is not None:
            return float(val)
    return None


def _extract_credit_usd(user_json: dict[str, Any]) -> float:
    credit = _extract_credit_usd_optional(user_json)
    return credit if credit is not None else 0.0


def query_vast_user_and_offers(
    exec_fn: Callable[..., CmdResult] = default_exec,
    search_query: str = DEFAULT_SEARCH_QUERY,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    u_res = exec_fn(["vastai", "show", "user", "--raw"], timeout=60)
    if u_res.returncode != 0:
        raise RuntimeError(f"vastai show user failed ({u_res.returncode}): {u_res.stderr.strip()}")
    user_json = json.loads(u_res.stdout)

    o_res = exec_fn(
        ["vastai", "search", "offers", search_query, "--storage", str(int(DISK_GB_DEFAULT)), "--raw"],
        timeout=60,
    )
    if o_res.returncode != 0:
        raise RuntimeError(f"vastai search offers failed ({o_res.returncode}): {o_res.stderr.strip()}")
    offers = json.loads(o_res.stdout)
    return user_json, offers


def evaluate_offers(
    offers: list[dict[str, Any]],
    *,
    primary_weights_bytes: int,
    hard_cap_usd: float,
    max_lifetime_minutes: int,
    disk_gb: float,
    other_ingress_gb: float,
    egress_gb: float,
    safety_buffer_usd: float,
    account_credit_usd: float | None,
    excluded_host_ips: tuple[str, ...] | list[str] | set[str] | None = DEFAULT_EXCLUDED_HOST_IPS,
    excluded_machine_ids: tuple[int, ...] | list[int] | set[int] | None = DEFAULT_EXCLUDED_MACHINE_IDS,
    excluded_host_ids: tuple[int, ...] | list[int] | set[int] | None = DEFAULT_EXCLUDED_HOST_IDS,
    max_driver_version: str | None = None,
    require_pro6000_sm120a: bool = False,
    prefer_machine_id: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for offer in offers:
        b = compute_contract_budget(
            offer,
            primary_weights_bytes=primary_weights_bytes,
            hard_cap_usd=hard_cap_usd,
            max_lifetime_minutes=max_lifetime_minutes,
            disk_gb=disk_gb,
            other_ingress_gb=other_ingress_gb,
            egress_gb=egress_gb,
            safety_buffer_usd=safety_buffer_usd,
            account_credit_usd=account_credit_usd,
            excluded_host_ips=excluded_host_ips,
            excluded_machine_ids=excluded_machine_ids,
            excluded_host_ids=excluded_host_ids,
            max_driver_version=max_driver_version,
            require_pro6000_sm120a=require_pro6000_sm120a,
        )
        if b["accepted"]:
            accepted.append(b)
        else:
            rejected.append(b)
    accepted.sort(
        key=lambda r: (
            0 if (prefer_machine_id is not None and r.get("machine_id") == prefer_machine_id) else 1,
            r["worst_case_all_in_usd"],
            r["est_download_min"],
            str(r["offer_id"]),
        )
    )
    rejected.sort(key=lambda r: (len(r["reject_reasons"]), str(r["offer_id"])))
    return accepted, rejected


def _clamped_teardown_timeout(
    cap_s: float,
    *,
    clock_fn: Callable[[], float],
    deadline_monotonic: float | None,
) -> int | None:
    """Return integer timeout clamped to remaining teardown deadline, or None if exhausted."""
    if deadline_monotonic is None:
        return max(1, int(cap_s))
    rem = float(deadline_monotonic) - float(clock_fn())
    if rem < 1.0:
        return None
    return max(1, int(min(float(cap_s), rem)))


def _clamped_teardown_sleep(
    interval_s: float,
    *,
    clock_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    deadline_monotonic: float | None,
) -> bool:
    """Sleep at most remaining teardown budget; return False if deadline is exhausted."""
    if deadline_monotonic is None:
        if interval_s > 0.0:
            sleep_fn(interval_s)
        return True
    rem = float(deadline_monotonic) - float(clock_fn())
    if rem <= 0.0:
        return False
    dt = min(float(interval_s), rem)
    if dt > 0.0:
        sleep_fn(dt)
    return (float(deadline_monotonic) - float(clock_fn())) > 0.0


def _try_parse_json_dict(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _classify_destroy_response(res: CmdResult) -> tuple[str, str | None]:
    """Verify destroy outcome across stdout and stderr; treat silent rc=0 CLI output as unconfirmed."""
    stdout_text = res.stdout.strip()
    stderr_text = res.stderr.strip()
    stdout_obj = _try_parse_json_dict(stdout_text)
    stderr_obj = _try_parse_json_dict(stderr_text)

    if stderr_obj is not None:
        sc = stderr_obj.get("status_code")
        if stderr_obj.get("error") is True and sc == 404 and not stdout_text:
            return "not_found", "vast_raw_http_404"
        if (
            bool(stderr_obj.get("error"))
            or stderr_obj.get("success") is False
            or (sc is not None and not (isinstance(sc, int) and not isinstance(sc, bool) and 200 <= sc < 300))
        ):
            detail = sc if sc is not None else (stderr_obj.get("msg") or "error")
            return "error", f"destroy_stderr_error:{detail}"

    if stdout_obj is not None:
        sc = stdout_obj.get("status_code")
        if (
            stdout_obj.get("success") is False
            or bool(stdout_obj.get("error"))
            or (sc is not None and not (isinstance(sc, int) and not isinstance(sc, bool) and 200 <= sc < 300))
        ):
            if sc == 404 and stdout_obj.get("success") is not True:
                return "not_found", "vast_stdout_http_404"
            detail = sc if sc is not None else (stdout_obj.get("msg") or "error")
            return "error", f"destroy_stdout_error:{detail}"

    if stderr_text:
        low_err = stderr_text.lower()
        if (
            stderr_obj is None
            and stdout_obj is None
            and ("no such instance" in low_err or "instance not found" in low_err)
            and not any(code in stderr_text for code in ("500", "502", "503", "504", "429"))
        ):
            return "not_found", "destroy_stderr_not_found"
        return "error", f"destroy_nonempty_stderr:{stderr_text[:120]}"

    if res.returncode != 0:
        low_out = stdout_text.lower()
        if (
            stdout_obj is None
            and ("no such instance" in low_out or "instance not found" in low_out)
            and not any(code in stdout_text for code in ("500", "502", "503", "504", "429"))
        ):
            return "not_found", "destroy_stdout_not_found"
        return "error", f"destroy_rc_{res.returncode}"

    # Installed Vast CLI destroy__instance discards destroy_instance_impl's JSON return, so rc=0 with empty
    # stdout/stderr occurs identically for success=true and silent soft-declines; require target detail proof.
    if stdout_text == "":
        return "silent_unconfirmed", "vast_cli_rc0_empty_unconfirmed"
    if stdout_obj is not None:
        if stdout_obj.get("success") is True:
            return "accepted", "vast_json_ok"
        return "silent_unconfirmed", "vast_json_without_success_true"
    if "error" in stdout_text.lower() or "failed" in stdout_text.lower():
        return "error", f"destroy_stdout_text_error:{stdout_text[:120]}"
    return "silent_unconfirmed", "destroy_stdout_unconfirmed_text"


def _classify_instance_detail_response(res: CmdResult, instance_id: int) -> tuple[str, str]:
    """Classify `vastai show instance <id> --raw` for conflicting teardown cross-checks."""
    stdout_text = res.stdout.strip()
    stderr_text = res.stderr.strip()
    stderr_obj = _try_parse_json_dict(stderr_text)

    if stderr_obj is not None:
        if stderr_obj.get("error") is True and stderr_obj.get("status_code") == 404 and not stdout_text:
            return "absent", "vast_raw_http_404"
        detail = stderr_obj.get("status_code") or stderr_text[:120]
        return "unavailable", f"detail_stderr_error:{detail}"

    if stderr_text:
        return "unavailable", f"detail_nonempty_stderr:{stderr_text[:120]}"

    if res.returncode != 0 or not stdout_text:
        return "unavailable", f"detail_rc_{res.returncode}_empty"

    try:
        parsed = json.loads(stdout_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return "unavailable", "detail_invalid_json"

    if (
        parsed is None
        or parsed == {}
        or parsed == []
        or (isinstance(parsed, dict) and set(parsed.keys()) == {"instances"} and parsed["instances"] in (None, [], {}))
    ):
        return "absent", "vast_detail_null_or_empty"

    if isinstance(parsed, dict):
        if bool(parsed.get("error")) or parsed.get("success") is False:
            detail = parsed.get("status_code") or parsed.get("msg") or "error"
            return "unavailable", f"detail_stdout_error:{detail}"
        if parsed.get("id") is not None:
            try:
                obs_id = int(parsed["id"])
            except (TypeError, ValueError):
                return "unavailable", f"detail_invalid_id:{parsed.get('id')!r}"
            if obs_id != int(instance_id):
                return "unavailable", f"detail_id_mismatch:{obs_id}!={instance_id}"
        status = parsed.get("actual_status") or parsed.get("cur_state") or "present"
        return "live", f"status={status}"

    return "unavailable", f"detail_unexpected_type:{type(parsed).__name__}"


def destroy_instance_verified(
    instance_id: int,
    *,
    run_label: str | None = None,
    exec_fn: Callable[..., CmdResult] = default_exec,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    create_t0: float | None = None,
    deadline_monotonic: float | None = None,
    max_attempts: int = 8,
    poll_attempts: int = 12,
    poll_interval_s: float = 5.0,
    consecutive_absent_required: int = DESTROY_CONSECUTIVE_ABSENT_REQUIRED,
) -> dict[str, Any]:
    """Destroy a Vast instance noninteractively and confirm absence with per-ID proof on silent CLI replies."""
    t0 = float(clock_fn()) if create_t0 is None else float(create_t0)
    destroy_rc = -1
    destroy_stdout = ""
    destroy_stderr = ""
    destroy_attempt_timestamps_s: list[float] = []
    deadline_exceeded = False
    destroy_acknowledged = False
    destroy_silent_unconfirmed = False
    destroy_state = "not_attempted"
    destroy_reason: str | None = None
    detail_crosscheck: dict[str, Any] | None = None
    attempts_done = 0

    def _issue_destroy_attempt() -> bool:
        nonlocal destroy_rc, destroy_stdout, destroy_stderr, deadline_exceeded
        nonlocal destroy_acknowledged, destroy_silent_unconfirmed, destroy_state, destroy_reason, attempts_done
        c_timeout = _clamped_teardown_timeout(30.0, clock_fn=clock_fn, deadline_monotonic=deadline_monotonic)
        if c_timeout is None:
            deadline_exceeded = True
            return False
        if run_label is not None:
            row, reason = _read_instance_row(instance_id, exec_fn, c_timeout)
            state, ownership_reason = _verify_instance_ownership(row or {}, expected_id=instance_id, run_label=run_label)
            if state != "verified":
                destroy_state = "already_absent" if reason == "detail_absent" else "ownership_unverified"
                destroy_reason = reason or ownership_reason
                destroy_acknowledged = False
                destroy_silent_unconfirmed = False
                return False
            c_timeout = _clamped_teardown_timeout(30.0, clock_fn=clock_fn, deadline_monotonic=deadline_monotonic)
            if c_timeout is None:
                deadline_exceeded = True
                return False
        destroy_attempt_timestamps_s.append(round(float(clock_fn()) - t0, 2))
        attempts_done += 1
        try:
            res = exec_fn(["vastai", "destroy", "instance", str(instance_id), "-y", "--raw"], timeout=c_timeout)
            destroy_rc = res.returncode
            destroy_stdout = res.stdout.strip()
            destroy_stderr = res.stderr.strip()
            destroy_state, destroy_reason = _classify_destroy_response(res)
            destroy_acknowledged = destroy_state in {"accepted", "not_found"}
            destroy_silent_unconfirmed = destroy_state == "silent_unconfirmed"
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            destroy_state = "error"
            destroy_reason = f"{type(exc).__name__}: {exc}"[:160]
            destroy_stderr = f"{type(exc).__name__}: {exc}"
            destroy_acknowledged = False
            destroy_silent_unconfirmed = False
        return True

    while attempts_done < max_attempts:
        if not _issue_destroy_attempt():
            break
        if destroy_acknowledged or destroy_silent_unconfirmed:
            break
        if attempts_done < max_attempts:
            if not _clamped_teardown_sleep(
                min(poll_interval_s, 2.0 * attempts_done),
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
                deadline_monotonic=deadline_monotonic,
            ):
                deadline_exceeded = True
                break

    confirmed_absent = False
    absent_streak = 0
    polls = 0
    last_instances_stdout = ""
    need_streak = max(1, int(consecutive_absent_required))
    if not deadline_exceeded:
        for poll in range(1, poll_attempts + 1):
            p_timeout = _clamped_teardown_timeout(30.0, clock_fn=clock_fn, deadline_monotonic=deadline_monotonic)
            if p_timeout is None:
                deadline_exceeded = True
                break
            polls = poll
            list_missing_id = False
            list_present_id = False
            try:
                s_res = exec_fn(["vastai", "show", "instances", "--raw"], timeout=p_timeout)
                last_instances_stdout = s_res.stdout.strip()
                if s_res.returncode == 0 and s_res.stdout.strip() and not s_res.stderr.strip():
                    rows = json.loads(s_res.stdout)
                    if isinstance(rows, list):
                        ids = {int(r["id"]) for r in rows if isinstance(r, dict) and "id" in r}
                        if int(instance_id) not in ids:
                            absent_streak += 1
                            list_missing_id = True
                        else:
                            absent_streak = 0
                            list_present_id = True
                    else:
                        absent_streak = 0
                        last_instances_stdout = f"invalid_instances_type: {type(rows).__name__}"
                else:
                    absent_streak = 0
                    if s_res.stderr.strip():
                        last_instances_stdout = f"stderr: {s_res.stderr.strip()}"
            except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, ValueError) as exc:
                absent_streak = 0
                last_instances_stdout = f"poll_error: {type(exc).__name__}: {exc}"

            if list_missing_id and absent_streak >= need_streak:
                if destroy_acknowledged:
                    confirmed_absent = True
                    break
                # Destroy was unacknowledged (explicit error or silent rc=0 CLI reply): verify per-ID target state.
                d_timeout = _clamped_teardown_timeout(30.0, clock_fn=clock_fn, deadline_monotonic=deadline_monotonic)
                if d_timeout is None:
                    deadline_exceeded = True
                    detail_crosscheck = {
                        "checked": False,
                        "status": "teardown_timeout",
                        "detail": "deadline_exhausted_before_detail_crosscheck",
                    }
                    break
                try:
                    d_res = exec_fn(
                        ["vastai", "show", "instance", str(instance_id), "--raw"],
                        timeout=d_timeout,
                    )
                    d_status, d_reason = _classify_instance_detail_response(d_res, int(instance_id))
                except (subprocess.TimeoutExpired, OSError) as exc:
                    d_status = "unavailable"
                    d_reason = f"{type(exc).__name__}: {exc}"[:200]
                detail_crosscheck = {
                    "checked": True,
                    "status": d_status,
                    "reason": d_reason,
                    "elapsed_s": round(float(clock_fn()) - t0, 2),
                }
                if (destroy_silent_unconfirmed or destroy_state == "already_absent") and d_status == "absent":
                    confirmed_absent = True
                    break
                if d_status == "live":
                    absent_streak = 0
                    if destroy_silent_unconfirmed and attempts_done < max_attempts and poll < poll_attempts:
                        if not _clamped_teardown_sleep(
                            min(poll_interval_s, 2.0 * attempts_done),
                            clock_fn=clock_fn,
                            sleep_fn=sleep_fn,
                            deadline_monotonic=deadline_monotonic,
                        ):
                            deadline_exceeded = True
                            break
                        if not _issue_destroy_attempt():
                            break
                        if destroy_acknowledged or destroy_silent_unconfirmed:
                            continue
                break

            if list_present_id and destroy_silent_unconfirmed and poll % 2 == 0 and attempts_done < max_attempts and poll < poll_attempts:
                if not _clamped_teardown_sleep(
                    min(poll_interval_s, 2.0 * attempts_done),
                    clock_fn=clock_fn,
                    sleep_fn=sleep_fn,
                    deadline_monotonic=deadline_monotonic,
                ):
                    deadline_exceeded = True
                    break
                if not _issue_destroy_attempt():
                    break
                continue

            if poll < poll_attempts:
                if not _clamped_teardown_sleep(
                    poll_interval_s,
                    clock_fn=clock_fn,
                    sleep_fn=sleep_fn,
                    deadline_monotonic=deadline_monotonic,
                ):
                    deadline_exceeded = True
                    break

    if confirmed_absent:
        ownership_status = "confirmed_absent"
    elif deadline_exceeded:
        ownership_status = "unresolved_teardown_timeout"
    else:
        ownership_status = "unresolved_destroy_unconfirmed"

    return {
        "instance_id": int(instance_id),
        "destroy_command": f"vastai destroy instance {instance_id} -y --raw",
        "destroy_returncode": destroy_rc,
        "destroy_stdout": destroy_stdout,
        "destroy_stderr": destroy_stderr,
        "destroy_acknowledged": destroy_acknowledged,
        "destroy_silent_unconfirmed": destroy_silent_unconfirmed,
        "destroy_state": destroy_state,
        "destroy_reason": destroy_reason,
        "destroy_attempts": len(destroy_attempt_timestamps_s),
        "destroy_attempt_timestamps_s": destroy_attempt_timestamps_s,
        "first_destroy_elapsed_s": destroy_attempt_timestamps_s[0] if destroy_attempt_timestamps_s else None,
        "detail_crosscheck": detail_crosscheck,
        "confirmed_absent": confirmed_absent,
        "ownership_status": ownership_status,
        "followup_required": not confirmed_absent,
        "teardown_deadline_exceeded": deadline_exceeded,
        "absent_streak": absent_streak,
        "poll_attempts": polls,
        "last_instances_snapshot": last_instances_stdout[:1024],
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }


def reconcile_ambiguous_creation(
    run_label: str,
    *,
    definite_rejection: bool = False,
    rejection_evidence: str | None = None,
    exec_fn: Callable[..., CmdResult] = default_exec,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    create_t0: float | None = None,
    deadline_monotonic: float | None = None,
    max_polls: int = RECONCILE_MAX_POLLS,
    poll_interval_s: float = RECONCILE_POLL_INTERVAL_S,
    consecutive_clean_required: int = RECONCILE_CONSECUTIVE_CLEAN_REQUIRED,
) -> dict[str, Any]:
    """Reconcile delayed provider visibility after ambiguous create failure strictly by exact run_label."""
    t0 = float(clock_fn()) if create_t0 is None else float(create_t0)
    discovered_orphans: list[int] = []
    orphan_teardowns: list[dict[str, Any]] = []
    destroy_attempt_timestamps_s: list[float] = []
    clean_streak = 0
    polls = 0
    need_clean = max(1, int(consecutive_clean_required))
    poll = 0
    end_poll = max(need_clean, int(max_polls))
    max_extended_polls = end_poll + need_clean * 4
    confirmed_absent = False
    deadline_exceeded = False
    last_snapshot = ""

    while poll < end_poll:
        poll += 1
        s_timeout = _clamped_teardown_timeout(30.0, clock_fn=clock_fn, deadline_monotonic=deadline_monotonic)
        if s_timeout is None:
            deadline_exceeded = True
            break
        polls = poll
        poll_ok = False
        rows: list[Any] = []
        try:
            s_res = exec_fn(["vastai", "show", "instances", "--raw"], timeout=s_timeout)
            last_snapshot = s_res.stdout.strip()[:1024]
            if s_res.returncode == 0 and s_res.stdout.strip() and not s_res.stderr.strip():
                parsed = json.loads(s_res.stdout)
                if isinstance(parsed, list):
                    rows = parsed
                    poll_ok = True
            elif s_res.stderr.strip():
                last_snapshot = f"reconcile_stderr: {s_res.stderr.strip()[:1024]}"
        except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, ValueError) as exc:
            last_snapshot = f"reconcile_poll_error: {type(exc).__name__}: {exc}"

        if not poll_ok:
            clean_streak = 0
            if poll < end_poll:
                if not _clamped_teardown_sleep(
                    poll_interval_s,
                    clock_fn=clock_fn,
                    sleep_fn=sleep_fn,
                    deadline_monotonic=deadline_monotonic,
                ):
                    deadline_exceeded = True
                    break
            continue

        owned_now: list[int] = []
        for r in rows:
            if not isinstance(r, dict) or "id" not in r:
                continue
            try:
                rid = int(r["id"])
            except (TypeError, ValueError):
                continue
            if rid > 0 and str(r.get("label") or "") == run_label:
                owned_now.append(rid)

        owned_now = list(dict.fromkeys(owned_now))
        if owned_now:
            clean_streak = 0
            for oid in owned_now:
                if oid not in discovered_orphans:
                    discovered_orphans.append(oid)
                td = destroy_instance_verified(
                    oid,
                    run_label=run_label,
                    exec_fn=exec_fn,
                    sleep_fn=sleep_fn,
                    clock_fn=clock_fn,
                    create_t0=t0,
                    deadline_monotonic=deadline_monotonic,
                )
                orphan_teardowns.append(td)
                destroy_attempt_timestamps_s.extend(td.get("destroy_attempt_timestamps_s") or [])
                if td.get("teardown_deadline_exceeded"):
                    deadline_exceeded = True
                    break
            if deadline_exceeded:
                break
            end_poll = min(max_extended_polls, max(end_poll, poll + need_clean))
        else:
            clean_streak += 1
            # Clean list polls alone cannot prove non-creation after an ambiguous create
            # without positive authoritative proof (definite rejection or destroyed orphan).
            has_authoritative_proof = bool(definite_rejection) or bool(orphan_teardowns)
            if (
                clean_streak >= need_clean
                and has_authoritative_proof
                and all(bool(t.get("confirmed_absent")) for t in orphan_teardowns)
            ):
                confirmed_absent = True
                break

        if poll < end_poll:
            if not _clamped_teardown_sleep(
                poll_interval_s,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
                deadline_monotonic=deadline_monotonic,
            ):
                deadline_exceeded = True
                break

    if confirmed_absent:
        ownership_status = "confirmed_absent"
    elif deadline_exceeded:
        ownership_status = "unresolved_teardown_timeout"
    elif any(not bool(t.get("confirmed_absent")) for t in orphan_teardowns):
        ownership_status = "unresolved_destroy_unconfirmed"
    else:
        ownership_status = "unresolved_ambiguous_creation"

    followup_required = not confirmed_absent
    followup_run_label = run_label if followup_required else None
    followup_guidance = (
        f"Re-check vastai show instances --raw for exact label {run_label!r} and destroy any matching instance; "
        "do not rent a new contract until resolved."
        if followup_required
        else None
    )

    destroy_attempt_timestamps_s = sorted(destroy_attempt_timestamps_s)
    base: dict[str, Any] = dict(orphan_teardowns[-1]) if orphan_teardowns else {}
    base.update(
        {
            "instance_id": discovered_orphans[-1] if discovered_orphans else None,
            "discovered_orphan_ids": discovered_orphans,
            "orphan_teardowns": orphan_teardowns,
            "destroy_attempt_timestamps_s": destroy_attempt_timestamps_s,
            "first_destroy_elapsed_s": destroy_attempt_timestamps_s[0] if destroy_attempt_timestamps_s else None,
            "reconciliation_polls": polls,
            "clean_streak": clean_streak,
            "confirmed_absent": confirmed_absent,
            "ownership_status": ownership_status,
            "teardown_deadline_exceeded": deadline_exceeded,
            "create_definitely_rejected": bool(definite_rejection),
            "create_rejection_evidence": rejection_evidence,
            "followup_required": followup_required,
            "followup_run_label": followup_run_label,
            "followup_guidance": followup_guidance,
            "last_instances_snapshot": last_snapshot,
            "verified_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    return base


def estimate_live_instance_spend_usd(
    info: dict[str, Any],
    *,
    elapsed_s: float,
    offer_budget: dict[str, Any],
) -> float:
    """Estimate accrued spend for THIS instance only using show-instance telemetry."""
    dph_total = float(info.get("dph_total") if info.get("dph_total") is not None else offer_budget["hourly_usd"])
    uptime_h = max(float(info.get("uptime_mins") or 0.0) / 60.0, max(0.0, elapsed_s) / 3600.0)
    down_gb = float(info.get("inet_down_billed") or 0.0) / 1e6  # Vast reports inet_down_billed in KB
    up_gb = float(info.get("inet_up_billed") or 0.0) / 1e6
    down_cost = float(
        info.get("inet_down_cost") if info.get("inet_down_cost") is not None else offer_budget["inet_down_cost"]
    )
    up_cost = float(
        info.get("inet_up_cost") if info.get("inet_up_cost") is not None else offer_budget["inet_up_cost"]
    )
    return (dph_total * uptime_h) + (down_gb * down_cost) + (up_gb * up_cost)


def query_instance_invoice_usd(
    instance_ids: list[int],
    *,
    run_label: str | None = None,
    exec_fn: Callable[..., CmdResult] = default_exec,
    timeout_fn: Callable[[float], int | None] | None = None,
    max_pages: int = 5,
) -> dict[str, Any]:
    """Query `vastai show invoices-v1` and sum charges belonging solely to `instance_ids` / `run_label`."""
    clean_ids = sorted({int(i) for i in instance_ids if i is not None})
    if not clean_ids and not run_label:
        return {
            "query_ok": True,
            "source": "invoices-v1",
            "instance_invoice_usd": 0.0,
            "matched_records": [],
        }

    target_sources = {f"instance-{i}" for i in clean_ids}
    matched: list[dict[str, Any]] = []
    next_token: str | None = None
    seen_tokens: set[str] = set()

    for _page in range(max_pages):
        q_timeout = 30
        if timeout_fn is not None:
            clamped = timeout_fn(30.0)
            if clamped is None:
                return {
                    "query_ok": False,
                    "source": "invoices-v1",
                    "instance_invoice_usd": None,
                    "error": "skipped_after_teardown_deadline",
                    "matched_records": matched,
                }
            q_timeout = clamped
        cmd = ["vastai", "show", "invoices-v1", "--charges", "-ct", "instance", "--latest-first", "-l", "100", "--raw"]
        if next_token:
            cmd.extend(["--next-token", next_token])
        try:
            res = exec_fn(cmd, timeout=q_timeout)
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            return {
                "query_ok": False,
                "source": "invoices-v1",
                "instance_invoice_usd": None,
                "error": f"{type(exc).__name__}: {exc}",
                "matched_records": matched,
            }
        if res.returncode != 0 or not res.stdout.strip():
            return {
                "query_ok": False,
                "source": "invoices-v1",
                "instance_invoice_usd": None,
                "error": f"rc={res.returncode}: {res.stderr.strip() or 'empty output'}",
                "matched_records": matched,
            }
        try:
            payload = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            return {
                "query_ok": False,
                "source": "invoices-v1",
                "instance_invoice_usd": None,
                "error": f"json_decode_error: {exc}",
                "matched_records": matched,
            }

        if isinstance(payload, dict):
            rows = payload.get("results")
            if rows is None:
                rows = payload.get("invoices")
            if not isinstance(rows, list):
                return {
                    "query_ok": False,
                    "source": "invoices-v1",
                    "instance_invoice_usd": None,
                    "error": "unexpected invoices-v1 payload shape",
                    "matched_records": matched,
                }
            raw_next = payload.get("next_token")
            cand_next = str(raw_next) if raw_next else None
        elif isinstance(payload, list):
            rows = payload
            cand_next = None
        else:
            return {
                "query_ok": False,
                "source": "invoices-v1",
                "instance_invoice_usd": None,
                "error": f"unexpected payload type: {type(payload).__name__}",
                "matched_records": matched,
            }

        for row in rows:
            if not isinstance(row, dict):
                continue
            src = str(row.get("source") or "")
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            lbl = str(meta.get("label") or "")
            id_match = src in target_sources
            if not id_match and row.get("instance_id") is not None:
                id_match = int(row["instance_id"]) in clean_ids
            lbl_match = bool(run_label) and lbl == run_label
            if id_match or lbl_match:
                matched.append(
                    {
                        "source": src,
                        "amount": float(row.get("amount") or 0.0),
                        "description": row.get("description"),
                        "start": row.get("start"),
                        "end": row.get("end"),
                        "label": lbl or None,
                    }
                )

        if not cand_next or cand_next in seen_tokens:
            break
        seen_tokens.add(cand_next)
        next_token = cand_next

    total = round(sum(float(m["amount"]) for m in matched), 6)
    return {
        "query_ok": True,
        "source": "invoices-v1",
        "instance_invoice_usd": total,
        "matched_records": matched,
    }


def _parse_ssh_url(raw_url: str) -> tuple[str, int]:
    text = raw_url.strip().strip('"')
    m = re.search(r"ssh://(?:([^@]+)@)?([^:/\s]+):(\d+)", text)
    if not m:
        raise RuntimeError(f"Unrecognized vastai ssh-url output: {raw_url!r}")
    user = m.group(1) or "root"
    host = m.group(2)
    port = int(m.group(3))
    return f"{user}@{host}", port


def _resolve_ssh_identity_file(ssh_identity_file: Path | None = None) -> Path:
    """Resolve explicit or default SSH private key path, failing closed if missing."""
    if ssh_identity_file is not None:
        p = Path(ssh_identity_file).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Configured --ssh-identity-file not found: {p}")
        return p
    env_val = os.environ.get("VAST_SSH_IDENTITY_FILE", "").strip()
    if env_val:
        p = Path(env_val).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Configured VAST_SSH_IDENTITY_FILE not found: {p}")
        return p
    default_path = Path(DEFAULT_SSH_IDENTITY_FILE).expanduser()
    if not default_path.is_file():
        raise FileNotFoundError(
            f"Default SSH identity file not found: {default_path} "
            "(pass --ssh-identity-file or set VAST_SSH_IDENTITY_FILE)"
        )
    return default_path


def _decode_bounded_stream(data: bytes | str | None, max_chars: int) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        text = data.decode("utf-8", errors="replace")
    else:
        text = str(data)
    return text.strip()[:max_chars]


def _build_ssh_scp_opts(
    port: int,
    *,
    identity_file: Path,
    connect_timeout: int = 20,
) -> tuple[list[str], list[str]]:
    """Build noninteractive ssh and scp option lists with explicit identity selection."""
    ct = max(1, min(20, int(connect_timeout)))
    common = [
        "-i", str(identity_file),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", f"ConnectTimeout={ct}",
    ]
    ssh_opts = [
        *common,
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-p", str(int(port)),
    ]
    scp_opts = [
        "-P", str(int(port)),
        *common,
    ]
    return ssh_opts, scp_opts


def _try_parse_dict_payload(text: str) -> dict[str, Any] | None:
    """Parse a JSON dict or Vast CLI Python dict repr (e.g. `print(result)` -> `{'success': True}`)."""
    if not text:
        return None
    obj = _try_parse_json_dict(text)
    if obj is not None:
        return obj
    try:
        lit = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None
    return lit if isinstance(lit, dict) else None


def _validate_ssh_public_key_line(raw: str) -> str:
    lines = raw.strip().splitlines()
    if len(lines) != 1 or len(lines[0].split()) < 2 or "PRIVATE KEY" in lines[0].upper():
        raise ValueError("Expected one OpenSSH public key")
    return lines[0]


def _extract_openssh_key_material(raw_line: str) -> tuple[str, str] | None:
    text = str(raw_line or "").strip()
    if not text:
        return None
    lines = text.splitlines()
    if len(lines) != 1 or "PRIVATE KEY" in lines[0].upper():
        return None
    parts = lines[0].split()
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def _validate_vast_account_ssh_key(
    resolved_public_key: str,
    *,
    user_before: dict[str, Any],
    exec_fn: Callable[..., CmdResult] = default_exec,
    timeout: int = 60,
) -> dict[str, Any]:
    """Verify selected local SSH public key is registered and active on Vast before any create call."""
    target_pair = _extract_openssh_key_material(resolved_public_key)
    if target_pair is None:
        raise ValueError("Cannot validate invalid local OpenSSH public key")

    k_res = exec_fn(["vastai", "show", "ssh-keys", "--raw"], timeout=timeout)
    stderr_text = k_res.stderr.strip()
    stdout_text = k_res.stdout.strip()
    if k_res.returncode != 0 or stderr_text or not stdout_text:
        detail = stderr_text or stdout_text or f"rc={k_res.returncode}"
        raise RuntimeError(f"Pre-launch vastai show ssh-keys failed: {detail[:240]}")
    try:
        rows = json.loads(stdout_text)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Pre-launch vastai show ssh-keys returned invalid JSON: {exc}") from exc
    if not isinstance(rows, list):
        raise RuntimeError(
            f"Pre-launch vastai show ssh-keys returned unexpected payload type {type(rows).__name__}: {stdout_text[:200]}"
        )

    matched_key_ids: list[int] = []
    matched_active_count = 0
    active_count = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        if bool(row.get("deleted_at")):
            continue
        active_count += 1
        pair = _extract_openssh_key_material(str(row.get("public_key") or ""))
        if pair == target_pair:
            matched_active_count += 1
            kid = _parse_positive_int(row.get("id"))
            if kid is not None:
                matched_key_ids.append(kid)

    raw_user_ssh = user_before.get("ssh_key")
    user_ssh_key_matched: bool | None = None
    if isinstance(raw_user_ssh, str) and raw_user_ssh.strip():
        user_ssh_key_matched = any(
            _extract_openssh_key_material(line) == target_pair
            for line in raw_user_ssh.splitlines()
            if line.strip()
        )

    pub_sha = hashlib.sha256(resolved_public_key.encode("utf-8")).hexdigest()
    if matched_active_count == 0:
        raise RuntimeError(
            "Selected local SSH public key is not registered as an active key on the Vast account "
            f"(checked vastai show ssh-keys --raw: active_keys={active_count}, "
            f"local_pubkey_sha256={pub_sha}, user_ssh_key_matched={user_ssh_key_matched})"
        )

    return {
        "validated": True,
        "matched_key_ids": matched_key_ids,
        "active_account_key_count": active_count,
        "user_ssh_key_matched": user_ssh_key_matched,
        "public_key_sha256": pub_sha,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
    }


_SSH_VERBOSE_SAFE_PATTERNS: tuple[str, ...] = (
    "debug1: Remote protocol version",
    "debug1: Local version string",
    "debug1: Authentications that can continue",
    "debug1: identity file",
    "debug1: Trying private key",
    "debug1: Offering public key",
    "debug1: Server accepts key",
    "Permission denied",
)


def _is_ssh_publickey_denied(res: CmdResult) -> bool:
    return res.returncode == 255 and "permission denied (publickey)" in res.stderr.lower()


def _filter_ssh_verbose_auth_lines(stderr_text: str, max_chars: int = SSH_AUTH_DIAG_MAX_CHARS) -> str:
    if not stderr_text:
        return ""
    kept: list[str] = []
    for line in stderr_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "BEGIN " in stripped and "PRIVATE KEY" in stripped:
            continue
        if any(pat in stripped for pat in _SSH_VERBOSE_SAFE_PATTERNS):
            kept.append(stripped)
    return "\n".join(kept)[:max_chars]


def _resolve_ssh_public_key(identity_file: Path) -> tuple[str, str]:
    """Derive the public identity locally before any provider call."""
    pub_path = Path(f"{identity_file}.pub")
    try:
        res = default_exec(["ssh-keygen", "-y", "-P", "", "-f", str(identity_file)], timeout=15)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise FileNotFoundError(f"Cannot derive public identity from {identity_file}") from exc
    if res.returncode != 0:
        raise FileNotFoundError(f"Cannot derive public identity noninteractively from {identity_file}")
    key_line = _validate_ssh_public_key_line(res.stdout)
    if pub_path.is_file():
        companion = _validate_ssh_public_key_line(pub_path.read_text(encoding="utf-8"))
        if companion.split()[:2] != key_line.split()[:2]:
            raise ValueError(f"Public key {pub_path} does not match the SSH identity")
        return companion, str(pub_path)
    return key_line, f"ssh-keygen:{identity_file}"


def _classify_attach_ssh_response(res: CmdResult) -> tuple[bool, str]:
    """Fail-closed classifier for `vastai attach ssh <id> <pubkey> --raw` output."""
    stdout_text = res.stdout.strip()
    stderr_text = res.stderr.strip()
    stderr_obj = _try_parse_json_dict(stderr_text)

    if stderr_obj is not None:
        sc = stderr_obj.get("status_code")
        if (
            bool(stderr_obj.get("error"))
            or stderr_obj.get("success") is False
            or (sc is not None and not (isinstance(sc, int) and not isinstance(sc, bool) and 200 <= sc < 300))
        ):
            detail = sc if sc is not None else (stderr_obj.get("msg") or "error")
            return False, f"attach_ssh_stderr_error:{detail}"
    if stderr_text:
        return False, f"attach_ssh_nonempty_stderr:{stderr_text[:120]}"
    if res.returncode != 0:
        return False, f"attach_ssh_rc_{res.returncode}"
    if not stdout_text:
        return False, "attach_ssh_empty_stdout"

    stdout_obj = _try_parse_dict_payload(stdout_text)
    if stdout_obj is None:
        return False, f"attach_ssh_unparsed_stdout:{stdout_text[:120]}"
    # Vast returns this negative acknowledgement when this exact attachment already exists.
    # The ownership refresh and private-key SSH probe still run before any remote work.
    if (
        set(stdout_obj) == {"success", "msg"}
        and stdout_obj["success"] is False
        and stdout_obj["msg"] == "SSH key already associated with instance."
    ):
        return True, "vast_attach_ssh_already_associated"
    sc = stdout_obj.get("status_code")
    if (
        stdout_obj.get("success") is False
        or bool(stdout_obj.get("error"))
        or (sc is not None and not (isinstance(sc, int) and not isinstance(sc, bool) and 200 <= sc < 300))
    ):
        detail = sc if sc is not None else (stdout_obj.get("msg") or "error")
        return False, f"attach_ssh_stdout_error:{detail}"
    if stdout_obj.get("success") is True:
        return True, "vast_attach_ssh_ok"
    return False, f"attach_ssh_missing_success_true:{stdout_text[:120]}"


def _collect_instance_ssh_endpoints(
    info: dict[str, Any],
    *,
    ssh_url_stdout: str = "",
) -> list[dict[str, Any]]:
    """Collect deduplicated ordered SSH endpoints (ssh-url, direct public 22/tcp, proxy ssh_host)."""
    endpoints: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def _add(target: str, port: int, kind: str) -> None:
        if port <= 0 or not target:
            return
        key = (target, int(port))
        if key in seen:
            return
        seen.add(key)
        endpoints.append({"target": target, "port": int(port), "kind": kind})

    if ssh_url_stdout and "ssh://" in ssh_url_stdout:
        try:
            u_target, u_port = _parse_ssh_url(ssh_url_stdout)
            u_host = u_target.split("@", 1)[-1].lower()
            _add(u_target, u_port, "proxy" if u_host.endswith(".vast.ai") else "direct")
        except RuntimeError:
            pass

    pub_ip = str(info.get("public_ipaddr") or "").strip()
    ports = info.get("ports")
    if pub_ip and isinstance(ports, dict):
        mappings = ports.get("22/tcp")
        if isinstance(mappings, list):
            for entry in mappings:
                if not isinstance(entry, dict) or not entry.get("HostPort"):
                    continue
                try:
                    _add(f"root@{pub_ip}", int(entry["HostPort"]), "direct")
                except (TypeError, ValueError):
                    continue

    ssh_host = str(info.get("ssh_host") or "").strip()
    raw_port = info.get("ssh_port")
    if ssh_host and raw_port is not None:
        try:
            s_port = int(raw_port)
            if "jupyter" in str(info.get("image_runtype") or "").lower() and s_port > 0:
                s_port += 1
            _add(f"root@{ssh_host}", s_port, "proxy" if ssh_host.lower().endswith(".vast.ai") else "direct")
        except (TypeError, ValueError):
            pass

    return endpoints


def _merge_ssh_endpoints(
    existing: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(existing)
    seen = {(str(e["target"]), int(e["port"])) for e in merged}
    for cand in candidates:
        key = (str(cand["target"]), int(cand["port"]))
        if key not in seen:
            seen.add(key)
            merged.append(dict(cand))
    return merged


_DEFINITE_REJECT_HTTP_CODES = frozenset({400, 401, 403, 404, 409, 422, 429})


def _has_positive_id_or_contract(obj: dict[str, Any]) -> bool:
    """Return True if dict carries any positive/non-empty contract or generic instance ID field."""
    for key in ("new_contract", "id", "instance_id", "contract_id"):
        val = obj.get(key)
        if val in (None, False, ""):
            continue
        if val is True:
            return True
        try:
            if int(val) > 0:
                return True
        except (ValueError, TypeError):
            return True
    return False


def _is_definite_provider_create_rejection(c_res: CmdResult) -> tuple[bool, str | None]:
    """Classify only documented non-contradictory structured Vast rejections as definite non-creation."""
    stdout_text = c_res.stdout.strip()
    stderr_text = c_res.stderr.strip()
    stdout_obj = _try_parse_json_dict(stdout_text)
    stderr_obj = _try_parse_json_dict(stderr_text)

    if stdout_obj is not None and _has_positive_id_or_contract(stdout_obj):
        return False, None
    if stderr_obj is not None and _has_positive_id_or_contract(stderr_obj):
        return False, None

    if stdout_obj is not None and stdout_obj.get("success") is False:
        if stderr_text and stderr_obj is None:
            return False, None
        reason = str(stdout_obj.get("error") or stdout_obj.get("msg") or "rejected")
        return True, f"vast_json_success_false:{reason}"

    if not stdout_text and stderr_obj is not None and stderr_obj.get("error") is True:
        sc = stderr_obj.get("status_code")
        if isinstance(sc, int) and not isinstance(sc, bool) and sc in _DEFINITE_REJECT_HTTP_CODES:
            reason = str(stderr_obj.get("msg") or "rejected")
            return True, f"vast_raw_http_{sc}:{reason}"

    return False, None


def _parse_created_instance_id(raw_stdout: str, *, offer_id: int | None = None) -> int | None:
    """Parse unambiguously created instance ID (> 0) from clean non-error JSON stdout."""
    obj = _try_parse_json_dict(raw_stdout.strip())
    if obj is None:
        return None
    if obj.get("success") is False or bool(obj.get("error")):
        return None
    sc = obj.get("status_code")
    if sc is not None and not (isinstance(sc, int) and not isinstance(sc, bool) and 200 <= sc < 300):
        return None

    def _pos_int(val: Any) -> int | None:
        if val in (None, False, True, ""):
            return None
        try:
            iv = int(val)
        except (ValueError, TypeError):
            return None
        return iv if iv > 0 else None

    distinct_ids: set[int] = set()
    for key in ("new_contract", "instance_id", "contract_id"):
        cid = _pos_int(obj.get(key))
        if cid is not None:
            distinct_ids.add(cid)
    gen_id = _pos_int(obj.get("id"))
    if gen_id is not None and (offer_id is None or gen_id != int(offer_id)):
        distinct_ids.add(gen_id)
    if len(distinct_ids) > 1:
        return None

    if obj.get("new_contract") is not None and obj.get("success") is not False:
        return _pos_int(obj["new_contract"])
    if obj.get("success") is True and obj.get("id") is not None:
        cid = _pos_int(obj["id"])
        if cid is not None and (offer_id is None or cid != int(offer_id)):
            return cid
    return None


def _classify_create_response(c_res: CmdResult, *, offer_id: int | None = None) -> tuple[str, int | None, str | None]:
    """Classify create response across both stdout and stderr before adopting any instance ID."""
    if c_res.returncode == 0 and not c_res.stderr.strip():
        cid = _parse_created_instance_id(c_res.stdout, offer_id=offer_id)
        if cid is not None:
            return "created", cid, None
    is_rej, ev = _is_definite_provider_create_rejection(c_res)
    if is_rej:
        return "rejected", None, ev
    return "ambiguous", None, "conflicting_or_ambiguous_create_response"


def collect_remote_artifacts(
    *,
    ssh_opts: list[str],
    scp_opts: list[str],
    ssh_target: str,
    remote_artifacts: list[str],
    artifacts_dir: Path,
    require_all: bool,
    exec_fn: Callable[..., CmdResult] = default_exec,
    timeout_fn: Callable[[float], int] | None = None,
) -> list[dict[str, Any]]:
    """Copy remote artifacts back, verify remote->local SHA-256 and JSON validity."""
    records: list[dict[str, Any]] = []
    for remote_art in remote_artifacts:
        local_art = artifacts_dir / Path(remote_art).name
        rec: dict[str, Any] = {
            "remote_path": remote_art,
            "local_path": str(local_art),
            "verified": False,
        }
        q_remote = shlex.quote(remote_art)
        h_timeout = timeout_fn(30.0) if timeout_fn is not None else 30
        h_res = exec_fn(
            ["ssh", *ssh_opts, ssh_target, wrap_remote_bash(f"test -f {q_remote} && sha256sum {q_remote}")],
            timeout=h_timeout,
        )
        if h_res.returncode != 0 or not h_res.stdout.strip():
            rec["error"] = f"missing_on_remote (rc={h_res.returncode}): {h_res.stderr.strip()}"
            records.append(rec)
            if require_all:
                raise RuntimeError(f"Required remote artifact missing/unhashable: {remote_art} ({rec['error']})")
            continue

        remote_sha = h_res.stdout.strip().split()[0].lower()
        if not _LOWER_HEX_64_RE.fullmatch(remote_sha):
            rec["error"] = f"invalid_remote_sha256: {h_res.stdout.strip()!r}"
            records.append(rec)
            if require_all:
                raise RuntimeError(f"Invalid remote sha256 for {remote_art}: {h_res.stdout.strip()!r}")
            continue
        rec["remote_sha256"] = remote_sha

        scp_cap = 180.0 if (remote_art.endswith(".tar.gz") or remote_art.endswith(".f32")) else 60.0
        s_timeout = timeout_fn(scp_cap) if timeout_fn is not None else int(scp_cap)
        s_res = exec_fn(["scp", *scp_opts, f"{ssh_target}:{remote_art}", str(local_art)], timeout=s_timeout)
        if s_res.returncode != 0:
            rec["error"] = f"scp_failed (rc={s_res.returncode}): {s_res.stderr.strip()}"
            records.append(rec)
            if require_all:
                raise RuntimeError(f"Failed to scp {remote_art}: {rec['error']}")
            continue

        if not local_art.is_file():
            rec["error"] = "local_file_missing_after_scp"
            records.append(rec)
            if require_all:
                raise RuntimeError(f"Local artifact missing after scp: {local_art}")
            continue

        local_sha, byte_size = sha256_file(local_art)
        rec["local_sha256"] = local_sha
        rec["byte_size"] = byte_size
        if byte_size <= 0 or local_sha != remote_sha:
            rec["error"] = f"checksum_or_size_mismatch (local={local_sha} bytes={byte_size} remote={remote_sha})"
            records.append(rec)
            if require_all:
                raise RuntimeError(f"Artifact verification failed for {remote_art}: {rec['error']}")
            continue

        if local_art.suffix == ".json":
            try:
                json.loads(local_art.read_text(encoding="utf-8"))
                rec["json_valid"] = True
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                rec["json_valid"] = False
                rec["error"] = f"invalid_json: {exc}"
                records.append(rec)
                if require_all:
                    raise RuntimeError(f"Artifact JSON parse failed for {local_art}: {exc}") from exc
                continue

        rec["verified"] = True
        records.append(rec)
    return records


def verify_stage2a_synced_reports(
    arm1_path: Path,
    arm2_path: Path,
    *,
    expected_manifest_sha256: str,
) -> dict[str, Any]:
    """Verify synced Stage 2A Arm 1 (all-HOT) & Arm 2 (constrained) diagnostic verdicts and native manifest."""
    errors: list[str] = []
    exp_msha = str(expected_manifest_sha256 or "")
    if not _is_valid_nonzero_sha256(exp_msha):
        return {"verified": False, "errors": [f"invalid_expected_manifest_sha256:{exp_msha!r}"]}
    if not arm1_path.is_file():
        return {"verified": False, "errors": [f"arm1_missing: {arm1_path}"]}
    if not arm2_path.is_file():
        return {"verified": False, "errors": [f"arm2_missing: {arm2_path}"]}

    try:
        a1 = json.loads(arm1_path.read_text(encoding="utf-8"))
        a2 = json.loads(arm2_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return {"verified": False, "errors": [f"json_parse_failed: {exc}"]}

    for name, doc in (("arm1", a1), ("arm2", a2)):
        if not isinstance(doc, dict):
            errors.append(f"{name}_not_object")
            continue
        if doc.get("gate") != "glm5_phase2_gate2":
            errors.append(f"{name}_wrong_gate:{doc.get('gate')!r}")
        if doc.get("mode") != "maya-xs":
            errors.append(f"{name}_wrong_mode:{doc.get('mode')!r}")
        if doc.get("diagnostic_smoke") is not True:
            errors.append(f"{name}_diagnostic_smoke_not_true")
        if doc.get("diagnostic_passed") is not True:
            errors.append(f"{name}_diagnostic_passed_not_true")
        if doc.get("qualified") is not False:
            errors.append(f"{name}_qualified_must_be_false_in_stage2a")
        if doc.get("total_failures") != 0 or doc.get("stop_signal") != 0:
            errors.append(f"{name}_failures_or_signal_nonzero")
        if doc.get("checkpoint_pin_verified") is not True:
            errors.append(f"{name}_checkpoint_pin_not_verified")
        msha = str(doc.get("manifest_sha256") or "")
        if not _is_valid_nonzero_sha256(msha):
            errors.append(f"{name}_invalid_manifest_sha256")
        elif msha != exp_msha:
            errors.append(f"{name}_manifest_sha256_mismatch(got={msha},expected={exp_msha})")
        suites = doc.get("suites") if isinstance(doc.get("suites"), dict) else {}
        for skey in ("suite1_quant_parity", "suite2_tier_and_park", "suite3_real_model"):
            st = suites.get(skey) if isinstance(suites.get(skey), dict) else {}
            if not (st.get("ran") is True and st.get("skipped") is False and st.get("passed") is True):
                errors.append(f"{name}_{skey}_not_passed")
        b = doc.get("budget") if isinstance(doc.get("budget"), dict) else {}
        if b.get("vram_budget_enforced") is not True or b.get("vram_preflight_fits") is not True:
            errors.append(f"{name}_vram_budget_not_enforced")
        lim = int(b.get("vram_budget_limit_bytes") or 0)
        peak = int(b.get("vram_peak_bytes") or 0)
        if lim <= 0 or peak <= 0 or peak > lim:
            errors.append(f"{name}_vram_peak_out_of_bounds(peak={peak},limit={lim})")
        if b.get("cache_on_off_greedy_equal") is not True or b.get("cache_on_off_full_logits_bitwise_equal") is not True:
            errors.append(f"{name}_cache_on_off_parity_failed")
        if (
            b.get("forced_multislice_all_hot_bitwise_equal") is not True
            or int(b.get("forced_multislice_evictions") or 0) <= 0
            or int(b.get("forced_multislice_reader_waits") or 0) <= 0
        ):
            errors.append(f"{name}_forced_multislice_failed")
        tp = doc.get("throughput") if isinstance(doc.get("throughput"), dict) else {}
        if int(tp.get("generated_tokens") or 0) < 64:
            errors.append(f"{name}_generated_tokens_below_64")

    b1 = a1.get("budget") if isinstance(a1.get("budget"), dict) else {}
    b2 = a2.get("budget") if isinstance(a2.get("budget"), dict) else {}
    if b1.get("constrained_tier_expected") is not False:
        errors.append("arm1_constrained_tier_expected_must_be_false")
    if (
        int(b1.get("hot_experts") or 0) <= 0
        or int(b1.get("warm_experts") or 0) != 0
        or int(b1.get("cold_experts") or 0) != 0
        or int(b1.get("hot_hits") or 0) <= 0
    ):
        errors.append("arm1_not_all_hot")

    if b2.get("constrained_tier_expected") is not True or b2.get("constrained_tier_verified") is not True:
        errors.append("arm2_constrained_tier_not_verified")
    for k in (
        "hot_experts",
        "warm_experts",
        "cold_experts",
        "hot_hits",
        "warm_hits",
        "cold_hits",
        "h2d_bytes",
        "willneed_calls",
        "evictions",
        "reader_wait_events",
    ):
        if int(b2.get(k) or 0) <= 0:
            errors.append(f"arm2_{k}_must_be_positive")

    o1 = a1.get("outputs") if isinstance(a1.get("outputs"), dict) else {}
    o2 = a2.get("outputs") if isinstance(a2.get("outputs"), dict) else {}
    if (
        o2.get("cross_arm_compared") is not True
        or o2.get("cross_arm_logits_match") is not True
        or o2.get("cross_arm_greedy_match") is not True
    ):
        errors.append("arm2_cross_arm_flags_not_true")

    if a1.get("manifest_sha256") != a2.get("manifest_sha256"):
        errors.append("manifest_sha256_mismatch_between_arms")
    for dkey in ("eval_logits_sha256", "final_logit_row_sha256", "cold_greedy_tokens_sha256"):
        d1 = str(o1.get(dkey) or "")
        d2 = str(o2.get(dkey) or "")
        if not _is_valid_nonzero_sha256(d1) or not _is_valid_nonzero_sha256(d2):
            errors.append(f"invalid_or_zero_output_digest:{dkey}")
        elif d1 != d2:
            errors.append(f"cross_arm_digest_mismatch:{dkey}")

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "expected_manifest_sha256": exp_msha,
        "manifest_sha256": a1.get("manifest_sha256"),
        "arm1_eval_logits_sha256": o1.get("eval_logits_sha256"),
        "arm2_eval_logits_sha256": o2.get("eval_logits_sha256"),
        "arm1_cold_greedy_tokens_sha256": o1.get("cold_greedy_tokens_sha256"),
        "arm2_cold_greedy_tokens_sha256": o2.get("cold_greedy_tokens_sha256"),
    }


def verify_stage2b_synced_reports(
    arm1_path: Path,
    arm2_path: Path,
    ref_manifest_path: Path,
    *,
    expected_manifest_sha256: str,
    expected_oracle_revision: str,
    expected_runtime_id: str,
    expected_tokenizer_sha256: str,
) -> dict[str, Any]:
    """Verify synced Stage 2B full-qualification Arm 1 (all-HOT), Arm 2 (constrained 22 GB), and reference manifest."""
    errors: list[str] = []
    exp_msha = str(expected_manifest_sha256 or "")
    exp_orev = str(expected_oracle_revision or "")
    exp_rt = str(expected_runtime_id or "")
    exp_tsha = str(expected_tokenizer_sha256 or "")
    if not _is_valid_nonzero_sha256(exp_msha):
        return {"verified": False, "errors": [f"invalid_expected_manifest_sha256:{exp_msha!r}"]}
    for tag, p in (("arm1", arm1_path), ("arm2", arm2_path), ("ref_manifest", ref_manifest_path)):
        if not p.is_file():
            return {"verified": False, "errors": [f"{tag}_missing: {p}"]}
    try:
        a1 = json.loads(arm1_path.read_text(encoding="utf-8"))
        a2 = json.loads(arm2_path.read_text(encoding="utf-8"))
        rm = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return {"verified": False, "errors": [f"json_parse_failed: {exc}"]}

    if not isinstance(rm, dict):
        errors.append("ref_manifest_not_object")
    else:
        if rm.get("checkpoint_manifest_sha256") != exp_msha:
            errors.append("ref_manifest_checkpoint_sha256_mismatch")
        if rm.get("oracle_revision") != exp_orev:
            errors.append("ref_manifest_oracle_revision_mismatch")
        if rm.get("runtime_id") != exp_rt:
            errors.append("ref_manifest_runtime_id_mismatch")
        if rm.get("tokenizer_sha256") != exp_tsha:
            errors.append("ref_manifest_tokenizer_sha256_mismatch")

    for name, doc in (("arm1", a1), ("arm2", a2)):
        if not isinstance(doc, dict):
            errors.append(f"{name}_not_object")
            continue
        if doc.get("gate") != "glm5_phase2_gate2":
            errors.append(f"{name}_wrong_gate:{doc.get('gate')!r}")
        if doc.get("mode") != "maya-xs":
            errors.append(f"{name}_wrong_mode:{doc.get('mode')!r}")
        if doc.get("diagnostic_smoke") is not False:
            errors.append(f"{name}_diagnostic_smoke_must_be_false_in_stage2b")
        if doc.get("causal_replay_only") is True:
            errors.append(f"{name}_causal_replay_only_forbidden_in_stage2b")
        if doc.get("skipped_legacy_suite3_checks"):
            errors.append(f"{name}_skipped_legacy_suite3_checks_forbidden_in_stage2b")
        if doc.get("diagnostic_passed") is not True:
            errors.append(f"{name}_diagnostic_passed_not_true")
        if doc.get("qualified") is not True:
            errors.append(f"{name}_qualified_must_be_true_in_stage2b")
        if doc.get("qualification_reason") != "qualified_phase2_full":
            errors.append(f"{name}_wrong_qualification_reason:{doc.get('qualification_reason')!r}")
        if doc.get("missing_qualification_evidence"):
            errors.append(f"{name}_nonempty_missing_qualification_evidence")
        if doc.get("total_failures") != 0 or doc.get("stop_signal") != 0:
            errors.append(f"{name}_failures_or_signal_nonzero")
        if doc.get("checkpoint_pin_verified") is not True or doc.get("manifest_sha256") != exp_msha:
            errors.append(f"{name}_checkpoint_manifest_mismatch")
        suites = doc.get("suites") if isinstance(doc.get("suites"), dict) else {}
        for skey in ("suite1_quant_parity", "suite2_tier_and_park", "suite3_real_model"):
            st = suites.get(skey) if isinstance(suites.get(skey), dict) else {}
            if not (st.get("ran") is True and st.get("skipped") is False and st.get("passed") is True):
                errors.append(f"{name}_{skey}_not_passed")
        b = doc.get("budget") if isinstance(doc.get("budget"), dict) else {}
        lim = int(b.get("vram_budget_limit_bytes") or 0)
        peak = int(b.get("vram_peak_bytes") or 0)
        if b.get("vram_budget_enforced") is not True or b.get("vram_preflight_fits") is not True or lim <= 0 or peak <= 0 or peak > lim:
            errors.append(f"{name}_vram_budget_failed(peak={peak},limit={lim})")
        if b.get("cache_on_off_greedy_equal") is not True or b.get("cache_on_off_full_logits_bitwise_equal") is not True:
            errors.append(f"{name}_cache_on_off_parity_failed")
        tp = doc.get("throughput") if isinstance(doc.get("throughput"), dict) else {}
        if int(tp.get("generated_tokens") or 0) < 64:
            errors.append(f"{name}_generated_tokens_below_64")
        if tp.get("reference_parity_checked") is not True:
            errors.append(f"{name}_reference_parity_not_checked")
        if not (math.isfinite(float(tp.get("ref_median_abs_diff", 999.0))) and float(tp.get("ref_median_abs_diff", 999.0)) < 1.5):
            errors.append(f"{name}_ref_median_abs_diff_exceeded")
        if not (math.isfinite(float(tp.get("ref_min_cosine", 0.0))) and float(tp.get("ref_min_cosine", 0.0)) > 0.65):
            errors.append(f"{name}_ref_min_cosine_below_0_65")
        ref = doc.get("reference") if isinstance(doc.get("reference"), dict) else {}
        if ref.get("bundle_bound") is not True:
            errors.append(f"{name}_reference_bundle_not_bound")
        if ref.get("runtime_id") != exp_rt:
            errors.append(f"{name}_runtime_id_mismatch")
        if ref.get("oracle_revision") != exp_orev:
            errors.append(f"{name}_oracle_revision_mismatch")
        if ref.get("tokenizer_sha256") != exp_tsha:
            errors.append(f"{name}_tokenizer_sha256_mismatch")
        if ref.get("moe_routing_checked") is not True or ref.get("routing_scores_bound") is not True:
            errors.append(f"{name}_moe_routing_or_scores_not_checked")
        if int(ref.get("moe_routing_unexplained_flips_count", 1)) != 0:
            errors.append(f"{name}_moe_routing_unexplained_flips_nonzero")
        if float(ref.get("moe_routing_tie_resolved_match_rate", 0.0)) != 1.0:
            errors.append(f"{name}_moe_routing_tie_resolved_rate_not_1")
        if float(ref.get("moe_routing_exact_match_rate", 0.0)) < 0.99:
            errors.append(f"{name}_moe_routing_exact_rate_below_0_99")
        if float(ref.get("moe_routing_first_layer_tie_resolved_match_rate", 0.0)) != 1.0:
            errors.append(f"{name}_moe_routing_first_layer_not_1")
        if ref.get("greedy_64tok_ref_checked") is not True or ref.get("greedy_non_monotonic_divergence_ok") is not True:
            errors.append(f"{name}_greedy_64tok_ref_check_failed")
        if ref.get("tool_thinking_live_checked") is not True or ref.get("tool_thinking_live_parity_passed") is not True:
            errors.append(f"{name}_tool_thinking_live_parity_failed")
        if not (math.isfinite(float(ref.get("tool_thinking_ref_median_abs_diff", 999.0))) and float(ref.get("tool_thinking_ref_median_abs_diff", 999.0)) < 1.5):
            errors.append(f"{name}_tool_thinking_ref_med_abs_exceeded")
        if not (math.isfinite(float(ref.get("tool_thinking_ref_min_cosine", 0.0))) and float(ref.get("tool_thinking_ref_min_cosine", 0.0)) > 0.65):
            errors.append(f"{name}_tool_thinking_ref_min_cos_below_0_65")
        if int(ref.get("tool_thinking_got_tokens_count") or 0) <= 0:
            errors.append(f"{name}_tool_thinking_got_tokens_empty")

    b1 = a1.get("budget") if isinstance(a1.get("budget"), dict) else {}
    b2 = a2.get("budget") if isinstance(a2.get("budget"), dict) else {}
    if b1.get("constrained_tier_expected") is not False or int(b1.get("warm_experts") or 0) != 0 or int(b1.get("cold_experts") or 0) != 0:
        errors.append("arm1_not_all_hot")
    if b2.get("constrained_tier_expected") is not True or b2.get("constrained_tier_verified") is not True or int(b2.get("reader_wait_events") or 0) <= 0:
        errors.append("arm2_constrained_tier_not_verified")

    o1 = a1.get("outputs") if isinstance(a1.get("outputs"), dict) else {}
    o2 = a2.get("outputs") if isinstance(a2.get("outputs"), dict) else {}
    r1 = a1.get("reference") if isinstance(a1.get("reference"), dict) else {}
    r2 = a2.get("reference") if isinstance(a2.get("reference"), dict) else {}
    if o2.get("cross_arm_compared") is not True or o2.get("cross_arm_logits_match") is not True or o2.get("cross_arm_greedy_match") is not True:
        errors.append("arm2_cross_arm_nl_flags_not_true")
    if r2.get("tool_thinking_cross_arm_logits_match") is not True or r2.get("tool_thinking_cross_arm_tokens_match") is not True:
        errors.append("arm2_cross_arm_tool_thinking_flags_not_true")
    for dkey in ("eval_logits_sha256", "final_logit_row_sha256", "cold_greedy_tokens_sha256"):
        d1, d2 = str(o1.get(dkey) or ""), str(o2.get(dkey) or "")
        if not _is_valid_nonzero_sha256(d1) or d1 != d2:
            errors.append(f"cross_arm_nl_digest_mismatch:{dkey}")
    for rkey in ("tool_thinking_got_logits_sha256", "tool_thinking_got_tokens_sha256"):
        d1, d2 = str(r1.get(rkey) or ""), str(r2.get(rkey) or "")
        if not _is_valid_nonzero_sha256(d1) or d1 != d2:
            errors.append(f"cross_arm_tt_digest_mismatch:{rkey}")

    return {
        "verified": len(errors) == 0,
        "stage": "2b",
        "errors": errors,
        "expected_manifest_sha256": exp_msha,
        "oracle_revision": exp_orev,
        "runtime_id": exp_rt,
        "arm1_eval_logits_sha256": o1.get("eval_logits_sha256"),
        "arm2_eval_logits_sha256": o2.get("eval_logits_sha256"),
        "arm1_tool_thinking_tokens_sha256": r1.get("tool_thinking_got_tokens_sha256"),
        "arm2_tool_thinking_tokens_sha256": r2.get("tool_thinking_got_tokens_sha256"),
    }


def verify_and_extract_raw_oracle_bundle(
    tar_path: Path,
    extract_dir: Path,
    *,
    expected_manifest_sha256: str,
    expected_oracle_revision: str,
    expected_runtime_id: str,
    extract: bool = True,
) -> dict[str, Any]:
    """Verify raw primary oracle tarball (extracting locally when extract=True, or streaming read-only when extract=False)."""
    errors: list[str] = []
    if not tar_path.is_file():
        return {"verified": False, "errors": [f"tar_missing: {tar_path}"]}
    file_specs = (
        ("prompt_ids_file", "prompt_ids_sha256"),
        ("reference_logits_file", "reference_logits_sha256"),
        ("reference_routing_file", "reference_routing_sha256"),
        ("reference_routing_scores_file", "reference_routing_scores_sha256"),
        ("reference_greedy_tokens_file", "reference_greedy_tokens_sha256"),
        ("tool_thinking_prompt_ids_file", "tool_thinking_prompt_ids_sha256"),
        ("tool_thinking_logits_file", "tool_thinking_logits_sha256"),
        ("tool_thinking_tokens_file", "tool_thinking_tokens_sha256"),
    )

    if not extract:
        try:
            with tarfile.open(tar_path, "r:gz") as tf:
                members = tf.getmembers()
                file_members: dict[str, tarfile.TarInfo] = {}
                for m in members:
                    if m.issym() or m.islnk() or m.isdev():
                        return {"verified": False, "errors": [f"unsafe_tar_member_type: {m.name!r}"]}
                    p = Path(m.name)
                    if p.is_absolute() or ".." in p.parts:
                        return {"verified": False, "errors": [f"unsafe_tar_member_path: {m.name!r}"]}
                    if m.isfile():
                        file_members[p.as_posix()] = m
                manifest_key = next(
                    (k for k in ("ref_bundle/reference_manifest.json", "reference_manifest.json") if k in file_members),
                    None,
                )
                if manifest_key is None:
                    return {"verified": False, "errors": ["extracted_reference_manifest_missing"]}
                mf_stream = tf.extractfile(file_members[manifest_key])
                if mf_stream is None:
                    return {"verified": False, "errors": ["tar_extract_null: reference_manifest.json"]}
                with mf_stream:
                    manifest_bytes = mf_stream.read()
                manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
                try:
                    rm = json.loads(manifest_bytes.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    return {"verified": False, "errors": [f"extracted_manifest_parse_failed: {exc}"]}
                if not isinstance(rm, dict):
                    return {"verified": False, "errors": ["extracted_manifest_not_object"]}
                if rm.get("checkpoint_manifest_sha256") != expected_manifest_sha256:
                    errors.append("raw_bundle_checkpoint_sha256_mismatch")
                if rm.get("oracle_revision") != expected_oracle_revision:
                    errors.append("raw_bundle_oracle_revision_mismatch")
                if rm.get("runtime_id") != expected_runtime_id:
                    errors.append("raw_bundle_runtime_id_mismatch")
                prefix = "ref_bundle/" if manifest_key.startswith("ref_bundle/") else ""
                files_verified: dict[str, dict[str, Any]] = {}
                total_raw_bytes = 0
                for fkey, skey in file_specs:
                    rel = str(rm.get(fkey) or "")
                    exp_sha = str(rm.get(skey) or "")
                    if not rel or not _is_valid_nonzero_sha256(exp_sha):
                        errors.append(f"raw_bundle_missing_manifest_entry:{fkey}")
                        continue
                    member = file_members.get(f"{prefix}{rel}")
                    if member is None:
                        errors.append(f"raw_bundle_missing_file:{rel}")
                        continue
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        errors.append(f"tar_extract_null:{rel}")
                        continue
                    h = hashlib.sha256()
                    bsz = 0
                    with src_f:
                        while True:
                            chunk = src_f.read(1 << 20)
                            if not chunk:
                                break
                            h.update(chunk)
                            bsz += len(chunk)
                    got_sha = h.hexdigest()
                    total_raw_bytes += bsz
                    if got_sha != exp_sha or bsz <= 0:
                        errors.append(f"raw_bundle_sha256_mismatch:{rel}")
                    files_verified[rel] = {"sha256": got_sha, "byte_size": bsz, "matched": (got_sha == exp_sha and bsz > 0)}
                return {
                    "verified": len(errors) == 0,
                    "errors": errors,
                    "read_only_stream_verified": True,
                    "tar_path": str(tar_path),
                    "extracted_dir": str(extract_dir / "ref_bundle") if prefix else str(extract_dir),
                    "manifest_path": f"{tar_path}!/{manifest_key}",
                    "manifest_sha256": manifest_sha256,
                    "files_verified_count": sum(1 for v in files_verified.values() if v["matched"]),
                    "total_raw_bytes": total_raw_bytes,
                    "files": files_verified,
                }
        except (tarfile.TarError, OSError) as exc:
            return {"verified": False, "errors": [f"tar_extract_failed: {exc}"]}

    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                if m.issym() or m.islnk() or m.isdev():
                    return {"verified": False, "errors": [f"unsafe_tar_member_type: {m.name!r}"]}
                p = Path(m.name)
                if p.is_absolute() or ".." in p.parts:
                    return {"verified": False, "errors": [f"unsafe_tar_member_path: {m.name!r}"]}
            for m in members:
                if m.isdir():
                    (extract_dir / m.name).mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    dst = extract_dir / m.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        return {"verified": False, "errors": [f"tar_extract_null: {m.name!r}"]}
                    with src_f, dst.open("wb") as out_f:
                        while True:
                            chunk = src_f.read(1 << 20)
                            if not chunk:
                                break
                            out_f.write(chunk)
    except (tarfile.TarError, OSError) as exc:
        return {"verified": False, "errors": [f"tar_extract_failed: {exc}"]}

    cand_manifests = [extract_dir / "ref_bundle" / "reference_manifest.json", extract_dir / "reference_manifest.json"]
    manifest_path = next((p for p in cand_manifests if p.is_file()), None)
    if manifest_path is None:
        return {"verified": False, "errors": ["extracted_reference_manifest_missing"]}

    try:
        manifest_sha256, _ = sha256_file(manifest_path)
        rm = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return {"verified": False, "errors": [f"extracted_manifest_parse_failed: {exc}"]}

    if not isinstance(rm, dict):
        return {"verified": False, "errors": ["extracted_manifest_not_object"]}
    if rm.get("checkpoint_manifest_sha256") != expected_manifest_sha256:
        errors.append("raw_bundle_checkpoint_sha256_mismatch")
    if rm.get("oracle_revision") != expected_oracle_revision:
        errors.append("raw_bundle_oracle_revision_mismatch")
    if rm.get("runtime_id") != expected_runtime_id:
        errors.append("raw_bundle_runtime_id_mismatch")

    base = manifest_path.parent
    files_verified = {}
    total_raw_bytes = 0
    for fkey, skey in file_specs:
        rel = str(rm.get(fkey) or "")
        exp_sha = str(rm.get(skey) or "")
        if not rel or not _is_valid_nonzero_sha256(exp_sha):
            errors.append(f"raw_bundle_missing_manifest_entry:{fkey}")
            continue
        p = base / rel
        if not p.is_file():
            errors.append(f"raw_bundle_missing_file:{rel}")
            continue
        got_sha, bsz = sha256_file(p)
        total_raw_bytes += bsz
        if got_sha != exp_sha or bsz <= 0:
            errors.append(f"raw_bundle_sha256_mismatch:{rel}")
        files_verified[rel] = {"sha256": got_sha, "byte_size": bsz, "matched": (got_sha == exp_sha and bsz > 0)}

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "read_only_stream_verified": False,
        "tar_path": str(tar_path),
        "extracted_dir": str(base),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "files_verified_count": sum(1 for v in files_verified.values() if v["matched"]),
        "total_raw_bytes": total_raw_bytes,
        "files": files_verified,
    }


STAGE2B_DIAG_PINNED_ARTIFACT_NAMES: tuple[str, ...] = (
    "glm5_stage2b_maya_xs_allhot.json",
    "reference_manifest.json",
    "ref_bundle_primary.tar.gz",
    "diag_compare_f32_cublas.json",
    "oracle_counts_f32_cublas.json",
    "ref_bundle_f32_cublas_compact.tar.gz",
    "diag_compare_default_nommvq.json",
    "oracle_counts_default_nommvq.json",
    "ref_bundle_default_nommvq_compact.tar.gz",
    "diag_compare_f32_nommvq.json",
    "oracle_counts_f32_nommvq.json",
    "ref_bundle_f32_nommvq_compact.tar.gz",
    "native_dump_manifest.json",
    "native_routing.i32",
    "native_routing_scores.f32",
    "native_greedy_tokens.i32",
    "native_tool_thinking_tokens.i32",
)


def verify_stage2b_diag_synced_artifacts(
    artifacts_dir: Path,
    *,
    expected_manifest_sha256: str,
    expected_oracle_revision: str,
    expected_runtime_id: str,
    expected_tokenizer_sha256: str,
    arm1_returncode: int | None = None,
    extract_raw_bundle: bool = True,
) -> dict[str, Any]:
    """Verify synced Stage 2B-diag primary qualification record, raw oracle bundle, native dumps, and 3 paired single-factor arms."""
    errors: list[str] = []
    exp_msha = str(expected_manifest_sha256 or "")
    if not _is_valid_nonzero_sha256(exp_msha):
        return {
            "verified": False,
            "verifier_schema": "stage2b_diag_observed_dispatch_v2",
            "stage": "2b-diag",
            "errors": [f"invalid_expected_manifest_sha256:{exp_msha!r}"],
        }

    pinned_artifacts: dict[str, dict[str, Any]] = {}
    for pname in STAGE2B_DIAG_PINNED_ARTIFACT_NAMES:
        pp = artifacts_dir / pname
        if pp.is_file():
            psha, pbytes = sha256_file(pp)
            pinned_artifacts[pname] = {"present": True, "byte_size": pbytes, "sha256": psha}
            if pbytes <= 0:
                errors.append(f"pinned_artifact_empty:{pname}")
        else:
            pinned_artifacts[pname] = {"present": False, "byte_size": 0, "sha256": None}

    arm1_path = artifacts_dir / "glm5_stage2b_maya_xs_allhot.json"
    ref_manifest_path = artifacts_dir / "reference_manifest.json"
    ref_tar_path = artifacts_dir / "ref_bundle_primary.tar.gz"
    dump_manifest_path = artifacts_dir / "native_dump_manifest.json"
    for tag, p in (
        ("arm1", arm1_path),
        ("reference_manifest", ref_manifest_path),
        ("ref_primary_tar", ref_tar_path),
        ("native_dump_manifest", dump_manifest_path),
    ):
        if not p.is_file():
            errors.append(f"{tag}_missing:{p.name}")
    if any(
        e.startswith(("arm1_missing:", "reference_manifest_missing:", "ref_primary_tar_missing:", "native_dump_manifest_missing:"))
        for e in errors
    ):
        return {
            "verified": False,
            "verifier_schema": "stage2b_diag_observed_dispatch_v2",
            "stage": "2b-diag",
            "errors": errors,
            "expected_pinned_artifact_count": len(STAGE2B_DIAG_PINNED_ARTIFACT_NAMES),
            "verified_pinned_artifact_count": sum(1 for v in pinned_artifacts.values() if v["present"] and v["byte_size"] > 0),
            "pinned_artifacts": pinned_artifacts,
        }

    try:
        a1 = json.loads(arm1_path.read_text(encoding="utf-8"))
        dm = json.loads(dump_manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return {
            "verified": False,
            "verifier_schema": "stage2b_diag_observed_dispatch_v2",
            "stage": "2b-diag",
            "errors": [f"json_parse_failed:{exc}"],
        }

    if a1.get("gate") != "glm5_phase2_gate2" or a1.get("mode") != "maya-xs":
        errors.append("arm1_wrong_gate_or_mode")
    if a1.get("diagnostic_smoke") is not False:
        errors.append("arm1_diagnostic_smoke_must_be_false")
    if a1.get("stop_signal") != 0:
        errors.append("arm1_stop_signal_nonzero")
    if a1.get("checkpoint_pin_verified") is not True or a1.get("manifest_sha256") != exp_msha:
        errors.append("arm1_checkpoint_manifest_mismatch")
    suites = a1.get("suites") if isinstance(a1.get("suites"), dict) else {}
    for skey in ("suite1_quant_parity", "suite2_tier_and_park"):
        st = suites.get(skey) if isinstance(suites.get(skey), dict) else {}
        if not (st.get("ran") is True and st.get("passed") is True):
            errors.append(f"arm1_{skey}_not_passed")
    if not (isinstance(suites.get("suite3_real_model"), dict) and suites["suite3_real_model"].get("ran") is True):
        errors.append("arm1_suite3_did_not_run")

    r1 = a1.get("reference") if isinstance(a1.get("reference"), dict) else {}
    o1 = a1.get("outputs") if isinstance(a1.get("outputs"), dict) else {}
    if r1.get("runtime_id") != expected_runtime_id or r1.get("oracle_revision") != expected_oracle_revision:
        errors.append("arm1_primary_oracle_identity_mismatch")
    if r1.get("tokenizer_sha256") != expected_tokenizer_sha256:
        errors.append("arm1_tokenizer_sha256_mismatch")
    if r1.get("moe_routing_checked") is not True or r1.get("routing_scores_bound") is not True:
        errors.append("arm1_moe_routing_or_scores_not_checked")
    if r1.get("tool_thinking_live_checked") is not True:
        errors.append("arm1_tool_thinking_live_not_checked")
    for req_diag_key in (
        "moe_routing_first_any_flip_by_layer",
        "moe_routing_first_unexplained_flip_by_layer",
        "moe_routing_per_layer",
        "tool_thinking_got_decoded_tools",
        "tool_thinking_ref_decoded_tools",
    ):
        if req_diag_key not in r1:
            errors.append(f"arm1_missing_diag_field:{req_diag_key}")

    raw_bundle_ver = verify_and_extract_raw_oracle_bundle(
        ref_tar_path,
        artifacts_dir / "raw_oracle_primary",
        expected_manifest_sha256=exp_msha,
        expected_oracle_revision=expected_oracle_revision,
        expected_runtime_id=expected_runtime_id,
        extract=extract_raw_bundle,
    )
    if not raw_bundle_ver.get("verified"):
        errors.extend(f"raw_oracle:{e}" for e in raw_bundle_ver.get("errors", []))
    else:
        standalone_ref_sha = pinned_artifacts["reference_manifest.json"]["sha256"]
        tar_ref_sha = raw_bundle_ver.get("manifest_sha256")
        if standalone_ref_sha != tar_ref_sha:
            errors.append("standalone_reference_manifest_sha256_mismatch")

    if dm.get("checkpoint_manifest_sha256") != exp_msha:
        errors.append("native_dump_checkpoint_sha256_mismatch")
    for fkey, skey in (
        ("native_routing_file", "native_routing_sha256"),
        ("native_routing_scores_file", "native_routing_scores_sha256"),
        ("native_greedy_tokens_file", "native_greedy_tokens_sha256"),
        ("native_tool_thinking_tokens_file", "native_tool_thinking_tokens_sha256"),
    ):
        fname = str(dm.get(fkey) or "")
        exp_sha = str(dm.get(skey) or "")
        fpath = artifacts_dir / fname if fname else None
        if not fpath or not fpath.is_file() or not _is_valid_nonzero_sha256(exp_sha):
            errors.append(f"native_dump_missing:{fkey}")
        else:
            got_sha, bsz = sha256_file(fpath)
            if got_sha != exp_sha or bsz <= 0:
                errors.append(f"native_dump_sha256_mismatch:{fname}")

    arm_summaries: dict[str, Any] = {
        "primary_frozen": {
            "qualified": bool(a1.get("qualified")),
            "qualification_reason": a1.get("qualification_reason"),
            "arm1_returncode": arm1_returncode,
            "runtime_id": r1.get("runtime_id"),
            "unmodified_primary_release_record": True,
            "dispatch_provenance": "source_inferred_uninstrumented",
            "has_atomic_dispatch_counters": False,
            "dispatch_label": "unmodified_realugbun_2eb2530e_source_inferred_default_cublas_and_mmvq",
            "unexplained_flips": r1.get("moe_routing_unexplained_flips_count"),
            "tie_resolved_match_rate": r1.get("moe_routing_tie_resolved_match_rate"),
            "exact_match_rate": r1.get("moe_routing_exact_match_rate"),
            "greedy_ref_prefix_match": r1.get("greedy_ref_prefix_match"),
            "tool_names_match": r1.get("tool_thinking_tool_names_match"),
            "tool_calls_exact_match": r1.get("tool_thinking_tool_calls_exact_match"),
        }
    }
    required_counter_keys = (
        "cublas_f32_calls",
        "cublas_f32_quant_calls",
        "cublas_bf16_calls",
        "cublas_bf16_quant_calls",
        "cublas_f16_calls",
        "cublas_f16_quant_calls",
        "mmvq_total_calls",
        "mmvq_dense_calls",
        "mmvq_id_calls",
        "mmvq_fused_calls",
        "mmq_calls",
        "mmq_few_calls",
        "mul_mat_id_fallback_calls",
        "mul_mat_id_fallback_slices",
    )
    arm_dispatch_rules: dict[str, dict[str, Any]] = {
        "f32_cublas": {
            "no_mmvq": False,
            "cublas_compute_type_env": "f32",
            "f32_quant_pos": True,
            "f32_quant_zero": False,
            "bf16_all_zero": True,
            "bf16_quant_zero": True,
            "f16_all_zero": True,
            "f16_quant_pos": False,
            "mmvq_zero": False,
            "mmvq_pos": True,
            "fallback_pos": False,
        },
        "default_nommvq": {
            "no_mmvq": True,
            "cublas_compute_type_env": "unset",
            "f32_quant_pos": False,
            "f32_quant_zero": True,
            "bf16_all_zero": False,  # non-quant BF16 calls (e.g. 242) are allowed when bf16_quant==0
            "bf16_quant_zero": True,
            "f16_all_zero": False,
            "f16_quant_pos": True,
            "mmvq_zero": True,
            "mmvq_pos": False,
            "fallback_pos": True,
        },
        "f32_nommvq": {
            "no_mmvq": True,
            "cublas_compute_type_env": "f32",
            "f32_quant_pos": True,
            "f32_quant_zero": False,
            "bf16_all_zero": True,
            "bf16_quant_zero": True,
            "f16_all_zero": True,
            "f16_quant_pos": False,
            "mmvq_zero": True,
            "mmvq_pos": False,
            "fallback_pos": True,
        },
    }

    def _valid_nonneg_int(val: Any) -> int | None:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return None
        return val

    for arm_name, rules in arm_dispatch_rules.items():
        cmp_p = artifacts_dir / f"diag_compare_{arm_name}.json"
        cnt_p = artifacts_dir / f"oracle_counts_{arm_name}.json"
        ctar_p = artifacts_dir / f"ref_bundle_{arm_name}_compact.tar.gz"
        if not cmp_p.is_file():
            errors.append(f"diag_compare_missing:{arm_name}")
            continue
        if not cnt_p.is_file():
            errors.append(f"oracle_counts_missing:{arm_name}")
            continue
        if not ctar_p.is_file() or ctar_p.stat().st_size <= 0:
            errors.append(f"compact_bundle_missing:{arm_name}")
        try:
            cmp_doc = json.loads(cmp_p.read_text(encoding="utf-8"))
            cnt_doc = json.loads(cnt_p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            errors.append(f"diag_arm_json_parse_failed:{arm_name}:{exc}")
            continue

        if cmp_doc.get("diagnostic_comparison_only") is not True or cmp_doc.get("primary_qualification_record") is not False:
            errors.append(f"diag_compare_bad_labels:{arm_name}")
        if cmp_doc.get("arm_label") != arm_name or cmp_doc.get("manifest_sha256") != exp_msha:
            errors.append(f"diag_compare_identity_mismatch:{arm_name}")
        cref = cmp_doc.get("reference") if isinstance(cmp_doc.get("reference"), dict) else {}
        if cref.get("got_logits_sha256") != o1.get("eval_logits_sha256"):
            errors.append(f"diag_compare_native_logits_sha_mismatch:{arm_name}")
        if cref.get("got_routing_sha256") != r1.get("got_routing_sha256"):
            errors.append(f"diag_compare_native_routing_sha_mismatch:{arm_name}")
        if cref.get("moe_routing_checked") is not True or cref.get("routing_scores_bound") is not True:
            errors.append(f"diag_compare_routing_unchecked:{arm_name}")

        if not isinstance(cnt_doc, dict):
            errors.append(f"oracle_counts_not_object:{arm_name}")
            continue
        if cnt_doc.get("patch_id") != "realugbun_diag_no_mmvq_v1" or cnt_doc.get("force_cublas_compiled") is not True:
            errors.append(f"oracle_counts_bad_patch_header:{arm_name}")
        if cnt_doc.get("no_mmvq_env") is not rules["no_mmvq"]:
            errors.append(f"oracle_counts_no_mmvq_env_mismatch:{arm_name}")
        if cnt_doc.get("cublas_compute_type_env") != rules["cublas_compute_type_env"]:
            errors.append(f"oracle_counts_cublas_compute_type_env_mismatch:{arm_name}")

        parsed_counts: dict[str, int] = {}
        missing_or_bad = False
        for ckey in required_counter_keys:
            if ckey not in cnt_doc:
                errors.append(f"oracle_counts_missing_key:{arm_name}:{ckey}")
                missing_or_bad = True
                continue
            iv = _valid_nonneg_int(cnt_doc.get(ckey))
            if iv is None:
                errors.append(f"oracle_counts_invalid_int:{arm_name}:{ckey}")
                missing_or_bad = True
                continue
            parsed_counts[ckey] = iv

        if not missing_or_bad:
            if parsed_counts["cublas_f32_calls"] < parsed_counts["cublas_f32_quant_calls"]:
                errors.append(f"oracle_counts_f32_total_lt_quant:{arm_name}")
            if parsed_counts["cublas_bf16_calls"] < parsed_counts["cublas_bf16_quant_calls"]:
                errors.append(f"oracle_counts_bf16_total_lt_quant:{arm_name}")
            if parsed_counts["cublas_f16_calls"] < parsed_counts["cublas_f16_quant_calls"]:
                errors.append(f"oracle_counts_f16_total_lt_quant:{arm_name}")
            if (
                parsed_counts["mmvq_total_calls"]
                != parsed_counts["mmvq_dense_calls"] + parsed_counts["mmvq_id_calls"]
            ):
                errors.append(f"oracle_counts_mmvq_sum_mismatch:{arm_name}")
            if parsed_counts["mmvq_fused_calls"] > parsed_counts["mmvq_total_calls"]:
                errors.append(f"oracle_counts_mmvq_fused_gt_total:{arm_name}")
            if parsed_counts["mmq_calls"] != 0 or parsed_counts["mmq_few_calls"] != 0:
                errors.append(f"oracle_counts_mmq_nonzero:{arm_name}")
            if rules["bf16_all_zero"] and parsed_counts["cublas_bf16_calls"] != 0:
                errors.append(f"oracle_counts_bf16_nonzero:{arm_name}")
            if rules["bf16_quant_zero"] and parsed_counts["cublas_bf16_quant_calls"] != 0:
                errors.append(f"oracle_counts_bf16_quant_nonzero:{arm_name}")
            if rules["f16_all_zero"] and (
                parsed_counts["cublas_f16_calls"] != 0 or parsed_counts["cublas_f16_quant_calls"] != 0
            ):
                errors.append(f"oracle_counts_f16_nonzero:{arm_name}")
            if rules["f16_quant_pos"] and parsed_counts["cublas_f16_quant_calls"] <= 0:
                errors.append(f"oracle_counts_f16_quant_not_positive:{arm_name}")
            if rules["f32_quant_pos"] and parsed_counts["cublas_f32_quant_calls"] <= 0:
                errors.append(f"oracle_counts_f32_quant_not_positive:{arm_name}")
            if rules["f32_quant_zero"] and parsed_counts["cublas_f32_quant_calls"] != 0:
                errors.append(f"oracle_counts_f32_quant_nonzero:{arm_name}")
            if rules["mmvq_zero"] and (
                parsed_counts["mmvq_total_calls"] != 0
                or parsed_counts["mmvq_dense_calls"] != 0
                or parsed_counts["mmvq_id_calls"] != 0
                or parsed_counts["mmvq_fused_calls"] != 0
            ):
                errors.append(f"oracle_counts_mmvq_nonzero:{arm_name}")
            if rules["mmvq_pos"] and parsed_counts["mmvq_total_calls"] <= 0:
                errors.append(f"oracle_counts_mmvq_not_positive:{arm_name}")
            if rules["fallback_pos"] and parsed_counts["mul_mat_id_fallback_calls"] <= 0:
                errors.append(f"oracle_counts_mul_mat_id_fallback_not_positive:{arm_name}")
            if rules["fallback_pos"] and parsed_counts["mul_mat_id_fallback_slices"] <= 0:
                errors.append(f"oracle_counts_mul_mat_id_fallback_slices_not_positive:{arm_name}")
            if (
                rules["fallback_pos"]
                and parsed_counts["mul_mat_id_fallback_calls"] > 0
                and parsed_counts["mul_mat_id_fallback_slices"] < parsed_counts["mul_mat_id_fallback_calls"]
            ):
                errors.append(f"oracle_counts_mul_mat_id_fallback_slices_lt_calls:{arm_name}")

        if arm_name == "default_nommvq" and not missing_or_bad:
            obs_label = (
                f"fp16_quant_cublas_{parsed_counts['cublas_f16_quant_calls']}"
                f"_bf16_nonquant_{parsed_counts['cublas_bf16_calls']}"
                f"_bf16_quant_{parsed_counts['cublas_bf16_quant_calls']}"
                f"_f32_quant_{parsed_counts['cublas_f32_quant_calls']}"
                f"_mmvq_{parsed_counts['mmvq_total_calls']}"
            )
        elif arm_name == "f32_cublas" and not missing_or_bad:
            obs_label = (
                f"f32_quant_cublas_{parsed_counts['cublas_f32_quant_calls']}"
                f"_mmvq_{parsed_counts['mmvq_total_calls']}"
            )
        elif arm_name == "f32_nommvq" and not missing_or_bad:
            obs_label = (
                f"f32_quant_cublas_{parsed_counts['cublas_f32_quant_calls']}"
                f"_fp16_0_bf16_0_mmvq_{parsed_counts['mmvq_total_calls']}"
            )
        else:
            obs_label = f"unverified_{arm_name}"

        arm_summaries[arm_name] = {
            "runtime_id": cref.get("runtime_id"),
            "diagnostic_only_non_qualifying": True,
            "dispatch_provenance": "instrumented_atomic_counters",
            "has_atomic_dispatch_counters": True,
            "observed_dispatch_label": obs_label,
            "dispatch_counts": cnt_doc,
            "unexplained_flips": cref.get("moe_routing_unexplained_flips_count"),
            "tie_resolved_match_rate": cref.get("moe_routing_tie_resolved_match_rate"),
            "exact_match_rate": cref.get("moe_routing_exact_match_rate"),
            "greedy_ref_prefix_match": cref.get("greedy_ref_prefix_match"),
            "tool_names_match": cref.get("tool_thinking_tool_names_match"),
            "tool_calls_exact_match": cref.get("tool_thinking_tool_calls_exact_match"),
            "frozen_gate_eval": cmp_doc.get("frozen_gate_eval"),
        }

    return {
        "verified": len(errors) == 0,
        "verifier_schema": "stage2b_diag_observed_dispatch_v2",
        "stage": "2b-diag",
        "primary_qualified": bool(a1.get("qualified")),
        "primary_dispatch_provenance_note": (
            "Unmodified primary oracle (realugbun/llama.cpp@2eb2530e) has no patched atomic dispatch counter dump; "
            "its default cuBLAS + MMVQ dispatch is source-inferred (source_inferred_uninstrumented), distinct from "
            "the three instrumented diagnostic arms (instrumented_atomic_counters)."
        ),
        "errors": errors,
        "expected_manifest_sha256": exp_msha,
        "oracle_revision": expected_oracle_revision,
        "runtime_id": expected_runtime_id,
        "expected_pinned_artifact_count": len(STAGE2B_DIAG_PINNED_ARTIFACT_NAMES),
        "verified_pinned_artifact_count": sum(1 for v in pinned_artifacts.values() if v["present"] and v["byte_size"] > 0),
        "pinned_artifacts": pinned_artifacts,
        "raw_oracle_bundle": raw_bundle_ver,
        "arms": arm_summaries,
    }


CAUSAL_REPLAY_EXPECTED_C0_SHA256 = "ce11111a9698c725c937525f1f8aa572687b7dd2e13627026c67fb7f3ccb6e3c"
CAUSAL_REPLAY_EXPECTED_C0_GREEDY_SHA256 = "e59377bf0da17dcd4ddc6561bed51ec33c037793b2246b93821633fb86d32bdd"
CAUSAL_REPLAY_ONLY_REQUIRED_SKIPPED_LEGACY_SUITE3_CHECKS: tuple[str, ...] = (
    "suite3_teacher_forced_eval_logits_and_perplexity",
    "suite3_reference_logit_and_routing_audit",
    "suite3_827_checkpoint_rollback_restore_bitwise_parity",
    "suite3_836_park_weights_vram_free_and_post_park_bitwise_parity",
    "suite3_evict_caches_and_post_evict_bitwise_parity",
    "suite3_827_cache_on_off_full_logits_and_greedy_parity",
    "suite3_cold_generate_throughput_and_64tok_greedy_ref",
    "suite3_tool_thinking_live_parity",
    "suite3_cross_arm_comparison",
    "suite3_diag_dump_and_paired_references",
)
CAUSAL_REPLAY_ARM_KEYS: tuple[str, ...] = (
    "C0_control_free",
    "C1_impose_l11_pos5_only_ids",
    "C2_impose_l11_pos14_only_ids",
    "C3_impose_l11_pos5_and_pos14_ids",
    "W3_impose_l11_pos5_and_pos14_ids_and_oracle_weights",
)
CAUSAL_REPLAY_V2_REQUIRED_ARM_KEYS: tuple[str, ...] = (
    "C0_control_free",
    "C3_paired_control_l11_pos5_pos14_ids",
    "C4_impose_c3_plus_l20_pos8_ids",
)
CAUSAL_REPLAY_V2_GATED_C5_ARM_KEY = "C5_impose_c4_plus_l41_pos5_ids"
CAUSAL_REPLAY_V2_EXPECTED_C3_MISMATCH_SIG_SHA256 = (
    "87b8410daa65a36abcf0e1edf1004162ba22977544d4b6784880c9f1ff317f7b"
)
CAUSAL_REPLAY_V2_EXPECTED_C3_GREEDY_SHA256 = (
    "02e85cc818bad72a777ff9d49e3a6a5840e40f6be4f133a6d6d36ccd77ccfcfe"
)


def compute_c3_mismatch_signature_sha256(c3_arm: dict[str, Any]) -> tuple[int, str]:
    """Compute canonical UTF-8 SHA-256 of sorted [layer_id,position,sorted(native_only),sorted(oracle_only)] rows."""
    eff = c3_arm.get("intervention_effect_vs_control") or {}
    raw_rows = list(eff.get("still_mismatched_rows") or []) + list(eff.get("newly_introduced_rows") or [])
    rows = [
        [
            int(r["layer_id"]),
            int(r["position"]),
            sorted(int(x) for x in r["native_only_ids"]),
            sorted(int(x) for x in r["oracle_only_ids"]),
        ]
        for r in raw_rows
    ]
    rows.sort()
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return len(rows), hashlib.sha256(payload).hexdigest()


def verify_causal_replay_v2_synced_artifacts(
    artifacts_dir: Path,
    *,
    expected_manifest_sha256: str,
    expected_oracle_revision: str,
    expected_c0_routing_sha256: str = CAUSAL_REPLAY_EXPECTED_C0_SHA256,
    expected_c0_greedy_sha256: str | None = None,
    expected_c3_counts: tuple[int, int, int] = (594, 3, 73),
    expected_c3_mismatch_sig_sha256: str = CAUSAL_REPLAY_V2_EXPECTED_C3_MISMATCH_SIG_SHA256,
    expected_c3_greedy_sha256: str = CAUSAL_REPLAY_V2_EXPECTED_C3_GREEDY_SHA256,
    allow_routing_and_greedy_only: bool = False,
    require_causal_replay_only_gate2_report: bool = False,
) -> dict[str, Any]:
    """Fail-closed verification of synced v2 L20/pos8 paired-control (and optional gated C5) artifacts."""
    errors: list[str] = []
    counts_p = artifacts_dir / "oracle_counts_f32_nommvq.json"
    man_p = artifacts_dir / "reference_manifest.json"
    tar_p = artifacts_dir / "ref_f32_nommvq_ffn_norm_compact.tar.gz"
    rep_p = artifacts_dir / "causal_replay_report.json"

    # Reuse Step A counts, manifest, and compact tar checks via v1 helper logic on those 3 artifacts.
    base_chk = verify_causal_replay_synced_artifacts(
        artifacts_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_oracle_revision=expected_oracle_revision,
        expected_c0_routing_sha256=expected_c0_routing_sha256,
    )
    for e in base_chk.get("errors", []):
        if not e.startswith("causal_"):
            errors.append(e)

    man_ref_logits_sha = ""
    if man_p.is_file():
        try:
            man_ref_logits_sha = str(json.loads(man_p.read_text(encoding="utf-8")).get("reference_logits_sha256") or "")
        except Exception:
            man_ref_logits_sha = ""

    rep_doc: dict[str, Any] = {}
    if not rep_p.is_file():
        errors.append("missing_artifact:causal_replay_report.json")
    else:
        rep_doc = json.loads(rep_p.read_text(encoding="utf-8"))
        if rep_doc.get("plan_id") != "glm5_stage2b_causal_replay_v2_l20_pos8":
            errors.append(f"causal_v2_bad_plan_id:{rep_doc.get('plan_id')}")
        if rep_doc.get("diagnostic_only_non_qualifying") is not True:
            errors.append("causal_v2_not_marked_diagnostic_only")
        if allow_routing_and_greedy_only:
            if rep_doc.get("diagnostic_mode") != "routing_and_greedy_only_pending_nl_logits":
                errors.append(f"causal_v2_bad_rg_only_diagnostic_mode:{rep_doc.get('diagnostic_mode')}")
            if rep_doc.get("readouts_complete") is not False:
                errors.append("causal_v2_rg_only_must_mark_readouts_complete_false")
            if rep_doc.get("routing_and_greedy_readouts_complete") is not True:
                errors.append("causal_v2_rg_only_routing_and_greedy_incomplete")
            if rep_doc.get("nl_logit_parity_pending") is not True:
                errors.append("causal_v2_rg_only_missing_nl_logit_parity_pending")
            if not man_ref_logits_sha or rep_doc.get("pending_reference_logits_sha256") != man_ref_logits_sha:
                errors.append("causal_v2_rg_only_pending_logits_sha256_mismatch")
        else:
            if rep_doc.get("readouts_complete") is not True:
                errors.append("causal_v2_readouts_incomplete")
            if rep_doc.get("nl_logit_parity_pending") is True:
                errors.append("causal_v2_unexpected_nl_logit_parity_pending")
        if rep_doc.get("c0_baseline_verified") is not True:
            errors.append("causal_v2_c0_baseline_not_verified")
        if rep_doc.get("control_native_routing_sha256") != expected_c0_routing_sha256:
            errors.append("causal_v2_c0_routing_sha256_mismatch")
        if rep_doc.get("c3_paired_control_verified") is not True:
            errors.append("causal_v2_c3_paired_control_not_verified")

        # Experiment 1 must declare rank-slot and expert-ID-aligned weight errors separately.
        exp1 = rep_doc.get("experiment_1_shared_router_inputs") or {}
        for sub_k in ("native_cuda_vs_reference", "native_cpu_f64acc_vs_reference", "native_cuda_vs_native_cpu"):
            sub = exp1.get(sub_k)
            if not isinstance(sub, dict):
                errors.append(f"causal_v2_exp1_missing:{sub_k}")
                continue
            if sub.get("weight_error_metrics_declared_separately") is not True:
                errors.append(f"causal_v2_exp1_weight_metrics_not_separated:{sub_k}")
            if not isinstance(sub.get("overall_rank_slot_weight_residual"), dict):
                errors.append(f"causal_v2_exp1_missing_rank_slot_weight_residual:{sub_k}")
            if not isinstance(sub.get("overall_expert_id_aligned_weight_residual"), dict):
                errors.append(f"causal_v2_exp1_missing_expert_id_aligned_weight_residual:{sub_k}")

        exp2 = rep_doc.get("experiment_2_causal_route_imposition") or {}
        c0 = exp2.get("C0_control_free") or {}
        if (c0.get("free_exact_rows"), c0.get("free_boundary_flip_rows"), c0.get("free_unexplained_flip_rows")) != (
            637,
            2,
            33,
        ):
            errors.append("causal_v2_c0_counts_mismatch")
        c0_greedy_sha = ((c0.get("greedy_64tok_parity") or {}).get("greedy_tokens_sha256")) if isinstance(c0, dict) else None
        if expected_c0_greedy_sha256 is not None:
            if c0_greedy_sha != expected_c0_greedy_sha256:
                errors.append(f"causal_v2_c0_greedy_sha256_mismatch:{c0_greedy_sha}")
            rep_c0_gsha = rep_doc.get("c0_greedy_sha256")
            if rep_c0_gsha is not None and rep_c0_gsha != expected_c0_greedy_sha256:
                errors.append(f"causal_v2_c0_reported_greedy_sha256_mismatch:{rep_c0_gsha}")

        c3 = exp2.get("C3_paired_control_l11_pos5_pos14_ids") or {}
        if (c3.get("free_exact_rows"), c3.get("free_boundary_flip_rows"), c3.get("free_unexplained_flip_rows")) != expected_c3_counts:
            errors.append("causal_v2_c3_paired_control_counts_mismatch")

        # Predeclared C3 identity binding BEFORE scoring C4/C5: exact 76 mismatch rows SHA-256 + 64-tok greedy SHA-256.
        c3_sig_count, c3_sig_sha = (0, "")
        c3_greedy_sha = ((c3.get("greedy_64tok_parity") or {}).get("greedy_tokens_sha256")) if isinstance(c3, dict) else None
        if isinstance(c3, dict):
            try:
                c3_sig_count, c3_sig_sha = compute_c3_mismatch_signature_sha256(c3)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"causal_v2_c3_mismatch_rows_malformed:{exc}")
            else:
                expected_mismatch_rows = expected_c3_counts[1] + expected_c3_counts[2]
                if c3_sig_count != expected_mismatch_rows:
                    errors.append(f"causal_v2_c3_mismatch_row_count:{c3_sig_count}!={expected_mismatch_rows}")
                if c3_sig_sha != expected_c3_mismatch_sig_sha256:
                    errors.append(f"causal_v2_c3_mismatch_signature_mismatch:{c3_sig_sha}")
                rep_c3_sig = rep_doc.get("c3_paired_control_mismatch_signature_sha256")
                if rep_c3_sig is not None and rep_c3_sig != c3_sig_sha:
                    errors.append("causal_v2_c3_reported_signature_differs_from_recomputed")
            if c3_greedy_sha != expected_c3_greedy_sha256:
                errors.append(f"causal_v2_c3_greedy_sha256_mismatch:{c3_greedy_sha}")

        def _check_arm(arm_k: str, arm: Any, *, require_layer_cone: bool, expected_control_id: str | None) -> None:
            if not isinstance(arm, dict):
                errors.append(f"causal_v2_missing_arm:{arm_k}")
                return
            if expected_control_id is not None and arm.get("control_arm_id") != expected_control_id:
                errors.append(f"causal_v2_bad_control_arm_id:{arm_k}:{arm.get('control_arm_id')}")
            if arm.get("all_imposed_sites_matched_ref") is not True:
                errors.append(f"causal_v2_imposed_sites_mismatch:{arm_k}")
            nl = arm.get("nl_logit_parity") or {}
            gr = arm.get("greedy_64tok_parity") or {}
            nc = arm.get("negative_control") or {}
            if allow_routing_and_greedy_only:
                if nl.get("status") != "pending_missing_reference_logits":
                    errors.append(f"causal_v2_bad_nl_pending_status:{arm_k}")
                if nl.get("reference_logits_present") is not False:
                    errors.append(f"causal_v2_bad_nl_present_flag:{arm_k}")
                if nl.get("positions_checked") != 0:
                    errors.append(f"causal_v2_bad_nl_pending_positions:{arm_k}")
                if not man_ref_logits_sha or nl.get("expected_reference_logits_sha256") != man_ref_logits_sha:
                    errors.append(f"causal_v2_bad_nl_expected_sha256:{arm_k}")
                ev_sha = str(nl.get("eval_logits_sha256") or "")
                if len(ev_sha) != 64 or any(c not in "0123456789abcdef" for c in ev_sha) or ev_sha == "0" * 64:
                    errors.append(f"causal_v2_bad_nl_eval_logits_sha256:{arm_k}")
            else:
                if nl.get("positions_checked") != 127:
                    errors.append(f"causal_v2_bad_nl_positions:{arm_k}")
            if gr.get("generated_tokens") != 64:
                errors.append(f"causal_v2_bad_greedy_tokens:{arm_k}")
            nc_keys = [
                "all_prefix_positions_bitwise_equal",
                "target_topk_bitwise_equal_vs_control",
                "target_scores_bitwise_equal_vs_control",
                "target_expected_id_diff_matched",
            ]
            if require_layer_cone:
                nc_keys.extend(["all_prefix_layers_bitwise_equal", "same_layer_free_positions_bitwise_equal"])
            for nc_k in nc_keys:
                if nc.get(nc_k) is not True:
                    errors.append(f"causal_v2_nc_failed:{arm_k}:{nc_k}")

        _check_arm("C0_control_free", exp2.get("C0_control_free"), require_layer_cone=False, expected_control_id="C0_control_free")
        _check_arm(
            "C3_paired_control_l11_pos5_pos14_ids",
            exp2.get("C3_paired_control_l11_pos5_pos14_ids"),
            require_layer_cone=True,
            expected_control_id="C0_control_free",
        )
        c4 = exp2.get("C4_impose_c3_plus_l20_pos8_ids")
        _check_arm(
            "C4_impose_c3_plus_l20_pos8_ids",
            c4,
            require_layer_cone=True,
            expected_control_id="C3_paired_control_l11_pos5_pos14_ids",
        )
        if isinstance(c4, dict):
            c4_vs_c0 = c4.get("audit_vs_c0")
            if not isinstance(c4_vs_c0, dict) or c4_vs_c0.get("control_arm_id") != "C0_control_free":
                errors.append("causal_v2_c4_missing_audit_vs_c0")
            elif (c4_vs_c0.get("negative_control") or {}).get("all_prefix_positions_bitwise_equal") is not True:
                errors.append("causal_v2_c4_vs_c0_prefix_nc_failed")

        warrant = rep_doc.get("c5_l41_pos5_warrant_decision")
        if not isinstance(warrant, dict):
            errors.append("causal_v2_missing_c5_warrant_decision")
        else:
            warranted = warrant.get("warranted")
            c5_exec = warrant.get("c5_executed")
            c5_arm = exp2.get(CAUSAL_REPLAY_V2_GATED_C5_ARM_KEY)
            if not isinstance(warranted, bool) or not isinstance(c5_exec, bool):
                errors.append("causal_v2_bad_c5_warrant_flags")
            elif c5_exec and not warranted:
                errors.append("causal_v2_c5_executed_without_warrant")
            elif c5_exec:
                _check_arm(
                    CAUSAL_REPLAY_V2_GATED_C5_ARM_KEY,
                    c5_arm,
                    require_layer_cone=True,
                    expected_control_id="C4_impose_c3_plus_l20_pos8_ids",
                )
                if isinstance(c5_arm, dict):
                    c5_vs_c0 = c5_arm.get("audit_vs_c0")
                    if not isinstance(c5_vs_c0, dict) or c5_vs_c0.get("control_arm_id") != "C0_control_free":
                        errors.append("causal_v2_c5_missing_audit_vs_c0")
            else:
                if c5_arm is not None:
                    errors.append("causal_v2_unexpected_c5_arm_when_not_executed")

        if require_causal_replay_only_gate2_report:
            if rep_doc.get("execution_mode") != "causal_replay_only_single_backend_load":
                errors.append(f"causal_v2_bad_execution_mode:{rep_doc.get('execution_mode')}")
            if rep_doc.get("single_backend_load") is not True:
                errors.append("causal_v2_missing_single_backend_load")
            if rep_doc.get("fresh_session_reset_per_arm") is not True:
                errors.append("causal_v2_missing_fresh_session_reset_per_arm")
            rep_skipped = rep_doc.get("skipped_legacy_suite3_checks")
            if not isinstance(rep_skipped, list):
                errors.append("causal_v2_report_missing_skipped_legacy_suite3_checks")
                rep_skipped = []
            for req_sk in CAUSAL_REPLAY_ONLY_REQUIRED_SKIPPED_LEGACY_SUITE3_CHECKS:
                if req_sk not in rep_skipped:
                    errors.append(f"causal_v2_report_missing_skipped_check:{req_sk}")

            g2_p = artifacts_dir / "gate2_causal_smoke.json"
            if not g2_p.is_file():
                errors.append("missing_artifact:gate2_causal_smoke.json")
            else:
                g2 = json.loads(g2_p.read_text(encoding="utf-8"))
                if g2.get("qualified") is not False:
                    errors.append("causal_v2_gate2_must_not_qualify")
                if g2.get("diagnostic_smoke") is not True:
                    errors.append("causal_v2_gate2_diagnostic_smoke_not_true")
                if g2.get("causal_replay_only") is not True:
                    errors.append("causal_v2_gate2_causal_replay_only_not_true")
                if g2.get("causal_replay_executed") is not True:
                    errors.append("causal_v2_gate2_causal_replay_executed_not_true")
                if g2.get("diagnostic_passed") is not True:
                    errors.append("causal_v2_gate2_diagnostic_passed_not_true")
                if g2.get("qualification_reason") != "causal_replay_only_diagnostic_not_for_qualification":
                    errors.append(f"causal_v2_gate2_bad_reason:{g2.get('qualification_reason')}")
                if g2.get("checkpoint_pin_verified") is not True or g2.get("manifest_sha256") != expected_manifest_sha256:
                    errors.append("causal_v2_gate2_checkpoint_pin_mismatch")
                g2_skipped = g2.get("skipped_legacy_suite3_checks")
                if not isinstance(g2_skipped, list) or g2_skipped != rep_skipped:
                    errors.append("causal_v2_gate2_skipped_legacy_suite3_checks_mismatch")
                gb = g2.get("budget") or {}
                if gb.get("post_park_freed_bytes") != 0 or gb.get("post_park_bitwise_equal") is not False:
                    errors.append("causal_v2_gate2_unexpected_park_weights_execution")
                if (
                    gb.get("post_evict_bitwise_equal") is not False
                    or gb.get("post_ckpt_restore_bitwise_equal") is not False
                    or gb.get("cache_on_off_greedy_equal") is not False
                    or gb.get("cache_on_off_full_logits_bitwise_equal") is not False
                ):
                    errors.append("causal_v2_gate2_unexpected_legacy_suite3_flags_set")
                if gb.get("vram_budget_enforced") is not True:
                    errors.append("causal_v2_gate2_vram_budget_not_enforced")
                if int(gb.get("warm_experts") or 0) != 0 or int(gb.get("cold_experts") or 0) != 0 or int(gb.get("hot_experts") or 0) <= 0:
                    errors.append("causal_v2_gate2_not_all_hot")

    return {
        "verified": len(errors) == 0,
        "verifier_schema": "glm5_stage2b_causal_replay_v2_l20_pos8",
        "stage": "causal-replay-v2",
        "diagnostic_only_non_qualifying": True,
        "execution_mode": rep_doc.get("execution_mode") if rep_doc else None,
        "diagnostic_mode": rep_doc.get("diagnostic_mode") if rep_doc else None,
        "nl_logit_parity_pending": bool(rep_doc.get("nl_logit_parity_pending", False)) if rep_doc else None,
        "pending_reference_logits_sha256": rep_doc.get("pending_reference_logits_sha256") if rep_doc else None,
        "skipped_legacy_suite3_checks": rep_doc.get("skipped_legacy_suite3_checks") if rep_doc else None,
        "errors": errors,
        "control_native_routing_sha256": rep_doc.get("control_native_routing_sha256"),
        "c0_greedy_tokens_sha256": ((rep_doc.get("experiment_2_causal_route_imposition") or {}).get("C0_control_free") or {}).get("greedy_64tok_parity", {}).get("greedy_tokens_sha256") if rep_doc else None,
        "c3_paired_control_routing_sha256": rep_doc.get("c3_paired_control_routing_sha256"),
        "c3_mismatch_signature_sha256": c3_sig_sha if rep_doc else None,
        "c3_greedy_tokens_sha256": c3_greedy_sha if rep_doc else None,
        "c5_warranted": (rep_doc.get("c5_l41_pos5_warrant_decision") or {}).get("warranted"),
        "c5_executed": (rep_doc.get("c5_l41_pos5_warrant_decision") or {}).get("c5_executed"),
        "dispatch_counts": base_chk.get("dispatch_counts", {}),
    }


def verify_causal_replay_synced_artifacts(
    artifacts_dir: Path,
    *,
    expected_manifest_sha256: str,
    expected_oracle_revision: str,
    expected_c0_routing_sha256: str = CAUSAL_REPLAY_EXPECTED_C0_SHA256,
) -> dict[str, Any]:
    """Fail-closed verification of synced causal-replay Step A + Step B artifacts."""
    errors: list[str] = []
    counts_p = artifacts_dir / "oracle_counts_f32_nommvq.json"
    man_p = artifacts_dir / "reference_manifest.json"
    tar_p = artifacts_dir / "ref_f32_nommvq_ffn_norm_compact.tar.gz"
    rep_p = artifacts_dir / "causal_replay_report.json"

    counts_doc: dict[str, Any] = {}
    if not counts_p.is_file():
        errors.append("missing_artifact:oracle_counts_f32_nommvq.json")
    else:
        counts_doc = json.loads(counts_p.read_text(encoding="utf-8"))
        if counts_doc.get("patch_id") != "realugbun_diag_no_mmvq_v1":
            errors.append(f"counts_bad_patch_id:{counts_doc.get('patch_id')}")
        if counts_doc.get("force_cublas_compiled") is not True or counts_doc.get("no_mmvq_env") is not True:
            errors.append("counts_bad_compile_or_no_mmvq_env")
        if counts_doc.get("cublas_compute_type_env") != "f32":
            errors.append(f"counts_bad_compute_type:{counts_doc.get('cublas_compute_type_env')}")
        if int(counts_doc.get("cublas_f32_quant_calls", 0)) <= 0:
            errors.append("counts_zero_f32_quant_calls")
        if any(
            int(counts_doc.get(k, -1)) != 0
            for k in (
                "cublas_f16_calls",
                "cublas_f16_quant_calls",
                "cublas_bf16_calls",
                "cublas_bf16_quant_calls",
                "mmvq_total_calls",
                "mmvq_dense_calls",
                "mmvq_id_calls",
            )
        ):
            errors.append("counts_nonzero_f16_bf16_or_mmvq")
        if int(counts_doc.get("mul_mat_id_fallback_calls", 0)) <= 0 or int(
            counts_doc.get("mul_mat_id_fallback_slices", 0)
        ) < int(counts_doc.get("mul_mat_id_fallback_calls", 0)):
            errors.append("counts_bad_fallback_calls")

    man_doc: dict[str, Any] = {}
    if not man_p.is_file():
        errors.append("missing_artifact:reference_manifest.json")
    else:
        man_doc = json.loads(man_p.read_text(encoding="utf-8"))
        if man_doc.get("checkpoint_manifest_sha256") != expected_manifest_sha256:
            errors.append("manifest_checkpoint_sha256_mismatch")
        if man_doc.get("oracle_revision") != expected_oracle_revision:
            errors.append("manifest_oracle_revision_mismatch")
        if man_doc.get("positions_checked") != 127 or man_doc.get("moe_routing_probes_checked") != 16:
            errors.append("manifest_bad_positions_or_probes")
        if man_doc.get("greedy_decode_tokens") != 64:
            errors.append("manifest_bad_greedy_decode_tokens")
        if man_doc.get("reference_ffn_norm_shape") != [16, 42, 4096]:
            errors.append("manifest_bad_ffn_norm_shape")
        if man_doc.get("reference_routing_weights_paired_with_reference_routing") is not True:
            errors.append("manifest_weights_unpaired")

    if not tar_p.is_file() or tar_p.stat().st_size == 0:
        errors.append("missing_or_empty_artifact:ref_f32_nommvq_ffn_norm_compact.tar.gz")
    elif man_doc:
        compact_expected = {
            "prompt_ids.i32": ("prompt_ids_sha256", 512),
            "reference_routing.i32": ("reference_routing_sha256", 21504),
            "reference_routing_scores.f32": ("reference_routing_scores_sha256", 774144),
            "reference_routing_logits.f32": ("reference_routing_logits_sha256", 774144),
            "reference_routing_weights.f32": ("reference_routing_weights_sha256", 21504),
            "reference_ffn_norm.f32": ("reference_ffn_norm_sha256", 11010048),
            "reference_greedy_tokens.i32": ("reference_greedy_tokens_sha256", 256),
        }
        with tarfile.open(tar_p, "r:gz") as tf:
            members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
            for fn, (sk, eb) in compact_expected.items():
                mem = members.get(fn)
                if mem is None:
                    errors.append(f"compact_tar_missing:{fn}")
                    continue
                if mem.size != eb:
                    errors.append(f"compact_tar_size_mismatch:{fn}:{mem.size}!={eb}")
                    continue
                fobj = tf.extractfile(mem)
                data = fobj.read() if fobj is not None else b""
                if hashlib.sha256(data).hexdigest() != man_doc.get(sk):
                    errors.append(f"compact_tar_sha256_mismatch:{fn}")

    rep_doc: dict[str, Any] = {}
    if not rep_p.is_file():
        errors.append("missing_artifact:causal_replay_report.json")
    else:
        rep_doc = json.loads(rep_p.read_text(encoding="utf-8"))
        if rep_doc.get("readouts_complete") is not True:
            errors.append("causal_readouts_incomplete")
        if rep_doc.get("c0_baseline_verified") is not True:
            errors.append("causal_c0_baseline_not_verified")
        if rep_doc.get("control_native_routing_sha256") != expected_c0_routing_sha256:
            errors.append("causal_c0_routing_sha256_mismatch")
        exp2 = rep_doc.get("experiment_2_causal_route_imposition") or {}
        c0 = exp2.get("C0_control_free") or {}
        if (c0.get("free_exact_rows"), c0.get("free_boundary_flip_rows"), c0.get("free_unexplained_flip_rows")) != (
            637,
            2,
            33,
        ):
            errors.append("causal_c0_counts_mismatch")
        for arm_k in CAUSAL_REPLAY_ARM_KEYS:
            arm = exp2.get(arm_k)
            if not isinstance(arm, dict):
                errors.append(f"causal_missing_arm:{arm_k}")
                continue
            nl = arm.get("nl_logit_parity") or {}
            gr = arm.get("greedy_64tok_parity") or {}
            nc = arm.get("negative_control") or {}
            if nl.get("positions_checked") != 127:
                errors.append(f"causal_bad_nl_positions:{arm_k}")
            if gr.get("generated_tokens") != 64:
                errors.append(f"causal_bad_greedy_tokens:{arm_k}")
            for nc_k in (
                "all_prefix_positions_bitwise_equal",
                "target_topk_bitwise_equal_vs_control",
                "target_scores_bitwise_equal_vs_control",
                "target_expected_id_diff_matched",
            ):
                if nc.get(nc_k) is not True:
                    errors.append(f"causal_nc_failed:{arm_k}:{nc_k}")

    return {
        "verified": len(errors) == 0,
        "verifier_schema": "glm5_stage2b_causal_replay_v1",
        "stage": "causal-replay",
        "diagnostic_only_non_qualifying": True,
        "errors": errors,
        "control_native_routing_sha256": rep_doc.get("control_native_routing_sha256"),
        "dispatch_counts": counts_doc,
    }


def _git_head_sha(repo_root: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode == 0:
            val = res.stdout.strip()
            return val or None
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


def _git_worktree_clean(repo_root: Path) -> bool | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode == 0:
            return len(res.stdout.strip()) == 0
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


def _verify_pinned_artifacts_against_receipt(
    pinned_artifacts: dict[str, dict[str, Any]],
    receipt_doc: dict[str, Any] | None,
) -> dict[str, Any]:
    """Bind all 17 archived Stage 2B-diag files byte-for-byte to teardown_receipt.json collected_artifacts pins."""
    expected_count = len(STAGE2B_DIAG_PINNED_ARTIFACT_NAMES)
    errors: list[str] = []
    if not isinstance(receipt_doc, dict):
        return {
            "bound": False,
            "matched_count": 0,
            "expected_count": expected_count,
            "total_pinned_bytes": 0,
            "errors": ["receipt_missing_or_unreadable:teardown_receipt.json"],
        }

    raw_rows = receipt_doc.get("collected_artifacts")
    if not isinstance(raw_rows, list) or len(raw_rows) == 0:
        return {
            "bound": False,
            "matched_count": 0,
            "expected_count": expected_count,
            "total_pinned_bytes": 0,
            "errors": ["receipt_collected_artifacts_missing_or_empty"],
        }

    by_name: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            errors.append(f"receipt_collected_artifact_not_object:{idx}")
            continue
        loc = str(row.get("local_path") or "")
        rem = str(row.get("remote_path") or "")
        name = Path(loc).name if loc else (Path(rem).name if rem else "")
        if not name:
            errors.append(f"receipt_collected_artifact_missing_name:{idx}")
            continue
        if name in by_name:
            errors.append(f"receipt_collected_artifact_duplicate:{name}")
            continue
        by_name[name] = row

    if len(raw_rows) != expected_count:
        errors.append(f"receipt_collected_artifacts_count_mismatch:got={len(raw_rows)},expected={expected_count}")

    expected_set = set(STAGE2B_DIAG_PINNED_ARTIFACT_NAMES)
    extra_names = sorted(set(by_name.keys()) - expected_set)
    for ename in extra_names:
        errors.append(f"receipt_collected_artifact_unexpected:{ename}")

    matched_count = 0
    total_pinned_bytes = 0
    for pname in STAGE2B_DIAG_PINNED_ARTIFACT_NAMES:
        disk_info = pinned_artifacts.get(pname)
        rec = by_name.get(pname)
        if rec is None:
            errors.append(f"receipt_pin_missing:{pname}")
            if isinstance(disk_info, dict):
                disk_info["receipt_pin_matched"] = False
            continue
        rec_verified = rec.get("verified") is True
        rem_sha = str(rec.get("remote_sha256") or "")
        loc_sha = str(rec.get("local_sha256") or "")
        rec_bytes = rec.get("byte_size")
        rec_bytes_valid = (not isinstance(rec_bytes, bool)) and isinstance(rec_bytes, int) and rec_bytes > 0

        item_ok = True
        if not rec_verified:
            errors.append(f"receipt_pin_not_verified:{pname}")
            item_ok = False
        if not _is_valid_nonzero_sha256(rem_sha) or not _is_valid_nonzero_sha256(loc_sha):
            errors.append(f"receipt_pin_invalid_sha256:{pname}")
            item_ok = False
        elif rem_sha != loc_sha:
            errors.append(f"receipt_pin_remote_local_sha256_mismatch:{pname}")
            item_ok = False
        if not rec_bytes_valid:
            errors.append(f"receipt_pin_invalid_byte_size:{pname}")
            item_ok = False

        disk_present = isinstance(disk_info, dict) and disk_info.get("present") is True
        disk_sha = str(disk_info.get("sha256") or "") if disk_present else ""
        disk_bytes = int(disk_info.get("byte_size") or 0) if disk_present else 0
        if not disk_present:
            errors.append(f"receipt_pin_disk_file_missing:{pname}")
            item_ok = False
        else:
            if _is_valid_nonzero_sha256(loc_sha) and disk_sha != loc_sha:
                errors.append(f"receipt_pin_sha256_mismatch:{pname}")
                item_ok = False
            if rec_bytes_valid and disk_bytes != rec_bytes:
                errors.append(f"receipt_pin_byte_size_mismatch:{pname}")
                item_ok = False

        if isinstance(disk_info, dict):
            disk_info["receipt_pin_matched"] = item_ok
            disk_info["receipt_remote_sha256"] = rem_sha or None
            disk_info["receipt_local_sha256"] = loc_sha or None
            disk_info["receipt_byte_size"] = rec_bytes if rec_bytes_valid else None
        if item_ok:
            matched_count += 1
            total_pinned_bytes += disk_bytes

    return {
        "bound": len(errors) == 0 and matched_count == expected_count,
        "matched_count": matched_count,
        "expected_count": expected_count,
        "total_pinned_bytes": total_pinned_bytes,
        "errors": errors,
    }


def run_offline_stage2b_diag_verification(
    artifacts_dir: Path,
    *,
    stage2b_contract: dict[str, Any] | None = None,
    arm1_returncode: int | None = None,
    output_path: Path | None = None,
    require_receipt_pins: bool = True,
) -> dict[str, Any]:
    """Run read-only offline observed-dispatch verification on a pinned Stage 2B-diag artifact directory ($0.00, zero Vast API calls)."""
    artifacts_dir = artifacts_dir.resolve()
    if not artifacts_dir.is_dir():
        raise ValueError(f"Stage 2B-diag artifact directory does not exist: {artifacts_dir}")

    immutable_names = set(STAGE2B_DIAG_PINNED_ARTIFACT_NAMES) | {
        "teardown_receipt.json",
        "frozen_local_causal_replay_plan.json",
    }
    if output_path is not None:
        resolved_out = output_path.resolve()
        if resolved_out.parent == artifacts_dir and resolved_out.name in immutable_names:
            raise ValueError(
                f"Refusing to overwrite immutable Stage 2B-diag artifact or receipt: {resolved_out}"
            )

    contract = stage2b_contract if stage2b_contract is not None else load_stage2b_contract()
    receipt_path = artifacts_dir / "teardown_receipt.json"
    source_receipt_info: dict[str, Any] = {
        "present": False,
        "immutable": True,
        "path": str(receipt_path),
        "sha256": None,
        "historical_verified": None,
        "historical_errors": None,
    }
    effective_arm1_rc = arm1_returncode
    rdoc: dict[str, Any] | None = None
    if receipt_path.is_file():
        rsha, rbytes = sha256_file(receipt_path)
        source_receipt_info["present"] = True
        source_receipt_info["sha256"] = rsha
        source_receipt_info["byte_size"] = rbytes
        try:
            parsed_rdoc = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(parsed_rdoc, dict):
                rdoc = parsed_rdoc
                hv = rdoc.get("verdict_verification") if isinstance(rdoc.get("verdict_verification"), dict) else {}
                source_receipt_info["historical_verified"] = hv.get("verified")
                source_receipt_info["historical_errors"] = hv.get("errors")
                source_receipt_info["instance_id"] = rdoc.get("instance_id")
                source_receipt_info["run_label"] = rdoc.get("run_label")
                source_receipt_info["confirm_launch_review"] = rdoc.get("confirm_launch_review")
                if effective_arm1_rc is None:
                    hv_arms = hv.get("arms") if isinstance(hv.get("arms"), dict) else {}
                    hv_pf = hv_arms.get("primary_frozen") if isinstance(hv_arms.get("primary_frozen"), dict) else {}
                    if isinstance(hv_pf.get("arm1_returncode"), int):
                        effective_arm1_rc = hv_pf["arm1_returncode"]
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            rdoc = None

    ver = verify_stage2b_diag_synced_artifacts(
        artifacts_dir,
        expected_manifest_sha256=str(contract["model"]["expected_manifest_sha256"]),
        expected_oracle_revision=str(contract["oracle"]["revision"]),
        expected_runtime_id=str(contract["oracle"]["runtime_id"]),
        expected_tokenizer_sha256=str(contract["tokenizer"]["tokenizer_json_sha256"]),
        arm1_returncode=effective_arm1_rc,
        extract_raw_bundle=False,
    )
    pinned_map = ver.get("pinned_artifacts") if isinstance(ver.get("pinned_artifacts"), dict) else {}
    receipt_binding = _verify_pinned_artifacts_against_receipt(pinned_map, rdoc)
    if require_receipt_pins:
        ver_errors = list(ver.get("errors") or [])
        ver_errors.extend(receipt_binding["errors"])
        ver["errors"] = ver_errors
        ver["verified_pinned_artifact_count"] = receipt_binding["matched_count"]
        ver["verified"] = len(ver_errors) == 0

    verifier_script_sha256, _ = sha256_file(Path(__file__).resolve())
    result = {
        "mode": "offline-verify-stage2b-diag",
        "spend_usd": 0.0,
        "vast_api_calls": 0,
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verifier_git_head": _git_head_sha(REPO_ROOT),
        "verifier_git_clean": _git_worktree_clean(REPO_ROOT),
        "verifier_script_sha256": verifier_script_sha256,
        "artifacts_dir": str(artifacts_dir),
        "source_teardown_receipt": source_receipt_info,
        "receipt_pin_binding": receipt_binding,
        **ver,
    }
    if output_path is not None:
        _write_json_atomic(output_path, result)
    return result


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=path.name + ".tmp.",
        delete=False,
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp_path, path)


def _verify_instance_ownership(
    info: dict[str, Any], *, expected_id: int, run_label: str
) -> tuple[str, str | None]:
    """Verify exact contract id and exact run_label before remote work or direct teardown."""
    if str(info.get("id")) != str(expected_id):
        return "mismatch", f"id_mismatch:observed={info.get('id')!r},expected={expected_id}"
    raw_label = info.get("label")
    if isinstance(raw_label, str) and raw_label == run_label:
        return "verified", None
    if raw_label is not None and str(raw_label) != "":
        return "mismatch", f"label_mismatch:observed={raw_label!r},expected={run_label!r}"
    return "unlabeled", "missing_or_empty_label"


def _read_instance_row(
    instance_id: int, exec_fn: Callable[..., CmdResult], timeout: int
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        res = exec_fn(["vastai", "show", "instance", str(instance_id), "--raw"], timeout=timeout)
        if _classify_instance_detail_response(res, instance_id)[0] == "absent":
            return None, "detail_absent"
        if res.returncode != 0 or res.stderr.strip():
            return None, "detail_query_failed"
        row = json.loads(res.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None, "detail_unavailable"
    if not isinstance(row, dict) or row.get("error") or row.get("success") is False:
        return None, "detail_unavailable"
    status = row.get("status_code")
    if status is not None and (type(status) is not int or not 200 <= status < 300):
        return None, "detail_query_failed"
    return row, None


def execute_single_contract(
    *,
    offer_budget: dict[str, Any],
    pin_profile: dict[str, Any],
    confirm_launch_review: str,
    artifacts_dir: Path,
    disk_gb: float,
    hard_cap_usd: float,
    max_lifetime_minutes: int,
    maya_dir: Path | None = None,
    ssh_identity_file: Path | None = None,
    stage: str = "2a",
    stage2b_contract: dict[str, Any] | None = None,
    contract_label: str | None = None,
    pre_create_binding_cmd: str | None = None,
    raw_offer: dict[str, Any] | None = None,
    exec_fn: Callable[..., CmdResult] = default_exec,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Rent one qualifying offer under creation-anchored deadline and guaranteed teardown."""
    if not re.fullmatch(r"att-[0-9a-f]{6,16}", confirm_launch_review.strip()):
        raise ValueError(
            f"--confirm-launch-review must be a valid switchboard attestation id (e.g. att-1234abcd), "
            f"got {confirm_launch_review!r}"
        )
    if not offer_budget.get("accepted"):
        raise ValueError(
            f"Offer {offer_budget.get('offer_id')} failed budget/host gates: {offer_budget.get('reject_reasons')}"
        )

    resolved_maya_dir = _default_maya_dir(maya_dir)
    resolved_identity_file = _resolve_ssh_identity_file(ssh_identity_file)
    resolved_public_key, resolved_public_key_source = _resolve_ssh_public_key(resolved_identity_file)
    ssh_public_key_sha256 = hashlib.sha256(resolved_public_key.encode("utf-8")).hexdigest()
    # Fail closed locally BEFORE renting any GPU instance if Maya profile or CMake tree is incomplete.
    resolve_and_verify_expert_profile(resolved_maya_dir)
    _collect_source_bundle_files(REPO_ROOT)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    steps_log_dir = artifacts_dir / "steps"
    steps_log_dir.mkdir(parents=True, exist_ok=True)

    user_before_res = exec_fn(["vastai", "show", "user", "--raw"], timeout=60)
    user_before_stderr = user_before_res.stderr.strip()
    user_before_stdout = user_before_res.stdout.strip()
    if user_before_res.returncode != 0 or user_before_stderr or not user_before_stdout:
        detail = user_before_stderr or user_before_stdout or f"rc={user_before_res.returncode}"
        raise RuntimeError(f"Pre-launch vastai show user failed: {detail[:240]}")
    try:
        user_before = json.loads(user_before_stdout)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Pre-launch vastai show user returned invalid JSON: {exc}") from exc
    if not isinstance(user_before, dict) or bool(user_before.get("error")) or user_before.get("success") is False:
        raise RuntimeError(f"Pre-launch vastai show user returned error payload: {user_before!r}")
    credit_before = _extract_credit_usd_optional(user_before)
    ssh_account_key_validation = _validate_vast_account_ssh_key(
        resolved_public_key, user_before=user_before, exec_fn=exec_fn, timeout=60
    )

    offer_id = int(offer_budget["offer_id"])
    if contract_label is not None and contract_label.strip():
        clean_label = contract_label.strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{4,64}", clean_label):
            raise ValueError(f"Invalid --contract-label {contract_label!r}")
        run_label = clean_label
    else:
        run_label = f"ingine-glm5-p2-{confirm_launch_review}-{int(time.time())}-{os.getpid()}"

    quote_json_path = artifacts_dir / "pre_create_offer_quote.json"
    pre_create_quote = {
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "run_label": run_label,
        "confirm_launch_review": confirm_launch_review,
        "disk_gb": disk_gb,
        "hard_cap_usd": hard_cap_usd,
        "max_lifetime_minutes": max_lifetime_minutes,
        "offer_budget": offer_budget,
    }
    _write_json_atomic(quote_json_path, pre_create_quote)
    raw_offer_json_path = artifacts_dir / "pre_create_raw_offer.json"
    if raw_offer is not None:
        _write_json_atomic(raw_offer_json_path, raw_offer)

    pre_create_binding_result: dict[str, Any] | None = None
    if pre_create_binding_cmd is not None and pre_create_binding_cmd.strip():
        fmt_vars = {
            "offer_id": str(offer_id),
            "machine_id": str(offer_budget.get("machine_id") or ""),
            "host_id": str(offer_budget.get("host_id") or ""),
            "public_ipaddr": str(offer_budget.get("public_ipaddr") or ""),
            "gpu_name": str(offer_budget.get("gpu_name") or ""),
            "dph_base": f"{float(offer_budget.get('dph_base') or 0.0):.6f}",
            "hourly_usd": f"{float(offer_budget.get('hourly_usd') or 0.0):.6f}",
            "worst_case_all_in_usd": f"{float(offer_budget.get('worst_case_all_in_usd') or 0.0):.6f}",
            "run_label": run_label,
            "confirm_launch_review": confirm_launch_review,
            "quote_json": str(quote_json_path),
            "raw_offer_json": str(raw_offer_json_path),
        }
        rendered_cmd = pre_create_binding_cmd.strip()
        for k, v in fmt_vars.items():
            rendered_cmd = rendered_cmd.replace("{" + k + "}", shlex.quote(v))
        env_prefix = " ".join(
            f"VAST_{k.upper()}={shlex.quote(v)}" for k, v in fmt_vars.items()
        )
        bind_res = exec_fn(["bash", "-lc", f"{env_prefix} {rendered_cmd}"], timeout=60)
        pre_create_binding_result = {
            "command": rendered_cmd,
            "quote_json": str(quote_json_path),
            "returncode": bind_res.returncode,
            "stdout": bind_res.stdout[-2000:],
            "stderr": bind_res.stderr[-2000:],
        }
        if bind_res.returncode != 0:
            raise RuntimeError(
                f"Pre-create binding command failed (rc={bind_res.returncode}); refused vastai create: "
                f"{bind_res.stderr[-800:] or bind_res.stdout[-800:]}"
            )

    create_cmd = [
        "vastai",
        "create",
        "instance",
        str(offer_id),
        "--image",
        str(offer_budget["docker_image"]),
        "--disk",
        str(int(round(disk_gb))),
        "--ssh",
        "--direct",
        "--cancel-unavail",
        "--retry",
        "1",
        "--label",
        run_label,
        "--raw",
    ]

    remote_error: str | None = None
    remote_steps_log: list[dict[str, Any]] = []
    collected_artifacts: list[dict[str, Any]] = []
    verdict_verification: dict[str, Any] = {}
    teardown: dict[str, Any] = {}
    tarball_path: Path | None = None
    bundle_sha: str | None = None
    instance_id: int | None = None
    create_attempted = False
    create_definitely_rejected = False
    create_rejection_evidence: str | None = None
    ownership_verified = False
    ownership_mismatch: dict[str, Any] | None = None
    ssh_opts: list[str] = []
    scp_opts: list[str] = []
    ssh_target = ""
    ssh_candidate_endpoints: list[dict[str, Any]] = []
    ssh_selected_endpoint: dict[str, Any] | None = None
    ssh_probe_first_errors: list[dict[str, Any]] = []
    ssh_probe_first_seen: set[tuple[str, str]] = set()
    ssh_probe_errors: list[dict[str, Any]] = []
    ssh_auth_diagnostic: dict[str, Any] | None = None
    ssh_key_attach: dict[str, Any] = {
        "attempted": False,
        "attached": False,
        "instance_id": None,
        "public_key_source": resolved_public_key_source,
        "public_key_sha256": ssh_public_key_sha256,
        "returncode": None,
        "reason": None,
        "stdout": "",
        "stderr": "",
        "elapsed_s": None,
    }
    remote_artifacts: list[str] = []
    ssh_ready = False
    last_instance_info: dict[str, Any] = {}
    expected_manifest_sha256 = str(
        pin_profile.get("expected_manifest_sha256")
        or compute_expected_manifest_sha256(pin_profile.get("shards") or [])
    )

    prev_sigint = None
    prev_sigterm = None
    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread:
        def _abort_on_signal(signum: int, _frame: Any) -> None:
            raise RuntimeError(f"Interrupted by signal {signum}")

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _abort_on_signal)
        signal.signal(signal.SIGTERM, _abort_on_signal)

    create_t0 = clock_fn()
    total_lifetime_s = float(max_lifetime_minutes) * 60.0
    if total_lifetime_s > (TEARDOWN_RESERVE_SECONDS + COLLECTION_RESERVE_SECONDS):
        teardown_reserve_s = TEARDOWN_RESERVE_SECONDS
        collect_reserve_s = COLLECTION_RESERVE_SECONDS
    else:
        teardown_reserve_s = min(TEARDOWN_RESERVE_SECONDS, total_lifetime_s * 0.2)
        collect_reserve_s = min(COLLECTION_RESERVE_SECONDS, total_lifetime_s * 0.15)
    hard_deadline = create_t0 + total_lifetime_s
    # Allow a fresh identity lookup before the first DELETE, preserving its full reserved window.
    teardown_start_deadline = hard_deadline - teardown_reserve_s - min(30.0, total_lifetime_s * 0.05)
    work_deadline = teardown_start_deadline - collect_reserve_s
    boot_deadline = min(work_deadline, create_t0 + BOOT_WAIT_MAX_SECONDS)

    def _bounded_timeout(cap_s: float, *, phase: str = "work") -> int:
        limit = work_deadline if phase == "work" else teardown_start_deadline
        min_window = 15.0 if phase == "work" else 5.0
        avail = limit - clock_fn()
        if avail < min_window:
            raise TimeoutError(
                f"Creation-anchored {max_lifetime_minutes}m reserve reached before {phase} call "
                f"(elapsed={clock_fn() - create_t0:.1f}s, avail={avail:.1f}s)"
            )
        return max(1, int(min(cap_s, avail)))

    def _bounded_boot_timeout(cap_s: float) -> int | None:
        work_cap = _bounded_timeout(cap_s, phase="work")
        boot_rem = boot_deadline - clock_fn()
        if boot_rem < 1.0:
            return None
        return max(1, int(min(float(work_cap), boot_rem)))

    def _bounded_sleep(interval_s: float, *, phase: str = "work") -> None:
        limit = work_deadline if phase == "work" else teardown_start_deadline
        rem = limit - clock_fn()
        if rem <= 0.0:
            raise TimeoutError(
                f"Creation-anchored {max_lifetime_minutes}m reserve reached during {phase} wait "
                f"(elapsed={clock_fn() - create_t0:.1f}s)"
            )
        sleep_fn(min(interval_s, rem))

    def _bounded_boot_sleep(interval_s: float) -> bool:
        work_rem = work_deadline - clock_fn()
        if work_rem <= 0.0:
            raise TimeoutError(
                f"Creation-anchored {max_lifetime_minutes}m reserve reached during boot wait "
                f"(elapsed={clock_fn() - create_t0:.1f}s)"
            )
        boot_rem = boot_deadline - clock_fn()
        if boot_rem <= 0.0:
            return False
        dt = min(float(interval_s), boot_rem, work_rem)
        if dt > 0.0:
            sleep_fn(dt)
        return (boot_deadline - clock_fn()) > 0.0

    def _enforce_instance_ownership(
        info: dict[str, Any], *, require_present_label: bool, lookup_error: str | None = None
    ) -> None:
        nonlocal instance_id, ownership_verified, ownership_mismatch
        nonlocal ssh_ready, ssh_target, ssh_opts, scp_opts, ssh_selected_endpoint
        if instance_id is None:
            raise RuntimeError("Current instance ownership is unverified")
        state, reason = _verify_instance_ownership(info, expected_id=int(instance_id), run_label=run_label)
        if lookup_error:
            state, reason = "mismatch", lookup_error
        if state == "verified":
            ownership_verified = True
            return
        if state == "mismatch" or (state == "unlabeled" and require_present_label):
            ownership_verified = False
            disowned_id = int(instance_id)
            ownership_mismatch = {
                "returned_instance_id": disowned_id,
                "observed_id": info.get("id"),
                "observed_label": info.get("label"),
                "expected_label": run_label,
                "reason": reason,
            }
            instance_id = None
            ssh_ready = False
            ssh_target = ""
            ssh_opts = []
            scp_opts = []
            ssh_selected_endpoint = None
            raise RuntimeError(f"Ownership mismatch on created instance {disowned_id}: {reason}")

    def _refresh_ownership(timeout: int) -> None:
        if instance_id is None:
            raise RuntimeError("Current instance ownership is unverified")
        row, error = _read_instance_row(instance_id, exec_fn, timeout)
        _enforce_instance_ownership(row or {}, require_present_label=True, lookup_error=error)
        last_instance_info.update(row or {})

    def _collection_timeout(cap: float) -> int:
        _refresh_ownership(_bounded_timeout(30, phase="collect"))
        return _bounded_timeout(cap, phase="collect")

    def _check_spend_and_deadline(poll_instance: bool = True, *, boot_phase: bool = False) -> bool:
        if boot_phase:
            if _bounded_boot_timeout(15.0) is None:
                return False
        else:
            _ = _bounded_timeout(15.0, phase="work")
        if instance_id is not None and poll_instance:
            if boot_phase:
                i_timeout = _bounded_boot_timeout(30.0)
                if i_timeout is None:
                    return False
            else:
                i_timeout = _bounded_timeout(30.0, phase="work")
            _refresh_ownership(i_timeout)
        if last_instance_info:
            live_est = estimate_live_instance_spend_usd(
                last_instance_info,
                elapsed_s=clock_fn() - create_t0,
                offer_budget=offer_budget,
            )
            if live_est >= (hard_cap_usd - 0.10):
                raise RuntimeError(
                    f"Instance {instance_id} accrued spend ${live_est:.4f} approached hard cap ${hard_cap_usd:.2f}; aborting"
                )
        if boot_phase:
            u_timeout = _bounded_boot_timeout(30.0)
            if u_timeout is None:
                return False
        else:
            u_timeout = _bounded_timeout(30.0, phase="work")
        u_res = exec_fn(["vastai", "show", "user", "--raw"], timeout=u_timeout)
        if u_res.returncode == 0 and u_res.stdout.strip():
            cur_credit = _extract_credit_usd_optional(json.loads(u_res.stdout))
            if cur_credit is not None and cur_credit <= 0.10:
                raise RuntimeError(f"Vast account credit exhausted (${cur_credit:.2f} <= $0.10); aborting")
        return True

    try:
        create_attempted = True
        c_timeout = _bounded_timeout(120.0, phase="work")
        c_res = exec_fn(create_cmd, timeout=c_timeout)
        create_outcome, parsed_id, create_ev = _classify_create_response(c_res, offer_id=offer_id)
        if create_outcome == "created" and parsed_id is not None:
            instance_id = parsed_id
        else:
            create_definitely_rejected = create_outcome == "rejected"
            create_rejection_evidence = create_ev if create_definitely_rejected else None
            raise RuntimeError(
                f"vastai create instance {offer_id} ambiguous or failed "
                f"(rc={c_res.returncode}): {c_res.stderr or c_res.stdout}"
            )

        # 1. Wait until instance is running & SSH responsive
        ssh_port = 22
        while True:
            i_timeout = _bounded_boot_timeout(60.0)
            if i_timeout is None or clock_fn() > boot_deadline:
                raise TimeoutError(
                    f"Vast instance {instance_id} did not become running within {BOOT_WAIT_MAX_SECONDS:.0f}s"
                )
            s_res = exec_fn(["vastai", "show", "instance", str(instance_id), "--raw"], timeout=i_timeout)
            if s_res.returncode == 0 and not s_res.stderr.strip() and s_res.stdout.strip():
                info = json.loads(s_res.stdout)
                if isinstance(info, dict):
                    status = str(info.get("actual_status") or info.get("status_msg") or "").strip().lower()
                    _enforce_instance_ownership(info, require_present_label=(status == "running"))
                    last_instance_info.update(info)
                    if status in {"exited", "error", "offline", "stopped"}:
                        raise RuntimeError(f"Vast instance {instance_id} entered status {status!r} before SSH")
                    if status == "running":
                        ssh_candidate_endpoints = _merge_ssh_endpoints(
                            ssh_candidate_endpoints,
                            _collect_instance_ssh_endpoints(last_instance_info),
                        )
                        if not _check_spend_and_deadline(poll_instance=False, boot_phase=True):
                            if ssh_candidate_endpoints:
                                break
                            raise TimeoutError(
                                f"Vast instance {instance_id} did not become running within {BOOT_WAIT_MAX_SECONDS:.0f}s"
                            )
                        url_timeout = _bounded_boot_timeout(30.0)
                        if url_timeout is not None:
                            try:
                                u_res = exec_fn(["vastai", "ssh-url", str(instance_id)], timeout=url_timeout)
                                if u_res.returncode == 0 and "ssh://" in u_res.stdout:
                                    url_eps = _collect_instance_ssh_endpoints(
                                        last_instance_info, ssh_url_stdout=u_res.stdout
                                    )
                                    ssh_candidate_endpoints = _merge_ssh_endpoints(url_eps, ssh_candidate_endpoints)
                                elif u_res.returncode != 0 and u_res.stderr.strip():
                                    ssh_probe_errors = (
                                        ssh_probe_errors
                                        + [
                                            {
                                                "round": 0,
                                                "endpoint": f"instance:{instance_id}",
                                                "kind": "ssh-url",
                                                "returncode": u_res.returncode,
                                                "elapsed_s": round(clock_fn() - create_t0, 2),
                                                "stderr": _decode_bounded_stream(
                                                    u_res.stderr, SSH_PROBE_STDERR_MAX_CHARS
                                                ),
                                            }
                                        ]
                                    )[-SSH_PROBE_MAX_ERRORS:]
                            except (subprocess.TimeoutExpired, OSError) as exc:
                                cap_err = _decode_bounded_stream(
                                    getattr(exc, "stderr", None), SSH_PROBE_STDERR_MAX_CHARS
                                )
                                msg = (
                                    f"TimeoutExpired({exc.timeout}s): {cap_err}"
                                    if isinstance(exc, subprocess.TimeoutExpired) and cap_err
                                    else f"{type(exc).__name__}: {exc}"
                                )[:SSH_PROBE_STDERR_MAX_CHARS]
                                ssh_probe_errors = (
                                    ssh_probe_errors
                                    + [
                                        {
                                            "round": 0,
                                            "endpoint": f"instance:{instance_id}",
                                            "kind": "ssh-url",
                                            "returncode": None,
                                            "elapsed_s": round(clock_fn() - create_t0, 2),
                                            "stderr": msg,
                                        }
                                    ]
                                )[-SSH_PROBE_MAX_ERRORS:]
                        if ssh_candidate_endpoints:
                            break
            if not _check_spend_and_deadline(poll_instance=False, boot_phase=True) or not _bounded_boot_sleep(10.0):
                raise TimeoutError(
                    f"Vast instance {instance_id} did not become running within {BOOT_WAIT_MAX_SECONDS:.0f}s"
                )

        if not ownership_verified or instance_id is None:
            if instance_id is not None and ownership_mismatch is None:
                ownership_mismatch = {
                    "returned_instance_id": int(instance_id),
                    "observed_id": last_instance_info.get("id"),
                    "observed_label": last_instance_info.get("label"),
                    "expected_label": run_label,
                    "reason": "ownership_not_verified_before_ssh",
                }
            instance_id = None
            ssh_ready = False
            ssh_target = ""
            ssh_opts = []
            scp_opts = []
            ssh_selected_endpoint = None
            raise RuntimeError("Instance ownership against exact run_label was not verified before SSH")

        # Re-verify exact run_label + contract ownership immediately before attaching the SSH key.
        if not _check_spend_and_deadline(poll_instance=True, boot_phase=True):
            raise TimeoutError(
                f"Boot deadline reached before attaching SSH key to Vast instance {instance_id}"
            )
        if not ownership_verified or instance_id is None or ownership_mismatch is not None:
            ssh_ready = False
            ssh_target = ""
            ssh_opts = []
            scp_opts = []
            ssh_selected_endpoint = None
            raise RuntimeError("Refusing vastai attach ssh without verified exact run_label ownership")

        attach_timeout = _bounded_boot_timeout(30.0)
        if attach_timeout is None:
            raise TimeoutError(
                f"Boot deadline reached before attaching SSH key to Vast instance {instance_id}"
            )
        ssh_key_attach["attempted"] = True
        ssh_key_attach["instance_id"] = int(instance_id)
        try:
            a_res = exec_fn(
                ["vastai", "attach", "ssh", str(instance_id), resolved_public_key, "--raw"],
                timeout=attach_timeout,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            cap_err = _decode_bounded_stream(getattr(exc, "stderr", None), SSH_PROBE_STDERR_MAX_CHARS)
            msg = (
                f"TimeoutExpired({exc.timeout}s): {cap_err}"
                if isinstance(exc, subprocess.TimeoutExpired) and cap_err
                else f"{type(exc).__name__}: {exc}"
            )[:SSH_PROBE_STDERR_MAX_CHARS]
            ssh_key_attach.update(
                {
                    "attached": False,
                    "returncode": None,
                    "reason": f"attach_ssh_exception:{type(exc).__name__}",
                    "stderr": msg,
                    "elapsed_s": round(clock_fn() - create_t0, 2),
                }
            )
            raise RuntimeError(
                f"vastai attach ssh failed for verified instance {instance_id}: {msg}"
            ) from exc

        attached_ok, attach_reason = _classify_attach_ssh_response(a_res)
        ssh_key_attach.update(
            {
                "attached": attached_ok,
                "returncode": a_res.returncode,
                "reason": attach_reason,
                "stdout": _decode_bounded_stream(a_res.stdout, SSH_PROBE_STDOUT_MAX_CHARS),
                "stderr": _decode_bounded_stream(a_res.stderr, SSH_PROBE_STDERR_MAX_CHARS),
                "elapsed_s": round(clock_fn() - create_t0, 2),
            }
        )
        if not attached_ok:
            raise RuntimeError(
                f"vastai attach ssh failed for verified instance {instance_id} "
                f"(rc={a_res.returncode}, reason={attach_reason}): "
                f"{ssh_key_attach['stderr'] or ssh_key_attach['stdout']}"
            )

        # Wait for sshd to accept commands across all advertised instance endpoints (direct + proxy)
        consecutive_all_auth_denied_rounds = 0
        auth_denied_abort_detail: str | None = None

        def _record_probe_error(err_entry: dict[str, Any]) -> None:
            nonlocal ssh_probe_errors
            key = (str(err_entry.get("endpoint") or ""), str(err_entry.get("kind") or ""))
            if key not in ssh_probe_first_seen:
                ssh_probe_first_seen.add(key)
                ssh_probe_first_errors.append(dict(err_entry))
            ssh_probe_errors = (ssh_probe_errors + [err_entry])[-SSH_PROBE_MAX_ERRORS:]

        for probe_round in range(1, SSH_PROBE_ROUNDS + 1):
            if (boot_deadline - clock_fn()) < 1.0:
                break
            if not _check_spend_and_deadline(poll_instance=True, boot_phase=True):
                break
            ssh_candidate_endpoints = _merge_ssh_endpoints(
                ssh_candidate_endpoints,
                _collect_instance_ssh_endpoints(last_instance_info),
            )
            round_probed_count = 0
            round_auth_denied_count = 0
            for ep in list(ssh_candidate_endpoints):
                p_timeout = _bounded_boot_timeout(25.0)
                if p_timeout is None:
                    break
                _refresh_ownership(p_timeout)
                p_timeout = _bounded_boot_timeout(25.0)
                if p_timeout is None:
                    break
                round_probed_count += 1
                cand_ssh_opts, cand_scp_opts = _build_ssh_scp_opts(
                    int(ep["port"]),
                    identity_file=resolved_identity_file,
                    connect_timeout=min(20, p_timeout),
                )
                try:
                    probe = exec_fn(
                        ["ssh", *cand_ssh_opts, str(ep["target"]), wrap_remote_bash("echo ready")],
                        timeout=p_timeout,
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    cap_err = _decode_bounded_stream(
                        getattr(exc, "stderr", None), SSH_PROBE_STDERR_MAX_CHARS
                    )
                    cap_out = _decode_bounded_stream(
                        getattr(exc, "stdout", None) or getattr(exc, "output", None),
                        SSH_PROBE_STDOUT_MAX_CHARS,
                    )
                    if isinstance(exc, subprocess.TimeoutExpired):
                        msg = (
                            f"TimeoutExpired({exc.timeout}s): {cap_err}"
                            if cap_err
                            else f"TimeoutExpired: timed out after {exc.timeout}s"
                        )[:SSH_PROBE_STDERR_MAX_CHARS]
                    else:
                        msg = (f"{type(exc).__name__}: {exc} {cap_err}".strip())[:SSH_PROBE_STDERR_MAX_CHARS]
                    err_entry: dict[str, Any] = {
                        "round": probe_round,
                        "endpoint": f"{ep['target']}:{ep['port']}",
                        "kind": ep["kind"],
                        "returncode": None,
                        "elapsed_s": round(clock_fn() - create_t0, 2),
                        "stderr": msg,
                    }
                    if cap_out:
                        err_entry["stdout"] = cap_out
                    _record_probe_error(err_entry)
                    continue
                if probe.returncode == 0:
                    ssh_ready = True
                    ssh_target = str(ep["target"])
                    ssh_port = int(ep["port"])
                    ssh_opts, scp_opts = _build_ssh_scp_opts(
                        ssh_port, identity_file=resolved_identity_file
                    )
                    ssh_selected_endpoint = dict(ep)
                    break
                if _is_ssh_publickey_denied(probe):
                    round_auth_denied_count += 1
                err_entry = {
                    "round": probe_round,
                    "endpoint": f"{ep['target']}:{ep['port']}",
                    "kind": ep["kind"],
                    "returncode": probe.returncode,
                    "elapsed_s": round(clock_fn() - create_t0, 2),
                    "stderr": _decode_bounded_stream(probe.stderr, SSH_PROBE_STDERR_MAX_CHARS),
                }
                cap_out = _decode_bounded_stream(probe.stdout, SSH_PROBE_STDOUT_MAX_CHARS)
                if cap_out:
                    err_entry["stdout"] = cap_out
                _record_probe_error(err_entry)
            if ssh_ready or (boot_deadline - clock_fn()) < 1.0:
                break
            if round_probed_count > 0 and round_probed_count == round_auth_denied_count:
                consecutive_all_auth_denied_rounds += 1
            else:
                consecutive_all_auth_denied_rounds = 0
            if (
                consecutive_all_auth_denied_rounds >= SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS
                and ssh_candidate_endpoints
            ):
                diag_ep = ssh_candidate_endpoints[0]
                diag_timeout = _bounded_boot_timeout(25.0)
                if diag_timeout is not None:
                    _refresh_ownership(diag_timeout)
                    diag_timeout = _bounded_boot_timeout(25.0)
                if diag_timeout is not None:
                    diag_ssh_opts, _ = _build_ssh_scp_opts(
                        int(diag_ep["port"]),
                        identity_file=resolved_identity_file,
                        connect_timeout=min(20, diag_timeout),
                    )
                    diag_rc: int | None = None
                    diag_raw_err = ""
                    try:
                        diag_res = exec_fn(
                            ["ssh", "-v", *diag_ssh_opts, str(diag_ep["target"]), wrap_remote_bash("echo ready")],
                            timeout=diag_timeout,
                        )
                        diag_rc = diag_res.returncode
                        diag_raw_err = diag_res.stderr
                    except (subprocess.TimeoutExpired, OSError) as exc:
                        diag_raw_err = (
                            _decode_bounded_stream(getattr(exc, "stderr", None), 4096)
                            or f"{type(exc).__name__}: {exc}"
                        )
                    ssh_auth_diagnostic = {
                        "endpoint": f"{diag_ep['target']}:{diag_ep['port']}",
                        "kind": diag_ep["kind"],
                        "returncode": diag_rc,
                        "elapsed_s": round(clock_fn() - create_t0, 2),
                        "consecutive_rounds": consecutive_all_auth_denied_rounds,
                        "auth_trace": _filter_ssh_verbose_auth_lines(diag_raw_err, SSH_AUTH_DIAG_MAX_CHARS),
                    }
                auth_denied_abort_detail = (
                    f"persistent_publickey_denied(rounds={consecutive_all_auth_denied_rounds},"
                    f"endpoints={len(ssh_candidate_endpoints)},"
                    f"attach_reason={ssh_key_attach.get('reason')})"
                )
                break
            if probe_round < SSH_PROBE_ROUNDS:
                if not _bounded_boot_sleep(5.0):
                    break

        if not ssh_ready:
            if ssh_probe_errors:
                tail = ssh_probe_errors[-1]
                detail = f"last={tail['endpoint']}({tail['kind']},rc={tail['returncode']}): {tail['stderr']}"
            else:
                detail = "no_endpoints"
            if auth_denied_abort_detail is not None:
                raise RuntimeError(
                    f"SSH publickey authentication persistently denied on Vast instance ({auth_denied_abort_detail}; {detail})"
                )
            raise TimeoutError(
                f"SSH never became reachable on Vast instance ({len(ssh_candidate_endpoints)} endpoint(s) tried; {detail})"
            )

        # 2. Package & upload deterministic source tarball + pinned Maya fixture
        with tempfile.NamedTemporaryFile(prefix="ingine_p2_", suffix=".tar.gz", delete=False) as tf:
            tarball_path = Path(tf.name)
        bundle_sha, _bundle_bytes, _ = build_deterministic_source_tarball(
            REPO_ROOT, tarball_path, maya_dir=resolved_maya_dir
        )
        cmds = build_remote_commands(
            pin_profile=pin_profile,
            cuda_arch=str(offer_budget["cuda_arch"]),
            stage=stage,
            stage2b_contract=stage2b_contract,
        )
        remote_artifacts = list(cmds["artifacts"])

        prep_dir_cmd = wrap_remote_bash(
            f"mkdir -p {shlex.quote(cmds['remote_root'])} {shlex.quote(cmds['model_dir'])} && "
            f"rm -rf {shlex.quote(cmds['repo_dir'])} {shlex.quote(cmds['maya_dir'])}"
        )
        _refresh_ownership(_bounded_timeout(30, phase="work"))
        m_timeout = _bounded_timeout(60.0, phase="work")
        setup_res = exec_fn(["ssh", *ssh_opts, ssh_target, prep_dir_cmd], timeout=m_timeout)
        if setup_res.returncode != 0:
            raise RuntimeError(f"Remote mkdir failed: {setup_res.stderr}")

        _refresh_ownership(_bounded_timeout(30, phase="work"))
        u_timeout = _bounded_timeout(180.0, phase="work")
        scp_res = exec_fn(
            ["scp", *scp_opts, str(tarball_path), f"{ssh_target}:{cmds['remote_root']}/bundle.tar.gz"],
            timeout=u_timeout,
        )
        if scp_res.returncode != 0:
            raise RuntimeError(f"Source bundle upload failed: {scp_res.stderr}")

        steps: list[tuple[str, str]] = [
            ("unpack_verify", build_unpack_command(bundle_sha, cmds["remote_root"])),
            ("install_deps", cmds["install_deps"]),
            ("cmake_configure", cmds["cmake_configure"]),
            ("cmake_build", cmds["cmake_build"]),
            ("cpu_prep", cmds["cpu_prep"]),
        ]
        if stage in ("2b", "2b-diag"):
            steps.append(("download_tokenizer", cmds["download_tokenizer"]))
            steps.append(("build_oracle", cmds["build_oracle"]))
        elif stage == "causal-replay":
            steps.append(("download_tokenizer", cmds["download_tokenizer"]))
        if stage in ("2b-diag", "causal-replay"):
            steps.append(("build_oracle_diag", cmds["build_oracle_diag"]))
        for idx, dcmd in enumerate(cmds["download_commands"], 1):
            steps.append((f"download_shard_{idx}", dcmd))
        if stage == "2b":
            steps.append(("stage2b_ref_export", cmds["stage2b_ref_export"]))
            steps.append(("stage2b_arm1_allhot", cmds["stage2b_arm1_allhot"]))
            steps.append(("stage2b_arm2_constrained", cmds["stage2b_arm2_constrained"]))
        elif stage == "2b-diag":
            steps.append(("stage2b_ref_export_primary", cmds["stage2b_ref_export_primary"]))
            steps.append(("stage2b_ref_export_f32_cublas", cmds["stage2b_ref_export_f32_cublas"]))
            steps.append(("stage2b_ref_export_default_nommvq", cmds["stage2b_ref_export_default_nommvq"]))
            steps.append(("stage2b_ref_export_f32_nommvq", cmds["stage2b_ref_export_f32_nommvq"]))
            steps.append(("stage2b_diag_arm1_allhot", cmds["stage2b_diag_arm1_allhot"]))
        elif stage == "causal-replay":
            steps.append(("causal_step_a_export", cmds["causal_step_a_export"]))
            steps.append(("causal_step_b_replay", cmds["causal_step_b_replay"]))
        else:
            steps.append(("stage2a_arm1_allhot", cmds["stage2a_arm1_allhot"]))
            steps.append(("stage2a_arm2_constrained", cmds["stage2a_arm2_constrained"]))

        diag_arm1_rc: int | None = None
        for step_name, shell_cmd in steps:
            _check_spend_and_deadline(poll_instance=True)
            timeout_s = _bounded_timeout(1800.0, phase="work")
            step_t0 = clock_fn()
            res = exec_fn(["ssh", *ssh_opts, ssh_target, wrap_remote_bash(shell_cmd)], timeout=timeout_s)
            step_elapsed_s = round(clock_fn() - step_t0, 2)
            (steps_log_dir / f"{step_name}.stdout.log").write_text(res.stdout, encoding="utf-8")
            (steps_log_dir / f"{step_name}.stderr.log").write_text(res.stderr, encoding="utf-8")
            remote_steps_log.append(
                {
                    "step": step_name,
                    "returncode": res.returncode,
                    "elapsed_s": step_elapsed_s,
                    "stdout_tail": res.stdout[-2000:],
                    "stderr_tail": res.stderr[-2000:],
                }
            )
            if stage == "2b-diag" and step_name == "stage2b_diag_arm1_allhot" and res.returncode in (0, 1):
                # Primary frozen 2eb2530e arm may return rc=1 on qualification failure while completing all
                # paired diagnostic comparisons and raw dumps; always sync and verify full artifacts cleanly.
                diag_arm1_rc = res.returncode
                continue
            if res.returncode != 0:
                raise RuntimeError(
                    f"Remote step {step_name!r} failed (rc={res.returncode}): "
                    f"{res.stderr[-800:] or res.stdout[-800:]}"
                )

        # 3. Pull, SHA-256 verify, and validate synced Stage 2A/2B/2B-diag artifacts before destroying
        if not ownership_verified or instance_id is None or ownership_mismatch is not None or not ssh_ready or not ssh_target:
            raise RuntimeError("Refusing artifact collection after ownership disown or invalidated SSH access")
        collected_artifacts = collect_remote_artifacts(
            ssh_opts=ssh_opts,
            scp_opts=scp_opts,
            ssh_target=ssh_target,
            remote_artifacts=remote_artifacts,
            artifacts_dir=artifacts_dir,
            require_all=True,
            exec_fn=exec_fn,
            timeout_fn=_collection_timeout,
        )
        arm1_local = artifacts_dir / Path(remote_artifacts[0]).name
        arm2_local = artifacts_dir / Path(remote_artifacts[1]).name
        if stage == "2b":
            contract = stage2b_contract if stage2b_contract is not None else load_stage2b_contract()
            ref_local = artifacts_dir / Path(remote_artifacts[2]).name
            verdict_verification = verify_stage2b_synced_reports(
                arm1_local,
                arm2_local,
                ref_local,
                expected_manifest_sha256=expected_manifest_sha256,
                expected_oracle_revision=str(contract["oracle"]["revision"]),
                expected_runtime_id=str(contract["oracle"]["runtime_id"]),
                expected_tokenizer_sha256=str(contract["tokenizer"]["tokenizer_json_sha256"]),
            )
            raw_tar_local = artifacts_dir / "ref_bundle_primary.tar.gz"
            raw_bundle_ver = verify_and_extract_raw_oracle_bundle(
                raw_tar_local,
                artifacts_dir / "raw_oracle_primary",
                expected_manifest_sha256=expected_manifest_sha256,
                expected_oracle_revision=str(contract["oracle"]["revision"]),
                expected_runtime_id=str(contract["oracle"]["runtime_id"]),
            )
            verdict_verification["raw_oracle_bundle"] = raw_bundle_ver
            if not raw_bundle_ver.get("verified"):
                verdict_verification["verified"] = False
                verdict_verification.setdefault("errors", []).extend(
                    f"raw_oracle:{e}" for e in raw_bundle_ver.get("errors", [])
                )
        elif stage == "2b-diag":
            contract = stage2b_contract if stage2b_contract is not None else load_stage2b_contract()
            verdict_verification = verify_stage2b_diag_synced_artifacts(
                artifacts_dir,
                expected_manifest_sha256=expected_manifest_sha256,
                expected_oracle_revision=str(contract["oracle"]["revision"]),
                expected_runtime_id=str(contract["oracle"]["runtime_id"]),
                expected_tokenizer_sha256=str(contract["tokenizer"]["tokenizer_json_sha256"]),
                arm1_returncode=diag_arm1_rc,
            )
        elif stage == "causal-replay":
            contract = stage2b_contract if stage2b_contract is not None else load_stage2b_contract()
            verdict_verification = verify_causal_replay_synced_artifacts(
                artifacts_dir,
                expected_manifest_sha256=expected_manifest_sha256,
                expected_oracle_revision=str(contract["oracle"]["revision"]),
            )
        else:
            verdict_verification = verify_stage2a_synced_reports(
                arm1_local, arm2_local, expected_manifest_sha256=expected_manifest_sha256
            )
        if not verdict_verification.get("verified"):
            raise RuntimeError(
                f"Synced Stage {stage.upper()} verdict/identity verification failed: "
                + "; ".join(verdict_verification.get("errors", []))
            )

    except Exception as exc:
        remote_error = f"{type(exc).__name__}: {exc}"
        if (
            ssh_ready
            and ssh_target
            and ownership_verified
            and instance_id is not None
            and ownership_mismatch is None
            and remote_artifacts
            and not collected_artifacts
        ):
            try:
                collected_artifacts = collect_remote_artifacts(
                    ssh_opts=ssh_opts,
                    scp_opts=scp_opts,
                    ssh_target=ssh_target,
                    remote_artifacts=remote_artifacts,
                    artifacts_dir=artifacts_dir,
                    require_all=False,
                    exec_fn=exec_fn,
                    timeout_fn=_collection_timeout,
                )
            except Exception as collect_exc:
                collected_artifacts = [{"verified": False, "error": f"best_effort_collect_failed: {collect_exc}"}]
        if stage in ("2b", "2b-diag") and not verdict_verification:
            raw_tar_local = artifacts_dir / "ref_bundle_primary.tar.gz"
            if raw_tar_local.is_file():
                try:
                    contract = stage2b_contract if stage2b_contract is not None else load_stage2b_contract()
                    verdict_verification = {
                        "verified": False,
                        "stage": stage,
                        "collected_on_failure": True,
                        "raw_oracle_bundle": verify_and_extract_raw_oracle_bundle(
                            raw_tar_local,
                            artifacts_dir / "raw_oracle_primary",
                            expected_manifest_sha256=expected_manifest_sha256,
                            expected_oracle_revision=str(contract["oracle"]["revision"]),
                            expected_runtime_id=str(contract["oracle"]["runtime_id"]),
                        ),
                    }
                except Exception as rb_exc:
                    verdict_verification = {"verified": False, "stage": stage, "raw_oracle_error": str(rb_exc)}
    finally:
        if is_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        if tarball_path is not None and tarball_path.exists():
            tarball_path.unlink(missing_ok=True)

        destroyed_ids: list[int] = []
        prior_teardown: dict[str, Any] | None = None
        teardown_started_elapsed_s = round(clock_fn() - create_t0, 2)
        if instance_id is not None and ownership_verified:
            destroyed_ids = [instance_id]
            teardown = destroy_instance_verified(
                instance_id,
                run_label=run_label,
                exec_fn=exec_fn,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
                create_t0=create_t0,
                deadline_monotonic=hard_deadline,
            )
            if teardown.get("destroy_state") == "ownership_unverified":
                prior_teardown = teardown
                ownership_verified = False
                ownership_mismatch = {
                    "returned_instance_id": instance_id, "expected_label": run_label,
                    "reason": teardown["destroy_reason"],
                }
                instance_id = None
        if create_attempted and not ownership_verified:
            if instance_id is not None and ownership_mismatch is None:
                ownership_mismatch = {
                    "returned_instance_id": int(instance_id),
                    "observed_id": last_instance_info.get("id"),
                    "observed_label": last_instance_info.get("label"),
                    "expected_label": run_label,
                    "reason": "ownership_not_verified_before_teardown",
                }
            instance_id = None
            teardown = reconcile_ambiguous_creation(
                run_label,
                definite_rejection=create_definitely_rejected,
                rejection_evidence=create_rejection_evidence,
                exec_fn=exec_fn,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
                create_t0=create_t0,
                deadline_monotonic=hard_deadline,
            )
            destroyed_ids = list(teardown.get("discovered_orphan_ids") or [])
            if prior_teardown is not None:
                if prior_teardown["destroy_attempts"] and not teardown["confirmed_absent"]:
                    prior_teardown["run_label_reconciliation"] = teardown
                    teardown = prior_teardown
                else:
                    teardown["initial_teardown"] = prior_teardown
                if prior_teardown["destroy_attempts"]:
                    destroyed_ids = list(dict.fromkeys([prior_teardown["instance_id"], *destroyed_ids]))
        elif not create_attempted:
            teardown = {
                "instance_id": None,
                "destroy_attempt_timestamps_s": [],
                "first_destroy_elapsed_s": None,
                "confirmed_absent": True,
                "ownership_status": "confirmed_absent",
                "teardown_deadline_exceeded": False,
                "verified_utc": datetime.now(timezone.utc).isoformat(),
            }
        teardown_finished_elapsed_s = round(clock_fn() - create_t0, 2)

        instance_invoice = query_instance_invoice_usd(
            destroyed_ids,
            run_label=run_label,
            exec_fn=exec_fn,
            timeout_fn=lambda cap: _clamped_teardown_timeout(cap, clock_fn=clock_fn, deadline_monotonic=hard_deadline),
        )
        total_elapsed_s = clock_fn() - create_t0
        instance_estimated_usd = round(
            estimate_live_instance_spend_usd(last_instance_info, elapsed_s=total_elapsed_s, offer_budget=offer_budget),
            6,
        )

        credit_after: float | None = None
        u_after_timeout = _clamped_teardown_timeout(30.0, clock_fn=clock_fn, deadline_monotonic=hard_deadline)
        if u_after_timeout is not None:
            try:
                user_after_res = exec_fn(["vastai", "show", "user", "--raw"], timeout=u_after_timeout)
                if user_after_res.returncode == 0 and user_after_res.stdout.strip():
                    credit_after = _extract_credit_usd_optional(json.loads(user_after_res.stdout))
            except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, ValueError):
                credit_after = None

        total_elapsed_s = clock_fn() - create_t0
        teardown["run_label"] = run_label
        teardown["pre_create_binding"] = pre_create_binding_result
        teardown["bundle_sha256"] = bundle_sha
        teardown["expected_manifest_sha256"] = expected_manifest_sha256
        teardown["teardown_started_elapsed_s"] = teardown_started_elapsed_s
        teardown["first_destroy_elapsed_s"] = teardown.get("first_destroy_elapsed_s")
        teardown["destroy_attempt_timestamps_s"] = list(teardown.get("destroy_attempt_timestamps_s") or [])
        teardown["teardown_finished_elapsed_s"] = teardown_finished_elapsed_s
        teardown["teardown_deadline_exceeded"] = bool(teardown.get("teardown_deadline_exceeded", False))
        teardown["ownership_status"] = str(
            teardown.get("ownership_status")
            or ("confirmed_absent" if teardown.get("confirmed_absent") else "unresolved_teardown")
        )
        teardown["followup_required"] = not bool(teardown.get("confirmed_absent"))
        if teardown["followup_required"]:
            teardown.setdefault("followup_run_label", run_label)
            teardown.setdefault(
                "followup_guidance",
                f"Verify exact label {run_label!r} (instance_id={teardown.get('instance_id')}) via read-only "
                "vastai show instances --raw / vastai show instance <id> --raw, destroy any owned live contract, "
                "and confirm removal before any new rental.",
            )
        else:
            teardown.setdefault("followup_run_label", None)
            teardown.setdefault("followup_guidance", None)
        teardown.setdefault("create_definitely_rejected", create_definitely_rejected)
        teardown.setdefault("create_rejection_evidence", create_rejection_evidence)
        teardown["ownership_verified"] = ownership_verified
        teardown["ownership_mismatch"] = ownership_mismatch
        teardown["elapsed_from_creation_s"] = round(total_elapsed_s, 2)
        teardown["instance_invoice"] = instance_invoice
        teardown["instance_invoice_usd"] = instance_invoice.get("instance_invoice_usd")
        teardown["instance_estimated_usd"] = instance_estimated_usd
        teardown["shared_account_credit_before_usd"] = credit_before
        teardown["shared_account_credit_after_usd"] = credit_after
        teardown["shared_account_credit_delta_usd"] = (
            round(credit_before - credit_after, 6)
            if (credit_before is not None and credit_after is not None)
            else None
        )
        teardown["confirm_launch_review"] = confirm_launch_review
        teardown["offer_budget"] = offer_budget
        teardown["collected_artifacts"] = collected_artifacts
        teardown["verdict_verification"] = verdict_verification
        teardown["remote_steps"] = remote_steps_log
        teardown["ssh_identity_file"] = str(resolved_identity_file) if resolved_identity_file is not None else None
        teardown["ssh_account_key_validation"] = ssh_account_key_validation
        teardown["ssh_key_attach"] = ssh_key_attach
        teardown["ssh_candidate_endpoints"] = ssh_candidate_endpoints
        teardown["ssh_selected_endpoint"] = ssh_selected_endpoint
        teardown["ssh_probe_first_errors"] = ssh_probe_first_errors
        teardown["ssh_probe_errors"] = ssh_probe_errors
        teardown["ssh_auth_diagnostic"] = ssh_auth_diagnostic
        teardown["remote_error"] = remote_error
        _write_json_atomic(artifacts_dir / "teardown_receipt.json", teardown)

    if remote_error is not None or not teardown.get("confirmed_absent"):
        raise RuntimeError(
            f"Execution failed (instance={teardown.get('instance_id')} "
            f"destroyed={teardown.get('confirmed_absent')} "
            f"ownership_status={teardown.get('ownership_status')}): "
            f"{remote_error or teardown.get('ownership_status') or 'teardown_unconfirmed'}"
        )
    return teardown


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pinned single-contract Vast.ai runner for GLM-5.3-Flash Phase 2 Stage 2A")
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Read-only live offer & budget check ($0.00 spend, default)")
    mode_grp.add_argument("--execute", action="store_true", help="Launch single Vast contract (requires --confirm-launch-review)")
    mode_grp.add_argument(
        "--verify-stage2b-diag-dir",
        type=Path,
        default=None,
        help="Offline read-only observed-dispatch verification of a pinned Stage 2B-diag artifact dir ($0.00, zero Vast API calls)",
    )
    p.add_argument(
        "--verify-out",
        type=Path,
        default=None,
        help="Optional output path for separate offline verification JSON (refuses overwriting immutable receipts/artifacts)",
    )
    p.add_argument(
        "--verify-arm1-rc",
        type=int,
        default=None,
        help="Optional Arm 1 returncode override for --verify-stage2b-diag-dir (defaults to teardown_receipt.json if present)",
    )
    p.add_argument("--confirm-launch-review", default="", help="Switchboard attestation ID authorizing live Vast launch")
    p.add_argument("--contract-label", default=None, help="Optional explicit unique Vast contract label (enrolled with guard)")
    p.add_argument(
        "--pre-create-binding-cmd",
        default=None,
        help="Optional shell command run BEFORE vastai create (receives VAST_* env vars & {offer_id}/{machine_id}/{quote_json}); non-zero aborts purchase",
    )
    p.add_argument(
        "--stage",
        choices=("2a", "2b", "2b-diag", "causal-replay"),
        default="2a",
        help="Phase 2 stage: 2a (diagnostic smoke), 2b (external reference qualification), 2b-diag (paired single-factor CUDA dispatch diagnostics), or causal-replay (Exp 1 shared-router + Exp 2 causal route imposition)",
    )
    p.add_argument("--stage2b-contract", type=Path, default=REPO_ROOT / DEFAULT_STAGE2B_CONTRACT_REL, help="Frozen Stage 2B contract pin JSON")
    p.add_argument("--max-driver-version", default=None, help="Optional maximum NVIDIA driver version selection filter (e.g. 610.57.99)")
    p.add_argument("--offer-id", type=int, default=0, help="Explicit Vast offer ID to evaluate/select")
    p.add_argument(
        "--prefer-machine-id",
        type=int,
        default=None,
        help="Optional Vast machine_id to prioritize first among qualifying accepted offers (defaults to 146922 on causal-replay)",
    )
    p.add_argument("--pin-json", type=Path, default=REPO_ROOT / DEFAULT_PIN_JSON_REL)
    p.add_argument("--maya-dir", type=Path, default=_default_maya_dir())
    p.add_argument("--profile", default=DEFAULT_PROFILE_KEY)
    p.add_argument("--hard-cap-usd", type=float, default=HARD_CAP_USD_DEFAULT)
    p.add_argument("--max-lifetime-minutes", type=int, default=MAX_LIFETIME_MINUTES_DEFAULT)
    p.add_argument("--disk-gb", type=float, default=DISK_GB_DEFAULT)
    p.add_argument("--other-ingress-gb", type=float, default=OTHER_INGRESS_GB_DEFAULT)
    p.add_argument("--egress-gb", type=float, default=EGRESS_GB_DEFAULT)
    p.add_argument("--safety-buffer-usd", type=float, default=SAFETY_BUFFER_USD_DEFAULT)
    p.add_argument("--max-offers", type=int, default=5)
    p.add_argument(
        "--exclude-host-ip",
        action="append",
        default=None,
        help="Public IPv4 of a failed Vast host to exclude during offer selection (repeatable/comma-separated)",
    )
    p.add_argument(
        "--exclude-machine-id",
        action="append",
        default=None,
        help="Vast machine_id of a failed host to exclude during offer selection (repeatable/comma-separated)",
    )
    p.add_argument(
        "--exclude-host-id",
        action="append",
        default=None,
        help="Vast host_id of a failed provider host to exclude during offer selection (repeatable/comma-separated)",
    )
    p.add_argument(
        "--no-default-excluded-host-ips",
        action="store_true",
        help="Disable default failed-host exclusion lists (host IPs, machine IDs, host IDs) during offer selection",
    )
    p.add_argument("--inventory-out", type=Path, default=None)
    p.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "native/build-phase2/vast_artifacts")
    p.add_argument("--ssh-identity-file", type=Path, default=None, help="Explicit SSH private key for Vast SSH/SCP")
    p.add_argument("--json", action="store_true", help="Emit JSON summary on stdout")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_stage2b_diag_dir is not None:
        stage2b_contract = load_stage2b_contract(args.stage2b_contract)
        try:
            ver = run_offline_stage2b_diag_verification(
                args.verify_stage2b_diag_dir,
                stage2b_contract=stage2b_contract,
                arm1_returncode=args.verify_arm1_rc,
                output_path=args.verify_out,
            )
        except ValueError as exc:
            print(f"Offline Stage 2B-diag verification error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(ver, indent=2))
        else:
            print(
                f"Stage 2B-diag offline observed-dispatch verification: "
                f"verified={ver['verified']} primary_qualified={ver['primary_qualified']} "
                f"pinned_artifacts={ver['verified_pinned_artifact_count']}/{ver['expected_pinned_artifact_count']} "
                f"errors={ver['errors']}"
            )
        return 0 if ver.get("verified") else 1

    if args.hard_cap_usd > HARD_CAP_USD_DEFAULT:
        print(f"Refusing --hard-cap-usd {args.hard_cap_usd:.2f} > policy max {HARD_CAP_USD_DEFAULT:.2f}", file=sys.stderr)
        return 2
    if args.max_lifetime_minutes <= 0 or args.max_lifetime_minutes > MAX_LIFETIME_MINUTES_DEFAULT:
        print(f"Refusing --max-lifetime-minutes {args.max_lifetime_minutes} outside [1, {MAX_LIFETIME_MINUTES_DEFAULT}]", file=sys.stderr)
        return 2

    pin_profile = load_pinned_profile(args.pin_json, args.profile)
    stage2b_contract = (
        load_stage2b_contract(args.stage2b_contract)
        if args.stage in ("2b", "2b-diag", "causal-replay")
        else None
    )
    inventory = build_reproducible_inventory(REPO_ROOT, maya_dir=args.maya_dir)
    if args.inventory_out is not None:
        args.inventory_out.parent.mkdir(parents=True, exist_ok=True)
        args.inventory_out.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")

    if args.offer_id:
        user_json, offers = query_vast_user_and_offers(search_query=f"id={int(args.offer_id)}")
    elif args.stage == "causal-replay":
        user_json, offers = query_vast_user_and_offers(search_query=CAUSAL_REPLAY_SEARCH_QUERY)
    else:
        user_json, offers = query_vast_user_and_offers()
    account_credit_usd = _extract_credit_usd_optional(user_json)
    include_default_exclusions = not args.no_default_excluded_host_ips
    excluded_host_ips = _parse_excluded_host_ips(
        args.exclude_host_ip, include_defaults=include_default_exclusions
    )
    try:
        excluded_machine_ids = _parse_excluded_int_ids(
            args.exclude_machine_id,
            defaults=DEFAULT_EXCLUDED_MACHINE_IDS,
            include_defaults=include_default_exclusions,
        )
        excluded_host_ids = _parse_excluded_int_ids(
            args.exclude_host_id,
            defaults=DEFAULT_EXCLUDED_HOST_IDS,
            include_defaults=include_default_exclusions,
        )
    except ValueError as exc:
        print(f"Invalid host exclusion ID: {exc}", file=sys.stderr)
        return 2

    prefer_mid = (
        args.prefer_machine_id
        if args.prefer_machine_id is not None
        else (CAUSAL_REPLAY_PREFERRED_MACHINE_ID if args.stage == "causal-replay" else None)
    )
    accepted, rejected = evaluate_offers(
        offers,
        primary_weights_bytes=pin_profile["total_bytes"],
        hard_cap_usd=args.hard_cap_usd,
        max_lifetime_minutes=args.max_lifetime_minutes,
        disk_gb=args.disk_gb,
        other_ingress_gb=args.other_ingress_gb,
        egress_gb=args.egress_gb,
        safety_buffer_usd=args.safety_buffer_usd,
        account_credit_usd=account_credit_usd,
        excluded_host_ips=excluded_host_ips,
        excluded_machine_ids=excluded_machine_ids,
        excluded_host_ids=excluded_host_ids,
        max_driver_version=args.max_driver_version,
        require_pro6000_sm120a=(args.stage == "causal-replay"),
        prefer_machine_id=prefer_mid,
    )

    selected: dict[str, Any] | None = None
    if args.offer_id:
        for row in accepted + rejected:
            if int(row.get("offer_id") or 0) == args.offer_id:
                selected = row
                break
        if selected is None:
            print(f"Requested --offer-id {args.offer_id} not returned in query results", file=sys.stderr)
            return 1
    elif accepted:
        selected = accepted[0]

    cmds = (
        build_remote_commands(
            pin_profile=pin_profile,
            cuda_arch=str(selected["cuda_arch"]),
            stage=args.stage,
            stage2b_contract=stage2b_contract,
        )
        if selected is not None
        else None
    )

    credit_disp = account_credit_usd if account_credit_usd is not None else 0.0
    summary = {
        "mode": "execute" if args.execute else "dry-run",
        "stage": args.stage,
        "spend_usd": 0.0,
        "account_credit_usd": credit_disp,
        "pin_profile": pin_profile,
        "stage2b_contract": stage2b_contract,
        "inventory": inventory,
        "policy": {
            "hard_cap_usd": args.hard_cap_usd,
            "max_lifetime_minutes": args.max_lifetime_minutes,
            "disk_gb": args.disk_gb,
            "other_ingress_gb": args.other_ingress_gb,
            "egress_gb": args.egress_gb,
            "safety_buffer_usd": args.safety_buffer_usd,
            "max_inet_down_cost_per_gb": MAX_INET_DOWN_COST_PER_GB,
            "min_vram_mb": MIN_VRAM_MB,
            "min_cpu_ram_mb": MIN_CPU_RAM_MB,
            "min_disk_space_gb": MIN_DISK_SPACE_GB,
            "min_inet_down_mbps": MIN_INET_DOWN_MBPS,
            "max_download_minutes": MAX_DOWNLOAD_MINUTES,
            "max_driver_version": args.max_driver_version,
            "excluded_host_ips": excluded_host_ips,
            "excluded_machine_ids": excluded_machine_ids,
            "excluded_host_ids": excluded_host_ids,
        },
        "total_offers_queried": len(offers),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "top_accepted": accepted[: max(1, args.max_offers)],
        "sample_rejected": [
            {
                "offer_id": r["offer_id"],
                "gpu_name": r["gpu_name"],
                "inet_down_cost": r["inet_down_cost"],
                "worst_case_all_in_usd": round(r["worst_case_all_in_usd"], 4),
                "reject_reasons": r["reject_reasons"],
            }
            for r in rejected[:5]
        ],
        "selected_offer": selected,
        "remote_commands": cmds,
        "teardown_command": "vastai destroy instance <INSTANCE_ID> -y --raw && vastai show instances --raw",
    }

    if not args.execute:
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("=== GLM-5.3-Flash Phase 2 Stage 2A Vast Dry-Run ($0.00 spend) ===")
            print(
                f"Account credit: USD {credit_disp:.2f} | Query offers: {len(offers)} | "
                f"Qualifying: {len(accepted)} | Rejected: {len(rejected)}"
            )
            print(
                f"Pinned checkpoint: {pin_profile['hf_repo']}@{pin_profile['revision']} "
                f"({pin_profile['profile_key']}, {pin_profile['total_bytes']} B / {pin_profile['total_bytes']/1e9:.2f} GB)"
            )
            ep_info = inventory["pinned_files"][EXPERT_PROFILE_REL]
            print(
                f"Staged expert profile: {ep_info['staged_path']} ({ep_info['byte_size']} B, sha256={ep_info['sha256']})"
            )
            print(
                f"Source bundle: {inventory['source_bundle']['file_count']} files, "
                f"{inventory['source_bundle']['byte_size']} B, sha256={inventory['source_bundle']['sha256']}"
            )
            print(f"Git HEAD: {inventory['git_head']} (clean={inventory['git_clean']})")
            for idx, r in enumerate(accepted[: args.max_offers], 1):
                print(
                    f"  [{idx}] offer={r['offer_id']} gpu={r['gpu_name']} vram={r['gpu_ram_mb']:.0f}MB ram={r['cpu_ram_mb']:.0f}MB "
                    f"disk={r['disk_space_gb']:.0f}GB dl={r['inet_down_mbps']:.0f}Mbps est_dl={r['est_download_min']:.1f}m "
                    f"image={r['docker_image']} sm={r['cuda_arch']} hr=${r['hourly_usd']:.4f} "
                    f"comp60=${r['compute_and_disk_usd']:.4f} in=${r['ingress_usd']:.4f} "
                    f"out=${r['egress_usd']:.4f} buf=${r['safety_buffer_usd']:.2f} "
                    f"ALL_IN=${r['worst_case_all_in_usd']:.4f} <= ${args.hard_cap_usd:.2f}"
                )
            if not accepted:
                print("WARNING: zero qualifying offers under hard cap!", file=sys.stderr)
                return 1
            if cmds:
                print("Remote configure:", cmds["cmake_configure"])
                print("Remote cpu_prep:", cmds["cpu_prep"])
                if args.stage == "2b":
                    print("Stage 2B Oracle Build:", cmds["build_oracle"])
                    print("Stage 2B Reference Export:", cmds["stage2b_ref_export"])
                    print("Stage 2B Arm 1 (all-HOT full qualification):", cmds["stage2b_arm1_allhot"])
                    print("Stage 2B Arm 2 (constrained full qualification):", cmds["stage2b_arm2_constrained"])
                elif args.stage == "2b-diag":
                    print("Stage 2B-Diag Primary Unpatched Oracle Build:", cmds["build_oracle"])
                    print("Stage 2B-Diag Patched Diagnostic Oracle Build:", cmds["build_oracle_diag"])
                    print("Stage 2B-Diag Arm 0 (Primary Frozen Export):", cmds["stage2b_ref_export_primary"])
                    print("Stage 2B-Diag Arm 1 (F32 cuBLAS Export):", cmds["stage2b_ref_export_f32_cublas"])
                    print("Stage 2B-Diag Arm 2 (Default cuBLAS + NO_MMVQ Export):", cmds["stage2b_ref_export_default_nommvq"])
                    print("Stage 2B-Diag Arm 3 (F32 cuBLAS + NO_MMVQ Export):", cmds["stage2b_ref_export_f32_nommvq"])
                    print("Stage 2B-Diag Native All-HOT + Paired Comparisons:", cmds["stage2b_diag_arm1_allhot"])
                elif args.stage == "causal-replay":
                    print("Causal Replay Patched Oracle Build:", cmds["build_oracle_diag"])
                    print("Causal Replay Step A (f32_nommvq --export-ffn-norm --no-mmap + validator):", cmds["causal_step_a_export"])
                    print("Causal Replay Step B (Exp 1 + Exp 2 C0/C1/C2/C3/W3):", cmds["causal_step_b_replay"])
                else:
                    print("Stage 2A Arm 1 (all-HOT diagnostic):", cmds["stage2a_arm1_allhot"])
                    print("Stage 2A Arm 2 (constrained diagnostic):", cmds["stage2a_arm2_constrained"])
                print("Noninteractive teardown:", summary["teardown_command"])
        return 0 if accepted else 1

    if selected is None or not selected.get("accepted"):
        print("Cannot --execute without an accepted qualifying offer inside policy bounds", file=sys.stderr)
        return 1
    if not args.confirm_launch_review:
        print("Refusing --execute without --confirm-launch-review <attest-id>", file=sys.stderr)
        return 2

    raw_offer_by_id = {int(o["id"]): o for o in offers if o.get("id") is not None}
    selected_raw_offer = raw_offer_by_id.get(int(selected["offer_id"])) if selected is not None else None
    receipt = execute_single_contract(
        offer_budget=selected,
        pin_profile=pin_profile,
        confirm_launch_review=args.confirm_launch_review,
        artifacts_dir=args.artifacts_dir,
        disk_gb=args.disk_gb,
        hard_cap_usd=args.hard_cap_usd,
        max_lifetime_minutes=args.max_lifetime_minutes,
        maya_dir=args.maya_dir,
        ssh_identity_file=args.ssh_identity_file,
        stage=args.stage,
        stage2b_contract=stage2b_contract,
        contract_label=args.contract_label,
        pre_create_binding_cmd=args.pre_create_binding_cmd,
        raw_offer=selected_raw_offer,
    )
    print(json.dumps(receipt, indent=2))
    return 0 if receipt.get("confirmed_absent") else 1


if __name__ == "__main__":
    sys.exit(main())
