"""Fail-closed, strict-gate hardware-tuned kernel winner registry (v1.1).

Remediates abrk-4385bd1e and abrk-d00a5aea:
1. Unmeasured architectures (e.g. sm70, sm75, sm80, sm86) strictly return None (zero silent fallback).
2. Enforces max_abs_err <= 0.06 and speedup_x >= 1.0; entries > 0.06 are quarantined separately.
3. Separates clean microbench hints from confounded microbench hints (include_confounded defaults False).
4. Every entry is a compile/tile hint only and must pass target-repo Toggle-OFF=0.0 + apples-to-apples gates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).with_name("kernel_winners_verified_v1_1.json")
SUPPORTED_ARCHES = frozenset({"sm89", "sm120"})


def _norm_arch(arch: str) -> str:
    return arch.lower().strip().replace("sm_", "sm").rstrip("a")


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_winner(
    arch: str,
    op: str,
    *,
    include_confounded: bool = False,
    max_abs_err: float = 0.06,
    min_speedup_x: float = 1.0,
    path: Path = REGISTRY_PATH,
) -> dict[str, Any] | None:
    """Return verified strict config for (arch, op), or None (fail-closed)."""
    norm = _norm_arch(arch)
    if norm not in SUPPORTED_ARCHES:
        return None
    data = load_registry(path)
    entry = data.get("verified_strict", {}).get(norm, {}).get(op)
    if entry is None:
        return None
    if float(entry.get("speedup_x", 0.0)) < min_speedup_x:
        return None
    err = entry.get("max_abs_err")
    if err is None or float(err) > max_abs_err:
        return None
    if not include_confounded and entry.get("confound_status") != "clean_microbench_hint":
        return None
    return entry


def list_ops(
    arch: str,
    *,
    include_confounded: bool = False,
    min_speedup_x: float = 1.0,
    path: Path = REGISTRY_PATH,
) -> list[dict[str, Any]]:
    norm = _norm_arch(arch)
    if norm not in SUPPORTED_ARCHES:
        return []
    data = load_registry(path)
    out: list[dict[str, Any]] = []
    for entry in data.get("verified_strict", {}).get(norm, {}).values():
        if float(entry.get("speedup_x", 0.0)) < min_speedup_x:
            continue
        if not include_confounded and entry.get("confound_status") != "clean_microbench_hint":
            continue
        out.append(entry)
    out.sort(key=lambda x: -float(x["speedup_x"]))
    return out


if __name__ == "__main__":
    # 1. Fail-closed verification for unmeasured architectures (sm70 Volta, sm75, sm80, sm86)
    for unmeasured in ("sm70", "sm_70", "sm75", "sm80", "sm86"):
        assert get_winner(unmeasured, "fused_online_ce") is None, f"must fail closed on {unmeasured}"
        assert list_ops(unmeasured) == [], f"must return empty list on {unmeasured}"

    # 2. Strict clean-only gate verification (err <= 0.06, speedup >= 1.0, zero confounded ops)
    sm89_clean = list_ops("sm89", include_confounded=False)
    sm120_clean = list_ops("sm120", include_confounded=False)
    assert len(sm89_clean) == 11, f"expected 11 clean sm89 ops, got {len(sm89_clean)}"
    assert len(sm120_clean) == 11, f"expected 11 clean sm120 ops, got {len(sm120_clean)}"
    for rec in sm89_clean + sm120_clean:
        assert rec["speedup_x"] >= 1.0
        assert rec["max_abs_err"] <= 0.06
        assert rec["confound_status"] == "clean_microbench_hint"

    # 3. Confounded ops blocked by default, accessible only via explicit opt-in
    assert get_winner("sm89", "fa_swa_w4k_t16k_d64_gqa4") is None
    assert get_winner("sm89", "kb_l2_fused_adamw_step") is None
    assert get_winner("sm89", "flash_decode_splitkv_65536_d128") is None
    assert get_winner("sm89", "fa_swa_w4k_t16k_d64_gqa4", include_confounded=True) is not None

    # 4. Quarantined >0.06 err ops and <1.0x regressions excluded from strict registry
    assert get_winner("sm120", "e2e_block_transfer_gate", include_confounded=True) is None
    assert get_winner("sm120", "fused_swiglu", include_confounded=True) is None
    assert get_winner("sm120", "gemm_swizzle", include_confounded=True) is None

    print(
        f"ATLAS_KERNEL_REGISTRY_V1_1_OK sm89_clean={len(sm89_clean)} sm120_clean={len(sm120_clean)} "
        f"sm70_fail_closed=True max_err_gate=0.06"
    )
