# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exact FP64/FP32 QR-SVD ridge extraction, pairwise Frobenius overlap, and
manifold stacking transforms (norm cap, greedy low-overlap selection, U-Net
down/mid/up band routing, deterministic static disjoint output-channel masks).

Pure Python/PyTorch/NumPy; zero atlas-ingine runtime dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from .lora_io import (
        INT4_FORMAT_V1,
        LoRAModule,
        LoRAState,
        build_comfy_state_dict,
        dequantize_group_int4_tensor,
        load_lora_safetensors,
        module_effective_factors,
        module_uncancelled_operand_bound,
        quantize_group_int4_tensor,
        reshape_factors_for_conv,
        save_fp16_cartridge,
        save_int4_cartridge,
        sha256_file,
    )
except ImportError:
    from lora_io import (  # type: ignore[no-redef]
        INT4_FORMAT_V1,
        LoRAModule,
        LoRAState,
        build_comfy_state_dict,
        dequantize_group_int4_tensor,
        load_lora_safetensors,
        module_effective_factors,
        module_uncancelled_operand_bound,
        quantize_group_int4_tensor,
        reshape_factors_for_conv,
        save_fp16_cartridge,
        save_int4_cartridge,
        sha256_file,
    )


def _precision_dtype(precision: str) -> torch.dtype:
    p = precision.strip().lower()
    if p == "fp64":
        return torch.float64
    if p == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported precision {precision!r}; expected 'fp64' or 'fp32'")


def _assert_finite_tensor(t: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Non-finite values (NaN/Inf) detected in {label}")


def _normalize_target_descriptor(raw_target: Any) -> Tuple[str, Optional[Tuple[int, int, int]]]:
    """Normalize a ComfyUI key_map value (param name or `(param_name, (dim, start, len))`)."""
    if isinstance(raw_target, tuple) and len(raw_target) == 2:
        param_name = str(raw_target[0])
        sl = raw_target[1]
        if isinstance(sl, (tuple, list)) and len(sl) == 3:
            return param_name, (int(sl[0]), int(sl[1]), int(sl[2]))
        return param_name, None
    return str(raw_target), None


def _target_key_id(param_name: str, slice_spec: Optional[Tuple[int, int, int]]) -> str:
    if slice_spec is None:
        return param_name
    return f"{param_name}@slice({slice_spec[0]}:{slice_spec[1]}:{slice_spec[2]})"


def _check_overlapping_slices(
    descriptors: Sequence[Tuple[str, Optional[Tuple[int, int, int]]]],
) -> Optional[str]:
    """Return diagnostic message if two distinct descriptors overlap on the same parameter tensor."""
    by_param: Dict[str, List[Optional[Tuple[int, int, int]]]] = {}
    for param_name, sl in descriptors:
        by_param.setdefault(param_name, []).append(sl)
    for param_name, sl_list in sorted(by_param.items()):
        uniq: List[Optional[Tuple[int, int, int]]] = []
        for s in sl_list:
            if s not in uniq:
                uniq.append(s)
        if len(uniq) <= 1:
            continue
        if any(s is None for s in uniq):
            return f"Overlapping full-tensor and sliced targets on parameter {param_name!r}"
        for i in range(len(uniq)):
            d1, st1, ln1 = uniq[i]  # type: ignore[misc]
            for j in range(i + 1, len(uniq)):
                d2, st2, ln2 = uniq[j]  # type: ignore[misc]
                if d1 != d2:
                    return f"Multi-axis overlapping slices on parameter {param_name!r}: {uniq[i]} vs {uniq[j]}"
                if max(st1, st2) < min(st1 + ln1, st2 + ln2):
                    return f"Partially overlapping slices on parameter {param_name!r}: {uniq[i]} vs {uniq[j]}"
    return None


@dataclass
class ModuleSVDResult:
    """Exact QR-SVD decomposition of one LoRA module update `scale * B @ A`."""

    u: torch.Tensor
    s: torch.Tensor
    vt: torch.Tensor
    frob_norm: float
    total_energy: float
    r1_energy: float
    r2_energy: float
    effective_rank: float


def compute_module_qr_svd(
    b_2d: torch.Tensor,
    a_2d: torch.Tensor,
    scale: float,
    *,
    precision: str = "fp64",
) -> ModuleSVDResult:
    """Compute exact SVD of `scale * (b_2d @ a_2d)` via thin QR without dense materialization."""
    dt = _precision_dtype(precision)
    if not math.isfinite(float(scale)):
        raise ValueError(f"Non-finite LoRA scale: {scale}")
    b = b_2d.detach().to(device="cpu", dtype=dt)
    a = a_2d.detach().to(device="cpu", dtype=dt)
    _assert_finite_tensor(b, "LoRA up/B factor")
    _assert_finite_tensor(a, "LoRA down/A factor")
    if b.numel() == 0 or a.numel() == 0 or scale == 0.0:
        r0 = 0
        return ModuleSVDResult(
            u=torch.empty((b.shape[0], r0), dtype=dt),
            s=torch.empty((r0,), dtype=dt),
            vt=torch.empty((r0, a.shape[1]), dtype=dt),
            frob_norm=0.0,
            total_energy=0.0,
            r1_energy=0.0,
            r2_energy=0.0,
            effective_rank=0.0,
        )

    qb, rb = torch.linalg.qr(b, mode="reduced")
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    core = (float(scale) * rb) @ ra.T
    u_hat, s, vt_hat = torch.linalg.svd(core, full_matrices=False)
    u = qb @ u_hat
    vt = vt_hat @ qa.T

    _assert_finite_tensor(s, "QR-SVD singular values")
    s_sq = (s.to(torch.float64) ** 2).tolist()
    total_energy = float(sum(s_sq))
    if not math.isfinite(total_energy):
        raise ValueError("Overflow while accumulating squared singular values in QR-SVD")
    frob_norm = math.sqrt(total_energy) if total_energy > 0.0 else 0.0
    r1_energy = float(s_sq[0]) if len(s_sq) >= 1 else 0.0
    r2_energy = float(s_sq[0] + (s_sq[1] if len(s_sq) >= 2 else 0.0)) if len(s_sq) >= 1 else 0.0

    if total_energy > 0.0:
        ent = 0.0
        for e in s_sq:
            p = e / total_energy
            if p > 0.0:
                ent -= p * math.log(p)
        eff_rank = float(math.exp(ent))
    else:
        eff_rank = 0.0

    return ModuleSVDResult(
        u=u,
        s=s,
        vt=vt,
        frob_norm=frob_norm,
        total_energy=total_energy,
        r1_energy=r1_energy,
        r2_energy=r2_energy,
        effective_rank=eff_rank,
    )


def lowrank_frobenius_inner(
    b1: torch.Tensor,
    a1: torch.Tensor,
    s1: float,
    b2: torch.Tensor,
    a2: torch.Tensor,
    s2: float,
    *,
    dtype: torch.dtype = torch.float64,
) -> float:
    """Exact `<s1 * B1 @ A1, s2 * B2 @ A2>_F = s1 * s2 * tr((B1^T B2)(A2 A1^T))`."""
    if s1 == 0.0 or s2 == 0.0 or b1.numel() == 0 or b2.numel() == 0:
        return 0.0
    if b1.shape[0] != b2.shape[0] or a1.shape[1] != a2.shape[1]:
        raise ValueError(
            f"Incompatible module shapes for Frobenius inner product: "
            f"({b1.shape[0]}, {a1.shape[1]}) vs ({b2.shape[0]}, {a2.shape[1]})"
        )
    gb = b1.to(dtype).T @ b2.to(dtype)  # [r1, r2]
    ga = a1.to(dtype) @ a2.to(dtype).T  # [r1, r2]
    val = float(s1 * s2 * torch.sum(gb * ga).item())
    if not math.isfinite(val):
        raise ValueError("Non-finite Frobenius inner product encountered")
    return val


def lowrank_squared_diff(
    b_ref: torch.Tensor,
    a_ref: torch.Tensor,
    s_ref: float,
    b_hat: torch.Tensor,
    a_hat: torch.Tensor,
    s_hat: float,
) -> float:
    """Exact `||s_ref * B_ref A_ref - s_hat * B_hat A_hat||_F^2` in FP64; fails on NaN/Inf."""
    _assert_finite_tensor(b_ref, "reference B factor")
    _assert_finite_tensor(a_ref, "reference A factor")
    _assert_finite_tensor(b_hat, "quantized B factor")
    _assert_finite_tensor(a_hat, "quantized A factor")
    e_ref = lowrank_frobenius_inner(b_ref, a_ref, s_ref, b_ref, a_ref, s_ref, dtype=torch.float64)
    e_hat = lowrank_frobenius_inner(b_hat, a_hat, s_hat, b_hat, a_hat, s_hat, dtype=torch.float64)
    cross = lowrank_frobenius_inner(b_ref, a_ref, s_ref, b_hat, a_hat, s_hat, dtype=torch.float64)
    diff = e_ref + e_hat - 2.0 * cross
    if not math.isfinite(diff):
        raise ValueError("Non-finite reconstruction error in lowrank_squared_diff")
    # Guard only tiny negative floating-point roundoff around zero.
    return 0.0 if diff < 0.0 else diff


@dataclass
class CompressionResult:
    """Summary returned by `compress_lora_to_cartridge`."""

    source_path: str
    export_path: str
    export_sha256: str
    export_format: str
    target_rank: int
    precision: str
    keep_top_energy_pct: float
    total_modules: int
    kept_modules: int
    passthrough_tensors: int
    source_size_bytes: int
    export_size_bytes: int
    compression_ratio: float
    r1_energy_pct: float
    r2_energy_pct: float
    target_rank_energy_pct: float
    post_quant_retained_pct: float
    mean_effective_rank: float
    directly_comfyui_loadable: bool
    report_text: str


def compress_lora_to_cartridge(
    source_path: str | Path,
    export_path: str | Path,
    *,
    target_rank: int = 2,
    export_format: str = "fp16",
    precision: str = "fp64",
    keep_top_energy_pct: float = 100.0,
    group_size: int = 64,
    overwrite: bool = False,
) -> CompressionResult:
    """Run exact FP64/FP32 QR-SVD ridge extraction and write FP16 or INT4 cartridge.

    Refuses adapters containing DoRA scales or non-LoRA weight-modifying patches
    (`.diff`, `.w_norm`, `.set_weight`, LoHa/LoKr), refuses overwriting the source
    file, refuses overwriting an existing destination unless `overwrite=True`, and
    validates all cast/quantized tensors and error metrics are finite before writing.
    """
    if target_rank < 1 or target_rank > 64:
        raise ValueError(f"target_rank must be in 1..64, got {target_rank}")
    fmt = export_format.strip().lower()
    if fmt not in ("fp16", "int4"):
        raise ValueError(f"export_format must be 'fp16' or 'int4', got {export_format!r}")
    if not (0.0 < keep_top_energy_pct <= 100.0):
        raise ValueError(f"keep_top_energy_pct must be in (0, 100], got {keep_top_energy_pct}")

    state = load_lora_safetensors(source_path)
    if not state.modules:
        raise ValueError(f"No supported LoRA modules found in {source_path}")
    if state.unsupported_patch_keys:
        sample = ", ".join(state.unsupported_patch_keys[:5])
        more = f" (+{len(state.unsupported_patch_keys) - 5} more)" if len(state.unsupported_patch_keys) > 5 else ""
        raise ValueError(
            f"Cannot certify QR-SVD cartridge energy retention on adapter with DoRA or non-LoRA weight patches: "
            f"{sample}{more}. Only pure low-rank B@A LoRA adapters are supported for cartridge compression."
        )

    svds: List[Tuple[LoRAModule, torch.Tensor, torch.Tensor, float, ModuleSVDResult]] = []
    for mod in state.modules:
        b_2d, a_2d, scale = module_effective_factors(mod, dtype=_precision_dtype(precision))
        svd = compute_module_qr_svd(b_2d, a_2d, scale, precision=precision)
        svds.append((mod, b_2d, a_2d, scale, svd))

    total_energy = sum(item[4].total_energy for item in svds)
    total_r1 = sum(item[4].r1_energy for item in svds)
    total_r2 = sum(item[4].r2_energy for item in svds)
    nonzero_eff = [item[4].effective_rank for item in svds if item[4].total_energy > 0.0]
    mean_eff_rank = float(sum(nonzero_eff) / len(nonzero_eff)) if nonzero_eff else 0.0

    # Ranks individual modules (not whole transformer blocks) when keep_top_energy_pct < 100.
    if keep_top_energy_pct >= 100.0 or total_energy <= 0.0:
        kept_keys = {item[0].base_key for item in svds}
    else:
        ordered = sorted(svds, key=lambda x: (-x[4].total_energy, x[0].base_key))
        target_e = total_energy * (keep_top_energy_pct / 100.0)
        cum = 0.0
        kept_keys = set()
        for mod, _, _, _, svd in ordered:
            kept_keys.add(mod.base_key)
            cum += svd.total_energy
            if cum >= target_e:
                break

    exported_modules: List[LoRAModule] = []
    target_rank_energy = 0.0
    total_sq_err = 0.0

    for mod, b_ref, a_ref, s_ref, svd in svds:
        if mod.base_key not in kept_keys or svd.s.numel() == 0:
            total_sq_err += svd.total_energy
            continue

        rk = min(int(target_rank), int(svd.s.numel()))
        s_top = torch.clamp(svd.s[:rk], min=0.0)
        target_rank_energy += float(torch.sum(s_top.to(torch.float64) ** 2).item())
        root_s = torch.sqrt(s_top)
        b_f = svd.u[:, :rk] * root_s.unsqueeze(0)
        a_f = root_s.unsqueeze(1) * svd.vt[:rk, :]
        _assert_finite_tensor(b_f, f"{mod.base_key} rank-{rk} B factor")
        _assert_finite_tensor(a_f, f"{mod.base_key} rank-{rk} A factor")

        if fmt == "fp16":
            b_q = b_f.to(torch.float16)
            a_q = a_f.to(torch.float16)
            if not (bool(torch.isfinite(b_q).all().item()) and bool(torch.isfinite(a_q).all().item())):
                raise ValueError(
                    f"FP16 overflow while exporting module {mod.base_key!r}: balanced factor magnitude "
                    f"(max B={float(b_f.abs().max().item()):.3e}, max A={float(a_f.abs().max().item()):.3e}) "
                    f"exceeds float16 finite range (65504)."
                )
            b_eval = b_q.to(torch.float64)
            a_eval = a_q.to(torch.float64)
            b_store, a_store = reshape_factors_for_conv(b_q, a_q, mod.conv_kernel_shape)
        else:
            qb = quantize_group_int4_tensor(b_f, group_size=group_size)
            qa = quantize_group_int4_tensor(a_f, group_size=group_size)
            b_eval = dequantize_group_int4_tensor(qb["qdata"], qb["scale"], qb["zero"], qb["shape"], group_size).to(
                torch.float64
            )
            a_eval = dequantize_group_int4_tensor(qa["qdata"], qa["scale"], qa["zero"], qa["shape"], group_size).to(
                torch.float64
            )
            _assert_finite_tensor(b_eval, f"{mod.base_key} INT4 dequantized B")
            _assert_finite_tensor(a_eval, f"{mod.base_key} INT4 dequantized A")
            b_store, a_store = reshape_factors_for_conv(b_f.to(torch.float32), a_f.to(torch.float32), mod.conv_kernel_shape)

        total_sq_err += lowrank_squared_diff(b_ref, a_ref, s_ref, b_eval, a_eval, 1.0)
        exported_modules.append(
            LoRAModule(
                base_key=mod.base_key,
                canonical_key=mod.canonical_key,
                convention=mod.convention,
                down=a_store,
                up=b_store,
                alpha=float(rk),
                mid=None,
                dora_scale=None,
                conv_kernel_shape=mod.conv_kernel_shape,
                is_text_encoder=mod.is_text_encoder,
            )
        )

    r1_pct = (100.0 * total_r1 / total_energy) if total_energy > 0.0 else 0.0
    r2_pct = (100.0 * total_r2 / total_energy) if total_energy > 0.0 else 0.0
    rank_pct = (100.0 * target_rank_energy / total_energy) if total_energy > 0.0 else 0.0
    post_quant_pct = (100.0 * max(0.0, 1.0 - total_sq_err / total_energy)) if total_energy > 0.0 else 100.0

    for label, val in (
        ("r1_energy_pct", r1_pct),
        ("r2_energy_pct", r2_pct),
        ("target_rank_energy_pct", rank_pct),
        ("post_quant_retained_pct", post_quant_pct),
        ("mean_effective_rank", mean_eff_rank),
    ):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite export metric {label}={val}; refusing to publish cartridge")

    meta = {
        "atlas_cartridge_generator": "ComfyUI-Atlas-LoRA-Manifold",
        "source_lora_name": state.name,
        "source_lora_sha256": state.sha256,
        "source_scaling": state.scaling_source,
        "target_rank": str(target_rank),
        "precision": precision.lower(),
        "keep_top_energy_pct": f"{keep_top_energy_pct:.2f}",
        "kept_modules": str(len(exported_modules)),
        "total_modules": str(len(state.modules)),
        "r1_energy_pct": f"{r1_pct:.4f}",
        "r2_energy_pct": f"{r2_pct:.4f}",
        "target_rank_energy_pct": f"{rank_pct:.4f}",
        "post_quant_retained_pct": f"{post_quant_pct:.4f}",
    }

    out_p = Path(export_path)
    if fmt == "fp16":
        save_fp16_cartridge(
            out_p,
            exported_modules,
            passthrough_tensors=state.passthrough_tensors,
            metadata=meta,
            overwrite=overwrite,
            source_path=source_path,
        )
    else:
        save_int4_cartridge(
            out_p,
            exported_modules,
            passthrough_tensors=state.passthrough_tensors,
            metadata=meta,
            group_size=group_size,
            overwrite=overwrite,
            source_path=source_path,
        )

    export_bytes = out_p.stat().st_size
    export_sha = sha256_file(out_p)
    ratio = (float(state.file_size_bytes) / float(export_bytes)) if export_bytes > 0 else 0.0
    src_mib = state.file_size_bytes / (1024.0 * 1024.0)
    out_mib = export_bytes / (1024.0 * 1024.0)

    lines = [
        f"Atlas LoRA Cartridge Export ({fmt.upper()}, rank-{target_rank}, {precision.upper()} QR-SVD)",
        f"Source: {state.name} ({src_mib:.3f} MiB, {len(state.modules)} modules, scaling={state.scaling_source})",
        f"Export: {out_p.name} ({out_mib:.3f} MiB, {len(exported_modules)}/{len(state.modules)} modules, {ratio:.2f}x smaller)",
        f"Energy retained: R1={r1_pct:.2f}% | R2={r2_pct:.2f}% | rank-{target_rank} pre-quant={rank_pct:.2f}% | post-{fmt.upper()}={post_quant_pct:.2f}%",
        f"Mean effective rank: {mean_eff_rank:.2f} | Direct ComfyUI LoraLoader: {'yes' if fmt == 'fp16' else 'no (use AtlasLoRAManifoldStacker to dequantize INT4)'}",
    ]
    if state.passthrough_tensors:
        lines.append(f"Non-weight passthrough tensors preserved: {len(state.passthrough_tensors)}")

    return CompressionResult(
        source_path=str(state.path),
        export_path=str(out_p),
        export_sha256=export_sha,
        export_format=fmt,
        target_rank=target_rank,
        precision=precision.lower(),
        keep_top_energy_pct=keep_top_energy_pct,
        total_modules=len(state.modules),
        kept_modules=len(exported_modules),
        passthrough_tensors=len(state.passthrough_tensors),
        source_size_bytes=state.file_size_bytes,
        export_size_bytes=export_bytes,
        compression_ratio=ratio,
        r1_energy_pct=r1_pct,
        r2_energy_pct=r2_pct,
        target_rank_energy_pct=rank_pct,
        post_quant_retained_pct=post_quant_pct,
        mean_effective_rank=mean_eff_rank,
        directly_comfyui_loadable=(fmt == "fp16"),
        report_text="\n".join(lines),
    )


def classify_layer_band(key: str) -> str:
    """Classify a LoRA key or resolved ComfyUI parameter name into `down`, `mid`, `up`, `text_encoder`, or `other`."""
    low = key.lower()
    if any(low.startswith(p) for p in ("lora_te", "text_encoder", "text_encoders", "clip_", "t5xxl", "te1_", "te2_")):
        return "text_encoder"
    if any(tok in low for tok in ("down_blocks", "input_blocks", "down_samplers", "downsamplers")):
        return "down"
    if any(tok in low for tok in ("mid_block", "middle_block")):
        return "mid"
    if any(tok in low for tok in ("up_blocks", "output_blocks", "up_samplers", "upsamplers")):
        return "up"
    return "other"


@dataclass
class PairOverlap:
    index_a: int
    index_b: int
    name_a: str
    name_b: str
    signed_cos: float
    abs_cos: float
    shared_modules: int
    shape_mismatches: int
    band_abs_cos: Dict[str, float]


@dataclass
class ManifoldInspectionReport:
    """Pairwise overlap matrix, norm balance, and pre-generation collision warnings."""

    names: List[str]
    strengths_model: List[float]
    strengths_clip: List[float]
    raw_norms: List[float]
    effective_norms: List[float]
    total_stacked_norm: float
    sum_effective_norms: float
    participation_ratio: float
    signed_cos_matrix: List[List[float]]
    abs_cos_matrix: List[List[float]]
    shared_modules_matrix: List[List[int]]
    pairs: List[PairOverlap]
    collision_pairs: List[PairOverlap]
    norm_dominance_warnings: List[str]
    mismatch_warnings: List[str]
    all_warnings: List[str]
    has_collision: bool
    has_norm_dominance: bool
    target_resolution_mode: str
    report_text: str
    overlap_json: str


def _resolve_module_target(
    mod: LoRAModule,
    model_key_map: Optional[Mapping[str, Any]],
    clip_key_map: Optional[Mapping[str, Any]],
) -> Tuple[Optional[str], Optional[Tuple[str, Optional[Tuple[int, int, int]]]], bool]:
    """Resolve `(target_id, (param_name, slice_spec), is_clip_target)`.

    When `model_key_map` is provided, resolves against the real ComfyUI key maps
    (returning `(None, None, False)` for keys ComfyUI ignores). When offline
    (`model_key_map is None`), uses `mod.canonical_key`.
    """
    if model_key_map is None and clip_key_map is None:
        return mod.canonical_key, (mod.canonical_key, None), mod.is_text_encoder
    if model_key_map is not None and mod.base_key in model_key_map:
        param_name, sl = _normalize_target_descriptor(model_key_map[mod.base_key])
        return _target_key_id(param_name, sl), (param_name, sl), False
    if clip_key_map is not None and mod.base_key in clip_key_map:
        param_name, sl = _normalize_target_descriptor(clip_key_map[mod.base_key])
        return _target_key_id(param_name, sl), (param_name, sl), True
    return None, None, False


# FactorEntry = (B_2d, A_2d, scale, band, is_clip_target, uncancelled_operand_bound)
FactorEntry = Tuple[torch.Tensor, torch.Tensor, float, str, bool, float]


def _factor_map_for_state(
    state: LoRAState,
    *,
    strength_model: float = 1.0,
    strength_clip: float = 1.0,
    include_text_encoder: bool = False,
    model_key_map: Optional[Mapping[str, Any]] = None,
    clip_key_map: Optional[Mapping[str, Any]] = None,
    dtype: torch.dtype = torch.float64,
) -> Tuple[
    Dict[str, List[FactorEntry]],
    List[Tuple[str, Optional[Tuple[int, int, int]]]],
    int,
    Dict[str, List[str]],
]:
    """Map `target_id -> list[FactorEntry]` plus slice descriptors, unresolved count, and intra-file duplicates."""
    out: Dict[str, List[FactorEntry]] = {}
    descs: List[Tuple[str, Optional[Tuple[int, int, int]]]] = []
    sources_by_target: Dict[str, List[str]] = {}
    unresolved = 0
    for mod in state.modules:
        tid, desc, is_clip = _resolve_module_target(mod, model_key_map, clip_key_map)
        if tid is None or desc is None:
            unresolved += 1
            continue
        if is_clip and not include_text_encoder:
            continue
        b_2d, a_2d, s = module_effective_factors(mod, dtype=dtype)
        st = float(strength_clip) if is_clip else float(strength_model)
        band = classify_layer_band(desc[0] if model_key_map is not None else mod.base_key)
        ubound = module_uncancelled_operand_bound(mod) * abs(st)
        out.setdefault(tid, []).append((b_2d, a_2d, s * st, band, is_clip, ubound))
        sources_by_target.setdefault(tid, []).append(mod.base_key)
        descs.append(desc)
    dups = {tid: keys for tid, keys in sources_by_target.items() if len(keys) > 1}
    return out, descs, unresolved, dups


def _list_inner_product(
    entries_a: Sequence[FactorEntry],
    entries_b: Sequence[FactorEntry],
    *,
    dtype: torch.dtype = torch.float64,
) -> Tuple[float, int]:
    """Exact `<sum entries_a, sum entries_b>_F` plus count of shape mismatches."""
    total = 0.0
    bad = 0
    for ba, aa, sa, _, _, _ in entries_a:
        for bb, ab, sb, _, _, _ in entries_b:
            if ba.shape[0] != bb.shape[0] or aa.shape[1] != ab.shape[1]:
                bad += 1
                continue
            total += lowrank_frobenius_inner(ba, aa, sa, bb, ab, sb, dtype=dtype)
    return total, bad


def _target_sum_norm_qr_fp64(
    entries: Sequence[FactorEntry],
    *,
    target_id: str = "",
    reject_shape_mismatch: bool = False,
) -> Tuple[float, float, float]:
    """Compute `(||sum_i s_i B_i A_i||_F, uncancelled_operand_bound, dim_factor)` stably in FP64 via skinny QR.

    Never materializes dense `[m, n]` matrices and tracks uncancelled per-rank operand
    magnitudes (`|s_i| * sum_j ||B_i[:,j]||_2 * ||A_i[j,:]||_2`, plus Tucker mid contraction
    bounds) so intra-adapter rank cancellation cannot hide conditioning loss.
    """
    by_shape: Dict[Tuple[int, int], List[Tuple[torch.Tensor, torch.Tensor, float, float]]] = {}
    for b, a, s, _, _, ubound in entries:
        if s == 0.0 or b.numel() == 0 or a.numel() == 0:
            continue
        by_shape.setdefault((int(b.shape[0]), int(a.shape[1])), []).append((b, a, float(s), float(ubound)))

    if not by_shape:
        return 0.0, 0.0, 1.0

    if reject_shape_mismatch and len(by_shape) > 1:
        raise ValueError(
            f"Incompatible unfolded factor shapes {sorted(by_shape.keys())} on resolved target {target_id!r}: "
            f"stock ComfyUI reshapes each adapter's update to the target weight and adds them; exact modes "
            f"cannot certify mismatched unfolded geometries as orthogonal."
        )

    bucket_norms: List[float] = []
    operand_bound = 0.0
    total_rank = 0
    max_dim = 1
    for (m_dim, n_dim), bucket in by_shape.items():
        max_dim = max(max_dim, m_dim, n_dim)
        b_list: List[torch.Tensor] = []
        a_list: List[torch.Tensor] = []
        for b, a, s, ubound in bucket:
            b64 = b.detach().to(device="cpu", dtype=torch.float64) * s
            a64 = a.detach().to(device="cpu", dtype=torch.float64)
            _assert_finite_tensor(b64, "stacked B factor")
            _assert_finite_tensor(a64, "stacked A factor")
            b_list.append(b64)
            a_list.append(a64)
            total_rank += int(a64.shape[0])
            rank_op_bound = float(torch.sum(torch.linalg.norm(b64, dim=0) * torch.linalg.norm(a64, dim=1)).item())
            if not math.isfinite(rank_op_bound):
                raise ValueError("Non-finite rank operand bound encountered")
            operand_bound += max(rank_op_bound, ubound)

        b_cat = b_list[0] if len(b_list) == 1 else torch.cat(b_list, dim=1)
        a_cat = a_list[0] if len(a_list) == 1 else torch.cat(a_list, dim=0)
        _, rb = torch.linalg.qr(b_cat, mode="reduced")
        _, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        norm_b = float(torch.linalg.norm(rb @ ra.T).item())
        if not math.isfinite(norm_b):
            raise ValueError("Non-finite stacked Frobenius norm encountered")
        bucket_norms.append(norm_b)

    dim_factor = max(1.0, math.sqrt(float(max_dim)) + float(total_rank))
    return math.hypot(*bucket_norms), operand_bound, dim_factor


def compute_stack_frobenius_norm_with_audit(
    factor_maps: Sequence[Mapping[str, Sequence[FactorEntry]]],
    *,
    reject_unresolved_cancellation: bool = False,
    reject_shape_mismatch: bool = False,
) -> Tuple[float, List[str]]:
    """Compute exact FP64 additive `||sum_i dW_i||_F` via skinny QR plus cancellation diagnostics."""
    by_target: Dict[str, List[FactorEntry]] = {}
    for fmap in factor_maps:
        for tid, entries in fmap.items():
            for ent in entries:
                if ent[2] != 0.0:
                    by_target.setdefault(tid, []).append(ent)

    if not by_target:
        return 0.0, []

    fp64_eps = 2.220446049250313e-16
    target_norms: List[float] = []
    total_err_bound = 0.0
    worst_ratio = 1.0
    worst_tid = ""
    worst_op = 0.0
    worst_comb = 0.0

    for tid, entries in sorted(by_target.items()):
        t_norm, op_bound, dim_factor = _target_sum_norm_qr_fp64(
            entries,
            target_id=tid,
            reject_shape_mismatch=reject_shape_mismatch,
        )
        err_bound = op_bound * fp64_eps * dim_factor
        total_err_bound += err_bound
        if reject_unresolved_cancellation and op_bound > 0.0 and err_bound > max(1e-9, 1e-4 * t_norm):
            raise ValueError(
                f"Numerically unresolved catastrophic cancellation on target {tid!r} "
                f"(uncancelled_operand_bound={op_bound:.3e}, combined_norm={t_norm:.3e}, "
                f"fp64_err_bound={err_bound:.3e}); exact norm capping cannot certify this stack."
            )
        if t_norm > 0.0 and op_bound / t_norm > worst_ratio:
            worst_ratio = op_bound / t_norm
            worst_tid = tid
            worst_op = op_bound
            worst_comb = t_norm
        target_norms.append(t_norm)

    total = math.hypot(*target_norms)
    if not math.isfinite(total):
        raise ValueError("Non-finite stacked Frobenius norm encountered")
    if reject_unresolved_cancellation and total_err_bound > max(1e-9, 1e-4 * total):
        raise ValueError(
            f"Numerically unresolved cumulative cancellation across targets "
            f"(total_norm={total:.3e}, fp64_err_bound={total_err_bound:.3e}); exact norm capping cannot certify this stack."
        )

    cancel_warnings: List[str] = []
    if worst_ratio >= 10.0:
        cancel_warnings.append(
            f"HIGH CANCELLATION ({worst_ratio:.1f}x on {worst_tid}: uncancelled_bound={worst_op:.3f} vs combined={worst_comb:.3f}): "
            f"norm cap certifies the computed FP64 additive update norm ||sum dW||_F; sequential lower-precision backend "
            f"patching (for example stock ComfyUI FP16 patch_model()) can drift on large cancelling updates."
        )
    return total, cancel_warnings


def compute_stack_frobenius_norm(
    factor_maps: Sequence[Mapping[str, Sequence[FactorEntry]]],
    *,
    dtype: torch.dtype = torch.float64,
) -> float:
    """Exact `||sum_i dW_i||_F` across all targets via stable FP64 skinny QR."""
    _ = dtype  # Norm accumulation always uses stable FP64 QR to avoid FP32 Gram cancellation.
    total, _ = compute_stack_frobenius_norm_with_audit(factor_maps, reject_unresolved_cancellation=False)
    return total


def inspect_lora_manifold(
    states: Sequence[LoRAState],
    strengths_model: Optional[Sequence[float]] = None,
    *,
    strengths_clip: Optional[Sequence[float]] = None,
    collision_threshold: float = 0.25,
    norm_dominance_ratio: float = 3.0,
    include_text_encoder: bool = False,
    model_key_map: Optional[Mapping[str, Any]] = None,
    clip_key_map: Optional[Mapping[str, Any]] = None,
    precision: str = "fp64",
) -> ManifoldInspectionReport:
    """Compute exact pairwise Frobenius |cos| overlap and pre-generation collision/norm warnings.

    Uses per-target strengths (`strengths_model` for diffusion modules, `strengths_clip`
    for text-encoder modules when `include_text_encoder=True`). When `model_key_map`
    is supplied (by attaching a ComfyUI MODEL), resolves same-target aliases through
    ComfyUI's key map; otherwise clearly labels output as an offline file-key estimate.
    """
    n = len(states)
    if n < 2:
        raise ValueError(f"AtlasLoRAManifoldInspector requires at least 2 LoRAs, got {n}")
    dt = _precision_dtype(precision)
    if strengths_model is None:
        sm_list = [1.0] * n
    else:
        if len(strengths_model) != n:
            raise ValueError(f"Length mismatch: {len(strengths_model)} model strengths for {n} LoRAs")
        sm_list = [float(x) for x in strengths_model]

    if strengths_clip is None:
        sc_list = list(sm_list)
    else:
        if len(strengths_clip) != n:
            raise ValueError(f"Length mismatch: {len(strengths_clip)} clip strengths for {n} LoRAs")
        sc_list = [float(x) for x in strengths_clip]

    names = [s.name for s in states]
    resolved_mode = "exact_model_targets" if (model_key_map is not None or clip_key_map is not None) else "offline_file_keys"

    raw_maps: List[Dict[str, List[FactorEntry]]] = []
    eff_maps: List[Dict[str, List[FactorEntry]]] = []
    all_descs: List[Tuple[str, Optional[Tuple[int, int, int]]]] = []
    unresolved_counts: List[int] = []
    intra_dups_per_adapter: List[Dict[str, List[str]]] = []

    for i, s in enumerate(states):
        rmap, descs, unres, dups = _factor_map_for_state(
            s,
            strength_model=1.0,
            strength_clip=1.0,
            include_text_encoder=include_text_encoder,
            model_key_map=model_key_map,
            clip_key_map=clip_key_map,
            dtype=dt,
        )
        emap, _, _, _ = _factor_map_for_state(
            s,
            strength_model=sm_list[i],
            strength_clip=sc_list[i],
            include_text_encoder=include_text_encoder,
            model_key_map=model_key_map,
            clip_key_map=clip_key_map,
            dtype=torch.float64,
        )
        raw_maps.append(rmap)
        eff_maps.append(emap)
        all_descs.extend(descs)
        unresolved_counts.append(unres)
        intra_dups_per_adapter.append(dups)

    raw_norms: List[float] = []
    eff_norms: List[float] = []
    band_energies: List[Dict[str, float]] = []
    for i in range(n):
        e_raw = 0.0
        b_e: Dict[str, float] = {"down": 0.0, "mid": 0.0, "up": 0.0, "other": 0.0}
        for entries in raw_maps[i].values():
            e_t, _ = _list_inner_product(entries, entries, dtype=dt)
            e_raw += e_t
            band = entries[0][3]
            b_e[band if band in b_e else "other"] += e_t
        raw_norms.append(math.sqrt(max(0.0, e_raw)))
        eff_norms.append(compute_stack_frobenius_norm([eff_maps[i]], dtype=dt))
        band_energies.append(b_e)

    signed_cos = [[0.0] * n for _ in range(n)]
    abs_cos = [[0.0] * n for _ in range(n)]
    shared_mat = [[0] * n for _ in range(n)]
    for i in range(n):
        signed_cos[i][i] = 1.0 if raw_norms[i] > 0.0 else 0.0
        abs_cos[i][i] = 1.0 if raw_norms[i] > 0.0 else 0.0
        shared_mat[i][i] = len(raw_maps[i])

    pairs: List[PairOverlap] = []
    mismatch_warnings: List[str] = []

    if resolved_mode == "offline_file_keys":
        mismatch_warnings.append(
            "OFFLINE FILE-KEY ESTIMATE (no MODEL attached): same-weight aliases remapped by ComfyUI's U-Net key map "
            "(e.g. unet.conv_in vs diffusion_model.input_blocks.0.0) are not resolved without connecting MODEL."
        )

    slice_overlap_msg = _check_overlapping_slices(all_descs)
    if slice_overlap_msg:
        mismatch_warnings.append(f"SLICE OVERLAP WARNING: {slice_overlap_msg}.")

    for i in range(n):
        if intra_dups_per_adapter[i]:
            for tid, src_keys in sorted(intra_dups_per_adapter[i].items()):
                mismatch_warnings.append(
                    f"DUPLICATE TARGET WITHIN ADAPTER: [{i}] {names[i]} has multiple intra-file keys "
                    f"({', '.join(src_keys)}) resolving to {tid!r}; stock ComfyUI load_lora retains only "
                    f"one patch per target per file rather than summing them."
                )
        if states[i].unsupported_patch_keys:
            sample = ", ".join(states[i].unsupported_patch_keys[:3])
            mismatch_warnings.append(
                f"UNSUPPORTED PATCHES: [{i}] {names[i]} has {len(states[i].unsupported_patch_keys)} DoRA/non-LoRA "
                f"patch key(s) ({sample}); norms and |cos| cover pure B@A factors only."
            )
        if len(raw_maps[i]) == 0 and len(states[i].modules) > 0:
            if not include_text_encoder and all(m.is_text_encoder for m in states[i].modules):
                mismatch_warnings.append(
                    f"NO DIFFUSION MODULES: [{i}] {names[i]} only contains text-encoder modules; enable include_text_encoder=True to inspect it."
                )
            elif resolved_mode == "exact_model_targets":
                mismatch_warnings.append(
                    f"UNRESOLVED TARGETS: [{i}] {names[i]} matched 0 target keys on the connected model ({unresolved_counts[i]} unresolved)."
                )

    for i in range(n):
        for j in range(i + 1, n):
            common = set(raw_maps[i].keys()) & set(raw_maps[j].keys())
            inner_raw = 0.0
            band_inner: Dict[str, float] = {"down": 0.0, "mid": 0.0, "up": 0.0, "other": 0.0}
            matched = 0
            shape_bad = 0
            for tid in common:
                val, bad = _list_inner_product(raw_maps[i][tid], raw_maps[j][tid], dtype=dt)
                shape_bad += bad
                if bad == 0:
                    matched += 1
                inner_raw += val
                band = raw_maps[i][tid][0][3]
                band_inner[band if band in band_inner else "other"] += val

            denom = raw_norms[i] * raw_norms[j]
            sc = max(-1.0, min(1.0, inner_raw / denom)) if denom > 0.0 else 0.0
            ac = abs(sc)
            signed_cos[i][j] = signed_cos[j][i] = sc
            abs_cos[i][j] = abs_cos[j][i] = ac
            shared_mat[i][j] = shared_mat[j][i] = matched

            band_abs: Dict[str, float] = {}
            for bname in ("down", "mid", "up", "other"):
                bd = math.sqrt(max(0.0, band_energies[i][bname] * band_energies[j][bname]))
                if bd > 0.0:
                    band_abs[bname] = abs(max(-1.0, min(1.0, band_inner[bname] / bd)))

            po = PairOverlap(
                index_a=i,
                index_b=j,
                name_a=names[i],
                name_b=names[j],
                signed_cos=sc,
                abs_cos=ac,
                shared_modules=matched,
                shape_mismatches=shape_bad,
                band_abs_cos=band_abs,
            )
            pairs.append(po)
            if matched == 0:
                mismatch_warnings.append(
                    f"ARCHITECTURE MISMATCH: [{i}] {names[i]} and [{j}] {names[j]} share 0 compatible target modules."
                )
            elif shape_bad > 0:
                mismatch_warnings.append(
                    f"SHAPE MISMATCH: [{i}] {names[i]} and [{j}] {names[j]} skipped {shape_bad} module pairs with differing tensor shapes."
                )

    total_stacked_norm = compute_stack_frobenius_norm(eff_maps, dtype=dt)
    sum_eff_norms = float(sum(eff_norms))

    gram = np.array(signed_cos, dtype=np.float64)
    eigvals = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    e_sum = float(np.sum(eigvals))
    e_sq = float(np.sum(eigvals * eigvals))
    pr = (e_sum * e_sum / e_sq) if e_sq > 0.0 else 0.0

    collision_pairs = sorted(
        [p for p in pairs if p.abs_cos >= collision_threshold],
        key=lambda p: (-p.abs_cos, p.index_a, p.index_b),
    )

    collision_warnings: List[str] = []
    for p in collision_pairs:
        kind = "NEAR-DUPLICATE / SAME-FAMILY" if p.abs_cos >= 0.85 else "HIGH-OVERLAP COLLISION"
        band_note = ""
        if p.band_abs_cos:
            top_b = max(p.band_abs_cos.items(), key=lambda kv: kv[1])
            band_note = f", peak band {top_b[0]}={top_b[1]:.3f}"
        collision_warnings.append(
            f"{kind} (|cos|={p.abs_cos:.4f}, cos={p.signed_cos:+.4f}, shared={p.shared_modules}{band_note}): "
            f"[{p.index_a}] {p.name_a} <-> [{p.index_b}] {p.name_b}. "
            f"Consider dropping one adapter or using greedy low-overlap selection; if merging accelerators (e.g. TCD+LCM), "
            f"a single accelerator was cleaner in SDXL testing (see docs/LORA_EXPLAINER.md)."
        )

    norm_warnings: List[str] = []
    positive_norms = [v for v in eff_norms if v > 0.0]
    if len(positive_norms) >= 2:
        med = float(np.median(np.array(positive_norms, dtype=np.float64)))
        sum_sq_e = sum(v * v for v in positive_norms)
        for i, en in enumerate(eff_norms):
            if en <= 0.0:
                continue
            ratio = en / med if med > 0.0 else 0.0
            share = (en * en / sum_sq_e) if sum_sq_e > 0.0 else 0.0
            if ratio >= norm_dominance_ratio or (len(positive_norms) >= 3 and share >= 0.65):
                norm_warnings.append(
                    f"NORM DOMINANCE: [{i}] {names[i]} effective ||dW||_F={en:.3f} is {ratio:.2f}x the stack median "
                    f"({med:.3f}; {100.0 * share:.1f}% of sum-of-squares energy). Lower its strength or enable a fixed total norm cap."
                )

    all_warnings = collision_warnings + norm_warnings + mismatch_warnings

    lines = [
        f"Atlas LoRA Manifold Inspector ({n} LoRAs, {precision.upper()}, mode={resolved_mode})",
        f"Participation ratio PR={pr:.2f}/{n} | Stacked ||sum dW||_F={total_stacked_norm:.4f} (sum of norms={sum_eff_norms:.4f})",
        "",
        "Adapters:",
    ]
    for i in range(n):
        lines.append(
            f"  [{i}] {names[i]}: strength_model={sm_list[i]:.3f}, strength_clip={sc_list[i]:.3f}, "
            f"raw ||dW||_F={raw_norms[i]:.4f}, eff ||dW||_F={eff_norms[i]:.4f}, "
            f"targets={len(raw_maps[i])}, scaling={states[i].scaling_source}"
        )
    lines.append("")
    lines.append("Pairwise |cos| matrix:")
    header = "      " + " ".join(f"[{j:>4d}]" for j in range(n))
    lines.append(header)
    for i in range(n):
        row = f"[{i:>3d}] " + " ".join(f"{abs_cos[i][j]:6.3f}" for j in range(n))
        lines.append(row)
    lines.append("")
    if all_warnings:
        lines.append(f"Warnings ({len(all_warnings)}):")
        for w in all_warnings:
            lines.append(f"  - {w}")
    else:
        lines.append(
            f"Warnings (0): no pairwise collisions >= {collision_threshold:.2f} and no norm dominance >= {norm_dominance_ratio:.1f}x median."
        )

    payload = {
        "target_resolution_mode": resolved_mode,
        "names": names,
        "strengths_model": sm_list,
        "strengths_clip": sc_list,
        "raw_norms": [round(x, 6) for x in raw_norms],
        "effective_norms": [round(x, 6) for x in eff_norms],
        "total_stacked_norm": round(total_stacked_norm, 6),
        "sum_effective_norms": round(sum_eff_norms, 6),
        "participation_ratio": round(pr, 6),
        "collision_threshold": collision_threshold,
        "norm_dominance_ratio": norm_dominance_ratio,
        "signed_cos_matrix": [[round(v, 6) for v in row] for row in signed_cos],
        "abs_cos_matrix": [[round(v, 6) for v in row] for row in abs_cos],
        "shared_modules_matrix": shared_mat,
        "has_collision": len(collision_pairs) > 0,
        "has_norm_dominance": len(norm_warnings) > 0,
        "warnings": all_warnings,
    }

    return ManifoldInspectionReport(
        names=names,
        strengths_model=sm_list,
        strengths_clip=sc_list,
        raw_norms=raw_norms,
        effective_norms=eff_norms,
        total_stacked_norm=total_stacked_norm,
        sum_effective_norms=sum_eff_norms,
        participation_ratio=pr,
        signed_cos_matrix=signed_cos,
        abs_cos_matrix=abs_cos,
        shared_modules_matrix=shared_mat,
        pairs=pairs,
        collision_pairs=collision_pairs,
        norm_dominance_warnings=norm_warnings,
        mismatch_warnings=mismatch_warnings,
        all_warnings=all_warnings,
        has_collision=len(collision_pairs) > 0,
        has_norm_dominance=len(norm_warnings) > 0,
        target_resolution_mode=resolved_mode,
        report_text="\n".join(lines),
        overlap_json=json.dumps(payload, indent=2, sort_keys=True),
    )


def select_low_overlap_subset(
    abs_cos_matrix: Sequence[Sequence[float]],
    max_active: int,
    *,
    mode: str = "greedy_low_overlap",
    collision_threshold: float = 0.25,
    anchor_first: bool = False,
) -> List[int]:
    """Select a deterministic subset of LoRA indices using pairwise |cos| overlap."""
    n = len(abs_cos_matrix)
    if n == 0:
        return []
    m = mode.strip().lower()
    if m == "keep_all":
        return list(range(n))
    if m == "drop_collisions":
        kept: List[int] = []
        for i in range(n):
            if not kept or max(abs_cos_matrix[i][j] for j in kept) < collision_threshold:
                kept.append(i)
                if max_active > 0 and len(kept) >= max_active:
                    break
        return kept
    if m != "greedy_low_overlap":
        raise ValueError(f"Unknown selection_mode {mode!r}")

    k = n if max_active <= 0 else min(max_active, n)
    if k >= n:
        return list(range(n))

    if anchor_first:
        selected = [0]
    else:
        first = min(
            range(n),
            key=lambda i: (
                sum(abs_cos_matrix[i][j] for j in range(n) if j != i),
                max((abs_cos_matrix[i][j] for j in range(n) if j != i), default=0.0),
                i,
            ),
        )
        selected = [first]

    remaining = [i for i in range(n) if i != selected[0]]
    while len(selected) < k and remaining:
        nxt = min(
            remaining,
            key=lambda u: (
                sum(abs_cos_matrix[u][v] for v in selected),
                max(abs_cos_matrix[u][v] for v in selected),
                u,
            ),
        )
        selected.append(nxt)
        remaining.remove(nxt)
    return selected


def deterministic_disjoint_channel_masks(
    target_key: str,
    out_dim: int,
    num_adapters: int,
    seed: int,
) -> List[torch.Tensor]:
    """Partition `0..out_dim-1` deterministically into `num_adapters` disjoint boolean masks."""
    if num_adapters <= 1:
        return [torch.ones((out_dim,), dtype=torch.bool)]
    digest = hashlib.sha256(f"atlas_static_omc_v1:{int(seed)}:{target_key}".encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    rng = np.random.default_rng(rng_seed)
    perm = rng.permutation(out_dim)
    masks: List[torch.Tensor] = []
    for idx in range(num_adapters):
        m = np.zeros((out_dim,), dtype=np.bool_)
        m[perm[idx::num_adapters]] = True
        masks.append(torch.from_numpy(m))
    return masks


@dataclass
class StackEntrySpec:
    """One LoRA entry entering `AtlasLoRAManifoldStacker`."""

    state: LoRAState
    strength_model: float = 1.0
    strength_clip: float = 1.0
    band_down: float = 1.0
    band_mid: float = 1.0
    band_up: float = 1.0


@dataclass
class PreparedPatch:
    """One transformed low-rank adapter ready for `comfy.sd.load_lora_for_models`."""

    name: str
    original_index: int
    state_dict: Dict[str, torch.Tensor]
    strength_model: float
    strength_clip: float
    band_multipliers: Dict[str, float]
    effective_norm: float
    kept_modules: int


@dataclass
class StackPlanResult:
    """Complete deterministic output of `prepare_manifold_stack`."""

    patches: List[PreparedPatch]
    selected_indices: List[int]
    dropped_indices: List[int]
    total_norm_before_cap: float
    total_norm_after_cap: float
    norm_scale_factor: float
    band_module_counts: Dict[str, int]
    omc_masked_modules: int
    omc_max_branch_inner: float
    target_resolution_mode: str
    warnings: List[str]
    report_text: str


def _audit_stock_comfy_patch_kinds(
    state: LoRAState,
    orig_idx: int,
    model_key_map: Optional[Mapping[str, Any]],
) -> None:
    """When stock ComfyUI is installed, certify every loaded model patch is a pure LoRAAdapter.

    Catches any post-conversion or non-LoRA patch kind (`diff`, `set`, `LoHa`, `LoKr`,
    `OFT`, `BOFT`, `GLoRA`, DoRA magnitude rescaling, `reshape_weight`, etc.) before
    exact-mode guarantees are claimed.
    """
    if model_key_map is None:
        return
    try:
        import comfy.lora  # type: ignore[import-not-found]
        import comfy.lora_convert  # type: ignore[import-not-found]
    except ImportError:
        return
    sd = build_comfy_state_dict(state.modules, state.passthrough_tensors)
    sd_conv = comfy.lora_convert.convert_lora(sd)
    patch_dict = comfy.lora.load_lora(sd_conv, dict(model_key_map), log_missing=False)
    for target, patch in patch_dict.items():
        cls_name = type(patch).__name__
        if cls_name != "LoRAAdapter":
            raise ValueError(
                f"Unsupported stock ComfyUI patch kind {cls_name!r} on target {target!r} "
                f"from [{orig_idx}] {state.name}: exact modes certify pure LoRA B@A patches only."
            )
        weights = getattr(patch, "weights", None)
        if not isinstance(weights, tuple) or len(weights) < 6:
            raise ValueError(
                f"Unexpected LoRAAdapter weights structure on target {target!r} from [{orig_idx}] {state.name}."
            )
        if weights[4] is not None:
            raise ValueError(
                f"DoRA magnitude scaling on target {target!r} from [{orig_idx}] {state.name} "
                f"cannot be certified under exact modes."
            )
        if weights[5] is not None:
            raise ValueError(
                f"Weight reshape_weight patch on target {target!r} from [{orig_idx}] {state.name} "
                f"cannot be certified under exact modes."
            )


def _resolve_band_multipliers(
    entries: Sequence[StackEntrySpec],
    selected_indices: Sequence[int],
    preset: str,
) -> Dict[int, Dict[str, float]]:
    p = preset.strip().lower()
    out: Dict[int, Dict[str, float]] = {}
    for pos, orig_idx in enumerate(selected_indices):
        e = entries[orig_idx]
        if p == "off":
            out[orig_idx] = {"down": 1.0, "mid": 1.0, "up": 1.0}
        elif p == "custom_per_entry":
            out[orig_idx] = {"down": float(e.band_down), "mid": float(e.band_mid), "up": float(e.band_up)}
        elif p == "split_first_two_down_mid_vs_up":
            if pos == 0:
                out[orig_idx] = {"down": 1.0, "mid": 1.0, "up": 0.0}
            elif pos == 1:
                out[orig_idx] = {"down": 0.0, "mid": 0.0, "up": 1.0}
            else:
                out[orig_idx] = {"down": float(e.band_down), "mid": float(e.band_mid), "up": float(e.band_up)}
        elif p == "split_first_two_up_vs_down_mid":
            if pos == 0:
                out[orig_idx] = {"down": 0.0, "mid": 0.0, "up": 1.0}
            elif pos == 1:
                out[orig_idx] = {"down": 1.0, "mid": 1.0, "up": 0.0}
            else:
                out[orig_idx] = {"down": float(e.band_down), "mid": float(e.band_mid), "up": float(e.band_up)}
        else:
            raise ValueError(f"Unknown band_routing_preset {preset!r}")
    return out


def prepare_manifold_stack(
    entries: Sequence[StackEntrySpec],
    *,
    selection_mode: str = "keep_all",
    max_active_loras: int = 0,
    collision_threshold: float = 0.25,
    anchor_first_lora: bool = False,
    band_routing_preset: str = "off",
    band_preserve_norm: bool = False,
    static_omc_mode: str = "off",
    omc_seed: int = 103951,
    max_total_norm: float = 0.0,
    model_key_map: Optional[Mapping[str, Any]] = None,
    clip_key_map: Optional[Mapping[str, Any]] = None,
    model_target_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
    require_resolved_targets: bool = False,
    precision: str = "fp64",
) -> StackPlanResult:
    """Apply selection, band routing, static disjoint OMC, and exact total norm cap.

    When `model_key_map` is provided (always true for stock ComfyUI ModelPatcher
    calls), resolves all same-weight aliases and slices against actual model
    parameters. Exact modes (`max_total_norm > 0`, `static_omc_mode != 'off'`,
    `band_preserve_norm=True`) fail closed on adapters carrying DoRA scales or
    non-LoRA weight patches (`.diff`, `.w_norm`, `.set_weight`, LoHa/LoKr) or
    overlapping partial slices, while plain stacking keeps them compatible.
    """
    if not entries:
        raise ValueError("AtlasLoRAManifoldStacker requires at least 1 LoRA entry")
    omc_m = static_omc_mode.strip().lower()
    if omc_m not in ("off", "disjoint_unscaled", "disjoint_preserve_norm"):
        raise ValueError(f"Unknown static_omc_mode {static_omc_mode!r}")
    if max_total_norm < 0.0 or not math.isfinite(max_total_norm):
        raise ValueError(f"max_total_norm must be finite and >= 0, got {max_total_norm}")
    dt = _precision_dtype(precision)

    exact_mode = (max_total_norm > 0.0) or (omc_m != "off") or bool(band_preserve_norm)
    resolved_mode = "exact_model_targets" if model_key_map is not None else "offline_file_keys"
    if exact_mode and require_resolved_targets and model_key_map is None:
        raise ValueError(
            "Exact norm cap, static OMC, and band_preserve_norm require a ComfyUI MODEL key map "
            "to resolve same-target parameter aliases."
        )

    warnings: List[str] = []
    n = len(entries)
    if n >= 2:
        insp = inspect_lora_manifold(
            [e.state for e in entries],
            [e.strength_model for e in entries],
            strengths_clip=[e.strength_clip for e in entries],
            collision_threshold=collision_threshold,
            model_key_map=model_key_map,
            clip_key_map=clip_key_map,
            precision=precision,
        )
        selected_indices = select_low_overlap_subset(
            insp.abs_cos_matrix,
            max_active_loras,
            mode=selection_mode,
            collision_threshold=collision_threshold,
            anchor_first=anchor_first_lora,
        )
        warnings.extend(insp.mismatch_warnings)
        sel_set = set(selected_indices)
        for p in insp.collision_pairs:
            if p.index_a in sel_set and p.index_b in sel_set:
                warnings.append(
                    f"ACTIVE COLLISION (|cos|={p.abs_cos:.4f}): [{p.index_a}] {p.name_a} <-> [{p.index_b}] {p.name_b}"
                )
    else:
        selected_indices = [0]

    # Fail closed in exact modes on DoRA / .diff / .w_norm / .set_weight / LoHa / LoKr patches.
    for orig_idx in selected_indices:
        st = entries[orig_idx].state
        if st.unsupported_patch_keys:
            sample = ", ".join(st.unsupported_patch_keys[:5])
            more = f" (+{len(st.unsupported_patch_keys) - 5} more)" if len(st.unsupported_patch_keys) > 5 else ""
            if exact_mode:
                raise ValueError(
                    f"Unsupported patch type(s) in [{orig_idx}] {st.name} ({sample}{more}): "
                    f"exact norm capping, static disjoint OMC, and band_preserve_norm cannot certify "
                    f"DoRA magnitude rescaling or non-LoRA weight patches (.diff/.w_norm/.set_weight). "
                    f"Disable exact modes (max_total_norm=0, static_omc_mode='off', band_preserve_norm=False) "
                    f"for plain compatible stacking."
                )
            warnings.append(
                f"PASSTHROUGH FORWARDED: [{orig_idx}] {st.name} carries {len(st.unsupported_patch_keys)} "
                f"DoRA/non-LoRA patch key(s) ({sample}); forwarded unmodified in plain mode (excluded from B@A norm)."
            )
        if exact_mode:
            _audit_stock_comfy_patch_kinds(st, orig_idx, model_key_map)

    dropped_indices = [i for i in range(n) if i not in set(selected_indices)]
    band_mults = _resolve_band_multipliers(entries, selected_indices, band_routing_preset)

    # Track per-module resolved target IDs and descriptors for exact model-space math.
    band_counts: Dict[str, int] = {"down": 0, "mid": 0, "up": 0, "text_encoder": 0, "other": 0}
    transformed_modules: Dict[int, List[Tuple[LoRAModule, Optional[str], Optional[Tuple[str, Optional[Tuple[int, int, int]]]], bool]]] = {}
    all_model_descs: List[Tuple[str, Optional[Tuple[int, int, int]]]] = []
    total_unresolved = 0

    for orig_idx in selected_indices:
        spec = entries[orig_idx]
        bm = band_mults[orig_idx]
        pre_band_sq = 0.0
        post_band_sq = 0.0
        kept_mods: List[Tuple[LoRAModule, Optional[str], Optional[Tuple[str, Optional[Tuple[int, int, int]]]], bool]] = []
        intra_target_sources: Dict[str, List[str]] = {}

        for mod in spec.state.modules:
            tid, desc, is_clip = _resolve_module_target(mod, model_key_map, clip_key_map)
            if tid is None or desc is None:
                total_unresolved += 1
                if not exact_mode:
                    # Preserve unresolved modules only in plain mode; ComfyUI ignores them cleanly.
                    kept_mods.append((mod, None, None, mod.is_text_encoder))
                continue

            intra_target_sources.setdefault(tid, []).append(mod.base_key)
            band = classify_layer_band(desc[0] if model_key_map is not None else mod.base_key)
            band_counts[band] = band_counts.get(band, 0) + 1
            mult = bm[band] if (not is_clip and band in ("down", "mid", "up")) else 1.0
            if not is_clip:
                all_model_descs.append(desc)
                # Always contract exact certification factors (including LoCon/Tucker mid) in FP64
                # regardless of the optional `precision` setting.
                b2, a2, s = module_effective_factors(mod, dtype=torch.float64)
                if exact_mode and model_target_shapes is not None and desc[0] in model_target_shapes:
                    w_shape = list(model_target_shapes[desc[0]])
                    if desc[1] is not None:
                        sl_dim, _, sl_len = desc[1]
                        if 0 <= sl_dim < len(w_shape):
                            w_shape[sl_dim] = int(sl_len)
                    exp_out = int(w_shape[0]) if w_shape else 1
                    exp_in = int(math.prod(w_shape[1:])) if len(w_shape) >= 2 else 1
                    got_out, got_in = int(b2.shape[0]), int(a2.shape[1])
                    if (got_out, got_in) != (exp_out, exp_in):
                        raise ValueError(
                            f"Incompatible unfolded LoRA geometry ({got_out}, {got_in}) for target {tid!r} "
                            f"with actual weight shape {tuple(w_shape)} (expected unfolded ({exp_out}, {exp_in})) "
                            f"in [{orig_idx}] {spec.state.name}: stock ComfyUI reshapes the update to the target "
                            f"weight; exact norm capping and static OMC require matching unfolded geometry."
                        )
                e_m = lowrank_frobenius_inner(b2, a2, s, b2, a2, s, dtype=torch.float64)
                pre_band_sq += e_m
                post_band_sq += (mult * mult) * e_m
            if mult == 0.0:
                continue
            up_new = mod.up.detach().clone()
            if mult != 1.0:
                up_new = up_new.to(torch.float32) * float(mult)
            cloned = LoRAModule(
                base_key=mod.base_key,
                canonical_key=mod.canonical_key,
                convention=mod.convention,
                down=mod.down.detach().clone(),
                up=up_new,
                alpha=mod.alpha,
                mid=mod.mid.detach().clone() if mod.mid is not None else None,
                dora_scale=mod.dora_scale.detach().clone() if mod.dora_scale is not None else None,
                dora_key=mod.dora_key,
                conv_kernel_shape=mod.conv_kernel_shape,
                is_text_encoder=is_clip,
            )
            kept_mods.append((cloned, tid, desc, is_clip))

        # Stock comfy.lora.load_lora retains only one patch per resolved target per file
        # (overwriting earlier intra-file aliases in key_map order) rather than summing them.
        dup_targets = {tid: ks for tid, ks in intra_target_sources.items() if len(ks) > 1}
        if dup_targets:
            first_tid, first_ks = sorted(dup_targets.items())[0]
            msg = (
                f"DUPLICATE TARGET WITHIN ADAPTER: [{orig_idx}] {spec.state.name} has multiple intra-file keys "
                f"({', '.join(first_ks)}) resolving to {first_tid!r}; stock ComfyUI load_lora retains only "
                f"one patch per target per file rather than summing them."
            )
            if exact_mode:
                raise ValueError(
                    f"Ambiguous intra-file duplicate target in [{orig_idx}] {spec.state.name}: "
                    f"keys ({', '.join(first_ks)}) both resolve to {first_tid!r}. Stock ComfyUI load_lora "
                    f"keeps one patch per target per file instead of summing intra-file aliases; exact modes "
                    f"refuse ambiguous single-file aliases. Remove duplicate keys or disable exact modes."
                )
            if msg not in warnings:
                warnings.append(msg)

        if band_preserve_norm:
            if pre_band_sq > 1e-24 and post_band_sq <= 1e-24:
                raise ValueError(
                    f"band_preserve_norm cannot preserve non-zero norm for [{orig_idx}] {spec.state.name}: "
                    f"selected band multipliers zeroed all diffusion energy."
                )
            if pre_band_sq > 0.0 and post_band_sq > 0.0:
                gain = math.sqrt(pre_band_sq / post_band_sq)
                if abs(gain - 1.0) > 1e-9:
                    for m_item, _, _, is_clip in kept_mods:
                        if not is_clip:
                            m_item.up = m_item.up.to(torch.float32) * float(gain)
        transformed_modules[orig_idx] = kept_mods

    if exact_mode:
        slice_err = _check_overlapping_slices(all_model_descs)
        if slice_err:
            raise ValueError(f"Exact mode cannot guarantee norm/orthogonality with overlapping slices: {slice_err}")

    if total_unresolved > 0:
        warnings.append(
            f"UNRESOLVED MODULES: {total_unresolved} LoRA module(s) did not match the connected model key map and were excluded from model-space norms."
        )

    if band_routing_preset.strip().lower() != "off" and (
        band_counts["down"] + band_counts["mid"] + band_counts["up"] == 0
    ):
        warnings.append(
            "BAND ROUTING NO-OP: 0 U-Net down/mid/up modules matched (checkpoint appears to be DiT/non-U-Net); all modules kept at 1.0."
        )

    def _build_fmaps(
        mod_dict: Mapping[int, Sequence[Tuple[LoRAModule, Optional[str], Optional[Tuple[str, Optional[Tuple[int, int, int]]]], bool]]],
    ) -> List[Dict[str, List[FactorEntry]]]:
        fmaps: List[Dict[str, List[FactorEntry]]] = []
        for idx in selected_indices:
            st_m = entries[idx].strength_model
            fm: Dict[str, List[FactorEntry]] = {}
            for m_item, tid, desc, is_clip in mod_dict[idx]:
                if is_clip or tid is None:
                    continue
                # Always construct cap/certification factors (including Tucker mid contractions)
                # in FP64 from the module tensors, independent of the optional `precision` setting.
                b2, a2, s = module_effective_factors(m_item, dtype=torch.float64)
                ubound = module_uncancelled_operand_bound(m_item) * abs(st_m)
                band = classify_layer_band(desc[0] if (desc is not None and model_key_map is not None) else m_item.base_key)
                fm.setdefault(tid, []).append((b2, a2, s * st_m, band, False, ubound))
            fmaps.append(fm)
        return fmaps

    pre_omc_norm, _ = compute_stack_frobenius_norm_with_audit(
        _build_fmaps(transformed_modules),
        reject_unresolved_cancellation=exact_mode,
        reject_shape_mismatch=exact_mode,
    )

    # Step 2: Optional deterministic static disjoint output-channel masks (static OMC) grouped by resolved target ID.
    omc_masked_modules = 0
    omc_max_branch_inner = 0.0
    if omc_m != "off" and len(selected_indices) >= 2:
        # Group by resolved model target_id, then by adapter index (so even two aliases from the same adapter share one owner bucket).
        by_target: Dict[str, Dict[int, List[LoRAModule]]] = {}
        for orig_idx in selected_indices:
            for m_item, tid, _, is_clip in transformed_modules[orig_idx]:
                if is_clip or tid is None:
                    continue
                by_target.setdefault(tid, {}).setdefault(orig_idx, []).append(m_item)

        for tid, owner_map in sorted(by_target.items()):
            owner_indices = sorted(owner_map.keys())
            if len(owner_indices) < 2:
                continue
            unfolded_shapes = set()
            for mods in owner_map.values():
                for m in mods:
                    b_chk, a_chk, _ = module_effective_factors(m, dtype=torch.float64)
                    unfolded_shapes.add((int(b_chk.shape[0]), int(a_chk.shape[1])))
            if len(unfolded_shapes) != 1:
                raise ValueError(
                    f"Static OMC encountered incompatible unfolded shapes {sorted(unfolded_shapes)} on target {tid!r}"
                )
            out_dim = next(iter(unfolded_shapes))[0]
            masks = deterministic_disjoint_channel_masks(tid, out_dim, len(owner_indices), omc_seed)
            omc_masked_modules += 1
            for owner_idx, mask_1d in zip(owner_indices, masks):
                for m_item in owner_map[owner_idx]:
                    view_shape = [out_dim] + [1] * (m_item.up.ndim - 1)
                    m_item.up = m_item.up.to(torch.float32) * mask_1d.reshape(view_shape).to(
                        device=m_item.up.device, dtype=torch.float32
                    )

            # Verify exact zero cross-owner Frobenius inner product in FP64.
            owner_entries: Dict[int, List[FactorEntry]] = {}
            for owner_idx in owner_indices:
                st_m = entries[owner_idx].strength_model
                el: List[FactorEntry] = []
                for m_item in owner_map[owner_idx]:
                    b2, a2, s = module_effective_factors(m_item, dtype=torch.float64)
                    ubound = module_uncancelled_operand_bound(m_item) * abs(st_m)
                    el.append((b2, a2, s * st_m, "other", False, ubound))
                owner_entries[owner_idx] = el
            for a_pos in range(len(owner_indices)):
                for b_pos in range(a_pos + 1, len(owner_indices)):
                    ip_val, _ = _list_inner_product(
                        owner_entries[owner_indices[a_pos]],
                        owner_entries[owner_indices[b_pos]],
                        dtype=torch.float64,
                    )
                    if abs(ip_val) > omc_max_branch_inner:
                        omc_max_branch_inner = abs(ip_val)

        if omc_m == "disjoint_preserve_norm":
            post_omc_norm, _ = compute_stack_frobenius_norm_with_audit(
                _build_fmaps(transformed_modules),
                reject_unresolved_cancellation=exact_mode,
                reject_shape_mismatch=exact_mode,
            )
            if pre_omc_norm <= 1e-12:
                # Exact pre-mask cancellation: zero masked updates so realized norm matches pre_omc_norm (0.0).
                if post_omc_norm > 0.0:
                    for orig_idx in selected_indices:
                        for m_item, _, _, is_clip in transformed_modules[orig_idx]:
                            if not is_clip:
                                m_item.up = torch.zeros_like(m_item.up)
                    warnings.append(
                        "STATIC OMC NORM PRESERVATION: pre-mask stacked norm is 0.0 (exact opposing cancellation); "
                        "zeroed masked updates so realized norm matches 0.0."
                    )
            elif post_omc_norm <= 1e-12:
                raise ValueError(
                    "disjoint_preserve_norm failed: static OMC masks zeroed all non-zero energy "
                    "(cannot rescale 0.0 back to positive pre-mask norm)."
                )
            else:
                omc_gain = pre_omc_norm / post_omc_norm
                if not math.isfinite(omc_gain):
                    raise ValueError(f"Non-finite static OMC norm gain: {omc_gain}")
                for orig_idx in selected_indices:
                    for m_item, _, _, is_clip in transformed_modules[orig_idx]:
                        if not is_clip:
                            m_item.up = m_item.up.to(torch.float32) * float(omc_gain)

    # Step 3: Exact FP64 additive diffusion total Frobenius norm cap (stable QR accumulation).
    final_fmaps = _build_fmaps(transformed_modules)
    total_norm_before_cap, cancel_warnings = compute_stack_frobenius_norm_with_audit(
        final_fmaps,
        reject_unresolved_cancellation=exact_mode,
        reject_shape_mismatch=exact_mode,
    )
    for cw in cancel_warnings:
        if cw not in warnings:
            warnings.append(cw)
    norm_scale_factor = 1.0
    if max_total_norm > 0.0 and total_norm_before_cap > max_total_norm:
        norm_scale_factor = float(max_total_norm) / float(total_norm_before_cap)
    total_norm_after_cap = total_norm_before_cap * norm_scale_factor

    patches: List[PreparedPatch] = []
    for pos, orig_idx in enumerate(selected_indices):
        spec = entries[orig_idx]
        eff_model_strength = float(spec.strength_model) * norm_scale_factor
        eff_clip_strength = float(spec.strength_clip)
        mod_list = [m_item for m_item, _, _, _ in transformed_modules[orig_idx]]
        pass_tensors = {} if exact_mode else spec.state.passthrough_tensors
        sd = build_comfy_state_dict(mod_list, pass_tensors)
        ind_norm = compute_stack_frobenius_norm([final_fmaps[pos]], dtype=dt) * norm_scale_factor
        patches.append(
            PreparedPatch(
                name=spec.state.name,
                original_index=orig_idx,
                state_dict=sd,
                strength_model=eff_model_strength,
                strength_clip=eff_clip_strength,
                band_multipliers=dict(band_mults[orig_idx]),
                effective_norm=ind_norm,
                kept_modules=len(mod_list),
            )
        )

    lines = [
        f"Atlas LoRA Manifold Stacker ({len(selected_indices)}/{n} active, targets={resolved_mode}, "
        f"selection={selection_mode}, band={band_routing_preset}, static_omc={static_omc_mode})",
        f"Computed FP64 additive diffusion ||sum dW||_F (CLIP independent): "
        f"before_cap={total_norm_before_cap:.4f} -> after_cap={total_norm_after_cap:.4f} "
        f"(scale={norm_scale_factor:.4f}; lower-precision backend patching e.g. FP16 can drift on large cancelling updates)",
        f"Layer bands scanned: down={band_counts['down']} mid={band_counts['mid']} up={band_counts['up']} te={band_counts['text_encoder']} other={band_counts['other']}",
    ]
    if omc_m != "off":
        lines.append(
            f"Static disjoint OMC (seed={omc_seed}): masked {omc_masked_modules} shared target(s), max |<dW_i, dW_j>|={omc_max_branch_inner:.2e}"
        )
    for p_item in patches:
        bm = p_item.band_multipliers
        lines.append(
            f"  + [{p_item.original_index}] {p_item.name}: strength_model={p_item.strength_model:.4f}, "
            f"strength_clip={p_item.strength_clip:.3f}, ||dW||_F={p_item.effective_norm:.4f}, "
            f"bands=({bm['down']:.2f}/{bm['mid']:.2f}/{bm['up']:.2f}), modules={p_item.kept_modules}"
        )
    if dropped_indices:
        dropped_names = ", ".join(f"[{i}] {entries[i].state.name}" for i in dropped_indices)
        lines.append(f"Dropped by selection ({len(dropped_indices)}): {dropped_names}")
    if warnings:
        lines.append(f"Warnings ({len(warnings)}):")
        for w in warnings:
            lines.append(f"  - {w}")

    return StackPlanResult(
        patches=patches,
        selected_indices=selected_indices,
        dropped_indices=dropped_indices,
        total_norm_before_cap=total_norm_before_cap,
        total_norm_after_cap=total_norm_after_cap,
        norm_scale_factor=norm_scale_factor,
        band_module_counts=band_counts,
        omc_masked_modules=omc_masked_modules,
        omc_max_branch_inner=omc_max_branch_inner,
        target_resolution_mode=resolved_mode,
        warnings=warnings,
        report_text="\n".join(lines),
    )
