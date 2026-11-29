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
    b = b_2d.detach().to(device="cpu", dtype=dt)
    a = a_2d.detach().to(device="cpu", dtype=dt)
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

    s_sq = (s.to(torch.float64) ** 2).tolist()
    total_energy = float(sum(s_sq))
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
    return float(s1 * s2 * torch.sum(gb * ga).item())


def lowrank_squared_diff(
    b_ref: torch.Tensor,
    a_ref: torch.Tensor,
    s_ref: float,
    b_hat: torch.Tensor,
    a_hat: torch.Tensor,
    s_hat: float,
) -> float:
    """Exact `||s_ref * B_ref A_ref - s_hat * B_hat A_hat||_F^2` in FP64."""
    e_ref = lowrank_frobenius_inner(b_ref, a_ref, s_ref, b_ref, a_ref, s_ref, dtype=torch.float64)
    e_hat = lowrank_frobenius_inner(b_hat, a_hat, s_hat, b_hat, a_hat, s_hat, dtype=torch.float64)
    cross = lowrank_frobenius_inner(b_ref, a_ref, s_ref, b_hat, a_hat, s_hat, dtype=torch.float64)
    return max(0.0, e_ref + e_hat - 2.0 * cross)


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
) -> CompressionResult:
    """Run exact FP64/FP32 QR-SVD ridge extraction and write FP16 or INT4 cartridge."""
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

    # Select kept modules when keep_top_energy_pct < 100.0 (sorted by energy descending, tie-break base_key).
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

        if fmt == "fp16":
            b_q = b_f.to(torch.float16)
            a_q = a_f.to(torch.float16)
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
                dora_scale=mod.dora_scale,
                conv_kernel_shape=mod.conv_kernel_shape,
                is_text_encoder=mod.is_text_encoder,
            )
        )

    r1_pct = (100.0 * total_r1 / total_energy) if total_energy > 0.0 else 0.0
    r2_pct = (100.0 * total_r2 / total_energy) if total_energy > 0.0 else 0.0
    rank_pct = (100.0 * target_rank_energy / total_energy) if total_energy > 0.0 else 0.0
    post_quant_pct = (100.0 * max(0.0, 1.0 - total_sq_err / total_energy)) if total_energy > 0.0 else 100.0

    meta = {
        "atlas_cartridge_generator": "ComfyUI-Atlas-LoRA-Manifold",
        "source_lora_name": state.name,
        "source_lora_sha256": state.sha256,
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
        save_fp16_cartridge(out_p, exported_modules, passthrough_tensors=state.passthrough_tensors, metadata=meta)
    else:
        save_int4_cartridge(
            out_p,
            exported_modules,
            passthrough_tensors=state.passthrough_tensors,
            metadata=meta,
            group_size=group_size,
        )

    export_bytes = out_p.stat().st_size
    export_sha = sha256_file(out_p)
    ratio = (float(state.file_size_bytes) / float(export_bytes)) if export_bytes > 0 else 0.0
    src_mib = state.file_size_bytes / (1024.0 * 1024.0)
    out_mib = export_bytes / (1024.0 * 1024.0)

    lines = [
        f"Atlas LoRA Cartridge Export ({fmt.upper()}, rank-{target_rank}, {precision.upper()} QR-SVD)",
        f"Source: {state.name} ({src_mib:.3f} MiB, {len(state.modules)} modules)",
        f"Export: {out_p.name} ({out_mib:.3f} MiB, {len(exported_modules)}/{len(state.modules)} modules, {ratio:.2f}x smaller)",
        f"Energy retained: R1={r1_pct:.2f}% | R2={r2_pct:.2f}% | rank-{target_rank} pre-quant={rank_pct:.2f}% | post-{fmt.upper()}={post_quant_pct:.2f}%",
        f"Mean effective rank: {mean_eff_rank:.2f} | Direct ComfyUI LoraLoader: {'yes' if fmt == 'fp16' else 'no (use AtlasLoRAManifoldStacker to dequantize INT4)'}",
    ]
    if state.passthrough_tensors:
        lines.append(f"Passthrough non-LoRA tensors preserved: {len(state.passthrough_tensors)}")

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


def classify_layer_band(base_key: str) -> str:
    """Classify a LoRA module key into `down`, `mid`, `up`, `text_encoder`, or `other`."""
    low = base_key.lower()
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
    strengths: List[float]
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
    report_text: str
    overlap_json: str


def _factor_map_for_state(
    state: LoRAState,
    *,
    strength: float = 1.0,
    include_text_encoder: bool = False,
    dtype: torch.dtype = torch.float64,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float, str]]:
    """Map `canonical_key -> (B_2d, A_2d, effective_scale, band)`."""
    out: Dict[str, Tuple[torch.Tensor, torch.Tensor, float, str]] = {}
    for mod in state.modules:
        if mod.is_text_encoder and not include_text_encoder:
            continue
        b_2d, a_2d, s = module_effective_factors(mod, dtype=dtype)
        eff_s = s * float(strength)
        band = classify_layer_band(mod.base_key)
        out[mod.canonical_key] = (b_2d, a_2d, eff_s, band)
    return out


def compute_stack_frobenius_norm(
    factor_maps: Sequence[Mapping[str, Tuple[torch.Tensor, torch.Tensor, float, str]]],
    *,
    dtype: torch.dtype = torch.float64,
) -> float:
    """Exact `||sum_i dW_i||_F` across all modules via low-rank Gram contractions."""
    by_mod: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float]]] = {}
    for fmap in factor_maps:
        for ck, (b, a, s, _) in fmap.items():
            if s != 0.0:
                by_mod.setdefault(ck, []).append((b, a, s))

    total_sq = 0.0
    for entries in by_mod.values():
        k = len(entries)
        for i in range(k):
            bi, ai, si = entries[i]
            total_sq += lowrank_frobenius_inner(bi, ai, si, bi, ai, si, dtype=dtype)
            for j in range(i + 1, k):
                bj, aj, sj = entries[j]
                if bi.shape[0] == bj.shape[0] and ai.shape[1] == aj.shape[1]:
                    total_sq += 2.0 * lowrank_frobenius_inner(bi, ai, si, bj, aj, sj, dtype=dtype)
    return math.sqrt(max(0.0, total_sq))


def inspect_lora_manifold(
    states: Sequence[LoRAState],
    strengths: Optional[Sequence[float]] = None,
    *,
    collision_threshold: float = 0.25,
    norm_dominance_ratio: float = 3.0,
    include_text_encoder: bool = False,
    precision: str = "fp64",
) -> ManifoldInspectionReport:
    """Compute exact pairwise Frobenius |cos| overlap and pre-generation collision/norm warnings."""
    n = len(states)
    if n < 2:
        raise ValueError(f"AtlasLoRAManifoldInspector requires at least 2 LoRAs, got {n}")
    dt = _precision_dtype(precision)
    if strengths is None:
        st_list = [1.0] * n
    else:
        if len(strengths) != n:
            raise ValueError(f"Length mismatch: {len(strengths)} strengths for {n} LoRAs")
        st_list = [float(x) for x in strengths]

    names = [s.name for s in states]
    raw_maps = [_factor_map_for_state(s, strength=1.0, include_text_encoder=include_text_encoder, dtype=dt) for s in states]
    eff_maps = [
        _factor_map_for_state(s, strength=st_list[i], include_text_encoder=include_text_encoder, dtype=dt)
        for i, s in enumerate(states)
    ]

    raw_norms: List[float] = []
    eff_norms: List[float] = []
    band_energies: List[Dict[str, float]] = []
    for i in range(n):
        e_raw = 0.0
        b_e: Dict[str, float] = {"down": 0.0, "mid": 0.0, "up": 0.0, "other": 0.0}
        for _, (b, a, s, band) in raw_maps[i].items():
            e_m = lowrank_frobenius_inner(b, a, s, b, a, s, dtype=dt)
            e_raw += e_m
            b_e[band if band in b_e else "other"] += e_m
        rn = math.sqrt(max(0.0, e_raw))
        raw_norms.append(rn)
        eff_norms.append(abs(st_list[i]) * rn)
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
    for i in range(n):
        if len(raw_maps[i]) == 0 and len(states[i].modules) > 0 and not include_text_encoder:
            mismatch_warnings.append(
                f"NO DIFFUSION MODULES: [{i}] {names[i]} only contains text-encoder modules; enable include_text_encoder=True to inspect it."
            )
    total_eff_sq = sum(en * en for en in eff_norms)

    for i in range(n):
        for j in range(i + 1, n):
            common = set(raw_maps[i].keys()) & set(raw_maps[j].keys())
            inner_raw = 0.0
            band_inner: Dict[str, float] = {"down": 0.0, "mid": 0.0, "up": 0.0, "other": 0.0}
            matched = 0
            shape_bad = 0
            for ck in common:
                bi, ai, si, band = raw_maps[i][ck]
                bj, aj, sj, _ = raw_maps[j][ck]
                if bi.shape[0] != bj.shape[0] or ai.shape[1] != aj.shape[1]:
                    shape_bad += 1
                    continue
                matched += 1
                val = lowrank_frobenius_inner(bi, ai, si, bj, aj, sj, dtype=dt)
                inner_raw += val
                band_inner[band if band in band_inner else "other"] += val

            denom = raw_norms[i] * raw_norms[j]
            sc = max(-1.0, min(1.0, inner_raw / denom)) if denom > 0.0 else 0.0
            ac = abs(sc)
            signed_cos[i][j] = signed_cos[j][i] = sc
            abs_cos[i][j] = abs_cos[j][i] = ac
            shared_mat[i][j] = shared_mat[j][i] = matched

            # Effective inner product includes signed strengths for exact stacked norm.
            total_eff_sq += 2.0 * st_list[i] * st_list[j] * inner_raw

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
                    f"SHAPE MISMATCH: [{i}] {names[i]} and [{j}] {names[j]} skipped {shape_bad} modules with differing tensor shapes."
                )

    total_stacked_norm = math.sqrt(max(0.0, total_eff_sq))
    sum_eff_norms = float(sum(eff_norms))

    # Participation ratio PR = (sum lambda)^2 / sum(lambda^2) of signed cosine Gram matrix.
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
        f"Atlas LoRA Manifold Inspector ({n} LoRAs, {precision.upper()} exact Frobenius Gram)",
        f"Participation ratio PR={pr:.2f}/{n} | Stacked ||sum dW||_F={total_stacked_norm:.4f} (sum of norms={sum_eff_norms:.4f})",
        "",
        "Adapters:",
    ]
    for i in range(n):
        lines.append(
            f"  [{i}] {names[i]}: strength={st_list[i]:.3f}, raw ||dW||_F={raw_norms[i]:.4f}, "
            f"eff ||dW||_F={eff_norms[i]:.4f}, modules={len(raw_maps[i])}"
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
        "names": names,
        "strengths": st_list,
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
        strengths=st_list,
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
    canonical_key: str,
    out_dim: int,
    num_adapters: int,
    seed: int,
) -> List[torch.Tensor]:
    """Partition `0..out_dim-1` deterministically into `num_adapters` disjoint boolean masks."""
    if num_adapters <= 1:
        return [torch.ones((out_dim,), dtype=torch.bool)]
    digest = hashlib.sha256(f"atlas_static_omc_v1:{int(seed)}:{canonical_key}".encode("utf-8")).digest()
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
    warnings: List[str]
    report_text: str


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
    precision: str = "fp64",
) -> StackPlanResult:
    """Apply selection, band routing, static disjoint OMC, and exact total norm cap.

    Returns ComfyUI-compatible low-rank state dicts (never dense full-weight
    materialization) plus a complete diagnostic report.
    """
    if not entries:
        raise ValueError("AtlasLoRAManifoldStacker requires at least 1 LoRA entry")
    omc_m = static_omc_mode.strip().lower()
    if omc_m not in ("off", "disjoint_unscaled", "disjoint_preserve_norm"):
        raise ValueError(f"Unknown static_omc_mode {static_omc_mode!r}")
    if max_total_norm < 0.0:
        raise ValueError(f"max_total_norm must be >= 0, got {max_total_norm}")
    dt = _precision_dtype(precision)

    warnings: List[str] = []
    n = len(entries)
    if n >= 2:
        insp = inspect_lora_manifold(
            [e.state for e in entries],
            [e.strength_model for e in entries],
            collision_threshold=collision_threshold,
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
        # Keep collision warnings relevant to surviving pairs.
        sel_set = set(selected_indices)
        for p in insp.collision_pairs:
            if p.index_a in sel_set and p.index_b in sel_set:
                warnings.append(
                    f"ACTIVE COLLISION (|cos|={p.abs_cos:.4f}): [{p.index_a}] {p.name_a} <-> [{p.index_b}] {p.name_b}"
                )
    else:
        selected_indices = [0]

    dropped_indices = [i for i in range(n) if i not in set(selected_indices)]
    band_mults = _resolve_band_multipliers(entries, selected_indices, band_routing_preset)

    # Step 1: Clone selected modules and apply U-Net down/mid/up band multipliers.
    band_counts: Dict[str, int] = {"down": 0, "mid": 0, "up": 0, "text_encoder": 0, "other": 0}
    transformed_modules: Dict[int, List[LoRAModule]] = {}
    for orig_idx in selected_indices:
        spec = entries[orig_idx]
        bm = band_mults[orig_idx]
        pre_band_sq = 0.0
        post_band_sq = 0.0
        kept_mods: List[LoRAModule] = []
        for mod in spec.state.modules:
            band = classify_layer_band(mod.base_key)
            band_counts[band] = band_counts.get(band, 0) + 1
            mult = bm[band] if band in ("down", "mid", "up") else 1.0
            if not mod.is_text_encoder:
                b2, a2, s = module_effective_factors(mod, dtype=dt)
                e_m = lowrank_frobenius_inner(b2, a2, s, b2, a2, s, dtype=dt)
                pre_band_sq += e_m
                post_band_sq += (mult * mult) * e_m
            if mult == 0.0:
                continue
            up_new = mod.up.detach().clone()
            if mult != 1.0:
                up_new = up_new.to(torch.float32) * float(mult)
            kept_mods.append(
                LoRAModule(
                    base_key=mod.base_key,
                    canonical_key=mod.canonical_key,
                    convention=mod.convention,
                    down=mod.down.detach().clone(),
                    up=up_new,
                    alpha=mod.alpha,
                    mid=mod.mid.detach().clone() if mod.mid is not None else None,
                    dora_scale=mod.dora_scale.detach().clone() if mod.dora_scale is not None else None,
                    conv_kernel_shape=mod.conv_kernel_shape,
                    is_text_encoder=mod.is_text_encoder,
                )
            )

        if band_preserve_norm and post_band_sq > 0.0 and pre_band_sq > 0.0:
            gain = math.sqrt(pre_band_sq / post_band_sq)
            if abs(gain - 1.0) > 1e-9:
                for m_item in kept_mods:
                    if not m_item.is_text_encoder:
                        m_item.up = m_item.up.to(torch.float32) * float(gain)
        transformed_modules[orig_idx] = kept_mods

    if band_routing_preset.strip().lower() != "off" and (
        band_counts["down"] + band_counts["mid"] + band_counts["up"] == 0
    ):
        warnings.append(
            "BAND ROUTING NO-OP: 0 U-Net down/mid/up modules matched (checkpoint appears to be DiT/non-U-Net); all modules kept at 1.0."
        )

    # Compute pre-OMC stacked Frobenius norm for optional disjoint_preserve_norm.
    def _build_fmaps(mod_dict: Mapping[int, Sequence[LoRAModule]]) -> List[Dict[str, Tuple[torch.Tensor, torch.Tensor, float, str]]]:
        fmaps: List[Dict[str, Tuple[torch.Tensor, torch.Tensor, float, str]]] = []
        for idx in selected_indices:
            st_m = entries[idx].strength_model
            fm: Dict[str, Tuple[torch.Tensor, torch.Tensor, float, str]] = {}
            for m_item in mod_dict[idx]:
                if m_item.is_text_encoder:
                    continue
                b2, a2, s = module_effective_factors(m_item, dtype=dt)
                fm[m_item.canonical_key] = (b2, a2, s * st_m, classify_layer_band(m_item.base_key))
            fmaps.append(fm)
        return fmaps

    pre_omc_norm = compute_stack_frobenius_norm(_build_fmaps(transformed_modules), dtype=dt)

    # Step 2: Optional deterministic static disjoint output-channel masks (static OMC).
    omc_masked_modules = 0
    omc_max_branch_inner = 0.0
    if omc_m != "off" and len(selected_indices) >= 2:
        by_canonical: Dict[str, List[Tuple[int, LoRAModule]]] = {}
        for orig_idx in selected_indices:
            for m_item in transformed_modules[orig_idx]:
                if m_item.is_text_encoder:
                    continue
                by_canonical.setdefault(m_item.canonical_key, []).append((orig_idx, m_item))

        for ck, owners in sorted(by_canonical.items()):
            if len(owners) < 2:
                continue
            out_dims = {int(m_item.up.shape[0]) for _, m_item in owners}
            if len(out_dims) != 1:
                continue
            out_dim = next(iter(out_dims))
            masks = deterministic_disjoint_channel_masks(ck, out_dim, len(owners), omc_seed)
            omc_masked_modules += 1
            for (_, m_item), mask_1d in zip(owners, masks):
                view_shape = [out_dim] + [1] * (m_item.up.ndim - 1)
                m_item.up = m_item.up * mask_1d.reshape(view_shape).to(device=m_item.up.device, dtype=m_item.up.dtype)

            # Verify exact zero branch inner product across masked owners (low-rank FP64).
            for a_pos in range(len(owners)):
                idx_a, mod_a = owners[a_pos]
                ba, aa, sa = module_effective_factors(mod_a, dtype=torch.float64)
                sa *= entries[idx_a].strength_model
                for b_pos in range(a_pos + 1, len(owners)):
                    idx_b, mod_b = owners[b_pos]
                    bb, ab, sb = module_effective_factors(mod_b, dtype=torch.float64)
                    sb *= entries[idx_b].strength_model
                    if ba.shape[0] == bb.shape[0] and aa.shape[1] == ab.shape[1]:
                        ip = abs(lowrank_frobenius_inner(ba, aa, sa, bb, ab, sb, dtype=torch.float64))
                        if ip > omc_max_branch_inner:
                            omc_max_branch_inner = ip

        if omc_m == "disjoint_preserve_norm":
            post_omc_norm = compute_stack_frobenius_norm(_build_fmaps(transformed_modules), dtype=dt)
            if post_omc_norm > 0.0 and pre_omc_norm > 0.0:
                omc_gain = pre_omc_norm / post_omc_norm
                for orig_idx in selected_indices:
                    for m_item in transformed_modules[orig_idx]:
                        if not m_item.is_text_encoder:
                            m_item.up = m_item.up.to(torch.float32) * float(omc_gain)

    # Step 3: Exact total Frobenius norm cap (before emitting ComfyUI state dicts).
    final_fmaps = _build_fmaps(transformed_modules)
    total_norm_before_cap = compute_stack_frobenius_norm(final_fmaps, dtype=dt)
    norm_scale_factor = 1.0
    if max_total_norm > 0.0 and total_norm_before_cap > max_total_norm:
        norm_scale_factor = float(max_total_norm) / float(total_norm_before_cap)
    total_norm_after_cap = total_norm_before_cap * norm_scale_factor

    patches: List[PreparedPatch] = []
    for pos, orig_idx in enumerate(selected_indices):
        spec = entries[orig_idx]
        eff_model_strength = float(spec.strength_model) * norm_scale_factor
        eff_clip_strength = float(spec.strength_clip)
        mod_list = transformed_modules[orig_idx]
        sd = build_comfy_state_dict(mod_list, spec.state.passthrough_tensors)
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
        f"Atlas LoRA Manifold Stacker ({len(selected_indices)}/{n} active, selection={selection_mode}, band={band_routing_preset}, static_omc={static_omc_mode})",
        f"Total model ||sum dW||_F: before_cap={total_norm_before_cap:.4f} -> after_cap={total_norm_after_cap:.4f} (scale={norm_scale_factor:.4f})",
        f"Layer bands scanned: down={band_counts['down']} mid={band_counts['mid']} up={band_counts['up']} te={band_counts['text_encoder']} other={band_counts['other']}",
    ]
    if omc_m != "off":
        lines.append(
            f"Static disjoint OMC (seed={omc_seed}): masked {omc_masked_modules} shared modules, max |<dW_i, dW_j>|={omc_max_branch_inner:.2e}"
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
        warnings=warnings,
        report_text="\n".join(lines),
    )
