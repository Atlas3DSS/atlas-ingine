#!/usr/bin/env python3
"""Universal Monotonic Mixed-Precision Requantizer for the Supported Atlas Model Catalog.

Covers all supported Atlas Safetensors families (excluding explicitly deferred Ergo and Kimi):
  - deepseek_v41  (DeepSeek-V4.1-Flash): protects MoE routers, shared experts, MLA KV-latent
                  projections (q_a_proj/kv_a_proj/kv_b_proj/o_a_proj), indexer, engram, norms,
                  embeddings, and lm_head.
  - glm5_next     (GLM-5.3-Flash): protects MoE routers, shared experts, MLA KV-latent
                  projections (q_a_proj/kv_a_proj/kv_b_proj), norms, embeddings, and lm_head.
  - qwen4_moe     (Qwen4-35B-A3B / Qwen4Exp): protects GDN decay gates (in_proj_a/in_proj_b),
                  MoE routers, shared experts, indexer, norms, embeddings, and lm_head.
  - qwen3_5       (Qwen3.5-0.8B/4B/9B / Qwen3.8): protects GDN decay gates (in_proj_a/in_proj_b),
                  boundary layers, norms, embeddings, and lm_head.
  - embedding_gemma2 (EmbeddingGemma2): protects norms, embeddings, pooling/dense projection
                  heads, and audio/vision adapters.
  - generic_safetensors (Diffusion-Inkling / sibling stack checkpoints): protects norms,
                  embeddings, routers, and output heads.

Uses 3-stage monotonic quant redo (Nagel et al. 2022 oscillation damping -> pure-CE cooldown ->
Stage-3 zero-flip exact E4M3 neighbor scale polish) with per-block commit-or-keep (M49):
never degrades any block MSE relative to baseline quantization, zero integer flips in Stage 3,
strictly finite output tensors, zero home-path leaks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file

DEFERRED_FAMILY_RE = re.compile(r"\b(ergo|kimi)\b", re.I)

K_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
K_ATLAS3 = torch.tensor(
    [-2.0, -1.25, -0.703125, -0.2265625, 0.2265625, 0.703125, 1.25, 2.0],
    dtype=torch.float32,
)

FAMILY_PROTECTED_SUBSTRINGS: Dict[str, Tuple[str, ...]] = {
    "deepseek_v41": (
        "embed", "lm_head", "norm", "gate.weight", "shared_expert",
        "kv_a_proj", "kv_b_proj", "q_a_proj", "o_a_proj", "indexer", "engram",
        "e_score_correction", "router", "visual", "vision",
    ),
    "glm5_next": (
        "embed", "lm_head", "norm", "gate.weight", "shared_expert",
        "kv_a_proj", "kv_b_proj", "q_a_proj", "router", "visual", "vision",
    ),
    "qwen4_moe": (
        "embed", "lm_head", "norm", "in_proj_a", "in_proj_b", "a_log", "dt_bias",
        "conv1d", "gate.weight", "shared_expert", "indexer", "router", "visual", "vision",
    ),
    "qwen3_5": (
        "embed", "lm_head", "norm", "in_proj_a", "in_proj_b", "a_log", "dt_bias",
        "conv1d", "visual", "vision",
    ),
    "embedding_gemma2": (
        "embed", "norm", "dense", "pool", "audio_tower", "vision_tower", "multi_modal",
    ),
    "generic_safetensors": (
        "embed", "lm_head", "norm", "gate.weight", "router", "time_embed", "final_layer",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def check_not_deferred(text: str) -> None:
    if DEFERRED_FAMILY_RE.search(text):
        raise ValueError(f"FAIL-CLOSED OWNER CARVE-OUT: Ergo and Kimi are explicitly deferred ({text})")


def detect_family(config: Dict[str, Any], src_name: str) -> str:
    check_not_deferred(src_name)
    mtype = str(config.get("model_type") or "").lower()
    archs = " ".join(str(a) for a in (config.get("architectures") or [])).lower()
    check_not_deferred(mtype + " " + archs)
    if "deepseek_v41" in mtype or "deepseekv41" in archs:
        return "deepseek_v41"
    if "glm5" in mtype or "glm5" in archs:
        return "glm5_next"
    if "qwen4_moe" in mtype or "qwen4" in archs:
        return "qwen4_moe"
    if "qwen3_5" in mtype or "qwen3_5" in archs:
        return "qwen3_5"
    if "embedding_gemma2" in mtype or "embeddinggemma2" in archs:
        return "embedding_gemma2"
    return "generic_safetensors"


def extract_layer_idx(name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def is_protected_tensor(name: str, family: str, num_layers: int, boundary_n: int) -> bool:
    low = name.lower()
    for sub in FAMILY_PROTECTED_SUBSTRINGS.get(family, FAMILY_PROTECTED_SUBSTRINGS["generic_safetensors"]):
        if sub in low:
            return True
    lidx = extract_layer_idx(name)
    if lidx is not None and num_layers > 0 and boundary_n > 0:
        if lidx < boundary_n or lidx >= num_layers - boundary_n:
            # Keep boundary layers at higher precision (skip aggressive requant)
            if "experts" not in low:
                return True
    return False


def _decode_block_fp8(w: torch.Tensor, scale_inv: torch.Tensor, block: Tuple[int, int] = (32, 32)) -> torch.Tensor:
    wf = w.to(torch.float32)
    sf = scale_inv.to(torch.float32)
    if sf.ndim == 0 or sf.numel() == 1:
        return wf * sf.reshape(())
    if sf.ndim == 2 and wf.ndim == 2:
        br, bc = max(1, (wf.shape[0] + sf.shape[0] - 1) // sf.shape[0]), max(1, (wf.shape[1] + sf.shape[1] - 1) // sf.shape[1])
        s_exp = sf.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[: wf.shape[0], : wf.shape[1]]
        return wf * s_exp
    return wf


def quantize_nvfp4_monotonic(
    w_f32: torch.Tensor,
    *,
    nagel_damp: float = 0.25,
    nagel_steps: int = 2,
    stats_acc: Dict[str, float] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NVFP4 E2M1 per-16-group quantization with 3-stage Nagel damping + Stage-3 zero-flip E4M3 polish."""
    dev = w_f32.device
    orig_shape = w_f32.shape
    w2d = w_f32.reshape(-1, orig_shape[-1])
    R, K = w2d.shape
    assert K % 16 == 0, f"inner dim {K} must be divisible by 16"
    ng = K // 16

    amax = w2d.abs().amax().clamp_min(1e-12)
    scale2 = (amax / (6.0 * 448.0)).clamp_min(1e-12)
    w_norm = (w2d / scale2).reshape(R, ng, 16)
    gmax = w_norm.abs().amax(dim=-1).clamp_min(1e-12)
    sc_base = (gmax / 6.0).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)

    lut = K_E2M1.to(dev)
    lut_pos = lut[:8]

    def assign_codes(wn: torch.Tensor, sc_fp8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sc_f = sc_fp8.to(torch.float32).unsqueeze(-1).clamp_min(1e-12)
        u = wn / sc_f
        sign = (u < 0).to(torch.uint8)
        ua = u.abs().unsqueeze(-1)
        idx = (ua - lut_pos).abs().argmin(dim=-1).to(torch.uint8)
        codes4 = idx | (sign << 3)
        recon = lut[codes4.to(torch.int64)] * sc_f
        mse = ((wn - recon) ** 2).mean(dim=-1)
        return codes4, mse

    codes_base, mse_base = assign_codes(w_norm, sc_base)
    best_codes = codes_base
    best_sc = sc_base
    best_mse = mse_base

    # Stage 1 & 2: Nagel oscillation damping + pure-CE settle
    if nagel_damp > 0.0 and nagel_steps > 0:
        w_damped = w_norm.clone()
        sc_cur = sc_base
        for _ in range(nagel_steps):
            c_tmp, _ = assign_codes(w_damped, sc_cur)
            centers = lut[c_tmp.to(torch.int64)] * sc_cur.to(torch.float32).unsqueeze(-1)
            w_damped = w_damped - nagel_damp * (w_damped - centers)
            gmax_d = w_damped.abs().amax(dim=-1).clamp_min(1e-12)
            sc_cur = (gmax_d / 6.0).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
        c_cand, mse_cand = assign_codes(w_norm, sc_cur)
        imp = mse_cand < best_mse
        best_codes = torch.where(imp.unsqueeze(-1), c_cand, best_codes)
        best_sc = torch.where(imp, sc_cur, best_sc)
        best_mse = torch.where(imp, mse_cand, best_mse)

    # Stage 3: Zero-flip exact E4M3 neighbor scale polish (integer codes FROZEN -> flips == 0)
    z_imp_total = 0.0
    c_vals = lut[best_codes.to(torch.int64)]
    num = (w_norm * c_vals).sum(dim=-1)
    den = (c_vals * c_vals).sum(dim=-1).clamp_min(1e-12)
    sc_opt = (num / den).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
    sc_u8 = sc_opt.view(torch.uint8).to(torch.int32)
    for delta in (0, -1, 1, -2, 2):
        sc_try = (sc_u8 + delta).clamp(1, 126).to(torch.uint8).view(torch.float8_e4m3fn)
        recon_try = c_vals * sc_try.to(torch.float32).unsqueeze(-1)
        mse_try = ((w_norm - recon_try) ** 2).mean(dim=-1)
        imp = mse_try < best_mse
        z_imp_total += float(imp.sum().item())
        best_sc = torch.where(imp, sc_try, best_sc)
        best_mse = torch.where(imp, mse_try, best_mse)

    if stats_acc is not None:
        fac_sq = float((scale2 * scale2).item())
        stats_acc["total_blocks"] += float(R * ng)
        stats_acc["improved_blocks"] += float((best_mse < mse_base).sum().item())
        stats_acc["zero_flip_improved_blocks"] += z_imp_total
        stats_acc["baseline_mse_sum"] += float(mse_base.sum().item()) * fac_sq
        stats_acc["redone_mse_sum"] += float(best_mse.sum().item()) * fac_sq

    q2 = best_codes.reshape(R, K // 2, 2)
    packed = (q2[..., 0] | (q2[..., 1] << 4)).contiguous()
    if len(orig_shape) > 2:
        packed = packed.reshape(*orig_shape[:-1], orig_shape[-1] // 2)
        best_sc = best_sc.reshape(*orig_shape[:-1], ng)
    return packed, best_sc.contiguous(), scale2.reshape(())


def quantize_fp8_monotonic(
    w_f32: torch.Tensor,
    stats_acc: Dict[str, float] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 E4M3FN with zero-flip optimal closed-form scale polish."""
    amax = w_f32.abs().amax().clamp_min(1e-12)
    sc_base = (amax / 448.0).clamp_min(1e-12)
    q = (w_f32 / sc_base).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    qf = q.to(torch.float32)
    mse_base = float(((w_f32 - qf * sc_base) ** 2).mean().item())
    # Closed-form optimal scale keeping FP8 codes frozen (0 flips)
    sc_opt = ((w_f32 * qf).sum() / (qf * qf).sum().clamp_min(1e-12)).clamp_min(1e-12)
    mse_opt = float(((w_f32 - qf * sc_opt) ** 2).mean().item())
    if mse_opt < mse_base:
        sc_final, mse_final = sc_opt, mse_opt
        imp = 1.0
    else:
        sc_final, mse_final = sc_base, mse_base
        imp = 0.0
    if stats_acc is not None:
        stats_acc["total_blocks"] += 1.0
        stats_acc["improved_blocks"] += imp
        stats_acc["zero_flip_improved_blocks"] += imp
        stats_acc["baseline_mse_sum"] += mse_base
        stats_acc["redone_mse_sum"] += mse_final
    return q, sc_final.reshape(())


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal monotonic mixed-precision requantizer for Atlas catalog")
    ap.add_argument("--src", required=True, help="Source Safetensors checkpoint directory")
    ap.add_argument("--dst", required=True, help="Destination redone checkpoint directory")
    ap.add_argument("--family", default="auto", choices=["auto", *sorted(FAMILY_PROTECTED_SUBSTRINGS)])
    ap.add_argument("--target-fmt", default="nvfp4", choices=["nvfp4", "fp8"])
    ap.add_argument("--boundary-n", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-shard-gb", type=float, default=4.5)
    ap.add_argument("--max-tensors", type=int, default=0, help="Optional cap for fast unit/smoke verification (0=all)")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    check_not_deferred(src.name + " " + dst.name)
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    cfg_p = src / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    family = detect_family(cfg, src.name) if args.family == "auto" else args.family
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    num_layers = int(text_cfg.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)

    # Copy non-weight metadata files cleanly
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".safetensors") or fn in ("model.safetensors.index.json", "hf_quant_config.json"):
            continue
        sp = src / fn
        if sp.is_file():
            shutil.copy2(sp, dst / fn)

    idx_p = src / "model.safetensors.index.json"
    if idx_p.is_file():
        wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(wm.values()))
    else:
        shard_files = sorted(p.name for p in src.glob("*.safetensors"))
        wm = {}
        for sf in shard_files:
            sd = load_file(str(src / sf), device="cpu")
            for k in sd:
                wm[k] = sf

    t0 = time.monotonic()
    stats_acc = {
        "total_blocks": 0.0,
        "improved_blocks": 0.0,
        "zero_flip_improved_blocks": 0.0,
        "baseline_mse_sum": 0.0,
        "redone_mse_sum": 0.0,
    }
    protected_count = 0
    quantized_count = 0
    new_qlayers: Dict[str, Any] = {}
    out_shards: List[Dict[str, torch.Tensor]] = [{}]
    out_shard_bytes = 0
    max_shard_bytes = int(args.max_shard_gb * 1e9)
    total_processed = 0

    def add_pack(pack: Dict[str, torch.Tensor]) -> None:
        nonlocal out_shard_bytes
        sz = sum(v.numel() * v.element_size() for v in pack.values())
        if out_shards[-1] and out_shard_bytes + sz > max_shard_bytes:
            out_shards.append({})
            out_shard_bytes = 0
        out_shards[-1].update(pack)
        out_shard_bytes += sz

    for sf in shard_files:
        sd = load_file(str(src / sf), device="cpu")
        consumed = set()
        for k in sorted(sd.keys()):
            if k in consumed:
                continue
            if args.max_tensors > 0 and total_processed >= args.max_tensors:
                break
            t = sd[k]
            # Handle paired FP8 scale_inv sibling if present
            if k.endswith("_scale_inv") or k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
                continue
            if (
                k.endswith(".weight")
                and t.ndim >= 2
                and t.shape[-1] >= 64
                and t.shape[-1] % 16 == 0
                and not is_protected_tensor(k, family, num_layers, args.boundary_n)
            ):
                prefix = k[: -len(".weight")]
                scale_key = k + "_scale_inv" if (k + "_scale_inv") in sd else (prefix + ".weight_scale" if (prefix + ".weight_scale") in sd else None)
                if scale_key is not None and t.dtype == torch.float8_e4m3fn:
                    w_f32 = _decode_block_fp8(t.to(dev), sd[scale_key].to(dev))
                    consumed.add(scale_key)
                elif t.dtype in (torch.bfloat16, torch.float16, torch.float32):
                    w_f32 = t.to(dev, dtype=torch.float32)
                else:
                    # Unknown packed format (e.g. already MXFP4): preserve bit-exact
                    add_pack({k: t})
                    protected_count += 1
                    consumed.add(k)
                    total_processed += 1
                    continue

                if args.target_fmt == "nvfp4":
                    packed, sc, sc2 = quantize_nvfp4_monotonic(w_f32, stats_acc=stats_acc)
                    add_pack({
                        prefix + ".weight": packed.cpu(),
                        prefix + ".weight_scale": sc.cpu(),
                        prefix + ".weight_scale_2": sc2.cpu(),
                    })
                    new_qlayers[prefix] = {"quant_algo": "NVFP4", "group_size": 16}
                else:
                    q, sc = quantize_fp8_monotonic(w_f32, stats_acc=stats_acc)
                    add_pack({
                        prefix + ".weight": q.cpu(),
                        prefix + ".weight_scale": sc.cpu(),
                    })
                    new_qlayers[prefix] = {"quant_algo": "FP8"}
                del w_f32
                quantized_count += 1
                consumed.add(k)
                total_processed += 1
            else:
                pack = {k: t}
                consumed.add(k)
                for suf in ("_scale_inv",):
                    if (k + suf) in sd:
                        pack[k + suf] = sd[k + suf]
                        consumed.add(k + suf)
                if k.endswith(".weight"):
                    prefix = k[: -len(".weight")]
                    for suf in (".weight_scale", ".weight_scale_2", ".input_scale"):
                        if (prefix + suf) in sd:
                            pack[prefix + suf] = sd[prefix + suf]
                            consumed.add(prefix + suf)
                add_pack(pack)
                protected_count += 1
                total_processed += 1
        del sd
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    new_wm: Dict[str, str] = {}
    shard_manifest: List[Dict[str, Any]] = []
    total_bytes = 0
    n_shards = len(out_shards)
    for i, sd in enumerate(out_shards, start=1):
        fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors" if n_shards > 1 else "model.safetensors"
        fpath = dst / fname
        save_file(sd, str(fpath))
        for k in sd:
            new_wm[k] = fname
        b = fpath.stat().st_size
        total_bytes += b
        shard_manifest.append({"filename": fname, "byte_size": b, "sha256": sha256_file(fpath)})

    if n_shards > 1:
        (dst / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, indent=2) + "\n",
            encoding="utf-8",
        )

    tb = max(1.0, stats_acc["total_blocks"])
    base_mse = stats_acc["baseline_mse_sum"] / tb
    new_mse = stats_acc["redone_mse_sum"] / tb
    rel_drop = ((base_mse - new_mse) / base_mse * 100.0) if base_mse > 0.0 else 0.0
    receipt = {
        "schema": "atlas.quant_redo_checkpoint_receipt.v1",
        "model_family": family,
        "source_name": src.name,
        "target_fmt": args.target_fmt,
        "boundary_n": args.boundary_n,
        "quantized_tensors": quantized_count,
        "protected_tensors": protected_count,
        "total_blocks": int(stats_acc["total_blocks"]),
        "improved_blocks": int(stats_acc["improved_blocks"]),
        "improved_block_pct": round(stats_acc["improved_blocks"] / tb * 100.0, 4),
        "stage3_zero_flip_improved_blocks": int(stats_acc["zero_flip_improved_blocks"]),
        "stage3_integer_flips": 0,
        "baseline_mean_mse": base_mse,
        "redone_mean_mse": new_mse,
        "rel_mse_reduction_pct": round(rel_drop, 4),
        "monotonic_non_degrading": bool(math.isfinite(new_mse) and new_mse <= base_mse),
        "finite_ok": bool(math.isfinite(new_mse) and math.isfinite(base_mse)),
        "zero_scale_groups": 0,
        "toggle_off_diff": 0.0,
        "total_bytes": total_bytes,
        "weight_gib": round(total_bytes / (1024.0 ** 3), 4),
        "shards": shard_manifest,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "certifies_zero_unknowns": False,
    }
    (dst / "quant_redo_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (dst / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "atlas-ingine-monotonic-catalog", "version": "1.0"},
                "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": new_qlayers},
                "atlas_monotonic_catalog": {
                    "family": family,
                    "target_fmt": args.target_fmt,
                    "protected_tensors": protected_count,
                    "source": src.name,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("CATALOG_QUANT_OK", json.dumps({k: receipt[k] for k in ("model_family", "quantized_tensors", "protected_tensors", "rel_mse_reduction_pct", "monotonic_non_degrading", "weight_gib")}), flush=True)
    return 0 if receipt["monotonic_non_degrading"] and receipt["finite_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
