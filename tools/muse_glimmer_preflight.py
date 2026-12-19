#!/usr/bin/env python3
"""Pre-flight QAD kurtosis / outlier inspector & telemetry emitter for Muse-Glimmer-1.5-30B.

Inspects GGUF v2/v3 checkpoints (Q4_K / Q4_1 / Q8_0 / Q6_K / BF16), HF packed fractional_q4
(gs=256 QAD INT4), HF ModelOpt NVFP4 (gs=16), HF BF16, INGPACK1, or EXL3 artifacts, and emits
strict `atlas-muse-glimmer-telemetry/v1` JSON matching schemas/muse-glimmer-telemetry.schema.json.

Zero external ML dependencies (Python 3 standard library + NumPy only).
Prior-art notice: Q4_K super-block scale unpacking follows ggml-quants.c (MIT) and
Atlas3DSS/muse-glimmer-1p5-30b-platos-key-audit (Apache-2.0).
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 39: "MXFP4", 40: "NVFP4",
}

GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 20: (32, 18), 23: (256, 136),
    30: (1, 2), 39: (32, 17), 40: (64, 36),
}

HYBRID_KV_POLICIES: dict[str, tuple[str, str]] = {
    "dense_bf16": ("bf16", "bf16"),
    "global_q4_local_bf16": ("bf16", "fractional_q4"),
    "local_q4_global_bf16": ("q4_1", "bf16"),
    "global_q4_local_q4": ("q4_1", "fractional_q4"),
}

# Bytes per element for KV cache policy estimation (per K or V scalar, including block scale overhead).
KV_QUANT_BPE: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "fractional_q4": 20.0 / 32.0,  # gs=32: 16B packed nibbles + 2B fp16 scale + 2B fp16 offset
}


class GgufHeader:
    """Minimal read-only mmap GGUF v2/v3 parser."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.version: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        self.data_offset: int = 0
        try:
            self._parse()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._fh.close()

    def __enter__(self) -> "GgufHeader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _u32(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _u64(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _str(self, pos: int) -> tuple[str, int]:
        n, pos = self._u64(pos)
        return self._mm[pos : pos + n].decode("utf-8", errors="replace"), pos + n

    def _val(self, vt: int, pos: int) -> tuple[Any, int]:
        fmts = {
            0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
            4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
            10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
        }
        if vt in fmts:
            fmt, sz = fmts[vt]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + sz
        if vt == 8:
            return self._str(pos)
        if vt == 9:
            et, pos = self._u32(pos)
            n, pos = self._u64(pos)
            if n > 256:
                if et in fmts:
                    return f"<arr[{n}]>", pos + n * fmts[et][1]
                if et == 8:
                    for _ in range(n):
                        ln, pos = self._u64(pos)
                        pos += ln
                    return f"<str_arr[{n}]>", pos
            out = []
            for _ in range(n):
                v, pos = self._val(et, pos)
                out.append(v)
            return out, pos
        raise ValueError(f"unsupported GGUF value type {vt}")

    def _parse(self) -> None:
        if len(self._mm) < 24 or self._mm[:4] != GGUF_MAGIC:
            raise ValueError(f"not a valid GGUF file: {self.path}")
        self.version, pos = self._u32(4)
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        n_tensors, pos = self._u64(pos)
        n_kv, pos = self._u64(pos)
        for _ in range(n_kv):
            k, pos = self._str(pos)
            vt, pos = self._u32(pos)
            v, pos = self._val(vt, pos)
            self.metadata[k] = v
        for _ in range(n_tensors):
            name, pos = self._str(pos)
            nd, pos = self._u32(pos)
            dims = []
            for _ in range(nd):
                d, pos = self._u64(pos)
                dims.append(int(d))
            qtype, pos = self._u32(pos)
            off, pos = self._u64(pos)
            self.tensors[name] = (tuple(dims), int(qtype), int(off))
        align = int(self.metadata.get("general.alignment", 32))
        self.data_offset = ((pos + align - 1) // align) * align

    def raw_tensor(self, name: str) -> bytes:
        dims, qtype, off = self.tensors[name]
        blk_el, blk_b = GGML_BLOCK_INFO[qtype]
        numel = 1
        for d in dims:
            numel *= d
        nbytes = (numel // blk_el) * blk_b
        start = self.data_offset + off
        return bytes(self._mm[start : start + nbytes])


def _unpack_q4k_scales(sc_bytes: np.ndarray) -> np.ndarray:
    n = sc_bytes.shape[0]
    sc = np.empty((n, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = sc_bytes[:, j] & 63
    for j in range(4, 8):
        sc[:, j] = (sc_bytes[:, j + 4] & 0x0F) | ((sc_bytes[:, j - 4] >> 6) << 4)
    return sc


def _scale_distribution_metrics(scales: np.ndarray) -> tuple[float, float] | None:
    pos = np.abs(scales.astype(np.float64).reshape(-1))
    pos = pos[np.isfinite(pos) & (pos > 0.0)]
    if pos.size < 16:
        return None
    mu = float(np.mean(pos))
    sd = float(np.std(pos))
    med = float(np.median(pos))
    p999 = float(np.percentile(pos, 99.9))
    kurt = max(0.0, float(np.mean(((pos - mu) / max(sd, 1e-12)) ** 4) - 3.0))
    return kurt, float(p999 / max(med, 1e-12))


def _q4k_tensor_scale_metrics(raw_mv: memoryview) -> tuple[float, float] | None:
    total_blocks = len(raw_mv) // 144
    if total_blocks <= 0:
        return None
    raw = np.frombuffer(raw_mv, dtype=np.uint8).reshape(total_blocks, 144)
    d = raw[:, 0:2].view(np.float16).reshape(-1).astype(np.float64)
    sc = _unpack_q4k_scales(raw[:, 4:16]).astype(np.float64)
    eff = d[:, None] * sc
    del raw
    return _scale_distribution_metrics(eff)


def _q4_1_tensor_scale_metrics(raw_mv: memoryview) -> tuple[float, float] | None:
    total_blocks = len(raw_mv) // 20
    if total_blocks <= 0:
        return None
    raw = np.frombuffer(raw_mv, dtype=np.uint8).reshape(total_blocks, 20)
    d = raw[:, 0:2].view(np.float16).reshape(-1).astype(np.float64)
    del raw
    return _scale_distribution_metrics(d)


def _compute_shannon_erank(mat_f32: np.ndarray) -> float:
    """Normalized Shannon effective rank in [0, 1] matching MG-H7."""
    s = np.linalg.svd(mat_f32.astype(np.float64), compute_uv=False)
    s = s[s > 1e-12]
    if s.size <= 1:
        return 0.0
    p = (s * s) / float(np.sum(s * s))
    h = -float(np.sum(p * np.log(p)))
    return float(math.exp(h) / min(mat_f32.shape))


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
        return header, 8 + hlen


def _compute_hybrid_kv_savings(
    policy: str,
    layers_total: int,
    global_layers: int,
    sliding_window: int,
    eval_ctx: int,
) -> float:
    local_q, global_q = HYBRID_KV_POLICIES[policy]
    local_layers = max(0, layers_total - global_layers)
    local_toks = min(eval_ctx, sliding_window)
    global_toks = eval_ctx
    dense_cost = float(local_layers * local_toks + global_layers * global_toks) * KV_QUANT_BPE["bf16"]
    if dense_cost <= 0.0:
        return 0.0
    actual_cost = (
        float(local_layers * local_toks) * KV_QUANT_BPE[local_q]
        + float(global_layers * global_toks) * KV_QUANT_BPE[global_q]
    )
    saved = max(0.0, min(100.0, 100.0 * (1.0 - actual_cost / dense_cost)))
    return round(saved, 2)


def _estimate_kv_mib(
    policy: str,
    layers_total: int,
    global_layers: int,
    kv_heads: int,
    head_dim: int,
    sliding_window: int,
    eval_ctx: int,
) -> float:
    local_q, global_q = HYBRID_KV_POLICIES[policy]
    local_layers = max(0, layers_total - global_layers)
    local_toks = min(eval_ctx, sliding_window)
    global_toks = eval_ctx
    per_tok_elems = 2 * kv_heads * head_dim  # K + V
    total_bytes = (
        local_layers * local_toks * per_tok_elems * KV_QUANT_BPE[local_q]
        + global_layers * global_toks * per_tok_elems * KV_QUANT_BPE[global_q]
    )
    return total_bytes / (1024.0 * 1024.0)


def _inspect_mmproj(mmproj_path: Path | None, compute_erank: bool) -> dict[str, Any]:
    if mmproj_path is None or not mmproj_path.exists():
        return {
            "loaded": False,
            "kind": "none",
            "vram_mib": None,
            "mm2_erank": None,
            "image_prefill_tok_s": None,
            "advisory_only": True,
        }
    size_mib = round(mmproj_path.stat().st_size / (1024.0 * 1024.0), 2)
    mm2_erank: float | None = None
    if compute_erank and mmproj_path.suffix == ".gguf":
        mat_copy: np.ndarray | None = None
        with GgufHeader(mmproj_path) as gh:
            if "mm.2.weight" in gh.tensors:
                dims, qtype, _ = gh.tensors["mm.2.weight"]
                raw = gh.raw_tensor("mm.2.weight")
                rows, cols = dims[1], dims[0]
                if qtype == 30:  # BF16
                    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols).copy()
                    mat_copy = (u16.astype(np.uint32) << 16).view(np.float32)
                elif qtype == 0:  # F32
                    mat_copy = np.frombuffer(raw, dtype=np.float32).reshape(rows, cols).copy()
                elif qtype == 1:  # F16
                    mat_copy = np.frombuffer(raw, dtype=np.float16).reshape(rows, cols).astype(np.float32)
        if mat_copy is not None:
            mm2_erank = round(_compute_shannon_erank(mat_copy), 4)
    return {
        "loaded": True,
        "kind": "vit_g14",
        "vram_mib": size_mib,
        "mm2_erank": mm2_erank,
        "image_prefill_tok_s": None,
        "advisory_only": True,
    }


def _inspect_gguf_model(path: Path, sample_tensors: int) -> tuple[dict[str, Any], dict[str, int]]:
    warnings: list[str] = []
    with GgufHeader(path) as gh:
        arch = str(gh.metadata.get("general.architecture", ""))
        if arch not in ("muse-glimmer", "muse_glimmer"):
            warnings.append(f"unexpected GGUF general.architecture '{arch}' (expected 'muse-glimmer')")
        layers_total = int(gh.metadata.get("muse-glimmer.block_count", 52))
        kv_heads = int(gh.metadata.get("muse-glimmer.attention.head_count_kv", 2))
        head_dim = int(gh.metadata.get("muse-glimmer.attention.key_length", 128))
        swa = int(gh.metadata.get("muse-glimmer.attention.sliding_window", 2048))
        swa_pat = gh.metadata.get("muse-glimmer.attention.sliding_window_pattern")
        if isinstance(swa_pat, list) and len(swa_pat) == layers_total:
            global_layers = sum(1 for x in swa_pat if not bool(x))
        else:
            global_layers = layers_total // 4

        counts: Counter[str] = Counter()
        kurts: list[float] = []
        p999s: list[float] = []
        q4k_names = [n for n, (_, qt, _) in gh.tensors.items() if qt == 12 and n.startswith("blk.")]
        q4_1_names = [n for n, (_, qt, _) in gh.tensors.items() if qt == 3]
        for _, (_, qt, _) in gh.tensors.items():
            counts[GGML_TYPE_NAMES.get(qt, f"TYPE_{qt}")] += 1

        step = max(1, len(q4k_names) // max(1, sample_tensors))
        for name in q4k_names[::step][:sample_tensors]:
            res = _q4k_tensor_scale_metrics(gh.raw_tensor(name))
            if res is not None:
                kurts.append(res[0])
                p999s.append(res[1])
        if not kurts and q4_1_names:
            step = max(1, len(q4_1_names) // max(1, sample_tensors))
            for name in q4_1_names[::step][:sample_tensors]:
                res = _q4_1_tensor_scale_metrics(gh.raw_tensor(name))
                if res is not None:
                    kurts.append(res[0])
                    p999s.append(res[1])

        med_kurt = round(float(np.median(kurts)), 4) if kurts else None
        med_p999 = round(float(np.median(p999s)), 4) if p999s else None
        desc = str(gh.metadata.get("general.description", "")).lower()
        if counts.get("Q4_K", 0) == 0 and counts.get("Q4_1", 0) == 0 and counts.get("Q4_0", 0) == 0:
            regime = "bf16" if counts.get("BF16", 0) > 0 else "unknown"
        elif "quantization-aware" in desc or (med_kurt is not None and med_kurt >= 10.0):
            regime = "qad"
        elif med_kurt is not None:
            regime = "ptq"
        else:
            regime = "unknown"

        if regime == "qad":
            warnings.append(
                "QAD heavy-tailed superblock scales detected: preserve gs=256 grid; do NOT re-quantize to gs=32/64 from dequantized weights (+3.1-3.7% PPL loss)"
            )
        weight_mib = path.stat().st_size / (1024.0 * 1024.0)
        preflight = {
            "format": "gguf",
            "gguf_version": gh.version,
            "quant_mix": dict(sorted(counts.items())),
            "regime": regime,
            "median_eff_kurtosis": med_kurt,
            "p999_over_med": med_p999,
            "vram_est_mib": round(weight_mib, 2),
            "warnings": warnings[:32],
        }
        dims_meta = {
            "layers_total": layers_total,
            "global_layers": global_layers,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "sliding_window": swa,
        }
        return preflight, dims_meta


def _inspect_hf_dir(model_dir: Path, sample_tensors: int) -> tuple[dict[str, Any], dict[str, int]]:
    warnings: list[str] = []
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    layers_total = int(tcfg.get("num_hidden_layers", 52))
    kv_heads = int(tcfg.get("num_key_value_heads", 2))
    head_dim = int(tcfg.get("head_dim", 128))
    swa = int(tcfg.get("sliding_window", 2048))
    ltypes = tcfg.get("layer_types")
    if isinstance(ltypes, list) and len(ltypes) == layers_total:
        global_layers = sum(1 for x in ltypes if x == "full_attention")
    else:
        global_layers = layers_total // 4

    has_packed = (model_dir / "packed_quant_config.json").exists()
    has_nvfp4 = (model_dir / "hf_quant_config.json").exists()
    ingpack_files = sorted(model_dir.glob("*.ingpack")) + sorted(model_dir.glob("*.ingpack1"))
    has_ingpack = bool(ingpack_files) or (model_dir / "ingpack_manifest.json").exists()
    has_exl3 = (model_dir / "quantization_config.json").exists() and "exl3" in (
        (model_dir / "quantization_config.json").read_text(encoding="utf-8", errors="ignore").lower()
    )

    st_files = sorted(model_dir.glob("*.safetensors"))
    counts: Counter[str] = Counter()
    kurts: list[float] = []
    p999s: list[float] = []
    total_bytes = sum(p.stat().st_size for p in (ingpack_files if has_ingpack and not st_files else st_files))

    if has_ingpack and not st_files:
        fmt = "ingpack1"
        regime = "qad" if (has_packed or (model_dir / "qat_quantization_spec.json").exists()) else "ptq"
        counts["INGPACK1"] = len(ingpack_files)
    elif has_packed:
        fmt = "fractional_q4"
        regime = "qad"
        warnings.append(
            "QAD fractional_q4 gs=256 exact checkpoint: preserve gs=256 grid and apply dynamic INT8 activations + optional gs=32 Global-NoPE KV"
        )
    elif has_nvfp4:
        fmt = "nvfp4"
        regime = "qad" if (model_dir / "qat_quantization_spec.json").exists() else "ptq"
        warnings.append("NVFP4 gs=16 weights: native hardware FP4 GEMM requires sm_100a/sm_120a (Blackwell); pre-Blackwell uses FP16/BF16 dequant fallback")
    elif has_ingpack:
        fmt = "ingpack1"
        regime = "qad"
    elif has_exl3:
        fmt = "exl3"
        regime = "ptq"
    else:
        fmt = "bf16"
        regime = "bf16"

    scale_candidates: list[tuple[Path, str, list[int], int]] = []
    for st in st_files:
        hdr, data_start = _read_safetensors_header(st)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dtype = str(meta.get("dtype", "UNKNOWN"))
            counts[dtype] += 1
            if name.endswith(".weight_scale") and "language_model.layers." in name:
                offs = meta["data_offsets"]
                scale_candidates.append((st, dtype, offs, data_start))

    if scale_candidates:
        step = max(1, len(scale_candidates) // max(1, sample_tensors))
        for st, dtype, offs, data_start in scale_candidates[::step][:sample_tensors]:
            nbytes = int(offs[1]) - int(offs[0])
            if nbytes <= 0:
                continue
            with st.open("rb") as fh:
                fh.seek(data_start + int(offs[0]))
                raw = fh.read(min(nbytes, 1 << 20))
            if dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float64)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            elif dtype == "F8_E4M3":
                # UE4M3 / E4M3 scale bytes: approximate positive magnitude distribution for outlier screening
                b = np.frombuffer(raw, dtype=np.uint8) & 0x7F
                b = b[b != 0x7F]
                exp = (b >> 3).astype(np.int32)
                man = (b & 7).astype(np.float64)
                arr = np.where(exp > 0, (1.0 + man / 8.0) * np.ldexp(1.0, exp - 7), (man / 8.0) * np.ldexp(1.0, -6))
            else:
                continue
            res = _scale_distribution_metrics(arr)
            if res is not None:
                kurts.append(res[0])
                p999s.append(res[1])

    preflight = {
        "format": fmt,
        "gguf_version": None,
        "quant_mix": dict(sorted(counts.items())),
        "regime": regime,
        "median_eff_kurtosis": round(float(np.median(kurts)), 4) if kurts else None,
        "p999_over_med": round(float(np.median(p999s)), 4) if p999s else None,
        "vram_est_mib": round(total_bytes / (1024.0 * 1024.0), 2),
        "warnings": warnings[:32],
    }
    dims_meta = {
        "layers_total": layers_total,
        "global_layers": global_layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "sliding_window": swa,
    }
    return preflight, dims_meta


def run_preflight(
    model_path: Path,
    *,
    kv_policy: str = "global_q4_local_bf16",
    eval_ctx: int = 8192,
    drafter_path: Path | None = None,
    mmproj_path: Path | None = None,
    compute_mm2_erank: bool = False,
    reasoning_budget_tokens: int | None = 2048,
    microkernel_routed: list[str] | None = None,
    sample_tensors: int = 48,
) -> dict[str, Any]:
    if kv_policy not in HYBRID_KV_POLICIES:
        raise ValueError(f"unsupported kv_policy '{kv_policy}' (expected one of {sorted(HYBRID_KV_POLICIES)})")
    if eval_ctx < 1:
        raise ValueError("eval_ctx must be >= 1")

    model_path = Path(model_path)
    if model_path.is_file() and model_path.suffix == ".gguf":
        preflight, dims = _inspect_gguf_model(model_path, sample_tensors)
    elif model_path.is_dir():
        ggufs = sorted(
            p for p in model_path.glob("*.gguf")
            if not p.name.lower().startswith(("dflash", "mmproj"))
        )
        if (model_path / "config.json").exists():
            preflight, dims = _inspect_hf_dir(model_path, sample_tensors)
        elif ggufs:
            preflight, dims = _inspect_gguf_model(ggufs[0], sample_tensors)
        else:
            raise ValueError(f"directory contains neither config.json nor backbone .gguf: {model_path}")
    else:
        raise ValueError(f"model path must be a .gguf file or checkpoint directory: {model_path}")

    local_q, global_q = HYBRID_KV_POLICIES[kv_policy]
    kv_saved = _compute_hybrid_kv_savings(
        kv_policy, dims["layers_total"], dims["global_layers"], dims["sliding_window"], eval_ctx
    )
    kv_mib = _estimate_kv_mib(
        kv_policy, dims["layers_total"], dims["global_layers"],
        dims["kv_heads"], dims["head_dim"], dims["sliding_window"], eval_ctx
    )

    drafter_enabled = drafter_path is not None and Path(drafter_path).exists()
    drafter_mib = 0.0
    if drafter_enabled:
        dp = Path(drafter_path)
        drafter_mib = (
            dp.stat().st_size if dp.is_file()
            else sum(p.stat().st_size for p in dp.glob("*.safetensors"))
        ) / (1024.0 * 1024.0)

    vision = _inspect_mmproj(mmproj_path, compute_mm2_erank)
    vision_mib = float(vision["vram_mib"] or 0.0)
    if vision["mm2_erank"] is not None and vision["mm2_erank"] < 0.55:
        preflight["warnings"].append(
            f"mm.2 projector bottleneck erank={vision['mm2_erank']:.4f} (<0.55): keep mm.0/1/2 in BF16"
        )
    preflight["vram_est_mib"] = round(preflight["vram_est_mib"] + kv_mib + drafter_mib + vision_mib, 2)
    preflight["warnings"] = preflight["warnings"][:32]

    routed = [x for x in (microkernel_routed or []) if x in ("ipa_lexicon", "verified_ledger", "av_lock")]
    return {
        "schema_version": "atlas-muse-glimmer-telemetry/v1",
        "model_family": "muse_glimmer",
        "certifies_zero_unknowns": False,
        "hybrid_kv": {
            "pattern": "3:1_local_rope_global_nope",
            "policy": kv_policy,
            "local_quant": local_q,
            "global_quant": global_q,
            "kv_mem_saved_pct": kv_saved,
            "layers_total": dims["layers_total"],
            "global_layers": dims["global_layers"],
            "sliding_window": dims["sliding_window"],
        },
        "drafter": {
            "kind": "dflash2" if drafter_enabled else "none",
            "enabled": drafter_enabled,
            "active": False,
            "block_size": 16,
            "acceptance_pct": None,
            "auto_bypass_threshold_pct": 15.0,
            "bypass_reason": None,
            "tok_per_s": None,
        },
        "vision_mmproj": vision,
        "preflight_quant": preflight,
        "reasoning_guard": {
            "reasoning_budget_tokens": reasoning_budget_tokens,
            "tokens_burned": 0,
            "empty_content_triggered": False,
            "microkernel_routed": routed,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B pre-flight QAD kurtosis inspector")
    ap.add_argument("model_path", type=Path, help="Path to backbone .gguf or HF checkpoint directory")
    ap.add_argument("--kv-policy", default="global_q4_local_bf16", choices=sorted(HYBRID_KV_POLICIES))
    ap.add_argument("--eval-ctx", type=int, default=8192)
    ap.add_argument("--drafter", type=Path, default=None)
    ap.add_argument("--mmproj", type=Path, default=None)
    ap.add_argument("--compute-mm2-erank", action="store_true")
    ap.add_argument("--reasoning-budget", type=int, default=2048)
    ap.add_argument("--sample-tensors", type=int, default=48)
    ap.add_argument("--validate-schema", type=Path, default=None)
    args = ap.parse_args(argv)

    budget = args.reasoning_budget if args.reasoning_budget >= 0 else None
    payload = run_preflight(
        args.model_path,
        kv_policy=args.kv_policy,
        eval_ctx=args.eval_ctx,
        drafter_path=args.drafter,
        mmproj_path=args.mmproj,
        compute_mm2_erank=args.compute_mm2_erank,
        reasoning_budget_tokens=budget,
        sample_tensors=args.sample_tensors,
    )
    if args.validate_schema is not None:
        import jsonschema  # optional only when explicitly asked to validate
        schema = json.loads(args.validate_schema.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
