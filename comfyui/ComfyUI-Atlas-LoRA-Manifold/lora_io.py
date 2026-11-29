# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""Standalone PyTorch + safetensors LoRA and Atlas cartridge I/O.

Supports standard ComfyUI-compatible LoRA exports (Kohya/sd-scripts, Diffusers,
PEFT with optional `adapter_config.json` sidecar and rsLoRA, LyCORIS LoCon/Tucker)
across SDXL, SD1.5, FLUX, SD3, Wan, LTX, and LLM checkpoints, plus Atlas
asymmetric group-INT4 packed cartridges (`atlas_lora_cartridge_int4_v1` and
`monkey_lace_int4_packed_v1`).

Zero atlas-ingine runtime dependencies; requires only PyTorch, NumPy, and
safetensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
import torch


INT4_FORMAT_V1 = "atlas_lora_cartridge_int4_v1"
COMPAT_INT4_FORMATS = frozenset({INT4_FORMAT_V1, "monkey_lace_int4_packed_v1"})

# Ordered (down_suffix, up_suffix, mid_suffix, dora_suffix, convention_name)
_PAIR_SPECS: Tuple[Tuple[str, str, Optional[str], str, str], ...] = (
    (".lora_down.weight", ".lora_up.weight", ".lora_mid.weight", ".dora_scale", "kohya"),
    (".lora_A.weight", ".lora_B.weight", None, ".lora_magnitude_vector", "peft"),
    (".lora_A.default.weight", ".lora_B.default.weight", None, ".lora_magnitude_vector.default.weight", "peft_default"),
    (".lora.down.weight", ".lora.up.weight", None, ".dora_scale", "diffusers_dot"),
    ("_lora.down.weight", "_lora.up.weight", None, ".dora_scale", "diffusers_underscore"),
    (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight", None, ".dora_scale", "diffusers_linear"),
    (".lora_A", ".lora_B", None, ".dora_scale", "mochi"),
)

_PEFT_CONVENTIONS = frozenset({"peft", "peft_default", "mochi"})

_TEXT_ENCODER_PREFIXES = (
    "lora_te",
    "text_encoder",
    "text_encoders",
    "clip_",
    "t5xxl",
    "te1_",
    "te2_",
)

# Non-LoRA tensor suffixes that alter model weights outside pure low-rank B@A patches.
_UNSUPPORTED_PATCH_SUFFIXES = (
    ".diff",
    ".diff_b",
    ".w_norm",
    ".b_norm",
    ".set_weight",
    ".reshape_weight",
    ".dora_scale",
    ".lora_magnitude_vector",
    ".lora_magnitude_vector.default.weight",
    ".lora_bias",
    ".hada_w1_a",
    ".hada_w1_b",
    ".hada_w2_a",
    ".hada_w2_b",
    ".hada_t1",
    ".hada_t2",
    ".lokr_w1",
    ".lokr_w2",
    ".lokr_w1_a",
    ".lokr_w1_b",
    ".lokr_w2_a",
    ".lokr_w2_b",
    ".lokr_t2",
    ".oft_blocks",
    ".rescale",
    ".a1.weight",
    ".a2.weight",
    ".b1.weight",
    ".b2.weight",
    ".config",
)


@dataclass
class LoRAModule:
    """Single low-rank adapter module extracted from a safetensors checkpoint."""

    base_key: str
    canonical_key: str
    convention: str
    down: torch.Tensor
    up: torch.Tensor
    alpha: Optional[float] = None
    mid: Optional[torch.Tensor] = None
    dora_scale: Optional[torch.Tensor] = None
    dora_key: Optional[str] = None
    conv_kernel_shape: Tuple[int, ...] = ()
    is_text_encoder: bool = False

    @property
    def rank(self) -> int:
        return int(self.down.shape[0])

    @property
    def scale(self) -> float:
        r = self.rank
        if r <= 0:
            return 0.0
        if self.alpha is None:
            return 1.0
        return float(self.alpha) / float(r)


@dataclass
class LoRAState:
    """Parsed LoRA adapter state loaded on CPU."""

    path: str
    name: str
    file_size_bytes: int
    sha256: str
    source_format: str
    modules: List[LoRAModule]
    passthrough_tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, str] = field(default_factory=dict)
    scaling_source: str = "tensor_alpha"
    unsupported_patch_keys: List[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_text_encoder_key(base_key: str) -> bool:
    low = base_key.lower()
    return any(low.startswith(p) for p in _TEXT_ENCODER_PREFIXES)


def canonicalize_module_key(base_key: str) -> str:
    """Normalize Kohya, Diffusers, PEFT, and ComfyUI module prefixes for offline matching.

    Note: offline normalization cannot resolve architectural aliases that remap layer
    names via a model's state_dict (for example `unet.conv_in` vs
    `diffusion_model.input_blocks.0.0`); attach a ComfyUI MODEL to resolve exact
    model parameter targets.
    """
    k = base_key.strip()
    for prefix in (
        "base_model.model.",
        "base_model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "lora_unet__",
        "lora_unet_",
        "unet.",
        "transformer.",
    ):
        if k.startswith(prefix):
            k = k[len(prefix) :]
            break
    if k.startswith("lora_te1_"):
        k = "te1_" + k[len("lora_te1_") :]
    elif k.startswith("text_encoder."):
        k = "te1_" + k[len("text_encoder.") :]
    elif k.startswith("lora_te2_"):
        k = "te2_" + k[len("lora_te2_") :]
    elif k.startswith("text_encoder_2."):
        k = "te2_" + k[len("text_encoder_2.") :]
    elif k.startswith("lora_te_"):
        k = "te_" + k[len("lora_te_") :]
    return k.replace(".", "_")


def export_key_names(base_key: str, convention: str) -> Tuple[str, str, str, str]:
    """Return `(down_key, up_key, alpha_key, dora_key)` for the given convention."""
    if convention == "kohya":
        return (
            f"{base_key}.lora_down.weight",
            f"{base_key}.lora_up.weight",
            f"{base_key}.alpha",
            f"{base_key}.dora_scale",
        )
    if convention == "peft_default":
        return (
            f"{base_key}.lora_A.default.weight",
            f"{base_key}.lora_B.default.weight",
            f"{base_key}.alpha",
            f"{base_key}.lora_magnitude_vector.default.weight",
        )
    if convention == "diffusers_dot":
        return (
            f"{base_key}.lora.down.weight",
            f"{base_key}.lora.up.weight",
            f"{base_key}.alpha",
            f"{base_key}.dora_scale",
        )
    if convention == "diffusers_underscore":
        return (
            f"{base_key}_lora.down.weight",
            f"{base_key}_lora.up.weight",
            f"{base_key}.alpha",
            f"{base_key}.dora_scale",
        )
    if convention == "diffusers_linear":
        return (
            f"{base_key}.lora_linear_layer.down.weight",
            f"{base_key}.lora_linear_layer.up.weight",
            f"{base_key}.alpha",
            f"{base_key}.dora_scale",
        )
    if convention == "mochi":
        return (
            f"{base_key}.lora_A",
            f"{base_key}.lora_B",
            f"{base_key}.alpha",
            f"{base_key}.dora_scale",
        )
    return (
        f"{base_key}.lora_A.weight",
        f"{base_key}.lora_B.weight",
        f"{base_key}.alpha",
        f"{base_key}.lora_magnitude_vector",
    )


def _peft_pattern_lookup(pattern_map: Mapping[str, Any], module_name: str, default: Any) -> Any:
    """Mirror installed PEFT `get_pattern_key` first-match regex suffix semantics.

    PEFT iterates pattern keys in insertion order and tests
    `re.match(rf"(.*\\.)?({pat})$", key_to_match)`, returning the first match.
    """
    if not pattern_map:
        return default
    stripped = module_name
    for pfx in ("base_model.model.", "base_model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break
    for pat, val in pattern_map.items():
        pat_s = str(pat)
        try:
            rx = rf"(.*\.)?({pat_s})$"
            if re.match(rx, stripped) or re.match(rx, module_name):
                return val
        except re.error:
            if stripped == pat_s or module_name == pat_s or stripped.endswith(f".{pat_s}"):
                return val
    return default


def _normalize_with_stock_convert_lora(raw_tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Run stock ComfyUI `comfy.lora_convert.convert_lora` before parsing/certification.

    Falls back to Wan Fun prefix normalization when ComfyUI is not installed.
    """
    try:
        import comfy.lora_convert  # type: ignore[import-not-found]

        return dict(comfy.lora_convert.convert_lora(raw_tensors))
    except ImportError:
        if "lora_unet__blocks_0_cross_attn_k.lora_down.weight" in raw_tensors:
            return {
                (f"lora_unet_{k[len('lora_unet__'):]}" if k.startswith("lora_unet__") else k): v
                for k, v in raw_tensors.items()
            }
        return raw_tensors


def _load_peft_sidecar_config(safetensors_path: Path) -> Optional[Dict[str, Any]]:
    """Load sibling `adapter_config.json` when present beside a PEFT adapter file."""
    cfg_path = safetensors_path.parent / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed PEFT adapter_config.json beside {safetensors_path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"PEFT adapter_config.json beside {safetensors_path.name} must be a JSON object")
    peft_type = str(raw.get("peft_type", "LORA")).upper()
    if peft_type != "LORA":
        raise ValueError(f"Unsupported peft_type {peft_type!r} in {cfg_path.name}; only 'LORA' is supported")
    return raw


def _collect_unsupported_patch_keys(
    modules: Sequence[LoRAModule],
    passthrough_tensors: Mapping[str, torch.Tensor],
) -> List[str]:
    """Identify DoRA scales or non-LoRA weight-modifying passthrough tensors."""
    bad: List[str] = []
    for mod in modules:
        if mod.dora_scale is not None:
            bad.append(mod.dora_key or f"{mod.base_key}.dora_scale")
    for key in sorted(passthrough_tensors.keys()):
        if any(key.endswith(suf) for suf in _UNSUPPORTED_PATCH_SUFFIXES):
            bad.append(key)
    return bad


def module_effective_factors(
    mod: LoRAModule,
    *,
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Return exact 2D unfolded `(B, A, scale)` with `scale * (B @ A) == unfold(dW)`.

    Never materializes the dense `[out_dim, in_dim]` weight update matrix.
    """
    scale = mod.scale
    if mod.mid is not None:
        mid_t = mod.mid.detach().to(device="cpu", dtype=dtype)
        r_out = int(mid_t.shape[0])
        r_in = int(mid_t.shape[1])
        up_2d = mod.up.detach().to(device="cpu", dtype=dtype).reshape(-1, r_out)
        down_2d = mod.down.detach().to(device="cpu", dtype=dtype).reshape(r_in, -1)
        contracted = torch.tensordot(mid_t, down_2d, dims=([1], [0]))
        perm = [0, contracted.ndim - 1] + list(range(1, contracted.ndim - 1))
        a_2d = contracted.permute(*perm).contiguous().reshape(r_out, -1)
        return up_2d, a_2d, scale

    r = int(mod.down.shape[0])
    b_2d = mod.up.detach().to(device="cpu", dtype=dtype).reshape(-1, r)
    a_2d = mod.down.detach().to(device="cpu", dtype=dtype).reshape(r, -1)
    return b_2d, a_2d, scale


def module_uncancelled_operand_bound(mod: LoRAModule) -> float:
    """Upper bound in FP64 on the uncancelled rank-component sum of `mod` before contraction/summation.

    For standard LoRA (`s * B @ A`), returns `|s| * sum_j ||B[:, j]||_2 * ||A[j, :]||_2`.
    For LoCon/Tucker (`mid` present), accounts for internal `mid @ down` contraction too:
    `|s| * sum_{p, q} ||B[:, p]||_2 * ||mid[p, q, :]||_2 * ||down[q, :]||_2`.
    """
    scale = abs(float(mod.scale))
    if scale == 0.0 or mod.up.numel() == 0 or mod.down.numel() == 0:
        return 0.0
    if mod.mid is not None:
        mid64 = mod.mid.detach().to(device="cpu", dtype=torch.float64)
        r_out = int(mid64.shape[0])
        r_in = int(mid64.shape[1])
        b64 = mod.up.detach().to(device="cpu", dtype=torch.float64).reshape(-1, r_out)
        down64 = mod.down.detach().to(device="cpu", dtype=torch.float64).reshape(r_in, -1)
        b_norms = torch.linalg.norm(b64, dim=0)
        d_norms = torch.linalg.norm(down64, dim=1)
        mid_norms = torch.linalg.norm(mid64.reshape(r_out, r_in, -1), dim=2)
        val = scale * float((b_norms @ mid_norms @ d_norms).item())
    else:
        r = int(mod.down.shape[0])
        b64 = mod.up.detach().to(device="cpu", dtype=torch.float64).reshape(-1, r)
        a64 = mod.down.detach().to(device="cpu", dtype=torch.float64).reshape(r, -1)
        val = scale * float(torch.sum(torch.linalg.norm(b64, dim=0) * torch.linalg.norm(a64, dim=1)).item())
    if not math.isfinite(val):
        raise ValueError(f"Non-finite uncancelled operand magnitude in module {mod.base_key!r}")
    return val


def reshape_factors_for_conv(
    b_2d: torch.Tensor,
    a_2d: torch.Tensor,
    conv_kernel_shape: Tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reshape 2D `[out, r]` and `[r, in]` factors back to ConvNd layout when applicable."""
    if not conv_kernel_shape:
        return b_2d.contiguous(), a_2d.contiguous()
    k_prod = 1
    for d in conv_kernel_shape:
        k_prod *= int(d)
    if k_prod <= 0 or a_2d.shape[1] % k_prod != 0:
        return b_2d.contiguous(), a_2d.contiguous()
    rk = int(a_2d.shape[0])
    in_ch = int(a_2d.shape[1]) // k_prod
    a_conv = a_2d.contiguous().reshape((rk, in_ch) + tuple(int(d) for d in conv_kernel_shape))
    b_conv = b_2d.contiguous().reshape((int(b_2d.shape[0]), rk) + (1,) * len(conv_kernel_shape))
    return b_conv, a_conv


def quantize_group_int4_tensor(t: torch.Tensor, group_size: int = 64) -> Dict[str, torch.Tensor]:
    """Asymmetric group-wise INT4 nibble packing (uint8 pairs + FP16 scale/zero_point)."""
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    arr = np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy())
    if not np.all(np.isfinite(arr)):
        raise ValueError("INT4 quantization input contains non-finite values (NaN or Inf)")
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    n = flat.size
    pad = (-n) % group_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
    g = flat.reshape(-1, group_size)
    gmin = g.min(axis=1, keepdims=True)
    gmax = g.max(axis=1, keepdims=True)
    scale = ((gmax - gmin) / 15.0).astype(np.float16)
    scale_f32 = scale.astype(np.float32)
    zp = gmin.astype(np.float16)
    zp_f32 = zp.astype(np.float32)
    if not (np.all(np.isfinite(scale_f32)) and np.all(np.isfinite(zp_f32))):
        raise ValueError("INT4 quantization overflowed FP16 scale or zero-point (magnitude exceeds FP16 range)")
    safe_scale = np.where(scale_f32 > 0.0, scale_f32, 1.0)
    q_raw = np.where(scale_f32 > 0.0, np.round((g - zp_f32) / safe_scale), 0.0)
    q = np.clip(q_raw, 0.0, 15.0).astype(np.uint8).reshape(-1)
    if q.size % 2 != 0:
        q = np.concatenate([q, np.zeros(1, dtype=np.uint8)])
    packed = (q[0::2] | (q[1::2] << 4)).astype(np.uint8)
    return {
        "qdata": torch.from_numpy(np.ascontiguousarray(packed)),
        "scale": torch.from_numpy(np.ascontiguousarray(scale.reshape(-1))),
        "zero": torch.from_numpy(np.ascontiguousarray(zp.reshape(-1))),
        "shape": torch.tensor(list(orig_shape), dtype=torch.int32),
    }


def dequantize_group_int4_tensor(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    shape: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Exact inverse of `quantize_group_int4_tensor` returning CPU float32 tensor."""
    packed = np.ascontiguousarray(qdata.detach().to(device="cpu", dtype=torch.uint8).numpy())
    scale_np = scale.detach().to(device="cpu", dtype=torch.float32).numpy()[:, None]
    zp_np = zero.detach().to(device="cpu", dtype=torch.float32).numpy()[:, None]
    orig_shape = tuple(int(v) for v in shape.detach().cpu().tolist())
    n_elem = int(np.prod(orig_shape)) if orig_shape else 1
    lo = (packed & 0x0F).astype(np.float32)
    hi = ((packed >> 4) & 0x0F).astype(np.float32)
    q = np.empty(packed.size * 2, dtype=np.float32)
    q[0::2] = lo
    q[1::2] = hi
    n_groups = scale_np.shape[0]
    g = q[: n_groups * group_size].reshape(n_groups, group_size)
    out = (g * scale_np + zp_np).reshape(-1)[:n_elem].reshape(orig_shape)
    return torch.from_numpy(np.ascontiguousarray(out))


def _load_int4_cartridge(
    path: Path,
    raw_tensors: Mapping[str, torch.Tensor],
    metadata: Dict[str, str],
    file_size: int,
    digest: str,
) -> LoRAState:
    group_size = int(metadata.get("group_size", "64"))
    conv_shapes_raw = json.loads(metadata.get("conv_kernel_shapes_json", "{}") or "{}")
    mod_convs_raw = json.loads(metadata.get("module_conventions_json", "{}") or "{}")
    convention = metadata.get("key_convention", "")
    if not convention:
        style = metadata.get("source_naming_style", "")
        convention = "kohya" if style == "kohya_underscore" else "peft"

    bases = sorted(
        {
            k[: -len(".B.qdata")]
            for k in raw_tensors.keys()
            if k.endswith(".B.qdata")
        }
    )
    consumed: set[str] = set()
    modules: List[LoRAModule] = []
    for base in bases:
        b_keys = (f"{base}.B.qdata", f"{base}.B.scale", f"{base}.B.zero", f"{base}.B.shape")
        a_keys = (f"{base}.A.qdata", f"{base}.A.scale", f"{base}.A.zero", f"{base}.A.shape")
        if not all(k in raw_tensors for k in b_keys + a_keys):
            raise ValueError(f"Incomplete INT4 cartridge tensor group for module {base!r} in {path}")
        consumed.update(b_keys)
        consumed.update(a_keys)
        b_2d = dequantize_group_int4_tensor(
            raw_tensors[b_keys[0]],
            raw_tensors[b_keys[1]],
            raw_tensors[b_keys[2]],
            raw_tensors[b_keys[3]],
            group_size=group_size,
        )
        a_2d = dequantize_group_int4_tensor(
            raw_tensors[a_keys[0]],
            raw_tensors[a_keys[1]],
            raw_tensors[a_keys[2]],
            raw_tensors[a_keys[3]],
            group_size=group_size,
        )
        kshape = tuple(int(v) for v in conv_shapes_raw.get(base, ()))
        b_t, a_t = reshape_factors_for_conv(b_2d, a_2d, kshape)
        dora_t: Optional[torch.Tensor] = None
        dora_k: Optional[str] = None
        for dora_key in (f"{base}.dora_scale", f"{base}.lora_magnitude_vector"):
            if dora_key in raw_tensors:
                dora_t = raw_tensors[dora_key]
                dora_k = dora_key
                consumed.add(dora_key)
                break
        rk = int(a_t.shape[0])
        modules.append(
            LoRAModule(
                base_key=base,
                canonical_key=canonicalize_module_key(base),
                convention=str(mod_convs_raw.get(base, convention)),
                down=a_t,
                up=b_t,
                alpha=float(rk),
                mid=None,
                dora_scale=dora_t,
                dora_key=dora_k,
                conv_kernel_shape=kshape,
                is_text_encoder=is_text_encoder_key(base),
            )
        )

    passthrough = {k: v for k, v in raw_tensors.items() if k not in consumed}
    unsupported = _collect_unsupported_patch_keys(modules, passthrough)
    return LoRAState(
        path=str(path),
        name=path.stem,
        file_size_bytes=file_size,
        sha256=digest,
        source_format=metadata.get("format", INT4_FORMAT_V1),
        modules=modules,
        passthrough_tensors=passthrough,
        metadata=metadata,
        scaling_source="int4_cartridge_unit_alpha",
        unsupported_patch_keys=unsupported,
    )


def load_lora_safetensors(path: str | Path) -> LoRAState:
    """Load any standard `.safetensors` LoRA or Atlas INT4 cartridge onto CPU.

    Honors per-module `.alpha` tensors when present, or sibling PEFT
    `adapter_config.json` (`lora_alpha`, `r`, `use_rslora`, `alpha_pattern`,
    `rank_pattern`) for PEFT adapters without embedded `.alpha` tensors.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"LoRA file not found: {p}")
    if p.suffix.lower() != ".safetensors":
        raise ValueError(f"Only .safetensors files are supported (got {p.suffix!r} for {p.name})")

    file_size = p.stat().st_size
    digest = sha256_file(p)
    raw_tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        for key in f.keys():
            raw_tensors[key] = f.get_tensor(key)

    fmt = metadata.get("format", "")
    if fmt in COMPAT_INT4_FORMATS:
        return _load_int4_cartridge(p, raw_tensors, metadata, file_size, digest)

    # Normalize via stock ComfyUI `convert_lora` BEFORE parsing modules and checking
    # unsupported patch types so converted keys (e.g. Wan Fun, USO) resolve identically
    # to stock ComfyUI and converted control patches (.set_weight/.diff_b/.reshape_weight)
    # are caught before exact-mode certification.
    raw_tensors = _normalize_with_stock_convert_lora(raw_tensors)

    peft_cfg = _load_peft_sidecar_config(p)
    consumed: set[str] = set()
    modules: List[LoRAModule] = []
    keys_sorted = sorted(raw_tensors.keys())
    used_tensor_alpha = False
    used_peft_sidecar = False
    used_implicit_unit = False

    for key in keys_sorted:
        if key in consumed:
            continue
        for down_suf, up_suf, mid_suf, dora_suf, conv_name in _PAIR_SPECS:
            if not key.endswith(down_suf):
                continue
            base = key[: -len(down_suf)]
            up_key = base + up_suf
            if up_key not in raw_tensors:
                continue
            down_t = raw_tensors[key]
            up_t = raw_tensors[up_key]
            consumed.add(key)
            consumed.add(up_key)

            alpha_val: Optional[float] = None
            alpha_key = f"{base}.alpha"
            if alpha_key in raw_tensors:
                alpha_val = float(raw_tensors[alpha_key].detach().cpu().reshape(-1)[0].item())
                consumed.add(alpha_key)
                used_tensor_alpha = True
            elif peft_cfg is not None and conv_name in _PEFT_CONVENTIONS:
                # Apply exact PEFT scaling (lora_alpha / r, or lora_alpha / sqrt(r) for rsLoRA)
                # encoded as equivalent ComfyUI `alpha = eff_scale * r_actual` so both our math
                # and ComfyUI's `LoRAAdapter` (`alpha / rank`) produce identical scaling.
                r_actual = int(down_t.shape[0])
                cfg_r_default = peft_cfg.get("r", r_actual)
                cfg_alpha_default = peft_cfg.get("lora_alpha", cfg_r_default)
                r_pat = peft_cfg.get("rank_pattern") or {}
                a_pat = peft_cfg.get("alpha_pattern") or {}
                eff_r = float(_peft_pattern_lookup(r_pat, base, cfg_r_default))
                eff_a = float(_peft_pattern_lookup(a_pat, base, cfg_alpha_default))
                if eff_r <= 0.0:
                    raise ValueError(f"Non-positive rank {eff_r} in adapter_config.json for module {base!r}")
                use_rslora = bool(peft_cfg.get("use_rslora", False))
                eff_scale = (eff_a / math.sqrt(eff_r)) if use_rslora else (eff_a / eff_r)
                alpha_val = float(eff_scale * float(r_actual))
                used_peft_sidecar = True
            else:
                used_implicit_unit = True

            mid_t: Optional[torch.Tensor] = None
            if mid_suf is not None:
                mid_key = base + mid_suf
                if mid_key in raw_tensors:
                    mid_t = raw_tensors[mid_key]
                    consumed.add(mid_key)

            dora_t: Optional[torch.Tensor] = None
            dora_k_actual: Optional[str] = None
            dora_key = base + dora_suf
            if dora_key in raw_tensors:
                dora_t = raw_tensors[dora_key]
                dora_k_actual = dora_key
                consumed.add(dora_key)
            else:
                for alt_dora in (f"{base}.dora_scale", f"{base}.lora_magnitude_vector", f"{base}.lora_magnitude_vector.default.weight"):
                    if alt_dora in raw_tensors and alt_dora not in consumed:
                        dora_t = raw_tensors[alt_dora]
                        dora_k_actual = alt_dora
                        consumed.add(alt_dora)
                        break

            if mid_t is not None and mid_t.ndim > 2:
                kshape = tuple(int(d) for d in mid_t.shape[2:])
            elif down_t.ndim > 2:
                kshape = tuple(int(d) for d in down_t.shape[2:])
            else:
                kshape = ()

            modules.append(
                LoRAModule(
                    base_key=base,
                    canonical_key=canonicalize_module_key(base),
                    convention=conv_name,
                    down=down_t,
                    up=up_t,
                    alpha=alpha_val,
                    mid=mid_t,
                    dora_scale=dora_t,
                    dora_key=dora_k_actual,
                    conv_kernel_shape=kshape,
                    is_text_encoder=is_text_encoder_key(base),
                )
            )
            break

    modules.sort(key=lambda m: m.base_key)
    passthrough = {k: v for k, v in raw_tensors.items() if k not in consumed}
    unsupported = _collect_unsupported_patch_keys(modules, passthrough)
    if peft_cfg is not None and bool(peft_cfg.get("use_dora", False)) and not any("dora" in k for k in unsupported):
        unsupported.append("adapter_config.json:use_dora=true")

    if used_peft_sidecar and not used_tensor_alpha:
        scaling_src = "peft_adapter_config_rslora" if bool(peft_cfg.get("use_rslora", False)) else "peft_adapter_config"
    elif used_tensor_alpha and not used_implicit_unit:
        scaling_src = "tensor_alpha"
    elif used_tensor_alpha or used_peft_sidecar:
        scaling_src = "mixed_alpha_and_implicit_unit"
    else:
        scaling_src = "implicit_unit_scale"

    return LoRAState(
        path=str(p),
        name=p.stem,
        file_size_bytes=file_size,
        sha256=digest,
        source_format="standard_safetensors",
        modules=modules,
        passthrough_tensors=passthrough,
        metadata=metadata,
        scaling_source=scaling_src,
        unsupported_patch_keys=unsupported,
    )


def build_comfy_state_dict(
    modules: Sequence[LoRAModule],
    passthrough_tensors: Optional[Mapping[str, torch.Tensor]] = None,
    *,
    tensor_dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Convert `LoRAModule` objects back into a standard ComfyUI-loadable state dict."""
    sd: Dict[str, torch.Tensor] = {}
    for mod in modules:
        k_down, k_up, k_alpha, k_dora = export_key_names(mod.base_key, mod.convention)
        down_t = mod.down.detach().to(device="cpu")
        up_t = mod.up.detach().to(device="cpu")
        if tensor_dtype is not None:
            down_t = down_t.to(dtype=tensor_dtype)
            up_t = up_t.to(dtype=tensor_dtype)
        sd[k_down] = down_t.contiguous()
        sd[k_up] = up_t.contiguous()
        if mod.mid is not None:
            mid_t = mod.mid.detach().to(device="cpu")
            if tensor_dtype is not None:
                mid_t = mid_t.to(dtype=tensor_dtype)
            sd[f"{mod.base_key}.lora_mid.weight"] = mid_t.contiguous()
        if mod.alpha is not None:
            sd[k_alpha] = torch.tensor(float(mod.alpha), dtype=torch.float32)
        if mod.dora_scale is not None:
            sd[mod.dora_key or k_dora] = mod.dora_scale.detach().to(device="cpu").contiguous()
    if passthrough_tensors:
        for k, v in passthrough_tensors.items():
            if k not in sd:
                sd[k] = v.detach().to(device="cpu").contiguous()
    return sd


def _assert_not_source_path(out_path: Path, source_path: Optional[str | Path]) -> None:
    if source_path is None:
        return
    src = Path(source_path).resolve()
    dst = out_path.resolve()
    if dst == src:
        raise ValueError(f"Refusing to overwrite source LoRA file: {dst}")
    if dst.exists() and src.exists() and os.path.samefile(str(src), str(dst)):
        raise ValueError(f"Refusing to overwrite source LoRA file (same inode): {dst}")


def _atomic_save_safetensors(
    tensors: Dict[str, torch.Tensor],
    out_path: Path,
    metadata: Optional[Mapping[str, str]] = None,
    *,
    overwrite: bool = False,
    source_path: Optional[str | Path] = None,
) -> None:
    """Atomically write safetensors; fails with FileExistsError if overwrite=False (concurrent-safe)."""
    _assert_not_source_path(out_path, source_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and out_path.exists():
        raise FileExistsError(
            f"Destination already exists: {out_path} (pass overwrite_existing=True to replace)"
        )
    clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    fd, tmp_name = tempfile.mkstemp(prefix=".atlas_tmp_", suffix=".safetensors", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        safetensors_save_file(tensors, str(tmp_path), metadata=clean_meta)
        if overwrite:
            _assert_not_source_path(out_path, source_path)
            os.replace(str(tmp_path), str(out_path))
        else:
            # Atomic link fails with FileExistsError if another process created out_path concurrently.
            os.link(str(tmp_path), str(out_path))
            tmp_path.unlink(missing_ok=True)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_fp16_cartridge(
    out_path: str | Path,
    modules: Sequence[LoRAModule],
    *,
    passthrough_tensors: Optional[Mapping[str, torch.Tensor]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    overwrite: bool = False,
    source_path: Optional[str | Path] = None,
) -> Path:
    """Atomically write a standard ComfyUI-loadable FP16 LoRA cartridge `.safetensors`."""
    p = Path(out_path)
    sd = build_comfy_state_dict(modules, passthrough_tensors, tensor_dtype=torch.float16)
    _atomic_save_safetensors(sd, p, metadata=metadata, overwrite=overwrite, source_path=source_path)
    return p


def save_int4_cartridge(
    out_path: str | Path,
    modules: Sequence[LoRAModule],
    *,
    passthrough_tensors: Optional[Mapping[str, torch.Tensor]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    group_size: int = 64,
    overwrite: bool = False,
    source_path: Optional[str | Path] = None,
) -> Path:
    """Atomically write an asymmetric group-INT4 packed Atlas cartridge `.safetensors`."""
    p = Path(out_path)
    tensors: Dict[str, torch.Tensor] = {}
    conv_shapes: Dict[str, List[int]] = {}
    mod_conventions: Dict[str, str] = {}
    key_convention = modules[0].convention if modules else "kohya"

    for mod in modules:
        mod_conventions[mod.base_key] = mod.convention
        b_2d, a_2d, scale = module_effective_factors(mod, dtype=torch.float32)
        if scale != 1.0:
            sign = 1.0 if scale >= 0.0 else -1.0
            root = float(abs(scale) ** 0.5)
            b_2d = b_2d * (sign * root)
            a_2d = a_2d * root
        qb = quantize_group_int4_tensor(b_2d, group_size=group_size)
        qa = quantize_group_int4_tensor(a_2d, group_size=group_size)
        for suf, t in qb.items():
            tensors[f"{mod.base_key}.B.{suf}"] = t
        for suf, t in qa.items():
            tensors[f"{mod.base_key}.A.{suf}"] = t
        if mod.dora_scale is not None:
            tensors[f"{mod.base_key}.dora_scale"] = mod.dora_scale.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if mod.conv_kernel_shape:
            conv_shapes[mod.base_key] = [int(d) for d in mod.conv_kernel_shape]

    if passthrough_tensors:
        for k, v in passthrough_tensors.items():
            if k not in tensors:
                tensors[k] = v.detach().to(device="cpu").contiguous()

    full_meta = dict(metadata or {})
    full_meta["format"] = INT4_FORMAT_V1
    full_meta["group_size"] = str(group_size)
    full_meta["key_convention"] = key_convention
    full_meta["module_conventions_json"] = json.dumps(mod_conventions, sort_keys=True)
    full_meta["conv_kernel_shapes_json"] = json.dumps(conv_shapes, sort_keys=True)
    _atomic_save_safetensors(tensors, p, metadata=full_meta, overwrite=overwrite, source_path=source_path)
    return p


def sanitize_output_filename(raw_name: str, default_stem: str) -> str:
    """Sanitize a user-provided filename to prevent path traversal and enforce `.safetensors`."""
    name = (raw_name or "").strip()
    if not name:
        name = default_stem
    if "/" in name or "\\" in name or "\x00" in name or ".." in name:
        raise ValueError(f"Output filename must be a plain filename without path separators or '..': {raw_name!r}")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not name:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", default_stem).strip("._") or "atlas_cartridge"
    if not name.lower().endswith(".safetensors"):
        name = f"{name}.safetensors"
    return name


def safe_output_path(output_dir: str | Path, raw_filename: str, default_stem: str) -> Path:
    """Resolve `output_dir / sanitize_output_filename(...)` and assert containment inside `output_dir`."""
    root = Path(output_dir).resolve()
    safe_name = sanitize_output_filename(raw_filename, default_stem)
    candidate = (root / safe_name).resolve()
    if candidate.parent != root:
        raise ValueError(f"Resolved output path escapes output directory: {candidate}")
    return candidate
