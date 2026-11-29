# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""Standalone PyTorch + safetensors LoRA and Atlas cartridge I/O.

Supports standard ComfyUI-compatible LoRA exports (Kohya/sd-scripts, Diffusers,
PEFT, LyCORIS LoCon/Tucker) across SDXL, SD1.5, FLUX, SD3, Wan, LTX, and LLM
checkpoints, plus Atlas asymmetric group-INT4 packed cartridges
(`atlas_lora_cartridge_int4_v1` and `monkey_lace_int4_packed_v1`).

Zero atlas-ingine runtime dependencies; requires only PyTorch, NumPy, and
safetensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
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

_TEXT_ENCODER_PREFIXES = (
    "lora_te",
    "text_encoder",
    "text_encoders",
    "clip_",
    "t5xxl",
    "te1_",
    "te2_",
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
    """Normalize Kohya, Diffusers, PEFT, and ComfyUI module prefixes for cross-LoRA matching."""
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
        # LyCORIS Tucker conv decomposition:
        # up: [c_out, r_out, 1, ...], mid: [r_out, r_in, *kshape], down: [r_in, c_in, 1, ...]
        mid_t = mod.mid.detach().to(device="cpu", dtype=dtype)
        r_out = int(mid_t.shape[0])
        r_in = int(mid_t.shape[1])
        kshape = tuple(int(d) for d in mid_t.shape[2:])
        up_2d = mod.up.detach().to(device="cpu", dtype=dtype).reshape(-1, r_out)
        down_2d = mod.down.detach().to(device="cpu", dtype=dtype).reshape(r_in, -1)
        # Contract r_in: [r_out, *kshape, c_in] -> [r_out, c_in, *kshape] -> [r_out, c_in * prod(kshape)]
        contracted = torch.tensordot(mid_t, down_2d, dims=([1], [0]))
        perm = [0, contracted.ndim - 1] + list(range(1, contracted.ndim - 1))
        a_2d = contracted.permute(*perm).contiguous().reshape(r_out, -1)
        if kshape and not mod.conv_kernel_shape:
            # Keep consistency when mid carries spatial dims.
            pass
        return up_2d, a_2d, scale

    r = int(mod.down.shape[0])
    b_2d = mod.up.detach().to(device="cpu", dtype=dtype).reshape(-1, r)
    a_2d = mod.down.detach().to(device="cpu", dtype=dtype).reshape(r, -1)
    return b_2d, a_2d, scale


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
    """Asymmetric group-wise INT4 nibble packing (uint8 pairs + FP16 scale/zero_point).

    Matches Atlas `quantize_group_int4` format for compatibility with Atlas
    cartridge tools.
    """
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    arr = np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy())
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
        raise ValueError("INT4 quantization produced non-finite FP16 scale or zero-point")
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
        for dora_key in (f"{base}.dora_scale", f"{base}.lora_magnitude_vector"):
            if dora_key in raw_tensors:
                dora_t = raw_tensors[dora_key]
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
                conv_kernel_shape=kshape,
                is_text_encoder=is_text_encoder_key(base),
            )
        )

    passthrough = {k: v for k, v in raw_tensors.items() if k not in consumed}
    return LoRAState(
        path=str(path),
        name=path.stem,
        file_size_bytes=file_size,
        sha256=digest,
        source_format=metadata.get("format", INT4_FORMAT_V1),
        modules=modules,
        passthrough_tensors=passthrough,
        metadata=metadata,
    )


def load_lora_safetensors(path: str | Path) -> LoRAState:
    """Load any standard `.safetensors` LoRA or Atlas INT4 cartridge onto CPU."""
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

    consumed: set[str] = set()
    modules: List[LoRAModule] = []
    keys_sorted = sorted(raw_tensors.keys())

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

            mid_t: Optional[torch.Tensor] = None
            if mid_suf is not None:
                mid_key = base + mid_suf
                if mid_key in raw_tensors:
                    mid_t = raw_tensors[mid_key]
                    consumed.add(mid_key)

            dora_t: Optional[torch.Tensor] = None
            dora_key = base + dora_suf
            if dora_key in raw_tensors:
                dora_t = raw_tensors[dora_key]
                consumed.add(dora_key)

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
                    conv_kernel_shape=kshape,
                    is_text_encoder=is_text_encoder_key(base),
                )
            )
            break

    modules.sort(key=lambda m: m.base_key)
    passthrough = {k: v for k, v in raw_tensors.items() if k not in consumed}
    return LoRAState(
        path=str(p),
        name=p.stem,
        file_size_bytes=file_size,
        sha256=digest,
        source_format="standard_safetensors",
        modules=modules,
        passthrough_tensors=passthrough,
        metadata=metadata,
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
            sd[k_dora] = mod.dora_scale.detach().to(device="cpu").contiguous()
    if passthrough_tensors:
        for k, v in passthrough_tensors.items():
            if k not in sd:
                sd[k] = v.detach().to(device="cpu").contiguous()
    return sd


def _atomic_save_safetensors(
    tensors: Dict[str, torch.Tensor],
    out_path: Path,
    metadata: Optional[Mapping[str, str]] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    fd, tmp_name = tempfile.mkstemp(prefix=".atlas_tmp_", suffix=".safetensors", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        safetensors_save_file(tensors, str(tmp_path), metadata=clean_meta)
        os.replace(str(tmp_path), str(out_path))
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
) -> Path:
    """Atomically write a standard ComfyUI-loadable FP16 LoRA cartridge `.safetensors`."""
    p = Path(out_path)
    sd = build_comfy_state_dict(modules, passthrough_tensors, tensor_dtype=torch.float16)
    _atomic_save_safetensors(sd, p, metadata=metadata)
    return p


def save_int4_cartridge(
    out_path: str | Path,
    modules: Sequence[LoRAModule],
    *,
    passthrough_tensors: Optional[Mapping[str, torch.Tensor]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    group_size: int = 64,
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
    _atomic_save_safetensors(tensors, p, metadata=full_meta)
    return p


def sanitize_output_filename(raw_name: str, default_stem: str) -> str:
    """Sanitize a user-provided filename to prevent path traversal and enforce `.safetensors`."""
    name = (raw_name or "").strip()
    if not name:
        name = default_stem
    # Reject path separators or parent traversal components explicitly.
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
