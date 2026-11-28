#!/usr/bin/env python3
"""Universal Arbitrary-LoRA Ridge & Basin Extractor CLI (Zero-AI FP64 Math Core).

Generalizes the Monkey-Lace LoRA spectral framework (#973, 8/8 video parity) to
extract exact spectral ridges, pruneable basins, cross-LoRA subspace interference,
ultra-tiny FP16/INT4/shared-basis exports, matched orthogonal random controls,
and optional AtlasCartridge v1 (#964/#965) manifests from ANY arbitrary LoRA:

  - Input sources:
      * Single `.safetensors` file
      * Local PEFT / Diffusers / Kohya directory (`adapter_model.safetensors`,
        `adapter_config.json`, `pytorch_lora_weights.safetensors`, sharded index,
        or multi-file LoRA directory)
      * Hugging Face repo (`hf:org/repo`, `hf:org/repo@rev::path/file.safetensors`)
  - Adapter formats auto-detected (across DiT, UNet, LLM, VLM, Audio, Text-Encoder):
      * PEFT (`lora_A` / `lora_B`, named adapters, `lora_embedding_A/B`, `use_rslora`,
        exact PEFT `alpha_pattern` / `rank_pattern`, and Tinker 3D shared-factor MoE
        `[1,r,in]`/`[E,out,r]` & `[E,r,in]`/`[1,out,r]` expert tensors)
      * Kohya / sd-scripts (`lora_down` / `lora_up`, `.alpha`, underscore keys)
      * Diffusers (`lora.down` / `lora.up`, `lora_linear_layer.down/up`)
      * DoRA (`lora_magnitude_vector`, `dora_scale`)
      * LyCORIS: LoCon (Conv1D/2D/3D + Tucker `lora_mid`), LoHa (`hada_w1/w2` +
        Tucker `hada_t1/t2`), LoKr (`lokr_w1/w2`, factored & Tucker), Full Diff
        (`diff`), Bias/Steering Diff (`diff_b`, `lora_bias`), IA3 (`on_input`)
  - Core math: ZERO AI, ZERO mandatory non-NumPy dependencies. Pure FP64 QR-SVD
    (no dense materialization for low-rank / Khatri-Rao LoHa / Kronecker LoKr),
    exact Shannon effective rank, stable rank, participation ratio, dynamic peak
    ridge windows & cold basins, depth-wise steering coherence, exact low-rank
    cross-LoRA Frobenius cosine & Grassmannian principal-angle overlap.
  - Optional `--label-local`: calls ONLY local `atlas-ingine` on loopback
    (`127.0.0.1` / `localhost` / `::1`) via OpenAI-compatible JSON-Schema FSM
    for semantic capability & conflict tagging into AtlasCartridge schema (#964).
    Non-loopback endpoints are rejected fail-closed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
import hashlib
import http.client
import ipaddress
import json
import math
import mmap
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import time
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

import numpy as np


SCHEMA_VERSION = "atlas-lora-ridge-basin/v1"
CARTRIDGE_SCHEMA_VERSION = "atlas-cartridge/v1"
ANTI_CART_FORMAT_V1 = "atlas_anti_cart_v1"
LORA_CARTRIDGE_SCHEMA_VERSION = "atlas-lora-cartridge/v1"

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000  # 100 MB (matches upstream safetensors Rust limit)
MAX_DENSE_SVD_ELEMENTS = 64_000_000         # 64M FP64 elements (~512 MiB) dense workspace cap
MAX_LOCAL_LABEL_RESPONSE_BYTES = 1_048_576  # 1 MiB cap for --label-local HTTP response
MAX_HF_API_RESPONSE_BYTES = 16_777_216      # 16 MiB cap for stdlib HF API listing

DEFAULT_EXPORT_PRESETS: Tuple[str, ...] = (
    "rank1_all_fp16",
    "rank2_all_fp16",
    "rank1_top80pct_blocks_fp16",
    "rank1_top80pct_matrices_fp16",
    "rank2_top90pct_matrices_fp16",
    "random_orthogonal_rank1_control_fp16",
    "rank1_all_int4",
    "rank1_top80pct_blocks_int4",
    "shared_basis_90pct_fp16",
    "shared_basis_90pct_int4",
)


class LoRAExtractorError(Exception):
    """Base fail-closed error for Universal LoRA Ridge & Basin Extractor."""


class SafeTensorsFormatError(LoRAExtractorError):
    """Raised on corrupt, truncated, or unsupported safetensors files."""


class NonLocalEndpointError(LoRAExtractorError):
    """Raised when --label-local is pointed at a non-loopback endpoint."""


# ---------------------------------------------------------------------------
# Pure-Stdlib + NumPy Safetensors I/O (F64/F32/F16/BF16/FP8/Int, Zero Torch)
# ---------------------------------------------------------------------------
def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Exact OCP FP8 E4M3FN (1s, 4e bias=7, 3m, 0x7F/0xFF=NaN) 256-entry LUT."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


def _build_fp8_e5m2_lut() -> np.ndarray:
    """Exact IEEE-like FP8 E5M2 (1s, 5e bias=15, 2m) 256-entry LUT."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x03
        if exp == 31:
            lut[b] = np.nan if mant != 0 else (sign * np.inf)
        elif exp == 0:
            lut[b] = sign * (mant / 4.0) * (2.0 ** -14)
        else:
            lut[b] = sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15))
    return lut


_FP8_E4M3FN_LUT = _build_fp8_e4m3fn_lut()
_FP8_E5M2_LUT = _build_fp8_e5m2_lut()

_ST_DTYPE_MAP: Dict[str, Tuple[np.dtype, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}

_NP_TO_ST_DTYPE: Dict[np.dtype, str] = {
    np.dtype(np.float64): "F64",
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int64): "I64",
    np.dtype(np.int32): "I32",
    np.dtype(np.int16): "I16",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint8): "U8",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 uint16."""
    x = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u = x.view(np.uint32)
    nan_mask = np.isnan(x)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    out = ((u + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        out[nan_mask] = np.uint16(0x7FC0)
    return out


def _f32_to_bf16_as_f64(arr: np.ndarray) -> np.ndarray:
    return _bf16_u16_to_f32(_f32_to_bf16_u16_rne(arr.astype(np.float32))).astype(np.float64)


_ST_ITEMSIZE: Dict[str, int] = {
    **{k: v[1] for k, v in _ST_DTYPE_MAP.items()},
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


def _json_no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SafeTensorsFormatError(f"Duplicate JSON key in safetensors header: {k!r}")
        out[k] = v
    return out


def _require_strict_nonneg_int(val: Any, what: str, path: Path) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise SafeTensorsFormatError(f"Expected non-negative integer for {what}, got {val!r} ({type(val).__name__}) in {path}")
    return val


def _validate_safetensors_fd(
    f: BinaryIO,
    path: Path,
    *,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> Tuple[int, int, Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Strictly validate safetensors header, descriptors, and global disjoint gapless payload from one open FD."""
    file_size = os.fstat(f.fileno()).st_size
    if file_size < 8:
        raise SafeTensorsFormatError(f"Truncated safetensors file (<8 bytes): {path}")
    f.seek(0)
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise SafeTensorsFormatError(f"Short read on header length in {path}")
    hdr_len = struct.unpack("<Q", raw_len)[0]
    if hdr_len == 0 or hdr_len > max_header_bytes or 8 + hdr_len > file_size:
        raise SafeTensorsFormatError(
            f"Invalid safetensors header length {hdr_len} (max={max_header_bytes}, size={file_size}): {path}"
        )
    raw_hdr = f.read(hdr_len)
    if len(raw_hdr) != hdr_len:
        raise SafeTensorsFormatError(f"Short read on safetensors header in {path}")
    try:
        hdr = json.loads(raw_hdr.decode("utf-8"), object_pairs_hook=_json_no_duplicate_keys)
    except SafeTensorsFormatError:
        raise
    except Exception as exc:
        raise SafeTensorsFormatError(f"Malformed JSON header in {path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise SafeTensorsFormatError(f"Header root is not a JSON object in {path}")

    meta_raw = hdr.pop("__metadata__", None)
    if meta_raw is None:
        meta: Dict[str, str] = {}
    else:
        if not isinstance(meta_raw, dict):
            raise SafeTensorsFormatError(f"Invalid __metadata__ (must be JSON object) in {path}")
        meta = {}
        for mk, mv in meta_raw.items():
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise SafeTensorsFormatError(f"Non-string __metadata__ entry {mk!r}: {type(mv).__name__} in {path}")
            meta[mk] = mv

    data_start = 8 + hdr_len
    data_len = file_size - data_start
    spans: List[Tuple[int, int, str]] = []
    validated_desc: Dict[str, Dict[str, Any]] = {}

    for name, info in hdr.items():
        if not isinstance(info, dict):
            raise SafeTensorsFormatError(f"Invalid descriptor for tensor {name!r} in {path}")
        if set(info.keys()) != {"dtype", "shape", "data_offsets"}:
            raise SafeTensorsFormatError(
                f"Unexpected descriptor keys {sorted(info.keys())} for tensor {name!r} in {path}"
            )
        dt_code = info["dtype"]
        if not isinstance(dt_code, str) or dt_code not in _ST_ITEMSIZE:
            raise SafeTensorsFormatError(f"Unsupported safetensors dtype {dt_code!r} for {name!r} in {path}")
        raw_shape = info["shape"]
        if not isinstance(raw_shape, list):
            raise SafeTensorsFormatError(f"Invalid shape (must be list) for {name!r} in {path}")
        shape = tuple(_require_strict_nonneg_int(d, f"{name}.shape[{idx}]", path) for idx, d in enumerate(raw_shape))
        n_elem = 1
        for dim in shape:
            n_elem *= dim
        raw_offsets = info["data_offsets"]
        if not isinstance(raw_offsets, list) or len(raw_offsets) != 2:
            raise SafeTensorsFormatError(f"Invalid data_offsets for {name!r} in {path}")
        s_off = _require_strict_nonneg_int(raw_offsets[0], f"{name}.data_offsets[0]", path)
        e_off = _require_strict_nonneg_int(raw_offsets[1], f"{name}.data_offsets[1]", path)
        if e_off < s_off or e_off > data_len:
            raise SafeTensorsFormatError(
                f"Out-of-bounds offsets [{s_off}, {e_off}] (data_len={data_len}) for {name!r} in {path}"
            )
        expected_bytes = n_elem * _ST_ITEMSIZE[dt_code]
        if (e_off - s_off) != expected_bytes:
            raise SafeTensorsFormatError(
                f"Byte mismatch for {dt_code} {name!r}: span={e_off - s_off} != expected={expected_bytes} in {path}"
            )
        spans.append((s_off, e_off, name))
        validated_desc[name] = {
            "dtype": dt_code,
            "shape": list(shape),
            "data_offsets": [s_off, e_off],
            "_n_elem": n_elem,
        }

    # Verify global disjoint gapless coverage of [0, data_len] per safetensors binary specification
    spans.sort(key=lambda t: (t[0], t[1]))
    cursor = 0
    for s_off, e_off, name in spans:
        if s_off < cursor:
            raise SafeTensorsFormatError(
                f"Overlapping tensor payload at {name!r}: [{s_off}, {e_off}] overlaps previous end {cursor} in {path}"
            )
        if s_off > cursor:
            raise SafeTensorsFormatError(
                f"Gap in safetensors payload before {name!r}: expected offset {cursor}, got {s_off} in {path}"
            )
        cursor = e_off
    if cursor != data_len:
        raise SafeTensorsFormatError(
            f"Trailing unreferenced payload bytes in {path}: covered={cursor} != data_len={data_len}"
        )

    return data_start, file_size, validated_desc, meta


def read_safetensors_header(
    path: Path,
    *,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> Tuple[int, Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Read and strictly validate safetensors header + descriptors + disjoint gapless coverage from one open FD."""
    if not path.is_file():
        raise SafeTensorsFormatError(f"Safetensors file not found: {path}")
    with path.open("rb") as f:
        data_start, _, desc, meta = _validate_safetensors_fd(f, path, max_header_bytes=max_header_bytes)
    clean_desc = {
        k: {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": v["data_offsets"]}
        for k, v in desc.items()
    }
    return data_start, clean_desc, meta


def _load_safetensors_numpy_with_hash(
    path: Path,
    *,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], Dict[str, str], int, str]:
    """Single-FD TOCTOU-free safetensors loader returning `(tensors, metadata, orig_dtypes, file_size, sha256)`."""
    if not path.is_file():
        raise SafeTensorsFormatError(f"Safetensors file not found: {path}")
    tensors: Dict[str, np.ndarray] = {}
    orig_dtypes: Dict[str, str] = {}

    with path.open("rb") as f:
        data_start, file_size, desc, meta = _validate_safetensors_fd(f, path, max_header_bytes=max_header_bytes)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if len(mm) != file_size:
                raise SafeTensorsFormatError(
                    f"Concurrent file size change during load on {path}: fstat={file_size} mmap={len(mm)}"
                )
            with memoryview(mm) as mv_all:
                file_sha = hashlib.sha256(mv_all).hexdigest()

            for name, info in desc.items():
                s_off, e_off = info["data_offsets"]
                dt_code = info["dtype"]
                shape = tuple(info["shape"])
                n_elem = int(info["_n_elem"])
                abs_off = data_start + s_off
                orig_dtypes[name] = dt_code
                if n_elem == 0:
                    np_empty_dt = np.float32 if dt_code in ("BF16", "F8_E4M3", "F8_E5M2") else _ST_DTYPE_MAP[dt_code][0]
                    tensors[name] = np.empty(shape, dtype=np_empty_dt)
                    continue
                if dt_code == "BF16":
                    arr_u16 = np.frombuffer(mm, dtype=np.dtype("<u2"), count=n_elem, offset=abs_off)
                    tensors[name] = _bf16_u16_to_f32(arr_u16.reshape(shape))
                    del arr_u16
                elif dt_code == "F8_E4M3":
                    arr_u8 = np.frombuffer(mm, dtype=np.uint8, count=n_elem, offset=abs_off)
                    tensors[name] = _FP8_E4M3FN_LUT[arr_u8.reshape(shape)].copy()
                    del arr_u8
                elif dt_code == "F8_E5M2":
                    arr_u8 = np.frombuffer(mm, dtype=np.uint8, count=n_elem, offset=abs_off)
                    tensors[name] = _FP8_E5M2_LUT[arr_u8.reshape(shape)].copy()
                    del arr_u8
                else:
                    np_dt, _ = _ST_DTYPE_MAP[dt_code]
                    arr_v = np.frombuffer(mm, dtype=np_dt, count=n_elem, offset=abs_off)
                    tensors[name] = arr_v.reshape(shape).copy()
                    del arr_v
        finally:
            mm.close()
    return tensors, meta, orig_dtypes, file_size, file_sha


def load_safetensors_numpy(
    path: Path,
    *,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], Dict[str, str]]:
    """Load all tensors from a safetensors file via one validated mmap FD (zero torch dependency)."""
    tensors, meta, orig_dtypes, _, _ = _load_safetensors_numpy_with_hash(path, max_header_bytes=max_header_bytes)
    return tensors, meta, orig_dtypes


def save_safetensors_numpy(
    tensors: Mapping[str, np.ndarray],
    path: Path,
    *,
    metadata: Optional[Mapping[str, str]] = None,
    bf16_keys: Optional[Iterable[str]] = None,
) -> None:
    """Atomic, deterministic pure-stdlib safetensors writer (supports F16/F32/F64/BF16/I32/I64/U8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bf16_set = set(bf16_keys or ())
    hdr: Dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if name in bf16_set:
            raw_arr = _f32_to_bf16_u16_rne(arr.astype(np.float32))
            st_dt = "BF16"
            raw = raw_arr.tobytes(order="C")
            shape = list(arr.shape)
        else:
            if arr.dtype not in _NP_TO_ST_DTYPE:
                raise SafeTensorsFormatError(f"Unsupported NumPy dtype {arr.dtype} for safetensors tensor {name!r}")
            st_dt = _NP_TO_ST_DTYPE[arr.dtype]
            raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
            shape = list(arr.shape)
        hdr[name] = {
            "dtype": st_dt,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    tmp_p = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp_p.open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for blob in blobs:
                f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        tmp_p.replace(path)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Exact FP64 Low-Rank Linear Algebra (Zero Dense Materialization)
# ---------------------------------------------------------------------------
def _vec_norm_f64(v: np.ndarray) -> float:
    """Scale-invariant FP64 L2 norm immune to squaring underflow/overflow across [1e-300, 1e+300]."""
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    m = float(np.max(np.abs(arr)))
    if m == 0.0:
        return 0.0
    return float(m * math.sqrt(float(np.sum((arr / m) ** 2))))


def _round_down_clamped(x: float, *, digits: int = 6, lo: float = -1.0, hi: float = 1.0) -> float:
    """Outward (downward) rounding preserving `result <= min(hi, max(lo, x))` in IEEE-754 FP64."""
    xc = min(hi, max(lo, float(x)))
    if xc <= lo:
        return lo
    if xc >= hi:
        return hi
    scale = float(10 ** digits)
    val = math.floor(xc * scale) / scale
    while val > xc and val > lo:
        val = math.nextafter(val, -math.inf)
    return max(lo, val)


def _round_up_clamped(x: float, *, digits: int = 6, lo: float = -1.0, hi: float = 1.0) -> float:
    """Outward (upward) rounding preserving `result >= min(hi, max(lo, x))` in IEEE-754 FP64."""
    xc = min(hi, max(lo, float(x)))
    if xc <= lo:
        return lo
    if xc >= hi:
        return hi
    scale = float(10 ** digits)
    val = math.ceil(xc * scale) / scale
    while val < xc and val < hi:
        val = math.nextafter(val, math.inf)
    return min(hi, val)


_FP64_EXACT_INT_BOUND = 9007199254740992.0  # 2**53: every finite IEEE-754 FP64 value >= 2**53 is already an exact integer


def _round_up_nonneg(x: float, *, digits: int = 6) -> float:
    """Outward (upward) rounding for non-negative error radii / upper bounds (`result >= max(0, x)`), overflow-free."""
    xv = max(0.0, float(x))
    if xv == 0.0 or not math.isfinite(xv):
        return xv
    if xv >= _FP64_EXACT_INT_BOUND:
        return xv
    scale = float(10 ** digits)
    val = math.ceil(xv * scale) / scale
    while val < xv:
        val = math.nextafter(val, math.inf)
    return val


def _round_down_nonneg(x: float, *, digits: int = 5) -> Optional[float]:
    """Outward (downward) rounding for non-negative lower bounds (`0 <= result <= x`), JSON-safe on inf, overflow-free."""
    xv = float(x)
    if not math.isfinite(xv):
        return None
    if xv <= 0.0:
        return 0.0
    if xv >= _FP64_EXACT_INT_BOUND:
        return xv
    scale = float(10 ** digits)
    val = math.floor(xv * scale) / scale
    while val > xv and val > 0.0:
        val = math.nextafter(val, -math.inf)
    return max(0.0, val)


def _round_up_nonneg_opt(x: float, *, digits: int = 5) -> Optional[float]:
    """Outward (upward) rounding for non-negative upper bounds (`result >= x`), JSON-safe on inf."""
    xv = float(x)
    if not math.isfinite(xv):
        return None
    return _round_up_nonneg(xv, digits=digits)


def _ldexp_scalar_checked(
    val: float,
    exp_shift: int,
    *,
    context: str,
    allow_underflow_zero: bool = False,
) -> float:
    """Compute `val * 2**exp_shift` via exact `frexp`/`ldexp`, rejecting genuinely unrepresentable FP64 overflow/underflow."""
    xv = float(val)
    if not math.isfinite(xv):
        raise LoRAExtractorError(f"Non-finite value in {context}")
    if xv == 0.0:
        return 0.0
    m, e = math.frexp(xv)
    tot_exp = e + int(exp_shift)
    try:
        out = math.ldexp(m, tot_exp)
    except OverflowError as exc:
        raise LoRAExtractorError(f"{context} overflows IEEE-754 FP64 range (binary exponent {tot_exp})") from exc
    if not math.isfinite(out):
        raise LoRAExtractorError(f"{context} produced non-finite FP64 output (binary exponent {tot_exp})")
    if out == 0.0 and not allow_underflow_zero:
        raise LoRAExtractorError(f"{context} underflows IEEE-754 FP64 range to zero (binary exponent {tot_exp})")
    return out


MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD = 1000
MIN_CERTIFIABLE_CANCELLATION_RATIO = 1e-10
MIN_CERTIFIABLE_MODE_RESOLUTION = 1e-8
MIN_DD_VERIFIED_MOE_MODE_RESOLUTION = 1e-9
MAX_DD_VERIFIED_TRIPLET_REL_RESIDUAL = 1e-7
_DD_SPLIT = float((1 << 27) + 1)


def _ldexp_singular_values_checked(
    s_unit: np.ndarray,
    exp_shift: int,
    *,
    context: str,
    dust_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Restore sorted non-negative singular values via `ldexp`, rejecting unrepresentable overflow or genuine-mode underflow."""
    s_out = np.zeros_like(s_unit, dtype=np.float64)
    for idx, sv in enumerate(s_unit):
        sv_f = float(sv)
        if sv_f == 0.0:
            s_out[idx] = 0.0
            continue
        allow_uf = (idx > 0) and (dust_mask is not None) and bool(dust_mask[idx])
        s_out[idx] = _ldexp_scalar_checked(
            sv_f,
            exp_shift,
            context=f"{context}[{idx}]",
            allow_underflow_zero=allow_uf,
        )
    return s_out


def _dense_svd_with_exp(
    M: np.ndarray,
    *,
    context: str,
    max_rank: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Exponent-aware dense FP64 SVD returning `(U, s_unit, Vt, exp_shift, dust_mask)`; fails closed on >1000-bit spread.

    When `max_rank` is supplied (an algebraically proven structural rank upper bound such as `r1 * r2`
    for Hadamard products of rank-`r1` and rank-`r2` factors), singular modes beyond `max_rank` are
    verified to be floating-point dust (`<= 1e-10 * s_u[0]`) and trimmed before the per-mode resolution
    audit so structurally zero modes are never misclassified as catastrophic cancellation.
    """
    M64 = np.asarray(M, dtype=np.float64)
    if not np.all(np.isfinite(M64)):
        raise LoRAExtractorError(f"Non-finite values in {context}")
    m, n = M64.shape
    if m == 0 or n == 0:
        return (
            np.zeros((m, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, n), dtype=np.float64),
            0,
            np.zeros((0,), dtype=bool),
        )
    nz_mask = M64 != 0.0
    if not np.any(nz_mask):
        k = min(m, n)
        return (
            np.eye(m, k, dtype=np.float64),
            np.zeros((k,), dtype=np.float64),
            np.eye(k, n, dtype=np.float64),
            0,
            np.ones((k,), dtype=bool),
        )
    nz_abs = np.abs(M64[nz_mask])
    e_max = math.frexp(float(np.max(nz_abs)))[1]
    e_min = math.frexp(float(np.min(nz_abs)))[1]
    if (e_max - e_min) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
        raise LoRAExtractorError(
            f"{context} entry exponent spread ({e_max - e_min} bits) exceeds certifiable "
            f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
        )
    M_u = np.ldexp(M64, -e_max)
    U, s_u, Vt = np.linalg.svd(M_u, full_matrices=False)
    audit_limit = len(s_u)
    if max_rank is not None and 0 < int(max_rank) < len(s_u):
        r_cap = int(max_rank)
        tail_max = float(np.max(s_u[r_cap:]))
        s0_u = float(s_u[0]) if s_u.size > 0 else 0.0
        if s0_u > 0.0 and tail_max > 1e-10 * s0_u:
            raise LoRAExtractorError(
                f"{context} exceeds declared structural rank bound {r_cap} "
                f"(tail_max/s0 = {tail_max / s0_u:.3e})"
            )
        s_u = s_u.copy()
        s_u[r_cap:] = 0.0
        audit_limit = r_cap
    # Per-reported-mode componentwise SVD resolution check from original M_u: |u_i|^T |M_u| |v_i|.
    # Catches ill-conditioned collapse (e.g. [[v,v+1],[v-1,v]], v=2^20..2^45, including s_min -> 0.0)
    # while passing axis-aligned graded spectra such as diag(2^400, 2^-400) (ratio=1.0).
    comp_abs_sum = np.sum((np.abs(U[:, :audit_limit]).T @ np.abs(M_u)) * np.abs(Vt[:audit_limit, :]), axis=1)
    for idx in range(audit_limit):
        cas = float(comp_abs_sum[idx])
        sv = float(s_u[idx])
        if cas > 0.0 and sv < MIN_CERTIFIABLE_MODE_RESOLUTION * cas:
            raise LoRAExtractorError(
                f"Uncertifiable FP64 SVD resolution on mode[{idx}] of {context} "
                f"(sigma/comp_abs_sum = {sv / cas:.3e} < {MIN_CERTIFIABLE_MODE_RESOLUTION:.0e}); "
                f"FP64 spectrum cannot be certified"
            )
    s_top = float(s_u[0]) if s_u.size > 0 else 0.0
    dust_mask = np.zeros(len(s_u), dtype=bool)
    if audit_limit < len(s_u):
        dust_mask[audit_limit:] = True
    if s_top > 0.0 and audit_limit > 1:
        col_norms = np.array([_vec_norm_f64(M_u[:, j]) for j in range(n)], dtype=np.float64)
        nz_cols = col_norms > 0.0
        if np.any(nz_cols):
            proj_c = np.abs(U[:, :audit_limit].T @ M_u[:, nz_cols])
            col_thresh = 1e-12 * col_norms[nz_cols][None, :]
            col_orth = np.all(proj_c <= col_thresh, axis=1)
        else:
            col_orth = np.ones(audit_limit, dtype=bool)
        for idx in range(1, audit_limit):
            if float(s_u[idx]) <= 1e-13 * s_top and bool(col_orth[idx]):
                dust_mask[idx] = True
    return U, s_u, Vt, e_max, dust_mask


def _merge_exact_duplicate_factors(B64: np.ndarray, A64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Structurally merge exact bitwise-identical/opposite rank-1 factors ONLY when partner sum is bit-exact and cancellation-free.

    Establishes exact structural rank reduction for constructions like `B=ones((m, r)), A=I` without masking
    floating-point cancellation or rounding.
    """
    m, r = B64.shape
    if r <= 1:
        return B64, A64

    def _can_merge_exact(u: np.ndarray, v: np.ndarray, sign: float) -> Tuple[bool, Optional[np.ndarray]]:
        sv = v if sign > 0.0 else (-v)
        s = u + sv
        if not np.all(np.isfinite(s)):
            return False, None
        if _vec_norm_f64(s) < 0.5 * (_vec_norm_f64(u) + _vec_norm_f64(sv)):
            return False, None
        disjoint = (u == 0.0) | (sv == 0.0)
        exact_add = ((s - u) == sv) & ((s - sv) == u)
        if not np.all(disjoint | exact_add):
            return False, None
        return True, s

    B_cols: List[np.ndarray] = [B64[:, j].copy() for j in range(r)]
    A_rows: List[np.ndarray] = [A64[j, :].copy() for j in range(r)]
    col_key_map: Dict[bytes, int] = {}
    keep_b: List[int] = []
    for j in range(r):
        col = B_cols[j]
        if not np.any(col != 0.0) or not np.any(A_rows[j] != 0.0):
            continue
        nz_idx = int(np.flatnonzero(col != 0.0)[0])
        flip = -1.0 if col[nz_idx] < 0.0 else 1.0
        canon_col = (col * flip) + 0.0
        key = canon_col.tobytes()
        if key in col_key_map:
            dst = col_key_map[key]
            dst_flip = -1.0 if B_cols[dst][nz_idx] < 0.0 else 1.0
            rel_sign = flip * dst_flip
            ok, merged_a = _can_merge_exact(A_rows[dst], A_rows[j], rel_sign)
            if ok and merged_a is not None:
                A_rows[dst] = merged_a
                continue
        col_key_map[key] = j
        keep_b.append(j)

    row_key_map: Dict[bytes, int] = {}
    final_b: List[np.ndarray] = []
    final_a: List[np.ndarray] = []
    for j in keep_b:
        row = A_rows[j]
        col = B_cols[j]
        if not np.any(col != 0.0) or not np.any(row != 0.0):
            continue
        nz_idx = int(np.flatnonzero(row != 0.0)[0])
        flip = -1.0 if row[nz_idx] < 0.0 else 1.0
        canon_row = (row * flip) + 0.0
        key = canon_row.tobytes()
        if key in row_key_map:
            dst_pos = row_key_map[key]
            dst_flip = -1.0 if final_a[dst_pos][nz_idx] < 0.0 else 1.0
            rel_sign = flip * dst_flip
            ok, merged_b = _can_merge_exact(final_b[dst_pos], col, rel_sign)
            if ok and merged_b is not None:
                final_b[dst_pos] = merged_b
                continue
        row_key_map[key] = len(final_b)
        final_b.append(col)
        final_a.append(row)

    if not final_b:
        return np.zeros((m, 0), dtype=np.float64), np.zeros((0, A64.shape[1]), dtype=np.float64)
    return np.column_stack(final_b), np.vstack(final_a)


def _balance_lowrank_factors_frexp(
    B64: np.ndarray,
    A64: np.ndarray,
    scale: float,
    scale_exp: int = 0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, float]:
    """Exponent-aware column/row rescaling of `(scale * 2**scale_exp) * B64 @ A64`; fails closed if term spread exceeds certifiable FP64 range."""
    sc = float(scale)
    m, r = B64.shape
    n = A64.shape[1]
    if sc == 0.0 or r == 0 or m == 0 or n == 0:
        return None, None, 0, 0.0
    B_red, A_red = _merge_exact_duplicate_factors(B64, A64)
    r_red = B_red.shape[1]
    if r_red == 0:
        return None, None, 0, 0.0
    cb = np.max(np.abs(B_red), axis=0)
    ca = np.max(np.abs(A_red), axis=1)
    active_idx = [j for j in range(r_red) if float(cb[j]) > 0.0 and float(ca[j]) > 0.0]
    if not active_idx:
        return None, None, 0, 0.0
    eb_map: Dict[int, int] = {j: math.frexp(float(cb[j]))[1] for j in active_idx}
    ea_map: Dict[int, int] = {j: math.frexp(float(ca[j]))[1] for j in active_idx}
    term_exp: Dict[int, int] = {j: eb_map[j] + ea_map[j] for j in active_idx}
    max_term_exp = max(term_exp.values())
    min_term_exp = min(term_exp.values())
    if (max_term_exp - min_term_exp) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
        raise LoRAExtractorError(
            f"Low-rank factor term exponent spread ({max_term_exp - min_term_exp} bits) exceeds certifiable "
            f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits); refusing to drop modes"
        )
    sc_m, esc = math.frexp(abs(sc))
    sign = -1.0 if sc < 0.0 else 1.0

    # Order active rank-1 terms by descending exponent and drop exact zero columns/rows before QR
    ordered = sorted(active_idx, key=lambda j: (-term_exp[j], j))
    r_act = len(ordered)
    B_bal = np.zeros((m, r_act), dtype=np.float64)
    A_bal = np.zeros((r_act, n), dtype=np.float64)
    term_norm_sum = 0.0
    for pos, j in enumerate(ordered):
        delta_e = term_exp[j] - max_term_exp  # in [-MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD, 0]
        col_w = sign * sc_m * math.ldexp(1.0, delta_e)
        b_col = np.ldexp(B_red[:, j], -eb_map[j]) * col_w
        a_row = np.ldexp(A_red[j, :], -ea_map[j])
        B_bal[:, pos] = b_col
        A_bal[pos, :] = a_row
        term_norm_sum += _vec_norm_f64(b_col) * _vec_norm_f64(a_row)
    return B_bal, A_bal, max_term_exp + esc + int(scale_exp), term_norm_sum


def _normalize_factor_exp(arr: np.ndarray, *, context: str) -> Tuple[np.ndarray, int, bool]:
    """Power-of-2 factor normalization `(arr_unit, exp_shift, is_zero)`; fails closed on non-finite or >1000-bit spread."""
    X = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise LoRAExtractorError(f"Non-finite values in {context}")
    nz_mask = X != 0.0
    if not np.any(nz_mask):
        return X, 0, True
    nz_abs = np.abs(X[nz_mask])
    e_max = math.frexp(float(np.max(nz_abs)))[1]
    e_min = math.frexp(float(np.min(nz_abs)))[1]
    if (e_max - e_min) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
        raise LoRAExtractorError(
            f"{context} entry exponent spread ({e_max - e_min} bits) exceeds certifiable "
            f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
        )
    return np.ldexp(X, -e_max), e_max, False


def _dd_two_sum(a: Any, b: Any) -> Tuple[Any, Any]:
    """Knuth error-free transformation: `a + b = s + e` exact in IEEE-754 FP64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_two_prod(a: Any, b: Any) -> Tuple[Any, Any]:
    """Dekker-Veltkamp error-free product: `a * b = p + e` exact in IEEE-754 FP64 (no FMA required)."""
    p = a * b
    ca = _DD_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DD_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_add(ah: Any, al: Any, bh: Any, bl: Any) -> Tuple[Any, Any]:
    """Full IEEE-accurate 106-bit double-double addition `(ah, al) + (bh, bl)`."""
    sh, sl = _dd_two_sum(ah, bh)
    th, tl = _dd_two_sum(al, bl)
    c = sl + th
    vh, vl = _dd_two_sum(sh, c)
    w = tl + vl
    return _dd_two_sum(vh, w)


def _dd_mul(ah: Any, al: Any, bh: Any, bl: Any) -> Tuple[Any, Any]:
    """106-bit double-double multiplication `(ah, al) * (bh, bl)`."""
    ph, pl = _dd_two_prod(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return _dd_two_sum(ph, pl)


def _dd_div_scalar(ah: float, al: float, bh: float, bl: float) -> Tuple[float, float]:
    """106-bit double-double scalar division `(ah, al) / (bh, bl)`."""
    q1 = ah / bh
    ph, pl = _dd_two_prod(q1, bh)
    pl = pl + q1 * bl
    ph, pl = _dd_two_sum(ph, pl)
    rh, rl = _dd_add(ah, al, -ph, -pl)
    q2 = (rh + rl) / bh
    sh, sl = _dd_two_sum(q1, q2)
    ph2, pl2 = _dd_mul(sh, sl, bh, bl)
    rh2, rl2 = _dd_add(ah, al, -ph2, -pl2)
    q3 = (rh2 + rl2) / bh
    return _dd_add(sh, sl, q3, 0.0)


def _dd_sqrt_scalar(ah: float, al: float) -> Tuple[float, float]:
    """106-bit double-double scalar square root of `(ah, al) >= 0`."""
    if ah <= 0.0:
        return 0.0, 0.0
    xh = math.sqrt(ah)
    xl = 0.0
    for _ in range(2):
        qh, ql = _dd_div_scalar(ah, al, xh, xl)
        sh, sl = _dd_add(xh, xl, qh, ql)
        xh, xl = 0.5 * sh, 0.5 * sl
    return xh, xl


def _dd_sum_vec(vh: np.ndarray, vl: np.ndarray) -> Tuple[float, float]:
    """Vectorized pairwise tree reduction in 106-bit double-double."""
    h = np.asarray(vh, dtype=np.float64).ravel()
    l = np.asarray(vl, dtype=np.float64).ravel()
    n = int(h.size)
    if n == 0:
        return 0.0, 0.0
    while n > 1:
        half = n // 2
        nh, nl = _dd_add(h[:half], l[:half], h[half : 2 * half], l[half : 2 * half])
        if n & 1:
            th, tl = _dd_add(nh[-1:], nl[-1:], h[-1:], l[-1:])
            nh[-1] = th[0]
            nl[-1] = tl[0]
        h, l = nh, nl
        n = half
    return float(h[0]), float(l[0])


def _dd_dot(ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray) -> Tuple[float, float]:
    ph, pl = _dd_mul(ah, al, bh, bl)
    return _dd_sum_vec(ph, pl)


def _dd_mgs_qr(X: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Two-pass Modified Gram-Schmidt QR in 106-bit double-double (`X: [m, r]` with `m >= r`)."""
    m, r = int(X.shape[0]), int(X.shape[1])
    if m < r or r <= 0:
        return None
    Qh = np.zeros((m, r), dtype=np.float64)
    Ql = np.zeros((m, r), dtype=np.float64)
    Rh = np.zeros((r, r), dtype=np.float64)
    Rl = np.zeros((r, r), dtype=np.float64)
    for j in range(r):
        vh = np.array(X[:, j], dtype=np.float64, copy=True)
        vl = np.zeros((m,), dtype=np.float64)
        for _ in range(2):
            for i in range(j):
                dh, dl = _dd_dot(Qh[:, i], Ql[:, i], vh, vl)
                if not (math.isfinite(dh) and math.isfinite(dl)):
                    return None
                Rh[i, j], Rl[i, j] = _dd_add(float(Rh[i, j]), float(Rl[i, j]), dh, dl)
                ph, pl = _dd_mul(Qh[:, i], Ql[:, i], dh, dl)
                vh, vl = _dd_add(vh, vl, -ph, -pl)
        n2h, n2l = _dd_dot(vh, vl, vh, vl)
        if not (math.isfinite(n2h) and math.isfinite(n2l)) or n2h <= 0.0:
            return None
        nh, nl = _dd_sqrt_scalar(n2h, n2l)
        if not (math.isfinite(nh) and math.isfinite(nl)) or nh <= 0.0:
            return None
        Rh[j, j], Rl[j, j] = nh, nl
        invh, invl = _dd_div_scalar(1.0, 0.0, nh, nl)
        qh, ql = _dd_mul(vh, vl, invh, invl)
        if not (np.all(np.isfinite(qh)) and np.all(np.isfinite(ql))):
            return None
        Qh[:, j] = qh
        Ql[:, j] = ql
    return Qh, Ql, Rh, Rl


def _dd_jacobi_svd_square(
    Ch: np.ndarray, Cl: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """One-sided Jacobi SVD in 106-bit double-double for small square `r x r` cores (`r <= 64`)."""
    r = int(Ch.shape[0])
    Wh = np.array(Ch, dtype=np.float64, copy=True)
    Wl = np.array(Cl, dtype=np.float64, copy=True)
    Vh = np.eye(r, dtype=np.float64)
    Vl = np.zeros((r, r), dtype=np.float64)
    for _ in range(32):
        any_rot = False
        for p in range(r - 1):
            for q in range(p + 1, r):
                apph, appl = _dd_dot(Wh[:, p], Wl[:, p], Wh[:, p], Wl[:, p])
                aqqh, aqql = _dd_dot(Wh[:, q], Wl[:, q], Wh[:, q], Wl[:, q])
                apqh, apql = _dd_dot(Wh[:, p], Wl[:, p], Wh[:, q], Wl[:, q])
                if not (math.isfinite(apph) and math.isfinite(aqqh) and math.isfinite(apqh)):
                    return None
                if apph <= 0.0 or aqqh <= 0.0:
                    continue
                if apqh * apqh <= 1e-56 * apph * aqqh:
                    continue
                any_rot = True
                diffh, diffl = _dd_add(aqqh, aqql, -apph, -appl)
                tauh, taul = _dd_div_scalar(diffh, diffl, 2.0 * apqh, 2.0 * apql)
                t2h, t2l = _dd_mul(tauh, taul, tauh, taul)
                o2h, o2l = _dd_add(1.0, 0.0, t2h, t2l)
                sqh, sql = _dd_sqrt_scalar(o2h, o2l)
                if tauh >= 0.0:
                    denh, denl = _dd_add(tauh, taul, sqh, sql)
                    th, tl = _dd_div_scalar(1.0, 0.0, denh, denl)
                else:
                    denh, denl = _dd_add(-tauh, -taul, sqh, sql)
                    th, tl = _dd_div_scalar(-1.0, 0.0, denh, denl)
                tsqh, tsql = _dd_mul(th, tl, th, tl)
                c2h, c2l = _dd_add(1.0, 0.0, tsqh, tsql)
                csqh, csql = _dd_sqrt_scalar(c2h, c2l)
                ch, cl = _dd_div_scalar(1.0, 0.0, csqh, csql)
                sh, sl = _dd_mul(th, tl, ch, cl)
                # Rotate columns (p, q) of W and V
                wph, wpl = Wh[:, p].copy(), Wl[:, p].copy()
                wqh, wql = Wh[:, q].copy(), Wl[:, q].copy()
                a1h, a1l = _dd_mul(ch, cl, wph, wpl)
                b1h, b1l = _dd_mul(sh, sl, wqh, wql)
                Wh[:, p], Wl[:, p] = _dd_add(a1h, a1l, -b1h, -b1l)
                a2h, a2l = _dd_mul(sh, sl, wph, wpl)
                b2h, b2l = _dd_mul(ch, cl, wqh, wql)
                Wh[:, q], Wl[:, q] = _dd_add(a2h, a2l, b2h, b2l)

                vph, vpl = Vh[:, p].copy(), Vl[:, p].copy()
                vqh, vql = Vh[:, q].copy(), Vl[:, q].copy()
                va1h, va1l = _dd_mul(ch, cl, vph, vpl)
                vb1h, vb1l = _dd_mul(sh, sl, vqh, vql)
                Vh[:, p], Vl[:, p] = _dd_add(va1h, va1l, -vb1h, -vb1l)
                va2h, va2l = _dd_mul(sh, sl, vph, vpl)
                vb2h, vb2l = _dd_mul(ch, cl, vqh, vql)
                Vh[:, q], Vl[:, q] = _dd_add(va2h, va2l, vb2h, vb2l)
        if not any_rot:
            break

    sh_vec = np.zeros((r,), dtype=np.float64)
    sl_vec = np.zeros((r,), dtype=np.float64)
    Uch = np.zeros((r, r), dtype=np.float64)
    Ucl = np.zeros((r, r), dtype=np.float64)
    for k in range(r):
        n2h, n2l = _dd_dot(Wh[:, k], Wl[:, k], Wh[:, k], Wl[:, k])
        if not (math.isfinite(n2h) and math.isfinite(n2l)) or n2h <= 0.0:
            return None
        nh, nl = _dd_sqrt_scalar(n2h, n2l)
        if not (math.isfinite(nh) and math.isfinite(nl)) or nh <= 0.0:
            return None
        sh_vec[k], sl_vec[k] = nh, nl
        invh, invl = _dd_div_scalar(1.0, 0.0, nh, nl)
        Uch[:, k], Ucl[:, k] = _dd_mul(Wh[:, k], Wl[:, k], invh, invl)
    order = np.argsort(-sh_vec, kind="mergesort")
    sh_vec = sh_vec[order]
    sl_vec = sl_vec[order]
    Uch = Uch[:, order]
    Ucl = Ucl[:, order]
    Vtch = Vh[:, order].T.copy()
    Vtcl = Vl[:, order].T.copy()
    return Uch, Ucl, sh_vec, sl_vec, Vtch, Vtcl


def _dd_refine_and_certify_lowrank_svd(
    B_bal: np.ndarray,
    A_bal: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Refine `(B_bal @ A_bal)` thin SVD in 106-bit double-double and certify FP64 triplets via Weyl residuals.

    Returns `(U, s_unit, Vt)` ONLY when:
      1. `r <= min(m, n, 64)` and full 106-bit MGS QR + Jacobi SVD succeeds with all finite entries.
      2. Every mode satisfies `s_i / comp_abs_sum_i >= MIN_DD_VERIFIED_MOE_MODE_RESOLUTION` (`1e-9`).
      3. Final FP64 `U` and `Vt` are orthonormal to `<= 1e-12` in 106-bit arithmetic.
      4. Direct 106-bit singular-triplet residuals against ORIGINAL `(B_bal, A_bal)` satisfy
         `max(||B_bal @ (A_bal @ v_i) - s_i u_i||_2, ||A_bal.T @ (B_bal.T @ u_i) - s_i v_i||_2) / s_i
          <= MAX_DD_VERIFIED_TRIPLET_REL_RESIDUAL` (`1e-7`) for EVERY mode.
    Otherwise returns `None` (caller fails closed).
    """
    m, r_act = int(B_bal.shape[0]), int(B_bal.shape[1])
    n = int(A_bal.shape[1])
    if r_act <= 0 or r_act > 64 or m < r_act or n < r_act:
        return None
    qr_b = _dd_mgs_qr(B_bal)
    if qr_b is None:
        return None
    Qbh, Qbl, Rbh, Rbl = qr_b
    qr_a = _dd_mgs_qr(A_bal.T)
    if qr_a is None:
        return None
    Qah, Qal, Rah, Ral = qr_a

    # 106-bit core = Rb @ Ra.T
    Ch = np.zeros((r_act, r_act), dtype=np.float64)
    Cl = np.zeros((r_act, r_act), dtype=np.float64)
    for k in range(r_act):
        ph, pl = _dd_mul(Rbh[:, k : k + 1], Rbl[:, k : k + 1], Rah[:, k : k + 1].T, Ral[:, k : k + 1].T)
        Ch, Cl = _dd_add(Ch, Cl, ph, pl)
    if not (np.all(np.isfinite(Ch)) and np.all(np.isfinite(Cl))):
        return None

    jsvd = _dd_jacobi_svd_square(Ch, Cl)
    if jsvd is None:
        return None
    Uch, Ucl, sh_vec, _sl_vec, Vtch, Vtcl = jsvd

    # Lift back in 106-bit and round ONCE to FP64: U = Qb @ Uc, Vt = Vtc @ Qa.T
    Uh = np.zeros((m, r_act), dtype=np.float64)
    Ul = np.zeros((m, r_act), dtype=np.float64)
    for k in range(r_act):
        ph, pl = _dd_mul(Qbh[:, k : k + 1], Qbl[:, k : k + 1], Uch[k : k + 1, :], Ucl[k : k + 1, :])
        Uh, Ul = _dd_add(Uh, Ul, ph, pl)
    Vth = np.zeros((r_act, n), dtype=np.float64)
    Vtl = np.zeros((r_act, n), dtype=np.float64)
    for k in range(r_act):
        ph, pl = _dd_mul(Vtch[:, k : k + 1], Vtcl[:, k : k + 1], Qah[:, k : k + 1].T, Qal[:, k : k + 1].T)
        Vth, Vtl = _dd_add(Vth, Vtl, ph, pl)
    if not (np.all(np.isfinite(Uh)) and np.all(np.isfinite(Vth)) and np.all(np.isfinite(sh_vec))):
        return None

    U_out = np.asarray(Uh, dtype=np.float64)
    Vt_out = np.asarray(Vth, dtype=np.float64)
    s_out = np.asarray(sh_vec, dtype=np.float64)

    # Check refined resolution floor (>= 1e-9) against original balanced factors
    b_col_norms = np.array([_vec_norm_f64(B_bal[:, j]) for j in range(r_act)], dtype=np.float64)
    a_row_norms = np.array([_vec_norm_f64(A_bal[j, :]) for j in range(r_act)], dtype=np.float64)
    left_abs = (np.abs(U_out).T @ np.abs(B_bal)) @ a_row_norms
    right_abs = (np.abs(Vt_out) @ np.abs(A_bal).T) @ b_col_norms
    comp_abs = np.maximum(left_abs, right_abs)
    for i in range(r_act):
        cas = float(comp_abs[i])
        sv = float(s_out[i])
        if cas > 0.0 and sv < MIN_DD_VERIFIED_MOE_MODE_RESOLUTION * cas:
            return None
        if sv <= 0.0:
            return None

    # Independently certify 106-bit orthonormality of the RETURNED FP64 U and Vt
    zm = np.zeros((m,), dtype=np.float64)
    zn = np.zeros((n,), dtype=np.float64)
    for i in range(r_act):
        for j in range(i, r_act):
            target = 1.0 if i == j else 0.0
            gu_h, _ = _dd_dot(U_out[:, i], zm, U_out[:, j], zm)
            gv_h, _ = _dd_dot(Vt_out[i, :], zn, Vt_out[j, :], zn)
            if abs(gu_h - target) > 1e-12 or abs(gv_h - target) > 1e-12:
                return None

    # Independently certify 106-bit Weyl singular-triplet residuals directly against ORIGINAL (B_bal, A_bal)
    for i in range(r_act):
        sv = float(s_out[i])
        u_i = U_out[:, i]
        v_i = Vt_out[i, :]
        # M @ v_i = B_bal @ (A_bal @ v_i) in 106-bit
        mvh = np.zeros((m,), dtype=np.float64)
        mvl = np.zeros((m,), dtype=np.float64)
        for j in range(r_act):
            t_h, t_l = _dd_dot(A_bal[j, :], zn, v_i, zn)
            ph, pl = _dd_mul(B_bal[:, j], zm, t_h, t_l)
            mvh, mvl = _dd_add(mvh, mvl, ph, pl)
        su_h, su_l = _dd_two_prod(sv, u_i)
        rl_h, rl_l = _dd_add(mvh, mvl, -su_h, -su_l)
        rl2_h, _ = _dd_dot(rl_h, rl_l, rl_h, rl_l)
        if not math.isfinite(rl2_h) or rl2_h < 0.0:
            return None
        if math.sqrt(rl2_h) > MAX_DD_VERIFIED_TRIPLET_REL_RESIDUAL * sv:
            return None

        # M^T @ u_i = A_bal.T @ (B_bal.T @ u_i) in 106-bit
        mtuh = np.zeros((n,), dtype=np.float64)
        mtul = np.zeros((n,), dtype=np.float64)
        for j in range(r_act):
            t_h, t_l = _dd_dot(B_bal[:, j], zm, u_i, zm)
            ph, pl = _dd_mul(A_bal[j, :], zn, t_h, t_l)
            mtuh, mtul = _dd_add(mtuh, mtul, ph, pl)
        sv_h, sv_l = _dd_two_prod(sv, v_i)
        rr_h, rr_l = _dd_add(mtuh, mtul, -sv_h, -sv_l)
        rr2_h, _ = _dd_dot(rr_h, rr_l, rr_h, rr_l)
        if not math.isfinite(rr2_h) or rr2_h < 0.0:
            return None
        if math.sqrt(rr2_h) > MAX_DD_VERIFIED_TRIPLET_REL_RESIDUAL * sv:
            return None

    return U_out, s_out, Vt_out


def _exact_lowrank_svd_with_exp(
    B: np.ndarray,
    A: np.ndarray,
    scale: float = 1.0,
    scale_exp: int = 0,
    *,
    allow_dd_borderline_cert: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Internal exponent-carrying low-rank QR-SVD returning `(U, s_unit, Vt, exp_shift, dust_mask)` with global + per-mode cancellation guards."""
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    if B64.ndim != 2 or A64.ndim != 2 or B64.shape[1] != A64.shape[0]:
        raise LoRAExtractorError(f"Incompatible low-rank factor shapes: B={B64.shape}, A={A64.shape}")
    if not (np.all(np.isfinite(B64)) and np.all(np.isfinite(A64)) and np.isfinite(scale)):
        raise LoRAExtractorError("Non-finite values encountered in LoRA factor matrices or scale")
    m, r = B64.shape
    n = A64.shape[1]
    if r == 0 or m == 0 or n == 0:
        return (
            np.zeros((m, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, n), dtype=np.float64),
            0,
            np.zeros((0,), dtype=bool),
        )
    B_bal, A_bal, tot_shift, term_norm_sum = _balance_lowrank_factors_frexp(B64, A64, float(scale), scale_exp=int(scale_exp))
    if B_bal is None or A_bal is None:
        k = min(m, n, r)
        return (
            np.eye(m, k, dtype=np.float64),
            np.zeros((k,), dtype=np.float64),
            np.eye(k, n, dtype=np.float64),
            0,
            np.ones((k,), dtype=bool),
        )
    Qb, Rb = np.linalg.qr(B_bal, mode="reduced")
    Qa, Ra = np.linalg.qr(A_bal.T, mode="reduced")
    core = Rb @ Ra.T
    Uc, s_unit, Vtc = np.linalg.svd(core, full_matrices=False)
    core_norm = _vec_norm_f64(s_unit)
    if term_norm_sum > 0.0 and core_norm < MIN_CERTIFIABLE_CANCELLATION_RATIO * term_norm_sum:
        raise LoRAExtractorError(
            f"Catastrophic cancellation in low-rank product "
            f"(||scale*B@A||_F / sum_j||b_j||||a_j|| = {core_norm / term_norm_sum:.3e} < {MIN_CERTIFIABLE_CANCELLATION_RATIO:.0e}); "
            f"FP64 spectrum cannot be certified"
        )
    U = Qb @ Uc
    Vt = Vtc @ Qa.T
    # Per-reported-mode componentwise QR/SVD resolution check from ORIGINAL balanced inputs (BEFORE QR/SVD):
    # Uses BOTH left envelope sum_j (|u_i|^T |b_j|) ||a_j||_2 and right envelope sum_j ||b_j||_2 (|a_j| |v_i|)
    # so neither a lost row in U nor a lost column in V can be projected away!
    # Catches ill-conditioned QR/SVD collapse (B=[[v,v+1],[v-1,v]], v=2^20..2^45, incl. s_min -> 0),
    # partial row/col cancellation masked by 2^55..2^200 blocks, while passing diag(2^400, 2^-400) (ratio=1.0).
    r_act = int(B_bal.shape[1])
    b_col_norms_orig = np.array([_vec_norm_f64(B_bal[:, j]) for j in range(r_act)], dtype=np.float64)
    a_row_norms_orig = np.array([_vec_norm_f64(A_bal[j, :]) for j in range(r_act)], dtype=np.float64)
    left_mode_abs = (np.abs(U).T @ np.abs(B_bal)) @ a_row_norms_orig
    right_mode_abs = (np.abs(Vt) @ np.abs(A_bal).T) @ b_col_norms_orig
    comp_abs_sum = np.maximum(left_mode_abs, right_mode_abs)
    first_fail: Optional[Tuple[int, float]] = None
    for i in range(len(s_unit)):
        cas = float(comp_abs_sum[i])
        sv = float(s_unit[i])
        if cas > 0.0 and sv < MIN_CERTIFIABLE_MODE_RESOLUTION * cas:
            first_fail = (i, sv / cas)
            break
    if first_fail is not None:
        fail_idx, fail_ratio = first_fail
        if allow_dd_borderline_cert and fail_ratio >= 0.5 * MIN_DD_VERIFIED_MOE_MODE_RESOLUTION:
            dd_res = _dd_refine_and_certify_lowrank_svd(B_bal, A_bal)
            if dd_res is not None:
                U_dd, s_dd, Vt_dd = dd_res
                return U_dd, s_dd, Vt_dd, tot_shift, np.zeros(len(s_dd), dtype=bool)
        raise LoRAExtractorError(
            f"Uncertifiable FP64 QR/SVD resolution on mode[{fail_idx}] of low-rank product "
            f"(sigma/comp_abs_sum = {fail_ratio:.3e} < {MIN_CERTIFIABLE_MODE_RESOLUTION:.0e}); "
            f"FP64 spectrum cannot be certified"
        )
    # Tag true rank-deficiency dust (orthogonal to every active rank-1 term) vs genuine small modes
    P_mode = Uc.T @ Rb
    Q_mode = Vtc @ Ra
    s_top = float(s_unit[0]) if s_unit.size > 0 else 0.0
    dust_mask = np.zeros(len(s_unit), dtype=bool)
    if s_top > 0.0 and len(s_unit) > 1:
        b_col_norms = np.array([_vec_norm_f64(Rb[:, j]) for j in range(r_act)], dtype=np.float64)
        a_row_norms = np.array([_vec_norm_f64(Ra[:, j]) for j in range(r_act)], dtype=np.float64)
        active = (b_col_norms > 0.0) & (a_row_norms > 0.0)
        if np.any(active):
            p_abs = np.abs(P_mode[:, active])
            q_abs = np.abs(Q_mode[:, active])
            orth_any = (p_abs <= 1e-12 * b_col_norms[active][None, :]) | (q_abs <= 1e-12 * a_row_norms[active][None, :])
            all_orth = np.all(orth_any, axis=1)
        else:
            all_orth = np.ones(len(s_unit), dtype=bool)
        for i in range(1, len(s_unit)):
            if float(s_unit[i]) <= 1e-13 * s_top and bool(all_orth[i]):
                dust_mask[i] = True
    return U, s_unit, Vt, tot_shift, dust_mask


def exact_lowrank_svd(
    B: np.ndarray,
    A: np.ndarray,
    scale: float = 1.0,
    *,
    scale_exp: int = 0,
    allow_dd_borderline_cert: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 thin SVD of `M = (scale * 2**scale_exp) * B @ A` (`B:[m,r]`, `A:[r,n]`) in `O((m+n)r^2)` via exponent-balanced QR.

    Certifiable domain (fails closed with `LoRAExtractorError` outside):
      - Active rank-term binary exponent spread `<= MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD` (1000 bits).
      - Global Frobenius cancellation `>= MIN_CERTIFIABLE_CANCELLATION_RATIO` (1e-10) and per-reported-mode
        two one-sided QR/SVD resolution checks from the original balanced factors:
        `sigma_i / max(sum_j(|u_i|^T|b_j|)||a_j||_2, sum_j||b_j||_2(|a_j||v_i|)) >= MIN_CERTIFIABLE_MODE_RESOLUTION` (1e-8).
      - When `allow_dd_borderline_cert=True` (scoped strictly to Tinker 3D shared-factor MoE experts), borderline modes
        down to `MIN_DD_VERIFIED_MOE_MODE_RESOLUTION` (1e-9) are recomputed in 106-bit double-double arithmetic and
        accepted ONLY if the returned FP64 singular triplets pass an independent 106-bit orthonormality (`<= 1e-12`) and
        direct Weyl residual certificate (`<= MAX_DD_VERIFIED_TRIPLET_REL_RESIDUAL`, `1e-7`) against original `(B, A)`.
      - Exact zero columns/rows and bitwise-duplicate zero-cancellation rank-1 factors (e.g. `B=ones((m,r)), A=I`)
        are structurally reduced prior to QR; general non-trivial numerical rank deficiency indistinguishable from
        `O(eps64)` modes in FP64 (e.g. `det=1` `B=[[v,v+1],[v-1,v]]`) is rejected fail-closed.
      - Final singular values must be representable in IEEE-754 FP64 without unrepresentable overflow/underflow.
    """
    U, s_unit, Vt, tot_shift, dust_mask = _exact_lowrank_svd_with_exp(
        B, A, scale=scale, scale_exp=scale_exp, allow_dd_borderline_cert=allow_dd_borderline_cert
    )
    s_out = _ldexp_singular_values_checked(s_unit, tot_shift, context="exact_lowrank_svd singular value", dust_mask=dust_mask)
    return U, s_out, Vt


def _check_dense_svd_budget(m: int, n: int, *, max_dense_elements: int, context: str) -> None:
    if m * n > max_dense_elements:
        raise LoRAExtractorError(
            f"Dense {context} matrix {m}x{n} ({m * n:,} FP64 elements) exceeds "
            f"max_dense_elements={max_dense_elements:,}; raise --max-dense-elements explicitly to proceed"
        )


def _hadamard_mul_with_exp(X: np.ndarray, Y: np.ndarray, *, context: str) -> Tuple[np.ndarray, int, bool]:
    """Exact exponent-carrying elementwise product `X * Y = Z_unit * 2**e_shift` with zero intermediate underflow/overflow."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if not (np.all(np.isfinite(X64)) and np.all(np.isfinite(Y64))):
        raise LoRAExtractorError(f"Non-finite values in {context}")
    out_shape = np.broadcast_shapes(X64.shape, Y64.shape)
    Xb, Yb = np.broadcast_to(X64, out_shape), np.broadcast_to(Y64, out_shape)
    nz = (Xb != 0.0) & (Yb != 0.0)
    if not np.any(nz):
        return np.zeros(out_shape, dtype=np.float64), 0, True
    Xm, Xe = np.frexp(Xb[nz])
    Ym, Ye = np.frexp(Yb[nz])
    Pm = Xm * Ym
    Pe = Xe.astype(np.int64) + Ye.astype(np.int64)
    e_max = int(np.max(Pe))
    e_min = int(np.min(Pe))
    if (e_max - e_min) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
        raise LoRAExtractorError(
            f"{context} Hadamard product exponent spread ({e_max - e_min} bits) exceeds certifiable "
            f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
        )
    Z_unit = np.zeros(out_shape, dtype=np.float64)
    Z_unit[nz] = np.ldexp(Pm, (Pe - e_max).astype(np.int32))
    return Z_unit, e_max, False


def _check_matmul_no_subnormal_underflow(Bu: np.ndarray, Au: np.ndarray, *, context: str) -> None:
    """Fail closed if any overlapping nonzero `(Bu[i,p], Au[p,j])` product would underflow below FP64 normal range."""
    nz_b = Bu != 0.0
    nz_a = Au != 0.0
    if not (np.any(nz_b) and np.any(nz_a)):
        return
    eb_min = math.frexp(float(np.min(np.abs(Bu[nz_b]))))[1]
    ea_min = math.frexp(float(np.min(np.abs(Au[nz_a]))))[1]
    if eb_min + ea_min >= -1000:
        return
    # Exact per-rank-term check for any overlapping pair whose product drops below FP64 normal floor (-1020)
    r = Bu.shape[1]
    for p in range(r):
        col_nz = nz_b[:, p]
        row_nz = nz_a[p, :]
        if np.any(col_nz) and np.any(row_nz):
            ec = math.frexp(float(np.min(np.abs(Bu[col_nz, p]))))[1]
            er = math.frexp(float(np.min(np.abs(Au[p, row_nz]))))[1]
            if ec + er < -1020:
                raise LoRAExtractorError(
                    f"{context} contraction product underflows IEEE-754 FP64 normal range (min binary exp {ec + er})"
                )


def _check_mode_vs_exp_comp_abs(
    s_u: np.ndarray,
    e_s: int,
    comp_abs: np.ndarray,
    e_comp: int,
    *,
    context: str,
) -> None:
    """Exponent-safe per-mode resolution check comparing `s_u * 2**e_s` against `comp_abs * 2**e_comp`."""
    exp_diff = int(e_s) - int(e_comp)
    for idx in range(len(s_u)):
        cas_i = float(comp_abs[idx])
        sv_i = float(s_u[idx])
        if cas_i <= 0.0:
            continue
        if sv_i <= 0.0:
            raise LoRAExtractorError(
                f"Uncertifiable FP64 resolution on mode[{idx}] of {context} "
                f"(sigma/comp_abs_sum = 0.000e+00 < {MIN_CERTIFIABLE_MODE_RESOLUTION:.0e})"
            )
        sm, se = math.frexp(sv_i)
        cm, ce = math.frexp(cas_i)
        ratio_exp = (se + exp_diff) - ce
        if ratio_exp < -40:
            ratio = 0.0
        elif ratio_exp > 40:
            ratio = float("inf")
        else:
            ratio = math.ldexp(sm / cm, ratio_exp)
        if ratio < MIN_CERTIFIABLE_MODE_RESOLUTION:
            raise LoRAExtractorError(
                f"Uncertifiable FP64 resolution on mode[{idx}] of {context} "
                f"(sigma/comp_abs_sum = {ratio:.3e} < {MIN_CERTIFIABLE_MODE_RESOLUTION:.0e}); "
                f"FP64 spectrum cannot be certified"
            )


def _array_nonzero_exp_spread(arr: np.ndarray, *, context: str) -> Tuple[int, bool]:
    """Return `(e_max - e_min, is_zero)` for finite array `arr`; raises on non-finite."""
    X = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise LoRAExtractorError(f"Non-finite values in {context}")
    nz = X != 0.0
    if not np.any(nz):
        return 0, True
    nz_abs = np.abs(X[nz])
    e_max = math.frexp(float(np.max(nz_abs)))[1]
    e_min = math.frexp(float(np.min(nz_abs)))[1]
    return int(e_max - e_min), False


def _add_entrywise_exp(
    acc_m: np.ndarray,
    acc_e: np.ndarray,
    term_m: np.ndarray,
    term_e: np.ndarray,
    *,
    context: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact elementwise addition of `(term_m * 2**term_e)` into `(acc_m * 2**acc_e)` with int64 exponents."""
    nz_t = term_m != 0.0
    if not np.any(nz_t):
        return acc_m, acc_e
    nz_a = acc_m != 0.0
    both = nz_a & nz_t
    only_t = (~nz_a) & nz_t
    if np.any(only_t):
        acc_m = acc_m.copy()
        acc_e = acc_e.copy()
        acc_m[only_t] = term_m[only_t]
        acc_e[only_t] = term_e[only_t]
    if np.any(both):
        if not np.any(only_t):
            acc_m = acc_m.copy()
            acc_e = acc_e.copy()
        ea = acc_e[both]
        et = term_e[both]
        diff = np.abs(ea - et)
        max_diff = int(np.max(diff))
        if max_diff > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
            raise LoRAExtractorError(
                f"{context} colliding term exponent spread ({max_diff} bits) exceeds certifiable "
                f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
            )
        e_hi = np.maximum(ea, et)
        s_val = np.ldexp(acc_m[both], (ea - e_hi).astype(np.int32)) + np.ldexp(
            term_m[both], (et - e_hi).astype(np.int32)
        )
        sm, se = np.frexp(s_val)
        acc_m[both] = sm
        acc_e[both] = np.where(sm != 0.0, e_hi + se.astype(np.int64), 0)
    return acc_m, acc_e


def _hadamard_entrywise_exp(
    m1: np.ndarray,
    e1: np.ndarray,
    m2: np.ndarray,
    e2: np.ndarray,
    *,
    context: str,
) -> Tuple[np.ndarray, int, bool]:
    """Exact elementwise Hadamard product of `(m1 * 2**e1) * (m2 * 2**e2)` -> `(Z_unit, e_max, is_zero)`."""
    nz = (m1 != 0.0) & (m2 != 0.0)
    if not np.any(nz):
        return np.zeros_like(m1, dtype=np.float64), 0, True
    pm = m1[nz] * m2[nz]
    pe = e1[nz].astype(np.int64) + e2[nz].astype(np.int64)
    pm_n, pe_d = np.frexp(pm)
    pe_n = pe + pe_d.astype(np.int64)
    e_max = int(np.max(pe_n))
    e_min = int(np.min(pe_n))
    if (e_max - e_min) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
        raise LoRAExtractorError(
            f"{context} Hadamard product exponent spread ({e_max - e_min} bits) exceeds certifiable "
            f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
        )
    Z_unit = np.zeros_like(m1, dtype=np.float64)
    Z_unit[nz] = np.ldexp(pm_n, (pe_n - e_max).astype(np.int32))
    return Z_unit, e_max, False


def _matmul_entrywise_exp(
    B: np.ndarray,
    A: np.ndarray,
    *,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Exact exponent-preserving `(B @ A, |B| @ |A|)` in per-entry `(mantissa, int64 exponent)` representation."""
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    m, r = int(B64.shape[0]), int(B64.shape[1])
    n = int(A64.shape[1])
    sp_b, zb = _array_nonzero_exp_spread(B64, context=f"{context} B")
    sp_a, za = _array_nonzero_exp_spread(A64, context=f"{context} A")
    if zb or za or r == 0 or m == 0 or n == 0:
        zm = np.zeros((m, n), dtype=np.float64)
        ze = np.zeros((m, n), dtype=np.int64)
        return zm, ze, zm, ze, True
    if sp_b + sp_a <= 900:
        B_u, e_b, _ = _normalize_factor_exp(B64, context=f"{context} B")
        A_u, e_a, _ = _normalize_factor_exp(A64, context=f"{context} A")
        M_u = B_u @ A_u
        M_abs = np.abs(B_u) @ np.abs(A_u)
        mm, me = np.frexp(M_u)
        am, ae = np.frexp(M_abs)
        shift = int(e_b + e_a)
        me64 = np.where(mm != 0.0, me.astype(np.int64) + shift, 0)
        ae64 = np.where(am != 0.0, ae.astype(np.int64) + shift, 0)
        return mm, me64, am, ae64, (not np.any(mm != 0.0))
    bm, be = np.frexp(B64)
    am_in, ae_in = np.frexp(A64)
    be64 = be.astype(np.int64)
    ae64_in = ae_in.astype(np.int64)
    acc_m = np.zeros((m, n), dtype=np.float64)
    acc_e = np.zeros((m, n), dtype=np.int64)
    abs_m = np.zeros((m, n), dtype=np.float64)
    abs_e = np.zeros((m, n), dtype=np.int64)
    for j in range(r):
        bj = bm[:, j]
        aj = am_in[j, :]
        if not (np.any(bj != 0.0) and np.any(aj != 0.0)):
            continue
        pm = bj[:, None] * aj[None, :]
        pe = be64[:, j : j + 1] + ae64_in[j : j + 1, :]
        pm_n, pe_d = np.frexp(pm)
        pe_n = np.where(pm_n != 0.0, pe + pe_d.astype(np.int64), 0)
        acc_m, acc_e = _add_entrywise_exp(acc_m, acc_e, pm_n, pe_n, context=context)
        abs_m, abs_e = _add_entrywise_exp(abs_m, abs_e, np.abs(pm_n), pe_n, context=f"{context} abs")
    return acc_m, acc_e, abs_m, abs_e, (not np.any(acc_m != 0.0))


def _orient_tucker_factor(arr: np.ndarray, core_rank: int, *, context: str) -> np.ndarray:
    """Validate and orient a 2D Tucker factor to canonical PEFT/LyCORIS `(core_rank, dim)` layout.

    Prefers axis 0 == `core_rank` (exact PEFT/LyCORIS `make_weight_cp` orientation, including square
    `(r, r)` factors), transposes `(dim, core_rank)` when only axis 1 matches `core_rank`, and fails
    closed on non-2D or incompatible shapes.
    """
    A64 = np.asarray(arr, dtype=np.float64)
    if A64.ndim != 2 or core_rank <= 0:
        raise LoRAExtractorError(
            f"Invalid {context} shape {A64.shape} for Tucker core rank {core_rank}"
        )
    if A64.shape[0] == core_rank:
        return A64
    if A64.shape[1] == core_rank:
        return A64.T
    raise LoRAExtractorError(
        f"{context} shape {A64.shape} does not match Tucker core rank {core_rank}"
    )


def _tucker_3factor_entrywise_exp(
    t_core: np.ndarray,
    wa: np.ndarray,
    wb: np.ndarray,
    *,
    max_dense_elements: int,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Exact exponent-preserving `einsum('ij...,ip,jr->pr...', t_core, wa, wb)` in per-entry `(mantissa, int64 exp)` form."""
    T64 = np.asarray(t_core, dtype=np.float64)
    if T64.ndim < 2 or int(T64.shape[0]) <= 0 or int(T64.shape[1]) <= 0:
        raise LoRAExtractorError(f"Invalid {context} core shape {T64.shape}")
    Wa64 = _orient_tucker_factor(wa, int(T64.shape[0]), context=f"{context} w_a")
    Wb64 = _orient_tucker_factor(wb, int(T64.shape[1]), context=f"{context} w_b")
    sp_t, z_t = _array_nonzero_exp_spread(T64, context=f"{context} core")
    sp_wa, z_wa = _array_nonzero_exp_spread(Wa64, context=f"{context} w_a")
    sp_wb, z_wb = _array_nonzero_exp_spread(Wb64, context=f"{context} w_b")
    out_m = int(Wa64.shape[1])
    in_r = int(Wb64.shape[1])
    k_shape = tuple(int(x) for x in T64.shape[2:])
    k_prod = int(np.prod(k_shape)) if k_shape else 1
    in_n = in_r * k_prod
    _check_dense_svd_budget(out_m, in_n, max_dense_elements=max_dense_elements, context=context)
    if z_t or z_wa or z_wb:
        zm = np.zeros((out_m, in_n), dtype=np.float64)
        ze = np.zeros((out_m, in_n), dtype=np.int64)
        return zm, ze, zm, ze, True
    if sp_t + sp_wa + sp_wb <= 900:
        t_u, e_t, _ = _normalize_factor_exp(T64, context=f"{context} core")
        wa_u, e_wa, _ = _normalize_factor_exp(Wa64, context=f"{context} w_a")
        wb_u, e_wb, _ = _normalize_factor_exp(Wb64, context=f"{context} w_b")
        out = np.einsum("ij...,ip,jr->pr...", t_u, wa_u, wb_u).reshape(out_m, in_n)
        out_abs = np.einsum("ij...,ip,jr->pr...", np.abs(t_u), np.abs(wa_u), np.abs(wb_u)).reshape(out_m, in_n)
        mm, me = np.frexp(out)
        am, ae = np.frexp(out_abs)
        shift = int(e_t + e_wa + e_wb)
        me64 = np.where(mm != 0.0, me.astype(np.int64) + shift, 0)
        ae64 = np.where(am != 0.0, ae.astype(np.int64) + shift, 0)
        return mm, me64, am, ae64, (not np.any(mm != 0.0))
    # Extreme-spread exact per-entry exponent-preserving Tucker contraction (zero intermediate underflow!)
    r_i, r_j = int(T64.shape[0]), int(T64.shape[1])
    T_flat = T64.reshape(r_i, r_j, k_prod)
    tm, te = np.frexp(T_flat)
    wam, wae = np.frexp(Wa64)
    wbm, wbe = np.frexp(Wb64)
    te64, wae64, wbe64 = te.astype(np.int64), wae.astype(np.int64), wbe.astype(np.int64)
    acc_m = np.zeros((out_m, in_r, k_prod), dtype=np.float64)
    acc_e = np.zeros((out_m, in_r, k_prod), dtype=np.int64)
    abs_m = np.zeros((out_m, in_r, k_prod), dtype=np.float64)
    abs_e = np.zeros((out_m, in_r, k_prod), dtype=np.int64)
    for i in range(r_i):
        wi_m = wam[i, :]
        if not np.any(wi_m != 0.0):
            continue
        wi_e = wae64[i, :]
        for j in range(r_j):
            tij_m = tm[i, j, :]
            wj_m = wbm[j, :]
            if not (np.any(tij_m != 0.0) and np.any(wj_m != 0.0)):
                continue
            tij_e = te64[i, j, :]
            wj_e = wbe64[j, :]
            pm = (wi_m[:, None, None] * wj_m[None, :, None]) * tij_m[None, None, :]
            pe = (wi_e[:, None, None] + wj_e[None, :, None]) + tij_e[None, None, :]
            pm_n, pe_d = np.frexp(pm)
            pe_n = np.where(pm_n != 0.0, pe + pe_d.astype(np.int64), 0)
            acc_m, acc_e = _add_entrywise_exp(acc_m, acc_e, pm_n, pe_n, context=context)
            abs_m, abs_e = _add_entrywise_exp(abs_m, abs_e, np.abs(pm_n), pe_n, context=f"{context} abs")
    acc_m = acc_m.reshape(out_m, in_n)
    acc_e = acc_e.reshape(out_m, in_n)
    abs_m = abs_m.reshape(out_m, in_n)
    abs_e = abs_e.reshape(out_m, in_n)
    return acc_m, acc_e, abs_m, abs_e, (not np.any(acc_m != 0.0))


def _check_entrywise_exp_no_cancellation(
    val_m: np.ndarray,
    val_e: np.ndarray,
    abs_m: np.ndarray,
    abs_e: np.ndarray,
    *,
    active_mask: Optional[np.ndarray] = None,
    context: str,
) -> None:
    """Fail closed if ANY active entry with nonzero absolute envelope rounds to zero or loses >8 digits to cancellation.

    Runs BEFORE outer factor rescaling or projecting onto computed singular vectors, preventing lost rows/entries
    (e.g. M + 1 - M -> 0 in FP64) from escaping audit on either fast or wide contraction branches.
    """
    nz_abs = abs_m != 0.0
    if active_mask is not None:
        nz_abs = nz_abs & active_mask
    if not np.any(nz_abs):
        return
    lost_zero = nz_abs & (val_m == 0.0)
    if np.any(lost_zero):
        raise LoRAExtractorError(
            f"Entrywise catastrophic cancellation to zero in {context} "
            f"({int(np.sum(lost_zero))} active entry(s) with nonzero absolute envelope rounded to 0)"
        )
    vm = np.abs(val_m[nz_abs])
    ve = val_e[nz_abs].astype(np.int64)
    am = abs_m[nz_abs]
    ae = abs_e[nz_abs].astype(np.int64)
    exp_diff = ve - ae
    min_diff = int(np.min(exp_diff))
    if min_diff < -40:
        raise LoRAExtractorError(
            f"Entrywise catastrophic cancellation in {context} (min binary exponent loss {min_diff} bits)"
        )
    ratios = np.ldexp(vm / am, exp_diff.astype(np.int32))
    min_r = float(np.min(ratios))
    if min_r < MIN_CERTIFIABLE_MODE_RESOLUTION:
        raise LoRAExtractorError(
            f"Entrywise catastrophic cancellation in {context} "
            f"(min |val|/abs_env = {min_r:.3e} < {MIN_CERTIFIABLE_MODE_RESOLUTION:.0e})"
        )


def _tucker_2factor_contract_with_exp(
    t_core: np.ndarray,
    wb: np.ndarray,
    *,
    active_rows: Optional[np.ndarray] = None,
    context: str,
) -> Tuple[np.ndarray, int, np.ndarray, int, bool]:
    """Exact exponent-preserving `einsum('ij...,jr->ir...', t_core, wb).reshape(r_i, -1)` -> `(A_eff_u, e_a, A_abs_u, e_abs_a, is_zero)`."""
    T64 = np.asarray(t_core, dtype=np.float64)
    if T64.ndim < 2 or int(T64.shape[0]) <= 0 or int(T64.shape[1]) <= 0:
        raise LoRAExtractorError(f"Invalid {context} core shape {T64.shape}")
    r_i, r_j = int(T64.shape[0]), int(T64.shape[1])
    Wb64 = _orient_tucker_factor(wb, r_j, context=f"{context} wb")
    sp_t, z_t = _array_nonzero_exp_spread(T64, context=f"{context} core")
    sp_wb, z_wb = _array_nonzero_exp_spread(Wb64, context=f"{context} wb")
    in_r = int(Wb64.shape[1])
    k_shape = tuple(int(x) for x in T64.shape[2:])
    k_prod = int(np.prod(k_shape)) if k_shape else 1
    in_n = in_r * k_prod
    if z_t or z_wb:
        z = np.zeros((r_i, in_n), dtype=np.float64)
        return z, 0, z, 0, True
    act_mask = (
        np.broadcast_to(np.asarray(active_rows, dtype=bool).reshape(r_i, 1), (r_i, in_n))
        if active_rows is not None
        else None
    )
    if sp_t + sp_wb <= 900:
        t_u, e_t, _ = _normalize_factor_exp(T64, context=f"{context} core")
        wb_u, e_wb, _ = _normalize_factor_exp(Wb64, context=f"{context} wb")
        A_eff = np.einsum("ij...,jr->ir...", t_u, wb_u).reshape(r_i, in_n)
        A_abs = np.einsum("ij...,jr->ir...", np.abs(t_u), np.abs(wb_u)).reshape(r_i, in_n)
        ef_m, ef_e = np.frexp(A_eff)
        ab_m, ab_e = np.frexp(A_abs)
        _check_entrywise_exp_no_cancellation(
            ef_m, ef_e.astype(np.int64), ab_m, ab_e.astype(np.int64), active_mask=act_mask, context=context
        )
        if not np.any(A_eff != 0.0):
            return A_eff, 0, A_abs, 0, True
        e_sh = int(e_t + e_wb)
        return A_eff, e_sh, A_abs, e_sh, False
    # Extreme-spread exact per-entry exponent-preserving contraction (zero intermediate underflow!)
    T_flat = T64.reshape(r_i, r_j, k_prod)
    tm, te = np.frexp(T_flat)
    wm, we = np.frexp(Wb64)
    te64, we64 = te.astype(np.int64), we.astype(np.int64)
    acc_m = np.zeros((r_i, in_r, k_prod), dtype=np.float64)
    acc_e = np.zeros((r_i, in_r, k_prod), dtype=np.int64)
    abs_m = np.zeros((r_i, in_r, k_prod), dtype=np.float64)
    abs_e = np.zeros((r_i, in_r, k_prod), dtype=np.int64)
    for j in range(r_j):
        tj_m = tm[:, j, :]
        wj_m = wm[j, :]
        if not (np.any(tj_m != 0.0) and np.any(wj_m != 0.0)):
            continue
        tj_e = te64[:, j, :]
        wj_e = we64[j, :]
        pm = tj_m[:, None, :] * wj_m[None, :, None]
        pe = tj_e[:, None, :] + wj_e[None, :, None]
        pm_n, pe_d = np.frexp(pm)
        pe_n = np.where(pm_n != 0.0, pe + pe_d.astype(np.int64), 0)
        acc_m, acc_e = _add_entrywise_exp(acc_m, acc_e, pm_n, pe_n, context=context)
        abs_m, abs_e = _add_entrywise_exp(abs_m, abs_e, np.abs(pm_n), pe_n, context=f"{context} abs")
    acc_m = acc_m.reshape(r_i, in_n)
    acc_e = acc_e.reshape(r_i, in_n)
    abs_m = abs_m.reshape(r_i, in_n)
    abs_e = abs_e.reshape(r_i, in_n)
    # Audit ALL active entries (including cancelled-to-zero entries!) BEFORE filtering to nz_eff or projecting onto U!
    _check_entrywise_exp_no_cancellation(acc_m, acc_e, abs_m, abs_e, active_mask=act_mask, context=context)
    nz_eff = acc_m != 0.0
    nz_abs = abs_m != 0.0
    if not np.any(nz_eff):
        z = np.zeros((r_i, in_n), dtype=np.float64)
        return z, 0, z, 0, True
    e_eff_max = int(np.max(acc_e[nz_eff]))
    e_eff_min = int(np.min(acc_e[nz_eff]))
    if (e_eff_max - e_eff_min) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
        raise LoRAExtractorError(
            f"{context} contracted exponent spread ({e_eff_max - e_eff_min} bits) exceeds certifiable "
            f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
        )
    A_eff_u = np.zeros((r_i, in_n), dtype=np.float64)
    A_eff_u[nz_eff] = np.ldexp(acc_m[nz_eff], (acc_e[nz_eff] - e_eff_max).astype(np.int32))
    e_abs_max = int(np.max(abs_e[nz_abs]))
    A_abs_u = np.zeros((r_i, in_n), dtype=np.float64)
    keep_abs = nz_abs & ((e_abs_max - abs_e) <= MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD)
    A_abs_u[keep_abs] = np.ldexp(abs_m[keep_abs], (abs_e[keep_abs] - e_abs_max).astype(np.int32))
    return A_eff_u, e_eff_max, A_abs_u, e_abs_max, False


def exact_loha_svd(
    w1_a: np.ndarray,
    w1_b: np.ndarray,
    w2_a: np.ndarray,
    w2_b: np.ndarray,
    *,
    scale: float = 1.0,
    scale_exp: int = 0,
    t1: Optional[np.ndarray] = None,
    t2: Optional[np.ndarray] = None,
    max_store_rank: int = 256,
    max_dense_elements: int = MAX_DENSE_SVD_ELEMENTS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact exponent-carrying FP64 SVD of LyCORIS LoHa `(W1_a @ W1_b) * (W2_a @ W2_b) * scale`.

    Preserves elementwise exponents via `frexp`/`ldexp` across every Hadamard / Khatri-Rao / Tucker
    multiplication so disjoint-support large/small entries never silently underflow to zero.
    """
    sc = float(scale)
    if not math.isfinite(sc):
        raise LoRAExtractorError("Non-finite scale in LoHa SVD")

    if t1 is not None or t2 is not None:
        if t1 is not None:
            m1_m, m1_e, m1_am, m1_ae, z1 = _tucker_3factor_entrywise_exp(
                t1, w1_a, w1_b, max_dense_elements=max_dense_elements, context="Tucker LoHa W1"
            )
        else:
            b1_64 = np.asarray(w1_a, dtype=np.float64)
            a1_64 = np.asarray(w1_b, dtype=np.float64).reshape(w1_b.shape[0], -1)
            _check_dense_svd_budget(int(b1_64.shape[0]), int(a1_64.shape[1]), max_dense_elements=max_dense_elements, context="LoHa dense")
            m1_m, m1_e, m1_am, m1_ae, z1 = _matmul_entrywise_exp(b1_64, a1_64, context="Tucker LoHa W1")
        if t2 is not None:
            m2_m, m2_e, m2_am, m2_ae, z2 = _tucker_3factor_entrywise_exp(
                t2, w2_a, w2_b, max_dense_elements=max_dense_elements, context="Tucker LoHa W2"
            )
        else:
            b2_64 = np.asarray(w2_a, dtype=np.float64)
            a2_64 = np.asarray(w2_b, dtype=np.float64).reshape(w2_b.shape[0], -1)
            _check_dense_svd_budget(int(b2_64.shape[0]), int(a2_64.shape[1]), max_dense_elements=max_dense_elements, context="LoHa dense")
            m2_m, m2_e, m2_am, m2_ae, z2 = _matmul_entrywise_exp(b2_64, a2_64, context="Tucker LoHa W2")

        om, on = int(m1_m.shape[0]), int(m1_m.shape[1])
        _check_dense_svd_budget(om, on, max_dense_elements=max_dense_elements, context="Tucker LoHa SVD")
        if sc == 0.0:
            full_k = min(om, on)
            k = min(full_k, max_store_rank)
            return np.eye(om, k, dtype=np.float64), np.zeros((k,), dtype=np.float64), np.eye(k, on, dtype=np.float64), np.zeros((full_k,), dtype=np.float64)
        # Audit EVERY overlapping entry of BOTH contractions (including cancelled-to-zero rows!) BEFORE Hadamard/SVD!
        overlap_mask = (m1_am != 0.0) & (m2_am != 0.0)
        _check_entrywise_exp_no_cancellation(m1_m, m1_e, m1_am, m1_ae, active_mask=overlap_mask, context="Tucker LoHa W1")
        _check_entrywise_exp_no_cancellation(m2_m, m2_e, m2_am, m2_ae, active_mask=overlap_mask, context="Tucker LoHa W2")
        if z1 or z2:
            full_k = min(om, on)
            k = min(full_k, max_store_rank)
            return np.eye(om, k, dtype=np.float64), np.zeros((k,), dtype=np.float64), np.eye(k, on, dtype=np.float64), np.zeros((full_k,), dtype=np.float64)
        sc_m, esc = math.frexp(abs(sc))
        sign = -1.0 if sc < 0.0 else 1.0
        had_u, e_had, z_had = _hadamard_entrywise_exp(m1_m, m1_e, m2_m, m2_e, context="Tucker LoHa Hadamard")
        if z_had:
            full_k = min(om, on)
            k = min(full_k, max_store_rank)
            return np.eye(om, k, dtype=np.float64), np.zeros((k,), dtype=np.float64), np.eye(k, on, dtype=np.float64), np.zeros((full_k,), dtype=np.float64)
        r1_struct = int(t1.shape[0]) if t1 is not None else int(np.asarray(w1_a).shape[1])
        r2_struct = int(t2.shape[0]) if t2 is not None else int(np.asarray(w2_a).shape[1])
        max_struct_rank = max(1, r1_struct * r2_struct)
        dense_u = (sign * sc_m) * had_u
        U, s_u, Vt, e_lh, dust_lh = _dense_svd_with_exp(
            dense_u, context="Tucker LoHa SVD", max_rank=max_struct_rank
        )
        abs_had_u, e_abs_had, z_abs = _hadamard_entrywise_exp(m1_am, m1_ae, m2_am, m2_ae, context="Tucker LoHa abs Hadamard")
        if not z_abs:
            r_audit = min(len(s_u), max_struct_rank)
            comp_abs_t = sc_m * np.sum((np.abs(U[:, :r_audit]).T @ abs_had_u) * np.abs(Vt[:r_audit, :]), axis=1)
            _check_mode_vs_exp_comp_abs(s_u[:r_audit], e_had + e_lh, comp_abs_t, e_abs_had, context="Tucker LoHa product")
        s = _ldexp_singular_values_checked(
            s_u, esc + int(scale_exp) + e_had + e_lh, context="Tucker LoHa singular value", dust_mask=dust_lh
        )
        k = min(len(s), max_store_rank)
        return U[:, :k], s[:k], Vt[:k, :], s

    B1_u, e_b1, zb1 = _normalize_factor_exp(w1_a, context="LoHa w1_a")
    A1_u, e_a1, za1 = _normalize_factor_exp(np.asarray(w1_b, dtype=np.float64).reshape(w1_b.shape[0], -1), context="LoHa w1_b")
    B2_u, e_b2, zb2 = _normalize_factor_exp(w2_a, context="LoHa w2_a")
    A2_u, e_a2, za2 = _normalize_factor_exp(np.asarray(w2_b, dtype=np.float64).reshape(w2_b.shape[0], -1), context="LoHa w2_b")
    m, r1 = B1_u.shape
    r2 = B2_u.shape[1]
    n = A1_u.shape[1]
    if sc == 0.0 or zb1 or za1 or zb2 or za2:
        full_k = min(m, n)
        k = min(full_k, max_store_rank)
        return np.eye(m, k, dtype=np.float64), np.zeros((k,), dtype=np.float64), np.eye(k, n, dtype=np.float64), np.zeros((full_k,), dtype=np.float64)

    sc_m, esc = math.frexp(abs(sc))
    sign = -1.0 if sc < 0.0 else 1.0
    comb_exp = e_b1 + e_a1 + e_b2 + e_a2 + esc + int(scale_exp)

    if r1 * r2 < min(m, n) and r1 * r2 <= 512:
        # Exact per-term exponent-carrying Khatri-Rao product (zero intermediate entry underflow!)
        kr_b_cols: List[np.ndarray] = []
        kr_a_rows: List[np.ndarray] = []
        kr_exps: List[int] = []
        for p in range(r1):
            for q in range(r2):
                b_pq, eb_pq, zb = _hadamard_mul_with_exp(B1_u[:, p], B2_u[:, q], context="LoHa Khatri-Rao B")
                if zb:
                    continue
                a_pq, ea_pq, za = _hadamard_mul_with_exp(A1_u[p, :], A2_u[q, :], context="LoHa Khatri-Rao A")
                if za:
                    continue
                kr_b_cols.append(b_pq)
                kr_a_rows.append(a_pq)
                kr_exps.append(eb_pq + ea_pq)
        if not kr_b_cols:
            full_k = min(m, n)
            k = min(full_k, max_store_rank)
            return np.eye(m, k, dtype=np.float64), np.zeros((k,), dtype=np.float64), np.eye(k, n, dtype=np.float64), np.zeros((full_k,), dtype=np.float64)
        e_kr_max = max(kr_exps)
        e_kr_min = min(kr_exps)
        if (e_kr_max - e_kr_min) > MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD:
            raise LoRAExtractorError(
                f"LoHa Khatri-Rao rank-term exponent spread ({e_kr_max - e_kr_min} bits) exceeds certifiable "
                f"IEEE-754 FP64 dynamic range (<={MAX_CERTIFIABLE_TERM_EXPONENT_SPREAD} bits)"
            )
        B_kr = np.column_stack([np.ldexp(b_pq, e_pq - e_kr_max) for b_pq, e_pq in zip(kr_b_cols, kr_exps)])
        A_kr = np.vstack(kr_a_rows)
        U, s_u, Vt, e_kr, dust_kr = _exact_lowrank_svd_with_exp(B_kr, A_kr, scale=sign * sc_m)
        s = _ldexp_singular_values_checked(
            s_u, comb_exp + e_kr_max + e_kr, context="exact_loha_svd singular value", dust_mask=dust_kr
        )
        k = min(len(s), max_store_rank)
        return U[:, :k], s[:k], Vt[:k, :], s

    _check_dense_svd_budget(int(m), int(n), max_dense_elements=max_dense_elements, context="LoHa dense SVD")
    # Certify both individual low-rank contractions against localized catastrophic cancellation before Hadamard product!
    _exact_lowrank_svd_with_exp(B1_u, A1_u, scale=1.0)
    _exact_lowrank_svd_with_exp(B2_u, A2_u, scale=1.0)
    m1_m, m1_e, m1_am, m1_ae, z1 = _matmul_entrywise_exp(B1_u, A1_u, context="LoHa W1")
    m2_m, m2_e, m2_am, m2_ae, z2 = _matmul_entrywise_exp(B2_u, A2_u, context="LoHa W2")
    overlap_mask = (m1_am != 0.0) & (m2_am != 0.0)
    _check_entrywise_exp_no_cancellation(m1_m, m1_e, m1_am, m1_ae, active_mask=overlap_mask, context="LoHa dense W1")
    _check_entrywise_exp_no_cancellation(m2_m, m2_e, m2_am, m2_ae, active_mask=overlap_mask, context="LoHa dense W2")
    had_u, e_had, z_had = _hadamard_entrywise_exp(m1_m, m1_e, m2_m, m2_e, context="LoHa dense Hadamard")
    if z1 or z2 or z_had:
        full_k = min(m, n)
        k = min(full_k, max_store_rank)
        return np.eye(m, k, dtype=np.float64), np.zeros((k,), dtype=np.float64), np.eye(k, n, dtype=np.float64), np.zeros((full_k,), dtype=np.float64)
    dense_u = (sign * sc_m) * had_u
    max_struct_dense = max(1, r1 * r2)
    U, s_u, Vt, e_lh, dust_lh = _dense_svd_with_exp(dense_u, context="LoHa dense SVD", max_rank=max_struct_dense)
    # Exponent-safe componentwise resolution audit against (|B1|@|A1|) * (|B2|@|A2|) (catches entrywise cancellation & SVD collapse!)
    abs_had_u, e_abs_had, z_abs = _hadamard_entrywise_exp(m1_am, m1_ae, m2_am, m2_ae, context="LoHa dense abs Hadamard")
    if not z_abs and s_u.size > 0:
        r_audit = min(len(s_u), max_struct_dense)
        cas_dense = sc_m * np.sum((np.abs(U[:, :r_audit]).T @ abs_had_u) * np.abs(Vt[:r_audit, :]), axis=1)
        _check_mode_vs_exp_comp_abs(s_u[:r_audit], e_had + e_lh, cas_dense, e_abs_had, context="LoHa dense product")
    s = _ldexp_singular_values_checked(s_u, comb_exp + e_had + e_lh, context="LoHa dense singular value", dust_mask=dust_lh)
    k = min(len(s), max_store_rank)
    return U[:, :k], s[:k], Vt[:k, :], s


def exact_lokr_svd(
    w1: Optional[np.ndarray],
    w1_a: Optional[np.ndarray],
    w1_b: Optional[np.ndarray],
    w2: Optional[np.ndarray],
    w2_a: Optional[np.ndarray],
    w2_b: Optional[np.ndarray],
    *,
    t2: Optional[np.ndarray] = None,
    scale: float = 1.0,
    scale_exp: int = 0,
    max_store_rank: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Exact FP64 SVD of LyCORIS LoKr `scale * kron(W1, W2)` via Van Loan Kronecker SVD theorem.

    Never materializes the dense `[m1*m2, n1*n2]` Kronecker product! Computes exact full
    singular values `scale * outer(s1, s2)` and exact top-`max_store_rank` singular vectors.
    """
    if w1 is not None:
        U1, s1_u, Vt1, e1, dust1 = _dense_svd_with_exp(np.asarray(w1, dtype=np.float64), context="LoKr W1")
    elif w1_a is not None and w1_b is not None:
        U1, s1_u, Vt1, e1, dust1 = _exact_lowrank_svd_with_exp(w1_a, w1_b, scale=1.0)
    else:
        raise LoRAExtractorError("LoKr missing w1 / (w1_a, w1_b)")

    extra_kernel_shape: Tuple[int, ...] = ()
    if w2 is not None:
        W2_raw = np.asarray(w2, dtype=np.float64)
        if W2_raw.ndim > 2:
            extra_kernel_shape = tuple(int(x) for x in W2_raw.shape[2:])
            W2 = W2_raw.reshape(W2_raw.shape[0], -1)
        else:
            W2 = W2_raw
        U2, s2_u, Vt2, e2, dust2 = _dense_svd_with_exp(W2, context="LoKr W2")
    elif w2_a is not None and w2_b is not None:
        if t2 is not None:
            # Tucker LoKr on W2: canonical PEFT/LyCORIS make_weight_cp einsum('ij...,ip,jr->pr...', t2, w2_a, w2_b)
            # where w2_a has canonical shape (r_i, out_k) and w2_b has canonical shape (r_j, in_n).
            t2_64 = np.asarray(t2, dtype=np.float64)
            if t2_64.ndim < 2 or int(t2_64.shape[0]) <= 0 or int(t2_64.shape[1]) <= 0:
                raise LoRAExtractorError(f"Invalid Tucker LoKr core shape {t2_64.shape}")
            extra_kernel_shape = tuple(int(x) for x in t2_64.shape[2:])
            wa2_oriented = _orient_tucker_factor(w2_a, int(t2_64.shape[0]), context="Tucker LoKr w2_a")
            B2_u, e_b2, z_b2 = _normalize_factor_exp(wa2_oriented.T, context="Tucker LoKr w2_a")
            wb2_64 = _orient_tucker_factor(w2_b, int(t2_64.shape[1]), context="Tucker LoKr w2_b")
            A2_eff, e_a2, A2_abs, e_abs_a2, z_a2 = _tucker_2factor_contract_with_exp(
                t2_64, wb2_64, active_rows=np.any(B2_u != 0.0, axis=0), context="Tucker LoKr core contraction"
            )
            if z_b2 or z_a2:
                out2 = int(B2_u.shape[0])
                in2 = int(wb2_64.shape[1]) * int(np.prod(extra_kernel_shape) if extra_kernel_shape else 1)
                k2 = min(out2, in2)
                U2, s2_u, Vt2, e2, dust2 = (
                    np.eye(out2, k2, dtype=np.float64),
                    np.zeros((k2,), dtype=np.float64),
                    np.eye(k2, in2, dtype=np.float64),
                    0,
                    np.ones((k2,), dtype=bool),
                )
            else:
                a2_n = _vec_norm_f64(A2_eff)
                a2_an = _vec_norm_f64(A2_abs)
                if a2_an > 0.0:
                    _check_mode_vs_exp_comp_abs(
                        np.array([a2_n], dtype=np.float64),
                        e_a2,
                        np.array([a2_an], dtype=np.float64),
                        e_abs_a2,
                        context="Tucker LoKr core contraction",
                    )
                U2, s2_u, Vt2, e2_lr, dust2 = _exact_lowrank_svd_with_exp(B2_u, A2_eff, scale=1.0)
                comp_t2 = np.sum((np.abs(U2).T @ np.abs(B2_u)) * (np.abs(Vt2) @ A2_abs.T), axis=1)
                _check_mode_vs_exp_comp_abs(s2_u, e2_lr + e_a2, comp_t2, e_abs_a2, context="Tucker LoKr W2")
                e2 = e_b2 + e_a2 + e2_lr
        else:
            w2_b_arr = np.asarray(w2_b, dtype=np.float64)
            if w2_b_arr.ndim > 2:
                extra_kernel_shape = tuple(int(x) for x in w2_b_arr.shape[2:])
                w2_b_2d = w2_b_arr.reshape(w2_b_arr.shape[0], -1)
            else:
                w2_b_2d = w2_b_arr
            U2, s2_u, Vt2, e2, dust2 = _exact_lowrank_svd_with_exp(w2_a, w2_b_2d, scale=1.0)
    else:
        raise LoRAExtractorError("LoKr missing w2 / (w2_a, w2_b)")

    # Carry per-singular-value-pair (mantissa, exponent) through Kronecker multiplication (never underflow np.outer!)
    sc = float(scale)
    if not math.isfinite(sc):
        raise LoRAExtractorError("Non-finite scale in LoKr SVD")
    sign = -1.0 if sc < 0.0 else 1.0
    n_s1, n_s2 = len(s1_u), len(s2_u)
    s1_top = float(np.max(s1_u)) if n_s1 > 0 else 0.0
    s2_top = float(np.max(s2_u)) if n_s2 > 0 else 0.0
    if sc == 0.0 or s1_top == 0.0 or s2_top == 0.0:
        full_s = np.zeros(n_s1 * n_s2, dtype=np.float64)
        pairs_sorted = [(0, 0, i, j, False) for i in range(n_s1) for j in range(n_s2)]
    else:
        sc_m, esc = math.frexp(abs(sc))
        s1_parts = [(math.frexp(float(v)) if float(v) > 0.0 else (0.0, 0)) for v in s1_u]
        s2_parts = [(math.frexp(float(v)) if float(v) > 0.0 else (0.0, 0)) for v in s2_u]
        raw_pairs: List[Tuple[int, int, float, int, int, bool]] = []
        for i, (m1_i, d1_i) in enumerate(s1_parts):
            for j, (m2_j, d2_j) in enumerate(s2_parts):
                if m1_i == 0.0 or m2_j == 0.0:
                    raw_pairs.append((0, 0, 0.0, i, j, False))
                else:
                    pm, pe = math.frexp(sc_m * m1_i * m2_j)
                    tot_e = esc + int(scale_exp) + (e1 + d1_i) + (e2 + d2_j) + pe
                    # Only flush to 0.0 if a factor mode was genuinely verified rank-deficiency dust
                    is_dust = bool(dust1[i]) or bool(dust2[j])
                    raw_pairs.append((1, tot_e, pm, i, j, is_dust))
        # Exact descending mathematical sort by (is_nonzero, tot_e, pm) with stable (i, j) tie-break
        raw_pairs.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3], t[4]))
        full_s = np.zeros(len(raw_pairs), dtype=np.float64)
        for rank_idx, (is_nz, tot_e, pm, _, _, is_dust) in enumerate(raw_pairs):
            if not is_nz:
                continue
            allow_uf = (rank_idx > 0) and is_dust
            full_s[rank_idx] = _ldexp_scalar_checked(
                pm,
                tot_e,
                context=f"exact_lokr_svd singular value[{rank_idx}]",
                allow_underflow_zero=allow_uf,
            )
        pairs_sorted = [(is_nz, tot_e, i, j, is_dust) for (is_nz, tot_e, _, i, j, is_dust) in raw_pairs]

    nz = int(np.sum(full_s > 0.0))
    k = min(max(1, nz), len(full_s), int(max_store_rank))
    m1, m2 = U1.shape[0], U2.shape[0]
    n1, n2 = Vt1.shape[1], Vt2.shape[1]
    U_out = np.empty((m1 * m2, k), dtype=np.float64)
    Vt_out = np.empty((k, n1 * n2), dtype=np.float64)
    for col in range(k):
        _, _, ii, jj, _ = pairs_sorted[col]
        U_out[:, col] = (sign * np.kron(U1[:, ii], U2[:, jj]))
        Vt_out[col, :] = np.kron(Vt1[ii, :], Vt2[jj, :])
    return U_out, full_s[:k], Vt_out, full_s, extra_kernel_shape


def lowrank_frobenius_inner(
    U1: np.ndarray,
    s1: np.ndarray,
    Vt1: np.ndarray,
    U2: np.ndarray,
    s2: np.ndarray,
    Vt2: np.ndarray,
) -> float:
    """Exact Frobenius inner product `<U1 diag(s1) Vt1, U2 diag(s2) Vt2>_F` without dense materialization."""
    if s1.size == 0 or s2.size == 0:
        return 0.0
    M_u = (U1 * s1[None, :]).T @ (U2 * s2[None, :])
    M_v = Vt1 @ Vt2.T
    return float(np.sum(M_u * M_v))


def _fidelity_from_norms(err_norm: float, ref_norm: float) -> Tuple[float, float]:
    """Scale-invariant `(frob_energy_retained_pct, relative_frob_error)` with explicit genuine-zero handling."""
    rn = max(0.0, float(ref_norm))
    en = max(0.0, float(err_norm))
    if rn == 0.0:
        if en == 0.0:
            return 100.0, 0.0
        return 0.0, math.inf
    rel_err = en / rn
    retained_pct = 100.0 * max(0.0, 1.0 - (rel_err * rel_err))
    return retained_pct, rel_err


def _round_rel_err(val: float, *, digits: int = 5) -> Optional[float]:
    """JSON-safe serializer for relative Frobenius error (maps non-finite infinity to None)."""
    return round(float(val), digits) if math.isfinite(val) else None


def _interval_rounds_identically(lo: float, hi: float, *, digits: int) -> bool:
    """True iff every real value in `[lo, hi]` rounds identically to `digits` decimal places across full finite FP64 range."""
    lo_f = float(lo)
    hi_f = float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f > hi_f:
        return False
    # Fast finite-range guards (avoids Decimal default-28-digit InvalidOperation on 1e24..1e308!)
    max_abs = max(abs(lo_f), abs(hi_f))
    if max_abs >= _FP64_EXACT_INT_BOUND:
        # Every finite IEEE-754 float >= 2**53 is an exact integer; distinct values differ by >= 1 >> 10**-digits.
        return lo_f == hi_f
    tick = 10.0 ** (-int(digits))
    if (hi_f - lo_f) >= tick:
        return False
    q = Decimal(10) ** (-int(digits))
    req_prec = max(64, int(math.log10(max(1.0, max_abs))) + int(digits) + 40)
    with localcontext() as ctx:
        ctx.prec = req_prec
        d_lo = Decimal.from_float(lo_f)
        d_hi = Decimal.from_float(hi_f)
        r_lo_even = d_lo.quantize(q, rounding=ROUND_HALF_EVEN)
        r_hi_even = d_hi.quantize(q, rounding=ROUND_HALF_EVEN)
        r_lo_up = d_lo.quantize(q, rounding=ROUND_HALF_UP)
        r_hi_up = d_hi.quantize(q, rounding=ROUND_HALF_UP)
        return (r_lo_even == r_hi_even) and (r_lo_up == r_hi_up) and (r_lo_even == r_lo_up)


def _certified_rounded_float(val: float, *, digits: int) -> float:
    """Exact decimal quantize across the full finite FP64 range for an interval verified by `_interval_rounds_identically`."""
    vf = float(val)
    if not math.isfinite(vf) or abs(vf) >= _FP64_EXACT_INT_BOUND:
        return vf
    q = Decimal(10) ** (-int(digits))
    req_prec = max(64, int(math.log10(max(1.0, abs(vf)))) + int(digits) + 40)
    with localcontext() as ctx:
        ctx.prec = req_prec
        return float(Decimal.from_float(vf).quantize(q, rounding=ROUND_HALF_EVEN))


def _fidelity_interval_rounds_identically(err_lo: float, err_hi: float, ref_n: float) -> Tuple[bool, float, float, float, float]:
    """Return `(all_published_values_round_identically, rel_lo_s, rel_hi_s, ret_lo_s, ret_hi_s)`."""
    ret_hi_c, rel_lo_c = _fidelity_from_norms(err_lo, ref_n)
    ret_lo_c, rel_hi_c = _fidelity_from_norms(err_hi, ref_n)
    if ref_n == 0.0:
        ok = (err_lo == 0.0 and err_hi == 0.0) or (err_lo > 0.0)
        return ok, rel_lo_c, rel_hi_c, ret_lo_c, ret_hi_c
    # Widen by 2 ULPs outward to cover division / squaring rounding in `_fidelity_from_norms`
    rel_lo_s = rel_lo_c
    rel_hi_s = rel_hi_c
    if err_lo > 0.0 and math.isfinite(rel_lo_s):
        rel_lo_s = max(0.0, math.nextafter(math.nextafter(rel_lo_s, -math.inf), -math.inf))
    if err_hi > 0.0 and math.isfinite(rel_hi_s):
        rel_hi_s = math.nextafter(math.nextafter(rel_hi_s, math.inf), math.inf)
    ret_lo_s = 100.0 * max(0.0, 1.0 - (rel_hi_s * rel_hi_s)) if math.isfinite(rel_hi_s) else 0.0
    ret_hi_s = 100.0 * max(0.0, 1.0 - (rel_lo_s * rel_lo_s)) if math.isfinite(rel_lo_s) else 0.0
    if ret_lo_s > 0.0:
        ret_lo_s = max(0.0, math.nextafter(math.nextafter(ret_lo_s, -math.inf), -math.inf))
    if 0.0 < ret_hi_s < 100.0:
        ret_hi_s = min(100.0, math.nextafter(math.nextafter(ret_hi_s, math.inf), math.inf))
    ok = (
        _interval_rounds_identically(rel_lo_s, rel_hi_s, digits=5)
        and _interval_rounds_identically(ret_lo_s, ret_hi_s, digits=3)
    )
    return ok, rel_lo_s, rel_hi_s, ret_lo_s, ret_hi_s


def _summarize_export_fidelity(
    ref_norms: Sequence[float],
    err_lo_norms: Sequence[float],
    err_hi_norms: Sequence[float],
    *,
    is_exact: bool,
    unexact_reason: str = "truncated_reference_omitted_tail_cross_term",
) -> Dict[str, Any]:
    """Single source of truth for exact vs rigorously-bounded export fidelity with conservative outward intervals."""
    ref_n = _vec_norm_f64(np.array(ref_norms, dtype=np.float64))
    err_lo = _vec_norm_f64(np.array(err_lo_norms, dtype=np.float64))
    err_hi = _vec_norm_f64(np.array(err_hi_norms, dtype=np.float64))
    if err_lo > err_hi:
        err_lo = err_hi
    rounds_ok, rel_lo_s, rel_hi_s, ret_lo_s, ret_hi_s = _fidelity_interval_rounds_identically(err_lo, err_hi, ref_n)
    rel_interval = [
        _round_down_nonneg(rel_lo_s, digits=5),
        _round_up_nonneg_opt(rel_hi_s, digits=5),
    ]
    ret_interval = [
        _round_down_clamped(ret_lo_s, digits=3, lo=0.0, hi=100.0),
        _round_up_clamped(ret_hi_s, digits=3, lo=0.0, hi=100.0),
    ]
    if is_exact and rounds_ok:
        rel_pub = _certified_rounded_float(rel_lo_s, digits=5) if math.isfinite(rel_lo_s) else None
        ret_pub = _certified_rounded_float(ret_lo_s, digits=3)
        return {
            "fidelity_is_exact": True,
            "exact_frob_energy_retained_pct": ret_pub,
            "relative_frob_error": rel_pub,
            "frob_energy_retained_pct_interval": ret_interval,
            "relative_frob_error_interval": rel_interval,
        }
    reason = unexact_reason if (not is_exact) else "interval_straddles_published_rounding_boundary"
    return {
        "fidelity_is_exact": False,
        "exact_frob_energy_retained_pct": None,
        "relative_frob_error": None,
        "frob_energy_retained_pct_interval": ret_interval,
        "relative_frob_error_interval": rel_interval,
        "fidelity_unexact_reason": reason,
    }


def lowrank_reconstruction_error_bounds(
    U_ref: np.ndarray,
    s_ref: np.ndarray,
    Vt_ref: np.ndarray,
    B_hat: np.ndarray,
    A_hat: np.ndarray,
    *,
    scale_hat: float = 1.0,
    tail_norm: float = 0.0,
) -> Tuple[float, float, float, bool]:
    """Scale-invariant rigorous `(err_lo, err_hi, ref_norm, is_exact)` for `||M_ref - scale_hat*B_hat@A_hat||_F`.

    Decomposes `M_hat` into the stored subspace `(U_ref, Vt_ref)` and its orthogonal complement via
    exponent-balanced 2-pass CGS + thin QR on ONLY the `k` columns of `B_hat`/`A_hat`:
      - `in_err_norm = ||(P_ref - M_hat_in)||_F` (blocks `U×V`, `U×V_perp`, `U_perp×V`, strictly orthogonal to `R_tail`)
      - `hat_out_norm = ||(I - U_ref U_ref^T) M_hat (I - V_ref V_ref^T)||_F` (block `U_perp×V_perp`)
    When `tail_norm == 0` OR `hat_out_norm == 0`, `<M_hat, R_tail>_F == 0` identically so `err_lo == err_hi` (`is_exact=True`).
    When BOTH `tail_norm > 0` AND `hat_out_norm > 0` (truncated reference + quantized export leaking into `U_perp×V_perp`),
    omitted tail directions cannot be contracted, so sharp triangle-inequality bounds are returned with `is_exact=False`:
      `err_lo = hypot(in_err_norm, abs(tail_norm - hat_out_norm))`,
      `err_hi = hypot(in_err_norm, tail_norm + hat_out_norm)`.
    """
    s_ref_64 = np.asarray(s_ref, dtype=np.float64)
    stored_norm = _vec_norm_f64(s_ref_64)
    t_norm = max(0.0, float(tail_norm))
    ref_norm = math.hypot(stored_norm, t_norm)
    if not math.isfinite(ref_norm):
        raise LoRAExtractorError("Reference Frobenius norm overflows IEEE-754 FP64 range")
    sc = float(scale_hat)
    if not math.isfinite(sc):
        raise LoRAExtractorError("Non-finite scale_hat in reconstructed export factors")
    if B_hat.size == 0 or A_hat.size == 0 or sc == 0.0:
        return ref_norm, ref_norm, ref_norm, True
    B64 = np.asarray(B_hat, dtype=np.float64)
    A64 = np.asarray(A_hat, dtype=np.float64)
    if not (np.all(np.isfinite(B64)) and np.all(np.isfinite(A64))):
        raise LoRAExtractorError("Non-finite values in reconstructed export factors")

    B_bal, A_bal, hat_exp, hat_term_sum = _balance_lowrank_factors_frexp(B64, A64, sc)
    if B_bal is None or A_bal is None:
        return ref_norm, ref_norm, ref_norm, True

    U64 = np.asarray(U_ref, dtype=np.float64)
    Vt64 = np.asarray(Vt_ref, dtype=np.float64)
    A_balT = A_bal.T

    # 2-pass CGS projection of B_bal onto U64 and A_balT onto V64 (= Vt64.T) in M_hat's native hat_exp frame
    if U64.shape[1] > 0:
        P_u_h = U64.T @ B_bal
        B_perp_h = B_bal - U64 @ P_u_h
        dP_u_h = U64.T @ B_perp_h
        P_u_h = P_u_h + dP_u_h
        B_perp_h = B_perp_h - U64 @ dP_u_h
    else:
        P_u_h = np.zeros((0, B_bal.shape[1]), dtype=np.float64)
        B_perp_h = B_bal
    _, R_u_h = np.linalg.qr(B_perp_h, mode="reduced")

    if Vt64.shape[0] > 0:
        P_v_h = Vt64 @ A_balT
        A_perp_h = A_balT - Vt64.T @ P_v_h
        dP_v_h = Vt64 @ A_perp_h
        P_v_h = P_v_h + dP_v_h
        A_perp_h = A_perp_h - Vt64.T @ dP_v_h
    else:
        P_v_h = np.zeros((0, A_balT.shape[1]), dtype=np.float64)
        A_perp_h = A_balT
    _, R_v_h = np.linalg.qr(A_perp_h, mode="reduced")

    # Orthogonal blocks of M_hat / 2**hat_exp in [U, Q_u_perp] x [V, Q_v_perp]
    H_11 = P_u_h @ P_v_h.T
    H_12 = P_u_h @ R_v_h.T
    H_21 = R_u_h @ P_v_h.T
    H_22 = R_u_h @ R_v_h.T
    h11_u = _vec_norm_f64(H_11)
    h12_u = _vec_norm_f64(H_12)
    h21_u = _vec_norm_f64(H_21)
    h22_u = _vec_norm_f64(H_22)
    hat_norm_u = _vec_norm_f64(np.array([h11_u, h12_u, h21_u, h22_u], dtype=np.float64))

    # Fail closed on global OR localized per-mode catastrophic cancellation inside M_hat BEFORE comparing with reference!
    if hat_term_sum > 0.0 and hat_norm_u < MIN_CERTIFIABLE_CANCELLATION_RATIO * hat_term_sum:
        raise LoRAExtractorError(
            f"Catastrophic cancellation in reconstructed low-rank factors "
            f"(||M_hat||_F / sum_j||b_j||||a_j|| = {hat_norm_u / hat_term_sum:.3e} < {MIN_CERTIFIABLE_CANCELLATION_RATIO:.0e}); "
            f"FP64 reconstruction error cannot be certified"
        )
    B_proj = np.vstack([P_u_h, R_u_h])
    A_projT = np.vstack([P_v_h, R_v_h])
    if B_proj.shape[0] > 0 and A_projT.shape[0] > 0 and B_proj.shape[1] > 0:
        _, Rb_h = np.linalg.qr(B_proj, mode="reduced")
        _, Ra_h = np.linalg.qr(A_projT, mode="reduced")
        Uc_h, s_h, Vtc_h = np.linalg.svd(Rb_h @ Ra_h.T, full_matrices=False)
        P_mh = Uc_h.T @ Rb_h
        Q_mh = Vtc_h @ Ra_h
        mas_h = np.sum(np.abs(P_mh * Q_mh), axis=1)
        for i in range(len(s_h)):
            mas_i = float(mas_h[i])
            sv_i = float(s_h[i])
            if mas_i > 0.0 and sv_i < MIN_CERTIFIABLE_CANCELLATION_RATIO * mas_i:
                raise LoRAExtractorError(
                    f"Localized catastrophic cancellation on mode[{i}] of reconstructed low-rank factors "
                    f"(sigma/sum|p_j*q_j| = {sv_i / mas_i:.3e} < {MIN_CERTIFIABLE_CANCELLATION_RATIO:.0e}); "
                    f"FP64 reconstruction error cannot be certified"
                )

    hat_true_exp = math.frexp(hat_norm_u)[1] + hat_exp
    stored_exp = math.frexp(stored_norm)[1] if stored_norm > 0.0 else hat_true_exp
    common_exp = max(stored_exp, hat_true_exp)

    if stored_norm > 0.0:
        shift_ref = -common_exp
        s_ref_u = np.ldexp(s_ref_64, shift_ref) if shift_ref >= -2100 else np.zeros_like(s_ref_64)
    else:
        s_ref_u = np.zeros_like(s_ref_64)

    shift_h = hat_exp - common_exp  # <= +35 (bounded by cancellation guard), never overflows
    w_h = math.ldexp(1.0, shift_h) if shift_h >= -1100 else 0.0

    # 3 in-subspace orthogonal blocks of (P_ref - M_hat) / 2**common_exp
    C_11 = np.diag(s_ref_u) - (w_h * H_11) if s_ref_u.size > 0 else np.zeros((0, 0), dtype=np.float64)
    C_12 = -(w_h * H_12)
    C_21 = -(w_h * H_21)

    in_err_u = _vec_norm_f64(
        np.array([_vec_norm_f64(C_11), _vec_norm_f64(C_12), _vec_norm_f64(C_21)], dtype=np.float64)
    )
    in_err_norm = _ldexp_scalar_checked(
        in_err_u,
        common_exp,
        context="lowrank_reconstruction_error in-subspace norm",
        allow_underflow_zero=(stored_norm > 0.0 or h22_u > 0.0),
    )
    hat_out_norm = _ldexp_scalar_checked(
        h22_u,
        hat_exp,
        context="lowrank_reconstruction_error out-subspace norm",
        allow_underflow_zero=(stored_norm > 0.0 or in_err_u > 0.0),
    )
    # Rigorous upstream product + subtraction FP64 backward-error bound (ALWAYS applied when M_hat != 0,
    # including when computed residual rounds to 0.0, e.g. (1+2^-52)*(1-2^-52) - 1 = -2^-104, and down to subnormals!).
    eps64 = float(np.finfo(np.float64).eps)
    min_pos_f64 = math.nextafter(0.0, math.inf)
    c_err = max(64.0, 4.0 * float(B64.shape[1] + s_ref_64.size))
    hat_term_uncert = _ldexp_scalar_checked(
        c_err * eps64 * hat_term_sum,
        hat_exp,
        context="lowrank_reconstruction_error upstream product uncertainty",
        allow_underflow_zero=True,
    )
    if hat_term_sum > 0.0 and hat_term_uncert == 0.0:
        hat_term_uncert = min_pos_f64
    ref_uncert = c_err * eps64 * ref_norm
    if ref_norm > 0.0 and ref_uncert == 0.0:
        ref_uncert = min_pos_f64
    fp64_uncert = ref_uncert + hat_term_uncert

    err_lo_fp64 = math.hypot(in_err_norm, abs(t_norm - hat_out_norm))
    err_hi_fp64 = math.hypot(in_err_norm, t_norm + hat_out_norm)
    err_lo = max(0.0, err_lo_fp64 - fp64_uncert)
    err_hi = err_hi_fp64 + fp64_uncert
    # Never certify exactness when tail cross-term is present, computed residual is zero/near FP64 rounding floor,
    # OR when [err_lo, err_hi] straddles a published rounding boundary (e.g. 0.123455 -> 0.12345 vs 0.12346)!
    rounds_ok, _, _, _, _ = _fidelity_interval_rounds_identically(err_lo, err_hi, ref_norm)
    is_exact = (
        ((t_norm == 0.0) or (h22_u == 0.0))
        and (err_lo_fp64 > 0.0)
        and (fp64_uncert <= 1e-6 * err_lo_fp64)
        and rounds_ok
    )
    if not (math.isfinite(err_lo) and math.isfinite(err_hi)):
        raise LoRAExtractorError("Reconstruction error norm overflows IEEE-754 FP64 range")
    return err_lo, err_hi, ref_norm, is_exact


def lowrank_reconstruction_error_norm(
    U_ref: np.ndarray,
    s_ref: np.ndarray,
    Vt_ref: np.ndarray,
    B_hat: np.ndarray,
    A_hat: np.ndarray,
    *,
    scale_hat: float = 1.0,
    tail_norm: float = 0.0,
) -> Tuple[float, float]:
    """Conservative upper-bound `(err_hi, ref_norm)` (equals exact `||M_ref - M_hat||_F` whenever `is_exact=True`)."""
    _, err_hi, ref_norm, _ = lowrank_reconstruction_error_bounds(
        U_ref, s_ref, Vt_ref, B_hat, A_hat, scale_hat=scale_hat, tail_norm=tail_norm
    )
    return err_hi, ref_norm


def lowrank_reconstruction_error_sq(
    U_ref: np.ndarray,
    s_ref: np.ndarray,
    Vt_ref: np.ndarray,
    B_hat: np.ndarray,
    A_hat: np.ndarray,
    *,
    scale_hat: float = 1.0,
    total_ref_energy: Optional[float] = None,
    tail_norm: Optional[float] = None,
) -> Tuple[float, float]:
    """Exact `(||M_ref - M_hat||_F^2, ||M_ref||_F^2)` computed via scale-invariant `lowrank_reconstruction_error_norm`."""
    if tail_norm is None:
        stored_e = float(np.sum(np.asarray(s_ref, dtype=np.float64) ** 2))
        e_ref = float(total_ref_energy) if total_ref_energy is not None else stored_e
        t_norm = math.sqrt(max(0.0, e_ref - stored_e))
    else:
        t_norm = max(0.0, float(tail_norm))
    err_n, ref_n = lowrank_reconstruction_error_norm(
        U_ref, s_ref, Vt_ref, B_hat, A_hat, scale_hat=scale_hat, tail_norm=t_norm
    )
    return float(err_n * err_n), float(ref_n * ref_n)


def principal_angle_subspace_overlap(Q1: np.ndarray, Q2: np.ndarray) -> Tuple[float, float]:
    """Return `(mean_cos_principal_angles, max_cos_principal_angles)` between orthonormal column spaces."""
    if Q1.size == 0 or Q2.size == 0 or Q1.shape[0] != Q2.shape[0]:
        return 0.0, 0.0
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return float(np.mean(s)), float(np.max(s))


# ---------------------------------------------------------------------------
# Universal Architecture / Block / Module-Role Key Parser
# ---------------------------------------------------------------------------
_KNOWN_ROOT_PREFIXES = (
    "base_model.model.model.",
    "base_model.model.",
    "diffusion_model.",
    "model.diffusion_model.",
    "transformer.",
    "unet.",
    "model.",
)

_DOT_BLOCK_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # UNet dot-style with down/mid/up hierarchy
    (re.compile(r"^(?P<pre>.*?)(?:^|\.)(?P<sec>down_blocks)\.(?P<idx>\d+)\.(?P<mod>.+)$"), "unet_down"),
    (re.compile(r"^(?P<pre>.*?)(?:^|\.)(?P<sec>mid_block)\.(?P<mod>.+)$"), "unet_mid"),
    (re.compile(r"^(?P<pre>.*?)(?:^|\.)(?P<sec>up_blocks)\.(?P<idx>\d+)\.(?P<mod>.+)$"), "unet_up"),
    (re.compile(r"^(?P<pre>.*?)(?:^|\.)(?P<sec>input_blocks)\.(?P<idx>\d+)\.(?P<mod>.+)$"), "unet_down"),
    (re.compile(r"^(?P<pre>.*?)(?:^|\.)(?P<sec>middle_block)\.(?P<mod>.+)$"), "unet_mid"),
    (re.compile(r"^(?P<pre>.*?)(?:^|\.)(?P<sec>output_blocks)\.(?P<idx>\d+)\.(?P<mod>.+)$"), "unet_up"),
    # DiT / LLM / VLM / Audio dot-style blocks/layers
    (
        re.compile(
            r"^(?P<pre>.*?)(?:^|\.)(?P<sec>"
            r"single_transformer_blocks|transformer_blocks|double_blocks|single_blocks|"
            r"joint_blocks|refiner_blocks|decoder_layers|encoder_layers|audio_layers|"
            r"resblocks|blocks|layers|layer|h"
            r")\.(?P<idx>\d+)\.(?P<mod>.+)$"
        ),
        "indexed",
    ),
)

_KOHYA_PREFIX_RE = re.compile(
    r"^(?P<root>lora_(?:unet|transformer|te\d*|text_encoder\d*|dit|vae|audio|llm|model))_(?P<rest>.+)$"
)

_KOHYA_BLOCK_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?P<pre>.*?)(?:^|_)(?P<sec>down_blocks)_(?P<idx>\d+)_(?P<mod>.+)$"), "unet_down"),
    (re.compile(r"^(?P<pre>.*?)(?:^|_)(?P<sec>mid_block)_(?P<mod>.+)$"), "unet_mid"),
    (re.compile(r"^(?P<pre>.*?)(?:^|_)(?P<sec>up_blocks)_(?P<idx>\d+)_(?P<mod>.+)$"), "unet_up"),
    (re.compile(r"^(?P<pre>.*?)(?:^|_)(?P<sec>input_blocks)_(?P<idx>\d+)_(?P<mod>.+)$"), "unet_down"),
    (re.compile(r"^(?P<pre>.*?)(?:^|_)(?P<sec>middle_block)_(?P<mod>.+)$"), "unet_mid"),
    (re.compile(r"^(?P<pre>.*?)(?:^|_)(?P<sec>output_blocks)_(?P<idx>\d+)_(?P<mod>.+)$"), "unet_up"),
    (
        re.compile(
            r"^(?P<pre>.*?)(?:^|_)(?P<sec>"
            r"single_transformer_blocks|transformer_blocks|double_blocks|single_blocks|"
            r"joint_blocks|refiner_blocks|decoder_layers|encoder_layers|audio_layers|"
            r"resblocks|blocks|layers|layer|h"
            r")_(?P<idx>\d+)_(?P<mod>.+)$"
        ),
        "indexed",
    ),
)


def _normalize_kohya_mod_to_dotted(mod_str: str) -> str:
    """Convert common Kohya underscore module suffixes into dotted canonical tokens for cross-format alignment."""
    s = mod_str
    # Preserve compound names that legitimately contain underscores before splitting common prefixes
    multi_tokens = (
        "self_attn",
        "cross_attn",
        "encoder_attn",
        "qkv_proj",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "fc_in",
        "fc_out",
        "to_qkv",
        "to_out",
        "to_q",
        "to_k",
        "to_v",
        "add_q_proj",
        "add_k_proj",
        "add_v_proj",
        "to_add_out",
        "img_mlp",
        "txt_mlp",
        "img_mod",
        "txt_mod",
        "img_attn",
        "txt_attn",
        "ff_net",
        "proj_in",
        "proj_out",
        "conv_shortcut",
        "time_emb_proj",
        "c_attn",
        "c_proj",
        "c_fc",
    )
    placeholders: Dict[str, str] = {}
    for idx, tok in enumerate(multi_tokens):
        ph = f"__TOK{idx}__"
        if tok in s:
            s = s.replace(tok, ph)
            placeholders[ph] = tok
    # Split known top-level subcomponent prefixes with dots
    s = re.sub(r"^(attn\d*|mlp|ff|feed_forward|norm\d*|resnets_\d+|attentions_\d+|transformer_blocks_\d+)_", r"\1.", s)
    s = re.sub(r"_(attn\d*|mlp|ff|net|proj|gate|wk|wq|wv|wo|fc1|fc2|w1|w2|w3|up|down|out|in)(?=_|$)", r".\1", s)
    s = re.sub(r"_(\d+)(?=_|$)", r".\1", s)
    for ph, tok in placeholders.items():
        s = s.replace(ph, tok)
    return s.strip(".")


def infer_module_role(module_type: str) -> str:
    """Deterministic functional role classification from normalized module name."""
    m = module_type.lower()
    if any(k in m for k in ("qkv", "c_attn")):
        return "attn_qkv"
    if any(k in m for k in ("q_proj", "to_q", ".wq", "_wq")):
        return "attn_q"
    if any(k in m for k in ("k_proj", "to_k", ".wk", "_wk")):
        return "attn_k"
    if any(k in m for k in ("v_proj", "to_v", ".wv", "_wv")):
        return "attn_v"
    if any(k in m for k in ("out_proj", "o_proj", "to_out", "to_add_out", ".wo", "_wo", "c_proj")):
        return "attn_out"
    if "attn" in m and "gate" in m:
        return "attn_gate"
    if "attn" in m:
        return "attn_other"
    if any(k in m for k in ("fc1", "gate_proj", "up_proj", "w1", "w3", "mlp.up", "mlp.gate", "c_fc", "net.0")):
        return "mlp_up_gate"
    if any(k in m for k in ("fc2", "down_proj", "w2", "mlp.down", "mlp.out", "net.2")):
        return "mlp_down"
    if any(k in m for k in ("mlp", "ff", "feed_forward")):
        return "mlp_other"
    if any(k in m for k in ("conv", "downsample", "upsample")):
        return "conv"
    if any(k in m for k in ("norm", "ada", "mod", "time_emb")):
        return "norm_mod"
    if any(k in m for k in ("embed", "patch", "pos_emb", "txt_in", "img_in")):
        return "embed"
    if any(k in m for k in ("lm_head", "final_layer", "proj_out", "head")):
        return "head"
    return "other"


@dataclass(frozen=True)
class ParsedLayerLocation:
    canonical_name: str
    section: str
    block_index: int  # >=0 if indexed inside section, -1 if unindexed (e.g. embed/head)
    block_key: str    # e.g. "blocks.29", "encoder.layers.5", "down_blocks.2", "global"
    module_type: str
    module_role: str
    naming_style: str  # "dot" | "kohya_underscore"


def parse_layer_location(raw_base: str) -> ParsedLayerLocation:
    """Parse any PEFT / Diffusers / ComfyUI / Kohya / LyCORIS base key into canonical coordinates."""
    # Check Kohya underscore-flattened style first (only when no dots remain in base)
    km = _KOHYA_PREFIX_RE.match(raw_base)
    if km and "." not in raw_base:
        root = km.group("root")
        rest = km.group("rest")
        root_scope = ""
        if root.startswith("lora_te"):
            root_scope = root.replace("lora_", "") + "."
        elif root in ("lora_vae", "lora_audio"):
            root_scope = root.replace("lora_", "") + "."

        for pat, kind in _KOHYA_BLOCK_PATTERNS:
            m = pat.match(rest)
            if m:
                pre = m.group("pre").strip("_")
                sec = m.group("sec")
                mod_norm = _normalize_kohya_mod_to_dotted(m.group("mod"))
                pre_dot = (pre.replace("_", ".") + ".") if pre else ""
                if kind == "unet_mid":
                    section = f"{root_scope}{pre_dot}{sec}".strip(".")
                    block_key = section
                    block_idx = 0
                    canon = f"{block_key}.{mod_norm}"
                else:
                    idx = int(m.group("idx"))
                    section = f"{root_scope}{pre_dot}{sec}".strip(".")
                    block_key = f"{section}.{idx}"
                    block_idx = idx
                    canon = f"{block_key}.{mod_norm}"
                return ParsedLayerLocation(
                    canonical_name=canon,
                    section=section,
                    block_index=block_idx,
                    block_key=block_key,
                    module_type=mod_norm,
                    module_role=infer_module_role(mod_norm),
                    naming_style="kohya_underscore",
                )
        mod_norm = _normalize_kohya_mod_to_dotted(rest)
        section = (root_scope.rstrip(".") or "global")
        return ParsedLayerLocation(
            canonical_name=f"{root_scope}{mod_norm}",
            section=section,
            block_index=-1,
            block_key=section,
            module_type=mod_norm,
            module_role=infer_module_role(mod_norm),
            naming_style="kohya_underscore",
        )

    # Dot-separated style (PEFT, Diffusers, ComfyUI, Transformers, Audio, etc.)
    stripped = raw_base
    for pref in _KNOWN_ROOT_PREFIXES:
        if stripped.startswith(pref):
            stripped = stripped[len(pref) :]
            break

    for pat, kind in _DOT_BLOCK_PATTERNS:
        m = pat.match(stripped)
        if m:
            pre = m.group("pre").strip(".")
            sec = m.group("sec")
            mod = m.group("mod").strip(".")
            pre_dot = (pre + ".") if pre else ""
            if kind == "unet_mid":
                section = f"{pre_dot}{sec}".strip(".")
                block_key = section
                block_idx = 0
                canon = f"{block_key}.{mod}"
            else:
                idx = int(m.group("idx"))
                section = f"{pre_dot}{sec}".strip(".")
                block_key = f"{section}.{idx}"
                block_idx = idx
                canon = f"{block_key}.{mod}"
            return ParsedLayerLocation(
                canonical_name=canon,
                section=section,
                block_index=block_idx,
                block_key=block_key,
                module_type=mod,
                module_role=infer_module_role(mod),
                naming_style="dot",
            )

    return ParsedLayerLocation(
        canonical_name=stripped,
        section="global",
        block_index=-1,
        block_key="global",
        module_type=stripped,
        module_role=infer_module_role(stripped),
        naming_style="dot",
    )


def infer_architecture_family(
    raw_names: Sequence[str],
    locations: Sequence[ParsedLayerLocation],
    adapter_config: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, str]] = None,
) -> str:
    """Deterministic rule-based architecture family detector (DiT / UNet / LLM / VLM / Audio / TextEncoder)."""
    joined = " ".join(list(raw_names[:64]) + [str((adapter_config or {}).get("base_model_name_or_path", ""))]).lower()
    meta_str = " ".join(f"{k}={v}" for k, v in (metadata or {}).items()).lower()
    all_text = f"{joined} {meta_str}"

    has_unet = any(
        tok in all_text
        for tok in ("down_blocks", "up_blocks", "mid_block", "input_blocks", "output_blocks", "middle_block")
    )
    has_dit = any(
        tok in all_text
        for tok in (
            "diffusion_model",
            "transformer_blocks",
            "double_blocks",
            "single_blocks",
            "joint_blocks",
            "token_refiner",
            "txtfusion",
            "img_mlp",
            "txt_mlp",
            "adaln",
            "flux",
            "wan",
            "hunyuan",
            "minimax",
            "krea",
            "qwen_image",
        )
    )
    has_audio = any(
        tok in all_text
        for tok in ("audio_encoder", "audio_decoder", "whisper", "musicgen", "audioldm", "wav2vec", "hubert", "encodec", "mel_", "ace_step")
    )
    has_vlm = ("visual." in all_text or "vision_tower" in all_text or "vision_model" in all_text) and (
        "language_model" in all_text or "self_attn" in all_text or "q_proj" in all_text
    )
    has_llm = any(
        tok in all_text
        for tok in ("self_attn.q_proj", "mlp.gate_proj", "language_model.layers", "gpt_neox", "transformer.h.", "causal_lm")
    ) or str((adapter_config or {}).get("task_type", "")).upper() in ("CAUSAL_LM", "SEQ_2_SEQ_LM", "SEQ_CLS")
    has_te_only = all(loc.section.startswith(("te", "text_encoder")) for loc in locations) if locations else False

    if has_audio:
        return "audio"
    if has_unet and not has_dit:
        return "unet"
    if has_dit:
        return "dit"
    if has_vlm:
        return "vlm"
    if has_te_only:
        return "text_encoder"
    if has_llm:
        return "llm"
    if has_unet:
        return "unet"
    return "unknown"


# ---------------------------------------------------------------------------
# Universal LoRA Loader (PEFT, Kohya, Diffusers, DoRA, LyCORIS LoCon/LoHa/LoKr/Diff)
# ---------------------------------------------------------------------------
@dataclass
class LoraMatrixSVD:
    name: str                  # exact original base name (for lossless export)
    canonical_name: str        # cross-format canonical key (aligns Kohya <-> PEFT)
    section: str               # e.g. "blocks", "layers", "down_blocks", "encoder.layers"
    block_index: int           # >=0 if indexed in section, else -1
    block_key: str             # e.g. "blocks.29", "down_blocks.2", "global"
    module_type: str           # e.g. "mlp.fc1", "self_attn.q_proj"
    module_role: str           # e.g. "mlp_up_gate", "attn_q"
    adapter_kind: str          # "lora"|"locon"|"locon_tucker"|"dora"|"loha"|"lokr"|"full_diff"|"lora_embedding"
    naming_style: str          # "dot"|"kohya_underscore"
    out_dim: int
    in_dim: int
    orig_rank: int
    alpha: float
    scale: float
    scale_rule: str
    U: np.ndarray              # [out_dim, r_stored] float64/float32
    s: np.ndarray              # [r_stored] float64 (top singular values)
    Vt: np.ndarray             # [r_stored, in_dim] float64/float32
    full_s: np.ndarray         # [r_full] float64 (exact full spectrum even if U/Vt capped)
    conv_kernel_shape: Tuple[int, ...] = ()
    dora_scale: Optional[np.ndarray] = None  # [out_dim] float32 when DoRA present

    @property
    def frob_norm(self) -> float:
        return _vec_norm_f64(self.full_s)

    @property
    def stored_norm(self) -> float:
        return _vec_norm_f64(self.s)

    @property
    def tail_norm(self) -> float:
        """Exact scale-invariant L2 norm computed directly from omitted singular values."""
        omitted = self.full_s[len(self.s) :]
        return _vec_norm_f64(omitted)

    @property
    def energy(self) -> float:
        n = self.frob_norm
        return float(n * n)

    @property
    def stored_energy(self) -> float:
        n = self.stored_norm
        return float(n * n)

    @property
    def tail_energy(self) -> float:
        n = self.tail_norm
        return float(n * n)

    @property
    def is_truncated(self) -> bool:
        return bool(len(self.s) < len(self.full_s) and self.tail_norm > 0.0)

    @property
    def shannon_effective_rank(self) -> float:
        if self.full_s.size == 0:
            return 0.0
        s_max = float(np.max(np.abs(self.full_s)))
        if s_max == 0.0:
            return 0.0
        sn = self.full_s / s_max
        e = sn ** 2
        tot = float(np.sum(e))
        if tot == 0.0:
            return 0.0
        p = e / tot
        p = p[p > 0.0]
        return float(math.exp(-float(np.sum(p * np.log(p)))))

    @property
    def stable_rank(self) -> float:
        if self.full_s.size == 0:
            return 0.0
        s0 = abs(float(self.full_s[0]))
        if s0 == 0.0:
            return 0.0
        sn = self.full_s / s0
        return float(np.sum(sn ** 2))

    @property
    def participation_ratio(self) -> float:
        if self.full_s.size == 0:
            return 0.0
        s_max = float(np.max(np.abs(self.full_s)))
        if s_max == 0.0:
            return 0.0
        e = (self.full_s / s_max) ** 2
        denom = float(np.sum(e ** 2))
        if denom == 0.0:
            return 0.0
        return float((float(np.sum(e)) ** 2) / denom)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Compute `x @ delta_W.T` (`x: [..., in_dim] -> [..., out_dim]`)."""
        proj = np.asarray(x, dtype=np.float64) @ self.Vt.T
        return (proj * self.s) @ self.U.T


@dataclass
class VectorDiffRecord:
    name: str
    canonical_name: str
    block_key: str
    kind: str  # "diff_b" | "lora_bias" | "ia3" | "vector_other"
    shape: Tuple[int, ...]
    l2_norm: float
    energy: float


@dataclass
class LoadedLoRA:
    label: str
    source_spec: str
    resolved_files: List[Path]
    combined_sha256: str
    total_size_mib: float
    adapter_formats_detected: List[str]
    primary_adapter_format: str
    architecture_family: str
    naming_style: str
    adapter_config: Dict[str, Any]
    metadata: Dict[str, str]
    matrices: List[LoraMatrixSVD]
    vector_diffs: List[VectorDiffRecord]
    unmatched_tensors: List[str]
    dora_layer_count: int
    dora_has_base_weights: bool


def _canonical_peft_module_key(base: str) -> str:
    """Recover PEFT's pre-serialization module name (`current_key`) from a tensor base key.

    Strips any named-adapter `::<adapter>` suffix appended by `load_arbitrary_lora` and strips
    at most one leading `base_model.model.` wrapper prefix added by `PeftModel.save_pretrained`
    (preserving any inner `model.` belonging to the wrapped base model itself).
    """
    raw = base.split("::", 1)[0]
    if raw.startswith("base_model.model."):
        return raw[len("base_model.model."):]
    return raw


def _peft_get_pattern_key(pattern_keys: Sequence[str], key_to_match: str) -> str:
    """Match PEFT `peft.utils.other.get_pattern_key` regex and insertion-order semantics."""
    for key in pattern_keys:
        if not isinstance(key, str):
            raise LoRAExtractorError(f"Non-string pattern key in adapter_config: {key!r}")
        try:
            match = re.match(rf"(.*\.)?({key})$", key_to_match)
        except re.error as exc:
            raise LoRAExtractorError(f"Invalid regex pattern {key!r} in adapter_config: {exc}") from exc
        if match:
            return key
    return key_to_match


def _coerce_config_float(val: Any, *, field_name: str, base: str) -> float:
    if isinstance(val, bool):
        raise LoRAExtractorError(f"Boolean value {val!r} is invalid for {field_name} on layer {base!r}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise LoRAExtractorError(f"Non-numeric value {val!r} for {field_name} on layer {base!r}") from exc
    if not math.isfinite(out):
        raise LoRAExtractorError(f"Non-finite value {val!r} for {field_name} on layer {base!r}")
    return out


def _match_alpha_from_config(base: str, adapter_config: Mapping[str, Any]) -> Optional[float]:
    """Match per-layer alpha from PEFT `adapter_config.json` with exact PEFT `get_pattern_key` semantics."""
    module_key = _canonical_peft_module_key(base)
    pat_map = adapter_config.get("alpha_pattern")
    if pat_map is not None:
        if not isinstance(pat_map, Mapping):
            raise LoRAExtractorError(
                f"adapter_config.alpha_pattern must be a mapping, got {type(pat_map).__name__}"
            )
        if pat_map:
            alpha_key = _peft_get_pattern_key(list(pat_map.keys()), module_key)
            if alpha_key in pat_map:
                return _coerce_config_float(
                    pat_map[alpha_key], field_name=f"alpha_pattern[{alpha_key!r}]", base=base
                )
    if "lora_alpha" in adapter_config and adapter_config["lora_alpha"] is not None:
        return _coerce_config_float(adapter_config["lora_alpha"], field_name="lora_alpha", base=base)
    if "alpha" in adapter_config and adapter_config["alpha"] is not None:
        return _coerce_config_float(adapter_config["alpha"], field_name="alpha", base=base)
    return None


def _match_rank_from_config(base: str, adapter_config: Mapping[str, Any]) -> Optional[int]:
    """Match per-layer rank `r` from PEFT `adapter_config.json` (used for full-matrix PEFT LoKr)."""
    module_key = _canonical_peft_module_key(base)
    pat_map = adapter_config.get("rank_pattern")
    if pat_map is not None:
        if not isinstance(pat_map, Mapping):
            raise LoRAExtractorError(
                f"adapter_config.rank_pattern must be a mapping, got {type(pat_map).__name__}"
            )
        if pat_map:
            rank_key = _peft_get_pattern_key(list(pat_map.keys()), module_key)
            if rank_key in pat_map:
                r_val = _coerce_config_float(
                    pat_map[rank_key], field_name=f"rank_pattern[{rank_key!r}]", base=base
                )
                r_int = int(r_val)
                if r_int <= 0 or float(r_int) != r_val:
                    raise LoRAExtractorError(
                        f"Invalid rank_pattern[{rank_key!r}]={pat_map[rank_key]!r} on layer {base!r}"
                    )
                return r_int
    if "r" in adapter_config and adapter_config["r"] is not None:
        r_val = _coerce_config_float(adapter_config["r"], field_name="r", base=base)
        r_int = int(r_val)
        if r_int <= 0 or float(r_int) != r_val:
            raise LoRAExtractorError(f"Invalid adapter_config.r={adapter_config['r']!r} on layer {base!r}")
        return r_int
    return None


def _resolve_scale(
    *,
    base: str,
    rank: int,
    tensor_alpha: Optional[float],
    adapter_config: Mapping[str, Any],
    metadata: Mapping[str, str],
) -> Tuple[float, float, float, int, str]:
    """Resolve `(alpha, scale_display, scale_mant, scale_exp, rule)` with exact normalized `frexp` division.

    Carries `alpha / r` (or `alpha / sqrt(r)` for rsLoRA) as `(scale_mant, scale_exp)` with `|scale_mant| in [0.5, 1)`
    so subnormal `alpha` (e.g. `k * 2^-1074`) never underflows or suffers subnormal rounding before exponent-carrying math.
    """
    use_rslora = bool(adapter_config.get("use_rslora", False)) or str(metadata.get("use_rslora", "")).lower() == "true"
    if tensor_alpha is not None:
        alpha = float(tensor_alpha)
        src = "tensor_alpha"
    else:
        cfg_alpha = _match_alpha_from_config(base, adapter_config)
        if cfg_alpha is not None:
            alpha = cfg_alpha
            src = "adapter_config"
        else:
            alpha = float(rank)
            src = "default_unit_scale"
            for mk in ("ss_network_alpha", "training_alpha", "lora_alpha"):
                if mk in metadata:
                    try:
                        val = float(metadata[mk])
                        if math.isfinite(val) and val > 0.0:
                            alpha = val
                            src = f"metadata:{mk}"
                            break
                    except ValueError:
                        pass
    if not math.isfinite(alpha):
        raise LoRAExtractorError(f"Non-finite alpha ({alpha}) for layer {base!r}")
    if rank <= 0:
        return alpha, 1.0, 0.5, 1, f"{src}:full"
    denom = math.sqrt(float(rank)) if use_rslora else float(rank)
    rule = f"{src}:rslora(alpha/sqrt(r))" if use_rslora else f"{src}:standard(alpha/r)"
    if alpha == 0.0:
        return alpha, 0.0, 0.0, 0, rule
    am, ae = math.frexp(abs(alpha))
    dm, de = math.frexp(denom)
    qm, qe = math.frexp(am / dm)
    scale_mant = (-qm) if alpha < 0.0 else qm
    scale_exp = int(ae - de + qe)
    scale_display = alpha / denom
    return alpha, scale_display, scale_mant, scale_exp, rule


# Regexes for stripping adapter tensor suffixes into `(base_key, slot_name, adapter_name)`
_SUFFIX_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # PEFT named adapter: .lora_A.<adapter>.weight / .lora_B.<adapter>.weight
    (re.compile(r"^(?P<base>.+)\.lora_A\.(?P<adp>[^.]+)\.weight$"), "A"),
    (re.compile(r"^(?P<base>.+)\.lora_B\.(?P<adp>[^.]+)\.weight$"), "B"),
    (re.compile(r"^(?P<base>.+)\.lora_A\.weight$"), "A"),
    (re.compile(r"^(?P<base>.+)\.lora_B\.weight$"), "B"),
    (re.compile(r"^(?P<base>.+)\.lora_A$"), "A"),
    (re.compile(r"^(?P<base>.+)\.lora_B$"), "B"),
    # PEFT embedding LoRA
    (re.compile(r"^(?P<base>.+)\.lora_embedding_A\.(?P<adp>[^.]+)$"), "emb_A"),
    (re.compile(r"^(?P<base>.+)\.lora_embedding_B\.(?P<adp>[^.]+)$"), "emb_B"),
    (re.compile(r"^(?P<base>.+)\.lora_embedding_A$"), "emb_A"),
    (re.compile(r"^(?P<base>.+)\.lora_embedding_B$"), "emb_B"),
    # Kohya / LyCORIS LoRA & LoCon
    (re.compile(r"^(?P<base>.+)\.lora_down\.weight$"), "down"),
    (re.compile(r"^(?P<base>.+)\.lora_up\.weight$"), "up"),
    (re.compile(r"^(?P<base>.+)\.lora_mid\.weight$"), "mid"),
    (re.compile(r"^(?P<base>.+)\.lora_down$"), "down"),
    (re.compile(r"^(?P<base>.+)\.lora_up$"), "up"),
    (re.compile(r"^(?P<base>.+)\.lora_mid$"), "mid"),
    # Diffusers legacy LoRA (`to_q_lora.down.weight`, `lora_linear_layer.down.weight`, `.lora.down.weight`)
    (re.compile(r"^(?P<base>.+)\.lora_linear_layer\.down\.weight$"), "diffusers_down"),
    (re.compile(r"^(?P<base>.+)\.lora_linear_layer\.up\.weight$"), "diffusers_up"),
    (re.compile(r"^(?P<base>.+)\.lora\.down\.weight$"), "diffusers_down"),
    (re.compile(r"^(?P<base>.+)\.lora\.up\.weight$"), "diffusers_up"),
    (re.compile(r"^(?P<base>.+)_lora\.down\.weight$"), "diffusers_down"),
    (re.compile(r"^(?P<base>.+)_lora\.up\.weight$"), "diffusers_up"),
    # DoRA magnitude vector (PEFT + Kohya/LyCORIS)
    (re.compile(r"^(?P<base>.+)\.lora_magnitude_vector\.(?P<adp>[^.]+)\.weight$"), "dora_scale"),
    (re.compile(r"^(?P<base>.+)\.lora_magnitude_vector\.weight$"), "dora_scale"),
    (re.compile(r"^(?P<base>.+)\.lora_magnitude_vector$"), "dora_scale"),
    (re.compile(r"^(?P<base>.+)\.dora_scale$"), "dora_scale"),
    # Alpha
    (re.compile(r"^(?P<base>.+)\.alpha$"), "alpha"),
    # LyCORIS LoHa
    (re.compile(r"^(?P<base>.+)\.hada_w1_a$"), "hada_w1_a"),
    (re.compile(r"^(?P<base>.+)\.hada_w1_b$"), "hada_w1_b"),
    (re.compile(r"^(?P<base>.+)\.hada_w2_a$"), "hada_w2_a"),
    (re.compile(r"^(?P<base>.+)\.hada_w2_b$"), "hada_w2_b"),
    (re.compile(r"^(?P<base>.+)\.hada_t1$"), "hada_t1"),
    (re.compile(r"^(?P<base>.+)\.hada_t2$"), "hada_t2"),
    # LyCORIS LoKr
    (re.compile(r"^(?P<base>.+)\.lokr_w1$"), "lokr_w1"),
    (re.compile(r"^(?P<base>.+)\.lokr_w1_a$"), "lokr_w1_a"),
    (re.compile(r"^(?P<base>.+)\.lokr_w1_b$"), "lokr_w1_b"),
    (re.compile(r"^(?P<base>.+)\.lokr_w2$"), "lokr_w2"),
    (re.compile(r"^(?P<base>.+)\.lokr_w2_a$"), "lokr_w2_a"),
    (re.compile(r"^(?P<base>.+)\.lokr_w2_b$"), "lokr_w2_b"),
    (re.compile(r"^(?P<base>.+)\.lokr_t2$"), "lokr_t2"),
    # LyCORIS Full / Bias Diff / IA3
    (re.compile(r"^(?P<base>.+)\.diff$"), "diff"),
    (re.compile(r"^(?P<base>.+)\.diff_b$"), "diff_b"),
    (re.compile(r"^(?P<base>.+)\.lora_bias$"), "lora_bias"),
    (re.compile(r"^(?P<base>.+)\.on_input$"), "ia3_on_input"),
)


_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HF_REV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@-]*$")


def _ensure_within_root(root: Path, candidate: Path, *, label: str, allow_equal: bool = False) -> Path:
    """Fail-closed containment check ensuring `candidate.resolve()` stays inside `root.resolve()`."""
    root_res = root.resolve(strict=False)
    cand_res = candidate.resolve(strict=False)
    if not cand_res.is_relative_to(root_res):
        raise LoRAExtractorError(f"{label} escapes root {root_res}: {candidate} -> {cand_res}")
    if not allow_equal and cand_res == root_res:
        raise LoRAExtractorError(f"{label} must point to a file beneath {root_res}, got root itself")
    return cand_res


def _validate_relative_posix_subpath(raw: str, *, label: str) -> str:
    """Reject empty, absolute, backslash, NUL, or `..` / `.` escaping path segments."""
    if not isinstance(raw, str) or not raw or "\x00" in raw or "\\" in raw or raw.startswith("/"):
        raise LoRAExtractorError(f"Unsafe {label}: {raw!r}")
    parts = PurePosixPath(raw).parts
    if not parts or any(part in ("", ".", "..", "/") for part in parts):
        raise LoRAExtractorError(f"Unsafe path traversal component in {label}: {raw!r}")
    return "/".join(parts)


def _validate_hf_coords(repo_id: str, revision: str, filename: Optional[str] = None) -> Tuple[str, str, Optional[str]]:
    if not isinstance(repo_id, str) or not _HF_REPO_RE.match(repo_id) or ".." in repo_id:
        raise LoRAExtractorError(f"Invalid HF repo_id: {repo_id!r}")
    if not isinstance(revision, str) or not _HF_REV_RE.match(revision) or ".." in revision or "\\" in revision:
        raise LoRAExtractorError(f"Invalid HF revision: {revision!r}")
    if any(seg in ("", ".", "..") for seg in revision.split("/")):
        raise LoRAExtractorError(f"Invalid HF revision segment: {revision!r}")
    clean_fn: Optional[str] = None
    if filename is not None:
        clean_fn = _validate_relative_posix_subpath(filename, label="HF filename")
    return repo_id, revision, clean_fn


class _OriginScopedAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header whenever a redirect crosses scheme/host/port origin; forbid HTTPS downgrade."""

    @staticmethod
    def _origin(url: str) -> Tuple[str, str, int]:
        p = urllib.parse.urlparse(url)
        sch = p.scheme.lower()
        host = (p.hostname or "").lower()
        port = p.port or (443 if sch == "https" else 80)
        return sch, host, port

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Optional[urllib.request.Request]:
        orig_origin = self._origin(req.full_url)
        new_origin = self._origin(newurl)
        if orig_origin[0] == "https" and new_origin[0] != "https":
            raise LoRAExtractorError(f"Refusing HTTPS->non-HTTPS redirect to {new_origin[0]}://{new_origin[1]}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if new_origin != orig_origin:
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for hk in [k for k in list(hdr_dict.keys()) if k.lower() == "authorization"]:
                    del hdr_dict[hk]
        return new_req


def _build_hf_urllib_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_OriginScopedAuthRedirectHandler())


def _download_hf_file(
    repo_id: str,
    filename: str,
    *,
    revision: str = "main",
    cache_dir: Optional[Path] = None,
    offline: bool = False,
) -> Path:
    """Resolve/download a Hugging Face file via `huggingface_hub` if installed, else origin-scoped stdlib `urllib`."""
    repo_id, revision, clean_fn = _validate_hf_coords(repo_id, revision, filename)
    assert clean_fn is not None

    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError:
        hf_hub_download = None

    if hf_hub_download is not None:
        try:
            p = hf_hub_download(
                repo_id=repo_id,
                filename=clean_fn,
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=offline,
            )
            return Path(p)
        except Exception as exc:
            raise LoRAExtractorError(f"HF download failed for {repo_id}/{clean_fn}@{revision}: {exc}") from exc

    cache_root = (cache_dir or (Path.home() / ".cache" / "atlas_lora_ridge_basin_hf")).resolve(strict=False)
    rev_safe = re.sub(r"[^A-Za-z0-9._-]", "_", revision) + "_" + hashlib.sha256(revision.encode("utf-8")).hexdigest()[:8]
    base_cache = cache_root / repo_id.replace("/", "--") / rev_safe
    dest = _ensure_within_root(cache_root, base_cache / clean_fn, label="HF cache path")
    if dest.is_file():
        return dest
    if offline:
        raise LoRAExtractorError(f"Offline mode enabled and HF file not cached: {repo_id}/{clean_fn}@{revision}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{urllib.parse.quote(repo_id, safe='/')}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(clean_fn, safe='/')}"
    headers = {"User-Agent": "atlas-lora-ridge-basin/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = _ensure_within_root(cache_root, dest.with_suffix(dest.suffix + f".part.{os.getpid()}"), label="HF cache temp path")
    opener = _build_hf_urllib_opener()
    try:
        with opener.open(req, timeout=120.0) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise LoRAExtractorError(f"Failed downloading {url}: {exc}") from exc
    return dest


def _list_hf_repo_files(repo_id: str, *, revision: str = "main", offline: bool = False) -> List[str]:
    repo_id, revision, _ = _validate_hf_coords(repo_id, revision)
    if offline:
        raise LoRAExtractorError(f"Offline mode: specify explicit file with hf:{repo_id}::file.safetensors")
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError:
        HfApi = None

    if HfApi is not None:
        try:
            return list(HfApi().list_repo_files(repo_id=repo_id, revision=revision))
        except Exception as exc:
            raise LoRAExtractorError(f"HF repo listing failed for {repo_id}@{revision}: {exc}") from exc

    url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo_id, safe='/')}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    headers = {"User-Agent": "atlas-lora-ridge-basin/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = _build_hf_urllib_opener()
    try:
        with opener.open(req, timeout=60.0) as resp:
            raw = resp.read(MAX_HF_API_RESPONSE_BYTES + 1)
            if len(raw) > MAX_HF_API_RESPONSE_BYTES:
                raise LoRAExtractorError(f"HF API listing exceeded {MAX_HF_API_RESPONSE_BYTES} bytes")
            items = json.loads(raw.decode("utf-8"))
    except LoRAExtractorError:
        raise
    except Exception as exc:
        raise LoRAExtractorError(f"HF repo listing failed for {repo_id}@{revision}: {exc}") from exc
    return [str(it["path"]) for it in items if isinstance(it, dict) and it.get("type") == "file"]


@dataclass
class ResolvedTarget:
    label: str
    source_spec: str
    safetensors_files: List[Path]
    adapter_config_path: Optional[Path] = None


def resolve_lora_targets(
    specs: Sequence[str],
    *,
    hf_file: Optional[str] = None,
    hf_revision: str = "main",
    hf_cache_dir: Optional[Path] = None,
    offline: bool = False,
) -> List[ResolvedTarget]:
    """Resolve `.safetensors` files, local folders (PEFT/Diffusers/batch), or `hf:org/repo[@rev][::file]` specs."""
    resolved: List[ResolvedTarget] = []
    used_labels: Dict[str, int] = defaultdict(int)

    def _unique_label(raw_lbl: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_lbl).strip("_") or "lora"
        used_labels[clean] += 1
        return clean if used_labels[clean] == 1 else f"{clean}_{used_labels[clean]}"

    for spec in specs:
        # Optional explicit label syntax `name=path_or_hf`
        explicit_label: Optional[str] = None
        target_str = spec
        if "=" in spec and not Path(spec).exists():
            cand_lbl, cand_rest = spec.split("=", 1)
            if cand_lbl and "/" not in cand_lbl and ":" not in cand_lbl:
                explicit_label = cand_lbl
                target_str = cand_rest

        p = Path(target_str)
        if p.is_file():
            cfg = p.parent / "adapter_config.json"
            lbl = explicit_label or p.stem
            resolved.append(
                ResolvedTarget(
                    label=_unique_label(lbl),
                    source_spec=spec,
                    safetensors_files=[p.resolve()],
                    adapter_config_path=cfg.resolve() if cfg.is_file() else None,
                )
            )
            continue

        if p.is_dir():
            root_dir = p.resolve()
            cfg_cand = p / "adapter_config.json"
            cfg_resolved: Optional[Path] = None
            if cfg_cand.exists():
                cfg_resolved = _ensure_within_root(root_dir, cfg_cand, label="adapter_config.json")
                if not cfg_resolved.is_file():
                    cfg_resolved = None

            peft_p = p / "adapter_model.safetensors"
            diff_p = p / "pytorch_lora_weights.safetensors"
            idx_files = sorted(p.glob("*.safetensors.index.json"))

            if idx_files:
                idx_resolved = _ensure_within_root(root_dir, idx_files[0], label="safetensors index")
                idx_json = json.loads(idx_resolved.read_text(encoding="utf-8"))
                wmap = idx_json.get("weight_map")
                if not isinstance(wmap, dict) or not wmap:
                    raise LoRAExtractorError(f"Invalid or empty weight_map in {idx_resolved}")
                shard_names = sorted(set(wmap.values()))
                shards: List[Path] = []
                for sn in shard_names:
                    clean_sn = _validate_relative_posix_subpath(sn, label="index shard path")
                    sh_res = _ensure_within_root(root_dir, root_dir / clean_sn, label="Indexed shard path")
                    if not sh_res.is_file():
                        raise LoRAExtractorError(f"Missing indexed shard {sh_res} referenced by {idx_resolved}")
                    shards.append(sh_res)
                resolved.append(
                    ResolvedTarget(
                        label=_unique_label(explicit_label or p.name),
                        source_spec=spec,
                        safetensors_files=shards,
                        adapter_config_path=cfg_resolved,
                    )
                )
                continue

            if peft_p.exists():
                peft_res = _ensure_within_root(root_dir, peft_p, label="adapter_model.safetensors")
                if peft_res.is_file():
                    resolved.append(
                        ResolvedTarget(
                            label=_unique_label(explicit_label or p.name),
                            source_spec=spec,
                            safetensors_files=[peft_res],
                            adapter_config_path=cfg_resolved,
                        )
                    )
                    continue

            if diff_p.exists():
                diff_res = _ensure_within_root(root_dir, diff_p, label="pytorch_lora_weights.safetensors")
                if diff_res.is_file():
                    resolved.append(
                        ResolvedTarget(
                            label=_unique_label(explicit_label or p.name),
                            source_spec=spec,
                            safetensors_files=[diff_res],
                            adapter_config_path=cfg_resolved,
                        )
                    )
                    continue

            st_files = [
                _ensure_within_root(root_dir, f, label="Directory safetensors file")
                for f in sorted(p.glob("*.safetensors"))
            ]
            st_files = [f for f in st_files if f.is_file()]
            if not st_files:
                raise LoRAExtractorError(f"Directory contains no .safetensors files: {p}")
            if len(st_files) == 1 or cfg_resolved is not None:
                resolved.append(
                    ResolvedTarget(
                        label=_unique_label(explicit_label or (p.name if cfg_resolved is not None else st_files[0].stem)),
                        source_spec=spec,
                        safetensors_files=st_files,
                        adapter_config_path=cfg_resolved,
                    )
                )
            else:
                for stf in st_files:
                    resolved.append(
                        ResolvedTarget(
                            label=_unique_label(stf.stem),
                            source_spec=str(stf),
                            safetensors_files=[stf],
                            adapter_config_path=None,
                        )
                    )
            continue

        # Hugging Face repo spec: `hf:org/repo[@rev][::file]` or bare `org/repo`
        is_hf = target_str.startswith("hf:") or (
            target_str.count("/") == 1 and not target_str.startswith((".", "/", "~")) and not target_str.endswith(".safetensors")
        )
        if not is_hf:
            raise LoRAExtractorError(f"LoRA target not found on disk and not a valid HF spec: {spec!r}")

        hf_spec = target_str[3:] if target_str.startswith("hf:") else target_str
        subfile = hf_file
        if "::" in hf_spec:
            hf_spec, subfile = hf_spec.split("::", 1)
        rev = hf_revision
        if "@" in hf_spec:
            hf_spec, rev = hf_spec.split("@", 1)
        repo_id = hf_spec.strip("/")

        cfg_path: Optional[Path] = None
        if subfile:
            st_local = _download_hf_file(repo_id, subfile, revision=rev, cache_dir=hf_cache_dir, offline=offline)
            st_list = [st_local]
            # Opportunistically try sibling adapter_config.json
            parent_rel = str(Path(subfile).parent)
            cfg_rel = "adapter_config.json" if parent_rel in ("", ".") else f"{parent_rel}/adapter_config.json"
            try:
                cfg_path = _download_hf_file(repo_id, cfg_rel, revision=rev, cache_dir=hf_cache_dir, offline=offline)
            except Exception:
                cfg_path = None
        else:
            files = _list_hf_repo_files(repo_id, revision=rev, offline=offline)
            st_cands = [f for f in files if f.endswith(".safetensors")]
            if not st_cands:
                raise LoRAExtractorError(f"HF repo {repo_id}@{rev} contains no .safetensors files")
            preferred = [
                f for f in ("adapter_model.safetensors", "pytorch_lora_weights.safetensors") if f in st_cands
            ]
            chosen = preferred[0] if preferred else sorted(st_cands)[0]
            st_list = [_download_hf_file(repo_id, chosen, revision=rev, cache_dir=hf_cache_dir, offline=offline)]
            if "adapter_config.json" in files:
                cfg_path = _download_hf_file(repo_id, "adapter_config.json", revision=rev, cache_dir=hf_cache_dir, offline=offline)

        lbl = explicit_label or (Path(subfile).stem if subfile else repo_id.replace("/", "__"))
        resolved.append(
            ResolvedTarget(
                label=_unique_label(lbl),
                source_spec=spec,
                safetensors_files=st_list,
                adapter_config_path=cfg_path,
            )
        )

    return resolved


_TINKER_EXPERT_KEY_RE = re.compile(r"(?:^|\.)experts(?:\.|$)")
_TINKER_INDEXED_EXPERT_KEY_RE = re.compile(r"(?:^|\.)experts\.\d+(?:\.|$)")


def _is_tinker_indexed_expert_key(base: str) -> bool:
    """Return True when the pre-adapter base key is ALREADY indexed to a specific expert (e.g. `.experts.0.conv`)."""
    raw = base.split("::", 1)[0]
    return _TINKER_INDEXED_EXPERT_KEY_RE.search(raw) is not None


def _is_tinker_expert_key(base: str) -> bool:
    """Return True ONLY for unindexed batched MoE `.experts` modules (excludes already-indexed `.experts.<idx>.*`)."""
    raw = base.split("::", 1)[0]
    return (_TINKER_EXPERT_KEY_RE.search(raw) is not None) and (_TINKER_INDEXED_EXPERT_KEY_RE.search(raw) is None)


def _expand_moe_expert_base_name(base: str, expert_idx: int) -> str:
    """Expand a batched 3D MoE base key into its per-expert canonical base key.

    Mirrors `tinker_cookbook.weights._merge_utils.plan_expert_ops` (`target_key.replace(".experts", f".experts.{e}")`)
    while preserving any optional `::<adapter>` tag.
    """
    if "::" in base:
        raw, adp = base.split("::", 1)
        adp_tag = f"::{adp}"
    else:
        raw, adp_tag = base, ""
    if ".experts." in raw:
        exp_raw = raw.replace(".experts.", f".experts.{expert_idx}.", 1)
    elif raw.startswith("experts."):
        exp_raw = f"experts.{expert_idx}.{raw[len('experts.'):]}"
    elif raw.endswith(".experts"):
        exp_raw = f"{raw}.{expert_idx}"
    else:
        exp_raw = f"{raw}.expert_{expert_idx}"
    return f"{exp_raw}{adp_tag}"


def _classify_3d_lora_pair(
    base: str,
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    adapter_config: Mapping[str, Any],
) -> Tuple[str, int, int]:
    """Classify a `>2D` `(lora_A, lora_B)` pair into `('moe_empty', 0, 0)`, `('moe', num_experts, rank)`, or `('conv', 0, rank)`.

    Implements exact `tinker_cookbook.weights._merge.expand_expert_lora_tensors` broadcasting and fail-closed
    validation for unindexed batched 3D MoE expert tensors while preserving already-indexed `.experts.<idx>.*`
    layers strictly on the ordinary Conv path:
      - `lora_A`: `(E_a, r, in_dim)`
      - `lora_B`: `(E_b, out_dim, r)`
      - Broadcasts `E_a == 1` across `E_b > 1` (shared A, e.g. `w1`/`w3`), `E_b == 1` across `E_a > 1`
        (shared B, e.g. `w2`), or matched per-expert `E_a == E_b > 1`.
      - Rejects `(E_a == 1 and E_b == 1)`, mismatched `E_a != E_b`, rank mismatch, mixed 2D/3D on batched `.experts`,
        and half-empty placeholders fail-closed with `LoRAExtractorError`.
      - Skips dual-empty placeholders (`a_size == 0 and b_size == 0`) on batched `.experts` matching `tinker_cookbook`.
    """
    is_indexed_exp = _is_tinker_indexed_expert_key(base)
    is_exp = _is_tinker_expert_key(base)
    a_size = int(math.prod(a_shape))
    b_size = int(math.prod(b_shape))

    if a_size == 0 or b_size == 0:
        if is_exp and a_size == 0 and b_size == 0:
            return "moe_empty", 0, 0
        raise LoRAExtractorError(
            f"Empty/mismatched LoRA tensor on layer {base!r}: A={a_shape}, B={b_shape}"
        )

    if is_exp and (len(a_shape) != 3 or len(b_shape) != 3):
        raise LoRAExtractorError(
            f"Expert LoRA tensors on {base!r} must both be 3D (or both 2D), got A={a_shape}, B={b_shape}"
        )

    if len(a_shape) == 3 and len(b_shape) == 3 and not is_indexed_exp:
        ea, ra_moe, in_moe = int(a_shape[0]), int(a_shape[1]), int(a_shape[2])
        eb, out_moe, rb_moe = int(b_shape[0]), int(b_shape[1]), int(b_shape[2])
        moe_broadcast_ok = (
            (ea == eb and ea > 1)
            or (ea == 1 and eb > 1)
            or (eb == 1 and ea > 1)
        )
        is_moe = (ra_moe == rb_moe and ra_moe > 0 and in_moe > 0 and out_moe > 0 and moe_broadcast_ok)
        is_conv1d = (
            int(a_shape[0]) == int(b_shape[1])
            and int(b_shape[2]) == 1
            and int(a_shape[0]) > 0
            and int(a_shape[1]) > 0
            and int(a_shape[2]) > 0
            and int(b_shape[0]) > 0
        )

        if is_exp:
            if not (ra_moe == rb_moe and ra_moe > 0 and in_moe > 0 and out_moe > 0):
                raise LoRAExtractorError(
                    f"Invalid 3D MoE LoRA rank/dimensions on {base!r}: A={a_shape}, B={b_shape}"
                )
            if ea == 1 and eb == 1:
                raise LoRAExtractorError(
                    f"Cannot broadcast 3D MoE LoRA on {base!r}: both A and B have 1 expert (A={a_shape}, B={b_shape})"
                )
            if not moe_broadcast_ok:
                raise LoRAExtractorError(
                    f"3D MoE expert count mismatch on {base!r}: A has {ea} experts, B has {eb} experts "
                    f"(A={a_shape}, B={b_shape})"
                )
            return "moe", max(ea, eb), ra_moe

        if is_moe and not is_conv1d:
            return "moe", max(ea, eb), ra_moe
        if is_conv1d and not is_moe:
            return "conv", 0, int(a_shape[0])
        if is_conv1d and is_moe:
            cfg_r = _match_rank_from_config(base, adapter_config) if adapter_config else None
            if cfg_r is not None:
                if cfg_r == ra_moe and cfg_r != int(a_shape[0]):
                    return "moe", max(ea, eb), ra_moe
                if cfg_r == int(a_shape[0]) and cfg_r != ra_moe:
                    return "conv", 0, int(a_shape[0])
            return "conv", 0, int(a_shape[0])

        raise LoRAExtractorError(
            f"Incompatible 3D LoRA shapes on {base!r} (neither valid Conv1D LoCon nor valid 3D MoE): "
            f"A={a_shape}, B={b_shape}"
        )

    # Ordinary Conv1D/Conv2D/Conv3D LoCon (including already-indexed `.experts.<idx>.conv`): validate rank compatibility
    r_conv = int(a_shape[0])
    if r_conv <= 0 or len(b_shape) < 2 or int(b_shape[1]) != r_conv or int(math.prod(b_shape[2:])) != 1:
        raise LoRAExtractorError(
            f"Incompatible Conv LoCon shapes on {base!r}: A={a_shape}, B={b_shape}"
        )
    return "conv", 0, r_conv


def inspect_lora_target(target: ResolvedTarget) -> Dict[str, Any]:
    """Fast header-only inspection with strict safetensors validation and cross-shard duplicate rejection."""
    all_keys: List[str] = []
    seen_keys: set[str] = set()
    key_shapes: Dict[str, Tuple[int, ...]] = {}
    meta_merged: Dict[str, str] = {}
    dtype_counts: Dict[str, int] = defaultdict(int)
    total_bytes = 0
    for fpath in target.safetensors_files:
        with fpath.open("rb") as f:
            _, fsize, desc, meta = _validate_safetensors_fd(f, fpath)
        total_bytes += fsize
        meta_merged.update(meta)
        for k, info in desc.items():
            if k in seen_keys:
                raise SafeTensorsFormatError(f"Duplicate tensor key {k!r} across shards in {target.label}")
            seen_keys.add(k)
            all_keys.append(k)
            key_shapes[k] = tuple(int(x) for x in info["shape"])
            dtype_counts[str(info["dtype"])] += 1

    adapter_config: Dict[str, Any] = {}
    if target.adapter_config_path is not None and target.adapter_config_path.is_file():
        adapter_config = json.loads(target.adapter_config_path.read_text(encoding="utf-8"))

    slot_counts: Dict[str, int] = defaultdict(int)
    group_shapes: Dict[str, Dict[str, Tuple[int, ...]]] = defaultdict(dict)
    bases: set[str] = set()
    unmatched: List[str] = []
    for k in sorted(all_keys):
        matched = False
        for pat, slot in _SUFFIX_RULES:
            m = pat.match(k)
            if m:
                base = m.group("base")
                adp = m.groupdict().get("adp")
                grp_key = f"{base}::{adp}" if (adp and adp != "default") else base
                slot_counts[slot] += 1
                group_shapes[grp_key][slot] = key_shapes[k]
                bases.add(base)
                matched = True
                break
        if not matched:
            unmatched.append(k)

    moe_3d_groups = 0
    moe_expanded_matrices = 0
    moe_empty_placeholders = 0
    has_non_moe_peft = bool(slot_counts.get("emb_A", 0))
    for grp_key, sh_map in sorted(group_shapes.items()):
        a_sh = sh_map.get("A")
        b_sh = sh_map.get("B")
        is_peft_pair = a_sh is not None and b_sh is not None
        if not is_peft_pair and "down" in sh_map and "up" in sh_map:
            a_sh, b_sh = sh_map["down"], sh_map["up"]
        elif not is_peft_pair and "diffusers_down" in sh_map and "diffusers_up" in sh_map:
            a_sh, b_sh = sh_map["diffusers_down"], sh_map["diffusers_up"]
        if a_sh is not None and b_sh is not None and "mid" not in sh_map:
            a_empty = int(math.prod(a_sh)) == 0
            b_empty = int(math.prod(b_sh)) == 0
            if a_empty or b_empty:
                if _is_tinker_expert_key(grp_key) and a_empty and b_empty:
                    moe_empty_placeholders += 1
                    continue
                raise LoRAExtractorError(
                    f"Empty/mismatched LoRA tensor on layer {grp_key!r}: A={a_sh}, B={b_sh}"
                )
            if len(a_sh) > 2 or len(b_sh) > 2:
                kind_3d, n_exp, _ = _classify_3d_lora_pair(grp_key, a_sh, b_sh, adapter_config)
                if kind_3d == "moe":
                    moe_3d_groups += 1
                    moe_expanded_matrices += n_exp
                    continue
            if is_peft_pair:
                has_non_moe_peft = True

    locs = [parse_layer_location(b) for b in sorted(bases)]
    arch = infer_architecture_family(sorted(bases), locs, adapter_config=adapter_config, metadata=meta_merged)
    formats = _classify_formats_from_slots(slot_counts, adapter_config)
    if moe_3d_groups > 0:
        if not has_non_moe_peft and "peft_lora" in formats:
            formats = [f for f in formats if f != "peft_lora"]
        if "tinker_moe_lora" not in formats:
            formats = sorted(formats + ["tinker_moe_lora"])
    out: Dict[str, Any] = {
        "label": target.label,
        "source_spec": target.source_spec,
        "files": [str(f) for f in target.safetensors_files],
        "size_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "tensor_count": len(all_keys),
        "matched_layer_groups": len(bases),
        "unmatched_tensor_count": len(unmatched),
        "dtypes": dict(sorted(dtype_counts.items())),
        "slot_counts": dict(sorted(slot_counts.items())),
        "adapter_formats_detected": formats,
        "architecture_family": arch,
        "has_adapter_config": bool(adapter_config),
        "metadata_keys": sorted(meta_merged.keys()),
    }
    if moe_3d_groups > 0 or moe_empty_placeholders > 0:
        out["moe_3d_layer_groups"] = moe_3d_groups
        out["moe_expanded_expert_matrices"] = moe_expanded_matrices
        if moe_empty_placeholders > 0:
            out["moe_empty_placeholders_skipped"] = moe_empty_placeholders
    return out


def _classify_formats_from_slots(slot_counts: Mapping[str, int], adapter_config: Mapping[str, Any]) -> List[str]:
    fmts: List[str] = []
    if slot_counts.get("A", 0) or slot_counts.get("B", 0) or slot_counts.get("emb_A", 0):
        fmts.append("peft_lora")
    if slot_counts.get("down", 0) or slot_counts.get("up", 0):
        fmts.append("lycoris_locon" if slot_counts.get("mid", 0) else "kohya_lora")
    if slot_counts.get("diffusers_down", 0) or slot_counts.get("diffusers_up", 0):
        fmts.append("diffusers_lora")
    if slot_counts.get("dora_scale", 0) or bool(adapter_config.get("use_dora", False)):
        fmts.append("dora")
    if slot_counts.get("hada_w1_a", 0) or slot_counts.get("hada_w2_a", 0):
        fmts.append("lycoris_loha")
    if slot_counts.get("lokr_w1", 0) or slot_counts.get("lokr_w1_a", 0) or slot_counts.get("lokr_w2", 0) or slot_counts.get("lokr_w2_a", 0):
        fmts.append("lycoris_lokr")
    if slot_counts.get("diff", 0):
        fmts.append("lycoris_full_diff")
    if slot_counts.get("diff_b", 0) or slot_counts.get("lora_bias", 0):
        fmts.append("bias_diff")
    if slot_counts.get("ia3_on_input", 0):
        fmts.append("lycoris_ia3")
    return fmts or ["unknown"]


def load_arbitrary_lora(
    target: ResolvedTarget,
    *,
    store_dtype: np.dtype = np.float64,
    max_store_rank: int = 256,
    max_dense_elements: int = MAX_DENSE_SVD_ELEMENTS,
) -> LoadedLoRA:
    """Load ANY arbitrary LoRA target from validated single-FD reads and compute exact FP64 thin SVD."""
    raw_tensors: Dict[str, np.ndarray] = {}
    meta_merged: Dict[str, str] = {}
    total_bytes = 0
    file_hashes: List[str] = []

    for fpath in target.safetensors_files:
        tdict, meta, _, fsize, fsha = _load_safetensors_numpy_with_hash(fpath)
        total_bytes += fsize
        file_hashes.append(fsha)
        meta_merged.update(meta)
        overlap = set(raw_tensors.keys()) & set(tdict.keys())
        if overlap:
            raise SafeTensorsFormatError(
                f"Duplicate tensor key(s) across shards in {target.label}: {sorted(overlap)[:5]}"
            )
        raw_tensors.update(tdict)

    if len(file_hashes) == 1:
        combined_sha = file_hashes[0]
    else:
        combined_sha = hashlib.sha256(":".join(file_hashes).encode("utf-8")).hexdigest()

    adapter_config: Dict[str, Any] = {}
    if target.adapter_config_path is not None and target.adapter_config_path.is_file():
        adapter_config = json.loads(target.adapter_config_path.read_text(encoding="utf-8"))

    # Group tensors by base layer key (handling optional named PEFT adapter tags cleanly)
    groups: Dict[str, Dict[str, Any]] = defaultdict(dict)
    ia3_bases: set[str] = set()
    unmatched_raw: List[str] = []
    slot_counts: Dict[str, int] = defaultdict(int)

    for k, arr in raw_tensors.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise LoRAExtractorError(f"Non-finite values in tensor {k!r} of {target.label}")
        matched = False
        for pat, slot in _SUFFIX_RULES:
            m = pat.match(k)
            if m:
                base = m.group("base")
                adp = m.groupdict().get("adp")
                if adp and adp != "default":
                    base = f"{base}::{adp}"
                groups[base][slot] = arr
                slot_counts[slot] += 1
                if slot == "ia3_on_input":
                    ia3_bases.add(base)
                matched = True
                break
        if not matched:
            unmatched_raw.append(k)

    # Resolve IA3 `.weight` tensors paired with `.on_input`
    unmatched: List[str] = []
    for k in unmatched_raw:
        if k.endswith(".weight"):
            base = k[:-7]
            if base in ia3_bases:
                groups[base]["ia3_weight"] = raw_tensors[k]
                continue
        unmatched.append(k)

    del raw_tensors

    matrices: List[LoraMatrixSVD] = []
    seen_matrix_names: set[str] = set()
    vector_diffs: List[VectorDiffRecord] = []
    formats_seen: set[str] = set()
    dora_count = 0

    def _register_matrix(rec: LoraMatrixSVD) -> None:
        if rec.name in seen_matrix_names:
            raise LoRAExtractorError(f"Duplicate matrix key {rec.name!r} in {target.label}")
        seen_matrix_names.add(rec.name)
        matrices.append(rec)

    for base in sorted(groups.keys()):
        g = groups[base]
        loc = parse_layer_location(base.split("::", 1)[0])
        tensor_alpha: Optional[float] = None
        alpha_vec: Optional[np.ndarray] = None
        if "alpha" in g:
            alpha_vec = np.asarray(g["alpha"], dtype=np.float64).reshape(-1)
            if alpha_vec.size >= 1:
                tensor_alpha = float(alpha_vec[0])

        dora_vec: Optional[np.ndarray] = None
        if "dora_scale" in g:
            dora_vec = np.asarray(g["dora_scale"], dtype=np.float32).reshape(-1)
            dora_count += 1
            formats_seen.add("dora")

        # 1) Standard LoRA / DoRA / LoCon / Tinker 3D Shared-Factor MoE (PEFT, Kohya, Diffusers)
        a_arr = g.get("A")
        b_arr = g.get("B")
        kind_hint = "peft_lora"
        if a_arr is None and b_arr is None and "down" in g and "up" in g:
            a_arr, b_arr = g["down"], g["up"]
            kind_hint = "kohya_lora"
        elif a_arr is None and b_arr is None and "diffusers_down" in g and "diffusers_up" in g:
            a_arr, b_arr = g["diffusers_down"], g["diffusers_up"]
            kind_hint = "diffusers_lora"
        elif a_arr is None and b_arr is None and "emb_A" in g and "emb_B" in g:
            a_arr, b_arr = g["emb_A"], g["emb_B"]
            kind_hint = "lora_embedding"

        if a_arr is not None and b_arr is not None:
            if "mid" not in g and (a_arr.size == 0 or b_arr.size == 0):
                if _is_tinker_expert_key(base) and a_arr.size == 0 and b_arr.size == 0:
                    continue
                raise LoRAExtractorError(
                    f"Empty/mismatched LoRA tensor on layer {base!r}: A={a_arr.shape}, B={b_arr.shape}"
                )
            conv_kshape: Tuple[int, ...] = ()
            adapter_kind = "dora" if dora_vec is not None else (
                "lora_embedding" if kind_hint == "lora_embedding" else "lora"
            )

            if "mid" in g:
                formats_seen.add(kind_hint)
                # Exact per-entry exponent-preserving Tucker LoCon: einsum('ij...,jr,ip->pr...', mid, down_2d, up_2d)
                mid_64 = np.asarray(g["mid"], dtype=np.float64)
                conv_kshape = tuple(int(x) for x in mid_64.shape[2:])
                r_up, r_down = int(mid_64.shape[0]), int(mid_64.shape[1])
                down_64 = np.asarray(a_arr, dtype=np.float64).reshape(r_down, -1)
                up_u, e_up, z_up = _normalize_factor_exp(
                    np.asarray(b_arr, dtype=np.float64).reshape(b_arr.shape[0], r_up), context="Tucker LoCon up"
                )
                alpha, scale, sc_mant, sc_exp, srule = _resolve_scale(
                    base=base, rank=r_down, tensor_alpha=tensor_alpha, adapter_config=adapter_config, metadata=meta_merged
                )
                if not math.isfinite(sc_mant):
                    raise LoRAExtractorError("Non-finite scale in Tucker LoCon")
                A_eff, e_a, A_abs, e_abs_a, z_a = _tucker_2factor_contract_with_exp(
                    mid_64, down_64, active_rows=np.any(up_u != 0.0, axis=0), context="Tucker LoCon mid@down contraction"
                )
                if sc_mant == 0.0 or z_up or z_a:
                    out_d = int(up_u.shape[0])
                    in_d = int(down_64.shape[1]) * int(np.prod(conv_kshape) if conv_kshape else 1)
                    k_z = min(out_d, in_d, r_up)
                    U = np.eye(out_d, k_z, dtype=np.float64)
                    s = np.zeros((k_z,), dtype=np.float64)
                    Vt = np.eye(k_z, in_d, dtype=np.float64)
                else:
                    sc_m, esc = math.frexp(abs(sc_mant))
                    sign = -1.0 if sc_mant < 0.0 else 1.0
                    ae_n = _vec_norm_f64(A_eff)
                    ae_an = _vec_norm_f64(A_abs)
                    if ae_an > 0.0:
                        _check_mode_vs_exp_comp_abs(
                            np.array([ae_n], dtype=np.float64),
                            e_a,
                            np.array([ae_an], dtype=np.float64),
                            e_abs_a,
                            context="Tucker LoCon mid@down contraction",
                        )
                    U, s_u, Vt, e_lr, dust_lr = _exact_lowrank_svd_with_exp(up_u, A_eff, scale=sign * sc_m)
                    comp_tlc = sc_m * np.sum((np.abs(U).T @ np.abs(up_u)) * (np.abs(Vt) @ A_abs.T), axis=1)
                    _check_mode_vs_exp_comp_abs(s_u, e_a + e_lr, comp_tlc, e_abs_a, context="Tucker LoCon")
                    s = _ldexp_singular_values_checked(
                        s_u, e_up + e_a + esc + sc_exp + e_lr, context="Tucker LoCon singular value", dust_mask=dust_lr
                    )
                full_s = s
                orig_r = r_down
                adapter_kind = "locon_tucker"
                formats_seen.add("lycoris_locon")
            elif a_arr.ndim > 2 or b_arr.ndim > 2:
                kind_3d, num_experts, r_3d = _classify_3d_lora_pair(
                    base, tuple(int(x) for x in a_arr.shape), tuple(int(x) for x in b_arr.shape), adapter_config
                )
                if kind_3d == "moe_empty":
                    continue
                if kind_3d == "moe":
                    if dora_vec is not None:
                        raise LoRAExtractorError(
                            f"DoRA magnitude vector is not supported for 3D batched MoE layer {base!r}"
                        )
                    if alpha_vec is not None and alpha_vec.size not in (1, num_experts):
                        raise LoRAExtractorError(
                            f"Invalid alpha tensor size {alpha_vec.size} for {num_experts}-expert 3D MoE layer {base!r}"
                        )
                    formats_seen.add("tinker_moe_lora")
                    per_exp_alpha = alpha_vec is not None and alpha_vec.size == num_experts
                    if not per_exp_alpha:
                        alpha_u, scale_u, sc_mant_u, sc_exp_u, srule_u = _resolve_scale(
                            base=base,
                            rank=r_3d,
                            tensor_alpha=tensor_alpha,
                            adapter_config=adapter_config,
                            metadata=meta_merged,
                        )
                    shared_a = int(a_arr.shape[0]) == 1
                    shared_b = int(b_arr.shape[0]) == 1
                    a_shared_2d = a_arr[0] if shared_a else None
                    b_shared_2d = b_arr[0] if shared_b else None
                    for exp_idx in range(num_experts):
                        exp_base = _expand_moe_expert_base_name(base, exp_idx)
                        exp_loc = parse_layer_location(exp_base.split("::", 1)[0])
                        if per_exp_alpha:
                            alpha_e, scale_e, sc_mant_e, sc_exp_e, srule_e = _resolve_scale(
                                base=base,
                                rank=r_3d,
                                tensor_alpha=float(alpha_vec[exp_idx]),  # type: ignore[index]
                                adapter_config=adapter_config,
                                metadata=meta_merged,
                            )
                        else:
                            alpha_e, scale_e, sc_mant_e, sc_exp_e, srule_e = (
                                alpha_u,
                                scale_u,
                                sc_mant_u,
                                sc_exp_u,
                                srule_u,
                            )
                        a_e = a_shared_2d if a_shared_2d is not None else a_arr[exp_idx]
                        b_e = b_shared_2d if b_shared_2d is not None else b_arr[exp_idx]
                        U_e, s_e, Vt_e = exact_lowrank_svd(
                            b_e, a_e, scale=sc_mant_e, scale_exp=sc_exp_e, allow_dd_borderline_cert=True
                        )
                        _register_matrix(
                            LoraMatrixSVD(
                                name=exp_base,
                                canonical_name=exp_loc.canonical_name,
                                section=exp_loc.section,
                                block_index=exp_loc.block_index,
                                block_key=exp_loc.block_key,
                                module_type=exp_loc.module_type,
                                module_role=exp_loc.module_role,
                                adapter_kind="tinker_moe_lora",
                                naming_style=exp_loc.naming_style,
                                out_dim=int(U_e.shape[0]),
                                in_dim=int(Vt_e.shape[1]),
                                orig_rank=r_3d,
                                alpha=alpha_e,
                                scale=scale_e,
                                scale_rule=srule_e,
                                U=U_e.astype(store_dtype, copy=False),
                                s=s_e.astype(np.float64, copy=False),
                                Vt=Vt_e.astype(store_dtype, copy=False),
                                full_s=s_e.astype(np.float64, copy=False),
                                conv_kernel_shape=(),
                                dora_scale=None,
                            )
                        )
                    continue
                # Standard Conv1D / Conv2D / Conv3D LoCon
                formats_seen.add(kind_hint)
                r = r_3d
                if a_arr.ndim > 2:
                    conv_kshape = tuple(int(x) for x in a_arr.shape[2:])
                elif b_arr.ndim > 2:
                    conv_kshape = tuple(int(x) for x in b_arr.shape[2:])
                A_2d = np.asarray(a_arr, dtype=np.float64).reshape(r, -1)
                B_2d = np.asarray(b_arr, dtype=np.float64).reshape(b_arr.shape[0], r)
                alpha, scale, sc_mant, sc_exp, srule = _resolve_scale(
                    base=base, rank=r, tensor_alpha=tensor_alpha, adapter_config=adapter_config, metadata=meta_merged
                )
                U, s, Vt = exact_lowrank_svd(B_2d, A_2d, scale=sc_mant, scale_exp=sc_exp)
                full_s = s
                orig_r = r
                adapter_kind = "dora" if dora_vec is not None else "locon"
                formats_seen.add("lycoris_locon")
            else:
                formats_seen.add(kind_hint)
                r = int(a_arr.shape[0])
                alpha, scale, sc_mant, sc_exp, srule = _resolve_scale(
                    base=base, rank=r, tensor_alpha=tensor_alpha, adapter_config=adapter_config, metadata=meta_merged
                )
                U, s, Vt = exact_lowrank_svd(b_arr, a_arr, scale=sc_mant, scale_exp=sc_exp)
                full_s = s
                orig_r = r

            _register_matrix(
                LoraMatrixSVD(
                    name=base,
                    canonical_name=loc.canonical_name,
                    section=loc.section,
                    block_index=loc.block_index,
                    block_key=loc.block_key,
                    module_type=loc.module_type,
                    module_role=loc.module_role,
                    adapter_kind=adapter_kind,
                    naming_style=loc.naming_style,
                    out_dim=int(U.shape[0]),
                    in_dim=int(Vt.shape[1]),
                    orig_rank=orig_r,
                    alpha=alpha,
                    scale=scale,
                    scale_rule=srule,
                    U=U.astype(store_dtype, copy=False),
                    s=s.astype(np.float64, copy=False),
                    Vt=Vt.astype(store_dtype, copy=False),
                    full_s=full_s.astype(np.float64, copy=False),
                    conv_kernel_shape=conv_kshape,
                    dora_scale=dora_vec,
                )
            )
            continue

        # 2) LyCORIS LoHa
        if all(k in g for k in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")):
            formats_seen.add("lycoris_loha")
            w1a, w1b, w2a, w2b = g["hada_w1_a"], g["hada_w1_b"], g["hada_w2_a"], g["hada_w2_b"]
            t1, t2 = g.get("hada_t1"), g.get("hada_t2")
            r_loha = int(w1a.shape[1]) if t1 is None else int(t1.shape[0])
            conv_kshape = tuple(int(x) for x in t1.shape[2:]) if (t1 is not None and t1.ndim > 2) else (
                tuple(int(x) for x in w1b.shape[2:]) if w1b.ndim > 2 else ()
            )
            alpha, scale, sc_mant, sc_exp, srule = _resolve_scale(
                base=base, rank=r_loha, tensor_alpha=tensor_alpha, adapter_config=adapter_config, metadata=meta_merged
            )
            U, s, Vt, full_s = exact_loha_svd(
                w1a,
                w1b,
                w2a,
                w2b,
                scale=sc_mant,
                scale_exp=sc_exp,
                t1=t1,
                t2=t2,
                max_store_rank=max_store_rank,
                max_dense_elements=max_dense_elements,
            )
            _register_matrix(
                LoraMatrixSVD(
                    name=base,
                    canonical_name=loc.canonical_name,
                    section=loc.section,
                    block_index=loc.block_index,
                    block_key=loc.block_key,
                    module_type=loc.module_type,
                    module_role=loc.module_role,
                    adapter_kind="loha",
                    naming_style=loc.naming_style,
                    out_dim=int(U.shape[0]),
                    in_dim=int(Vt.shape[1]),
                    orig_rank=int(min(len(full_s), max(r_loha, len(s)))),
                    alpha=alpha,
                    scale=scale,
                    scale_rule=srule,
                    U=U.astype(store_dtype, copy=False),
                    s=s.astype(np.float64, copy=False),
                    Vt=Vt.astype(store_dtype, copy=False),
                    full_s=full_s.astype(np.float64, copy=False),
                    conv_kernel_shape=conv_kshape,
                    dora_scale=dora_vec,
                )
            )
            continue

        # 3) LyCORIS LoKr
        has_w1 = ("lokr_w1" in g) or ("lokr_w1_a" in g and "lokr_w1_b" in g)
        has_w2 = ("lokr_w2" in g) or ("lokr_w2_a" in g and "lokr_w2_b" in g)
        if has_w1 and has_w2:
            formats_seen.add("lycoris_lokr")
            lokr_r = 0
            if "lokr_t2" in g and "lokr_w2" not in g:
                t2_arr = g["lokr_t2"]
                if t2_arr.ndim < 2 or int(t2_arr.shape[0]) <= 0 or int(t2_arr.shape[1]) <= 0:
                    raise LoRAExtractorError(f"Invalid Tucker LoKr core shape {t2_arr.shape} on layer {base!r}")
                lokr_r = int(t2_arr.shape[0])
                if "lokr_w1_a" in g and int(g["lokr_w1_a"].shape[1]) != lokr_r:
                    raise LoRAExtractorError(
                        f"Inconsistent Tucker LoKr ranks on layer {base!r}: "
                        f"lokr_t2.shape[0]={lokr_r} vs lokr_w1_a.shape[1]={g['lokr_w1_a'].shape[1]}"
                    )
            elif "lokr_w2_a" in g:
                lokr_r = int(g["lokr_w2_a"].shape[1])
            elif "lokr_w1_a" in g:
                lokr_r = int(g["lokr_w1_a"].shape[1])
            elif tensor_alpha is None and adapter_config:
                cfg_r = _match_rank_from_config(base, adapter_config)
                if cfg_r is not None:
                    lokr_r = cfg_r
            alpha, scale, sc_mant, sc_exp, srule = _resolve_scale(
                base=base, rank=lokr_r, tensor_alpha=tensor_alpha, adapter_config=adapter_config, metadata=meta_merged
            )
            U, s, Vt, full_s, conv_kshape = exact_lokr_svd(
                g.get("lokr_w1"),
                g.get("lokr_w1_a"),
                g.get("lokr_w1_b"),
                g.get("lokr_w2"),
                g.get("lokr_w2_a"),
                g.get("lokr_w2_b"),
                t2=g.get("lokr_t2"),
                scale=sc_mant,
                scale_exp=sc_exp,
                max_store_rank=max_store_rank,
            )
            _register_matrix(
                LoraMatrixSVD(
                    name=base,
                    canonical_name=loc.canonical_name,
                    section=loc.section,
                    block_index=loc.block_index,
                    block_key=loc.block_key,
                    module_type=loc.module_type,
                    module_role=loc.module_role,
                    adapter_kind="lokr",
                    naming_style=loc.naming_style,
                    out_dim=int(U.shape[0]),
                    in_dim=int(Vt.shape[1]),
                    orig_rank=int(len(s)),
                    alpha=alpha,
                    scale=scale,
                    scale_rule=srule,
                    U=U.astype(store_dtype, copy=False),
                    s=s.astype(np.float64, copy=False),
                    Vt=Vt.astype(store_dtype, copy=False),
                    full_s=full_s.astype(np.float64, copy=False),
                    conv_kernel_shape=conv_kshape,
                    dora_scale=dora_vec,
                )
            )
            continue

        # 4) LyCORIS Full Weight Diff (`*.diff`)
        if "diff" in g:
            formats_seen.add("lycoris_full_diff")
            arr = np.asarray(g["diff"], dtype=np.float64)
            if arr.ndim == 1:
                l2 = _vec_norm_f64(arr)
                vector_diffs.append(
                    VectorDiffRecord(
                        name=base,
                        canonical_name=loc.canonical_name,
                        block_key=loc.block_key,
                        kind="diff_1d",
                        shape=tuple(int(x) for x in arr.shape),
                        l2_norm=l2,
                        energy=l2 * l2,
                    )
                )
            else:
                conv_kshape = tuple(int(x) for x in arr.shape[2:]) if arr.ndim > 2 else ()
                mat2d = arr.reshape(arr.shape[0], -1)
                _check_dense_svd_budget(
                    int(mat2d.shape[0]),
                    int(mat2d.shape[1]),
                    max_dense_elements=max_dense_elements,
                    context="full_diff SVD",
                )
                U_full, full_s_u, Vt_full, e_fd, dust_fd = _dense_svd_with_exp(mat2d, context="full_diff SVD")
                full_s = _ldexp_singular_values_checked(full_s_u, e_fd, context="full_diff singular value", dust_mask=dust_fd)
                k = min(len(full_s), max_store_rank)
                _register_matrix(
                    LoraMatrixSVD(
                        name=base,
                        canonical_name=loc.canonical_name,
                        section=loc.section,
                        block_index=loc.block_index,
                        block_key=loc.block_key,
                        module_type=loc.module_type,
                        module_role=loc.module_role,
                        adapter_kind="full_diff",
                        naming_style=loc.naming_style,
                        out_dim=int(mat2d.shape[0]),
                        in_dim=int(mat2d.shape[1]),
                        orig_rank=int(len(full_s)),
                        alpha=1.0,
                        scale=1.0,
                        scale_rule="full_diff:unit",
                        U=U_full[:, :k].astype(store_dtype, copy=False),
                        s=full_s[:k].astype(np.float64, copy=False),
                        Vt=Vt_full[:k, :].astype(store_dtype, copy=False),
                        full_s=full_s.astype(np.float64, copy=False),
                        conv_kernel_shape=conv_kshape,
                        dora_scale=dora_vec,
                    )
                )
            continue

        # 5) 1D Bias / Steering / IA3 Vector Diffs
        for vk in ("diff_b", "lora_bias", "ia3_weight"):
            if vk in g:
                arr = np.asarray(g[vk], dtype=np.float64).reshape(-1)
                l2 = _vec_norm_f64(arr)
                formats_seen.add("lycoris_ia3" if vk == "ia3_weight" else "bias_diff")
                vector_diffs.append(
                    VectorDiffRecord(
                        name=base,
                        canonical_name=loc.canonical_name,
                        block_key=loc.block_key,
                        kind=vk,
                        shape=tuple(int(x) for x in g[vk].shape),
                        l2_norm=l2,
                        energy=l2 * l2,
                    )
                )

    raw_names = [m.name for m in matrices] + [v.name for v in vector_diffs]
    locs = [parse_layer_location(n.split("::", 1)[0]) for n in raw_names]
    arch = infer_architecture_family(raw_names, locs, adapter_config=adapter_config, metadata=meta_merged)
    style_counts: Dict[str, int] = defaultdict(int)
    for m in matrices:
        style_counts[m.naming_style] += 1
    dominant_style = max(style_counts.items(), key=lambda kv: kv[1])[0] if style_counts else "dot"

    fmts_sorted = sorted(formats_seen) if formats_seen else ["unknown"]
    if len(fmts_sorted) == 1:
        primary_fmt = fmts_sorted[0]
    elif "dora" in fmts_sorted and len(fmts_sorted) == 2:
        primary_fmt = "dora"
    else:
        primary_fmt = "mixed:" + "+".join(fmts_sorted)

    return LoadedLoRA(
        label=target.label,
        source_spec=target.source_spec,
        resolved_files=list(target.safetensors_files),
        combined_sha256=combined_sha,
        total_size_mib=total_bytes / (1024.0 * 1024.0),
        adapter_formats_detected=fmts_sorted,
        primary_adapter_format=primary_fmt,
        architecture_family=arch,
        naming_style=dominant_style,
        adapter_config=adapter_config,
        metadata=meta_merged,
        matrices=matrices,
        vector_diffs=vector_diffs,
        unmatched_tensors=sorted(unmatched),
        dora_layer_count=dora_count,
        dora_has_base_weights=False,
    )


# ---------------------------------------------------------------------------
# Real Asymmetric Group-INT4 Quantization (uint8 packed nibbles + FP16 scale/zp)
# ---------------------------------------------------------------------------
def quantize_group_int4(arr: np.ndarray, group_size: int = 64) -> Dict[str, np.ndarray]:
    """Pack any float tensor into real asymmetric 4-bit uint8 nibble pairs + FP16 scale/zero_point."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    orig_shape = x.shape
    flat = x.reshape(-1)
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
        raise LoRAExtractorError("INT4 group quantization encountered non-finite FP16 scale or zero-point")
    safe_scale = np.where(scale_f32 > 0.0, scale_f32, 1.0)
    q_raw = np.where(scale_f32 > 0.0, np.round((g - zp_f32) / safe_scale), 0.0)
    q = np.clip(q_raw, 0.0, 15.0).astype(np.uint8).reshape(-1)
    if q.size % 2 != 0:
        q = np.concatenate([q, np.zeros(1, dtype=np.uint8)])
    packed = (q[0::2] | (q[1::2] << 4)).astype(np.uint8)
    return {
        "qdata": packed,
        "scale": scale.reshape(-1),
        "zero": zp.reshape(-1),
        "shape": np.array(orig_shape, dtype=np.int32),
    }


def dequantize_group_int4(blob: Mapping[str, np.ndarray], group_size: int = 64) -> np.ndarray:
    """Exact inverse of `quantize_group_int4` returning float32 tensor of original shape."""
    packed = blob["qdata"]
    scale = blob["scale"].astype(np.float32)[:, None]
    zp = blob["zero"].astype(np.float32)[:, None]
    orig_shape = tuple(int(v) for v in blob["shape"].tolist())
    n_elem = int(np.prod(orig_shape)) if orig_shape else 1
    lo = (packed & 0x0F).astype(np.float32)
    hi = ((packed >> 4) & 0x0F).astype(np.float32)
    q = np.empty(packed.size * 2, dtype=np.float32)
    q[0::2] = lo
    q[1::2] = hi
    n_groups = scale.shape[0]
    g = q[: n_groups * group_size].reshape(n_groups, group_size)
    return (g * scale + zp).reshape(-1)[:n_elem].reshape(orig_shape)


# ---------------------------------------------------------------------------
# 1) Ridge & Basin Spectral Profile (Architecture-Agnostic, Pure FP64 Math)
# ---------------------------------------------------------------------------
def _ordered_section_blocks(mats: Sequence[LoraMatrixSVD]) -> Tuple[str, List[Tuple[int, str]]]:
    """Identify the primary depth-ordered block spine (largest indexed section) for ridge/basin scanning."""
    by_sec: Dict[str, Dict[int, str]] = defaultdict(dict)
    for m in mats:
        if m.block_index >= 0:
            by_sec[m.section][m.block_index] = m.block_key
    if not by_sec:
        return "global", []
    # Prefer the section with the most distinct blocks; tie-break by scale-invariant Frobenius norm
    sec_norms: Dict[str, List[float]] = defaultdict(list)
    for m in mats:
        if m.block_index >= 0:
            sec_norms[m.section].append(m.frob_norm)
    primary_sec = max(
        by_sec.keys(),
        key=lambda s: (len(by_sec[s]), _vec_norm_f64(np.array(sec_norms[s], dtype=np.float64))),
    )
    ordered = sorted(by_sec[primary_sec].items(), key=lambda kv: kv[0])
    return primary_sec, ordered


def _find_contiguous_spans(indices: Sequence[int]) -> List[Dict[str, int]]:
    if not indices:
        return []
    s_idx = sorted(set(indices))
    spans: List[Dict[str, int]] = []
    start = prev = s_idx[0]
    for cur in s_idx[1:]:
        if cur == prev + 1:
            prev = cur
        else:
            spans.append({"start_block": start, "end_block": prev, "length": prev - start + 1})
            start = prev = cur
    spans.append({"start_block": start, "end_block": prev, "length": prev - start + 1})
    return spans


def summarize_lora_ridges_and_basins(loaded: LoadedLoRA) -> Dict[str, Any]:
    """Extract exact scale-invariant FP64 spectral ridges, pruneable basins, shared-basis ranks, and depth coherence."""
    mats = loaded.matrices
    total_norm = _vec_norm_f64(np.array([m.frob_norm for m in mats], dtype=np.float64))
    vec_norm = _vec_norm_f64(np.array([v.l2_norm for v in loaded.vector_diffs], dtype=np.float64))
    has_energy = total_norm > 0.0

    # Unit-normalized per-matrix energy share in [0, 1] (sums to 1.0 when has_energy, immune to underflow at 1e-200!)
    def _mat_share(m: LoraMatrixSVD) -> float:
        return ((m.frob_norm / total_norm) ** 2) if has_energy else 0.0

    blk_share: Dict[str, float] = defaultdict(float)
    blk_e_raw: Dict[str, float] = defaultdict(float)
    blk_params: Dict[str, int] = defaultdict(int)
    mod_share: Dict[str, float] = defaultdict(float)
    role_share: Dict[str, float] = defaultdict(float)
    by_mod_shape: Dict[Tuple[str, int, int], List[LoraMatrixSVD]] = defaultdict(list)

    ranks_seen = sorted({m.orig_rank for m in mats})
    max_r = max((len(m.full_s) for m in mats), default=0)

    share_at_r: Dict[int, float] = {}
    cand_ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    for rk in cand_ranks:
        if rk <= max_r:
            if has_energy:
                s_rk_norm = _vec_norm_f64(
                    np.array([_vec_norm_f64(m.full_s[:rk]) / total_norm for m in mats], dtype=np.float64)
                )
                share_at_r[rk] = min(1.0, s_rk_norm * s_rk_norm)
            else:
                share_at_r[rk] = 0.0
    if max_r > 0 and max_r not in share_at_r:
        share_at_r[max_r] = 1.0 if has_energy else 0.0

    eff_ranks: List[float] = []
    stable_ranks: List[float] = []
    part_ratios: List[float] = []
    top1_shares: List[float] = []
    s1_s2_ratios: List[float] = []
    weighted_eff_num = 0.0
    total_lora_params = 0

    for m in mats:
        sh = _mat_share(m)
        p_cnt = m.orig_rank * (m.out_dim + m.in_dim)
        total_lora_params += p_cnt
        blk_share[m.block_key] += sh
        blk_e_raw[m.block_key] += m.energy
        blk_params[m.block_key] += p_cnt
        mod_share[m.module_type] += sh
        role_share[m.module_role] += sh
        by_mod_shape[(m.module_type, m.out_dim, m.in_dim)].append(m)

        er = m.shannon_effective_rank
        eff_ranks.append(er)
        weighted_eff_num += sh * er
        stable_ranks.append(m.stable_rank)
        part_ratios.append(m.participation_ratio)
        if m.frob_norm > 0.0 and m.full_s.size >= 1:
            top1_shares.append(float((m.full_s[0] / m.frob_norm) ** 2))
        if m.full_s.size >= 2 and abs(float(m.full_s[1])) > 0.0:
            s1_s2_ratios.append(float(abs(m.full_s[0]) / abs(m.full_s[1])))

    sorted_blks = sorted(blk_share.items(), key=lambda kv: -kv[1])
    sorted_mats = sorted(mats, key=lambda m: -m.frob_norm)

    def _count_for_thr(shares: Sequence[float], thr: float) -> int:
        if not shares or not has_energy:
            return 0
        c = 0.0
        for i, v in enumerate(shares, 1):
            c += v
            if c >= thr:
                return i
        return len(shares)

    b50 = _count_for_thr([v for _, v in sorted_blks], 0.50)
    b80 = _count_for_thr([v for _, v in sorted_blks], 0.80)
    b90 = _count_for_thr([v for _, v in sorted_blks], 0.90)
    m50 = _count_for_thr([_mat_share(m) for m in sorted_mats], 0.50)
    m80 = _count_for_thr([_mat_share(m) for m in sorted_mats], 0.80)
    m90 = _count_for_thr([_mat_share(m) for m in sorted_mats], 0.90)

    # Dynamic ridge peak windows and cold basin detection across primary depth spine
    primary_sec, spine = _ordered_section_blocks(mats)
    n_spine = len(spine)
    spine_share_total = sum(blk_share.get(bk, 0.0) for _, bk in spine)
    win_len = max(1, min(n_spine, int(round(0.16 * n_spine)))) if n_spine > 0 else 0
    best_win = (0, 0, 0.0, "")
    if n_spine > 0 and win_len > 0:
        for i in range(0, n_spine - win_len + 1):
            w_s = sum(blk_share.get(spine[j][1], 0.0) for j in range(i, i + win_len))
            if w_s > best_win[2]:
                b_start, b_end = spine[i][0], spine[i + win_len - 1][0]
                best_win = (b_start, b_end, w_s, f"{primary_sec}.{b_start}..{b_end}")

    hot_ridge_indices: List[int] = []
    cold_basin_indices: List[int] = []
    cold_basin_share = 0.0
    cold_basin_params = 0
    if n_spine > 0 and spine_share_total > 0.0:
        uniform = spine_share_total / float(n_spine)
        spine_vals = np.array([blk_share.get(bk, 0.0) for _, bk in spine], dtype=np.float64)
        hot_thr = max(1.5 * uniform, float(np.mean(spine_vals) + 0.75 * np.std(spine_vals)))
        cold_thr = 0.5 * uniform
        for b_idx, bk in spine:
            bs = blk_share.get(bk, 0.0)
            if bs >= hot_thr:
                hot_ridge_indices.append(b_idx)
            if bs <= cold_thr:
                cold_basin_indices.append(b_idx)
                cold_basin_share += bs
                cold_basin_params += blk_params.get(bk, 0)

    # Global spectral knee (minimum uniform rank reaching 80% / 90% / 95% energy)
    def _rank_for_energy(thr: float) -> int:
        if max_r == 0 or not has_energy:
            return 0
        for rk in range(1, max_r + 1):
            sn = _vec_norm_f64(
                np.array([_vec_norm_f64(m.full_s[:rk]) / total_norm for m in mats], dtype=np.float64)
            )
            if (sn * sn) >= thr:
                return rk
        return max_r

    r_knee_80 = _rank_for_energy(0.80)
    r_knee_90 = _rank_for_energy(0.90)
    r_knee_95 = _rank_for_energy(0.95)
    spectral_tail_param_frac_above_r90 = (
        round(100.0 * max(0.0, 1.0 - (float(r_knee_90) / max(1.0, float(max_r)))), 2) if max_r > 0 else 0.0
    )

    # Cross-layer shared-basis rank@80/90% grouped safely by (module_type, out_dim, in_dim)
    shared_basis: Dict[str, Any] = {}
    for (mod_t, odim, idim), items in sorted(by_mod_shape.items()):
        if len(items) < 3:
            continue
        k_take = min(4, min(m.U.shape[1] for m in items))
        if k_take == 0:
            continue
        grp_norm = _vec_norm_f64(np.array([m.frob_norm for m in items], dtype=np.float64))
        if grp_norm == 0.0:
            continue
        U_stack = np.hstack([m.U[:, :k_take] * (m.s[:k_take] / grp_norm) for m in items])
        V_stack = np.hstack([m.Vt[:k_take, :].T * (m.s[:k_take] / grp_norm) for m in items])
        su = np.linalg.svd(U_stack, compute_uv=False)
        sv = np.linalg.svd(V_stack, compute_uv=False)
        su_n = _vec_norm_f64(su)
        sv_n = _vec_norm_f64(sv)
        if su_n == 0.0 or sv_n == 0.0:
            continue
        eu = np.cumsum((su / su_n) ** 2)
        ev = np.cumsum((sv / sv_n) ** 2)
        group_key = mod_t if sum(1 for (mt, _, _) in by_mod_shape if mt == mod_t) == 1 else f"{mod_t}[{odim}x{idim}]"
        group_share = sum(_mat_share(m) for m in items)
        shared_basis[group_key] = {
            "num_layers": len(items),
            "shape": [odim, idim],
            "energy_share_pct": round(100.0 * group_share, 2),
            "shared_U_rank_80pct": int(np.searchsorted(eu, 0.80) + 1),
            "shared_U_rank_90pct": int(np.searchsorted(eu, 0.90) + 1),
            "shared_V_rank_80pct": int(np.searchsorted(ev, 0.80) + 1),
            "shared_V_rank_90pct": int(np.searchsorted(ev, 0.90) + 1),
        }

    # Architecture-agnostic depth-wise steering coherence across top energy-bearing module types
    depth_coherence: Dict[str, Any] = {}
    top_mod_groups = sorted(by_mod_shape.items(), key=lambda kv: -sum(_mat_share(m) for m in kv[1]))[:6]
    for (mod_t, odim, idim), items in top_mod_groups:
        in_spine = {m.block_index: m for m in items if m.section == primary_sec and m.block_index >= 0 and m.s.size >= 1}
        if len(in_spine) < 3:
            continue
        s_blks = sorted(in_spine.keys())
        adj_in_all, adj_out_all = [], []
        adj_in_hot, adj_out_hot = [], []
        for idx_a, idx_b in zip(s_blks[:-1], s_blks[1:]):
            if idx_b != idx_a + 1:
                continue
            c_in = abs(float(np.dot(in_spine[idx_a].Vt[0], in_spine[idx_b].Vt[0])))
            c_out = abs(float(np.dot(in_spine[idx_a].U[:, 0], in_spine[idx_b].U[:, 0])))
            adj_in_all.append(c_in)
            adj_out_all.append(c_out)
            if best_win[0] <= idx_a < best_win[1]:
                adj_in_hot.append(c_in)
                adj_out_hot.append(c_out)
        hot_blks = [b for b in s_blks if best_win[0] <= b <= best_win[1]]
        hot_in_pair, hot_out_pair = [], []
        for i in range(len(hot_blks)):
            for j in range(i + 1, len(hot_blks)):
                hot_in_pair.append(abs(float(np.dot(in_spine[hot_blks[i]].Vt[0], in_spine[hot_blks[j]].Vt[0]))))
                hot_out_pair.append(abs(float(np.dot(in_spine[hot_blks[i]].U[:, 0], in_spine[hot_blks[j]].U[:, 0]))))
        gkey = mod_t if sum(1 for (mt, _, _) in by_mod_shape if mt == mod_t) == 1 else f"{mod_t}[{odim}x{idim}]"
        depth_coherence[gkey] = {
            "adjacent_top1_input_abs_cos_all_mean": round(float(np.mean(adj_in_all)), 4) if adj_in_all else 0.0,
            "adjacent_top1_output_abs_cos_all_mean": round(float(np.mean(adj_out_all)), 4) if adj_out_all else 0.0,
            "adjacent_top1_input_abs_cos_peak_window_mean": round(float(np.mean(adj_in_hot)), 4) if adj_in_hot else 0.0,
            "adjacent_top1_output_abs_cos_peak_window_mean": round(float(np.mean(adj_out_hot)), 4) if adj_out_hot else 0.0,
            "peak_window_all_pairs_input_abs_cos_mean": round(float(np.mean(hot_in_pair)), 4) if hot_in_pair else 0.0,
            "peak_window_all_pairs_output_abs_cos_mean": round(float(np.mean(hot_out_pair)), 4) if hot_out_pair else 0.0,
        }

    # DoRA magnitude ridge telemetry (strictly honest: directional SVD + magnitude vector summary)
    dora_summary: Optional[Dict[str, Any]] = None
    if loaded.dora_layer_count > 0:
        cvs, mins, maxs, means = [], [], [], []
        for m in mats:
            if m.dora_scale is not None and m.dora_scale.size > 0:
                mv = m.dora_scale.astype(np.float64)
                mu = float(np.mean(mv))
                sd = float(np.std(mv))
                means.append(mu)
                cvs.append((sd / abs(mu)) if abs(mu) > 0.0 else 0.0)
                mins.append(float(np.min(mv)))
                maxs.append(float(np.max(mv)))
        dora_summary = {
            "dora_layer_count": loaded.dora_layer_count,
            "base_weights_provided": False,
            "note": "Exact FP64 SVD is computed over the directional low-rank update scale*B@A; DoRA row magnitude vectors are summarized and preserved losslessly without fabricating base weights W_0.",
            "magnitude_mean_across_layers": round(float(np.mean(means)), 5) if means else 0.0,
            "magnitude_cv_mean": round(float(np.mean(cvs)), 5) if cvs else 0.0,
            "magnitude_min": round(min(mins), 5) if mins else 0.0,
            "magnitude_max": round(max(maxs), 5) if maxs else 0.0,
        }

    # Deterministic #1009 / #983-aligned spectral routing tag (ZERO AI, pure FP64 thresholds)
    mean_eff_r = float(np.mean(eff_ranks)) if eff_ranks else 0.0
    med_orig_r = float(np.median([m.orig_rank for m in mats])) if mats else 0.0
    r1_pct = 100.0 * share_at_r.get(1, 0.0) if has_energy else 0.0
    r2_pct = 100.0 * share_at_r.get(2, share_at_r.get(1, 0.0)) if has_energy else 0.0
    eff_over_orig = (mean_eff_r / max(1.0, med_orig_r)) if med_orig_r > 0 else 1.0
    if not mats or not has_energy:
        lora_routing_tag = "FLAT_IRREDUCIBLE"
        routing_reason = "no_matrix_energy_present"
    elif (r1_pct >= 40.0 or r2_pct >= 60.0 or eff_over_orig <= 0.45):
        lora_routing_tag = "RIDGE_STEERABLE"
        routing_reason = f"concentrated_ridge(r1={r1_pct:.1f}%,r2={r2_pct:.1f}%,effR/r={eff_over_orig:.2f})"
    elif (eff_over_orig >= 0.72 and r2_pct < 35.0):
        lora_routing_tag = "FLAT_IRREDUCIBLE"
        routing_reason = f"flat_high_entropy_spectrum(r2={r2_pct:.1f}%,effR/r={eff_over_orig:.2f})->route_to_verified_ledger"
    else:
        lora_routing_tag = "BASIN_REPULSION"
        routing_reason = f"moderate_rank_subspace(r2={r2_pct:.1f}%,effR/r={eff_over_orig:.2f})->subspace_projector_candidate"

    # Standardized per-block energy & routing manifest (#1009 contract)
    mats_by_blk: Dict[str, List[LoraMatrixSVD]] = defaultdict(list)
    for m in mats:
        mats_by_blk[m.block_key].append(m)
    uniform_blk_share = (1.0 / max(1, len(sorted_blks))) if has_energy else 0.0
    per_block_energy_profile: List[Dict[str, Any]] = []
    for bk, bsh in sorted_blks:
        bmats = mats_by_blk[bk]
        b_eff = float(np.mean([m.shannon_effective_rank for m in bmats])) if bmats else 0.0
        b_norm = _vec_norm_f64(np.array([m.frob_norm for m in bmats], dtype=np.float64))
        if b_norm > 0.0:
            b_r1_n = _vec_norm_f64(
                np.array([float(m.full_s[0]) / b_norm for m in bmats if m.full_s.size >= 1], dtype=np.float64)
            )
            b_r1 = 100.0 * min(1.0, b_r1_n * b_r1_n)
        else:
            b_r1 = 0.0
        b_orig = float(np.median([m.orig_rank for m in bmats])) if bmats else 1.0
        if bsh <= 0.5 * uniform_blk_share:
            b_tag = "BASIN_REPULSION" if b_r1 >= 35.0 else "FLAT_IRREDUCIBLE"
        elif b_r1 >= 40.0 or (b_eff / max(1.0, b_orig)) <= 0.45:
            b_tag = "RIDGE_STEERABLE"
        elif (b_eff / max(1.0, b_orig)) >= 0.72 and b_r1 < 25.0:
            b_tag = "FLAT_IRREDUCIBLE"
        else:
            b_tag = "BASIN_REPULSION"
        per_block_energy_profile.append(
            {
                "block_key": bk,
                "energy": round(blk_e_raw.get(bk, 0.0), 6),
                "energy_pct": round(100.0 * bsh, 3),
                "param_share_pct": round(100.0 * blk_params.get(bk, 0) / max(1, total_lora_params), 3),
                "num_matrices": len(bmats),
                "mean_shannon_effective_rank": round(b_eff, 3),
                "top1_energy_pct": round(b_r1, 2),
                "routing_tag": b_tag,
            }
        )

    return {
        "label": loaded.label,
        "source_spec": loaded.source_spec,
        "files": [str(f) for f in loaded.resolved_files],
        "sha256": loaded.combined_sha256,
        "original_size_mib": round(loaded.total_size_mib, 3),
        "architecture_family": loaded.architecture_family,
        "primary_adapter_format": loaded.primary_adapter_format,
        "adapter_formats_detected": loaded.adapter_formats_detected,
        "naming_style": loaded.naming_style,
        "routing_tag": lora_routing_tag,
        "routing_reason": routing_reason,
        "num_matrices": len(mats),
        "num_vector_diffs": len(loaded.vector_diffs),
        "unmatched_tensor_count": len(loaded.unmatched_tensors),
        "num_blocks": len(sorted_blks),
        "primary_block_section": primary_sec,
        "ranks_seen": ranks_seen,
        "total_frob_norm": round(total_norm, 5) if (total_norm == 0.0 or total_norm >= 1e-4) else float(f"{total_norm:.6e}"),
        "vector_diff_total_l2_norm": round(vec_norm, 5) if (vec_norm == 0.0 or vec_norm >= 1e-4) else float(f"{vec_norm:.6e}"),
        "spectral_shape": {
            "mean_shannon_effective_rank": round(mean_eff_r, 3),
            "median_shannon_effective_rank": round(float(np.median(eff_ranks)), 3) if eff_ranks else 0.0,
            "energy_weighted_effective_rank": round(weighted_eff_num, 3) if has_energy else 0.0,
            "mean_stable_rank": round(float(np.mean(stable_ranks)), 3) if stable_ranks else 0.0,
            "mean_participation_ratio": round(float(np.mean(part_ratios)), 3) if part_ratios else 0.0,
            "mean_top1_energy_share_pct": round(100.0 * float(np.mean(top1_shares)), 2) if top1_shares else 0.0,
            "median_s1_over_s2_gap": round(float(np.median(s1_s2_ratios)), 3) if s1_s2_ratios else 0.0,
            "energy_retained_pct_by_rank": {
                f"r{rk}": round(100.0 * val, 2) for rk, val in sorted(share_at_r.items())
            },
        },
        "ridges": {
            "blocks_for_50pct": f"{b50}/{len(sorted_blks)}",
            "blocks_for_80pct": f"{b80}/{len(sorted_blks)}",
            "blocks_for_90pct": f"{b90}/{len(sorted_blks)}",
            "matrices_for_50pct": f"{m50}/{len(mats)}",
            "matrices_for_80pct": f"{m80}/{len(mats)}",
            "matrices_for_90pct": f"{m90}/{len(mats)}",
            "peak_contiguous_window": best_win[3] or "none",
            "peak_contiguous_window_len": win_len,
            "peak_contiguous_window_energy_pct": round(100.0 * best_win[2], 2),
            "hot_ridge_spans": _find_contiguous_spans(hot_ridge_indices),
            "top_8_blocks": [
                {"block_key": bk, "energy_pct": round(100.0 * sh, 2)}
                for bk, sh in sorted_blks[:8]
            ],
            "per_block_energy_profile": per_block_energy_profile,
            "top_8_matrices": [
                {
                    "name": m.canonical_name,
                    "block_key": m.block_key,
                    "energy_pct": round(100.0 * _mat_share(m), 2),
                    "shannon_effective_rank": round(m.shannon_effective_rank, 3),
                }
                for m in sorted_mats[:8]
            ],
            "module_type_energy_pct": {
                k: round(100.0 * v, 2)
                for k, v in sorted(mod_share.items(), key=lambda kv: -kv[1])[:16]
            },
            "module_role_energy_pct": {
                k: round(100.0 * v, 2)
                for k, v in sorted(role_share.items(), key=lambda kv: -kv[1])
            },
        },
        "basins": {
            "spectral_knee_rank_80pct": r_knee_80,
            "spectral_knee_rank_90pct": r_knee_90,
            "spectral_knee_rank_95pct": r_knee_95,
            "spectral_tail_param_savings_above_r90_pct": spectral_tail_param_frac_above_r90,
            "cold_block_count": len(cold_basin_indices),
            "cold_block_spans": _find_contiguous_spans(cold_basin_indices),
            "cold_block_energy_share_pct": round(100.0 * cold_basin_share, 2),
            "cold_block_param_share_pct": round(100.0 * cold_basin_params / max(1, total_lora_params), 2),
        },
        "cross_layer_shared_basis": shared_basis,
        "depth_steering_coherence": depth_coherence,
        "dora_summary": dora_summary,
        "vector_diffs": [asdict(v) for v in loaded.vector_diffs[:32]],
        "_block_energy_map": dict(blk_share),
    }


# ---------------------------------------------------------------------------
# 2) Cross-LoRA Subspace Interference & Orthogonality Matrix
# ---------------------------------------------------------------------------
def compute_cross_lora_interference(
    loaded_loras: Mapping[str, LoadedLoRA],
    profiles: Mapping[str, Mapping[str, Any]],
    *,
    subspace_top_k: int = 4,
) -> Dict[str, Any]:
    """Exact pairwise Frobenius cosine, Grassmannian principal-angle overlap, and block localization correlation.

    Aligns matrices by `canonical_name` so even Kohya-format and PEFT-format LoRAs
    targeting the same base model are compared accurately!
    """
    names = sorted(loaded_loras.keys())
    canon_maps = {
        n: {m.canonical_name: m for m in loaded_loras[n].matrices}
        for n in names
    }
    norms = {
        n: _vec_norm_f64(np.array([m.frob_norm for m in loaded_loras[n].matrices], dtype=np.float64))
        for n in names
    }
    all_block_keys = sorted(
        {m.block_key for n in names for m in loaded_loras[n].matrices}
        | {bk for n in names for bk in profiles[n].get("_block_energy_map", {}).keys()}
    )

    frob_cos_mat: Dict[str, Dict[str, Optional[float]]] = {n: {} for n in names}
    subspace_overlap_mat: Dict[str, Dict[str, float]] = {n: {} for n in names}
    blk_corr_mat: Dict[str, Dict[str, float]] = {n: {} for n in names}
    shared_layer_counts: Dict[str, Dict[str, int]] = {n: {} for n in names}
    pair_verdicts: List[Dict[str, Any]] = []
    exact_offdiag_abs: List[float] = []
    upper_bound_offdiag_abs: List[float] = []

    def _blk_vec(n: str) -> np.ndarray:
        """Scale-invariant per-block normalized energy vector (immune to underflow at tiny weight scales)."""
        tot_n = norms[n]
        if tot_n == 0.0:
            return np.zeros(len(all_block_keys), dtype=np.float64)
        by_bk: Dict[str, List[float]] = defaultdict(list)
        for m in loaded_loras[n].matrices:
            by_bk[m.block_key].append(m.frob_norm / tot_n)
        return np.array(
            [(_vec_norm_f64(np.array(by_bk.get(bk, []), dtype=np.float64)) ** 2) for bk in all_block_keys],
            dtype=np.float64,
        )

    blk_vecs = {n: _blk_vec(n) for n in names}

    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            if i == j:
                frob_cos_mat[n1][n2] = 1.0
                subspace_overlap_mat[n1][n2] = 1.0
                blk_corr_mat[n1][n2] = 1.0
                shared_layer_counts[n1][n2] = len(canon_maps[n1])
                continue
            if j < i:
                frob_cos_mat[n1][n2] = frob_cos_mat[n2][n1]
                subspace_overlap_mat[n1][n2] = subspace_overlap_mat[n2][n1]
                blk_corr_mat[n1][n2] = blk_corr_mat[n2][n1]
                shared_layer_counts[n1][n2] = shared_layer_counts[n2][n1]
                continue

            shared = sorted(set(canon_maps[n1].keys()) & set(canon_maps[n2].keys()))
            c_stored = 0.0
            c_rad = 0.0
            has_truncation = False
            matched_cnt = 0
            pa_scores: List[float] = []
            pa_weights: List[float] = []
            zero_norm_pair = (norms[n1] == 0.0 or norms[n2] == 0.0)

            for k in shared:
                m1, m2 = canon_maps[n1][k], canon_maps[n2][k]
                if m1.out_dim == m2.out_dim and m1.in_dim == m2.in_dim:
                    matched_cnt += 1
                    if not zero_norm_pair:
                        # Scale-invariant unit-norm contraction (zero underflow across [1e-300, 1e+300]!)
                        s1_hat = m1.s / norms[n1]
                        s2_hat = m2.s / norms[n2]
                        c_stored += lowrank_frobenius_inner(m1.U, s1_hat, m1.Vt, m2.U, s2_hat, m2.Vt)
                        if m1.is_truncated or m2.is_truncated:
                            has_truncation = True
                            e1_h = m1.frob_norm / norms[n1]
                            p1_h = m1.stored_norm / norms[n1]
                            r1_h = m1.tail_norm / norms[n1]
                            e2_h = m2.frob_norm / norms[n2]
                            p2_h = m2.stored_norm / norms[n2]
                            r2_h = m2.tail_norm / norms[n2]
                            # Exact Cauchy-Schwarz tail bound on |<M1/||M1||, M2/||M2||>_F - <P1/||M1||, P2/||M2||>_F|
                            c_rad += min(e1_h * r2_h + r1_h * p2_h, e2_h * r1_h + r2_h * p1_h)
                        k1 = min(subspace_top_k, m1.U.shape[1])
                        k2 = min(subspace_top_k, m2.U.shape[1])
                        if k1 > 0 and k2 > 0:
                            u_mean, _ = principal_angle_subspace_overlap(m1.U[:, :k1], m2.U[:, :k2])
                            v_mean, _ = principal_angle_subspace_overlap(m1.Vt[:k1, :].T, m2.Vt[:k2, :].T)
                            w = (m1.frob_norm / norms[n1]) * (m2.frob_norm / norms[n2])
                            pa_scores.append(0.5 * (u_mean + v_mean))
                            pa_weights.append(w)

            shared_layer_counts[n1][n2] = matched_cnt
            if matched_cnt == 0 or zero_norm_pair:
                c_stored = 0.0
                c_rad = 0.0
                has_truncation = False

            c_lo_exact = max(-1.0, min(1.0, c_stored - c_rad))
            c_hi_exact = max(-1.0, min(1.0, c_stored + c_rad))
            c_lo_ser = _round_down_clamped(c_lo_exact, digits=6)
            c_hi_ser = _round_up_clamped(c_hi_exact, digits=6)
            c_rad_ser = _round_up_nonneg(c_rad, digits=6)
            c_abs_upper = max(abs(c_lo_exact), abs(c_hi_exact))
            upper_bound_offdiag_abs.append(c_abs_upper)

            if has_truncation:
                # Never report a truncated contraction as an exact global Frobenius cosine!
                frob_cos_mat[n1][n2] = None
            else:
                c_clamped = max(-1.0, min(1.0, c_stored))
                frob_cos_mat[n1][n2] = round(c_clamped, 5)
                exact_offdiag_abs.append(abs(c_clamped))

            w_sum = sum(pa_weights)
            sub_ov = (sum(s * w for s, w in zip(pa_scores, pa_weights)) / w_sum) if w_sum > 0.0 else 0.0
            subspace_overlap_mat[n1][n2] = round(sub_ov, 5)

            v1, v2 = blk_vecs[n1], blk_vecs[n2]
            if v1.size >= 2 and np.std(v1) > 1e-12 and np.std(v2) > 1e-12:
                r = float(np.corrcoef(v1, v2)[0, 1])
            else:
                r = 0.0
            blk_corr_mat[n1][n2] = round(r, 4)

            if matched_cnt == 0:
                status = "disjoint_architectures"
            elif has_truncation:
                status = "indeterminate_truncated_svd"
            elif abs(c_stored) >= 0.25 or sub_ov >= 0.45:
                status = "high_conflict"
            elif abs(c_stored) >= 0.08 or sub_ov >= 0.25:
                status = "moderate_conflict"
            elif abs(c_stored) >= 0.02 or (sub_ov >= 0.12 and r >= 0.50):
                status = "mild_overlap"
            else:
                status = "orthogonal_safe"

            verdict_rec: Dict[str, Any] = {
                "lora_a": n1,
                "lora_b": n2,
                "shared_compatible_layers": matched_cnt,
                "frobenius_cosine": frob_cos_mat[n1][n2],
                "frobenius_cosine_is_exact": not has_truncation,
                "frobenius_cosine_stored_approx": round(max(-1.0, min(1.0, c_stored)), 6),
                "frobenius_cosine_error_bound": c_rad_ser,
                "frobenius_cosine_interval": [c_lo_ser, c_hi_ser],
                "weighted_subspace_overlap": subspace_overlap_mat[n1][n2],
                "block_energy_pearson": blk_corr_mat[n1][n2],
                "deterministic_composition_status": status,
            }
            pair_verdicts.append(verdict_rec)

    offdiag_sub = [
        subspace_overlap_mat[names[i]][names[j]]
        for i in range(len(names))
        for j in range(i + 1, len(names))
    ]
    all_pairs_exact = all(p["frobenius_cosine_is_exact"] for p in pair_verdicts)
    max_frob = round(max(exact_offdiag_abs), 5) if exact_offdiag_abs else (0.0 if all_pairs_exact else None)
    mean_frob = round(float(np.mean(exact_offdiag_abs)), 5) if exact_offdiag_abs else (0.0 if all_pairs_exact else None)
    max_frob_upper = _round_up_nonneg(max(upper_bound_offdiag_abs), digits=6) if upper_bound_offdiag_abs else 0.0
    max_sub = round(max(offdiag_sub), 5) if offdiag_sub else 0.0
    conflicting = [
        {"lora_a": p["lora_a"], "lora_b": p["lora_b"], "status": p["deterministic_composition_status"]}
        for p in pair_verdicts
        if p["deterministic_composition_status"] in ("moderate_conflict", "high_conflict")
    ]
    indeterminate = [
        {
            "lora_a": p["lora_a"],
            "lora_b": p["lora_b"],
            "frobenius_cosine_interval": p["frobenius_cosine_interval"],
            "reason": "truncated_svd_factors_cannot_certify_exact_inner_product",
        }
        for p in pair_verdicts
        if p["deterministic_composition_status"] == "indeterminate_truncated_svd"
    ]
    safe_pairs = [
        {"lora_a": p["lora_a"], "lora_b": p["lora_b"]}
        for p in pair_verdicts
        if p["deterministic_composition_status"] == "orthogonal_safe"
    ]
    return {
        "loras_compared": names,
        "all_pairs_exact": all_pairs_exact,
        "shared_compatible_layer_counts": shared_layer_counts,
        "global_frobenius_cosine_matrix": frob_cos_mat,
        "weighted_subspace_overlap_matrix": subspace_overlap_mat,
        "block_energy_localization_pearson_matrix": blk_corr_mat,
        "max_offdiag_abs_frobenius_cosine": max_frob,
        "mean_offdiag_abs_frobenius_cosine": mean_frob,
        "max_offdiag_abs_frobenius_cosine_upper_bound": max_frob_upper,
        "max_offdiag_weighted_subspace_overlap": max_sub,
        "stacked_composition_audit": {
            "safe_to_stack_all": bool(
                all_pairs_exact
                and len(conflicting) == 0
                and len(indeterminate) == 0
                and (max_frob is not None and max_frob < 0.08)
                and max_sub < 0.25
            ),
            "all_pairs_exact": all_pairs_exact,
            "num_conflicting_pairs": len(conflicting),
            "num_indeterminate_truncated_pairs": len(indeterminate),
            "num_orthogonal_safe_pairs": len(safe_pairs),
            "conflicting_pairs": conflicting,
            "indeterminate_truncated_pairs": indeterminate,
            "orthogonal_safe_pairs": safe_pairs,
        },
        "pairwise_verdicts": pair_verdicts,
    }


# ---------------------------------------------------------------------------
# 3) Ultra-Tiny Exports (FP16/BF16, Real Packed INT4, Shared-Basis, Anti-Cart)
# ---------------------------------------------------------------------------
def select_lace_matrices(
    mats: Sequence[LoraMatrixSVD],
    *,
    mode: str,
    energy_keep_frac: float = 0.80,
    allowed_modules: Optional[Sequence[str]] = None,
) -> set[str]:
    if mode == "all":
        return {m.name for m in mats}
    if mode == "module_filter":
        allowed = set(allowed_modules or ())
        return {m.name for m in mats if m.module_type in allowed or m.module_role in allowed}
    total_norm = _vec_norm_f64(np.array([m.frob_norm for m in mats], dtype=np.float64))
    if total_norm == 0.0:
        return {m.name for m in mats}
    if mode == "top_blocks":
        blk_share: Dict[str, float] = defaultdict(float)
        for m in mats:
            blk_share[m.block_key] += (m.frob_norm / total_norm) ** 2
        keep_blks: set[str] = set()
        cum = 0.0
        for bk, sh in sorted(blk_share.items(), key=lambda kv: -kv[1]):
            keep_blks.add(bk)
            cum += sh
            if cum >= energy_keep_frac:
                break
        return {m.name for m in mats if m.block_key in keep_blks}
    if mode == "top_matrices":
        keep: set[str] = set()
        cum = 0.0
        for m in sorted(mats, key=lambda x: -x.frob_norm):
            keep.add(m.name)
            cum += (m.frob_norm / total_norm) ** 2
            if cum >= energy_keep_frac:
                break
        return keep
    raise ValueError(f"Unknown selection mode: {mode!r}")


def _export_key_names(m: LoraMatrixSVD, convention: str) -> Tuple[str, str, Optional[str], str]:
    conv = convention
    if conv == "auto":
        conv = "kohya" if m.naming_style == "kohya_underscore" else "peft"
    base = m.name.split("::", 1)[0]
    if conv == "kohya":
        return f"{base}.lora_down.weight", f"{base}.lora_up.weight", f"{base}.alpha", f"{base}.dora_scale"
    return f"{base}.lora_A.weight", f"{base}.lora_B.weight", f"{base}.alpha", f"{base}.lora_magnitude_vector"


def _reshape_for_conv(B: np.ndarray, A: np.ndarray, conv_kshape: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    if not conv_kshape:
        return B, A
    k_prod = 1
    for d in conv_kshape:
        k_prod *= d
    if A.shape[1] % k_prod != 0:
        return B, A
    in_ch = A.shape[1] // k_prod
    rk = A.shape[0]
    A_conv = A.reshape((rk, in_ch) + conv_kshape)
    B_conv = B.reshape((B.shape[0], rk) + (1,) * len(conv_kshape))
    return B_conv, A_conv


def export_ultra_tiny_lora(
    loaded: LoadedLoRA,
    out_path: Path,
    *,
    rank: int,
    keep_names: set[str],
    label: str,
    save_dtype: str = "float16",
    convention: str = "auto",
    orthogonal_random_control_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Export ultra-tiny directly-loadable FP16/BF16/FP32/FP64 LoRA (or matched orthogonal random control)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, np.ndarray] = {}
    bf16_keys: List[str] = []
    rng = np.random.default_rng(orthogonal_random_control_seed) if orthogonal_random_control_seed is not None else None

    if save_dtype == "float16":
        np_dt: Any = np.float16
        use_bf16 = False
    elif save_dtype == "bfloat16":
        np_dt = np.float32
        use_bf16 = True
    elif save_dtype == "float32":
        np_dt = np.float32
        use_bf16 = False
    elif save_dtype == "float64":
        np_dt = np.float64
        use_bf16 = False
    else:
        raise LoRAExtractorError(f"Unsupported save_dtype for ultra-tiny LoRA export: {save_dtype!r}")

    ref_norms: List[float] = []
    err_lo_norms: List[float] = []
    err_hi_norms: List[float] = []
    all_exact = True
    max_ctrl_rel_inner = 0.0
    kept_count = 0

    for m in loaded.matrices:
        ref_norms.append(m.frob_norm)
        if m.name not in keep_names or m.s.size == 0:
            err_lo_norms.append(m.frob_norm)
            err_hi_norms.append(m.frob_norm)
            continue

        rk = min(int(rank), int(m.s.size))
        if rk <= 0:
            err_lo_norms.append(m.frob_norm)
            err_hi_norms.append(m.frob_norm)
            continue
        kept_count += 1
        s_rk = m.s[:rk]
        sqrt_s = np.sqrt(np.maximum(s_rk, 0.0))

        if rng is None:
            B_f = m.U[:, :rk].astype(np.float64) * sqrt_s[None, :]
            A_f = sqrt_s[:, None] * m.Vt[:rk, :].astype(np.float64)
        else:
            # Matched top-rk singular values in a random subspace strictly orthogonal to ALL true singular directions.
            # Fail closed if the source matrix is truncated (omitted directions would break certified orthogonality!)
            # OR if no orthogonal complement of rank `rk` exists on BOTH sides!
            if m.is_truncated:
                raise LoRAExtractorError(
                    f"Cannot certify orthogonal random control for truncated matrix {m.name}: "
                    f"stored_rank={len(m.s)} < full_rank={len(m.full_s)} (tail_norm={m.tail_norm:.3e}); "
                    f"reload with --max-store-rank >= {len(m.full_s)} to retain the full source subspace"
                )
            U64 = m.U.astype(np.float64)
            V64 = m.Vt.astype(np.float64).T
            if U64.shape[1] + rk > m.out_dim or V64.shape[1] + rk > m.in_dim:
                raise LoRAExtractorError(
                    f"Cannot construct verified orthogonal random control for {m.name}: "
                    f"stored_rank={U64.shape[1]}, control_rank={rk}, shape=({m.out_dim}, {m.in_dim}) "
                    f"leaves insufficient orthogonal complement dimension"
                )
            raw_u = rng.normal(size=(m.out_dim, rk))
            raw_u = raw_u - U64 @ (U64.T @ raw_u)
            raw_u = raw_u - U64 @ (U64.T @ raw_u)
            Qu, _ = np.linalg.qr(raw_u, mode="reduced")
            raw_v = rng.normal(size=(m.in_dim, rk))
            raw_v = raw_v - V64 @ (V64.T @ raw_v)
            raw_v = raw_v - V64 @ (V64.T @ raw_v)
            Qv, _ = np.linalg.qr(raw_v, mode="reduced")
            # Fail-closed FP64 cross-orthogonality check before quantization
            if float(np.max(np.abs(Qu.T @ U64))) > 1e-10 or float(np.max(np.abs(Qv.T @ V64))) > 1e-10:
                raise LoRAExtractorError(f"Orthogonal random control failed FP64 orthogonality check on {m.name}")
            B_f = Qu * sqrt_s[None, :]
            A_f = sqrt_s[:, None] * Qv.T

        if use_bf16:
            B_eval = _f32_to_bf16_as_f64(B_f)
            A_eval = _f32_to_bf16_as_f64(A_f)
            B_store = np.ascontiguousarray(B_f.astype(np.float32))
            A_store = np.ascontiguousarray(A_f.astype(np.float32))
        else:
            B_store = np.ascontiguousarray(B_f.astype(np_dt))
            A_store = np.ascontiguousarray(A_f.astype(np_dt))
            B_eval = B_store.astype(np.float64)
            A_eval = A_store.astype(np.float64)

        k_a, k_b, k_alpha, k_dora = _export_key_names(m, convention)
        B_out, A_out = _reshape_for_conv(B_store, A_store, m.conv_kernel_shape)
        tensors[k_a] = A_out
        tensors[k_b] = B_out
        if use_bf16:
            bf16_keys.extend([k_a, k_b])
        if k_alpha is not None:
            tensors[k_alpha] = np.array(float(rk), dtype=np.float32)
        if m.dora_scale is not None:
            tensors[k_dora] = np.ascontiguousarray(m.dora_scale.astype(np.float32))

        err_lo, err_hi, _, m_exact = lowrank_reconstruction_error_bounds(
            m.U.astype(np.float64), m.s, m.Vt.astype(np.float64), B_eval, A_eval, scale_hat=1.0, tail_norm=m.tail_norm
        )
        err_lo_norms.append(err_lo)
        err_hi_norms.append(err_hi)
        if not m_exact:
            all_exact = False
        if rng is not None and m.frob_norm > 0.0:
            Uh, sh, Vth = exact_lowrank_svd(B_eval, A_eval, scale=1.0)
            rel_in = abs(
                lowrank_frobenius_inner(
                    m.U.astype(np.float64),
                    m.s / m.frob_norm,
                    m.Vt.astype(np.float64),
                    Uh,
                    sh / m.frob_norm,
                    Vth,
                )
            )
            if rel_in > 1e-2:
                raise LoRAExtractorError(
                    f"Post-quantization orthogonal random control violated orthogonality on {m.name}: rel_inner={rel_in:.4f} > 1e-2"
                )
            max_ctrl_rel_inner = max(max_ctrl_rel_inner, rel_in)

    meta = {
        "format": "atlas_lora_ridge_lace_v1",
        "label": label,
        "source_lora_sha256": loaded.combined_sha256,
        "source_architecture": loaded.architecture_family,
        "source_format": loaded.primary_adapter_format,
        "target_rank": str(rank),
        "kept_matrices": str(kept_count),
        "total_matrices": str(len(loaded.matrices)),
        "save_dtype": save_dtype,
        "orthogonal_random_control_seed": "none" if orthogonal_random_control_seed is None else str(orthogonal_random_control_seed),
    }
    save_safetensors_numpy(tensors, out_path, metadata=meta, bf16_keys=bf16_keys)
    size_mib = out_path.stat().st_size / (1024.0 * 1024.0)
    unexact_reason = (
        "truncated_reference_omitted_tail_cross_term"
        if any(m.is_truncated for m in loaded.matrices)
        else "fp64_backward_error_uncertainty"
    )
    fid = _summarize_export_fidelity(
        ref_norms, err_lo_norms, err_hi_norms, is_exact=all_exact, unexact_reason=unexact_reason
    )
    rec: Dict[str, Any] = {
        "label": label,
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "size_mib": round(size_mib, 4),
        "compression_ratio": round(loaded.total_size_mib / max(1e-9, size_mib), 2),
        "rank": rank,
        "kept_matrices": kept_count,
        "total_matrices": len(loaded.matrices),
        "directly_loadable": True,
        "save_dtype": save_dtype,
        **fid,
        "is_random_orthogonal_control": orthogonal_random_control_seed is not None,
    }
    if orthogonal_random_control_seed is not None:
        rec["control_seed"] = int(orthogonal_random_control_seed)
        rec["control_max_rel_frobenius_inner"] = _round_up_nonneg(max_ctrl_rel_inner, digits=6)
    return rec


def export_lace_int4_packed(
    loaded: LoadedLoRA,
    out_path: Path,
    *,
    rank: int,
    keep_names: set[str],
    label: str,
    group_size: int = 64,
) -> Dict[str, Any]:
    """Pack Rank-k LoRA into REAL asymmetric group-64 uint8 INT4 `.safetensors` with exact post-dequant fidelity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, np.ndarray] = {}
    conv_shapes_meta: Dict[str, List[int]] = {}
    ref_norms: List[float] = []
    err_lo_norms: List[float] = []
    err_hi_norms: List[float] = []
    all_exact = True
    kept_count = 0

    for m in loaded.matrices:
        ref_norms.append(m.frob_norm)
        if m.name not in keep_names or m.s.size == 0:
            err_lo_norms.append(m.frob_norm)
            err_hi_norms.append(m.frob_norm)
            continue
        rk = min(int(rank), int(m.s.size))
        if rk <= 0:
            err_lo_norms.append(m.frob_norm)
            err_hi_norms.append(m.frob_norm)
            continue
        kept_count += 1
        sqrt_s = np.sqrt(np.maximum(m.s[:rk], 0.0))
        B_f = m.U[:, :rk].astype(np.float64) * sqrt_s[None, :]
        A_f = sqrt_s[:, None] * m.Vt[:rk, :].astype(np.float64)

        qb = quantize_group_int4(B_f, group_size=group_size)
        qa = quantize_group_int4(A_f, group_size=group_size)
        base = m.name.split("::", 1)[0]
        for suf, arr in qb.items():
            tensors[f"{base}.B.{suf}"] = arr
        for suf, arr in qa.items():
            tensors[f"{base}.A.{suf}"] = arr
        if m.dora_scale is not None:
            tensors[f"{base}.dora_scale"] = np.ascontiguousarray(m.dora_scale.astype(np.float32))
        if m.conv_kernel_shape:
            conv_shapes_meta[base] = list(m.conv_kernel_shape)

        # Immediately dequantize and compute exact or rigorously bounded post-INT4 Frobenius error!
        B_deq = dequantize_group_int4(qb, group_size=group_size)
        A_deq = dequantize_group_int4(qa, group_size=group_size)
        err_lo, err_hi, _, m_exact = lowrank_reconstruction_error_bounds(
            m.U.astype(np.float64), m.s, m.Vt.astype(np.float64), B_deq, A_deq, scale_hat=1.0, tail_norm=m.tail_norm
        )
        err_lo_norms.append(err_lo)
        err_hi_norms.append(err_hi)
        if not m_exact:
            all_exact = False

    meta = {
        "format": "monkey_lace_int4_packed_v1",
        "label": label,
        "source_lora_sha256": loaded.combined_sha256,
        "source_naming_style": loaded.naming_style,
        "target_rank": str(rank),
        "group_size": str(group_size),
        "kept_matrices": str(kept_count),
        "total_matrices": str(len(loaded.matrices)),
        "conv_kernel_shapes_json": json.dumps(conv_shapes_meta, sort_keys=True),
    }
    save_safetensors_numpy(tensors, out_path, metadata=meta)
    size_mib = out_path.stat().st_size / (1024.0 * 1024.0)
    unexact_reason = (
        "truncated_reference_omitted_tail_cross_term"
        if any(m.is_truncated for m in loaded.matrices)
        else "fp64_backward_error_uncertainty"
    )
    fid = _summarize_export_fidelity(
        ref_norms, err_lo_norms, err_hi_norms, is_exact=all_exact, unexact_reason=unexact_reason
    )
    return {
        "label": label,
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "size_mib": round(size_mib, 4),
        "compression_ratio": round(loaded.total_size_mib / max(1e-9, size_mib), 2),
        "rank": rank,
        "group_size": group_size,
        "kept_matrices": kept_count,
        "total_matrices": len(loaded.matrices),
        "directly_loadable": False,
        "requires_dequant_expand": True,
        **fid,
    }


def export_shared_basis_lace(
    loaded: LoadedLoRA,
    out_path: Path,
    *,
    basis_energy_frac: float = 0.90,
    max_basis_rank: int = 48,
    label: str,
    quantize_basis_int4: bool = False,
    group_size: int = 64,
) -> Dict[str, Any]:
    """Compress layers grouped by `(module_type, out_dim, in_dim)` into shared orthonormal dictionaries + tiny cores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_group: Dict[Tuple[str, int, int], List[LoraMatrixSVD]] = defaultdict(list)
    ref_norms: List[float] = []
    err_lo_norms: List[float] = []
    err_hi_norms: List[float] = []
    all_exact = True
    for m in loaded.matrices:
        if m.s.size > 0:
            by_group[(m.module_type, m.out_dim, m.in_dim)].append(m)
        else:
            ref_norms.append(m.frob_norm)
            err_lo_norms.append(m.frob_norm)
            err_hi_norms.append(m.frob_norm)

    tensors: Dict[str, np.ndarray] = {}
    group_summaries: Dict[str, Any] = {}
    conv_shapes_meta: Dict[str, List[int]] = {}

    for g_idx, ((mod_t, odim, idim), items) in enumerate(sorted(by_group.items())):
        k_take = min(4, min(m.U.shape[1] for m in items))
        grp_norm = _vec_norm_f64(np.array([m.frob_norm for m in items], dtype=np.float64))
        if grp_norm > 0.0:
            U_stack = np.hstack([m.U[:, :k_take].astype(np.float64) * (m.s[:k_take] / grp_norm) for m in items])
            V_stack = np.hstack([m.Vt[:k_take, :].astype(np.float64).T * (m.s[:k_take] / grp_norm) for m in items])
        else:
            U_stack = np.zeros((odim, k_take * len(items)), dtype=np.float64)
            V_stack = np.zeros((idim, k_take * len(items)), dtype=np.float64)
        Uu, su, _ = np.linalg.svd(U_stack, full_matrices=False)
        Uv, sv, _ = np.linalg.svd(V_stack, full_matrices=False)
        su_n = _vec_norm_f64(su)
        sv_n = _vec_norm_f64(sv)
        if su_n > 0.0:
            cu = np.cumsum((su / su_n) ** 2)
            ku = min(max_basis_rank, int(np.searchsorted(cu, basis_energy_frac) + 1), Uu.shape[1])
        else:
            ku = min(max_basis_rank, 1, Uu.shape[1])
        if sv_n > 0.0:
            cv = np.cumsum((sv / sv_n) ** 2)
            kv = min(max_basis_rank, int(np.searchsorted(cv, basis_energy_frac) + 1), Uv.shape[1])
        else:
            kv = min(max_basis_rank, 1, Uv.shape[1])
        Qu = Uu[:, :ku]
        Qv = Uv[:, :kv]

        safe_grp = f"g{g_idx}_{re.sub(r'[^A-Za-z0-9_]+', '_', mod_t)}_{odim}x{idim}"
        if quantize_basis_int4:
            q_qu = quantize_group_int4(Qu, group_size=group_size)
            q_qv = quantize_group_int4(Qv, group_size=group_size)
            for suf, arr in q_qu.items():
                tensors[f"basis.{safe_grp}.Qu.{suf}"] = arr
            for suf, arr in q_qv.items():
                tensors[f"basis.{safe_grp}.Qv.{suf}"] = arr
            Qu_eff = dequantize_group_int4(q_qu, group_size=group_size).astype(np.float64)
            Qv_eff = dequantize_group_int4(q_qv, group_size=group_size).astype(np.float64)
        else:
            Qu_fp16 = np.ascontiguousarray(Qu.astype(np.float16))
            Qv_fp16 = np.ascontiguousarray(Qv.astype(np.float16))
            tensors[f"basis.{safe_grp}.Qu"] = Qu_fp16
            tensors[f"basis.{safe_grp}.Qv"] = Qv_fp16
            Qu_eff = Qu_fp16.astype(np.float64)
            Qv_eff = Qv_fp16.astype(np.float64)

        grp_ref_norms: List[float] = []
        grp_err_lo_norms: List[float] = []
        grp_err_hi_norms: List[float] = []
        grp_exact = True
        for m in items:
            C_l = (Qu.T @ m.U.astype(np.float64)) * m.s[None, :] @ (m.Vt.astype(np.float64) @ Qv)
            C_fp16 = np.ascontiguousarray(C_l.astype(np.float16))
            base = m.name.split("::", 1)[0]
            tensors[f"core.{safe_grp}.{base}"] = C_fp16
            if m.conv_kernel_shape:
                conv_shapes_meta[base] = list(m.conv_kernel_shape)
            if m.dora_scale is not None:
                tensors[f"dora.{base}"] = np.ascontiguousarray(m.dora_scale.astype(np.float32))

            B_hat = Qu_eff @ C_fp16.astype(np.float64)
            A_hat = Qv_eff.T
            err_lo, err_hi, ref_n, m_exact = lowrank_reconstruction_error_bounds(
                m.U.astype(np.float64), m.s, m.Vt.astype(np.float64), B_hat, A_hat, scale_hat=1.0, tail_norm=m.tail_norm
            )
            grp_ref_norms.append(ref_n)
            grp_err_lo_norms.append(err_lo)
            grp_err_hi_norms.append(err_hi)
            ref_norms.append(ref_n)
            err_lo_norms.append(err_lo)
            err_hi_norms.append(err_hi)
            if not m_exact:
                grp_exact = False
                all_exact = False

        grp_unexact_reason = (
            "truncated_reference_omitted_tail_cross_term"
            if any(m.is_truncated for m in items)
            else "fp64_backward_error_uncertainty"
        )
        grp_fid = _summarize_export_fidelity(
            grp_ref_norms, grp_err_lo_norms, grp_err_hi_norms, is_exact=grp_exact, unexact_reason=grp_unexact_reason
        )
        grp_rec: Dict[str, Any] = {
            "num_layers": len(items),
            "K_U": ku,
            "K_V": kv,
            "fidelity_is_exact": grp_fid["fidelity_is_exact"],
            "frob_energy_retained_pct": grp_fid["exact_frob_energy_retained_pct"],
            "relative_frob_error": grp_fid["relative_frob_error"],
            "frob_energy_retained_pct_interval": grp_fid["frob_energy_retained_pct_interval"],
            "relative_frob_error_interval": grp_fid["relative_frob_error_interval"],
        }
        if not grp_exact:
            grp_rec["fidelity_unexact_reason"] = grp_fid["fidelity_unexact_reason"]
        group_summaries[f"{mod_t}[{odim}x{idim}]"] = grp_rec

    meta = {
        "format": "monkey_lace_shared_basis_v1",
        "label": label,
        "source_lora_sha256": loaded.combined_sha256,
        "source_naming_style": loaded.naming_style,
        "basis_energy_frac": str(basis_energy_frac),
        "max_basis_rank": str(max_basis_rank),
        "quantize_basis_int4": str(quantize_basis_int4),
        "group_size": str(group_size),
        "conv_kernel_shapes_json": json.dumps(conv_shapes_meta, sort_keys=True),
    }
    save_safetensors_numpy(tensors, out_path, metadata=meta)
    size_mib = out_path.stat().st_size / (1024.0 * 1024.0)
    unexact_reason = (
        "truncated_reference_omitted_tail_cross_term"
        if any(m.is_truncated for m in loaded.matrices)
        else "fp64_backward_error_uncertainty"
    )
    fid = _summarize_export_fidelity(
        ref_norms, err_lo_norms, err_hi_norms, is_exact=all_exact, unexact_reason=unexact_reason
    )
    return {
        "label": label,
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "size_mib": round(size_mib, 4),
        "compression_ratio": round(loaded.total_size_mib / max(1e-9, size_mib), 2),
        "quantize_basis_int4": quantize_basis_int4,
        "basis_energy_frac": basis_energy_frac,
        "directly_loadable": False,
        "requires_dequant_expand": True,
        **fid,
        "per_group": group_summaries,
    }


def expand_packed_artifact(
    packed_path: Path,
    out_path: Path,
    *,
    expand_rank: int = 2,
    convention: str = "auto",
) -> Dict[str, Any]:
    """Expand `monkey_lace_int4_packed_v1` OR `monkey_lace_shared_basis_v1` into directly-loadable FP16 LoRA."""
    raw, meta, _ = load_safetensors_numpy(packed_path)
    fmt = meta.get("format", "")
    src_style = meta.get("source_naming_style", "dot")
    conv_mode = convention if convention != "auto" else ("kohya" if src_style == "kohya_underscore" else "peft")
    conv_shapes: Dict[str, Tuple[int, ...]] = {
        k: tuple(int(v) for v in vs)
        for k, vs in json.loads(meta.get("conv_kernel_shapes_json", "{}")).items()
    }

    def _keys(base: str) -> Tuple[str, str, str, str]:
        if conv_mode == "kohya":
            return f"{base}.lora_down.weight", f"{base}.lora_up.weight", f"{base}.alpha", f"{base}.dora_scale"
        return f"{base}.lora_A.weight", f"{base}.lora_B.weight", f"{base}.alpha", f"{base}.lora_magnitude_vector"

    out_tensors: Dict[str, np.ndarray] = {}
    n_expanded = 0

    if fmt == "monkey_lace_int4_packed_v1":
        group_size = int(meta.get("group_size", "64"))
        bases = sorted({k[: -len(".A.qdata")] for k in raw if k.endswith(".A.qdata")})
        for base in bases:
            A = dequantize_group_int4({s: raw[f"{base}.A.{s}"] for s in ("qdata", "scale", "zero", "shape")}, group_size)
            B = dequantize_group_int4({s: raw[f"{base}.B.{s}"] for s in ("qdata", "scale", "zero", "shape")}, group_size)
            rk = int(A.shape[0])
            B_o, A_o = _reshape_for_conv(B.astype(np.float16), A.astype(np.float16), conv_shapes.get(base, ()))
            ka, kb, kal, kd = _keys(base)
            out_tensors[ka] = np.ascontiguousarray(A_o)
            out_tensors[kb] = np.ascontiguousarray(B_o)
            out_tensors[kal] = np.array(float(rk), dtype=np.float32)
            if f"{base}.dora_scale" in raw:
                out_tensors[kd] = np.ascontiguousarray(raw[f"{base}.dora_scale"].astype(np.float32))
            n_expanded += 1
    elif fmt == "monkey_lace_shared_basis_v1":
        is_int4 = meta.get("quantize_basis_int4", "False") == "True"
        group_size = int(meta.get("group_size", "64"))
        bases_dict: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        grp_ids = sorted({k.split(".")[1] for k in raw if k.startswith("basis.")})
        for gid in grp_ids:
            if is_int4:
                qu = dequantize_group_int4({s: raw[f"basis.{gid}.Qu.{s}"] for s in ("qdata", "scale", "zero", "shape")}, group_size).astype(np.float64)
                qv = dequantize_group_int4({s: raw[f"basis.{gid}.Qv.{s}"] for s in ("qdata", "scale", "zero", "shape")}, group_size).astype(np.float64)
            else:
                qu = raw[f"basis.{gid}.Qu"].astype(np.float64)
                qv = raw[f"basis.{gid}.Qv"].astype(np.float64)
            bases_dict[gid] = (qu, qv)

        for k, c_arr in sorted(raw.items()):
            if not k.startswith("core."):
                continue
            _, gid, layer_name = k.split(".", 2)
            qu, qv = bases_dict[gid]
            Uc, sc, Vtc = np.linalg.svd(c_arr.astype(np.float64), full_matrices=False)
            rk = min(int(expand_rank), len(sc))
            sqrt_s = np.sqrt(np.maximum(sc[:rk], 0.0))
            B = (qu @ Uc[:, :rk]) * sqrt_s[None, :]
            A = sqrt_s[:, None] * (Vtc[:rk, :] @ qv.T)
            B_o, A_o = _reshape_for_conv(B.astype(np.float16), A.astype(np.float16), conv_shapes.get(layer_name, ()))
            ka, kb, kal, kd = _keys(layer_name)
            out_tensors[ka] = np.ascontiguousarray(A_o)
            out_tensors[kb] = np.ascontiguousarray(B_o)
            out_tensors[kal] = np.array(float(rk), dtype=np.float32)
            if f"dora.{layer_name}" in raw:
                out_tensors[kd] = np.ascontiguousarray(raw[f"dora.{layer_name}"].astype(np.float32))
            n_expanded += 1
    else:
        raise LoRAExtractorError(f"Unsupported packed format for expand: {fmt!r}")

    save_safetensors_numpy(
        out_tensors,
        out_path,
        metadata={
            "format": "atlas_lora_expanded_v1",
            "source_packed_format": fmt,
            "source_packed_sha256": sha256_file(packed_path),
            "expand_rank": str(expand_rank),
        },
    )
    return {
        "expanded_path": str(out_path),
        "expanded_sha256": sha256_file(out_path),
        "expanded_size_mib": round(out_path.stat().st_size / (1024.0 * 1024.0), 4),
        "source_packed_format": fmt,
        "num_matrices": n_expanded,
    }


def measure_activation_perturbation_parity(
    loaded: LoadedLoRA,
    exported_paths: Mapping[str, Path],
    *,
    seed: int = 20261128,
    n_probe: int = 12,
) -> Dict[str, Any]:
    """Verify scale-invariant output perturbation parity `dW_hat(x)` vs `dW_full(x)` across isotropic FP64 probes."""
    rng = np.random.default_rng(seed)
    probes: Dict[int, np.ndarray] = {}
    for m in loaded.matrices:
        if m.in_dim not in probes:
            probes[m.in_dim] = rng.normal(0.0, 1.0 / math.sqrt(max(1, m.in_dim)), size=(n_probe, m.in_dim))

    ref_outs = [m.apply(probes[m.in_dim]) for m in loaded.matrices]
    ref_norm = _vec_norm_f64(np.array([_vec_norm_f64(v) for v in ref_outs], dtype=np.float64))

    table: Dict[str, Any] = {}
    for label, p in exported_paths.items():
        comp = load_arbitrary_lora(ResolvedTarget(label=label, source_spec=str(p), safetensors_files=[p]))
        by_canon = {cm.canonical_name: cm for cm in comp.matrices}
        y_hats: List[np.ndarray] = []
        for m, y_ref in zip(loaded.matrices, ref_outs):
            if m.canonical_name in by_canon and by_canon[m.canonical_name].in_dim == m.in_dim and by_canon[m.canonical_name].out_dim == m.out_dim:
                y_hat = by_canon[m.canonical_name].apply(probes[m.in_dim])
            else:
                y_hat = np.zeros_like(y_ref)
            y_hats.append(y_hat)

        hat_norm = _vec_norm_f64(np.array([_vec_norm_f64(v) for v in y_hats], dtype=np.float64))
        err_norm = _vec_norm_f64(
            np.array([_vec_norm_f64(y_ref - y_hat) for y_ref, y_hat in zip(ref_outs, y_hats)], dtype=np.float64)
        )
        if ref_norm == 0.0:
            if err_norm == 0.0:
                cos_val = 1.0
                r2_val: Optional[float] = 1.0
            else:
                cos_val = 0.0
                r2_val = None
        else:
            if hat_norm == 0.0:
                cos_val = 0.0
            else:
                dot_u = sum(
                    float(np.sum((y_ref / ref_norm) * (y_hat / hat_norm)))
                    for y_ref, y_hat in zip(ref_outs, y_hats)
                )
                cos_val = max(-1.0, min(1.0, dot_u))
            rel_e = err_norm / ref_norm
            r2_val = 1.0 - (rel_e * rel_e)
        ref_truncated = any(m.is_truncated for m in loaded.matrices)
        if ref_truncated:
            table[label] = {
                "reference_is_truncated": True,
                "global_perturbation_cosine": None,
                "global_perturbation_r2": None,
                "stored_subspace_perturbation_cosine": round(cos_val, 5),
                "stored_subspace_perturbation_r2": None if r2_val is None else round(r2_val, 5),
            }
        else:
            table[label] = {
                "reference_is_truncated": False,
                "global_perturbation_cosine": round(cos_val, 5),
                "global_perturbation_r2": None if r2_val is None else round(r2_val, 5),
            }
    return table


# ---------------------------------------------------------------------------
# 4) AtlasCartridge v1 (#964 / #965) Subspace Projector + Descriptor Export
# ---------------------------------------------------------------------------
def export_ridge_anti_cart_v1(
    loaded: LoadedLoRA,
    out_dir: Path,
    *,
    report_path: Path,
    report_sha256: str,
    rank: int = 8,
    beta: float = 1.0,
    space: str = "output",  # "output" (U ridge) | "input" (V ridge)
    deployed_dtype: str = "bf16",
    semantic_tags: Optional[Mapping[str, Any]] = None,
    control_seed: int = 20261128,
) -> Optional[Dict[str, Any]]:
    """Export treatment ridge basis AND matched orthogonal random control in `#964/#965` `atlas_anti_cart_v1` format."""
    if not loaded.matrices:
        return None
    by_grp: Dict[Tuple[str, int, int], List[LoraMatrixSVD]] = defaultdict(list)
    for m in loaded.matrices:
        if m.s.size > 0:
            by_grp[(m.module_type, m.out_dim, m.in_dim)].append(m)
    if not by_grp:
        return None

    # Pick highest-norm module group (scale-invariant across [1e-300, 1e+300])
    (mod_t, odim, idim), items = max(
        by_grp.items(),
        key=lambda kv: _vec_norm_f64(np.array([m.frob_norm for m in kv[1]], dtype=np.float64)),
    )
    grp_norm = _vec_norm_f64(np.array([m.frob_norm for m in items], dtype=np.float64))
    if grp_norm == 0.0:
        return None
    k_take = min(4, min(m.U.shape[1] for m in items))
    if space == "input":
        stack = np.hstack([m.Vt[:k_take, :].astype(np.float64).T * (m.s[:k_take] / grp_norm) for m in items])
        hidden_dim = idim
        hook_site = f"{mod_t}.input"
    else:
        stack = np.hstack([m.U[:, :k_take].astype(np.float64) * (m.s[:k_take] / grp_norm) for m in items])
        hidden_dim = odim
        hook_site = f"{mod_t}.output"

    U_b, s_b, _ = np.linalg.svd(stack, full_matrices=False)
    r_eff = min(int(rank), int(U_b.shape[1]), hidden_dim)
    if r_eff < 1:
        return None
    # Strictly require 2 * r_eff <= hidden_dim so a matched orthogonal random control truly exists!
    if r_eff * 2 > hidden_dim:
        raise LoRAExtractorError(
            f"Cannot construct matched orthogonal random control for {loaded.label} ({mod_t}): "
            f"2*rank ({2 * r_eff}) > hidden_dim ({hidden_dim}); lower --anti-cart-rank to <= {hidden_dim // 2}"
        )
    Q64, _ = np.linalg.qr(U_b[:, :r_eff], mode="reduced")
    u_bad_f32 = np.ascontiguousarray(Q64.astype(np.float32))

    # Build matched random orthonormal subspace strictly orthogonal to Q64 (#1009 Arm 4 / #965 control!)
    rng = np.random.default_rng(control_seed)
    raw_ctrl = rng.normal(size=(hidden_dim, r_eff))
    raw_ctrl = raw_ctrl - Q64 @ (Q64.T @ raw_ctrl)
    raw_ctrl = raw_ctrl - Q64 @ (Q64.T @ raw_ctrl)
    Q_ctrl64, _ = np.linalg.qr(raw_ctrl, mode="reduced")
    ctrl_cross_spec_fp64 = float(np.linalg.svd(Q_ctrl64.T @ Q64, compute_uv=False)[0])
    if ctrl_cross_spec_fp64 > 1e-10:
        raise LoRAExtractorError(
            f"Matched random control failed FP64 cross-orthogonality: spectral_norm={ctrl_cross_spec_fp64:.3e}"
        )
    u_ctrl_f32 = np.ascontiguousarray(Q_ctrl64.astype(np.float32))

    def _check_ortho(arr_f32: np.ndarray, ref_orth_f64: Optional[np.ndarray] = None) -> Tuple[float, Optional[float]]:
        arr_dep = (
            _f32_to_bf16_as_f64(arr_f32)
            if deployed_dtype == "bf16"
            else arr_f32.astype(np.float16).astype(np.float64)
            if deployed_dtype == "fp16"
            else arr_f32.astype(np.float64)
        )
        o_err = float(np.max(np.abs(arr_dep.T @ arr_dep - np.eye(r_eff, dtype=np.float64))))
        tol_d = 5e-3 if deployed_dtype == "bf16" else (1e-3 if deployed_dtype == "fp16" else 1e-5)
        if o_err > tol_d:
            raise LoRAExtractorError(f"Exported basis failed {deployed_dtype} orthonormality: {o_err} > {tol_d}")
        c_err: Optional[float] = None
        if ref_orth_f64 is not None:
            ref_dep = (
                _f32_to_bf16_as_f64(ref_orth_f64.astype(np.float32))
                if deployed_dtype == "bf16"
                else ref_orth_f64.astype(np.float16).astype(np.float64)
                if deployed_dtype == "fp16"
                else ref_orth_f64
            )
            c_err = float(np.max(np.abs(arr_dep.T @ ref_dep)))
            if c_err > tol_d:
                raise LoRAExtractorError(f"Control basis not orthogonal to treatment in {deployed_dtype}: {c_err} > {tol_d}")
        return o_err, c_err

    tol_dep = 5e-3 if deployed_dtype == "bf16" else (1e-3 if deployed_dtype == "fp16" else 1e-5)
    ortho_err_dep, _ = _check_ortho(u_bad_f32)
    ctrl_ortho_err_dep, ctrl_cross_dot_dep = _check_ortho(u_ctrl_f32, Q64)
    assert ctrl_cross_dot_dep is not None

    sb_norm = _vec_norm_f64(s_b)
    if sb_norm > 0.0:
        sb_u = s_b / sb_norm
        var_exp = float(min(1.0, float(np.sum(sb_u[:r_eff] ** 2))))
        p_b = sb_u ** 2
        p_b = p_b[p_b > 0.0]
        eff_rank_b = float(math.exp(-float(np.sum(p_b * np.log(p_b))))) if p_b.size else 0.0
    else:
        var_exp = 0.0
        eff_rank_b = 0.0

    safe_lbl = re.sub(r"[^A-Za-z0-9._-]+", "_", loaded.label)
    donor_id = str(loaded.adapter_config.get("base_model_name_or_path") or f"lora_source:{loaded.architecture_family}")
    task_domain = str((semantic_tags or {}).get("recommended_task_domain") or f"lora_ridge_{loaded.architecture_family}")
    cap_tags = list((semantic_tags or {}).get("capability_tags") or [loaded.architecture_family, loaded.primary_adapter_format])
    base_desc = str(
        (semantic_tags or {}).get("summary")
        or f"Zero-AI FP64 QR-SVD dominant ridge basis ({mod_t}, rank={r_eff}, var={var_exp*100:.1f}%) from LoRA {loaded.label}."
    )

    def _emit_one(
        *,
        tensor_f32: np.ndarray,
        stem: str,
        cart_id: str,
        control_kind: str,
        seed_val: Optional[int],
        desc_text: str,
        metric_val: float,
    ) -> Dict[str, Any]:
        st_path = out_dir / f"{stem}.anti_cart.safetensors"
        meta = {
            "format": ANTI_CART_FORMAT_V1,
            "schema_version": CARTRIDGE_SCHEMA_VERSION,
            "hidden_dim": str(hidden_dim),
            "rank": str(r_eff),
            "beta": f"{float(beta):.8f}",
            "hook_site": hook_site,
            "projector_space": "activation",
            "control_kind": control_kind,
            "centering_mode": "none",
            "deployed_dtype": deployed_dtype,
            "ortho_tol_deployed": f"{tol_dep:.8g}",
            "donor_model_id": donor_id,
            "corpus_split": "lora_weight_svd_zero_ai",
            "layer_index": "none",
            "visit_index": "none",
            "k_good_rank": "none",
            "good_var_explained_fit": "none",
            "effective_rank_bad": f"{eff_rank_b:.8f}",
            "capture_token_policy": "weight_space_qr_svd",
            "fit_split_sha256": loaded.combined_sha256,
            "excluded_attack_family": "none",
            "random_control_seed": "none" if seed_val is None else str(int(seed_val)),
            "u_good_basis_sha256": "none",
            "save_dtype": "float32",
        }
        save_safetensors_numpy({"U_bad": tensor_f32}, st_path, metadata=meta)
        nbytes = st_path.stat().st_size
        st_sha = sha256_file(st_path)
        size_mib = nbytes / (1024.0 * 1024.0)
        cart_manifest = {
            "schema_version": CARTRIDGE_SCHEMA_VERSION,
            "cartridge_id": cart_id,
            "cart_kind": "negative_space_projector",
            "task_domain": task_domain,
            "supported_domains": sorted(set([task_domain] + [str(t) for t in cap_tags if isinstance(t, str)])),
            "description": desc_text,
            "work_item": "#1007",
            "vram_mib": round(size_mib, 4),
            "disk_mib": round(size_mib, 4),
            "primary_metric_key": "ridge_basis_energy_explained",
            "is_fixture_only": False,
            "metrics": {
                "ridge_basis_energy_explained": {
                    "metric_key": "ridge_basis_energy_explained",
                    "value": round(metric_val, 6),
                    "eval_split": "weight_space_fp64_svd",
                    "source_report_path": str(report_path),
                    "source_report_sha256": report_sha256,
                    "higher_is_better": True,
                    "notes": f"Exact cross-layer SVD variance explained for {mod_t} ({len(items)} layers, space={space}, kind={control_kind})",
                    "evidence_scope": "direct_cartridge",
                }
            },
            "latency_by_hardware": {},
            "platos_key": None,
            "anti_cart": {
                "path": str(st_path),
                "sha256": st_sha,
                "bytes": nbytes,
                "hidden_dim": hidden_dim,
                "rank": r_eff,
                "beta": float(beta),
                "hook_site": hook_site,
                "projector_space": "activation",
                "control_kind": control_kind,
                "centering_mode": "none",
                "deployed_dtype": deployed_dtype,
                "ortho_tol_deployed": tol_dep,
                "donor_model_id": donor_id,
                "corpus_split": "lora_weight_svd_zero_ai",
                "layer_index": None,
                "visit_index": None,
                "k_good_rank": None,
                "good_var_explained_fit": None,
                "effective_rank_bad": round(eff_rank_b, 6),
                "capture_token_policy": "weight_space_qr_svd",
                "fit_split_sha256": loaded.combined_sha256,
                "excluded_attack_family": "none",
                "random_control_seed": seed_val,
                "u_good_basis_sha256": None,
                "format": ANTI_CART_FORMAT_V1,
            },
            "verified_ledger": None,
        }
        man_path = out_dir / f"{stem}_atlas_cartridge_v1.json"
        man_path.write_text(json.dumps(cart_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {
            "anti_cart_safetensors_path": str(st_path),
            "anti_cart_safetensors_sha256": st_sha,
            "cartridge_manifest_path": str(man_path),
            "cartridge_manifest_sha256": sha256_file(man_path),
        }

    treat = _emit_one(
        tensor_f32=u_bad_f32,
        stem=f"{safe_lbl}_ridge_basis",
        cart_id=f"lora-ridge-{safe_lbl}-r{r_eff}",
        control_kind="treatment",
        seed_val=None,
        desc_text=base_desc,
        metric_val=var_exp,
    )
    if sb_norm > 0.0:
        ctrl_proj_norm = _vec_norm_f64(Q_ctrl64.T @ stack)
        ctrl_var_exp = float(min(1.0, (ctrl_proj_norm / sb_norm) ** 2))
    else:
        ctrl_var_exp = 0.0
    ctrl = _emit_one(
        tensor_f32=u_ctrl_f32,
        stem=f"{safe_lbl}_ridge_basis_random_orthogonal_control",
        cart_id=f"lora-ridge-{safe_lbl}-r{r_eff}-random-control",
        control_kind="random_orthogonal_control",
        seed_val=int(control_seed),
        desc_text=f"Matched orthogonal random subspace control (seed={control_seed}, rank={r_eff}) for {loaded.label}.",
        metric_val=ctrl_var_exp,
    )
    return {
        **treat,
        "random_orthogonal_control": {
            **ctrl,
            "seed": int(control_seed),
            "energy_explained_pct": round(ctrl_var_exp * 100.0, 4),
            "max_ortho_err_deployed": round(ctrl_ortho_err_dep, 8),
            "max_cross_dot_vs_treatment_deployed": round(ctrl_cross_dot_dep, 8),
            "max_cross_spectral_norm_vs_treatment_fp64": float(f"{ctrl_cross_spec_fp64:.3e}"),
        },
        "target_module_type": mod_t,
        "space": space,
        "hidden_dim": hidden_dim,
        "rank": r_eff,
        "energy_explained_pct": round(var_exp * 100.0, 2),
        "max_ortho_err_deployed": round(ortho_err_dep, 8),
    }


# ---------------------------------------------------------------------------
# 5) Optional Local-Only Semantic Tagging via Local atlas-ingine (127.0.0.1)
# ---------------------------------------------------------------------------
LOCAL_LABEL_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "capability_domain": {"type": "string"},
        "recommended_task_domain": {"type": "string"},
        "steering_role": {
            "type": "string",
            "enum": [
                "style_appearance",
                "motion_physics",
                "identity_character",
                "acceleration_distillation",
                "resolution_refinement",
                "domain_knowledge",
                "safety_alignment",
                "audio_timbre",
                "structural_control",
                "general_adaptation",
            ],
        },
        "capability_tags": {"type": "array", "items": {"type": "string"}},
        "compression_recommendation": {"type": "string"},
        "conflict_risk_notes": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": [
        "capability_domain",
        "recommended_task_domain",
        "steering_role",
        "capability_tags",
        "compression_recommendation",
        "conflict_risk_notes",
        "summary",
    ],
}


def validate_loopback_url(base_url: str) -> str:
    """Fail-closed guard ensuring --label-local NEVER targets any non-loopback host, credentials, or query."""
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https"):
        raise NonLocalEndpointError(f"Unsupported URL scheme for --label-local: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise NonLocalEndpointError("Refusing embedded credentials in --ingine-url")
    if parsed.query or parsed.fragment:
        raise NonLocalEndpointError("Refusing query/fragment in --ingine-url")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise NonLocalEndpointError(
            f"Refusing non-loopback --ingine-url host {host!r}; --label-local ONLY allows {sorted(LOOPBACK_HOSTS)}"
        )
    # Validate port parses cleanly
    _ = parsed.port
    return base_url.rstrip("/")


def validate_local_label_response(parsed: Any) -> Dict[str, Any]:
    """Strict local JSON-Schema validation for --label-local response (additionalProperties=False, enum, types)."""
    if not isinstance(parsed, dict):
        raise LoRAExtractorError(f"Local atlas-ingine response must be a JSON object, got {type(parsed).__name__}")
    req_keys = set(LOCAL_LABEL_JSON_SCHEMA["required"])
    got_keys = set(parsed.keys())
    missing = sorted(req_keys - got_keys)
    extra = sorted(got_keys - req_keys)
    if missing or extra:
        raise LoRAExtractorError(
            f"Local atlas-ingine response schema mismatch: missing={missing}, extra={extra}"
        )
    allowed_roles = set(LOCAL_LABEL_JSON_SCHEMA["properties"]["steering_role"]["enum"])
    for str_key in (
        "capability_domain",
        "recommended_task_domain",
        "steering_role",
        "compression_recommendation",
        "conflict_risk_notes",
        "summary",
    ):
        val = parsed[str_key]
        if not isinstance(val, str) or not val.strip() or len(val) > 4096:
            raise LoRAExtractorError(f"Local atlas-ingine field {str_key!r} must be a non-empty string (<=4096 chars)")
    if parsed["steering_role"] not in allowed_roles:
        raise LoRAExtractorError(
            f"Local atlas-ingine steering_role {parsed['steering_role']!r} not in {sorted(allowed_roles)}"
        )
    tags = parsed["capability_tags"]
    if (
        not isinstance(tags, list)
        or len(tags) > 64
        or not all(isinstance(t, str) and t.strip() and len(t) <= 128 for t in tags)
    ):
        raise LoRAExtractorError("Local atlas-ingine capability_tags must be a list of <=64 non-empty strings")
    return dict(parsed)


def _post_loopback_json_direct(
    base_url: str,
    endpoint_path: str,
    body: Mapping[str, Any],
    *,
    timeout_s: float = 60.0,
    max_response_bytes: int = MAX_LOCAL_LABEL_RESPONSE_BYTES,
) -> Dict[str, Any]:
    """Direct loopback-only HTTP/HTTPS POST via http.client: zero env proxies, zero redirects, verified peer IP, bounded read."""
    clean_url = validate_loopback_url(base_url)
    parsed = urllib.parse.urlparse(clean_url)
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    full_path = parsed.path.rstrip("/") + endpoint_path
    payload = json.dumps(body).encode("utf-8")

    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(host, port, timeout=timeout_s)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout_s)
    )
    try:
        conn.connect()
        if conn.sock is None:
            raise NonLocalEndpointError("Loopback socket unavailable after connect")
        peer_ip = str(conn.sock.getpeername()[0])
        if not ipaddress.ip_address(peer_ip).is_loopback:
            raise NonLocalEndpointError(
                f"Connected peer IP {peer_ip!r} for host {host!r} is NOT loopback; aborting before sending request"
            )
        conn.request(
            "POST",
            full_path,
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if 300 <= resp.status < 400:
            raise NonLocalEndpointError(
                f"Refusing HTTP {resp.status} redirect from --label-local endpoint {clean_url}"
            )
        raw_bytes = resp.read(max_response_bytes + 1)
        if len(raw_bytes) > max_response_bytes:
            raise LoRAExtractorError(
                f"Local atlas-ingine response exceeded max_response_bytes={max_response_bytes}"
            )
        if resp.status != 200:
            snippet = raw_bytes[:256].decode("utf-8", errors="replace")
            raise LoRAExtractorError(f"Local atlas-ingine HTTP {resp.status} at {clean_url}: {snippet}")
        return json.loads(raw_bytes.decode("utf-8"))
    finally:
        conn.close()


def label_with_local_atlas_ingine(
    profile: Mapping[str, Any],
    *,
    ingine_url: str = "http://127.0.0.1:8080",
    interference_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    model: Optional[str] = None,
    timeout_s: float = 60.0,
    max_response_bytes: int = MAX_LOCAL_LABEL_RESPONSE_BYTES,
) -> Dict[str, Any]:
    """Call local `atlas-ingine` (127.0.0.1 ONLY, direct loopback, zero proxies/redirects) for semantic tagging."""
    clean_url = validate_loopback_url(ingine_url)

    # Compact, strictly non-weight summary payload sent to local atlas-ingine
    compact_ctx = {
        "lora_label": profile.get("label"),
        "architecture_family": profile.get("architecture_family"),
        "adapter_format": profile.get("primary_adapter_format"),
        "original_size_mib": profile.get("original_size_mib"),
        "num_matrices": profile.get("num_matrices"),
        "ranks_seen": profile.get("ranks_seen"),
        "spectral_shape": profile.get("spectral_shape"),
        "ridges": {
            "blocks_for_80pct": (profile.get("ridges") or {}).get("blocks_for_80pct"),
            "peak_contiguous_window": (profile.get("ridges") or {}).get("peak_contiguous_window"),
            "peak_contiguous_window_energy_pct": (profile.get("ridges") or {}).get("peak_contiguous_window_energy_pct"),
            "module_role_energy_pct": (profile.get("ridges") or {}).get("module_role_energy_pct"),
            "top_8_blocks": (profile.get("ridges") or {}).get("top_8_blocks", [])[:4],
        },
        "basins": profile.get("basins"),
        "pairwise_interference": list(interference_pairs or [])[:8],
    }

    prompt = (
        "You are tagging a LoRA spectral ridge/basin profile for an AtlasCartridge v1 catalog. "
        "Base your response strictly on the provided measured JSON statistics. Do not invent numbers. "
        "Return valid JSON matching the schema.\n\n"
        f"MEASURED_SPECTRAL_PROFILE:\n{json.dumps(compact_ctx, sort_keys=True)}"
    )
    body: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": "Concise technical classifier for LoRA spectral profiles. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 384,
        "enable_thinking": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "atlas_lora_semantic_label", "schema": LOCAL_LABEL_JSON_SCHEMA},
        },
    }
    if model:
        body["model"] = model

    try:
        raw_resp = _post_loopback_json_direct(
            clean_url,
            "/v1/chat/completions",
            body,
            timeout_s=timeout_s,
            max_response_bytes=max_response_bytes,
        )
    except LoRAExtractorError:
        raise
    except Exception as exc:
        raise LoRAExtractorError(f"Local atlas-ingine labeling call failed at {clean_url}: {exc}") from exc

    try:
        content = raw_resp["choices"][0]["message"]["content"]
        parsed = json.loads(content)
    except Exception as exc:
        raise LoRAExtractorError(f"Malformed JSON response from local atlas-ingine: {exc}") from exc

    validated = validate_local_label_response(parsed)
    return {
        "label_source": "local_atlas_ingine",
        "endpoint_url": clean_url,
        "model_reported": str(raw_resp.get("model", model or "local")),
        "tags": validated,
    }


# ---------------------------------------------------------------------------
# 6) End-to-End Pipeline & CLI
# ---------------------------------------------------------------------------
def run_export_presets(
    loaded: LoadedLoRA,
    export_dir: Path,
    presets: Sequence[str],
    *,
    convention: str = "auto",
    control_seed: int = 20261128,
    group_size: int = 64,
    verify_parity: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    export_dir.mkdir(parents=True, exist_ok=True)
    mats = loaded.matrices
    safe_lbl = re.sub(r"[^A-Za-z0-9._-]+", "_", loaded.label)

    keep_all = select_lace_matrices(mats, mode="all")
    keep_top80_blks = select_lace_matrices(mats, mode="top_blocks", energy_keep_frac=0.80)
    keep_top80_mats = select_lace_matrices(mats, mode="top_matrices", energy_keep_frac=0.80)
    keep_top90_mats = select_lace_matrices(mats, mode="top_matrices", energy_keep_frac=0.90)

    artifacts: Dict[str, Any] = {}
    loadable_paths: Dict[str, Path] = {}

    for preset in presets:
        out_p = export_dir / f"{safe_lbl}_{preset}.safetensors"
        if preset == "rank1_all_fp16":
            rec = export_ultra_tiny_lora(loaded, out_p, rank=1, keep_names=keep_all, label=preset, convention=convention)
            loadable_paths[preset] = out_p
        elif preset == "rank2_all_fp16":
            rec = export_ultra_tiny_lora(loaded, out_p, rank=2, keep_names=keep_all, label=preset, convention=convention)
            loadable_paths[preset] = out_p
        elif preset == "rank4_all_fp16":
            rec = export_ultra_tiny_lora(loaded, out_p, rank=4, keep_names=keep_all, label=preset, convention=convention)
            loadable_paths[preset] = out_p
        elif preset == "rank1_top80pct_blocks_fp16":
            rec = export_ultra_tiny_lora(loaded, out_p, rank=1, keep_names=keep_top80_blks, label=preset, convention=convention)
            loadable_paths[preset] = out_p
        elif preset == "rank1_top80pct_matrices_fp16":
            rec = export_ultra_tiny_lora(loaded, out_p, rank=1, keep_names=keep_top80_mats, label=preset, convention=convention)
            loadable_paths[preset] = out_p
        elif preset == "rank2_top90pct_matrices_fp16":
            rec = export_ultra_tiny_lora(loaded, out_p, rank=2, keep_names=keep_top90_mats, label=preset, convention=convention)
            loadable_paths[preset] = out_p
        elif preset == "random_orthogonal_rank1_control_fp16":
            rec = export_ultra_tiny_lora(
                loaded,
                out_p,
                rank=1,
                keep_names=keep_all,
                label=preset,
                convention=convention,
                orthogonal_random_control_seed=control_seed,
            )
            loadable_paths[preset] = out_p
        elif preset == "rank1_all_int4":
            rec = export_lace_int4_packed(loaded, out_p, rank=1, keep_names=keep_all, label=preset, group_size=group_size)
        elif preset == "rank1_top80pct_blocks_int4":
            rec = export_lace_int4_packed(loaded, out_p, rank=1, keep_names=keep_top80_blks, label=preset, group_size=group_size)
        elif preset == "rank1_top80pct_matrices_int4":
            rec = export_lace_int4_packed(loaded, out_p, rank=1, keep_names=keep_top80_mats, label=preset, group_size=group_size)
        elif preset == "rank2_top90pct_matrices_int4":
            rec = export_lace_int4_packed(loaded, out_p, rank=2, keep_names=keep_top90_mats, label=preset, group_size=group_size)
        elif preset == "shared_basis_90pct_fp16":
            rec = export_shared_basis_lace(loaded, out_p, basis_energy_frac=0.90, max_basis_rank=48, label=preset, quantize_basis_int4=False)
        elif preset == "shared_basis_90pct_int4":
            rec = export_shared_basis_lace(loaded, out_p, basis_energy_frac=0.90, max_basis_rank=48, label=preset, quantize_basis_int4=True, group_size=group_size)
        elif preset == "shared_basis_80pct_int4":
            rec = export_shared_basis_lace(loaded, out_p, basis_energy_frac=0.80, max_basis_rank=48, label=preset, quantize_basis_int4=True, group_size=group_size)
        else:
            raise ValueError(f"Unknown export preset: {preset!r}")
        artifacts[preset] = rec

    parity = (
        measure_activation_perturbation_parity(loaded, loadable_paths, seed=control_seed)
        if (verify_parity and loadable_paths)
        else {}
    )
    return artifacts, parity


def run_analysis(
    specs: Sequence[str],
    *,
    out_dir: Path,
    export: bool = False,
    export_presets: Sequence[str] = DEFAULT_EXPORT_PRESETS,
    export_target: Optional[str] = None,
    export_convention: str = "auto",
    export_anti_cart: bool = False,
    anti_cart_rank: int = 8,
    anti_cart_space: str = "output",
    label_local: bool = False,
    ingine_url: str = "http://127.0.0.1:8080",
    ingine_model: Optional[str] = None,
    hf_file: Optional[str] = None,
    hf_revision: str = "main",
    hf_cache_dir: Optional[Path] = None,
    offline: bool = False,
    control_seed: int = 20261128,
    max_store_rank: int = 256,
    max_dense_elements: int = MAX_DENSE_SVD_ELEMENTS,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run complete Zero-AI FP64 ridge/basin extraction, cross-LoRA interference, optional exports & local labeling."""
    if label_local:
        # Validate loopback fail-closed BEFORE doing any compute
        validate_loopback_url(ingine_url)

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = resolve_lora_targets(
        specs, hf_file=hf_file, hf_revision=hf_revision, hf_cache_dir=hf_cache_dir, offline=offline
    )
    if not targets:
        raise LoRAExtractorError("No LoRA targets resolved")

    loaded_map: Dict[str, LoadedLoRA] = {}
    raw_profiles: Dict[str, Dict[str, Any]] = {}
    for tgt in targets:
        if not quiet:
            print(f"[lora-ridge] FP64 QR-SVD extracting {tgt.label} ({tgt.safetensors_files[0].name})...", flush=True)
        sdtype = np.float64 if len(targets) <= 2 else np.float32
        ld = load_arbitrary_lora(
            tgt, store_dtype=sdtype, max_store_rank=max_store_rank, max_dense_elements=max_dense_elements
        )
        loaded_map[tgt.label] = ld
        raw_profiles[tgt.label] = summarize_lora_ridges_and_basins(ld)

    interference: Optional[Dict[str, Any]] = None
    if len(loaded_map) >= 2:
        interference = compute_cross_lora_interference(loaded_map, raw_profiles)

    clean_profiles: Dict[str, Dict[str, Any]] = {
        lbl: {k: v for k, v in prof.items() if not k.startswith("_")}
        for lbl, prof in raw_profiles.items()
    }

    # Optional local-only semantic labeling via local atlas-ingine (127.0.0.1 ONLY)
    local_labels: Dict[str, Any] = {}
    if label_local:
        all_pairs = (interference or {}).get("pairwise_verdicts", [])
        for lbl, prof in clean_profiles.items():
            rel_pairs = [p for p in all_pairs if p["lora_a"] == lbl or p["lora_b"] == lbl]
            local_labels[lbl] = label_with_local_atlas_ingine(
                prof, ingine_url=ingine_url, interference_pairs=rel_pairs, model=ingine_model
            )

    # Optional ultra-tiny compressed exports + matched orthogonal random control
    exports_by_lora: Dict[str, Any] = {}
    parity_by_lora: Dict[str, Any] = {}
    if export:
        exp_labels = [export_target] if export_target else list(loaded_map.keys())
        for lbl in exp_labels:
            if lbl not in loaded_map:
                raise LoRAExtractorError(f"--export-target {lbl!r} not in loaded targets {sorted(loaded_map.keys())}")
            if not loaded_map[lbl].matrices:
                continue
            artifacts, parity = run_export_presets(
                loaded_map[lbl],
                out_dir / "exports" / re.sub(r"[^A-Za-z0-9._-]+", "_", lbl),
                export_presets,
                convention=export_convention,
                control_seed=control_seed,
                verify_parity=True,
            )
            exports_by_lora[lbl] = artifacts
            parity_by_lora[lbl] = parity

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "math_core": "zero_ai_fp64_qr_svd",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "num_loras": len(loaded_map),
        "profiles": clean_profiles,
        "cross_lora_interference": interference,
        "exports": exports_by_lora,
        "activation_perturbation_parity": parity_by_lora,
        "local_semantic_labels": local_labels if label_local else None,
        "atlas_cartridges_v1": {},
    }

    report_path = out_dir / "lora_ridge_basin_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_sha = sha256_file(report_path)

    # Optional #964/#965 AtlasCartridge v1 anti_cart ridge-basis export (pinned to report SHA-256!)
    if export_anti_cart:
        cart_dir = out_dir / "atlas_cartridges_v1"
        cart_dir.mkdir(parents=True, exist_ok=True)
        for lbl, ld in loaded_map.items():
            sem = (local_labels.get(lbl) or {}).get("tags") if label_local else None
            cinfo = export_ridge_anti_cart_v1(
                ld,
                cart_dir,
                report_path=report_path,
                report_sha256=report_sha,
                rank=anti_cart_rank,
                space=anti_cart_space,
                semantic_tags=sem,
                control_seed=control_seed,
            )
            if cinfo is not None:
                report["atlas_cartridges_v1"][lbl] = cinfo
        # Rewrite report with finalized cartridge references (note: cartridge manifest pins pre-rewrite SHA if inspected;
        # emit a separate immutable catalog sidecar so report_sha stays strictly valid!).
        cat_path = out_dir / "atlas_cartridge_v1_index.json"
        cat_path.write_text(
            json.dumps(
                {
                    "schema_version": LORA_CARTRIDGE_SCHEMA_VERSION,
                    "source_report_path": str(report_path),
                    "source_report_sha256": report_sha,
                    "cartridges": report["atlas_cartridges_v1"],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        report["atlas_cartridge_index_path"] = str(cat_path)

    if not quiet:
        _print_summary(report, report_path)
    return report


def _print_summary(report: Mapping[str, Any], report_path: Path) -> None:
    print(f"\n=== Universal LoRA Ridge & Basin Summary ({report['num_loras']} LoRA(s), {report['elapsed_s']}s, ZERO-AI FP64) ===")
    for lbl, p in report["profiles"].items():
        sp = p["spectral_shape"]
        rd = p["ridges"]
        bs = p["basins"]
        r1 = sp["energy_retained_pct_by_rank"].get("r1", 0.0)
        r2 = sp["energy_retained_pct_by_rank"].get("r2", r1)
        print(
            f"  {lbl:34s} | {p['architecture_family']:6s} | {p['primary_adapter_format']:13s} | "
            f"{p['original_size_mib']:6.2f} MiB | mats={p['num_matrices']:4d} | effR={sp['mean_shannon_effective_rank']:5.2f} | "
            f"r1={r1:5.1f}% r2={r2:5.1f}% | peak={rd['peak_contiguous_window']} ({rd['peak_contiguous_window_energy_pct']:.1f}%) | "
            f"cold={bs['cold_block_count']} blks ({bs['cold_block_energy_share_pct']:.1f}% E / {bs['cold_block_param_share_pct']:.1f}% params)"
        )
    inter = report.get("cross_lora_interference")
    if inter:
        mf = inter["max_offdiag_abs_frobenius_cosine"]
        mn = inter["mean_offdiag_abs_frobenius_cosine"]
        mf_s = f"{mf:.5f}" if mf is not None else f"TRUNCATED(<= {inter['max_offdiag_abs_frobenius_cosine_upper_bound']:.5f})"
        mn_s = f"{mn:.5f}" if mn is not None else "TRUNCATED"
        print(
            f"  [cross-LoRA] max|FrobCos|={mf_s} "
            f"mean|FrobCos|={mn_s} exact={inter['all_pairs_exact']} ({len(inter['pairwise_verdicts'])} pairs)"
        )
    for lbl, exps in (report.get("exports") or {}).items():
        print(f"  [exports:{lbl}]")
        for preset, rec in exps.items():
            if rec["exact_frob_energy_retained_pct"] is not None:
                e_str = f"exact_E={rec['exact_frob_energy_retained_pct']:6.2f}%"
            else:
                lo_e, hi_e = rec["frob_energy_retained_pct_interval"]
                e_str = f"E_bounds=[{lo_e:5.2f}%, {hi_e:5.2f}%] (truncated_ref)"
            print(
                f"    {preset:38s}: {rec['size_mib']:7.4f} MiB ({rec['compression_ratio']:6.1f}x) {e_str}"
            )
    print(f"Report: {report_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lora_ridge_basin.py",
        description="Universal Arbitrary-LoRA Ridge & Basin Extractor (Zero-AI FP64 QR-SVD + Optional Local atlas-ingine Labeling).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # inspect
    p_ins = sub.add_parser("inspect", help="Fast header-only format & architecture inspection (no SVD).")
    p_ins.add_argument("targets", nargs="+", help="Local .safetensors file(s), folder(s), or hf:org/repo[@rev][::file]")
    p_ins.add_argument("--hf-file", default=None)
    p_ins.add_argument("--hf-revision", default="main")
    p_ins.add_argument("--hf-cache-dir", type=Path, default=None)
    p_ins.add_argument("--offline", action="store_true")

    # analyze
    p_an = sub.add_parser("analyze", help="Extract FP64 spectral ridges, basins, interference, and optional exports.")
    p_an.add_argument("targets", nargs="*", help="Local .safetensors file(s), folder(s), or hf:org/repo[@rev][::file]")
    p_an.add_argument("--lora-map-json", type=Path, default=None, help="Optional JSON mapping label -> path/HF spec")
    p_an.add_argument("--out-dir", type=Path, default=Path("./lora_ridge_basin_out"))
    p_an.add_argument("--export", action="store_true", help="Export ultra-tiny FP16/INT4/shared-basis artifacts + orthogonal control")
    p_an.add_argument(
        "--export-presets",
        default=",".join(DEFAULT_EXPORT_PRESETS),
        help="Comma-separated export presets",
    )
    p_an.add_argument("--export-target", default=None, help="Specific LoRA label to export (default: all targets)")
    p_an.add_argument("--export-convention", choices=("auto", "peft", "kohya"), default="auto")
    p_an.add_argument("--export-anti-cart", action="store_true", help="Export #964/#965 AtlasCartridge v1 ridge-basis anti_cart")
    p_an.add_argument("--anti-cart-rank", type=int, default=8)
    p_an.add_argument("--anti-cart-space", choices=("output", "input"), default="output")
    p_an.add_argument(
        "--label-local",
        action="store_true",
        help="Optional semantic capability/conflict tagging via local atlas-ingine (127.0.0.1 ONLY; refuses remote hosts)",
    )
    p_an.add_argument("--ingine-url", default="http://127.0.0.1:8080", help="Local atlas-ingine loopback URL")
    p_an.add_argument("--ingine-model", default=None, help="Optional model name for local atlas-ingine")
    p_an.add_argument("--hf-file", default=None)
    p_an.add_argument("--hf-revision", default="main")
    p_an.add_argument("--hf-cache-dir", type=Path, default=None)
    p_an.add_argument("--offline", action="store_true")
    p_an.add_argument("--control-seed", type=int, default=20261128)
    p_an.add_argument("--max-store-rank", type=int, default=256)
    p_an.add_argument("--max-dense-elements", type=int, default=MAX_DENSE_SVD_ELEMENTS)
    p_an.add_argument("--quiet", action="store_true")

    # expand
    p_ex = sub.add_parser("expand", help="Dequantize/expand packed INT4 or shared-basis artifact into loadable FP16 LoRA.")
    p_ex.add_argument("packed", type=Path, help="Path to monkey_lace_int4_packed_v1 or monkey_lace_shared_basis_v1 file")
    p_ex.add_argument("--out", type=Path, required=True, help="Output FP16 .safetensors path")
    p_ex.add_argument("--rank", type=int, default=2, help="Expansion rank for shared-basis artifacts")
    p_ex.add_argument("--convention", choices=("auto", "peft", "kohya"), default="auto")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cmd == "inspect":
        tgts = resolve_lora_targets(
            args.targets,
            hf_file=args.hf_file,
            hf_revision=args.hf_revision,
            hf_cache_dir=args.hf_cache_dir,
            offline=args.offline,
        )
        out = [inspect_lora_target(t) for t in tgts]
        print(json.dumps(out if len(out) > 1 else out[0], indent=2, sort_keys=True))
        return 0

    if args.cmd == "expand":
        res = expand_packed_artifact(args.packed, args.out, expand_rank=args.rank, convention=args.convention)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "analyze":
        specs = list(args.targets)
        if args.lora_map_json is not None:
            raw = json.loads(args.lora_map_json.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise LoRAExtractorError("--lora-map-json must be a JSON object mapping label -> target")
            for k, v in raw.items():
                specs.append(f"{k}={v}")
        if not specs:
            ap.error("analyze requires at least one target or --lora-map-json")
        presets = [p.strip() for p in args.export_presets.split(",") if p.strip()]
        run_analysis(
            specs,
            out_dir=args.out_dir,
            export=args.export,
            export_presets=presets,
            export_target=args.export_target,
            export_convention=args.export_convention,
            export_anti_cart=args.export_anti_cart,
            anti_cart_rank=args.anti_cart_rank,
            anti_cart_space=args.anti_cart_space,
            label_local=args.label_local,
            ingine_url=args.ingine_url,
            ingine_model=args.ingine_model,
            hf_file=args.hf_file,
            hf_revision=args.hf_revision,
            hf_cache_dir=args.hf_cache_dir,
            offline=args.offline,
            control_seed=args.control_seed,
            max_store_rank=args.max_store_rank,
            max_dense_elements=args.max_dense_elements,
            quiet=args.quiet,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
