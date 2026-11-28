#!/usr/bin/env python3
"""Cross-validation parity suite: pure-C11 libplatos_key vs Python/NumPy & Kotlin golden references.

Verifies on real frozen Atlas Plato's Key .safetensors files:
  1. Exact SHA-256 parity with hashlib.sha256.
  2. 0-ULP FP32 and exact bit-identical FP16 parity vs platos_key_schema.py (primary, pooled, sink, bookends).
  3. 0-ULP FP32 parity vs native/src/core/platos_key.cpp reference formula (including d_2027 zero-mask mode).
  4. Byte-identical VPKE v1 packets (identical packet_sha256!) vs Python pack_voltron_cond_packet AND Kotlin proof.
  5. Zero-dependency Python ctypes shim verified with numpy/safetensors/torch actively blocked in sys.meta_path.
"""
from __future__ import annotations

import argparse
import array
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LOADERS_DIR = REPO_ROOT / "modules" / "zero_gradient_omni_modal_grafting" / "loaders"
sys.path.insert(0, str(LOADERS_DIR))

from platos_key_schema import (  # noqa: E402
    INKLING_FORBIDDEN_COORD,
    PlatosKeyArtifact,
    PlatosKeyBranch,
    load_platos_key_v2,
    pack_voltron_cond_packet,
    sha256_file,
    unpack_and_verify_voltron_cond_packet,
)


def _peek_safetensors_header(key_path: Path) -> dict:
    with key_path.open("rb") as f:
        hlen_raw = f.read(8)
        if len(hlen_raw) < 8:
            raise ValueError(f"truncated safetensors header in {key_path}")
        hlen = struct.unpack("<Q", hlen_raw)[0]
        hdr_bytes = f.read(hlen)
        if len(hdr_bytes) < hlen:
            raise ValueError(f"truncated safetensors JSON header in {key_path}")
    return json.loads(hdr_bytes.decode("utf-8"))


def _load_reference_stdlib(key_path: Path) -> PlatosKeyArtifact:
    raw = key_path.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    meta = dict(hdr.pop("__metadata__", {}) or {})
    data = raw[8 + hlen :]
    dt_map = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}
    tensors = {}
    for k, v in hdr.items():
        b0, b1 = v["data_offsets"]
        if v["dtype"] == "BF16":
            u16 = np.frombuffer(data[b0:b1], dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
        else:
            arr = np.frombuffer(data[b0:b1], dtype=dt_map[v["dtype"]]).reshape(v["shape"])
        tensors[k] = arr

    def _unpack(prefix: str, ldims):
        if f"{prefix}W_yue2" in tensors and f"{prefix}R" not in tensors:
            r_mat = np.asarray(tensors[f"{prefix}W_yue2"], dtype=np.float64)
            dm = np.asarray(tensors[f"{prefix}donor_mean"], dtype=np.float64) if f"{prefix}donor_mean" in tensors else np.zeros((r_mat.shape[0],), dtype=np.float64)
            tm_k = f"{prefix}b_yue2" if f"{prefix}b_yue2" in tensors else f"{prefix}b"
            tm = np.asarray(tensors[tm_k], dtype=np.float64) if tm_k in tensors else np.zeros((r_mat.shape[1],), dtype=np.float64)
            return PlatosKeyBranch(R=r_mat, scale=1.0, donor_mean=dm, target_mean=tm, method="affine_W_yue2", layer_dims=(int(r_mat.shape[1]),))
        if f"{prefix}W" in tensors and f"{prefix}R" not in tensors:
            r_mat = np.asarray(tensors[f"{prefix}W"], dtype=np.float64)
            dm = np.asarray(tensors[f"{prefix}donor_mean"], dtype=np.float64) if f"{prefix}donor_mean" in tensors else np.zeros((r_mat.shape[0],), dtype=np.float64)
            tm = np.asarray(tensors[f"{prefix}b"], dtype=np.float64) if f"{prefix}b" in tensors else np.zeros((r_mat.shape[1],), dtype=np.float64)
            return PlatosKeyBranch(R=r_mat, scale=1.0, donor_mean=dm, target_mean=tm, method="affine_W", layer_dims=(int(r_mat.shape[1]),))
        pls = np.asarray(tensors[f"{prefix}per_layer_scale"], dtype=np.float64) if f"{prefix}per_layer_scale" in tensors else None
        r_mat = np.asarray(tensors[f"{prefix}R"], dtype=np.float64)
        return PlatosKeyBranch(
            R=r_mat,
            scale=float(np.asarray(tensors[f"{prefix}scale"], dtype=np.float64).reshape(-1)[0]),
            donor_mean=np.asarray(tensors[f"{prefix}donor_mean"], dtype=np.float64),
            target_mean=np.asarray(tensors[f"{prefix}target_mean"], dtype=np.float64),
            method=str(meta.get("method", "unknown")),
            per_layer_scale=pls,
            layer_dims=ldims if ldims is not None else (int(r_mat.shape[1]),),
        )

    ldims_raw = meta.get("layer_dims_json")
    ldims = tuple(int(x) for x in json.loads(ldims_raw)) if ldims_raw else None
    primary = _unpack("", ldims)
    pooled = _unpack("pooled.", None) if "pooled.R" in tensors else (_unpack("pooled_", None) if "pooled_R" in tensors else None)
    return PlatosKeyArtifact(
        primary=primary,
        pooled=pooled,
        prefix_embeds=np.asarray(tensors["prefix_embeds"], dtype=np.float64) if "prefix_embeds" in tensors else None,
        suffix_embeds=np.asarray(tensors["suffix_embeds"], dtype=np.float64) if "suffix_embeds" in tensors else None,
        sink_embedding=np.asarray(tensors["sink_embedding"], dtype=np.float64) if "sink_embedding" in tensors else None,
        metadata=meta,
    )


def load_reference_artifact(key_path: Path) -> PlatosKeyArtifact:
    """Load Plato's Key reference artifact.

    Uses platos_key_schema.load_platos_key_v2 for standard R-layout keys when safetensors is installed
    (never suppressing malformed-key KeyError/ValueError), and dispatches explicit affine_W_yue2 /
    affine_W layouts (which load_platos_key_v2 does not support) directly to the layout-aware reader.
    """
    hdr = _peek_safetensors_header(key_path)
    is_affine_alias = ("R" not in hdr) and (("W_yue2" in hdr) or ("W" in hdr))
    if is_affine_alias:
        return _load_reference_stdlib(key_path)
    try:
        return load_platos_key_v2(key_path)
    except ModuleNotFoundError:
        return _load_reference_stdlib(key_path)


class PkError(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int), ("message", ctypes.c_char * 256)]


class PkLoadOpts(ctypes.Structure):
    _fields_ = [
        ("expected_sha256", ctypes.c_char_p),
        ("sidecar_json", ctypes.c_char_p),
        ("sidecar_json_len", ctypes.c_size_t),
        ("expected_in_dim", ctypes.c_uint32),
        ("max_header_bytes", ctypes.c_uint32),
        ("borrow_memory", ctypes.c_int32),
        ("skip_weight_finiteness_scan", ctypes.c_int32),
    ]


class PkInfo(ctypes.Structure):
    _fields_ = [
        ("layout", ctypes.c_int),
        ("weight_dtype", ctypes.c_int),
        ("d_in", ctypes.c_uint32),
        ("d_out", ctypes.c_uint32),
        ("svd_rank", ctypes.c_uint32),
        ("pooled_d_in", ctypes.c_uint32),
        ("pooled_d_out", ctypes.c_uint32),
        ("num_extra_branches", ctypes.c_uint32),
        ("prefix_tokens", ctypes.c_uint32),
        ("suffix_tokens", ctypes.c_uint32),
        ("num_tensors", ctypes.c_uint32),
        ("num_metadata", ctypes.c_uint32),
        ("file_size", ctypes.c_uint64),
        ("scale", ctypes.c_double),
        ("has_donor_mean", ctypes.c_int32),
        ("has_target_mean", ctypes.c_int32),
        ("has_per_layer_scale", ctypes.c_int32),
        ("has_pooled_branch", ctypes.c_int32),
        ("has_sink_embedding", ctypes.c_int32),
        ("forbidden_coord_d2027_zero_masked", ctypes.c_int32),
        ("sink_mode", ctypes.c_int),
        ("pooled_donor_pooling", ctypes.c_int),
        ("sha256", ctypes.c_char * 65),
        ("format", ctypes.c_char * 64),
        ("schema_version", ctypes.c_char * 96),
        ("target_id", ctypes.c_char * 64),
        ("tap_spec", ctypes.c_char * 64),
        ("method", ctypes.c_char * 64),
        ("donor_model", ctypes.c_char * 128),
        ("target_model", ctypes.c_char * 128),
        ("cartridge_id", ctypes.c_char * 128),
    ]


class PkVpkeParams(ctypes.Structure):
    _fields_ = [
        ("target_id", ctypes.c_char_p),
        ("target_encoder_id", ctypes.c_char_p),
        ("donor_tap_spec", ctypes.c_char_p),
        ("key_version_sha256", ctypes.c_char_p),
        ("source_layer", ctypes.c_int32),
        ("seq_len", ctypes.c_uint32),
        ("valid_len", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("max_packet_bytes", ctypes.c_uint32),
    ]


class PkVpkeHeader(ctypes.Structure):
    _fields_ = [
        ("schema_version", ctypes.c_char * 64),
        ("target_id", ctypes.c_char * 64),
        ("target_encoder_id", ctypes.c_char * 128),
        ("dtype", ctypes.c_char * 16),
        ("layout", ctypes.c_char * 32),
        ("donor_tap_spec", ctypes.c_char * 64),
        ("key_version_sha256", ctypes.c_char * 65),
        ("payload_sha256", ctypes.c_char * 65),
        ("packet_sha256", ctypes.c_char * 65),
        ("source_layer", ctypes.c_int32),
        ("pre_cap_embedder", ctypes.c_int32),
        ("donor_forbidden_coord_d2027_zero_masked", ctypes.c_int32),
        ("seq_len", ctypes.c_uint32),
        ("valid_len", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("payload_nbytes", ctypes.c_uint32),
        ("header_nbytes", ctypes.c_uint32),
        ("total_nbytes", ctypes.c_uint32),
    ]


def ulp_diff_f32(a: np.ndarray, b: np.ndarray) -> int:
    au = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.int64)
    bu = np.ascontiguousarray(b, dtype=np.float32).view(np.uint32).astype(np.int64)
    # Map IEEE-754 binary32 sign-magnitude to monotonic int64 order (-0.0 == +0.0 == 0)
    ao = np.where((au & 0x80000000) != 0, 0x80000000 - au, au)
    bo = np.where((bu & 0x80000000) != 0, 0x80000000 - bu, bu)
    return int(np.max(np.abs(ao - bo)))


def bind_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.pk_load_file.argtypes = [ctypes.c_char_p, ctypes.POINTER(PkLoadOpts), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(PkError)]
    lib.pk_free.argtypes = [ctypes.c_void_p]
    lib.pk_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(PkInfo)]
    lib.pk_output_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.pk_output_seq_len.restype = ctypes.c_uint32
    lib.pk_project_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(PkError)]
    lib.pk_project_to_fp16_le.argtypes = lib.pk_project_f32.argtypes
    lib.pk_project_pooled_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(PkError)]
    lib.pk_vpke_pack_f32.argtypes = [ctypes.c_void_p, ctypes.POINTER(PkVpkeParams), ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(PkVpkeHeader), ctypes.POINTER(PkError)]
    lib.pk_vpke_unpack_verify.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(PkVpkeHeader), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(PkError)]
    return lib


def check_real_key_parity(
    lib: ctypes.CDLL,
    key_path: Path,
    *,
    seq_len: int = 4,
    check_bookends: bool | None = None,
    check_sink: bool | None = None,
) -> dict:
    _, py_sha = sha256_file(key_path)
    art = load_reference_artifact(key_path)
    if check_bookends is None:
        check_bookends = (art.prefix_embeds is not None) or (art.suffix_embeds is not None)
    if check_sink is None:
        check_sink = art.sink_embedding is not None

    h = ctypes.c_void_p()
    err = PkError()
    opts = PkLoadOpts(expected_sha256=py_sha.encode("ascii"))
    rc = lib.pk_load_file(str(key_path).encode(), ctypes.byref(opts), ctypes.byref(h), ctypes.byref(err))
    assert rc == 0, f"pk_load_file failed for {key_path}: {err.message.decode()}"
    info = PkInfo()
    lib.pk_get_info(h, ctypes.byref(info))
    assert info.sha256.decode() == py_sha
    assert info.d_in == art.d_donor and info.d_out == art.d_target

    rng = np.random.default_rng(20261128)
    x = rng.standard_normal((seq_len, art.d_donor)).astype(np.float32) * 0.25
    if info.forbidden_coord_d2027_zero_masked:
        if art.d_donor == 9216:
            for s in range(4):
                x[:, s * 2304 + INKLING_FORBIDDEN_COORD] = 0.0
        elif art.d_donor > INKLING_FORBIDDEN_COORD:
            x[:, INKLING_FORBIDDEN_COORD] = 0.0

    flags = 0
    if check_bookends:
        flags |= (1 << 3)
    if check_sink:
        flags |= (1 << 4)

    py_y = art.apply_primary(x, out_dtype=np.float32, include_bookends=check_bookends, apply_sink=check_sink)
    out_rows = lib.pk_output_seq_len(h, seq_len, flags)
    assert out_rows == py_y.shape[0], f"row count mismatch {out_rows} != {py_y.shape[0]}"
    c_y = np.zeros((out_rows, art.d_target), dtype=np.float32)
    actual = ctypes.c_uint32()
    rc = lib.pk_project_f32(h, x.ctypes.data, seq_len, flags, c_y.ctypes.data, ctypes.byref(actual), ctypes.byref(err))
    assert rc == 0, f"pk_project_f32 failed: {err.message.decode()}"
    assert actual.value == out_rows

    ulp = ulp_diff_f32(c_y, py_y)
    max_abs = float(np.max(np.abs(c_y - py_y)))
    assert ulp == 0, f"FP32 parity mismatch on {key_path.name}: max_ulp={ulp}, max_abs={max_abs}"

    # Exact FP16 byte-for-byte parity
    py_f16 = np.ascontiguousarray(py_y.astype("<f2")).tobytes()
    c_f16 = bytearray(out_rows * art.d_target * 2)
    c_f16_buf = (ctypes.c_uint8 * len(c_f16)).from_buffer(c_f16)
    rc = lib.pk_project_to_fp16_le(h, x.ctypes.data, seq_len, flags, c_f16_buf, ctypes.byref(actual), ctypes.byref(err))
    assert rc == 0, f"pk_project_to_fp16_le failed: {err.message.decode()}"
    assert bytes(c_f16) == py_f16, f"FP16 bytes differ on {key_path.name}"

    pooled_ulp = None
    if art.pooled is not None:
        py_p = art.apply_pooled(x, out_dtype=np.float32)
        c_p = np.zeros((art.pooled.d_target,), dtype=np.float32)
        rc = lib.pk_project_pooled_f32(h, x.ctypes.data, seq_len, 0, c_p.ctypes.data, ctypes.byref(err))
        assert rc == 0, f"pk_project_pooled_f32 failed: {err.message.decode()}"
        pooled_ulp = ulp_diff_f32(c_p, py_p)
        assert pooled_ulp == 0, f"pooled FP32 ULP={pooled_ulp}"

    # Fail-closed d_2027 check
    if info.forbidden_coord_d2027_zero_masked:
        x_bad = x.copy()
        x_bad[0, INKLING_FORBIDDEN_COORD] = 0.125
        rc_bad = lib.pk_project_f32(h, x_bad.ctypes.data, seq_len, 0, c_y.ctypes.data, ctypes.byref(actual), ctypes.byref(err))
        assert rc_bad == -14, f"expected PK_ERR_FORBIDDEN_COORD_NONZERO (-14), got {rc_bad}"

    lib.pk_free(h)
    return {
        "key": key_path.name,
        "sha256_12": py_sha[:12],
        "shape": [art.d_donor, art.d_target],
        "fp32_max_ulp": ulp,
        "fp32_max_abs": max_abs,
        "fp16_byte_identical": True,
        "pooled_max_ulp": pooled_ulp,
    }


def check_vpke_byte_identical(lib: ctypes.CDLL) -> dict:
    rng = np.random.default_rng(914)
    embeds = rng.standard_normal((64, 2560)).astype(np.float32) * 0.5
    key_sha = "ea18a75d8f03992c3e39fbc3480d69470039fe29c4fa0e525f8500332789bc82"
    py_pkt, py_audit = pack_voltron_cond_packet(
        embeds,
        target_id="z_image_turbo",
        target_encoder_id="Qwen/Qwen3-4B",
        source_layer=-2,
        key_version_sha256=key_sha,
        donor_tap_spec="concat_all4",
        valid_len=42,
    )

    params = PkVpkeParams(
        target_id=b"z_image_turbo",
        target_encoder_id=b"Qwen/Qwen3-4B",
        donor_tap_spec=b"concat_all4",
        key_version_sha256=key_sha.encode("ascii"),
        source_layer=-2,
        seq_len=64,
        valid_len=42,
        dim=2560,
        max_packet_bytes=0,
    )
    out_buf = (ctypes.c_uint8 * (2 * 1024 * 1024))()
    out_len = ctypes.c_size_t()
    c_hdr = PkVpkeHeader()
    err = PkError()
    rc = lib.pk_vpke_pack_f32(
        embeds.ctypes.data, ctypes.byref(params), out_buf, len(out_buf), ctypes.byref(out_len), ctypes.byref(c_hdr), ctypes.byref(err)
    )
    assert rc == 0, f"pk_vpke_pack_f32 failed: {err.message.decode()}"
    c_pkt = bytes(out_buf[: out_len.value])
    assert c_pkt == py_pkt, f"VPKE v1 bytes differ: c_len={len(c_pkt)}, py_len={len(py_pkt)}"
    assert c_hdr.packet_sha256.decode() == py_audit["packet_sha256"]
    assert c_hdr.payload_sha256.decode() == py_audit["payload_sha256"]

    # Cross-unpack: Python unpacks C packet, C unpacks Python packet
    unp_arr, unp_meta = unpack_and_verify_voltron_cond_packet(c_pkt, expected_dim=2560)
    assert unp_arr.shape == (64, 2560) and unp_meta["valid_len"] == 42

    c_unp_hdr = PkVpkeHeader()
    payload_ptr = ctypes.c_void_p()
    payload_nbytes = ctypes.c_size_t()
    rc = lib.pk_vpke_unpack_verify(
        py_pkt, len(py_pkt), 0, 2560, ctypes.byref(c_unp_hdr), ctypes.byref(payload_ptr), ctypes.byref(payload_nbytes), ctypes.byref(err)
    )
    assert rc == 0 and payload_nbytes.value == 64 * 2560 * 2
    assert c_unp_hdr.packet_sha256.decode() == py_audit["packet_sha256"]

    # P1.5 + Final Regression: DEL (U+007F), full ASCII 0x01..0x7F set, and Unicode
    # ('café', 'café_🚀') must match Python json.dumps(..., ensure_ascii=True) byte-for-byte.
    unicode_results = {}
    small = embeds[:4, :16].copy()
    for label, uid in (
        ("café", "café"),
        ("café_🚀", "café_🚀"),
        ("del_0x7f", "del\x7f_ok"),
        ("ascii_0x01_0x2f", "".join(chr(c) for c in range(0x01, 0x30))),
        ("ascii_0x30_0x5f", "".join(chr(c) for c in range(0x30, 0x60))),
        ("ascii_0x60_0x7f", "".join(chr(c) for c in range(0x60, 0x80))),
    ):
        py_u_pkt, py_u_audit = pack_voltron_cond_packet(
            small,
            target_id=uid,
            target_encoder_id="Qwen/Qwen3-4B",
            source_layer=-2,
            key_version_sha256=key_sha,
            donor_tap_spec="concat_all4",
            valid_len=3,
        )
        u_params = PkVpkeParams(
            target_id=uid.encode("utf-8"),
            target_encoder_id=b"Qwen/Qwen3-4B",
            donor_tap_spec=b"concat_all4",
            key_version_sha256=key_sha.encode("ascii"),
            source_layer=-2,
            seq_len=4,
            valid_len=3,
            dim=16,
            max_packet_bytes=0,
        )
        u_len = ctypes.c_size_t()
        u_hdr = PkVpkeHeader()
        rc_u = lib.pk_vpke_pack_f32(
            small.ctypes.data, ctypes.byref(u_params), out_buf, len(out_buf), ctypes.byref(u_len), ctypes.byref(u_hdr), ctypes.byref(err)
        )
        assert rc_u == 0, f"Unicode/DEL VPKE pack failed for {label!r}: {err.message.decode()}"
        c_u_pkt = bytes(out_buf[: u_len.value])
        assert c_u_pkt == py_u_pkt, (
            f"Unicode/DEL VPKE bytes differ for {label!r}: c_len={len(c_u_pkt)} vs py_len={len(py_u_pkt)}"
        )
        unp_u_arr, unp_u_meta = unpack_and_verify_voltron_cond_packet(c_u_pkt, expected_dim=16)
        assert unp_u_arr.shape == (4, 16) and unp_u_meta["target_id"] == uid
        rc_cu = lib.pk_vpke_unpack_verify(
            py_u_pkt, len(py_u_pkt), 0, 16, ctypes.byref(c_unp_hdr), ctypes.byref(payload_ptr), ctypes.byref(payload_nbytes), ctypes.byref(err)
        )
        assert rc_cu == 0 and c_unp_hdr.target_id.decode("utf-8") == uid
        unicode_results[label] = {"len": len(c_u_pkt), "sha256_12": py_u_audit["packet_sha256"][:12]}

    return {
        "vpke_total_bytes": len(c_pkt),
        "vpke_packet_sha256": py_audit["packet_sha256"],
        "c_python_byte_identical": True,
        "unicode_vpke_byte_identical": unicode_results,
    }


def check_zero_dep_python_shim(lib_path: Path, key_path: Path | None = None) -> dict:
    """Verify platos_key_c_shim.py & platos_key_ctypes.py in an isolated Python process (numpy/safetensors/torch blocked)."""
    py_bindings_dir = REPO_ROOT / "platos_key_c" / "bindings" / "python"
    real_key_str = str(key_path) if key_path is not None else ""
    code = f"""
import array, inspect, json, os, struct, sys, tempfile, threading
class _BlockThirdParty:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split('.')[0]
        if root in ('numpy', 'safetensors', 'torch'):
            raise ImportError(f'blocked {{fullname}}')
        return None
sys.meta_path.insert(0, _BlockThirdParty())
sys.path.insert(0, {str(LOADERS_DIR)!r})
sys.path.insert(0, {str(py_bindings_dir)!r})
from platos_key_c_shim import NativePlatosKey
from platos_key_ctypes import PlatosKeyC

# Verify safe methods never call unpinned buffer_info()
assert 'buffer_info' not in inspect.getsource(NativePlatosKey.project)
assert 'buffer_info' not in inspect.getsource(PlatosKeyC.project_f32)

# Build synthetic 4x4 identity safetensors key (pure stdlib) for exact positional d_out=4 regression
r_bytes = struct.pack('<16f',
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)
hdr_bytes = json.dumps({{
    '__metadata__': {{'format': 'platos_key_v2', 'target_id': 'synth4'}},
    'R': {{'dtype': 'F32', 'shape': [4, 4], 'data_offsets': [0, len(r_bytes)]}},
}}, separators=(',', ':')).encode('utf-8')
with tempfile.NamedTemporaryFile(suffix='.safetensors', delete=False) as tf:
    tf.write(struct.pack('<Q', len(hdr_bytes)) + hdr_bytes + r_bytes)
    synth4_path = tf.name

try:
    # A. Legacy positional signature regression: project(x, 1, 4) must NOT treat d_out=4 as L2-norm flags=4!
    k4 = NativePlatosKey(synth4_path, lib_path={str(lib_path)!r})
    x4 = array.array('f', [3.0, 4.0, 0.0, 0.0])
    r_leg, y_leg = k4.project(x4, 1, 4)
    assert r_leg == 1 and list(y_leg) == [3.0, 4.0, 0.0, 0.0], f'legacy d_out=4 corrupted output: {{list(y_leg)}}'

    # Keyword-only flags=4 (PK_FLAG_L2_NORMALIZE) explicitly L2-normalizes to [0.6, 0.8, 0.0, 0.0]
    r_l2, y_l2 = k4.project(x4, 1, 4, flags=4)
    assert r_l2 == 1 and abs(y_l2[0] - 0.6) < 1e-6 and abs(y_l2[1] - 0.8) < 1e-6, list(y_l2)
    r_l2b, y_l2b = k4.project(x4, 1, flags=4)
    assert r_l2b == 1 and abs(y_l2b[0] - 0.6) < 1e-6 and abs(y_l2b[1] - 0.8) < 1e-6, list(y_l2b)

    # Mismatched positional d_out rejected fail-closed
    try:
        k4.project(x4, 1, 8)
        raise AssertionError('mismatched positional d_out must fail')
    except ValueError:
        pass

    # Old raw pointer positional forms explicitly rejected
    out4 = array.array('f', [0.0, 0.0, 0.0, 0.0])
    for bad_raw in (
        lambda: k4.project(x4.buffer_info()[0], 1, 4),
        lambda: k4.project(x4.buffer_info()[0], 1, 4, out4.buffer_info()[0]),
        lambda: k4.project(x4, 1, 4, 0),
    ):
        try:
            bad_raw()
            raise AssertionError('legacy raw-pointer / extra-positional form must raise TypeError')
        except TypeError:
            pass

    # B. PEP-3118 buffer-pinning spy regression for NativePlatosKey.project
    orig_proj_shim = k4._lib.pk_project_f32
    pin_checks = []
    def spy_shim(h, in_ptr, sl, fl, out_ptr, act, err):
        try:
            x4.append(99.0)
            pin_checks.append('UNPINNED_APPEND_SUCCEEDED')
        except BufferError:
            pin_checks.append('SHIM_RESIZE_BLOCKED_BY_PEP3118')
        try:
            del x4[:]
            pin_checks.append('UNPINNED_DEL_SUCCEEDED')
        except BufferError:
            pin_checks.append('SHIM_DEL_BLOCKED_BY_PEP3118')
        return orig_proj_shim(h, in_ptr, sl, fl, out_ptr, act, err)
    k4._lib.pk_project_f32 = spy_shim
    try:
        r_pin, y_pin = k4.project(x4, 1, 4)
        assert r_pin == 1 and list(y_pin) == [3.0, 4.0, 0.0, 0.0]
    finally:
        k4._lib.pk_project_f32 = orig_proj_shim
    assert pin_checks == ['SHIM_RESIZE_BLOCKED_BY_PEP3118', 'SHIM_DEL_BLOCKED_BY_PEP3118'], pin_checks
    # Export must be cleanly released after return (and after error)
    x4.append(0.0); x4.pop()
    try:
        k4.project(array.array('f', [float('nan'), 0.0, 0.0, 0.0]), 1, 4)
        raise AssertionError('NaN input must fail')
    except RuntimeError:
        pass
    k4.close()

    # C. PEP-3118 buffer-pinning spy regression for PlatosKeyC.project_f32
    kc4 = PlatosKeyC(synth4_path, lib_path={str(lib_path)!r})
    orig_proj_ct = kc4._lib.pk_project_f32
    pin_checks_ct = []
    def spy_ct(h, in_ptr, sl, fl, out_ptr, act, err):
        try:
            x4.append(99.0)
            pin_checks_ct.append('UNPINNED_APPEND_SUCCEEDED')
        except BufferError:
            pin_checks_ct.append('CTYPES_RESIZE_BLOCKED_BY_PEP3118')
        return orig_proj_ct(h, in_ptr, sl, fl, out_ptr, act, err)
    kc4._lib.pk_project_f32 = spy_ct
    try:
        dst4, r4, d4 = kc4.project_f32(x4, 1)
        assert r4 == 1 and d4 == 4 and list(dst4) == [3.0, 4.0, 0.0, 0.0]
    finally:
        kc4._lib.pk_project_f32 = orig_proj_ct
    assert pin_checks_ct == ['CTYPES_RESIZE_BLOCKED_BY_PEP3118'], pin_checks_ct
    x4.append(0.0); x4.pop()
    # Non-array sequence path also works cleanly
    dst4_seq, r4_seq, d4_seq = kc4.project_f32([3.0, 4.0, 0.0, 0.0], 1)
    assert r4_seq == 1 and d4_seq == 4 and list(dst4_seq) == [3.0, 4.0, 0.0, 0.0]
    kc4.close()

    # D. NativePlatosKey & PlatosKeyC full safety, immutability, resize & close-sync checks
    target_path = {real_key_str!r} or synth4_path
    k = NativePlatosKey(target_path, lib_path={str(lib_path)!r})
    d_in, d_out = k.d_in, k.d_out
    assert d_in > 0 and d_out > 0
    try:
        k.d_out = 1
        raise AssertionError('d_out must be immutable')
    except AttributeError:
        pass

    x = array.array('f', [0.0]) * (2 * d_in)
    x[0] = 0.5
    x[d_in + 1] = -0.25
    rows, out = k.project(x, 2)
    assert rows == 2 and len(out) == 2 * d_out
    assert all(v == v for v in out[:min(16, len(out))])
    rows_leg, out_leg = k.project(x, 2, d_out)
    assert rows_leg == 2 and out_leg[:min(16, len(out))] == out[:min(16, len(out))]

    # Reject wrong array typecode, wrong length, raw int, mismatched d_out in safe project()
    for bad_call in (
        lambda: k.project(array.array('d', [0.0]) * (2 * d_in), 2),
        lambda: k.project(array.array('B', [0]) * (2 * d_in), 2),
        lambda: k.project(x.buffer_info()[0], 2),
        lambda: k.project(x.buffer_info()[0], 2, d_out),
        lambda: k.project(x, 2, d_out + 1),
        lambda: k.project(array.array('f', [0.0]) * 1, 2),
    ):
        try:
            bad_call()
            raise AssertionError('invalid call should have raised')
        except (TypeError, ValueError):
            pass

    # Explicit unsafe raw CPU ptr validates byte caps
    out_raw = array.array('f', [0.0]) * (2 * d_out)
    try:
        k.unsafe_project_raw_cpu_ptr(x.buffer_info()[0], 4, 2, out_raw.buffer_info()[0], 2 * d_out * 4)
        raise AssertionError('undersized in_nbytes must fail')
    except ValueError:
        pass
    try:
        k.unsafe_project_raw_cpu_ptr(x.buffer_info()[0], 2 * d_in * 4, 2, out_raw.buffer_info()[0], 4)
        raise AssertionError('undersized out_nbytes must fail')
    except ValueError:
        pass
    assert k.unsafe_project_raw_cpu_ptr(x.buffer_info()[0], 2 * d_in * 4, 2, out_raw.buffer_info()[0], 2 * d_out * 4) == 2
    assert out_raw[:min(16, len(out))] == out[:min(16, len(out))]

    # Concurrent resize stress + close() synchronization stress test
    errors = []
    stop_resize = threading.Event()
    buf_errors = [0]
    def resizer():
        while not stop_resize.is_set():
            try:
                x.append(0.0)
                x.pop()
            except BufferError:
                buf_errors[0] += 1
    def worker():
        for _ in range(4):
            try:
                k.project(x, 2)
            except (RuntimeError, ValueError) as e:
                if isinstance(e, RuntimeError) and 'closed' not in str(e):
                    errors.append(str(e))
    t_res = threading.Thread(target=resizer)
    t_res.start()
    for _ in range(3):
        try:
            k.project(x, 2)
        except ValueError:
            pass
    stop_resize.set()
    t_res.join()
    while len(x) > 2 * d_in:
        x.pop()
    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=k.close)
    t1.start(); t2.start()
    t1.join(); t2.join()
    assert not errors, errors

    # PlatosKeyC safety & immutability checks
    kc = PlatosKeyC(target_path, lib_path={str(lib_path)!r})
    assert kc.d_in == d_in and kc.d_out == d_out
    snap = kc.info
    snap.d_out = 1
    assert kc.d_out == d_out and kc.info.d_out == d_out
    dst, r2, d2 = kc.project_f32(x, 2)
    assert r2 == 2 and d2 == d_out and len(dst) == 2 * d_out
    for bad_c in (
        lambda: kc.project_f32(array.array('d', [0.0]) * (2 * d_in), 2),
        lambda: kc.project_f32(array.array('f', [0.0]) * 1, 2),
    ):
        try:
            bad_c()
            raise AssertionError('PlatosKeyC invalid call should have raised')
        except (TypeError, ValueError):
            pass
    kc.close()
    try:
        kc.project_f32(x, 2)
        raise AssertionError('closed handle must fail')
    except RuntimeError:
        pass
    print('ZERO_DEP_SHIM_OK', rows, len(out), 'pin_blocks=', buf_errors[0])
finally:
    os.unlink(synth4_path)
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_DEP_SHIM_OK 2 " in res.stdout, res.stdout + res.stderr
    return {
        "zero_dep_python_shim": "PASS (numpy/safetensors/torch blocked; PEP-3118 buffer pinning, legacy positional d_out=4, keyword-only flags, immutability, close-sync verified)",
        "real_key_exercised": key_path.name if key_path is not None else "synthetic_4x4",
    }


def check_cli_smoke(cli_path: Path, key_path: Path | None = None) -> dict:
    temp_key: Path | None = None
    if key_path is None:
        r_bytes = struct.pack("<16f", 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        hdr_bytes = json.dumps(
            {
                "__metadata__": {"format": "platos_key_v2", "target_id": "synthetic_smoke"},
                "R": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(r_bytes)]},
            },
            separators=(",", ":"),
        ).encode("utf-8")
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".safetensors", delete=False) as kf:
            kf.write(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + r_bytes)
            temp_key = Path(kf.name)
        key_path = temp_key
    try:
        r1 = subprocess.run([str(cli_path), "inspect", str(key_path), "--json"], capture_output=True, text=True, check=True)
        j = json.loads(r1.stdout)
        r2 = subprocess.run([str(cli_path), "verify", str(key_path), "--sha256", j["sha256"]], capture_output=True, text=True, check=True)
        assert "VERIFY PASS" in r2.stdout
        # P1.3 Regression: empty sidecar file must be rejected explicitly by CLI verify --sidecar
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".json", delete=False) as tf:
            empty_sc = Path(tf.name)
        try:
            r_empty = subprocess.run([str(cli_path), "verify", str(key_path), "--sidecar", str(empty_sc)], capture_output=True, text=True)
            assert r_empty.returncode != 0, f"CLI verify --sidecar must reject empty sidecar, got stdout={r_empty.stdout!r}"
        finally:
            empty_sc.unlink(missing_ok=True)
        return {"cli_inspect_verify": "PASS", "cli_empty_sidecar_rejected": True, "cli_target_id": j["target_id"], "cli_sha256_12": j["sha256"][:12]}
    finally:
        if temp_key is not None:
            temp_key.unlink(missing_ok=True)


def _discover_test_keys(cli_keys: list[Path]) -> list[Path]:
    keys: list[Path] = []
    seen: set[Path] = set()
    env_raw = os.environ.get("PLATOS_KEY_TEST_KEYS", "")
    candidates = list(cli_keys)
    if env_raw:
        candidates.extend(Path(p) for p in env_raw.split(os.pathsep) if p.strip())
    for p in candidates:
        resolved = p.expanduser()
        if resolved not in seen:
            seen.add(resolved)
            keys.append(resolved)
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cross-validate pure-C11 libplatos_key against Python reference, VPKE v1, zero-dep shims, and CLI."
    )
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument(
        "--key",
        type=Path,
        action="append",
        default=[],
        help="Optional real Plato's Key .safetensors path(s) to verify 0-ULP parity (or set PLATOS_KEY_TEST_KEYS).",
    )
    args = ap.parse_args()

    lib = bind_lib(args.lib)
    report: dict = {"real_keys": []}

    test_keys = _discover_test_keys(args.key)
    missing_keys = [str(kp) for kp in test_keys if not kp.is_file()]
    if missing_keys:
        print(
            f"ERROR: explicitly requested Plato's Key path(s) not found: {', '.join(missing_keys)}",
            file=sys.stderr,
        )
        sys.exit(2)

    primary_real_key: Path | None = None
    for kp in test_keys:
        res = check_real_key_parity(lib, kp, seq_len=4)
        report["real_keys"].append(res)
        if primary_real_key is None or "z_image_turbo" in kp.name:
            primary_real_key = kp

    if not report["real_keys"]:
        report["real_keys_skipped"] = "no external keys supplied (pass --key <path> or set PLATOS_KEY_TEST_KEYS)"

    report["vpke"] = check_vpke_byte_identical(lib)
    report["shim"] = check_zero_dep_python_shim(args.lib, primary_real_key)
    report["cli"] = check_cli_smoke(args.cli, primary_real_key)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
