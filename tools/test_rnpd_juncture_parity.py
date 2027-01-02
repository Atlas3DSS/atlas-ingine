# SPDX-License-Identifier: Apache-2.0
"""CPU-only C99/C11/C++20, ctypes wire-parity, and Draft 2020-12 schema test for atlas_rnpd_juncture/v1."""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
INC_DIR = REPO_ROOT / "native" / "include"
HEADER_RNPD = INC_DIR / "ingine" / "atlas_rnpd_juncture.h"
HEADER_BRINE = INC_DIR / "ingine" / "atlas_lfg_brine_seam.h"
SCHEMA_RNPD = REPO_ROOT / "schemas" / "rnpd-juncture.schema.json"

FRAME_FMT = "<IHBBBBBBIIIIIIIffffQ"
DESC_FMT = "<IHBBBBBBIIIIIHHffffIQ"

IMMUTABLE_PRIOR_SCHEMAS = {
    "schemas/belief-isa.schema.json": "2c45f0da3674",
    "schemas/flat-proj-gate.schema.json": "7b356ec6c865",
    "schemas/lfg-brine-seam.schema.json": "4a747423f13b",
    "schemas/persona-spec.schema.json": "6b1c89fb843c",
    "schemas/phase1-alpha-layer-gate.schema.json": "d6b17d863201",
    "schemas/platonic-catalog.schema.json": "225a0f5241f6",
    "schemas/platonic-controls.schema.json": "fdc004d31719",
    "schemas/residual-lattice-gate.schema.json": "7fb3402571cc",
    "schemas/robot-glass-gate.schema.json": "9b8f42865ca5",
    "schemas/sheet-deck.schema.json": "e769fbbf4e72",
    "schemas/visual-diphthongs.schema.json": "8cd2f01dceef",
}

EXPECTED_HEADER_SHA12 = "8072a6958769"
EXPECTED_SCHEMA_SHA12 = "eb9540b26628"


class CAtlasRnpdM92Decision(ctypes.Structure):
    _fields_ = [
        ("m92_mode", ctypes.c_uint8),
        ("in_m08_bubble", ctypes.c_uint8),
        ("allow_base_commit", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("next_state_epoch_id", ctypes.c_uint32),
    ]


def sha256_prefix12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def test_immutable_hashes() -> None:
    if sha256_prefix12(HEADER_RNPD) != EXPECTED_HEADER_SHA12:
        raise AssertionError(sha256_prefix12(HEADER_RNPD))
    if sha256_prefix12(SCHEMA_RNPD) != EXPECTED_SCHEMA_SHA12:
        raise AssertionError(sha256_prefix12(SCHEMA_RNPD))
    for rel, expected in IMMUTABLE_PRIOR_SCHEMAS.items():
        got = sha256_prefix12(REPO_ROOT / rel)
        if got != expected:
            raise AssertionError(f"Immutable schema drifted: {rel} got={got} expected={expected}")


def test_c99_c11_cpp20_compile_both_orders(tmp: Path) -> None:
    src_a = tmp / "order_a.c"
    src_b = tmp / "order_b.c"
    body = """
#include "{h1}"
#include "{h2}"
int main(void) {{
    AtlasLfgBrineFrame bf = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_4B);
    bf.active_port_flags |= ATLAS_PORT_RNPD_ENGINE | ATLAS_PORT_PERSONA_CUBOIDS | ATLAS_PORT_BOTANICA_CUBOIDS;
    return ((sizeof(AtlasLfgBrineFrame) == 64u) &&
            (sizeof(AtlasRnpdJunctureFrame) == 64u) &&
            (sizeof(AtlasRnpdCuboidDesc) == 64u) &&
            ((bf.active_port_flags & (7u << 9)) == (7u << 9))) ? 0 : 1;
}}
"""
    src_a.write_text(
        body.format(h1="ingine/atlas_lfg_brine_seam.h", h2="ingine/atlas_rnpd_juncture.h"),
        encoding="utf-8",
    )
    src_b.write_text(
        body.format(h1="ingine/atlas_rnpd_juncture.h", h2="ingine/atlas_lfg_brine_seam.h"),
        encoding="utf-8",
    )
    compilers = [
        (["gcc", "-std=c99", "-pedantic"], src_a),
        (["gcc", "-std=c99", "-pedantic"], src_b),
        (["gcc", "-std=c11"], src_a),
        (["gcc", "-std=c11"], src_b),
        (["g++", "-std=c++20", "-x", "c++"], src_a),
        (["g++", "-std=c++20", "-x", "c++"], src_b),
    ]
    for idx, (cmd, src) in enumerate(compilers):
        out = tmp / f"bin_{idx}"
        subprocess.run(
            [*cmd, "-O3", "-Wall", "-Wextra", "-Werror", f"-I{INC_DIR}", str(src), "-lm", "-o", str(out)],
            check=True,
        )
        subprocess.run([str(out)], check=True)


def build_ctypes_lib(tmp: Path) -> ctypes.CDLL:
    shim = tmp / "rnpd_shim.c"
    so = tmp / "librnpd_shim.so"
    shim.write_text(
        """
#include "ingine/atlas_lfg_brine_seam.h"
#include "ingine/atlas_rnpd_juncture.h"

int shim_validate_frame_wire(const uint8_t in[64]) {
    AtlasRnpdJunctureFrame f;
    atlas_rnpd_frame_from_le64(in, &f);
    return atlas_rnpd_validate_frame(&f);
}

int shim_validate_desc_wire(const uint8_t in[64], uint64_t* req_out) {
    AtlasRnpdCuboidDesc d;
    atlas_rnpd_desc_from_le64(in, &d);
    return atlas_rnpd_validate_desc(&d, req_out);
}

int shim_validate_pair_wire(const uint8_t fin[64], const uint8_t din[64],
                            uint64_t buffer_scalars, int has_sidecar) {
    AtlasRnpdJunctureFrame f;
    AtlasRnpdCuboidDesc d;
    atlas_rnpd_frame_from_le64(fin, &f);
    atlas_rnpd_desc_from_le64(din, &d);
    return atlas_rnpd_validate_pair(&f, &d, buffer_scalars, has_sidecar);
}

void shim_roundtrip_frame(const uint8_t in[64], uint8_t out[64]) {
    AtlasRnpdJunctureFrame f;
    atlas_rnpd_frame_from_le64(in, &f);
    atlas_rnpd_frame_to_le64(&f, out);
}

void shim_roundtrip_desc(const uint8_t in[64], uint8_t out[64]) {
    AtlasRnpdCuboidDesc d;
    atlas_rnpd_desc_from_le64(in, &d);
    atlas_rnpd_desc_to_le64(&d, out);
}

AtlasRnpdM92Decision shim_m92(uint8_t env_ok, uint8_t toggle, uint8_t absent, uint8_t m08,
                              uint8_t nogood, uint8_t prev_bub, uint32_t prev_ep,
                              uint8_t ep_match, uint8_t le4b, uint8_t cec) {
    return atlas_rnpd_apply_m92_policy(env_ok, toggle, absent, m08, nogood, prev_bub,
                                       prev_ep, ep_match, le4b, cec);
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            f"-I{INC_DIR}", str(shim), "-lm", "-o", str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.shim_validate_frame_wire.argtypes = [ctypes.c_char_p]
    lib.shim_validate_frame_wire.restype = ctypes.c_int
    lib.shim_validate_desc_wire.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.shim_validate_desc_wire.restype = ctypes.c_int
    lib.shim_validate_pair_wire.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.shim_validate_pair_wire.restype = ctypes.c_int
    lib.shim_roundtrip_frame.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.shim_roundtrip_desc.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.shim_m92.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
    ]
    lib.shim_m92.restype = CAtlasRnpdM92Decision
    return lib


def pack_frame(
    *,
    toggle: int = 0,
    m92: int = 0,
    domain: int = 0,
    sampler: int = 0,
    cert: int = 0,
    flags: int = 0,
    epoch: int = 0,
    step_i: int = 0,
    step_n: int = 1,
    dim: int = 31,
    rank: int = 6,
    bounces: int = 0,
    rejects: int = 0,
    drift: float = 0.0,
    viol: float = 0.0,
    lt: float = 0.0,
    off_diff: float = 0.0,
    seam: int = 0,
) -> bytes:
    raw = struct.pack(
        FRAME_FMT,
        0x31504E52, 1, toggle, m92, domain, sampler, cert, flags,
        epoch, step_i, step_n, dim, rank, bounces, rejects,
        drift, viol, lt, off_diff, seam,
    )
    if len(raw) != 64:
        raise AssertionError
    return raw


def pack_desc(
    *,
    domain: int = 0,
    dtype: int = 1,
    cov: int = 0,
    bflags: int = 0,
    ndim: int = 2,
    res: int = 0,
    cell: int = 0,
    n_elem: int = 2,
    dim: int = 31,
    rank: int = 6,
    stride: int = 0,
    bands: int = 0,
    n_barriers: int = 0,
    wl_lo: float = 0.0,
    wl_hi: float = 0.0,
    p_lo: float = 0.0,
    p_hi: float = 1.0,
    vflags: int = 0,
    seam: int = 0,
) -> bytes:
    raw = struct.pack(
        DESC_FMT,
        0x31424352, 1, domain, dtype, cov, bflags, ndim, res,
        cell, n_elem, dim, rank, stride, bands, n_barriers,
        wl_lo, wl_hi, p_lo, p_hi, vflags, seam,
    )
    if len(raw) != 64:
        raise AssertionError
    return raw


def py_m92_ref(
    env_ok: int, toggle: int, absent: int, m08: int, nogood: int,
    prev_bub: int, prev_ep: int, ep_match: int, le4b: int, cec: int,
) -> tuple[int, int, int, int]:
    if not env_ok:
        return (1, int(bool(prev_bub)), 0, prev_ep)
    if (not toggle) or absent:
        return (0, int(bool(prev_bub)), 0, prev_ep)
    if m08:
        next_ep = prev_ep if prev_bub else (1 if prev_ep == 0xFFFFFFFF else prev_ep + 1)
        return (3, 1, 0, next_ep)
    if nogood:
        return (1, int(bool(prev_bub)), 0, prev_ep)
    commit = 1 if ((not prev_bub) and ep_match and le4b and cec) else 0
    return (2, int(bool(prev_bub)), commit, prev_ep)


def test_ctypes_wire_and_m92_parity(lib: ctypes.CDLL) -> None:
    # H1: 0, 61, 62 scalars -> -206, -206, 0 with has_sidecar=0
    f_off = pack_frame(toggle=0, m92=0, domain=0, dim=31, rank=6)
    d_off = pack_desc(domain=0, dtype=1, cov=0, n_elem=2, dim=31, rank=6)
    if lib.shim_validate_pair_wire(f_off, d_off, 0, 0) != -206:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_off, d_off, 61, 0) != -206:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_off, d_off, 62, 0) != 0:
        raise AssertionError

    # H2: Persona f32[N,24] bit 1 enforcement
    f_p = pack_frame(toggle=0, m92=0, domain=1, dim=24, rank=0)
    d_p_bad = pack_desc(domain=1, dtype=0, cov=0, n_elem=4, dim=24, rank=0, vflags=0)
    d_p_ok = pack_desc(domain=1, dtype=0, cov=0, n_elem=4, dim=24, rank=0, vflags=(1 << 1))
    req = ctypes.c_uint64(0)
    if lib.shim_validate_desc_wire(d_p_bad, ctypes.byref(req)) != -22:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_p, d_p_bad, 96, 1) != -122:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_p, d_p_ok, 96, 0) != -205:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_p, d_p_ok, 96, 1) != 0:
        raise AssertionError

    # H3: BOTH without bubble (-18), active ISOTROPIC_OFF (-207), active barrier mismatch (-208)
    if lib.shim_validate_frame_wire(pack_frame(toggle=1, m92=3, flags=0)) != -18:
        raise AssertionError
    if lib.shim_validate_frame_wire(pack_frame(toggle=1, m92=3, flags=1)) != 0:
        raise AssertionError
    f_on = pack_frame(toggle=1, m92=2, flags=0, domain=0, dim=31, rank=6)
    if not (lib.shim_validate_pair_wire(
        f_on, pack_desc(domain=0, dtype=1, cov=0, bflags=1, n_barriers=1, n_elem=2, dim=31, rank=6), 62, 0
    ) == -207):
        raise AssertionError
    if not (lib.shim_validate_pair_wire(
        f_on, pack_desc(domain=0, dtype=1, cov=1, bflags=1, n_barriers=0, n_elem=2, dim=31, rank=6), 62, 0
    ) == -208):
        raise AssertionError
    if not (lib.shim_validate_pair_wire(
        f_on, pack_desc(domain=0, dtype=1, cov=1, bflags=1, n_barriers=1, n_elem=2, dim=31, rank=6), 62, 0
    ) == 0):
        raise AssertionError

    # Bit-exact LE64 roundtrip through C11 structs
    f_leaf = pack_frame(
        toggle=1, m92=2, domain=3, sampler=2, flags=(1 << 1) | (1 << 2) | (1 << 5),
        epoch=9, step_i=4, step_n=8, dim=45, rank=18, bounces=7, rejects=0,
        drift=1.5e-14, viol=0.0, lt=0.25, off_diff=0.0, seam=0xDEADBEEFCAFEBABE,
    )
    d_leaf = pack_desc(
        domain=3, dtype=1, cov=1, bflags=(1 << 3), ndim=3, cell=17, n_elem=10, dim=45, rank=18,
        bands=15, n_barriers=1, wl_lo=400.0, wl_hi=2400.0, p_lo=0.0, p_hi=1.0,
        vflags=(1 << 2) | (1 << 3), seam=0xDEADBEEFCAFEBABE,
    )
    out_f = ctypes.create_string_buffer(64)
    out_d = ctypes.create_string_buffer(64)
    lib.shim_roundtrip_frame(f_leaf, out_f)
    lib.shim_roundtrip_desc(d_leaf, out_d)
    if out_f.raw != f_leaf:
        raise AssertionError
    if out_d.raw != d_leaf:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_leaf, d_leaf, 450, 0) != -205:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_leaf, d_leaf, 449, 1) != -206:
        raise AssertionError
    if lib.shim_validate_pair_wire(f_leaf, d_leaf, 450, 1) != 0:
        raise AssertionError

    # H4: BOTANICA_LEAF B=0, ndim=2, D!=3*B (B=14 w/ D=45, B=15 w/ D=3) -> desc -23 / pair -123
    for d_bad in (
        pack_desc(
            domain=3, dtype=1, cov=1, bflags=(1 << 3), ndim=3, n_elem=10, dim=45, rank=18,
            bands=0, n_barriers=1, wl_lo=0.0, wl_hi=0.0, vflags=(1 << 2) | (1 << 3), seam=0xDEADBEEFCAFEBABE,
        ),
        pack_desc(
            domain=3, dtype=1, cov=1, bflags=(1 << 3), ndim=2, n_elem=10, dim=45, rank=18,
            bands=15, n_barriers=1, wl_lo=400.0, wl_hi=2400.0, vflags=(1 << 2) | (1 << 3), seam=0xDEADBEEFCAFEBABE,
        ),
        pack_desc(
            domain=3, dtype=1, cov=1, bflags=(1 << 3), ndim=3, n_elem=10, dim=45, rank=18,
            bands=14, n_barriers=1, wl_lo=400.0, wl_hi=2400.0, vflags=(1 << 2) | (1 << 3), seam=0xDEADBEEFCAFEBABE,
        ),
    ):
        if lib.shim_validate_desc_wire(d_bad, ctypes.byref(req)) != -23:
            raise AssertionError
        if lib.shim_validate_pair_wire(f_leaf, d_bad, 450, 1) != -123:
            raise AssertionError
    d_bad_d3 = pack_desc(
        domain=3, dtype=1, cov=1, bflags=(1 << 3), ndim=3, n_elem=10, dim=3, rank=1,
        bands=15, n_barriers=1, wl_lo=400.0, wl_hi=2400.0, vflags=(1 << 2) | (1 << 3),
    )
    if lib.shim_validate_desc_wire(d_bad_d3, ctypes.byref(req)) != -23:
        raise AssertionError

    # Exhaustive 512/512 M92 parity vs Python reference oracle
    for mask in range(512):
        args = [(mask >> b) & 1 for b in range(9)]
        prev_ep = 0xFFFFFFFF if mask == 511 else (10 + mask)
        got = lib.shim_m92(
            args[0], args[1], args[2], args[3], args[4], args[5], prev_ep, args[6], args[7], args[8]
        )
        exp = py_m92_ref(
            args[0], args[1], args[2], args[3], args[4], args[5], prev_ep, args[6], args[7], args[8]
        )
        if (got.m92_mode, got.in_m08_bubble, got.allow_base_commit, got.next_state_epoch_id) != exp:
            raise AssertionError


def test_draft_2020_12_schema() -> None:
    import jsonschema

    schema = json.loads(SCHEMA_RNPD.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    val = jsonschema.Draft202012Validator(schema)

    base = {
        "schema_version": "atlas_rnpd_juncture/v1",
        "certifies_zero_unknowns": False,
        "external_api_calls": 0,
        "zero_pickle": True,
        "toggle_enable": False,
        "abi_sizes": {"frame_bytes": 64, "cuboid_desc_bytes": 64},
        "m92_mode": "NEITHER",
        "domain_id": "PERSONA_SKIN",
        "sampler_mode": "ONE_STEP",
        "in_m08_bubble": False,
        "allow_base_commit": False,
        "state_epoch_id": 0,
        "step_index": 0,
        "step_total": 1,
        "state_dim": 31,
        "range_rank": 6,
        "null_dim": 25,
        "bounce_count": 0,
        "brine_reject_count": 0,
        "max_range_drift": 0.0,
        "max_barrier_violation": 0.0,
        "local_time_l2": 0.0,
        "toggle_off_max_diff": 0.0,
        "seam_break_mask_hex": "0000000000000000",
    }
    if list(val.iter_errors(base)) != []:
        raise AssertionError

    # Valid active GREEDY_ONLY commit & BOTH bubble
    greedy = dict(base, toggle_enable=True, m92_mode="GREEDY_ONLY", allow_base_commit=True, domain_id="BOTANICA_LEAF", state_dim=45, range_rank=18, null_dim=27)
    both_ok = dict(base, toggle_enable=True, m92_mode="BOTH", in_m08_bubble=True)
    if list(val.iter_errors(greedy)) != []:
        raise AssertionError
    if list(val.iter_errors(both_ok)) != []:
        raise AssertionError

    # Must fail: BOTH without in_m08_bubble, OFF with nonzero diff, commit inside bubble, extra prop, certifies=True
    for bad in (
        dict(base, toggle_enable=True, m92_mode="BOTH", in_m08_bubble=False),
        dict(base, toggle_enable=False, toggle_off_max_diff=1e-6),
        dict(base, toggle_enable=True, m92_mode="GREEDY_ONLY", in_m08_bubble=True, allow_base_commit=True),
        dict(base, certifies_zero_unknowns=True),
        dict(base, unexpected_extra_key=1),
    ):
        if not (list(val.iter_errors(bad))):
            raise AssertionError(f"Expected schema error for {bad}")


def main() -> int:
    test_immutable_hashes()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_c99_c11_cpp20_compile_both_orders(tmp)
        lib = build_ctypes_lib(tmp)
        test_ctypes_wire_and_m92_parity(lib)
    test_draft_2020_12_schema()
    print(
        "test_rnpd_juncture_parity: PASS "
        "(11/11 prior schemas intact, 6 C99/C11/C++20 builds, LE64 ctypes, H1-H4, 512/512 M92, Draft 2020-12 schema)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
