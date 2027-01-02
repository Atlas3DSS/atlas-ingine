# SPDX-License-Identifier: Apache-2.0
"""CPU-only C++20 ctypes vs Python/NumPy (+ optional PyTorch) parity and Draft 2020-12 schema check
for atlas_polyphase_collar/v1 (arXiv:2612.39608)."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import jsonschema
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
INC_DIR = REPO_ROOT / "native" / "include"
CPP_SRC = REPO_ROOT / "native" / "src" / "core" / "polyphase_collar.cpp"
SCHEMA_PATH = REPO_ROOT / "schemas" / "polyphase-collar.schema.json"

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


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def np_rms(x: np.ndarray, eps: float = 1e-6) -> float:
    return float(math.sqrt(float(np.mean(x.astype(np.float64) ** 2)) + eps))


def np_rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x.astype(np.float32) / np.float32(np_rms(x, eps))).astype(np.float32)


def np_log_softmax(logits: np.ndarray) -> np.ndarray:
    lf = logits.astype(np.float64)
    m = np.max(lf)
    lse = m + np.log(np.sum(np.exp(lf - m)))
    return (lf - lse).astype(np.float32)


def np_logsumexp_mix(lps: list[np.ndarray]) -> np.ndarray:
    arr = np.stack([x.astype(np.float64) for x in lps], axis=0)
    m = np.max(arr, axis=0)
    return (m + np.log(np.sum(np.exp(arr - m), axis=0)) - math.log(len(lps))).astype(np.float32)


def build_cpp_parity_so(tmp: Path) -> ctypes.CDLL:
    shim = tmp / "polyphase_shim.cpp"
    so = tmp / "libpolyphase_shim.so"
    shim.write_text(
        """
#include "ingine/atlas_polyphase_collar.h"
#include <cmath>
#include <cstring>
#include <vector>

extern "C" int run_parallel_linear_shim(
    int d_model, int vocab, int k_phases, int toggle_on, int apply_gate, int hard_skip,
    float res_scale, float gate_c, float phi0,
    const float* h_base, const float* phase_a, const float* phase_b, const float* gate_w,
    const float* block_w,   // [d_model * d_model] row-major, delta = tanh(W * h_in)
    const float* decode_w,  // [vocab * d_model] row-major, logits = W_dec * h
    float* out_lp0, float* out_lp2, float* out_lpK, float* out_lpl,
    float* out_gate_prob, int* out_blocks_exec, int* out_decodes_exec, int* out_gate_skipped) {
  using namespace ingine::phase1;
  PolyphaseCollarConfig cfg;
  cfg.enabled = (toggle_on != 0);
  cfg.mode = PolyphaseMode::ParallelMixture;
  cfg.d_model = d_model;
  cfg.k_phases = k_phases;
  cfg.phi0_rad = phi0;
  cfg.apply_gate_to_state = (apply_gate != 0);
  cfg.hard_eval_skip = (hard_skip != 0);
  cfg.compute_logit_avg_control = true;

  PolyphaseCollarHead head(cfg);
  head.set_phase_basis(std::span<const float>(phase_a, d_model),
                       std::span<const float>(phase_b, d_model));
  head.set_res_scale(res_scale);
  head.set_gate_params(std::span<const float>(gate_w, d_model), gate_c);

  auto block_fn = [&](std::span<const float> h_in, int) {
    std::vector<float> delta(static_cast<std::size_t>(d_model), 0.0f);
    for (int i = 0; i < d_model; ++i) {
      double acc = 0.0;
      for (int j = 0; j < d_model; ++j) acc += static_cast<double>(block_w[i * d_model + j]) * h_in[j];
      delta[static_cast<std::size_t>(i)] = static_cast<float>(std::tanh(acc));
    }
    return delta;
  };
  auto decode_fn = [&](std::span<const float> h_st) {
    std::vector<float> logits(static_cast<std::size_t>(vocab), 0.0f);
    for (int v = 0; v < vocab; ++v) {
      double acc = 0.0;
      for (int j = 0; j < d_model; ++j) acc += static_cast<double>(decode_w[v * d_model + j]) * h_st[j];
      logits[static_cast<std::size_t>(v)] = static_cast<float>(acc);
    }
    return logits;
  };

  auto out = head.forward_parallel(std::span<const float>(h_base, d_model), block_fn, decode_fn);
  std::memcpy(out_lp0, out.log_p0.data(), static_cast<std::size_t>(vocab) * sizeof(float));
  std::memcpy(out_lp2, out.log_p2.data(), static_cast<std::size_t>(vocab) * sizeof(float));
  std::memcpy(out_lpK, out.log_pK.data(), static_cast<std::size_t>(vocab) * sizeof(float));
  std::memcpy(out_lpl, out.log_p_logit_avg.data(), static_cast<std::size_t>(vocab) * sizeof(float));
  *out_gate_prob = out.gate_prob;
  *out_blocks_exec = out.phase_blocks_executed;
  *out_decodes_exec = out.decode_calls_executed;
  *out_gate_skipped = out.gate_skipped ? 1 : 0;
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            f"-I{INC_DIR}", str(CPP_SRC), str(shim), "-lm", "-o", str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.run_parallel_linear_shim.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        fp, fp, fp, fp, fp, fp, fp, fp, fp, fp, fp, ip, ip, ip,
    ]
    lib.run_parallel_linear_shim.restype = ctypes.c_int
    return lib


def test_cpp_vs_reference_parity(lib: ctypes.CDLL) -> None:
    rng = np.random.default_rng(261239608)
    D, V, K = 32, 48, 4
    h_base = rng.normal(0.0, 1.0, size=(D,)).astype(np.float32)
    phase_a = rng.normal(0.0, 0.08, size=(D,)).astype(np.float32)
    phase_b = rng.normal(0.0, 0.08, size=(D,)).astype(np.float32)
    gate_w = rng.normal(0.0, 0.4, size=(D,)).astype(np.float32)
    block_w = rng.normal(0.0, 0.2, size=(D, D)).astype(np.float32)
    decode_w = rng.normal(0.0, 0.3, size=(V, D)).astype(np.float32)
    res_scale = 0.25
    gate_c = 0.35
    phi0 = 0.0

    # Independent NumPy reference matching kernals/scripts/polyphase_head.py Eq. 3-5 + Eq. 11
    rms_h = np_rms(h_base)
    g_ref = 1.0 / (1.0 + math.exp(-(float(np.dot(h_base / rms_h, gate_w)) + gate_c)))
    lp0_ref = np_log_softmax(decode_w @ h_base)
    lps = []
    logits_sum = np.zeros((V,), dtype=np.float64)
    for k in range(K):
        ang = phi0 + 2.0 * math.pi * k / K
        d_k = (rms_h * (math.cos(ang) * phase_a + math.sin(ang) * phase_b)).astype(np.float32)
        h_in = np_rms_norm(h_base + d_k)
        delta = np.tanh((block_w.astype(np.float64) @ h_in.astype(np.float64))).astype(np.float32)
        h_raw = np_rms_norm(h_base + np.float32(res_scale) * delta)
        h_k = (h_base + np.float32(g_ref) * (h_raw - h_base)).astype(np.float32)
        lg = (decode_w.astype(np.float64) @ h_k.astype(np.float64)).astype(np.float32)
        lps.append(np_log_softmax(lg))
        logits_sum += lg.astype(np.float64)
    lpK_ref = np_logsumexp_mix(lps)
    lp2_ref = np_logsumexp_mix([lps[0], lps[K // 2]])
    lpl_ref = np_log_softmax((logits_sum / K).astype(np.float32))

    # Run C++20 shim (toggle ON, soft gate)
    out_lp0 = np.zeros((V,), dtype=np.float32)
    out_lp2 = np.zeros((V,), dtype=np.float32)
    out_lpK = np.zeros((V,), dtype=np.float32)
    out_lpl = np.zeros((V,), dtype=np.float32)
    g_out = ctypes.c_float(0.0)
    blks = ctypes.c_int(0)
    decs = ctypes.c_int(0)
    skipped = ctypes.c_int(0)

    def ptr(a: np.ndarray):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    rc = lib.run_parallel_linear_shim(
        D, V, K, 1, 1, 0, res_scale, gate_c, phi0,
        ptr(h_base), ptr(phase_a), ptr(phase_b), ptr(gate_w), ptr(block_w), ptr(decode_w),
        ptr(out_lp0), ptr(out_lp2), ptr(out_lpK), ptr(out_lpl),
        ctypes.byref(g_out), ctypes.byref(blks), ctypes.byref(decs), ctypes.byref(skipped),
    )
    if rc != 0:
        raise AssertionError
    if not (blks.value == K and decs.value == K + 1 and skipped.value == 0):
        raise AssertionError
    if not (abs(g_out.value - g_ref) < 1e-5):
        raise AssertionError
    if not (float(np.max(np.abs(out_lp0 - lp0_ref))) < 1e-5):
        raise AssertionError
    if not (float(np.max(np.abs(out_lp2 - lp2_ref))) < 1e-5):
        raise AssertionError
    if not (float(np.max(np.abs(out_lpK - lpK_ref))) < 1e-5):
        raise AssertionError
    if not (float(np.max(np.abs(out_lpl - lpl_ref))) < 1e-5):
        raise AssertionError

    # Run C++20 shim (Toggle-OFF == 0.0)
    rc_off = lib.run_parallel_linear_shim(
        D, V, K, 0, 1, 0, res_scale, gate_c, phi0,
        ptr(h_base), ptr(phase_a), ptr(phase_b), ptr(gate_w), ptr(block_w), ptr(decode_w),
        ptr(out_lp0), ptr(out_lp2), ptr(out_lpK), ptr(out_lpl),
        ctypes.byref(g_out), ctypes.byref(blks), ctypes.byref(decs), ctypes.byref(skipped),
    )
    if rc_off != 0:
        raise AssertionError
    if not (blks.value == 0 and decs.value == 1 and g_out.value == 0.0):
        raise AssertionError
    if not (np.array_equal(out_lp0, out_lpK)):
        raise AssertionError


def test_schema_and_prior_schemas(receipt_path: Path | None) -> None:
    for rel, expected in IMMUTABLE_PRIOR_SCHEMAS.items():
        got = sha12(REPO_ROOT / rel)
        if got != expected:
            raise AssertionError(f"Prior schema mutated: {rel} got={got} expected={expected}")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    val = jsonschema.Draft202012Validator(schema)

    base = {
        "schema_version": "atlas_polyphase_collar/v1",
        "certifies_zero_unknowns": False,
        "external_api_calls": 0,
        "zero_pickle": True,
        "toggle_enable": False,
        "effective_mode": "OFF",
        "mixture_domain": "probability_space_logsumexp",
        "kv_write_required": True,
        "d_model": 2304,
        "k_phases": 4,
        "param_count": 6914,
        "gate_prob": 0.0,
        "gate_skipped": False,
        "phase_blocks_executed": 0,
        "decode_calls_executed": 1,
        "toggle_off_max_abs_diff": 0.0,
    }
    if list(val.iter_errors(base)) != []:
        raise AssertionError
    active = dict(base, toggle_enable=True, effective_mode="SEQUENTIAL_LIMIT_CYCLE", k_phases=3, gate_prob=0.82, phase_blocks_executed=3, decode_calls_executed=3)
    if list(val.iter_errors(active)) != []:
        raise AssertionError

    for bad in (
        dict(base, effective_mode="PARALLEL_MIXTURE"),
        dict(base, phase_blocks_executed=4),
        dict(base, toggle_off_max_abs_diff=1e-6),
        dict(base, mixture_domain="logit_average"),
        dict(base, certifies_zero_unknowns=True),
        dict(base, kv_write_required=False),
        dict(base, unexpected_extra=1),
    ):
        if not (list(val.iter_errors(bad))):
            raise AssertionError(f"Expected schema rejection for {bad}")

    if receipt_path is not None:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        errs = list(val.iter_errors(doc))
        if errs:
            raise AssertionError(f"Receipt failed schema validation: {errs}")


def main(argv: list[str]) -> int:
    with tempfile.TemporaryDirectory() as td:
        lib = build_cpp_parity_so(Path(td))
        test_cpp_vs_reference_parity(lib)
    receipt = Path(argv[1]) if len(argv) >= 2 else None
    test_schema_and_prior_schemas(receipt)
    print(
        "test_polyphase_collar_parity: PASS "
        "(C++20 ctypes vs Eq.3-5/App-E ref <1e-5, Toggle-OFF=0.0, 11/11 prior schemas intact, Draft 2020-12 schema PASS)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
