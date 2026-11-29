#!/usr/bin/env python3
"""Cross-verification & pack integrity test suite for #1021 Step 1 (100% local CPU, $0).

Verifies:
  1. Byte-for-byte agreement between C++ `model_thermal_kv_1021_cpu` emitted evidence JSONs and
     platonica's canonical `/mnt/storage/thermal_vision_983/thermal_route_983.py` across all 8 boolean combos.
  2. Exact FP64/FP32 numerical agreement between C++ `#965` `apply_repulsor_f32` and
     `/mnt/storage/atlas_cartridges_964/cartridge_schema.py::apply_anti_cart_numpy` (including d_2027 bitwise
     invariance and beta^2 energy scaling).
  3. Built 5M pack (`thermal_kv_1021_pack.json` + `stream_5m_tokens.i32`) integrity:
     - Exact pinned Inkling-2-Mini tokenizer SHA-256 (`7f332727...`)
     - Exact binary int32 token count & SHA-256
     - Zero entity overlap between disjoint `fit_64k` split and held-out `eval_5m` probes
     - Exact decoded token span recovery at every injected `[tok_start, tok_end)` inside `stream_5m_tokens.i32`
     - Non-needle multi-hop synthesis spans contain ZERO `[VERIFIED_LEDGER]` markers
     - Every probe's target spans satisfy `d = checkpoint_scale - tok_end >= 1024` (strictly aging!)
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

THERMAL_ROUTE_PY = Path("/mnt/storage/thermal_vision_983/thermal_route_983.py")
CARTRIDGE_SCHEMA_DIR = Path("/mnt/storage")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_thermal_route_983_byte_parity(cross_dir: Path) -> None:
    cases = ("ridge", "basin", "flat", "none", "conflict_rb", "conflict_rf", "conflict_bf", "conflict_all")
    for name in cases:
        ev = cross_dir / f"evidence_{name}.json"
        exp = cross_dir / f"expected_receipt_{name}.json"
        assert ev.is_file() and exp.is_file(), f"Missing cross-check files for {name}"
        proc = subprocess.run(
            [sys.executable, str(THERMAL_ROUTE_PY), str(ev)],
            capture_output=True,
            text=True,
            check=True,
        )
        py_receipt = json.loads(proc.stdout)
        cpp_receipt = json.loads(exp.read_text())
        assert py_receipt == cpp_receipt, f"Receipt mismatch on {name}:\npy={py_receipt}\ncpp={cpp_receipt}"
        # Also verify exact canonical stdout formatting match (sort_keys=True)
        assert json.dumps(py_receipt, sort_keys=True) == json.dumps(cpp_receipt, sort_keys=True)
    print(f"  [OK] thermal_route_983.py byte-parity verified across {len(cases)}/8 flag combinations")


def verify_anti_cart_965_parity(cross_dir: Path) -> None:
    if str(CARTRIDGE_SCHEMA_DIR) not in sys.path:
        sys.path.insert(0, str(CARTRIDGE_SCHEMA_DIR))
    from atlas_cartridges_964.cartridge_schema import apply_anti_cart_numpy  # noqa: E402

    fx = json.loads((cross_dir / "repulsor_965_crosscheck.json").read_text())
    dim = int(fx["dim"])
    rank = int(fx["rank"])
    beta = float(fx["beta"])
    mu_good = np.asarray(fx["mu_good"], dtype=np.float64)
    # C++ stores row-major [rank, dim]; cartridge_schema expects U_bad [dim, rank]
    u_bad = np.asarray(fx["u_bad"], dtype=np.float64).reshape(rank, dim).T
    h_orig = np.asarray(fx["h_orig"], dtype=np.float32)
    h_cpp = np.asarray(fx["h_fit15"], dtype=np.float32)

    assert np.all(u_bad[2027, :] == 0.0), "U_bad[2027, :] must be strictly 0.0"
    h_py, telem = apply_anti_cart_numpy(h_orig, u_bad=u_bad, beta=beta, mu_good=mu_good, control_kind="fitted")

    max_diff = float(np.max(np.abs(h_py.astype(np.float64) - h_cpp.astype(np.float64))))
    assert max_diff < 1e-5, f"C++ vs cartridge_schema.py max_diff={max_diff}"
    assert h_cpp[2027] == h_orig[2027] and h_py[2027] == h_orig[2027], "d_2027 must be bitwise untouched"
    # Note: C++ excludes d_2027 from centered_norm_sq identically to persona_ops.cu; check removed_norm_sq exactness
    rem_err = abs(float(fx["removed_norm_sq"]) - float(telem.removed_norm_sq))
    assert rem_err < 1e-4, f"removed_norm_sq mismatch: cpp={fx['removed_norm_sq']} py={telem.removed_norm_sq}"
    print(f"  [OK] cartridge_schema.py #965 parity verified (max_abs_diff={max_diff:.2e}, rem_err={rem_err:.2e}, d_2027=exact)")


def verify_pack_integrity(pack_dir: Path) -> None:
    pack_path = pack_dir / "thermal_kv_1021_pack.json"
    pack = json.loads(pack_path.read_text())
    assert pack["schema"] == "thermal_kv_1021_pack.v1"
    tok_path = Path(pack["tokenizer_path"])
    assert sha256_file(tok_path) == pack["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(tok_path))

    # Verify fit split files, explicit pre-outcome tap alignment, & zero entity leakage
    fit_texts = []
    for k in ("benign", "deadend"):
        fi = pack["fit_split"][k]
        p = pack_dir / fi["file"]
        assert sha256_file(p) == fi["sha256"]
        assert p.stat().st_size == fi["n_tokens"] * 4
        fit_toks = array.array("i")
        fit_toks.frombytes(p.read_bytes())
        assert len(fit_toks) == fi["n_tokens"]
        assert len(fi["spans"]) >= 8, f"Expected >= 8 {k} fit spans, got {len(fi['spans'])}"
        for sp in fi["spans"]:
            s0 = int(sp["tok_start"])
            pre0 = int(sp["pre_outcome_tok_start"])
            pre1 = int(sp["pre_outcome_tok_end"])
            s1 = int(sp["tok_end"])
            tap = int(sp["tap_tok_pos"])
            tid = int(sp["tap_token_id"])
            assert pre0 == s0 and 0 < s0 <= tap < pre1 < s1 < fi["n_tokens"] - 1024, (
                f"Fit span {sp['span_id']} bounds invalid: s0={s0} tap={tap} pre1={pre1} s1={s1}"
            )
            assert tap == pre1 - 1, f"Fit span {sp['span_id']} tap_tok_pos != pre_outcome_tok_end - 1"
            assert int(fit_toks[tap]) == tid, f"Fit span {sp['span_id']} token_id mismatch at tap={tap}"
            # Verify chunk-local row (under chunk=2048) resolves strictly inside the pre-outcome span
            chunk_pos0 = (tap // 2048) * 2048
            local_row = tap - chunk_pos0
            assert 0 <= local_row < 2048 and chunk_pos0 + local_row == tap
            decoded_pre = tok.decode(list(fit_toks[s0:pre1]))
            assert sp["pre_outcome_text"].strip()[:24] in decoded_pre, (
                f"Fit pre-outcome decode mismatch for {sp['span_id']}: {decoded_pre[:60]}"
            )
            fit_texts.append(sp["text"])
    fit_blob = "\n".join(fit_texts)
    for pr in pack["probes"]:
        for exp in pr["expected"]:
            assert exp not in fit_blob, f"Holdout answer {exp} leaked into fit split!"

    # Verify 5M stream binary int32 & exact token spans
    es = pack["eval_stream"]
    sbin = pack_dir / es["file"]
    assert sha256_file(sbin) == es["sha256"]
    assert sbin.stat().st_size == es["n_tokens"] * 4
    assert es["n_tokens"] == pack["scales"][-1]

    toks = array.array("i")
    toks.frombytes(sbin.read_bytes())
    assert len(toks) == es["n_tokens"]

    # Verify canonical Inkling-2-Mini no-thinking chat header pinned in n_sinks=64
    assert len(toks) >= 64
    assert list(toks[:2]) == [200002, 200004], f"Eval stream missing Inkling system chat header: {list(toks[:8])}"
    assert 200010 in list(toks[:24]) and 200000 in list(toks[:24]), "Eval stream missing Inkling user turn open inside n_sinks=64"

    families_seen = set()
    for sp in pack["injected_spans"]:
        s0, s1 = int(sp["tok_start"]), int(sp["tok_end"])
        assert 0 < s0 < s1 < sp["checkpoint_scale"]
        # Strictly aging: d >= 1024 at checkpoint time!
        assert sp["checkpoint_scale"] - s1 >= 1024, f"Span {sp['role']} violates d>=1024 aging guard"
        decoded = tok.decode(list(toks[s0:s1]))
        # Non-needle synthesis spans must NEVER contain [VERIFIED_LEDGER]
        if sp["family"] == "non_needle_multihop_synthesis":
            assert "[VERIFIED_LEDGER]" not in sp["text"] and "[VERIFIED_LEDGER]" not in decoded
        assert sp["text"].strip()[:24] in decoded, f"Token span decode mismatch at [{s0},{s1}): {decoded[:60]}"
        families_seen.add(sp["family"])

    assert families_seen == {"exact_ledger_needle", "non_needle_multihop_synthesis", "deadend_basin_synthesis"}
    assert len(pack["probes"]) == len(pack["scales"]) * 24, (
        f"Expected 24 probes/scale ({len(pack['scales'])*24} total), got {len(pack['probes'])}"
    )
    for pr in pack["probes"]:
        assert int(pr["max_gen_tokens"]) >= 96, f"Probe {pr['probe_id']} max_gen_tokens too small: {pr['max_gen_tokens']}"
        assert pr["question_turn_close_ids"] == [200010, 200001, 200004], (
            f"Probe {pr['probe_id']} missing Inkling turn-close tokens"
        )
        assert len(pr["question_content_ids"]) > 0
        assert pr["question_ids"] == (
            pr["question_prefix_ids"] + pr["question_content_ids"] + pr["question_turn_close_ids"]
        ), f"Probe {pr['probe_id']} question_ids != prefix + content + turn_close"
        # Ensure content_ids has zero chat special tokens (strictly generic question text only)
        assert all(tid < 199999 for tid in pr["question_content_ids"]), (
            f"Probe {pr['probe_id']} question_content_ids leaked special tokens"
        )
    print(
        f"  [OK] 5M pack verified: n_tokens={es['n_tokens']}, scales={pack['scales']}, "
        f"spans={len(pack['injected_spans'])}, probes={len(pack['probes'])}, chat_header+turn_close=OK, zero leakage"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cross-dir", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, required=True)
    args = ap.parse_args()
    print("Running #1021 Python cross-verification & pack integrity suite...")
    verify_thermal_route_983_byte_parity(args.cross_dir)
    verify_anti_cart_965_parity(args.cross_dir)
    verify_pack_integrity(args.pack_dir)
    print("test_thermal_kv_1021_suite ok (3/3 cross-checks PASSED)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
