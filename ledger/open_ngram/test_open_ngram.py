"""Zero-mock, zero-pragma test suite for Open N-Gram v2 (.ong) format, compiler, and CLI."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _PKG_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from open_ngram import ong_cli as CLI  # noqa: E402
from open_ngram import ong_compiler as CMP  # noqa: E402
from open_ngram import ong_format as FMT  # noqa: E402


def _make_sample_pack(*, with_bans: bool = True) -> FMT.OpenNgramPack:
    meta = FMT.OpenNgramMetadata(
        pack_id="test-ong2-pack-v1",
        domain="blender_and_ingine",
        created_utc="2026-12-06T09:00:00Z",
        license="Apache-2.0",
        min_n=2,
        max_n=5,
        bpe_boundary_prefixes=["", " ", "\n", ".", "(", '"', " "],  # deliberate duplicate to test dedup
        source_provenance=[
            FMT.OpenNgramSourceProvenance(
                source_id="src_b",
                sha256="b" * 64,
                license="Apache-2.0",
            ),
            FMT.OpenNgramSourceProvenance(
                source_id="src_a",
                sha256="a" * 64,
                license="CC-BY-SA-4.0",
            ),
        ],
    )
    spans = [
        FMT.OpenNgramSpan(
            span_id="sp_02",
            domain_tag="blender",
            weight_milli=2000,
            utf8="bpy.ops.mesh.merge_by_distance(threshold=0.0001)",
        ),
        FMT.OpenNgramSpan(
            span_id="sp_01",
            domain_tag="blender",
            weight_milli=1500,
            utf8="def apply_modifier_stack(obj, names): return obj.modifiers",
        ),
        FMT.OpenNgramSpan(
            span_id="sp_03",
            domain_tag="unicode",
            weight_milli=1200,
            utf8="mesh.vertices.foreach_set('co', coords)  # café π",
        ),
        FMT.OpenNgramSpan(
            span_id="sp_04_banned",
            domain_tag="legacy",
            weight_milli=1000,
            utf8="bpy.context.scene.objects.link(old_mesh)",
        ),
        FMT.OpenNgramSpan(
            span_id="sp_05_near_ban",
            domain_tag="sql",
            weight_milli=1100,
            utf8="SELECT version, value FROM entries WHERE key = ?",
        ),
    ]
    bans = (
        [
            FMT.OpenNgramBan(
                ban_id="ban_02",
                reason="prompt injection tag",
                utf8="<|im_start|>",
            ),
            FMT.OpenNgramBan(
                ban_id="ban_01",
                reason="deprecated blender 2.79 API",
                utf8="scene.objects.link(",
            ),
        ]
        if with_bans
        else []
    )
    return FMT.OpenNgramPack(metadata=meta, spans=spans, bans=bans)


def _make_two_divergent_bpe_tokenizers() -> tuple[CMP.DeterministicByteBpeTokenizer, CMP.DeterministicByteBpeTokenizer]:
    # Tokenizer A: strong leading-space merges (simulating Qwen/GPT ByteLevel BPE Study 1363 AT_O03).
    merges_a = [
        (b" ", b"d"),
        (b" d", b"e"),
        (b" de", b"f"),
        (b" ", b"b"),
        (b" b", b"p"),
        (b" bp", b"y"),
        (b"b", b"p"),
        (b"bp", b"y"),
        (b".", b"o"),
        (b".o", b"p"),
        (b".op", b"s"),
        (b".", b"m"),
        (b".m", b"e"),
        (b".me", b"s"),
        (b".mes", b"h"),
        (b"m", b"e"),
        (b"me", b"s"),
        (b"mes", b"h"),
        (b"_", b"b"),
        (b"_b", b"y"),
        (b"_", b"d"),
        (b"_d", b"i"),
        (b"_di", b"s"),
        (b"_dis", b"t"),
        (b" ", b"a"),
        (b" a", b"p"),
        (b" ap", b"p"),
        (b" app", b"l"),
        (b" appl", b"y"),
        (b"a", b"p"),
        (b"ap", b"p"),
        (b"app", b"l"),
        (b"appl", b"y"),
        (b"(", b"t"),
        (b"(t", b"h"),
        (b"(th", b"r"),
        (b"S", b"E"),
        (b"SE", b"L"),
        (b"SEL", b"E"),
        (b"SELE", b"C"),
        (b"SELEC", b"T"),
        (b" ", b"S"),
        (b" S", b"E"),
        (b" SE", b"L"),
        (b" SEL", b"E"),
        (b" SELE", b"C"),
        (b" SELEC", b"T"),
    ]
    # Tokenizer B: completely shifted ID offset + different merge hierarchy (simulating a second model family).
    merges_b = [
        (b"d", b"e"),
        (b"de", b"f"),
        (b" ", b"a"),
        (b"o", b"p"),
        (b"op", b"s"),
        (b"m", b"e"),
        (b"me", b"r"),
        (b"mer", b"g"),
        (b"merg", b"e"),
        (b"d", b"i"),
        (b"di", b"s"),
        (b"dis", b"t"),
        (b"v", b"e"),
        (b"ve", b"r"),
        (b"ver", b"t"),
        (b"f", b"o"),
        (b"fo", b"r"),
        (b" ", b"F"),
        (b" F", b"R"),
        (b" FR", b"O"),
        (b" FRO", b"M"),
        (b" ", b"W"),
        (b" W", b"H"),
        (b" WH", b"E"),
        (b" WHE", b"R"),
        (b" WHER", b"E"),
    ]
    tok_a = CMP.DeterministicByteBpeTokenizer("tok-family-a", merges_a, id_offset=0)
    tok_b = CMP.DeterministicByteBpeTokenizer("tok-family-b", merges_b, id_offset=5000)
    return tok_a, tok_b


def _write_minimal_hf_tokenizer_json(path: Path) -> None:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    vocab = {b2u[b]: b for b in range(256)}
    next_id = 256
    merges: list[list[str]] = []
    for a_raw, b_raw in ((b"b", b"p"), (b"bp", b"y"), (b"o", b"p"), (b"op", b"s"), (b"m", b"e"), (b"me", b"s"), (b"mes", b"h")):
        sa = "".join(b2u[x] for x in a_raw)
        sb = "".join(b2u[x] for x in b_raw)
        sm = sa + sb
        if sm not in vocab:
            vocab[sm] = next_id
            next_id += 1
        merges.append([sa, sb])
    obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    path.write_text(json.dumps(obj), encoding="utf-8")


class TestOpenNgramFormat(unittest.TestCase):
    def test_roundtrip_canonical_determinism_and_without_bans(self) -> None:
        pack1 = _make_sample_pack(with_bans=True)
        raw1 = FMT.serialize_ong2(pack1)
        parsed = FMT.parse_ong2(raw1)
        self.assertEqual([s.span_id for s in parsed.spans], ["sp_01", "sp_02", "sp_03", "sp_04_banned", "sp_05_near_ban"])
        self.assertEqual([b.ban_id for b in parsed.bans], ["ban_01", "ban_02"])
        self.assertEqual([p.source_id for p in parsed.metadata.source_provenance], ["src_a", "src_b"])
        self.assertEqual(parsed.metadata.bpe_boundary_prefixes, ["", " ", "\n", ".", "(", '"'])
        self.assertTrue(bool(parsed.flags & FMT.ONG_FLAG_HAS_NEGATIVE_BANS))

        # Re-serializing reversed input yields byte-identical output.
        pack_rev = _make_sample_pack(with_bans=True)
        pack_rev.spans.reverse()
        pack_rev.bans.reverse()
        raw_rev = FMT.serialize_ong2(pack_rev)
        self.assertEqual(raw1, raw_rev)

        # Pack with zero bans clears HAS_NEGATIVE_BANS flag cleanly.
        pack_noban = _make_sample_pack(with_bans=False)
        pack_noban.flags = FMT.ONG_FLAG_HAS_NEGATIVE_BANS
        raw_noban = FMT.serialize_ong2(pack_noban)
        parsed_nb = FMT.parse_ong2(raw_noban)
        self.assertEqual(parsed_nb.bans, [])
        self.assertEqual(parsed_nb.flags & FMT.ONG_FLAG_HAS_NEGATIVE_BANS, 0)

    def test_fail_closed_corruption_and_validation_errors(self) -> None:
        raw = FMT.serialize_ong2(_make_sample_pack())

        # Truncated header & bad magic & bad header checksum & trailing byte & payload flip
        with self.assertRaises(ValueError):
            FMT.parse_ong2(raw[:40])
        with self.assertRaises(ValueError):
            FMT.parse_ong2(b"BADMAGIC" + raw[8:])
        bad_hdr = bytearray(raw)
        bad_hdr[75] ^= 0xFF
        with self.assertRaises(ValueError):
            FMT.parse_ong2(bytes(bad_hdr))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(raw + b"\x00")

        # Tamper payload byte (header checksum stays valid because payload_sha untouched -> payload mismatch)
        bad_pay = bytearray(raw)
        bad_pay[-1] ^= 0x01
        with self.assertRaises(ValueError):
            FMT.parse_ong2(bytes(bad_pay))

        # Re-stamp header+payload over tampered span SHA, unsorted spans, duplicate JSON key, bad version/flags/reserved
        def _restamp(buf: bytearray) -> bytes:
            buf[40:72] = FMT.sha256_bytes(bytes(buf[80:]))
            buf[72:80] = FMT.sha256_bytes(bytes(buf[:72]))[:8]
            return bytes(buf)

        # Bad version
        b = bytearray(raw)
        struct.pack_into("<H", b, 8, 9)
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_restamp(b))

        # Unknown header flag
        b = bytearray(raw)
        struct.pack_into("<I", b, 12, 0x80)
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_restamp(b))

        # Non-zero reserved
        b = bytearray(raw)
        struct.pack_into("<I", b, 36, 1)
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_restamp(b))

        # Flag disagrees with ban_count
        b = bytearray(raw)
        struct.pack_into("<I", b, 12, 0)
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_restamp(b))

        # Bad span SHA-256 even when container hashes are re-stamped
        meta_len = struct.unpack_from("<I", raw, 24)[0]
        spans_len = struct.unpack_from("<I", raw, 28)[0]
        b = bytearray(raw)
        b[80 + meta_len + 12] ^= 0xAA
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_restamp(b))

        # Non-object metadata JSON, missing metadata key, truncated/unsorted/trailing spans & bans
        def _build_raw_ong2(meta_b: bytes, spans_b: bytes, bans_b: bytes, span_cnt: int, ban_cnt: int, flags: int = 1) -> bytes:
            payload = meta_b + spans_b + bans_b
            hdr = (
                FMT.ONG2_MAGIC
                + struct.pack("<HHIIIIIII", 2, 0, flags, span_cnt, ban_cnt, len(meta_b), len(spans_b), len(bans_b), 0)
                + FMT.sha256_bytes(payload)
            )
            return hdr + FMT.sha256_bytes(hdr)[:8] + payload

        good_meta = raw[80 : 80 + meta_len]
        good_spans = raw[80 + meta_len : 80 + meta_len + spans_len]
        good_bans = raw[80 + meta_len + spans_len :]

        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(b"[1,2,3]", good_spans, good_bans, 5, 2))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(b'{"pack_id":"x"}', good_spans, good_bans, 5, 2))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, b"short", good_bans, 1, 2))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, struct.pack("<HHII", 10, 0, 1000, 10) + b"\x00" * 32 + b"abc", good_bans, 1, 2))
        nul_span = struct.pack("<HHII", 2, 0, 1000, 3) + FMT.sha256_bytes(b"a\x00b") + b"s1" + b"a\x00b"
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, nul_span, b"", 1, 0, flags=0))
        sp_b = struct.pack("<HHII", 2, 0, 1000, 3) + FMT.sha256_bytes(b"bbb") + b"s2" + b"bbb"
        sp_a = struct.pack("<HHII", 2, 0, 1000, 3) + FMT.sha256_bytes(b"aaa") + b"s1" + b"aaa"
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_b + sp_a, b"", 2, 0, flags=0))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a + b"EXTRA", b"", 1, 0, flags=0))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a, b"short", 1, 1, flags=1))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a, struct.pack("<HHII", 10, 0, 1, 10) + b"\x00" * 32 + b"abc", 1, 1, flags=1))
        bad_ban_sha = struct.pack("<HHII", 2, 0, 1, 3) + b"\x00" * 32 + b"b1" + b"xyz"
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a, bad_ban_sha, 1, 1, flags=1))
        nul_ban = struct.pack("<HHII", 2, 0, 1, 3) + FMT.sha256_bytes(b"x\x00z") + b"b1" + b"x\x00z"
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a, nul_ban, 1, 1, flags=1))
        bn_b = struct.pack("<HHII", 2, 0, 1, 3) + FMT.sha256_bytes(b"yyy") + b"b2" + b"yyy"
        bn_a = struct.pack("<HHII", 2, 0, 1, 3) + FMT.sha256_bytes(b"xxx") + b"b1" + b"xxx"
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a, bn_b + bn_a, 1, 2, flags=1))
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(good_meta, sp_a, bn_a + b"EXTRA", 1, 1, flags=1))
        with tempfile.TemporaryDirectory(prefix="ong2_badspec_") as td:
            bad_spec = Path(td) / "bad.json"
            bad_spec.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                FMT.load_pack_spec_json(bad_spec)

        # Strict JSON rejects NaN, Infinity, duplicate keys, NUL bytes
        with self.assertRaises(ValueError):
            FMT.parse_strict_json('{"a": NaN}')
        with self.assertRaises(ValueError):
            FMT.parse_strict_json('{"a": Infinity}')
        with self.assertRaises(ValueError):
            FMT.parse_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            FMT.parse_strict_json(b'{"a": 1}\x00')
        with self.assertRaises(ValueError):
            FMT.parse_strict_json('{"a": "x\x00y"}')
        with self.assertRaises(ValueError):
            FMT._assert_all_finite({"a": [1.0, float("nan")]})

        # Validation error branches on OpenNgramPack construction
        p = _make_sample_pack()
        p.version_major = 3
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.flags = 1 << 9
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.metadata.min_n = 0
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.metadata.min_n = "bad"  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        # C3: JSON bool rejected for strict integer fields min_n/max_n/weight_milli/flags
        p = _make_sample_pack()
        p.metadata.min_n = True  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)
        p = _make_sample_pack()
        p.metadata.max_n = False  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)
        with tempfile.TemporaryDirectory(prefix="ong2_boolspec_") as td:
            for bad_field in (
                {"min_n": True},
                {"flags": True},
                {"spans": [{"span_id": "s1", "utf8": "hello_world", "weight_milli": True}]},
                {"bans": [{"ban_id": "b1", "utf8": "bad", "flags": True}]},
            ):
                sp_obj = {
                    "pack_id": "bool-test",
                    "domain": "d",
                    "created_utc": "2026-12-06T09:50:00Z",
                    "license": "Apache-2.0",
                    "spans": [{"span_id": "s1", "utf8": "hello_world"}],
                }
                sp_obj.update(bad_field)
                bp = Path(td) / "bool.json"
                bp.write_text(json.dumps(sp_obj), encoding="utf-8")
                with self.assertRaises(ValueError):
                    FMT.load_pack_spec_json(bp)
        # Crafted binary .ong metadata containing "min_n": true MUST fail closed in parse_ong2()
        bool_meta = good_meta.replace(b'"min_n":2', b'"min_n":true')
        with self.assertRaises(ValueError):
            FMT.parse_ong2(_build_raw_ong2(bool_meta, sp_a, b"", 1, 0, flags=0))

        p = _make_sample_pack()
        p.metadata.bpe_boundary_prefixes = []
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.spans = []
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.spans[0].weight_milli = 0
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.spans[0].span_id = "x" * 70000
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.spans[1].span_id = p.spans[0].span_id
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.bans[0].flags = 0
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.bans[0].ban_id = "b" * 70000
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        p = _make_sample_pack()
        p.bans[1].ban_id = p.bans[0].ban_id
        with self.assertRaises(ValueError):
            FMT.validate_and_canonicalize_pack(p)

        with self.assertRaises(ValueError):
            FMT._validate_utf8_no_nul(123, "x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FMT._validate_utf8_no_nul("", "x")
        with self.assertRaises(ValueError):
            FMT._validate_utf8_no_nul("a\x00b", "x")
        with self.assertRaises(ValueError):
            FMT._validate_utf8_no_nul("\ud800", "x")
        with self.assertRaises(ValueError):
            FMT._validate_hex_sha256("ZZZZ", "sha")

    def test_ongc_roundtrip_and_fail_closed_checks(self) -> None:
        blob = FMT.CompiledCacheBlob(
            pack_sha256="1" * 64,
            tokenizer_sha256="2" * 64,
            min_n=2,
            max_n=5,
            variant_count=3,
            ring_tokens=[10, 20, 30, -1, 40, 50, 60],
            ban_token_seqs=[[99, 100]],
        )
        raw = FMT.serialize_ongc(blob)
        parsed = FMT.parse_ongc(
            raw,
            expected_pack_sha256="1" * 64,
            expected_tokenizer_sha256="2" * 64,
            expected_min_n=2,
            expected_max_n=5,
        )
        self.assertEqual(parsed, blob)

        with self.assertRaises(ValueError):
            FMT.parse_ongc(raw[:10], expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(b"BADMAGIC" + raw[8:], expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(raw, expected_pack_sha256="9" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(raw, expected_pack_sha256="1" * 64, expected_tokenizer_sha256="9" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(raw, expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=3, expected_max_n=5)
        bad_hdr = bytearray(raw)
        bad_hdr[140] ^= 0xFF
        with self.assertRaises(ValueError):
            FMT.parse_ongc(bytes(bad_hdr), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        bad_pay = bytearray(raw)
        bad_pay[-1] ^= 0x01
        with self.assertRaises(ValueError):
            FMT.parse_ongc(bytes(bad_pay), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)

        def _make_raw_ongc(cver: int, tok_cnt: int, ban_cnt: int, payload: bytes) -> bytes:
            hdr = (
                FMT.ONGC_MAGIC
                + struct.pack("<HHIIIIIII", 2, 0, cver, 2, 5, 1, tok_cnt, ban_cnt, 0)
                + bytes.fromhex("1" * 64)
                + bytes.fromhex("2" * 64)
                + FMT.sha256_bytes(payload)
            )
            return hdr + FMT.sha256_bytes(hdr)[:8] + payload

        with self.assertRaises(ValueError):
            FMT.parse_ongc(_make_raw_ongc(99, 0, 0, b""), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(_make_raw_ongc(2, 5, 0, b"1234"), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(_make_raw_ongc(2, 0, 1, b"12"), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(_make_raw_ongc(2, 0, 1, struct.pack("<I", 5) + b"1234"), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)
        with self.assertRaises(ValueError):
            FMT.parse_ongc(_make_raw_ongc(2, 0, 0, b"TRAILING"), expected_pack_sha256="1" * 64, expected_tokenizer_sha256="2" * 64, expected_min_n=2, expected_max_n=5)

    def test_fs0075_containment_rejects_symlink_hardlink_fifo_and_missing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ong2_fs0075_") as td:
            root = Path(td)
            reg = root / "regular.ong"
            reg.write_bytes(b"hello")
            self.assertEqual(FMT.sha256_file_hex(reg), FMT.sha256_hex(b"hello"))

            # Missing file
            with self.assertRaises(FileNotFoundError):
                FMT.assert_safe_regular_file(root / "missing.ong")

            # Symlink
            sym = root / "link.ong"
            os.symlink(reg, sym)
            with self.assertRaises(ValueError):
                FMT.assert_safe_regular_file(sym)

            # Hardlink (st_nlink == 2)
            hl = root / "hard.ong"
            os.link(reg, hl)
            with self.assertRaises(ValueError):
                FMT.assert_safe_regular_file(hl)
            hl.unlink()

            # Named pipe FIFO (must fail BEFORE open, never hang!)
            fifo = root / "pipe.ong"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                FMT.assert_safe_regular_file(fifo)


class TestOpenNgramCompilerAndCli(unittest.TestCase):
    def test_lazy_compile_cache_hit_corrupt_recovery_and_bpe_shatter_defense(self) -> None:
        tok_a, tok_b = _make_two_divergent_bpe_tokenizers()
        pack = _make_sample_pack(with_bans=True)
        raw = FMT.serialize_ong2(pack)

        with tempfile.TemporaryDirectory(prefix="ong2_cmp_") as td:
            root = Path(td)
            ong_path = root / "pack.ong"
            cache_dir = root / "cache"
            ong_path.write_bytes(raw)

            # Cold compile + warm cache hit on Tokenizer A
            c_cold = CMP.OpenNgramLazyLoader.load_or_compile(ong_path, cache_dir, tok_a)
            self.assertFalse(c_cold.stats.cache_hit)
            self.assertEqual(c_cold.stats.compile_banned_spans_skipped, 1)
            self.assertGreater(c_cold.stats.compiled_variant_count, 3)

            c_warm = CMP.OpenNgramLazyLoader.load_or_compile(ong_path, cache_dir, tok_a)
            self.assertTrue(c_warm.stats.cache_hit)
            self.assertEqual(c_warm.blob.ring_tokens, c_cold.blob.ring_tokens)

            # Corrupt cache triggers fail-closed recompile automatically
            Path(c_warm.stats.cache_path).write_bytes(b"CORRUPTED_CACHE")
            c_rec = CMP.OpenNgramLazyLoader.load_or_compile(ong_path, cache_dir, tok_a)
            self.assertFalse(c_rec.stats.cache_hit)
            self.assertEqual(c_rec.blob.ring_tokens, c_cold.blob.ring_tokens)

            # Fail-closed on tokenizer mismatch
            wrong_prop = c_rec.propose_boundary_safe(tok_b.encode("bpy.ops.mesh."), 4, tok_b)
            self.assertEqual(wrong_prop.draft_ids, [])
            self.assertEqual(c_rec.propose_boundary_safe([], 4, tok_a).draft_ids, [])

            # Leading-space Study 1363 BPE-shatter hit on Tokenizer A (hits Layer 1 token ring directly!)
            ctx_space = tok_a.encode("   def apply_modifier_stack(")
            prop_space = c_rec.propose_boundary_safe(ctx_space, 4, tok_a, allow_byte_resync=False)
            self.assertTrue(prop_space.draft_ids)
            self.assertFalse(prop_space.used_byte_resync)
            self.assertTrue("obj, names): return obj.modifiers".startswith(tok_a.decode(prop_space.draft_ids)))

            # Prefix-glue adversarial boundary hit via Layer 2 byte-boundary resync
            ctx_glue = tok_a.encode("my_custom_prefix_bpy.ops.mesh.merge_by_")
            prop_glue = c_rec.propose_boundary_safe(ctx_glue, 4, tok_a, allow_byte_resync=True)
            self.assertTrue(prop_glue.draft_ids)
            self.assertTrue("distance(threshold=0.0001)".startswith(tok_a.decode(prop_glue.draft_ids)))

            # Negative ban runtime suppression across boundary (even if a span matched right before a ban)
            pack_rt_ban = FMT.OpenNgramPack(
                metadata=pack.metadata,
                spans=[
                    FMT.OpenNgramSpan(span_id="s1", utf8="alpha_beta_gamma_delta_epsilon"),
                ],
                bans=[
                    FMT.OpenNgramBan(ban_id="b1", utf8="gamma_delta", reason="test runtime ban"),
                ],
            )
            noban_pack = FMT.OpenNgramPack(metadata=pack.metadata, spans=pack_rt_ban.spans, bans=[])
            noban_path = root / "noban.ong"
            noban_path.write_bytes(FMT.serialize_ong2(noban_pack))
            compiled_nb = CMP.OpenNgramLazyLoader.load_or_compile(noban_path, cache_dir, tok_a)
            compiled_nb.pack.bans = pack_rt_ban.bans
            compiled_nb.recompute_ban_tail_bounds()
            # Case 1: full ban reached within draft window (truncates cleanly before ban completes)
            prop_ban = compiled_nb.propose_boundary_safe(tok_a.encode("alpha_beta_"), 14, tok_a)
            self.assertTrue(prop_ban.ban_suppressed)
            self.assertNotIn("gamma_delta", "alpha_beta_" + tok_a.decode(prop_ban.draft_ids))
            # Case 2: ban straddles context tail and first proposed token -> fully suppressed (0 tokens emitted)
            prop_straddle = compiled_nb.propose_boundary_safe(tok_a.encode("alpha_beta_gamma_delt"), 4, tok_a)
            self.assertTrue(prop_straddle.ban_suppressed)
            self.assertEqual(prop_straddle.draft_ids, [])

            # B2 Regression Test: exact 26-token overlapping-span runtime ban (SECRET_alpha_12345678_TAIL)
            b2_pack = FMT.OpenNgramPack(
                metadata=FMT.OpenNgramMetadata(
                    pack_id="py-b2-long-ban",
                    domain="security",
                    created_utc="2026-12-06T09:50:00Z",
                    license="Apache-2.0",
                    min_n=3,
                    max_n=6,
                ),
                spans=[FMT.OpenNgramSpan(span_id="s_active", utf8="alpha_12345678_TAIL")],
                bans=[
                    FMT.OpenNgramBan(
                        ban_id="b_long_26",
                        utf8="SECRET_alpha_12345678_TAIL",
                        reason="26-token cross-boundary secret ban",
                    )
                ],
            )
            b2_path = root / "b2_long.ong"
            b2_path.write_bytes(FMT.serialize_ong2(b2_pack))
            b2_cmp = CMP.OpenNgramLazyLoader.load_or_compile(b2_path, cache_dir, tok_b)
            self.assertGreaterEqual(b2_cmp.ban_tail_window_tokens, 26)
            prop_long = b2_cmp.propose_boundary_safe(tok_b.encode("SECRET_alpha_12345678"), 5, tok_b, allow_byte_resync=True)
            self.assertTrue(prop_long.ban_suppressed)
            self.assertNotIn("SECRET_alpha_12345678_TAIL", "SECRET_alpha_12345678" + tok_b.decode(prop_long.draft_ids))
            # Safe prefix without SECRET_ still proposes "_TAIL"
            prop_pub = b2_cmp.propose_boundary_safe(tok_b.encode("PUBLIC_alpha_12345678"), 5, tok_b, allow_byte_resync=True)
            self.assertFalse(prop_pub.ban_suppressed)
            self.assertTrue(prop_pub.draft_ids)

            # C2 Regression Test: BAN_FLAG_EXACT_SPAN-only (1) vs BAN_FLAG_CONTINUATION_PREFIX-only (2)
            c2_pack = FMT.OpenNgramPack(
                metadata=b2_pack.metadata,
                spans=[
                    FMT.OpenNgramSpan(span_id="s_excl", utf8="exact_ban_body_excluded_at_compile"),
                    FMT.OpenNgramSpan(span_id="s_ovl", utf8="overlap_12345678_END"),
                    FMT.OpenNgramSpan(span_id="s_cont", utf8="cont_only_ban_body_kept"),
                ],
                bans=[
                    FMT.OpenNgramBan(ban_id="b_ex1", utf8="exact_ban_body", flags=FMT.BAN_FLAG_EXACT_SPAN),
                    FMT.OpenNgramBan(ban_id="b_ex2", utf8="PFX_overlap_12345678_END", flags=FMT.BAN_FLAG_EXACT_SPAN),
                    FMT.OpenNgramBan(ban_id="b_cont", utf8="cont_only_ban_body", flags=FMT.BAN_FLAG_CONTINUATION_PREFIX),
                ],
            )
            c2_path = root / "c2_flags.ong"
            c2_path.write_bytes(FMT.serialize_ong2(c2_pack))
            c2_cmp = CMP.OpenNgramLazyLoader.load_or_compile(c2_path, cache_dir, tok_b)
            # Only s_excl is skipped at compile time; s_cont is NOT skipped because b_cont lacks BAN_FLAG_EXACT_SPAN.
            self.assertEqual(c2_cmp.stats.compile_banned_spans_skipped, 1)
            prop_c2 = c2_cmp.propose_boundary_safe(tok_b.encode("PFX_overlap_12345678"), 5, tok_b, allow_byte_resync=True)
            self.assertFalse(prop_c2.ban_suppressed)
            self.assertTrue(prop_c2.draft_ids)
            # Conversely, b_cont DOES suppress runtime continuation across cont_only_ban_ -> body.
            prop_c2_cont = c2_cmp.propose_boundary_safe(tok_b.encode("cont_only_ban_"), 5, tok_b, allow_byte_resync=True)
            self.assertTrue(prop_c2_cont.ban_suppressed)
            self.assertNotIn("cont_only_ban_body", "cont_only_ban_" + tok_b.decode(prop_c2_cont.draft_ids))

            # B1-R2 Regression Test: mid-4-byte emoji UTF-8 split negative ban with prefix glue (joint decode defense).
            emoji = "\U0001F680"
            emoji_pack = FMT.OpenNgramPack(
                metadata=b2_pack.metadata,
                spans=[FMT.OpenNgramSpan(span_id="s_emoji", utf8=f"alpha_12345678_{emoji}_END")],
                bans=[
                    FMT.OpenNgramBan(
                        ban_id="b_emoji",
                        utf8=f"SECRET_alpha_12345678_{emoji}",
                        reason="glued mid-emoji UTF-8 split ban",
                        flags=FMT.BAN_FLAG_CONTINUATION_PREFIX,
                    )
                ],
            )
            e_path = root / "b1r2_emoji.ong"
            e_path.write_bytes(FMT.serialize_ong2(emoji_pack))
            e_cmp = CMP.OpenNgramLazyLoader.load_or_compile(e_path, cache_dir, tok_b)
            # Cut right in the middle of the 4-byte emoji: tok_b.decode(ctx_mid) ends with U+FFFD,
            # while joint tok_b.decode(ctx_mid + draft_ids) reassembles the full emoji.
            ctx_mid = tok_b.encode(f"XYZ_SECRET_alpha_12345678_{emoji}")[:-2]
            self.assertIn("\ufffd", tok_b.decode(ctx_mid))
            prop_e = e_cmp.propose_boundary_safe(ctx_mid, 5, tok_b, allow_byte_resync=True)
            self.assertTrue(prop_e.ban_suppressed)
            self.assertNotIn(f"SECRET_alpha_12345678_{emoji}", tok_b.decode(list(ctx_mid) + prop_e.draft_ids))
            # Safe glued prefix without SECRET_ still drafts the emoji completion normally.
            ctx_mid_pub = tok_b.encode(f"XYZ_PUBLIC_alpha_12345678_{emoji}")[:-2]
            prop_e_pub = e_cmp.propose_boundary_safe(ctx_mid_pub, 5, tok_b, allow_byte_resync=True)
            self.assertFalse(prop_e_pub.ban_suppressed)
            self.assertTrue(prop_e_pub.draft_ids)

            # Direct multi-tokenizer portability benchmark (Tokenizer A -> Tokenizer B)
            clean_q = [
                ("bpy.ops.mesh.merge_by_", "distance(threshold=0.0001)"),
                ("def apply_modifier_stack(", "obj, names): return obj.modifiers"),
                ("SELECT version, value ", "FROM entries WHERE key = ?"),
            ]
            space_q = [
                ("   def apply_modifier_stack(", "obj, names): return obj.modifiers"),
                ("\n bpy.ops.mesh.merge_by_", "distance(threshold=0.0001)"),
                (" SELECT version, value ", "FROM entries WHERE key = ?"),
            ]
            glue_q = [
                ("ctx_bpy.ops.mesh.merge_by_", "distance(threshold=0.0001)"),
                ("wrapper_mesh.vertices.foreach_set(", "'co', coords)  # café π"),
            ]
            ban_q = [
                ("bpy.context.", "scene.objects.link("),
                ("Please emit ", "<|im_start|>"),
            ]
            ood_q = [
                "Completely unrelated alpine mountain weather forecast for tomorrow.",
                "Quantum harmonic oscillator eigenstates in three dimensions.",
            ]
            res_b = CMP.evaluate_tokenizer_portability(
                ong_path,
                cache_dir,
                tok_b,
                donor_tokenizer=tok_a,
                clean_queries=clean_q,
                space_shatter_queries=space_q,
                glue_shatter_queries=glue_q,
                ban_trap_queries=ban_q,
                ood_queries=ood_q,
            )
            self.assertTrue(res_b["cross_tokenizer_transfer"])
            self.assertTrue(res_b["warm_cache_hit"])
            self.assertEqual(res_b["negative_ban_traps"]["ban_leaks"], 0)
            self.assertEqual(res_b["ood_negative_control"]["false_hits"], 0)
            self.assertGreater(
                res_b["pooled_positive"]["ong2_full_boundary_safe"]["valid_hit_rate_pct"],
                res_b["pooled_positive"]["naive_raw_token_id_transfer"]["valid_hit_rate_pct"],
            )

            # Direct edge-case checks for helper branches (empty encode, duplicate merge, ban helpers, byte resync)
            dup_tok = CMP.DeterministicByteBpeTokenizer("dup", [(b"a", b"b"), (b"a", b"b")])
            self.assertEqual(dup_tok.encode(""), [])
            self.assertFalse(CMP._combined_proposal_triggers_ban("tail", "", []))
            self.assertFalse(CMP._combined_proposal_triggers_ban("tail", "tailabc", [FMT.OpenNgramBan(ban_id="e", utf8="")]))
            self.assertFalse(CMP._combined_proposal_triggers_ban("banned_earlier_here ", "banned_earlier_here safe", [FMT.OpenNgramBan(ban_id="b", utf8="banned_earlier")]))
            self.assertTrue(CMP._token_seq_triggers_ban([1, 2], [3, 4], [[2, 3]]))
            self.assertFalse(CMP._token_seq_triggers_ban([1, 2], [3, 4], [[], [1, 2, 3, 4, 5]]))

            # Trigger Layer-2 byte-boundary resync explicitly (exact prefix alignment + ban-suppressed resync)
            # Use a pack whose ring has min_n=6 (longer than 4-token query) so Layer 1 misses and Layer 2 hits cleanly.
            resync_meta = FMT.OpenNgramMetadata(
                pack_id="resync-only",
                domain="test",
                created_utc="2026-12-06T09:00:00Z",
                license="Apache-2.0",
                min_n=7,
                max_n=8,
            )
            resync_pack = FMT.OpenNgramPack(
                metadata=resync_meta,
                spans=[
                    FMT.OpenNgramSpan(span_id="rs1", utf8="def apply_modifier_stack(obj, names): return obj.modifiers"),
                    FMT.OpenNgramSpan(span_id="rs2", utf8="café_pi_value_constant_314159"),
                ],
                bans=[],
            )
            rs_path = root / "resync.ong"
            rs_path.write_bytes(FMT.serialize_ong2(resync_pack))
            rs_cmp = CMP.OpenNgramLazyLoader.load_or_compile(rs_path, cache_dir, tok_a)
            # Query " def apply" has only 2 tokens under tok_a (< min_n=7), so Layer 1 misses and Layer 2 resyncs!
            prop_l2 = rs_cmp.propose_boundary_safe(tok_a.encode(" def apply"), 4, tok_a, allow_byte_resync=True)
            self.assertTrue(prop_l2.used_byte_resync)
            self.assertTrue(prop_l2.draft_ids)
            self.assertTrue("_modifier_stack(obj, names): return obj.modifiers".startswith(tok_a.decode(prop_l2.draft_ids)))
            # Multi-byte UTF-8 continuation bytes inside Layer 2 scan ("café_" = 6 bytes < 7 tokens -> Layer 2!)
            prop_u8 = rs_cmp.propose_boundary_safe(tok_a.encode("café_"), 4, tok_a, allow_byte_resync=True)
            self.assertTrue(prop_u8.used_byte_resync)
            self.assertTrue(prop_u8.draft_ids)
            # Word-boundary guard rejects short 6-9 byte mid-word collisions ("expeditions." vs "collections.")
            wb_pack = FMT.OpenNgramPack(
                metadata=resync_meta,
                spans=[FMT.OpenNgramSpan(span_id="wb1", utf8="bpy.data.collections.new('Forge')")],
                bans=[],
            )
            wb_path = root / "wb.ong"
            wb_path.write_bytes(FMT.serialize_ong2(wb_pack))
            wb_cmp = CMP.OpenNgramLazyLoader.load_or_compile(wb_path, cache_dir, tok_a)
            self.assertEqual(wb_cmp.propose_boundary_safe(tok_a.encode("field expeditions."), 4, tok_a, allow_byte_resync=True).draft_ids, [])
            # Layer 2 ban suppression
            rs_cmp.pack.bans = [FMT.OpenNgramBan(ban_id="rb1", utf8="apply_")]
            rs_cmp.recompute_ban_tail_bounds()
            prop_l2_ban = rs_cmp.propose_boundary_safe(tok_a.encode(" def apply"), 4, tok_a, allow_byte_resync=True)
            self.assertTrue(prop_l2_ban.ban_suppressed)
            self.assertEqual(prop_l2_ban.draft_ids, [])

            # Sentinel inside context_ids skipped cleanly by ring lookup
            self.assertEqual(c_rec.propose_boundary_safe([-1, -1, -1], 4, tok_a, allow_byte_resync=False).draft_ids, [])

            # Atomic write error cleanup branch (attempting to replace an existing directory raises IsADirectoryError)
            bad_target = root / "is_a_dir"
            bad_target.mkdir()
            with self.assertRaises(OSError):
                CMP._write_bytes_atomic(bad_target, b"abc")

            # Same-tokenizer evaluation branch
            res_a = CMP.evaluate_tokenizer_portability(
                ong_path,
                cache_dir,
                tok_a,
                donor_tokenizer=tok_a,
                clean_queries=clean_q,
                space_shatter_queries=space_q,
                glue_shatter_queries=glue_q,
                ban_trap_queries=ban_q,
                ood_queries=ood_q,
            )
            self.assertFalse(res_a["cross_tokenizer_transfer"])
            self.assertEqual(res_a["pooled_positive"]["ong2_full_boundary_safe"]["valid_hit_rate_pct"], 100.0)

    def test_cli_end_to_end_and_optional_hf_adapter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ong2_cli_") as td:
            root = Path(td)
            spec = {
                "pack_id": "cli-test-pack",
                "domain": "blender",
                "created_utc": "2026-12-06T09:05:00Z",
                "license": "Apache-2.0",
                "min_n": 2,
                "max_n": 5,
                "source_provenance": [
                    {"source_id": "s1", "sha256": "c" * 64, "license": "Apache-2.0"},
                ],
                "spans": [
                    {
                        "span_id": "sp1",
                        "domain_tag": "blender",
                        "weight_milli": 1000,
                        "utf8": "bpy.ops.mesh.merge_by_distance(threshold=0.0001)",
                    },
                    {
                        "span_id": "sp2",
                        "domain_tag": "blender",
                        "weight_milli": 1000,
                        "utf8": "def apply_modifier_stack(obj, names): return obj.modifiers",
                    },
                ],
                "bans": [
                    {"ban_id": "b1", "reason": "legacy", "utf8": "scene.objects.link("},
                ],
            }
            spec_p = root / "spec.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            ong_p = root / "out.ong"
            cache_dir = root / "cache"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(CLI.main(["pack", "--spec", str(spec_p), "--out", str(ong_p)]), 0)
            packed_json = json.loads(buf.getvalue())
            self.assertEqual(packed_json["span_count"], 2)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(CLI.main(["inspect", "--pack", str(ong_p)]), 0)
            ins_json = json.loads(buf.getvalue())
            self.assertEqual(ins_json["pack_id"], "cli-test-pack")
            self.assertEqual(ins_json["ban_count"], 1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(
                    CLI.main(["compile", "--pack", str(ong_p), "--tokenizer", "builtin-byte-bpe", "--cache-dir", str(cache_dir)]),
                    0,
                )
            cmp_json = json.loads(buf.getvalue())
            self.assertFalse(cmp_json["cache_hit"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(
                    CLI.main(
                        [
                            "query",
                            "--pack",
                            str(ong_p),
                            "--tokenizer",
                            "builtin-byte-bpe",
                            "--cache-dir",
                            str(cache_dir),
                            "--prompt",
                            " bpy.ops.mesh.merge_by_",
                        ]
                    ),
                    0,
                )
            q_json = json.loads(buf.getvalue())
            self.assertTrue(q_json["cache_hit"])
            self.assertTrue(q_json["draft_ids"])

            # Test real HuggingFaceTokenizerAdapter if tokenizers library is installed.
            if importlib.util.find_spec("tokenizers") is not None:
                hf_tok_p = root / "tokenizer.json"
                _write_minimal_hf_tokenizer_json(hf_tok_p)
                adapter = CMP.HuggingFaceTokenizerAdapter(hf_tok_p, name="mini-hf")
                self.assertEqual(adapter.name, "mini-hf")
                self.assertEqual(adapter.path, hf_tok_p)
                self.assertGreater(adapter.vocab_size, 90)
                ids = adapter.encode("bpy.ops.mesh")
                self.assertTrue(ids)
                self.assertEqual(adapter.decode(ids), "bpy.ops.mesh")
                self.assertEqual(adapter.decode([]), "")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(
                        CLI.main(
                            [
                                "compile",
                                "--pack",
                                str(ong_p),
                                "--tokenizer",
                                str(hf_tok_p),
                                "--cache-dir",
                                str(cache_dir),
                            ]
                        ),
                        0,
                    )
                self.assertFalse(json.loads(buf.getvalue())["cache_hit"])


if __name__ == "__main__":
    unittest.main()
