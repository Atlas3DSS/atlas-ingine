"""Zero-chrome CLI for Open N-Gram v2 (.ong) packing, inspection, lazy compilation, and suffix querying."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .ong_compiler import (
    DeterministicByteBpeTokenizer,
    HuggingFaceTokenizerAdapter,
    OpenNgramLazyLoader,
    TokenizerView,
)
from .ong_format import (
    load_pack_spec_json,
    parse_ong2,
    read_file_bytes_safe,
    serialize_ong2,
    sha256_hex,
)


def _load_tokenizer_arg(tokenizer_arg: str) -> TokenizerView:
    if tokenizer_arg == "builtin-byte-bpe":
        merges = [
            (b" ", b"d"),
            (b" d", b"e"),
            (b" de", b"f"),
            (b"b", b"p"),
            (b"bp", b"y"),
            (b".", b"o"),
            (b".o", b"p"),
            (b".op", b"s"),
        ]
        return DeterministicByteBpeTokenizer("builtin-byte-bpe", merges)
    return HuggingFaceTokenizerAdapter(Path(tokenizer_arg))


def cmd_pack(args: argparse.Namespace) -> int:
    pack = load_pack_spec_json(Path(args.spec))
    raw = serialize_ong2(pack)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    summary = {
        "pack_id": pack.metadata.pack_id,
        "domain": pack.metadata.domain,
        "span_count": len(pack.spans),
        "ban_count": len(pack.bans),
        "bytes": len(raw),
        "pack_sha256": sha256_hex(raw),
        "out": str(out_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    raw = read_file_bytes_safe(Path(args.pack), "ONG2 pack")
    pack = parse_ong2(raw)
    info = {
        "version": f"{pack.version_major}.{pack.version_minor}",
        "flags": pack.flags,
        "pack_sha256": sha256_hex(raw),
        "bytes": len(raw),
        "pack_id": pack.metadata.pack_id,
        "domain": pack.metadata.domain,
        "created_utc": pack.metadata.created_utc,
        "license": pack.metadata.license,
        "min_n": pack.metadata.min_n,
        "max_n": pack.metadata.max_n,
        "bpe_boundary_prefixes": pack.metadata.bpe_boundary_prefixes,
        "source_provenance_count": len(pack.metadata.source_provenance),
        "span_count": len(pack.spans),
        "ban_count": len(pack.bans),
    }
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    tok = _load_tokenizer_arg(args.tokenizer)
    compiled = OpenNgramLazyLoader.load_or_compile(
        Path(args.pack),
        Path(args.cache_dir),
        tok,
        override_min_n=args.min_n,
        override_max_n=args.max_n,
    )
    out = {
        "pack_sha256": compiled.stats.pack_sha256,
        "tokenizer_sha256": compiled.stats.tokenizer_sha256,
        "cache_hit": compiled.stats.cache_hit,
        "compile_or_load_ms": compiled.stats.compile_or_load_ms,
        "span_count": compiled.stats.span_count,
        "ban_count": compiled.stats.ban_count,
        "compiled_variant_count": compiled.stats.compiled_variant_count,
        "compile_banned_spans_skipped": compiled.stats.compile_banned_spans_skipped,
        "ring_token_count": compiled.stats.ring_token_count,
        "cache_path": compiled.stats.cache_path,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    tok = _load_tokenizer_arg(args.tokenizer)
    compiled = OpenNgramLazyLoader.load_or_compile(Path(args.pack), Path(args.cache_dir), tok)
    ctx_ids = tok.encode(args.prompt)
    prop = compiled.propose_boundary_safe(
        ctx_ids,
        args.max_drafts,
        tok,
        allow_byte_resync=not args.no_byte_resync,
    )
    out = {
        "prompt": args.prompt,
        "draft_ids": prop.draft_ids,
        "draft_utf8": tok.decode(prop.draft_ids),
        "used_byte_resync": prop.used_byte_resync,
        "ban_suppressed": prop.ban_suppressed,
        "matched_width": prop.matched_width,
        "cache_hit": compiled.stats.cache_hit,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open N-Gram v2 (.ong) zero-chrome CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Compile canonical JSON spec into binary .ong")
    p_pack.add_argument("--spec", required=True)
    p_pack.add_argument("--out", required=True)
    p_pack.set_defaults(func=cmd_pack)

    p_ins = sub.add_parser("inspect", help="Verify and inspect a binary .ong file")
    p_ins.add_argument("--pack", required=True)
    p_ins.set_defaults(func=cmd_inspect)

    p_cmp = sub.add_parser("compile", help="Lazy-compile and cache .ong for a local tokenizer")
    p_cmp.add_argument("--pack", required=True)
    p_cmp.add_argument("--tokenizer", required=True)
    p_cmp.add_argument("--cache-dir", required=True)
    p_cmp.add_argument("--min-n", type=int, default=0)
    p_cmp.add_argument("--max-n", type=int, default=0)
    p_cmp.set_defaults(func=cmd_compile)

    p_q = sub.add_parser("query", help="Run boundary-safe suffix proposal on a prompt")
    p_q.add_argument("--pack", required=True)
    p_q.add_argument("--tokenizer", required=True)
    p_q.add_argument("--cache-dir", required=True)
    p_q.add_argument("--prompt", required=True)
    p_q.add_argument("--max-drafts", type=int, default=4)
    p_q.add_argument("--no-byte-resync", action="store_true")
    p_q.set_defaults(func=cmd_query)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
