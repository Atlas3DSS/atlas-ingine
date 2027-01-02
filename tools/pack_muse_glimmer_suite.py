#!/usr/bin/env python3
"""Atlas3D Muse-Glimmer-1.5-30B suite packager & model-card generator (Apache-2.0).

Packages verified lossless Atlas INGPACK1 & GGUF artifacts for Hugging Face publication under
Atlas3D/Muse-Glimmer-1.5-30B-*, preserving upstream Apache-2.0 LICENSE, NOTICE, USAGE_POLICY.md
attribution, SHA256SUMS.txt, preflight telemetry JSON, and empirical hardware receipts.

Never re-quantizes Meta's QAD fractional_q4 (gs=256) weights from dequantized floats (avoids
the +3.1..+3.7% PPL penalty documented in qat_quantization_spec.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(stage_dir: Path) -> Path:
    lines: list[str] = []
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(stage_dir).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    out = stage_dir / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def render_model_card(
    *,
    repo_id: str,
    variant_label: str,
    upstream_repo: str,
    upstream_rev: str,
    format_summary: str,
    telemetry: dict[str, Any],
    benchmarks: dict[str, Any],
    files_table: list[tuple[str, str, str]],
) -> str:
    rows = "\n".join(f"| `{name}` | {size} | `{sha[:16]}...` |" for name, size, sha in files_table)
    bench_json = json.dumps(benchmarks, indent=2)
    tel_json = json.dumps(telemetry, indent=2)
    return f"""---
license: apache-2.0
base_model:
  - meta-models/Muse-Glimmer-1.5-30B
  - {upstream_repo}
tags:
  - atlas-ingine
  - muse-glimmer
  - ingpack1
  - dflash2
  - hybrid-kv
  - quantized
pipeline_tag: image-text-to-text
---

# {repo_id}

{variant_label} packaged for native [`atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) inference.

## Upstream Attribution & License

- **Upstream source**: [`{upstream_repo}`](https://huggingface.co/{upstream_repo}) @ revision `{upstream_rev}` (Meta Superintelligence Labs).
- **License**: Apache License 2.0 (see `LICENSE` and `NOTICE`). Model artifacts remain subject to upstream `USAGE_POLICY.md`.
- **Format**: {format_summary}
- **Zero-Requantization Invariant**: Preserves Meta's exact QAD quantization grid bit-for-bit without re-quantizing from dequantized weights (avoiding the +3.1% to +3.7% PPL regression noted in upstream `qat_quantization_spec.json`).

## Included Files

| File | Size | SHA-256 (prefix) |
| --- | --- | --- |
{rows}

Full SHA-256 digests are recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt).

## Usage with `atlas-ingine`

```bash
ingine-serve --engine \\
  --model-dir ./ \\
  --kv-hybrid-policy global_q4_local_bf16 \\
  --draft-speculative-dflash2 ./assistant \\
  --reasoning-budget 2048 \\
  --port 8003
```

## Measured Hardware Verification

```json
{bench_json}
```

## Preflight Telemetry (`atlas-muse-glimmer-telemetry/v1`)

```json
{tel_json}
```
"""


def stage_ingpack_repo(
    *,
    ingine_pack_bin: Path,
    src_model_dir: Path,
    src_assistant_dir: Path | None,
    stage_dir: Path,
    repo_id: str,
    variant_label: str,
    upstream_repo: str,
    upstream_rev: str,
    format_summary: str,
    license_src: Path,
    notice_src: Path,
    telemetry: dict[str, Any],
    benchmarks: dict[str, Any],
) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    # Pack backbone safetensors into 2 MiB-aligned INGPACK1 flat mmap pack
    out_pack = stage_dir / "model.ingpack"
    subprocess.run([str(ingine_pack_bin), "build", str(src_model_dir), str(out_pack)], check=True)
    subprocess.run([str(ingine_pack_bin), "inspect", str(out_pack), "--verify"], check=True)

    # Copy non-weight metadata/tokenizer/policy files verbatim
    for fn in [
        "config.json",
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "packed_quant_config.json",
        "qat_quantization_spec.json",
        "hf_quant_config.json",
        "USAGE_POLICY.md",
        "LICENSE",
    ]:
        src = src_model_dir / fn
        if src.is_file():
            shutil.copy2(src, stage_dir / fn)
    if not (stage_dir / "LICENSE").exists() and license_src.is_file():
        shutil.copy2(license_src, stage_dir / "LICENSE")
    if notice_src.is_file():
        shutil.copy2(notice_src, stage_dir / "NOTICE")

    # Pack optional DFlash-2 assistant into assistant/model.ingpack + metadata
    if src_assistant_dir is not None and src_assistant_dir.is_dir():
        ast_dir = stage_dir / "assistant"
        ast_dir.mkdir(parents=True)
        ast_pack = ast_dir / "model.ingpack"
        subprocess.run([str(ingine_pack_bin), "build", str(src_assistant_dir), str(ast_pack)], check=True)
        subprocess.run([str(ingine_pack_bin), "inspect", str(ast_pack), "--verify"], check=True)
        for fn in ["config.json", "packed_quant_config.json", "hf_quant_config.json", "LICENSE"]:
            src = src_assistant_dir / fn
            if src.is_file():
                shutil.copy2(src, ast_dir / fn)

    (stage_dir / "preflight_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    (stage_dir / "verified_benchmarks.json").write_text(json.dumps(benchmarks, indent=2) + "\n", encoding="utf-8")

    files_table: list[tuple[str, str, str]] = []
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(stage_dir).as_posix()
        sz_mb = p.stat().st_size / (1024.0 * 1024.0)
        sz_str = f"{sz_mb / 1024.0:.2f} GiB" if sz_mb >= 1024.0 else f"{sz_mb:.2f} MiB"
        files_table.append((rel, sz_str, sha256_file(p)))

    card = render_model_card(
        repo_id=repo_id,
        variant_label=variant_label,
        upstream_repo=upstream_repo,
        upstream_rev=upstream_rev,
        format_summary=format_summary,
        telemetry=telemetry,
        benchmarks=benchmarks,
        files_table=files_table,
    )
    (stage_dir / "README.md").write_text(card, encoding="utf-8")
    write_sha256sums(stage_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage Atlas3D Muse-Glimmer-1.5-30B INGPACK1 HF release directory")
    ap.add_argument("--ingine-pack", type=Path, required=True)
    ap.add_argument("--src-model", type=Path, required=True)
    ap.add_argument("--src-assistant", type=Path, default=None)
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--variant-label", required=True)
    ap.add_argument("--upstream-repo", required=True)
    ap.add_argument("--upstream-rev", required=True)
    ap.add_argument("--format-summary", required=True)
    ap.add_argument("--license", type=Path, required=True)
    ap.add_argument("--notice", type=Path, required=True)
    ap.add_argument("--telemetry-json", type=Path, required=True)
    ap.add_argument("--benchmarks-json", type=Path, required=True)
    args = ap.parse_args(argv)

    telemetry = json.loads(args.telemetry_json.read_text(encoding="utf-8"))
    benchmarks = json.loads(args.benchmarks_json.read_text(encoding="utf-8"))
    stage_ingpack_repo(
        ingine_pack_bin=args.ingine_pack,
        src_model_dir=args.src_model,
        src_assistant_dir=args.src_assistant,
        stage_dir=args.stage_dir,
        repo_id=args.repo_id,
        variant_label=args.variant_label,
        upstream_repo=args.upstream_repo,
        upstream_rev=args.upstream_rev,
        format_summary=args.format_summary,
        license_src=args.license,
        notice_src=args.notice,
        telemetry=telemetry,
        benchmarks=benchmarks,
    )
    print(f"STAGED_OK: {args.stage_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
