#!/usr/bin/env python3
"""Convert a binary SPIR-V file into a C++ header containing a uint32_t word array."""

import struct
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <input.spv> <output.h> <symbol_name>", file=sys.stderr)
        return 2
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    symbol = sys.argv[3]

    data = in_path.read_bytes()
    if len(data) == 0 or (len(data) % 4) != 0:
        raise ValueError(f"Invalid SPIR-V byte length {len(data)} in {in_path}")

    words = struct.unpack(f"<{len(data) // 4}I", data)
    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"inline constexpr std::uint32_t {symbol}[] = {{",
    ]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
        lines.append(f"  {chunk},")
    lines.append("};")
    lines.append(f"inline constexpr std::size_t {symbol}_size_bytes = sizeof({symbol});")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
