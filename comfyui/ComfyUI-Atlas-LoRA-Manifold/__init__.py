# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""Atlas LoRA Cartridge & Manifold Studio — standalone Apache-2.0 ComfyUI custom node pack."""
from __future__ import annotations

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError:
    from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # type: ignore[no-redef]

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
