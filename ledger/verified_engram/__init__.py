# SPDX-License-Identifier: Apache-2.0
"""Audited SQLite CAS Verified Ledger + mutable n-gram alias index + 1.0x router."""
from __future__ import annotations

import sys
from pathlib import Path

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from engram_ingest import (  # noqa: E402, F401
    QuarantineDecision,
    RawWebSnippet,
    SanitizedCandidate,
    ingest_snippet_batch,
    quarantine_and_extract,
    scan_for_injection,
    scan_for_slop,
)
from engram_router import (  # noqa: E402, F401
    EngramRouter,
    LogprobUncertaintyFeatures,
    ModelLogprobResponse,
    OpenAICompatLogprobClient,
    RouteAnswer,
    calibrate_threshold,
    compute_logprob_uncertainty,
)
from engram_sdk import EngramCoderSDK, UnresolvedVariableError  # noqa: E402, F401
from engram_store import (  # noqa: E402, F401
    CASConflictError,
    EngramRecord,
    EngramStore,
    EngramStoreError,
    GENESIS_HASH,
    ProvenanceError,
    TamperDetectedError,
    extract_ngrams,
    normalize_ngram_key,
)
