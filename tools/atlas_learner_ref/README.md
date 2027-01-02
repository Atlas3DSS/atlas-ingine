# Atlas learner comparison

`atlas_learner.py` is a Python 3.10+ standard-library component. Run `python3 -B test_learner.py` in this directory. The six records in `fixtures.json` are synthetic wire examples.

## One matched cell

Call `cell({"scope": fixed, "samples": rows})`. Fixed fields are modality, task, architecture, representation, metric, unit, budget, stage, anchor, reference and challenger. Use short opaque identifiers from a public registry. Never supply user content. The anchor identifies the shared starting condition and evaluation protocol. The reference and challenger must differ. Labels contain 1–64 ASCII letters, digits, underscores, dots or hyphens and begin with a letter or digit.

Supply 0–256 paired samples with distinct seed identifiers. Use integer counts in a common unit. Each x is the improvement before incremental cost. Each y is the additional cost, potentially negative. For example, an archive can save 12 stream bytes and require 756 extra bytes of storage. Its net is −744 bytes. Keep an unpriced cost in a separate comparison. Signed inputs have magnitude at most 2,147,483,647. Seeds are nonnegative in the same range. Use at least 64 bits for intermediate integer results.

`decode(payload)` recomputes all fields of an `atlas.learner.v1` JSON record with duplicate keys and non-integer numbers rejected. A consumer must also verify source authority, actual pairing, budgets and independent endpoints. The schema records arithmetic only.

| Field | Meaning |
|---|---|
| net | x − y |
| gain / tax | max(x,0) + max(−y,0) and max(−x,0) + max(y,0) |
| support / opposition | Any positive / any negative net |
| state | T positive only, F negative only, B both, U neither |
| floor | Minimum net, null with no samples |
| all_positive | At least one sample and strictly positive floor |

The display can derive length with hypot(x,y) and angle with atan2(y,x) / π. Zero length has no angle. For a pivot versus straight continuation, `path_delta` sums paired, non-overlapping increments dx and dy, including the pivot charge exactly once. Difference cumulative snapshots before calling it. Use the same start, horizon and objective for both paths. The whole-path signed result can reverse the first step. A positive result never confers execution authority.

## Optional session-only routing

Create one Session per request context. It starts disabled. The host selects a maximum window, minimum two confirmed observations, a time-to-live in monotone host ticks, and a nonnegative reserve. Use a higher confirmation count for more expensive paths.

```python
s = Session(enabled=True, ttl=8, capacity=4, confirmations=2, reserve=0)
choice, ticket = s.begin(fixed, tick, baseline, alternative)
# After a distinct confirmed paired observation arrives
accepted = s.observe(ticket, observation_id, x, y, confirmed=True)
# On disconnect, replacement or reset
s.reset()
```

Only prior confirmed observations can affect a choice. Every retained net must exceed the reserve. Unconfirmed input, reused observation IDs or stale tickets add no evidence. The host must assign increasing IDs to genuinely new paired observations. Repeating an unchanged probe is one observation. A new begin cancels the preceding ticket. Index by host time even when a child resumes at an earlier local step. Change the anchor when conditions change. A scope change clears memory. Expiry is checked on the next decision. Reset drops evidence and disables the session by default. No checkpoint, prompt, media, model update, transport, logging or disk persistence is performed. The host must prevent logging and dispose of the session. Logical reset does not guarantee physical memory erasure.

`room(replay, capture, restore, probes)` calculates remaining cost in a single unit. Only use a counterfactual prefix cost when the prefix really would have to be reconstructed. Pay for missed cache uses in a separate retention budget. The caller controls when routing is enabled. No evidence is automatically shared across contexts or modalities.
