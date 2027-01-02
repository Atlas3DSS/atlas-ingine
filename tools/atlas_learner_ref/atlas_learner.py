"""Costed, matched observations and bounded session-local selection. Python 3.10+."""
from collections import deque
import json
import re
from threading import Lock

SCHEMA = "atlas.learner.v1"
FIELDS = ("modality", "task", "architecture", "representation", "metric", "unit",
          "budget", "stage", "anchor", "reference", "challenger")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
MAX = 2**31 - 1


def check(ok):
    if not ok:
        raise ValueError("Invalid learner record")


def integer(n, low=-MAX, high=MAX):
    check(type(n) is int and low <= n <= high)
    return n


def scope_key(scope):
    check(type(scope) is dict and set(scope)==set(FIELDS))
    values = tuple(scope[k] for k in FIELDS)
    check(all(type(v) is str and ID.fullmatch(v) for v in values))
    check(values[-2] != values[-1])
    return values


def cell(record):
    """Labels describe a comparison. Sample gain and tax are in the same unit."""
    check(type(record) is dict and set(record)=={"scope","samples"})
    fixed = scope_key(record["scope"])
    samples = record["samples"]
    check(type(samples) is list and len(samples)<=256)
    seen, rows = set(), []
    for raw in samples:
        check(type(raw) is dict and set(raw)=={"seed","x","y"})
        seed = integer(raw["seed"],0)
        check(seed not in seen)
        seen.add(seed)
        x,y = integer(raw["x"]),integer(raw["y"])
        rows.append(dict(seed=seed,x=x,y=y,net=x-y,gain=max(x,0)+max(-y,0),tax=max(y,0)+max(-x,0)))
    values = [r["net"] for r in rows]
    positive,negative = any(v>0 for v in values),any(v<0 for v in values)
    return dict(schema=SCHEMA,scope=dict(zip(FIELDS,fixed)),samples=rows,support=positive,
                opposition=negative,state=("U","T","F","B")[positive+2*negative],
                floor=min(values,default=None),all_positive=bool(values) and min(values)>0,
                certifies_zero_unknowns=False)


def decode(payload):
    """Validate a complete telemetry cell by recomputing every derived field."""
    check(type(payload) in (bytes,str) and len(payload)<=131072)
    def unique(pairs):
        obj = dict(pairs)
        check(len(pairs)==len(obj))
        return obj
    def reject(_):
        raise ValueError("Expected integer telemetry")
    try:
        value = json.loads(payload,object_pairs_hook=unique,parse_float=reject,parse_constant=reject)
    except RecursionError as exc:
        raise ValueError("Invalid depth") from exc
    check(type(value) is dict and type(value.get("samples")) is list)
    raw = []
    for r in value["samples"]:
        check(type(r) is dict)
        raw.append({k:r.get(k) for k in ("seed","x","y")})
    expected = cell(dict(scope=value.get("scope"),samples=raw))
    # Serialized equality also distinguishes JSON true and 1.
    check(json.dumps(value,sort_keys=True)==json.dumps(expected,sort_keys=True))
    return expected


def room(replay, capture, restore, probes):
    """Positive remaining budget after a cache return, in one caller-defined unit."""
    return integer(replay,0)-sum(integer(x,0) for x in (capture,restore,probes))


def path_delta(scope, seed, steps):
    """Sum paired incremental leg differences over an already aligned path."""
    check(type(steps) is list and 1<=len(steps)<=256)
    x = y = 0
    for step in steps:
        check(type(step) is dict and set(step)=={"dx","dy"})
        x += integer(step["dx"])
        y += integer(step["dy"])
    return cell(dict(scope=scope,samples=[dict(seed=seed,x=x,y=y)]))


class Session:
    """One private session per caller. Only the last bounded sign window is retained."""

    def __init__(self, *, ttl, capacity, confirmations=2, reserve=0, enabled=False):
        self._ttl = integer(ttl,1)
        self._limit = integer(capacity,2,256)
        self._needed = integer(confirmations,2,self._limit)
        self._reserve = integer(reserve,0)
        check(type(enabled) is bool)
        self._lock = Lock()
        self._enabled = enabled
        self._signs = deque(maxlen=self._limit)
        self._clear()

    def _clear(self):
        self._fixed = self._pending = None
        self._last = self._witness = -1
        self._signs.clear()

    def reset(self, *, enabled=False):
        check(type(enabled) is bool)
        with self._lock:
            self._clear()
            self._enabled = enabled

    def __reduce_ex__(self, protocol):
        raise TypeError("Session state cannot be serialized")

    def begin(self, scope, tick, reference, challenger):
        """Decide before observing. A new begin invalidates any unconsumed ticket."""
        with self._lock:
            self._pending = None
            if not self._enabled:
                return reference, None
            fixed = scope_key(scope)
            check(integer(tick,0)>self._last)
            if self._fixed!=fixed:
                self._signs.clear()
                self._witness = -1
            self._fixed, self._last = fixed,tick
            while self._signs and tick-self._signs[0][0]>self._ttl:
                self._signs.popleft()
            eligible = len(self._signs)>=self._needed and all(ok for _,ok in self._signs)
            self._pending = object()
            return (challenger if eligible else reference),self._pending

    def observe(self, ticket, witness, x, y, *, confirmed):
        """A witness is a strictly increasing host observation ID within the fixed scope."""
        with self._lock:
            if not self._enabled or ticket is None or ticket is not self._pending:
                return False
            self._pending = None
            if confirmed is not True:
                return False
            if integer(witness,0)<=self._witness:
                return False
            net = integer(x)-integer(y)
            self._signs.append((self._last,net>self._reserve))
            self._witness = witness
            return True
