"""vmaxrl.slots -- environment SLOTS: per-lane environment settings passed as program inputs.

CONTRACT.md section 10, amendment A11.  An environment adapter MAY declare a slot schema
(`slot_schema() -> {name: SlotSpec}`) and accept the slot values in `reset_s(rng, slots)` and
`step_s(state, action, slots)`.  The runner (vmaxrl.session) then passes one value per lane as a
RUNTIME ARGUMENT of the compiled program, so different lanes of one grid can run under
different settings and a segment boundary can change them without recompiling.

WHAT THIS MODULE HOLDS
  * SlotSpec            the declaration of one slot (dtype, shape, reference value, bounds)
  * quantize_weights    probabilities -> int32 weights that sum to EXACTLY 2**24
  * sample_index        draw a task index from such weights with integer arithmetic only
                        (task_cdf once per setting, then bucket_cdf: a binary search per draw)
  * bit_diff            count elements whose BITS differ between two pytrees

WHY TASK SAMPLING IS INTEGER-ONLY.  `jax.random.choice(p=...)` takes a floating cumsum of
`p`.  A floating prefix sum can round differently when the weights are a compiled-in
constant (summed on the host at compile time) than when they are a program input (summed on
the device, possibly in a parallel order), so the two paths could pick different tasks.  Here
the weights are int32 summing to 2**24 and the draw is a 24-bit integer, so `cumsum` and the
comparison are exact in every order, on every backend, folded or not.  The 24-bit draw depends
only on the key, never on the weights, so two lanes with the same key and different weights
draw the same integer and only the bucket it falls in differs (common random numbers).

No jax at import time: the host-side helpers are numpy, and the device-side helpers import
jax inside the function.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

WEIGHT_BITS = 24
WEIGHT_TOTAL = 1 << WEIGHT_BITS          # 16_777_216; every weight vector sums to exactly this


@dataclass(frozen=True)
class SlotSpec:
    """One environment slot, seen from ONE environment (no lane or batch axis).

    reference  the value used when a lane does not say otherwise, and the ONLY value the
               evaluation on a frozen reference set uses (session.Grid.evaluate).
    foldable   whether the slot may also be compiled in as a constant (Grid(fold_slots=...)).
               A slot whose folded and passed-in programs were measured to differ bit for bit
               on some backend is declared False, and fold_slots refuses it.
    low/high   inclusive bounds checked on the host before a value enters a program.
    """
    name: str
    dtype: str
    shape: Tuple[int, ...]
    reference: Any
    doc: str = ""
    foldable: bool = True
    low: Optional[float] = None
    high: Optional[float] = None
    kind: str = "value"          # "value" | "weights" (int32, sums to WEIGHT_TOTAL)
    # A slot that must equal a hyperparameter of the LEARNER (work order K4): the runner
    # (session.Grid) fills it in per lane from the algorithm's value of `follows` (the traced
    # per-lane value when that hyperparameter is traced), and refuses, before running, a value
    # set by hand that differs from the learner's, on every lane.  maze_pool's shaping_gamma
    # follows "gamma".
    follows: Optional[str] = None

    def check(self, value) -> np.ndarray:
        """Host-side validation; returns the value as a numpy array of the declared dtype and
        shape.  Raises ValueError with the slot's name on any violation."""
        if self.kind == "weights":
            v = np.asarray(value)
            if v.dtype.kind == "f":
                v = quantize_weights(v)
            v = v.astype(np.int64)
            if v.shape != tuple(self.shape):
                raise ValueError("slot %r: shape %s, expected %s"
                                 % (self.name, v.shape, tuple(self.shape)))
            if (v < 0).any():
                raise ValueError("slot %r: negative weight" % self.name)
            if int(v.sum()) != WEIGHT_TOTAL:
                raise ValueError("slot %r: integer weights must sum to exactly 2**%d = %d, got "
                                 "%d (pass probabilities to have them quantized)"
                                 % (self.name, WEIGHT_BITS, WEIGHT_TOTAL, int(v.sum())))
            return v.astype(np.int32)
        v = np.asarray(value, dtype=self.dtype)
        if v.shape != tuple(self.shape):
            raise ValueError("slot %r: shape %s, expected %s"
                             % (self.name, v.shape, tuple(self.shape)))
        if v.dtype.kind == "f" and not np.all(np.isfinite(v)):
            raise ValueError("slot %r: value %r is not finite" % (self.name, value))
        if self.low is not None and np.any(v < self.low):
            raise ValueError("slot %r: value %r below the lower bound %r"
                             % (self.name, value, self.low))
        if self.high is not None and np.any(v > self.high):
            raise ValueError("slot %r: value %r above the upper bound %r"
                             % (self.name, value, self.high))
        return v


def quantize_weights(p, total: int = WEIGHT_TOTAL) -> np.ndarray:
    """Probabilities (any non-negative vector with a positive sum) -> int32 weights summing to
    EXACTLY `total`, by the largest-remainder method.  Deterministic: ties in the remainder go
    to the lower index.  Computed in float64 on the host."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if p.size == 0 or not np.all(np.isfinite(p)) or (p < 0).any() or p.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero: %r" % (p,))
    exact = p / p.sum() * total
    base = np.floor(exact).astype(np.int64)
    short = int(total - base.sum())
    rem = exact - base
    order = sorted(range(p.size), key=lambda i: (-rem[i], i))
    for i in order[:short]:
        base[i] += 1
    assert int(base.sum()) == total
    return base.astype(np.int32)


def uniform_weights(n: int) -> np.ndarray:
    return quantize_weights(np.ones(n))


# ---- device side ------------------------------------------------------------------------
def draw24(key):
    """The 24-bit integer a key draws for task sampling (uint32 in [0, 2**24)).  Depends on
    the key only."""
    import jax
    import jax.numpy as jnp
    return jax.random.bits(key, (), jnp.uint32) >> jnp.uint32(32 - WEIGHT_BITS)


def bucket(r, weights):
    """The task index a 24-bit draw `r` selects: the number of cumulative weights <= r.
    Integer arithmetic only; zero-weight tasks are never selected.  Same as
    bucket_cdf(r, task_cdf(weights)); a caller that draws many times under the same weights
    computes task_cdf once and calls bucket_cdf."""
    return bucket_cdf(r, task_cdf(weights))


# Binary search (jax.numpy.searchsorted, jax 0.4.35): "scan" is the default and runs
# ceil(log2(P + 1)) halving steps as a lax.scan; "scan_unrolled" is the same halving, written out
# in line (jax's docstring: faster on GPU, longer compile).  Both compare log2(P) cumulative
# weights per draw, never all P.  Unrolled, so the search fuses into the step it is part of.
SEARCH_METHOD = "scan_unrolled"


def task_cdf(weights):
    """int32 cumulative weights, (P,), non-decreasing, ending at 2**24.  O(P): compute it once
    per setting of the weights, not once per draw."""
    import jax.numpy as jnp
    return jnp.cumsum(jnp.asarray(weights).astype(jnp.int32))


def bucket_cdf(r, cdf):
    """bucket() given the cumulative weights: the number of entries of `cdf` that are <= r,
    found by binary search, O(log P).  For a non-decreasing integer cdf this is exactly
    sum(cdf <= r) (tests/test_slots.py compares the two on every boundary)."""
    import jax.numpy as jnp
    return jnp.searchsorted(cdf, jnp.asarray(r).astype(jnp.int32), side="right",
                            method=SEARCH_METHOD).astype(jnp.int32)


def sample_index(key, weights=None, *, cdf=None):
    """-> (index int32, r uint32): r = draw24(key), index = bucket(r, weights).  `weights` is
    int32 of shape (P,) summing to 2**24; or pass cdf=task_cdf(weights) instead, computed once
    for many draws."""
    r = draw24(key)
    if cdf is None:
        cdf = task_cdf(weights)
    return bucket_cdf(r, cdf), r


# ---- comparison -------------------------------------------------------------------------
def _as_bits(x):
    a = np.asarray(x)
    if a.dtype.kind == "f" or a.dtype.kind == "c":
        return a.view({2: np.uint16, 4: np.uint32, 8: np.uint64, 16: np.uint64}[
            a.dtype.itemsize if a.dtype.kind == "f" else a.dtype.itemsize // 2])
    if a.dtype == np.bool_:
        return a.astype(np.uint8)
    return a


def bit_diff(a, b) -> Dict[str, Any]:
    """Compare two pytrees BIT FOR BIT.  Floats are compared as unsigned integers, so +0.0 and
    -0.0 are DIFFERENT and two NaNs with the same payload are equal.

    -> {"leaves": n, "differing_leaves": n, "differing_elements": n,
        "max_abs": float (0.0 when identical; nan when a NaN differs), "first": path or None}"""
    import jax
    la, ta = jax.tree_util.tree_flatten_with_path(a)
    lb, tb = jax.tree_util.tree_flatten_with_path(b)
    if ta != tb:
        raise ValueError("bit_diff: tree structures differ:\n%s\n%s" % (ta, tb))
    out = {"leaves": len(la), "differing_leaves": 0, "differing_elements": 0,
           "max_abs": 0.0, "first": None}
    for (pa, xa), (_, xb) in zip(la, lb):
        xa, xb = np.asarray(xa), np.asarray(xb)
        if xa.shape != xb.shape or xa.dtype != xb.dtype:
            raise ValueError("bit_diff: leaf %s differs in shape/dtype: %s %s vs %s %s"
                             % (jax.tree_util.keystr(pa), xa.shape, xa.dtype,
                                xb.shape, xb.dtype))
        n = int(np.sum(_as_bits(xa) != _as_bits(xb)))
        if n:
            out["differing_leaves"] += 1
            out["differing_elements"] += n
            if out["first"] is None:
                out["first"] = jax.tree_util.keystr(pa)
            if xa.dtype.kind in "fiu":
                d = np.abs(xa.astype(np.float64) - xb.astype(np.float64))
                m = float(np.nanmax(d)) if d.size and not np.all(np.isnan(d)) else float("nan")
                out["max_abs"] = max(out["max_abs"], m) if m == m else float("nan")
    return out


def max_abs_diff(a, b) -> float:
    """Largest absolute difference over all floating leaves (0.0 when identical)."""
    return float(bit_diff(a, b)["max_abs"])
