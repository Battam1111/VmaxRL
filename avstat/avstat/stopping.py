"""The stopping rule: exclude-0 => stop; budget exhausted => say UNDECIDED.

Protocol v0 sec.3, mechanised:

  1. the CS for comparison c excludes 0        -> verdict lands, stop feeding c
  2. budget exhausted, 0 still inside          -> report UNDECIDED, and never
                                                  downgrade that to "no difference"
  3. a stopped comparison does not revive      -> enforced structurally by the
                                                  running intersection in cs.py,
                                                  and `intersect=False` is REFUSED
                                                  here so the rule cannot be
                                                  switched off from the outside

Rule 2 is the one that costs discipline and the one this module refuses to let
you skip: `verdict` has three values, not two, and `undecided` carries the
interval that was still straddling 0 so the reader sees the width instead of
inferring a null.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .cs import CSResult, get_cs

__all__ = ["StopDecision", "stop_rule", "equivalence_rule"]

GREATER = "greater"
LESS = "less"
UNDECIDED = "undecided"
EQUIVALENT = "equivalent"
DIFFERENT = "different"


def _require_intersect(caller: str, cs_kwargs: dict) -> None:
    """Rule 3 ("a stopped comparison does not revive") is not a promise this module
    keeps by itself: it is inherited from the running intersection inside cs.py.
    `intersect=False` in **cs_kwargs silently removes it, and then a comparison can
    exclude 0, be declared stopped, and later contain 0 again -- the docstring's rule 3
    quietly false while the code still reads as if it held.  Refuse instead: a claim
    the caller can switch off with a keyword is not a guarantee.

    (Passing intersect=True is fine and is the default; only the OFF value is refused,
    and the raw CS functions in cs.py remain free to be called either way for study.)
    """
    if "intersect" in cs_kwargs and not cs_kwargs["intersect"]:
        raise ValueError(
            f"{caller}: intersect=False is refused. The running intersection is what "
            "makes rule 3 ('a stopped comparison does not revive') true; without it a "
            "verdict here would not be anytime-valid in the sense documented. Call the "
            "CS function in avstat.cs directly if you want the un-intersected sequence."
        )


@dataclass
class StopDecision:
    verdict: str                 # "greater" | "less" | "undecided"
    stopped: bool
    n_stop: Optional[int]        # 1-indexed observation count at stop, else None
    n_seen: int
    budget: int
    interval: tuple              # CS interval at n_stop (or at budget)
    point: float                 # running mean at n_stop (or at budget)
    null: float
    method: str
    alpha: float
    saved: float                 # fraction of budget not spent
    degenerate: bool = False
    cs: Optional[CSResult] = None
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict, "stopped": self.stopped,
            "n_stop": self.n_stop, "n_seen": self.n_seen,
            "budget": self.budget, "interval": self.interval,
            "point": self.point, "null": self.null, "method": self.method,
            "alpha": self.alpha, "saved": self.saved,
            "degenerate": self.degenerate, "warnings": self.warnings,
        }

    def __str__(self) -> str:
        lo, hi = self.interval
        where = f"n={self.n_stop}" if self.stopped else f"n={self.n_seen} (budget)"
        return (f"[{self.verdict.upper():9s}] {where}  "
                f"CS=({lo:+.4g}, {hi:+.4g})  point={self.point:+.4g}")


def stop_rule(
    x: Sequence[float],
    method: str = "t",
    alpha: float = 0.05,
    budget: Optional[int] = None,
    null: float = 0.0,
    **cs_kwargs,
) -> StopDecision:
    """Walk the stream once, stop the first time the CS excludes `null`.

    x       : the increment stream in the order it would really arrive
              (for a comparison: the per-seed paired differences).
    method  : "t" | "robbins" | "empirical_bernstein", or a callable.
    budget  : the pre-registered max number of observations.  Defaults to
              len(x).  If budget > len(x) the run is reported as reaching only
              n_seen = len(x): the rule never invents data it did not get.

    Only x[:budget] is ever touched, so the decision is a genuine function of
    the data seen up to the stopping time.  Tied-sample degeneracy is handled
    inside t_cs (it reports no-information rather than a collapsed point); the
    `degenerate` field just tells the caller it happened.
    """
    _require_intersect("stop_rule", cs_kwargs)
    a = np.asarray(x, dtype=np.float64).ravel()
    n_total = a.size
    if budget is None:
        budget = n_total
    if budget < 1:
        raise ValueError("stop_rule: budget must be >= 1")
    n_seen = min(budget, n_total)
    a = a[:n_seen]

    fn = get_cs(method)
    cs = fn(a, alpha=alpha, **cs_kwargs)

    excl = cs.excludes(null)
    degen_idx = set(int(i) for i in cs.params.get("degenerate", []))

    hit = np.flatnonzero(excl)
    if hit.size:
        i = int(hit[0])
        n_stop = i + 1
        lo, hi = float(cs.lo[i]), float(cs.hi[i])
        verdict = GREATER if lo > null else LESS
        return StopDecision(
            verdict=verdict, stopped=True, n_stop=n_stop, n_seen=n_seen,
            budget=budget, interval=(lo, hi), point=float(cs.center[i]),
            null=null, method=cs.method, alpha=alpha,
            saved=1.0 - n_stop / float(budget),
            degenerate=bool(degen_idx), cs=cs, warnings=list(cs.warnings),
        )

    i = n_seen - 1
    warns = list(cs.warnings)
    if n_total < budget:
        warns.append(f"budget={budget} but only {n_total} observations supplied")
    return StopDecision(
        verdict=UNDECIDED, stopped=False, n_stop=None, n_seen=n_seen,
        budget=budget, interval=(float(cs.lo[i]), float(cs.hi[i])),
        point=float(cs.center[i]), null=null, method=cs.method, alpha=alpha,
        saved=0.0, degenerate=bool(degen_idx), cs=cs, warnings=warns,
    )


def equivalence_rule(
    x: Sequence[float],
    margin: float,
    method: str = "t",
    alpha: float = 0.05,
    budget: Optional[int] = None,
    null: float = 0.0,
    **cs_kwargs,
) -> StopDecision:
    """Anytime-valid EQUIVALENCE: stop when the CS fits entirely inside +/- margin.

    Protocol v0 sec.4.5 asks an equivalence question ("the grid effect, if any, is
    smaller than one seed-noise unit"), which stop_rule cannot express: stop_rule
    tests difference-from-zero and can only ever fail to reject.  A confidence
    sequence answers equivalence for free and with the SAME time-uniform
    guarantee, because

        CS_n subset of (null-margin, null+margin)  =>  |mu - null| < margin

    holds on the event that mu is in CS_n, whose complement is what alpha bounds.
    No new theory, no second alpha: one CS, read two ways.

    Three verdicts, and the third one is the point:
      "equivalent" : the whole interval fits inside the margin
      "different"  : the interval excludes null (a real difference, checked first)
      "undecided"  : budget exhausted with the interval neither inside nor clear

    margin must be > 0 and fixed BEFORE the data, exactly like alpha.
    """
    if margin <= 0:
        raise ValueError("equivalence_rule: margin must be > 0")
    _require_intersect("equivalence_rule", cs_kwargs)
    a = np.asarray(x, dtype=np.float64).ravel()
    if budget is None:
        budget = a.size
    if budget < 1:
        raise ValueError("equivalence_rule: budget must be >= 1")
    n_seen = min(budget, a.size)
    a = a[:n_seen]

    cs = get_cs(method)(a, alpha=alpha, **cs_kwargs)
    inside = (cs.lo > null - margin) & (cs.hi < null + margin)
    excl = cs.excludes(null)

    hit = np.flatnonzero(inside | excl)
    if hit.size:
        i = int(hit[0])
        lo, hi = float(cs.lo[i]), float(cs.hi[i])
        verdict = DIFFERENT if excl[i] else EQUIVALENT
        return StopDecision(
            verdict=verdict, stopped=True, n_stop=i + 1, n_seen=n_seen,
            budget=budget, interval=(lo, hi), point=float(cs.center[i]),
            null=null, method=cs.method, alpha=alpha,
            saved=1.0 - (i + 1) / float(budget),
            degenerate=bool(cs.params.get("degenerate")), cs=cs,
            warnings=list(cs.warnings),
        )
    i = n_seen - 1
    return StopDecision(
        verdict=UNDECIDED, stopped=False, n_stop=None, n_seen=n_seen,
        budget=budget, interval=(float(cs.lo[i]), float(cs.hi[i])),
        point=float(cs.center[i]), null=null, method=cs.method, alpha=alpha,
        saved=0.0, degenerate=bool(cs.params.get("degenerate")), cs=cs,
        warnings=list(cs.warnings),
    )
