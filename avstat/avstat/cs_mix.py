"""avstat.cs_mix -- v0.3 SEQUENTIAL BOUNDARY: a rho-MIXTURE t-CS that becomes finite earlier.

STATUS: IN A TWO-WINDOW DUAL-REPORT TRANSITION (driver's ruling, 2026-08-10).  Superseded
the previous header, which read "IMPLEMENTED, NOT ADOPTED -- nothing in avstat calls this
module"; `dual.py` now calls it, and `run_all.py` now gates it.  What has NOT changed: this
is not the protocol's boundary.  `cs.py` is still untouched and `t_cs` still arbitrates at
every n where it is finite (n >= 5).  Below that the incumbent is unbounded, so this module
leads by default rather than by promotion -- it is not overruling anything, it is speaking
where the incumbent says nothing.  Full promotion requires two windows of zero conflicts and
Captain ratification; see `dual.py` and STAT_PROTOCOL section 6.

------------------------------------------------------------------------------------------
THE SYMPTOM
------------------------------------------------------------------------------------------
`t_cs` reports (-inf, +inf) -- "no information yet" -- until n is large enough.  Measured
from its own algebra at alpha=0.05, rho=1: the interval is unbounded for n <= 4 and first
becomes finite at **n = 5**.  (The work order said n <= 3; the code and its docstring say
n <= 4, and the arithmetic below reproduces the code.  Recorded because a premise that is
off by one is still off.)

That is not a bug -- with unknown variance, unknown scale, and no boundedness assumption,
three points genuinely cannot support an anytime-valid claim, and saying so out loud is the
honest behaviour.  But it does make early stopping inoperative in exactly the regime the
campaigns live in (n = 3..8 seeds), so the question worth asking is not "how do we make it
say something anyway" but "is the WIDTH being spent where we need it".

------------------------------------------------------------------------------------------
WHERE THE WIDTH ACTUALLY GOES, AND THE ONE FREE PARAMETER
------------------------------------------------------------------------------------------
t_cs mixes over theta ~ N(0, 1/rho) with sigma carrying the right-Haar prior.  Its interval
is finite exactly when

    n > kappa_n (n + rho),      kappa_n := 1 - (alpha^2 rho / (n + rho))^(1/n)

and `rho` is a FREE DESIGN CONSTANT: any value fixed BEFORE seeing data preserves Ville's
inequality exactly, because the martingale property holds for every rho > 0.  So retuning
rho costs nothing in validity; it only moves power between small n and large n.  Scanned at
alpha = 0.05 (see `first_finite_n`, which recomputes this rather than quoting it):

    rho = 1.00 (today's default)   first finite n = 5     width coefficient 1.890
    rho = 0.20                     first finite n = 4     width coefficient 1.985
    rho = 0.05                     first finite n = 3     width coefficient 4.219

Lowering rho buys earlier finiteness and pays in width at that n.  Which trade is right
depends on n -- which is precisely what an anytime-valid method is not supposed to require
you to know in advance.

------------------------------------------------------------------------------------------
SELECTION: MIXTURE e-PROCESS.  GROUP-SEQUENTIAL REJECTED, WITH REASONS
------------------------------------------------------------------------------------------
The work order offered group-sequential or a mixture e-process.  This module is the mixture,
and the group-sequential option is rejected on two structural grounds, neither of them taste:

  1. IT NEEDS AN n_max AND A FIXED LOOK SCHEDULE.  O'Brien-Fleming / Pocock spend alpha
     across a pre-committed number of analyses.  This project's n is not chosen by the
     analyst: it is chosen by how long the instance survives.  The B-track autopsy of
     2026-08-10 put a number on that -- the pods die on what looks like a ~24 h lease, and
     three of them died with the campaign unfinished.  A method that requires committing to
     n_max in advance is the wrong shape for a substrate that ends the experiment for you.
  2. IT WOULD DOWNGRADE THE GUARANTEE.  The whole protocol here is anytime-valid via
     Ville's inequality: any stopping rule, any peeking, no penalty.  Group-sequential gives
     validity only at the planned looks.  Trading a strictly stronger guarantee for a
     narrower interval is not an improvement, and it would silently invalidate every
     "we looked and stopped" decision the protocol already permits.

THE CONSTRUCTION, and why it needs no alpha-splitting.  A convex combination of nonnegative
martingales that each start at 1 is itself a nonnegative martingale starting at 1:

    E_n^mix(mu) = sum_j w_j E_n^(rho_j)(mu),        w_j > 0,  sum_j w_j = 1

so Ville applies to E^mix directly and CS_n = {mu : E_n^mix(mu) < 1/alpha} is an
anytime-valid (1-alpha) confidence sequence.  This is the standard method-of-mixtures
argument applied one level up, and it is why the grid costs no Bonferroni correction --
a point worth being explicit about, since splitting alpha over three rhos would have thrown
away most of what the grid buys.

WHAT THE MIXTURE INHERITS.  Since E^mix >= w_j E^(rho_j) for each j, E^mix(mu) < 1/alpha
implies E^(rho_j)(mu) < 1/(w_j alpha).  So the mixture is contained in every component's CS
run at the widened level w_j*alpha, hence in their intersection, and it is BOUNDED as soon as
any single component is bounded at its widened level.  Concretely: the small-rho component
supplies finiteness at n = 3, the rho = 1 component supplies tightness once n grows, and no
one has to choose between them beforehand.  The price is honest and local: each component is
effectively run at w_j*alpha rather than alpha, which is why the n = 3 interval is wide
rather than free.

THE TIE RULE IS INHERITED DELIBERATELY.  A zero-spread time reports (-inf, +inf), exactly as
t_cs does, for exactly the reason recorded in its docstring: the literal point interval is
catastrophic on tied RL scores and drove ever-escape to ~0.90 at a nominal 0.05.  Widening
any CS_m only shrinks the escape event, so this is validity-preserving.  Re-deriving that
lesson here would have been a way to re-acquire the bug.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from .cs import CSResult, _prep

__all__ = ["mix_t_cs", "first_finite_n", "DEFAULT_RHO_GRID", "DEFAULT_WEIGHTS"]

# The pre-registered grid.  Chosen from the scan in the docstring: one rho per "first finite
# n" rung at alpha=0.05 (n=3, n=4, n=5), so the mixture covers the whole small-n range the
# campaigns actually run in.  Equal weights, because there is no evidence to justify an
# unequal prior over them and an invented weighting would be a settings-without-derivation.
DEFAULT_RHO_GRID: Tuple[float, ...] = (0.05, 0.20, 1.00)
DEFAULT_WEIGHTS: Tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def _kappa(n: int, rho: float, alpha: float) -> float:
    return 1.0 - (alpha * alpha * rho / (n + rho)) ** (1.0 / n)


def first_finite_n(rho: float, alpha: float = 0.05, n_max: int = 200) -> Optional[int]:
    """The smallest n at which a single-rho t-CS is bounded.  RECOMPUTED, not quoted:
    the numbers in this module's docstring come from calling this."""
    for n in range(1, n_max + 1):
        if n > _kappa(n, rho, alpha) * (n + rho):
            return n
    return None


def _halfwidth_single(n: int, V: float, rho: float, alpha: float) -> float:
    """Half-width of the single-rho t-CS at time n with within-sample scatter V.

        mu in xbar_n +/- sqrt( kappa (n+rho) V / ( n (n - kappa (n+rho)) ) )

    Returns +inf when the denominator is non-positive, i.e. "no information yet"."""
    kap = _kappa(n, rho, alpha)
    denom = n * (n - kap * (n + rho))
    if denom <= 0.0:
        return np.inf
    return float(np.sqrt(kap * (n + rho) * V / denom))


def mix_t_cs(
    x: Sequence[float],
    alpha: float = 0.05,
    rho_grid: Sequence[float] = DEFAULT_RHO_GRID,
    weights: Optional[Sequence[float]] = None,
    intersect: bool = True,
) -> CSResult:
    """Scale-invariant t-CS mixed over a grid of rho.  Anytime-valid at level alpha.

    IMPLEMENTATION NOTE, and the one place this is an approximation.  The exact mixture
    boundary solves  sum_j w_j E_n^(rho_j)(mu) = 1/alpha  for mu, which has no closed form.
    This returns the UNION-OF-WIDENED-COMPONENTS bound

        CS_n  =  intersection_j  { single-rho CS at level w_j * alpha }

    which, by the inequality in the module docstring, CONTAINS the exact mixture CS.  A
    superset of a valid CS is a valid CS (widening only shrinks the escape event), so this is
    conservative in the safe direction -- it can only under-reject, never over-reject.  It is
    also the reason the interval is a touch wider than the exact mixture would be; buying
    that back needs a root-find per time step and is not worth it until someone shows the
    width matters at a decision boundary.
    """
    a = _prep(x)
    n = a.size
    w = np.asarray(DEFAULT_WEIGHTS if weights is None else weights, dtype=np.float64)
    rg = np.asarray(rho_grid, dtype=np.float64)
    if w.size != rg.size:
        raise ValueError("mix_t_cs: %d weights for %d rhos" % (w.size, rg.size))
    if np.any(w <= 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("mix_t_cs: weights must be positive and sum to 1")
    if np.any(rg <= 0):
        raise ValueError("mix_t_cs: every rho must be > 0")

    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    center = np.empty(n)
    degenerate = []

    # V_n by the SHIFTED-data form, for the large-offset accuracy reason cs.t_cs documents.
    y = a - a[0]
    for i in range(n):
        m = i + 1
        yb = y[: m].mean()
        V = float(np.sum((y[: m] - yb) ** 2))
        xbar = float(a[: m].mean())
        center[i] = xbar
        if V <= 0.0:
            # Tie rule, inherited verbatim from t_cs -- see the module docstring.
            degenerate.append(m)
            continue
        half = min(_halfwidth_single(m, V, float(rg[j]), float(alpha * w[j]))
                   for j in range(rg.size))
        if np.isfinite(half):
            lo[i], hi[i] = xbar - half, xbar + half

    if intersect:
        # CS_n^cap: running intersection.  A CS is valid at every n, so intersecting across
        # time is free and never invalid.
        run_lo, run_hi = -np.inf, np.inf
        for i in range(n):
            run_lo = max(run_lo, lo[i])
            run_hi = min(run_hi, hi[i])
            lo[i], hi[i] = run_lo, run_hi

    warnings = []
    if degenerate:
        warnings.append("zero within-sample spread at n=%s: reported (-inf, +inf) rather "
                        "than a point interval (tie rule, see docstring)" % degenerate)
    return CSResult(
        lo=lo, hi=hi, center=center, method="mix_t_cs", alpha=float(alpha), n=n,
        params={"rho_grid": [float(r) for r in rg], "weights": [float(v) for v in w],
                "degenerate": degenerate, "intersect": bool(intersect),
                "bound": "union-of-widened-components (conservative superset of the "
                         "exact mixture)"},
        warnings=warnings)
