"""Quantile confidence sequences: bands uniform over BOTH time and quantile level.

Why this module exists.  cs.py estimates a MEAN.  A gate built on it can only
ever say "the average moved"; a change that reshapes the distribution while
holding the mean (a fatter p99 step time, a bimodal return, a tail that grew
while the body shrank) passes it untouched.  Calling such a gate a
"distribution gate" is a naming error, and this module is the repair: it
estimates the whole CDF, with one radius that is valid simultaneously at every
time AND every quantile level.

    P( exists t >= t_min, exists x :  |F(x) - F_t(x)| > r(t) )  <=  alpha.   (**)

(**) is strictly stronger than (*) in cs.py in one direction (it constrains
every quantile at once, not one functional) and weaker in another (it says
nothing about a mean that is not a quantile functional -- an unbounded tail can
move the mean without moving any fixed quantile).  The two are complements, not
replacements; the distribution gate should read both.

Two radii are ported, both from Howard & Ramdas, "Sequential estimation of
quantiles with applications to A/B-testing and best-arm identification"
(arXiv:1906.09712), as implemented in confseq's src/confseq/uniform_boundaries.h:

    empirical_process_lil_radius   Theorem 2.  Radius CONSTANT in the quantile
                                   level, hence literally a time-uniform
                                   Kolmogorov-Smirnov band (confseq README
                                   sec. "Quantile bounds" says so explicitly).
                                   Two tuning constants, one of them (A) with a
                                   measured optimum -- see tests.
    double_stitching_radius        Theorem 3.  Radius VARIES with the quantile
                                   level, tighter at extreme quantiles, at the
                                   cost of three more shape parameters.

Both are transcriptions, not derivations: every constant below is recalled from
that source and is therefore SUSPECT until measured.  tests/test_quantile.py is
the arbiter -- it re-derives the tuning constant from its own defining equation,
measures the realised ever-escape rate under continuous monitoring, and runs a
shrunken-radius mutant that MUST break, so a silently-too-small radius cannot
pass as a green suite.

WHAT IS NOT CLAIMED.  The sup-over-x (Kolmogorov-Smirnov) reading is offered for
the LIL radius ONLY, because that is the reading the source states for it.  The
double-stitching radius depends on the quantile level, so a sup over x would be
a combination this module has no citation for; it is available for a FIXED
quantile level, which is the usage confseq's own demo/quantiles.py shows, and
refused for the KS reading.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "QuantileCSResult",
    "BandDecision",
    "zeta",
    "empirical_process_lil_radius",
    "double_stitching_radius",
    "quantile_cs",
    "quantile_band",
]

DIFFERENT = "different"
EQUIVALENT = "equivalent"
UNDECIDED = "undecided"


# ---------------------------------------------------------------------------
# 0. Riemann zeta, because double_stitching needs zeta(s) and scipy is not a
#    dependency of this package (README: "numpy only").
# ---------------------------------------------------------------------------

# B_2, B_4, ..., B_14.
_BERNOULLI_2K = (
    1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0,
    5.0 / 66.0, -691.0 / 2730.0, 7.0 / 6.0,
)


def zeta(s: float, n_terms: int = 24, n_corr: int = 7) -> float:
    """Riemann zeta by Euler-Maclaurin.  Exact-ish for s > 1; raises otherwise.

        zeta(s) = sum_{n<N} n^-s  +  N^(1-s)/(s-1)  +  N^-s/2
                  + sum_{k=1..K} B_2k/(2k)! * (s)_{2k-1} * N^(-s-2k+1),

    with (s)_m = s(s+1)...(s+m-1).  The direct series alone is useless here: the
    one value this module actually needs is zeta(1.4), whose terms decay like
    n^-1.4, so reaching 1e-15 by summation would take ~1e26 terms.  The
    correction sum is the whole content of this function and the test gates it
    against the closed forms zeta(2) = pi^2/6, zeta(4) = pi^4/90, zeta(6) =
    pi^6/945, plus a truncated mutant that must fail.
    """
    if s <= 1.0:
        raise ValueError(f"zeta: needs s > 1 (the series diverges at s=1); got {s}")
    N = int(n_terms)
    if N < 2:
        raise ValueError("zeta: n_terms must be >= 2")
    n = np.arange(1, N, dtype=np.float64)
    total = float(np.sum(n ** (-s)))
    total += N ** (1.0 - s) / (s - 1.0)
    total += 0.5 * N ** (-s)
    poch = 1.0
    fact = 1.0
    for k in range(1, min(int(n_corr), len(_BERNOULLI_2K)) + 1):
        # (s)_{2k-1}: extend the previous (s)_{2k-3} by two more factors
        if k == 1:
            poch = s
        else:
            poch *= (s + 2 * k - 3) * (s + 2 * k - 2)
        fact *= (2 * k - 1) * (2 * k) if k > 1 else 2.0
        total += _BERNOULLI_2K[k - 1] / fact * poch * N ** (-(s + 2 * k - 1))
    return float(total)


# ---------------------------------------------------------------------------
# 1. Empirical-process LIL radius (Howard & Ramdas Thm 2)
# ---------------------------------------------------------------------------

def _lil_error(C: float, eta: float, A: float) -> float:
    """confseq's error_bound(C, eta): the alpha this (C, A) pair actually buys."""
    if C <= 0.0 or eta <= 1.0:
        return math.inf
    inner = A - math.sqrt(2.0 * (eta - 1.0) / C)
    if inner <= 0.0:
        return math.inf
    gamma_sq = 2.0 / eta * inner * inner
    if gamma_sq <= 1.0:
        return math.inf
    return 4.0 * math.exp(-gamma_sq * C) * (1.0 + 1.0 / ((gamma_sq - 1.0) * math.log(eta)))


def _lil_eta_upper(C: float, A: float) -> float:
    """Largest eta worth scanning: the root of sqrt(eta/2) + sqrt(2(eta-1)/C) = A.

    Beyond it gamma_sq <= 1 and the error bound is vacuous.  f is increasing,
    f(1) = 1/sqrt(2) - A < 0 (this is exactly why the source asserts
    A > 1/sqrt(2)) and f(2A^2) = A + sqrt(2(2A^2-1)/C) > 0, so the bracket is
    guaranteed and plain bisection is enough.
    """
    lo, hi = 1.0, 2.0 * A * A
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.sqrt(mid / 2.0) + math.sqrt(2.0 * (mid - 1.0) / C) - A < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _lil_min_error(C: float, A: float, n_grid: int = 4000) -> float:
    """min over eta of _lil_error(C, ., A).

    confseq uses Boost's brent_find_minima, which presumes unimodality on the
    bracket.  Replaced here by a dense scan plus a golden-section refinement:
    the objective is +inf at BOTH ends of (1, eta_upper) -- at eta -> 1 through
    the 1/log(eta) factor, at eta -> eta_upper through gamma_sq -> 1 -- so a
    scan cannot miss the interior minimum, and it does not depend on a
    unimodality assumption this module has not proved.

    Bias direction, stated because it is the one that matters: a minimiser that
    OVERSHOOTS the true minimum makes the C solved below too SMALL, hence the
    radius too small, hence the guarantee optimistic.  The refinement runs to
    1e-13 on a smooth function, and the realised escape rate is measured
    directly in tests/test_quantile.py rather than inferred from this note.
    """
    eu = _lil_eta_upper(C, A)
    grid = np.linspace(1.0, eu, n_grid + 2)[1:-1]
    vals = np.array([_lil_error(C, float(e), A) for e in grid])
    if not np.any(np.isfinite(vals)):
        return math.inf
    i = int(np.argmin(vals))
    lo = float(grid[max(i - 1, 0)])
    hi = float(grid[min(i + 1, grid.size - 1)])
    # golden section on [lo, hi]
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(200):
        if _lil_error(C, c, A) < _lil_error(C, d, A):
            b = d
        else:
            a = c
        c, d = b - gr * (b - a), a + gr * (b - a)
        if b - a < 1e-13:
            break
    return min(float(vals[i]), _lil_error(C, 0.5 * (a + b), A))


_LIL_C_CACHE: dict = {}


def lil_optimal_C(alpha: float, A: float = 0.85) -> float:
    """Solve min_eta error_bound(C, eta) = alpha for C.  Cached per (alpha, A).

    The error bound is strictly decreasing in C (C enters as exp(-gamma_sq * C)
    with gamma_sq itself increasing in C), so the root is unique and bisection
    after a doubling bracket is exact to machine precision.  confseq reaches the
    same root with Boost's bracket_and_solve_root from a guess of 5.0.
    """
    key = (round(float(alpha), 15), round(float(A), 15))
    if key in _LIL_C_CACHE:
        return _LIL_C_CACHE[key]
    if not (0.0 < alpha < 1.0):
        raise ValueError("lil_optimal_C: need 0 < alpha < 1")
    if A <= 1.0 / math.sqrt(2.0):
        raise ValueError(
            f"lil_optimal_C: need A > 1/sqrt(2) = {1/math.sqrt(2):.6f} (below it the "
            "error bound is vacuous for every eta); got A=" + repr(A)
        )
    lo, hi = 5.0, 5.0
    while _lil_min_error(lo, A) < alpha:
        lo /= 2.0
        if lo < 1e-6:
            raise RuntimeError("lil_optimal_C: could not bracket C from below")
    while _lil_min_error(hi, A) > alpha:
        hi *= 2.0
        if hi > 1e9:
            raise RuntimeError("lil_optimal_C: could not bracket C from above")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _lil_min_error(mid, A) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    C = 0.5 * (lo + hi)
    _LIL_C_CACHE[key] = C
    return C


def empirical_process_lil_radius(
    t, alpha: float = 0.05, t_min: float = 1.0, A: float = 0.85
):
    """Radius in QUANTILE space, constant across quantile level (Thm 2).

        r(t) = A * sqrt( ( ln(1 + ln(t/t_min)) + C(alpha, A) ) / t ),   t >= t_min
        r(t) = +inf                                                     t <  t_min

    t may be a scalar or an array.  The +inf below t_min is not a defect: it is
    the same honesty as t_cs reporting R below n=5.  A band that says nothing is
    correct; a band that says something it cannot support is not.

    t_min is a DECLARATION, not a default: it names the sample size at which you
    want the band tightest, and it must be fixed before the data (F-16).  At
    t = t_min the log-log term vanishes and r = A*sqrt(C/t_min), the tightest the
    band ever is relative to sqrt(t); the price of a small t_min is a wider band
    later, and vice versa.  Choosing it after seeing the data converts a
    time-uniform guarantee into a fixed-sample one with extra steps.

    A = 0.85 is confseq's default.  It is NOT a free choice: the module measures
    the radius as a function of A (tests/test_quantile.py, part Q3) and reports
    where the minimum actually sits, so the constant is either confirmed
    near-optimal or flagged.
    """
    if t_min < 1.0:
        raise ValueError("empirical_process_lil_radius: t_min must be >= 1")
    C = lil_optimal_C(alpha, A)
    tt = np.asarray(t, dtype=np.float64)
    out = np.full(tt.shape, np.inf, dtype=np.float64) if tt.ndim else np.float64(np.inf)
    ok = tt >= t_min
    if tt.ndim == 0:
        if not bool(ok):
            return float(np.inf)
        return float(A * math.sqrt((math.log(1.0 + math.log(float(tt) / t_min)) + C) / float(tt)))
    out[ok] = A * np.sqrt((np.log(1.0 + np.log(tt[ok] / t_min)) + C) / tt[ok])
    return out


# ---------------------------------------------------------------------------
# 2. Double-stitching radius (Howard & Ramdas Thm 3)
# ---------------------------------------------------------------------------

def double_stitching_radius(
    quantile_p: float, t, alpha: float = 0.05, t_opt: float = 1.0,
    delta: float = 0.5, s: float = 1.4, eta: float = 2.0,
):
    """Radius on the COUNT scale (divide by t for quantile space), varying with p.

    Transcribed from confseq DoubleStitchingBound::operator():

        T   = max(t, t_opt)
        r   = p                                    if p >= 1/2
            = min(1/2, expit(logit(p) + 2*delta*sqrt(t_opt*eta/T)))   if p < 1/2
        v   = r(1-r)
        j   = sqrt(T/t_opt) * |logit(p)| / (2 delta) + 1
        L   = s*ln(ln(eta*T/t_opt)) + s*ln(j)
              + ln( 2*zeta(s)*(2*zeta(s)+1) / (alpha * ln(eta)^s) )
        k1  = (eta^(1/4) + eta^(-1/4)) / sqrt(2)
        k2  = (sqrt(eta) + 1)/2
        c   = (1-2p)/3,   term2 = k2*c*L
        b   = delta*sqrt(eta*T*v/t_opt) + sqrt(k1^2 * v * T * L + term2^2) + term2

    The p-dependence is the point: v = r(1-r) shrinks at extreme p, so the band
    is tighter in the tails than the constant-radius LIL band -- which is exactly
    where a p99 step-time gate needs it.  The price is three more shape
    parameters (delta, s, eta) that the LIL bound does not have, and a radius
    that is no longer a KS band (see the module docstring: the sup-over-x reading
    is refused for this radius).

    t_opt, like t_min above, is a PRE-REGISTERED declaration of where the band
    should be tightest.  L can go non-positive for absurd parameter combinations
    (its leading term s*ln(ln(eta*T/t_opt)) is negative near T = t_opt); the
    radius is then reported as +inf, i.e. no information, rather than as a
    silently complex number.
    """
    if not (0.0 < quantile_p < 1.0):
        raise ValueError("double_stitching_radius: need 0 < quantile_p < 1")
    if t_opt < 1.0:
        raise ValueError("double_stitching_radius: t_opt must be >= 1")
    if delta <= 0.0 or s <= 1.0 or eta <= 1.0:
        raise ValueError("double_stitching_radius: need delta > 0, s > 1, eta > 1")

    p = float(quantile_p)
    tt = np.asarray(t, dtype=np.float64)
    scalar = tt.ndim == 0
    T = np.maximum(np.atleast_1d(tt), t_opt)

    logit_p = math.log(p / (1.0 - p))
    if p >= 0.5:
        r = np.full(T.shape, p)
    else:
        r = np.minimum(0.5, 1.0 / (1.0 + np.exp(-(logit_p + 2.0 * delta
                                                  * np.sqrt(t_opt * eta / T)))))
    v = r * (1.0 - r)
    j = np.sqrt(T / t_opt) * abs(logit_p) / (2.0 * delta) + 1.0
    zs = zeta(s)
    L = (s * np.log(np.log(eta * T / t_opt)) + s * np.log(j)
         + math.log(2.0 * zs * (2.0 * zs + 1.0) / (alpha * math.log(eta) ** s)))
    k1 = (eta ** 0.25 + eta ** -0.25) / math.sqrt(2.0)
    k2 = (math.sqrt(eta) + 1.0) / 2.0
    cp = (1.0 - 2.0 * p) / 3.0
    term2 = k2 * cp * L
    with np.errstate(invalid="ignore"):
        b = (delta * np.sqrt(eta * T * v / t_opt)
             + np.sqrt(k1 * k1 * v * T * L + term2 * term2) + term2)
    b = np.where(L > 0.0, b, np.inf)
    b = np.where(np.isfinite(b), b, np.inf)
    return float(b[0]) if scalar else b


# ---------------------------------------------------------------------------
# 3. One-sample quantile CS
# ---------------------------------------------------------------------------

@dataclass
class QuantileCSResult:
    """Time-indexed CS for the p-quantile.  times[i] is the sample size."""

    times: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    point: np.ndarray
    radius_lo: np.ndarray
    radius_hi: np.ndarray
    p: float
    method: str
    alpha: float
    n: int
    params: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def width(self) -> np.ndarray:
        return self.hi - self.lo

    def final(self) -> tuple:
        return (float(self.lo[-1]), float(self.hi[-1]))

    def informative(self) -> np.ndarray:
        return np.isfinite(self.lo) | np.isfinite(self.hi)


def _radii(method, p, times, alpha, t_min, A, ds_kwargs):
    """(lower_radius, upper_radius) in QUANTILE space, per evaluation time.

    The asymmetry for double stitching is confseq demo/quantiles.py's
    uniform_quantile_confidence_bounds: the upper radius uses p, the lower uses
    1-p, because the bound is asymmetric in p through c = (1-2p)/3.
    """
    tt = np.asarray(times, dtype=np.float64)
    if method == "lil":
        r = empirical_process_lil_radius(tt, alpha=alpha, t_min=t_min, A=A)
        return r, r
    if method in ("double_stitching", "ds"):
        up = double_stitching_radius(p, tt, alpha=alpha, t_opt=t_min, **ds_kwargs) / tt
        lo = double_stitching_radius(1.0 - p, tt, alpha=alpha, t_opt=t_min, **ds_kwargs) / tt
        return lo, up
    raise ValueError(
        f"avstat.quantile: unknown method {method!r}; known: 'lil', 'double_stitching'"
    )


def _order_stat_bounds(sorted_prefix, t, p, r_lo, r_hi):
    """confseq demo/quantiles.py quantile_confidence_bound, verbatim in index terms.

        lower_index = floor(t*(p - r_lo) + 1),  lo = -inf if lower_index < 1
        upper_index = ceil (t*(p + r_hi)),      hi = +inf if upper_index > t

    Reading: on the good event F(x) is within r of F_t(x) for every x, so any x
    whose empirical CDF is still r below p cannot be the p-quantile, and the
    first order statistic that survives is the bound.
    """
    if not math.isfinite(r_lo):
        lo = -math.inf
    else:
        li = math.floor(t * (p - r_lo) + 1)
        lo = -math.inf if li < 1 else sorted_prefix[li - 1]
    if not math.isfinite(r_hi):
        hi = math.inf
    else:
        ui = math.ceil(t * (p + r_hi))
        hi = math.inf if ui > t else sorted_prefix[ui - 1]
    return float(lo), float(hi)


def _eval_times(n: int, times: Optional[Sequence[int]]) -> np.ndarray:
    if times is None:
        return np.arange(1, n + 1, dtype=np.int64)
    tt = np.asarray(sorted(set(int(t) for t in times)), dtype=np.int64)
    if tt.size == 0:
        raise ValueError("avstat.quantile: `times` is empty")
    if tt[0] < 1 or tt[-1] > n:
        raise ValueError(f"avstat.quantile: `times` must lie in [1, {n}]")
    return tt


def _running_intersect_q(lo: np.ndarray, hi: np.ndarray) -> tuple:
    return np.maximum.accumulate(lo), np.minimum.accumulate(hi)


def quantile_cs(
    x: Sequence[float],
    p: float,
    alpha: float = 0.05,
    t_min: Optional[float] = None,
    method: str = "lil",
    A: float = 0.85,
    times: Optional[Sequence[int]] = None,
    intersect: bool = True,
    **ds_kwargs,
) -> QuantileCSResult:
    """Confidence sequence for the p-quantile of the law generating x.

    x       : the observation stream in arrival order.
    p       : quantile level in (0, 1).  0.5 = median, 0.99 = the p99 a step-time
              gate cares about.
    t_min   : REQUIRED.  The sample size at which you declare the band should be
              tightest (see empirical_process_lil_radius).  There is no default
              because picking it after the fact is the one way to void the
              guarantee, and a default is how that happens by accident.
    method  : "lil" (constant radius, also a KS band) or "double_stitching"
              (radius tighter at extreme p, more shape parameters).
    times   : evaluate only at these sample sizes.  Evaluating at a SUBSET of
              times is validity-preserving for free -- the escape event is a
              union over the times you look at, so looking less can only shrink
              it -- and it is what makes a long stream affordable, since the
              order statistics are maintained incrementally.
    intersect : intersect the band with its own past (default on).  Same
              argument as cs.py: the quantile escapes the intersection at time t
              iff it escaped some earlier band, so alpha is untouched and every
              interval can only shrink.

    Endpoints are ORDER STATISTICS, so they are always attained values of x (or
    +/-inf when the band runs off the end of the sample, which is the honest
    report at small t rather than an extrapolation).
    """
    if not (0.0 < p < 1.0):
        raise ValueError("quantile_cs: need 0 < p < 1")
    if t_min is None:
        raise ValueError(
            "quantile_cs: t_min is required. It declares the sample size at which "
            "you want the band tightest and must be fixed BEFORE the data (F-16); "
            "a default would let it be chosen after seeing the result, which "
            "converts a time-uniform guarantee into a fixed-sample one."
        )
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("quantile_cs: empty observation vector")
    if not np.all(np.isfinite(a)):
        raise ValueError("quantile_cs: observations must all be finite")
    n = a.size
    tt = _eval_times(n, times)
    r_lo, r_hi = _radii(method, p, tt, alpha, t_min, A, ds_kwargs)

    lo = np.empty(tt.size)
    hi = np.empty(tt.size)
    point = np.empty(tt.size)
    srt: list = []
    k = 0
    for i in range(1, n + 1):
        bisect.insort(srt, float(a[i - 1]))
        while k < tt.size and tt[k] == i:
            lo[k], hi[k] = _order_stat_bounds(srt, i, p, float(r_lo[k]), float(r_hi[k]))
            # the plain empirical quantile, "type 1" (inverse ECDF), matching the
            # order-statistic convention the bounds use
            point[k] = srt[min(max(int(math.ceil(i * p)), 1), i) - 1]
            k += 1
        if k >= tt.size:
            break

    warns = []
    n_uninf = int(np.sum(~(np.isfinite(lo) | np.isfinite(hi))))
    if n_uninf:
        warns.append(
            f"{n_uninf}/{tt.size} evaluation times carry NO information "
            f"(both endpoints infinite): the band is wider than the sample can "
            f"resolve at p={p:g}. This is the small-t report, not a failure."
        )
    if intersect:
        lo, hi = _running_intersect_q(lo, hi)
    return QuantileCSResult(
        times=tt, lo=lo, hi=hi, point=point, radius_lo=np.asarray(r_lo),
        radius_hi=np.asarray(r_hi), p=float(p), method=method, alpha=alpha, n=n,
        params={"t_min": float(t_min), "A": float(A), "intersect": intersect,
                "ds_kwargs": dict(ds_kwargs)},
        warnings=warns,
    )


# ---------------------------------------------------------------------------
# 4. Two-sample distribution gate
# ---------------------------------------------------------------------------

@dataclass
class BandDecision:
    """Verdict of the distribution gate, plus the evidence that produced it."""

    verdict: str                  # "different" | "equivalent" | "undecided"
    stopped: bool
    n_stop: Optional[int]
    n_seen: int
    ks: float                     # two-sample KS statistic at the decision time
    threshold: float              # r_a + r_b at the decision time
    ks_upper: float               # KS + r_a + r_b: the certified upper bound on sup|F_a-F_b|
    margin: Optional[float]
    alpha: float
    method: str
    separating_value: Optional[float]   # an x where the CDFs are certified apart
    quantile_intervals: dict = field(default_factory=dict)
    ks_curve: Optional[np.ndarray] = None
    threshold_curve: Optional[np.ndarray] = None
    times: Optional[np.ndarray] = None
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict, "stopped": self.stopped,
            "n_stop": self.n_stop, "n_seen": self.n_seen,
            "ks": self.ks, "threshold": self.threshold,
            "ks_upper": self.ks_upper, "margin": self.margin,
            "alpha": self.alpha, "method": self.method,
            "separating_value": self.separating_value,
            "quantile_intervals": self.quantile_intervals,
            "warnings": self.warnings,
        }

    def __str__(self) -> str:
        where = f"n={self.n_stop}" if self.stopped else f"n={self.n_seen} (budget)"
        return (f"[{self.verdict.upper():10s}] {where}  KS={self.ks:.4f}  "
                f"thr={self.threshold:.4f}  sup|Fa-Fb| <= {self.ks_upper:.4f}")


def _ks_two_sample(sa: np.ndarray, sb: np.ndarray) -> tuple:
    """Exact two-sample KS statistic and an x attaining it.

    Both ECDFs are right-continuous step functions jumping only at data points,
    so the sup of their difference is attained at a data point and a scan over
    the pooled values is exact, not a grid approximation.
    """
    allv = np.concatenate([sa, sb])
    ca = np.searchsorted(sa, allv, side="right") / float(sa.size)
    cb = np.searchsorted(sb, allv, side="right") / float(sb.size)
    d = np.abs(ca - cb)
    i = int(np.argmax(d))
    return float(d[i]), float(allv[i])


def quantile_band(
    a: Sequence[float],
    b: Sequence[float],
    alpha: float = 0.05,
    t_min: Optional[float] = None,
    margin: Optional[float] = None,
    quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
    times: Optional[Sequence[int]] = None,
    A: float = 0.85,
    method: str = "lil",
) -> BandDecision:
    """THE DISTRIBUTION GATE: compare two streams as whole distributions.

    This is the upgrade the module exists for.  A mean-difference gate asks
    "did the average move"; this asks "did the LAW move", and answers it with a
    single anytime-valid statement.

    Construction.  Each stream gets a Theorem-2 band at level alpha/2, so with
    probability >= 1-alpha BOTH hold for every time and every x.  Under
    H0: F_a = F_b = F, at any pair of sample sizes,

        sup_x |F_{a,t}(x) - F_{b,t}(x)|
            <= sup_x |F_{a,t} - F| + sup_x |F - F_{b,t}|  <=  r_a(t) + r_b(t),

    so the first time the observed KS statistic exceeds r_a + r_b, H0 is
    rejected -- at a type-I error of alpha uniformly over time, i.e. this is a
    sequential two-sample Kolmogorov-Smirnov test that may be monitored at every
    single observation.  The same inequality run the other way certifies an
    upper bound on the true KS distance,

        sup_x |F_a(x) - F_b(x)|  <=  KS_observed + r_a(t) + r_b(t)  =:  ks_upper,

    which is what `margin` reads: ks_upper < margin means the two laws are
    certified to be within margin EVERYWHERE, not merely "not proven different".
    Three verdicts, and as in stopping.py the third one is the point:

        "different"  the bands are certified apart at some value
        "equivalent" the whole-CDF distance is certified below `margin`
        "undecided"  neither, at the sample size reached -- never to be read as
                     "the distributions are the same"

    ON F-14 (differences, not overlapping error bars).  In CDF space the two
    readings coincide here: the radii are deterministic and additive, so
    "the two bands are disjoint at x" IS "the difference exceeds r_a + r_b".
    The trap F-14 warns about is real in VALUE space, where the per-quantile
    intervals returned in `quantile_intervals` are order statistics and their
    disjointness is a strictly WEAKER criterion.  Those intervals are therefore
    reported for LOCALISATION ("where did the law move"), never as the gate: the
    verdict is always the CDF-space statistic.  Part Q6 of the test measures the
    gap between the two so this ordering is a number, not a claim.

    method="lil" only: the sup-over-x reading requires a radius that does not
    depend on the quantile level, and double stitching's does.  Use quantile_cs
    with method="double_stitching" for a tighter FIXED-quantile statement.

    a, b are paired by index: at step k the gate has seen a[:k] and b[:k].  If
    the streams differ in length only the common prefix is used, and that is
    reported.
    """
    if method != "lil":
        raise ValueError(
            "quantile_band: method='lil' only. The sup-over-x (KS) reading needs a "
            "radius constant in the quantile level; double stitching's varies with "
            "it, and combining them is not a statement this module has a source "
            "for. Use quantile_cs(method='double_stitching') for a fixed quantile."
        )
    if t_min is None:
        raise ValueError(
            "quantile_band: t_min is required (a pre-registered declaration of the "
            "sample size at which the band should be tightest -- see F-16)."
        )
    if margin is not None and margin <= 0:
        raise ValueError("quantile_band: margin must be > 0 when given")

    av = np.asarray(a, dtype=np.float64).ravel()
    bv = np.asarray(b, dtype=np.float64).ravel()
    if av.size == 0 or bv.size == 0:
        raise ValueError("quantile_band: both streams must be non-empty")
    if not (np.all(np.isfinite(av)) and np.all(np.isfinite(bv))):
        raise ValueError("quantile_band: observations must all be finite")

    warns = []
    n = int(min(av.size, bv.size))
    if av.size != bv.size:
        warns.append(
            f"streams have different lengths ({av.size} vs {bv.size}); the gate "
            f"used the common prefix n={n} -- an unpaired tail cannot enter a "
            "step-by-step comparison"
        )
    tt = _eval_times(n, times)
    # alpha/2 per stream: both bands must hold, and the union bound is what makes
    # the pair simultaneously valid.
    r = empirical_process_lil_radius(tt.astype(np.float64), alpha=alpha / 2.0,
                                     t_min=t_min, A=A)
    thr = 2.0 * np.asarray(r, dtype=np.float64)

    ks = np.empty(tt.size)
    sep = np.empty(tt.size)
    sa: list = []
    sb: list = []
    k = 0
    for i in range(1, n + 1):
        bisect.insort(sa, float(av[i - 1]))
        bisect.insort(sb, float(bv[i - 1]))
        while k < tt.size and tt[k] == i:
            ks[k], sep[k] = _ks_two_sample(np.asarray(sa), np.asarray(sb))
            k += 1
        if k >= tt.size:
            break

    ks_upper = ks + thr
    hit = np.flatnonzero(ks > thr)
    if hit.size:
        i = int(hit[0])
        t_stop = int(tt[i])
        qi = _quantile_intervals(av[:t_stop], bv[:t_stop], t_stop, quantiles,
                                 alpha, t_min, A)
        return BandDecision(
            verdict=DIFFERENT, stopped=True, n_stop=t_stop, n_seen=n,
            ks=float(ks[i]), threshold=float(thr[i]), ks_upper=float(ks_upper[i]),
            margin=margin, alpha=alpha, method=method,
            separating_value=float(sep[i]), quantile_intervals=qi,
            ks_curve=ks, threshold_curve=thr, times=tt, warnings=warns,
        )

    if margin is not None:
        eq = np.flatnonzero(ks_upper < margin)
        if eq.size:
            i = int(eq[0])
            t_stop = int(tt[i])
            qi = _quantile_intervals(av[:t_stop], bv[:t_stop], t_stop, quantiles,
                                     alpha, t_min, A)
            return BandDecision(
                verdict=EQUIVALENT, stopped=True, n_stop=t_stop, n_seen=n,
                ks=float(ks[i]), threshold=float(thr[i]),
                ks_upper=float(ks_upper[i]), margin=margin, alpha=alpha,
                method=method, separating_value=None, quantile_intervals=qi,
                ks_curve=ks, threshold_curve=thr, times=tt, warnings=warns,
            )

    i = tt.size - 1
    qi = _quantile_intervals(av[:n], bv[:n], n, quantiles, alpha, t_min, A)
    return BandDecision(
        verdict=UNDECIDED, stopped=False, n_stop=None, n_seen=n,
        ks=float(ks[i]), threshold=float(thr[i]), ks_upper=float(ks_upper[i]),
        margin=margin, alpha=alpha, method=method, separating_value=None,
        quantile_intervals=qi, ks_curve=ks, threshold_curve=thr, times=tt,
        warnings=warns,
    )


def _quantile_intervals(av, bv, t, quantiles, alpha, t_min, A) -> dict:
    """Per-quantile value-space intervals at ONE time, for localisation only.

    Marked `conservative_reading` in every entry so a reader cannot mistake the
    disjointness of two order-statistic intervals for the gate's criterion
    (F-14: overlapping marginal intervals are a weaker test than the difference).
    """
    out = {}
    r = float(empirical_process_lil_radius(float(t), alpha=alpha / 2.0,
                                           t_min=t_min, A=A))
    sa = sorted(float(v) for v in av)
    sb = sorted(float(v) for v in bv)
    for p in quantiles:
        la, ha = _order_stat_bounds(sa, t, p, r, r)
        lb, hb = _order_stat_bounds(sb, t, p, r, r)
        out[float(p)] = {
            "a": (la, ha), "b": (lb, hb),
            "disjoint": bool(ha < lb or hb < la),
            "conservative_reading": True,
        }
    return out
