"""Confidence sequences: time-uniform interval estimates of a mean.

A confidence sequence (CS) is a sequence of intervals (L_n, U_n)_{n>=1}, each a
function of X_1..X_n only, satisfying the TIME-UNIFORM guarantee

    P( exists n >= 1 :  mu not in (L_n, U_n) )  <=  alpha.                  (*)

(*) is the whole point: it holds at ANY stopping time, so "when did you look /
how many times did you look" no longer changes the meaning of the evidence.
A fixed-sample CI has no such property; peeking at a fixed-level z-test every
step inflates the false-positive rate to 0.576 at a nominal 0.05 (measured, see
verify/anytime_valid_check.py and tests/test_cs_coverage.py).

Three constructions live here; they differ ONLY in what they assume about the
increment distribution, which is exactly the axis on which real RL returns
misbehave:

    robbins_cs               known (or upper-bounded) sigma, sub-Gaussian
    empirical_bernstein_cs   unknown variance, BOUNDED support [lo, hi]
    t_cs                     unknown variance, Gaussian increments

Every boundary constant here is recalled-from-literature and therefore SUSPECT
until measured; tests/test_cs_coverage.py is the arbiter, and its printed
coverage numbers are the only reason to trust any of this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

__all__ = [
    "CSResult",
    "robbins_cs",
    "empirical_bernstein_cs",
    "t_cs",
    "get_cs",
]


@dataclass
class CSResult:
    """The full time-indexed CS, one interval per observation index 1..n.

    lo[i], hi[i] are the bounds after observing x_1..x_{i+1}.  They may be
    -inf / +inf (a CS is allowed to say nothing yet; t_cs does exactly that for
    small n, which is honest rather than a bug).
    """

    lo: np.ndarray
    hi: np.ndarray
    center: np.ndarray
    method: str
    alpha: float
    n: int
    params: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def excludes(self, null: float = 0.0) -> np.ndarray:
        """Boolean array: at each time, does the interval exclude `null`?"""
        return (self.lo > null) | (self.hi < null)

    def width(self) -> np.ndarray:
        return self.hi - self.lo

    def final(self) -> tuple:
        return (float(self.lo[-1]), float(self.hi[-1]))


def _prep(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("avstat: empty observation vector")
    if not np.all(np.isfinite(a)):
        raise ValueError("avstat: observations must all be finite")
    return a


def _running_intersect(lo: np.ndarray, hi: np.ndarray) -> tuple:
    """CS_n^cap = intersect_{m<=n} CS_m.

    Free and validity-preserving: mu escapes the intersection at time n iff it
    escaped some CS_m with m <= n, so the ever-escape probability -- the only
    thing (*) constrains -- is unchanged, while every interval can only shrink.
    It also enforces the protocol's no-revival rule mechanically: once the
    intersection excludes 0 it can never contain 0 again.
    """
    return np.maximum.accumulate(lo), np.minimum.accumulate(hi)


# ---------------------------------------------------------------------------
# 1. Robbins normal mixture -- known / upper-bounded sigma
# ---------------------------------------------------------------------------

def robbins_cs(
    x: Sequence[float],
    alpha: float = 0.05,
    sigma: Optional[float] = None,
    rho: float = 1.0,
    intersect: bool = True,
) -> CSResult:
    """Robbins (1970) normal-mixture CS.  sigma must be KNOWN or an upper bound.

    Model.  X_i - mu is sigma-sub-Gaussian (exactly N(0, sigma^2) is the case
    the boundary was derived for).  With S_n = sum_{i<=n} (X_i - mu)/sigma, the
    mixture martingale over a N(0, 1/rho) prior on the standardized drift gives

        P( exists n : |S_n| > b_n ) <= alpha,
        b_n = sqrt( (n + rho) * ln( (n + rho) / (rho * alpha^2) ) ).

    Inverting |sum (x_i - mu)| <= sigma * b_n in mu:

        mu in  xbar_n  +/-  sigma * b_n / n.

    This exact boundary is the one already convicted numerically in
    verify/anytime_valid_check.py (ever-reject 0.032 <= 0.05 under
    every-step monitoring, N=5000, T=2000).

    sigma is REQUIRED and must not be estimated from the same x: plugging in the
    sample sd destroys the guarantee (measured cost: see
    tests/test_cs_coverage.py, "robbins plug-in sigma" row).  If you do not have
    an a-priori scale, use t_cs, which needs none.
    """
    a = _prep(x)
    n = a.size
    if sigma is None:
        raise ValueError(
            "robbins_cs: sigma is required (an a-priori scale or upper bound). "
            "Estimating it from the same sample voids the time-uniform "
            "guarantee -- use t_cs (unknown variance, Gaussian) or "
            "empirical_bernstein_cs (unknown variance, bounded) instead."
        )
    if sigma <= 0:
        raise ValueError("robbins_cs: sigma must be > 0")
    if rho <= 0:
        raise ValueError("robbins_cs: rho must be > 0")

    t = np.arange(1, n + 1, dtype=np.float64)
    b = np.sqrt((t + rho) * np.log((t + rho) / (rho * alpha ** 2)))
    center = np.cumsum(a) / t
    half = sigma * b / t
    lo, hi = center - half, center + half
    if intersect:
        lo, hi = _running_intersect(lo, hi)
    return CSResult(
        lo=lo, hi=hi, center=center, method="robbins", alpha=alpha, n=n,
        params={"sigma": float(sigma), "rho": float(rho), "intersect": intersect},
    )


# ---------------------------------------------------------------------------
# 2. Empirical-Bernstein CS -- unknown variance, bounded support
# ---------------------------------------------------------------------------

def empirical_bernstein_cs(
    x: Sequence[float],
    alpha: float = 0.05,
    bounds: Optional[tuple] = None,
    c: float = 0.75,
    intersect: bool = True,
) -> CSResult:
    """Waudby-Smith & Ramdas predictable-mixture empirical-Bernstein CS.

    Model.  X_i iid (or just a fixed conditional mean) with support contained in
    [lo, hi].  Nothing else -- no variance knowledge, no tail assumption beyond
    the hard bounds.  Rescale Z_i = (X_i - lo)/(hi - lo) in [0, 1].  With the
    predictable plug-ins

        mu_hat_i    = (1/2 + sum_{j<=i} Z_j) / (1 + i),
        s2_hat_i    = (1/4 + sum_{j<=i} (Z_j - mu_hat_j)^2) / (1 + i),
        lambda_i    = min( c, sqrt( 2 ln(2/alpha) / (s2_hat_{i-1} * i * ln(1+i)) ) ),
        v_i         = 4 (Z_i - mu_hat_{i-1})^2,
        psi_E(l)    = (-ln(1-l) - l) / 4,

    the interval on E[Z] is

        sum_i lambda_i Z_i / sum_i lambda_i
            +/- ( ln(2/alpha) + sum_i v_i psi_E(lambda_i) ) / sum_i lambda_i,

    intersected with [0, 1] and mapped back by  E[X] = lo + (hi-lo) E[Z].

    The width adapts to the EMPIRICAL variance, so on low-variance streams it
    beats a Hoeffding-style bound by the ratio sd/range -- which is exactly the
    regime of CRN-paired RL differences.

    bounds is REQUIRED and is a real assumption, not a formality: an observation
    outside [lo, hi] voids the guarantee.  Pass a bound you are willing to
    defend a priori and check it (our calibration study measures how often real
    per-seed differences would have escaped a naively chosen box).
    """
    a = _prep(x)
    n = a.size
    if bounds is None:
        raise ValueError(
            "empirical_bernstein_cs: bounds=(lo, hi) is required -- this CS is "
            "valid only for observations inside a KNOWN box."
        )
    blo, bhi = float(bounds[0]), float(bounds[1])
    if not bhi > blo:
        raise ValueError("empirical_bernstein_cs: need bounds[1] > bounds[0]")
    if not (0.0 < c < 1.0):
        raise ValueError("empirical_bernstein_cs: need 0 < c < 1")

    warns = []
    rng_ = bhi - blo
    z = (a - blo) / rng_
    n_out = int(np.sum((z < -1e-12) | (z > 1 + 1e-12)))
    if n_out:
        warns.append(
            f"{n_out}/{n} observations fell OUTSIDE bounds=({blo:g},{bhi:g}); "
            "the CS guarantee is VOID for this sample (values clipped so the "
            "arithmetic still runs -- do not report the interval as valid)"
        )
    z = np.clip(z, 0.0, 1.0)

    log_ratio = np.log(2.0 / alpha)
    mu_hat_prev = 0.5      # mu_hat_0
    s2_hat_prev = 0.25     # s2_hat_0
    sum_z = 0.0
    sum_sq = 0.0
    sum_lz = 0.0
    sum_l = 0.0
    sum_pen = 0.0

    lo = np.empty(n)
    hi = np.empty(n)
    center = np.cumsum(a) / np.arange(1, n + 1)

    for i in range(1, n + 1):
        zi = z[i - 1]
        denom = s2_hat_prev * i * np.log(1.0 + i)
        lam = min(c, float(np.sqrt(2.0 * log_ratio / denom))) if denom > 0 else c
        lam = max(lam, 1e-12)

        v_i = 4.0 * (zi - mu_hat_prev) ** 2
        psi = (-np.log1p(-lam) - lam) / 4.0

        sum_lz += lam * zi
        sum_l += lam
        sum_pen += v_i * psi

        sum_z += zi
        mu_hat_i = (0.5 + sum_z) / (1.0 + i)
        sum_sq += (zi - mu_hat_i) ** 2
        s2_hat_i = (0.25 + sum_sq) / (1.0 + i)

        ctr = sum_lz / sum_l
        half = (log_ratio + sum_pen) / sum_l
        lo[i - 1] = max(0.0, ctr - half)
        hi[i - 1] = min(1.0, ctr + half)

        mu_hat_prev, s2_hat_prev = mu_hat_i, s2_hat_i

    lo = blo + rng_ * lo
    hi = blo + rng_ * hi
    if intersect:
        lo, hi = _running_intersect(lo, hi)
    return CSResult(
        lo=lo, hi=hi, center=center, method="empirical_bernstein", alpha=alpha,
        n=n, params={"bounds": (blo, bhi), "c": float(c), "intersect": intersect},
        warnings=warns,
    )


# ---------------------------------------------------------------------------
# 3. t-CS -- unknown variance, Gaussian increments
# ---------------------------------------------------------------------------

def t_cs(
    x: Sequence[float],
    alpha: float = 0.05,
    rho: float = 1.0,
    intersect: bool = True,
) -> CSResult:
    """Scale-invariant (right-Haar) normal-mixture CS: Gaussian, sigma unknown.

    Derivation (kept here because the constant is the whole content).  Let
    Y_i = X_i - mu_0, and test H_0: Y_i ~ N(0, sigma^2) against
    H_1: Y_i ~ N(theta*sigma, sigma^2) with theta ~ N(0, 1/rho), sigma carrying
    the right-Haar prior d sigma / sigma under BOTH hypotheses.  With
    T = sum Y_i, Q = sum Y_i^2, both marginals integrate in closed form
    (Gamma(n/2) pi^{-n/2} / 2 times a power), and the Bayes factor is

        E_n(mu_0) = sqrt(rho/(n+rho)) * ( Q / (Q - T^2/(n+rho)) )^{n/2}.

    E_0 = E_1 = 1 and (E_n) is a nonnegative martingale under every sigma > 0
    (scale invariance kills the nuisance parameter), so Ville gives
    P(exists n: E_n >= 1/alpha) <= alpha.  Keeping mu with E_n(mu) < 1/alpha:

        E_n(mu) < 1/alpha
          <=>  T^2 < kappa_n (n+rho) Q,        kappa_n := 1 - (alpha^2 rho/(n+rho))^{1/n}.

    Substituting T = n*d, Q = V + n*d^2 with d = xbar_n - mu and
    V = sum (x_i - xbar_n)^2 gives  d^2 * n * (n - kappa_n(n+rho)) < kappa_n (n+rho) V, i.e.

        mu in xbar_n +/- sqrt( kappa_n (n+rho) V / ( n (n - kappa_n (n+rho)) ) )   if n > kappa_n(n+rho),
        mu in R (no information yet)                                               otherwise.

    At alpha=0.05, rho=1 the interval is unbounded for n <= 4 and finite from
    n = 5 -- the honest statement that 3 seeds cannot support an anytime-valid
    claim, printed rather than hidden.

    Degeneracy, and why this function reports R instead of a point.  V = 0 (all
    observations numerically identical) has probability 0 under the continuous
    model, so the literal answer is the point interval {xbar_n}.  Real RL scores
    are discrete and ties are common (every seed of a sparse-reward cell scoring
    exactly 0), and the literal answer is then catastrophic: the point interval
    excludes every other value, and because CS_n^cap intersects it forever, ONE
    tied stretch collapses the whole remaining sequence.  Measured cost of the
    literal reading on spike-shaped increments: ~0.90 ever-escape at a nominal
    0.05 (tests/test_cs_coverage.py, part C, before this fix).  Part C decomposes
    it: this tie rule is the WHOLE of that gain, independent of which algebraic
    form of V_n is used.

    So a zero-spread time reports (-inf, +inf): "no information yet".  This is
    validity-preserving for free -- widening any CS_m can only shrink the escape
    event  union_m {mu not in CS_m}  that alpha bounds -- and it forfeits only
    "rejections" that were artifacts of ties.  The affected indices are listed in
    params["degenerate"] and flagged in .warnings.
    """
    a = _prep(x)
    n = a.size
    if rho <= 0:
        raise ValueError("t_cs: rho must be > 0")

    t = np.arange(1, n + 1, dtype=np.float64)
    # V_n = sum_{i<=n}(x_i - xbar_n)^2 via the SHIFTED-data form.  The textbook
    # sum x_i^2 - n xbar_n^2 cancels catastrophically when the mean is large
    # relative to the spread: at offset 1e8 its relative error against the exact
    # two-pass V reaches ~1e0 (the answer is noise), while the shifted form stays
    # at ~1e-16.  Shifting by x_1 also makes the tied case exactly 0 and stays
    # vectorised.  (tests/test_cs_coverage.py part E gates both statements.)
    #
    # ATTRIBUTION, corrected 2026-08-04.  This comment used to claim the shifted
    # form "alone drove the spike-law ever-escape to 0.878".  It does not: on the
    # spike law the two V forms give the SAME ever-escape to four decimals, and
    # the entire 0.90 -> 0.07 gain belongs to the relative tie tolerance below.
    # Decomposed live in part C of the coverage test, all four arms printed.
    # What the shifted form actually buys is the LARGE-OFFSET accuracy above --
    # a real defect, on a different axis, that the spike law never exercised
    # because its values sit at O(1).
    y = a - a[0]
    csum_y = np.cumsum(y)
    csum_y2 = np.cumsum(y ** 2)
    mean_y = csum_y / t
    center = a[0] + mean_y
    V = np.maximum(csum_y2 - t * mean_y ** 2, 0.0)
    # relative tie test: V negligible against the data's own scale
    tie_tol = 1e-12 * np.maximum(csum_y2, np.finfo(np.float64).tiny)

    kappa = 1.0 - np.power(alpha ** 2 * rho / (t + rho), 1.0 / t)
    denom = t - kappa * (t + rho)
    finite = denom > 0

    degen = finite & (V <= tie_tol)
    informative = finite & ~degen

    half = np.full(n, np.inf)
    half[informative] = np.sqrt(
        kappa[informative] * (t[informative] + rho) * V[informative]
        / (t[informative] * denom[informative])
    )
    lo, hi = center - half, center + half
    # a zero-spread time says nothing; +/-inf keeps it out of the intersection
    lo[degen], hi[degen] = -np.inf, np.inf

    warns = []
    if np.any(degen):
        warns.append(
            f"zero within-sample spread at {int(degen.sum())} time(s) "
            f"(indices {[int(i) + 1 for i in np.flatnonzero(degen)[:8]]}"
            f"{'...' if degen.sum() > 8 else ''}): reported as (-inf, inf), "
            "no information -- ties cannot be read as sigma=0"
        )
    if intersect:
        lo, hi = _running_intersect(lo, hi)
    return CSResult(
        lo=lo, hi=hi, center=center, method="t", alpha=alpha, n=n,
        params={"rho": float(rho), "intersect": intersect,
                "n_first_finite": int(np.argmax(finite) + 1) if np.any(finite) else -1,
                "degenerate": np.flatnonzero(degen).tolist()},
        warnings=warns,
    )


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

_REGISTRY = {
    "robbins": robbins_cs,
    "empirical_bernstein": empirical_bernstein_cs,
    "eb": empirical_bernstein_cs,
    "t": t_cs,
}


def get_cs(method) -> Callable:
    """Resolve a method name (or pass a callable straight through)."""
    if callable(method):
        return method
    try:
        return _REGISTRY[str(method).lower()]
    except KeyError:
        raise ValueError(
            f"avstat: unknown CS method {method!r}; known: {sorted(set(_REGISTRY))}"
        )
