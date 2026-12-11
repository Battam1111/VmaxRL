"""How many seeds do I need?  -- power / sample size for a confidence sequence.

Three different quantities, kept apart because conflating them is how a campaign
gets under-budgeted:

  n_floor   a STRUCTURAL floor: the first n at which the CS can be finite at
            all, whatever the data.  For t_cs at alpha=0.05, rho=1 this is 5:
            with 3 or 4 seeds no anytime-valid rejection is possible, full stop.
            Robbins has no such floor (one huge increment can cross at n=1), so
            it is reported as None.
  n_drift   the MEAN-PATH crossing: the smallest n at which a noiseless stream
            (every increment exactly delta) would push the CS off zero.  This is
            a ~50%-power landmark, NOT a floor -- a lucky realisation crosses
            earlier (measured: at effect 0.5 sigma, n_drift = 45 for t_cs while
            the earliest of 1500 realisations stopped at n = 5).
  n_power   the smallest n at which P(stop by n, in the RIGHT direction) >=
            target power, measured by Monte Carlo on the actual CS code.

n_fixed is reported alongside as the classical fixed-sample two-sided z-test
size, so the price of anytime-validity is a printed ratio rather than folklore:

    n_fixed = ceil( ( (z_{1-alpha/2} + z_{power}) * sigma / delta )^2 ).

The Monte Carlo takes a `dist` callable, so the same function answers "and what
if the increments are not Gaussian?" -- which is the question our calibration study
hands back.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from .cs import empirical_bernstein_cs, robbins_cs, t_cs
from .stopping import stop_rule

__all__ = ["power_calc", "n_drift_robbins", "n_drift_t", "n_floor_t"]

# Phi^{-1} without scipy.
_Z = {0.5: 0.0, 0.8: 0.8416212, 0.9: 1.2815516, 0.95: 1.6448536,
      0.975: 1.9599640, 0.99: 2.3263479, 0.995: 2.5758293}


def _z(p: float) -> float:
    if p in _Z:
        return _Z[p]
    # Acklam-style rational approximation, plenty for a sample-size formula.
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > ph:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def n_floor_t(alpha: float = 0.05, rho: float = 1.0, n_max: int = 10000) -> int:
    """First n at which the t-CS is finite at all: smallest n with n > kappa_n (n+rho).

    Structural, data-independent.  At alpha=0.05, rho=1 it is 5 -- the reason
    a 3-seed comparison cannot be settled by this CS no matter what the seeds say.
    """
    t = np.arange(1, n_max + 1, dtype=np.float64)
    kappa = 1.0 - np.power(alpha ** 2 * rho / (t + rho), 1.0 / t)
    hit = np.flatnonzero(t - kappa * (t + rho) > 0)
    return int(t[hit[0]]) if hit.size else -1


def n_drift_robbins(effect: float, sigma: float, alpha: float = 0.05,
                    rho: float = 1.0, n_max: int = 100000) -> Optional[int]:
    """Mean-path crossing: smallest n with
    n*|effect|/sigma > sqrt((n+rho) ln((n+rho)/(rho alpha^2))).
    A ~50%-power landmark, not a floor."""
    if effect == 0:
        return None
    t = np.arange(1, n_max + 1, dtype=np.float64)
    b = np.sqrt((t + rho) * np.log((t + rho) / (rho * alpha ** 2)))
    hit = np.flatnonzero(t * abs(effect) / sigma > b)
    return int(t[hit[0]]) if hit.size else None


def n_drift_t(effect: float, sigma: float, alpha: float = 0.05,
              rho: float = 1.0, n_max: int = 100000) -> Optional[int]:
    """Mean-path crossing for the t-CS: smallest n at which the half-width
    evaluated at the expected scatter V=(n-1)sigma^2 drops below |effect|.
    A ~50%-power landmark, not a floor.

    Uses the expected within-sample scatter V = (n-1) sigma^2 in the exact
    half-width  sqrt( kappa (n+rho) V / (n (n - kappa (n+rho))) ).
    """
    if effect == 0:
        return None
    t = np.arange(1, n_max + 1, dtype=np.float64)
    kappa = 1.0 - np.power(alpha ** 2 * rho / (t + rho), 1.0 / t)
    denom = t - kappa * (t + rho)
    ok = denom > 0
    half = np.full(t.size, np.inf)
    V = (t - 1) * sigma ** 2
    half[ok] = np.sqrt(kappa[ok] * (t[ok] + rho) * V[ok] / (t[ok] * denom[ok]))
    hit = np.flatnonzero(abs(effect) > half)
    return int(t[hit[0]]) if hit.size else None


def power_calc(
    effect: float,
    sigma: float,
    alpha: float = 0.05,
    power: float = 0.8,
    method: str = "t",
    n_max: int = 200,
    n_mc: int = 2000,
    seed: int = 20260804,
    dist: Optional[Callable] = None,
    **cs_kwargs,
) -> dict:
    """Required n for a target power, by Monte Carlo on the real CS code.

    effect  : the true mean difference you want to be able to detect.
    sigma   : the sd of ONE increment (for a paired comparison: sd of D_s,
              i.e. AFTER the CRN variance reduction -- see paired.paired_delta).
    method  : "t" | "robbins" | "empirical_bernstein".
    dist    : optional callable (rng, size, effect, sigma) -> samples, to ask
              the same question under a non-Gaussian increment law.  Default is
              Gaussian.
    cs_kwargs : forwarded to the CS (robbins needs sigma=..., eb needs bounds=...).

    Returns a dict; `n_power` is None if the target power is not reached by
    n_max, which is a real answer ("this effect is not detectable within the
    budget"), not a failure.
    """
    if sigma <= 0:
        raise ValueError("power_calc: sigma must be > 0")
    rng = np.random.default_rng(seed)
    if dist is None:
        def dist(rng_, size, eff, sd):
            return rng_.normal(eff, sd, size=size)

    X = dist(rng, (n_mc, n_max), effect, sigma)

    kw = dict(cs_kwargs)
    if method == "robbins" and "sigma" not in kw:
        kw["sigma"] = sigma
    if method in ("empirical_bernstein", "eb") and "bounds" not in kw:
        span = abs(effect) + 6.0 * sigma
        kw["bounds"] = (-span, span)

    # Power counts only SIGN-CORRECT stops: a stop on the wrong side of 0 is a
    # decision error, not a detection, and lumping the two in inflates the
    # apparent power exactly where the CS is least trustworthy (skewed
    # increments stop early AND stop wrong).
    want = "greater" if effect > 0 else "less"
    first = np.full(n_mc, n_max + 1, dtype=np.int64)
    first_any = np.full(n_mc, n_max + 1, dtype=np.int64)
    n_wrong = 0
    for r in range(n_mc):
        d = stop_rule(X[r], method=method, alpha=alpha, budget=n_max, **kw)
        if d.stopped:
            first_any[r] = d.n_stop
            if d.verdict == want:
                first[r] = d.n_stop
            else:
                n_wrong += 1
    ns = np.arange(1, n_max + 1)
    cum = np.array([(first <= k).mean() for k in ns])
    hit = np.flatnonzero(cum >= power)
    n_power = int(ns[hit[0]]) if hit.size else None

    zc = _z(1 - alpha / 2.0)
    zp = _z(power)
    n_fixed = int(math.ceil(((zc + zp) * sigma / abs(effect)) ** 2)) if effect else None

    if method == "robbins":
        nd = n_drift_robbins(effect, kw.get("sigma", sigma), alpha,
                             cs_kwargs.get("rho", 1.0))
    elif method == "t":
        nd = n_drift_t(effect, sigma, alpha, cs_kwargs.get("rho", 1.0))
    else:
        nd = None

    detected = first[first <= n_max]
    return {
        "method": method, "effect": effect, "sigma": sigma, "alpha": alpha,
        "target_power": power,
        "n_power": n_power,
        "n_drift": nd,
        "n_floor": n_floor_t(alpha, cs_kwargs.get("rho", 1.0)) if method == "t" else None,
        "n_fixed_z": n_fixed,
        "price_of_anytime": (n_power / n_fixed) if (n_power and n_fixed) else None,
        "power_at_n_max": float((first <= n_max).mean()),
        "any_stop_at_n_max": float((first_any <= n_max).mean()),
        "wrong_direction_rate": n_wrong / float(n_mc),
        "median_stop_if_detected": int(np.median(detected)) if detected.size else None,
        "n_max": n_max, "n_mc": n_mc,
        "power_curve": cum.tolist(),
    }
