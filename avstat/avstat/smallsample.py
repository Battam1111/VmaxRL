"""The honest region: what each instrument actually covers at n = 3, 5, 7, 10.

THE QUESTION THIS MODULE ANSWERS, and why it is a challenge to our own floor.

power.py ships `n_floor_t = 5`: below 5 observations the t-CS is unbounded, so
no anytime-valid rejection is possible.  That number is STRUCTURAL and correct
as far as it goes.  But the surrounding literature marks out a different map:

    rliable (arXiv:2108.13264 sec. 4.1, Figure 6 caption) measured percentile
    bootstrap CIs and reported them good "for as few as N = 10 runs", and at
    N = 3 "bootstrap CIs underestimate the true 95% CIs".

Between those two landmarks sits an unendorsed strip -- n = 5, 6, 7, 8, 9 --
which is exactly where this pipeline has been standing.  Nobody's published
evidence covers it.  2026-08-04_prior_art_check already recorded honestly that "n >= 5 is a
community convention, not our invention" (Henderson et al. 2018 give no such
hard number).  F-19 asks that the single-point floor be replaced by a MEASURED
region, and this module is that replacement: HONEST_REGION below is a table of
realised coverage produced by `measure_honest_region()`, and
tests/test_smallsample.py re-runs the same Monte Carlo and FAILS if the shipped
table no longer matches.  The constant cannot drift away from its evidence
without turning the suite red.

WHAT IS COMPARED, AND ON WHAT.

Two instruments estimating the SAME functional -- the population mean -- so the
comparison is apples to apples:

    bootstrap   percentile bootstrap CI, one look at n.  Fixed-sample.
    t_cs        the confidence sequence, read at n.  Also reported under
                continuous monitoring, which the bootstrap has no analogue for.

The IQM is measured too, but ONLY on symmetric laws.  For a skewed law the
population 25%-trimmed mean is a different number from the population mean, and
quoting a coverage rate without a defensible reference value would be inventing
one; those cells are reported as "n/a (estimand differs under skew)" rather than
filled with a plausible number.

The laws are the ones this pipeline actually meets, taken from the package's own
measurements rather than chosen for convenience: Gaussian as the control; t_3
because our calibration study measured excess kurtosis +41.3 on real seed-level
differences; a symmetric spike law because two envs in the source campaign log every eval episode
as exactly 0; lognormal because skew is the failure mode README sec. 4 pins on
t_cs.

ONE RESULT WORTH READING BEFORE THE TABLE.  At n = 3 the IQM is not a robust
statistic at all: scipy's (and rliable's) trim convention cuts
`int(0.25 * n) = 0` values from each end, so `iqm` at n = 3 IS the arithmetic
mean, bit for bit.  A campaign that runs 3 seeds and reports "IQM" for
robustness has bought nothing.  Gated in the test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .cs import t_cs
from .power import n_floor_t
from .report import iqm

__all__ = [
    "HONEST_REGION",
    "HONEST_REGION_PROVENANCE",
    "STUDY_REPS",
    "Routing",
    "route",
    "agreement",
    "measure_honest_region",
    "LAWS",
]

# This study's OWN rep count, deliberately NOT report.DEFAULT_REPS.  The two
# constants answer different questions and are pinned by different measurements:
#
#   report.DEFAULT_REPS = 8000   fixed by ENDPOINT JITTER, because a printed
#                                report must be reproducible to the digits it
#                                shows.
#   STUDY_REPS          = 2000   fixed by the measured INSENSITIVITY of coverage
#                                to reps.  Realised coverage moves by at most
#                                0.0060 across a 16x sweep (reps 500 / 2000 /
#                                8000, four cells), which is inside the +/-0.0084
#                                Monte-Carlo standard error of the coverage
#                                estimate itself.  Coverage simply does not see
#                                reps, so this study buys nothing by paying 4x
#                                for it, and the re-measurement in the test stays
#                                affordable.  Gated in tests/test_smallsample.py
#                                part S3: if coverage ever becomes reps-sensitive
#                                this constant loses its justification and the
#                                suite goes red.
STUDY_REPS = 2000


# --------------------------------------------------------------------------
# The laws.  Every one is centred so the population MEAN is exactly 0.
# `symmetric` says whether the population trimmed mean is also 0 (by symmetry),
# i.e. whether an IQM coverage number is even defined without a reference value.
# --------------------------------------------------------------------------

def _gaussian(rng, size):
    return rng.normal(0.0, 1.0, size)


def _t3(rng, size):
    return rng.standard_t(3, size=size) / np.sqrt(3.0)


def _spike(rng, size, p=0.02):
    """Symmetric sparse signature: 0 almost always, +/- a big spike w.p. p."""
    hit = rng.random(size) < p
    sign = np.where(rng.random(size) < 0.5, -1.0, 1.0)
    return hit * sign / np.sqrt(p)


def _lognormal(rng, size):
    z = rng.lognormal(0.0, 1.0, size)
    return (z - np.exp(0.5)) / np.sqrt((np.exp(1.0) - 1.0) * np.exp(1.0))


LAWS = {
    "gaussian":  {"fn": _gaussian,  "symmetric": True},
    "t3":        {"fn": _t3,        "symmetric": True},
    "spike":     {"fn": _spike,     "symmetric": True},
    "lognormal": {"fn": _lognormal, "symmetric": False},
}


def _boot_cover(rng, X, alpha, reps, stat="mean", chunk=None):
    """Fraction of datasets whose percentile bootstrap CI covers 0.

    X is (M, n_runs, n_tasks).  Runs are resampled with replacement INDEPENDENTLY
    inside each task (stratified); the task set is held fixed
    (`task_bootstrap=False`), which is rliable's own default.  Resampling uses an
    explicit Generator: there is no global-RNG path (rliable's
    `StratifiedBootstrap` has one -- see report.py correction 2).

    Returns (coverage, median width, zero-width fraction).  The third number is
    load-bearing: on a near-degenerate law almost every resample of a small
    sample is identical, the interval collapses to a point, and a coverage of
    1.0000 is then the CONSTRUCTION talking, not the estimator.  Reporting
    coverage without it would repeat the sum-zero-null mistake the README
    already had to correct once (sec. 3.3, N2/N4).
    """
    M, n, K = X.shape
    if chunk is None:                      # keep the index block near 1e7 entries
        chunk = max(1, int(1e7 / max(1, reps * n * K)))
    covered = np.zeros(M, dtype=bool)
    widths = np.empty(M)
    done = 0
    cut_flat = int(0.25 * n * K)
    while done < M:
        k = min(chunk, M - done)
        blk = X[done:done + k]                          # (k, n, K)
        idx = rng.integers(0, n, size=(k, reps, n, K))
        res = np.take_along_axis(blk[:, None, :, :], idx, axis=2)
        if stat == "mean":
            s = res.mean(axis=(2, 3))
        elif stat == "iqm":
            flat = np.sort(res.reshape(k, reps, n * K), axis=2)
            hiq = n * K - cut_flat
            s = (flat[:, :, cut_flat:hiq].mean(axis=2) if hiq > cut_flat
                 else flat.mean(axis=2))
        else:
            raise ValueError(f"unknown stat {stat!r}")
        lo = np.quantile(s, alpha / 2.0, axis=1)
        hi = np.quantile(s, 1.0 - alpha / 2.0, axis=1)
        covered[done:done + k] = (lo <= 0.0) & (0.0 <= hi)
        widths[done:done + k] = hi - lo
        done += k
    return (float(covered.mean()), float(np.median(widths)),
            float(np.mean(widths <= 0.0)))


def _cs_cover(X, alpha):
    """(coverage at the last look, coverage under continuous monitoring, median width).

    A CS that reports (-inf, +inf) counts as covering, because it does: an
    infinite interval contains the truth and says nothing, which is the honest
    small-n report and exactly why the width column must be read next to it.
    """
    M, n = X.shape
    at_n = np.zeros(M, dtype=bool)
    ever = np.zeros(M, dtype=bool)
    widths = np.empty(M)
    for i in range(M):
        cs = t_cs(X[i], alpha=alpha)
        at_n[i] = (cs.lo[-1] <= 0.0) and (0.0 <= cs.hi[-1])
        ever[i] = not bool(((cs.lo > 0.0) | (cs.hi < 0.0)).any())
        widths[i] = cs.hi[-1] - cs.lo[-1]
    fin = widths[np.isfinite(widths)]
    return (float(at_n.mean()), float(ever.mean()),
            float(np.median(fin)) if fin.size else float("inf"))


def measure_honest_region(
    n_list=(3, 5, 7, 10),
    laws=("gaussian", "t3", "spike", "lognormal"),
    n_tasks_list=(1, 10),
    alpha: float = 0.05,
    n_mc: int = 2000,
    reps: int = STUDY_REPS,
    seed: int = 20260805,
) -> dict:
    """Run the Monte Carlo that HONEST_REGION records.  Pure CPU, numpy only.

    Returns {(law, n_runs, n_tasks): {...}} with realised coverage at nominal
    1-alpha.  The caller decides what the numbers MEAN; this function only
    measures.

    WHY n_tasks IS A DIMENSION AND NOT A DETAIL.  rliable's endorsement ("good
    for as few as N = 10 runs") was measured on a full (runs x tasks) score
    matrix aggregated by IQM, with tasks in the tens.  A per-comparison decision
    in this pipeline has ONE task -- a single (env, arm_i vs arm_j) cell -- and
    the IQM of a single column is a very different estimator from the IQM of a
    26-env matrix, because flattening pools n*K values instead of n.  Measuring
    only the 1-task case would leave "rliable says 10, we measure otherwise"
    looking like a contradiction when it is a scope difference; measuring both
    localises it.  The CS columns are filled for n_tasks=1 only, that being the
    shape a per-comparison CS actually eats.
    """
    out = {}
    for law in laws:
        spec = LAWS[law]
        for n in n_list:
            for K in n_tasks_list:
                # NOT hash(law): python randomises str hashing per process
                # (PYTHONHASHSEED), which would give this "reproducible" study a
                # different seed on every run.  Deterministic digest instead.
                tag = sum((i + 1) * ord(ch) for i, ch in enumerate(law))
                rng = np.random.default_rng(seed + 7919 * n + 104729 * K + tag)
                X = spec["fn"](rng, (n_mc, n, K))
                b_mean, w_mean, z_mean = _boot_cover(rng, X, alpha, reps, "mean")
                if spec["symmetric"]:
                    b_iqm, w_iqm, z_iqm = _boot_cover(rng, X, alpha, reps, "iqm")
                else:
                    b_iqm, w_iqm, z_iqm = None, None, None
                if K == 1:
                    c_at_n, c_ever, c_w = _cs_cover(X[:, :, 0], alpha)
                else:
                    c_at_n, c_ever, c_w = None, None, None
                out[(law, n, K)] = {
                    "boot_mean_cover": b_mean, "boot_mean_width": w_mean,
                    "boot_mean_zero_width_frac": z_mean,
                    "boot_iqm_cover": b_iqm, "boot_iqm_width": w_iqm,
                    "boot_iqm_zero_width_frac": z_iqm,
                    "cs_cover_at_n": c_at_n, "cs_cover_monitored": c_ever,
                    "cs_width": c_w, "n_mc": n_mc, "reps": reps, "alpha": alpha,
                }
    return out


# --------------------------------------------------------------------------
# The shipped table.  Produced by the command in HONEST_REGION_PROVENANCE and
# re-measured (and gated) by tests/test_smallsample.py part S1.
# --------------------------------------------------------------------------

HONEST_REGION_PROVENANCE = {
    "produced_by": ("python -c \"from avstat.smallsample import "
                    "measure_honest_region; print(measure_honest_region())\""),
    "date": "2026-08-05",
    "n_mc": 2000,
    "reps": STUDY_REPS,
    "alpha": 0.05,
    "nominal_coverage": 0.95,
    "gated_by": "tests/test_smallsample.py part S1 (re-runs the same MC)",
}

# Keys are (law, n_runs, n_tasks).  Nominal coverage 0.95 throughout.
# Read the `*_zero_width_frac` columns BEFORE the coverage columns: on the spike
# law almost every small resample is identical, the interval collapses to a
# point, and its 1.0000 coverage is the construction talking, not the estimator.
HONEST_REGION: dict = {
    ('gaussian', 3, 1): {'boot_mean_cover': 0.7725, 'boot_mean_width': 1.61755, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.773, 'boot_iqm_width': 1.61755, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': float('inf')},
    ('gaussian', 5, 1): {'boot_mean_cover': 0.8305, 'boot_mean_width': 1.407527, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.8895, 'boot_iqm_width': 1.803297, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 0.9995, 'cs_cover_monitored': 0.9995, 'cs_width': 6.929405},
    ('gaussian', 7, 1): {'boot_mean_cover': 0.8725, 'boot_mean_width': 1.277875, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.9165, 'boot_iqm_width': 1.483702, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 0.9915, 'cs_cover_monitored': 0.9915, 'cs_width': 3.225005},
    ('gaussian', 10, 1): {'boot_mean_cover': 0.9075, 'boot_mean_width': 1.123568, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.943, 'boot_iqm_width': 1.309707, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 0.9935, 'cs_cover_monitored': 0.9935, 'cs_width': 2.231365},
    ('lognormal', 3, 1): {'boot_mean_cover': 0.6395, 'boot_mean_width': 0.784678, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': float('inf')},
    ('lognormal', 5, 1): {'boot_mean_cover': 0.728, 'boot_mean_width': 0.795462, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': 0.973, 'cs_cover_monitored': 0.973, 'cs_width': 3.931934},
    ('lognormal', 7, 1): {'boot_mean_cover': 0.7705, 'boot_mean_width': 0.784585, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': 0.9115, 'cs_cover_monitored': 0.9115, 'cs_width': 1.894331},
    ('lognormal', 10, 1): {'boot_mean_cover': 0.8065, 'boot_mean_width': 0.740392, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': 0.877, 'cs_cover_monitored': 0.877, 'cs_width': 1.316704},
    ('spike', 3, 1): {'boot_mean_cover': 1.0, 'boot_mean_width': 0.0, 'boot_mean_zero_width_frac': 0.932, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 0.932, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': float('inf')},
    ('spike', 5, 1): {'boot_mean_cover': 1.0, 'boot_mean_width': 0.0, 'boot_mean_zero_width_frac': 0.905, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 0.905, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': 23.909224},
    ('spike', 7, 1): {'boot_mean_cover': 0.9995, 'boot_mean_width': 0.0, 'boot_mean_zero_width_frac': 0.866, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 0.866, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': 9.374571},
    ('spike', 10, 1): {'boot_mean_cover': 1.0, 'boot_mean_width': 0.0, 'boot_mean_zero_width_frac': 0.7905, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 0.7905, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': 5.472705},
    ('t3', 3, 1): {'boot_mean_cover': 0.7555, 'boot_mean_width': 1.189367, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.755, 'boot_iqm_width': 1.189367, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 1.0, 'cs_cover_monitored': 1.0, 'cs_width': float('inf')},
    ('t3', 5, 1): {'boot_mean_cover': 0.8345, 'boot_mean_width': 1.082061, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.9075, 'boot_iqm_width': 1.389199, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 0.999, 'cs_cover_monitored': 0.999, 'cs_width': 5.334605},
    ('t3', 7, 1): {'boot_mean_cover': 0.8735, 'boot_mean_width': 0.998969, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.9175, 'boot_iqm_width': 1.154624, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 0.997, 'cs_cover_monitored': 0.997, 'cs_width': 2.471604},
    ('t3', 10, 1): {'boot_mean_cover': 0.885, 'boot_mean_width': 0.926125, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.9295, 'boot_iqm_width': 1.008658, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': 0.9925, 'cs_cover_monitored': 0.9925, 'cs_width': 1.763864},
    ('gaussian', 3, 10): {'boot_mean_cover': 0.8735, 'boot_mean_width': 0.572044, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.8835, 'boot_iqm_width': 0.627121, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('gaussian', 5, 10): {'boot_mean_cover': 0.913, 'boot_mean_width': 0.487986, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.9215, 'boot_iqm_width': 0.536093, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('gaussian', 7, 10): {'boot_mean_cover': 0.928, 'boot_mean_width': 0.429463, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.932, 'boot_iqm_width': 0.470356, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('gaussian', 10, 10): {'boot_mean_cover': 0.928, 'boot_mean_width': 0.370526, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.932, 'boot_iqm_width': 0.408213, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('lognormal', 3, 10): {'boot_mean_cover': 0.8235, 'boot_mean_width': 0.445155, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('lognormal', 5, 10): {'boot_mean_cover': 0.85, 'boot_mean_width': 0.401933, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('lognormal', 7, 10): {'boot_mean_cover': 0.895, 'boot_mean_width': 0.365816, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('lognormal', 10, 10): {'boot_mean_cover': 0.9035, 'boot_mean_width': 0.326403, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': None, 'boot_iqm_width': None, 'boot_iqm_zero_width_frac': None, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('spike', 3, 10): {'boot_mean_cover': 0.9995, 'boot_mean_width': 0.0, 'boot_mean_zero_width_frac': 0.554, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 1.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('spike', 5, 10): {'boot_mean_cover': 0.992, 'boot_mean_width': 0.424264, 'boot_mean_zero_width_frac': 0.3815, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 1.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('spike', 7, 10): {'boot_mean_cover': 0.9955, 'boot_mean_width': 0.303046, 'boot_mean_zero_width_frac': 0.248, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 1.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('spike', 10, 10): {'boot_mean_cover': 0.9855, 'boot_mean_width': 0.353553, 'boot_mean_zero_width_frac': 0.131, 'boot_iqm_cover': 1.0, 'boot_iqm_width': 0.0, 'boot_iqm_zero_width_frac': 1.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('t3', 3, 10): {'boot_mean_cover': 0.8815, 'boot_mean_width': 0.49172, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.89, 'boot_iqm_width': 0.419141, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('t3', 5, 10): {'boot_mean_cover': 0.9185, 'boot_mean_width': 0.434063, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.931, 'boot_iqm_width': 0.356181, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('t3', 7, 10): {'boot_mean_cover': 0.9175, 'boot_mean_width': 0.385414, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.928, 'boot_iqm_width': 0.314016, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
    ('t3', 10, 10): {'boot_mean_cover': 0.9225, 'boot_mean_width': 0.336787, 'boot_mean_zero_width_frac': 0.0, 'boot_iqm_cover': 0.93, 'boot_iqm_width': 0.268663, 'boot_iqm_zero_width_frac': 0.0, 'cs_cover_at_n': None, 'cs_cover_monitored': None, 'cs_width': None},
}


@dataclass
class Routing:
    """Which instrument is admissible at this n, and on what measured evidence."""

    n: int
    instrument: str            # "cs" | "cs (decision) + bootstrap (report)" | "none"
    # Two DIFFERENT questions, kept apart because conflating them produced a
    # router that printed "endorsed=True" directly above a note calling the same
    # n an unendorsed strip:
    #   decision_instrument_holds  did OUR Monte Carlo measure the decision
    #                              instrument at or above nominal here?
    #   published_evidence_at_n    does anyone's PUBLISHED evidence cover this n?
    # At n = 5..9 the first is True on symmetric laws and the second is False.
    decision_instrument_holds: bool
    published_evidence_at_n: bool
    cs_can_be_finite: bool
    bootstrap_admissible: bool
    must_cross_check: bool
    evidence: dict = field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> dict:
        d = {"n": self.n, "instrument": self.instrument,
             "decision_instrument_holds": self.decision_instrument_holds,
             "published_evidence_at_n": self.published_evidence_at_n,
             "cs_can_be_finite": self.cs_can_be_finite,
             "bootstrap_admissible": self.bootstrap_admissible,
             "must_cross_check": self.must_cross_check, "note": self.note}
        d["evidence"] = self.evidence
        return d

    def __str__(self) -> str:
        if self.instrument == "none":
            # NOT "measured below nominal": below the floor the CS is INFINITE,
            # so its coverage is a trivial 1.0.  The defect is that it says
            # nothing, not that it says something wrong.
            return (f"n={self.n}: NO VERDICT POSSIBLE (below the structural floor; "
                    "the CS is unbounded here whatever the data)")
        return (f"n={self.n}: use {self.instrument}  ["
                + ("measured OK" if self.decision_instrument_holds else "MEASURED BELOW NOMINAL")
                + ("; published evidence" if self.published_evidence_at_n
                   else "; NO published evidence at this n")
                + ("; cross-check required" if self.must_cross_check else "") + "]")


# rliable's own endorsement boundary (arXiv:2108.13264 sec. 4.1, Figure 6
# caption: percentile CIs are good "for as few as N = 10 runs").  It is a
# CITATION, not a measurement of ours, and is labelled as such wherever it is
# used.  Our own measurement of what happens below it is HONEST_REGION.
N_BOOTSTRAP_ENDORSED = 10


def route(n: int, alpha: float = 0.05, rho: float = 1.0,
          table: Optional[dict] = None, law: str = "gaussian") -> Routing:
    """F-19's dispatch rule, with the measured evidence attached to the answer.

    The rule:
      n <  n_floor_t              no anytime-valid verdict is possible at all.
      n_floor_t <= n < 10         CS only.  This is the unendorsed strip: the CS
                                  is a finite-sample construction whose coverage
                                  is guaranteed by the inequality rather than by
                                  a sample-size argument, and the bootstrap has
                                  no published endorsement here.  Our own
                                  measurement of the bootstrap in this strip
                                  rides along in `evidence`.
      n >= 10                     both, and they must be CROSS-CHECKED: two
                                  intervals for the same quantity that do not
                                  intersect is an implementation bug or a broken
                                  assumption, not a statistical event.  Use
                                  `agreement()`.

    `law` selects which row of the measured table to attach; it does not change
    the routing, which depends only on n.
    """
    if n < 1:
        raise ValueError("route: n must be >= 1")
    tab = HONEST_REGION if table is None else table
    floor = n_floor_t(alpha, rho)
    # Attach the measured row for this law: the exact n when it was measured,
    # otherwise the nearest measured n, LABELLED as such so a reader never takes
    # an interpolated row for a measurement at their own n.
    # The per-comparison shape is ONE task (one env, one arm pair), so the
    # routing evidence is the n_tasks=1 row; the multi-task rows exist to locate
    # rliable's endorsement, not to license a decision here.
    ev = {}
    have = sorted(k[1] for k in tab if k[0] == law and k[2] == 1)
    if have:
        at = n if n in have else min(have, key=lambda k: (abs(k - n), k))
        ev = dict(tab[(law, at, 1)])
        ev["evidence_at_n"] = at
        ev["evidence_is_exact"] = (at == n)

    # `endorsed` is decided by OUR measurement, not by the citation: it asks
    # whether the DECISION instrument (the CS) was measured at or above nominal
    # for this law at this n.  Under skew it is not, at any n we tested, and the
    # router has to say so rather than inherit a boundary that was established
    # on symmetric data.
    nominal = 1.0 - alpha
    cs_cov = ev.get("cs_cover_at_n")
    boot_cov = ev.get("boot_mean_cover")
    cs_holds = (cs_cov is None) or (cs_cov >= nominal)
    skew_warning = ""
    if cs_cov is not None and cs_cov < nominal:
        skew_warning = (
            f" WARNING: the CS itself was measured at {cs_cov:.4f} coverage on law "
            f"'{law}' at n={ev.get('evidence_at_n')}, BELOW the nominal {nominal:.2f}. "
            "No instrument in the measured set holds its level here; the answer is "
            "more seeds or a less skewed metric, not a different interval.")

    if n < floor:
        return Routing(n=n, instrument="none", decision_instrument_holds=False,
                       published_evidence_at_n=False, cs_can_be_finite=False, bootstrap_admissible=False,
                       must_cross_check=False, evidence=ev,
                       note=(f"n={n} < n_floor_t({alpha},{rho})={floor}: the t-CS is "
                             "unbounded here whatever the data, so no anytime-valid "
                             "verdict exists. A bootstrap interval is NOT a substitute: "
                             + (f"measured bootstrap coverage at n={ev.get('evidence_at_n')} "
                                f"on '{law}' is {boot_cov:.4f} against a nominal "
                                f"{nominal:.2f}." if boot_cov is not None else
                                "see HONEST_REGION.")))
    if n < N_BOOTSTRAP_ENDORSED:
        return Routing(n=n, instrument="cs", decision_instrument_holds=bool(cs_holds),
                       published_evidence_at_n=False, cs_can_be_finite=True, bootstrap_admissible=False,
                       must_cross_check=False, evidence=ev,
                       note=(f"{floor} <= n < {N_BOOTSTRAP_ENDORSED}: the UNENDORSED "
                             "strip -- no published evidence covers it. The CS is the "
                             "decision instrument (its guarantee is finite-sample and "
                             "does not depend on n); the bootstrap is not endorsed by "
                             "rliable below N=10 and our own measurement puts it at "
                             + (f"{boot_cov:.4f}" if boot_cov is not None else "see table")
                             + f" against a nominal {nominal:.2f} here." + skew_warning))
    return Routing(n=n, instrument="cs (decision) + bootstrap (report)",
                   decision_instrument_holds=bool(cs_holds),
                   published_evidence_at_n=True, cs_can_be_finite=True,
                   bootstrap_admissible=True, must_cross_check=True, evidence=ev,
                   note=(f"n >= {N_BOOTSTRAP_ENDORSED}: rliable endorses percentile "
                         "bootstrap CIs from here, and they are narrower, so they are "
                         "admissible as a REPORT statistic. They are still not the "
                         "gate: our own measurement of the one-task shape this pipeline "
                         "actually decides on puts bootstrap coverage at "
                         + (f"{boot_cov:.4f}" if boot_cov is not None else "see table")
                         + f", below the nominal {nominal:.2f}, because rliable's "
                         "endorsement was established on a many-task IQM and does not "
                         "transfer unchanged to a single (env, arm-pair) cell. Compute "
                         "BOTH and assert they intersect (agreement()); a disjoint pair "
                         "is a bug report, not a finding." + skew_warning))


def agreement(cs_interval, boot_interval, label: str = "") -> dict:
    """Second-instrument check: two intervals for the same quantity must intersect.

    The brain's second-instrument rule, mechanised.  Both intervals target the
    same population quantity; on the intersection of their two good events (which
    has probability at least 1 - 2*alpha) BOTH contain it, so a disjoint pair
    means at least one of them is wrong.  Treating that as a statistical
    coincidence is how an implementation bug survives a green suite.

    Returns a dict rather than raising, so a report can print the disagreement
    with both intervals visible; `ok` is the bit.
    """
    lo1, hi1 = float(cs_interval[0]), float(cs_interval[1])
    lo2, hi2 = float(boot_interval[0]), float(boot_interval[1])
    lo, hi = max(lo1, lo2), min(hi1, hi2)
    ok = lo <= hi
    return {
        "ok": bool(ok), "label": label,
        "cs": (lo1, hi1), "bootstrap": (lo2, hi2),
        "intersection": (lo, hi) if ok else None,
        "cs_width": hi1 - lo1, "bootstrap_width": hi2 - lo2,
        "note": ("" if ok else
                 "DISJOINT: two intervals for the same quantity do not intersect. "
                 "This is an implementation bug or a violated assumption (wrong "
                 "bounds, misaligned pairing, non-iid stream), not a rare event."),
    }
