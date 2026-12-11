"""Report layer: rliable's robust aggregates, re-implemented in numpy.

DIVISION OF LABOUR, stated once here and again in the README, because getting it
wrong is how a campaign ends up peeking at a fixed-sample interval:

    rliable (Agarwal et al., NeurIPS 2021, arXiv:2108.13264)
        POST-HOC reporting.  You have finished the runs; you now want a robust
        summary of a (runs x tasks) score matrix and an interval that does not
        collapse under a single lucky seed.  The interval is a FIXED-SAMPLE
        bootstrap CI: it is valid for ONE look, at the sample size you chose in
        advance, and re-reading it after adding runs inflates its error rate
        exactly like any other fixed-sample interval.

    avstat.cs / avstat.quantile
        IN-FLIGHT decisions.  You are still running, you want to look whenever
        you like, and stop the moment the answer lands.  That is a confidence
        SEQUENCE, valid at any stopping time, and it costs roughly 2x the seeds
        (README sec. 1) for the privilege.

Neither replaces the other.  This module exists so a campaign can print the
familiar IQM-with-error-bars alongside the anytime-valid verdict, WITHOUT anyone
sliding into using the bootstrap interval as a stopping rule.  Every function
here therefore returns `anytime_valid: False` in its result, and the small-sample
router in avstat.smallsample is the thing that decides which one is admissible at
a given n.

FOUR CORRECTIONS applied to the source, none cosmetic:

 1. reps.  rliable's `get_interval_estimates` defaults to 50000 while its own
    `create_performance_profile` defaults to 2000, two orders of magnitude apart
    with no stated reason.  Neither is inherited.  DEFAULT_REPS here is fixed by
    a measured criterion (endpoint jitter across bootstrap seeds below 1% of the
    interval width) and the test re-measures it -- see tests/test_report.py Q/R3.

 2. RNG.  rliable's `StratifiedBootstrap.update_indices` accepts a
    `random_state` and then calls the GLOBAL `np.random.choice`, so its results
    move with an unrelated global seed.  Everything here takes an explicit
    `np.random.Generator`; there is no global-RNG path to forget to seed.

 3. Overlap.  rliable's default plot invites "do the two error bars overlap",
    which its own paper (Figure 2 caption) says is the wrong reading.  The
    decision entry point here is `paired_diff_bootstrap_ci` on the DIFFERENCE,
    with `equivalence_trichotomy` turning it into a verdict.  Marginal intervals
    are available but are not the decision.

 4. Dichotomy.  rliable's sec. 2 Remark declines significance tests on
    philosophical grounds.  A gate must return a bit, so the estimator is taken
    and the decision philosophy is not: `equivalence_trichotomy` needs a
    PRE-DECLARED margin and has an explicit "insufficient" outcome, which is the
    honest version of "we decline to dichotomise".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

__all__ = [
    "BootstrapCI",
    "DEFAULT_REPS",
    "iqm",
    "trim_mean",
    "mean_over_tasks",
    "stratified_bootstrap_ci",
    "paired_diff_bootstrap_ci",
    "equivalence_trichotomy",
    "bootstrap_reps_jitter",
]

# Fixed by MEASUREMENT, not inheritance.  Criterion: the smallest rep count at
# which the CI endpoints move by less than 1% of the interval width when ONLY
# the bootstrap seed changes.  The 1% tolerance is itself a declaration with a
# reason: reports here print three significant figures, so an endpoint that
# wanders by more than 1% of the width is quoting digits the RNG chose.
#
# The constant is set from the FITTED LAW, not from a threshold crossing, and
# the difference matters.  A percentile endpoint is a sample quantile of the
# bootstrap distribution, so its Monte-Carlo standard error falls like
# reps^(-1/2); the jitter measurement confirms that exponent empirically
# (fitted -0.458 / -0.473 / -0.463 on the three continuous shapes below,
# 32 seeds each, against the theoretical -0.5).  Reading a crossing point off
# noisy jitter estimates instead does not work and was tried first: the jitter
# estimate from k seeds carries ~1/sqrt(2(k-1)) relative error, which at k=16 is
# 18%, so a constant chosen at the crossing flips in and out of passing on
# re-measurement. Two drafts died that way before this note existed.
#
#   jitter(reps) ~ C / sqrt(reps),   C = worst 0.898 over the continuous shapes
#                                        (10x6 gaussian, 20x26 gaussian,
#                                         10x6 lognormal)
#   reps needed for the 1% tolerance  = (0.898/0.01)^2  = 8064
#   x2 safety margin, rounded         = 16000
#
# At 16000 the predicted jitter is 0.0071, i.e. 71% of the tolerance, so the
# 29% headroom exceeds the estimator's own noise and the gate is stable.
# Cost: 0.25 s per interval on a 10x6 matrix, 0.43 s on 20x26 -- a post-hoc
# report can afford it.
#
# Two things this REFUTED along the way, both recorded because they are the
# reason the gate exists: the first draft inherited rliable's 2000 (from
# `create_performance_profile`) and R3 failed it at 0.0178; the second tried
# 8000 and R3 failed it again at 0.0119.  rliable's OTHER default, 50000 in
# `get_interval_estimates`, is ~6x more than this criterion asks for, and the
# library gives no reason for either number.
#
# NOT part of the fit: a 5x1 matrix, whose jitter drops to EXACTLY zero by
# reps=8000.  With n=5 the bootstrap distribution has only C(9,4)=126 distinct
# resample multisets, so the percentile endpoints stop being random at all.
# That is a real regime, not an outlier to be smoothed over, and it is gated
# separately in R3 so that dropping it from the fit stays justified.
DEFAULT_REPS = 16000


@dataclass
class BootstrapCI:
    """A fixed-sample bootstrap interval.  Note `anytime_valid = False`."""

    point: float
    lo: float
    hi: float
    alpha: float
    reps: int
    seed: int
    aggregate: str
    task_bootstrap: bool
    n_runs: int
    n_tasks: int
    pooling: str
    method: str = "percentile"
    anytime_valid: bool = False
    warnings: list = field(default_factory=list)

    def width(self) -> float:
        return self.hi - self.lo

    def as_dict(self) -> dict:
        return {
            "point": self.point, "lo": self.lo, "hi": self.hi,
            "alpha": self.alpha, "reps": self.reps, "seed": self.seed,
            "aggregate": self.aggregate, "task_bootstrap": self.task_bootstrap,
            "n_runs": self.n_runs, "n_tasks": self.n_tasks,
            "pooling": self.pooling, "method": self.method,
            "anytime_valid": self.anytime_valid, "warnings": self.warnings,
        }

    def __str__(self) -> str:
        return (f"{self.aggregate}={self.point:+.4g}  "
                f"CI_{1-self.alpha:.0%}=({self.lo:+.4g}, {self.hi:+.4g})  "
                f"[fixed-sample, reps={self.reps}, seed={self.seed}, "
                f"task_bootstrap={self.task_bootstrap}]")


def _as_matrix(scores) -> np.ndarray:
    m = np.asarray(scores, dtype=np.float64)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2:
        raise ValueError("avstat.report: scores must be (runs x tasks)")
    if m.size == 0:
        raise ValueError("avstat.report: empty score matrix")
    if not np.all(np.isfinite(m)):
        raise ValueError("avstat.report: scores must all be finite")
    return m


def trim_mean(v, proportiontocut: float = 0.25, axis=None) -> float:
    """scipy.stats.trim_mean's convention, reproduced so scipy is not needed.

    The convention IS the semantics and is not interchangeable with an
    interpolating trimmed mean: the cut is `int(proportiontocut * n)` from each
    end of the SORTED values -- integer truncation, so with n = 6 and 0.25 it
    drops one value from each end, not 1.5.
    """
    a = np.asarray(v, dtype=np.float64)
    if axis is None:
        a = a.ravel()
        axis = 0
    n = a.shape[axis]
    lowercut = int(proportiontocut * n)
    uppercut = n - lowercut
    if lowercut >= uppercut:
        raise ValueError("trim_mean: proportiontocut too large for this n")
    srt = np.sort(a, axis=axis)
    sl = [slice(None)] * srt.ndim
    sl[axis] = slice(lowercut, uppercut)
    return float(np.mean(srt[tuple(sl)], axis=axis))


def iqm(scores) -> float:
    """Interquartile mean: 25%-trimmed mean of the FLATTENED (runs x tasks) matrix.

    The pooling convention is a semantic declaration, not an implementation
    detail (rliable's own `metrics.py` uses a DIFFERENT one for mean and median:
    those average over runs first and then aggregate across tasks, while
    `aggregate_iqm` flattens).  Flattening means a task with more runs carries
    more weight, and a task whose scores all sit in one tail can be trimmed away
    entirely.  Reported as `pooling="flattened"` on every interval built from it.
    """
    return trim_mean(_as_matrix(scores), 0.25, axis=None)


def mean_over_tasks(scores) -> float:
    """rliable's OTHER pooling: mean over runs within a task, then over tasks.

    Present so the two conventions can be printed side by side and the choice
    stops being invisible.
    """
    m = _as_matrix(scores)
    return float(np.mean(np.mean(m, axis=0)))


_AGG = {"iqm": (iqm, "flattened"), "mean": (mean_over_tasks, "task-then-run"),
        "median": (lambda s: float(np.median(np.mean(_as_matrix(s), axis=0))),
                   "task-then-run")}


def _resolve_agg(aggregate):
    if callable(aggregate):
        return aggregate, getattr(aggregate, "__name__", "custom"), "custom"
    key = str(aggregate).lower()
    if key not in _AGG:
        raise ValueError(f"avstat.report: unknown aggregate {aggregate!r}; "
                         f"known: {sorted(_AGG)} or a callable")
    fn, pooling = _AGG[key]
    return fn, key, pooling


def _stratified_indices(rng, n_runs, n_tasks, reps, task_bootstrap):
    """Run indices resampled WITH replacement independently inside each task.

    Shape (reps, n_runs, n_tasks).  Keeping the stratification is the whole
    point: pooling runs across tasks before resampling would let a task with a
    wide score range dominate the resample, which is the failure the stratified
    version exists to avoid.
    """
    idx = rng.integers(0, n_runs, size=(reps, n_runs, n_tasks))
    tasks = (rng.integers(0, n_tasks, size=(reps, n_tasks)) if task_bootstrap
             else np.broadcast_to(np.arange(n_tasks), (reps, n_tasks)))
    return idx, tasks


def _resample(m, idx, tasks):
    """Gather (reps, n_runs, n_tasks) resampled score matrices."""
    reps, n_runs, _ = idx.shape
    t = np.broadcast_to(tasks[:, None, :], idx.shape)
    return m[idx, t]


def stratified_bootstrap_ci(
    scores,
    aggregate="iqm",
    alpha: float = 0.05,
    reps: int = DEFAULT_REPS,
    seed: int = 20260805,
    task_bootstrap: bool = False,
    chunk: int = 512,
) -> BootstrapCI:
    """Percentile stratified-bootstrap CI for an aggregate of a (runs x tasks) matrix.

    scores : 2-D array, rows = runs/seeds, cols = tasks/envs.  A 1-D array is
             read as a single task.
    aggregate : "iqm" (default) | "mean" | "median" | a callable taking the matrix.
    task_bootstrap : resample the TASK set too.  Default False, i.e. the task set
             is treated as fixed and the interval describes uncertainty over runs
             only.  This is a declaration about what the interval means, and it
             travels on the result.
    method : percentile.  rliable's own comparison of four interval methods finds
             percentile both best-covering and narrowest at their sample sizes
             (arXiv:2108.13264 sec. 4.1), so the other three are not offered.

    NOT anytime-valid.  Reading this interval repeatedly as runs arrive is the
    peeking error the rest of this package exists to avoid; `anytime_valid=False`
    rides on the result so a consumer cannot claim otherwise by accident.
    """
    m = _as_matrix(scores)
    n_runs, n_tasks = m.shape
    fn, name, pooling = _resolve_agg(aggregate)
    if reps < 100:
        raise ValueError("stratified_bootstrap_ci: reps must be >= 100")
    rng = np.random.default_rng(seed)

    warns = []
    if n_runs < 3:
        warns.append(
            f"n_runs={n_runs}: a bootstrap over {n_runs} runs can only ever produce "
            f"{n_runs}^{n_runs} distinct resamples; the interval is a re-description "
            "of the sample, not an estimate of its uncertainty"
        )

    stats = np.empty(reps, dtype=np.float64)
    done = 0
    while done < reps:
        k = min(chunk, reps - done)
        idx, tasks = _stratified_indices(rng, n_runs, n_tasks, k, task_bootstrap)
        res = _resample(m, idx, tasks)
        for j in range(k):
            stats[done + j] = fn(res[j])
        done += k

    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return BootstrapCI(
        point=float(fn(m)), lo=lo, hi=hi, alpha=alpha, reps=int(reps),
        seed=int(seed), aggregate=name, task_bootstrap=bool(task_bootstrap),
        n_runs=n_runs, n_tasks=n_tasks, pooling=pooling, warnings=warns,
    )


def paired_diff_bootstrap_ci(
    scores_a,
    scores_b,
    aggregate="iqm",
    alpha: float = 0.05,
    reps: int = DEFAULT_REPS,
    seed: int = 20260805,
    task_bootstrap: bool = False,
    chunk: int = 512,
) -> BootstrapCI:
    """CI for the DIFFERENCE of aggregates, resampling both arms with the SAME indices.

    This is F-14 mechanised.  rliable's Figure 2 caption: "when CIs overlap,
    properly accounting for uncertainty entails computing CIs for score
    differences".  Two marginal intervals overlapping does NOT imply the
    difference covers zero, so reading two error bars against each other is both
    wrong and systematically conservative.

    Sharing the resample indices between the arms is what makes this a PAIRED
    difference: whatever seed-level luck a resample draws, both arms feel it, and
    it cancels in the difference exactly as the CRN argument in paired.py
    describes.  The two matrices must therefore have the same shape, and row i
    must be the SAME seed in both -- an unchecked misalignment here would
    silently destroy the cancellation while leaving the arithmetic valid, so the
    shape check is a hard error, not a warning.
    """
    ma, mb = _as_matrix(scores_a), _as_matrix(scores_b)
    if ma.shape != mb.shape:
        raise ValueError(
            f"paired_diff_bootstrap_ci: shapes differ ({ma.shape} vs {mb.shape}). "
            "A paired difference needs row i to be the same seed and column j the "
            "same task in both arms; align them before calling."
        )
    n_runs, n_tasks = ma.shape
    fn, name, pooling = _resolve_agg(aggregate)
    rng = np.random.default_rng(seed)

    stats = np.empty(reps, dtype=np.float64)
    done = 0
    while done < reps:
        k = min(chunk, reps - done)
        idx, tasks = _stratified_indices(rng, n_runs, n_tasks, k, task_bootstrap)
        ra, rb = _resample(ma, idx, tasks), _resample(mb, idx, tasks)
        for j in range(k):
            stats[done + j] = fn(ra[j]) - fn(rb[j])
        done += k

    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return BootstrapCI(
        point=float(fn(ma) - fn(mb)), lo=lo, hi=hi, alpha=alpha, reps=int(reps),
        seed=int(seed), aggregate=f"{name}_diff", task_bootstrap=bool(task_bootstrap),
        n_runs=n_runs, n_tasks=n_tasks, pooling=pooling,
    )


def equivalence_trichotomy(lo: float, hi: float, delta: float) -> str:
    """Turn a difference interval + a PRE-DECLARED margin into one word.

        delta must be fixed before the data and justified (an equivalence margin
        picked to fit the result is not a margin).  The natural anchor in this
        pipeline is the serial arm's own between-seed sd (STAT_PROTOCOL sec. 4.5
        criterion (a) already uses that scale), which is a measured quantity.

    Four outcomes, not three, because "the interval sits entirely ABOVE +delta"
    is a real and different answer from "inside the band":

        "worse"        hi <= -delta          a regression larger than the margin
        "equivalent"   -delta < lo, hi < delta   practically equivalent
        "better"       lo >=  delta          an improvement larger than the margin
        "insufficient" anything else         the interval straddles a boundary;
                                             the answer is more samples, and it
                                             is NEVER to be downgraded to
                                             "no difference"

    A gate consumer maps these to a bit however it likes; what it may not do is
    read "insufficient" as a pass.
    """
    if delta <= 0:
        raise ValueError("equivalence_trichotomy: delta must be > 0")
    if not (lo <= hi):
        raise ValueError(f"equivalence_trichotomy: need lo <= hi, got ({lo}, {hi})")
    if hi <= -delta:
        return "worse"
    if lo >= delta:
        return "better"
    if lo > -delta and hi < delta:
        return "equivalent"
    return "insufficient"


def bootstrap_reps_jitter(
    scores, reps_list=(250, 500, 1000, 2000, 4000, 8000), n_seeds: int = 8,
    aggregate="iqm", alpha: float = 0.05, base_seed: int = 7,
) -> dict:
    """How much do the CI endpoints move when ONLY the bootstrap seed changes?

    This is the measurement that fixes DEFAULT_REPS.  For each rep count it
    rebuilds the interval under `n_seeds` different RNG seeds and reports the
    endpoint spread as a fraction of the mean interval width.  A rep count whose
    jitter is a visible fraction of the width is a rep count at which the report
    is quoting digits the RNG chose.
    """
    out = {}
    for reps in reps_list:
        los, his = [], []
        for k in range(n_seeds):
            ci = stratified_bootstrap_ci(scores, aggregate=aggregate, alpha=alpha,
                                         reps=reps, seed=base_seed + 1000 * k)
            los.append(ci.lo)
            his.append(ci.hi)
        w = float(np.mean(np.asarray(his) - np.asarray(los)))
        jitter = max(float(np.std(los, ddof=1)), float(np.std(his, ddof=1)))
        out[reps] = {"width": w, "endpoint_sd": jitter,
                     "jitter_frac_of_width": jitter / w if w > 0 else float("inf")}
    return out
