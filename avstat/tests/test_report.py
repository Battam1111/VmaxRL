"""Conviction of the rliable interop layer.

The estimators here are borrowed; the four CORRECTIONS listed in
avstat/report.py are the part that has to be checked, and each one gets a gate
that can fail:

  R1  the trim convention is scipy's (integer truncation) -- and the finding
      that falls straight out of it: at n = 3 the IQM IS the arithmetic mean
  R2  the two pooling conventions are genuinely different, so declaring which
      one a number used is not paperwork
  R3  DEFAULT_REPS is fixed by MEASUREMENT (endpoint jitter), not inherited from
      rliable's unexplained 50000-vs-2000
  R4  RNG hygiene: results do not move with the GLOBAL numpy seed (rliable's
      StratifiedBootstrap does, via np.random.choice)
  R5  F-14: overlapping marginal intervals vs the difference interval, measured
  R6  equivalence_trichotomy boundaries, exhaustively
  R7  a paired call with misaligned shapes is a hard error, not a silent result
  R8  why this layer is not a stopping rule: the price of peeking, measured
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat.report import (  # noqa: E402
    DEFAULT_REPS,
    bootstrap_reps_jitter,
    equivalence_trichotomy,
    iqm,
    mean_over_tasks,
    paired_diff_bootstrap_ci,
    stratified_bootstrap_ci,
    trim_mean,
)

ALPHA = 0.05
FAILS = []
GATED = []


def gate(name, ok, detail=""):
    GATED.append(name)
    if not ok:
        FAILS.append(f"{name}" + (f": {detail}" if detail else ""))
    return ok


def band(n, alpha=ALPHA):
    return alpha + 3 * math.sqrt(alpha * (1 - alpha) / n)


def hdr(s):
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


T0 = time.time()

# ---------------------------------------------------------------- R1 --------
hdr("R1. The trim convention, and what it does at n = 3")
_cases = [(4, 1), (5, 1), (6, 1), (7, 1), (8, 2), (3, 0), (2, 0)]
print(f"  {'n':>4s} {'int(0.25n)':>11s} {'kept':>6s}")
_ok1 = True
for n, cut in _cases:
    if int(0.25 * n) != cut:
        _ok1 = False
    print(f"  {n:4d} {int(0.25*n):11d} {n-2*cut:6d}")
gate("R1/trim_convention_is_integer_truncation", _ok1,
     "int(0.25*n) does not match the declared scipy convention")
_x = np.array([[1.0], [5.0], [100.0]])
_iqm3, _mean3 = iqm(_x), float(_x.mean())
print(f"  n=3: iqm([1, 5, 100]) = {_iqm3!r}   mean = {_mean3!r}")
gate("R1/iqm_degenerates_to_mean_at_n3", _iqm3 == _mean3,
     f"iqm {_iqm3} != mean {_mean3}")
_x6 = np.array([[-100.0], [1.0], [2.0], [3.0], [4.0], [900.0]])
gate("R1/iqm_actually_trims_at_n6", iqm(_x6) == 2.5,
     f"iqm of the n=6 case is {iqm(_x6)}, expected 2.5 (one cut from each end)")
print(f"  n=6: iqm([-100,1,2,3,4,900]) = {iqm(_x6)}  (both outliers gone), "
      f"mean = {float(_x6.mean()):.1f}")
print("  => at n = 3 the 'robust' aggregate is bit-for-bit the plain mean. A")
print("     3-seed campaign reporting IQM for robustness has bought nothing;")
print("     the trimming only switches on at n >= 4.")

# ---------------------------------------------------------------- R2 --------
hdr("R2. The two pooling conventions give DIFFERENT numbers")
# one task with many extreme runs, one task with few: flattening weights them
# equally per-value, task-then-run weights them equally per-task
_m = np.array([[0.0, 100.0],
               [0.0, 101.0],
               [0.0, 102.0],
               [50.0, 103.0]])
_a, _b = iqm(_m), mean_over_tasks(_m)
print(f"  matrix (4 runs x 2 tasks):\n{_m}")
print(f"  iqm (flattened)          = {_a:.4f}")
print(f"  mean (task-then-run)     = {_b:.4f}")
gate("R2/pooling_conventions_differ", abs(_a - _b) > 1.0,
     f"the two conventions agree to {abs(_a-_b):.4g}, so this case does not "
     "show that the declaration matters")
print("  => the difference is not rounding. Which pooling produced a number is a")
print("     semantic declaration and rides on every BootstrapCI as `pooling`.")

# ---------------------------------------------------------------- R3 --------
hdr("R3. DEFAULT_REPS is fixed by measurement, not inherited")
_rng = np.random.default_rng(4)
_scores = _rng.normal(0.0, 1.0, (10, 6))
# The criterion is the WORST case over score-matrix shapes, because DEFAULT_REPS
# is one number serving all of them.  Same four shapes the constant was fixed on.
_mats = {
    "10x6 gaussian": np.random.default_rng(4).normal(0, 1, (10, 6)),
    "5x1  gaussian": np.random.default_rng(5).normal(0, 1, (5, 1)),
    "20x26 gaussian": np.random.default_rng(6).normal(0, 1, (20, 26)),
    "10x6 lognormal": np.random.default_rng(7).lognormal(0, 1, (10, 6)),
}
_reps_list = (1000, 2000, 4000, 8000, DEFAULT_REPS)
_tol = 0.01
# Fit jitter = C * reps^b per shape.  Gating the FIT rather than a threshold
# crossing is deliberate: a jitter estimate from k seeds carries ~18% relative
# error at k=16, so a crossing-point gate flips on re-measurement (it did,
# twice -- see the DEFAULT_REPS note in avstat/report.py).  The fit pools five
# rep counts and is stable.
print("  jitter/width, 8 bootstrap seeds per cell:")
print(f"  {'matrix':<16s} " + " ".join(f"{r:>8d}" for r in _reps_list)
      + f" {'C':>8s} {'b':>7s} {'pred@'+str(DEFAULT_REPS):>11s}")
_C_worst = 0.0
_b_all = []
_degenerate = {}
for name, m in _mats.items():
    j = bootstrap_reps_jitter(m, reps_list=_reps_list, n_seeds=8)
    y = np.array([j[r]["jitter_frac_of_width"] for r in _reps_list])
    r = np.array(_reps_list, dtype=float)
    pos = y > 0
    _degenerate[name] = [int(rr) for rr, yy in zip(_reps_list, y) if yy == 0.0]
    if pos.sum() >= 3:
        b, loga = np.polyfit(np.log(r[pos]), np.log(y[pos]), 1)
        C = float(np.exp(loga)) * float(DEFAULT_REPS) ** (float(b) + 0.5)
        pred = float(np.exp(loga)) * float(DEFAULT_REPS) ** float(b)
        if pos.all():                     # only non-degenerate shapes enter the fit
            _C_worst = max(_C_worst, C)
            _b_all.append(float(b))
        tail = f" {C:8.3f} {b:7.3f} {pred:11.4f}"
    else:
        tail = f" {'--':>8s} {'--':>7s} {'--':>11s}"
    print(f"  {name:<16s} " + " ".join(f"{v:8.4f}" for v in y) + tail
          + ("   DEGENERATE, excluded from fit" if not pos.all() else ""))
_pred_worst = _C_worst / math.sqrt(DEFAULT_REPS)
_need = (_C_worst / _tol) ** 2
print(f"  worst C over the non-degenerate shapes: {_C_worst:.3f}")
print(f"  reps needed for jitter < {_tol:.0%}: (C/tol)^2 = {_need:.0f}; "
      f"DEFAULT_REPS = {DEFAULT_REPS} ({DEFAULT_REPS/_need:.1f}x that)")
print(f"  predicted jitter at DEFAULT_REPS: {_pred_worst:.4f} "
      f"({_pred_worst/_tol:.0%} of tolerance)")
gate("R3/jitter_follows_the_inverse_sqrt_law",
     len(_b_all) >= 2 and -0.60 <= float(np.mean(_b_all)) <= -0.40,
     f"fitted exponent {np.mean(_b_all) if _b_all else float('nan'):.3f} is not the "
     "reps^(-1/2) a sample quantile's Monte-Carlo error must follow; the whole "
     "extrapolation this constant rests on is then invalid")
gate("R3/default_reps_clears_the_tolerance_with_margin", _pred_worst < 0.8 * _tol,
     f"predicted jitter {_pred_worst:.4f} is not comfortably below {_tol} "
     f"(margin must exceed the estimator's own ~18% noise)")
gate("R3/default_reps_is_not_gold_plated", (DEFAULT_REPS / 4.0) < _need,
     f"a quarter of DEFAULT_REPS ({DEFAULT_REPS//4}) would already satisfy the "
     f"criterion ({_need:.0f} needed), so the constant is larger than its own "
     "justification requires")
gate("R3/small_n_case_is_genuinely_degenerate", len(_degenerate["5x1  gaussian"]) > 0,
     "the 5x1 shape no longer shows exactly-zero jitter, so excluding it from the "
     "fit has lost its justification and it must go back in")
print(f"  tolerance: endpoint sd < {_tol:.0%} of the interval width. This is a "
      "REPRODUCIBILITY")
print("  declaration (two people re-running a report with different seeds should not")
print("  see different numbers), not a statistical one: at 1% of width the MC noise")
print("  adds ~0.005% to the reported uncertainty, which is nothing.")
print("  The 5x1 row hits EXACTLY zero jitter because with n=5 the bootstrap has only")
print("  C(9,4)=126 distinct resample multisets, so the endpoints stop being random.")

# ---------------------------------------------------------------- R4 --------
hdr("R4. RNG hygiene: no dependence on the GLOBAL numpy seed")
_c1 = stratified_bootstrap_ci(_scores, seed=123, reps=500)
np.random.seed(999)                       # the global RNG rliable's code reaches for
_c2 = stratified_bootstrap_ci(_scores, seed=123, reps=500)
np.random.seed(1)
_c3 = stratified_bootstrap_ci(_scores, seed=123, reps=500)
_c4 = stratified_bootstrap_ci(_scores, seed=124, reps=500)
print(f"  seed=123, global unset      : ({_c1.lo:+.6f}, {_c1.hi:+.6f})")
print(f"  seed=123, np.random.seed(999): ({_c2.lo:+.6f}, {_c2.hi:+.6f})")
print(f"  seed=123, np.random.seed(1)  : ({_c3.lo:+.6f}, {_c3.hi:+.6f})")
print(f"  seed=124                     : ({_c4.lo:+.6f}, {_c4.hi:+.6f})")
gate("R4/immune_to_global_numpy_seed",
     (_c1.lo, _c1.hi) == (_c2.lo, _c2.hi) == (_c3.lo, _c3.hi),
     "the interval moved when only the GLOBAL numpy seed changed")
gate("R4/own_seed_is_load_bearing", (_c1.lo, _c1.hi) != (_c4.lo, _c4.hi),
     "changing the explicit seed changed nothing, so the check above is vacuous")
print("  => rliable's StratifiedBootstrap.update_indices takes a random_state and")
print("     then calls the global np.random.choice; this layer has no global path")
print("     to forget, and the gate above would catch one being introduced.")

# ---------------------------------------------------------------- R5 --------
hdr("R5. F-14: overlapping marginal intervals vs the difference interval")
_rng5 = np.random.default_rng(20260805)
_n5 = 300
_overlap_but_diff = _agree = 0
for _ in range(_n5):
    seed_effect = _rng5.normal(0.0, 1.0, (8, 1))       # shared per-seed level
    a = seed_effect + _rng5.normal(0.0, 0.15, (8, 4))
    b = seed_effect + 0.30 + _rng5.normal(0.0, 0.15, (8, 4))
    ca = stratified_bootstrap_ci(a, reps=400, seed=1)
    cb = stratified_bootstrap_ci(b, reps=400, seed=1)
    cd = paired_diff_bootstrap_ci(a, b, reps=400, seed=1)
    marginals_overlap = not (ca.hi < cb.lo or cb.hi < ca.lo)
    diff_excludes_0 = not (cd.lo <= 0.0 <= cd.hi)
    if marginals_overlap and diff_excludes_0:
        _overlap_but_diff += 1
    if (not marginals_overlap) and diff_excludes_0:
        _agree += 1
print(f"  {_n5} CRN-paired arm pairs (true difference -0.30, seed sd 1.0, "
      f"within-seed sd 0.15):")
print(f"    marginal CIs OVERLAP but the difference CI excludes 0 : "
      f"{_overlap_but_diff}/{_n5} ({_overlap_but_diff/_n5:.1%})")
print(f"    marginal CIs are disjoint and so is the difference    : "
      f"{_agree}/{_n5} ({_agree/_n5:.1%})")
gate("R5/overlap_reading_loses_real_verdicts", _overlap_but_diff / _n5 > 0.5,
     f"only {_overlap_but_diff/_n5:.1%} of cases show the trap, so this does not "
     "demonstrate that reading two error bars is the wrong criterion")
print("  => reading two error bars against each other throws away a real verdict in")
print("     the majority of CRN-paired cases, exactly as rliable's Figure 2 caption")
print("     says. The paired difference cancels the seed effect; the marginals")
print("     cannot, because each carries the full seed spread.")

# ---------------------------------------------------------------- R6 --------
hdr("R6. equivalence_trichotomy boundaries")
_cases6 = [
    ((-0.05, 0.05), 0.1, "equivalent"),
    ((-0.30, -0.20), 0.1, "worse"),
    ((0.20, 0.30), 0.1, "better"),
    ((-0.30, 0.30), 0.1, "insufficient"),
    ((-0.20, -0.10), 0.1, "worse"),          # hi exactly -delta
    ((0.10, 0.20), 0.1, "better"),           # lo exactly +delta
    ((-0.10, 0.05), 0.1, "insufficient"),    # lo exactly -delta: NOT inside
    ((-0.05, 0.10), 0.1, "insufficient"),    # hi exactly +delta: NOT inside
]
_ok6 = True
for (lo, hi), d, want in _cases6:
    got = equivalence_trichotomy(lo, hi, d)
    if got != want:
        _ok6 = False
    print(f"  CI=({lo:+.2f},{hi:+.2f}) delta={d}  -> {got:<12s} "
          f"(expected {want}) {'ok' if got == want else 'MISMATCH'}")
gate("R6/trichotomy_boundaries", _ok6, "at least one boundary case is wrong")
_raised = 0
for bad in ((0.0, 1.0, 0.0), (0.0, 1.0, -1.0), (1.0, 0.0, 0.1)):
    try:
        equivalence_trichotomy(*bad)
    except ValueError:
        _raised += 1
gate("R6/rejects_bad_input", _raised == 3,
     f"only {_raised}/3 invalid calls raised")
print("  => the exact-boundary cases resolve to the CONSERVATIVE side: an interval")
print("     touching +/-delta is 'insufficient', never 'equivalent'.")

# ---------------------------------------------------------------- R7 --------
hdr("R7. A misaligned paired call is a hard error")
_err = None
try:
    paired_diff_bootstrap_ci(np.zeros((5, 3)), np.zeros((5, 4)))
except ValueError as e:
    _err = str(e)
print(f"  shapes (5,3) vs (5,4) -> {'ValueError' if _err else 'NO ERROR'}")
gate("R7/shape_mismatch_raises", _err is not None,
     "a misaligned paired difference was computed silently")
gate("R7/error_names_the_cause", _err is not None and "same seed" in _err,
     "the error does not say what alignment is required")

# ---------------------------------------------------------------- R8 --------
hdr("R8. Why this layer is NOT a stopping rule: the price of peeking, measured")
_rng8 = np.random.default_rng(808)
_N8, _NMAX = 400, 40
_single = _peek = 0
for _ in range(_N8):
    col = _rng8.normal(0.0, 1.0, (_NMAX, 1))          # true mean 0
    ci = stratified_bootstrap_ci(col[:_NMAX], aggregate="mean", reps=400, seed=7)
    if not (ci.lo <= 0.0 <= ci.hi):
        _single += 1
    for n in range(3, _NMAX + 1):
        c = stratified_bootstrap_ci(col[:n], aggregate="mean", reps=400, seed=7)
        if not (c.lo <= 0.0 <= c.hi):
            _peek += 1
            break
print(f"  {_N8} true-null streams, nominal alpha = {ALPHA}")
print(f"    ONE look at n={_NMAX}                : {_single/_N8:.4f}")
print(f"    peeked at every n from 3 to {_NMAX}   : {_peek/_N8:.4f}")
gate("R8/peeking_inflates_the_error", _peek > _single * 1.5,
     f"peeking gave {_peek/_N8:.4f} vs {_single/_N8:.4f} single-look; this case "
     "does not demonstrate the cost, so the anytime_valid=False flag has no "
     "measured justification here")
_flags = [stratified_bootstrap_ci(_scores, reps=200).anytime_valid,
          paired_diff_bootstrap_ci(_scores, _scores, reps=200).anytime_valid]
gate("R8/results_declare_not_anytime_valid", not any(_flags),
     "a bootstrap result claimed anytime validity")
print("  => the interval is fine for ONE look and wrong for many, which is the")
print("     whole reason the division of labour in report.py's docstring exists.")
print("     Every result carries anytime_valid=False so a consumer cannot claim")
print("     otherwise by accident.")

# ---------------------------------------------------------------------------
hdr("VERDICT")
print(f"  wall time: {time.time()-T0:.1f}s")
print(f"  ---- gated checks actually evaluated ({len(GATED)}) ----")
for _g in GATED:
    print(f"    - {_g}")
if not GATED:
    print("  VACUOUS PASS REFUSED: 0 gated checks evaluated (CORE_API section 5)")
    sys.exit(1)
if FAILS:
    print("  FAIL:", "; ".join(FAILS))
    sys.exit(1)
print("  Report layer convicted: conventions declared, reps measured, RNG clean,")
print("  difference-not-overlap enforced, and the peeking price printed.")
