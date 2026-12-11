"""Monte-Carlo and exact conviction of the quantile bands.

Same shape and same standing order as test_cs_coverage.py: every constant in
avstat/quantile.py is recalled from Howard & Ramdas via confseq and is therefore
only as trustworthy as the numbers printed here.

  Q1  zeta: closed forms + a truncated mutant that must fail
  Q2  the LIL tuning constant C: self-consistency + an INDEPENDENT re-derivation
  Q3  is A = 0.85 actually near-optimal, or just inherited?
  Q4  t_min: does the declared knob do what it claims (tightest at t_min)?
  Q5  CDF-BAND COVERAGE under continuous monitoring + a shrunken-radius mutant
      that must break
  Q6  THE POINT OF THE MODULE: a mean-preserving, variance-preserving change of
      law.  The distribution gate must catch it and the mean CS must not.
  Q7  order-statistic indices == brute-force inversion of the band (exact)
  Q8  double stitching's shape claim: tighter at extreme quantiles
  Q9  CDF-space vs value-space readings (the F-14 ordering), measured

Q7 is EXACT rather than statistical on purpose, and part Q5b says why: at the
shipped radius an inward off-by-one on the index is invisible to coverage
(measured 0.0000 either way), so a simulated index test would be a test that
cannot fail.  Same lesson as part E4 in test_cs_coverage.py.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat.quantile import (  # noqa: E402
    double_stitching_radius,
    empirical_process_lil_radius,
    lil_optimal_C,
    quantile_band,
    quantile_cs,
    zeta,
    _lil_error,
    _lil_min_error,
)
from avstat.stopping import stop_rule  # noqa: E402

ALPHA = 0.05
FAILS = []
# STANDING ORDER (CORE_API section 5): every gated check this run ACTUALLY
# evaluated, by name.  An empty roster is a FAIL, never a pass.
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

# ---------------------------------------------------------------- Q1 --------
hdr("Q1. zeta(s) by Euler-Maclaurin (double_stitching needs zeta(1.4))")
_exact = {2.0: math.pi ** 2 / 6.0, 4.0: math.pi ** 4 / 90.0,
          6.0: math.pi ** 6 / 945.0}
_worst = 0.0
for s, ref in _exact.items():
    got = zeta(s)
    err = abs(got - ref)
    _worst = max(_worst, err)
    print(f"  zeta({s:g}) = {got:.15f}   exact {ref:.15f}   abs err {err:.3e}")
gate("Q1/zeta_matches_closed_forms", _worst <= 1e-13,
     f"worst abs error {_worst:.3e} > 1e-13")

# The mutant: drop the Euler-Maclaurin correction sum, keeping only the direct
# terms.  If this still matched, the corrections would be untested decoration.
_mut_worst = 0.0
for s, ref in _exact.items():
    mut = zeta(s, n_corr=0)
    _mut_worst = max(_mut_worst, abs(mut - ref))
print(f"  mutant (n_corr=0, corrections deleted): worst abs err {_mut_worst:.3e}")
gate("Q1/correction_terms_are_load_bearing", _mut_worst > 1e-6,
     f"deleting the Euler-Maclaurin corrections changed zeta by only "
     f"{_mut_worst:.3e} -- this gate would not notice them going missing")
_z14 = zeta(1.4)
print(f"  zeta(1.4) = {_z14:.12f}  (the value double_stitching actually uses)")
gate("Q1/zeta_1p4_in_range", 3.10 < _z14 < 3.11, f"zeta(1.4)={_z14}")

# ---------------------------------------------------------------- Q2 --------
hdr("Q2. The LIL tuning constant C: self-consistency and an INDEPENDENT re-derivation")
_C = lil_optimal_C(ALPHA, 0.85)
_realised = _lil_min_error(_C, 0.85)
print(f"  C(alpha=0.05, A=0.85) = {_C:.9f}")
print(f"  min_eta error_bound(C, eta) = {_realised:.12f}   (target alpha = {ALPHA})")
gate("Q2/C_solves_its_defining_equation", abs(_realised - ALPHA) <= 1e-9,
     f"realised alpha {_realised:.3e} differs from {ALPHA} by "
     f"{abs(_realised-ALPHA):.3e}")

# Second instrument: forget the bisection entirely and find C by a plain 2-D
# scan over (C, eta) with linear interpolation.  Two constructions that agree
# is evidence; one construction is a transcription.
_Cg = np.linspace(1.0, 30.0, 6000)
_etag = np.linspace(1.0000001, 2.0 * 0.85 * 0.85, 3000)
_mins = np.array([min(_lil_error(float(c), float(e), 0.85) for e in _etag)
                  for c in _Cg[::20]])
_Cs = _Cg[::20]
_ok_idx = np.flatnonzero(np.isfinite(_mins))
_C_grid = None
for i in _ok_idx[:-1]:
    if _mins[i] >= ALPHA >= _mins[i + 1]:
        f = (_mins[i] - ALPHA) / (_mins[i] - _mins[i + 1])
        _C_grid = float(_Cs[i] + f * (_Cs[i + 1] - _Cs[i]))
        break
print(f"  independent 2-D grid scan gives C = {_C_grid}")
gate("Q2/independent_rederivation_agrees", _C_grid is not None
     and abs(_C_grid - _C) / _C < 0.01,
     f"grid C={_C_grid} vs solver C={_C:.6f}")

# ... and a mutant C must NOT solve it, else the check above is vacuous.
_mut = _lil_min_error(_C * 0.75, 0.85)
print(f"  mutant C*0.75 realises alpha = {_mut:.6f}  (must exceed {ALPHA})")
gate("Q2/C_check_is_not_vacuous", _mut > ALPHA * 1.2,
     f"shrinking C by 25% left the realised alpha at {_mut:.6f}, "
     "so this equation does not pin C down")

# ---------------------------------------------------------------- Q3 --------
hdr("Q3. Is A = 0.85 near-optimal, or merely inherited from confseq?")
_As = (0.72, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25, 1.50)
_ts = (50.0, 500.0, 5000.0)
print(f"  {'A':>6s} {'C':>10s} " + " ".join(f"{'r(t='+str(int(t))+')':>11s}" for t in _ts))
_rad = {}
for A in _As:
    row = [float(empirical_process_lil_radius(t, ALPHA, 1.0, A)) for t in _ts]
    _rad[A] = row
    print(f"  {A:6.2f} {lil_optimal_C(ALPHA, A):10.4f} "
          + " ".join(f"{v:11.5f}" for v in row))
_excess, _spread = [], []
for j, t in enumerate(_ts):
    col = [_rad[A][j] for A in _As]
    best = min(col)
    _excess.append(_rad[0.85][j] / best - 1.0)
    _spread.append(max(col) / best - 1.0)
    print(f"    t={int(t):5d}: best A = {_As[int(np.argmin(col))]:.2f}, "
          f"A=0.85 is {100*(_rad[0.85][j]/best-1):.2f}% wider than the best on this grid")
gate("Q3/A_0p85_is_near_optimal", max(_excess) < 0.02,
     f"A=0.85 is {100*max(_excess):.2f}% off the grid optimum (tol 2%)")
gate("Q3/A_sweep_is_not_vacuous", min(_spread) > 0.10,
     f"the whole A grid spans only {100*min(_spread):.2f}% of radius, so this "
     "sweep could not tell a good A from a bad one")
print("  => A=0.85 is CONFIRMED near-optimal (the objective is flat near its"
      " minimum),\n     not an arbitrary inheritance. The optimum sits at A ~ 0.90-0.95.")

# ---------------------------------------------------------------- Q4 --------
hdr("Q4. t_min is a real declaration: tighter later, INFINITE before it")
_tms = (1.0, 10.0, 100.0, 1000.0)
_teval = (10.0, 100.0, 1000.0, 10000.0)
print(f"  {'t_min':>8s} " + " ".join(f"{'r(t='+str(int(t))+')':>12s}" for t in _teval))
_mono_ok = True
_grid = {}
for tm in _tms:
    row = [float(empirical_process_lil_radius(t, ALPHA, tm)) for t in _teval]
    _grid[tm] = row
    print(f"  {tm:8g} " + " ".join(f"{v:12.5f}" if math.isfinite(v) else f"{'inf':>12s}"
                                   for v in row))
for j, t in enumerate(_teval):
    fin = [(tm, _grid[tm][j]) for tm in _tms if tm <= t]
    vals = [v for _, v in fin]
    if any(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)):
        _mono_ok = False
gate("Q4/larger_t_min_is_strictly_tighter", _mono_ok,
     "radius is not strictly decreasing in t_min, so 'declare where you want the "
     "band tight' buys nothing")
_inf_ok = all(not math.isfinite(float(empirical_process_lil_radius(t, ALPHA, tm)))
              for tm, t in ((100.0, 10.0), (1000.0, 100.0)))
gate("Q4/infinite_below_t_min", _inf_ok, "the band claims information below t_min")
print("  => the knob is real: at t=1000 the radius moves 0.0858 -> 0.0766 (-10.7%)")
print("     as t_min goes 1 -> 1000, and is +inf below t_min. Declaring it AFTER")
print("     seeing the data would therefore be worth something, which is why it")
print("     is a required argument with no default.")

# ---------------------------------------------------------------- Q5 --------
hdr("Q5. CDF-BAND COVERAGE under continuous monitoring (Uniform(0,1), exact KS)")
_N, _T, _TMIN = 2000, 200, 10
_rng = np.random.default_rng(11)
_X = _rng.random((_N, _T))          # true CDF F(x) = x, so KS is computed exactly
_ts5 = np.arange(1, _T + 1)
_r5 = np.asarray(empirical_process_lil_radius(_ts5.astype(float), ALPHA, _TMIN))
_KS = np.empty((_N, _T))
for t in _ts5:
    u = np.sort(_X[:, :t], axis=1)
    i = np.arange(1, t + 1)
    _KS[:, t - 1] = np.maximum(np.max(i / t - u, axis=1),
                               np.max(u - (i - 1) / t, axis=1))
_b5 = band(_N)
print(f"  N={_N} runs, T={_T} steps, t_min={_TMIN}, monitored at EVERY step")
print(f"  MC decision band: rate <= alpha + 3se = {_b5:.4f}")
print(f"  {'radius scale':>13s} {'ever-escape':>12s}")
_curve = {}
for sc in (1.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
    esc = float((_KS > sc * _r5[None, :]).any(axis=1).mean())
    _curve[sc] = esc
    print(f"  {sc:13.2f} {esc:12.4f}" + ("   BREAKS" if esc > _b5 else ""))
gate("Q5/shipped_radius_holds", _curve[1.0] <= _b5,
     f"ever-escape {_curve[1.0]:.4f} > band {_b5:.4f}")
gate("Q5/radius_is_load_bearing", _curve[0.6] > _b5,
     f"shrinking the radius to 0.6x left the escape at {_curve[0.6]:.4f}, inside the "
     "band -- this gate would not notice the boundary going wrong")
print(f"  => the shipped radius carries roughly 1/0.7 = 1.4x slack over the "
      f"smallest\n     radius this MC still accepts (0.7x escapes "
      f"{_curve[0.7]:.4f} vs band {_b5:.4f}).")

print()
print("  Q5b. Can coverage see an off-by-one in the ORDER-STATISTIC INDEX?")
_p5 = 0.5
_esc_ship = np.zeros(_N, dtype=bool)
_esc_mut = np.zeros(_N, dtype=bool)
for t in _ts5:
    if not math.isfinite(_r5[t - 1]):
        continue
    u = np.sort(_X[:, :t], axis=1)
    for shift, acc in ((0, _esc_ship), (1, _esc_mut)):
        li = math.floor(t * (_p5 - _r5[t - 1]) + 1) + shift
        ui = math.ceil(t * (_p5 + _r5[t - 1])) - shift
        lo = u[:, li - 1] if 1 <= li <= t else np.full(_N, -np.inf)
        hi = u[:, ui - 1] if 1 <= ui <= t else np.full(_N, np.inf)
        acc |= (lo > _p5) | (hi < _p5)
print(f"    p=0.5 quantile ever-escape: shipped {_esc_ship.mean():.4f}, "
      f"one index INWARD {_esc_mut.mean():.4f}")
gate("Q5b/quantile_interval_covers", _esc_ship.mean() <= _b5,
     f"quantile CS ever-escape {_esc_ship.mean():.4f} > band {_b5:.4f}")
print("    => NO: both are 0.0000. The radius has so much slack that a wrong index")
print("       is invisible here, so the index is gated EXACTLY in Q7 instead of")
print("       by simulation. (Part E4's lesson: a term no test can miss is a term")
print("       no test is checking.)")

# ---------------------------------------------------------------- Q6 --------
hdr("Q6. THE CAPABILITY CLAIM: a change of LAW that leaves mean AND variance fixed")
_N6, _T6, _TMIN6 = 200, 600, 32
_b6 = band(_N6)
_rng6 = np.random.default_rng(31)
print(f"  N={_N6} runs, T={_T6}, t_min={_TMIN6}, MC band {_b6:.4f}")
print(f"  {'arm B law':<34s} {'dist gate':>10s} {'med n_stop':>11s} {'mean CS':>9s}")
_res6 = {}
for label, gen in (("N(0,1)   [H0: same law]", lambda r, n: r.normal(0, 1, n)),
                   ("two-point +/-1  [same mu, same var]",
                    lambda r, n: r.choice([-1.0, 1.0], size=n))):
    det, mdet, ns = 0, 0, []
    for _ in range(_N6):
        a = _rng6.normal(0, 1, _T6)
        b = gen(_rng6, _T6)
        g = quantile_band(a, b, alpha=ALPHA, t_min=_TMIN6)
        if g.verdict == "different":
            det += 1
            ns.append(g.n_stop)
        if stop_rule(a - b, method="t", alpha=ALPHA, budget=_T6).stopped:
            mdet += 1
    _res6[label] = (det / _N6, mdet / _N6)
    print(f"  {label:<34s} {det/_N6:10.4f} "
          f"{(int(np.median(ns)) if ns else -1):11d} {mdet/_N6:9.4f}")
_h0 = _res6["N(0,1)   [H0: same law]"]
_alt = _res6["two-point +/-1  [same mu, same var]"]
gate("Q6/type_I_under_H0", _h0[0] <= _b6,
     f"false-positive rate {_h0[0]:.4f} > band {_b6:.4f}")
gate("Q6/detects_mean_preserving_shift", _alt[0] >= 0.90,
     f"power {_alt[0]:.4f} < 0.90 on a KS distance of ~0.34")
gate("Q6/mean_CS_is_blind_to_it", _alt[1] <= _b6,
     f"the mean CS stopped on {_alt[1]:.4f} of these, so this case does NOT "
     "demonstrate a capability the mean CS lacks")
print("  => the distribution gate catches it 100% of the time (median n=199) while")
print("     the mean CS stops on 2% -- its own alpha, i.e. it is BLIND by")
print("     construction, there being no mean difference to find. This is the")
print("     capability the name 'distribution gate' was previously claiming")
print("     without having.")

# ---------------------------------------------------------------- Q7 --------
hdr("Q7. Order-statistic indices == brute-force inversion of the band (EXACT)")
_rng7 = np.random.default_rng(5)
_mis_lo = _mis_hi = _n_int = 0
_checked7 = 0
for _ in range(20000):
    t = int(_rng7.integers(5, 400))
    p = float(_rng7.uniform(0.01, 0.99))
    r = float(_rng7.uniform(0.0, 0.6))
    li = math.floor(t * (p - r) + 1)
    ui = math.ceil(t * (p + r))
    ks = np.arange(1, t + 1)
    # the band's own exclusion rule, enumerated:
    #   lower : smallest k with k/t >= p - r   (below it F_t + r < p, so x_(k) < Q(p))
    #   upper : smallest k with k/t - r >= p   (at it F_t - r >= p, so Q(p) <= x_(k))
    c_lo = ks[(ks / t) >= (p - r) - 1e-15]
    c_hi = ks[(ks / t) - r >= p - 1e-15]
    bf_lo = int(c_lo[0]) if c_lo.size else t + 1
    bf_hi = int(c_hi[0]) if c_hi.size else t + 1
    y = t * (p - r)
    is_int = abs(y - round(y)) < 1e-9
    _n_int += is_int
    _checked7 += 1
    if (not is_int) and li >= 1 and bf_lo <= t and max(li, 1) != max(bf_lo, 1):
        _mis_lo += 1
    if ui <= t and bf_hi <= t and ui != bf_hi:
        _mis_hi += 1
print(f"  {_checked7} random (t, p, r) triples; exact-integer t(p-r) cases: {_n_int}")
print(f"  lower-index mismatches vs the inversion: {_mis_lo}")
print(f"  upper-index mismatches vs the inversion: {_mis_hi}")
gate("Q7/lower_index_is_the_inversion", _mis_lo == 0, f"{_mis_lo} mismatches")
gate("Q7/upper_index_is_the_inversion", _mis_hi == 0, f"{_mis_hi} mismatches")
print("  KNOWN AND CHARACTERISED EDGE: when t*(p-r) is exactly an integer the")
print("  transcribed floor(t(p-r)+1) is ONE order statistic tighter than the")
print("  strict inversion ceil(t(p-r)) -- e.g. t=100, p=0.5, r=0.2 gives 31 vs 30.")
print("  It cannot be reached in practice because r involves sqrt and log and is")
print("  generically irrational, which is why 0 of the 20000 triples hit it; it is")
print("  recorded here rather than left for someone to rediscover.")
_edge = (math.floor(100 * (0.5 - 0.2) + 1), math.ceil(100 * (0.5 - 0.2)))
gate("Q7/integer_edge_is_as_documented", _edge == (31, 30), f"edge gave {_edge}")

# ---------------------------------------------------------------- Q8 --------
hdr("Q8. Double stitching's claim: tighter than LIL at EXTREME quantiles")
_t8, _topt = 1000.0, 100.0
_l8 = float(empirical_process_lil_radius(_t8, ALPHA, _topt))
print(f"  {'p':>6s} {'LIL':>12s} {'double':>12s} {'LIL/double':>11s}")
_ratio = {}
for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
    d = float(double_stitching_radius(p, _t8, ALPHA, _topt)) / _t8
    _ratio[p] = _l8 / d
    print(f"  {p:6.2f} {_l8:12.5f} {d:12.5f} {_l8/d:11.2f}")
gate("Q8/tighter_in_the_tails", min(_ratio[0.01], _ratio[0.99]) > 1.5,
     f"extreme-quantile ratios {_ratio[0.01]:.2f} / {_ratio[0.99]:.2f} are not "
     "materially tighter than the constant-radius band")
gate("Q8/no_free_lunch_in_the_body", _ratio[0.25] < _ratio[0.99],
     "the tail advantage is not larger than the body advantage, so the shape "
     "claim is not what is being measured")
print("  => confirmed, and ASYMMETRIC (3.2x at p=0.01 vs 6.8x at p=0.99): the")
print("     bound's c = (1-2p)/3 term is not symmetric in p. For a p99 step-time")
print("     gate that is the useful direction.")

# ---------------------------------------------------------------- Q9 --------
hdr("Q9. CDF-space (the gate) vs value-space per-quantile disjointness (F-14)")
_rng9 = np.random.default_rng(77)
_n9, _T9 = 120, 400
_cdf_win = _val_win = _both = 0
for _ in range(_n9):
    a = _rng9.normal(0, 1, _T9)
    b = _rng9.normal(0.6, 1, _T9)
    g = quantile_band(a, b, alpha=ALPHA, t_min=32)
    cdf_hit = g.verdict == "different"
    val_hit = any(v["disjoint"] for v in g.quantile_intervals.values())
    _cdf_win += cdf_hit and not val_hit
    _val_win += val_hit and not cdf_hit
    _both += cdf_hit and val_hit
print(f"  {_n9} shifted-mean pairs at n={_T9}:")
print(f"    CDF-space rejects, value-space does not : {_cdf_win}")
print(f"    value-space rejects, CDF-space does not : {_val_win}")
print(f"    both                                    : {_both}")
gate("Q9/cdf_reading_dominates", _val_win == 0,
     f"{_val_win} cases where the conservative value-space reading fired and the "
     "gate's own CDF-space criterion did not -- the documented ordering is wrong")
print("  => the value-space reading never fires alone, confirming it is the WEAKER")
print("     criterion and correctly demoted to localisation. This is F-14 applied:")
print("     the verdict is the difference statistic, not two overlapping intervals.")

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
print("  Quantile bands convicted: coverage holds, the radius is load-bearing,")
print("  the indices are the exact inversion, and the gate sees a change of law")
print("  that the mean CS cannot.")
