"""Monte-Carlo conviction of the three confidence sequences.

Same shape as verify/anytime_valid_check.py, extended to all three CSs and to
the assumption-violation cases that actually threaten us:

  A  null coverage under CONTINUOUS monitoring (the guarantee) + the naive
     z-test and a plug-in-sigma Robbins as the two counter-examples
  B  power and stopping time under alternatives
  C  assumption stress: heavy-tailed / skewed / spike increments
  D  interval coverage at mu != 0 (catches a centering bug that A cannot)

Every boundary constant in avstat/cs.py is recalled from the literature and is
therefore only as trustworthy as these numbers.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat import empirical_bernstein_cs, robbins_cs, t_cs  # noqa: E402

ALPHA = 0.05
RHO = 1.0
N_RUNS = 4000
T = 400
SEED = 20260804

rng = np.random.default_rng(SEED)
FAILS = []
# STANDING ORDER (CORE_API section 5): every gated check this run ACTUALLY
# evaluated, by name.  An empty roster is a FAIL, never a pass -- see the tail.
GATED = []


def gate(name, ok, detail=""):
    GATED.append(name)
    if not ok:
        FAILS.append(f"{name}" + (f": {detail}" if detail else ""))
    return ok


def band(rate, n=N_RUNS, alpha=ALPHA):
    """3 standard errors above alpha: the fair MC decision band."""
    se = np.sqrt(alpha * (1 - alpha) / n)
    return rate <= alpha + 3 * se


def ever_escape(cs_fn, X, mu, **kw):
    """Fraction of runs where mu ever leaves the CS (monitored at EVERY step)."""
    out = np.zeros(X.shape[0], dtype=bool)
    firsts = np.full(X.shape[0], X.shape[1] + 1, dtype=np.int64)
    for r in range(X.shape[0]):
        cs = cs_fn(X[r], alpha=ALPHA, **kw)
        bad = (cs.lo > mu) | (cs.hi < mu)
        if bad.any():
            out[r] = True
            firsts[r] = int(np.argmax(bad)) + 1
    return out.mean(), firsts


def naive_z_escape(X, mu):
    t = np.arange(1, X.shape[1] + 1)
    S = np.cumsum(X - mu, axis=1)
    return (np.abs(S) / np.sqrt(t) > 1.959964).any(axis=1).mean()


def robbins_plugin_escape(X, mu):
    """Robbins boundary with sigma ESTIMATED from the same sample -- the thing
    the library refuses to do.  Measured so the refusal has a price tag."""
    n_runs, T_ = X.shape
    t = np.arange(1, T_ + 1, dtype=np.float64)
    b = np.sqrt((t + RHO) * np.log((t + RHO) / (RHO * ALPHA ** 2)))
    ever = np.zeros(n_runs, dtype=bool)
    for r in range(n_runs):
        x = X[r]
        c = np.cumsum(x) / t
        v = np.maximum(np.cumsum(x ** 2) - t * c ** 2, 0.0)
        sd = np.sqrt(v / np.maximum(t - 1, 1))
        sd[0] = np.nan                      # undefined at n=1
        half = sd * b / t
        bad = (np.abs(c - mu) > half)
        bad[~np.isfinite(half)] = False
        ever[r] = bad.any()
    return ever.mean()


def hdr(s):
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


print(f"config: N={N_RUNS} runs, T={T} steps, alpha={ALPHA}, rho={RHO}, "
      f"monitored at EVERY step, seed={SEED}")
print(f"MC decision band: rate <= alpha + 3se = "
      f"{ALPHA + 3*np.sqrt(ALPHA*(1-ALPHA)/N_RUNS):.4f}")

# ---------------------------------------------------------------- A0 --------
hdr("A0. robbins_cs IS the boundary already convicted in verify/anytime_valid_check.py")
_t = np.arange(1, 51, dtype=np.float64)
_b = np.sqrt((_t + RHO) * np.log((_t + RHO) / (RHO * ALPHA ** 2)))
_x = np.random.default_rng(1).normal(0.3, 1.7, 50)   # own stream: keeps A/B/C/D numbers stable
_cs = robbins_cs(_x, alpha=ALPHA, sigma=1.7, rho=RHO, intersect=False)
_half_ref = 1.7 * _b / _t
_half_lib = (_cs.hi - _cs.lo) / 2.0
_ok = np.allclose(_half_lib, _half_ref, rtol=0, atol=1e-12)
gate("A0/boundary_matches_reference", _ok, "boundary mismatch vs the reference script")
print(f"  half-width == sigma * sqrt((t+rho) ln((t+rho)/(rho alpha^2))) / t "
      f"at all 50 times: {_ok}   [{'PASS' if _ok else 'FAIL'}]")
print(f"  max abs deviation: {np.max(np.abs(_half_lib - _half_ref)):.3e}")
_ex = robbins_cs(_x, alpha=ALPHA, sigma=1.7, rho=RHO).excludes(0.0)
_ref_cross = np.abs(np.cumsum(_x)) > 1.7 * _b
_ok2 = bool(np.all(_ex == np.maximum.accumulate(_ref_cross)))
gate("A0/crossing_times_match", _ok2, "crossing times mismatch")
print(f"  exclusion times == |S_t| > sigma*b_t (running max): {_ok2}   "
      f"[{'PASS' if _ok2 else 'FAIL'}]")

# ---------------------------------------------------------------- A ---------
hdr("A. NULL coverage under continuous monitoring (mu=0, sigma=1, Gaussian)")
X0 = rng.normal(0.0, 1.0, size=(N_RUNS, T))

r_naive = naive_z_escape(X0, 0.0)
print(f"  naive z @1.96, peeked every step      : {r_naive:.4f}   "
      f"<- reference failure, nominal {ALPHA}")

r_plug = robbins_plugin_escape(X0, 0.0)
print(f"  Robbins with PLUG-IN sigma (banned)   : {r_plug:.4f}   "
      f"<- why robbins_cs demands sigma")

rows = []
r, f = ever_escape(robbins_cs, X0, 0.0, sigma=1.0)
rows.append(("robbins_cs (true sigma=1)", r))
r, f = ever_escape(t_cs, X0, 0.0, rho=RHO)
rows.append(("t_cs (sigma unknown)", r))
r, f = ever_escape(empirical_bernstein_cs, X0, 0.0, bounds=(-5.0, 5.0))
rows.append(("empirical_bernstein_cs [-5,5]", r))

for name, rate in rows:
    ok = gate(f"A/{name}", band(rate), f"escape {rate:.4f}")
    print(f"  {name:38s}: {rate:.4f}   [{'PASS' if ok else 'FAIL'}]")

# ---------------------------------------------------------------- D ---------
hdr("D. Interval coverage at mu != 0 (centering check; mu=3.0, sigma=2.0)")
XD = rng.normal(3.0, 2.0, size=(N_RUNS // 2, T))
for name, fn, kw in [
    ("robbins_cs (sigma=2)", robbins_cs, dict(sigma=2.0)),
    ("t_cs", t_cs, dict()),
    ("empirical_bernstein_cs [-7,13]", empirical_bernstein_cs, dict(bounds=(-7.0, 13.0))),
]:
    rate, _ = ever_escape(fn, XD, 3.0, **kw)
    ok = gate(f"D/{name}", band(rate, n=N_RUNS // 2), f"escape {rate:.4f}")
    print(f"  {name:38s}: {rate:.4f}   [{'PASS' if ok else 'FAIL'}]")

# ---------------------------------------------------------------- B ---------
hdr("B. Power and stopping time under alternatives (sigma=1, budget T=%d)" % T)
print(f"  {'mu':>5s} {'method':<24s} {'power@T':>8s} {'med stop':>9s} "
      f"{'mean stop':>10s} {'budget saved':>13s}")
for mu in (0.1, 0.2, 0.3, 0.5, 1.0):
    XA = rng.normal(mu, 1.0, size=(1000, T))
    for name, fn, kw in [
        ("robbins_cs", robbins_cs, dict(sigma=1.0)),
        ("t_cs", t_cs, dict()),
        ("empirical_bernstein[-5,5]", empirical_bernstein_cs, dict(bounds=(-5.0, 5.0))),
    ]:
        hits = np.zeros(XA.shape[0], dtype=bool)
        first = np.full(XA.shape[0], T, dtype=np.int64)
        for r in range(XA.shape[0]):
            cs = fn(XA[r], alpha=ALPHA, **kw)
            ex = cs.excludes(0.0)
            if ex.any():
                hits[r] = True
                first[r] = int(np.argmax(ex)) + 1
        det = first[hits]
        med = int(np.median(det)) if det.size else -1
        print(f"  {mu:5.2f} {name:<24s} {hits.mean():8.3f} {med:9d} "
              f"{first.mean():10.1f} {(1-first.mean()/T)*100:12.0f}%")

# ---------------------------------------------------------------- C ---------
hdr("C. ASSUMPTION STRESS: non-Gaussian increments, null (mu=0)")
NC = 3000


def std_t3(rng_, size):
    """Student-t_3 scaled to unit variance: finite variance, infinite kurtosis."""
    return rng_.standard_t(3, size=size) / np.sqrt(3.0)


def skew_lognormal(rng_, size):
    z = rng_.lognormal(0.0, 1.0, size=size)
    return (z - np.exp(0.5)) / np.sqrt((np.exp(1) - 1) * np.exp(1))


def spike(rng_, size, p=0.02):
    """Sparse-reward signature: 0 almost always, a big spike with prob p."""
    b = (rng_.random(size) < p).astype(float)
    return (b - p) / np.sqrt(p * (1 - p))


def cauchy_like(rng_, size):
    """Student-t_1 (Cauchy): NO finite variance.  Expected to break things."""
    return rng_.standard_cauchy(size=size)


def t_cs_variant_escape(X, mu, shifted, tie_rule, rho=RHO):
    """t-CS with either fix switchable, so the credit for a measured gain can be
    ASSIGNED instead of asserted.

    shifted  : V_n from the shifted data y = x - x_1 (shipping) vs the textbook
               sum x^2 - n xbar^2.
    tie_rule : zero-spread times report (-inf, +inf) (shipping) vs the literal
               reading sigma = 0, i.e. the point interval {xbar}.

    (shifted=False, tie_rule=False) is the original counter-example; the shipping
    t_cs is (True, True).  The two intermediate arms are the decomposition.
    """
    n_runs, T_ = X.shape
    t = np.arange(1, T_ + 1, dtype=np.float64)
    kappa = 1.0 - np.power(ALPHA ** 2 * rho / (t + rho), 1.0 / t)
    denom = t - kappa * (t + rho)
    finite = denom > 0
    ever = np.zeros(n_runs, dtype=bool)
    for r in range(n_runs):
        x = X[r]
        if shifted:
            y = x - x[0]
            cy, cy2 = np.cumsum(y), np.cumsum(y ** 2)
            my = cy / t
            c = x[0] + my
            V = np.maximum(cy2 - t * my ** 2, 0.0)
            scale = cy2
        else:
            c = np.cumsum(x) / t
            V = np.maximum(np.cumsum(x ** 2) - t * c ** 2, 0.0)
            scale = np.cumsum(x ** 2)
        half = np.full(T_, np.inf)
        half[finite] = np.sqrt(kappa[finite] * (t[finite] + rho) * V[finite]
                               / (t[finite] * denom[finite]))
        lo_, hi_ = c - half, c + half
        if tie_rule:
            tol = 1e-12 * np.maximum(scale, np.finfo(np.float64).tiny)
            degen = finite & (V <= tol)
            lo_[degen], hi_[degen] = -np.inf, np.inf
        lo = np.maximum.accumulate(lo_)
        hi = np.minimum.accumulate(hi_)
        ever[r] = ((lo > mu) | (hi < mu)).any()
    return ever.mean()


def t_cs_literal_escape(X, mu, rho=RHO):
    """The original counter-example: textbook V AND the literal sigma=0 reading."""
    return t_cs_variant_escape(X, mu, shifted=False, tie_rule=False, rho=rho)


def V_textbook(x):
    t = np.arange(1, x.size + 1, dtype=np.float64)
    c = np.cumsum(x) / t
    return np.maximum(np.cumsum(x ** 2) - t * c ** 2, 0.0)


def V_shifted(x):
    t = np.arange(1, x.size + 1, dtype=np.float64)
    y = x - x[0]
    cy, cy2 = np.cumsum(y), np.cumsum(y ** 2)
    return np.maximum(cy2 - t * (cy / t) ** 2, 0.0)


def V_exact(x):
    """Two-pass reference: numerically the honest answer, O(n^2) and only for tests."""
    return np.array([np.sum((x[:k] - x[:k].mean()) ** 2) for k in range(1, x.size + 1)])


cases = [
    ("Gaussian (control)", lambda r, s: r.normal(0, 1, s), 5.0),
    ("t_3 unit-var (heavy tail)", std_t3, 12.0),
    ("lognormal unit-var (skew)", skew_lognormal, 12.0),
    ("Bernoulli spike p=.02", spike, 12.0),
    ("Cauchy (no variance)", cauchy_like, 40.0),
]
print(f"  {'increment law':<28s} {'robbins(sig=1)':>15s} {'t_cs':>9s} "
      f"{'t_cs-noFix':>11s} {'EB(in box)':>11s} {'out-of-box%':>12s}")
spike_X = None
for name, gen, box in cases:
    XS = gen(rng, (NC, T))
    if gen is spike:
        spike_X = XS
    r_rob, _ = ever_escape(robbins_cs, XS, 0.0, sigma=1.0)
    r_t, _ = ever_escape(t_cs, XS, 0.0)
    r_tl = t_cs_literal_escape(XS, 0.0)
    n_out = float(np.mean((XS < -box) | (XS > box))) * 100
    r_eb, _ = ever_escape(empirical_bernstein_cs, XS, 0.0, bounds=(-box, box))
    flags = []
    for lbl, val in (("robbins", r_rob), ("t_cs", r_t), ("EB", r_eb)):
        if not band(val, n=NC):
            flags.append(lbl)
    print(f"  {name:<28s} {r_rob:15.4f} {r_t:9.4f} {r_tl:11.4f} {r_eb:11.4f} "
          f"{n_out:11.3f}%" + ("   BROKEN: " + ",".join(flags) if flags else "   ok"))
print("  (C is descriptive, not a gate: it measures HOW MUCH each assumption")
print("   violation costs.  Cauchy has no variance and no bounded support --")
print("   every method here is out of contract on it, by construction.")
print("   t_cs-noFix is the two-defect counter-example; the gap to t_cs is")
print("   what the fixes buy, decomposed immediately below.)")

# --- C2: ATTRIBUTION -------------------------------------------------------
# Rework 2026-08-04 (A-1).  The report credited the spike-law gain to the
# shifted-data V_n form.  Decomposing it on the SAME sample shows the shifted
# form contributes nothing here and the tie rule is the whole of it.  Printed as
# four arms so the attribution is read off the output, never narrated.
print()
print("  C2. WHICH fix bought the spike-law gain?  (same sample, 2x2)")
print(f"    {'V form':<14s} {'tie rule':<10s} {'ever-escape':>12s}")
_attr = {}
for sh, tr in ((False, False), (True, False), (False, True), (True, True)):
    v = t_cs_variant_escape(spike_X, 0.0, shifted=sh, tie_rule=tr)
    _attr[(sh, tr)] = v
    print(f"    {'shifted' if sh else 'textbook':<14s} "
          f"{'on' if tr else 'off':<10s} {v:12.4f}"
          + ("   <- shipped t_cs" if (sh and tr) else ""))
_d_shift = abs(_attr[(True, False)] - _attr[(False, False)])
_d_tie = abs(_attr[(True, True)] - _attr[(True, False)])
print(f"    delta from the shifted V form alone : {_d_shift:.4f}")
print(f"    delta from the tie rule alone       : {_d_tie:.4f}")
print("    => on the spike law the tie rule is the whole gain; the shifted form")
print("       is load-bearing on a DIFFERENT axis (large offsets), gated in part E.")

# ---------------------------------------------------------------- E ---------
hdr("E. NUMERICS AND MARTINGALE IDENTITY (gated)")

# E1 (A-1).  A test the shifted V form can actually FAIL: relative error against
# the exact two-pass V when the mean is large next to the spread.  The spike law
# never exercised this because its values sit at O(1); real scores do not
# (gym_humanoid ~4000 +/- 500, and worse for any raw-return metric).
print("  E1. V_n relative error vs the exact two-pass sum")
print(f"    {'case':<38s} {'textbook':>12s} {'shifted':>12s}")
_v_cases = [
    ("identical scores = 0.0 (BallInCup)", np.zeros(40)),
    ("identical scores = 7.0", np.full(40, 7.0)),
    ("N(0,1)", np.random.default_rng(3).normal(0, 1, 40)),
    ("gym_humanoid-ish 4000 +/- 500", 4000 + np.random.default_rng(2).normal(0, 500, 40)),
    ("offset 1e6 + N(0,1)", 1e6 + np.random.default_rng(1).normal(0, 1, 40)),
    ("offset 1e8 + N(0,1)", 1e8 + np.random.default_rng(1).normal(0, 1, 40)),
]
_worst_shift = 0.0
_textbook_broke = False
for _name, _x in _v_cases:
    _ex = V_exact(_x)
    _den = np.where(_ex > 0, _ex, 1.0)
    _et = float(np.max(np.abs(V_textbook(_x) - _ex) / _den))
    _es = float(np.max(np.abs(V_shifted(_x) - _ex) / _den))
    _worst_shift = max(_worst_shift, _es)
    if _et > 1e-6:
        _textbook_broke = True
    print(f"    {_name:<38s} {_et:12.3e} {_es:12.3e}")
# GATE: the shifted form must stay at machine precision on every case above ...
if not gate("E1/shifted_V_precision", _worst_shift <= 1e-9,
            f"shifted V_n relative error {_worst_shift:.3e} > 1e-9"):
    print(f"    BROKEN: shifted V_n rel err {_worst_shift:.3e}")
else:
    print(f"    ok: shifted V_n worst relative error {_worst_shift:.3e} (tol 1e-9)")
# ... and the textbook form must actually break somewhere, else this test is
# vacuous and the shifted form has no measured justification at all.
if not gate("E1/test_is_not_vacuous", _textbook_broke,
            "textbook V_n never exceeded 1e-6 relative error -- the case set no "
            "longer exercises the cancellation this fix exists for"):
    print("    BROKEN: nothing in the case set exercises the cancellation")
else:
    print("    ok: the textbook form does break on the large-offset cases "
          "(so this test can fail, i.e. it is not vacuous)")

# E2 (A-7, folded in from the acceptance auditor's independent probe).
# Is the closed-form interval really the inversion of the stated e-process?
# Brute-force  mu in CS  <=>  E_n(mu) < 1/alpha  on a dense grid.
print()
print("  E2. closed-form interval == brute-force inversion of E_n < 1/alpha")
_rng_e = np.random.default_rng(7)
_worst_steps = 0.0
_checked = 0
for _trial in range(200):
    _n = int(_rng_e.integers(5, 30))
    _x = _rng_e.normal(_rng_e.uniform(-3, 3), _rng_e.uniform(0.2, 4.0), _n)
    _cs = t_cs(_x, alpha=ALPHA, rho=RHO, intersect=False)
    _lo, _hi = _cs.lo[_n - 1], _cs.hi[_n - 1]
    if not np.isfinite(_lo):
        continue
    _checked += 1
    _grid = np.linspace(_lo - 3 * (_hi - _lo), _hi + 3 * (_hi - _lo), 40001)
    _Y = _x[None, :] - _grid[:, None]
    _Tm = _Y.sum(axis=1)
    _Q = (_Y ** 2).sum(axis=1)
    _E = np.sqrt(RHO / (_n + RHO)) * (_Q / (_Q - _Tm ** 2 / (_n + RHO))) ** (_n / 2.0)
    _keep = _grid[_E < 1.0 / ALPHA]
    _step = _grid[1] - _grid[0]
    _worst_steps = max(_worst_steps,
                       abs(_keep.min() - _lo) / _step, abs(_keep.max() - _hi) / _step)
gate("E2/enough_usable_samples", _checked >= 100,
     f"only {_checked} usable samples, test is not exercising t_cs")
if not gate("E2/interval_is_the_inversion", _worst_steps <= 2.0,
            f"endpoints differ from the inversion by {_worst_steps:.2f} grid steps"):
    print(f"    BROKEN: worst endpoint gap {_worst_steps:.2f} grid steps over {_checked} samples")
else:
    print(f"    ok: worst endpoint gap {_worst_steps:.2f} grid steps over {_checked} "
          f"samples (tol 2.0)")

# E4 (A-3).  Is empirical_bernstein_cs's variance penalty LOAD-BEARING?
# Every EB number elsewhere in this file is 0.0000: the estimator is so
# conservative on ordinary data that DELETING the whole  sum v_i * psi_i  term
# still leaves the suite green, i.e. nothing here was testing it.  A term no
# test can miss is a term no test is checking.  So: find the regime where the
# penalty is the only thing holding the level (observations sitting ON the box
# edges, where the variance proxy is maximal) and gate BOTH directions --
# shipped EB must hold, and the mutant with the term removed must break.
print()
print("  E4. EB variance penalty: does removing it actually break coverage?")


def eb_no_penalty(x, bounds, alpha=ALPHA, c=0.5):
    """empirical_bernstein_cs with sum_pen forced to 0: the mutant this gate hunts."""
    a = np.asarray(x, dtype=np.float64).ravel()
    n = a.size
    blo, bhi = bounds
    rng_ = bhi - blo
    z = (a - blo) / rng_
    log_ratio = np.log(2.0 / alpha)
    mu_prev, s2_prev = 0.5, 0.25
    sum_lz = sum_l = sum_z = sum_sq = 0.0
    lo, hi = np.empty(n), np.empty(n)
    for i in range(1, n + 1):
        zi = z[i - 1]
        den = s2_prev * i * np.log(1.0 + i)
        lam = min(c, float(np.sqrt(2.0 * log_ratio / den))) if den > 0 else c
        lam = max(lam, 1e-12)
        sum_lz += lam * zi
        sum_l += lam
        sum_z += zi
        mu_i = (0.5 + sum_z) / (1.0 + i)
        sum_sq += (zi - mu_i) ** 2
        s2_prev = (0.25 + sum_sq) / (1.0 + i)
        mu_prev = mu_i
        ctr = sum_lz / sum_l
        half = log_ratio / sum_l               # <- the variance penalty, deleted
        lo[i - 1] = max(0.0, ctr - half)
        hi[i - 1] = min(1.0, ctr + half)
    return (np.maximum.accumulate(blo + rng_ * lo),
            np.minimum.accumulate(blo + rng_ * hi))


_N4, _T4 = 2000, 200
_rng4 = np.random.default_rng(5)
# two-point on the box edges: the maximal-variance law inside [-1, 1]
_X4 = _rng4.choice([-1.0, 1.0], size=(_N4, _T4))
_ship = 0
_mut = 0
for _r in range(_N4):
    _cs4 = empirical_bernstein_cs(_X4[_r], alpha=ALPHA, bounds=(-1.0, 1.0))
    if ((_cs4.lo > 0.0) | (_cs4.hi < 0.0)).any():
        _ship += 1
    _lo4, _hi4 = eb_no_penalty(_X4[_r], (-1.0, 1.0))
    if ((_lo4 > 0.0) | (_hi4 < 0.0)).any():
        _mut += 1
_ship_r, _mut_r = _ship / _N4, _mut / _N4
_band4 = ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / _N4)
print(f"    two-point +/-1 on box [-1,1], N={_N4} T={_T4}")
print(f"    shipped EB (penalty on)  ever-escape {_ship_r:.4f}   (band {_band4:.4f})")
print(f"    mutant     (penalty off) ever-escape {_mut_r:.4f}")
gate("E4/EB_holds_at_the_box_edge", _ship_r <= _band4,
     f"shipped EB escape {_ship_r:.4f} > band {_band4:.4f}")
gate("E4/EB_penalty_is_load_bearing", _mut_r > _band4,
     f"deleting the variance penalty left the escape at {_mut_r:.4f}, still inside "
     f"the band -- this gate would not notice the term going missing")
print(f"    => the penalty carries {_mut_r - _ship_r:+.4f} of coverage here; on the "
      "ordinary\n       laws in part A it carries nothing, which is why part A could "
      "not see it.")

# E3 (A-7).  E_n must be a nonnegative martingale with E[E_n] = 1 under H0 for
# ANY sigma -- that identity is where the alpha guarantee comes from, so it is
# checked numerically rather than recalled.
print()
print("  E3. E[E_n] = 1 under H0 (numerical martingale check)")
_M = 100000
for _sigma in (0.1, 1.0, 25.0):
    _rng_m = np.random.default_rng(99)
    for _n in (1, 3, 10):
        _Y = _rng_m.normal(0.0, _sigma, (_M, _n))
        _Tm = _Y.sum(axis=1)
        _Q = (_Y ** 2).sum(axis=1)
        _E = np.sqrt(RHO / (_n + RHO)) * (_Q / (_Q - _Tm ** 2 / (_n + RHO))) ** (_n / 2.0)
        _m, _se = float(_E.mean()), float(_E.std(ddof=1) / np.sqrt(_M))
        _tol = max(5 * _se, 0.05)
        _ok = gate(f"E3/martingale sigma={_sigma:g} n={_n}", abs(_m - 1.0) < _tol,
                   f"E[E_n]={_m:.4f} (tol {_tol:.4f})")
        print(f"    sigma={_sigma:<5g} n={_n:<3d} E[E_n] = {_m:.4f} +/- {_se:.4f} "
              f"{'ok' if _ok else 'BROKEN'}")

# ---------------------------------------------------------------------------
hdr("VERDICT")
print(f"  ---- gated checks actually evaluated ({len(GATED)}) ----")
for _g in GATED:
    print(f"    - {_g}")
if not GATED:
    print("  VACUOUS PASS REFUSED: 0 gated checks evaluated (CORE_API section 5)")
    sys.exit(1)
if FAILS:
    print("  FAIL:", "; ".join(FAILS))
    sys.exit(1)
print("  All contract cases (A, D, E) inside their bands. CS implementations convicted usable.")
