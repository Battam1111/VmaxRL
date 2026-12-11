"""paired_delta: alignment correctness + the CRN variance-reduction claim.

The claim being tested is quantitative, not decorative.  With
R_{i,s} = mu_i + b_s + e_{i,s}, b_s ~ N(0, tau^2), e ~ N(0, sigma_e^2):

    corr(R_i, R_j) = tau^2 / (tau^2 + sigma_e^2) =: r
    Var(D) = 2 sigma_e^2
    VRF = (Var(R_i) + Var(R_j)) / Var(D) = 1 / (1 - r)

so a seed effect explaining r of the variance buys an effective sample size
multiplier of 1/(1-r).  P1 is measured against that formula, and P4 turns it
into the thing that actually matters: seeds-to-decision.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat import paired_delta, stop_rule  # noqa: E402

rng = np.random.default_rng(7772026)
FAILS = []
# STANDING ORDER (CORE_API section 5): every gated check this run ACTUALLY
# evaluated, by name.  An empty roster is a FAIL, never a pass -- see the tail.
GATED = []


def gate(name, ok, detail=""):
    GATED.append(name)
    if not ok:
        FAILS.append(f"{name}" + (f": {detail}" if detail else ""))
    return ok


def check(name, cond, detail=""):
    GATED.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


print("=" * 78)
print("P0. alignment semantics")
print("=" * 78)
a = {42: 10.0, 43: 12.0, 44: 9.0, 99: 100.0}
b = {42: 8.0, 43: 13.0, 44: 9.0, 77: -5.0}
d = paired_delta(a, b)
check("P0a pairs only shared seeds", d.seeds == [42, 43, 44], f"seeds={d.seeds}")
check("P0b difference is a - b", np.allclose(d.delta, [2.0, -1.0, 0.0]), f"D={d.delta}")
check("P0c unpaired seeds reported, not silently used",
      d.dropped_a == [99] and d.dropped_b == [77],
      f"dropped_a={d.dropped_a} dropped_b={d.dropped_b}")
d2 = paired_delta(a, b, seed_order=[44, 42, 43])
check("P0d explicit seed_order controls CS entry order",
      d2.seeds == [44, 42, 43] and np.allclose(d2.delta, [0.0, 2.0, -1.0]))
try:
    paired_delta({1: 0.0}, {2: 0.0})
    check("P0e disjoint seeds raise", False)
except ValueError:
    check("P0e disjoint seeds raise", True)
check("P0f n<5 carries the 'no anytime-valid rejection possible' note",
      any("unbounded below n=5" in s for s in d.notes), "; ".join(d.notes))

print()
print("=" * 78)
print("P1. CRN variance reduction, measured against VRF = 1/(1-corr)")
print("=" * 78)
print(f"  {'seed-share r':>12s} {'corr (meas)':>12s} {'VRF (meas)':>11s} "
      f"{'VRF (pred)':>11s} {'rel err':>9s}")
N_REP, N_SEED = 4000, 30
sigma_e = 1.0
for r_target in (0.0, 0.3, 0.6, 0.9):
    tau = np.sqrt(r_target / (1 - r_target)) * sigma_e if r_target < 1 else np.inf
    corrs, vrfs = [], []
    for _ in range(N_REP // 20):
        seeds = list(range(N_SEED))
        bs = rng.normal(0.0, tau, N_SEED) if tau > 0 else np.zeros(N_SEED)
        Ra = 0.0 + bs + rng.normal(0, sigma_e, N_SEED)
        Rb = 0.0 + bs + rng.normal(0, sigma_e, N_SEED)
        pd = paired_delta(dict(zip(seeds, Ra)), dict(zip(seeds, Rb)))
        corrs.append(pd.corr)
        vrfs.append(pd.vrf)
    mc, mv = float(np.mean(corrs)), float(np.mean(vrfs))
    pred = 1.0 / (1.0 - r_target)
    rel = abs(mv - pred) / pred
    ok = gate(f"P1/VRF r={r_target}", rel < 0.15,
              f"measured {mv:.3f} vs predicted {pred:.3f}")
    print(f"  {r_target:12.2f} {mc:12.3f} {mv:11.3f} {pred:11.3f} {rel:8.1%} "
          f"[{'PASS' if ok else 'FAIL'}]")

print()
print("=" * 78)
print("P2. what pairing buys in SEEDS-TO-DECISION (true effect = 0.5 sigma_e)")
print("=" * 78)
print(f"  {'seed-share r':>12s} {'paired stop%':>13s} {'paired mean n':>14s} "
      f"{'unpaired stop%':>15s} {'unpaired mean n':>16s}")
EFF, B, REP = 0.5, 40, 1500
for r_target in (0.0, 0.6, 0.9):
    tau = np.sqrt(r_target / (1 - r_target)) * sigma_e
    res = {"p": [], "u": []}
    stops = {"p": 0, "u": 0}
    for _ in range(REP):
        bs = rng.normal(0.0, tau, B)
        Ra = EFF + bs + rng.normal(0, sigma_e, B)
        Rb = 0.0 + bs + rng.normal(0, sigma_e, B)
        # paired: CRN, same b_s in both arms
        dp = stop_rule(Ra - Rb, method="t", budget=B)
        # unpaired: independent seeds in the two arms (b_s not shared)
        bs2 = rng.normal(0.0, tau, B)
        Rb_u = 0.0 + bs2 + rng.normal(0, sigma_e, B)
        du = stop_rule(Ra - Rb_u, method="t", budget=B)
        for k, dd in (("p", dp), ("u", du)):
            if dd.stopped:
                stops[k] += 1
                res[k].append(dd.n_stop)
    mp = float(np.mean(res["p"])) if res["p"] else float("nan")
    mu_ = float(np.mean(res["u"])) if res["u"] else float("nan")
    print(f"  {r_target:12.2f} {stops['p']/REP:13.1%} {mp:14.1f} "
          f"{stops['u']/REP:15.1%} {mu_:16.1f}")

print()
print("=" * 78)
print(f"gated checks actually evaluated ({len(GATED)}):")
for _g in GATED:
    print(f"  - {_g}")
if not GATED:
    print("VERDICT: VACUOUS PASS REFUSED -- 0 gated checks evaluated "
          "(CORE_API section 5)")
    sys.exit(1)
if FAILS:
    print("VERDICT: FAIL ->", "; ".join(FAILS))
    sys.exit(1)
print("VERDICT: paired_delta alignment + VRF formula confirmed")
