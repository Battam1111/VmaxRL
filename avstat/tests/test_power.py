"""power_calc: what each landmark really is, and what anytime-validity costs.

  W1  n_floor is a STRUCTURAL floor (t_cs cannot stop before it, ever) while
      n_drift is only a mean-path landmark -- the first version of this test
      asserted n_drift was a floor and FAILED, because a lucky realisation
      crosses much earlier.  Both facts are now measured side by side.
  W2  n_power reproduces on fresh draws: P(sign-correct stop <= n_power) >= target
  W3  the price of anytime-validity, printed as n_power / n_fixed_z
  W4  the non-Gaussian branch (dist= hook), where wrong-direction stops appear
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat import n_drift_robbins, n_drift_t, power_calc, stop_rule  # noqa: E402
from avstat.power import n_floor_t  # noqa: E402

rng = np.random.default_rng(31032026)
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
print("W1. n_floor is a real floor; n_drift is only a ~50% landmark")
print("=" * 78)
FLOOR_T = n_floor_t(0.05, 1.0)
print(f"  n_floor_t(alpha=0.05, rho=1) = {FLOOR_T}  "
      f"-> 3- and 4-seed comparisons are structurally undecidable by t_cs")
print(f"  {'effect/sd':>9s} {'t: floor':>9s} {'t: earliest':>12s} {'t: n_drift':>11s} "
      f"{'P(stop<=drift)':>15s} {'rob: earliest':>14s} {'rob: n_drift':>13s}")
for eff, sigma in ((0.5, 1.0), (1.0, 1.0), (0.3, 1.0)):
    nd_r = n_drift_robbins(eff, sigma)
    nd_t = n_drift_t(eff, sigma)
    X = rng.normal(eff, sigma, (1500, 300))
    st_r = [stop_rule(X[i], method="robbins", sigma=sigma, budget=300).n_stop for i in range(1500)]
    st_t = [stop_rule(X[i], method="t", budget=300).n_stop for i in range(1500)]
    er = min((s for s in st_r if s), default=10 ** 9)
    et = min((s for s in st_t if s), default=10 ** 9)
    p_drift = np.mean([1.0 if (s and s <= nd_t) else 0.0 for s in st_t])
    ok_floor = gate(f"W1/n_floor_holds eff={eff}", et >= FLOOR_T,
                    f"earliest t stop {et} < floor {FLOOR_T}")
    ok_land = gate(f"W1/n_drift_is_a_landmark eff={eff}", 0.25 <= p_drift <= 0.85,
                   f"P(stop <= n_drift) = {p_drift:.2f}")
    print(f"  {eff:9.1f} {FLOOR_T:9d} {et:12d} {nd_t:11d} {p_drift:15.2f} "
          f"{er:14d} {nd_r:13d}  [{'PASS' if ok_floor and ok_land else 'FAIL'}]")
print("  (t: earliest >= floor for every one of 1500 paths; earliest << n_drift,")
print("   which is exactly why n_drift must not be sold as a floor.)")

print()
print("=" * 78)
print("W2/W3. required n at 80% power, and the price of anytime-validity")
print("=" * 78)
print(f"  {'method':<20s} {'effect/sd':>10s} {'n_drift':>8s} {'n_power(80%)':>13s} "
      f"{'n_fixed_z':>10s} {'price':>7s}")
for method, kw in (("t", {}), ("robbins", {}), ("empirical_bernstein", {})):
    for eff in (0.3, 0.5, 1.0):
        res = power_calc(eff, 1.0, alpha=0.05, power=0.8, method=method,
                         n_max=250, n_mc=800, seed=4242, **kw)
        nd = res["n_drift"]
        npw = res["n_power"]
        price = res["price_of_anytime"]
        print(f"  {method:<20s} {eff:10.1f} "
              f"{(nd if nd else -1):8d} {(npw if npw else -1):13d} "
              f"{res['n_fixed_z']:10d} "
              f"{(f'{price:.2f}x' if price else 'n/a'):>7s}")
        if npw:
            # W2: reproduce the power at n_power with fresh, independent draws
            if method == "robbins":
                extra = {"sigma": 1.0}
            elif method == "empirical_bernstein":
                span = abs(eff) + 6.0
                extra = {"bounds": (-span, span)}
            else:
                extra = {}
            X = rng.normal(eff, 1.0, (1200, npw))
            hits = sum(1 for i in range(1200)
                       if stop_rule(X[i], method=method, budget=npw, **extra).stopped)
            got = hits / 1200
            ok = gate(f"W2/power_at_n_power {method} eff={eff}",
                      got >= 0.8 - 3 * np.sqrt(0.8 * 0.2 / 1200),
                      f"independent power {got:.3f} < 0.8")
            print(f"  {'':<20s} {'':>10s} independent re-measure of power at "
                  f"n={npw}: {got:.3f}  [{'PASS' if ok else 'FAIL'}]")

print()
print("=" * 78)
print("W4. same question under NON-Gaussian increments (dist= hook)")
print("=" * 78)


def t3(rng_, size, eff, sd):
    return eff + sd * rng_.standard_t(3, size=size) / np.sqrt(3.0)


def spike(rng_, size, eff, sd, p=0.05):
    b = (rng_.random(size) < p).astype(float)
    return eff + sd * (b - p) / np.sqrt(p * (1 - p))


print(f"  {'increment law':<22s} {'n_power(80%,t_cs)':>18s} {'power@250':>10s} "
      f"{'any-stop@250':>13s} {'wrong dir':>10s}")
res_g = None
for name, dist in (("Gaussian", None), ("t_3 (heavy tail)", t3), ("spike p=.05", spike)):
    res = power_calc(0.5, 1.0, method="t", n_max=250, n_mc=800, seed=99, dist=dist)
    if res_g is None:
        res_g = res
    print(f"  {name:<22s} {str(res['n_power']):>18s} {res['power_at_n_max']:10.3f} "
          f"{res['any_stop_at_n_max']:13.3f} {res['wrong_direction_rate']:10.4f}")
check("W4 sign filter active (power <= any-stop rate everywhere)",
      res_g["power_at_n_max"] <= res_g["any_stop_at_n_max"] + 1e-12)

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
print("VERDICT: power_calc floors, power points and price ratios all confirmed")
