"""stop_rule: semantics + Monte-Carlo stopping-time / error behaviour.

The semantics are the part of the protocol that is easy to violate by accident,
so they are asserted, not merely printed:

  S1  budget exhausted with 0 inside -> UNDECIDED, never "no difference"
  S2  only x[:budget] is read (no peeking past the pre-registered budget)
  S3  no revival: once excluded, 0 stays excluded at every later time
  S4  ties do not manufacture a stop
  S5  MC: type-I (any stop under the null) <= alpha; sign errors are counted
      separately, because a WRONG-DIRECTION stop is the error that actually
      hurts a decision table
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat import equivalence_rule, robbins_cs, stop_rule, t_cs  # noqa: E402

ALPHA = 0.05
rng = np.random.default_rng(11072026)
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
print("S. stop_rule semantics")
print("=" * 78)

# S1 -----------------------------------------------------------------------
d = stop_rule(rng.normal(0.0, 1.0, 12), method="t", alpha=ALPHA, budget=12)
check("S1 budget exhausted -> verdict 'undecided'",
      d.verdict == "undecided" and not d.stopped, str(d))
check("S1 undecided still reports the straddling interval",
      d.interval[0] < 0 < d.interval[1] or not np.isfinite(d.interval[0]),
      f"interval={d.interval}")

# S2 -----------------------------------------------------------------------
x = np.concatenate([np.zeros(8), np.full(40, 100.0)])   # huge signal AFTER budget
d = stop_rule(x, method="t", alpha=ALPHA, budget=8)
check("S2 data past the budget is invisible",
      d.verdict == "undecided" and d.n_seen == 8, str(d))

# S3 -----------------------------------------------------------------------
x = np.concatenate([rng.normal(3.0, 0.5, 15), rng.normal(-3.0, 0.5, 40)])
cs = t_cs(x, alpha=ALPHA)
ex = cs.excludes(0.0)
first = int(np.argmax(ex))
check("S3 no revival (running intersection keeps 0 excluded)",
      bool(ex[first:].all()),
      f"first exclusion at n={first+1}, holds for all {len(ex)-first} later times")

# S4 -----------------------------------------------------------------------
d = stop_rule(np.full(40, 7.0), method="t", alpha=ALPHA)
check("S4 40 identical non-zero scores do NOT trigger a stop",
      d.verdict == "undecided" and d.degenerate, str(d))
d2 = stop_rule(np.concatenate([np.full(20, 7.0), np.full(20, 7.0) + rng.normal(0, .01, 20)]),
               method="t", alpha=ALPHA)
check("S4b ties then real spread -> the CS recovers and can stop",
      d2.stopped and d2.verdict == "greater", str(d2))

# S5 -----------------------------------------------------------------------
print()
print("=" * 78)
print("S5. Monte-Carlo error rates, budget=40 seeds, monitored every seed")
print("=" * 78)
N, B = 4000, 40
print(f"  {'law':<26s} {'method':<12s} {'stop rate':>10s} {'wrong dir':>10s} "
      f"{'mean n':>8s}")
for law, gen in [("null N(0,1)", lambda s: rng.normal(0, 1, s)),
                 ("effect +0.5 sd", lambda s: rng.normal(0.5, 1, s)),
                 ("effect -1.0 sd", lambda s: rng.normal(-1.0, 1, s))]:
    X = gen((N, B))
    truth = np.sign(X.mean())          # law-level truth, not sample-level
    for method, kw in [("t", {}), ("robbins", dict(sigma=1.0))]:
        stops = 0
        wrong = 0
        ns = []
        for r in range(N):
            d = stop_rule(X[r], method=method, alpha=ALPHA, budget=B, **kw)
            if d.stopped:
                stops += 1
                ns.append(d.n_stop)
                sgn = 1.0 if d.verdict == "greater" else -1.0
                if truth == 0 or sgn != truth:
                    wrong += 1
        rate = stops / N
        wr = wrong / N
        mn = float(np.mean(ns)) if ns else float("nan")
        print(f"  {law:<26s} {method:<12s} {rate:10.4f} {wr:10.4f} {mn:8.1f}")
        if law.startswith("null"):
            se = np.sqrt(ALPHA * (1 - ALPHA) / N)
            ok = gate(f"S5/null_type_I {method}/{law}", rate <= ALPHA + 3 * se,
                      f"null stop rate {rate:.4f}")
            print(f"      -> null type-I {'PASS' if ok else 'FAIL'} "
                  f"(band {ALPHA + 3*se:.4f})")
        else:
            gate(f"S5/wrong_direction {method}/{law}", wr <= 0.01,
                 f"wrong-direction rate {wr:.4f}")

# S6: equivalence_rule ------------------------------------------------------
print()
print("=" * 78)
print("S6. equivalence_rule (protocol sec.4.5 asks an EQUIVALENCE question)")
print("=" * 78)
d = equivalence_rule(rng.normal(0.0, 0.05, 60), margin=1.0, budget=60)
check("S6a tight data inside a wide margin -> 'equivalent'",
      d.verdict == "equivalent", str(d))
d = equivalence_rule(rng.normal(3.0, 1.0, 60), margin=0.5, budget=60)
check("S6b a real difference outranks the margin -> 'different'",
      d.verdict == "different", str(d))
d = equivalence_rule(rng.normal(0.0, 1.0, 6), margin=0.2, budget=6)
check("S6c too little data for either call -> 'undecided'",
      d.verdict == "undecided", str(d))
try:
    equivalence_rule([1.0, 2.0], margin=0.0)
    check("S6d margin<=0 refused", False)
except ValueError:
    check("S6d margin<=0 refused", True)

# S7: intersect=False must be REFUSED, not silently honoured -----------------
# Rule 3 in the module docstring ("a stopped comparison does not revive") is
# inherited from the running intersection in cs.py.  A caller passing
# intersect=False used to switch it off silently, leaving the documented
# guarantee false while the code still read as if it held.
for _fn, _kw in ((lambda: stop_rule([1.0, 2.0, 3.0], intersect=False), "stop_rule"),
                 (lambda: equivalence_rule([1.0, 2.0, 3.0], margin=1.0, intersect=False),
                  "equivalence_rule")):
    try:
        _fn()
        check(f"S7 {_kw} refuses intersect=False", False, "it was accepted")
    except ValueError as _e:
        check(f"S7 {_kw} refuses intersect=False", "intersect=False is refused" in str(_e))
# and the explicit TRUE value must still work (the guard must not ban the knob)
check("S7c intersect=True still accepted",
      stop_rule(rng.normal(0, 1, 8), budget=8, intersect=True).verdict in
      ("greater", "less", "undecided"))

print()
print("  MC error rate: true |mu| exactly AT the margin, so an 'equivalent' call")
print("  is wrong by definition.  budget=60, margin=0.5, sigma=1.")
N6 = 2000
X = rng.normal(0.5, 1.0, (N6, 60))
wrong = sum(1 for r in range(N6)
            if equivalence_rule(X[r], margin=0.5, budget=60).verdict == "equivalent")
rate = wrong / N6
se = np.sqrt(ALPHA * (1 - ALPHA) / N6)
ok = gate("S6/false_equivalence_rate", rate <= ALPHA + 3 * se,
          f"false-equivalence rate {rate:.4f}")
print(f"    false 'equivalent' rate: {rate:.4f}  (band {ALPHA + 3*se:.4f})  "
      f"[{'PASS' if ok else 'FAIL'}]")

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
print("VERDICT: stop_rule + equivalence_rule semantics and MC error rates all PASS")
