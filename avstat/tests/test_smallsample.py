"""The honest region, re-measured: the shipped table cannot drift from its evidence.

avstat/smallsample.py ships HONEST_REGION, a table of REALISED coverage that
replaces the single-point `n >= 5` floor.  A table of numbers sitting in a
source file is exactly the kind of constant the standing order distrusts, so
this script re-runs the Monte Carlo that produced it and fails on drift.

  S1  the shipped table reproduces (reduced n_mc, stated tolerance)
  S2  the CLAIMS that drive routing, each one gated separately
  S3  STUDY_REPS is justified: coverage is insensitive to the rep count
  S4  the structural identity behind two of the columns
  S5  routing behaviour at each landmark n, and the disagreement detector

The headline finding this file has to keep honest: in the tested range there is
NO instrument that holds nominal coverage on a SKEWED law.  The t-CS drops to
0.877 at n=10 on lognormal increments and the bootstrap to 0.807.  That makes
`n >= 5` not merely unendorsed but measurably insufficient for a skewed
comparison, which is a stronger statement than F-19 asked for and an
uncomfortable one, so it is gated rather than narrated.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avstat.report import iqm  # noqa: E402
from avstat.smallsample import (  # noqa: E402
    HONEST_REGION,
    HONEST_REGION_PROVENANCE,
    LAWS,
    STUDY_REPS,
    _boot_cover,
    agreement,
    measure_honest_region,
    route,
)

ALPHA = 0.05
NOMINAL = 1.0 - ALPHA
FAILS = []
GATED = []


def gate(name, ok, detail=""):
    GATED.append(name)
    if not ok:
        FAILS.append(f"{name}" + (f": {detail}" if detail else ""))
    return ok


def se(p, n):
    return math.sqrt(max(p * (1 - p), 1e-6) / n)


def hdr(s):
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


T0 = time.time()
print(f"shipped table: {len(HONEST_REGION)} rows, provenance {HONEST_REGION_PROVENANCE['date']}, "
      f"n_mc={HONEST_REGION_PROVENANCE['n_mc']}, reps={HONEST_REGION_PROVENANCE['reps']}")

# ---------------------------------------------------------------- S1 --------
hdr("S1. Does the shipped table still reproduce?")
# Re-measured at a REDUCED n_mc so the suite stays affordable; the tolerance is
# widened to match, and is stated rather than tuned until it passes.  The
# one-task rows carry the routing decision, so they get the larger n_mc.
_NMC1, _NMC10 = 2000, 500
print(f"  re-running: n_tasks=1 at n_mc={_NMC1} (full), n_tasks=10 at n_mc={_NMC10} (reduced)")
_re = measure_honest_region(n_tasks_list=(1,), n_mc=_NMC1)
_re.update(measure_honest_region(n_list=(3, 10), n_tasks_list=(10,), n_mc=_NMC10))

print(f"  {'cell':<26s} {'shipped':>9s} {'re-run':>9s} {'delta':>8s} {'tol':>7s}")
_worst_z = 0.0
_n_cmp = 0
for key, got in sorted(_re.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
    ref = HONEST_REGION.get(key)
    if ref is None:
        continue
    for field in ("boot_mean_cover", "boot_iqm_cover", "cs_cover_at_n"):
        a, b = ref.get(field), got.get(field)
        if a is None or b is None:
            continue
        n_used = _NMC1 if key[2] == 1 else _NMC10
        # 4 standard errors of the SMALLER run, plus the shipped run's own error
        tol = 4.0 * se(a, n_used) + 3.0 * se(a, HONEST_REGION_PROVENANCE["n_mc"])
        _n_cmp += 1
        if abs(a - b) > tol:
            _worst_z = max(_worst_z, abs(a - b) - tol)
            print(f"  {str(key)+'/'+field[:9]:<26s} {a:9.4f} {b:9.4f} "
                  f"{abs(a-b):8.4f} {tol:7.4f}  DRIFT")
print(f"  compared {_n_cmp} cells; worst excess over tolerance: {_worst_z:.4f}")
gate("S1/shipped_table_reproduces", _worst_z == 0.0,
     f"at least one cell drifted beyond tolerance (worst excess {_worst_z:.4f})")
gate("S1/comparison_is_not_empty", _n_cmp >= 40,
     f"only {_n_cmp} cells compared, the drift gate is nearly vacuous")

# ---------------------------------------------------------------- S2 --------
hdr("S2. The claims the routing rests on")
print(f"  {'law':<11s} {'n':>3s} {'boot mean':>10s} {'boot IQM':>9s} {'CS @n':>8s} "
      f"{'zeroW':>7s}")
for law in ("gaussian", "t3", "spike", "lognormal"):
    for n in (3, 5, 7, 10):
        v = HONEST_REGION[(law, n, 1)]
        f = lambda x: "    n/a" if x is None else f"{x:7.4f}"
        print(f"  {law:<11s} {n:3d} {v['boot_mean_cover']:10.4f} {f(v['boot_iqm_cover']):>9s} "
              f"{v['cs_cover_at_n']:8.4f} {v['boot_mean_zero_width_frac']:7.4f}")

# Claim 1: rliable's reported N=3 anti-conservatism reproduces, and is large.
_b3 = HONEST_REGION[("gaussian", 3, 1)]["boot_mean_cover"]
gate("S2/bootstrap_undercovers_at_n3", _b3 < 0.85,
     f"bootstrap coverage at n=3 is {_b3:.4f}; rliable's reported "
     "anti-conservatism does not reproduce, so the citation is not evidence here")
# Claim 2: it is still undercovering at n=10 on the ONE-TASK shape we decide on.
_b10 = HONEST_REGION[("gaussian", 10, 1)]["boot_mean_cover"]
gate("S2/bootstrap_still_undercovers_at_n10_one_task", _b10 < NOMINAL - 3 * se(_b10, 2000),
     f"bootstrap coverage at n=10, 1 task is {_b10:.4f}, not distinguishable from "
     f"nominal {NOMINAL}; the router's warning about scope transfer is unfounded")
# Claim 3: more tasks helps, which is what localises rliable's endorsement.
_b3_10 = HONEST_REGION[("gaussian", 3, 10)]["boot_mean_cover"]
gate("S2/more_tasks_improves_coverage", _b3_10 > _b3 + 0.05,
     f"going from 1 to 10 tasks moved coverage {_b3:.4f} -> {_b3_10:.4f}; the "
     "scope explanation for the gap with rliable does not hold")
# Claim 4: the CS holds at or above nominal on every SYMMETRIC law at every n.
_sym_min = min(HONEST_REGION[(law, n, 1)]["cs_cover_at_n"]
               for law in ("gaussian", "t3", "spike") for n in (3, 5, 7, 10))
gate("S2/CS_holds_on_symmetric_laws", _sym_min >= NOMINAL,
     f"the CS fell to {_sym_min:.4f} on a symmetric law, below nominal {NOMINAL}")
# Claim 5: and it does NOT under skew -- the uncomfortable one.
_skew10 = HONEST_REGION[("lognormal", 10, 1)]["cs_cover_at_n"]
_skew_boot10 = HONEST_REGION[("lognormal", 10, 1)]["boot_mean_cover"]
gate("S2/no_instrument_holds_under_skew", _skew10 < NOMINAL and _skew_boot10 < NOMINAL,
     f"CS {_skew10:.4f} / bootstrap {_skew_boot10:.4f} on skewed increments at "
     "n=10; if both now hold, the module's headline warning is stale and must "
     "be rewritten")
# Claim 6: the spike rows are DEGENERATE and must not be read as coverage.
_zw = HONEST_REGION[("spike", 5, 1)]["boot_mean_zero_width_frac"]
gate("S2/spike_rows_are_flagged_degenerate", _zw > 0.5,
     f"only {_zw:.4f} of spike-law intervals are zero-width, so their 1.0000 "
     "coverage would be a real measurement and the caveat is wrong")
print(f"  => n=3 bootstrap {_b3:.4f} (rliable's N=3 warning reproduces);")
print(f"     n=10 one task {_b10:.4f} but 10 tasks {HONEST_REGION[('gaussian',10,10)]['boot_mean_cover']:.4f}")
print("     -- the endorsement is about the many-task IQM and does not transfer;")
print(f"     under SKEW nothing holds: CS {_skew10:.4f}, bootstrap {_skew_boot10:.4f}.")

# ---------------------------------------------------------------- S3 --------
hdr("S3. Is STUDY_REPS justified?  (coverage must be insensitive to reps)")
print(f"  {'law':<11s} {'n':>3s} " + " ".join(f"{'reps='+str(r):>11s}"
                                              for r in (500, STUDY_REPS, 8000)))
_max_spread = 0.0
for law in ("gaussian", "lognormal"):
    for n in (5, 10):
        row = []
        for reps in (500, STUDY_REPS, 8000):
            rng = np.random.default_rng(1234 + n)
            X = LAWS[law]["fn"](rng, (2000, n, 1))
            row.append(_boot_cover(rng, X, ALPHA, reps, "mean")[0])
        _max_spread = max(_max_spread, max(row) - min(row))
        print(f"  {law:<11s} {n:3d} " + " ".join(f"{v:11.4f}" for v in row)
              + f"   spread {max(row)-min(row):.4f}")
_mc_se = 3.0 * se(0.83, 2000)
print(f"  worst spread over a 16x rep sweep: {_max_spread:.4f}   "
      f"(3 se of the coverage estimate itself: {_mc_se:.4f})")
gate("S3/coverage_is_reps_insensitive", _max_spread <= _mc_se,
     f"coverage moved {_max_spread:.4f} across the rep sweep, more than its own "
     f"MC noise {_mc_se:.4f}; STUDY_REPS={STUDY_REPS} no longer has a justification "
     "and the study must be re-run at report.DEFAULT_REPS")

# ---------------------------------------------------------------- S4 --------
hdr("S4. Structural identity: 'covers at n' == 'never escaped', when intersect=True")
_ident_ok = all(v["cs_cover_at_n"] == v["cs_cover_monitored"]
                for v in HONEST_REGION.values() if v["cs_cover_at_n"] is not None)
gate("S4/cs_columns_are_the_same_statistic", _ident_ok,
     "the two CS columns disagree, which contradicts the running intersection")
print("  Every row has cs_cover_at_n == cs_cover_monitored, EXACTLY, and that is a")
print("  theorem rather than a coincidence: with the running intersection on, the")
print("  interval at time n IS the intersection of all earlier ones, so 0 lies in")
print("  it iff 0 lay in every one. The two columns are one statistic printed")
print("  twice; they are kept side by side so a future intersect=False variant")
print("  would visibly break this identity instead of silently changing meaning.")

# n=3 IQM degeneracy, checked on the statistic itself rather than through the MC
_x3 = np.array([[1.0], [5.0], [100.0]])
gate("S4/iqm_is_the_mean_at_n3", iqm(_x3) == float(_x3.mean()),
     "iqm != mean at n=3, so the table's identical n=3 rows need another "
     "explanation")

# ---------------------------------------------------------------- S5 --------
hdr("S5. Routing at each landmark, and the disagreement detector")
for n in (3, 4, 5, 7, 9, 10, 20):
    r = route(n)
    print(f"  n={n:2d}  {r.instrument:<34s} holds={str(r.decision_instrument_holds):<5s} "
          f"published={str(r.published_evidence_at_n):<5s} "
          f"xcheck={str(r.must_cross_check):<5s} evidence@n={r.evidence.get('evidence_at_n')}"
          f"{'' if r.evidence.get('evidence_is_exact') else ' (nearest)'}")
gate("S5/below_floor_refuses",
     route(4).instrument == "none" and not route(4).cs_can_be_finite,
     "n=4 was routed to an instrument despite sitting below n_floor_t")
gate("S5/unendorsed_strip_is_cs_only",
     route(7).instrument == "cs" and not route(7).bootstrap_admissible,
     "n=7 admitted the bootstrap inside the unendorsed strip")
gate("S5/at_10_bootstrap_is_report_only",
     route(10).bootstrap_admissible and route(10).must_cross_check
     and "report" in route(10).instrument,
     "n=10 did not mark the bootstrap as report-only-with-cross-check")
gate("S5/unendorsed_strip_says_so",
     route(7).decision_instrument_holds and not route(7).published_evidence_at_n,
     "n=7 no longer reports the split between OUR measurement (holds) and the "
     "literature (silent), which was the whole point of separating the two fields")
_sk = route(10, law="lognormal")
gate("S5/skew_route_carries_the_warning",
     (not _sk.decision_instrument_holds) and "WARNING" in _sk.note,
     "routing on a skewed law did not surface the measured coverage failure")
print()
print("  agreement() -- the second-instrument check:")
for cs_i, bo_i, want in (((-1.0, 1.0), (-0.2, 0.3), True),
                         ((0.5, 1.5), (-0.2, 0.3), False),
                         ((-1.0, 1.0), (1.0, 2.0), True)):
    a = agreement(cs_i, bo_i)
    print(f"    CS={cs_i} bootstrap={bo_i} -> ok={a['ok']}"
          + ("" if a["ok"] else "   " + a["note"][:44] + "..."))
    if a["ok"] != want:
        gate(f"S5/agreement{cs_i}{bo_i}", False, f"got {a['ok']}, want {want}")
gate("S5/agreement_detects_disjoint",
     not agreement((0.5, 1.5), (-0.2, 0.3))["ok"]
     and agreement((-1.0, 1.0), (1.0, 2.0))["ok"],
     "agreement() does not separate disjoint from touching intervals")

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
print("  Honest region convicted: the table reproduces, every routing claim is")
print("  measured, and the n>=5 floor is now a region with a stated skew caveat.")
