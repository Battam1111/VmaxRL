"""Run every avstat unit test and report one verdict.

    python tests/run_all.py

Exit code 0 iff every gated check passed.  Each sub-script prints its own
numbers; nothing is summarised away, because the numbers ARE the evidence that
the recalled boundary constants are correct.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    # v0.1.0 -- the mean confidence sequences
    "test_cs_coverage.py", "test_stopping.py", "test_paired.py", "test_power.py",
    # v0.2.0 -- the distribution half, the report layer, the honest region
    "test_quantile.py", "test_report.py", "test_smallsample.py",
    # v0.3.0 -- the rho-mixture challenger, gated from the day it entered the
    # transition.  It was deliberately NOT in this list while it was implemented-
    # but-unadopted: a boundary nothing calls should not be able to turn the suite
    # green.  The driver's dual-report ruling (2026-08-10) put it in service, so it
    # is now under the same standing order as everything above it.
    "test_cs_mix.py",
]

# STANDING ORDER (CORE_API section 5): a green run must be able to show WHAT it
# checked.  Every sub-script prints the roster of gated checks it actually
# evaluated; this aggregator refuses a pass from any script that produced no
# roster or an empty one.  A suite that evaluates nothing exits 0 just as
# convincingly as one that evaluates everything -- the roster is the difference.
ROSTER_RE = re.compile(r"gated checks actually evaluated \((\d+)\)", re.I)

results = []
for s in SCRIPTS:
    print("\n" + "#" * 78)
    print(f"# {s}")
    print("#" * 78)
    t0 = time.time()
    p = subprocess.run([sys.executable, str(HERE / s)], capture_output=True, text=True)
    sys.stdout.write(p.stdout)
    if p.stderr.strip():
        sys.stderr.write(p.stderr)
    m = ROSTER_RE.search(p.stdout)
    n_gated = int(m.group(1)) if m else -1     # -1 = the script printed no roster
    results.append((s, p.returncode, time.time() - t0, n_gated))

print("\n" + "=" * 78)
print("AVSTAT TEST SUITE")
print("=" * 78)
vacuous = []
for s, rc, dt, n_gated in results:
    if n_gated < 0:
        note, bad_roster = "NO ROSTER (standing order violated)", True
    elif n_gated == 0:
        note, bad_roster = "0 gated checks -> VACUOUS", True
    else:
        note, bad_roster = f"{n_gated} gated checks", False
    if bad_roster:
        vacuous.append(s)
    print(f"  {'PASS' if rc == 0 else 'FAIL'}  {s:<26s} ({dt:.1f}s wall)  {note}")
total_gated = sum(n for _, _, _, n in results if n > 0)
print(f"  ---- {total_gated} gated checks actually evaluated across the suite ----")
bad = [s for s, rc, _, _ in results if rc != 0]
print("=" * 78)
if vacuous:
    print("VERDICT: FAIL -> vacuous (no checks evaluated): " + ", ".join(vacuous))
    sys.exit(1)
print("VERDICT:", "ALL PASS" if not bad else "FAIL -> " + ", ".join(bad))
sys.exit(1 if bad else 0)
