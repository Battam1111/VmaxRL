#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fps_metrics.py -- THE single definition of "throughput" for every infra harness.

WHY THIS FILE EXISTS
  pack_bench reported steadyfps=5280 for h1-walk while throughput_bench reported
  3180-4014 for what looked like the same object. Both numbers were right; they
  were measuring different things, and neither name said which. Reading the two
  sources settled it:

    train_fc2.py                      grid_train.py
    ------------------------------    ------------------------------
    periodic:  fps = (steps-last)/    periodic:  fps = (steps-last)/
               (now-last_log_time)               (now-last_log_time)
    final:     avg_fps = total_env_   final:     per_lane_fps = total_env_
               steps / wall_total                steps / wall_total
               wall_total = now - t_start        wall_total = now - t_start
               t_start set AFTER the reset-JIT   (same construction)

  So the runners' FINAL numbers are the same quantity in both: a LOOP AVERAGE
  that includes every in-loop compile and excludes setup. The periodic samples
  are a different quantity: an INSTANTANEOUS windowed rate. pack_bench was
  averaging the periodic samples (steady state, compile excluded); tput was
  scraping the final line (loop average, compile included). Add the different
  step budgets (tput 60k vs pack_bench 200k, so compile is a much bigger share
  of tput's average) and the 3180-vs-5280 gap is fully accounted for.

THE THREE CANONICAL METRICS -- always report the name, never a bare "fps":

  steady_lane_fps  instantaneous steady-state rate for ONE lane/process.
                   Median of the periodic samples over the last STEADY_FRAC of
                   the run. Compile and warmup EXCLUDED. Use it to compare
                   configurations (it is the rate the hardware sustains).

  loop_lane_fps    lane env-steps / loop wall, i.e. the runner's own final line.
                   In-loop compile INCLUDED, process setup EXCLUDED. Depends on
                   the step budget; only comparable at equal --steps.

  proc_lane_fps    lane env-steps / FULL process wall as measured by the harness
                   (interpreter start to exit). Everything included: imports, env
                   construction, init_state, reset-JIT, loop, checkpoint IO.
                   This is what a campaign actually pays per cell.

  Aggregate (per-card) forms multiply by the lane/process count:
    steady_grid_fps = steady_lane_fps * L, etc.

  Rule of thumb that must hold, and which check_consistency() enforces:
    steady_lane_fps >= loop_lane_fps >= proc_lane_fps
  A violation means the parse picked up the wrong lines.
"""
import json
import os
import re

STEADY_FRAC = 0.5          # fraction of the run (by sample index) treated as steady state
MIN_STEADY_SAMPLES = 4

# train_fc2 / grid_train periodic line, both shapes
_PERIODIC = re.compile(r"\bstep=(\d+)\b.*?\bfps(?:_perlane)?=([0-9.]+)")
# train_fc2 final summary
_TRAIN_FINAL = re.compile(r"^Wall time:\s*([0-9.]+)s\s+FPS:\s*([0-9.]+)")
_TRAIN_RESULT = re.compile(r"RESULT:.*?\bfps=([0-9.]+)\s+wall=([0-9.]+)s")
# grid_train final summary
_GRID_FINAL = re.compile(r"=== GRID COMPLETE ===\s*L=(\d+)\s+wall=([0-9.]+)s\s+"
                         r"per-lane fps=([0-9.]+)")
_JIT = re.compile(r"Env reset \+ JIT:\s*([0-9.]+)s")
# fs-failure detection: ENOSPC is the failure mode of the shared /code volume
_ENOSPC = re.compile(r"Errno 28|No space left on device|ENOSPC")


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def parse_log(path, proc_wall_s=None, lanes=None):
    """Parse one trainer log (train_fc2 OR grid_train) into the canonical metrics.

    proc_wall_s: full process wall measured by the HARNESS (required for
                 proc_lane_fps; the log cannot know it).
    lanes:       override L; otherwise taken from the grid final line, else 1.
    """
    samples, steps_seen = [], []
    loop_wall = loop_fps = jit_s = None
    L = lanes
    enospc = []
    last_step = 0
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                if _ENOSPC.search(line):
                    enospc.append(line.strip()[:200])
                m = _GRID_FINAL.search(line)
                if m:
                    if L is None:
                        L = int(m.group(1))
                    loop_wall, loop_fps = float(m.group(2)), float(m.group(3))
                    continue
                m = _TRAIN_FINAL.match(line)
                if m:
                    loop_wall, loop_fps = float(m.group(1)), float(m.group(2))
                    continue
                m = _TRAIN_RESULT.search(line)
                if m:
                    if loop_fps is None:
                        loop_fps, loop_wall = float(m.group(1)), float(m.group(2))
                    continue
                m = _JIT.search(line)
                if m:
                    jit_s = float(m.group(1))
                    continue
                m = _PERIODIC.search(line)
                if m:
                    last_step = max(last_step, int(m.group(1)))
                    samples.append(float(m.group(2)))
    except IOError as e:
        return {"log": path, "error": "unreadable: %r" % (e,), "completed": False}

    L = L or 1
    cut = int(len(samples) * (1.0 - STEADY_FRAC))
    steady = samples[cut:] if len(samples) - cut >= MIN_STEADY_SAMPLES else samples
    steady_fps = _median(steady) if steady else None

    out = {
        "log": path,
        "lanes": L,
        "completed": loop_fps is not None,
        "last_step": last_step,
        "jit_s": jit_s,
        "loop_wall_s": loop_wall,
        "proc_wall_s": proc_wall_s,
        # --- the three canonical metrics, per lane ---
        "steady_lane_fps": steady_fps,
        "loop_lane_fps": loop_fps,
        "proc_lane_fps": ((last_step / proc_wall_s)
                          if (proc_wall_s and last_step) else None),
        # --- dispersion of the steady samples (honesty about the error bar) ---
        "steady_n": len(steady),
        "steady_p05": _pct(steady, 0.05),
        "steady_p95": _pct(steady, 0.95),
        "steady_min": min(steady) if steady else None,
        "steady_max": max(steady) if steady else None,
        "n_samples": len(samples),
        "enospc_hits": enospc,
    }
    for k in ("steady", "loop", "proc"):
        v = out["%s_lane_fps" % k]
        out["%s_grid_fps" % k] = (v * L) if v else None
    return out


def check_consistency(m, tol=1.08):
    """steady >= loop >= proc must hold (within tol for measurement noise).
    Returns a list of human-readable violations; empty list = consistent."""
    bad = []
    s, l, p = m.get("steady_lane_fps"), m.get("loop_lane_fps"), m.get("proc_lane_fps")
    if s and l and l > s * tol:
        bad.append("loop_lane_fps %.0f > steady_lane_fps %.0f (impossible: the loop "
                   "average cannot beat the steady rate)" % (l, s))
    if l and p and p > l * tol:
        bad.append("proc_lane_fps %.0f > loop_lane_fps %.0f (impossible: adding setup "
                   "cannot raise the rate)" % (p, l))
    return bad


def summarize(runs, label=""):
    """Across-run statistics for a repeated identical config: the error bar."""
    def stat(key):
        xs = [r[key] for r in runs if r.get(key)]
        if not xs:
            return None
        n = len(xs)
        mu = sum(xs) / n
        var = sum((x - mu) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
        sd = var ** 0.5
        return {"n": n, "mean": mu, "sd": sd, "cv_pct": (100.0 * sd / mu) if mu else None,
                "min": min(xs), "max": max(xs),
                "range_pct": (100.0 * (max(xs) - min(xs)) / mu) if mu else None}
    return {"label": label,
            "steady_lane_fps": stat("steady_lane_fps"),
            "loop_lane_fps": stat("loop_lane_fps"),
            "proc_lane_fps": stat("proc_lane_fps"),
            "proc_wall_s": stat("proc_wall_s"),
            "loop_wall_s": stat("loop_wall_s"),
            "jit_s": stat("jit_s")}


def print_table(runs, title=""):
    print("=" * 100)
    if title:
        print(title)
    print("%-26s %8s %12s %12s %12s %9s %8s"
          % ("run", "lanes", "steady/lane", "loop/lane", "proc/lane", "wall_s", "jit_s"))
    print("-" * 100)
    for r in runs:
        print("%-26s %8s %12s %12s %12s %9s %8s"
              % (os.path.basename(r.get("log", "?"))[:26], r.get("lanes", "-"),
                 ("%.0f" % r["steady_lane_fps"]) if r.get("steady_lane_fps") else "-",
                 ("%.0f" % r["loop_lane_fps"]) if r.get("loop_lane_fps") else "-",
                 ("%.0f" % r["proc_lane_fps"]) if r.get("proc_lane_fps") else "-",
                 ("%.1f" % r["proc_wall_s"]) if r.get("proc_wall_s") else "-",
                 ("%.1f" % r["jit_s"]) if r.get("jit_s") else "-"))
        for v in check_consistency(r):
            print("    !! %s" % v)
        if r.get("enospc_hits"):
            print("    !! ENOSPC in log (%d line(s)) -- shared-volume failure, run suspect"
                  % len(r["enospc_hits"]))
    print("=" * 100)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--proc-wall", type=float, default=None)
    ap.add_argument("--lanes", type=int, default=None)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rs = [parse_log(p, a.proc_wall, a.lanes) for p in a.logs]
    print_table(rs, "FPS METRICS (canonical)")
    if len(rs) > 1:
        s = summarize(rs, "across %d runs" % len(rs))
        for k in ("steady_lane_fps", "loop_lane_fps", "proc_wall_s"):
            v = s[k]
            if v:
                print("%-18s mean=%.1f sd=%.1f cv=%.1f%% range=%.1f%% (n=%d)"
                      % (k, v["mean"], v["sd"], v["cv_pct"], v["range_pct"], v["n"]))
    if a.json:
        json.dump(rs, open(a.json, "w"), indent=2, sort_keys=True)
