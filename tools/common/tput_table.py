#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tput_table.py -- the grid-scaling table for throughput_bench.sh, built on the
canonical fps_metrics.py definitions (the same ones pack_bench_parse.py uses).

    python tput_table.py OUTDIR --steps N --envs M [--json f.json]

Replaces the table that used to be inlined in throughput_bench.sh. That version
scraped one number per run and called it "the runner's steady-state rate"; it was
actually the runner's LOOP AVERAGE (steps / wall_total, in-loop compile included),
which is a different and much lower quantity. Naming it steady-state is what made
pack_bench (5280) and tput (4014) look contradictory on the same object.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/tmp/infra_dev")
import fps_metrics as FM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    raw = {}
    rp = os.path.join(a.outdir, "RAW.txt")
    if os.path.exists(rp):
        for ln in open(rp):
            p = ln.split()
            if len(p) >= 3:
                try:
                    raw[p[0]] = (float(p[1]), float(p[2]))
                except ValueError:
                    pass

    rows = []
    for k in sorted(raw, key=lambda x: (x != "serial", len(x), x)):
        wall, mem = raw[k]
        L = 1 if k == "serial" else int(k.split("_L")[1])
        m = FM.parse_log(os.path.join(a.outdir, k + ".log"), proc_wall_s=wall, lanes=L)
        m["label"] = k
        m["path"] = "serial" if k == "serial" else "grid"
        m["peak_mem_mib"] = mem
        rows.append(m)

    base = next((r["proc_grid_fps"] for r in rows if r["label"] == "serial"
                 and r.get("proc_grid_fps")), None)
    base_steady = next((r["steady_grid_fps"] for r in rows if r["label"] == "serial"
                        and r.get("steady_grid_fps")), None)

    print("=" * 118)
    print("GRID THROUGHPUT  steps/lane=%d envs/lane=%d   metrics: fps_metrics.py canonical"
          % (a.steps, a.envs))
    print("=" * 118)
    h = ("%-8s %-4s %-9s %-8s %-12s %-12s %-12s %-12s %-11s %-10s"
         % ("path", "L", "wall_s", "jit_s", "steady/lane", "loop/lane",
            "steady_grid", "proc_grid", "peak_MiB", "vs serial"))
    print(h)
    print("-" * len(h))
    for r in rows:
        sp = ("%.2fx" % (r["proc_grid_fps"] / base)) if (base and r.get("proc_grid_fps")) else "-"
        print("%-8s %-4d %-9.1f %-8.1f %-12s %-12s %-12s %-12s %-11.0f %-10s"
              % (r["path"], r["lanes"], r.get("proc_wall_s") or 0, r.get("jit_s") or 0,
                 ("%.0f" % r["steady_lane_fps"]) if r.get("steady_lane_fps") else "-",
                 ("%.0f" % r["loop_lane_fps"]) if r.get("loop_lane_fps") else "-",
                 ("%.0f" % r["steady_grid_fps"]) if r.get("steady_grid_fps") else "-",
                 ("%.0f" % r["proc_grid_fps"]) if r.get("proc_grid_fps") else "-",
                 r["peak_mem_mib"], sp))
    print("-" * len(h))
    print("steady/lane = instantaneous steady rate for ONE lane (compile excluded)")
    print("loop/lane   = the runner's own loop average for ONE lane (in-loop compile INCLUDED)")
    print("steady_grid = steady/lane * L ; proc_grid = L * steps / full process wall")
    print("'vs serial' uses proc_grid: everything included, which is what a campaign pays.")
    if base_steady:
        print("(steady-only speedups, SM contention view: %s)"
              % ", ".join("L=%d %.2fx" % (r["lanes"], r["steady_grid_fps"] / base_steady)
                          for r in rows if r.get("steady_grid_fps")))
    print("")
    for r in rows:
        for v in FM.check_consistency(r):
            print("!! %s: %s" % (r["label"], v))
        if r.get("enospc_hits"):
            print("!! %s: ENOSPC in log -- shared-volume failure, run suspect" % r["label"])
        if r["peak_mem_mib"] >= 17800:
            print("!! %s: peak_MiB=%.0f is the BFC ARENA CEILING, not demand. Runs pinned "
                  "here are indistinguishable in this column; use mem_truth.sh (a probe in "
                  "the private repository, second stage; not shipped)."
                  % (r["label"], r["peak_mem_mib"]))

    if a.json:
        try:
            json.dump(rows, open(a.json, "w"), indent=2, sort_keys=True, default=str)
        except IOError as e:
            print("WARNING: cannot write %s (%r)" % (a.json, e))


if __name__ == "__main__":
    main()
