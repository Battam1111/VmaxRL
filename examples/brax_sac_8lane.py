#!/usr/bin/env python
"""8 SAC lanes on a Brax environment, in ONE jit, through the public API.

WHAT THIS SHOWS
  * the whole library surface: boot -> registry -> LaneSpec/RunCfg -> sink -> engine.run
  * a run whose lanes differ ONLY by seed.  The lanes do not interfere with each other
    (checked bit for bit); the engine's job is to make 8 of them cost far less than 8 runs.
  * SAC offers no traced hyperparameter of its own (its update() takes no traced scalar),
    which is deliberate: the engine's lane machinery has to degrade to zero traced axes
    without a special case.  Pass --explore-scales to add the adapter-level axis instead.

IMPORT ORDER IS PART OF THE API.  `vmaxrl.boot.configure()` sets XLA_FLAGS and the
compilation-cache location, and those are read by jaxlib AT IMPORT.  So: import boot,
configure, and only then import the modules that pull in jax.  Doing it the other way round
silently loses the settings (no error, just a slower and differently-flagged run).

CPU SMOKE (no accelerator; this is what the delivery evidence ran):
    JAX_PLATFORMS=cpu python examples/brax_sac_8lane.py \
        --lanes 2 --steps 64 --envs 8 --backend positional --cpu --out /tmp/smoke_brax
Real use (one 4090, 8 lanes):
    python examples/brax_sac_8lane.py --out results/brax_sac
"""
import argparse
import json
import os
import sys


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env", default="halfcheetah", help="brax env id")
    p.add_argument("--backend", default="mjx",
                   help="brax physics backend: mjx (production) | positional | spring | "
                        "generalized.  positional is the cheap one for a CPU smoke.")
    p.add_argument("--ep-len", type=int, default=1000,
                   help="a BARE brax env carries no episode length (the adapter refuses "
                        "brax's EpisodeWrapper so the engine owns truncation), so it is "
                        "given here")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--seed0", type=int, default=0, help="lane k gets seed seed0+k")
    p.add_argument("--explore-scales", default="",
                   help="optional TRACED lane axis, e.g. 0.8,1.0,1.2.  1.0 is bit-identical "
                        "to the reference sampler.  Lanes = seeds x scales.")
    p.add_argument("--steps", type=int, default=1_000_000, help="env steps PER LANE")
    p.add_argument("--envs", type=int, default=1024, help="vector envs per lane")
    p.add_argument("--utd", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=0,
                   help="0 disables the in-run eval (it is a full ep_len rollout; leave it "
                        "off for a smoke)")
    p.add_argument("--log-every", type=int, default=10,
                   help="iterations between log lines.  Each one syncs the reward ring, so "
                        "it is a real cost, not just noise: 1 is for a smoke, not a run.")
    p.add_argument("--out", default="results_brax_sac")
    p.add_argument("--cpu", action="store_true",
                   help="waive the CUDA self-check.  Gates and smokes only: the engine "
                        "refuses to pretend a CPU run is campaign data.")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    # ---- 1. boot BEFORE jax ----------------------------------------------------------
    from vmaxrl import boot
    boot_info = boot.configure()

    # ---- 2. now the jax-importing modules --------------------------------------------
    from vmaxrl import ENGINE_VERSION, engine, registry
    from vmaxrl.api import LaneSpec, RunCfg
    from vmaxrl.sinks import LocalDirSink

    # ---- 3. EXPLICIT registration (nothing registers itself at import) ----------------
    reg = registry.load_builtins()
    print("[registry] algos=%s envs=%s%s"
          % (reg["algos"], reg["envs"],
             ("  unavailable=%s" % reg["unavailable"]) if reg["unavailable"] else ""))
    if "brax" not in reg["envs"]:
        sys.exit("brax env family unavailable: %s\nInstall the extra: pip install "
                 "'vmaxrl[brax]'" % reg["unavailable"].get("brax"))

    env = registry.get_env("brax", env_id=args.env, backend=args.backend,
                           ep_len=args.ep_len)
    algo = registry.get_algo("sac")

    scales = [float(x) for x in args.explore_scales.split(",") if x.strip()]
    lanes = LaneSpec(seeds=[args.seed0 + k for k in range(args.lanes)],
                     traced_hp_grid=({"explore_scale": scales} if scales else {}))
    cfg = RunCfg(total_steps=args.steps, n_envs_per_lane=args.envs, utd=args.utd,
                 eval_every=args.eval_every, eval_episodes=8, ckpt_policy="final",
                 log_every_iters=args.log_every, allow_cpu=args.cpu)
    sink = LocalDirSink(args.out, engine_ver=ENGINE_VERSION)

    report = engine.run(algo, env, lanes, cfg, sink,
                        hp=dict(target_ent_offset=1.0),
                        log_name="engine.log",
                        extra_manifest=dict(example="brax_sac_8lane",
                                            engine_boot=boot_info))

    t = report.throughput
    print("\n[RunReport] engine=%s lanes=%d  steady/lane=%s  steady/grid=%s  loop/lane=%s  "
          "proc/lane=%s" % (report.engine_version, report.n_lanes,
                            t.get("steady_lane_fps"), t.get("steady_grid_fps"),
                            t.get("loop_lane_fps"), t.get("proc_lane_fps")))
    if t.get("error"):
        print("[RunReport] throughput UNMEASURED: %s" % t["error"])
    if t.get("consistency_violations"):
        print("[RunReport] !! %s" % t["consistency_violations"])
    rp = os.path.join(args.out, "RunReport.json")
    with open(rp, "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=str)
    print("[RunReport] %s" % rp)
    return report


if __name__ == "__main__":
    main()
