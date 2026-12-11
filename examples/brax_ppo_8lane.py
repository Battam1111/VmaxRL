#!/usr/bin/env python
"""8 PPO lanes on a Brax environment, in ONE jit, through the public API.

THIS IS THE EXAMPLE A PUBLIC INSTALL CAN ACTUALLY RUN, and that is why it exists.  The
`sac` family is a thin adapter over a PRIVATE reference implementation (README, "Publication
gate"); a public install reports it unavailable, so an example built on `sac` fails for an
outside reader no matter how correct its code is, and the release therefore does not carry
one.  `ppo` is written in this tree from Schulman et al. and depends on jax and this package
alone, so it is constructible in every install.

WHAT THIS SHOWS
  * the whole library surface: boot -> registry -> LaneSpec/RunCfg -> sink -> engine.run
  * a run whose lanes differ ONLY by seed.  The lanes do not interfere with each other
    (checked bit for bit); the engine's job is to make 8 of them cost far less than 8 runs.
  * an ON-POLICY family on the same engine as the off-policy ones: `update()` is correct
    only on a full, freshly collected rollout, which this adapter declares through the
    contract's update cadence (A12, `update_every_iters()` returns `rollout_len`), so the
    engine updates once per rollout.
  * PPO's own TRACED axis (`clip_coef`), so `--clips` gives a second lane dimension that
    `sac` structurally cannot offer.

IMPORT ORDER IS PART OF THE API.  `vmaxrl.boot.configure()` sets XLA_FLAGS and the
compilation-cache location, and those are read by jaxlib AT IMPORT.  So: import boot,
configure, and only then import the modules that pull in jax.  Doing it the other way round
silently loses the settings (no error, just a slower and differently-flagged run).

⚑ BOTH DEPENDENCIES ARE GUARDED, NOT JUST THE ENVIRONMENT.  The sac example guards `brax`
and does not guard the algorithm, so on a public install it dies on a raw NotRegistered
traceback whose hint ("Did you call load_builtins()?") is misleading -- the user had.  A
missing piece must say which piece and what to do about it, whichever piece it is.

n_envs IS DECLARED TWICE ON PURPOSE, AND CHECKED.  PPO needs its rollout width at build
time, and the engine does not yet inject it (CONTRACT v1.1 A6's code half is not landed), so
this example passes the SAME number to `RunCfg(n_envs_per_lane=...)` and to the adapter's
`n_envs` hp.  The adapter compares its declared value against the width actually inserted and
refuses the run if they differ, rather than transposing the rollout's time axis quietly.

CPU SMOKE (no accelerator, a few seconds -- this is the command the release gate runs):
    JAX_PLATFORMS=cpu python examples/brax_ppo_8lane.py \
        --lanes 2 --steps 512 --envs 8 --rollout 16 --backend positional --cpu \
        --out /tmp/smoke_brax_ppo
Real use (one 4090, 8 lanes):
    python examples/brax_ppo_8lane.py --out results/brax_ppo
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
    p.add_argument("--clips", default="",
                   help="optional TRACED lane axis, e.g. 0.1,0.2,0.3 -- PPO's clip_coef. "
                        "Lanes = seeds x clips.")
    p.add_argument("--steps", type=int, default=1_000_000, help="env steps PER LANE")
    p.add_argument("--envs", type=int, default=1024,
                   help="vector envs per lane.  Also handed to the adapter as its n_envs; "
                        "the two must agree and the adapter checks that they do.")
    p.add_argument("--rollout", type=int, default=64,
                   help="PPO rollout length T.  update() runs once per full rollout, so "
                        "T*envs must divide by --minibatches.")
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=0,
                   help="0 disables the in-run eval (it is a full ep_len rollout; leave it "
                        "off for a smoke)")
    p.add_argument("--log-every", type=int, default=10,
                   help="iterations between log lines.  Each one syncs the reward ring, so "
                        "it is a real cost, not just noise: 1 is for a smoke, not a run.")
    p.add_argument("--out", default="results_brax_ppo")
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
    if "ppo" not in reg["algos"]:
        sys.exit("algo family 'ppo' unavailable: %s\nThis should not happen in a normal "
                 "install: ppo is native to this package and needs only jax."
                 % reg["unavailable"].get("ppo", "no reason reported"))
    if "brax" not in reg["envs"]:
        sys.exit("brax env family unavailable: %s\nInstall the extra: pip install "
                 "'vmaxrl[brax]'" % reg["unavailable"].get("brax"))

    env = registry.get_env("brax", env_id=args.env, backend=args.backend,
                           ep_len=args.ep_len)
    algo = registry.get_algo("ppo")

    clips = [float(x) for x in args.clips.split(",") if x.strip()]
    lanes = LaneSpec(seeds=[args.seed0 + k for k in range(args.lanes)],
                     traced_hp_grid=({"clip_coef": clips} if clips else {}))
    cfg = RunCfg(total_steps=args.steps, n_envs_per_lane=args.envs,
                 eval_every=args.eval_every, eval_episodes=8, ckpt_policy="final",
                 log_every_iters=args.log_every, allow_cpu=args.cpu)
    sink = LocalDirSink(args.out, engine_ver=ENGINE_VERSION)

    report = engine.run(algo, env, lanes, cfg, sink,
                        # n_envs mirrors cfg.n_envs_per_lane -- see the module docstring.
                        hp=dict(n_envs=args.envs, rollout_len=args.rollout,
                                n_minibatches=args.minibatches, n_epochs=args.epochs),
                        log_name="engine.log",
                        extra_manifest=dict(example="brax_ppo_8lane",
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
