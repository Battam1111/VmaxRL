#!/usr/bin/env python
"""Kelvin's main layout: 8 seeds as sources, 8 lanes per source (L = 64), three segments; at
the end of each segment every block forks from its source, all lanes are evaluated on a
frozen reference set, and each lane's credit relative to its block's control is printed.

LAYOUT OF BLOCK b (lanes 8b .. 8b+7), re-made from the source at every segment end:
    8b      control       the source itself, settings unchanged (Keep)
    8b+1    short limit   time_limit = --t-short
    8b+2    long limit    time_limit = --t-long
    8b+3    placebo       placebo = 3.7 (read by nothing): its credit must be exactly 0
    8b+4..7 null streams  settings unchanged, random-number stream 1..4: their credits are
                          draws from the no-effect distribution of the credit
All children of a block start from the source's state at the fork and, except the null
streams, share its random-number stream, so a child's credit comes only from its setting.
The first segment trains every lane of a block identically (same seed, base settings), so
its credits are exactly 0: the apparatus's own zero.

    credit(lane) = success_rate(lane) - success_rate(control)   on the reference set,
                   under the reference settings, greedy policy

GPU MEMORY.  boot.configure(gpu_mem_fraction=0.30, preallocate=False) before jax starts.

CPU SMOKE:
    JAX_PLATFORMS=cpu python examples/maze_credit_blocks.py --smoke
Real use (one GPU):
    python examples/maze_credit_blocks.py --iters 1024 --envs 64
"""
import argparse

ROLES = ("control", "short", "long", "placebo", "null1", "null2", "null3", "null4")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-time-limit", type=int, default=80)
    p.add_argument("--t-short", type=int, default=40)
    p.add_argument("--t-long", type=int, default=160)
    p.add_argument("--iters", type=int, default=1024, help="iterations per segment")
    p.add_argument("--envs", type=int, default=64, help="environments per lane")
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=256)
    p.add_argument("--ref-size", type=int, default=256)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--gpu-mem-fraction", type=float, default=0.30)
    p.add_argument("--smoke", action="store_true", help="tiny sizes for a CPU check")
    a = p.parse_args(argv)
    if a.smoke:
        a.iters, a.envs, a.rollout, a.minibatches = 16, 2, 8, 2
        a.pool_size, a.ref_size = 16, 16
    if a.iters % a.rollout:
        p.error("--iters must be a multiple of --rollout (forks happen on update boundaries)")
    return a


def block_plan(Keep, Child, a):
    plan = []
    for b in range(8):
        s = 8 * b
        plan += [Keep(),
                 Child(src=s, slots=dict(time_limit=a.t_short)),
                 Child(src=s, slots=dict(time_limit=a.t_long)),
                 Child(src=s, slots=dict(placebo=3.7)),
                 Child(src=s, stream=1), Child(src=s, stream=2),
                 Child(src=s, stream=3), Child(src=s, stream=4)]
    return plan


def main(argv=None):
    a = parse_args(argv)
    from vmaxrl import boot
    boot.configure(gpu_mem_fraction=a.gpu_mem_fraction, preallocate=False)

    from vmaxrl import envs_taskpool as E
    from vmaxrl.algos_ppo_cat import PPOCatAdapter
    from vmaxrl.session import Child, Grid, Keep

    pool = E.make_pool(0, a.pool_size)
    ref = E.make_reference_set(1, a.ref_size, exclude=pool)
    train_env, ref_env = E.MazePoolEnv(pool), E.MazePoolEnv(ref)
    grid = Grid(PPOCatAdapter(), train_env, n_lanes=64, n_envs=a.envs,
                hp=dict(rollout_len=a.rollout, n_minibatches=a.minibatches, gamma=0.99),
                donate=True)      # no state is used again after it is handed to a segment
    base = dict(time_limit=a.base_time_limit, placebo=0.0)
    gs = grid.init(seeds=[a.seed0 + b for b in range(8) for _ in range(8)], slots=base)
    print("grid: %s" % grid.manifest())

    for seg in range(3):
        gs, snap = grid.run_segment(gs, a.iters)
        ev = grid.evaluate(gs, ref_env, mode="greedy", counter=seg)
        sr = ev.success_rate
        print("\nsegment %d  it=%d  updates=%d" % (seg, snap.it, snap.updates))
        print("  block  control  " + "  ".join("%8s" % r for r in ROLES[1:]))
        for b in range(8):
            c = sr[8 * b]
            print("  %5d  %7.4f  " % (b, c)
                  + "  ".join("%+8.4f" % (sr[8 * b + k] - c) for k in range(1, 8)))
        # re-make every block from its source (whose settings are the base ones)
        gs, _ = grid.fork(gs, block_plan(Keep, Child, a))


if __name__ == "__main__":
    main()
