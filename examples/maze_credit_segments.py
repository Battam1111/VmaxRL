#!/usr/bin/env python
"""Two same-seed lanes that differ only in the time limit: three segments, a fork at the end
of each, an evaluation on a frozen reference set, and the time limit's credit per segment.

THE LOOP THIS SHOWS (a starting point, not a method).  Both lanes start from the same seed and
the same random-number stream; lane 0 trains under the short time limit, lane 1 under the
long one.  At the end of a segment both are evaluated on a reference set that is generated
apart from the training pool, with the REFERENCE settings (time limit 250, reward 1 on
success), so the two agents are compared in one and the same world.  The credit of the time
limit for that segment is

    credit = success_rate(lane 1, long) - success_rate(lane 0, short)

Then the better lane becomes the common starting point of the next segment: the other lane is
replaced by a copy of it (same stream) with its own time limit put back, so in the next
segment the two lanes again differ only in the time limit.

GPU MEMORY.  The card is shared: boot.configure(gpu_mem_fraction=0.30, preallocate=False)
runs before jax creates its backends (or export XLA_PYTHON_CLIENT_MEM_FRACTION=0.30
XLA_PYTHON_CLIENT_PREALLOCATE=false in the shell; an exported value wins).

CPU SMOKE:
    JAX_PLATFORMS=cpu python examples/maze_credit_segments.py --smoke
Real use (one GPU):
    python examples/maze_credit_segments.py --iters 2048
"""
import argparse


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--t-short", type=int, default=40)
    p.add_argument("--t-long", type=int, default=120)
    p.add_argument("--iters", type=int, default=1024, help="iterations per segment")
    p.add_argument("--envs", type=int, default=64, help="environments per lane")
    p.add_argument("--rollout", type=int, default=64, help="ppo_cat rollout_len")
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=256)
    p.add_argument("--ref-size", type=int, default=256)
    p.add_argument("--pool-seed", type=int, default=0)
    p.add_argument("--ref-seed", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-mem-fraction", type=float, default=0.30)
    p.add_argument("--smoke", action="store_true", help="tiny sizes for a CPU check")
    a = p.parse_args(argv)
    if a.smoke:
        a.iters, a.envs, a.rollout, a.minibatches = 16, 4, 8, 2
        a.pool_size, a.ref_size = 16, 16
    if a.iters % a.rollout:
        p.error("--iters must be a multiple of --rollout (forks happen on update boundaries)")
    return a


def main(argv=None):
    a = parse_args(argv)
    from vmaxrl import boot
    boot.configure(gpu_mem_fraction=a.gpu_mem_fraction, preallocate=False)

    from vmaxrl import envs_taskpool as E
    from vmaxrl.algos_ppo_cat import PPOCatAdapter
    from vmaxrl.session import Child, Grid, Keep

    pool = E.make_pool(a.pool_seed, a.pool_size)
    ref = E.make_reference_set(a.ref_seed, a.ref_size, exclude=pool)
    train_env, ref_env = E.MazePoolEnv(pool), E.MazePoolEnv(ref)
    grid = Grid(PPOCatAdapter(), train_env, n_lanes=2, n_envs=a.envs,
                hp=dict(rollout_len=a.rollout, n_minibatches=a.minibatches, gamma=0.99))
    limits = [a.t_short, a.t_long]
    gs = grid.init(seeds=[a.seed, a.seed], slots=[dict(time_limit=t) for t in limits])
    print("grid: %s" % grid.manifest())

    for seg in range(3):
        gs, snap = grid.run_segment(gs, a.iters)
        ev = grid.evaluate(gs, ref_env, mode="greedy", counter=seg)
        credit = float(ev.success_rate[1] - ev.success_rate[0])
        print("segment %d  it=%d  updates=%d  train successes %s  reference success "
              "short=%.4f long=%.4f  credit(time_limit)=%+.4f"
              % (seg, snap.it, snap.updates, snap.acc["successes"].tolist(),
                 ev.success_rate[0], ev.success_rate[1], credit))
        src = 1 if credit >= 0 else 0
        other = 1 - src
        plan = [Keep(), Keep()]
        plan[other] = Child(src=src, slots=dict(time_limit=limits[other]))
        gs, layout = grid.fork(gs, plan)
        print("  next segment starts from lane %d (time_limit=%d) for both lanes"
              % (src, limits[src]))


if __name__ == "__main__":
    main()
