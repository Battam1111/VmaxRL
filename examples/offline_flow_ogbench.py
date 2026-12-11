#!/usr/bin/env python
"""Offline RL with flow policies as vmapped lanes: behaviour flow -> IQL critic -> one-step
student, every stage L lanes (one seed each) in one jit, on synthetic data or an OGBench file.

STAGES (vmaxrl.offline; the mathematics is in each module's docstring)
  1  bc_flow   flow-matching behaviour policy v(s, a_t, t) over action chunks of H steps
  2  iql       double Q + target + expectile V, H-step targets (skipped when the data has
               no rewards: OGBench's raw files carry none, see below)
  3  distill   one-step student mu(s, z) fitted to the frozen 10-step Euler flow of the
               same lane, plus q_weight * (-Q) when --q-weight > 0 and a critic exists
Then a lane-isolation self-check (NEIGHBOUR: the bc_flow stage re-run with lane 0 kept and
every other lane's seed and learning rate replaced; lane 0 must be bit-identical) and, on
synthetic data, the true reward of unguided, Q-guided and one-step actions.

CPU SMOKE (seconds, no data needed):
    python examples/offline_flow_ogbench.py --synthetic --cpu

REAL DATA.  --npz reads an OGBench dataset file with numpy alone (vmaxrl.offline.dataset.
load_ogbench_npz).  OGBench's raw files hold observations, actions and terminals only; the
single-task rewards and masks are computed by OGBench from the simulator state and the
task goal, so a file without them trains stages 1 and 3 only.  A file written after that
relabelling (arrays rewards and masks present) runs all three stages:
    python examples/offline_flow_ogbench.py --npz DATA --lanes 4 --out RUNDIR
With --out every stage writes a checkpoint after every --chunk updates and a per-chunk
metrics line; re-running the same command resumes each stage from its checkpoint.

The exit code is 0 only if the flow and student losses fell in every lane and the isolation
self-check read exactly 0.0.
"""
import argparse
import json
import os
import sys
import time

CKPT_EXT = ".npz"
LOG_EXT = ".jsonl"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="built-in two-mode control data")
    src.add_argument("--npz", help="an OGBench dataset file (raw or relabelled)")
    p.add_argument("--cpu", action="store_true", help="run on CPU (sets JAX_PLATFORMS=cpu)")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--steps", type=int, default=None,
                   help="updates per stage (default 1500 synthetic, 1000000 --npz)")
    p.add_argument("--chunk", type=int, default=None,
                   help="updates per compiled call (default 500 synthetic, 10000 --npz)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--discount", type=float, default=0.999)
    p.add_argument("--hidden", type=int, nargs="+", default=None,
                   help="hidden widths (default 64 64 synthetic, 512 x4 --npz)")
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--expectile", type=float, default=0.9)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--q-weight", type=float, default=0.0)
    p.add_argument("--guidance", type=float, default=0.5, help="Q-guidance weight w for the report")
    p.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--out", default=None, help="directory for checkpoints and metrics")
    a = p.parse_args(argv)
    big = a.npz is not None
    if a.steps is None:
        a.steps = 1_000_000 if big else 1500
    if a.chunk is None:
        a.chunk = 10_000 if big else 500
    if a.hidden is None:
        a.hidden = [512] * 4 if big else [64, 64]
    if a.lanes < 2:
        p.error("--lanes must be at least 2 (the isolation self-check needs a neighbour)")
    return a


# ------------------------------------------------------------------------------------------
# synthetic data: s in [-1, 1]^2, two behaviour modes a = +-(0.6, 0.6); the rewarded mode is
# + where s0 > 0 and - elsewhere, r = -|a - a*(s)|^2; s' = clip(s + 0.2 a + noise)
# ------------------------------------------------------------------------------------------
def synthetic_reward(np, s, a):
    good = np.where(s[..., :1] > 0, 0.6, -0.6)
    return -np.sum((a - good) ** 2, axis=-1)


def synthetic_dataset(np, n_traj=200, length=50, seed=0):
    rng = np.random.default_rng(seed)
    obs, nxt, act = [], [], []
    for _ in range(n_traj):
        s = rng.uniform(-1, 1, size=2)
        for _ in range(length):
            a = np.clip(rng.choice([-0.6, 0.6]) + 0.1 * rng.normal(size=2), -1, 1)
            s2 = np.clip(s + 0.2 * a + 0.05 * rng.normal(size=2), -1, 1)
            obs.append(s)
            act.append(a)
            nxt.append(s2)
            s = s2
    obs, act, nxt = (np.asarray(x, np.float32) for x in (obs, act, nxt))
    term = np.zeros(len(obs), np.float32)
    term[length - 1::length] = 1.0
    return {"observations": obs, "next_observations": nxt, "actions": act,
            "rewards": synthetic_reward(np, obs, act).astype(np.float32),
            "masks": np.ones(len(obs), np.float32), "terminals": term}


def run_stage(name, trainer, steps, chunk, out, log):
    """Run (or resume) one stage in chunks; checkpoint after each chunk when out is set."""
    import numpy as np
    ckpt = os.path.join(out, name + CKPT_EXT) if out else None
    trainer.init()
    done = 0
    if ckpt and os.path.exists(ckpt):
        meta = trainer.restore(ckpt)
        done = min(meta["step"])
        log("%s: resumed from its checkpoint at step %d" % (name, done))
    hist = []
    while done < steps:
        n = min(chunk, steps - done)
        m = trainer.run(n)
        hist.append(m)
        done += n
        if out:
            trainer.save(ckpt)
            with open(os.path.join(out, name + "_metrics" + LOG_EXT), "a") as f:
                f.write(json.dumps({"step": done, "time": time.time(),
                                    **{k: np.mean(v, axis=1).tolist() for k, v in m.items()}})
                        + "\n")
        log("%s: step %d/%d  %s" % (name, done, steps, "  ".join(
            "%s=%s" % (k, np.array2string(np.mean(v, axis=1), precision=4))
            for k, v in m.items())))
    if not hist:
        return {}
    return {k: np.concatenate([h[k] for h in hist], axis=1) for k in hist[0]}


def history(np, out, name, key, series):
    """The series a stage is judged on: with --out, the per-chunk means of the WHOLE run
    from its metrics log (a resumed run is judged on all of it); else this run's steps."""
    if not out:
        return falls(np, series)
    path = os.path.join(out, name + "_metrics" + LOG_EXT)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line)[key] for line in f if line.strip()]
    return falls(np, np.asarray(rows, np.float64).T, min_len=2)


def falls(np, series, min_len=10):
    """Per lane: mean of the last 10% of the logged points below the mean of the first 10%."""
    if series is None or series.shape[1] < min_len:
        return None
    w = max(1, series.shape[1] // 10)
    first, last = series[:, :w].mean(axis=1), series[:, -w:].mean(axis=1)
    return first, last, bool(np.all(last < first))


def main(argv=None):
    a = parse_args(argv)
    if a.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np
    import jax
    import jax.numpy as jnp
    from vmaxrl.offline import (DistillConfig, FlowConfig, IQLConfig, LaneTrainer,
                                bc_flow_learner, distill_learner, euler_sample, iql_learner,
                                load_ogbench_npz, make_device_data, q_fn, student_fn,
                                student_sample, tree_maxdiff, velocity_fn)

    def log(msg):
        print(msg)
        sys.stdout.flush()

    t_start = time.time()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    ds = synthetic_dataset(np) if a.synthetic else load_ogbench_npz(a.npz)
    has_rewards = "rewards" in ds
    obs_dim, act_dim = ds["observations"].shape[1], ds["actions"].shape[1]
    log("backend %s | %d transitions, obs_dim %d, act_dim %d, rewards %s | lanes %d, "
        "horizon %d, discount %g, batch %d, steps %d, hidden %s, compute %s"
        % (jax.default_backend(), len(ds["observations"]), obs_dim, act_dim,
           "yes" if has_rewards else "NO (stages 1 and 3 only)", a.lanes, a.horizon,
           a.discount, a.batch, a.steps, a.hidden, a.compute_dtype))
    data = make_device_data(ds, horizon=a.horizon, discount=a.discount)
    seeds = [a.seed0 + k for k in range(a.lanes)]
    L = a.lanes
    hidden = tuple(a.hidden)
    fcfg = FlowConfig(obs_dim, act_dim, a.horizon, hidden, flow_steps=a.flow_steps,
                      compute_dtype=a.compute_dtype)
    icfg = IQLConfig(obs_dim, act_dim, a.horizon, a.discount, hidden,
                     compute_dtype=a.compute_dtype)
    dcfg = DistillConfig(obs_dim, act_dim, a.horizon, hidden, compute_dtype=a.compute_dtype)
    report = {}

    flow = LaneTrainer(bc_flow_learner(fcfg), data, seeds, {"lr": [a.lr] * L},
                       batch_size=a.batch, steps_per_call=a.chunk)
    m_flow = run_stage("bc_flow", flow, a.steps, a.chunk, a.out, log)
    report["bc_flow"] = (history(np, a.out, "bc_flow", "bc_flow_loss",
                                  m_flow.get("bc_flow_loss")), flow)

    iql = None
    if has_rewards:
        iql = LaneTrainer(iql_learner(icfg), data, seeds,
                          {"lr": [a.lr] * L, "expectile": [a.expectile] * L, "tau": [a.tau] * L},
                          batch_size=a.batch, steps_per_call=a.chunk)
        m_iql = run_stage("iql", iql, a.steps, a.chunk, a.out, log)
        report["iql"] = (history(np, a.out, "iql", "critic_loss", m_iql.get("critic_loss")), iql)

    use_q = iql is not None and a.q_weight > 0
    aux = {"teacher": flow.state.params}
    hp = {"lr": [a.lr] * L}
    if use_q:
        aux["critic"] = iql.state.params["critic"]
        hp["q_weight"] = [a.q_weight] * L
    student = LaneTrainer(distill_learner(dcfg, fcfg, icfg if use_q else None), data, seeds,
                          hp, aux=aux, batch_size=a.batch, steps_per_call=a.chunk)
    m_dist = run_stage("distill", student, a.steps, a.chunk, a.out, log)
    report["distill"] = (history(np, a.out, "distill", "distill_loss",
                                  m_dist.get("distill_loss")), student)

    ok = True
    log("\n== losses (mean of first / last 10%% of %s, per lane) =="
        % ("logged chunks, whole run" if a.out else "updates"))
    for name, (fl, tr) in report.items():
        if fl is None:
            log("%-8s (too few logged points to judge)" % name)
            continue
        first, last, fell = fl
        judged = name != "iql"          # a critic's TD loss need not fall while Q grows
        ok = ok and (fell or not judged)
        log("%-8s first %s  last %s  %s | compile %.1f s, %.0f lane-updates/s"
            % (name, np.array2string(first, precision=4), np.array2string(last, precision=4),
               ("fell" if fell else "DID NOT FALL") if judged else "(not judged)",
               tr.stats["compile_s"], tr.throughput()))

    # NEIGHBOUR self-check on the flow stage: lane 0 kept, every other lane replaced
    n_chk = min(a.chunk, 50)
    hp_a = {"lr": [a.lr] * L}
    hp_b = {"lr": [a.lr] + [a.lr * (2.0 + k) for k in range(1, L)]}
    seeds_b = [seeds[0]] + [10_000 + s for s in seeds[1:]]
    chk = []
    for sd, h in ((seeds, hp_a), (seeds_b, hp_b)):
        t = LaneTrainer(bc_flow_learner(fcfg), data, sd, h, batch_size=a.batch,
                        steps_per_call=n_chk)
        t.init()
        chk.append((t, t.run(n_chk)))
    d_lane0 = tree_maxdiff(chk[0][0].lane(0), chk[1][0].lane(0))
    d_metric = float(np.max(np.abs(chk[0][1]["bc_flow_loss"][0] - chk[1][1]["bc_flow_loss"][0])))
    live = tree_maxdiff(chk[0][0].lane(1), chk[1][0].lane(1))
    iso_ok = d_lane0 == 0.0 and d_metric == 0.0 and live > 0.0
    ok = ok and iso_ok
    log("\n== lane isolation (NEIGHBOUR, bc_flow, %d updates) ==" % n_chk)
    log("lane 0 state maxdiff %r, loss maxdiff %r (must be 0.0); replaced lane 1 moved %.4g "
        "(must be > 0): %s" % (d_lane0, d_metric, live, "PASS" if iso_ok else "FAIL"))

    # sampling report: lane 0
    n = 1024
    key = jax.random.PRNGKey(12345)
    idx = jax.random.randint(key, (n,), 0, len(ds["observations"]))
    obs = jnp.asarray(ds["observations"])[idx]
    z = jax.random.normal(jax.random.fold_in(key, 1), (n, fcfg.action_dim))
    v0 = velocity_fn(fcfg, flow.lane(0).params)
    mu0 = student_fn(dcfg, student.lane(0).params)
    acts = {"flow (unguided)": euler_sample(v0, obs, z, a.flow_steps),
            "student (one step)": student_sample(mu0, obs, z)}
    if iql is not None:
        q0 = q_fn(icfg, iql.lane(0).params["critic"])
        acts["flow + Q guidance w=%g" % a.guidance] = euler_sample(v0, obs, z, a.flow_steps,
                                                                   q0, a.guidance)
        acts["student + Q guidance w=%g" % a.guidance] = student_sample(mu0, obs, z, q0,
                                                                        a.guidance)
    log("\n== sampled actions, lane 0, %d dataset states ==" % n)
    if iql is None and not a.synthetic:
        log("(no critic and no known reward on this data: nothing to score them with)")
    for name, act in acts.items():
        line = "%-28s" % name
        if iql is not None:
            line += "  mean Q %.4f" % float(jnp.mean(q0(obs, act)))
        if a.synthetic:
            first = np.asarray(act)[:, :act_dim]
            line += "  true reward of first step %.4f" % float(np.mean(
                synthetic_reward(np, np.asarray(obs), first)))
        log(line)
    if a.synthetic:
        log("%-28s  true reward of first step %.4f" % ("dataset actions", float(np.mean(
            synthetic_reward(np, ds["observations"], ds["actions"])))))

    log("\n%s in %.1f s" % ("ALL CHECKS PASSED" if ok else "CHECKS FAILED", time.time() - t_start))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
