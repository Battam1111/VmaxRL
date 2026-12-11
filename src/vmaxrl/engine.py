"""core.engine -- GridTrainer (CORE_API section 3).

L lanes in one jit.  A lane = one (seed, traced-hp) cell.  Lane-stacked parameters,
optimizer state and replay pools ride a leading lane axis; the L x n_envs environments ride
ONE flat, lane-major env batch; every update is vmap over the lane axis.

This file knows NOTHING about any algorithm or simulator.  It knows: how to lay lanes out,
how to keep their rng chains isomorphic to single runs, how to autoreset, how to not
synchronise with the host, and how to account for what it spent.

THE FOUR INVARIANTS (they are what the three gates measure)
  I1  lane-major layout.  Flat env row (k*n_envs + e) belongs to lane k.  Every reshape in
      this file is (L, n_envs) <-> (L*n_envs,) in that order.
  I2  lane k's rng chain is isomorphic to a single run at seed k.  Concretely: init from
      PRNGKey(seed_k); env reset keys from split(PRNGKey(seed_k+1000), n_envs); eval from
      PRNGKey(seed_k+2000); and in the loop, split(state.rng)->key_act then
      split(state.rng)->key_reset, in that order, every iteration, unconditionally.
      All five of jax's rng primitives used here were verified bit-identical under vmap.
  I3  autoreset is unconditional.  The reference gates it on "did anything finish", but its
      key chain advances either way and where(all_false, fresh, cur) == cur bitwise, so
      running it every step is numerically identical and removes a host sync.
  I5  the buffer's done flag is TERMINATION only (EX-05, 2026-08-05).  Time-limit
      truncation resets the env but must NOT cut the bootstrap: cutting it replaces the
      target Q_infty with the finite-horizon marginal r/(1-g+g/H), a systematic
      g/(H(1-g)) underestimate (exwave/truncfix/DERIVATION.md eq. 9/10; 9.0% at our
      g=0.99, H=1000).  The engine already stores the pre-reset successor as next_obs and
      already resets on truncation, so honouring I5 costs ONE flag read and zero extra
      compute -- no bootstrap_value pipeline is needed, because an off-policy 1-step TD
      target reads V(s') from the critic at UPDATE time, not at collection time.
      A5.1: the flag is READ from info["terminated"], never re-derived as done & ~truncated
      (that form erases a real termination that lands on the limit).
  I4  zero host syncs in the step loop.  Pool occupancy is host arithmetic; episode returns
      go to an on-device ring that reproduces episode_rewards[-100:] exactly; the reward
      window is a device accumulator.  The only syncs are at log/heartbeat points.
"""
import hashlib
import json
import os
import socket
import sys
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .api import (AlgoAdapter, LaneSpec, RunCfg, RunReport, Spec, TRACED,
                  MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET, MODE_EVAL_MEAN,
                  MIN_BOUNDARIES, truncation_verdict)
from .version import ENGINE_VERSION
from . import startup_clock as _startup_clock
from . import exe_reuse as _exe_reuse

RING = 100          # == the reference's episode_rewards[-100:] window
_T_IMPORT = time.time()


def _as_bool(x):
    """An adapter's flags may arrive as bool or as a 0/1 float (both are legal shapes for
    `done`, so both are legal for the A5 flags).  Normalise once, at the one place that
    consumes them, rather than making every caller guess."""
    return x if x.dtype == jnp.bool_ else (x > 0.5)


def _fps_metrics_module():
    """Import INFRA-1's fps_metrics.py -- the single definition of 'throughput'.  Searched
    on an explicit path list, never by cwd (same reason registration is explicit); falls back
    to the packaged `vmaxrl.fps_metrics` module so a wheel install never writes UNMEASURED."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Deployment fallbacks removed for publication: a site-specific location is supplied
    # through GRID_FPS_METRICS, never baked into the shipped package.  The second relative
    # entry is this package's own layout (src/vmaxrl/ beside tools/common/); the first is
    # the engine tree's (core/ beside common/).  If neither checkout file exists (e.g. an
    # installed wheel in site-packages), fall back to the bundled vmaxrl.fps_metrics module.
    cands = [os.environ.get("GRID_FPS_METRICS", ""),
             os.path.join(here, "..", "common", "fps_metrics.py"),
             os.path.join(here, "..", "tools", "common", "fps_metrics.py")]
    for c in cands:
        if c and os.path.exists(c):
            import importlib.util
            spec = importlib.util.spec_from_file_location("fps_metrics", os.path.abspath(c))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m, os.path.abspath(c)
    try:
        from . import fps_metrics as m
        return m, os.path.abspath(m.__file__)
    except Exception:
        return None, None


def _self_check_device(allow_cpu):
    devs = jax.devices()
    gpu = any(("cuda" in str(d).lower()) or (getattr(d, "platform", "") == "gpu")
              for d in devs)
    if gpu:
        return "[PASS] jax.devices() contains CUDA: %s" % devs
    if allow_cpu:
        return ("[WAIVED] no CUDA device: %s  <-- allow_cpu set (gate/smoke run; never for "
                "campaign data)" % devs)
    raise SystemExit("DEVICE SELF-CHECK FAIL: no CUDA device (%s). Pass allow_cpu=True to "
                     "waive for a CPU gate." % devs)


HOST_MEM_HEADROOM = 0.60      # refuse a process-backed launch above 60% of the cgroup cap


def host_memory_precheck(env, n_lanes, n_envs_per_lane):
    """CORE_API section 2 (2026-08-04): pre-launch host-RSS check for PROCESS-backed envs.

    Device-backed adapters pass at zero cost -- and are still run through it, so the path
    is exercised on every run instead of only on the day it is needed.  The ceiling comes
    from the CGROUP, never from /proc/meminfo: the failure this prevents was a host figure
    (377 GiB) that had nothing to do with the real 160 GiB container limit."""
    from .boot import cgroup_memory_limit_bytes, cgroup_memory_current_bytes
    backing = getattr(env, "backing", "device")
    total_envs = int(n_lanes) * int(n_envs_per_lane)
    limit, src = cgroup_memory_limit_bytes()
    out = dict(backing=backing, total_envs=total_envs, cgroup_limit_bytes=limit,
               cgroup_limit_source=src, cgroup_current_bytes=cgroup_memory_current_bytes(),
               headroom_frac=HOST_MEM_HEADROOM)
    if backing != "process":
        out.update(verdict="pass", reason="device-backed: host RSS does not scale with "
                                          "lanes x n_envs")
        return out
    per = env.per_env_rss_bytes()
    if not per:
        raise SystemExit(
            "ENV PRE-CHECK REFUSED: %s declares backing='process' but per_env_rss_bytes() "
            "returned %r. A process-backed adapter must report its per-env host cost; "
            "that number is the only thing standing between a wide grid and an OOM-killed "
            "pod." % (env.describe(), per))
    need = int(per) * total_envs
    out.update(per_env_rss_bytes=int(per), projected_bytes=need)
    if limit is None:
        out.update(verdict="refuse", reason="process-backed env but no cgroup limit "
                                            "readable; cannot bound the fan-out")
        raise SystemExit("ENV PRE-CHECK REFUSED: %s is process-backed and the cgroup memory "
                         "limit could not be read (%s). Refusing to guess." % (env.describe(), src))
    budget = limit * HOST_MEM_HEADROOM
    out.update(budget_bytes=int(budget))
    if need > budget:
        out.update(verdict="refuse")
        raise SystemExit(
            "ENV PRE-CHECK REFUSED: %s is process-backed; %d lanes x %d envs = %d workers "
            "x %.1f MiB/env = %.1f GiB projected host RSS, over the %.0f%% headroom on a "
            "%.1f GiB cgroup limit (%.1f GiB budget, from %s). Reduce lanes or n_envs."
            % (env.describe(), n_lanes, n_envs_per_lane, total_envs, per / 2**20,
               need / 2**30, 100 * HOST_MEM_HEADROOM, limit / 2**30, budget / 2**30, src))
    out.update(verdict="pass")
    return out


def declared_update_every(algo):
    """A12 (CONTRACT section 10.2): the update cadence the adapter DECLARES, or None.

    Declared means the adapter provides update_every_iters() and it is not api.AlgoAdapter's
    default.  A family that declares nothing gets None and is driven exactly as before work
    order P (every iteration once the pool is warm, utd*n_envs update() calls each time), so
    its compiled programs do not change.  A declaring family gets one update() call every
    update_every_iters() iterations once the pool is warm, the rule vmaxrl.session follows."""
    f = getattr(algo, "update_every_iters", None)
    if f is None or getattr(f, "__func__", None) is AlgoAdapter.update_every_iters:
        return None
    u = f()
    if isinstance(u, bool) or int(u) != u or int(u) < 1:
        raise ValueError("%s.update_every_iters() returned %r; A12 needs an integer >= 1"
                         % (getattr(algo, "name", algo), u))
    return int(u)


def cfg_hash(*objs):
    h = hashlib.md5()
    for o in objs:
        h.update(json.dumps(o, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def speed_switches():
    """Work order SP2: three speed switches of this file, each OFF unless its environment
    variable says otherwise, read when run() starts.  Off, run() traces exactly the programs
    it traced before (tests/test_existing_programs_unchanged.py).
      GRID_RESET_GATE=1        post_step skips the whole batch reset under one lax.cond on
                               "did any environment of the grid end this step".  Same bits:
                               the reset keys are split outside post_step either way (I2),
                               and where(all false, fresh, cur) == cur (I3).
      GRID_PRESAMPLE=chain     the update scan draws its replay indices and keys for all
                               UPDATE_CALLS updates before the loop (adapter hook
                               update_presample / update_presampled; sac only).  `chain`
                               follows update()'s own split chain: same bits.  `fold` draws
                               them from one split of the key: other random numbers.
      GRID_UPDATE_UNROLL=U     lax.scan(..., unroll=U) for the update loop (U >= 1; 1 is the
                               default program).  Moves fusion boundaries: other bits.
    (The fourth, GRID_WHILE_DOUBLE_BUFFERING, is an XLA flag and lives in boot.configure;
    GRID_H1_DENSE_JACOBIAN is an environment setting and lives in envs.py.)"""
    from .boot import _truthy
    pre = (os.environ.get("GRID_PRESAMPLE") or "").strip().lower()
    if pre in ("", "0", "off", "false", "no"):
        pre = None
    elif pre not in ("chain", "fold"):
        raise ValueError("GRID_PRESAMPLE=%r: expected chain, fold, or unset"
                         % os.environ.get("GRID_PRESAMPLE"))
    u = (os.environ.get("GRID_UPDATE_UNROLL") or "").strip()
    try:
        unroll = 1 if u == "" else int(u)
    except ValueError:
        unroll = 0
    if unroll < 1:
        raise ValueError("GRID_UPDATE_UNROLL=%r: expected an integer >= 1"
                         % os.environ.get("GRID_UPDATE_UNROLL"))
    return dict(reset_gate=_truthy(os.environ.get("GRID_RESET_GATE"), False),
                presample=pre, update_unroll=unroll)


# ======================================================================================
def run(algo, env, lanes: LaneSpec, cfg: RunCfg, sink, hp: dict = None,
        proc_wall_s=None, log_name="engine.log", extra_manifest=None,
        exe_reuse=True) -> RunReport:
    """CORE_API section 3: run(algo, env, lanes, cfg, sink) -> RunReport.

    exe_reuse: True (the default) keeps each top-level program's compiled executable, keyed by
    the traced program, in exe_reuse.default_dir() and loads it on the next start instead of
    lowering and compiling again; a directory string keeps them there; False or None compiles
    as always (exe_reuse.py)."""
    # Startup stamps (startup_clock.py).  Observes only; the two device waits it adds are
    # once per run, and GRID_STARTUP_CLOCK=0 removes them.
    _clk = _startup_clock.current()
    _clk.listen()
    _clk.mark("engine_entered")
    _reuse = _exe_reuse.from_option(exe_reuse)
    if _reuse is not None and callable(getattr(_reuse, "prefetch", None)):
        # Work order SU1 (b): load, in a background thread, the executables the last run of
        # this configuration used, while the rest of the startup goes on.  Only a hint: every
        # program is still traced and keyed, and a loaded executable is used only for the key
        # that names it (exe_reuse.Store.prefetch).
        try:
            _hint = _exe_reuse.hint_id(
                ENGINE_VERSION, type(algo).__module__, type(algo).__qualname__,
                getattr(algo, "name", None), type(env).__module__, type(env).__qualname__,
                env.describe(), lanes.lanes(), sorted(cfg.__dict__.items()),
                sorted((hp or {}).items()))
        except Exception:
            _hint = None
        _reuse.prefetch(_hint)
    if _reuse is not None and callable(getattr(_reuse, "set_fast_context", None)):
        # Work order SU1 (d): the key without tracing, on by default since work order SU2
        # (GRID_EXE_REUSE_FAST_KEY=0 turns it off); read here, before build(), so the family's
        # state is what was handed in.
        _reuse.set_fast_context(algo, env, lanes, cfg, hp)

    def _R(f, name):
        return f if _reuse is None else _reuse.wrap(f, name)
    hp = dict(hp or {})
    lane_list = lanes.lanes()
    L = len(lane_list)
    if L == 0:
        raise ValueError("empty lane set")
    seeds = [int(s) for s, _ in lane_list]
    lane_hps = [dict(h) for _, h in lane_list]

    # ---- validate the lane grid against hp_schema (only TRACED names may be axes) -----
    schema = algo.hp_schema()
    axes = sorted({k for h in lane_hps for k in h})
    for k in axes:
        if schema.get(k) != TRACED:
            raise ValueError("lane axis %r is not TRACED in %s.hp_schema() (it is %r). "
                             "Static hyperparameters cannot be lane axes -- they change "
                             "the compiled program." % (k, algo.name, schema.get(k)))
    # An axis whose values are all EQUAL is not an axis.  Folding it back to the reference
    # call shape is what keeps a single-dose run bit-identical to the reference: a traced
    # scalar that never varies is better compiled as a constant than threaded.
    # _force_axes overrides that, for pricing the traced path against the static one.
    forced = tuple(hp.get("_force_axes", ()))
    real_axes = tuple(k for k in axes
                      if k in forced or len({repr(h.get(k)) for h in lane_hps}) > 1)

    # ---- I5: the adapter's declared truncation semantics (CORE_API amendment A5) -----
    # A PYTHON-level (static) value.  "termination_only" reproduces the pre-EX-05 program
    # exactly: no extra step output, no extra op in post_step, same donation set.
    TRUNC_SEM = getattr(env, "truncation_semantics", "termination_only")
    if TRUNC_SEM not in ("termination_only", "reports_truncated",
                         "done_includes_truncation"):
        raise ValueError(
            "%s declares truncation_semantics=%r, which is not one of "
            "{'termination_only','reports_truncated','done_includes_truncation'}. The "
            "engine does not guess: a done that carries the time limit changes the learned "
            "objective (see exwave/truncfix/DERIVATION.md)." % (env.describe(), TRUNC_SEM))
    REPORTS_TRUNC = (TRUNC_SEM == "reports_truncated")

    obs_spec, act_spec, ep_len, act_bounds = env.specs()
    hp["_axes"] = real_axes
    hp["_obs_dim"] = obs_spec.shape[-1]
    hp["_act_dim"] = act_spec.shape[-1]

    header = []

    def emit(s):
        print(s)
        header.append(s)

    emit("=" * 78)
    emit("GRID ENGINE %s  algo=%s  env=%s  L=%d  steps=%d  envs/lane=%d  utd=%.3f"
         % (ENGINE_VERSION, algo.name, env.describe(), L, cfg.total_steps,
            cfg.n_envs_per_lane, cfg.utd))
    emit("LANES: " + " | ".join(
        "k=%d seed=%d %s" % (k, seeds[k],
                             " ".join("%s=%s" % (a, lane_hps[k].get(a)) for a in axes))
        for k in range(L)))
    emit("TRACED AXES (varying): %s  |  declared-but-constant: %s"
         % (list(real_axes), [a for a in axes if a not in real_axes]))
    emit(_self_check_device(cfg.allow_cpu))

    memck = host_memory_precheck(env, L, cfg.n_envs_per_lane)
    emit("HOST-MEM PRE-CHECK [%s]: backing=%s  total_envs=%d  cgroup_limit=%s  %s"
         % (memck["verdict"].upper(), memck["backing"], memck["total_envs"],
            ("%.1f GiB" % (memck["cgroup_limit_bytes"] / 2**30))
            if memck.get("cgroup_limit_bytes") else "unreadable",
            memck.get("reason", "")))

    algo.build(obs_spec, act_spec, hp)
    for ln in algo.header(hp):
        emit(ln)
    for ln in algo.self_check(hp):
        emit(ln)
    _clk.mark("algo_built")

    n_envs = int(cfg.n_envs_per_lane)
    # F-27: utd * n_envs is a SCIENCE quantity (updates per environment step) divided down
    # over a topology quantity.  int() silently floors it -- utd=0.3 with n_envs=1024 asks
    # for 307.2 updates and gets 307, so the run does not implement the declared ratio and
    # nothing says so.  Refuse instead of rounding; a declaration that cannot be met
    # exactly must be changed by the person who made it.
    _gs_exact = cfg.utd * n_envs
    if abs(_gs_exact - round(_gs_exact)) > 1e-9:
        raise SystemExit(
            "CONFIG REFUSED: utd=%r x n_envs=%d = %r is not an integer number of gradient "
            "steps. int() would floor it to %d and the run would quietly implement "
            "utd=%.6f instead of the declared %r. Pick a utd that divides exactly."
            % (cfg.utd, n_envs, _gs_exact, int(_gs_exact), int(_gs_exact) / n_envs, cfg.utd))
    GRADIENT_STEPS = max(1, int(round(_gs_exact)))
    LEARNING_STARTS = int(algo.learning_starts(hp))
    obs_dim, act_dim = obs_spec.shape[-1], act_spec.shape[-1]
    emit("GRADIENT_STEPS=%d (utd*n_envs)  learning_starts=%d  ep_len=%d  obs=%d act=%d"
         % (GRADIENT_STEPS, LEARNING_STARTS, ep_len, obs_dim, act_dim))
    # A12 (CONTRACT section 10.2, read here since work order P).  A family that declares no
    # cadence keeps UPDATE_EVERY=1 and UPDATE_CALLS=GRADIENT_STEPS, i.e. the loop and the
    # compiled update below are what they were.  A declaring family (ppo, ppo_cat) is updated
    # once every UPDATE_EVERY iterations with ONE update() call: an on-policy update makes its
    # own epochs and minibatches, and utd does not apply to it.
    A12_EVERY = declared_update_every(algo)
    UPDATE_EVERY = 1 if A12_EVERY is None else A12_EVERY
    UPDATE_CALLS = GRADIENT_STEPS if A12_EVERY is None else 1
    if A12_EVERY is not None:
        emit("A12 UPDATE CADENCE: declared by %s: one update() every %d iterations once the "
             "pool holds min_pool_size()=%d rows; utd and GRADIENT_STEPS are not used"
             % (algo.name, A12_EVERY, algo.min_pool_size()))
    _a12_record = {} if A12_EVERY is None else dict(update_every_iters=A12_EVERY)
    # Work order SP2 (speed_switches above).  Off, none of these names reaches a trace.
    _sw = speed_switches()
    RESET_GATE = _sw["reset_gate"]
    PRESAMPLE = _sw["presample"]
    UNROLL = _sw["update_unroll"]
    if PRESAMPLE and not callable(getattr(algo, "update_presample", None)):
        emit("SPEED SWITCH GRID_PRESAMPLE=%s requested, but %s provides no update_presample(): "
             "NOT applied" % (PRESAMPLE, algo.name))
        PRESAMPLE = None
    _sw_record = {}
    if RESET_GATE or PRESAMPLE or UNROLL != 1:
        _sw_record = dict(speed_switches=dict(reset_gate=RESET_GATE, presample=PRESAMPLE,
                                              update_unroll=UNROLL))
        emit("SPEED SWITCHES (work order SP2, all off by default): reset_gate=%s  "
             "presample=%s  update_unroll=%d" % (RESET_GATE, PRESAMPLE, UNROLL))
    # F-28: the loop runs `while total < total_steps: total += n_envs`, so the REALISED
    # step count is the first multiple of n_envs at or above the declaration.  The
    # difference is small, always in the same direction, and it is the x-axis of every
    # confidence sequence built on this run, so it is confessed into the header and the
    # manifest instead of being absorbed.
    import math as _math
    _iters = _math.ceil(cfg.total_steps / n_envs)
    _budget = dict(declared_steps=int(cfg.total_steps), n_envs_per_lane=n_envs,
                   iterations=int(_iters), actual_steps=int(_iters * n_envs),
                   difference=int(_iters * n_envs - cfg.total_steps))
    emit("STEP BUDGET: declared=%d  realised=%d (%d iterations x %d envs)  difference=+%d"
         % (_budget["declared_steps"], _budget["actual_steps"], _budget["iterations"],
            n_envs, _budget["difference"]))
    emit("I5 TRUNCATION SEMANTICS: %s%s" % (
        TRUNC_SEM,
        {"termination_only": "  (buffer done = termination; bootstrap through the limit)",
         "reports_truncated": "  (info['terminated'] -> buffer verbatim; bootstrap through "
                              "the limit; info['truncated'] cross-checked vs at_limit)",
         "done_includes_truncation": "  <-- STAMPED: the buffer flag carries the time limit, "
                                     "so the critic converges to r/(1-g+g/H), NOT Q_infty "
                                     "(DERIVATION.md eq. 9)"}[TRUNC_SEM]))

    # ---- device functions -------------------------------------------------------------
    def _reset_one(rng):
        st, obs = env.reset(rng)
        return st, obs
    batch_reset = jax.jit(jax.vmap(_reset_one))

    def _step_one(state, action):
        st, obs, rew, done, _ = env.step(state, action)
        return st, obs, rew, done
    batch_step = jax.jit(jax.vmap(_step_one))      # eval path: never needs the trunc flag

    # I5: a SECOND compiled step that also carries info["truncated"].  Built only when the
    # adapter reports it, so a termination_only run compiles exactly what it compiled before.
    if REPORTS_TRUNC:
        def _step_one_tr(state, action):
            st, obs, rew, done, info = env.step(state, action)
            missing = [k for k in ("terminated", "truncated") if k not in info]
            if missing:
                raise KeyError(
                    "%s declares truncation_semantics='reports_truncated' but step() "
                    "returned info without %s (got %r). A5.1: the engine reads "
                    "info['terminated'] verbatim and cross-checks info['truncated']; it "
                    "does not reconstruct either one."
                    % (env.describe(), " and ".join(repr(m) for m in missing),
                       sorted(info)))
            return st, obs, rew, done, info["truncated"], info["terminated"]
        batch_step_tr = jax.jit(jax.vmap(_step_one_tr))
    else:
        batch_step_tr = None

    @jax.jit
    def split_lane2(keys):
        o = jax.vmap(lambda k: jax.random.split(k))(keys)
        return o[:, 0], o[:, 1]

    @partial(jax.jit, static_argnums=(1,))
    def split_lane_n(keys, n):
        return jax.vmap(lambda k: jax.random.split(k, n))(keys)

    def _act_v(mode):
        return jax.jit(jax.vmap(
            lambda st, o, k, h: algo.act(st, o, k, mode, h)))
    act_warmup = _act_v(MODE_WARMUP)
    act_explore = _act_v(MODE_EXPLORE)
    act_det = _act_v(MODE_EVAL_DET)
    act_mean = _act_v(MODE_EVAL_MEAN)

    # ---- transition bookkeeping: ONE jit, zero host syncs (I3, I4) ---------------------
    # M4 / freeswp S3.  Indices RE-DERIVED against this file's own post_step by
    # an internal derivation script, not inherited: 8=rew_acc (S3's target) and
    # 10=sem_acc (the donation the silent truncfix/freeswp merge missed).  9 is
    # key_reset_l, never returned, so nothing can alias onto it.  11/12 are the
    # defaulted ntrunc/nterm, which a termination_only adapter does not pass at
    # all, and donating an index the caller may omit is an error, not a saving:
    # the shortest call passes 11 arguments, so 10 is the largest legal index.
    # keep_unused stops DCE from dropping a donated parameter and silently
    # voiding its donation.  Pure memory: this may not move a single number.
    @partial(jax.jit, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 10),
             keep_unused=True)
    def post_step(next_states, nobs, nrew, ndone, steps_in_ep, ep_ret, ring, ring_pos,
                  rew_acc, key_reset_l, sem_acc, ntrunc=None, nterm=None):
        nan_mask = jnp.any(jnp.isnan(nobs), axis=-1) | jnp.isnan(nrew)
        nobs_c = jnp.nan_to_num(nobs, nan=0.0)
        rew_c = jnp.nan_to_num(nrew, nan=0.0)
        # I5 / A5.1: TAKE the declared termination flag; do not derive it.  `nterm is None`
        # is a PYTHON test on a static argument: when the adapter is termination_only both
        # branches below vanish at trace time and the graph is unchanged.
        #
        # The earlier form was `env_term = (ndone > 0.5) & ~ntrunc`, which is the SAME value
        # everywhere except on a row where a real termination coincides with the limit --
        # and there it is False, i.e. it erases the terminal it was supposed to preserve.
        # That row is rare and it is exactly the row this whole campaign is about, so the
        # engine reads the flag the adapter already computed instead of inferring it back.
        env_term = _as_bool(nterm) if nterm is not None else (ndone > 0.5)
        term_done = env_term | nan_mask
        steps_in_ep = steps_in_ep + 1
        at_limit = (steps_in_ep >= ep_len)
        # ---- semantics telemetry, int32 only: never enters a float op, never gates one.
        # It answers the one question that convicts a lying adapter: does reaching the time
        # limit ALWAYS produce a done?  For a termination_only adapter that ratio is
        # P[terminate exactly at step H] << 1; for one that folds the limit into done it is
        # identically 1.  (diag_trunc.py C4 is this rule's unit test, including its honest
        # false-positive case.)
        # A5.1 adds the 5th lane: rows where the adapter's own `truncated` disagrees with
        # the engine's at_limit.  The engine resets on ITS counter and (before D-1) took the
        # buffer flag from the adapter's -- if the two ever drift apart that split is silent.
        # It is a count, not a gate: the engine reports the disagreement, the human judges it.
        tmis = (jnp.sum(jnp.logical_xor(_as_bool(ntrunc), at_limit).astype(jnp.int32))
                if ntrunc is not None else jnp.int32(0))
        sem_acc = sem_acc + jnp.stack([
            jnp.sum(at_limit.astype(jnp.int32)),                      # boundaries reached
            jnp.sum(((ndone > 0.5) & at_limit).astype(jnp.int32)),    # done at boundary
            jnp.sum((ndone > 0.5).astype(jnp.int32)),                 # done total
            jnp.sum(nan_mask.astype(jnp.int32)),                      # NaN events
            tmis])                                                    # trunc vs at_limit
        reset_done = term_done | at_limit
        ep_ret = ep_ret + rew_c
        rew_acc = rew_acc + jnp.mean(rew_c.reshape(L, n_envs), axis=1)

        # ring push: reproduces episode_rewards[-100:] exactly (set AND order), including
        # the all-envs-truncate-at-once step, where only the last RING may survive.
        done_l = reset_done.reshape(L, n_envs)
        ret_l = ep_ret.reshape(L, n_envs)
        d_i = done_l.astype(jnp.int32)
        cnt = jnp.cumsum(d_i, axis=1) - 1
        tot = jnp.sum(d_i, axis=1, keepdims=True)
        keep = done_l & (cnt >= tot - RING)
        slot = jnp.where(keep, (ring_pos[:, None] + cnt) % RING, RING)   # RING = trash slot
        ring = ring.at[jnp.arange(L)[:, None], slot].set(ret_l)
        ring_pos = ring_pos + tot[:, 0]

        # autoreset, unconditional (I3)
        def _autoreset(next_states, nobs_c):
            reset_keys = split_lane_n(key_reset_l, n_envs).reshape(L * n_envs, 2)
            fresh_st, fresh_obs = batch_reset(reset_keys)
            env_new = jax.tree.map(
                lambda f, c: jnp.where(reset_done.reshape((-1,) + (1,) * (f.ndim - 1)), f, c),
                fresh_st, next_states)
            obs_new = jnp.where(reset_done.reshape(-1, 1), fresh_obs, nobs_c)
            return env_new, obs_new
        if RESET_GATE:
            # SP2 (a): one scalar for the whole grid, outside every vmap.  The skipped branch
            # returns its operands, which is what the selects above give when no row is
            # done; key_reset_l was split outside post_step either way (I2).
            env_new, obs_new = jax.lax.cond(jnp.any(reset_done), lambda ops: _autoreset(*ops),
                                            lambda ops: ops, (next_states, nobs_c))
        else:
            env_new, obs_new = _autoreset(next_states, nobs_c)
        steps_in_ep = jnp.where(reset_done, 0, steps_in_ep)
        ep_ret = jnp.where(reset_done, 0.0, ep_ret)
        return (env_new, obs_new, nobs_c, rew_c, term_done.astype(jnp.float32),
                steps_in_ep, ep_ret, ring, ring_pos, rew_acc, sem_acc)

    # F-05: DECLARED compilation counts for the three training-loop entries whose call
    # shapes are fixed for the whole run (derived by reading the loop, not measured):
    #   post_step   1 -- one shape set, called every iteration
    #   insert_grid 1 -- same
    #   _mu         1 -- same
    # The reset/step/act entries are deliberately NOT decorated here: batch_reset and
    # batch_step are called at two different widths (L*n_envs in the loop, L*W in the
    # merged eval), so their honest declaration is 2 and that number should be confirmed
    # by a smoke run before it is asserted.  If any of these fires, the declaration is
    # wrong and must be corrected before campaign use -- that is the point of declaring.
    _trace_budget = dict(post_step=1, insert_grid=1, mu=1)
    insert_grid = jax.jit(jax.vmap(algo.pool_insert), donate_argnums=0)

    # ---- fused update: vmap(scan(update)) over the lane axis ------------------------------
    def _core(state_nb, pool, hp_tr):
        # F-24: the engine uses ONLY the last step's metrics, so they ride in the CARRY.
        # Returning them as scan ys stacks GRADIENT_STEPS copies per lane and then throws
        # all but one away; the shape of `info` is taken by abstract evaluation (F-21),
        # never by running a throwaway update.
        info0 = jax.tree.map(
            lambda s: jnp.zeros(s.shape, s.dtype),
            jax.eval_shape(lambda st: algo.update(st, pool, hp_tr)[1], state_nb))

        _kw = {} if UNROLL == 1 else dict(unroll=UNROLL)   # SP2 (c)
        if PRESAMPLE:
            # SP2 (b): the adapter draws every update's indices and keys before the loop.
            xs = algo.update_presample(state_nb, pool, hp_tr, UPDATE_CALLS, PRESAMPLE)

            def body_pre(carry, x):
                s, _last = carry
                s2, info = algo.update_presampled(s, pool, hp_tr, x)
                return (s2, info), None
            (s, info), _ = jax.lax.scan(body_pre, (state_nb, info0), xs,
                                        length=UPDATE_CALLS, **_kw)
            return s, info

        def body(carry, _):
            s, _last = carry
            s2, info = algo.update(s, pool, hp_tr)
            return (s2, info), None
        (s, info), _ = jax.lax.scan(body, (state_nb, info0), None, length=UPDATE_CALLS,
                                    **_kw)
        return s, info

    # The update only READS the pool, so the pool is neither donated nor returned (work order
    # DC1: a program donates only what it rewrites).  Not returning it costs no copy either.
    @jax.jit
    def _mu(state_nb, pool, hp_tr):
        st, info = jax.vmap(_core)(state_nb, pool, hp_tr)
        return st, info

    # ---- lane-batched merged eval (det lanes + mean lanes in ONE width-2N rollout) -----
    N = int(cfg.eval_episodes)
    W = 2 * N

    @jax.jit
    def eval_merged(state, key_d_l):
        key_m_l = jax.vmap(lambda k: jax.random.fold_in(k, 1))(key_d_l)
        rd = jax.vmap(lambda k: jax.random.split(jax.random.split(k)[1], N))(key_d_l)
        rm = jax.vmap(lambda k: jax.random.split(jax.random.split(k)[1], N))(key_m_l)
        rngs = jnp.concatenate([rd, rm], axis=1)
        st0, obs0 = batch_reset(rngs.reshape(L * W, 2))
        is_mean = jnp.arange(W) >= N

        def _body(carry, _):
            states, obs, alive, ret = carry
            o = obs.reshape(L, W, obs_dim)
            # RANK-AGNOSTIC MERGE (CONTRACT section 1.4).  `act()` returns the
            # lane-batched action tensor; the contract fixes its LEADING axes only.
            # The trailing action axis is present for a box family and ABSENT for a
            # discrete one, which returns indices of shape obs_batch.shape[:-1].  The
            # training path below has always accepted both, because it reshapes on
            # total size; this path used to broadcast `is_mean[None, :, None]` straight
            # against the result and so silently required the trailing axis -- the same
            # engine demanding two different things of the same adapter.  Normalising
            # both columns to (L, W, -1) first makes the two paths accept the same
            # ranks.  For a box family the reshape is the identity, and that it moves
            # nothing was MEASURED rather than asserted: this engine's own eval output,
            # read back value by value across both call sites of the merge, is unchanged,
            # with an A-vs-A control at zero and a live comparator that moves.  (The run
            # record is an internal file, so it is not cited by path here.)
            a_d = act_det(state, o, key_d_l, {}).reshape(L, W, -1)
            a_m = act_mean(state, o, key_d_l, {}).reshape(L, W, -1)
            acts = jnp.where(is_mean[None, :, None], a_m, a_d).reshape(L * W, act_dim)
            nst, nobs, nrew, ndone = batch_step(states, acts)
            rew = jnp.nan_to_num(nrew, nan=0.0)
            ret = ret + rew * alive
            dead = (ndone > 0.5) | jnp.any(jnp.isnan(nobs), axis=-1)
            alive = alive * (1.0 - dead.astype(jnp.float32))
            return (nst, jnp.nan_to_num(nobs, nan=0.0), alive, ret), None

        init = (st0, obs0, jnp.ones(L * W), jnp.zeros(L * W))
        (_, _, _, ret), _ = jax.lax.scan(_body, init, None, length=ep_len)
        return ret.reshape(L, W)

    # ---- executable reuse (exe_reuse.py; on unless exe_reuse=False) ---------------------
    # Only TOP-LEVEL call sites are wrapped.  batch_reset, batch_step, split_lane_n, act_det
    # and act_mean are also called inside other traces, so those keep their jitted object
    # and get a separate name at their top-level call site.  Off, _R is the identity.
    split_lane2 = _R(split_lane2, "split_lane2")
    act_warmup = _R(act_warmup, "act_warmup")
    act_explore = _R(act_explore, "act_explore")
    if batch_step_tr is not None:
        batch_step_tr = _R(batch_step_tr, "batch_step_tr")
    batch_step_loop = _R(batch_step, "batch_step")
    post_step = _R(post_step, "post_step")
    insert_grid = _R(insert_grid, "insert_grid")
    _mu = _R(_mu, "mu")
    eval_merged = _R(eval_merged, "eval_merged")

    # ---- init (I2) ---------------------------------------------------------------------
    print("Initializing %d lanes..." % L)
    parts = []
    for s in seeds:
        parts.append(algo.init(jax.random.PRNGKey(s), obs_spec, act_spec, hp))
    state = (jax.tree.map(lambda *xs: jnp.stack(xs), *parts) if L > 1
             else jax.tree.map(lambda x: jnp.stack([x]), parts[0]))
    del parts
    pool = algo.make_pool(obs_spec, act_spec, hp, L)
    hp_tr = {k: jnp.asarray([h.get(k) for h in lane_hps], jnp.float32) for k in real_axes}
    _clk.mark("lanes_initialized")

    print("Resetting %d environments (JIT compiling)..." % (L * n_envs))
    t_jit = time.time()
    init_keys = jnp.stack([jax.random.PRNGKey(s + 1000) for s in seeds])
    env_states, obs = _R(batch_reset, "batch_reset")(
        split_lane_n(init_keys, n_envs).reshape(L * n_envs, 2))
    obs.block_until_ready()
    jit_time = time.time() - t_jit
    emit("Env reset + JIT: %.1fs" % jit_time)
    _clk.mark("env_reset_compiled")

    steps_in_ep = jnp.zeros(L * n_envs, dtype=jnp.int32)
    ep_ret = jnp.zeros(L * n_envs)
    ring = jnp.zeros((L, RING + 1))
    ring_pos = jnp.zeros((L,), jnp.int32)
    rew_acc = jnp.zeros((L,))
    rew_acc_n = 0
    # [boundaries, done@boundary, done, nan, trunc-vs-at_limit mismatch]
    sem_acc = jnp.zeros((5,), jnp.int32)
    sem_verdict = "not_yet_evaluated"

    def _eval_sem(where):
        """D-3: the A5 contract check, on demand and independent of the log cadence.

        It used to live INSIDE `if it % log_every_iters == 0`, so a run configured with a
        sparse log (or one shorter than one log interval) never evaluated it at all and
        reported verdict=not_yet_evaluated -- a contract check that a config option could
        switch off is not a contract check.  Called at every log point AND unconditionally
        once the loop ends, so every run renders a verdict exactly once at minimum."""
        s = [int(x) for x in np.asarray(sem_acc)]
        v = truncation_verdict(s, TRUNC_SEM)
        if v == "LIAR":
            raise SystemExit(
                "I5 VIOLATION (%s): %s declares truncation_semantics=%r, but every one of "
                "the %d time-limit boundaries reached so far also raised `done` (%d/%d). An "
                "adapter whose done carries the time limit trains against a different "
                "Bellman target (exwave/truncfix/DERIVATION.md eq. 9: a %.1f%% systematic "
                "value underestimate at gamma=0.99, ep_len=%d). Declare 'reports_truncated' "
                "(and return info['terminated'] + info['truncated']) or "
                "'done_includes_truncation' (accepted, stamped in the manifest)."
                % (where, env.describe(), TRUNC_SEM, s[0], s[1], s[0],
                   100.0 * (0.99 / ep_len) / (0.01 + 0.99 / ep_len), ep_len))
        return s, v
    eval_keys = jnp.stack([jax.random.PRNGKey(s + 2000) for s in seeds])

    # ---- manifests --------------------------------------------------------------------
    # the hyperparameters as passed, minus the "_" plumbing keys; the same dict feeds the
    # config hash and, since work order IA1, the manifest's `hp` (as session.Grid.manifest
    # records it), so a reader can check a static value such as log_std_max per run
    hp_rec = {k: v for k, v in hp.items() if not k.startswith("_")}
    ch = cfg_hash(dict(algo=algo.name, env=env.describe(), lanes=lane_list,
                       cfg=cfg.__dict__, hp=hp_rec))
    host = socket.gethostname()
    for k in range(L):
        sink.lane_manifest(k, ch, host, ENGINE_VERSION, extra=dict(
            seed=seeds[k], traced_hp=lane_hps[k], hp=dict(hp_rec), algo=algo.name,
            env=env.describe(),
            steps=cfg.total_steps, n_envs=n_envs, utd=cfg.utd,
            gradient_steps=UPDATE_CALLS, learning_starts=LEARNING_STARTS,
            truncation_semantics=TRUNC_SEM,
            metrics_schema=algo.metrics_schema(), hp_schema=schema,
            traced_axes=list(real_axes), lane_index=k, n_lanes=L,
            env_backing=memck["backing"], host_mem_precheck=memck,
            step_budget=_budget, startup_clock=_clk.snapshot(),
            exe_reuse=(_reuse.config() if _reuse is not None else {"enabled": False}),
            **_a12_record, **_sw_record, **(extra_manifest or {})))

    elog_path = sink.run_log_path(log_name)
    elog = open(elog_path, "a", buffering=1)
    for ln in header:
        elog.write(ln + "\n")

    def ring_lists():
        r = np.asarray(ring)[:, :RING]
        p = np.asarray(ring_pos)
        out = []
        for k in range(L):
            n = int(min(p[k], RING))
            if n == 0:
                out.append([])
                continue
            order = [(int(p[k]) - 1 - j) % RING for j in range(n)][::-1]
            out.append([float(r[k, i]) for i in order])
        return out

    # ---- training loop -----------------------------------------------------------------
    total = 0
    it = 0
    info = None
    mid_saved = False
    dump_set = set(int(x) for x in (cfg.dump_iters or ()))
    eval_counter = 0
    last_eval_step = 0
    last_log_t = time.time()
    last_log_steps = 0
    last_hb = 0.0
    t_start = time.time()
    fps_samples = []
    _clk_first_it = _clk_first_update = _clk.on

    while total < cfg.total_steps:
        it += 1
        rng_l, key_act_l = split_lane2(state.rng)
        state = state._replace(rng=rng_l)

        obs_l = obs.reshape(L, n_envs, obs_dim)
        if total < LEARNING_STARTS:
            actions_l = act_warmup(state, obs_l, key_act_l, hp_tr)
        else:
            actions_l = act_explore(state, obs_l, key_act_l, hp_tr)

        if batch_step_tr is None:
            next_states, nobs, nrew, ndone = batch_step_loop(
                env_states, actions_l.reshape(L * n_envs, act_dim))
            ntrunc = nterm = None
        else:
            next_states, nobs, nrew, ndone, ntrunc, nterm = batch_step_tr(
                env_states, actions_l.reshape(L * n_envs, act_dim))

        rng_l, key_reset_l = split_lane2(state.rng)     # I2: second draw, same slot
        state = state._replace(rng=rng_l)

        obs_prev = obs
        (env_states, obs, nobs_c, rew_c, term_f,
         steps_in_ep, ep_ret, ring, ring_pos, rew_acc, sem_acc) = post_step(
            next_states, nobs, nrew, ndone, steps_in_ep, ep_ret, ring, ring_pos,
            rew_acc, key_reset_l, sem_acc,
            *(() if ntrunc is None else (ntrunc, nterm)))
        rew_acc_n += 1

        pool = insert_grid(pool, obs_prev.reshape(L, n_envs, obs_dim), actions_l,
                           rew_c.reshape(L, n_envs), nobs_c.reshape(L, n_envs, obs_dim),
                           term_f.reshape(L, n_envs))
        # NO COUNTER IS WRITTEN TO THE ALGORITHM STATE.  AlgoState belongs to the
        # algorithm (CONTRACT section 1): parameters, optimizer state, and the
        # algorithm's OWN counters.  The engine's env-step counter is `total`, three
        # lines down, and that is the value every consumer reads -- including the
        # checkpoint field named env_step (`env_step=int(total)`).  The reference
        # trainer this loop was ported from also incremented a TrainState field of the
        # same name, and nothing anywhere ever read it; carried into the engine, that
        # line became an undeclared contract requirement that only an adapter over
        # that same reference could satisfy, and it blocked every natively written
        # family from completing a single run.
        total += n_envs

        # I4: pool occupancy is exact host arithmetic, never a device->host sync.  A12:
        # UPDATE_EVERY is 1 unless the family declares a cadence (see above).
        if (it % UPDATE_EVERY == 0 and total >= LEARNING_STARTS
                and algo.pool_size_after(total) >= algo.min_pool_size()):
            state, info = _mu(state, pool, hp_tr)
            if _clk_first_update:
                jax.block_until_ready((state, pool, info))
                _clk.mark("first_update_iteration_done")
                _clk_first_update = False
        if _clk_first_it:
            jax.block_until_ready((state, pool, obs))
            _clk.mark("first_iteration_done")
            _clk_first_it = False

        if it % cfg.log_every_iters == 0:
            now = time.time()
            _clk.log_point(it, total, now)
            fps = (total - last_log_steps) / max(now - last_log_t, 1e-3)
            last_log_t, last_log_steps = now, total
            rl = ring_lists()                       # syncs; that IS the sample boundary
            # I5 detector, evaluated on the sync we are already paying for.
            _, sem_verdict = _eval_sem("iter %d" % it)
            sr = np.asarray(rew_acc) / max(rew_acc_n, 1)
            rew_acc = jnp.zeros((L,))
            rew_acc_n = 0
            fps_samples.append(fps)
            infos_np = jax.tree.map(np.asarray, info) if info is not None else None
            for k in range(L):
                m = dict(fps_perlane=fps, wall_s=now - t_start,
                         rew=float(np.mean(rl[k])) if rl[k] else 0.0, stepR=float(sr[k]))
                line = ("%s step=%d  fps=%.0f  wall=%.0fs  rew=%.3f  stepR=%.4f"
                        % (sink.tag_line(k) if hasattr(sink, "tag_line") else "[grid]",
                           total, fps, now - t_start, m["rew"], m["stepR"]))
                if infos_np is not None:
                    lane_m = jax.tree.map(lambda x: x[k], infos_np)
                    m.update({kk: float(vv) for kk, vv in lane_m.items()})
                    line += "  " + algo.log_fragment(lane_m)
                else:
                    line += "  (exploring)"
                m["_line"] = line
                sink.lane_log(k, total, m)
            _pl = ("[grid] it=%d step=%d fps_perlane=%.0f fps_total=%.0f wall=%.0fs"
                   % (it, total, fps, fps * L, now - t_start))
            elog.write(_pl + "\n")
            print(_pl)
            if now - last_hb >= cfg.heartbeat_s:
                last_hb = now
                sink.heartbeat(dict(step=total, total_steps=cfg.total_steps, iter=it,
                                    lanes=L, fps_perlane=fps, fps_grid=fps * L,
                                    wall_s=now - t_start))

        # F-09 (S2): fire when the interval (prev_total, total] CROSSES a multiple of
        # eval_every, instead of when the gap since the last firing reached it.  The
        # accumulator form never fires early but quantises the period up to a multiple of
        # n_envs, so it under-fires (measured: n_envs=1024, eval_every=50000 -> 19 of 20)
        # and its firing STEPS are not the declared multiples -- and those steps are the
        # x-axis of every confidence sequence built on this run.
        if cfg.eval_every > 0 and ((total // cfg.eval_every)
                                   > ((total - n_envs) // cfg.eval_every)):
            last_eval_step = total
            eval_counter += 1
            keys = jax.vmap(lambda k: jax.random.fold_in(k, eval_counter))(eval_keys)
            rets = np.asarray(eval_merged(state, keys))
            for k in range(L):
                d, m = rets[k, :N], rets[k, N:]
                sink.lane_log(k, total, dict(
                    eval_det_mean=float(d.mean()), eval_det_std=float(d.std()),
                    eval_mean_mean=float(m.mean()), eval_mean_std=float(m.std()),
                    _line=("%s step=%d  det_rew_mean=%.3f  det_rew_std=%.3f  "
                           "mean_rew_mean=%.3f  mean_rew_std=%.3f"
                           % (sink.eval_tag_line(k) if hasattr(sink, "eval_tag_line")
                              else "[EVAL grid]", total, d.mean(), d.std(),
                              m.mean(), m.std()))))

        if it in dump_set:
            rl = ring_lists()
            for k in range(L):
                p = algo.ckpt_payload(jax.tree.map(lambda x: x[k], state))
                p.update(env=env.describe(), algo=algo.name, seed=seeds[k],
                         obs_dim=obs_dim, act_dim=act_dim, env_step=int(total),
                         mean_reward_last100=(float(np.mean(rl[k])) if rl[k] else 0.0),
                         engine_version=ENGINE_VERSION)
                sink.lane_ckpt(k, "it%d" % it, p)

        if (cfg.ckpt_policy == "mid_final" and not mid_saved
                and total >= cfg.total_steps // 2):
            rl = ring_lists()
            for k in range(L):
                p = algo.ckpt_payload(jax.tree.map(lambda x: x[k], state))
                p.update(env=env.describe(), algo=algo.name, seed=seeds[k],
                         obs_dim=obs_dim, act_dim=act_dim, env_step=int(total),
                         mean_reward_last100=(float(np.mean(rl[k])) if rl[k] else 0.0),
                         engine_version=ENGINE_VERSION)
                sink.lane_ckpt(k, "mid", p)
            mid_saved = True

    wall = time.time() - t_start
    rl = ring_lists()

    # D-3: the contract check is owed once per RUN, not once per log point.  The loop may
    # have ended without ever hitting a log point (sparse --log-every-iters, or a run
    # shorter than one interval); this is the evaluation that makes "not_yet_evaluated"
    # reachable only when the adapter never declared anything to check.
    sem_final, sem_verdict = _eval_sem("end of run")

    if cfg.eval_every > 0 and last_eval_step != total:
        eval_counter += 1
        keys = jax.vmap(lambda k: jax.random.fold_in(k, eval_counter))(eval_keys)
        rets = np.asarray(eval_merged(state, keys))
    else:
        rets = None

    per_lane_fps = total / max(wall, 1e-3)
    elog.write("=== GRID COMPLETE === L=%d  wall=%.1fs  per-lane fps=%.0f\n"
               % (L, wall, per_lane_fps))
    elog.flush()

    finals = []
    for k in range(L):
        p = algo.ckpt_payload(jax.tree.map(lambda x: x[k], state))
        p.update(env=env.describe(), algo=algo.name, seed=seeds[k], obs_dim=obs_dim,
                 act_dim=act_dim, env_step=int(total),
                 mean_reward_last100=(float(np.mean(rl[k])) if rl[k] else 0.0),
                 engine_version=ENGINE_VERSION)
        if cfg.ckpt_policy in ("mid_final", "final"):
            sink.lane_ckpt(k, "final", p)
        fr = dict(lane=k, seed=seeds[k], traced_hp=lane_hps[k],
                  train_reward_last100=(float(np.mean(rl[k])) if rl[k] else 0.0),
                  engine_version=ENGINE_VERSION, wall_s=wall)
        if rets is not None:
            fr.update(monitor_eval_det=float(rets[k, :N].mean()),
                      monitor_eval_mean=float(rets[k, N:].mean()))
        finals.append(fr)

    # ---- RunReport: throughput through fps_metrics, never a bare 'fps' -----------------
    fm, fm_path = _fps_metrics_module()
    tput = {}
    if fm is not None:
        pw = proc_wall_s if proc_wall_s is not None else (time.time() - _T_IMPORT)
        parsed = fm.parse_log(os.path.join(sink.root, log_name), proc_wall_s=pw, lanes=L)
        tput = {k: parsed.get(k) for k in (
            "steady_lane_fps", "loop_lane_fps", "proc_lane_fps",
            "steady_grid_fps", "loop_grid_fps", "proc_grid_fps",
            "steady_n", "steady_p05", "steady_p95", "jit_s", "loop_wall_s",
            "proc_wall_s", "enospc_hits")}
        tput["consistency_violations"] = fm.check_consistency(parsed)
        tput["source"] = fm_path
    else:
        tput = {"error": "fps_metrics.py not found; searched GRID_FPS_METRICS, "
                         "../common and ../tools/common"}

    report = RunReport(
        engine_version=ENGINE_VERSION, algo=algo.name, env=env.describe(), n_lanes=L,
        lanes=finals,
        cfg=dict(total_steps=cfg.total_steps, n_envs_per_lane=n_envs, utd=cfg.utd,
                 gradient_steps=UPDATE_CALLS, eval_every=cfg.eval_every,
                 eval_episodes=N, ckpt_policy=cfg.ckpt_policy, cfg_hash=ch,
                 traced_axes=list(real_axes), learning_starts=LEARNING_STARTS,
                 **_a12_record),
        throughput=tput,
        notes=["I5 truncation_semantics=%s  telemetry[boundaries,done@boundary,done,nan,"
               "trunc_vs_at_limit_mismatch]=%s  verdict=%s"
               % (TRUNC_SEM, sem_final, sem_verdict)],
        memory=dict(pool_bytes_per_lane=int(sum(
            np.prod(x.shape) * x.dtype.itemsize for x in jax.tree.leaves(pool)) // max(L, 1)),
            n_lanes=L, live_bytes=_live_bytes(), **_device_memory(),
            host_mem_precheck=memck),
        timing=dict(jit_s=jit_time, loop_wall_s=wall, per_lane_fps=per_lane_fps,
                    grid_fps=per_lane_fps * L,
                    startup=_clk.report(t_loop_start=t_start,
                                        steady_n=tput.get("steady_n")),
                    exe_reuse=(_reuse.records() if _reuse is not None
                               else {"enabled": False})))
    for k in range(L):
        sink.lane_final(k, dict(finals[k], run=report.to_dict()["cfg"],
                                throughput=tput))
    sink.heartbeat(dict(step=total, total_steps=cfg.total_steps, done=True, lanes=L))
    elog.close()
    sink.close()
    return report


# D-2: MIN_BOUNDARIES and the verdict predicate used to be defined HERE and copied into
# diag_trunc.py.  Two copies of a rule are two rules.  Single source is core/api.py (the
# contract module, jax-free so a numpy-only diagnostic can import it); this file imports it
# at the top and no longer owns it.


def _live_bytes():
    try:
        d = jax.devices()[0]
        s = d.memory_stats() or {}
        return int(s.get("bytes_in_use", 0))
    except Exception:
        return None


def _device_memory():
    """RunReport.memory's peak_bytes_in_use and bytes_limit (UPDATE_1 of work order SP2), bytes,
    from the same memory_stats() as live_bytes; None where the device reports none (CPU).

    peak_bytes_in_use is the high-water mark of the whole PROCESS, not of this run.  Measured
    on the pinned jaxlib 0.4.34 (relay RTX 4090, 2026-10-06; the probe's record is an internal
    file, so it is not cited by path here): allocate 1 GiB and free it,
    and the peak stays at 1 GiB; two engine.run calls in one process both report that earlier
    peak; neither the device nor its client offers a reset.  A per-run peak needs one process
    per run."""
    try:
        s = jax.devices()[0].memory_stats() or {}
    except Exception:
        s = {}
    return {k: (int(s[k]) if s.get(k) is not None else None)
            for k in ("peak_bytes_in_use", "bytes_limit")}
