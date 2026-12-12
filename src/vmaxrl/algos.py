"""core.algos -- the shipped AlgoAdapter (sac) and the shared bench_algos plumbing.

It is a thin adapter.  It adds no mathematics: every loss, every optimizer, every rng split
lives in a make_algo module and is reached through make_algo's spec dict.  For `sac` that
module is the library's own algos_sac.py (PACKAGED ONLY: the SAC path of the private
bench_algos.py, moved in with its operation order unchanged and proven bit-identical to it,
see algos_sac.py's docstring); out-of-tree families built on _BenchAlgoAdapter still reach
bench_algos.  What the adapter does is (a) present that machinery in the
CORE_API shape, (b) split the replay pool out of TrainState (the contract requires
AlgoState to exclude it), and (c) expose one genuinely traced, genuinely non-dose
hyperparameter -- see EXPLORE_SCALE below.

ONE SHIPPED FAMILY, AND A BASE CLASS THAT IS THE REAL PRODUCT (2026-08-04, Captain's
ruling "an independent product ships the STANDARD algorithm").  sac is the standard,
publishable family; it ships.  The project's own research family (tac_kappa) used to be
registered here too, and that made the core a vehicle for one lab's algorithm rather than
a general engine.  It now lives OUT OF TREE, in private_adapters/tac_kappa_adapter.py,
which subclasses `_BenchAlgoAdapter` below and calls `register_algo` itself.  Nothing
about that adapter is privileged: it is exactly the path any third-party family takes.

What that split proves, and what the contract's generality rests on: the base class here
carries only bench_algos plumbing, and every tac-shaped thing (a fixed KL coefficient
instead of a learned temperature, a dose hyperparameter threaded as a traced scalar into
update(), a readout label, a tent-chart self-check, learning_starts 5k instead of 10k) is
expressible from OUTSIDE the package.  If some part of it were not, the contract would be
tac-shaped and this file would be the place that hid it.

EXPLORE_SCALE, the non-dose traced axis (acceptance item 4)
  Acceptance item 4 asks for a traced lane axis on a non-dose hyperparameter, suggesting
  utd or network width.  Neither can be traced: utd sets the update-scan LENGTH and width
  sets parameter SHAPES, and both are static by construction in any jit.  Tracing utd would
  need max-utd scans with masked steps, which costs every lane the maximum and makes the
  sub-maximal lanes consume extra rng, breaking the "lane k's chain equals a single run at
  seed k" guarantee.  Reported rather than done.
  What IS traceable, meaningful, and non-dose is the exploration noise scale.  Both
  families already expose sample_action_noise(params, obs, noise), which is byte-for-byte
  sample_action with the internally drawn eps replaced by a supplied tensor.  So
      eps = normal(rng, mu.shape);  act = sample_action_noise(p, obs, scale * eps)
  is bit-identical to sample_action at scale == 1.0 and a real per-lane exploration
  temperature otherwise.  It is a lane axis with zero bench_algos change.
  The adapter only takes that path when explore_scale is actually a declared lane axis; a
  run without it calls sample_action exactly as the reference does, which is what keeps
  acceptance item 1 bit-exact.
"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from .api import (AlgoAdapter, Spec, STATIC, TRACED, MODE_WARMUP, MODE_EXPLORE,
                  MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH)

# DEPLOYMENT PATH, NOT A PACKAGE CONSTANT.  Unset simply means "no private reference
# tree here", which register() already reports as an unavailable family -- the same way a
# missing simulator is reported.  The truthiness guard is load-bearing: inserting "" into
# sys.path would mean the CURRENT DIRECTORY, and cwd-dependent imports are the exact fault
# registry.py exists to prevent.
_BENCH_DIR = os.environ.get("GRID_BENCH_DIR")
if _BENCH_DIR and _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

# LAZY, and that is the whole release-gate fix (PROGRAM section 7's "big rock").  This module
# used to `import bench_algos` HERE, at module level, which made a private file a hard import
# dependency of the public package: `registry.load_builtins()` raised ModuleNotFoundError on
# any box without the protected tree, so a public install could not reach the registry at all.
# Every one of the six use sites below touches bench_algos only at METHOD-CALL time, so
# deferring the import changes nothing about when the mathematics runs -- only about when the
# import is attempted.  With the private tree present this resolves to the same module object
# as before; without it, SAC is reported unavailable exactly the way a missing brax already is
# (see envs.register(), whose idiom this now matches).
_BA = None


def _bench():
    """The bench_algos module, imported on FIRST USE.  Raises the ordinary ImportError, which
    register() below turns into a reported unavailability rather than a crash."""
    global _BA
    if _BA is None:
        import bench_algos as _m
        _BA = _m
    return _BA


def __getattr__(name):
    """Module-level `BA`, resolved LAZILY (PEP 562).

    The big rock replaced `import bench_algos as BA` with _bench() above, which is right,
    but `BA` was also the name OUT-OF-TREE adapters bind -- and they are the sanctioned way
    to add a family, not an edge case.  private_adapters/tac_kappa_adapter.py does
    `BA = core.algos.BA` at its own import (legitimate: by importing this module it has
    already decided to pay for bench_algos) and after the rename that raised AttributeError,
    killing grid_train.py's adapter loader and taking the R1 gate to ZERO CHECKS with it.

    Resolving it here keeps both invariants instead of trading one for the other: importing
    this module still touches no private file, and the name an out-of-tree consumer binds
    still exists.  A consumer that never asks never pays; one that asks on a box with no
    protected tree gets the ordinary ImportError, exactly like every other use site.

    THIS IS A COMPATIBILITY SURFACE, NOT A NEW API: nothing in this package should reach for
    `BA` instead of `_bench()`.
    """
    if name == "BA":
        return _bench()
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


# PACKAGED ONLY.  The module SACAdapter takes its mathematics from, imported on first use
# like _bench() above.  It is a module object rather than a direct import so that the
# bit-identity test can rebind it, in a child process, to the private bench_algos and run
# the very same adapter and engine code on the reference; it is not a switch for users.
_SAC = None


def _sac_math():
    """vmaxrl.algos_sac, imported on FIRST USE (it pulls in flax and optax)."""
    global _SAC
    if _SAC is None:
        from . import algos_sac as _m
        _SAC = _m
    return _SAC


# ======================================================================================
class _BenchAlgoAdapter(AlgoAdapter):
    """Shared plumbing for any algorithm reached through a make_algo module."""
    _make_algo_keys = ()          # static hp forwarded to make_algo
    _traced_hp = ()               # names this family accepts as lane axes

    def _math(self):
        """The module holding make_algo, BUFFER_SIZE, BATCH_SIZE, ReplayBuffer and
        insert_buffer.  bench_algos by default; SACAdapter overrides it."""
        return _bench()

    def __init__(self):
        self.spec = None
        self._hp = {}
        self._obs_dim = None
        self._act_dim = None
        self._tmpl = None            # pool-free structural template (see init)
        self._explore_axis = False   # set by build(): is explore_scale a real lane axis?

    # ---- contract: schemas ------------------------------------------------------------
    def hp_schema(self):
        d = {k: STATIC for k in self._make_algo_keys}
        for k in self._traced_hp:
            d[k] = TRACED
        d["explore_scale"] = TRACED
        return d

    # ---- contract: build --------------------------------------------------------------
    def build(self, obs_spec, act_spec, hp):
        self._hp = dict(hp)
        self._obs_dim = obs_spec.shape[-1]
        self._act_dim = act_spec.shape[-1]
        kw = {k: hp[k] for k in self._make_algo_keys if k in hp}
        self.spec = self._math().make_algo(self.name, obs_spec.shape[-1], act_spec.shape[-1], **kw)
        # Structural template, built ONCE.  init_state also allocates a full replay pool
        # (700 MB on h1), so the pool is dropped immediately and the reference is released;
        # doing this per lane instead would allocate and discard L of them.
        tmpl = self.spec["init_state"](0)
        self._tmpl = tmpl._replace(buffer=None)
        del tmpl
        # a traced hp is only threaded when the run actually varies it; otherwise the call
        # shape stays identical to the reference (see the module docstring)
        self._explore_axis = "explore_scale" in hp.get("_axes", ())
        return None

    def header(self, hp):
        return list(self.spec["header"]())

    def learning_starts(self, hp):
        return int(self.spec["learning_starts"])

    # ---- contract: replay pool (amendment A2) -----------------------------------------
    def make_pool(self, obs_spec, act_spec, hp, n_lanes):
        """Lane-STACKED allocation.  Allocating per lane and stacking afterwards would
        transiently hold two copies of an L x 700 MB object; this never does."""
        od, ad, L, N = obs_spec.shape[-1], act_spec.shape[-1], n_lanes, self._math().BUFFER_SIZE
        return self._math().ReplayBuffer(
            obs=jnp.zeros((L, N, od)), action=jnp.zeros((L, N, ad)),
            reward=jnp.zeros((L, N)), next_obs=jnp.zeros((L, N, od)),
            done=jnp.zeros((L, N)),
            position=jnp.zeros((L,), jnp.int32), size=jnp.zeros((L,), jnp.int32))

    def pool_insert(self, pool, obs, action, reward, next_obs, done):
        return self._math().insert_buffer(pool, obs, action, reward, next_obs, done)

    def min_pool_size(self):
        return int(self._math().BATCH_SIZE)

    def pool_size_after(self, total_env_steps):
        """Exact host-side pool occupancy -- lets the engine gate the first update with
        arithmetic instead of a device->host sync."""
        return min(int(total_env_steps), int(self._math().BUFFER_SIZE))

    # ---- contract: init ---------------------------------------------------------------
    def init(self, rng, obs_spec, act_spec, hp):
        """Reproduces bench_algos.init_state's body against the SUPPLIED key, so that with
        rng = PRNGKey(seed) the result is leaf-for-leaf the reference's init_state(seed).

        Why reproduce rather than call init_state(seed): the contract's init takes an rng,
        not a seed, and an adapter that demanded a seed would push an algorithm-specific
        construction detail back into the engine.  The optimizer states are taken from the
        build-time template, which is exact because optax's init is a function of the
        parameter TREE STRUCTURE alone (zeros_like + count 0), not of parameter values.
        self_check() asserts the whole thing leaf-for-leaf against init_state(seed), so if
        that reasoning ever stops holding the run aborts instead of drifting."""
        s = self.spec
        rng, key_a, key_c = jax.random.split(rng, 3)
        dummy_obs = jnp.zeros(obs_spec.shape[-1])
        a_dim = s.get("actor_obs_dim")
        dummy_actor_obs = (jnp.zeros(a_dim) if a_dim is not None and int(a_dim) < obs_spec.shape[-1]
                           else dummy_obs)
        dummy_act = jnp.zeros(act_spec.shape[-1])
        actor_params = s["actor"].init(key_a, dummy_actor_obs)
        critic_params = s["critic"].init(key_c, dummy_obs, dummy_act)
        st = self._tmpl._replace(
            actor_params=actor_params, critic_params=critic_params,
            target_critic_params=critic_params, rng=rng, buffer=None)
        if self._tmpl.theta_lag is not None:
            st = st._replace(theta_lag=actor_params)
        return st

    def self_check(self, hp):
        """Mechanical guard on the init reproduction (see init).  One extra init_state,
        run once per process, and the pool it allocates is released immediately."""
        lines = []
        for seed in (0, 7):
            ref = self.spec["init_state"](seed)
            mine = self.init(jax.random.PRNGKey(seed), Spec((self._obs_dim,)),
                             Spec((self._act_dim,)), self._hp)
            worst = 0.0
            for x, y in zip(jax.tree.leaves((ref.actor_params, ref.critic_params,
                                             ref.target_critic_params, ref.aux_param,
                                             ref.actor_opt_state, ref.critic_opt_state,
                                             ref.aux_opt_state, ref.rng)),
                            jax.tree.leaves((mine.actor_params, mine.critic_params,
                                             mine.target_critic_params, mine.aux_param,
                                             mine.actor_opt_state, mine.critic_opt_state,
                                             mine.aux_opt_state, mine.rng))):
                # exact-zero test: the leaves are float32/int32 and any difference at all
                # is a failure, so no wider dtype is needed (and requesting float64 without
                # x64 enabled only emits a truncation warning)
                worst = max(worst, float(jnp.max(jnp.abs(
                    jnp.asarray(x) - jnp.asarray(y)))))
            del ref
            lines.append("[%s] adapter init(PRNGKey(%d)) == make_algo init_state(%d): "
                         "max|diff|=%.3e" % ("PASS" if worst == 0.0 else "FAIL",
                                             seed, seed, worst))
            if worst != 0.0:
                raise SystemExit(
                    "ADAPTER INIT SELF-CHECK FAILED at seed %d (max|diff|=%.3e). "
                    "make_algo's init_state changed; port core/algos.py init()."
                    % (seed, worst))
        return lines

    # ---- contract: act ----------------------------------------------------------------
    def act(self, state, obs_batch, rng, mode, hp_traced):
        s = self.spec
        if mode == MODE_WARMUP:
            # reference: jax.random.uniform(key, (n_envs, act_dim), minval=-1, maxval=1)
            return jax.random.uniform(rng, obs_batch.shape[:-1] + (self._act_dim,),
                                      minval=-1, maxval=1)
        if mode == MODE_EVAL_DET:
            return s["det_action"](state.actor_params, obs_batch)
        if mode == MODE_EVAL_MEAN:
            return s["mean_action"](state.actor_params, obs_batch, rng)
        if mode in (MODE_EXPLORE, MODE_EVAL_STOCH):
            if mode == MODE_EXPLORE and self._explore_axis:
                eps = jax.random.normal(rng, obs_batch.shape[:-1] + (self._act_dim,))
                scale = hp_traced["explore_scale"]
                return s["sample_action_noise"](state.actor_params, obs_batch, scale * eps)
            return s["sample_action"](state.actor_params, obs_batch, rng)
        raise ValueError("unknown mode %r" % mode)

    # ---- contract: update -------------------------------------------------------------
    def update(self, state, pool, hp_traced):
        st = state._replace(buffer=pool)
        st, metrics = self._call_update(st, hp_traced)
        return st._replace(buffer=None), metrics

    def _call_update(self, st, hp_traced):
        return self.spec["update"](st)

    # ---- contract: ckpt ---------------------------------------------------------------
    def ckpt_payload(self, state):
        return {"actor_params": jax.device_get(state.actor_params),
                "critic_params": jax.device_get(state.critic_params),
                "aux_param": float(jax.device_get(state.aux_param))}

    def log_fragment(self, metrics_lane):
        try:
            return self.spec["log_line"](metrics_lane)
        except Exception:
            return "  ".join("%s=%.4g" % (k, float(v)) for k, v in sorted(metrics_lane.items()))


# ======================================================================================
class SACAdapter(_BenchAlgoAdapter):
    """SAC -- the shipped family (acceptance item 2).

    What it exercises: a LEARNED temperature carried in aux_param (so aux_opt_state is
    live, where a fixed-coefficient dual leaves it frozen), learning_starts 10k, a
    Gauss-Hermite mean action, and an update() that takes NO traced scalar at all.  That
    last point is the interesting one: the engine's traced-hp machinery has to degrade to
    zero traced hyperparameters without special-casing, and the only lane axis SAC can
    offer is the adapter-level explore_scale.  It does, and it can.

    Its mathematics comes from the library's own algos_sac.py (see _sac_math above), so a
    public install constructs it without the private reference."""
    name = "sac"
    # init_alpha, log_std_max and freeze_alpha: work order IA1 (2026-10-07), see
    # algos_sac.make_algo; cuda_kernels ("auto" when unset): the optional CUDA update of
    # vmaxrl.sac_cuda, see algos_sac.make_algo
    _make_algo_keys = ("target_ent_offset", "target_entropy", "compute_dtype", "init_alpha",
                       "log_std_max", "freeze_alpha", "cuda_kernels", "actor_obs_dim")
    _traced_hp = ()

    def _math(self):
        return _sac_math()

    def metrics_schema(self):
        return {"c_loss": "loss", "alpha": "temperature", "entropy": "nats"}

    # Work order SP2 (b): the engine calls these two only when GRID_PRESAMPLE is set
    # (engine.speed_switches); see algos_sac.presample.
    def update_presample(self, state, pool, hp_traced, n, mode):
        return self.spec["presample"](state._replace(buffer=pool), n, mode)

    def update_presampled(self, state, pool, hp_traced, x):
        st, metrics = self.spec["update_presampled"](state._replace(buffer=pool), x)
        return st._replace(buffer=None), metrics


# ======================================================================================
def register(overwrite=False):
    """The builtin registration this module contributes.  ONE family.

    An out-of-tree family registers itself the same way (see
    private_adapters/tac_kappa_adapter.py): subclass _BenchAlgoAdapter, then call
    `core.registry.register_algo(name, cls)` from the adapter module's own register().
    There is no plugin discovery and no entry-point scan, on purpose -- CORE_API section 2
    forbids registration that happens "somewhere during import"."""
    from .registry import register_algo
    problems = {}
    try:
        _sac_math()                    # probe SAC's dependencies (flax, optax) before promising it
        register_algo("sac", SACAdapter, overwrite=overwrite)
    except Exception as e:             # pragma: no cover -- the public-install path
        problems["sac"] = repr(e)[:200]
    return problems
