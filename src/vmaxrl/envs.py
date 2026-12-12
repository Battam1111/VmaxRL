"""core.envs -- the two shipped EnvAdapter families (CORE_API section 2, acceptance item 3).

  "playground"  mujoco_playground native ids, plus the bench's h1-* / hb14_* / gym_* ids.
                This is the BIT-EXACT path: it routes through the protected
                train_bench.make_env, so h1-walk here is the same object train_fc2 trains.
                It also carries the dm_control dog (DogStand / DogWalk / DogRun), which
                mujoco_playground does not ship: the family's own table DOG_TASKS names
                them, and the adapter adds them to playground's suite (envs_dog.install)
                right before make_env builds one.  See envs_dog.
                It also carries seven mujoco_playground humanoid tasks under new ids
                (<native id>ViaMakeEnv, the table HUMANOID_TASKS), which undo make_env's
                ctrlrange rescale and pick the "state" observation; they are added the
                same way (envs_humanoid.install).  See envs_humanoid.
  "brax"        brax.envs directly -- NOT through the bench's gym_envs wrapper.  It exists
                to prove the interface is not shaped around one simulator: different state
                pytree, different reset signature, different action convention, its own
                episode-length source, and it never touches train_bench.

PHYSICS (both families): physics="mjx" steps MJX, physics="warp" MuJoCo Warp, physics="auto"
picks per environment and device (envs_warp.select_physics_backend).  Warp runs behind
envs_warp.WarpEnvWrapper, which hides the Warp Data leaves shared across worlds from the
engine's leaf-wise autoreset, zeroes the island index tables at reset and checks the contact
and constraint pool for overflow.  The pool is sized by warp_naconmax (the contact total over
all worlds stepped together) or warp_n_worlds (lanes x n_envs, times the per-world count of
envs_warp.POOL or warp_nacon_per_world), and warp_njmax (constraint rows per world).
The brax family's default is "mjx" (brax's own mjx pipeline, as before).  For native
mujoco_playground tasks, physics=None also defaults safely to "mjx" (mujoco_playground 0.2.0
task configs default to impl="warp", whose unwrapped shared DATA_NON_VMAP leaves fail the
engine's leaf-wise autoreset; pass physics="warp" or physics="auto" with warp_n_worlds=...
to run MuJoCo Warp behind WarpEnvWrapper).  Bench-only ids (h1-*, hb14_*, gym_*) keep their
own config untouched when physics=None.

Both register through their own register() call.  Neither is imported by `import core`.

AUTORESET: neither adapter resets internally.  Brax's own create() installs an
AutoResetWrapper by default; this adapter deliberately takes the bare environment via
get_environment(), because the engine's unconditional select-against-fresh IS the autoreset
and a second one underneath it would silently double-reset (and fail tier-1).
"""
import contextlib
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from . import envs_dog
from . import envs_humanoid
from . import envs_warp
from .api import EnvAdapter, Spec

# DEPLOYMENT PATH, NOT A PACKAGE CONSTANT.  Unset simply means "no private reference
# tree here", which register() already reports as an unavailable family -- the same way a
# missing simulator is reported.  The truthiness guard is load-bearing: inserting "" into
# sys.path would mean the CURRENT DIRECTORY, and cwd-dependent imports are the exact fault
# registry.py exists to prevent.
_BENCH_DIR = os.environ.get("GRID_BENCH_DIR")
if _BENCH_DIR and _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

# The reference bench's train_bench.py writes these three at import (lines 26, 27, 33):
# XLA_FLAGS is overwritten, XLA_PYTHON_CLIENT_PREALLOCATE set, JAX_COMPILATION_CACHE_DIR
# setdefault.  Its own import also creates the jax backend (bench_algos.py line 42 runs a
# jnp computation at module level), so XLA reads XLA_FLAGS while the import is still going:
# putting the variables back AFTER the import is too late (work order ER1, QUESTION_1).  The
# bench is a reference and is not changed, and the package does not create the backend
# earlier itself; instead, while train_bench is imported, writes and deletions of these three
# keys through os.environ are ignored (reads are untouched), so XLA sees the caller's values.
# Ruled by the general controller, ER1 RULING_1 (2026-10-08).  Since RULING_2 (same day) the
# caller's values are boot.configure()'s, which PlaygroundEnv.__init__ calls first.
_BENCH_ENV_KEYS = ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_COMPILATION_CACHE_DIR")


_no_context = contextlib.nullcontext


def _held_environ_class(base):
    """A subclass of os.environ's class that ignores writes and deletions of _BENCH_ENV_KEYS.
    update / pop / clear of MutableMapping go through __setitem__ and __delitem__.  setdefault
    is overridden because os._Environ's own sets and then returns self[key], which raises
    KeyError when the write was ignored and the key is absent (the bench setdefaults
    JAX_COMPILATION_CACHE_DIR); popitem is overridden so clear() ends instead of looping on a
    held key."""
    class _HeldEnviron(base):
        def __setitem__(self, key, value):
            if key in _BENCH_ENV_KEYS:
                return
            base.__setitem__(self, key, value)

        def setdefault(self, key, value):
            if key in _BENCH_ENV_KEYS:
                return self.get(key, value)
            return base.setdefault(self, key, value)

        def __delitem__(self, key):
            if key in _BENCH_ENV_KEYS:
                return
            base.__delitem__(self, key)

        def popitem(self):
            for key in self:
                if key not in _BENCH_ENV_KEYS:
                    value = self[key]
                    base.__delitem__(self, key)
                    return key, value
            raise KeyError

    return _HeldEnviron


def _import_train_bench():
    """import train_bench while writes and deletions of the three variables it sets are
    ignored; os.environ is the same object afterwards (its class is swapped back), also when
    the import raises.  Does not start the jax backend itself."""
    env = os.environ
    base = env.__class__
    env.__class__ = _held_environ_class(base)
    try:
        import train_bench
    finally:
        env.__class__ = base
    return train_bench


def _try_import_train_bench():
    """Return train_bench if present on sys.path (e.g. GRID_BENCH_DIR), else None.
    Any error other than a missing train_bench module itself is re-raised so a broken
    bench tree fails loudly rather than falling back silently."""
    try:
        return _import_train_bench()
    except ModuleNotFoundError as e:
        if e.name == "train_bench":
            return None
        raise


class _ActionCostWrapper(object):
    """Pure-package action-cost shaping: r' = r_base - cost * ||a||^2 (Seyde et al. 2021)."""

    def __init__(self, env, cost):
        self._env = env
        self._cost = float(cost)
        self.observation_size = env.observation_size
        self.action_size = env.action_size
        self.mj_model = env.mj_model

    def reset(self, rng):
        return self._env.reset(rng)

    def step(self, state, action):
        s = self._env.step(state, action)
        penalty = self._cost * jnp.sum(jnp.square(action), axis=-1)
        return s.replace(reward=s.reward - penalty)


def _make_playground_native_env(env_id, action_cost=0.0):
    """Build a mujoco_playground task directly without train_bench (clean public install).

    Matches train_bench.make_env's playground branch: loads the registry task with its default
    config (respecting envs_warp.playground_config), checks flat observation, constructs the
    same affine ctrlrange rescale from [-1, 1], and optionally wraps with action cost.
    Bench-only ids (h1-*, hb14_*, gym_*, pg_*) still require GRID_BENCH_DIR."""
    if env_id.startswith(("h1-", "hb14_", "gym_", "pg_")):
        raise ModuleNotFoundError(
            "playground env %r requires the private bench module 'train_bench' "
            "(set GRID_BENCH_DIR); native mujoco_playground ids work without it" % (env_id,),
            name="train_bench")
    from mujoco_playground import registry as pg_registry
    cfg = pg_registry.get_default_config(env_id)
    env = pg_registry.load(env_id, config=cfg)
    ep_len = int(cfg.episode_length)
    obs_dim = env.observation_size
    act_dim = env.action_size
    if not isinstance(obs_dim, int):
        raise ValueError(
            "env %s has non-flat observation %r; PlaygroundEnv supports flat obs "
            "(for humanoid tasks with dict obs, use the *ViaMakeEnv id)" % (env_id, obs_dim))
    lo = np.asarray(env.mj_model.actuator_ctrlrange[:, 0])
    hi = np.asarray(env.mj_model.actuator_ctrlrange[:, 1])
    if bool(np.allclose(lo, -1.0) and np.allclose(hi, 1.0)):
        scale_action = lambda a: a
    else:
        lo_j = jnp.asarray(lo)
        hi_j = jnp.asarray(hi)
        scale_action = lambda a: lo_j + (a + 1.0) * 0.5 * (hi_j - lo_j)
    if float(action_cost) > 0.0:
        env = _ActionCostWrapper(env, action_cost)
    return env, cfg, ep_len, scale_action, obs_dim, act_dim


class _Native(object):
    """An adapter's own reset and step (no Warp wrapping), the base WarpEnvWrapper wraps."""

    def __init__(self, adapter):
        self._a = adapter

    def reset(self, rng):
        return self._a._reset_native(rng)

    def step(self, state, action):
        return self._a._step_native(state, action)

    def specs(self):
        return self._a.specs()

    def describe(self):
        return self._a.describe()


def _physics_note(adapter):
    if getattr(adapter, "_warp", None) is None:
        return ""
    return " physics=warp %s" % adapter._warp.pool.describe()


# ======================================================================================
class PlaygroundEnv(EnvAdapter):
    """mujoco_playground native + the bench's h1/hb14/gym ids, via the PROTECTED
    train_bench.make_env.  Every shape, ctrl rescale and episode length comes from there,
    which is what makes this path bit-comparable with train_fc2."""
    name = "playground"
    # MJX batches on the accelerator through vmap: no simulator worker processes, so
    # host RSS does not scale with lanes x n_envs.  The pre-check is a zero-cost pass.
    backing = "device"

    # F3: the train_bench wrapper classes whose step() composes done = terminated | truncated.
    # An id that routes to one of these MUST NOT be declared termination_only -- the class
    # default was, which made every shipped h1-* / hb14_* config a latent A5 liar that only
    # escaped conviction because those runs never reached a time-limit boundary (campaign
    # finding F1: mean episode 69/81 steps against ep_len 1000).  Keyed on the CLASS of the
    # object actually built, not on a prefix of the id string, because the id is a label and
    # the wrapper is the thing that composes `done`.
    _DONE_FOLDS_LIMIT = ("H1EnvWrapper", "HB14EnvWrapper")

    # The dm_control dog ids this family carries beyond playground's own (envs_dog.TASKS).
    # Installed into playground on demand, not at register(): importing mujoco_playground
    # downloads mujoco_menagerie on first use, which registering a family must not do.
    DOG_TASKS = tuple(envs_dog.TASKS)
    # The humanoid ids this family adds beside playground's own (envs_humanoid.TASKS), each
    # a wrapped native task.  Installed on demand, like the dog.
    HUMANOID_TASKS = tuple(envs_humanoid.TASKS)

    def __init__(self, env_id, gym_backend="mjx", action_cost=0.0, physics=None,
                 warp_naconmax=None, warp_njmax=None, warp_check_overflow=True,
                 warp_n_worlds=None, warp_nacon_per_world=None):
        # The engine's startup settings (preallocation, command buffers, autotune level), the
        # same call the CLI makes at import; a no-op when it already ran in this process, and
        # reported (not silent) when jax already created its backends (work order ER1,
        # RULING_2 item 1).
        from . import boot
        boot.configure(bench_dir=_BENCH_DIR or None)
        TB = _try_import_train_bench()
        if env_id in self.DOG_TASKS:
            envs_dog.install()
        if env_id in self.HUMANOID_TASKS:
            # make_env would put its action-cost wrapper outside the humanoid wrapper and
            # charge the rescaled (joint-range) action, not the engine's [-1, 1] action.
            if float(action_cost) > 0.0:
                raise ValueError("%s does not take action_cost > 0 (got %r)"
                                 % (env_id, action_cost))
            envs_humanoid.install()
        self.env_id = env_id
        self._TB = TB
        # Physics.  Only ids that load from mujoco_playground's registry can change it
        # (the bench's h1-*, hb14_* and gym_* ids build their own models): the choice goes in
        # through the registry's default config, which both make_env and the native loader read.
        reg = envs_warp.playground_registry_name(
            env_id, getattr(TB, "resolve_pg_env", None) if TB is not None else None)
        self.physics, self.physics_reason, pool = None, "physics=None: the task's config", None
        effective_physics = physics
        if effective_physics is None and reg is not None and envs_warp.is_playground_task(reg):
            # Native mujoco_playground 0.2.0 tasks default to impl="warp"; without
            # WarpEnvWrapper (which needs warp_n_worlds) the engine's autoreset fails on
            # DATA_NON_VMAP leaves, so default safely to "mjx" (consistent with BraxEnv).
            effective_physics = "mjx"
        if effective_physics is not None:
            nat = envs_humanoid.TASKS[env_id][0] if env_id in envs_humanoid.TASKS else env_id
            self.physics, self.physics_reason = envs_warp.explain_physics_backend(
                env_id, effective_physics, nv=envs_warp.NV.get(nat), warp_capable=reg is not None)
            if physics is None and reg is not None:
                self.physics_reason = (
                    "default 'mjx' for mujoco_playground task (pass physics='warp' or "
                    "'auto' with warp_n_worlds=... for MuJoCo Warp)")
            if self.physics == "warp":
                pool = envs_warp.resolve_pool(nat, warp_naconmax, warp_njmax, warp_n_worlds,
                                              warp_nacon_per_world)
        with (envs_warp.playground_config(reg, "warp" if pool else "jax", pool)
              if reg is not None and effective_physics is not None else _no_context()):
            if TB is not None:
                (self._env, self._cfg, self._ep_len, self._scale_action,
                 self._obs_dim, self._act_dim) = TB.make_env(
                    env_id, gym_backend=gym_backend, action_cost=action_cost)
            else:
                (self._env, self._cfg, self._ep_len, self._scale_action,
                 self._obs_dim, self._act_dim) = _make_playground_native_env(
                    env_id, action_cost=action_cost)
        self._warp = None
        if pool is not None:
            holder = self._find_holder("_mjx_model")
            holder._mjx_model = envs_warp.quiet_model(holder._mjx_model)
            mjm = self._find_holder("mj_model").mj_model
            self._warp = envs_warp.WarpEnvWrapper(_Native(self), pool, warp_check_overflow,
                                                  sleep=envs_warp.sleep_enabled(mjm))
        if effective_physics is not None:
            print("[envs] playground:%s physics=%s (%s)%s"
                  % (env_id, self.physics, self.physics_reason,
                     (" " + pool.describe() + " from " + pool.source) if pool else ""))
        elif "WARP" in str(getattr(getattr(self._env, "mjx_model", None), "impl", "")).upper():
            print("[envs] playground:%s: the task's config builds it on MuJoCo Warp without "
                  "the Warp wrapper; the engine's autoreset needs physics='warp' (or 'mjx')"
                  % env_id)
        # Declare honestly.  This changes NO arithmetic: done_includes_truncation and
        # termination_only select the same path (neither passes ntrunc/nterm to post_step),
        # so every historical playground config stays byte-reproducible -- it is now
        # LABELLED instead of silently mis-declared, which is what A5 exists to do.
        # A subclass that made its own declaration keeps it; only the inherited default is
        # overridden here.
        if (type(self).truncation_semantics == EnvAdapter.truncation_semantics
                and self._folds_time_limit()):
            self.truncation_semantics = "done_includes_truncation"
        # Work order SP2 (d), OFF by default: GRID_H1_DENSE_JACOBIAN=1 sets the MJX model's
        # jacobian option to DENSE for an h1-* id (mujoco's AUTO picks SPARSE at nv >= 60).
        # Same physical model, other floating-point order.
        from .boot import _truthy
        if _truthy(os.environ.get("GRID_H1_DENSE_JACOBIAN"), False):
            self._set_dense_jacobian()

    def _set_dense_jacobian(self):
        """Replace the MJX model the h1 environment steps with (MJXMultiTaskEnv.mjx_model,
        read by its reset and step at trace time) by the same model with jacobian DENSE."""
        e, seen = self._env, 0
        while e is not None and seen < 8:
            m = getattr(e, "mjx_model", None)
            if m is not None and self.env_id.startswith("h1-"):
                from mujoco import mjx
                e.mjx_model = m.replace(opt=m.opt.replace(jacobian=mjx.JacobianType.DENSE))
                self._dense_jacobian = True
                return
            e, seen = getattr(e, "_env", None), seen + 1
        raise ValueError("GRID_H1_DENSE_JACOBIAN is set, but %r is not an h1-* environment "
                         "with an MJX model to change" % self.env_id)

    def _find_holder(self, attr):
        """The first object along the wrapper chain the bench built around the raw env whose
        own attribute `attr` is set (the playground environment holds its model as
        _mjx_model)."""
        e, seen = self._env, 0
        while e is not None and seen < 8:
            if attr in getattr(e, "__dict__", {}) or (
                    not attr.startswith("_") and getattr(e, attr, None) is not None):
                return e
            e, seen = getattr(e, "_env", None), seen + 1
        raise AttributeError("no %s along the environment's wrapper chain" % attr)

    def _folds_time_limit(self):
        """Walk the wrapper chain the bench may have built around the raw env."""
        e, seen = self._env, 0
        while e is not None and seen < 8:
            if type(e).__name__ in self._DONE_FOLDS_LIMIT:
                return True
            e, seen = getattr(e, "_env", None), seen + 1
        return False

    def specs(self):
        return (Spec((self._obs_dim,)), Spec((self._act_dim,), low=-1.0, high=1.0),
                int(self._ep_len), (-1.0, 1.0))

    def reset(self, rng):
        if self._warp is not None:
            return self._warp.reset(rng)
        return self._reset_native(rng)

    def step(self, state, action):
        if self._warp is not None:
            return self._warp.step(state, action)
        return self._step_native(state, action)

    def _reset_native(self, rng):
        st = self._env.reset(rng)
        return st, st.obs

    def _step_native(self, state, action):
        nxt = self._env.step(state, self._scale_action(action))
        return nxt, nxt.obs, nxt.reward, nxt.done, {}

    def describe(self):
        # NOT stamped with the truncation semantics, deliberately.  The engine already
        # records it as its own lane-manifest field and prints it in the I5 header, so a
        # copy here is a duplicate -- and it is not free: describe() is the `env` string in
        # every checkpoint, so appending to it made the shipped path textually different
        # between the two engine trees and G1a (rightly) red-lighted, with all 26 numeric
        # leaves bit-identical and only this string moving.  The gate was right; the extra
        # entity was wrong.
        return "playground:%s (obs=%d act=%d ep_len=%d)%s%s" % (
            self.env_id, self._obs_dim, self._act_dim, self._ep_len,
            " jacobian=dense" if getattr(self, "_dense_jacobian", False) else "",
            _physics_note(self))


# ======================================================================================
def _brax_observation_dim(env):
    """The observation width brax's `observation_size` reports, read without running anything.

    brax's PipelineEnv.observation_size RUNS a whole reset, one operation at a time, to read
    one number: on the relay RTX 4090 (ant, mjx backend) that was about 1,000 single-operation
    compiles and about 4 s of every start, persistent cache hot (work order SU1).  The same
    reset, with the same key (PRNGKey(0), made inside the trace), is traced here with
    jax.eval_shape, which executes nothing and so compiles nothing; a trace and an execution
    of a jax program have the same shapes, so the number is the same.  Like brax, an
    observation that is not one array has no single width: brax returns a tree of shapes,
    which int() refused here before as well."""
    obs = jax.eval_shape(lambda: env.unwrapped.reset(jax.random.PRNGKey(0)).obs)
    if not hasattr(obs, "shape"):
        raise TypeError("%s: the observation is not one array (%r); the brax family needs "
                        "a flat observation" % (type(env).__name__,
                                                jax.tree_util.tree_map(lambda x: x.shape, obs)))
    return int(obs.shape[-1])


# ======================================================================================
class BraxEnv(EnvAdapter):
    """brax.envs, taken bare (no AutoResetWrapper, no EpisodeWrapper).

    physics="warp" (or "auto" choosing it) needs backend="mjx": brax's mjx pipeline is
    replaced by one that steps a MuJoCo Warp model of the same MjModel, with brax's edits to
    the system carried over (envs_warp.install_brax_warp).

    Episode length is NOT a property of a bare brax env -- brax carries it in the wrapper
    the adapter refuses to use -- so it is an explicit constructor argument here.  That
    asymmetry with playground (which reads ep_len off the config) is exactly the kind of
    thing an env family is allowed to differ on, and the engine never notices: it only ever
    reads specs()[2]."""
    name = "brax"
    # same: brax pipelines are jax programs, batched by the engine's vmap.
    backing = "device"

    def __init__(self, env_id, backend="mjx", ep_len=1000, physics="mjx", warp_naconmax=None,
                 warp_njmax=None, warp_check_overflow=True, warp_n_worlds=None,
                 warp_nacon_per_world=None):
        from brax import envs as brax_envs
        self.env_id = env_id
        self.backend = backend
        self._env = brax_envs.get_environment(env_id, backend=backend)
        self._ep_len = int(ep_len)
        self._obs_dim = _brax_observation_dim(self._env)
        self._act_dim = int(self._env.action_size)
        self.physics, self.physics_reason, self._warp = "mjx", "physics='mjx' given", None
        if physics != "mjx":
            self.physics, self.physics_reason = envs_warp.explain_physics_backend(
                env_id, physics, nv=int(self._env.sys.mj_model.nv),
                warp_capable=(backend == "mjx"))
            note = ""
            if self.physics == "warp":
                pool = envs_warp.resolve_pool(env_id, warp_naconmax, warp_njmax, warp_n_worlds,
                                              warp_nacon_per_world)
                self.warp_receipt = envs_warp.install_brax_warp(self._env, pool)
                self._warp = envs_warp.WarpEnvWrapper(_Native(self), pool, warp_check_overflow,
                                                      sleep=self.warp_receipt["sleep"])
                note = " %s from %s; brax edits carried over: %s" % (
                    pool.describe(), pool.source, self.warp_receipt["copied"])
            print("[envs] brax:%s physics=%s (%s)%s"
                  % (env_id, self.physics, self.physics_reason, note))

    def specs(self):
        return (Spec((self._obs_dim,)), Spec((self._act_dim,), low=-1.0, high=1.0),
                self._ep_len, (-1.0, 1.0))

    def reset(self, rng):
        if self._warp is not None:
            return self._warp.reset(rng)
        return self._reset_native(rng)

    def step(self, state, action):
        if self._warp is not None:
            return self._warp.step(state, action)
        return self._step_native(state, action)

    def _reset_native(self, rng):
        st = self._env.reset(rng)
        return st, st.obs

    def _step_native(self, state, action):
        nxt = self._env.step(state, action)
        return nxt, nxt.obs, nxt.reward, nxt.done, {}

    def describe(self):
        return "brax:%s backend=%s (obs=%d act=%d ep_len=%d)%s" % (
            self.env_id, self.backend, self._obs_dim, self._act_dim, self._ep_len,
            _physics_note(self))


# ======================================================================================
def register(overwrite=False):
    """Register both families.  A family whose dependency is missing on this box is
    reported, not raised: a machine without brax must still be able to run playground.
    The playground family includes the dog tasks of PlaygroundEnv.DOG_TASKS (DogStand,
    DogWalk, DogRun); they need dm_control's dog model, found as envs_dog.suite_dir()
    says, and a missing model is raised when one is built, with how to get it.  It also
    includes the humanoid ids of PlaygroundEnv.HUMANOID_TASKS (<native id>ViaMakeEnv), for
    make_env only; see envs_humanoid."""
    from .registry import register_env
    problems = {}
    try:
        TB = _try_import_train_bench()
        if TB is None:
            import importlib.util
            if importlib.util.find_spec("mujoco_playground") is None:
                raise ModuleNotFoundError("No module named 'mujoco_playground'",
                                          name="mujoco_playground")
        register_env("playground", PlaygroundEnv, overwrite=overwrite)
    except Exception as e:  # pragma: no cover
        problems["playground"] = repr(e)[:200]
    try:
        from brax import envs as _be  # noqa: F401
        register_env("brax", BraxEnv, overwrite=overwrite)
    except Exception as e:  # pragma: no cover
        problems["brax"] = repr(e)[:200]
    return problems
