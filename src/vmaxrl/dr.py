"""vmaxrl.dr -- per-environment dynamic physics domain randomization (DR) and read-only
segment-boundary rollout probes.

WHAT THIS MODULE PROVIDES (and what stays outside it)
  1. DRDim / DRSpec: declare a fixed-width d-dimensional parameter vector xi (physical, dummy,
     or custom dims) and its per-lane distribution slots (SlotSpec, zero XLA recompile across
     segment boundaries).  Both "beta" (dr_alpha, dr_beta, dr_scale centered at nominal) and
     "uniform_box" (dr_lo, dr_hi) samplers consume a FIXED number of RNG draws regardless of
     slot values so common random numbers (CRN) and lane RNG isomorphism hold bit for bit.
  2. DRState / DynamicDREnv / make_playground_dr_env: an EnvAdapter that carries each
     environment's sampled parameter vector xi (and optional custom per-env state `extra`, e.g.
     a finite-difference observation history buffer) as top-level batched PyTree leaves.
     Wrapping DynamicDREnv inside WarpEnvWrapper(raw_dr, pool) strips MuJoCo Warp's
     DATA_NON_VMAP leaves while keeping xi and extra batched, so session.Grid's autoreset
     refreshes xi and clears history on episode reset with zero changes to Grid or engine.
  3. extract_xi / build_branch_rollout / build_anchor_collector: once-jitted, read-only,
     side-effect-free device kernels for segment-boundary diagnostics and unbiased evaluation:
       - build_branch_rollout branches H steps from device-resident anchor states with a traced
         int32 dim_idx (< 0 skips override for exact self-control; safe against negative
         indexing), sharing a single XLA compilation across all d dimensions;
       - build_anchor_collector rolls out fresh episodes under arbitrary DR slots (e.g. wide
         Uniform[low, high] even while training lanes use a narrow Beta), optionally dropping
         heavy simulator states (keep_states=False) for fast unbiased evaluation.
     Both enforce chunk_size <= WarpPool capacity at build time and never touch training RNG.

Research-specific estimators (Act-VoI, stratified coordinate probes, nested OOF posteriors,
ADR/DORAEMON update rules, homotopy schedulers) live outside this package and call these
primitives.

Import inertness: `import vmaxrl.dr` imports neither jax, mujoco nor warp.
"""
from dataclasses import dataclass
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .api import EnvAdapter, Spec
from .slots import SlotSpec


# ======================================================================================
# 1. Parameter space & zero-recompile distribution slots (pure Python / NumPy at import)
# ======================================================================================
DIM_KINDS = ("physical", "dummy", "custom")
SAMPLERS = ("beta", "uniform_box")


@dataclass(frozen=True)
class DRDim:
    """One scalar randomized dimension in the per-environment parameter vector xi."""
    name: str
    low: float
    high: float
    nominal: float
    kind: str = "physical"
    doc: str = ""

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("DRDim.name must be a non-empty string, got %r" % (self.name,))
        if self.kind not in DIM_KINDS:
            raise ValueError("DRDim %r: kind must be one of %s, got %r"
                             % (self.name, DIM_KINDS, self.kind))
        lo, hi, nom = float(self.low), float(self.high), float(self.nominal)
        if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(nom)):
            raise ValueError("DRDim %r: low, high and nominal must be finite" % (self.name,))
        if hi < lo:
            raise ValueError("DRDim %r: high (%g) < low (%g)" % (self.name, hi, lo))
        if not (lo <= nom <= hi):
            raise ValueError("DRDim %r: nominal (%g) must lie in [%g, %g]"
                             % (self.name, nom, lo, hi))


class DRSpec:
    """Ordered tuple of d randomized dimensions with host-side SlotSpec generation and
    fixed-RNG-consumption device sampling."""

    def __init__(self, dims: Sequence[DRDim], sampler: str = "beta"):
        self.dims = tuple(dims)
        if not self.dims:
            raise ValueError("DRSpec requires at least one DRDim")
        names = [d.name for d in self.dims]
        if len(set(names)) != len(names):
            raise ValueError("DRSpec has duplicate dimension names: %r" % (names,))
        if sampler not in SAMPLERS:
            raise ValueError("DRSpec sampler must be one of %s, got %r" % (SAMPLERS, sampler))
        self.sampler = sampler
        self._low = np.asarray([float(d.low) for d in self.dims], dtype=np.float32)
        self._high = np.asarray([float(d.high) for d in self.dims], dtype=np.float32)
        self._nominal = np.asarray([float(d.nominal) for d in self.dims], dtype=np.float32)

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(d.name for d in self.dims)

    @property
    def low(self) -> np.ndarray:
        return self._low.copy()

    @property
    def high(self) -> np.ndarray:
        return self._high.copy()

    @property
    def nominal(self) -> np.ndarray:
        return self._nominal.copy()

    def indices_of(self, kind: str) -> Tuple[int, ...]:
        if kind not in DIM_KINDS:
            raise ValueError("unknown kind %r (expected one of %s)" % (kind, DIM_KINDS))
        return tuple(i for i, d in enumerate(self.dims) if d.kind == kind)

    def slot_schema(self) -> Dict[str, SlotSpec]:
        """Per-lane distribution slots accepted by session.Grid without recompiling."""
        d = self.ndim
        if self.sampler == "uniform_box":
            lo_min = float(np.min(self._low))
            hi_max = float(np.max(self._high))
            return {
                "dr_lo": SlotSpec("dr_lo", "float32", (d,), self._nominal.copy(),
                                  "per-dim uniform lower bound", low=lo_min, high=hi_max),
                "dr_hi": SlotSpec("dr_hi", "float32", (d,), self._nominal.copy(),
                                  "per-dim uniform upper bound", low=lo_min, high=hi_max),
            }
        return {
            "dr_alpha": SlotSpec("dr_alpha", "float32", (d,), np.ones((d,), np.float32),
                                 "Beta distribution alpha per dim", low=1e-3),
            "dr_beta": SlotSpec("dr_beta", "float32", (d,), np.ones((d,), np.float32),
                                "Beta distribution beta per dim", low=1e-3),
            "dr_scale": SlotSpec("dr_scale", "float32", (d,), np.zeros((d,), np.float32),
                                 "0 pins at nominal; 1 spans [low, high] around nominal",
                                 low=0.0, high=1.0),
        }

    def reference_slots(self) -> Dict[str, np.ndarray]:
        """Slots that pin every dimension strictly at nominal."""
        return {k: s.check(s.reference) for k, s in self.slot_schema().items()}

    def uniform_full_slots(self) -> Dict[str, np.ndarray]:
        """Slots that sample Uniform[low, high] independently on every dimension."""
        d = self.ndim
        if self.sampler == "uniform_box":
            return {"dr_lo": self._low.copy(), "dr_hi": self._high.copy()}
        return {
            "dr_alpha": np.ones((d,), np.float32),
            "dr_beta": np.ones((d,), np.float32),
            "dr_scale": np.ones((d,), np.float32),
        }

    def sample_xi(self, rng, slots):
        """Pure JAX device sampler -> xi (d,) float32.

        Always executes the same random draw regardless of slot values (no conditional skip),
        preserving common random numbers and lane RNG isomorphism across all distributions."""
        import jax
        import jax.numpy as jnp

        lo = jnp.asarray(self._low, dtype=jnp.float32)
        hi = jnp.asarray(self._high, dtype=jnp.float32)
        nom = jnp.asarray(self._nominal, dtype=jnp.float32)
        if self.sampler == "uniform_box":
            s_lo = jnp.clip(jnp.asarray(slots["dr_lo"], dtype=jnp.float32), lo, hi)
            s_hi = jnp.clip(jnp.asarray(slots["dr_hi"], dtype=jnp.float32), s_lo, hi)
            u = jax.random.uniform(rng, (self.ndim,), dtype=jnp.float32)
            return s_lo + (s_hi - s_lo) * u
        alpha = jnp.asarray(slots["dr_alpha"], dtype=jnp.float32)
        beta = jnp.asarray(slots["dr_beta"], dtype=jnp.float32)
        scale = jnp.asarray(slots["dr_scale"], dtype=jnp.float32)
        u = jax.random.beta(rng, alpha, beta, shape=(self.ndim,), dtype=jnp.float32)
        raw = lo + (hi - lo) * u
        return jnp.clip(nom + scale * (raw - nom), lo, hi)


# ======================================================================================
# 2. Per-environment dynamic DR adapter (composable inside WarpEnvWrapper)
# ======================================================================================
class DRState(NamedTuple):
    """Batched state carried by DynamicDREnv.

    inner   underlying environment state (if Warp Data, outer WarpEnvWrapper strips its
            DATA_NON_VMAP leaves while keeping xi and extra as batched leaves)
    xi      (d,) float32 per-environment parameter vector
    extra   optional per-environment auxiliary state (default () = zero leaves; e.g. a
            finite-difference history buffer that auto-clears on episode reset)
    """
    inner: Any
    xi: Any
    extra: Any = ()


class DynamicDREnv(EnvAdapter):
    """EnvAdapter that samples per-environment parameters xi at reset_s and injects them
    into every step_s without recompiling.

    Underlying callbacks (pure JAX):
      reset_with_xi(rng, xi) -> (inner_state, obs)
      step_with_xi(inner_state, action, xi) -> (inner_state, obs, reward, done, info)

    Optional hooks (pure JAX, algorithm-agnostic):
      reset_hook(inner_state, obs, rng, xi, slots) -> (obs, extra)
      step_hook(inner_state, extra, action, obs, rew, done, info, xi)
        -> (extra, obs, rew, done, info)
    """
    name = "dynamic_dr"
    backing = "device"

    def __init__(
        self,
        dr_spec: DRSpec,
        reset_with_xi: Callable,
        step_with_xi: Callable,
        *,
        obs_dim: Optional[int] = None,
        act_dim: int,
        ep_len: int,
        action_bounds: Tuple[float, float] = (-1.0, 1.0),
        actor_obs_dim: Optional[int] = None,
        reset_hook: Optional[Callable] = None,
        step_hook: Optional[Callable] = None,
        extra_slots: Optional[Dict[str, SlotSpec]] = None,
        truncation_semantics: str = "termination_only",
        description: Optional[str] = None,
    ):
        self.dr_spec = dr_spec
        self._reset_with_xi = reset_with_xi
        self._step_with_xi = step_with_xi
        self._reset_hook = reset_hook
        self._step_hook = step_hook
        self._act_dim = int(act_dim)
        self._ep_len = int(ep_len)
        self._action_bounds = (float(action_bounds[0]), float(action_bounds[1]))
        self._description = description or ("dynamic_dr(d=%d, sampler=%s)" % (dr_spec.ndim, dr_spec.sampler))
        if truncation_semantics not in ("termination_only", "reports_truncated", "done_includes_truncation"):
            raise ValueError("invalid truncation_semantics: %r" % (truncation_semantics,))
        self.truncation_semantics = truncation_semantics

        schema = dr_spec.slot_schema()
        if extra_slots:
            overlap = set(schema).intersection(extra_slots)
            if overlap:
                raise ValueError("extra_slots collides with DR slots: %s" % sorted(overlap))
            schema.update(extra_slots)
        self._slot_schema = schema

        if obs_dim is None:
            import jax
            import jax.numpy as jnp
            ref = {k: jnp.asarray(s.check(s.reference)) for k, s in self._slot_schema.items()}
            _, sample_obs = jax.eval_shape(lambda: self.reset_s(jax.random.PRNGKey(0), ref))
            if not hasattr(sample_obs, "shape") or len(sample_obs.shape) != 1:
                raise ValueError("DynamicDREnv expects a 1D flat obs array, got %r" % (sample_obs,))
            obs_dim = int(sample_obs.shape[0])
        self._obs_dim = int(obs_dim)
        self.actor_obs_dim = self._obs_dim if actor_obs_dim is None else int(actor_obs_dim)
        if not (1 <= self.actor_obs_dim <= self._obs_dim):
            raise ValueError("actor_obs_dim (%d) must lie in [1, obs_dim=%d]"
                             % (self.actor_obs_dim, self._obs_dim))

    def specs(self):
        lo, hi = self._action_bounds
        return (Spec((self._obs_dim,)), Spec((self._act_dim,), low=lo, high=hi),
                self._ep_len, self._action_bounds)

    def describe(self) -> str:
        return self._description

    def slot_schema(self) -> Dict[str, SlotSpec]:
        return dict(self._slot_schema)

    def reset_s(self, rng, slots):
        import jax
        k_xi, k_env, k_hook = jax.random.split(rng, 3)
        xi = self.dr_spec.sample_xi(k_xi, slots)
        inner, obs = self._reset_with_xi(k_env, xi)
        if self._reset_hook is not None:
            obs, extra = self._reset_hook(inner, obs, k_hook, xi, slots)
        else:
            extra = ()
        return DRState(inner=inner, xi=xi, extra=extra), obs

    def step_s(self, state: DRState, action, slots):
        return self.step_with_xi_state(state, action)

    def step_with_xi_state(self, state: DRState, action):
        """Step one DRState using its embedded `state.xi` (shared by training and probes)."""
        nxt_inner, obs, rew, done, info = self._step_with_xi(state.inner, action, state.xi)
        extra = state.extra
        if self._step_hook is not None:
            extra, obs, rew, done, info = self._step_hook(
                nxt_inner, extra, action, obs, rew, done, info, state.xi)
        return DRState(inner=nxt_inner, xi=state.xi, extra=extra), obs, rew, done, info

    def reset(self, rng):
        import jax.numpy as jnp
        ref = {k: jnp.asarray(s.check(s.reference)) for k, s in self._slot_schema.items()}
        return self.reset_s(rng, ref)

    def step(self, state: DRState, action):
        return self.step_with_xi_state(state, action)


def make_playground_dr_env(
    env_id: str,
    dr_spec: DRSpec,
    apply_model_fn: Callable,
    *,
    physics: str = "auto",
    n_worlds: Optional[int] = None,
    warp_naconmax: Optional[int] = None,
    warp_njmax: Optional[int] = None,
    warp_nacon_per_world: Optional[int] = None,
    warp_check_overflow: Any = True,
    obs_layout: str = "asymmetric",
    expose_xi_indices: Optional[Sequence[int]] = None,
    reset_hook: Optional[Callable] = None,
    step_hook: Optional[Callable] = None,
    actor_obs_dim: Optional[int] = None,
    extra_slots: Optional[Dict[str, SlotSpec]] = None,
    truncation_semantics: str = "termination_only",
):
    """Build a DynamicDREnv (automatically wrapped in WarpEnvWrapper when physics selects Warp)
    over a native mujoco_playground task, without modifying upstream playground sources.

    obs_layout:
      "flat"       expects flat obs from the raw task (or obs["state"] when dict).
      "asymmetric" concatenates [state, privileged_state, xi[expose_xi_indices]] identically in
                   BOTH reset_with_xi and step_with_xi, and sets env.actor_obs_dim so
                   SACAdapter(actor_obs_dim=env.actor_obs_dim) keeps the actor strictly
                   proprioceptive while the critic sees full privileged_state + exposed xi.
    """
    import jax
    import jax.numpy as jnp
    from mujoco_playground import registry as pg_registry
    from mujoco_playground._src import mjx_env
    from . import envs_warp

    if obs_layout not in ("flat", "asymmetric"):
        raise ValueError("obs_layout must be 'flat' or 'asymmetric', got %r" % (obs_layout,))

    chosen, _ = envs_warp.explain_physics_backend(env_id, physics, nv=envs_warp.NV.get(env_id),
                                                  warp_capable=True)
    pool = None
    if chosen == "warp":
        pool = envs_warp.resolve_pool(env_id, warp_naconmax, warp_njmax, n_worlds,
                                      warp_nacon_per_world)

    with envs_warp.playground_config(env_id, "warp" if pool is not None else "jax", pool):
        cfg = pg_registry.get_default_config(env_id)
        raw = pg_registry.load(env_id, config=cfg)

    if pool is not None:
        raw._mjx_model = envs_warp.quiet_model(raw._mjx_model)
    base_model = raw._mjx_model
    ep_len = int(cfg.episode_length)
    act_dim = int(raw.action_size)

    # Determine whether the native playground task takes [-1, 1] directly or needs ctrlrange rescale.
    # The seven locomotion humanoids in envs_humanoid.TASKS take [-1, 1] natively (default_pose + a*scale).
    from . import envs_humanoid
    native_pm1_ids = {v[0] for v in envs_humanoid.TASKS.values()}
    lo = np.asarray(raw.mj_model.actuator_ctrlrange[:, 0])
    hi = np.asarray(raw.mj_model.actuator_ctrlrange[:, 1])
    if env_id in native_pm1_ids or (bool(np.allclose(lo, -1.0) and np.allclose(hi, 1.0))):
        scale_action = lambda a: a
    else:
        lo_j, hi_j = jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32)
        scale_action = lambda a: lo_j + (a + 1.0) * 0.5 * (hi_j - lo_j)

    exp_idx = None
    if expose_xi_indices is not None:
        exp_idx = jnp.asarray(tuple(int(i) for i in expose_xi_indices), dtype=jnp.int32)
    elif obs_layout == "asymmetric":
        exp_idx = jnp.arange(dr_spec.ndim, dtype=jnp.int32)

    is_dict_obs = isinstance(raw.observation_size, dict)
    if is_dict_obs:
        s_sz = raw.observation_size["state"]
        base_actor_dim = int(s_sz[0]) if isinstance(s_sz, (tuple, list)) else int(s_sz)
    else:
        base_actor_dim = int(raw.observation_size)

    def _pack_obs(obs, xi):
        if is_dict_obs:
            st_vec = jnp.asarray(obs["state"], dtype=jnp.float32).reshape(-1)
            if obs_layout == "flat":
                return st_vec
            pr_vec = jnp.asarray(obs["privileged_state"], dtype=jnp.float32).reshape(-1)
            parts = [st_vec, pr_vec]
            if exp_idx is not None and exp_idx.size > 0:
                parts.append(jnp.asarray(xi, dtype=jnp.float32)[exp_idx])
            return jnp.concatenate(parts, axis=-1)
        flat = jnp.asarray(obs, dtype=jnp.float32).reshape(-1)
        if obs_layout == "asymmetric" and exp_idx is not None and exp_idx.size > 0:
            return jnp.concatenate([flat, jnp.asarray(xi, dtype=jnp.float32)[exp_idx]], axis=-1)
        return flat

    # Temporarily rebinding raw._mjx_model inside trace works cleanly under jax.vmap/jax.jit
    # because JAX traces raw.reset / raw.step symbolically against the traced per-world model_w.
    def _reset_with_xi(rng, xi):
        model_w = apply_model_fn(base_model, xi)
        old = raw._mjx_model
        raw._mjx_model = model_w
        try:
            st = raw.reset(rng)
        finally:
            raw._mjx_model = old
        return st, _pack_obs(st.obs, xi)

    def _step_with_xi(inner_state, action, xi):
        model_w = apply_model_fn(base_model, xi)
        old = raw._mjx_model
        raw._mjx_model = model_w
        try:
            nxt = raw.step(inner_state, scale_action(action))
        finally:
            raw._mjx_model = old
        return nxt, _pack_obs(nxt.obs, xi), nxt.reward, nxt.done, {}

    inferred_actor_dim = actor_obs_dim
    if inferred_actor_dim is None:
        inferred_actor_dim = base_actor_dim if (obs_layout == "asymmetric" and reset_hook is None) else None

    dr_env = DynamicDREnv(
        dr_spec=dr_spec,
        reset_with_xi=_reset_with_xi,
        step_with_xi=_step_with_xi,
        act_dim=act_dim,
        ep_len=ep_len,
        actor_obs_dim=inferred_actor_dim,
        reset_hook=reset_hook,
        step_hook=step_hook,
        extra_slots=extra_slots,
        truncation_semantics=truncation_semantics,
        description="playground_dr:%s(d=%d, physics=%s, layout=%s)" % (env_id, dr_spec.ndim, chosen, obs_layout),
    )
    if pool is not None:
        wrapped = envs_warp.WarpEnvWrapper(dr_env, pool, check_overflow=warp_check_overflow,
                                           sleep=envs_warp.sleep_enabled(raw.mj_model))
        wrapped.actor_obs_dim = dr_env.actor_obs_dim
        wrapped.dr_spec = dr_spec
        return wrapped
    return dr_env


# ======================================================================================
# 3. Read-only segment-boundary probes & unbiased anchor collector
# ======================================================================================
def _unwrap_dr(env):
    """-> (dr_env, warp_wrapper_or_None)."""
    from . import envs_warp
    if isinstance(env, envs_warp.WarpEnvWrapper):
        if not isinstance(env.base, DynamicDREnv):
            raise TypeError("WarpEnvWrapper.base must be a DynamicDREnv, got %r" % (type(env.base),))
        return env.base, env
    if isinstance(env, DynamicDREnv):
        return env, None
    raise TypeError("expected DynamicDREnv or WarpEnvWrapper(DynamicDREnv), got %r" % (type(env),))


def _check_chunk_capacity(warp, chunk_size: int, max_worlds: Optional[int]):
    chunk = int(chunk_size)
    if chunk < 1:
        raise ValueError("chunk_size must be >= 1, got %d" % chunk)
    if warp is None:
        return chunk
    cap = warp.pool.n_worlds if max_worlds is None else int(max_worlds)
    if cap is None:
        raise ValueError(
            "WarpEnvWrapper pool %r has n_worlds=None (naconmax was given directly); pass "
            "max_worlds=<safe concurrent world count> to guard the Warp contact pool"
            % (warp.pool.describe(),))
    if chunk > int(cap):
        raise ValueError(
            "chunk_size=%d exceeds Warp pool capacity (%d worlds, %s); reduce chunk_size "
            "or raise the pool to avoid contact overflow" % (chunk, int(cap), warp.pool.describe()))
    return chunk


def _xi_kept_index(warp) -> int:
    """Index in WarpEnvWrapper.kept tuple corresponding to DRState.xi."""
    hits = [j for j, i in enumerate(warp.kept) if warp.names[i] == ".xi"]
    if len(hits) != 1:
        raise RuntimeError("expected exactly one '.xi' leaf in WarpEnvWrapper.kept, found %s" % hits)
    return hits[0]


def extract_xi(env, env_states):
    """Extract the per-environment parameter array xi from GridState.core['env'] (or a
    single-lane slice) with zero host transfer.  Works on both DynamicDREnv and
    WarpEnvWrapper(DynamicDREnv)."""
    _, warp = _unwrap_dr(env)
    if warp is None:
        return env_states.xi
    return env_states[_xi_kept_index(warp)]


def _replace_xi_in_state(env, env_state, new_xi):
    """Return env_state with its embedded xi leaf replaced by new_xi (single-world PyTree)."""
    _, warp = _unwrap_dr(env)
    if warp is None:
        return env_state._replace(xi=new_xi)
    idx = _xi_kept_index(warp)
    return tuple(new_xi if j == idx else x for j, x in enumerate(env_state))


def build_branch_rollout(
    env,
    policy_fn: Callable,
    horizon: int,
    *,
    hold_steps: int = 1,
    chunk_size: int = 1024,
    action_clip: Tuple[float, float] = (-1.0, 1.0),
    max_worlds: Optional[int] = None,
):
    """Build a once-jitted, read-only, side-effect-free device branch rollout kernel.

    Returns:
      run_chunk(policy_params, states_dev, obs_dev, xi_dev, anchor_idx, dim_idx, val_vec, delta_chunk)
        -> {"reward":   (chunk_size, horizon) float32,
            "done":     (chunk_size, horizon) bool,
            "overflow": (chunk_size,) bool}

    Invariants:
      * `dim_idx` is a TRACED int32 scalar (< 0 skips override: exact self-control), so all d
        dimensions + self-control share ONE XLA compilation; guarded against negative indexing.
      * `states_dev`, `obs_dev`, `xi_dev` stay device-resident; gathered inside JIT by `anchor_idx`.
      * Never reads or mutates training RNG or replay buffers.
      * Checks `chunk_size <= WarpPool.n_worlds` at build time when wrapped in WarpEnvWrapper.
    """
    import jax
    import jax.numpy as jnp
    from . import envs_warp

    dr_env, warp = _unwrap_dr(env)
    chunk = _check_chunk_capacity(warp, chunk_size, max_worlds)
    H = int(horizon)
    hold = int(hold_steps)
    if H < 1:
        raise ValueError("horizon must be >= 1, got %d" % H)
    if hold < 0:
        raise ValueError("hold_steps must be >= 0, got %d" % hold)
    a_lo, a_hi = float(action_clip[0]), float(action_clip[1])
    bad_mask = jnp.int32(~envs_warp.OVERFLOW_IGNORE)

    def _step_one_world(st, act):
        if warp is not None:
            nxt, obs, rew, done, _ = warp.step(st, act)
            ov = (jnp.bitwise_and(nxt[warp._ovf], bad_mask) != 0)
        else:
            nxt, obs, rew, done, _ = dr_env.step_with_xi_state(st, act)
            ov = jnp.bool_(False)
        d = (done > 0.5) if done.dtype != jnp.bool_ else done
        return nxt, obs, jnp.asarray(rew, jnp.float32), d, ov

    @jax.jit
    def run_chunk(policy_params, states_dev, obs_dev, xi_dev, anchor_idx, dim_idx, val_vec, delta_chunk):
        idx = jnp.asarray(anchor_idx, dtype=jnp.int32)
        d_idx = jnp.asarray(dim_idx, dtype=jnp.int32)
        vals = jnp.asarray(val_vec, dtype=xi_dev.dtype)
        deltas = jnp.asarray(delta_chunk, dtype=jnp.float32)

        st0 = jax.tree.map(lambda x: x[idx], states_dev)
        o0 = obs_dev[idx]
        xi_base = xi_dev[idx]
        # Guard against JAX negative indexing when dim_idx < 0 (self-control mode).
        safe_idx = jnp.maximum(d_idx, jnp.int32(0))
        xi_over = xi_base.at[:, safe_idx].set(vals)
        xi_use = jnp.where(d_idx >= 0, xi_over, xi_base)
        st0 = jax.vmap(lambda s, x: _replace_xi_in_state(env, s, x))(st0, xi_use)

        def scan_step(carry, t):
            st, obs, ov_acc = carry
            base_act = jax.vmap(lambda o: policy_fn(policy_params, o))(obs)
            act = jnp.where(t < hold, jnp.clip(base_act + deltas, a_lo, a_hi), base_act)
            nxt, nobs, rew, done, ov = jax.vmap(_step_one_world)(st, act)
            return (nxt, nobs, ov_acc | ov), (rew, done)

        (_, _, ov_any), (rews, dones) = jax.lax.scan(
            scan_step, (st0, o0, jnp.zeros((chunk,), jnp.bool_)), jnp.arange(H, dtype=jnp.int32))
        # Transpose from (H, chunk) -> (chunk, H)
        return {
            "reward": jnp.swapaxes(rews, 0, 1),
            "done": jnp.swapaxes(dones, 0, 1),
            "overflow": ov_any,
        }

    run_chunk.chunk_size = chunk
    run_chunk.horizon = H
    return run_chunk


def build_anchor_collector(
    env,
    policy_fn: Callable,
    anchor_steps: Sequence[int],
    *,
    chunk_size: int = 1024,
    keep_states: bool = True,
    max_worlds: Optional[int] = None,
):
    """Build a once-jitted, read-only anchor / unbiased evaluation collector under arbitrary DR slots.

    Rolls out `chunk_size` independent episodes from t = 0 through `max(anchor_steps)` (no
    autoreset; returns are masked after first `done` or NaN/overflow) using fresh keys split
    from caller-supplied `rng` (never touching training RNG).

    Returns:
      collect(policy_params, rng, slots) -> {
        "obs":            (chunk_size, len(anchor_steps), obs_dim) float32,
        "xi":             (chunk_size, d) float32,
        "episode_return": (chunk_size,) float32,
        "episode_len":    (chunk_size,) int32,
        "overflow":       (chunk_size,) bool,
        "states":         optional PyTree with leading shape (chunk_size, len(anchor_steps), ...)
                          present only when keep_states=True,
      }
    """
    import jax
    import jax.numpy as jnp
    from . import envs_warp

    dr_env, warp = _unwrap_dr(env)
    chunk = _check_chunk_capacity(warp, chunk_size, max_worlds)
    steps_sorted = tuple(sorted(set(int(t) for t in anchor_steps)))
    if not steps_sorted or steps_sorted[0] < 0:
        raise ValueError("anchor_steps must be non-empty non-negative ints, got %r" % (anchor_steps,))
    max_t = steps_sorted[-1]
    n_anc = len(steps_sorted)
    step_to_pos = {t: i for i, t in enumerate(steps_sorted)}
    bad_mask = jnp.int32(~envs_warp.OVERFLOW_IGNORE)

    def _reset_one(k, sl):
        return warp.reset_s(k, sl) if warp is not None else dr_env.reset_s(k, sl)

    def _step_one(st, act, sl):
        if warp is not None:
            nxt, obs, rew, done, _ = warp.step_s(st, act, sl)
            ov = (jnp.bitwise_and(nxt[warp._ovf], bad_mask) != 0)
        else:
            nxt, obs, rew, done, _ = dr_env.step_s(st, act, sl)
            ov = jnp.bool_(False)
        d = (done > 0.5) if done.dtype != jnp.bool_ else done
        return nxt, obs, jnp.asarray(rew, jnp.float32), d, ov

    # Map each step t in 0..max_t to its slot index in [0, n_anc-1] or -1
    step_idx_arr = jnp.asarray([step_to_pos.get(t, -1) for t in range(max_t + 1)], dtype=jnp.int32)

    @jax.jit
    def collect(policy_params, rng, slots):
        keys = jax.random.split(rng, chunk)
        st0, o0 = jax.vmap(_reset_one, in_axes=(0, None))(keys, slots)
        xi0 = extract_xi(env, st0)

        obs_buf = jnp.zeros((n_anc, chunk, o0.shape[-1]), dtype=jnp.float32)
        st_buf = (jax.tree.map(lambda x: jnp.zeros((n_anc,) + x.shape, x.dtype), st0)
                  if keep_states else None)

        # Record t = 0 if requested
        if 0 in step_to_pos:
            p0 = step_to_pos[0]
            obs_buf = obs_buf.at[p0].set(o0)
            if keep_states:
                st_buf = jax.tree.map(lambda buf, x: buf.at[p0].set(x), st_buf, st0)

        if max_t == 0:
            out = {
                "obs": jnp.swapaxes(obs_buf, 0, 1),
                "xi": xi0,
                "episode_return": jnp.zeros((chunk,), jnp.float32),
                "episode_len": jnp.zeros((chunk,), jnp.int32),
                "overflow": jnp.zeros((chunk,), jnp.bool_),
            }
            if keep_states:
                out["states"] = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), st_buf)
            return out

        def body(carry, t1):
            # t1 runs from 1 .. max_t (step index AFTER applying action at t1 - 1)
            st, obs, alive, ep_ret, ep_len, ov_acc, obuf, sbuf = carry
            act = jax.vmap(lambda o: policy_fn(policy_params, o))(obs)
            nxt, nobs, rew, done, ov = jax.vmap(_step_one, in_axes=(0, 0, None))(st, act, slots)
            nan_row = jnp.isnan(rew) | jnp.any(jnp.isnan(nobs), axis=-1) | ov
            rew_c = jnp.where(nan_row, 0.0, rew)
            ep_ret = ep_ret + jnp.where(alive, rew_c, 0.0)
            ep_len = ep_len + alive.astype(jnp.int32)
            alive = alive & (~(done | nan_row))
            ov_acc = ov_acc | ov

            slot_pos = step_idx_arr[t1]
            record = slot_pos >= 0
            safe_pos = jnp.maximum(slot_pos, jnp.int32(0))
            obuf = jax.lax.cond(
                record,
                lambda b: b.at[safe_pos].set(nobs),
                lambda b: b,
                obuf,
            )
            if keep_states:
                sbuf = jax.lax.cond(
                    record,
                    lambda b: jax.tree.map(lambda arr, x: arr.at[safe_pos].set(x), b, nxt),
                    lambda b: b,
                    sbuf,
                )
            return (nxt, nobs, alive, ep_ret, ep_len, ov_acc, obuf, sbuf), None

        init = (st0, o0, jnp.ones((chunk,), jnp.bool_), jnp.zeros((chunk,), jnp.float32),
                jnp.zeros((chunk,), jnp.int32), jnp.zeros((chunk,), jnp.bool_), obs_buf, st_buf)
        (_, _, _, ep_ret, ep_len, ov_any, obs_buf, st_buf), _ = jax.lax.scan(
            body, init, jnp.arange(1, max_t + 1, dtype=jnp.int32))

        out = {
            "obs": jnp.swapaxes(obs_buf, 0, 1),
            "xi": xi0,
            "episode_return": ep_ret,
            "episode_len": ep_len,
            "overflow": ov_any,
        }
        if keep_states:
            out["states"] = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), st_buf)
        return out

    collect.chunk_size = chunk
    collect.anchor_steps = steps_sorted
    return collect
