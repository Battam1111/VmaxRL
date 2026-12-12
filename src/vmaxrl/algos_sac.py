"""vmaxrl.algos_sac -- the SAC mathematics behind the shipped `sac` family.

WHAT THIS IS.  Soft Actor-Critic (Haarnoja et al. 2018): a tanh-squashed Gaussian actor, a
double critic with a Polyak-averaged target, and a learned temperature (auto-alpha) tuned
toward a target entropy.  `algos.py`'s SACAdapter reaches every loss, optimizer and rng
split in this file through make_algo's spec dict; the adapter adds no mathematics.

WHERE IT CAME FROM.  This is the SAC path of the project's own reference implementation,
`bench_algos.py` (md5 96c595a4f2946e1dbb2636c79b2c8e68), which this project wrote and holds
privately.  It was moved into the library on 2026-10-05 WITH ITS OPERATION ORDER UNCHANGED.
Exactly three kinds of edit were made, and no other:
  * the other algorithms' branches were deleted at the Python level; the SAC branch that
    remains is the reference's own code;
  * definitions SAC never reaches were deleted;
  * comments and docstrings were rewritten.
Everything that is traced into a program -- function bodies, classes and their names,
explicit names, the order of operations, the order of rng splits, the constants computed at
import -- is the reference's, character for character.  Do not "improve" any of it here:
the published numbers for `sac` were measured on that program, and they carry over only
because this file compiles to the same one.  (One addition since, work order SP2: the
switched-off speed option presample / update_presampled at the end of make_algo.  It is
not reached unless GRID_PRESAMPLE is set, so the default program is still the reference's.
Since SP2's ruling ANSWER_2 (2026-10-08) update() and update_presampled() run one shared
step body, _update_with_draws; update() hands it the reference's draws in the reference's
order, and the default program's lowered text is unchanged,
tests/test_existing_programs_unchanged.py and tests/test_sac_bit_identity.py.)

ONE ADDITION SINCE (work order B1, 2026-10-06): the static hp `compute_dtype`.  "float32" makes
make_algo build the reference's networks, and every program above is the same one
(tests/test_existing_programs_unchanged.py, tests/test_compute_dtype.py); "bfloat16" takes a
separate branch in SACActor and DoubleCritic (same layers in the same order, so the same
parameter tree) whose matrix products run in bfloat16 with float32 accumulation.  That mode
changes the numbers and is not the reference's program.

SAC'S DEFAULT IS "bfloat16" (work order BD1, 2026-10-10; Captain's decision of 2026-10-07, sac
only, every other family keeps "float32"): DEFAULT_COMPUTE_DTYPE below, the one place the
default is written.  An unset hp therefore runs the bfloat16 mode; the reference's program is
reached by setting compute_dtype "float32" explicitly, and every comparison with the reference
(gate S: tests/test_sac_bit_identity.py, tests/test_sac_lane_isolation.py) does exactly that,
at matrix-product precision "highest" off CPU.  Numbers measured for sac before BD1 are the
float32 program's.  Gate III for the bfloat16 mode: work orders B1 (brax ant) and B2
(halfcheetah, h1-walk), named in docs/CONTRACT.md section 3; their records are internal.

THREE MORE OPT-IN ADDITIONS (work order IA1, 2026-10-07): the static hps `init_alpha`,
`log_std_max` and `freeze_alpha`.  `init_alpha` (default 1.0) is the temperature's starting
value; the learned log-temperature starts at log(init_alpha), and log(1.0) is the reference's
0.0.  `log_std_max` (default 2.0, the reference's constant) is the upper end of the actor's
log_std clip; the lower end stays -20.  `freeze_alpha` (default False) True drops the
temperature step from update: the log-temperature and its optimizer state pass through
unchanged, so the temperature stays init_alpha for the whole run.  Unset, or set to their
defaults, every program and every number is the same one
(tests/test_sac_init_alpha_log_std_max.py); any other value is not the reference's run.

OPTIONAL CUDA KERNELS FOR update() (static hp `cuda_kernels`, default "auto"; vmaxrl.sac_cuda).
On a CUDA card of compute capability 8.0 or newer, with prebuilt kernel libraries or nvcc at hand,
make_algo's update is the CUDA implementation of the same step (vmaxrl/sac_cuda/update.py): the same
TrainState in and out, the same statements, with hand-written kernels for the matrix products (bfloat16
tensor cores in the bfloat16 mode), the optimizer steps, the replay sampling and the critic-loss
reductions.  Its numbers are not this file's program bit for bit.  Everywhere else (CPU, older cards,
no compiler, a build that fails, "off", VMAXRL_SAC_CUDA=off) update is exactly the function below, and
spec["cuda_kernels_active"] / spec["cuda_kernels_reason"] say which one was chosen and why.  presample /
update_presampled stay in jax either way.

THE EVIDENCE that it is the same program is in the record directory
`04_records/2026-10-05_sac_moved_into_library/`: on CPU, against the reference, the initial
state at seeds 0 and 7, 32 consecutive updates on a fixed replay pool (every state leaf and
every returned metric), all five action modes, and the pre-compilation program text of
update, of the action functions and of a whole engine iteration all agree with a maximum
difference of exactly 0.0.  tests/test_sac_bit_identity.py re-runs that comparison on any
machine where the reference is reachable.

Licensed with the rest of the package under Apache-2.0 (see LICENSE and NOTICE).
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import numpy as np
from typing import Any, NamedTuple

from .algos_ppo import compute_dtype_of, lowp_dot_general

# ------------------------------------------------------------------
# Shared hyperparameters
# ------------------------------------------------------------------
BUFFER_SIZE = 500_000
BATCH_SIZE = 256
GAMMA = 0.99
TAU = 0.005
LR = 3e-4

ALGO_NAMES = ("sac",)

# The static hp compute_dtype when the run does not set it (work order BD1, 2026-10-10;
# Captain's decision of 2026-10-07).  "float32" gives the reference's program.
DEFAULT_COMPUTE_DTYPE = "bfloat16"

# 32-point Gauss-Hermite nodes/weights (physicists') for sac's deterministic mean action.
_gh_x, _gh_w = np.polynomial.hermite.hermgauss(32)
_GH_X = jnp.asarray(_gh_x)                      # (32,)
_GH_W = jnp.asarray(_gh_w / np.sqrt(np.pi))     # normalized: sums to 1
_GH_SQRT2 = float(np.sqrt(2.0))


# ------------------------------------------------------------------
# Networks (256-wide, 2-layer MLPs)
# ------------------------------------------------------------------

class SACActor(nn.Module):
    act_dim: int
    compute_dtype: Any = None   # work order B1; None (float32) is the reference's network;
                                # make_algo always passes it (DEFAULT_COMPUTE_DTYPE)
    log_std_max: float = 2.0    # work order IA1; 2.0 is the reference's clip ceiling

    @nn.compact
    def __call__(self, obs):
        if self.compute_dtype is not None:
            # bfloat16 mode (algos_ppo's block comment): the same four Dense layers, created
            # in the same order, so the parameter tree is the reference's.
            lp, dg = self.compute_dtype, lowp_dot_general
            x = nn.Dense(256, dot_general=dg)(obs)
            x = nn.relu(x).astype(lp)
            x = nn.Dense(256, dot_general=dg)(x)
            x = nn.relu(x).astype(lp)
            mu = nn.Dense(self.act_dim, dot_general=dg)(x)
            log_std = nn.Dense(self.act_dim, dot_general=dg)(x)
            log_std = jnp.clip(log_std, -20.0, self.log_std_max)
            return mu, log_std
        x = nn.Dense(256)(obs)
        x = nn.relu(x)
        x = nn.Dense(256)(x)
        x = nn.relu(x)
        mu = nn.Dense(self.act_dim)(x)
        log_std = nn.Dense(self.act_dim)(x)
        log_std = jnp.clip(log_std, -20.0, self.log_std_max)
        return mu, log_std


class DoubleCritic(nn.Module):
    compute_dtype: Any = None   # work order B1; None (float32) is the reference's network;
                                # make_algo always passes it (DEFAULT_COMPUTE_DTYPE)

    @nn.compact
    def __call__(self, obs, action):
        x = jnp.concatenate([obs, action], axis=-1)
        if self.compute_dtype is not None:
            lp, dg = self.compute_dtype, lowp_dot_general
            q1 = nn.Dense(256, dot_general=dg)(x)
            q1 = nn.relu(q1).astype(lp)
            q1 = nn.Dense(256, dot_general=dg)(q1)
            q1 = nn.relu(q1).astype(lp)
            q1 = nn.Dense(1, dot_general=dg)(q1).squeeze(-1)
            q2 = nn.Dense(256, dot_general=dg)(x)
            q2 = nn.relu(q2).astype(lp)
            q2 = nn.Dense(256, dot_general=dg)(q2)
            q2 = nn.relu(q2).astype(lp)
            q2 = nn.Dense(1, dot_general=dg)(q2).squeeze(-1)
            return q1, q2
        q1 = nn.Dense(256)(x)
        q1 = nn.relu(q1)
        q1 = nn.Dense(256)(q1)
        q1 = nn.relu(q1)
        q1 = nn.Dense(1)(q1).squeeze(-1)
        q2 = nn.Dense(256)(x)
        q2 = nn.relu(q2)
        q2 = nn.Dense(256)(q2)
        q2 = nn.relu(q2)
        q2 = nn.Dense(1)(q2).squeeze(-1)
        return q1, q2


# ------------------------------------------------------------------
# Replay buffer / training state
# ------------------------------------------------------------------

class ReplayBuffer(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    next_obs: jnp.ndarray
    done: jnp.ndarray
    position: jnp.ndarray
    size: jnp.ndarray


class TrainState(NamedTuple):
    """The full training state.  aux_param / aux_opt_state hold SAC's log temperature
    (log_alpha) and its optimizer state.

    The last three fields are not used by SAC.  They are kept so that this state has the
    same fields and the same leaves as the reference's: kf_param is a scalar 0.0 that rides
    the pytree unchanged through every update, and theta_lag / churn_ema are always None
    (None is not a pytree leaf, so they add nothing to the program)."""
    actor_params: Any
    critic_params: Any
    target_critic_params: Any
    aux_param: jnp.ndarray
    actor_opt_state: Any
    critic_opt_state: Any
    aux_opt_state: Any
    buffer: ReplayBuffer
    env_step: jnp.ndarray
    grad_step: jnp.ndarray
    rng: jnp.ndarray
    kf_param: Any = None
    theta_lag: Any = None    # unused by SAC; always None
    churn_ema: Any = None    # unused by SAC; always None


def make_buffer(obs_dim, act_dim):
    return ReplayBuffer(
        obs=jnp.zeros((BUFFER_SIZE, obs_dim)),
        action=jnp.zeros((BUFFER_SIZE, act_dim)),
        reward=jnp.zeros(BUFFER_SIZE),
        next_obs=jnp.zeros((BUFFER_SIZE, obs_dim)),
        done=jnp.zeros(BUFFER_SIZE),
        position=jnp.array(0, dtype=jnp.int32),
        size=jnp.array(0, dtype=jnp.int32),
    )


def insert_buffer(buf, obs, action, reward, next_obs, done):
    n = obs.shape[0]
    indices = (jnp.arange(n) + buf.position) % BUFFER_SIZE
    return ReplayBuffer(
        obs=buf.obs.at[indices].set(obs),
        action=buf.action.at[indices].set(action),
        reward=buf.reward.at[indices].set(reward),
        next_obs=buf.next_obs.at[indices].set(next_obs),
        done=buf.done.at[indices].set(done),
        position=(buf.position + n) % BUFFER_SIZE,
        size=jnp.minimum(buf.size + n, BUFFER_SIZE),
    )


# ------------------------------------------------------------------
# Algorithm factory
# ------------------------------------------------------------------

LOG_STD_MIN = -20.0   # the lower end of SACActor's log_std clip (the reference's constant)


def _finite_float(name, v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (name, v))
    if not np.isfinite(x):
        raise ValueError("%s must be finite, got %r" % (name, v))
    return x


def _check_init_alpha(v):
    """init_alpha (work order IA1): a finite number > 0, returned as a float."""
    x = _finite_float("init_alpha", v)
    if not x > 0.0:
        raise ValueError("init_alpha must be > 0 (the temperature is learned as its log), "
                         "got %r" % (v,))
    return x


def _check_log_std_max(v):
    """log_std_max (work order IA1): a finite number above the clip's lower end -20."""
    x = _finite_float("log_std_max", v)
    if not x > LOG_STD_MIN:
        raise ValueError("log_std_max must be > %g (the lower end of the log_std clip), "
                         "got %r" % (LOG_STD_MIN, v))
    return x


def _check_freeze_alpha(v):
    """freeze_alpha (work order IA1): a bool (numpy's included), returned as a bool."""
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError("freeze_alpha must be True or False, got %r" % (v,))
    return bool(v)


def _check_actor_obs_dim(v, obs_dim):
    """actor_obs_dim: None (symmetric: actor reads all obs_dim) or an int in [1, obs_dim]
    (asymmetric actor-critic: actor reads obs[..., :actor_obs_dim], critic reads all obs_dim)."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError("actor_obs_dim must be an integer or None, got %r" % (v,))
    n = int(v)
    if not (1 <= n <= int(obs_dim)):
        raise ValueError("actor_obs_dim must be in [1, %d], got %d" % (int(obs_dim), n))
    return n


def make_algo(algo, obs_dim, act_dim, target_ent_offset=1.0, target_entropy=None,
              compute_dtype=DEFAULT_COMPUTE_DTYPE, init_alpha=1.0, log_std_max=2.0,
              freeze_alpha=False, cuda_kernels="auto", actor_obs_dim=None):
    """Build the SAC core.  Returns a dict:
      actor, critic, init_state(seed) -> TrainState, sample_action(params, obs, rng) -> a,
      sample_action_noise(params, obs, noise) -> a, det_action(params, obs) -> a,
      mean_action(params, obs, rng) -> a,
      update(state) -> (state, info) [ONE gradient step, batch sampled inside],
      learning_starts, log_line(info) -> str fragment, header() -> list of str.
    algo: must be "sac" (kept as an argument so the call shape matches the reference's).
    target_entropy: None (default) means -act_dim; an explicit value overrides SAC's MaxEnt
      target entropy.
    target_ent_offset: accepted so that the call shape matches the reference's; SAC does not
      read it.
    compute_dtype: "bfloat16" (the default, DEFAULT_COMPUTE_DTYPE, work order BD1: the
      networks' matrix products in bfloat16 with float32 accumulation; work order B1, see
      algos_ppo.compute_dtype_of) or "float32" (the reference's program; None, passed
      explicitly, means the same).  Not a reference argument; the adapter passes it only when
      it is set, so an unset hp runs the default.
    init_alpha: the temperature's starting value (default 1.0, the reference's); the learned
      log-temperature starts at log(init_alpha) and is then tuned as before.  Must be a finite
      number > 0.  Work order IA1; the adapter passes it only when it is set.
    log_std_max: the upper end of the actor's log_std clip (default 2.0, the reference's; the
      lower end stays -20.0).  Must be a finite number > -20.0.  Work order IA1; the adapter
      passes it only when it is set.
    freeze_alpha: False (default) tunes the temperature as before; True leaves out the
      temperature step, so aux_param and aux_opt_state pass through every update unchanged and
      the temperature stays init_alpha.  Must be a bool.  Work order IA1; the adapter passes it
      only when it is set.
    cuda_kernels: "auto" (default) uses the CUDA kernels of vmaxrl.sac_cuda for update() when they
      can run here and otherwise keeps the jax update below; under "auto" the environment variable
      VMAXRL_SAC_CUDA (auto / on / 1 / off / 0) decides.  "on" or True requires them and raises
      RuntimeError with the reason when they cannot run; "off" or False always keeps the jax
      update.  The returned dict also carries cuda_kernels_active (bool) and cuda_kernels_reason
      (str).  The adapter passes it only when it is set.
    """
    if algo not in ALGO_NAMES:
        raise ValueError("unknown algo %r (choices: %s)" % (algo, ALGO_NAMES))
    lp = compute_dtype_of(compute_dtype)
    init_alpha, log_std_max = _check_init_alpha(init_alpha), _check_log_std_max(log_std_max)
    freeze_alpha = _check_freeze_alpha(freeze_alpha)
    a_obs_dim = _check_actor_obs_dim(actor_obs_dim, obs_dim)
    asym = a_obs_dim is not None and a_obs_dim < int(obs_dim)
    from . import sac_cuda
    cuda_mode, cuda_origin = sac_cuda.resolve_mode(cuda_kernels)
    kf_init = jnp.zeros(())   # TrainState.kf_param; a constant 0.0 for SAC

    critic = DoubleCritic(compute_dtype=lp)
    actor_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(LR))
    critic_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(LR))

    # ---------------- SAC ----------------
    actor = SACActor(act_dim, compute_dtype=lp, log_std_max=log_std_max)
    aux_opt = optax.adam(LR)
    # None (default) gives -act_dim; an explicit value overrides SAC's MaxEnt target entropy.
    target_entropy = -float(act_dim) if target_entropy is None else float(target_entropy)
    learning_starts = 10_000
    # log(1.0) is exactly 0.0, the reference's jnp.zeros(()) (float32, shape ())
    aux_init = jnp.asarray(np.log(np.float64(init_alpha)), dtype=jnp.float32)

    def _actor_obs(obs):
        return obs[..., :a_obs_dim] if asym else obs

    def sample_action(actor_params, obs, rng):
        mu, log_std = actor.apply(actor_params, _actor_obs(obs))
        std = jnp.exp(log_std)
        noise = jax.random.normal(rng, mu.shape)
        action = jnp.tanh(mu + std * noise)
        return action

    def sample_action_noise(actor_params, obs, noise):
        # BEHAVIOR sampling with an EXTERNALLY supplied unit-variance noise tensor
        # (time-correlated or rescaled exploration). Byte-for-byte the same map as
        # sample_action except the iid white eps is replaced by `noise`. Used ONLY on
        # the rollout path; critic/actor updates and every eval keep fresh iid white
        # noise (unchanged).
        mu, log_std = actor.apply(actor_params, _actor_obs(obs))
        std = jnp.exp(log_std)
        return jnp.tanh(mu + std * noise)

    # ONE gradient step, shared by update() and the SP2 update_presampled() below (ruling
    # ANSWER_2 of work order SP2, 2026-10-08: one body, so an option added to the step, like
    # IA1's freeze_alpha, reaches both paths).  It takes the step's random draws from its
    # caller: the three keys, and the replay indices as draw_idx(), a function called where
    # update() has always drawn them (after `alpha = ...`), so the default program traces its
    # operations in the reference's order; take(array, idx) reads the replay rows.
    def _update_with_draws(state, rng, key_target, key_actor, draw_idx, take):
        alpha = jnp.exp(state.aux_param)

        idx = draw_idx()
        obs_b = take(state.buffer.obs, idx)
        act_b = take(state.buffer.action, idx)
        rew_b = take(state.buffer.reward, idx)
        nobs_b = take(state.buffer.next_obs, idx)
        done_b = take(state.buffer.done, idx)

        mu_next, ls_next = actor.apply(state.actor_params, _actor_obs(nobs_b))
        std_next = jnp.exp(ls_next)
        noise = jax.random.normal(key_target, mu_next.shape)
        u_next = mu_next + std_next * noise
        a_next = jnp.tanh(u_next)
        lp_next = -0.5 * jnp.sum(noise**2 + 2*ls_next + jnp.log(2*jnp.pi), axis=-1)
        lp_next -= jnp.sum(jnp.log(1 - a_next**2 + 1e-6), axis=-1)

        tq1, tq2 = critic.apply(state.target_critic_params, nobs_b, a_next)
        td_target = rew_b + GAMMA * (1.0 - done_b) * (jnp.minimum(tq1, tq2) - alpha * lp_next)
        td_target = jax.lax.stop_gradient(td_target)

        def critic_loss_fn(c_params):
            q1, q2 = critic.apply(c_params, obs_b, act_b)
            return 0.5 * (jnp.mean((q1 - td_target)**2) + jnp.mean((q2 - td_target)**2))

        c_loss, c_grads = jax.value_and_grad(critic_loss_fn)(state.critic_params)
        c_updates, new_c_opt = critic_opt.update(c_grads, state.critic_opt_state)
        new_c_params = optax.apply_updates(state.critic_params, c_updates)

        def actor_loss_fn(a_params):
            mu, ls = actor.apply(a_params, _actor_obs(obs_b))
            std = jnp.exp(ls)
            noise2 = jax.random.normal(key_actor, mu.shape)
            u = mu + std * noise2
            a = jnp.tanh(u)
            lp = -0.5 * jnp.sum(noise2**2 + 2*ls + jnp.log(2*jnp.pi), axis=-1)
            lp -= jnp.sum(jnp.log(1 - a**2 + 1e-6), axis=-1)
            q1, q2 = critic.apply(new_c_params, obs_b, a)
            return jnp.mean(alpha * lp - jnp.minimum(q1, q2)), lp

        (a_loss, lp_batch), a_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(state.actor_params)
        a_updates, new_a_opt = actor_opt.update(a_grads, state.actor_opt_state)
        new_a_params = optax.apply_updates(state.actor_params, a_updates)

        if freeze_alpha:
            # work order IA1: no temperature step at all (a Python branch, so the default
            # traces the reference's lines below and compiles the same program)
            new_log_alpha, new_al_opt = state.aux_param, state.aux_opt_state
        else:
            lp_sg = jax.lax.stop_gradient(lp_batch)
            def alpha_loss_fn(log_a):
                return -jnp.mean(jnp.exp(log_a) * (lp_sg + target_entropy))
            al_loss, al_grad = jax.value_and_grad(alpha_loss_fn)(state.aux_param)
            al_updates, new_al_opt = aux_opt.update(al_grad, state.aux_opt_state)
            new_log_alpha = optax.apply_updates(state.aux_param, al_updates)

        new_tgt = jax.tree.map(lambda t, s: (1-TAU)*t + TAU*s,
                               state.target_critic_params, new_c_params)

        new_state = state._replace(
            actor_params=new_a_params, critic_params=new_c_params,
            target_critic_params=new_tgt, aux_param=new_log_alpha,
            actor_opt_state=new_a_opt, critic_opt_state=new_c_opt,
            aux_opt_state=new_al_opt, grad_step=state.grad_step + 1, rng=rng)
        info = {'c_loss': c_loss, 'alpha': jnp.exp(new_log_alpha),
                'entropy': -lp_batch.mean()}
        return new_state, info

    def update(state):
        rng, key_sample, key_target, key_actor = jax.random.split(state.rng, 4)
        return _update_with_draws(
            state, rng, key_target, key_actor,
            lambda: jax.random.randint(key_sample, (BATCH_SIZE,), 0, state.buffer.size),
            lambda a, idx: a[idx])

    # ---------------- work order SP2 (b): presampled updates, OFF by default ----------------
    # The engine reaches these two only when GRID_PRESAMPLE is set (engine.speed_switches).
    # presample(state, n, mode) draws, before the update loop, what n consecutive update()
    # calls would draw at their top; update_presampled(state, x) runs the same step body as
    # update() on those draws, with the replay gather told its indices are in bounds (randint
    # draws in [0, size) and size <= BUFFER_SIZE).  The indices are neither sorted nor unique
    # (draws with replacement), so neither promise is made.
    #   mode "chain": the same split chain update() follows, so the same keys and indices
    #                 (tests/test_speed_switches.py checks the bits on CPU, for every
    #                 combination of make_algo's options);
    #   mode "fold":  one split of the key, then fold_in(update number): other random numbers.
    def presample(state, n, mode):
        if mode == "chain":
            def step(r, _):
                r, key_sample, key_target, key_actor = jax.random.split(r, 4)
                return r, (r, key_sample, key_target, key_actor)
            _, (rngs, ks, kt, ka) = jax.lax.scan(step, state.rng, None, length=n)
        elif mode == "fold":
            rng_next, base = jax.random.split(state.rng)
            keys = jax.vmap(lambda i: jax.random.split(jax.random.fold_in(base, i), 3))(
                jnp.arange(n))
            ks, kt, ka = keys[:, 0], keys[:, 1], keys[:, 2]
            rngs = jnp.broadcast_to(rng_next, (n,) + rng_next.shape)
        else:
            raise ValueError("presample mode %r: expected 'chain' or 'fold'" % (mode,))
        idx = jax.vmap(lambda k: jax.random.randint(k, (BATCH_SIZE,), 0, state.buffer.size))(ks)
        return dict(rng=rngs, idx=idx, key_target=kt, key_actor=ka)

    def update_presampled(state, x):
        return _update_with_draws(
            state, x['rng'], x['key_target'], x['key_actor'], lambda: x['idx'],
            lambda a, idx: a.at[idx].get(mode="promise_in_bounds"))

    def log_line(info):
        return "c_loss=%.3f  alpha=%.4f  H_est=%.3f" % (
            float(info['c_loss']), float(info['alpha']), float(info['entropy']))

    # Optional CUDA kernels for update() (vmaxrl.sac_cuda); None keeps the update above.
    cuda_update, cuda_active, cuda_reason = sac_cuda.select_update(
        cuda_mode, obs_dim, act_dim, BATCH_SIZE, hidden=256,
        compute_dtype="float32" if lp is None else "bfloat16", target_entropy=target_entropy,
        log_std_max=log_std_max, freeze_alpha=freeze_alpha,
        actor_obs_dim=a_obs_dim if asym else None, origin=cuda_origin)

    def header():
        if freeze_alpha:
            lines = ["SAC: tanh Gaussian + fixed alpha=%g (freeze_alpha), target_entropy=%.1f"
                     % (init_alpha, target_entropy)]
        else:
            lines = ["SAC: tanh Gaussian + auto-alpha, target_entropy=%.1f" % target_entropy]
        if asym:
            lines.append("SAC actor_obs_dim=%d (critic obs_dim=%d)" % (a_obs_dim, int(obs_dim)))
        if cuda_active:
            lines.append("SAC update: CUDA kernels (%s)"
                         % ("bfloat16 tensor cores" if lp is not None else "float32 mode"))
        return lines

    def det_action(actor_params, obs):
        mu, _ = actor.apply(actor_params, _actor_obs(obs))
        return jnp.tanh(mu)

    def mean_action(actor_params, obs, rng):
        # E[tanh(mu+std*eps)] has no closed form; computed by 32-point Gauss-Hermite
        # quadrature, DETERMINISTIC (no random numbers in the metric):
        #   E[f(mu+std*eps)] = (1/sqrt(pi)) * sum_i w_i f(mu + std*sqrt(2)*x_i).
        # 32 nodes (not 16): verified vs 8M-sample MC, |err| <= 6e-3 for std <= 4 and
        # <= 4e-2 at the clip ceiling std=e^2 (16 nodes degrades to 5e-2 at std=4).
        # rng unused (kept for the uniform mean_action signature).
        mu, log_std = actor.apply(actor_params, _actor_obs(obs))
        std = jnp.exp(log_std)
        z = mu[..., None] + std[..., None] * (_GH_SQRT2 * _GH_X)
        return jnp.sum(_GH_W * jnp.tanh(z), axis=-1)

    # ---------------- init ----------------
    def init_state(seed):
        rng = jax.random.PRNGKey(seed)
        rng, key_a, key_c = jax.random.split(rng, 3)
        dummy_obs = jnp.zeros(obs_dim)
        dummy_actor_obs = jnp.zeros(a_obs_dim) if asym else dummy_obs
        dummy_act = jnp.zeros(act_dim)
        actor_params = actor.init(key_a, dummy_actor_obs)
        critic_params = critic.init(key_c, dummy_obs, dummy_act)
        return TrainState(
            actor_params=actor_params,
            critic_params=critic_params,
            target_critic_params=critic_params,
            aux_param=aux_init,
            actor_opt_state=actor_opt.init(actor_params),
            critic_opt_state=critic_opt.init(critic_params),
            aux_opt_state=aux_opt.init(aux_init),
            buffer=make_buffer(obs_dim, act_dim),
            env_step=jnp.array(0, dtype=jnp.int32),
            grad_step=jnp.array(0, dtype=jnp.int32),
            rng=rng,
            kf_param=kf_init,
            theta_lag=None,
            churn_ema=None,
        )

    return {
        'name': algo,
        'actor': actor,
        'critic': critic,
        'actor_obs_dim': a_obs_dim if asym else int(obs_dim),
        'init_state': init_state,
        'sample_action': jax.jit(sample_action),
        'sample_action_noise': jax.jit(sample_action_noise),  # externally supplied noise
        'det_action': jax.jit(det_action),     # deterministic policy: tanh(mu)
        'mean_action': jax.jit(mean_action),   # Gauss-Hermite mean action
        'update': cuda_update if cuda_active else update,
        'cuda_kernels_active': cuda_active,
        'cuda_kernels_reason': cuda_reason,
        'presample': presample,                 # SP2 (b); reached only when switched on
        'update_presampled': update_presampled,  # SP2 (b); reached only when switched on
        'learning_starts': learning_starts,
        'log_line': log_line,
        'header': header,
    }
