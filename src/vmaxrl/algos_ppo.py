"""vmaxrl.algos_ppo -- PPO, the first NATIVELY PUBLIC AlgoAdapter family.

WHY THIS FILE EXISTS AND WHY IT IS NOT algos.py's NEIGHBOUR IN SPIRIT
=====================================================================
`algos.py` is a thin adapter over the PROTECTED, PRIVATE `bench_algos.py`: it imports it at
module level, so a public install cannot construct SAC at all (PROGRAM section 7, "the big
rock").  This file is the opposite by construction: it depends on NOTHING but `jax` and this
package's own `api.py`.  It is the first algorithm a public install can actually run, and it
is the existence proof that the contract in api.py is implementable from outside the private
tree -- the same thing the tac_kappa split proved for the private direction.

NO flax, NO optax, ON PURPOSE (decided here, argued, not inherited).  Both are declared
dependencies of the package and both would have shortened this file.  Three reasons not to:
  1. A reference implementation's job is to be AUDITABLE.  Every parameter init, every Adam
     moment and every rng split below is visible in this file, so "why did these two runs
     differ" is answerable by reading one screen instead of three libraries.
  2. Bit-level self-consistency is the acceptance criterion (contract section 1's gate i),
     and every extra library is another version axis that can move those bits underneath us.
     The jax 0.4.35 -> 0.10.2 upgrade campaign is LIVE; this file adds zero flax/optax
     compatibility work to it.
  3. It is ~40 lines of MLP + Adam.  The dependency buys nothing a reference needs.
This is a claim about THIS file, not a house style: an adapter author who wants flax may use
it, and the contract neither knows nor cares.

ON-POLICY INSIDE A REPLAY-SHAPED CONTRACT (the interesting part)
================================================================
The contract's pool methods (make_pool / pool_insert / min_pool_size / update(state, POOL,
hp)) were written for SAC's replay buffer.  PPO is on-policy, and the natural reading is that
it does not fit.  It fits exactly, with NO contract amendment, and the reason is amendment A1.

  A1 hands `update` the WHOLE POOL and the state at theta_old.  PPO's ratio needs
  pi_old(a|s) and V_old(s).  A replay-shaped `pool_insert(pool, obs, action, reward,
  next_obs, done)` has nowhere to put the log-prob and value that a textbook PPO stores at
  ACTION time -- six fields, and neither is one of them.  But it does not need to: at the
  moment `update` is entered, `state` still holds theta_old, so

      logp_old = log pi_theta_old(a | s)      recomputed from the stored (s, a)
      V_old    = V_theta_old(s)               recomputed from the stored s

  are EXACT, not approximations -- they are the same numbers a textbook PPO would have
  cached, recovered one forward pass later from parameters that have not moved yet.
  Had the contract handed `update` a pre-sampled BATCH (the form A1 rejected), this would be
  impossible: the ratio's denominator would have to ride in the buffer, and the buffer's
  field list is not the algorithm's to extend.  So the on-policy family is a live argument
  FOR A1's generality rather than a counterexample to it.

  Cost: one extra forward pass over the rollout per update.  Paid knowingly.

  What IS algorithm-owned here is the LAYOUT (amendment A2), and PPO uses it: the pool is a
  TIME-MAJOR rollout buffer (T, n_envs, ...) with a time cursor, not a flat ring of
  transitions.  GAE needs the time axis intact; A2 is what makes that legal.

RESERVED-KEY GAP RAISED, NOT WORKED AROUND (amendment proposal A6)
==================================================================
The engine injects _axes / _obs_dim / _act_dim into hp, and RunCfg carries
n_envs_per_lane -- but the ALGORITHM is never told n_envs.  An off-policy family does not
care (a flat replay ring is n_envs-agnostic; SAC's is).  An on-policy family structurally
must: the rollout's time axis only exists if the buffer knows how many rows one env step
writes.  So PPO requires `n_envs` as a STATIC hp and `self_check` asserts it against the
actual insert width the first time it sees one, which turns a mismatch into an abort instead
of a silently transposed time axis.  RAISED for the contract owner: the clean fix is a
fourth reserved key `_n_envs`, injected exactly like _obs_dim.  Not taken unilaterally --
that is a contract edit, and this file is not the place one happens.

CONVENTIONS, each anchored rather than invented
===============================================
  * Unsquashed diagonal Gaussian with a STATE-INDEPENDENT log_std, actions left unclipped in
    the buffer and the log-prob taken on the unclipped sample (the CleanRL
    ppo_continuous_action convention).  A tanh squash would need the log-det correction SAC
    carries; an in-buffer clip would make the stored action a sample from a density that is
    not the one the ratio divides by.  Bounds are the env's business.
  * GAE(lambda) by a reverse lax.scan; advantages normalised per minibatch.  The bootstrap
    value of row t is V(next_obs_t), the successor the engine stored before any autoreset,
    not the next row's value (work order P, 2026-10-05; see _gae).
  * UPDATE CADENCE IS DECLARED (amendment A12): update_every_iters() returns rollout_len,
    and engine.run (since work order P) and vmaxrl.session call update() once per fresh
    rollout.  Before that, engine.run updated on every iteration once the buffer was full.
  * epochs x minibatches are STATIC counts driven by lax.scan, so the whole update is one
    jitted, vmappable program with no python branch on traced data.
  * WARMUP IS THE POLICY, not uniform noise.  SAC's warmup draws uniform[-1,1] because
    off-policy data is still valid data for it.  For PPO it is not: uniform actions in the
    rollout are samples from a behaviour policy the ratio does not divide by, so they bias
    the gradient.  learning_starts() is therefore 0 and MODE_WARMUP returns a policy sample.
    This is exactly the kind of algorithm-owned choice amendment A3 added the mode for.
  * eval_mean == eval_det for a Gaussian (the mean IS the mode).  Both are provided because
    the evaluation protocol records both columns; they are equal BY CONSTRUCTION here, and
    that equality is asserted in the tests rather than assumed.

TRACED AXES.  clip_coef and ent_coef, both genuine PPO dose axes and both cheap to thread.
NOT explore_scale: SAC can scale its exploration noise because its logp is never divided by
the behaviour density, but scaling PPO's sampler while recomputing logp from the UNSCALED
policy would make the data off-policy with respect to its own ratio.  Reported rather than
shipped -- the same reasoning that kept utd off SAC's axis list.
"""
from typing import Any, Dict, NamedTuple, Tuple

import jax
import jax.numpy as jnp

from .api import (AlgoAdapter, Spec, STATIC, TRACED, MODE_WARMUP, MODE_EXPLORE,
                  MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH)

LOG2PI = 1.8378770664093453


# ======================================================================================
# Parameters, MLP, Adam.  Deliberately explicit -- see the module docstring.
# ======================================================================================
class Rollout(NamedTuple):
    """TIME-MAJOR on-policy buffer (amendment A2: layout is the algorithm's).

    obs/next_obs/action are (T, n_envs, dim); reward/done are (T, n_envs).  `pos` is the
    TIME cursor in [0, T) and `size` counts filled time rows.  A flat transition ring (SAC's
    layout) would destroy the axis GAE integrates along, which is why the contract lets the
    algorithm own this."""
    obs: Any
    action: Any
    reward: Any
    next_obs: Any
    done: Any
    pos: Any
    size: Any


class PPOState(NamedTuple):
    """AlgoState.  Carries NO pool (contract section 1)."""
    actor: Any            # list of (W, b)
    log_std: Any          # (act_dim,)
    critic: Any           # list of (W, b)
    opt_actor: Any        # (m, v) trees
    opt_log_std: Any
    opt_critic: Any
    opt_count: Any        # int32 Adam step counter, shared (one update = one step)
    rng: Any


def _mlp_init(key, sizes):
    """He-scaled normal weights, zero biases.  The rng order is (layer 0, layer 1, ...) and
    is fixed by the STATIC `sizes`, so two lanes differing only in a traced hp consume
    identical key sequences -- the contract's alignability requirement."""
    params = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        w = jax.random.normal(k, (sizes[i], sizes[i + 1]), jnp.float32) * jnp.sqrt(
            2.0 / sizes[i])
        params.append((w, jnp.zeros((sizes[i + 1],), jnp.float32)))
    return params


def _mlp(params, x, lp=None):
    """lp: the low-precision compute dtype from compute_dtype_of(); None (float32) is the
    program as it always was."""
    if lp is not None:
        return _mlp_lowp(params, x, lp)
    for w, b in params[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = params[-1]
    return x @ w + b


# ======================================================================================
# OPTIONAL bfloat16 MATRIX PRODUCTS (work order B1, 2026-10-06): the STATIC hp
# `compute_dtype`, shared by every family whose networks are MLPs (sac, ppo, td3, dqn,
# ppo_cat).
#
#   "float32"  every family takes exactly the code path it had before, so its programs are
#              unchanged (tests/test_existing_programs_unchanged.py,
#              tests/test_compute_dtype.py).  The default of ppo, td3, dqn and ppo_cat, and
#              what an unset hp means to compute_dtype_of() below.  sac is the exception since
#              work order BD1: its make_algo defaults to algos_sac.DEFAULT_COMPUTE_DTYPE, so an
#              unset hp reaches here as that value, not as None.
#   "bfloat16" each layer's matrix product rounds its two operands (the layer input and the
#              weight) to bfloat16 and accumulates in float32 (preferred_element_type, so
#              the accumulation type is written into the program); the bias add and the
#              activation run in float32 on that float32 product, and the activation handed
#              to the next layer is rounded to bfloat16.  The network's last layer returns
#              float32.  The backward pass does the same: both of its matrix products take
#              bfloat16 operands and accumulate in float32, so the weight gradient is a
#              float32 sum (lowp_matmul below).  Parameters, gradients, optimizer states,
#              losses, targets, log-probabilities and entropies stay float32.
#
# bfloat16 changes the numbers.  It is opt-in for ppo, td3, dqn and ppo_cat and sac's default
# (work order BD1); whether learning with it is statistically the same as with float32 is
# gate III's question (work orders B1, B2: passed for sac).
# ======================================================================================
COMPUTE_DTYPES = ("float32", "bfloat16")
_LOWP = jnp.bfloat16


def compute_dtype_of(value):
    """The static hp `compute_dtype` -> None (float32: the program as before) or the
    low-precision dtype (jnp.bfloat16).  Anything else is refused."""
    if value is None or value == "float32":
        return None
    if value == "bfloat16":
        return _LOWP
    raise ValueError("compute_dtype must be one of %s, got %r" % (COMPUTE_DTYPES, value))


@jax.custom_vjp
def _lowp_product(xb, w):
    """xb (..., k) in bfloat16 times w (k, n) rounded to bfloat16; float32 accumulation and
    result."""
    return jax.lax.dot_general(xb, w.astype(_LOWP), (((xb.ndim - 1,), (0,)), ((), ())),
                               preferred_element_type=jnp.float32)


def _lowp_product_fwd(xb, w):
    return _lowp_product(xb, w), (xb, w)


def _lowp_product_bwd(res, g):
    xb, w = res
    gb = g.astype(_LOWP)
    lead = tuple(range(xb.ndim - 1))
    # d/dx: g (..., n) . w^T, bfloat16 operands, float32 sum, handed back in x's dtype
    dx = jax.lax.dot_general(gb, w.astype(_LOWP), (((gb.ndim - 1,), (1,)), ((), ())),
                             preferred_element_type=jnp.float32)
    # d/dw: x^T . g summed over every leading axis, bfloat16 operands, float32 sum and result
    dw = jax.lax.dot_general(xb, gb, ((lead, lead), ((), ())),
                             preferred_element_type=jnp.float32)
    return dx.astype(xb.dtype), dw.astype(w.dtype)


_lowp_product.defvjp(_lowp_product_fwd, _lowp_product_bwd)


def lowp_matmul(x, w):
    """x @ w in the bfloat16 mode: operands rounded to bfloat16, float32 accumulation and
    float32 result, forward and backward (see the block comment above)."""
    return _lowp_product(x.astype(_LOWP), w)


def lowp_dot_general(lhs, rhs, dimension_numbers, precision=None,
                     preferred_element_type=None):
    """flax.linen.Dense(dot_general=...) hook for the bfloat16 mode.  Dense contracts the
    input's last axis with the kernel's first; that is the only form accepted here."""
    if (tuple(map(tuple, dimension_numbers[0])) != ((lhs.ndim - 1,), (0,))
            or tuple(map(tuple, dimension_numbers[1])) != ((), ()) or rhs.ndim != 2):
        raise ValueError("lowp_dot_general: only Dense's x . kernel form is supported, got "
                         "%r" % (dimension_numbers,))
    return lowp_matmul(lhs, rhs)


def _mlp_lowp(params, x, lp):
    for w, b in params[:-1]:
        x = jnp.tanh(lowp_matmul(x, w) + b).astype(lp)
    w, b = params[-1]
    return lowp_matmul(x, w) + b


def _zeros_like_tree(t):
    return jax.tree.map(jnp.zeros_like, t)


def _adam(params, grads, opt, count, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with bias correction.  `count` is the 1-based step index, passed in rather than
    stored per-tree so all three parameter groups advance on the same clock."""
    m, v = opt
    m = jax.tree.map(lambda mi, gi: b1 * mi + (1.0 - b1) * gi, m, grads)
    v = jax.tree.map(lambda vi, gi: b2 * vi + (1.0 - b2) * gi * gi, v, grads)
    bc1 = 1.0 - b1 ** count
    bc2 = 1.0 - b2 ** count
    new = jax.tree.map(
        lambda p, mi, vi: p - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + eps),
        params, m, v)
    return new, (m, v)


def _gauss_logp(mu, log_std, a):
    """Diagonal Gaussian log-density, summed over the action dimension."""
    std = jnp.exp(log_std)
    z = (a - mu) / std
    return jnp.sum(-0.5 * (z * z + 2.0 * log_std + LOG2PI), axis=-1)


def _gauss_entropy(log_std):
    return jnp.sum(log_std + 0.5 * (1.0 + LOG2PI))


# ======================================================================================
# THE THREE LOAD-BEARING COMPONENTS, AT MODULE LEVEL SO A GATE CAN ADDRESS THEM.
#
# These three bodies were previously written inline inside `update()` -- one inside a
# nested `loss_fn` closure -- which made them unreachable from a test: the only way to
# observe them was through a whole training step, where their individual properties are
# washed out by everything else.  Lifting them out is a PURE REFACTOR: the expressions and
# their evaluation ORDER are unchanged, so the floats are unchanged, and that claim is not
# asserted but MEASURED: a sha256 over the full post-update state, three seeds, identical
# before and after on the production pin (internal wave record, not shipped).
#
# WHY THEY ARE THE LOAD-BEARING THREE.  Each is a place where PPO can be subtly wrong while
# still training and still looking healthy: a GAE recursion with the discount or the done
# mask off by one still produces plausible advantages; a clip surrogate that takes max
# instead of min still descends; an advantage normalisation that divides by variance
# instead of standard deviation still centres.  None of those would be caught by a
# convergence smoke, and all of them are caught by a closed-form identity.
def _gae(rew, done, v_old, v_last, gamma, lam, v_next=None):
    """GAE(lambda) (Schulman et al. 2015), by a REVERSE scan over the time axis.

        delta_t = r_t + gamma * V(s'_t) * (1 - d_t) - V(s_t)
        A_t     = delta_t + gamma * lambda * (1 - d_t) * A_{t+1}

    Shapes: rew/done/v_old are (T, E); v_last is (E,), the bootstrap value of the state
    after the last stored transition.  Returns (T, E).

    WHERE V(s'_t) COMES FROM.  v_next, when given, is (T, E): the value of every row's own
    stored successor, and v_last is then not read.  update() passes it (work order P,
    2026-10-05): under the engine's termination_only semantics a time-limit row has d_t = 0
    and the engine has already reset that environment, so the NEXT ROW's observation is the
    first one of a new episode; the successor that belongs to row t is the pre-reset
    observation the engine stores as next_obs.  With v_next omitted, V(s'_t) is the next
    row's value v_old[t+1] (v_last for the last row), the form this function had before; the
    two are the same arithmetic whenever v_next[t] == v_old[t+1].

    The closed-form limits this must satisfy, each one a theorem and each one a test:
      lambda = 0  ->  A_t == delta_t exactly (TD(0) residual)
      lambda = 1  ->  A_t == discounted return-to-go (with bootstrap) minus V(s_t)
      d_t = 1     ->  A_t == r_t - V(s_t) exactly, regardless of anything after t
    """
    if v_next is None:
        v_next = jnp.concatenate([v_old[1:], v_last[None]], axis=0)

    def gae_step(adv_next, xs):
        r_t, d_t, v_t, vn_t = xs
        nonterm = 1.0 - d_t
        delta = r_t + gamma * vn_t * nonterm - v_t
        adv = delta + gamma * lam * nonterm * adv_next
        return adv, adv

    _, adv = jax.lax.scan(
        gae_step, jnp.zeros_like(v_old[0]), (rew, done, v_old, v_next), reverse=True)
    return adv


def _normalize_adv(a):
    """Per-minibatch advantage standardisation.

    Properties that are theorems about this expression:
      * POSITIVE-AFFINE INVARIANCE: normalise(c*a + b) == normalise(a) for any c > 0, since
        both the centring and the scale absorb the transform.  (Only up to the 1e-8 floor,
        which is why the test states the tolerance it uses rather than claiming exactness.)
      * CONSTANT INPUT -> EXACT ZERO: a - mean(a) is exactly 0, and 0 / (0 + 1e-8) is
        exactly 0.  This is the degenerate case that a naive `/ std(a)` would turn into
        nan, so the epsilon is load-bearing and its removal must be detectable.
    """
    return (a - jnp.mean(a)) / (jnp.std(a) + 1e-8)


def _clip_surrogate(ratio, adv_norm, clip):
    """PPO's clipped surrogate POLICY LOSS (already negated, i.e. a loss to minimise).

    Properties that are theorems about this expression:
      * PESSIMISM: for every element, min(r*A, clip(r)*A) <= r*A, so the surrogate is a
        LOWER bound on the unclipped objective -- equivalently the loss is an UPPER bound.
        This is the entire point of the clip, and it holds elementwise, for either sign
        of A.
      * EXACT AGREEMENT INSIDE THE TRUST REGION: if |r - 1| <= clip for every element then
        clip(r) == r, so the surrogate equals the unclipped objective EXACTLY.  In
        particular at theta == theta_old the ratio is exactly 1 and the clip is inert.
    """
    unclipped = ratio * adv_norm
    clipped = jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv_norm
    return -jnp.mean(jnp.minimum(unclipped, clipped))


# ======================================================================================
class PPOAdapter(AlgoAdapter):
    """PPO (Schulman et al. 2017), clipped surrogate, GAE(lambda), shared-clock Adam."""

    name = "ppo"

    # ---- static/traced schema ---------------------------------------------------------
    _STATIC_HP = ("n_envs", "rollout_len", "hidden", "lr", "gamma", "gae_lambda",
                  "n_epochs", "n_minibatches", "vf_coef", "max_grad_norm", "init_log_std",
                  "compute_dtype")
    _TRACED_HP = ("clip_coef", "ent_coef")

    DEFAULTS = dict(n_envs=8, rollout_len=64, hidden=(64, 64), lr=3e-4, gamma=0.99,
                    gae_lambda=0.95, n_epochs=4, n_minibatches=4, vf_coef=0.5,
                    max_grad_norm=0.5, init_log_std=0.0,
                    clip_coef=0.2, ent_coef=0.0)

    def __init__(self):
        self._hp = {}
        self._obs_dim = None
        self._act_dim = None
        self._insert_width_seen = None
        self._n_envs_source = "static_hp"      # A6; build() may promote this
        self._lp = None                        # compute_dtype (B1); None is float32

    #: A6 DECLARATION (CONTRACT.md v1.1).  "off-policy does not need n_envs; on-policy
    #: structurally must", and the amendment makes the need DECLARATIVE so that an adapter
    #: which does not declare it is not handed anything and compiles to the same program.
    #: This is the adapter half and it is live; the ENGINE half (injecting the reserved key)
    #: is not -- see build().
    requires_n_envs = True

    def hp_schema(self) -> Dict[str, str]:
        d = {k: STATIC for k in self._STATIC_HP}
        d.update({k: TRACED for k in self._TRACED_HP})
        # A6, declared through the schema so it is VISIBLE rather than conventional: the
        # engine writes hp_schema into the lane manifest verbatim (engine.py:520), so a run
        # that fed this family a fallback n_envs is distinguishable after the fact from one
        # that was handed the real thing.  It is STATIC because the rollout's time axis is a
        # shape, and a shape cannot be a lane axis.  The engine's only use of hp_schema is to
        # reject lane axes that are not TRACED (engine.py:164-176), so a STATIC reserved key
        # is inert to every existing consumer.
        d["_n_envs"] = STATIC
        return d

    def metrics_schema(self) -> Dict[str, str]:
        return {"pg_loss": "loss", "v_loss": "loss", "entropy": "nats",
                "approx_kl": "nats", "clip_frac": "fraction"}

    # ---- build ------------------------------------------------------------------------
    def build(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]) -> None:
        self._hp = dict(self.DEFAULTS)
        self._hp.update({k: v for k, v in hp.items() if not k.startswith("_")})
        self._obs_dim = int(obs_spec.shape[-1])
        self._act_dim = int(act_spec.shape[-1])
        self._lp = compute_dtype_of(self._hp.get("compute_dtype"))

        # ---- A6: consume the reserved key IF the engine supplies it -------------------
        # WHY THIS IS WRITTEN AS A FALLBACK AND NOT AS A REQUIREMENT.  CONTRACT.md v1.1 A6
        # is adopted TEXT whose code half is explicitly not landed ("契约文本已改，代码未改";
        # its landing is bound to each algorithm entering the production gate).  The delivery
        # side is engine.py, which injects _axes/_obs_dim/_act_dim and nothing else
        # (engine.py:193-195), and engine.py was until 2026-10-05 a VERBATIM mirror of the
        # private upstream core -- edits flowed DOWN to this tree, never up from it.  (Since
        # 2026-10-05 the library is the only canonical copy, so A6 can now land in engine.py
        # here.)  So this adapter cannot
        # make the engine hand it _n_envs, and pretending otherwise would produce a family
        # that only runs on an engine that does not exist yet.
        # What it CAN do is consume the key the moment it appears, and say which source it
        # used.  When A6 lands upstream this branch starts taking the declared value with no
        # further edit here; until then the static hp carries it, exactly as before.
        self._n_envs_source = "static_hp"
        if "_n_envs" in hp and hp["_n_envs"] is not None:
            injected = int(hp["_n_envs"])
            declared = int(self._hp["n_envs"])
            if "n_envs" in hp and injected != declared:
                # NOT a silent preference for either one.  Two sources of a SHAPE that
                # disagree is the transposed-time-axis fault A6 exists to remove, and it is
                # cheaper to refuse here than to discover it as a bad curve.
                raise ValueError(
                    "PPO: n_envs declared as %d but the engine injected _n_envs=%d. These "
                    "describe the same shape and must agree; drop the static hp and let the "
                    "engine supply it (CONTRACT.md v1.1 A6)." % (declared, injected))
            self._hp["n_envs"] = injected
            self._n_envs_source = "engine_reserved_key"

        T = int(self._hp["rollout_len"])
        nmb = int(self._hp["n_minibatches"])
        n_envs = int(self._hp["n_envs"])
        if (T * n_envs) % nmb != 0:
            raise ValueError(
                "PPO: rollout_len*n_envs (%d*%d=%d) must be divisible by n_minibatches (%d);"
                " a ragged minibatch would make the update shape depend on the data."
                % (T, n_envs, T * n_envs, nmb))
        return None

    def header(self, hp):
        h = dict(self._hp)
        return ["ppo T=%d n_envs=%d epochs=%d mb=%d lr=%g gamma=%g lam=%g"
                % (h["rollout_len"], h["n_envs"], h["n_epochs"], h["n_minibatches"],
                   h["lr"], h["gamma"], h["gae_lambda"])]

    def learning_starts(self, hp) -> int:
        """ZERO, and that is on-policy correctness, not a shortcut -- see the module
        docstring's warmup note."""
        return 0

    # ---- pool (amendments A1/A2) ------------------------------------------------------
    def make_pool(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any], n_lanes: int):
        od, ad = int(obs_spec.shape[-1]), int(act_spec.shape[-1])
        T, E, L = int(self._hp["rollout_len"]), int(self._hp["n_envs"]), int(n_lanes)
        return Rollout(
            obs=jnp.zeros((L, T, E, od), jnp.float32),
            action=jnp.zeros((L, T, E, ad), jnp.float32),
            reward=jnp.zeros((L, T, E), jnp.float32),
            next_obs=jnp.zeros((L, T, E, od), jnp.float32),
            done=jnp.zeros((L, T, E), jnp.float32),
            pos=jnp.zeros((L,), jnp.int32),
            size=jnp.zeros((L,), jnp.int32))

    def pool_insert(self, pool: Rollout, obs, action, reward, next_obs, done):
        """One env step = one TIME row.  Wraps at rollout_len; `size` saturates at T.

        Written to be called either per-lane (inside a vmap, pos scalar) or on the stacked
        pool; the arithmetic is identical because it never branches on pos."""
        T = int(self._hp["rollout_len"])
        p = pool.pos
        obs_u = jnp.asarray(obs, jnp.float32)
        self._insert_width_seen = (obs_u.shape[-2] if obs_u.ndim >= 2 else None)
        put = lambda buf, val: buf.at[p].set(jnp.asarray(val, buf.dtype))
        return pool._replace(
            obs=put(pool.obs, obs), action=put(pool.action, action),
            reward=put(pool.reward, reward), next_obs=put(pool.next_obs, next_obs),
            done=put(pool.done, done),
            pos=(p + 1) % T,
            size=jnp.minimum(pool.size + 1, T))

    def min_pool_size(self) -> int:
        """The rollout length: update() is only correct on a full, freshly-collected
        rollout.  WHEN the engine calls it is the A12 declaration below, not this number:
        before work order P (2026-10-05) engine.run did not read A12, took this as a warm-up
        threshold only, and once the buffer was full updated on every iteration."""
        return int(self._hp["rollout_len"])

    def update_every_iters(self) -> int:
        """A12 (CONTRACT section 10.2): one update() per rollout_len iterations, so every
        update sees exactly the rollout collected since the previous one and makes n_epochs
        passes of n_minibatches steps over it (textbook PPO).  engine.run and vmaxrl.session
        both read it.  The ring buffer's cursor is back at 0 at every such iteration."""
        return int(self._hp["rollout_len"])

    def pool_size_after(self, total_env_steps: int) -> int:
        T, E = int(self._hp["rollout_len"]), int(self._hp["n_envs"])
        return min(int(total_env_steps) // max(E, 1), T)

    # ---- init -------------------------------------------------------------------------
    def init(self, rng, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]):
        od = int(obs_spec.shape[-1])
        ad = int(act_spec.shape[-1])
        hidden = tuple(int(h) for h in self._hp["hidden"])
        rng, k_a, k_c = jax.random.split(rng, 3)
        actor = _mlp_init(k_a, (od,) + hidden + (ad,))
        critic = _mlp_init(k_c, (od,) + hidden + (1,))
        log_std = jnp.full((ad,), float(self._hp["init_log_std"]), jnp.float32)
        return PPOState(
            actor=actor, log_std=log_std, critic=critic,
            opt_actor=(_zeros_like_tree(actor), _zeros_like_tree(actor)),
            opt_log_std=(jnp.zeros_like(log_std), jnp.zeros_like(log_std)),
            opt_critic=(_zeros_like_tree(critic), _zeros_like_tree(critic)),
            opt_count=jnp.int32(0), rng=rng)

    def self_check(self, hp) -> list:
        """Mechanical guards, run once at build.  The n_envs one is amendment proposal A6's
        mitigation: the contract does not hand the algorithm n_envs, so the declared value is
        checked against the width actually inserted rather than trusted."""
        lines = []
        T, E = int(self._hp["rollout_len"]), int(self._hp["n_envs"])
        nmb = int(self._hp["n_minibatches"])
        lines.append("[PASS] rollout T*n_envs=%d divides into %d minibatch(es) of %d"
                     % (T * E, nmb, (T * E) // nmb))
        # A6 receipt, read back from what build() actually did rather than from intent.  The
        # house rule is that a run's receipts are read off its own output; "which source told
        # this family its rollout width" is exactly such a fact, and it is the one that
        # changes when A6's engine half lands.
        lines.append("[INFO] n_envs=%d sourced from %s (A6: engine_reserved_key once the "
                     "engine injects _n_envs; static_hp until then)" % (E, self._n_envs_source))
        if self._insert_width_seen is not None:
            ok = int(self._insert_width_seen) == E
            lines.append("[%s] declared n_envs=%d vs observed insert width=%d"
                         % ("PASS" if ok else "FAIL", E, self._insert_width_seen))
            if not ok:
                raise SystemExit(
                    "PPO n_envs MISMATCH: declared %d, env inserts %d rows per step. The "
                    "rollout's time axis would be transposed against the data. Fix the hp "
                    "(see amendment proposal A6 in this module's docstring)."
                    % (E, self._insert_width_seen))
        return lines

    # ---- act --------------------------------------------------------------------------
    def act(self, state: PPOState, obs_batch, rng, mode: str, hp_traced=None):
        mu = _mlp(state.actor, obs_batch, self._lp)
        if mode in (MODE_EVAL_DET, MODE_EVAL_MEAN):
            # Equal BY CONSTRUCTION for a Gaussian: the mean is the mode.  Both exist
            # because the eval protocol records both columns; the tests assert the equality.
            return mu
        if mode in (MODE_EXPLORE, MODE_EVAL_STOCH, MODE_WARMUP):
            # MODE_WARMUP is the POLICY here, not uniform noise -- see the docstring.
            eps = jax.random.normal(rng, mu.shape, mu.dtype)
            return mu + jnp.exp(state.log_std) * eps
        raise ValueError("unknown mode %r" % mode)

    # ---- update -----------------------------------------------------------------------
    def update(self, state: PPOState, pool: Rollout, hp_traced=None):
        """One PPO update over one full rollout.  Pure, jittable, vmappable.

        `pool` arrives PER LANE: obs (T, E, od), reward (T, E), pos ().  The engine's vmap
        supplies the lane axis; nothing here knows lanes exist."""
        hp = dict(self._hp)
        hpt = dict(hp_traced or {})
        clip = jnp.asarray(hpt.get("clip_coef", hp["clip_coef"]), jnp.float32)
        entc = jnp.asarray(hpt.get("ent_coef", hp["ent_coef"]), jnp.float32)
        gamma = jnp.float32(hp["gamma"])
        lam = jnp.float32(hp["gae_lambda"])
        vf_coef = jnp.float32(hp["vf_coef"])
        lr = jnp.float32(hp["lr"])
        clip_norm = jnp.float32(hp["max_grad_norm"])
        T, E = int(hp["rollout_len"]), int(hp["n_envs"])
        n_epochs, n_mb = int(hp["n_epochs"]), int(hp["n_minibatches"])
        N = T * E
        mb = N // n_mb

        # ---- roll the ring so index 0 is the OLDEST row -------------------------------
        # `pos` points at the next write slot, so after a full rollout it is the oldest.
        # jnp.roll with a traced shift is legal and keeps this branch-free.
        shift = -pool.pos
        rl = lambda x: jnp.roll(x, shift, axis=0)
        obs, act, rew, nobs, done = (rl(pool.obs), rl(pool.action), rl(pool.reward),
                                     rl(pool.next_obs), rl(pool.done))

        # ---- theta_old quantities, recomputed EXACTLY (see docstring) -----------------
        lp = self._lp
        mu_old = _mlp(state.actor, obs, lp)                   # (T, E, ad)
        logp_old = _gauss_logp(mu_old, state.log_std, act)    # (T, E)
        v_old = jnp.squeeze(_mlp(state.critic, obs, lp), -1)  # (T, E)
        # (T, E): the value of every row's STORED successor.  On a time-limit row this is the
        # episode's last observation, not the next row's (a new episode after the engine's
        # autoreset); see _gae.
        v_next = jnp.squeeze(_mlp(state.critic, nobs, lp), -1)

        # ---- GAE(lambda), reverse scan -- body at module level in _gae, so the recursion
        # is reachable by the component gate instead of only observable through a step.
        adv = _gae(rew, done, v_old, v_next[-1], gamma, lam, v_next=v_next)
        ret = adv + v_old

        flat = lambda x: x.reshape((N,) + x.shape[2:])
        f_obs, f_act = flat(obs), flat(act)
        f_logp_old, f_adv, f_ret = flat(logp_old), flat(adv), flat(ret)

        # ---- loss ----------------------------------------------------------------------
        def loss_fn(params, idx):
            actor, log_std, critic = params
            o, a = f_obs[idx], f_act[idx]
            mu = _mlp(actor, o, lp)
            logp = _gauss_logp(mu, log_std, a)
            ratio = jnp.exp(logp - f_logp_old[idx])
            adv_mb = _normalize_adv(f_adv[idx])
            pg = _clip_surrogate(ratio, adv_mb, clip)
            v = jnp.squeeze(_mlp(critic, o, lp), -1)
            v_loss = 0.5 * jnp.mean((v - f_ret[idx]) ** 2)
            ent = _gauss_entropy(log_std)
            total = pg + vf_coef * v_loss - entc * ent
            # approx_kl: Schulman's low-variance estimator, diagnostic only.
            approx_kl = jnp.mean((ratio - 1.0) - jnp.log(ratio))
            clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > clip).astype(jnp.float32))
            return total, (pg, v_loss, ent, approx_kl, clip_frac)

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        def mb_step(carry, idx):
            actor, log_std, critic, oa, ols, oc, count = carry
            (_, aux), g = grad_fn((actor, log_std, critic), idx)
            g_actor, g_log_std, g_critic = g
            # global-norm clip across ALL parameter groups (one policy, one norm)
            leaves = jax.tree.leaves((g_actor, g_log_std, g_critic))
            gnorm = jnp.sqrt(sum(jnp.sum(l * l) for l in leaves))
            scale = jnp.minimum(1.0, clip_norm / (gnorm + 1e-8))
            g_actor = jax.tree.map(lambda x: x * scale, g_actor)
            g_log_std = g_log_std * scale
            g_critic = jax.tree.map(lambda x: x * scale, g_critic)
            count = count + 1
            actor, oa = _adam(actor, g_actor, oa, count, lr)
            log_std, ols = _adam(log_std, g_log_std, ols, count, lr)
            critic, oc = _adam(critic, g_critic, oc, count, lr)
            return (actor, log_std, critic, oa, ols, oc, count), aux

        def epoch_step(carry, key):
            perm = jax.random.permutation(key, N)
            idx = perm.reshape((n_mb, mb))
            carry, aux = jax.lax.scan(mb_step, carry, idx)
            return carry, aux

        rng, sub = jax.random.split(state.rng)
        keys = jax.random.split(sub, n_epochs)
        carry0 = (state.actor, state.log_std, state.critic,
                  state.opt_actor, state.opt_log_std, state.opt_critic, state.opt_count)
        (actor, log_std, critic, oa, ols, oc, count), aux = jax.lax.scan(
            epoch_step, carry0, keys)

        pg, v_loss, ent, approx_kl, clip_frac = [jnp.mean(x) for x in aux]
        new = PPOState(actor=actor, log_std=log_std, critic=critic,
                       opt_actor=oa, opt_log_std=ols, opt_critic=oc,
                       opt_count=count, rng=rng)
        return new, {"pg_loss": pg, "v_loss": v_loss, "entropy": ent,
                     "approx_kl": approx_kl, "clip_frac": clip_frac}

    # ---- ckpt -------------------------------------------------------------------------
    def ckpt_payload(self, state: PPOState) -> Dict[str, Any]:
        return {"actor": jax.device_get(state.actor),
                "log_std": jax.device_get(state.log_std),
                "critic": jax.device_get(state.critic)}

    def log_fragment(self, metrics_lane):
        return "  ".join("%s=%.4g" % (k, float(v))
                         for k, v in sorted(metrics_lane.items()))


# ======================================================================================
def register(overwrite: bool = False):
    """Explicit registration, the contract's only sanctioned form (registry.py's rule:
    a caller either calls load_builtins() or imports an adapter module and calls its own
    register()).  A PUBLIC install reaches PPO through exactly this call, which is why this
    family needs no change to registry.load_builtins() and therefore no change to any
    byte-synced engine file."""
    from .registry import register_algo
    register_algo("ppo", PPOAdapter, overwrite=overwrite)
