"""vmaxrl.algos_dqn -- DQN (Mnih et al. 2015) as a NATIVELY PUBLIC AlgoAdapter.

Scope: a CONTRACT SKELETON carried to bit-level self-consistency, like algos_td3.  No score,
no throughput, no benchmark claim.  Its job is to press on the ONE place where every shipped
family so far has been identical -- they are all CONTINUOUS-control -- and to report what
the contract does when that stops being true.

AMENDMENT PROPOSAL A7, RAISED NOT TAKEN: THE CONTRACT HAS NO DISCRETE ACTION SPACE
==================================================================================
`Spec` is (shape, dtype, low, high) and `specs()` returns `action_bounds`.  That vocabulary
describes a BOX.  A discrete action set of n choices has no meaningful `low`/`high` and its
natural `shape` is scalar-per-env, not a vector.  Three encodings were available and none is
free:

  (a) Spec((n,), dtype="float32") with one-hot actions.  Fits the box vocabulary and needs
      no contract change, but it LIES about the geometry: an engine or a gate that interpolates,
      clips, or adds exploration noise in that space is doing something meaningless, and
      nothing in the contract would stop it.
  (b) Spec((1,), dtype="int32") with the index as the action.  Honest about arity, but
      `action_bounds` becomes a half-truth ([0, n-1] is not a box constraint, it is an
      enumeration) and every continuous-shaped consumer must special-case the dtype.
  (c) A real contract amendment: a `kind` field on Spec ("box" | "discrete"), with `n` for
      the discrete case, and the engine refusing to apply box-only operations to it.

  THIS FILE USES (b), because it is the smallest thing that is not a lie, and it declares the
  encoding through `action_encoding = "index"` so a consumer can ask instead of guess.
  (c) is the right answer and is RAISED for the contract owner; it is not taken here because
  a contract edit is not an adapter's to make -- the same rule that kept algos.py from
  inventing a warmup convention.  Until it lands, a discrete family is SHIPPABLE but its
  action space is described by a convention this docstring carries rather than by the type.

WHAT IT EXERCISES: an argmax policy (no distribution, no bounds), epsilon-greedy exploration
whose epsilon is a genuine traced dose axis, an integer-typed pool column (the first
non-float leaf any shipped pool has held), and a target network on a plain refresh counter.
"""
from typing import Any, Dict, NamedTuple

import jax
import jax.numpy as jnp

from .algos_ppo import _adam, _mlp, _mlp_init, _zeros_like_tree, compute_dtype_of
from .api import (AlgoAdapter, Spec, STATIC, TRACED, MODE_WARMUP, MODE_EXPLORE,
                  MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH)


class DQNReplay(NamedTuple):
    obs: Any
    action: Any           # int32 indices -- the first non-float pool column in this package
    reward: Any
    next_obs: Any
    done: Any
    pos: Any
    size: Any


class DQNState(NamedTuple):
    q: Any
    t_q: Any
    opt_q: Any
    opt_count: Any
    upd_count: Any
    rng: Any


class DQNAdapter(AlgoAdapter):
    name = "dqn"

    #: how `action` is encoded in this family's pool and act() return (see A7 above).
    action_encoding = "index"

    #: A7 DECLARATION (CONTRACT.md v1.1).  The amendment adds `kind` and `n` to Spec and
    #: requires the ENGINE to refuse box-only operations (action_bounds clipping, exploration
    #: noise) on a discrete space.  `Spec` was VERBATIM-synced from the private upstream core
    #: until 2026-10-05, so this tree could not add the field (since then the library is the
    #: only canonical copy and api.py is edited here; the field has not been added yet); what
    #: it can do is state the same fact in the place
    #: an A7-aware consumer will look, and cross-check it against the spec when the field
    #: arrives (build()).  Until then this attribute IS the declaration, and the note in
    #: CONTRACT.md section 1 that calls it "a vocabulary the adapter privately invented
    #: outside the contract" stays accurate.
    action_kind = "discrete"

    _STATIC_HP = ("n_actions", "buffer_size", "batch_size", "hidden", "lr", "gamma",
                  "target_every", "learning_starts", "compute_dtype")
    _TRACED_HP = ("epsilon",)

    DEFAULTS = dict(n_actions=4, buffer_size=4096, batch_size=64, hidden=(64, 64),
                    lr=3e-4, gamma=0.99, target_every=10, learning_starts=0, epsilon=0.1)

    def __init__(self):
        self._hp = {}
        self._obs_dim = None
        self._n_actions_source = "static_hp"    # A7; build() may promote this
        self._lp = None                          # compute_dtype (work order B1); None is float32

    def hp_schema(self) -> Dict[str, str]:
        d = {k: STATIC for k in self._STATIC_HP}
        d.update({k: TRACED for k in self._TRACED_HP})
        return d

    def metrics_schema(self) -> Dict[str, str]:
        return {"td_loss": "loss", "q_mean": "value"}

    def build(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]) -> None:
        self._hp = dict(self.DEFAULTS)
        self._hp.update({k: v for k, v in hp.items() if not k.startswith("_")})
        self._obs_dim = int(obs_spec.shape[-1])
        self._lp = compute_dtype_of(self._hp.get("compute_dtype"))
        if int(self._hp["n_actions"]) < 2:
            raise ValueError("DQN: n_actions must be >= 2, got %r" % self._hp["n_actions"])

        # ---- A7: read the action space off the SPEC when the spec can express it -------
        # getattr, not attribute access: `Spec` today is the box vocabulary
        # (shape/dtype/low/high) and has neither field, so this branch is dormant.  It wakes
        # up by itself when A7's `kind`/`n` land upstream, and until then `n_actions` is the
        # only statement of arity -- which is precisely the gap A7 was raised to close, and
        # which is recorded here rather than papered over.
        self._n_actions_source = "static_hp"
        spec_kind = getattr(act_spec, "kind", None)
        spec_n = getattr(act_spec, "n", None)
        if spec_kind is not None and spec_kind != self.action_kind:
            raise ValueError(
                "DQN is a %s-action family but the action Spec declares kind=%r. Applying a "
                "box operation to an enumeration does not fail loudly -- it clips 'the 3rd "
                "action' to 'the 2.7th' -- so this is refused rather than coerced "
                "(CONTRACT.md v1.1 A7)." % (self.action_kind, spec_kind))
        if spec_n is not None:
            if "n_actions" in hp and int(spec_n) != int(self._hp["n_actions"]):
                raise ValueError(
                    "DQN: n_actions declared as %d but the action Spec says n=%d. These are "
                    "the same number and must agree (CONTRACT.md v1.1 A7)."
                    % (int(self._hp["n_actions"]), int(spec_n)))
            self._hp["n_actions"] = int(spec_n)
            self._n_actions_source = "spec_n"
        return None

    def self_check(self, hp) -> list:
        """A7 receipt, read back from what build() did rather than from intent -- the same
        shape as PPO's A6 line, and for the same reason: which source stated the action
        arity is exactly the fact that changes when A7's upstream half lands."""
        return ["[INFO] n_actions=%d sourced from %s; action_kind=%r encoding=%r (A7: "
                "spec_n once Spec carries kind/n; static_hp until then)"
                % (int(self._hp["n_actions"]), self._n_actions_source,
                   self.action_kind, self.action_encoding)]

    def learning_starts(self, hp) -> int:
        return int(self._hp["learning_starts"])

    def min_pool_size(self) -> int:
        return int(self._hp["batch_size"])

    def pool_size_after(self, total_env_steps: int) -> int:
        return min(int(total_env_steps), int(self._hp["buffer_size"]))

    def make_pool(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any], n_lanes: int):
        od, L, N = int(obs_spec.shape[-1]), int(n_lanes), int(self._hp["buffer_size"])
        return DQNReplay(obs=jnp.zeros((L, N, od), jnp.float32),
                         action=jnp.zeros((L, N), jnp.int32),
                         reward=jnp.zeros((L, N), jnp.float32),
                         next_obs=jnp.zeros((L, N, od), jnp.float32),
                         done=jnp.zeros((L, N), jnp.float32),
                         pos=jnp.zeros((L,), jnp.int32),
                         size=jnp.zeros((L,), jnp.int32))

    def pool_insert(self, pool: DQNReplay, obs, action, reward, next_obs, done):
        N = int(self._hp["buffer_size"])
        e = jnp.asarray(obs).shape[0]
        idx = (pool.pos + jnp.arange(e, dtype=jnp.int32)) % N
        put = lambda buf, val: buf.at[idx].set(jnp.asarray(val, buf.dtype))
        return pool._replace(
            obs=put(pool.obs, obs), action=put(pool.action, action),
            reward=put(pool.reward, reward), next_obs=put(pool.next_obs, next_obs),
            done=put(pool.done, done),
            pos=(pool.pos + e) % N,
            size=jnp.minimum(pool.size + e, N))

    def init(self, rng, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]):
        od, na = int(obs_spec.shape[-1]), int(self._hp["n_actions"])
        hidden = tuple(int(h) for h in self._hp["hidden"])
        rng, k = jax.random.split(rng)
        q = _mlp_init(k, (od,) + hidden + (na,))
        return DQNState(q=q, t_q=q, opt_q=(_zeros_like_tree(q), _zeros_like_tree(q)),
                        opt_count=jnp.int32(0), upd_count=jnp.int32(0), rng=rng)

    def act(self, state: DQNState, obs_batch, rng, mode: str, hp_traced=None):
        """Returns int32 INDICES (see A7), shape = obs_batch.shape[:-1]."""
        na = int(self._hp["n_actions"])
        qv = _mlp(state.q, obs_batch, self._lp)
        greedy = jnp.argmax(qv, axis=-1).astype(jnp.int32)
        if mode in (MODE_EVAL_DET, MODE_EVAL_MEAN):
            # For a value-based family there is no policy mean at all; eval_mean is reported
            # as the greedy column so the two-column eval protocol still has both entries.
            # Recorded here rather than silently aliased.
            return greedy
        if mode == MODE_WARMUP:
            return jax.random.randint(rng, greedy.shape, 0, na, dtype=jnp.int32)
        if mode in (MODE_EXPLORE, MODE_EVAL_STOCH):
            hpt = dict(hp_traced or {})
            eps = jnp.asarray(hpt.get("epsilon", self._hp["epsilon"]), jnp.float32)
            k_u, k_a = jax.random.split(rng)
            rand = jax.random.randint(k_a, greedy.shape, 0, na, dtype=jnp.int32)
            take_rand = jax.random.uniform(k_u, greedy.shape) < eps
            return jnp.where(take_rand, rand, greedy)
        raise ValueError("unknown mode %r" % mode)

    def update(self, state: DQNState, pool: DQNReplay, hp_traced=None):
        hp = self._hp
        gamma, lr = jnp.float32(hp["gamma"]), jnp.float32(hp["lr"])
        B, every = int(hp["batch_size"]), int(hp["target_every"])

        rng, k_idx = jax.random.split(state.rng)
        idx = jax.random.randint(k_idx, (B,), 0, jnp.maximum(pool.size, 1))
        o, a = pool.obs[idx], pool.action[idx]
        r, no, d = pool.reward[idx], pool.next_obs[idx], pool.done[idx]

        tq = jnp.max(_mlp(state.t_q, no, self._lp), axis=-1)
        y = jax.lax.stop_gradient(r + gamma * (1.0 - d) * tq)

        def td_loss(params):
            qv = _mlp(params, o, self._lp)
            qa = jnp.take_along_axis(qv, a[:, None], axis=-1)[:, 0]
            return jnp.mean((qa - y) ** 2), jnp.mean(qa)

        (loss, qm), g = jax.value_and_grad(td_loss, has_aux=True)(state.q)
        count = state.opt_count + 1
        q, oq = _adam(state.q, g, state.opt_q, count, lr)

        # Hard target refresh on a traced counter -> lax.cond, same reasoning as TD3's delay.
        upd_count = state.upd_count + 1
        t_q = jax.lax.cond((upd_count % every) == 0,
                           lambda _: q, lambda _: state.t_q, operand=None)

        return (DQNState(q=q, t_q=t_q, opt_q=oq, opt_count=count,
                         upd_count=upd_count, rng=rng),
                {"td_loss": loss, "q_mean": qm})

    def ckpt_payload(self, state: DQNState) -> Dict[str, Any]:
        return {"q": jax.device_get(state.q)}


def register(overwrite: bool = False):
    from .registry import register_algo
    register_algo("dqn", DQNAdapter, overwrite=overwrite)
