"""vmaxrl.algos_td3 -- TD3 (Fujimoto et al. 2018) as a NATIVELY PUBLIC AlgoAdapter.

Scope, stated honestly: this is a CONTRACT SKELETON carried to bit-level self-consistency,
not a tuned, benchmarked TD3.  It exists to answer one structural question -- does the
contract in api.py accept a second, DIFFERENTLY-SHAPED off-policy family without amendment?
-- and the answer it produces is evidence, not a leaderboard entry.  No throughput number,
no score, and no comparison against any published result is claimed anywhere.

WHAT IT EXERCISES THAT SAC AND PPO DO NOT
  * a DETERMINISTIC actor (no action distribution at all, so `eval_stoch` has no meaning
    beyond the exploration sampler -- the mode vocabulary has to degrade gracefully);
  * TWIN critics, i.e. an AlgoState whose critic branch is a 2-tuple rather than one tree;
  * a DELAYED actor update -- the first shipped family whose update() does different work on
    different calls.  That is the interesting one for the contract: "different work" must
    NOT become a python branch on traced data, so the delay is a lax.cond on a counter
    carried IN the state, and the compiled program is identical on every call.
  * target-policy smoothing, which consumes rng INSIDE update() -- SAC's update consumes
    none.  The fixed-order requirement therefore has teeth here.

Primitives (MLP, Adam, tree helpers) are imported from algos_ppo rather than copied: two
implementations of Adam in one package is exactly the drift the sync tool exists to prevent.
"""
from typing import Any, Dict, NamedTuple

import jax
import jax.numpy as jnp

from .algos_ppo import _adam, _mlp, _mlp_init, _zeros_like_tree, compute_dtype_of
from .api import (AlgoAdapter, Spec, STATIC, TRACED, MODE_WARMUP, MODE_EXPLORE,
                  MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH)


class Replay(NamedTuple):
    """Flat transition ring -- the SAC-shaped layout, deliberately, so the two off-policy
    families differ in mathematics and not in plumbing (amendment A2 lets each choose)."""
    obs: Any
    action: Any
    reward: Any
    next_obs: Any
    done: Any
    pos: Any
    size: Any


class TD3State(NamedTuple):
    actor: Any
    q1: Any
    q2: Any
    t_actor: Any
    t_q1: Any
    t_q2: Any
    opt_actor: Any
    opt_q1: Any
    opt_q2: Any
    opt_count: Any
    upd_count: Any        # drives the delayed actor update via lax.cond
    rng: Any


def _q(params, obs, act, lp=None):
    return jnp.squeeze(_mlp(params, jnp.concatenate([obs, act], axis=-1), lp), -1)


class TD3Adapter(AlgoAdapter):
    name = "td3"

    _STATIC_HP = ("buffer_size", "batch_size", "hidden", "lr", "gamma", "tau",
                  "policy_delay", "noise_clip", "learning_starts", "act_limit", "compute_dtype")
    _TRACED_HP = ("policy_noise", "explore_noise")

    DEFAULTS = dict(buffer_size=4096, batch_size=64, hidden=(64, 64), lr=3e-4,
                    gamma=0.99, tau=0.005, policy_delay=2, noise_clip=0.5,
                    learning_starts=0, act_limit=1.0,
                    policy_noise=0.2, explore_noise=0.1)

    def __init__(self):
        self._hp = {}
        self._obs_dim = None
        self._act_dim = None
        self._lp = None          # compute_dtype (work order B1); None is float32

    def hp_schema(self) -> Dict[str, str]:
        d = {k: STATIC for k in self._STATIC_HP}
        d.update({k: TRACED for k in self._TRACED_HP})
        return d

    def metrics_schema(self) -> Dict[str, str]:
        return {"q_loss": "loss", "actor_loss": "loss", "q_mean": "value"}

    def build(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]) -> None:
        self._hp = dict(self.DEFAULTS)
        self._hp.update({k: v for k, v in hp.items() if not k.startswith("_")})
        self._obs_dim = int(obs_spec.shape[-1])
        self._act_dim = int(act_spec.shape[-1])
        self._lp = compute_dtype_of(self._hp.get("compute_dtype"))
        if int(self._hp["batch_size"]) > int(self._hp["buffer_size"]):
            raise ValueError("TD3: batch_size %d exceeds buffer_size %d"
                             % (self._hp["batch_size"], self._hp["buffer_size"]))
        return None

    def learning_starts(self, hp) -> int:
        return int(self._hp["learning_starts"])

    def min_pool_size(self) -> int:
        return int(self._hp["batch_size"])

    def pool_size_after(self, total_env_steps: int) -> int:
        return min(int(total_env_steps), int(self._hp["buffer_size"]))

    def make_pool(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any], n_lanes: int):
        od, ad = int(obs_spec.shape[-1]), int(act_spec.shape[-1])
        L, N = int(n_lanes), int(self._hp["buffer_size"])
        return Replay(obs=jnp.zeros((L, N, od), jnp.float32),
                      action=jnp.zeros((L, N, ad), jnp.float32),
                      reward=jnp.zeros((L, N), jnp.float32),
                      next_obs=jnp.zeros((L, N, od), jnp.float32),
                      done=jnp.zeros((L, N), jnp.float32),
                      pos=jnp.zeros((L,), jnp.int32),
                      size=jnp.zeros((L,), jnp.int32))

    def pool_insert(self, pool: Replay, obs, action, reward, next_obs, done):
        """Insert a batch of E transitions at the cursor.  Branch-free: the write indices are
        computed modulo the ring size, so no python or lax branch depends on the data."""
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
        od, ad = int(obs_spec.shape[-1]), int(act_spec.shape[-1])
        hidden = tuple(int(h) for h in self._hp["hidden"])
        rng, k_a, k1, k2 = jax.random.split(rng, 4)
        actor = _mlp_init(k_a, (od,) + hidden + (ad,))
        q1 = _mlp_init(k1, (od + ad,) + hidden + (1,))
        q2 = _mlp_init(k2, (od + ad,) + hidden + (1,))
        return TD3State(actor=actor, q1=q1, q2=q2,
                        t_actor=actor, t_q1=q1, t_q2=q2,
                        opt_actor=(_zeros_like_tree(actor), _zeros_like_tree(actor)),
                        opt_q1=(_zeros_like_tree(q1), _zeros_like_tree(q1)),
                        opt_q2=(_zeros_like_tree(q2), _zeros_like_tree(q2)),
                        opt_count=jnp.int32(0), upd_count=jnp.int32(0), rng=rng)

    def act(self, state: TD3State, obs_batch, rng, mode: str, hp_traced=None):
        lim = jnp.float32(self._hp["act_limit"])
        mu = jnp.tanh(_mlp(state.actor, obs_batch, self._lp)) * lim
        if mode in (MODE_EVAL_DET, MODE_EVAL_MEAN):
            # A deterministic policy has no distribution, so its mean IS its action: the two
            # eval columns coincide by construction, exactly as they do for PPO's Gaussian
            # but for the opposite reason.
            return mu
        if mode == MODE_WARMUP:
            # Uniform, like SAC: TD3 is off-policy, so warmup data is valid data and the
            # reference implementations all use uniform pre-fill.
            return jax.random.uniform(rng, mu.shape, mu.dtype, -1.0, 1.0) * lim
        if mode in (MODE_EXPLORE, MODE_EVAL_STOCH):
            hpt = dict(hp_traced or {})
            sigma = jnp.asarray(hpt.get("explore_noise", self._hp["explore_noise"]),
                                jnp.float32)
            eps = jax.random.normal(rng, mu.shape, mu.dtype)
            return jnp.clip(mu + sigma * eps, -lim, lim)
        raise ValueError("unknown mode %r" % mode)

    def update(self, state: TD3State, pool: Replay, hp_traced=None):
        hp = self._hp
        hpt = dict(hp_traced or {})
        pnoise = jnp.asarray(hpt.get("policy_noise", hp["policy_noise"]), jnp.float32)
        gamma, tau = jnp.float32(hp["gamma"]), jnp.float32(hp["tau"])
        lr = jnp.float32(hp["lr"])
        nclip, lim = jnp.float32(hp["noise_clip"]), jnp.float32(hp["act_limit"])
        B, delay = int(hp["batch_size"]), int(hp["policy_delay"])
        lp = self._lp

        # ---- sampling: the algorithm's own rng, in a FIXED order -----------------------
        rng, k_idx, k_smooth = jax.random.split(state.rng, 3)
        hi = jnp.maximum(pool.size, 1)
        idx = jax.random.randint(k_idx, (B,), 0, hi)
        o, a = pool.obs[idx], pool.action[idx]
        r, no, d = pool.reward[idx], pool.next_obs[idx], pool.done[idx]

        # ---- target with policy smoothing ---------------------------------------------
        noise = jnp.clip(jax.random.normal(k_smooth, a.shape) * pnoise, -nclip, nclip)
        na = jnp.clip(jnp.tanh(_mlp(state.t_actor, no, lp)) * lim + noise, -lim, lim)
        tq = jnp.minimum(_q(state.t_q1, no, na, lp), _q(state.t_q2, no, na, lp))
        y = jax.lax.stop_gradient(r + gamma * (1.0 - d) * tq)

        def q_loss(params):
            p1, p2 = params
            e1, e2 = _q(p1, o, a, lp) - y, _q(p2, o, a, lp) - y
            return jnp.mean(e1 ** 2) + jnp.mean(e2 ** 2), jnp.mean(_q(p1, o, a, lp))

        (ql, qm), (g1, g2) = jax.value_and_grad(q_loss, has_aux=True)((state.q1, state.q2))
        count = state.opt_count + 1
        q1, oq1 = _adam(state.q1, g1, state.opt_q1, count, lr)
        q2, oq2 = _adam(state.q2, g2, state.opt_q2, count, lr)

        # ---- DELAYED actor update ------------------------------------------------------
        # lax.cond, NOT a python `if`: the delay depends on a traced counter, so a python
        # branch would bake one arm into the compiled program and silently make the delay a
        # no-op (or a permanent skip) depending on the value at trace time.
        def actor_loss(pa):
            return -jnp.mean(_q(q1, o, jnp.tanh(_mlp(pa, o, lp)) * lim, lp))

        # THE ACTOR IS ON ITS OWN ADAM CLOCK, AND THAT IS NOT A DETAIL (H6, 2026-08-12).
        # `_adam` takes the bias-correction index `count` as an argument, and its docstring
        # explains the choice as "passed in rather than stored per-tree so all three parameter
        # groups advance on the same clock".  That is right for PPO, where every group steps on
        # every minibatch.  It is WRONG here, and this family is the one that breaks the
        # assumption: the actor steps once every `policy_delay` calls, so after N updates it
        # has taken N//delay steps, not N.
        # Reference TD3 (Fujimoto et al. 2018) holds a SEPARATE optimizer for the actor and
        # calls step() on it only inside the `total_it % policy_freq == 0` block, so its
        # internal counter is the ACTOR-update count.  Feeding it `count` instead inflates t in
        # (1-b1^t) and (1-b2^t), which UNDER-corrects the first steps: measured on this tree at
        # policy_delay=2, the first actor update came out 25.6% short of the reference step and
        # was still 14.7% short by the fourth (measured by an internal probe; the RATIO it
        # found is re-derived from Adam's closed form, and pinned, in the shipped test below).
        # `upd_count // delay` IS the actor-update index exactly -- upd_count is already
        # incremented, delay is STATIC, and this branch only runs when delay divides it -- so
        # the fix needs no new state field.  test_actor_adam_rides_the_actor_clock pins it.
        # (upd_count is hoisted above the two branch bodies because they now close over it.)
        upd_count = state.upd_count + 1
        actor_count = upd_count // delay

        def do_actor(_):
            al, ga = jax.value_and_grad(actor_loss)(state.actor)
            na_, oa_ = _adam(state.actor, ga, state.opt_actor, actor_count, lr)
            pol = lambda p, tp: jax.tree.map(lambda x, y: tau * x + (1.0 - tau) * y, p, tp)
            return na_, oa_, al, pol(na_, state.t_actor), pol(q1, state.t_q1), pol(q2, state.t_q2)

        def skip(_):
            return (state.actor, state.opt_actor, jnp.float32(0.0),
                    state.t_actor, state.t_q1, state.t_q2)

        actor, oa, aloss, t_actor, t_q1, t_q2 = jax.lax.cond(
            (upd_count % delay) == 0, do_actor, skip, operand=None)

        new = TD3State(actor=actor, q1=q1, q2=q2, t_actor=t_actor, t_q1=t_q1, t_q2=t_q2,
                       opt_actor=oa, opt_q1=oq1, opt_q2=oq2,
                       opt_count=count, upd_count=upd_count, rng=rng)
        return new, {"q_loss": ql, "actor_loss": aloss, "q_mean": qm}

    def ckpt_payload(self, state: TD3State) -> Dict[str, Any]:
        return {"actor": jax.device_get(state.actor),
                "q1": jax.device_get(state.q1), "q2": jax.device_get(state.q2)}


def register(overwrite: bool = False):
    from .registry import register_algo
    register_algo("td3", TD3Adapter, overwrite=overwrite)
