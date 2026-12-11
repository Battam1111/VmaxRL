"""Implicit Q-learning critic: two Q networks, their Polyak target, and an expectile value.

Notation as in OGBench's IQL agent, with the sequence batch of dataset.py (H = horizon;
H = 1 is OGBench's one-step case, H > 1 scores a whole action chunk a = a_{t:t+H}):

    L2_kappa(u) = |kappa - 1(u < 0)| u^2
    L_V = mean_b  valid_b * L2_kappa( min_i Qbar_i(s, a) - V_psi(s) )
    y   = R + gamma^H * mask * sg(V_psi(s'))
          R    = rewards[..., -1]   the discounted H-step sum (float64-exact, dataset.py)
          mask = masks[..., -1],  s' = next_observations[..., -1]
    L_Q = mean_b  valid_b * sum_i (Q_i(s, a) - y)^2
    valid_b = valid[..., -1]  (all ones for H = 1, so the means are OGBench's plain means)

One Adam step on L_V + L_Q over {critic, value} together (OGBench's single optimizer; the
two parameter sets are disjoint and Adam is per parameter, so this equals two separate
steps), then the target follows the NEW critic:

    Qbar <- tau * Q + (1 - tau) * Qbar          (OGBench writes p * tau + tp * (1 - tau))

The critic never reads the flow policy's parameters and the flow never reads the critic's:
the two are trained independently (one behaviour flow per domain can serve every task's
critic) and only meet at sampling time, through euler_sample's q_fn.
"""
from typing import NamedTuple, Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

from .flow import Learner, adam, apply_adam, flatten_actions
from .nets import MLP, compute_dtype_of

IQL_TAG = 12


class IQLConfig(NamedTuple):
    obs_dim: int
    act_dim: int
    horizon: int = 1
    discount: float = 0.999
    hidden_dims: Sequence[int] = (512, 512, 512, 512)
    layer_norm: bool = True
    compute_dtype: Optional[str] = "float32"

    @property
    def action_dim(self):
        return self.horizon * self.act_dim


class DoubleQ(nn.Module):
    hidden_dims: Sequence[int]
    layer_norm: bool = True
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, obs, actions):
        x = jnp.concatenate([obs, actions], axis=-1)
        q1 = MLP(tuple(self.hidden_dims), 1, self.layer_norm, self.dtype)(x)[..., 0]
        q2 = MLP(tuple(self.hidden_dims), 1, self.layer_norm, self.dtype)(x)[..., 0]
        return jnp.stack([q1, q2])


class ValueNet(nn.Module):
    hidden_dims: Sequence[int]
    layer_norm: bool = True
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, obs):
        return MLP(tuple(self.hidden_dims), 1, self.layer_norm, self.dtype)(obs)[..., 0]


class IQLState(NamedTuple):
    params: dict            # {"critic": ..., "value": ...}
    target_critic: dict
    opt_state: tuple
    step: jnp.ndarray


def _nets(cfg):
    dt = compute_dtype_of(cfg.compute_dtype)
    return (DoubleQ(tuple(cfg.hidden_dims), cfg.layer_norm, dt),
            ValueNet(tuple(cfg.hidden_dims), cfg.layer_norm, dt))


def q_fn(cfg, critic_params, reduce="mean"):
    """(obs, a) -> (B,) Q, closing over critic params.  reduce: "mean" (FQL's actor Q) or
    "min" (the pessimistic pair minimum)."""
    critic, _ = _nets(cfg)

    def f(obs, a):
        qs = critic.apply(critic_params, obs, a)
        return jnp.mean(qs, axis=0) if reduce == "mean" else jnp.min(qs, axis=0)
    return f


def value_fn(cfg, value_params):
    _, value = _nets(cfg)
    return lambda obs: value.apply(value_params, obs)


def expectile_loss(diff, expectile):
    """|kappa - 1(diff < 0)| * diff^2, elementwise (OGBench: weight kappa where diff >= 0)."""
    weight = jnp.where(diff >= 0, expectile, 1.0 - expectile)
    return weight * diff ** 2


def iql_init(cfg, key, hp=None):
    critic, value = _nets(cfg)
    k_q, k_v = jax.random.split(key)
    obs = jnp.zeros((1, cfg.obs_dim))
    act = jnp.zeros((1, cfg.action_dim))
    params = {"critic": critic.init(k_q, obs, act), "value": value.init(k_v, obs)}
    return IQLState(params, params["critic"], adam().init(params), jnp.zeros((), jnp.int32))


def iql_losses(cfg, params, target_critic, batch, expectile):
    critic, value = _nets(cfg)
    obs = batch["observations"]
    act = flatten_actions(batch)
    valid = batch["valid"][:, -1]
    q_bar = jnp.min(critic.apply(target_critic, obs, act), axis=0)
    v = value.apply(params["value"], obs)
    value_loss = jnp.mean(expectile_loss(q_bar - v, expectile) * valid)

    next_v = jax.lax.stop_gradient(
        value.apply(params["value"], batch["next_observations"][:, -1]))
    y = batch["rewards"][:, -1] + (cfg.discount ** cfg.horizon) * batch["masks"][:, -1] * next_v
    q1, q2 = critic.apply(params["critic"], obs, act)
    critic_loss = jnp.mean(((q1 - y) ** 2 + (q2 - y) ** 2) * valid)
    return value_loss + critic_loss, {"value_loss": value_loss, "critic_loss": critic_loss,
                                      "v_mean": jnp.mean(v), "q_mean": jnp.mean(q1)}


def target_update(params, target, tau):
    return jax.tree_util.tree_map(lambda p, tp: p * tau + tp * (1.0 - tau), params, target)


def iql_update(cfg, state, batch, key, hp, aux=None):
    """One IQL step.  hp: {"lr", "expectile", "tau"} (scalars, traced per lane).  key and
    aux are unused: the update is deterministic given the batch."""
    (_, info), grads = jax.value_and_grad(
        lambda p: iql_losses(cfg, p, state.target_critic, batch, hp["expectile"]),
        has_aux=True)(state.params)
    params, opt_state = apply_adam(state.params, state.opt_state, grads, hp["lr"])
    target = target_update(params["critic"], state.target_critic, hp["tau"])
    return IQLState(params, target, opt_state, state.step + 1), info


def iql_learner(cfg):
    return Learner("iql",
                   lambda key, hp: iql_init(cfg, key, hp),
                   lambda st, b, k, hp, aux=None: iql_update(cfg, st, b, k, hp, aux),
                   IQL_TAG, cfg)
