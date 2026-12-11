"""Behaviour-cloning flow policy (flow matching) and its Euler sampler, with optional
one-step-prediction Q guidance.

NOTATION.  s observation, a1 a data action (an action CHUNK of H steps flattened to H*A when
horizon H > 1), a0 ~ N(0, I) noise of the same shape, t ~ U[0, 1].

    a_t  = (1 - t) a0 + t a1                   linear interpolation path
    u    = a1 - a0                             its velocity
    L_BC = mean over batch, steps, action dims of valid * (v_theta(s, a_t, t) - u)^2

`valid` is the sequence mask of dataset.py (all ones when H = 1), so with H = 1 this is
FQL's `bc_flow_loss` and with H > 1 the Q-chunking one (both divide by B * H * A).

EULER SAMPLER, N steps, dt = 1/N, t_i = i/N, starting from a = noise:

    unguided   a <- a + v / N,                        v = v_theta(s, a, t_i)
    guided     a_hat = clip(a + (1 - t_i) sg(v), -1, 1)       one-step prediction of a1
               g     = grad_{a_hat} Q(s, a_hat)
               a <- a + (v + w g) / N
    finally    a <- clip(a, -1, 1)  (clip_final)

The update is written as (v + w g) / N, not (v + w g) * dt, so that w = 0 gives v / N, the
same floating-point operation as the unguided step: a traced w equal to 0.0 reproduces the
unguided samples bit for bit.  A Python w == 0 or q_fn=None never builds the gradient.
"""
from typing import NamedTuple, Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from .nets import MLP, compute_dtype_of, time_features

FLOW_TAG = 11


class FlowConfig(NamedTuple):
    obs_dim: int
    act_dim: int                       # per step; the network sees horizon * act_dim
    horizon: int = 1
    hidden_dims: Sequence[int] = (512, 512, 512, 512)
    layer_norm: bool = False
    time_embed_dim: int = 0
    flow_steps: int = 10
    compute_dtype: Optional[str] = "float32"

    @property
    def action_dim(self):
        return self.horizon * self.act_dim


class VelocityField(nn.Module):
    """v_theta(s, a_t, t): an MLP over [s, a_t, time features]."""
    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    time_embed_dim: int = 0
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, obs, x_t, t):
        h = jnp.concatenate([obs, x_t, time_features(t, self.time_embed_dim)], axis=-1)
        return MLP(tuple(self.hidden_dims), self.action_dim, self.layer_norm, self.dtype)(h)


class FlowState(NamedTuple):
    params: dict
    opt_state: tuple
    step: jnp.ndarray


def velocity_net(cfg):
    return VelocityField(tuple(cfg.hidden_dims), cfg.action_dim, cfg.layer_norm,
                         cfg.time_embed_dim, compute_dtype_of(cfg.compute_dtype))


def velocity_fn(cfg, params):
    """(obs, a, t) -> v, closing over params."""
    net = velocity_net(cfg)
    return lambda obs, a, t: net.apply(params, obs, a, t)


def adam():
    """Adam without the learning rate; the learner scales by -lr itself so that lr can be a
    traced per-lane value.  -lr * update is exactly optax.adam(lr)'s last step."""
    return optax.scale_by_adam()


def apply_adam(params, opt_state, grads, lr):
    upd, opt_state = adam().update(grads, opt_state, params)
    upd = jax.tree_util.tree_map(lambda u: -lr * u, upd)
    return optax.apply_updates(params, upd), opt_state


def flatten_actions(batch):
    a = batch["actions"]
    return a.reshape(a.shape[0], -1)


def flow_init(cfg, key, hp=None):
    net = velocity_net(cfg)
    params = net.init(key, jnp.zeros((1, cfg.obs_dim)), jnp.zeros((1, cfg.action_dim)),
                      jnp.zeros((1, 1)))
    return FlowState(params, adam().init(params), jnp.zeros((), jnp.int32))


def flow_loss(cfg, params, batch, key):
    obs = batch["observations"]
    a1 = flatten_actions(batch)
    b = a1.shape[0]
    k_x, k_t = jax.random.split(key)
    a0 = jax.random.normal(k_x, a1.shape)
    t = jax.random.uniform(k_t, (b, 1))
    a_t = (1.0 - t) * a0 + t * a1
    u = a1 - a0
    pred = velocity_net(cfg).apply(params, obs, a_t, t)
    err = jnp.reshape((pred - u) ** 2, (b, cfg.horizon, cfg.act_dim))
    return jnp.mean(err * batch["valid"][..., None])


def flow_update(cfg, state, batch, key, hp, aux=None):
    """One gradient step.  hp: {"lr": scalar}.  aux is unused (the flow reads nothing but
    its own parameters and the data)."""
    loss, grads = jax.value_and_grad(lambda p: flow_loss(cfg, p, batch, key))(state.params)
    params, opt_state = apply_adam(state.params, state.opt_state, grads, hp["lr"])
    return FlowState(params, opt_state, state.step + 1), {"bc_flow_loss": loss}


def _guided(q_fn, guidance_scale):
    if q_fn is None:
        return False
    if isinstance(guidance_scale, (int, float)) and guidance_scale == 0:
        return False
    return True


def euler_sample(v_fn, obs, noise, n_steps=10, q_fn=None, guidance_scale=0.0,
                 clip_final=True):
    """N-step Euler integration of the flow from `noise`; see the module docstring.

    v_fn(obs, a, t) -> velocity; q_fn(obs, a) -> (B,) Q values (only its gradient in `a` is
    used).  guidance_scale may be a Python number or a traced scalar."""
    a = noise
    guided = _guided(q_fn, guidance_scale)
    if guided:
        grad_q = jax.grad(lambda s, x: jnp.sum(q_fn(s, x)), argnums=1)
    for i in range(n_steps):
        t = jnp.full((*noise.shape[:-1], 1), i / n_steps, dtype=noise.dtype)
        v = v_fn(obs, a, t)
        if guided:
            a_hat = jnp.clip(a + (1.0 - t) * jax.lax.stop_gradient(v), -1.0, 1.0)
            g = grad_q(obs, a_hat)
            a = a + (v + guidance_scale * g) / n_steps
        else:
            a = a + v / n_steps
    if clip_final:
        a = jnp.clip(a, -1.0, 1.0)
    return a


def flow_sample(cfg, params, obs, noise, q_fn=None, guidance_scale=0.0, clip_final=True,
                n_steps=None):
    return euler_sample(velocity_fn(cfg, params), obs, noise,
                        cfg.flow_steps if n_steps is None else n_steps,
                        q_fn, guidance_scale, clip_final)


class Learner(NamedTuple):
    """What the lane trainer runs: init(key, hp) -> state; update(state, batch, key, hp, aux)
    -> (state, metrics).  `tag` separates the learner's random stream from the batch
    stream and from the other learners' (dataset.BATCH_TAG is 1)."""
    name: str
    init: object
    update: object
    tag: int
    cfg: object


def bc_flow_learner(cfg):
    return Learner("bc_flow",
                   lambda key, hp: flow_init(cfg, key, hp),
                   lambda st, b, k, hp, aux=None: flow_update(cfg, st, b, k, hp, aux),
                   FLOW_TAG, cfg)
