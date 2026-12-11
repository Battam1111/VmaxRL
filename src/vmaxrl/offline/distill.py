"""One-step student distilled from a frozen behaviour flow (the FQL route).

    mu_omega(s, z): an MLP over [s, z], z ~ N(0, I) of the (flattened chunk) action shape.

    target  = sg( Euler_N(v_teacher, s, z) )      N-step unguided sampler of flow.py, with
                                                  its final clip (FQL's compute_flow_actions)
    L_distill = mean over batch and action dims of (mu_omega(s, z) - target)^2
    L_Q       = - mean_b  Qmean(s, clip(mu_omega(s, z), -1, 1))
                Qmean = mean of the two critic heads (FQL's actor Q); with normalize_q_loss
                L_Q is multiplied by sg(1 / mean_b |Qmean|) (FQL's option)
    L = L_distill + q_weight * L_Q

q_weight = 0 (the default) is pure one-step distillation and the critic is never read.
With q_weight > 0 the student also climbs a frozen critic, as FQL's one-step policy does;
FQL writes its actor loss as alpha * L_distill + L_Q, which is this loss times alpha with
q_weight = 1 / alpha.  The teacher and critic parameters arrive through `aux`, are never
differentiated and never updated here; in a lane-vmapped run each lane reads its own.

SAMPLING.  student_sample is the one-step analogue of euler_sample: a = mu(s, z), plus
w * grad_a Q(s, clip(a)) when guided, then the final clip.  A Python w == 0 or q_fn=None
skips the gradient; a traced w = 0.0 adds an exact zero, so both give the unguided bits.
"""
from typing import NamedTuple, Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

from .flow import Learner, _guided, adam, apply_adam, euler_sample, velocity_fn
from .iql import q_fn as critic_q_fn
from .nets import MLP, compute_dtype_of

DISTILL_TAG = 13


class DistillConfig(NamedTuple):
    obs_dim: int
    act_dim: int
    horizon: int = 1
    hidden_dims: Sequence[int] = (512, 512, 512, 512)
    layer_norm: bool = False
    compute_dtype: Optional[str] = "float32"
    normalize_q_loss: bool = False

    @property
    def action_dim(self):
        return self.horizon * self.act_dim


class OneStepActor(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, obs, z):
        return MLP(tuple(self.hidden_dims), self.action_dim, self.layer_norm,
                   self.dtype)(jnp.concatenate([obs, z], axis=-1))


class DistillState(NamedTuple):
    params: dict
    opt_state: tuple
    step: jnp.ndarray


def student_net(cfg):
    return OneStepActor(tuple(cfg.hidden_dims), cfg.action_dim, cfg.layer_norm,
                        compute_dtype_of(cfg.compute_dtype))


def student_fn(cfg, params):
    net = student_net(cfg)
    return lambda obs, z: net.apply(params, obs, z)


def distill_init(cfg, key, hp=None):
    params = student_net(cfg).init(key, jnp.zeros((1, cfg.obs_dim)),
                                   jnp.zeros((1, cfg.action_dim)))
    return DistillState(params, adam().init(params), jnp.zeros((), jnp.int32))


def teacher_targets(teacher_cfg, teacher_params, obs, z):
    return jax.lax.stop_gradient(
        euler_sample(velocity_fn(teacher_cfg, teacher_params), obs, z,
                     teacher_cfg.flow_steps, clip_final=True))


def distill_loss(cfg, params, obs, z, target, q_weight=None, q=None):
    mu = student_net(cfg).apply(params, obs, z)
    d_loss = jnp.mean((mu - target) ** 2)
    info = {"distill_loss": d_loss}
    if q is None:
        return d_loss, info
    qv = q(obs, jnp.clip(mu, -1.0, 1.0))
    q_loss = -jnp.mean(qv)
    if cfg.normalize_q_loss:
        q_loss = jax.lax.stop_gradient(1.0 / jnp.mean(jnp.abs(qv))) * q_loss
    info["q_loss"] = q_loss
    return d_loss + q_weight * q_loss, info


def distill_update(cfg, teacher_cfg, critic_cfg, state, batch, key, hp, aux):
    """One step.  hp: {"lr"} plus {"q_weight"} when a critic is configured.
    aux: {"teacher": flow params} plus {"critic": IQL critic params} when critic_cfg."""
    obs = batch["observations"]
    z = jax.random.normal(key, (obs.shape[0], cfg.action_dim))
    target = teacher_targets(teacher_cfg, aux["teacher"], obs, z)
    q = None if critic_cfg is None else critic_q_fn(critic_cfg, aux["critic"], "mean")
    (_, info), grads = jax.value_and_grad(
        lambda p: distill_loss(cfg, p, obs, z, target, hp.get("q_weight"), q),
        has_aux=True)(state.params)
    params, opt_state = apply_adam(state.params, state.opt_state, grads, hp["lr"])
    return DistillState(params, opt_state, state.step + 1), info


def student_sample(mu_fn, obs, z, q_fn=None, guidance_scale=0.0, clip_final=True):
    """One-step sampling; see the module docstring."""
    a = mu_fn(obs, z)
    if _guided(q_fn, guidance_scale):
        g = jax.grad(lambda x: jnp.sum(q_fn(obs, x)))(jnp.clip(a, -1.0, 1.0))
        a = a + guidance_scale * g
    if clip_final:
        a = jnp.clip(a, -1.0, 1.0)
    return a


def distill_learner(cfg, teacher_cfg, critic_cfg=None):
    """critic_cfg=None: pure distillation (aux = {"teacher"}); an IQLConfig: the q_weight
    term is built and aux must also carry {"critic"}."""
    if teacher_cfg.action_dim != cfg.action_dim or teacher_cfg.obs_dim != cfg.obs_dim:
        raise ValueError("student and teacher disagree on obs/action shape")
    return Learner("distill",
                   lambda key, hp: distill_init(cfg, key, hp),
                   lambda st, b, k, hp, aux: distill_update(cfg, teacher_cfg, critic_cfg,
                                                            st, b, k, hp, aux),
                   DISTILL_TAG, cfg)
