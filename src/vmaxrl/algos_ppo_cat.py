"""vmaxrl.algos_ppo_cat -- PPO with a CATEGORICAL policy (discrete actions), family `ppo_cat`.

PORTED.  The reference is purejaxrl's `purejaxrl/ppo_minigrid.py` at commit
31756b197773a52db763fdbe6d635e4b46522a73 (https://github.com/luchris429/purejaxrl, Apache-2.0,
Copyright 2023 Chris Lu).  The ONE UPDATE is written to match that file operation for operation,
so that, fed the same rollout, the same parameters and the same key, the two produce the same
new parameters bit for bit (tests/test_ppo_cat.py, TestAlignPurejaxrl; runs where purejaxrl
and its dependencies are installed):

    purejaxrl                                   here
    ActorCritic: two tanh MLPs 64-64, kernels   same layer list and the same parameter tree
      orthogonal(sqrt 2 | 0.01 | 1.0), biases 0   {"params": {"Dense_0": {...}, ...}}, so the
                                                optimizer walks the leaves in the same order
    distrax.Categorical log_prob / entropy      logp_from_lsm / entropy_from_lsm: distrax
                                                0.1.5's own expressions, its custom_jvp
                                                included, on ONE normalisation of the logits
                                                shared by both (as the distribution object is)
    GAE: reverse scan, gamma * lambda folded    gae_next: the same expression; gamma and lambda
      as one Python constant                      are Python floats, so gamma*lambda is folded
                                                  the same way
    per-minibatch advantage normalisation       algos_ppo._normalize_adv (the same expression)
    clipped surrogate, clipped value loss       algos_ppo._clip_surrogate + the same value clip
    optax.chain(clip_by_global_norm(0.5),       the same optax chain; learning-rate annealing
      adam(lr | linear schedule, eps=1e-5))       is OFF unless total_updates is given, and then
                                                  uses purejaxrl's linear_schedule expression
    one epoch: split(rng) -> permutation ->     the same key chain (the epoch carries rng and
      take -> reshape(n_mb, -1) -> scan           splits it once per epoch); minibatches are
                                                  gathered row for row in the same order

WHAT DIFFERS, ON PURPOSE.
  * The value and log-probability of the behaviour policy are RECOMPUTED at update time from
    the stored (obs, action) under the parameters the update starts from (amendment A1: the
    pool holds what pool_insert is given; see algos_ppo.py).  The recomputation runs row by
    row over the time axis (lax.map), i.e. with the same (n_envs, obs_dim) shape purejaxrl
    computes them with during collection, and gives the same bits (on GPU: at matmul precision
    "highest"; at jax's default, TF32, two different programs may get different product
    kernels, measured up to 5.1e-4 apart on the relay 4090).  purejaxrl evaluates the
    LAST bootstrap value outside its collection loop; evaluated inside the row loop it can
    round one float32 ULP apart (measured on CPU: 4 of 4 values, 5.96e-8), so a whole
    update() fed raw observations agrees with purejaxrl to ~1e-7, while the update fed the
    same statistics is bit for bit.
  * The bootstrap value of row t is V(next_obs_t), the successor stored by pool_insert, not
    the value of row t+1 (which after an autoreset belongs to the NEXT episode).  When every
    reset follows a done (no truncation), next_obs_t IS obs_{t+1} and the two are the same
    number; purejaxrl's environments count the time limit as done, so its rollouts are of
    that kind.
  * Observations are stored as the environment emits them (uint8 for maze_pool) and turned
    into float32 when used; storing them as float32 instead gives the same bits
    (obs_store="float32", tested).
  * Sampling an action uses jax.random.categorical on the logits (distrax samples from the
    normalised logits); sampling is not part of an update.

THE UPDATE CADENCE (amendment A12).  update_every_iters() returns rollout_len: the runner
(vmaxrl.session) calls update() exactly once per rollout_len iterations, on a buffer holding
exactly the experience collected since the previous update.  engine.run reads A12 too since
work order P (2026-10-05): one update() call per rollout_len iterations, utd not used.

TRACED: clip_coef and ent_coef.  When a traced value is folded into the program as a constant
the compiler may simplify around it, so traced and folded agree to within 1e-6 after one
update, not necessarily bit for bit (driver's rule, 2026-10-05).

OTHER SETTINGS.  gamma=1.0 (undiscounted) is accepted as any other float; clip_vloss=False
turns purejaxrl's value clipping off (value loss 0.5 * mean((V - target)^2)); both are tested.
METRICS, per update and lane, each the mean over the update's gradient steps: total_loss,
v_loss, pg_loss, entropy, approx_kl, clip_frac, and grad_norm (the global gradient norm before
clip_by_global_norm).  Recording them does not change training: a lane grid whose update
drops every metric reaches the same state bit for bit (tests/test_session.py,
TestMetricsDoNotTouchTraining).

THE NETWORK (work order K4, 2026-10-06).  Three static settings choose it; their defaults
give the network above, and with them every program of this family is the one it was before
K4 (tests/test_existing_programs_unchanged.py, TestPpoCatProgramsUnchanged).
  torso        "mlp" (default): purejaxrl's two tanh MLPs, `hidden` wide.
               "cnn": a convolutional torso for maze_pool's grid image, written after the
               agent of jaxued's maze example maze_dr (examples directory, commit 0f8f128,
               lines 280-309) without
               its LSTM: cnn_layers 3x3 convolutions (stride 1, VALID padding, cnn_channels
               channels each, ReLU after each), flattened, the rest of the observation (the
               direction one-hot, and the remaining-steps byte if the environment adds it)
               appended, then one dense layer cnn_fc wide with ReLU and the output layer.
               Defaults are jaxued's: 1 layer, 16 channels, 32 wide.  Initialisation as
               jaxued's: convolutions flax's default (lecun_normal kernel, zero bias), dense
               layers orthogonal(2), policy output orthogonal(0.01), value output orthogonal(1).
  onehot_obs   None (default) follows the torso: on for "cnn", off for "mlp".  On: each of the
               image's code channels is replaced by the one-hot of its value over the codes
               of `onehot_values` (one tuple per channel), inside the forward pass only; the
               pool keeps the stored bytes.  onehot_values None takes the values maze_pool
               can show (MAZE_CHANNEL_VALUES: object, colour, state), and only when
               image_shape is inferred from maze_pool's layout; with image_shape given by hand
               onehot_values must be given too.  The rest of the observation is read as
               maze_pool's: the direction one-hot as stored (no factor) and, if present, the
               remaining-steps byte divided by 255 (its storage range); obs_scale does not
               apply on this path.  Works for both torsos.
  share_torso  False (default): the policy and the value each have their own convolutional
               torso, as the MLP's actor and critic are two networks.  True: one torso feeds
               both heads, jaxued's structure.  Only for "cnn".
The image's place in the flat observation comes from `image_shape` (H, W, C): by default it
is inferred from maze_pool's layout, obs_dim = H*W*3 + 4 (+ 1 with time_in_obs) with H == W;
give it for a grid that is not square.  `obs_scale` multiplies the raw input (image and rest)
when onehot_obs is off, as before K4.
"""
from typing import Any, Dict, NamedTuple

import numpy as np
import jax
import jax.custom_batching
import jax.numpy as jnp

from .api import (AlgoAdapter, Spec, STATIC, TRACED, MODE_WARMUP, MODE_EXPLORE,
                  MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH)
from .algos_ppo import _normalize_adv, _clip_surrogate, compute_dtype_of, lowp_matmul


class Rollout(NamedTuple):
    """Time-major on-policy buffer: obs/next_obs (T, E, obs_dim) in the storage dtype,
    action (T, E) int32, reward/done (T, E) float32, pos/size scalars (as in algos_ppo)."""
    obs: Any
    action: Any
    reward: Any
    next_obs: Any
    done: Any
    pos: Any
    size: Any


class PPOCatState(NamedTuple):
    params: Any        # {"params": {"Dense_i": {"kernel", "bias"}}}, purejaxrl's layout
    opt_state: Any     # optax state of the chain
    n_updates: Any     # int32, update() calls so far
    rng: Any


# ======================================================================================
# An optimization barrier that also works under vmap (jax 0.4.35 has no batching rule for
# lax.optimization_barrier; the barrier is the identity element by element, so the batched
# array goes through it unchanged).
# ======================================================================================
@jax.custom_batching.custom_vmap
def _barrier(x):
    return jax.lax.optimization_barrier(x)


@_barrier.def_vmap
def _barrier_vmap(axis_size, in_batched, x):
    return _barrier(x), in_batched[0]


# ======================================================================================
# The categorical distribution, as distrax 0.1.5 computes it.
# ======================================================================================
@jax.custom_jvp
def _multiply_no_nan(x, y):
    dtype = jnp.result_type(x, y)
    return jnp.where(y == 0, jnp.zeros((), dtype=dtype), x * y)


@_multiply_no_nan.defjvp
def _multiply_no_nan_jvp(primals, tangents):
    x, y = primals
    x_dot, y_dot = tangents
    primal_out = _multiply_no_nan(x, y)
    tangent_out = y * x_dot + x * y_dot
    return primal_out, tangent_out


def logp_from_lsm(lsm, action):
    """distrax Categorical.log_prob, given the NORMALISED logits lsm = log_softmax(logits)
    that distrax stores at construction."""
    n = lsm.shape[-1]
    one_hot = jax.nn.one_hot(action, n, dtype=lsm.dtype)
    outside = jnp.logical_or(action < 0, action > n - 1)
    return jnp.where(outside, -jnp.inf, jnp.sum(_multiply_no_nan(lsm, one_hot), axis=-1))


def entropy_from_lsm(lsm):
    """distrax Categorical.entropy, given the normalised logits (it normalises them once more)."""
    log_probs = jax.nn.log_softmax(lsm)
    p = jnp.exp(log_probs)
    x = jnp.where(p == 0, 0.0, log_probs)
    return -jnp.sum(x * p, axis=-1)


def cat_logp(logits, action):
    """log pi(action) for a categorical over the last axis; action holds integer indices."""
    return logp_from_lsm(jax.nn.log_softmax(logits, axis=-1), action)


def cat_entropy(logits):
    """Entropy of a categorical over the last axis."""
    return entropy_from_lsm(jax.nn.log_softmax(logits, axis=-1))


# ======================================================================================
# Network: purejaxrl's ActorCritic, as plain functions over flax's parameter layout.
# ======================================================================================
def _dense(layer, x, lp=None):
    """lp: the bfloat16 mode of the static hp compute_dtype (algos_ppo.compute_dtype_of);
    None (float32) is purejaxrl's product, unchanged."""
    if lp is not None:
        y = lowp_matmul(x, layer["kernel"])
        return y + jnp.reshape(layer["bias"], (1,) * (y.ndim - 1) + (-1,))
    y = jax.lax.dot_general(x, layer["kernel"], (((x.ndim - 1,), (0,)), ((), ())))
    return y + jnp.reshape(layer["bias"], (1,) * (y.ndim - 1) + (-1,))


def _mlp(layers, x, lp=None):
    if lp is not None:
        for layer in layers[:-1]:
            x = jnp.tanh(_dense(layer, x, lp)).astype(lp)
        return _dense(layers[-1], x, lp)
    for layer in layers[:-1]:
        x = jnp.tanh(_dense(layer, x))
    return _dense(layers[-1], x)


def _split_layers(params, n_hidden):
    p = params["params"]
    k = n_hidden + 1
    return ([p["Dense_%d" % i] for i in range(k)],
            [p["Dense_%d" % i] for i in range(k, 2 * k)])


def policy_value(params, x, n_hidden, lp=None):
    """ActorCritic.__call__ in its own order: actor layers, the normalised logits (what
    distrax.Categorical stores), then the critic.  -> (lsm, value).  The order matters for
    gradients: a value used twice accumulates its two cotangents in program order."""
    actor, critic = _split_layers(params, n_hidden)
    lsm = jax.nn.log_softmax(_mlp(actor, x, lp), axis=-1)
    value = jnp.squeeze(_mlp(critic, x, lp), axis=-1)
    return lsm, value


def init_params(key, obs_dim, n_actions, hidden=(64, 64)):
    """Orthogonal kernels (gain sqrt 2 for hidden layers, 0.01 policy head, 1.0 value head),
    zero biases; actor layers first, then critic, as flax's compact module creates them."""
    from jax.nn.initializers import orthogonal
    hidden = tuple(int(h) for h in hidden)
    sizes_a = (obs_dim,) + hidden + (n_actions,)
    sizes_c = (obs_dim,) + hidden + (1,)
    gains_a = [np.sqrt(2)] * len(hidden) + [0.01]
    gains_c = [np.sqrt(2)] * len(hidden) + [1.0]
    specs = ([(sizes_a[i], sizes_a[i + 1], gains_a[i]) for i in range(len(hidden) + 1)]
             + [(sizes_c[i], sizes_c[i + 1], gains_c[i]) for i in range(len(hidden) + 1)])
    keys = jax.random.split(key, len(specs))
    p = {}
    for i, ((din, dout, g), k) in enumerate(zip(specs, keys)):
        p["Dense_%d" % i] = {"kernel": orthogonal(float(g))(k, (din, dout), jnp.float32),
                             "bias": jnp.zeros((dout,), jnp.float32)}
    return {"params": p}


# ======================================================================================
# The convolutional torso (torso="cnn"), after jaxued's maze_dr example without its LSTM.
# ======================================================================================
# The values each image channel of maze_pool's observation can take (envs_taskpool.MazePoolEnv
# ._obs, from the carried maze _vendor/jaxued_maze.py):
#   object  empty 1, wall 2, goal 8 (OBJECT_TO_INDEX, lines 58, 59, 65; make_maze_map, lines
#           213, 214, 218; the padding around the grid is wall, line 223), agent 10 (drawn in
#           by get_full_obs_image, line 260; the partial view does not draw it, line 289)
#   colour  0 for empty (line 213) and for the agent (red, lines 71, 260), green 1 for the goal
#           (lines 72, 218), grey 5 for a wall (lines 76, 214)
#   state   0 everywhere (lines 213, 214, 218) but on the agent's cell, which holds its
#           direction 0..3 (line 260; step_agent keeps it modulo 4)
# tests/test_ppo_cat.py, TestCnnTorso.test_value_table_is_what_the_maze_shows, checks on random
# rollouts (full and partial views) that no other value occurs and that every listed one does.
MAZE_CHANNEL_VALUES = ((1, 2, 8, 10), (0, 1, 5), (0, 1, 2, 3))
# After the image, maze_pool appends the direction one-hot (4 bytes) and, with time_in_obs,
# the remaining steps clipped to one byte (envs_taskpool.MazePoolEnv._obs).
DIRECTION_ONEHOT = (0, 1, 2, 3)
REMAINING_STEPS_RANGE = 255.0
CNN_KERNEL = (3, 3)


def maze_image_shape(obs_dim):
    """(H, W, 3) of maze_pool's flat observation H*W*3 + 4 (+ 1), assuming H == W; None when
    no square grid fits.  The two layouts cannot both fit (3*(a - b) = 1 has no solution)."""
    import math
    fits = []
    for extra in (4, 5):
        n = int(obs_dim) - extra
        if n > 0 and n % 3 == 0:
            s = math.isqrt(n // 3)
            if s * s * 3 == n:
                fits.append((s, s, 3))
    return fits[0] if len(fits) == 1 else None


def onehot_codes(img, values=MAZE_CHANNEL_VALUES):
    """(..., H, W, C) integer codes -> (..., H, W, sum of len(values[c])) bool: channel c
    replaced by (code == v) for each v in values[c], in order."""
    parts = [img[..., c:c + 1] == jnp.asarray(v, img.dtype) for c, v in enumerate(values)]
    return jnp.concatenate(parts, axis=-1)


def _conv_lax(x, k):
    return jax.lax.conv_general_dilated(x, k, window_strides=(1, 1), padding="VALID",
                                        dimension_numbers=("NHWC", "HWIO", "NHWC"))


def _kernel_tap_grad(xs, g):
    """(..., Ho, Wo, Cin) shifted input slice, (..., Ho, Wo, Cout) cotangent -> (Cin, Cout):
    the elementwise product summed over batch and positions, written as a reduction (which the
    compiler fuses with the product), not as a matrix product: a product with a very long
    contraction (batch x positions) and a small Cin x Cout output leaves the card mostly idle.
    The reduction also keeps the peak memory near autodiff's; the batched matrix product
    nearly doubled it at 64 lanes (work order CV1's records)."""
    return jnp.sum(xs[..., :, None] * g[..., None, :], axis=tuple(range(xs.ndim - 1)))


@jax.custom_vjp
def _conv_nobias(x, k):
    """_conv_lax with the kernel's gradient written out (work order CV1): for each kernel
    position, the shifted input slice against the output's cotangent (_kernel_tap_grad).
    Under the lane vmap autodiff's kernel gradient is a grouped weight-gradient convolution,
    ~93% of a 16-lane update's device time on the 4090
    (work order CV1's records); here it is a fused reduction with the lane
    as a batch axis.  The input's gradient stays autodiff's.  Same numbers up to
    float32 summation order (TestConvRewrite)."""
    return _conv_lax(x, k)


def _conv_nobias_fwd(x, k):
    return _conv_lax(x, k), (x, k)


def _conv_nobias_bwd(res, g):
    x, k = res
    kh, kw = k.shape[0], k.shape[1]
    Ho, Wo = g.shape[-3], g.shape[-2]
    taps = [_kernel_tap_grad(x[..., dy:dy + Ho, dx:dx + Wo, :], g)
            for dy in range(kh) for dx in range(kw)]
    dk = jnp.reshape(jnp.stack(taps), k.shape)
    _, vjp_x = jax.vjp(lambda xx: _conv_lax(xx, k), x)
    return vjp_x(g)[0], dk


_conv_nobias.defvjp(_conv_nobias_fwd, _conv_nobias_bwd)


def _conv(layer, x):
    """flax.linen.Conv(kernel_size=(3, 3), strides=(1, 1), padding="VALID") on NHWC input with
    an HWIO kernel; tested against flax itself (TestCnnTorso.test_conv_same_as_flax)."""
    y = _conv_nobias(x, layer["kernel"])
    return y + jnp.reshape(layer["bias"], (1,) * (y.ndim - 1) + (-1,))


def cnn_features(convs, img, rest):
    """img (B, H, W, C) float32, rest (B, r) float32 -> (B, features): the convolutions with
    ReLU, flattened, with `rest` appended (jaxued's lines 289-296, without the dense embedding
    of the direction)."""
    x = img
    for layer in convs:
        x = jax.nn.relu(_conv(layer, x))
    x = jnp.reshape(x, (x.shape[0], -1))
    return jnp.concatenate([x, rest], axis=-1)


def _head(layers, h):
    """jaxued's actor0/actor1 (critic0/critic1): dense, ReLU, dense."""
    return _dense(layers[1], jax.nn.relu(_dense(layers[0], h)))


def _convs(tree, n):
    return [tree["Conv_%d" % i] for i in range(n)]


def _dense2(tree):
    return [tree["Dense_0"], tree["Dense_1"]]


def cnn_logits(params, img, rest, n_conv, share):
    p = params["params"]
    convs = _convs(p["torso"] if share else p["actor"], n_conv)
    return _head(_dense2(p["actor"]), cnn_features(convs, img, rest))


def cnn_policy_value(params, img, rest, n_conv, share):
    """-> (lsm, value) on (B, ...) inputs: the policy first, then the value, as policy_value.
    share=True computes the torso once and feeds both heads."""
    p = params["params"]
    if share:
        h = cnn_features(_convs(p["torso"], n_conv), img, rest)
        ha = hc = h
    else:
        ha = cnn_features(_convs(p["actor"], n_conv), img, rest)
        hc = None
    lsm = jax.nn.log_softmax(_head(_dense2(p["actor"]), ha), axis=-1)
    if hc is None:
        hc = cnn_features(_convs(p["critic"], n_conv), img, rest)
    value = jnp.squeeze(_head(_dense2(p["critic"]), hc), axis=-1)
    return lsm, value


def cnn_feature_count(image_shape, n_rest, n_conv, channels, fc):
    """Width of the features the dense layer reads; raises ValueError on settings that do not
    fit."""
    H, W, _ = (int(v) for v in image_shape)
    kh, kw = CNN_KERNEL
    n_conv, channels, fc = int(n_conv), int(channels), int(fc)
    if n_conv < 1 or channels < 1 or fc < 1:
        raise ValueError("cnn_layers, cnn_channels and cnn_fc must be >= 1")
    if H - n_conv * (kh - 1) < 1 or W - n_conv * (kw - 1) < 1:
        raise ValueError("%d 3x3 VALID convolutions do not fit a %dx%d image" % (n_conv, H, W))
    return (H - n_conv * (kh - 1)) * (W - n_conv * (kw - 1)) * channels + int(n_rest)


def init_cnn_params(key, image_shape, n_rest, n_actions, n_conv=1, channels=16, fc=32,
                    share=False):
    """jaxued's initialisation: convolution kernels lecun_normal (flax.linen.Conv's default),
    dense kernels orthogonal(2), the policy output orthogonal(0.01), the value output
    orthogonal(1.0); every bias zero.  Layout
        share=False  {"params": {"actor": {Conv_i, Dense_0, Dense_1}, "critic": {same}}}
        share=True   {"params": {"torso": {Conv_i}, "actor": {Dense_0, Dense_1},
                                 "critic": {Dense_0, Dense_1}}}
    Keys are split in the order torso(s), actor head, critic head."""
    from jax.nn.initializers import lecun_normal, orthogonal
    n_feat = cnn_feature_count(image_shape, n_rest, n_conv, channels, fc)
    C = int(image_shape[2])
    kh, kw = CNN_KERNEL
    n_conv, channels, fc = int(n_conv), int(channels), int(fc)
    keys = iter(jax.random.split(key, (1 if share else 2) * n_conv + 4))

    def torso():
        t, cin = {}, C
        for i in range(n_conv):
            t["Conv_%d" % i] = {"kernel": lecun_normal()(next(keys), (kh, kw, cin, channels),
                                                         jnp.float32),
                                "bias": jnp.zeros((channels,), jnp.float32)}
            cin = channels
        return t

    def head(n_out, gain):
        return {"Dense_0": {"kernel": orthogonal(2.0)(next(keys), (n_feat, fc), jnp.float32),
                            "bias": jnp.zeros((fc,), jnp.float32)},
                "Dense_1": {"kernel": orthogonal(gain)(next(keys), (fc, n_out), jnp.float32),
                            "bias": jnp.zeros((n_out,), jnp.float32)}}
    if share:
        t = torso()
        return {"params": {"torso": t, "actor": head(int(n_actions), 0.01),
                           "critic": head(1, 1.0)}}
    ta = torso()
    tc = torso()
    actor = dict(ta, **head(int(n_actions), 0.01))
    critic = dict(tc, **head(1, 1.0))
    return {"params": {"actor": actor, "critic": critic}}


# ======================================================================================
# GAE with the bootstrap taken from the stored successor.
# ======================================================================================
def gae_next(rew, done, v_old, v_next, gamma, lam):
    """A_t = delta_t + gamma*lambda*(1-d_t)*A_{t+1},  delta_t = r_t + gamma*V(s'_t)*(1-d_t) - V(s_t)

    with V(s'_t) = v_next[t], the value of the stored successor.  The expression and its
    evaluation order are those of algos_ppo._gae (and of purejaxrl); the only difference is
    where V(s'_t) comes from.  With v_next[t] == v_old[t+1] for t < T-1 the two functions are
    the same computation (tested bit for bit).  Pass gamma and lam as Python floats to fold
    gamma*lam as purejaxrl does."""
    def step(adv_next, xs):
        r_t, d_t, v_t, vn_t = xs
        nonterm = 1.0 - d_t
        delta = r_t + gamma * vn_t * nonterm - v_t
        adv = delta + gamma * lam * nonterm * adv_next
        return adv, adv

    _, adv = jax.lax.scan(step, jnp.zeros_like(v_old[0]), (rew, done, v_old, v_next),
                          reverse=True)
    return adv


# ======================================================================================
def make_optimizer(lr, max_grad_norm, adam_eps, n_minibatches, n_epochs, total_updates=None):
    """purejaxrl's optax chain.  total_updates=None: constant learning rate; an integer: the
    linear schedule of ppo_minigrid.py, verbatim."""
    import optax
    if total_updates is None:
        return optax.chain(optax.clip_by_global_norm(max_grad_norm),
                           optax.adam(lr, eps=adam_eps))
    per_update = int(n_minibatches) * int(n_epochs)
    total = int(total_updates)

    def linear_schedule(count):
        frac = 1.0 - (count // per_update) / total
        return lr * frac
    return optax.chain(optax.clip_by_global_norm(max_grad_norm),
                       optax.adam(learning_rate=linear_schedule, eps=adam_eps))


def ppo_epoch(params, opt_state, rng, batch, *, tx, n_minibatches, clip, ent_coef, vf_coef,
              clip_vloss, prep, n_hidden, pv=None, lp=None):
    """ONE EPOCH, at module level so a test can drive it with a given key.

    batch = (obs (N, d), action (N,), logp_old (N,), v_old (N,), adv (N,), targets (N,)).
    Key chain: rng, k = split(rng); permutation(k, N).  Returns (params, opt_state, rng, aux)
    with aux = (total_loss, value_loss, loss_actor, entropy, approx_kl, clip_frac, grad_norm),
    one row per minibatch; grad_norm is the global norm of the minibatch's gradient BEFORE the
    optimizer clips it (optax.global_norm, the expression clip_by_global_norm uses).
    clip_vloss=False: the value loss is 0.5 * mean((V - target)^2), no clipping around v_old.
    pv: None for the MLP, policy_value(p, prep(obs), n_hidden, lp); otherwise a function
    (params, stored obs) -> (lsm, value) (the convolutional torso).
    lp: the MLP's compute dtype (work order B1; None is float32)."""
    import optax
    N = batch[0].shape[0]
    rng, k = jax.random.split(rng)
    perm = jax.random.permutation(k, N)
    idx = jnp.reshape(perm, (n_minibatches, -1))

    def loss_fn(p, mb):
        obs, act, logp_old, v_old, gae, targets = mb
        if pv is None:
            lsm, value = policy_value(p, prep(obs), n_hidden, lp)
        else:
            lsm, value = pv(p, obs)
        if clip_vloss:
            value_pred_clipped = v_old + (value - v_old).clip(-clip, clip)
            value_losses = jnp.square(value - targets)
            value_losses_clipped = jnp.square(value_pred_clipped - targets)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
        else:
            value_loss = 0.5 * jnp.square(value - targets).mean()
        log_prob = logp_from_lsm(lsm, act)
        ratio = jnp.exp(log_prob - logp_old)
        gae = _normalize_adv(gae)
        loss_actor = _clip_surrogate(ratio, gae, clip)
        entropy = entropy_from_lsm(lsm).mean()
        total_loss = loss_actor + vf_coef * value_loss - ent_coef * entropy
        return total_loss, (value_loss, loss_actor, entropy, ratio)

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def mb_step(carry, ix):
        p, o = carry
        mb = tuple(jnp.take(x, ix, axis=0) for x in batch)
        (total, (vl, la, ent, ratio)), grads = grad_fn(p, mb)
        grad_norm = optax.global_norm(grads)
        updates, o = tx.update(grads, o, p)
        p = optax.apply_updates(p, updates)
        approx_kl = jnp.mean((ratio - 1.0) - jnp.log(ratio))
        clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > clip).astype(jnp.float32))
        return (p, o), (total, vl, la, ent, approx_kl, clip_frac, grad_norm)

    (params, opt_state), aux = jax.lax.scan(mb_step, (params, opt_state), idx)
    return params, opt_state, rng, aux


# ======================================================================================
class PPOCatAdapter(AlgoAdapter):
    """PPO, categorical policy, purejaxrl's update (see the module docstring)."""

    name = "ppo_cat"
    action_kind = "discrete"
    action_encoding = "index"
    requires_n_envs = True

    _STATIC_HP = ("n_envs", "rollout_len", "n_actions", "hidden", "lr", "gamma",
                  "gae_lambda", "n_epochs", "n_minibatches", "vf_coef", "max_grad_norm",
                  "adam_eps", "clip_vloss", "total_updates", "obs_scale", "obs_store",
                  "torso", "onehot_obs", "share_torso", "cnn_layers", "cnn_channels", "cnn_fc",
                  "image_shape", "onehot_values", "compute_dtype")
    _TRACED_HP = ("clip_coef", "ent_coef")

    # purejaxrl ppo_minigrid.py's config, except ANNEAL_LR (off here unless total_updates).
    # The network settings (K4): torso "mlp" and onehot_obs None (= off for "mlp") are the
    # network before K4; cnn_* are the values of jaxued's maze_dr example.
    DEFAULTS = dict(n_envs=16, rollout_len=128, n_actions=None, hidden=(64, 64), lr=2.5e-4,
                    gamma=0.99, gae_lambda=0.95, n_epochs=1, n_minibatches=8, vf_coef=0.5,
                    max_grad_norm=0.5, adam_eps=1e-5, clip_vloss=True, total_updates=None,
                    obs_scale=1.0, obs_store="spec", torso="mlp", onehot_obs=None,
                    share_torso=False, cnn_layers=1, cnn_channels=16, cnn_fc=32,
                    image_shape=None, onehot_values=None, clip_coef=0.2, ent_coef=0.01)

    def __init__(self):
        self._hp = dict(self.DEFAULTS)
        self._tx = None
        self._obs_dim = None
        self._obs_dtype = None
        self._lp = None          # compute_dtype (work order B1); None is float32
        self._onehot = False
        self._onehot_values = None
        self._image = None

    # ---- schema ---------------------------------------------------------------------
    def hp_schema(self) -> Dict[str, str]:
        d = {k: STATIC for k in self._STATIC_HP}
        d.update({k: TRACED for k in self._TRACED_HP})
        d["_n_envs"] = STATIC
        return d

    def metrics_schema(self) -> Dict[str, str]:
        """Per update and per lane, each the mean over the update's n_epochs * n_minibatches
        gradient steps.  grad_norm: the global gradient norm BEFORE clip_by_global_norm."""
        return {"total_loss": "loss", "v_loss": "loss", "pg_loss": "loss",
                "entropy": "nats", "approx_kl": "nats", "clip_frac": "fraction",
                "grad_norm": "norm"}

    def update_every_iters(self) -> int:
        """A12: one update per rollout_len iterations."""
        return int(self._hp["rollout_len"])

    # ---- build ----------------------------------------------------------------------
    def build(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]) -> None:
        self._hp = dict(self.DEFAULTS)
        self._hp.update({k: v for k, v in hp.items() if not k.startswith("_")})
        if "_n_envs" in hp and hp["_n_envs"] is not None:
            if "n_envs" in hp and int(hp["n_envs"]) != int(hp["_n_envs"]):
                raise ValueError("ppo_cat: n_envs=%r disagrees with the runner's _n_envs=%r"
                                 % (hp["n_envs"], hp["_n_envs"]))
            self._hp["n_envs"] = int(hp["_n_envs"])
        if self._hp["n_actions"] is None:
            if act_spec.low is None or act_spec.high is None:
                raise ValueError("ppo_cat: give n_actions, or an action Spec with low/high")
            self._hp["n_actions"] = int(act_spec.high) - int(act_spec.low) + 1
        if int(self._hp["n_actions"]) < 2:
            raise ValueError("ppo_cat: n_actions must be >= 2")
        T, E, nmb = (int(self._hp["rollout_len"]), int(self._hp["n_envs"]),
                     int(self._hp["n_minibatches"]))
        if (T * E) % nmb:
            raise ValueError("ppo_cat: rollout_len*n_envs (%d) must divide by n_minibatches (%d)"
                             % (T * E, nmb))
        if self._hp["obs_store"] not in ("spec", "float32"):
            raise ValueError("ppo_cat: obs_store must be 'spec' or 'float32'")
        self._lp = compute_dtype_of(self._hp.get("compute_dtype"))
        self._obs_dim = int(obs_spec.shape[-1])
        self._obs_dtype = (jnp.float32 if self._hp["obs_store"] == "float32"
                           else jnp.dtype(obs_spec.dtype))
        self._build_network()
        self._tx = make_optimizer(float(self._hp["lr"]), float(self._hp["max_grad_norm"]),
                                  float(self._hp["adam_eps"]), nmb, int(self._hp["n_epochs"]),
                                  self._hp["total_updates"])
        return None

    def _build_network(self):
        """Check the network settings (K4) and fix the image's place in the observation."""
        h = self._hp
        if h["torso"] not in ("mlp", "cnn"):
            raise ValueError("ppo_cat: torso must be 'mlp' or 'cnn', got %r" % (h["torso"],))
        cnn = h["torso"] == "cnn"
        if h["onehot_obs"] not in (None, True, False):
            raise ValueError("ppo_cat: onehot_obs must be None, True or False")
        self._onehot = cnn if h["onehot_obs"] is None else bool(h["onehot_obs"])
        if h["share_torso"] not in (True, False):
            raise ValueError("ppo_cat: share_torso must be True or False")
        if h["share_torso"] and not cnn:
            raise ValueError("ppo_cat: share_torso=True is defined for torso='cnn' only (the "
                             "MLP's actor and critic are two networks, as in purejaxrl)")
        if cnn and self._lp is not None:
            # Refused rather than ignored (controller's ruling on work order B1, 2026-10-06):
            # the convolutional torso has no bfloat16 path yet, and running it in float32
            # under a setting that says bfloat16 would be a silent no-op.
            raise ValueError("ppo_cat: compute_dtype=%r is not supported with torso='cnn' yet; "
                             "the convolutional torso runs in float32 only (leave "
                             "compute_dtype unset or 'float32')" % (h.get("compute_dtype"),))
        self._image = None
        self._onehot_values = None
        if cnn or self._onehot:
            shp = h["image_shape"]
            inferred = shp is None
            if inferred:
                shp = maze_image_shape(self._obs_dim)
                if shp is None:
                    raise ValueError(
                        "ppo_cat: cannot infer the image from obs_dim=%d (maze_pool's layout is "
                        "H*W*3 + 4, + 1 with time_in_obs, H == W); give image_shape=(H, W, C)"
                        % self._obs_dim)
            shp = tuple(int(v) for v in shp)
            if len(shp) != 3 or min(shp) < 1 or shp[0] * shp[1] * shp[2] > self._obs_dim:
                raise ValueError("ppo_cat: image_shape %r does not fit obs_dim=%d"
                                 % (shp, self._obs_dim))
            self._image = shp
            if self._onehot:
                self._onehot_values = self._check_onehot_values(h["onehot_values"], inferred,
                                                                shp[2])
                if self._n_rest() not in (len(DIRECTION_ONEHOT), len(DIRECTION_ONEHOT) + 1):
                    raise ValueError(
                        "ppo_cat: with onehot_obs the observation after the image is read as "
                        "maze_pool's: the direction one-hot (4 bytes), then optionally the "
                        "remaining-steps byte; here it is %d wide" % self._n_rest())
        if cnn:
            cnn_feature_count(self._net_image_shape(), self._n_rest(), h["cnn_layers"],
                              h["cnn_channels"], h["cnn_fc"])

    @staticmethod
    def _check_onehot_values(values, inferred, n_channels):
        """onehot_values: one tuple of distinct integer codes per image channel.  None takes
        maze_pool's table, and only when image_shape was inferred from maze_pool's layout: an
        image_shape given by hand is another environment's, which must give its own table."""
        if values is None:
            if not inferred:
                raise ValueError("ppo_cat: image_shape was given, so onehot_values must be "
                                 "given too (one tuple of codes per image channel); maze_pool's "
                                 "table is the default only for maze_pool's inferred layout")
            values = MAZE_CHANNEL_VALUES
        try:
            vals = tuple(tuple(int(c) for c in ch) for ch in values)
        except TypeError:
            raise ValueError("ppo_cat: onehot_values must be a sequence of sequences of integers")
        if len(vals) != n_channels:
            raise ValueError("ppo_cat: onehot_values has %d channels, the image has %d"
                             % (len(vals), n_channels))
        for ch in vals:
            if not ch or len(set(ch)) != len(ch) or min(ch) < 0 or max(ch) > 255:
                raise ValueError("ppo_cat: each channel of onehot_values needs distinct codes "
                                 "in 0..255; got %r" % (ch,))
        return vals

    def header(self, hp):
        h = self._hp
        net = ""
        if h["torso"] == "cnn":
            net = " torso=cnn(%d x conv3x3x%d, fc %d, %s) onehot_obs=%s" % (
                h["cnn_layers"], h["cnn_channels"], h["cnn_fc"],
                "shared" if h["share_torso"] else "separate", self._onehot)
        elif self._onehot:
            net = " onehot_obs=True"
        return ["ppo_cat T=%d n_envs=%d epochs=%d mb=%d lr=%g%s gamma=%g lam=%g n_actions=%d "
                "obs_store=%s%s" % (h["rollout_len"], h["n_envs"], h["n_epochs"],
                                    h["n_minibatches"], h["lr"],
                                    "" if h["total_updates"] is None
                                    else " (linear to 0 over %d updates)" % h["total_updates"],
                                    h["gamma"], h["gae_lambda"], h["n_actions"],
                                    np.dtype(self._obs_dtype).name, net)]

    def learning_starts(self, hp) -> int:
        return 0

    # ---- helpers --------------------------------------------------------------------
    def _prep(self, obs):
        """Stored observations -> float32 network input.  The optimization barrier keeps the
        conversion out of the first matrix product: on GPU, a product that absorbs a uint8 ->
        float32 conversion is compiled to a different kernel than one reading float32, and the
        two round differently (measured on the relay 4090: 3093 elements apart after one
        update without the barrier, 0 with it).  On CPU it changes nothing."""
        x = _barrier(obs.astype(jnp.float32))
        s = float(self._hp["obs_scale"])
        return x if s == 1.0 else x * s

    def _n_hidden(self):
        return len(tuple(self._hp["hidden"]))

    # ---- the network's input (K4) -------------------------------------------------------
    def _n_rest(self):
        """Width of the observation after the image (direction one-hot, remaining steps)."""
        H, W, C = self._image
        return self._obs_dim - H * W * C

    def _net_image_shape(self):
        """The image as the network sees it: (H, W, C), or (H, W, one-hot width)."""
        H, W, C = self._image
        if self._onehot:
            return (H, W, sum(len(v) for v in self._onehot_values))
        return (H, W, C)

    def _split_image(self, obs):
        """Stored obs (B, obs_dim) -> image codes (B, H, W, C) and the rest (B, r), stored dtype."""
        H, W, C = self._image
        n = H * W * C
        return jnp.reshape(obs[..., :n], obs.shape[:-1] + (H, W, C)), obs[..., n:]

    def _scaled(self, x):
        x = _barrier(x.astype(jnp.float32))
        s = float(self._hp["obs_scale"])
        return x if s == 1.0 else x * s

    def _rest_onehot(self, rest):
        """The part after the image when onehot_obs is on (K4 resume b, ruling 7): the
        direction one-hot as stored (0 or 1, no factor), the remaining-steps byte, if any,
        divided by 255 (its storage range); obs_scale does not apply."""
        x = _barrier(rest.astype(jnp.float32))
        k = len(DIRECTION_ONEHOT)
        if x.shape[-1] == k:
            return x
        return jnp.concatenate([x[..., :k], x[..., k:] / jnp.float32(REMAINING_STEPS_RANGE)],
                               axis=-1)

    def _prep_onehot(self, obs):
        """MLP input with onehot_obs: the one-hot image flattened, then the rest
        (_rest_onehot)."""
        img, rest = self._split_image(obs)
        oh = onehot_codes(img, self._onehot_values).astype(jnp.float32)
        oh = jnp.reshape(oh, oh.shape[:-3] + (-1,))
        return jnp.concatenate([_barrier(oh), self._rest_onehot(rest)], axis=-1)

    def _cnn_inputs(self, obs):
        """Stored obs (B, obs_dim) -> (image (B, H, W, C') float32, rest (B, r) float32).
        One-hot on: the one-hot image and _rest_onehot; off: image and rest times obs_scale."""
        img, rest = self._split_image(obs)
        if self._onehot:
            img = _barrier(onehot_codes(img, self._onehot_values).astype(jnp.float32))
            return img, self._rest_onehot(rest)
        return self._scaled(img), self._scaled(rest)

    def _input(self):
        """The MLP's input function (stored obs -> float32 features)."""
        return self._prep_onehot if self._onehot else self._prep

    def _cnn(self):
        return self._hp["torso"] == "cnn"

    def _cnn_args(self):
        return int(self._hp["cnn_layers"]), bool(self._hp["share_torso"])

    def _batched(self, f, obs):
        """Apply f to obs of any leading shape by flattening it to one batch axis."""
        lead = obs.shape[:-1]
        out = f(jnp.reshape(obs, (-1, obs.shape[-1])))
        return jax.tree.map(lambda y: jnp.reshape(y, lead + y.shape[1:]), out)

    def _cnn_pv(self, params, obs):
        """(lsm, value) of the convolutional network on stored observations."""
        def f(o):
            img, rest = self._cnn_inputs(o)
            return cnn_policy_value(params, img, rest, *self._cnn_args())
        return self._batched(f, obs)

    def _policy_value(self, params, obs):
        if self._cnn():
            return self._cnn_pv(params, obs)
        return policy_value(params, self._input()(obs), self._n_hidden(), self._lp)

    def _traced(self, hp_traced, name):
        """A traced value if the runner passed one, else the Python constant."""
        hpt = hp_traced or {}
        return hpt[name] if name in hpt else float(self._hp[name])

    # ---- pool -----------------------------------------------------------------------
    def make_pool(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any], n_lanes: int):
        T, E, L, od = (int(self._hp["rollout_len"]), int(self._hp["n_envs"]), int(n_lanes),
                       int(obs_spec.shape[-1]))
        return Rollout(obs=jnp.zeros((L, T, E, od), self._obs_dtype),
                       action=jnp.zeros((L, T, E), jnp.int32),
                       reward=jnp.zeros((L, T, E), jnp.float32),
                       next_obs=jnp.zeros((L, T, E, od), self._obs_dtype),
                       done=jnp.zeros((L, T, E), jnp.float32),
                       pos=jnp.zeros((L,), jnp.int32), size=jnp.zeros((L,), jnp.int32))

    def pool_insert(self, pool: Rollout, obs, action, reward, next_obs, done):
        T = int(self._hp["rollout_len"])
        p = pool.pos
        a = jnp.reshape(action, jnp.shape(reward)).astype(jnp.int32)
        put = lambda buf, val: buf.at[p].set(jnp.asarray(val).astype(buf.dtype))
        return pool._replace(obs=put(pool.obs, obs), action=put(pool.action, a),
                             reward=put(pool.reward, reward),
                             next_obs=put(pool.next_obs, next_obs),
                             done=put(pool.done, done), pos=(p + 1) % T,
                             size=jnp.minimum(pool.size + 1, T))

    def min_pool_size(self) -> int:
        return int(self._hp["rollout_len"])

    def pool_size_after(self, total_env_steps: int) -> int:
        T, E = int(self._hp["rollout_len"]), int(self._hp["n_envs"])
        return min(int(total_env_steps) // max(E, 1), T)

    # ---- init -----------------------------------------------------------------------
    def init(self, rng, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]):
        rng, k = jax.random.split(rng)
        if self._cnn():
            params = init_cnn_params(k, self._net_image_shape(), self._n_rest(),
                                     int(self._hp["n_actions"]), self._hp["cnn_layers"],
                                     self._hp["cnn_channels"], self._hp["cnn_fc"],
                                     bool(self._hp["share_torso"]))
        else:
            n_in = int(obs_spec.shape[-1])
            if self._onehot:
                H, W, C = self._net_image_shape()
                n_in = H * W * C + self._n_rest()
            params = init_params(k, n_in, int(self._hp["n_actions"]), self._hp["hidden"])
        return PPOCatState(params=params, opt_state=self._tx.init(params),
                           n_updates=jnp.int32(0), rng=rng)

    # ---- act ------------------------------------------------------------------------
    def logits(self, params, obs):
        if self._cnn():
            def f(o):
                img, rest = self._cnn_inputs(o)
                return cnn_logits(params, img, rest, *self._cnn_args())
            return self._batched(f, obs)
        actor, _ = _split_layers(params, self._n_hidden())
        return _mlp(actor, self._input()(obs), self._lp)

    def act(self, state: PPOCatState, obs_batch, rng, mode: str, hp_traced=None):
        logits = self.logits(state.params, obs_batch)
        if mode in (MODE_EVAL_DET, MODE_EVAL_MEAN):
            # a categorical has no mean action; both columns are the mode, by construction
            return jnp.argmax(logits, axis=-1).astype(jnp.int32)
        if mode in (MODE_EXPLORE, MODE_EVAL_STOCH, MODE_WARMUP):
            return jax.random.categorical(rng, logits, axis=-1).astype(jnp.int32)
        raise ValueError("unknown mode %r" % mode)

    # ---- update ---------------------------------------------------------------------
    def rollout_stats(self, params, obs, next_obs, action):
        """Recompute, under `params`, the behaviour log-probabilities and values of a stored
        rollout, ROW BY ROW over time (shape (E, d) per row, as during collection)."""
        def row(xs):
            o, no, a = xs
            lsm, v = self._policy_value(params, o)
            _, vn = self._policy_value(params, no)
            return logp_from_lsm(lsm, a), v, vn
        return jax.lax.map(row, (obs, next_obs, action))

    def update(self, state: PPOCatState, pool: Rollout, hp_traced=None):
        """One PPO update on one full rollout.  Per lane; vmappable."""
        hp = self._hp
        clip = self._traced(hp_traced, "clip_coef")
        ent_coef = self._traced(hp_traced, "ent_coef")
        T, E = int(hp["rollout_len"]), int(hp["n_envs"])
        N = T * E

        shift = -pool.pos
        rl = lambda x: jnp.roll(x, shift, axis=0)
        obs, act, rew, nobs, done = (rl(pool.obs), rl(pool.action), rl(pool.reward),
                                     rl(pool.next_obs), rl(pool.done))

        logp_old, v_old, v_next = self.rollout_stats(state.params, obs, nobs, act)
        adv = gae_next(rew, done, v_old, v_next, float(hp["gamma"]), float(hp["gae_lambda"]))
        targets = adv + v_old

        flat = lambda x: jnp.reshape(x, (N,) + x.shape[2:])
        batch = (flat(obs), flat(act), flat(logp_old), flat(v_old), flat(adv), flat(targets))

        def epoch(carry, _):
            p, o, r = carry
            p, o, r, aux = ppo_epoch(p, o, r, batch, tx=self._tx,
                                     n_minibatches=int(hp["n_minibatches"]), clip=clip,
                                     ent_coef=ent_coef, vf_coef=float(hp["vf_coef"]),
                                     clip_vloss=bool(hp["clip_vloss"]), prep=self._input(),
                                     n_hidden=self._n_hidden(),
                                     pv=self._cnn_pv if self._cnn() else None, lp=self._lp)
            return (p, o, r), aux

        (params, opt_state, rng), aux = jax.lax.scan(
            epoch, (state.params, state.opt_state, state.rng), None,
            length=int(hp["n_epochs"]))
        total, vl, la, ent, kl, cf, gn = [jnp.mean(x) for x in aux]
        new = PPOCatState(params=params, opt_state=opt_state,
                          n_updates=state.n_updates + 1, rng=rng)
        return new, {"total_loss": total, "v_loss": vl, "pg_loss": la, "entropy": ent,
                     "approx_kl": kl, "clip_frac": cf, "grad_norm": gn}

    # ---- checkpoint -----------------------------------------------------------------
    def ckpt_payload(self, state: PPOCatState) -> Dict[str, Any]:
        return {"params": jax.device_get(state.params)}


# ======================================================================================
def register(overwrite: bool = False):
    """Explicit registration (registry.py's rule)."""
    from .registry import register_algo
    register_algo("ppo_cat", PPOCatAdapter, overwrite=overwrite)
