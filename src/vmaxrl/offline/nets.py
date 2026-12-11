"""Networks shared by the offline learners: one MLP, one time-feature map, the dtype switch.

The MLP is the one OGBench's and FQL's agents use (Dense, then GELU, then an optional
LayerNorm, for every hidden layer; a plain Dense output layer; variance-scaling(1, fan_avg,
uniform) kernels).  `dtype` is the COMPUTE dtype only: parameters are always created and
kept in float32 (`param_dtype`), the network output is cast back to float32, and every loss
is taken in float32.  "bfloat16" therefore changes rounding inside the forward and backward
pass and nothing else.
"""
from typing import Any, Sequence

import flax.linen as nn
import jax.numpy as jnp

COMPUTE_DTYPES = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}


def compute_dtype_of(name):
    """"float32" (the default) or "bfloat16" -> the jnp dtype.  Anything else is refused."""
    if name is None:
        name = "float32"
    if name not in COMPUTE_DTYPES:
        raise ValueError("compute_dtype must be one of %s, got %r"
                         % (sorted(COMPUTE_DTYPES), name))
    return COMPUTE_DTYPES[name]


def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, "fan_avg", "uniform")


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    out_dim: int
    layer_norm: bool = False
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        for h in self.hidden_dims:
            x = nn.Dense(h, kernel_init=default_init(), dtype=self.dtype,
                         param_dtype=jnp.float32)(x)
            x = nn.gelu(x)
            if self.layer_norm:
                x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32)(x)
        x = nn.Dense(self.out_dim, kernel_init=default_init(), dtype=self.dtype,
                     param_dtype=jnp.float32)(x)
        return x.astype(jnp.float32)


def time_features(t, embed_dim):
    """Flow time t, shape (..., 1), as network input.

    embed_dim == 0: t itself (FQL's vector field takes the raw time).  embed_dim = 2k > 0:
    [t, sin(pi 2^j t), cos(pi 2^j t) for j < k], fixed Fourier features, no parameters.
    """
    if embed_dim == 0:
        return t
    if embed_dim % 2:
        raise ValueError("time_embed_dim must be even, got %d" % embed_dim)
    freqs = jnp.pi * (2.0 ** jnp.arange(embed_dim // 2, dtype=jnp.float32))
    ang = t * freqs
    return jnp.concatenate([t, jnp.sin(ang), jnp.cos(ang)], axis=-1)
