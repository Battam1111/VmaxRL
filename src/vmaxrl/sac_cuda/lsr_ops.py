"""vmaxrl.sac_cuda.lsr_ops -- the critic loss backward's two reductions of the SAC update (sum d^2 and sum dq
per q head; dz1 = where(h1c > 0, dq * W2, 0) with dW2 = sum_b h1c * dq) as one FFI call (cuda/sac_lsr.cu), in
the summation orders XLA uses at B = 256.

loss_back(h1c, d, k0, k1, lowp=False), per lane: h1c [2, B, H], d [2, B] (q_online - td_target), k0, k1 the two
q heads' layer-2 kernels [H, 1]; returns dz1 [2, B, H], dW2_0 [H], dW2_1 [H], db2_0, db2_1, ss_0, ss_1
(scalars: sum dq[h], sum d[h]^2).  lowp: the bfloat16 compute mode's q head backward (sac_lsr.cu).

loss_back2(h1c, parts, b2, rew, done, s1, s2, alpha, k0, k1, gamma, lowp=False) also forms d in the launch from
the critic forward's q partial sums: parts [4, T, B] (heads target 0, 1, online 0, 1), b2 [4] (the heads'
layer-2 biases, lanes minor once batched), rew, done [B], s1, s2 [B] (lp = -0.5 * s1 - s2), alpha (scalar);
the same returns as loss_back.  The update uses loss_back.
"""
import numpy as np

from . import build as fb

DEFINES = ()
TARGET, TARGET2 = "vmaxrl_sac_lsr", "vmaxrl_sac_lsr2"
_INFO = {}
_PRIM = []


def setup(arch=None):
    if not _INFO:
        if arch is None:
            from . import _device_arch
            arch = _device_arch()
        info = fb.ensure_lib("sac_lsr", DEFINES, arch)
        fb.register(info["so"], {TARGET: "VmaxrlSacLsr", TARGET2: "VmaxrlSacLsr2"})
        _INFO.update(info)
    return _INFO


def loss_back(h1c, d, k0, k1, lowp=False):
    import jax
    import jax.numpy as jnp
    from . import _jaxffi
    setup()
    G, B, H = h1c.shape[-3:]
    if G != 2 or d.shape[-2:] != (2, B) or k0.shape[-2:] != (H, 1) or k1.shape[-2:] != (H, 1):
        raise ValueError("lsr: shapes h1c %s d %s k %s %s" % (h1c.shape, d.shape, k0.shape, k1.shape))
    if B != 256 or H % 32:
        raise ValueError("lsr: B must be 256 and H a multiple of 32")
    for x in (h1c, d, k0, k1):
        if x.dtype != jnp.float32:
            raise TypeError("lsr: float32 only, got %s" % x.dtype)
    f32 = jnp.float32
    lead = h1c.shape[:-3]
    outs = [jax.ShapeDtypeStruct(lead + (2, B, H), f32), jax.ShapeDtypeStruct(lead + (H,), f32),
            jax.ShapeDtypeStruct(lead + (H,), f32)] + [jax.ShapeDtypeStruct(lead, f32)] * 4
    call = _jaxffi.ffi().ffi_call(TARGET, outs, vmap_method="broadcast_all")
    return tuple(call(h1c, d, k0[..., 0], k1[..., 0], B=np.int64(B), H=np.int64(H), lowp=np.int64(1 if lowp else 0)))


def loss_back2(h1c, parts, b2, rew, done, s1, s2, alpha, k0, k1, gamma, lowp=False):
    import jax.numpy as jnp
    setup()
    G, B, H = h1c.shape[-3:]
    lead = h1c.shape[:-3]
    T = parts.shape[-2]
    ok = (G == 2 and parts.shape == lead + (4, T, B) and b2.shape == lead + (4,) and alpha.shape == lead
          and all(x.shape == lead + (B,) for x in (rew, done, s1, s2))
          and k0.shape == lead + (H, 1) and k1.shape == lead + (H, 1))
    if not ok:
        raise ValueError("lsr2: shapes h1c %s parts %s b2 %s alpha %s rew %s k %s"
                         % (h1c.shape, parts.shape, b2.shape, alpha.shape, rew.shape, k0.shape))
    if B != 256 or H % 32:
        raise ValueError("lsr2: B must be 256 and H a multiple of 32")
    xs = (h1c, parts, b2, rew, done, s1, s2, alpha, k0[..., 0], k1[..., 0])
    for x in xs:
        if x.dtype != jnp.float32:
            raise TypeError("lsr2: float32 only, got %s" % x.dtype)
    return tuple(_prim().bind(*xs, B=int(B), H=int(H), gamma=float(gamma), lowp=int(bool(lowp))))


def _prim():
    """loss_back2's call as a jax primitive, so its lowering can take b2 (operand 2) with the lanes minor."""
    if _PRIM:
        return _PRIM[0]
    import jax.numpy as jnp
    from . import _jaxffi
    prim = _jaxffi.primitive("vmaxrl_sac_lsr2")

    def abstract_eval(h1c, *rest, B, H, gamma, lowp):
        lead = h1c.shape[:-3]
        sh = [(2, B, H), (H,), (H,), (), (), (), ()]
        return [_jaxffi.shaped(lead + s, jnp.float32) for s in sh]

    def lowering(ctx, *ops, B, H, gamma, lowp):
        k = len(ctx.avals_in[2].shape) - 1
        lay = [None] * len(ctx.avals_in)
        lay[2] = tuple(range(k - 1, -1, -1)) + (k,)
        return _jaxffi.ffi().ffi_lowering(TARGET2, operand_layouts=lay)(
            ctx, *ops, B=np.int64(B), H=np.int64(H), gamma=np.float32(gamma), lowp=np.int64(lowp))

    _jaxffi.register_primitive(prim, abstract_eval, lowering)
    _PRIM.append(prim)
    return prim
