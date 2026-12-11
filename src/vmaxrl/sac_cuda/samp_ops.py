"""vmaxrl.sac_cuda.samp_ops -- the replay sampling of the SAC update (key split, randint, the five row gathers,
the uniforms under jax.random.normal) as one FFI call (cuda/sac_samp.cu).

sample(rng, buf, B, A, gs, la=None, copies=()) returns
    (rng', obs_b, act_b, rew_b, nobs_b, done_b, u1, u2, grad_step + 1[, alpha][, copies])
with
    rng', ks, kt, ka = jax.random.split(rng, 4); idx = jax.random.randint(ks, (B,), 0, buf.size)
    obs_b = buf.obs[idx] (and the other four fields)
    u1, u2 = the uniform draws inside jax.random.normal(kt, (B, A)), jax.random.normal(ka, (B, A))
    alpha = exp(log_alpha) when la (log_alpha) is given; copies: the given one-value-per-lane float32 operands
    stacked into [len(copies)] (lanes minor in memory once batched)
and normal(u) = sqrt(2) * erf_inv(u), jax's statement on that uniform.  The statements are those of raw
uint32[2] threefry keys with jax_threefry_partitionable False (the engine's setting); reference() below is the
jax form.  The call is a jax primitive whose lowering aliases rng to rng' and grad_step to grad_step + 1, so XLA
updates both in place inside the update loop.
"""
import numpy as np

from . import build as fb

NBLK = 64   # blocks per lane
DEFINES = ()
TARGET = "vmaxrl_sac_samp"
_INFO = {}
_PRIM = []


def setup(arch=None):
    if not _INFO:
        if arch is None:
            from . import _device_arch
            arch = _device_arch()
        info = fb.ensure_lib("sac_samp", DEFINES, arch)
        fb.register(info["so"], {TARGET: "VmaxrlSacSamp"})
        _INFO.update(info)
    return _INFO


def supported():
    """(ok, reason): the kernel reproduces jax.random only for raw threefry2x32 keys with
    jax_threefry_partitionable False."""
    import jax
    impl = getattr(jax.config, "jax_default_prng_impl", "threefry2x32")
    if impl != "threefry2x32":
        return False, "jax_default_prng_impl is %r, not threefry2x32" % (impl,)
    if bool(getattr(jax.config, "jax_threefry_partitionable", False)):
        return False, "jax_threefry_partitionable is on (the engine sets it off)"
    return True, "threefry2x32, partitionable off"


def sample(rng, buf, B, A, gs, la=None, copies=(), nblk=None):
    import jax.numpy as jnp
    setup()
    if rng.dtype != jnp.uint32 or rng.shape[-1:] != (2,):
        raise TypeError("samp: wants a raw uint32[2] key, got %s %s" % (rng.dtype, rng.shape))
    if buf.action.shape[-1] != A or buf.size.dtype != jnp.int32:
        raise ValueError("samp: action width / size dtype")
    for x in (buf.obs, buf.action, buf.reward, buf.next_obs, buf.done):
        if x.dtype != jnp.float32:
            raise TypeError("samp: float32 buffers only, got %s" % x.dtype)
    lanes = int(np.prod(rng.shape[:-1], dtype=np.int64))
    if lanes > 65535:
        raise ValueError("samp: at most 65535 lanes, got %d" % lanes)
    if gs.dtype != jnp.int32 or gs.shape != rng.shape[:-1]:
        raise ValueError("samp: grad_step must be int32 with the key's lane shape")
    args = (rng, buf.size, buf.obs, buf.action, buf.reward, buf.next_obs, buf.done, gs)
    if la is not None:
        if la.dtype != jnp.float32 or la.shape != rng.shape[:-1]:
            raise ValueError("samp: log_alpha must be float32 with the key's lane shape")
        args = args + (la,)
    copies = tuple(copies)
    if len(copies) > 8 or any(x.dtype != jnp.float32 or x.shape != rng.shape[:-1] + (1,) for x in copies):
        raise ValueError("samp: at most 8 float32 copies of the key's lane shape + (1,)")
    args = args + copies
    return tuple(_prim().bind(*args, B=int(B), A=int(A), nblk=int(NBLK if nblk is None else nblk),
                              nal=int(la is not None), ncp=len(copies)))


def _prim():
    """The sampling call as a jax primitive whose lowering aliases operand 0 (rng) to result 0 (rng') and
    operand 7 (grad_step) to result 8 (grad_step + 1)."""
    if _PRIM:
        return _PRIM[0]
    import jax.numpy as jnp
    from . import _jaxffi
    prim = _jaxffi.primitive("vmaxrl_sac_samp")

    def abstract_eval(rng, size, obs, act, rew, nobs, done, gs, *extra, B, A, nblk, nal, ncp):
        lead, O = rng.shape[:-1], obs.shape[-1]
        f32 = jnp.float32
        sh = [((2,), jnp.uint32), ((B, O), f32), ((B, A), f32), ((B,), f32), ((B, O), f32), ((B,), f32),
              ((B, A), f32), ((B, A), f32), ((), jnp.int32)] + [((), f32)] * nal + [((ncp,), f32)] * (ncp > 0)
        return [_jaxffi.shaped(lead + s, d) for s, d in sh]

    def lowering(ctx, *ops, B, A, nblk, nal, ncp):
        kw = {}
        if ncp:  # the copies with the lanes minor (memory [ncp][lanes]), the layout their consumer fusion wants
            k = len(ctx.avals_out[-1].shape) - 1
            kw["result_layouts"] = [None] * (len(ctx.avals_out) - 1) + [tuple(range(k - 1, -1, -1)) + (k,)]
        rule = _jaxffi.ffi().ffi_lowering(TARGET, operand_output_aliases={0: 0, 7: 8}, **kw)
        return rule(ctx, *ops, nblk=np.int64(nblk), nal=np.int64(nal), ncp=np.int64(ncp))

    _jaxffi.register_primitive(prim, abstract_eval, lowering)
    _PRIM.append(prim)
    return prim


def normal(u):
    from jax import lax
    return lax.mul(np.array(np.sqrt(2), np.float32), lax.erf_inv(u))


def reference(rng, buf, B, A):
    """The jax statements the kernel reproduces, in the same output order (without grad_step), u1 / u2 as
    jax.random.uniform with jax.random.normal's bounds (the uniform jax.random.normal draws)."""
    import jax
    lo = np.nextafter(np.array(-1., np.float32), np.array(0., np.float32), dtype=np.float32)
    rng2, ks, kt, ka = jax.random.split(rng, 4)
    idx = jax.random.randint(ks, (B,), 0, buf.size)
    u1 = jax.random.uniform(kt, (B, A), np.float32, lo, np.array(1., np.float32))
    u2 = jax.random.uniform(ka, (B, A), np.float32, lo, np.array(1., np.float32))
    return (rng2, buf.obs[idx], buf.action[idx], buf.reward[idx], buf.next_obs[idx], buf.done[idx], u1, u2)
