"""vmaxrl.sac_cuda.opt_ops -- the multi-tensor optimizer of the SAC update (cuda/sac_opt.cu) behind the jax FFI.

clip_adam(grads, params, opt_state, lr, target=, tau=) returns what
    updates, new_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr)).update(grads, opt_state)
    new_params = optax.apply_updates(params, updates)
    new_target = jax.tree.map(lambda t, s: (1 - tau) * t + tau * s, target, new_params)   (target given)
return, from ONE FFI call (two launches: norm partials, then clip + Adam + apply (+ Polyak) over every leaf).
The Adam count is updated in place (optax's safe_increment) and the bias corrections 1 - b ** count are
formed in the kernel.  The call is a jax primitive whose lowering aliases every leaf's p, m, v (, t) and the
count to their results, so XLA updates the optimizer state in place.
"""
import numpy as np

from . import build as fb

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
CHN = 8192   # elements per norm chunk
CHA = 1024   # elements per Adam block
KAT = 1      # the kill list is discarded by the Adam kernel (1) or the norm kernel (0)
DEFINES = ()
TARGET = "vmaxrl_sac_opt"
_INFO = {}
_PRIM = []


def setup(arch=None):
    if not _INFO:
        if arch is None:
            from . import _device_arch
            arch = _device_arch()
        info = fb.ensure_lib("sac_opt", DEFINES, arch)
        fb.register(info["so"], {TARGET: "VmaxrlSacOpt"})
        _INFO.update(info)
    return _INFO


def _prim():
    """The optimizer call as a jax primitive whose lowering aliases p, m, v (, t) of every leaf, the Adam
    count and (aux 2) the temperature's state to their outputs (operand_output_aliases).  Each element is read
    and then written by the same thread, so in place is safe."""
    if _PRIM:
        return _PRIM[0]
    from . import _jaxffi
    prim = _jaxffi.primitive("vmaxrl_sac_opt")
    prim.has_kill = True

    def abstract_eval(*avals, sizes, cst, has_t, chn, cha, nch, nkill, kat, cpm, aux):
        k = 4 if has_t else 3
        na = k + 1
        lead = avals[0].shape
        outs = []
        for i in range(len(sizes)):
            g = avals[1 + i * na]
            outs += [_jaxffi.shaped(g.shape, g.dtype)] * k
        outs.append(_jaxffi.shaped(lead + (nch,), avals[1].dtype))
        outs.append(_jaxffi.shaped(avals[0].shape, avals[0].dtype))
        if cpm:   # the copies of the marked leaves (one element per lane each)
            outs.append(_jaxffi.shaped(lead + (bin(cpm).count("1"),), np.float32))
        if aux:   # entropy, c_loss per lane
            outs += [_jaxffi.shaped(lead, np.float32)] * 2
        if aux == 2:  # log_alpha', count_inc, mu', nu', alpha per lane
            outs += [_jaxffi.shaped(lead, t) for t in (np.float32, np.int32, np.float32, np.float32, np.float32)]
        return outs

    def lowering(ctx, *ops, sizes, cst, has_t, chn, cha, nch, nkill, kat, cpm, aux):
        k = 4 if has_t else 3
        na = k + 1
        alias = {}
        for i in range(len(sizes)):
            for j in range(k):
                alias[1 + i * na + 1 + j] = i * k + j
        alias[0] = len(sizes) * k + 1          # count in place -> count_inc
        nr = len(ctx.avals_out)
        if aux == 2:   # log_alpha, mu, nu, count (operands gsum + 1 .. + 4) in place
            f0 = 1 + len(sizes) * na + 3
            alias.update({f0 + 1: nr - 5, f0 + 4: nr - 4, f0 + 2: nr - 3, f0 + 3: nr - 2})
        kw = {}
        if cpm:   # the copies with the lanes minor (memory [copy][lanes]), the layout their consumer wants
            ic = len(sizes) * k + 2
            r = len(ctx.avals_out[ic].shape) - 1
            kw["result_layouts"] = [None] * len(ctx.avals_out)
            kw["result_layouts"][ic] = tuple(range(r - 1, -1, -1)) + (r,)
        rule = _jaxffi.ffi().ffi_lowering(TARGET, operand_output_aliases=alias, **kw)
        return rule(ctx, *ops, sizes=np.asarray(sizes, dtype=np.int64), cst=np.asarray(cst, dtype=np.int64),
                    has_t=np.int64(has_t), chn=np.int64(chn), cha=np.int64(cha), nkill=np.int64(nkill),
                    kat=np.int64(kat), cpm=np.int64(cpm), aux=np.int64(aux))

    _jaxffi.register_primitive(prim, abstract_eval, lowering)
    _PRIM.append(prim)
    return prim


def _adam_state(opt_state):
    clip_st, (adam_st, scale_st) = opt_state
    if type(adam_st).__name__ != "ScaleByAdamState":
        raise TypeError("opt: unexpected optimizer state %s" % type(adam_st).__name__)
    return clip_st, adam_st, scale_st


def clip_adam(grads, params, opt_state, lr, max_norm=1.0, target=None, tau=None, kill=(), copy=(), aux=None,
              alf=None):
    """opt_state: optax.chain(clip_by_global_norm, adam)'s (EmptyState(), (ScaleByAdamState(count[int32], mu,
    nu), EmptyState())).
    kill: dead float32 buffers (every reader of each precedes this call through the gradients) whose L2 lines
    a kernel discards; values are not read.
    copy: ascending indices into jax.tree.leaves(params) of one-element leaves whose new values are also
    returned stacked, as one more result of shape [len(copy)] (the same values as the new params' leaves).
    aux: (sum(lp), sum(d0^2), sum(d1^2), B) with B a power of two: the SAC info entropy = -(sum(lp) * (1/B))
    and c_loss = (sum(d0^2) + sum(d1^2)) * (0.5/B), XLA's own forms of -lp.mean() and
    0.5 * (mean(d0^2) + mean(d1^2)), computed by the norm kernel and returned as two more results.
    alf (with aux): (gsum, log_alpha, alpha_opt_state), all per lane scalars, alpha_opt_state optax.adam(lr)'s
    (ScaleByAdamState(count, mu, nu), EmptyState()) with the same lr as this call; gsum = jax.grad(lambda e:
    -jnp.mean(e * (lp + te)))(e), the sum XLA forms for the temperature loss's gradient (times exp(log_alpha)
    in the kernel).  The norm kernel then does the temperature's Adam step in place; three more results:
    log_alpha', the new alpha_opt_state, and exp(log_alpha') (the SAC info alpha).
    Returns (new_params, new_opt_state[, new_target][, copies][, entropy, c_loss][, log_alpha', alpha_state,
    alpha])."""
    import jax
    import jax.numpy as jnp
    setup()
    clip_st, adam_st, scale_st = _adam_state(opt_state)
    gl = jax.tree.leaves(grads)
    pdef = jax.tree.structure(params)
    pl = jax.tree.leaves(params)
    ml, vl = jax.tree.leaves(adam_st.mu), jax.tree.leaves(adam_st.nu)
    has_t = target is not None
    tl = jax.tree.leaves(target) if has_t else []
    for xs in [pl, ml, vl] + ([tl] if has_t else []):
        if len(xs) != len(gl) or any(a.shape != b.shape for a, b in zip(xs, gl)):
            raise ValueError("opt: tree mismatch")
    for a in gl + pl + ml + vl + tl:
        if a.dtype != jnp.float32:
            raise TypeError("opt: float32 only, got %s" % a.dtype)
    if adam_st.count.dtype != jnp.int32 or adam_st.count.shape != ():
        raise TypeError("opt: wants a scalar int32 Adam count, got %s %s" % (adam_st.count.dtype, adam_st.count.shape))
    sizes = [int(np.prod(a.shape)) for a in gl]
    nch = sum((n + CHN - 1) // CHN for n in sizes)
    f32 = np.float32
    cst = np.asarray([f32(max_norm), f32(1 - BETA1), f32(BETA1), f32(1 - BETA2), f32(BETA2), f32(EPS), f32(-1 * lr),
                      f32(1 - tau) if has_t else f32(0), f32(tau) if has_t else f32(0)], dtype=np.float32)
    args = [adam_st.count]
    for i, g in enumerate(gl):
        args += [g, pl[i], ml[i], vl[i]] + ([tl[i]] if has_t else [])
    kill = [x for x in kill if x is not None]
    for x in kill:
        if x.dtype != jnp.float32:
            raise TypeError("opt: kill buffers float32 only, got %s" % x.dtype)
    na = 0
    if aux is not None:
        *ax, nb = aux
        nb = int(nb)
        if nb < 1 or nb & (nb - 1) or len(ax) != 3 or any(x.dtype != jnp.float32 or x.shape != () for x in ax):
            raise ValueError("opt: aux wants three float32 scalars and a power-of-two B")
        args += list(ax)
        cst = np.concatenate([cst, np.asarray([f32(1.0 / nb), f32(0.5 / nb)], dtype=np.float32)])
        na = 1
    if alf is not None:
        if aux is None:
            raise ValueError("opt: alf needs aux")
        gsum, la, (ast, aemp) = alf
        if type(ast).__name__ != "ScaleByAdamState" or type(aemp).__name__ != "EmptyState":
            raise TypeError("opt: alf wants optax.adam's state, got %s" % type(ast).__name__)
        ain = (gsum, la, ast.mu, ast.nu, ast.count)
        if any(x.shape != () for x in ain) or any(x.dtype != jnp.float32 for x in ain[:4]) or ast.count.dtype != jnp.int32:
            raise ValueError("opt: alf wants float32 scalars (gsum, log_alpha, mu, nu) and an int32 count")
        args += list(ain)
        na = 2
    args += kill
    copy = tuple(int(i) for i in copy)
    if list(copy) != sorted(set(copy)) or any(i < 0 or i >= len(gl) or sizes[i] != 1 for i in copy):
        raise ValueError("opt: copy wants ascending indices of one-element leaves, got %s" % (copy,))
    res = _prim().bind(*args, sizes=tuple(sizes), cst=tuple(int(x) for x in cst.view(np.uint32)),
                       has_t=1 if has_t else 0, chn=CHN, cha=CHA, nch=int(nch), nkill=len(kill), kat=KAT,
                       cpm=sum(1 << i for i in copy), aux=na)
    k = 4 if has_t else 3
    count_inc = res[len(gl) * k + 1]
    po = [res[i * k] for i in range(len(gl))]
    mo = [res[i * k + 1] for i in range(len(gl))]
    vo = [res[i * k + 2] for i in range(len(gl))]
    new_params = jax.tree.unflatten(pdef, po)
    new_adam = adam_st._replace(count=count_inc, mu=jax.tree.unflatten(jax.tree.structure(adam_st.mu), mo),
                                nu=jax.tree.unflatten(jax.tree.structure(adam_st.nu), vo))
    out = (new_params, (clip_st, (new_adam, scale_st)))
    if has_t:
        out += (jax.tree.unflatten(jax.tree.structure(target), [res[i * k + 3] for i in range(len(gl))]),)
    j = len(gl) * k + 2
    if copy:
        out += (res[j],)
        j += 1
    if na:
        out += (res[j], res[j + 1])
        j += 2
    if na == 2:
        la2, ci2, mu2, nu2, al2 = res[j:j + 5]
        out += (la2, (ast._replace(count=ci2, mu=mu2, nu=nu2), aemp), al2)
    return out


def leaf_indices(tree, pred):
    """Indices into jax.tree.leaves(tree) of the leaves whose key path (a tuple of dict keys) pred accepts."""
    import jax
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return tuple(i for i, (path, _) in enumerate(flat)
                 if pred(tuple(getattr(k, "key", getattr(k, "name", k)) for k in path)))
