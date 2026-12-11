"""vmaxrl.sac_cuda._jaxffi -- the few jax entry points the SAC CUDA ops use, across jax versions.

jax 0.4.3x had the FFI under jax.extend.ffi; current jax (0.5 and later, 0.12 included) has jax.ffi.
batching.not_mapped was None and is gone in current jax.  Every caller goes through here, so a
jax change is adapted in one place.
"""


def ffi():
    """jax.ffi when it has ffi_call, else jax.extend.ffi."""
    import jax
    f = getattr(jax, "ffi", None)
    if f is not None and hasattr(f, "ffi_call"):
        return f
    from jax.extend import ffi as f  # older jax
    return f


def primitive(name):
    """A new jax Primitive with multiple results."""
    try:
        from jax.extend.core import Primitive
    except ImportError:  # older jax
        from jax.core import Primitive
    p = Primitive(name)
    p.multiple_results = True
    return p


def shaped(shape, dtype):
    import jax
    return jax.core.ShapedArray(tuple(shape), dtype)


def register_primitive(prim, abstract_eval, lowering):
    """impl (a jit of the bind), abstract eval, the CUDA lowering, and a batching rule that moves every
    batched operand's lane axis to the front (unbatched operands broadcast), as ffi_call's
    vmap_method="broadcast_all" does.  A primitive with ``has_kill = True`` passes its last ``nkill``
    operands (parameter) to the bind as they are: they are only addresses, never read per lane."""
    import jax
    from jax.interpreters import batching, mlir
    not_mapped = getattr(batching, "not_mapped", None)

    def batch(args, dims, **params):
        nk = int(params.get("nkill", 0)) if getattr(prim, "has_kill", False) else 0
        size = next(a.shape[d] for a, d in zip(args, dims) if d is not not_mapped)
        nb = len(args) - nk
        moved = [batching.bdim_at_front(a, d, size) for a, d in zip(args[:nb], dims[:nb])]
        outs = prim.bind(*moved, *args[nb:], **params)
        return outs, [0] * len(outs)

    prim.def_impl(lambda *a, **p: jax.jit(lambda *b: prim.bind(*b, **p))(*a))
    prim.def_abstract_eval(abstract_eval)
    batching.primitive_batchers[prim] = batch
    mlir.register_lowering(prim, lowering, platform="cuda")
    return prim
