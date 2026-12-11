"""vmaxrl.sac_cuda.gg_ops -- the python side of cuda/sac_gg.cu (the grouped GEMM with fused epilogues),
called through the jax FFI.

gg(layout, epi, groups, outs, ...) issues ONE kernel launch for up to 4 GEMM problems.  Operands are given
as (array, element offset, leading dimension) of a per-lane float32 array (under the update's vmap every
buffer gains a leading lane axis; vmap_method="broadcast_all"); the kernel reads them in place, so no
stacking or slicing copies are made.  Layouts:
  "nn": C[M,N] = A[M,K] @ B[K,N]
  "nt": C[M,N] = A[M,K] @ B^T, B stored [N,K]
  "tn": C[M,N] = A^T @ B, A stored [K,M], B [K,N]   (optional column sums of B: bias gradients)
Epilogues: "store" (+bias), "relu" (+bias), "mask" (C = R > 0 ? v : 0; with aux, a per-row scale vector,
C = R > 0 ? aux[r] * v : 0), "qpart" (relu(+bias), optional store, partial row dots with a vector, written
per column segment as [ntiles(N, cfg), M]), "qpartm" (as qpart, but stores relu(z) > 0 ? aux[c] : 0),
"ahead" (the SAC actor head backward, with sumg).

Precision prec: 0 = TF32, 1 = 3xTF32 (close to float32; XLA "highest"), 2 = BF16 tensor cores (the
bfloat16 compute mode).  prec=None reads jax_default_matmul_precision: "highest" / "float32" -> 1, else 0.
A library is built for the bfloat16 mode (precision 2 only) or for the float32 mode (precisions 0 and 1);
its FFI target is "vmaxrl_sac_gg_c<cfg>_p<mask>".  Each mode has its own per-site configuration table
(SITE_CFG / SITE_CFG_L for float32, SITE_CFG_BF16 / SITE_CFG_L_BF16 for bfloat16): precision 2 has its own
main loop (bfloat16 shared tiles read by ldmatrix), which takes other tile shapes.
"""
import ctypes
import os

import numpy as np

from . import build as fb

NF, NX, MAXG = 25, 6, 4
EPI = {"store": 0, "relu": 1, "mask": 2, "qpart": 3, "ahead": 4, "qpartm": 5}
LAYOUT = {"nn": 0, "nt": 1, "tn": 2}
PREC_BF16, PREC_TF32, PREC_3XTF32 = 2, 0, 1
MASK_BF16, MASK_F32 = 4, 3   # library precision masks (bit p = precision p)

# Tile configurations, the single table (cuda/sac_gg.cu reads them as -D flags; one shared library per
# configuration and precision mask):
#   (BM, BN, BK, WARPS_M, WARPS_N, KW, STAGES, MINB[, PIPE[, ACC2[, CS2[, JW[, QSEG[, CARVE]]]]]])
# BM x BN output tile per block, BK k-slice per pipeline stage, WARPS_M x WARPS_N warps over the tile, KW
# warp groups splitting each k-slice (in-block split-K), STAGES-deep cp.async ring, MINB the minimum blocks
# per SM asked of the register allocator.  Threads = 32 * WARPS_M * WARPS_N * KW.  PIPE bits (sac_gg.cu):
# 1 the pipelined TF32 main loop, 2 / 4 the permuted fragment maps of natural B / transposed A, 8 the
# quad-shuffle float4 epilogue.  ACC2: even and odd k steps into two accumulators added at the end.  CS2: the
# column sums compensated inside each slice too.  JW: n8 tiles per run of the natural-B permutation (0 =
# min(NT8, 4)).  QSEG: the qpart partials per 64 columns whatever BN.  CARVE: the preferred shared-memory
# carveout in percent (a resource setting; -1 = none).
# With precision 2 (bfloat16): KS = BK / KW a multiple of 16 (m16n8k16 steps), no PIPE bits 1, 2, 4 (its one
# main loop stages the next slice in registers and rounds it into two bfloat16 tiles; STAGES unused), NTHR a
# multiple of every operand's copies per tile row (cfg_ok).
# The float32 rows were picked per launch site by timing the whole update in place on an RTX 4090 (ant and h1
# shapes, 8 and 16 lanes); the bfloat16 tables' rows by timing each launch site alone on an RTX 4090 (ant and
# h1 shapes, 8 and 16 lanes), among rows whose sm_80 kernels spill no registers.  The rows of SITE_CFG_L (SITE_CFG_L_BF16) give, per lane count, the
# same sums as their site's SITE_CFG (SITE_CFG_BF16) row (same k order per output element, same partial and
# column-sum grouping).
CFGS = {
    0: (64, 64, 16, 2, 2, 1, 4, 1),
    1: (32, 64, 16, 2, 2, 1, 3, 4),
    2: (128, 64, 16, 4, 2, 1, 3, 1),
    3: (64, 16, 32, 4, 1, 1, 3, 1),
    4: (64, 128, 16, 2, 4, 1, 3, 1),
    5: (64, 64, 32, 2, 4, 1, 2, 1, 2, 1),
    6: (64, 64, 16, 2, 2, 1, 3, 1, 0, 0, 1),
    7: (64, 32, 16, 2, 2, 1, 3, 1, 2, 0, 0, 2),
    8: (16, 16, 32, 1, 1, 4, 3, 1),
    9: (64, 64, 16, 2, 4, 1, 4, 2, 8),
    10: (64, 32, 16, 2, 2, 1, 3, 1, 6, 0, 1),
    11: (128, 128, 16, 2, 4, 1, 3, 1, 2, 0, 0, 2),
    12: (128, 128, 16, 2, 4, 1, 3, 1, 9),
    13: (128, 64, 32, 4, 2, 1, 2, 1, 8),
    14: (64, 64, 16, 2, 2, 1, 3, 1, 6, 0, 1, 2),
    15: (128, 128, 16, 2, 4, 1, 3, 1, 2, 1, 0, 2, 1, 64),
    16: (128, 64, 32, 4, 2, 1, 2, 1, 2, 0, 0, 2),
    17: (64, 64, 16, 2, 2, 1, 3, 1, 2, 0, 1, 2),
    18: (128, 128, 16, 2, 4, 1, 3, 1, 2, 1, 0, 2, 1),
    # bfloat16 (precision 2) rows (the bfloat16 tables also use row 13)
    19: (64, 128, 16, 2, 4, 1, 2, 1, 8),
    20: (128, 128, 16, 2, 4, 1, 2, 1, 8),
    21: (128, 128, 32, 2, 4, 1, 2, 1, 8),
    22: (64, 16, 32, 2, 1, 2, 2, 1),
    23: (64, 128, 32, 2, 4, 1, 2, 1, 8),
    24: (128, 64, 32, 4, 2, 1, 2, 1),
    25: (64, 64, 32, 2, 4, 1, 2, 1),
    26: (64, 128, 32, 2, 4, 1, 2, 2, 8, 0, 1),
    27: (32, 64, 64, 2, 4, 2, 2, 1),
    28: (64, 64, 32, 2, 4, 1, 2, 2, 8),
    29: (64, 64, 32, 2, 2, 1, 2, 2, 8, 0, 1),
}
FIELDS = ("BM", "BN", "BK", "WM", "WN", "KW", "ST", "MINB", "PIPE", "ACC2", "CS2", "JW", "QSEG", "CARVE")
FIELD_DEFAULTS = (None,) * 8 + (0, 0, 0, 0, 0, -1)

# The 14 launch sites of the update (update order) and the configuration each uses.
SITES = ("aL0", "aL1", "head", "cL0", "cL1q", "dz0", "cwg", "nL0", "nL1q", "ndz0", "ahead", "dz1a",
         "dz0a", "awg")
SITE_CFG = {"aL0": 1, "aL1": 2, "head": 3, "cL0": 4, "cL1q": 5, "dz0": 2, "cwg": 6, "nL0": 7,
            "nL1q": 5, "ndz0": 2, "ahead": 8, "dz1a": 9, "dz0a": 9, "awg": 10}
# Per lane-count picks over SITE_CFG, keyed by the call's lane count at run time (site_alt).  The qpart
# sites keep their partial width (qwidth, the partial count).
SITE_CFG_L = {16: {"aL1": 11, "dz0": 12, "ndz0": 12, "dz0a": 13, "cwg": 14, "nL1q": 15},
              8: {"aL1": 16, "dz0": 13, "ndz0": 13, "cwg": 17, "cL1q": 18}}
# The bfloat16 mode's tables (precision 2), the same structure.
SITE_CFG_BF16 = {"aL0": 19, "aL1": 13, "head": 22, "cL0": 20, "cL1q": 24, "dz0": 13, "cwg": 26, "nL0": 19,
                 "nL1q": 25, "ndz0": 13, "ahead": 27, "dz1a": 28, "dz0a": 28, "awg": 29}
SITE_CFG_L_BF16 = {16: {"aL0": 20, "aL1": 21, "dz0": 21, "ndz0": 21, "dz0a": 23, "nL1q": 24, "cL0": 19}, 8: {}}

# The per-block dynamic shared memory limit with the opt-in on sm_86 / sm_89 (99 KB; sm_80 and sm_90 allow
# more), so one table serves every supported card; rings above 48 KB are opted in by vmaxrl_sac_gg_init.
SMEM_MAX = 101376

_LIBS = {}   # (cfg, mask) -> ctypes library
_INFO = {}   # (cfg, mask) -> {"so", "origin", "seconds"}


def cfg_ok(c, mask=None):
    """The static checks of sac_gg.cu for a library of precision mask `mask` (None: MASK_F32), so that a bad
    table row fails here with its reason (None = fine)."""
    mask = MASK_F32 if mask is None else mask
    bm, bn, bk, wm, wn, kw, st, minb = c[:8]
    if bm % wm or bn % wn:
        return "tile split"
    wtm, wtn, ks, nthr = bm // wm, bn // wn, bk // kw, 32 * wm * wn * kw
    if wtm % 16 or wtn % 8 or bk % kw or ks % 8:
        return "tile split"
    pipe = c[8] if len(c) > 8 else 0
    acc2 = c[9] if len(c) > 9 else 0
    if not 0 <= pipe < 16:
        return "PIPE bits"
    if acc2 and (kw != 1 or (bk // 8) % 2):
        return "ACC2: KW 1, even k8 steps"
    mt, nt8 = wtm // 16, wtn // 8
    jw = c[11] if len(c) > 11 and c[11] else min(nt8, 4)
    if mt % min(mt, 2) or nt8 % jw or jw not in (1, 2, 4):
        return "permuted fragment map"
    if nthr < bm or nthr < bn:
        return "epilogue thread map"
    qseg = len(c) > 12 and c[12]
    if qseg and (wtn % 16 or bn % 64 or (pipe & 2 and jw != 2)):
        return "QSEG tile"
    red = 4 * max((kw - 1) * bm * bn, 2 * wn * (wtn // 16 if qseg else 1) * bm)
    for at in (False, True):
        for bt in (False, True):
            stage = (bk * (bm + 8) if at else bm * (bk + 4)) + (bn * (bk + 4) if bt else bk * (bn + 8))
            if mask & MASK_F32:
                if st * stage * 4 > SMEM_MAX:
                    return "smem %d B" % (st * stage * 4)
                if (kw - 1) * bm * bn > st * stage:
                    return "split-K buffer"
                if 2 * wn * (wtn // 16 if qseg else 1) * bm > st * stage:
                    return "qpart reduction buffer"
            if mask & MASK_BF16:
                half = 2 * 2 * ((bk * (bm + 8) if at else bm * (bk + 8)) + (bn * (bk + 8) if bt else bk * (bn + 8)))
                main = half + (bk * (bn + 8) * 4 if at and not bt else 0)
                if max(main, red) > SMEM_MAX:
                    return "smem %d B" % max(main, red)
    if mask & MASK_BF16:
        if ks % 16:
            return "PREC 2: k steps of 16 (KS %d)" % ks
        if pipe & 7:
            return "PREC 2: no PIPE bits 1, 2, 4 (one main loop, no permuted maps)"
        for cols in (bk, bm, bn):
            for w in (1, 4):
                if nthr % (cols // w):
                    return "PREC 2 loader: %d threads, %d copies per tile row" % (nthr, cols // w)
    return None


def precs_for(compute_dtype):
    """The library precision mask of a compute mode: "bfloat16" -> 4 (BF16), else 3 (TF32 and 3xTF32)."""
    return MASK_BF16 if compute_dtype == "bfloat16" else MASK_F32


def mask_of(prec):
    return MASK_BF16 if int(prec) == PREC_BF16 else MASK_F32


def defines(cfg, mask):
    """The -D defines of configuration cfg built for precision mask `mask`."""
    row = tuple(CFGS[cfg]) + FIELD_DEFAULTS[len(CFGS[cfg]):]
    return tuple("VMAXRL_GG_%s=%d" % kv for kv in zip(FIELDS, row)) + ("VMAXRL_GG_PRECS=%d" % mask,)


def tables(mask=None):
    """(per-site table, per lane-count picks) of precision mask `mask` (None: MASK_F32)."""
    return (SITE_CFG_BF16, SITE_CFG_L_BF16) if mask == MASK_BF16 else (SITE_CFG, SITE_CFG_L)


def site_cfg(site, mask=None):
    return tables(mask)[0].get(site, 0) if site is not None else 0


def site_cfgs(mask=None):
    """Every configuration a launch site of the update may run on with precision mask `mask` (sorted)."""
    sc, sl = tables(mask)
    return sorted(set(list(sc.values()) + [c for t in sl.values() for c in t.values()]))


def target(cfg, mask):
    return "vmaxrl_sac_gg_c%d_p%d" % (cfg, mask)


def setup(cfgs=None, mask=MASK_F32, arch=None):
    """Build (or find prebuilt / cached; in parallel) and register the FFI target of each configuration for
    precision mask `mask`, once per process.  cfgs=None: every configuration of site_cfgs(mask)."""
    import concurrent.futures as cf
    want = site_cfgs(mask) if cfgs is None else sorted(set(cfgs))
    todo = [c for c in want if (c, mask) not in _LIBS]
    if not todo:
        return _INFO
    for c in todo:
        bad = cfg_ok(CFGS[c], mask)
        if bad:
            raise ValueError("gg configuration %d %s: %s" % (c, CFGS[c], bad))
    if arch is None:
        from . import _device_arch
        arch = _device_arch()

    def one(c):
        return c, fb.ensure_lib("sac_gg", defines(c, mask), arch)

    jobs = min(len(todo), int(os.environ.get("VMAXRL_SAC_CUDA_BUILD_JOBS", str(min(8, os.cpu_count() or 4)))))
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        built = list(ex.map(one, todo))
    for c, info in built:
        lib = fb.register(info["so"], {target(c, mask): "VmaxrlSacGG"})
        lib.vmaxrl_sac_gg_precs.restype = ctypes.c_int
        if lib.vmaxrl_sac_gg_precs() != mask:
            raise RuntimeError("gg configuration %d: library %s holds precisions %d, not %d"
                               % (c, info["so"], lib.vmaxrl_sac_gg_precs(), mask))
        err = lib.vmaxrl_sac_gg_init()
        if err:
            raise RuntimeError("gg configuration %d: vmaxrl_sac_gg_init cudaError %d" % (c, err))
        _LIBS[(c, mask)] = lib
        _INFO[(c, mask)] = info
    # every configuration's handler may forward a call to any other built one of its mask (site_alt)
    peers = {c: lib for (c, m), lib in _LIBS.items() if m == mask}
    for lib in peers.values():
        lib.vmaxrl_sac_gg_set_peer.argtypes = [ctypes.c_int, ctypes.c_void_p]
        for c, peer in peers.items():
            if lib.vmaxrl_sac_gg_set_peer(c, ctypes.cast(peer.vmaxrl_sac_gg_raw, ctypes.c_void_p).value):
                raise RuntimeError("gg: vmaxrl_sac_gg_set_peer(%d) refused" % c)
    return _INFO


def one_ntile(site, n, mask=None):
    """True when every configuration the site may run on with precision mask `mask` (its SITE_CFG row and the
    SITE_CFG_L picks, or the bfloat16 tables') covers an n-column output with one column tile (the ahead
    kernel's own-A-row discards, kmode bit 1)."""
    return all(n <= CFGS[c][1] for c in [site_cfg(site, mask)] + site_alt(site, mask)[1::2])


def site_alt(site, mask=None):
    """The (L, cfg) pairs of SITE_CFG_L (SITE_CFG_L_BF16 with mask MASK_BF16) for site, flattened: the handler
    of the site's table row runs the call on cfg when the call's lane count is L (the lane count is known only
    when the call runs: gg is traced inside the update's scan, before the vmap over lanes batches it)."""
    base = site_cfg(site, mask)
    sl = tables(mask)[1]
    alt = []
    for L in sorted(sl):
        c = sl[L].get(site)
        if c is None or c == base:
            continue
        if qwidth(CFGS[c]) != qwidth(CFGS[base]) and site in ("cL1q", "nL1q"):
            raise ValueError("site %s: configuration %d at L %d changes the qpart partial count" % (site, c, L))
        alt += [L, c]
    return alt


def current_prec():
    """1 when jax_default_matmul_precision (the context-aware value) is "highest" / "float32", else 0."""
    try:
        from jax._src import config as jcfg
        p = jcfg.default_matmul_precision.value
    except Exception:  # a jax without the private accessor: the global setting
        import jax
        p = jax.config.jax_default_matmul_precision
    return 1 if p is not None and str(p).lower().split(".")[-1] in ("highest", "float32") else 0


def qwidth(c):
    """Columns per qpart partial of table row c: BN, or 64 with QSEG."""
    return 64 if len(c) > 12 and c[12] else c[1]


def ntiles(n, cfg=0):
    """Qpart partials of an N-wide output under configuration cfg (their leading axis)."""
    bn = qwidth(CFGS[cfg])
    return (n + bn - 1) // bn


def gg(layout, epi, groups, outs, x=(), sumg=False, bsz=0, prec=None, cfg=None, site=None, kill=(), kmode=0,
       lsmax=2.0):
    """groups: list of dicts with keys
         a=(arr, off, ld), b=(arr, off, ld), M, N, K,
         bias=(arr, off) | None, mask=(arr, off, ld) | None, aux=(arr, off) | None,
         c=(ret index, off, ld) | None, cs=(ret index, off) | None,
         a2=(arr, off, ld, split) | None ("nn" relu with every group split, or "tn" store): A's source
           columns (k on "nn", m on "tn") from split on are read from arr at column c - split, so A is the
           concatenation [a | a2] along that axis without the concatenated copy;
       outs: per-lane result shapes (float32), every element of each must be written by the call;
       x: up to 6 (arr, off) epilogue extras ("ahead": a, eps, std, ls_raw [B, A] and alpha []);
       prec: 0 / 1 / 2 (None: current_prec());
       cfg: tile configuration (CFGS key); None -> the precision's site table (SITE_CFG[site], or
         SITE_CFG_BF16[site] with prec 2) -> 0;
       kill ("ahead" only): dead float32 buffers, none of them an operand of this call and every reader of
         each before it, whose whole 128-byte lines the kernel discards from L2 (no values change);
       kmode bits: 2 discards them after the main loop instead of at kernel start, 1 also discards each
         block's own A rows after its main loop (A must be dead after this call; one column tile, lda == K);
       lsmax ("ahead"): the upper end of the actor's log_std clip.
       Returns the list of results."""
    import jax
    import jax.numpy as jnp
    from . import _jaxffi
    prec = current_prec() if prec is None else int(prec)
    if prec not in (0, 1, 2):
        raise ValueError("gg: prec must be 0, 1 or 2, got %r" % (prec,))
    mask = mask_of(prec)
    if cfg is None:
        cfg = site_cfg(site, mask)
        alt = site_alt(site, mask)
    else:
        alt = []
    setup([cfg] + alt[1::2], mask)
    if not 1 <= len(groups) <= MAXG or len(x) > NX:
        raise ValueError("gg: %d groups, %d extras" % (len(groups), len(x)))
    args, ids = [], {}

    def ai(a):
        if a.dtype != jnp.float32:
            raise TypeError("gg: float32 only, got %s" % a.dtype)
        k = id(a)
        if k not in ids:
            ids[k] = len(args)
            args.append(a)
        return ids[k]

    desc = []
    for g in groups:
        a, b = g["a"], g["b"]
        ent = [ai(a[0]), a[1], a[2], ai(b[0]), b[1], b[2]]
        ent += [ai(g["bias"][0]), g["bias"][1]] if g.get("bias") is not None else [-1, 0]
        m = g.get("mask")
        ent += [ai(m[0]), m[1], m[2]] if m is not None else [-1, 0, 0]
        ent += [ai(g["aux"][0]), g["aux"][1]] if g.get("aux") is not None else [-1, 0]
        c = g.get("c")
        ent += [c[0], c[1], c[2]] if c is not None else [-1, 0, 0]
        cs = g.get("cs")
        ent += [cs[0], cs[1]] if cs is not None else [-1, 0]
        ent += [g["M"], g["N"], g["K"]]
        a2 = g.get("a2")
        ent += [ai(a2[0]), a2[1], a2[2], a2[3]] if a2 is not None else [-1, 0, 0, 0]
        desc += ent
    for k in range(NX):
        desc += [ai(x[k][0]), x[k][1]] if k < len(x) else [-1, 0]
    assert len(desc) == len(groups) * NF + 2 * NX
    kill = [k for k in kill if k is not None]
    if (kill or kmode) and epi != "ahead":
        raise ValueError("gg: kill list only with epi ahead")
    for k in kill:
        if k.dtype != jnp.float32 or id(k) in ids:
            raise ValueError("gg: a kill buffer must be float32 and not an operand")
    call = _jaxffi.ffi().ffi_call(target(cfg, mask), [jax.ShapeDtypeStruct(tuple(s), jnp.float32) for s in outs],
                                  vmap_method="broadcast_all")
    res = call(*args, *kill, desc=np.asarray(desc, dtype=np.int64), layout=np.int64(LAYOUT[layout]),
               epi=np.int64(EPI[epi]), prec=np.int64(prec), sumg=np.int64(1 if sumg else 0),
               nargs=np.int64(len(args)), nrets=np.int64(len(outs)), lane0=np.int64(int(np.prod(args[0].shape))),
               bsz=np.int64(bsz), alt=np.asarray(alt or [0, cfg], dtype=np.int64),
               nkill=np.int64(len(kill)), kmode=np.int64(kmode), lsmax=np.float32(lsmax))
    return list(res) if isinstance(res, (list, tuple)) else [res]
