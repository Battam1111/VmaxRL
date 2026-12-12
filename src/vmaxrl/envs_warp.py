"""vmaxrl.envs_warp -- the MuJoCo Warp physics backend for the brax and playground families.

MJX (mujoco.mjx, impl "jax") and MuJoCo Warp (mujoco.mjx, impl "warp") step the same MjModel.
Both families take a `physics` argument ("mjx" | "warp" | "auto", default "mjx"); this module
holds every Warp-specific piece, so envs.py only resolves the choice and wraps.

WHAT IS DIFFERENT ABOUT WARP DATA UNDER THE ENGINE.
  1. Shared leaves.  mjx's Warp Data keeps some leaves OUT of vmap (mujoco.mjx.warp.types.
     DATA_NON_VMAP): the contact pool (contact__*), nacon, ncollision and two index tables.  The
     contact pool is one buffer of naconmax contacts for ALL worlds stepped together.  The
     engine's autoreset merges a fresh state into the current one leaf by leaf with
     where(done.reshape(-1, 1, ...), fresh, cur), which needs the batch axis first on every
     leaf; on a shared leaf it fails ("Incompatible shapes for broadcasting").  WarpEnvWrapper
     therefore hands the engine only the batched leaves ("strip") and puts the shared ones back
     at the start of every step ("reinject"): the contact pool, nacon and ncollision as zeros
     (every step's collision pass zeroes nacon and ncollision and rewrites the contacts it
     counts), the rest as the constant one reset gives.  Which leaves are shared is read with
     jax.eval_shape (one reset against a vmapped reset of two), not from a list of names; a
     shared leaf whose field is not in DATA_NON_VMAP is refused.
  2. The contact pool is a total.  naconmax counts contacts over every world of one vmapped
     call: for the engine that is lanes x n_envs worlds.  njmax counts constraint rows per
     world.  resolve_pool() turns a per-world contact count and the world count into the total.
  3. Overflow.  When a world needs more contacts or constraint rows than the pool holds,
     MuJoCo Warp drops them and sets a bit in that world's `overflow` leaf (mujoco_warp's
     OverflowType); the bits stay set until the world is reset.  The solver also
     sets ITERATIONS (512) and LS_ITERATIONS (1024) whenever it stops at its iteration cap,
     which brax's one-iteration Newton does on every step: those two are OVERFLOW_IGNORE.
     See WarpEnvWrapper for the three checking modes.
  4. Island index tables.  _impl.map_dof2idof and _impl.map_idof2dof are written only by the
     island pass, which runs only when the model enables SLEEP (and does not disable ISLAND).
     Otherwise they keep whatever the buffer held when it was allocated; on a GPU that was seen
     to be uninitialised device memory (values up to 1e9, different in every process), which
     breaks any leaf-by-leaf comparison of two runs.  WarpEnvWrapper.reset writes zeros into
     both when the island pass is off (mujoco_warp 3.17.0's make_data zero-fills them on the
     host; the reset makes it a guarantee of this package, not of one library version).

CHOOSING THE BACKEND: select_physics_backend(env_id, physics, device_kind, nv).
  "mjx" and "warp" are taken as given ("warp" checks that warp-lang is importable).
  "auto": a CPU device takes "mjx"; a GPU takes "warp" when the model has nv >= AUTO_WARP_MIN_NV
  and the family can run that id on Warp, else "mjx"; any other device takes "mjx".  The rule,
  its threshold and the measurements it rests on are under AUTO_WARP_MIN_NV.

`import vmaxrl.envs_warp` imports neither jax, mujoco nor warp.
"""
import contextlib
import dataclasses

import numpy as np

PHYSICS = ("mjx", "warp", "auto")

# mujoco_warp's OverflowType (mujoco-warp 3.17.0), bit -> name.
OVERFLOW_BITS = {
    1 << 0: "NEFC", 1 << 1: "NJMAX_NNZ", 1 << 2: "BROADPHASE", 1 << 3: "NARROWPHASE",
    1 << 4: "CCD", 1 << 5: "HFIELD", 1 << 6: "CONTACT_MATCH", 1 << 7: "NVMAX",
    1 << 8: "EPA_HORIZON", 1 << 9: "ITERATIONS", 1 << 10: "LS_ITERATIONS", 1 << 11: "TACTILE",
}
# The solver reached its iteration cap: a property of the solver settings, not a lost contact
# or constraint row.  brax's mjx settings (Newton, 1 iteration, 4 line-search iterations) set
# both on every step.
OVERFLOW_IGNORE = (1 << 9) | (1 << 10)
# Which pool size each bit asks to raise.
_BIT_POOL = {"NEFC": "njmax", "NJMAX_NNZ": "njmax", "BROADPHASE": "naconmax",
             "NARROWPHASE": "naconmax", "CCD": "naconmax"}

# nv (degrees of freedom) per environment id, read from the MjModel each id builds (mujoco
# 3.17.0, brax 0.14.2, mujoco_playground 0.2.0, 2026-12-08).  h1-* is the bench's h1 with
# hands (its locomotion model).  An id not here is looked up from the model the adapter
# built, when it has one; see select_physics_backend.
NV = {
    # brax (backend "mjx")
    "ant": 14, "halfcheetah": 9, "hopper": 6, "walker2d": 9, "humanoid": 23,
    "humanoidstandup": 23, "pusher": 11,
    # mujoco_playground
    "HumanoidWalk": 27, "HumanoidRun": 27, "CheetahRun": 9, "WalkerWalk": 9, "HopperHop": 7,
    "G1JoystickFlatTerrain": 35, "T1JoystickFlatTerrain": 29,
    "BerkeleyHumanoidJoystickFlatTerrain": 18, "ApolloJoystickFlatTerrain": 38,
    "H1JoystickGaitTracking": 25, "H1InplaceGaitTracking": 25, "Op3Joystick": 26,
    "Go1JoystickFlatTerrain": 18, "SpotJoystickGaitTracking": 18,
    # the bench's h1 with hands
    "h1-stand": 75, "h1-walk": 75, "h1-run": 75, "h1-reach": 75,
}

# AUTO ON A GPU: Warp from this nv up.  CALIBRATED ON A100 80G (2026-12-08 / 12-09).
# Measured in this engine on NVIDIA A100 80GB PCIe (jax 0.12.1, mujoco-mjx / mujoco-warp 3.17.0,
# warp-lang 1.20.0, playground 0.2.0; ABAB rounds with self-control noise band, 0 NaN, island
# tables 0):
#   brax:ant (nv=14, 8192 worlds):             Warp/MJX = 0.261x (band 0.101) -> MJX faster
#   brax:humanoid (nv=23, 8192 worlds):        Warp/MJX = 0.725x (band 0.104) -> MJX faster
#   HumanoidWalk (nv=27, 4096 worlds):         Warp/MJX = 1.123x (band 0.090) -> Warp faster
#   T1JoystickFlatTerrain (nv=29, 4096):       Warp/MJX = 1.683x (band 0.048) -> Warp faster
#   G1JoystickFlatTerrain (nv=35, 4096):       Warp/MJX = 2.164x (band 0.204) -> Warp faster
#   ApolloJoystickFlatTerrain (nv=38, 4096):   Warp/MJX = 1.258x (band 0.146) -> Warp faster
#   h1 with hands (nv=75, earlier GPU runs):   Warp/MJX ~ 2.2x (SAC), 3.2x-3.5x (PPO)
# The measured crossover lies strictly between nv=23 and nv=27, so AUTO_WARP_MIN_NV is set to 27
# (replacing the earlier provisional log-midpoint 32).  This puts HumanoidWalk (27), T1 (29),
# G1 (35), Apollo (38) and h1 (75) on Warp, while brax ant (14), brax humanoid (23) and smaller
# models stay on MJX.
AUTO_WARP_MIN_NV = 27

# Contact pool per world and constraint rows per world, (nacon_per_world, njmax).
# Sizing contract (updated 2026-12-12 after auditing all 54 mujoco_playground 0.2.0 default
# configs and A100 5M-step humanoid training):
#   1. Upstream floor: for any mujoco_playground registry task, resolve_pool() reads the
#      task's own default_config().njmax and rounds it up to mujoco_warp's size ladder
#      (warp_size_ladder: 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, ...).  Default
#      njmax NEVER undercuts upstream's own setting, even for tasks absent from POOL.
#   2. Training / GPU overrides: entries below raise above the upstream floor where GPU
#      scale tests or real multi-million-step training measured higher constraint counts
#      (ant (16, 64) and h1 (32, 128) scale-tested at 16,384 worlds; HumanoidWalk and
#      G1JoystickFlatTerrain verified at 0 nefc overflow across 20x8x5M-step A100 runs at
#      njmax=256).  An explicit caller warp_njmax / warp_naconmax always wins.
POOL = {
    "ant": (16, 64),                                    # GPU scale-tested (16,384 worlds)
    "halfcheetah": (16, 64),
    "hopper": (16, 64),
    "walker2d": (16, 64),
    "humanoid": (32, 128),
    "humanoidstandup": (32, 128),                       # same model as humanoid
    "CheetahRun": (16, 128),                            # upstream njmax=100 -> 128
    "HumanoidWalk": (32, 256),                          # upstream njmax=250 -> 256; A100 5M 0 ovf
    "HumanoidRun": (32, 256),                           # same model as HumanoidWalk (upstream 250)
    "HumanoidStand": (32, 256),                         # same model as HumanoidWalk (upstream 250)
    "G1JoystickFlatTerrain": (32, 256),                 # A100 8-seed 5M training 0 nefc overflow
    "T1JoystickFlatTerrain": (32, 128),                 # upstream njmax=80
    "BerkeleyHumanoidJoystickFlatTerrain": (32, 192),   # upstream njmax=60
    "ApolloJoystickFlatTerrain": (32, 192),             # upstream njmax=64
    "H1JoystickGaitTracking": (32, 128),                # upstream njmax=51
    "H1InplaceGaitTracking": (32, 128),                 # upstream njmax=51
    "Op3Joystick": (48, 256),                           # upstream njmax=144
    "h1-stand": (32, 128), "h1-walk": (32, 128), "h1-run": (32, 128), "h1-reach": (32, 128),
}
POOL_DEFAULT = (32, 128)


# ----------------------------------------------------------------------------- choosing
def warp_installed():
    """(True, "") when mjx can use its Warp implementation here, else (False, why)."""
    try:
        import mujoco.mjx.warp as mjxw
    except Exception as e:  # pragma: no cover - mujoco-mjx missing
        return False, "mujoco.mjx.warp does not import (%r)" % (e,)
    if not getattr(mjxw, "WARP_INSTALLED", False):
        return False, "warp-lang is not installed"
    return True, ""


def require_warp():
    ok, why = warp_installed()
    if not ok:
        raise ImportError(
            "physics='warp' needs MuJoCo Warp, and %s.  Install it next to mujoco-mjx with "
            "pip install 'mujoco-mjx==3.17.0' 'warp-lang==1.20.0' (or this package's "
            "'playground' extra).  warp-lang's PyPI wheel is built with CUDA 13 and needs an "
            "NVIDIA driver >= 580 for the GPU; on an older driver install the +cu12 wheel "
            "from NVIDIA's GitHub releases, or use physics='mjx'." % why)


def device_kind(device=None):
    """'cpu' | 'gpu' | 'tpu' | the platform name, for `device` or jax's first device."""
    if device is None:
        import jax
        device = jax.devices()[0]
    p = str(getattr(device, "platform", device)).lower()
    return "gpu" if p in ("gpu", "cuda", "rocm") else p


def explain_physics_backend(env_id, physics="auto", device_kind=None, nv=None,
                            warp_capable=True):
    """-> (choice, reason).  The rule of select_physics_backend, with the sentence that
    justifies the choice (adapters print it in describe())."""
    if physics not in PHYSICS:
        raise ValueError("physics must be one of %s, got %r" % (PHYSICS, physics))
    if physics == "mjx":
        return "mjx", "physics='mjx' given"
    if physics == "warp":
        if not warp_capable:
            raise ValueError("%r cannot run on MuJoCo Warp in this family (warp needs a MuJoCo "
                             "model stepped through mujoco.mjx)" % (env_id,))
        require_warp()
        return "warp", "physics='warp' given"
    kind = device_kind if device_kind is not None else globals()["device_kind"]()
    kind = {"cuda": "gpu", "rocm": "gpu"}.get(kind, kind)
    if kind != "gpu":
        return "mjx", "auto: device %s, MJX (Warp is chosen only on a GPU)" % kind
    if not warp_capable:
        return "mjx", "auto: %r has no Warp path in this family" % (env_id,)
    n = nv if nv is not None else NV.get(env_id)
    if n is None:
        return "mjx", ("auto: nv of %r unknown (not in envs_warp.NV and not given); MJX, "
                       "pass physics='warp' to force" % (env_id,))
    if int(n) < AUTO_WARP_MIN_NV:
        return "mjx", "auto: GPU, nv=%d < %d, MJX" % (int(n), AUTO_WARP_MIN_NV)
    ok, why = warp_installed()
    if not ok:
        return "mjx", "auto: GPU, nv=%d >= %d, but %s; MJX" % (int(n), AUTO_WARP_MIN_NV, why)
    return "warp", "auto: GPU, nv=%d >= %d, Warp" % (int(n), AUTO_WARP_MIN_NV)


def select_physics_backend(env_id, physics="auto", device_kind=None, nv=None,
                           warp_capable=True):
    """"mjx" or "warp" for `env_id`.

    physics      "mjx" (always MJX), "warp" (always Warp; ImportError with how to install when
                 warp-lang is missing, ValueError when the family cannot run the id on Warp),
                 "auto" (the rule in the module docstring).
    device_kind  "cpu" | "gpu" | "tpu"; None reads jax's first device.
    nv           the model's degrees of freedom; None looks env_id up in NV.
    warp_capable False when the family has no Warp path for env_id."""
    return explain_physics_backend(env_id, physics, device_kind, nv, warp_capable)[0]


# ----------------------------------------------------------------------------- the pool
@dataclasses.dataclass(frozen=True)
class WarpPool(object):
    naconmax: int            # contacts, all worlds of one vmapped call together
    njmax: int               # constraint rows, per world
    nacon_per_world: object  # int, or None when naconmax was given directly
    n_worlds: object         # int, or None when naconmax was given directly
    source: str

    def describe(self):
        return "naconmax=%d njmax=%d" % (self.naconmax, self.njmax)


def warp_size_ladder(n):
    """Round a positive count up to mujoco_warp's standard power-of-two / 1.5x size ladder
    (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, ..., 8192; above 8192 unchanged)."""
    v = int(n)
    if v <= 0:
        raise ValueError("warp_size_ladder requires a positive integer, got %r" % (n,))
    for k in range(19):
        step = (2 + (k % 2)) * (1 << (k // 2 + 3))
        if step >= v:
            return step
    return v


def upstream_playground_njmax(env_id):
    """Return mujoco_playground's own default_config().njmax for `env_id` (int), or None when
    mujoco_playground is not installed, `env_id` is not a registered task, or its config sets
    no positive njmax.  Never imports mujoco_playground at module import time."""
    if not isinstance(env_id, str) or not env_id:
        return None
    name = env_id[:-len("ViaMakeEnv")] if env_id.endswith("ViaMakeEnv") else env_id
    suite = _playground_suite(name)
    if suite is None:
        return None
    try:
        cfg = suite._cfgs[name]()
        nj = getattr(cfg, "njmax", None)
        return int(nj) if nj is not None and int(nj) > 0 else None
    except Exception:
        return None


def resolve_pool(env_id, naconmax=None, njmax=None, n_worlds=None, nacon_per_world=None):
    """The Warp pool for `env_id`.  naconmax (total) wins; otherwise nacon_per_world (or the
    POOL row of env_id, or POOL_DEFAULT) times n_worlds.  njmax: explicit value wins; otherwise
    max(POOL/POOL_DEFAULT, warp_size_ladder(upstream_playground_njmax(env_id))) so VmaxRL never
    undercuts an upstream mujoco_playground task's own njmax.  Without naconmax and n_worlds
    the total is unknown: ValueError."""
    row = POOL.get(env_id)
    src = "POOL[%r]" % env_id if row is not None else "POOL_DEFAULT"
    row = row or POOL_DEFAULT
    if njmax is not None:
        nj = int(njmax)
        nj_src = "given"
    else:
        nj = int(row[1])
        nj_src = "from " + src
        up_nj = upstream_playground_njmax(env_id)
        if up_nj is not None:
            up_floor = warp_size_ladder(up_nj)
            if up_floor > nj:
                nj_src = "upstream njmax=%d -> %d (raised above %s=%d)" % (
                    up_nj, up_floor, src, nj)
                nj = up_floor
    if naconmax is not None:
        tot, per, nw = int(naconmax), None, None
        src = "naconmax given; njmax %s" % nj_src
    else:
        if n_worlds is None:
            raise ValueError(
                "physics='warp' needs the size of the contact pool, which is a total over "
                "every world stepped together (lanes x n_envs in the engine): pass "
                "warp_n_worlds=<lanes * n_envs> (the per-world count then comes from "
                "envs_warp.POOL, or warp_nacon_per_world), or warp_naconmax=<total>.")
        per = int(nacon_per_world) if nacon_per_world is not None else int(row[0])
        nw = int(n_worlds)
        tot = per * nw
        per_src = "nacon_per_world given" if nacon_per_world is not None else src
        if nj_src.startswith("upstream ") or nj_src == "given":
            src = "%s per world x %d worlds (%s; njmax %s)" % (per, nw, per_src, nj_src)
        else:
            src = "%s per world x %d worlds (%s)" % (per, nw, per_src)
    if tot <= 0 or nj <= 0:
        raise ValueError("Warp pool must be positive: naconmax=%d njmax=%d" % (tot, nj))
    return WarpPool(naconmax=tot, njmax=nj, nacon_per_world=per, n_worlds=nw, source=src)


# ----------------------------------------------------------------------------- overflow
class WarpOverflowError(RuntimeError):
    """A world needed more contacts or constraint rows than the Warp pool holds."""


def bad_bits(bits):
    """The overflow bits that are errors (everything outside OVERFLOW_IGNORE)."""
    return int(bits) & ~OVERFLOW_IGNORE


def bit_names(bits):
    return [n for b, n in sorted(OVERFLOW_BITS.items()) if int(bits) & b] or (
        ["0x%x" % int(bits)] if int(bits) else [])


def overflow_message(bits, pool, where="", n_bad_worlds=None):
    bad = bad_bits(bits)
    names = bit_names(bad)
    raise_ = sorted({_BIT_POOL[n] for n in names if n in _BIT_POOL})
    how = []
    if "naconmax" in raise_:
        how.append("raise warp_naconmax (now %d, the contact total over all worlds stepped "
                   "together) or warp_nacon_per_world" % pool.naconmax)
    if "njmax" in raise_:
        how.append("raise warp_njmax (now %d constraint rows per world)" % pool.njmax)
    if not how:
        how.append("see mujoco_warp OverflowType for these bits")
    return ("MuJoCo Warp overflow%s: bits 0x%x %s (ignored mask 0x%x)%s; pool %s (%s).  "
            "Contacts or constraint rows were dropped, so the physics of those worlds is "
            "wrong.  To fix: %s." % (
                (" in " + where) if where else "", bad, names, OVERFLOW_IGNORE,
                (", %d world(s)" % n_bad_worlds) if n_bad_worlds is not None else "",
                pool.describe(), pool.source, "; ".join(how)))


# ----------------------------------------------------------------------------- models
def sleep_enabled(mjm):
    """True when mujoco_warp runs its island pass for this model (SLEEP on, ISLAND not off)."""
    import mujoco
    return bool(mjm.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP)) and not bool(
        mjm.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_ISLAND))


def quiet_model(mx):
    """mx with OVERFLOW_IGNORE taken out of its kernels' overflow printing (warn_overflow).
    brax's one-iteration Newton reaches the iteration cap on every step, and the kernels would
    print a line per world per step; the other bits still print."""
    imp = mx.opt._impl
    if not hasattr(imp, "warn_overflow"):
        return mx
    return mx.replace(opt=mx.opt.replace(_impl=imp.replace(
        warn_overflow=int(imp.warn_overflow) & ~OVERFLOW_IGNORE)))


def mj_model_from_brax_sys(sys_):
    """A copy of sys_.mj_model carrying every edit brax made to its mjx System.

    brax builds `sys` with mjx.put_model(mj_model) and then edits it (ant on the mjx backend:
    solver, disableflags, iterations, ls_iterations).  Warp needs an MjModel, so the edits are
    found by comparing sys_ with a fresh put_model of the same MjModel and written back onto a
    copy.  An edit that has no MjModel field to go to is refused, not dropped.
    Returns (mj_model, [names of the fields copied])."""
    import copy

    import jax
    from mujoco import mjx

    src = sys_.mj_model
    mjm = copy.deepcopy(src)
    ref = mjx.put_model(src, device=jax.devices("cpu")[0])
    copied = []

    def _differs(a, b):
        try:
            a, b = np.asarray(a), np.asarray(b)
        except Exception:
            return False
        if a.dtype == object or b.dtype == object:
            return False
        return a.shape != b.shape or not np.array_equal(a, b)

    def _write(obj, name, value, label):
        cur = getattr(obj, name)
        v = np.asarray(value)
        if isinstance(cur, np.ndarray):
            if cur.size != v.size:
                raise ValueError("brax changed %s to shape %s; the MjModel field has shape %s"
                                 % (label, v.shape, cur.shape))
            cur[...] = v.reshape(cur.shape)
        else:
            setattr(obj, name, type(cur)(v.item()) if v.ndim == 0 else v)
        copied.append(label)

    for f in dataclasses.fields(mjx.Model):
        if f.name in ("_impl", "opt", "stat"):
            continue
        if not hasattr(sys_, f.name) or not _differs(getattr(sys_, f.name), getattr(ref, f.name)):
            continue
        if not hasattr(mjm, f.name):
            raise ValueError("brax changed Model.%s, which has no MjModel field" % f.name)
        _write(mjm, f.name, getattr(sys_, f.name), f.name)
    for f in dataclasses.fields(mjx.Option):
        if f.name == "_impl":
            continue
        a, b = getattr(sys_.opt, f.name, None), getattr(ref.opt, f.name, None)
        if a is None or not _differs(a, b):
            continue
        if not hasattr(mjm.opt, f.name):
            raise ValueError("brax changed Option.%s, which has no MjOption field" % f.name)
        _write(mjm.opt, f.name, a, "opt." + f.name)
    return mjm, copied


class BraxWarpPipeline(object):
    """A brax pipeline (init / step, the interface of brax.mjx.pipeline) that steps a Warp
    model.  The state it returns is brax.mjx.base.State, as brax's own mjx pipeline returns,
    built from Warp Data; `contact` is None (brax reformats MJX's contact struct, which Warp
    Data does not have; the brax locomotion tasks do not read it)."""

    def __init__(self, mjm, pool):
        from mujoco import mjx
        self.mjm, self.pool = mjm, pool
        self.model = quiet_model(mjx.put_model(mjm, impl="warp"))
        self.data0 = mjx.make_data(mjm, impl="warp", naconmax=pool.naconmax, njmax=pool.njmax)

    @staticmethod
    def _data(state):
        from mujoco import mjx
        return mjx.Data(**{f.name: getattr(state, f.name) for f in dataclasses.fields(mjx.Data)})

    @staticmethod
    def _state(sys_, d):
        from brax.base import Motion, Transform
        from brax.mjx.base import State
        from mujoco import mjx
        x = Transform(pos=d.xpos[1:], rot=d.xquat[1:])
        cvel = Motion(vel=d.cvel[1:, 3:], ang=d.cvel[1:, :3])
        offset = Transform.create(pos=d.xpos[1:, :] - d.subtree_com[sys_.body_rootid[1:]])
        xd = offset.vmap().do(cvel)
        return State(q=d.qpos, qd=d.qvel, x=x, xd=xd, contact=None,
                     **{f.name: getattr(d, f.name) for f in dataclasses.fields(mjx.Data)})

    def init(self, sys_, q, qd, act=None, ctrl=None, unused_debug=False):
        from mujoco import mjx
        d = self.data0.replace(qpos=q, qvel=qd)
        if act is not None:
            d = d.replace(act=act)
        if ctrl is not None:
            d = d.replace(ctrl=ctrl)
        return self._state(sys_, mjx.forward(self.model, d))

    def step(self, sys_, state, act, unused_debug=False):
        from mujoco import mjx
        d = mjx.step(self.model, self._data(state).replace(ctrl=act))
        return self._state(sys_, d)


def install_brax_warp(env, pool):
    """Make the brax PipelineEnv `env` (built with backend='mjx') step on MuJoCo Warp: its
    pipeline (the `_pipeline` attribute brax's PipelineEnv picks by backend name) is replaced
    by a BraxWarpPipeline over the same MjModel, brax's edits included.  -> receipt dict."""
    if getattr(env, "backend", None) != "mjx":
        raise ValueError("Warp replaces brax's mjx pipeline; build the env with backend='mjx' "
                         "(got %r)" % getattr(env, "backend", None))
    mjm, copied = mj_model_from_brax_sys(env.sys)
    pipe = BraxWarpPipeline(mjm, pool)
    env._pipeline = pipe
    return dict(copied=copied, sleep=sleep_enabled(mjm), nv=int(mjm.nv))


def _playground_suite(reg_name):
    """The mujoco_playground suite module whose registry holds reg_name, or None (also when
    mujoco_playground is not installed)."""
    try:
        from mujoco_playground._src import dm_control_suite, locomotion, manipulation
    except ImportError:
        return None
    return next((m for m in (dm_control_suite, locomotion, manipulation)
                 if reg_name in getattr(m, "_cfgs", {})), None)


def is_playground_task(reg_name):
    """True when `reg_name` is registered in an installed mujoco_playground suite."""
    return bool(reg_name) and _playground_suite(reg_name) is not None


@contextlib.contextmanager
def playground_config(reg_name, impl, pool=None):
    """While open, mujoco_playground's default config of `reg_name` comes back with
    impl=`impl` (and, for "warp", naconmax and njmax of `pool`): the bench's make_env calls
    registry.load(name) with the default config, so this is where the choice goes in.  A config
    without an `impl` field (mujoco_playground before 0.2.0) is left alone, and so is a name no
    playground suite registers (make_env decides what it is); asking for "warp" there is
    refused.  The registered factory is put back on exit.  Yields whether the config was
    changed."""
    suite = _playground_suite(reg_name)
    if suite is None:
        if impl == "warp":
            raise ValueError("%r is not a mujoco_playground registry task; Warp goes in through "
                             "the task's config" % (reg_name,))
        yield False
        return
    orig = suite._cfgs[reg_name]

    def patched():
        cfg = orig()
        if "impl" not in cfg:
            return cfg
        cfg.impl = impl
        if impl == "warp":
            cfg.naconmax = int(pool.naconmax)
            cfg.njmax = int(pool.njmax)
        return cfg

    suite._cfgs[reg_name] = patched
    try:
        yield "impl" in orig()
    finally:
        suite._cfgs[reg_name] = orig


def playground_registry_name(env_id, resolve=None):
    """The mujoco_playground registry name an id goes to, or None when it does not go through
    the registry (the bench's h1-*, hb14_* and gym_* ids)."""
    if env_id.startswith(("h1-", "hb14_", "gym_")):
        return None
    return resolve(env_id) if resolve is not None else env_id


# ----------------------------------------------------------------------------- the wrapper
def _keystr(path):
    import jax
    return jax.tree_util.keystr(path)


def _field(name):
    return name.rsplit(".", 1)[-1]


def _rebuilt_every_step(name):
    f = _field(name)
    return f.startswith("contact__") or f in ("nacon", "ncollision")


class WarpEnvWrapper(object):
    """An EnvAdapter over an adapter whose state holds MuJoCo Warp Data.

    The engine sees only the batched leaves (see the module docstring, 1); reset zeroes the
    island index tables when the island pass is off (4); step checks the overflow bits (3):

      check_overflow=True      in the compiled step, with no host callback: a world whose
                               overflow leaf has a bit outside OVERFLOW_IGNORE gets a NaN
                               observation.  The engine counts it with its NaN events and
                               resets the world (a dropped contact is not trained on).
                               raise_on_overflow(states) reads the bits on the host and raises
                               WarpOverflowError with the pool, the bits and what to raise.
      check_overflow="strict"  also a host callback every step that raises WarpOverflowError
                               at the first such bit (tests and debugging; it syncs every
                               step, so it is not for timed runs).
      check_overflow=False     no check; the bits stay readable in the state.

    base: an object with reset(rng) -> (state, obs), step(state, action) -> (state, obs, reward,
    done, info), specs(), describe(), and optionally slot_schema() / prepare_slots(slots) /
    reset_s(rng, slots) / step_s(state, action, slots) / truncation_semantics.  pool: the WarpPool
    the Data was made with.  sleep: True when the model runs the island pass (envs_warp.sleep_enabled)."""

    def __init__(self, base, pool, check_overflow=True, sleep=False):
        import jax
        import jax.numpy as jnp
        if check_overflow not in (True, False, "strict"):
            raise ValueError("check_overflow must be True, False or 'strict', got %r"
                             % (check_overflow,))
        from mujoco.mjx.warp import types as mjxw_types
        self.base, self.pool = base, pool
        self.check_overflow, self.sleep = check_overflow, bool(sleep)
        self.truncation_semantics = getattr(base, "truncation_semantics", "termination_only")
        self.backing = getattr(base, "backing", "device")
        schema = dict(getattr(base, "slot_schema", lambda: {})() or {})
        self._has_slots = bool(schema)
        if self._has_slots:
            ref_slots = {k: jnp.asarray(s.check(s.reference)) for k, s in schema.items()}
            prep = getattr(base, "prepare_slots", None)
            if prep is not None:
                ref_slots = dict(ref_slots, **{k: v for k, v in prep(ref_slots).items()
                                               if k not in ref_slots})
            probe_reset = lambda k: base.reset_s(k, ref_slots)[0]
        else:
            probe_reset = lambda k: base.reset(k)[0]
        keys = jax.random.split(jax.random.PRNGKey(0), 2)
        one = jax.eval_shape(lambda: probe_reset(jax.random.PRNGKey(0)))
        two = jax.eval_shape(lambda: jax.vmap(probe_reset)(keys))
        p1, td1 = jax.tree_util.tree_flatten_with_path(one)
        l2, td2 = jax.tree_util.tree_flatten(two)
        if td1 != td2:
            raise RuntimeError("reset gives another tree under vmap:\n%s\n%s" % (td1, td2))
        self._treedef = td1
        self.names = [_keystr(p) for p, _ in p1]
        self.kept, self.shared, self.leaf_table = [], [], []
        for i, ((_, a), b) in enumerate(zip(p1, l2)):
            if tuple(b.shape) == (2,) + tuple(a.shape):
                self.kept.append(i)
                kind = "batched"
            elif tuple(b.shape) == tuple(a.shape):
                if _field(self.names[i]) not in mjxw_types.DATA_NON_VMAP:
                    raise RuntimeError("leaf %s is not batched under vmap and is not a Warp "
                                       "shared field (DATA_NON_VMAP)" % self.names[i])
                self.shared.append(i)
                kind = "shared"
            else:
                raise RuntimeError("leaf %s: %s -> %s under vmap"
                                   % (self.names[i], a.shape, b.shape))
            self.leaf_table.append((self.names[i], kind, tuple(a.shape), str(a.dtype)))
        self._kept_dtype = [p1[i][1].dtype for i in self.kept]
        pos = {i: j for j, i in enumerate(self.kept)}
        ovf = [pos[i] for i in self.kept if self.names[i].endswith("._impl.overflow")]
        if len(ovf) != 1:
            raise RuntimeError("expected one _impl.overflow leaf in the state, found %d" % len(ovf))
        self._ovf = ovf[0]
        self._maps = [pos[i] for i in self.kept
                      if _field(self.names[i]) in ("map_dof2idof", "map_idof2dof")]
        self._shared_value = {}
        if self.shared:
            leaves = jax.tree_util.tree_leaves(jax.jit(probe_reset)(keys[0]))
            for i in self.shared:
                a = p1[i][1]
                if _rebuilt_every_step(self.names[i]):
                    self._shared_value[i] = ("full", 0, a.dtype)
                else:
                    v = np.asarray(jax.device_get(leaves[i]))
                    if v.size and np.all(v == v.flat[0]):
                        self._shared_value[i] = ("full", v.flat[0].item(), a.dtype)
                    else:
                        self._shared_value[i] = ("const", v, a.dtype)

    # ---- strip / reinject
    def strip(self, state):
        import jax
        import jax.numpy as jnp
        leaves = jax.tree_util.tree_leaves(state)
        if len(leaves) != self._treedef.num_leaves:
            raise RuntimeError("strip: %d leaves, the reset tree has %d"
                               % (len(leaves), self._treedef.num_leaves))
        # brax's step may hand back a Python scalar where reset gave an array; the dtype reset
        # gave keeps the carried tuple one structure.
        return tuple(jnp.asarray(leaves[i], dtype=self._kept_dtype[j])
                     for j, i in enumerate(self.kept))

    def reinject(self, kept):
        import jax
        import jax.numpy as jnp
        out = [None] * self._treedef.num_leaves
        for i, x in zip(self.kept, kept):
            out[i] = x
        for i, (kind, v, dt) in self._shared_value.items():
            if kind == "full":
                out[i] = jnp.full(self.leaf_table[i][2], v, dtype=dt)
            else:
                out[i] = jnp.asarray(v, dtype=dt)
        return jax.tree_util.tree_unflatten(self._treedef, out)

    # ---- EnvAdapter surface
    def specs(self):
        return self.base.specs()

    def describe(self):
        return self.base.describe()

    def slot_schema(self):
        fn = getattr(self.base, "slot_schema", None)
        return fn() if fn is not None else {}

    def prepare_slots(self, slots):
        fn = getattr(self.base, "prepare_slots", None)
        return fn(slots) if fn is not None else slots

    def _finish_reset(self, st, obs):
        import jax.numpy as jnp
        kept = self.strip(st)
        if not self.sleep and self._maps:
            kept = tuple(jnp.zeros_like(x) if j in self._maps else x for j, x in enumerate(kept))
        return kept, obs

    def _finish_step(self, nxt, obs, rew, done, info):
        import jax
        import jax.numpy as jnp
        kept = self.strip(nxt)
        if self.check_overflow is False:
            return kept, obs, rew, done, info
        bad = jnp.bitwise_and(kept[self._ovf], jnp.int32(~OVERFLOW_IGNORE)) != 0
        if self.check_overflow == "strict":
            cb = jax.pure_callback(self._host_raise, jax.ShapeDtypeStruct((), jnp.int32),
                                   kept[self._ovf], vmap_method="broadcast_all")
            # The callback's result feeds the reward, so the compiled program cannot drop it.
            rew = jnp.where(cb != 0, jnp.nan, rew)
        obs = jnp.where(bad, jnp.nan, obs)
        return kept, obs, rew, done, info

    def reset(self, rng):
        st, obs = self.base.reset(rng)
        return self._finish_reset(st, obs)

    def step(self, state, action):
        nxt, obs, rew, done, info = self.base.step(self.reinject(state), action)
        return self._finish_step(nxt, obs, rew, done, info)

    def reset_s(self, rng, slots):
        if self._has_slots:
            st, obs = self.base.reset_s(rng, slots)
        else:
            st, obs = self.base.reset(rng)
        return self._finish_reset(st, obs)

    def step_s(self, state, action, slots):
        if self._has_slots:
            nxt, obs, rew, done, info = self.base.step_s(self.reinject(state), action, slots)
        else:
            nxt, obs, rew, done, info = self.base.step(self.reinject(state), action)
        return self._finish_step(nxt, obs, rew, done, info)

    # ---- host checks
    def _host_raise(self, bits):
        bits = np.asarray(bits).astype(np.int64)
        bad = bits & ~OVERFLOW_IGNORE
        if (bad != 0).any():
            raise WarpOverflowError(overflow_message(
                int(np.bitwise_or.reduce(bad.reshape(-1))), self.pool, self.base.describe(),
                int((bad != 0).sum())))
        return np.zeros(bits.shape, np.int32)

    def overflow_bits(self, states):
        """Bitwise OR of the overflow leaf over every world of a (batched) wrapper state."""
        import jax
        b = np.asarray(jax.device_get(states[self._ovf])).astype(np.int64).reshape(-1)
        return int(np.bitwise_or.reduce(b)) if b.size else 0

    def raise_on_overflow(self, states, where=""):
        """Raise WarpOverflowError when any world of `states` holds an overflow bit outside
        OVERFLOW_IGNORE.  Returns the OR of all bits otherwise (ignored bits included)."""
        import jax
        b = np.asarray(jax.device_get(states[self._ovf])).astype(np.int64).reshape(-1)
        bad = b & ~OVERFLOW_IGNORE
        if (bad != 0).any():
            raise WarpOverflowError(overflow_message(
                int(np.bitwise_or.reduce(bad)), self.pool, where or self.base.describe(),
                int((bad != 0).sum())))
        return int(np.bitwise_or.reduce(b)) if b.size else 0
