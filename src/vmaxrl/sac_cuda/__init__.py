"""vmaxrl.sac_cuda -- hand-written CUDA kernels for the SAC update, with bfloat16 tensor-core products.

algos_sac.make_algo(..., cuda_kernels="auto") uses them when they can run and keeps the jax/XLA update
otherwise.  ``import vmaxrl`` never imports this package, and importing it imports neither jax nor anything
that compiles: everything below runs on demand.

  probe()          -> dict: can the kernels run here, and from where would they come (never raises)
  is_available()   -> bool
  backend_mode()   -> "auto" | "on" | "off", from the environment variable VMAXRL_SAC_CUDA
  can_accelerate() -> (bool, reason) for one SAC configuration
  make_cuda_update(...) -> the CUDA update function (builds or loads the libraries first)
  select_update(...)    -> (update or None, active, reason): what make_algo calls

Environment variables:
  VMAXRL_SAC_CUDA               auto (default) | on | 1 | off | 0; read when make_algo's cuda_kernels is "auto"
  VMAXRL_SAC_CUDA_PREBUILT_DIR  directory of prebuilt libraries (see build.py)
  VMAXRL_SAC_CUDA_CACHE_DIR     build cache (default ~/.cache/vmaxrl/sac_cuda)
  VMAXRL_NVCC / NVCC            the CUDA compiler; CXX the host C++ compiler
  VMAXRL_SAC_CUDA_CB            0 registers the FFI targets without the command-buffer trait
  VMAXRL_SAC_CUDA_BUILD_JOBS    parallel library builds (default min(8, cpu count))
"""
import os

MODES = ("auto", "on", "off")
_ENV_VALUES = {"auto": "auto", "": "auto", "on": "on", "1": "on", "off": "off", "0": "off"}
_LAST = {}   # the last select_update decision, for diagnostics()


def backend_mode():
    """VMAXRL_SAC_CUDA: "auto" (default; also when unset or empty), "on" ("on" / "1"), "off" ("off" / "0").
    Any other value raises ValueError."""
    raw = os.environ.get("VMAXRL_SAC_CUDA", "auto")
    v = _ENV_VALUES.get(raw.strip().lower())
    if v is None:
        raise ValueError("VMAXRL_SAC_CUDA must be one of auto, on, 1, off, 0; got %r" % (raw,))
    return v


def resolve_mode(cuda_kernels):
    """make_algo's cuda_kernels -> ("auto" | "on" | "off", where it came from).  "auto" (or None) defers to
    VMAXRL_SAC_CUDA; True / "on" / "1" and False / "off" / "0" are explicit."""
    if isinstance(cuda_kernels, bool):
        return ("on" if cuda_kernels else "off"), "cuda_kernels=%r" % (cuda_kernels,)
    if cuda_kernels is None or cuda_kernels == "auto":
        m = backend_mode()
        return m, ("VMAXRL_SAC_CUDA=%s" % os.environ.get("VMAXRL_SAC_CUDA") if m != "auto" else "auto")
    if cuda_kernels in ("on", "1"):
        return "on", "cuda_kernels=%r" % (cuda_kernels,)
    if cuda_kernels in ("off", "0"):
        return "off", "cuda_kernels=%r" % (cuda_kernels,)
    raise ValueError("cuda_kernels must be 'auto', 'on', 'off' or a bool, got %r" % (cuda_kernels,))


def _device_arch():
    """'XY' of the default jax device's compute capability (raises when it is not a CUDA GPU)."""
    import jax
    dev = jax.devices()[0]
    cc = getattr(dev, "compute_capability", None)
    if dev.platform != "gpu" or cc is None:
        raise RuntimeError("the default jax device %s is not a CUDA GPU" % (dev,))
    return "".join(str(cc).split(".")[:2])


def probe():
    """Whether the SAC CUDA kernels can run in this process, without building anything and without raising.
    Returns {available, reason, mode ("prebuilt" | "jit" | "unavailable"), arch ("80", ... or None), nvcc,
    cxx, ffi_include_ok, prebuilt_dir}."""
    out = dict(available=False, reason="", mode="unavailable", arch=None, nvcc=None, cxx=None,
               ffi_include_ok=False, prebuilt_dir=None)
    try:
        from . import build
        out["nvcc"] = build.find_nvcc()
        out["cxx"] = build.find_cxx()
        out["prebuilt_dir"] = build.find_prebuilt_dir()
        out["ffi_include_ok"] = build.ffi_include_dir() is not None
        import jax
        backend = jax.default_backend()
        if backend != "gpu":
            out["reason"] = "the jax default backend is %r, not a CUDA GPU" % (backend,)
            return out
        dev = jax.devices()[0]
        pv = str(getattr(getattr(dev, "client", None), "platform_version", "")).lower()
        if "rocm" in pv or "hip" in pv:
            out["reason"] = "the GPU backend is ROCm, not CUDA"
            return out
        cc = getattr(dev, "compute_capability", None)
        if cc is None:
            out["reason"] = "the default device reports no compute capability"
            return out
        arch = "".join(str(cc).split(".")[:2])
        out["arch"] = arch
        if int(arch) < build.MIN_ARCH:
            out["reason"] = "compute capability %s is below 8.0 (sm_80): no bf16 / tf32 mma.sync" % (cc,)
            return out
        if out["prebuilt_dir"] and build.prebuilt_has_arch(out["prebuilt_dir"], arch):
            out.update(available=True, mode="prebuilt",
                       reason="prebuilt libraries for sm_%s in %s" % (arch, out["prebuilt_dir"]))
            return out
        if not out["ffi_include_ok"]:
            out["reason"] = "no prebuilt libraries for sm_%s and jax's XLA FFI headers were not found" % arch
            return out
        if not out["nvcc"]:
            out["reason"] = "no prebuilt libraries for sm_%s and no nvcc found" % arch
            return out
        if not out["cxx"]:
            out["reason"] = "no prebuilt libraries for sm_%s and no host C++ compiler found" % arch
            return out
        out.update(available=True, mode="jit", reason="build for sm_%s with %s" % (arch, out["nvcc"]))
        return out
    except Exception as e:  # probe never raises
        out["reason"] = "probe failed: %s: %s" % (type(e).__name__, e)
        out["available"], out["mode"] = False, "unavailable"
        return out


def is_available():
    return bool(probe()["available"])


def can_accelerate(obs_dim, act_dim, batch_size, hidden=256, compute_dtype="bfloat16", actor_obs_dim=None):
    """(ok, reason) for one SAC configuration: hidden width 256, batch 256, float32 arrays (jax_enable_x64
    off), a known compute mode, valid actor_obs_dim (when given), and probe() available."""
    if int(hidden) != 256:
        return False, "hidden width %d (the kernels are built for 256)" % hidden
    if int(batch_size) != 256:
        return False, "batch size %d (the kernels are built for 256)" % batch_size
    if int(obs_dim) < 1 or int(act_dim) < 1:
        return False, "empty observation or action"
    if actor_obs_dim is not None and not (1 <= int(actor_obs_dim) <= int(obs_dim)):
        return False, "actor_obs_dim %r out of [1, %d]" % (actor_obs_dim, int(obs_dim))
    if compute_dtype not in (None, "float32", "bfloat16"):
        return False, "compute_dtype %r" % (compute_dtype,)
    try:
        import jax
        if bool(jax.config.jax_enable_x64):
            return False, "jax_enable_x64 is on (the kernels take float32 only)"
    except Exception as e:
        return False, "jax unusable: %s" % e
    p = probe()
    if not p["available"]:
        return False, p["reason"]
    return True, "%s (%s)" % (p["reason"], p["mode"])


def make_cuda_update(obs_dim, act_dim, compute_dtype="bfloat16", target_entropy=None, log_std_max=2.0,
                     freeze_alpha=False, actor_obs_dim=None):
    """The CUDA SAC update (update.make_update); builds or loads every library it needs first."""
    from . import update
    return update.make_update(obs_dim, act_dim, compute_dtype=compute_dtype, target_entropy=target_entropy,
                              log_std_max=log_std_max, freeze_alpha=freeze_alpha,
                              actor_obs_dim=actor_obs_dim)


def select_update(mode, obs_dim, act_dim, batch_size, hidden=256, compute_dtype="bfloat16", target_entropy=None,
                  log_std_max=2.0, freeze_alpha=False, actor_obs_dim=None, origin=""):
    """mode "auto" | "on" | "off" -> (update or None, active, reason).  "off": None.  "auto": the CUDA update
    when can_accelerate and the libraries build / load, else None with the reason.  "on": as auto, but a
    RuntimeError naming the reason instead of None."""
    if mode == "off":
        res = (None, False, "switched off (%s)" % (origin or "off"))
    else:
        ok, why = can_accelerate(obs_dim, act_dim, batch_size, hidden, compute_dtype,
                                 actor_obs_dim=actor_obs_dim)
        upd = None
        if ok:
            try:
                upd = make_cuda_update(obs_dim, act_dim, compute_dtype=compute_dtype,
                                       target_entropy=target_entropy, log_std_max=log_std_max,
                                       freeze_alpha=freeze_alpha, actor_obs_dim=actor_obs_dim)
                from . import samp_ops
                sok, swhy = samp_ops.supported()
                why = "CUDA kernels, %s, %s; %s" % (
                    "bfloat16 tensor cores" if compute_dtype == "bfloat16" else "float32 (tf32 / 3xtf32)", why,
                    "sampling by the kernel" if sok else "sampling by jax: " + swhy)
            except Exception as e:
                ok, why = False, "building or loading the CUDA libraries failed: %s: %s" % (type(e).__name__,
                                                                                           str(e)[:2000])
        if not ok and mode == "on":
            _LAST.update(active=False, reason=why)
            raise RuntimeError("SAC CUDA kernels requested (%s) but unavailable: %s" % (origin or "on", why))
        res = (upd, ok, why if ok else "XLA update: %s" % why)
    _LAST.clear()
    _LAST.update(active=res[1], reason=res[2])
    return res


def diagnostics():
    """The last select_update decision of this process ({} before any) and a fresh probe()."""
    return dict(last=dict(_LAST), probe=probe())
