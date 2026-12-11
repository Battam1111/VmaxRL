"""core.boot -- engine startup environment.  MUST be imported BEFORE jax.

Everything here is an environment default, not a code path: the protected trainers set the
same variables with os.environ.setdefault, so an explicit export always wins and no
protected byte is touched.  Three decisions, each measured, each reversible by one env var.

--------------------------------------------------------------------------------------
(1) COMPILATION CACHE ON LOCAL DISK.        GRID_CACHE_DIR=<path>   (default: per user,
    $XDG_CACHE_HOME/vmaxrl/jax, or ~/.cache/vmaxrl/jax when XDG_CACHE_HOME is unset; until
    2026-10-05 the default was the shared /tmp/jax_cache_local, which every user of a
    machine wrote into)
    The historical default is a shared network cache directory: 3.1 GB and ~6900 entries on
    the shared 2.1 PB network filesystem.  Measured, same binary, same warm state, ONLY the
    cache directory changed (200k steps, h1-walk, one card):

                        startup_s        process wall
      serial   network      22.4              60.6      <- barely notices
      serial   local        21.5              55.5
      grid L=1 network      50.7              82.4      <- +27.6 s
      grid L=1 local        23.1              53.3
      grid L=8 network      93.1             157.2      <- +70.2 s
      grid L=8 local        22.8              84.9

    Steady-state throughput is identical either way (grid L=8: 2367 vs 2381 steps/s per
    lane) -- it is purely a startup-path cost, which is why it hid inside a whole-run
    average.  End-to-end at L=8 this moved 3.08x -> 4.68x against serial.

(2) CACHE SEEDING.                          GRID_CACHE_SEED=0 to disable
    /tmp is per-instance, so a fresh instance starts cold.  A whole h1-walk run's entries
    measured 8.0 MB across 12 files, so copying the most-recently-USED slice of the shared
    cache is cheap enough to be worth it -- bounded, and ranked by JAX's own '-atime'
    sidecar files so the copy is the entries something actually used, not an arbitrary
    prefix.  Worst case for a bad guess is a cold compile, i.e. the status quo.

(3) COMMAND BUFFERS ON, GEMM AUTOTUNING PINNED OFF.
                                            GRID_COMMAND_BUFFERS=0 to opt OUT
                                            GRID_AUTOTUNE_PIN=0     to unpin autotuning
    THIS DEFAULT WAS REVERSED TWICE, AND THE SECOND REVERSAL RETRACTS THE FIRST.

    History, because the retraction is the point.  Command buffers were switched OFF on
    2026-08-04 on this evidence (h1-walk, seed 42, n_envs 64, only the flag differing):

      gradient updates   16        32        64        128
      actor  max|diff|   5.937e-03 6.861e-03 1.341e-02 3.418e-02
      critic max|diff|   5.151e-03 7.118e-03 1.131e-02 2.241e-02

    read against a 5.960e-08 (one float32 ULP) float-order signature, i.e. five orders of
    magnitude too big to be reduction order, therefore "the flag changes the mathematics".

    THAT READING WAS WRONG, AND IT WAS WRONG FOR A NAMEABLE REASON: the comparison had no
    A-vs-A control.  Re-run on 2026-08-05 WITH one, the all-off arm compared against
    ITSELF across processes produces deviations of 4.852e-03 / 5.623e-03 / 5.821e-03 at
    that same first rung.  The 5.937e-03 that convicted the flag sits INSIDE its own null
    band, 0.13 standard deviations from the same-flag mean.  What was measured was this
    GPU's run-to-run nondeterminism, and it was attributed to the only thing that had been
    varied.

    The real source, isolated by bisection on a bit-exact substrate (CartpoleBalance; GPU
    h1-walk cannot be used for this because its humanoid contact physics diverges at step
    320, long before the first gradient update):

      autotune 4 (build default), command buffers OFF : 3 / 31 runs land off-reference
      autotune 4 (build default), command buffers ON  : 11 / 52
        -> Fisher p = 0.2329, NOT separable: capture does not change the rate
      autotune 0 (pinned), every command-buffer setting : 0 / 34
        -> Fisher p = 0.0096 vs autotune 4: pinning the GEMM algorithm removes the flip

    The culprit is the autotuner's algorithm lottery, re-drawn per compile.  Pinned to
    level 0, the proposed setting is bit-identical to all-off over 52 runs (the exact
    FUSION,CUBLAS,CUSTOM_CALL arm: 14/14), and pinning does not itself move the answer
    (autotune 0 vs 4 max|diff| = 0 at all four rungs).

    So the engine's rule -- a performance change may move scheduling, fusion or IO, never
    the mathematics -- is now SATISFIED, not violated: command buffers are scheduling.
    Throughput, four same-round interleaved rounds on an idle box, h1-walk / sac / 1024
    envs / L=1 / 204800 steps / one card, steady_lane_fps, with an A-vs-A duplicate arm as
    the empirical zero:

      off@at4 (the old default)  6371 fps        A-vs-A duplicate arm : -2.28%  (the zero)
      fullon@at0 (this default)  9601 fps        proposal vs old default : +50.76%
      pooled cv 1.69%  ->  signal threshold 3.39%; +50.76% clears it by 15x

    Evidence: R1/R2/R3 gate reports 2026-08-05; bisection under /tmp/cbbisect (CENSUS,
    NULLBAND, AUTOTUNE, FLIPRATE tables); harness cb_numeric_check.sh.

    LIMIT OF THE CLAIM, stated because it bounds the default: bit-level reproduction was
    demonstrated on CartpoleBalance, not on h1-walk, and on ONE GPU model (RTX 4090) with
    ONE jaxlib (0.4.35).  "Numerically inert" means inert at fixed GEMM algorithm
    selection; that is why the autotune pin ships WITH the command buffers and not after
    them.  Unpinning one without the other reopens the lottery this pin closes.

    NOT ADOPTED -- latency-hiding scheduler.  '--xla_gpu_enable_latency_hiding_scheduler=true'
    HARD-ABORTS this jaxlib (0.4.35) at compile time, for serial and grid alike:
        2026-08-04 11:21:00.261579: F external/xla/xla/service/gpu/gpu_hlo_schedule.cc:475]
        Check failed: (config.collective_broadcast_overlap_limit <=
        config.parallel_collective_overlap_limit) && (
    Reproduced 4/4 (serial+grid x with/without command buffers); logs archived in the
    project's own evidence tree.  It would need the two
    collective overlap limits set consistently, and it targets collective overlap on a
    single-GPU workload with no collectives, so it is not pursued.
--------------------------------------------------------------------------------------
"""
import os
import re
import shutil
import time


def default_local_cache():
    """The default persistent compilation cache: one per user, never a shared directory.

    $XDG_CACHE_HOME/vmaxrl/jax, or ~/.cache/vmaxrl/jax when XDG_CACHE_HOME is unset or
    empty.  Until 2026-10-05 this was the literal /tmp/jax_cache_local, shared by every
    user of a machine (driver's ruling, 2026-10-05).  Only WHERE the cache lives moves;
    GRID_CACHE_DIR and JAX_COMPILATION_CACHE_DIR still override it (configure()).
    A RELATIVE XDG_CACHE_HOME counts as unset: the XDG Base Directory specification says
    such a value is invalid and must be ignored (2026-10-05, work order K2)."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = xdg if (xdg and os.path.isabs(xdg)) else os.path.join(os.path.expanduser("~"),
                                                                ".cache")
    return os.path.join(base, "vmaxrl", "jax")


# Seed sources for the local compilation cache.  Empty in the published package: a
# shared cache is a site fact, supplied by deployment (see seed_local_cache(src=...)).
SHARED_CACHE_HINTS = ()
CB_ON = "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL"
CB_OFF = "--xla_gpu_enable_command_buffer="
AUTOTUNE_PIN = "--xla_gpu_autotune_level=0"
# Work order SP2 (c), OFF by default: GRID_WHILE_DOUBLE_BUFFERING=1 adds this flag (XLA
# rewrites a while loop so two iterations share one body; fusion boundaries move, so the
# bits may move too).  Unset, XLA_FLAGS is exactly what it was.
WHILE_DOUBLE_BUFFERING = "--xla_gpu_enable_while_loop_double_buffering=true"
SEED_MAX_FILES = 240
SEED_MAX_BYTES = 512 * 1024 * 1024
# COMPILATION-CACHE CEILING.  Derived, not picked (all three figures measured on this box
# 2026-08-06):
#   largest cache ever observed here    3.3 GB / 14066 entries (the shared
#                                       network cache directory)
#   this engine's own seeding bound     512 MB (SEED_MAX_BYTES above)
#   free space on the local overlay     211 GB
# 32 GiB is ~10x the largest cache that has ever existed here and ~64x the seed bound, so
# eviction can never fire on this workload, while still being a finite number that fits in
# 15% of free space.  Its ONLY job is to be non-negative; it is a ceiling, not a target,
# and if a future workload ever approaches it the right response is to re-measure, not to
# raise it reflexively.  See configure() for why it is applied behind a guard.
CACHE_MAX_BYTES = 32 * 1024 ** 3


def _truthy(v, default=True):
    if v is None:
        return default
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


def _filelock_available():
    """Is `filelock` importable?  A CAPABILITY question, and it gates the compilation-cache
    ceiling in configure() below.

    importlib.util.find_spec rather than a real import: this runs before jax and has no
    business pulling a package into the process just to look at it.  Any exception is
    reported as False, because the only thing the caller needs to know is whether jax will
    be able to honour the ceiling, and a find_spec that raises means it will not.
    """
    try:
        import importlib.util
        return importlib.util.find_spec("filelock") is not None
    except Exception:
        return False


def _installed_version(pkg):
    """A package's version from its METADATA, without importing it.  Recorded in the
    ignition confession for forensics and deliberately NEVER used as a branch condition;
    see the guard in configure()."""
    try:
        import importlib.metadata
        return importlib.metadata.version(pkg)
    except Exception:
        return None


# ---- GEMM AUTOTUNING: TUNE ONCE, STORE, LOAD IN EVERY PROCESS (work order AT1, 2026-10-06) --
# GRID_AUTOTUNE=pin  (the default): --xla_gpu_autotune_level=0, exactly as before.
# GRID_AUTOTUNE=once (opt-in)     : the autotuner runs at XLA's own level, and its choices
#     are kept in XLA's per-fusion autotune store, a directory keyed by GPU model, driver,
#     the jax / jaxlib / CUDA-plugin versions, the CUDA library versions and the other
#     XLA_FLAGS (normalised; any of them may steer what the autotuner tries).  The first
#     process on a machine tunes and writes the store; every later process reads the same
#     choices back instead of drawing them again, which is what made level 4 differ from
#     run to run (the per-compile algorithm lottery, see the module docstring).  A store
#     with no entries is tuned and filled, never replaced by the pin; the status (entries at
#     start and now, and how many are new) is printed at exit and carried in exe_reuse's
#     records.  New entries are reported as a count only: several processes may share one
#     store, so a count that grew does not say which of them tuned (merge ruling, 2026-10-06).
#     Compiled programs follow the store's CONTENTS, not only its path (merge ruling item 1):
#     jax's persistent-cache key holds XLA_FLAGS, so the store's path, but not what is in it,
#     and a program compiled before the store held its choices would otherwise be loaded
#     after.  So once mode moves the compilation cache to a sibling directory named after
#     the store's digest at process start, <cache>_at-<16 hex> (a sibling, because jax's
#     size cap only counts files at the top of its directory), and exe_reuse puts the same
#     digest into its keys (autotune_key_fact) and follows the cache to <...>_executables.
#     Known edges: a program compiled after this process tuned new fusions is still filed
#     under the start digest, so the next process (a new digest) compiles it once more; old
#     _at-* directories are not removed.  jax's own cache-key hook was not used: it is read
#     from jax internals after import, and this module runs before jax is imported.
_AT_CACHE_SUFFIX = re.compile(r"_at-[0-9a-f]{16}$")
AUTOTUNE_ENV = "GRID_AUTOTUNE"
AUTOTUNE_DIR_ENV = "GRID_AUTOTUNE_DIR"
AUTOTUNE_MODES = ("pin", "once")
AUTOTUNE_STORE_FLAG = "--xla_gpu_per_fusion_autotune_cache_dir"
_AUTOTUNE_STATE = {"mode": "pin"}
_AUTOTUNE_ATEXIT = False


def autotune_mode():
    """'pin' (default) or 'once', from GRID_AUTOTUNE.  Any other value is refused."""
    raw = os.environ.get(AUTOTUNE_ENV)
    v = (raw or "pin").strip().lower()
    if v not in AUTOTUNE_MODES:
        raise ValueError("%s=%r: expected one of %s" % (AUTOTUNE_ENV, raw,
                                                       ", ".join(AUTOTUNE_MODES)))
    return v


def _gpu_key_facts():
    """GPU model and driver of the first visible card, from nvidia-smi (jax is not imported
    yet).  Raises when they cannot be read: a store keyed without them could hand one GPU's
    choices to another."""
    import subprocess
    vis = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    cmd = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    if vis:
        cmd[1:1] = ["-i", vis]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        line = out.stdout.strip().splitlines()[0] if out.returncode == 0 else ""
    except Exception as e:
        line, out = "", e
    name, _, driver = line.partition(",")
    if not name.strip() or not driver.strip():
        raise RuntimeError(
            "%s=once needs the GPU model and driver for the store key, and `%s` gave none "
            "(%r). Unset %s to keep the pinned autotuner." % (AUTOTUNE_ENV, " ".join(cmd),
                                                              out, AUTOTUNE_ENV))
    return {"gpu": name.strip(), "driver": driver.strip(), "visible_device": vis or None}


def autotune_store_key(facts):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()[:16]


_CUDA_SYSTEM_LIBS = ("libcudart.so", "libcublas.so", "libcublasLt.so", "libcudnn.so",
                     "libnvJitLink.so")


def _cuda_library_facts():
    """The CUDA libraries the autotuner's choices depend on, for the store key (merge ruling
    item 2, 2026-10-06): the versions of every installed `nvidia-*` Python distribution (the
    pip wheels jax's CUDA plugin loads), and the real file names of the CUDA libraries the
    system linker would find (`ldconfig -p` and LD_LIBRARY_PATH), for a stack that uses the
    system's copy.  Both are recorded whichever one is in use: keying on a library that is
    not loaded only costs a new store, while missing the one that is could hand choices
    tuned under one cuBLAS to another.  When one name is installed twice, the copy first on
    sys.path is keyed, the one an import loads."""
    import glob
    import subprocess
    pip = {}
    try:
        import importlib.metadata
        for dist in importlib.metadata.distributions():
            name = (dist.metadata.get("Name") or "").strip().lower().replace("_", "-")
            if name.startswith("nvidia-"):
                pip.setdefault(name, dist.version)
    except Exception:
        pass
    found = set()
    paths = []
    for exe in ("ldconfig", "/sbin/ldconfig", "/usr/sbin/ldconfig"):
        try:
            out = subprocess.run([exe, "-p"], capture_output=True, text=True, timeout=20)
        except Exception:
            continue
        if out.returncode == 0:
            for line in out.stdout.splitlines():
                lib, _, target = line.partition("=>")
                if lib.strip().startswith(_CUDA_SYSTEM_LIBS) and target.strip():
                    paths.append(target.strip())
            break
    for d in (os.environ.get("LD_LIBRARY_PATH") or "").split(os.pathsep):
        if d:
            for n in _CUDA_SYSTEM_LIBS:
                paths.extend(glob.glob(os.path.join(d, n + "*")))
    for q in paths:
        try:
            found.add(os.path.basename(os.path.realpath(q)))
        except Exception:
            pass
    return {"pip": dict(sorted(pip.items())), "system": sorted(found)}


def _normalized_xla_flags(flags):
    """XLA_FLAGS as a sorted list of tokens, the last setting of a flag winning, without the
    store's own directory flag: two strings that set the same flags compare equal."""
    last = {}
    for tok in (flags or "").split():
        name = tok.split("=", 1)[0]
        if name != AUTOTUNE_STORE_FLAG:
            last[name] = tok
    return sorted(last.values())


def _autotune_entry_names(d):
    """Store entries: the regular files XLA wrote, without hidden or temporary names."""
    try:
        return sorted(e.name for e in os.scandir(d) if e.is_file() and not e.name.startswith(".")
                      and not e.name.endswith(".tmp") and e.name != "key.json")
    except OSError:
        return []


def _autotune_entries(d):
    return len(_autotune_entry_names(d))


def autotune_store_digest(d):
    """sha256 over the store directory's path and the name and content hash of every entry.
    Two stores with the same entries in the same place give the same digest; one added,
    removed or changed entry gives another.  An entry that cannot be read is hashed as such,
    so it changes the digest instead of vanishing from it."""
    import hashlib
    import json
    items = []
    for name in _autotune_entry_names(d):
        try:
            with open(os.path.join(d, name), "rb") as f:
                items.append([name, hashlib.sha256(f.read()).hexdigest()])
        except OSError as e:
            items.append([name, "unreadable: %s" % type(e).__name__])
    return hashlib.sha256(json.dumps([os.path.abspath(d), items]).encode("utf-8")).hexdigest()


def autotune_key_fact():
    """What a compiled-program key must carry about the autotune store: None when XLA_FLAGS
    names no store (pin mode; keys stay exactly as they were), else the store's digest.  In a
    process that configure()d once mode this is the digest taken at process start, the one the
    compilation cache directory was chosen by; otherwise it is computed now."""
    d = _flag_value(os.environ.get("XLA_FLAGS", ""), AUTOTUNE_STORE_FLAG)
    if not d:
        return None
    s = _AUTOTUNE_STATE
    if s.get("mode") == "once" and s.get("dir") == d and s.get("store_digest"):
        return s["store_digest"]
    return autotune_store_digest(d)


def _flag_value(flags, name):
    for tok in (flags or "").split():
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return None


# ---- AUTOTUNE STORE KEY: CUDA PLUGIN DETECTION ---------------------------------------
def _installed_cuda_plugins():
    """Return (plugin_version, pjrt_version) for whichever jax CUDA major is installed
    (cuda12 or cuda13)."""
    p12, j12 = _installed_version("jax-cuda12-plugin"), _installed_version("jax-cuda12-pjrt")
    p13, j13 = _installed_version("jax-cuda13-plugin"), _installed_version("jax-cuda13-pjrt")
    if p13 or j13:
        return p13, j13
    return p12, j12


def _setup_autotune_store(cache):
    """Choose and create the store directory; return the flag to append (None when the
    operator already set one) and the state recorded for this process."""
    import json
    flags = os.environ.get("XLA_FLAGS", "")
    given = _flag_value(flags, AUTOTUNE_STORE_FLAG)
    prev = _AUTOTUNE_STATE
    if given and prev.get("mode") == "once" and prev.get("dir") == given:
        # configure() called again in this process: the flag is the one it appended the
        # first time, so the store, its source and its count at process start stay as they were.
        return None, dict(prev)
    cuda_plugin, cuda_pjrt = _installed_cuda_plugins()
    facts = dict(_gpu_key_facts(), jax=_installed_version("jax"),
                 jaxlib=_installed_version("jaxlib"),
                 cuda_plugin=cuda_plugin,
                 cuda_pjrt=cuda_pjrt,
                 cuda_libraries=_cuda_library_facts(),
                 xla_flags=_normalized_xla_flags(flags))
    facts.pop("visible_device")
    key = autotune_store_key(facts)
    if given:
        d, source = given, "XLA_FLAGS (operator)"
    else:
        root = os.environ.get(AUTOTUNE_DIR_ENV) or (cache.rstrip("/\\") + "_autotune")
        d, source = os.path.join(root, key), (AUTOTUNE_DIR_ENV if os.environ.get(
            AUTOTUNE_DIR_ENV) else "next to the compilation cache")
    os.makedirs(d, exist_ok=True)
    kf = os.path.join(d, "key.json")
    if not given and not os.path.exists(kf):
        tmp = "%s.%d.tmp" % (kf, os.getpid())
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(facts, key=key), f, indent=1, sort_keys=True)
        os.replace(tmp, kf)
    n0 = _autotune_entries(d)
    state = {"mode": "once", "dir": d, "dir_source": source, "key": key, "key_facts": facts,
             "entries_at_start": n0, "store_digest": autotune_store_digest(d)}
    return (None if given else "%s=%s" % (AUTOTUNE_STORE_FLAG, d)), state


def autotune_store_status():
    """The store's status for this process, counted now.  'new_entries' is how many entries
    the store gained since this process started: fusions that were not in the store were
    tuned and added, by this process or by another one using the same store at the same
    time (the count cannot tell which).  0 means nothing was tuned into the store."""
    s = dict(_AUTOTUNE_STATE)
    if s.get("mode") != "once":
        return s
    n = _autotune_entries(s["dir"])
    s.update(entries_now=n, new_entries=n - s["entries_at_start"])
    return s


def _print_autotune_status():
    s = autotune_store_status()
    print("[boot] autotune store at exit: dir=%s entries %d -> %d, %s"
          % (s["dir"], s["entries_at_start"], s["entries_now"],
             "%d new (tuned by this process or another one using the same store)"
             % s["new_entries"] if s["new_entries"] > 0 else "no new entries"))


def cgroup_memory_limit_bytes():
    """The memory ceiling this process ACTUALLY has, read from the cgroup.

    Never use /proc/meminfo or `free` for this.  On a container the host figure is a
    hallucination: an instance was lost when a process-backed env fanned out ~2300 mujoco
    workers against what `free` advertised as 377 GiB while the real cgroup ceiling was
    160 GiB, and the kernel OOM-killed the pod's pause process, tearing the whole pod down.
    Returns (bytes, source) or (None, reason)."""
    for p in ("/sys/fs/cgroup/memory.max",                       # cgroup v2
              "/sys/fs/cgroup/memory/memory.limit_in_bytes"):    # cgroup v1
        try:
            with open(p) as f:
                v = f.read().strip()
            if v in ("max", ""):
                continue
            n = int(v)
            # v1 reports a sentinel near 2**63 when unlimited
            if n >= (1 << 62):
                continue
            return n, p
        except (IOError, OSError, ValueError):
            continue
    return None, "no cgroup memory limit found (v2 memory.max / v1 limit_in_bytes)"


def cgroup_memory_current_bytes():
    for p in ("/sys/fs/cgroup/memory.current",
              "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            with open(p) as f:
                return int(f.read().strip())
        except (IOError, OSError, ValueError):
            continue
    return None


def seed_local_cache(dst, src=None, max_files=SEED_MAX_FILES, max_bytes=SEED_MAX_BYTES):
    """Copy the most-recently-USED slice of a shared JAX cache into a local one.
    Ranked by the '-atime' sidecar JAX writes next to each '-cache' blob.  No-op when the
    local cache already has entries.  Returns a dict for the RunReport."""
    os.makedirs(dst, exist_ok=True)
    have = [f for f in os.listdir(dst) if f.endswith("-cache")]
    if have:
        return {"seeded": False, "reason": "local cache already warm", "entries": len(have)}
    srcs = [src] if src else list(SHARED_CACHE_HINTS)
    for s in srcs:
        if not s or not os.path.isdir(s):
            continue
        try:
            names = [f for f in os.listdir(s) if f.endswith("-cache")]
        except OSError as e:
            return {"seeded": False, "reason": "unreadable shared cache: %r" % e}
        ranked = []
        for n in names:
            at = os.path.join(s, n[: -len("-cache")] + "-atime")
            try:
                t = os.path.getmtime(at) if os.path.exists(at) else os.path.getmtime(
                    os.path.join(s, n))
            except OSError:
                continue
            ranked.append((t, n))
        ranked.sort(reverse=True)
        t0, nb, nf = time.time(), 0, 0
        for _, n in ranked[:max_files]:
            p = os.path.join(s, n)
            try:
                sz = os.path.getsize(p)
                if nb + sz > max_bytes:
                    break
                shutil.copy2(p, os.path.join(dst, n))
                a = os.path.join(s, n[: -len("-cache")] + "-atime")
                if os.path.exists(a):
                    shutil.copy2(a, os.path.join(dst, os.path.basename(a)))
                nb += sz
                nf += 1
            except OSError:
                break
        return {"seeded": True, "src": s, "files": nf, "bytes": nb,
                "wall_s": round(time.time() - t0, 2)}
    return {"seeded": False, "reason": "no shared cache found", "searched": srcs}


def _backends_initialized():
    """True once jax has created its backends (after that, the XLA_PYTHON_CLIENT_* memory
    settings are no longer read); False before; None when this jax cannot say.  Never
    imports jax itself."""
    import sys
    if "jax" not in sys.modules:
        return False
    try:
        from jax._src import xla_bridge
        return bool(xla_bridge.backends_are_initialized())
    except Exception:
        return None


def _apply_gpu_memory(gpu_mem_fraction, preallocate):
    """The gpu_mem_fraction / preallocate arguments of configure(): checked, then written
    with setdefault.  Raises when jax already created its backends."""
    if gpu_mem_fraction is None and preallocate is None:
        return
    if _backends_initialized():
        raise RuntimeError(
            "boot.configure(gpu_mem_fraction=%r, preallocate=%r) was called after jax "
            "created its backends. jax reads these settings only when it creates the GPU "
            "backend, so they would be silently ignored. Call configure() before the "
            "first jax computation, or export XLA_PYTHON_CLIENT_MEM_FRACTION / "
            "XLA_PYTHON_CLIENT_PREALLOCATE in the shell." % (gpu_mem_fraction, preallocate))
    if gpu_mem_fraction is not None:
        f = float(gpu_mem_fraction)
        if not 0.0 < f <= 1.0:
            raise ValueError("gpu_mem_fraction must be in (0, 1], got %r" % gpu_mem_fraction)
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", repr(f))
    if preallocate is not None:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE",
                              "true" if preallocate else "false")


# What the first configure() call of this process decided; a later call returns a copy of it
# and changes nothing (work order ER1, RULING_2 item 1).
_DECIDED = None

SETTINGS_TOO_LATE = (
    "boot.configure() ran after jax created its backends, so its settings are too late to "
    "take effect (设置来不及生效): XLA reads XLA_FLAGS (command buffers, autotune level) and "
    "XLA_PYTHON_CLIENT_* (preallocation) only when it creates a backend. Construct the "
    "environment, or call boot.configure(), before the first jax computation.")


# jax settings that configure() pins (env var, jax.config name, value, kind).  Each keeps what
# the engine did on jax 0.4.35, where these were the defaults or did not exist.
#   jax_threefry_partitionable: jax 0.5.0 switched its default from False to True, and it
#     changes the numbers a key generates (relay CPU, jax 0.12.1: normal(PRNGKey(0), (4,))
#     is [1.62, 2.03, -0.43, -0.08] with it on and [1.82, -0.75, 0.34, -0.53] with it off),
#     so on a current jax every seeded run would be re-rolled.  JAX_DECLARATION below
#     declares it False.
#   jax_persistent_cache_enable_xla_caches: with the persistent cache on, current jax
#     (default "xla_gpu_per_fusion_autotune_cache_dir") overwrites XLA's per-fusion autotune
#     cache directory with one inside the compilation cache, after XLA_FLAGS are parsed
#     (jax/_src/compiler.py get_compile_options).  That replaced the store GRID_AUTOTUNE=once
#     names in XLA_FLAGS (relay CPU, jax 0.12.1: the readback showed jax's directory, not the
#     one set).  "none" leaves the directory to XLA_FLAGS, as before.
_JAX_PINS = (
    ("JAX_THREEFRY_PARTITIONABLE", "jax_threefry_partitionable", "0", "bool"),
    ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "jax_persistent_cache_enable_xla_caches",
     "none", "str"),
)


def _pin_jax_settings():
    """Apply _JAX_PINS.  Set with setdefault, so an exported value wins, as for every other
    setting here.  jax reads its environment once, at import; when jax is already imported
    the same value is applied through jax.config (a jax that has no such setting is left
    alone).  Returns {jax.config name: value in force}."""
    import sys
    jax = sys.modules.get("jax")
    known = getattr(getattr(jax, "config", None), "values", {}) if jax is not None else {}
    out = {}
    for env, name, default, kind in _JAX_PINS:
        os.environ.setdefault(env, default)
        raw = os.environ[env]
        val = _truthy(raw, False) if kind == "bool" else raw
        if name in known:
            jax.config.update(name, val)
        out[name] = val
    return out


def configure(bench_dir=None, gpu_mem_fraction=None, preallocate=None):
    """Set every engine default.  Call BEFORE importing jax.  Returns what it decided, for
    the manifest and the RunReport.

    ONE SET OF DEFAULTS PER PROCESS (2026-10-08, work order ER1, RULING_2 item 1).  The CLI
    calls this at import and PlaygroundEnv calls it when constructed, so a program that builds
    an environment directly gets the same preallocation, command buffers and autotune level as
    the CLI.  Only the first call decides: a later call changes nothing and returns a copy of
    what the first one decided, except that gpu_mem_fraction / preallocate given to a later
    call are still applied, with the same checks, and recorded in "gpu_memory".
    When jax already created its backends at the first call, every setting here is too late:
    with gpu_mem_fraction / preallocate given it raises (below); without them it warns
    (RuntimeWarning, SETTINGS_TOO_LATE) and records "settings_too_late": True, so the case is
    reported and never silent.

    gpu_mem_fraction / preallocate (2026-10-05, work order K2): the GPU memory policy for a
    shared card, e.g. configure(gpu_mem_fraction=0.30, preallocate=False).  They become
    XLA_PYTHON_CLIENT_MEM_FRACTION / XLA_PYTHON_CLIENT_PREALLOCATE with setdefault, so a
    value exported in the shell WINS over these arguments, on purpose (driver's ruling,
    2026-10-05): on a shared card, the cap the operator set cannot be raised by code.
    The returned dict says which value is in force.
    jax reads them once, when it creates the GPU backend; if that has already happened this
    raises instead of returning as if the setting had taken effect."""
    import copy
    global _DECIDED
    if _DECIDED is not None:
        if gpu_mem_fraction is not None or preallocate is not None:
            _apply_gpu_memory(gpu_mem_fraction, preallocate)
            g = _DECIDED["gpu_memory"]
            g["requested"] = dict(g["requested"], **{
                k: v for k, v in (("gpu_mem_fraction", gpu_mem_fraction),
                                  ("preallocate", preallocate)) if v is not None})
            for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE"):
                g[k] = os.environ.get(k)
        return copy.deepcopy(_DECIDED)
    gpu_requested = dict(gpu_mem_fraction=gpu_mem_fraction, preallocate=preallocate)
    _apply_gpu_memory(gpu_mem_fraction, preallocate)
    too_late = bool(_backends_initialized())
    if too_late:
        import warnings
        warnings.warn(SETTINGS_TOO_LATE, RuntimeWarning, stacklevel=2)
    # default True since 2026-08-05: measured NOT to change trained numbers once the GEMM
    # autotuner is pinned, and worth +50.76% steady throughput.  See the module docstring.
    cb = _truthy(os.environ.get("GRID_COMMAND_BUFFERS"), True)
    # The pin travels WITH the command buffers: it is what makes them numerically inert.
    at = _truthy(os.environ.get("GRID_AUTOTUNE_PIN"), True)
    # GRID_AUTOTUNE=once (work order AT1) replaces the pin by a stored tuning; asking for
    # both at once is a contradiction and is refused rather than resolved silently.
    atmode = autotune_mode()
    if atmode == "once":
        if os.environ.get("GRID_AUTOTUNE_PIN") is not None and at:
            raise ValueError("GRID_AUTOTUNE=once and GRID_AUTOTUNE_PIN=%r ask for opposite "
                             "things; unset one of them." % os.environ["GRID_AUTOTUNE_PIN"])
        at = False
    # PER-FLAG, never all-or-nothing.  The old form left XLA_FLAGS untouched the moment it
    # held ANY value, so one unrelated export silently dropped this engine's whole numeric
    # stance (the G3 hazard: exporting a pin turned the pinned thing OFF).  Each flag is now
    # decided on its own, and an explicit setting of THAT flag still wins.
    flags = os.environ.get("XLA_FLAGS")
    parts = [flags] if flags else []
    if not flags or "xla_gpu_enable_command_buffer" not in flags:
        parts.append(CB_ON if cb else CB_OFF)
    if at and (not flags or "xla_gpu_autotune_level" not in flags):
        parts.append(AUTOTUNE_PIN)
    if (_truthy(os.environ.get("GRID_WHILE_DOUBLE_BUFFERING"), False)
            and (not flags or "xla_gpu_enable_while_loop_double_buffering" not in flags)):
        parts.append(WHILE_DOUBLE_BUFFERING)
    os.environ["XLA_FLAGS"] = " ".join(parts).strip()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    jax_pins = _pin_jax_settings()

    cache = os.environ.get("GRID_CACHE_DIR") or os.environ.get(
        "JAX_COMPILATION_CACHE_DIR") or default_local_cache()
    global _AUTOTUNE_STATE, _AUTOTUNE_ATEXIT
    if atmode == "once":
        base = _AT_CACHE_SUFFIX.sub("", cache.rstrip("/\\"))
        store_flag, _AUTOTUNE_STATE = _setup_autotune_store(base)
        cache = "%s_at-%s" % (base, _AUTOTUNE_STATE["store_digest"][:16])
        _AUTOTUNE_STATE.update(compile_cache_base=base, compile_cache_dir=cache)
        if store_flag:
            os.environ["XLA_FLAGS"] = (os.environ["XLA_FLAGS"] + " " + store_flag).strip()
        if not os.environ.get("GRID_BOOT_QUIET") and not _AUTOTUNE_ATEXIT:
            import atexit
            atexit.register(_print_autotune_status)
            _AUTOTUNE_ATEXIT = True
    else:
        _AUTOTUNE_STATE = {"mode": "pin"}
    os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
    os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "1")
    # ---- CACHE EVERYTHING, NOT JUST THE EXPENSIVE THINGS ------------------------------
    # jax ships jax_persistent_cache_min_compile_time_secs = 1.0, so any executable that
    # compiles faster than a second is never written to disk and is recompiled on EVERY
    # process start.  For this engine that predicate excludes almost the entire hot-start
    # residual: the four large executables become cache hits either way, and what is left
    # is a long tail of ~1860 op-level compilations (_take, _multiply, broadcast_in_dim,
    # dynamic_slice, concatenate, _add ...) each costing ~0.03 s and each therefore
    # permanently ineligible.
    #
    # MEASURED, not reasoned (2026-08-10, ant L=8, idle box, n=5 rounds,
    # within-round paired, internal evidence):
    #     cache blobs after a cold run      8  ->  2308
    #     HOT ignition wall            56.5 s  ->  24.1 s     = 32.5 s, -57.4%, ~10x band
    # The saving is the remaining hot XLA column, which the G wave measured at 29.94 s --
    # jax keys the persistent cache on the LOWERED HLO, so trace and mlir are paid either
    # way and only the backend compile is cacheable.  That is why the board's earlier
    # ceiling of 8.0 s was 4x too small: it counted the PRESTEADY line item rather than
    # the backend-compile column the cache actually removes.
    #
    # WHAT IT DOES NOT DO.  It changes WHAT IS WRITTEN TO DISK, never what is computed:
    # same HLO, same compiler, same executables, only the persistence predicate moves.
    # Verified rather than asserted -- R1 canonical8 lane, bit-identical md5 (section
    # below in the wave's evidence), and steady_lane_fps unmoved at production caliber
    # (+0.22%, inside a 1.895% band, n=5).
    #
    # COSTS, recorded because they are real: the COLD run pays to write those ~2300
    # entries (+4.5 s and +24.4 s on the two measured arms, n=1 each, poorly resolved),
    # and the cache holds ~290x more entries, whose size consequence is a named follow-up
    # rather than an assumption.  setdefault, so an explicit operator setting still wins.
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    # ---- THE CEILING, AND WHY IT SITS BEHIND A CAPABILITY GUARD -----------------------
    # WHAT THE CEILING IS FOR.  jax 0.5.1 stopped writing the '<key>-atime' sidecar unless
    # LRU eviction is enabled, and eviction is enabled iff max_size != -1:
    #     if self.eviction_enabled:                     # lru_cache.py, LRUCache.get()
    #         atime_path.write_bytes(timestamp)
    #     self.eviction_enabled = max_size != -1        # and -1 is jax's OWN default
    # seed_local_cache() above ranks candidates by that sidecar, so without it seeding
    # degrades to an arbitrary prefix while every log stays green.  A positive ceiling is
    # what keeps the sidecar being written.
    #
    # WHY IT IS GUARDED INSTEAD OF SET UNCONDITIONALLY.  jax cannot APPLY a ceiling without
    # the `filelock` package, and it declines as a WARNING on the cache path -- then
    # declines the ENTIRE persistent cache along with it.  So on a filelock-less stack an
    # unguarded ceiling does not merely fail to bound the cache, it switches the cache OFF
    # and says so only in a line that scrolls past.  Measured on this box 2026-08-08
    # (an internal premise probe, internal evidence), jax 0.4.35 with no filelock:
    #     ceiling 32 GiB  ->  0 cache blobs, every ignition recompiles cold
    #     ceiling unset   ->  3 blobs, second ignition hits (0.243 s -> 0.042 s)
    #
    # THE GUARD KEYS ON THE CAPABILITY, NOT ON A VERSION NUMBER.  filelock is the thing
    # measured to matter; no version boundary for it has been measured here, so the jax
    # version is RECORDED in the confession below and deliberately not branched on.  A
    # version table nobody measured would be a guess wearing a guard's clothes.
    #
    # HONEST SCOPE, so a later reader does not credit this with work it is not doing: on
    # the pinned jax 0.4.35 the sidecar is written even at max_size=-1 (measured, same
    # probe), so the ceiling is NOT load-bearing today.  This is the correct FORM of the
    # countermeasure for jax >= 0.5.1, introduced together with its guard rather than left
    # for the upgrade to rediscover the hazard the hard way.
    _have_filelock = _filelock_available()
    if _have_filelock:
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", str(CACHE_MAX_BYTES))
    # The mode is READ BACK from the environment that actually resulted, never asserted
    # from the branch just taken -- same discipline as pin_numerics() below, which reads
    # the runtime rather than trusting the intent that was expressed to it.
    _ceiling = os.environ.get("JAX_COMPILATION_CACHE_MAX_SIZE")
    _ceiling_positive = bool(_ceiling and _ceiling.strip() not in ("-1", ""))
    if _ceiling_positive and not _have_filelock:
        # RESIDUAL HAZARD, ANNOUNCED RATHER THAN OVERRIDDEN.  An operator who exports a
        # positive ceiling explicitly still beats the setdefault above; that is the
        # engine's standing "an explicit setting wins" rule and this is not the place to
        # break it.  But this combination is exactly the silent-death case, so it is said
        # out loud instead of being left to a jax warning nobody reads.
        cache_mode = "REFUSED-cache-disabled"
        cache_mode_reason = (
            "JAX_COMPILATION_CACHE_MAX_SIZE=%s is set while filelock is NOT importable: "
            "jax will refuse the ceiling AND the whole persistent cache, so every ignition "
            "recompiles cold. Unset it, or install filelock." % _ceiling)
    elif _ceiling_positive:
        cache_mode = "bounded"
        cache_mode_reason = (
            "filelock present, so jax can honour a ceiling: cache capped at %s bytes and "
            "the '-atime' sidecar keeps being written, which is what seed_local_cache "
            "ranks by." % _ceiling)
    else:
        cache_mode = "legacy-unbounded"
        cache_mode_reason = (
            "no ceiling set (filelock not importable, or one was pinned to -1), so the "
            "cache runs ON in jax's own unbounded mode. Correct and fast; on jax >= 0.5.1 "
            "the '-atime' sidecar is not written in this mode and seed_local_cache "
            "degrades to an arbitrary prefix. Install filelock for a bounded cache.")

    seed = {"seeded": False, "reason": "disabled"}
    if _truthy(os.environ.get("GRID_CACHE_SEED"), True):
        shared = os.environ.get("GRID_CACHE_SEED_FROM") or None
        if not shared and bench_dir:
            cand = os.path.abspath(os.path.join(bench_dir, "..", "..", "jax_cache"))
            shared = cand if os.path.isdir(cand) else None
        try:
            seed = seed_local_cache(cache, shared)
        except Exception as e:            # seeding must never break a run
            seed = {"seeded": False, "reason": "error: %r" % e}

    decided = {"xla_flags": os.environ["XLA_FLAGS"],
               "jax_settings": jax_pins,
               "command_buffers": bool(cb),
               "autotune_pinned": bool(at),
               "command_buffers_note": (
                   "default ON since 2026-08-05, WITH --xla_gpu_autotune_level=0. The "
                   "earlier 'it changes the mathematics' verdict is RETRACTED: that "
                   "comparison had no A-vs-A control, and the 5.9e-03 it convicted the "
                   "flag on lies inside the all-off arm's own run-to-run null band "
                   "(4.85e-03 to 5.82e-03). Bisected on a bit-exact substrate, the "
                   "GEMM autotuner's per-compile algorithm lottery is the source "
                   "(Fisher p=0.0096); pinned to 0, this setting is bit-identical to "
                   "all-off over 52 runs. Worth +50.76% steady fps. Opt out with "
                   "GRID_COMMAND_BUFFERS=0."),
               "autotune_pin_note": (
                   "--xla_gpu_autotune_level=0 is what MAKES the command buffers inert; "
                   "unpinning it without also disabling them reopens the lottery. Opt "
                   "out with GRID_AUTOTUNE_PIN=0, or tune once and store the choices "
                   "with GRID_AUTOTUNE=once (work order AT1; see 'autotune')."),
               "autotune": dict(_AUTOTUNE_STATE),
               "latency_hiding_scheduler": False,
               "latency_hiding_note": "aborts jaxlib 0.4.35 (gpu_hlo_schedule.cc:475); "
                                      "see core/boot.py",
               "compilation_cache_dir": cache,
               # ---- CACHE CONFESSION.  The ceiling is a REQUEST, not a fact, so the
               # ignition records what actually resulted instead of what was asked for.
               # A run whose cache was refused can then be identified from its own
               # manifest rather than re-litigated from memory later.
               "compilation_cache_max_size": _ceiling,
               "compilation_cache_mode": cache_mode,
               "compilation_cache_mode_reason": cache_mode_reason,
               "filelock_available": _have_filelock,
               "jax_version_seen": _installed_version("jax"),
               "cache_mode_note": (
                   "'bounded' = ceiling applied, '-atime' sidecar written, seeding ranks "
                   "correctly. 'legacy-unbounded' = no ceiling, cache ON in jax's default "
                   "unbounded mode. 'REFUSED-cache-disabled' = a positive ceiling with no "
                   "filelock, the one state in which jax turns the persistent cache OFF "
                   "entirely; it is reported here because jax reports it only as a warning."),
               "cache_seed": seed}
    decided["gpu_memory"] = {
        "requested": gpu_requested,
        "XLA_PYTHON_CLIENT_MEM_FRACTION": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "backends_initialized_at_configure": _backends_initialized()}
    decided["settings_too_late"] = too_late
    if too_late:
        decided["settings_too_late_reason"] = SETTINGS_TOO_LATE
    _DECIDED = decided
    decided = copy.deepcopy(decided)
    if not os.environ.get("GRID_BOOT_QUIET"):
        if too_late:
            print("[boot] %s" % SETTINGS_TOO_LATE)
        print("[boot] XLA_FLAGS=%s" % os.environ["XLA_FLAGS"])
        print("[boot] cache=%s  seed=%s" % (cache, seed))
        print("[boot] cache mode=%s" % cache_mode)
        if atmode == "once":
            print("[boot] autotune=once store=%s entries=%d"
                  % (_AUTOTUNE_STATE["dir"], _AUTOTUNE_STATE["entries_at_start"]))
        if cache_mode != "bounded":
            print("[boot] %s" % cache_mode_reason)
    return decided


# =====================================================================================
# pin_numerics() -- assert the EFFECTIVE numerics profile, read back from the runtime.
# =====================================================================================
# configure() above runs BEFORE jax and states an INTENT in os.environ.  pin_numerics()
# runs AFTER jax is initialised and states a FACT: it reads what XLA actually resolved
# and compares it to NUMERICS_DECLARATION.  It never consults os.environ for a verdict,
# because the environment is measurably not the truth in BOTH directions:
#
#   (a) FALSE GREEN.  Seven tree entry points pin command buffers with
#       `os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_command_buffer=')`
#       (grid_train.py:78, equiv_gate_t1.py:48, mem_table.py:12, mjxdiet/{diet.py:117,
#       speed.py:36, run_all.py:25, gate3.py:55}).  setdefault is a no-op whenever
#       XLA_FLAGS is set to ANYTHING, so an operator who exports one unrelated flag
#       silently loses whatever that entry point meant to state.  Measured on this box, CPU:
#         XLA_FLAGS=--xla_gpu_autotune_level=0 + setdefault entry
#           -> effective command buffers {FUSION,CUBLAS,CUSTOM_CALL,CUDNN}
#              i.e. XLA's OWN default, which includes a type this engine does not ship
#         same export + configure() entry (which MERGES per flag instead)
#           -> effective command buffers {FUSION,CUBLAS,CUSTOM_CALL}  = the shipped profile
#       Two entry points in one tree, different outcomes from the same operator action.
#       Note what changed on 2026-08-05 and what did not: the ENGINE's command-buffer
#       default flipped from empty to FUSION,CUBLAS,CUSTOM_CALL, so this is no longer a
#       "ban" that gets broken -- it is a declared profile that gets REPLACED by XLA's
#       default.  The hazard is identical in shape and now leaks exactly CUDNN.
#
#   (b) FALSE RED.  XLA parses XLA_FLAGS once and caches it.  Mutating
#       os.environ['XLA_FLAGS'] afterwards changes nothing; an env reader would then
#       report a violation that does not exist.  Measured: env mutated after first
#       compile, effective set unchanged.
#
#   (c) An env reader cannot see JAX's own overrides at all.  jax/_src/compiler.py:194-204
#       writes debug_options AFTER the env is parsed (e.g. xla_disable_hlo_passes when
#       enable_remat_opt_pass is off), and some flags parse but never land
#       (xla_gpu_enable_fast_min_max, see the declaration).
#
# READBACK CHANNELS (both runtime-side; neither reads os.environ):
#   1. jax._src.compiler.get_compile_options(1, 1) -> CompileOptions.  Its
#      .executable_build_options.debug_options exposes 38 fields directly, which is only
#      a slice of the proto -- xla_gpu_enable_command_buffer is NOT among them.  So the
#      full truth is taken from CompileOptions.SerializeAsString() and decoded at known
#      field numbers.
#   2. jax.config for the JAX-level knobs (x64, matmul precision, PRNG impl).
#
# NO FIELD NUMBER BELOW IS GUESSED.  Every one was derived by running
# exwave/pinnum/probe/probe_flagset.sh: set the flag to a non-default value, serialize,
# diff the wire against the unset arm, and record which field moved.  Raw output:
# exwave/pinnum/probe/FLAGSET_RESULT.txt.  The decoder additionally SELF-CHECKS at every
# call against three pybind-exposed fields of three different wire kinds; a jaxlib whose
# numbering moved trips that check and pin_numerics REFUSES to certify rather than
# assert against the wrong fields.  Measured on jax 0.4.35 / jaxlib 0.4.34.
#
# THE NUMBERS ARE READ FROM THE RUNNING jaxlib BY NAME.  XLA renumbers DebugOptions between
# releases: on jaxlib 0.12.1 the hand numbers below decode other flags (relay CPU: eight
# "violations" such as xla_gpu_redzone_scratch_max_megabytes reading 0, all from fields
# that are not these flags), while the three self-check fields kept their numbers and so
# passed.  pin_numerics() therefore takes each flag's number from the xla/xla.proto
# descriptor in the running jaxlib (_debug_fields_from_jaxlib, the same descriptor the
# command-buffer names are read from); a flag that is not in it is reported as absent.  The
# hand numbers are used only when the descriptor cannot be read, and on jaxlib
# DECLARATION_FIELD_NUMBERS_JAXLIB they are compared with the ones read.
DECLARATION_FIELD_NUMBERS_JAXLIB = "0.4.34"

CB_TYPES = {1: "FUSION", 2: "CUBLAS", 3: "CUDNN", 4: "COLLECTIVES",
            5: "CONDITIONALS", 6: "CUSTOM_CALL", 7: "CUBLASLT"}
# Derived by probing each name singly; DYNAMIC_SLICE_FUSION does not exist in this
# jaxlib (XLA hard-aborts on it), so these seven are the complete type list.
#
# THE NUMBERS BELONG TO ONE jaxlib (work order ER1, 2026-10-08).  CB_TYPES above is the
# jaxlib 0.4.34 numbering and keeps its name and value for the callers that import it.
# The enum is XLA's DebugOptions.CommandBufferCmdType, compiled into jaxlib, and it was
# renumbered: on jaxlib 0.10.2 the number 7 is CUSTOM_CALL, not CUBLASLT.  Hand tables per
# version below; cb_types_for() returns them, and a number with no name reads "未知编号 N"
# instead of a guess.  Sources:
#   0.4.34  jax tag jax-v0.4.34, third_party/xla/workspace.bzl XLA_COMMIT cd6e808c59f5;
#           openxla/xla@cd6e808c59f5 xla/xla.proto lines 577-586.  Same as CB_TYPES, and
#           the single-name probe above.
#   0.10.2  jax tag jax-v0.10.2, third_party/xla/revision.bzl XLA_COMMIT 5a9e73cbd925;
#           openxla/xla@5a9e73cbd925 xla/xla.proto lines 84-99 (10 is reserved, the former
#           DYNAMIC_SLICE_COPY_FUSION).  Agrees with the XF1 readbacks on jaxlib 0.10.2
#           (the 2026-10-08 XF1 record, private repository): FUSION,CUBLAS,CUSTOM_CALL
#           read back as [1,2,7], and XLA's own default as [5,2,8,3,7,9,1].
#
# NAMES ARE READ FROM THE RUNNING jaxlib (work order ER1, UPDATE_3, 2026-10-08).  jaxlib
# carries the serialized descriptor of xla/xla.proto in its shared library; pin_numerics()
# reads DebugOptions.CommandBufferCmdType from it (_cb_types_from_jaxlib below) and admits
# by NAME, so a renumbering is followed without a new table.  This hand table stays as a
# cross-check: when the two disagree, the manifest records both under
# "cb_types_table_mismatch" and a warning is raised.  When the descriptor cannot be read,
# the hand table for the running version is used; when there is none either, no type is
# admitted and the manifest gives the reason.  Read on 2026-10-08 (work order ER1 report):
# 0.4.34 xla_extension.so and 0.10.2 libjax_common.so both give exactly the tables here,
# plus 0 INVALID, which is not a command type.
CB_TYPES_BY_JAXLIB = {
    "0.4.34": dict(CB_TYPES),
    "0.10.2": {1: "FUSION", 2: "CUBLAS", 3: "CUDNN", 4: "COLLECTIVES", 5: "CONDITIONAL",
               6: "WHILE", 7: "CUSTOM_CALL", 8: "CUBLASLT", 9: "DYNAMIC_SLICE_FUSION",
               11: "CONVOLUTION"},
    # Read from the descriptor in jaxlib 0.12.1's libjax_common.so (relay, 2026-12-08): the
    # 0.10.2 table plus 12 HOST_EXECUTE and 13 COLLECTIVES_KERNEL.
    "0.12.1": {1: "FUSION", 2: "CUBLAS", 3: "CUDNN", 4: "COLLECTIVES", 5: "CONDITIONAL",
               6: "WHILE", 7: "CUSTOM_CALL", 8: "CUBLASLT", 9: "DYNAMIC_SLICE_FUSION",
               11: "CONVOLUTION", 12: "HOST_EXECUTE", 13: "COLLECTIVES_KERNEL"},
}
# WITHHELD PER jaxlib (work order ER1, RULING_2 item 3).  The scheduling-proven verdicts in
# CB_TYPE_VERDICT were measured on jaxlib 0.4.34 only.  On 0.10.2 the engine's shipped set
# FUSION,CUBLAS,CUSTOM_CALL was read back and is admitted; CUBLASLT has no reading on 0.10.2
# (it is not in the shipped set, XF1 never ran it there), so it is withheld until one exists.
CB_WITHHELD_BY_JAXLIB = {
    "0.10.2": {"CUBLASLT": "no reading on jaxlib 0.10.2; its scheduling-proven verdict was "
                           "measured on 0.4.34 only (work order ER1, RULING_2 item 3)"},
    "0.12.1": {"CUBLASLT": "no reading on jaxlib 0.12.1; its scheduling-proven verdict was "
                           "measured on 0.4.34 only (same rule as 0.10.2)"},
}

_XLA_PROTO_MARKER = b"\n\rxla/xla.proto"     # FileDescriptorProto field 1 = "xla/xla.proto"
_CB_ENUM_NAME = "CommandBufferCmdType"
_DEBUG_OPTIONS_NAME = "DebugOptions"
_CB_RUNTIME = {}


def _wire_fields(buf):
    """One proto message level as a list of (field, wire_type, value): repeated fields
    kept in order (unlike _fields).  Raises NumericsProbeError on a malformed buffer."""
    out, i, n = [], 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 2:
            ln, i = _varint(buf, i)
            if i + ln > n:
                raise NumericsProbeError("length past end for field %d" % fno)
            v = buf[i:i + ln]; i += ln
        elif wt == 1:
            v = buf[i:i + 8]; i += 8
        elif wt == 5:
            v = buf[i:i + 4]; i += 4
        else:
            raise NumericsProbeError("unsupported wire type %d for field %d" % (wt, fno))
        out.append((fno, wt, v))
    return out


def _enum_descriptor(raw):
    """EnumDescriptorProto -> (name, {number: name})."""
    name, values = None, {}
    for fno, wt, v in _wire_fields(raw):
        if fno == 1 and wt == 2:
            name = bytes(v).decode("utf-8")
        elif fno == 2 and wt == 2:
            vname = vnum = None
            for g, wt2, w in _wire_fields(v):
                if g == 1 and wt2 == 2:
                    vname = bytes(w).decode("utf-8")
                elif g == 2 and wt2 == 0:
                    vnum = w
            if vname is not None and vnum is not None:
                values[vnum] = vname
    return name, values


def _message_field_numbers(raw):
    """DescriptorProto -> (name, {field name: field number})."""
    name, numbers = None, {}
    for fno, wt, v in _wire_fields(raw):
        if fno == 1 and wt == 2:
            name = bytes(v).decode("utf-8")
        elif fno == 2 and wt == 2:
            fname = fnum = None
            for g, wt2, w in _wire_fields(v):
                if g == 1 and wt2 == 2:
                    fname = bytes(w).decode("utf-8")
                elif g == 3 and wt2 == 0:
                    fnum = w
            if fname is not None and fnum is not None:
                numbers[fname] = fnum
    return name, numbers


def _xla_tables_in_descriptor(blob, start):
    """Walk the FileDescriptorProto that starts at blob[start] field by field (its length is
    not stored in the binary) and return {"cb": {number: name} of
    DebugOptions.CommandBufferCmdType (or of a top-level enum of that name) or None,
    "debug_fields": {field name: number} of the DebugOptions message or None}.  Stops at the
    first byte that is not a descriptor field."""
    out = {"cb": None, "debug_fields": None}
    i, n = start, len(blob)
    while i < n:
        key, j = _varint(blob, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            _, i = _varint(blob, j)
            continue
        if wt != 2:
            break
        ln, j = _varint(blob, j)
        if j + ln > n:
            break
        body, i = blob[j:j + ln], j + ln
        try:
            if fno == 5 and out["cb"] is None:
                name, values = _enum_descriptor(body)
                if name == _CB_ENUM_NAME:
                    out["cb"] = values
            elif fno == 4:
                for g, wt2, w in _wire_fields(body):
                    if g == 4 and wt2 == 2 and out["cb"] is None:
                        name, values = _enum_descriptor(w)
                        if name == _CB_ENUM_NAME:
                            out["cb"] = values
                if out["debug_fields"] is None:
                    name, numbers = _message_field_numbers(body)
                    if name == _DEBUG_OPTIONS_NAME:
                        out["debug_fields"] = numbers
        except (NumericsProbeError, UnicodeDecodeError):
            # Past the end of the descriptor: bytes that only looked like a field.
            if out["cb"] is None and out["debug_fields"] is None:
                raise
            break
        if out["cb"] is not None and out["debug_fields"] is not None:
            break
    return out


def _cb_enum_in_descriptor(blob, start):
    """{number: name} of DebugOptions.CommandBufferCmdType in the FileDescriptorProto that
    starts at blob[start], or None (see _xla_tables_in_descriptor)."""
    return _xla_tables_in_descriptor(blob, start)["cb"]


def _scan_jaxlib_descriptors():
    """Every xla/xla.proto descriptor embedded in the RUNNING jaxlib's shared libraries, as
    (found, errors, root): found is [(library path relative to root, byte offset, tables of
    _xla_tables_in_descriptor)].  Raises ImportError when jaxlib cannot be imported.  Does
    not start a jax backend."""
    import mmap
    import jaxlib
    root = os.path.dirname(jaxlib.__file__)
    found, errors = [], []
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            if ".so" not in f:
                continue
            p = os.path.join(d, f)
            try:
                with open(p, "rb") as fh, mmap.mmap(fh.fileno(), 0,
                                                     access=mmap.ACCESS_READ) as mm:
                    at = mm.find(_XLA_PROTO_MARKER)
                    while at >= 0:
                        try:
                            t = _xla_tables_in_descriptor(mm, at)
                        except (NumericsProbeError, UnicodeDecodeError) as e:
                            errors.append("%s@%d: %s" % (os.path.relpath(p, root), at, e))
                            t = None
                        if t is not None:
                            found.append((os.path.relpath(p, root), at, t))
                        at = mm.find(_XLA_PROTO_MARKER, at + 1)
            except (OSError, ValueError) as e:
                errors.append("%s: %r" % (os.path.relpath(p, root), e))
    return found, errors, root


def _table_from_scan(key, what, clean=None):
    """(table, source) or (None, reason) for one table of the descriptor scan; cached per
    process in _CB_RUNTIME[key]."""
    if key in _CB_RUNTIME:
        return _CB_RUNTIME[key]
    try:
        found, errors, root = _scan_jaxlib_descriptors()
    except Exception as e:                       # noqa: BLE001 -- reported, not swallowed
        res = (None, "jaxlib not importable: %r" % (e,))
        _CB_RUNTIME[key] = res
        return res
    hits = [(f, a, (clean(t[what]) if clean else t[what]))
            for f, a, t in found if t[what] is not None]
    name = {"cb": _CB_ENUM_NAME, "debug_fields": _DEBUG_OPTIONS_NAME}[what]
    if not hits:
        res = (None, "no %s in an xla/xla.proto descriptor under %s%s" % (
            name, root, (" (" + "; ".join(errors[:3]) + ")") if errors else ""))
    elif any(t != hits[0][2] for _, _, t in hits[1:]):
        res = (None, "the %d descriptors under %s disagree: %s" % (
            len(hits), root, "; ".join("%s@%d" % (f, a) for f, a, _ in hits)))
    else:
        res = (hits[0][2], "descriptor in %s at byte %d" % (hits[0][0], hits[0][1]))
    _CB_RUNTIME[key] = res
    return res


def _cb_types_from_jaxlib():
    """The command-buffer type table {number: name} as compiled into the RUNNING jaxlib,
    read from the xla/xla.proto descriptor embedded in its shared libraries; 0 (INVALID) is
    dropped.  Returns (table, source) or (None, reason).  Never raises; does not start a jax
    backend; cached per process."""
    return _table_from_scan("result", "cb", lambda t: {k: v for k, v in t.items() if k != 0})


def _debug_fields_from_jaxlib():
    """{flag name: field number} of XLA's DebugOptions as compiled into the RUNNING jaxlib,
    read from the same embedded descriptor as the command-buffer table.  Returns (table,
    source) or (None, reason).  Never raises; cached per process."""
    return _table_from_scan("debug_fields", "debug_fields")


def _jaxlib_version():
    try:
        from jaxlib import version as _jaxlib_ver
        return _jaxlib_ver.__version__
    except Exception:                            # noqa: BLE001 -- no jaxlib: no table
        return None


def cb_types_for(jaxlib_version=None):
    """The HAND-RECORDED command-buffer type table {number: name} for this jaxlib (the
    running one when not given), or None when no table is recorded for that version.  What
    pin_numerics() decodes by is cb_types_in_force()."""
    v = _jaxlib_version() if jaxlib_version is None else jaxlib_version
    t = CB_TYPES_BY_JAXLIB.get(v)
    return dict(t) if t is not None else None


def cb_types_in_force():
    """The table the running process decodes command-buffer numbers by, as a dict:
    "table" ({number: name} or None), "basis" (what it came from, or why there is none),
    "jaxlib" (the running version) and "mismatch" (None, or both tables when the one read
    from jaxlib differs from the hand-recorded one).  Order: read from the running jaxlib;
    else the hand table for its version; else None, in which case no type is admitted."""
    v = _jaxlib_version()
    hand = cb_types_for(v)
    runtime, how = _cb_types_from_jaxlib()
    if runtime is not None:
        mismatch = None
        if hand is not None and hand != runtime:
            mismatch = {"read_from_jaxlib": {str(k): n for k, n in sorted(runtime.items())},
                        "hand_table": {str(k): n for k, n in sorted(hand.items())}}
        return {"table": dict(runtime), "basis": "read from jaxlib %s: %s" % (v, how),
                "jaxlib": v, "mismatch": mismatch}
    if hand is not None:
        return {"table": hand, "basis": "hand table for jaxlib %s (not read from jaxlib: %s)"
                % (v, how), "jaxlib": v, "mismatch": None}
    return {"table": None, "jaxlib": v, "mismatch": None,
            "basis": "因无此版本的表而关：jaxlib %s, no hand table, and not read from "
                     "jaxlib: %s" % (v, how)}


def cb_type_name(number, jaxlib_version=None):
    """Name of one command-buffer type number; "未知编号 N" when there is no table or the
    table has no such number.  Without jaxlib_version: the table in force in this process
    (cb_types_in_force); with it: the hand table for that version."""
    t = (cb_types_in_force()["table"] if jaxlib_version is None
         else cb_types_for(jaxlib_version))
    name = t.get(number) if t is not None else None
    return name if name is not None else "未知编号 %d" % number

# ---- PER-TYPE COMMAND-BUFFER VERDICTS (the card-6 bisect landed 2026-08-05) ----------
# HISTORY, because the retraction is the whole point.  This table used to read
# "math-pending-bisect" for all seven types, on the strength of boot.py's own measurement
# that turning them all on moved trained parameters ~5 orders of magnitude above the
# 1-ULP float-order signature.  THAT MEASUREMENT HAD NO A-vs-A CONTROL and the reading is
# RETRACTED: the all-off arm compared against ITSELF across processes produces the same
# size of deviation (4.852e-03 / 5.623e-03 / 5.821e-03 at the first rung), so the 5.937e-03
# that convicted the flag sits inside its own null band.  Bisected on a bit-exact substrate
# (CartpoleBalance), the source is the GEMM autotuner's per-compile algorithm lottery
# (Fisher p=0.0096 between autotune levels; p=0.2329 between command-buffer settings, i.e.
# NOT separable).  Pinned at --xla_gpu_autotune_level=0 the shipped set is bit-identical to
# all-off over 52 runs.  Evidence: evidence/cmdbuf_0805/{CENSUS,NULLBAND,AUTOTUNE,FLIPRATE}
# _TABLE.txt and VERDICT.md; the superseded original is kept as CBCHECK2.log.
#
# THE VERDICTS BELOW ARE CONDITIONAL AND THE CONDITION IS ENFORCED IN CODE, not trusted to
# a reader: every "scheduling-proven" here was established ONLY at autotune level 0.  At the
# build default (level 4) these same types still flip results -- but so does the all-off
# baseline (3/31), which is why the flipping is not attributable to them.  pin_numerics()
# therefore admits this set ONLY when it reads back autotune level 0; see the premise check.
#
# Three values, and the honest n for each is recorded in NUMERICS_DECLARATION.md section 3:
#   math-pending-bisect  not bisected, always refused
#   math-proven          bisected and convicted, refused permanently
#   scheduling-proven    bisected as pure scheduling, admitted (and ONLY this type)
CB_TYPE_VERDICT = {
    "FUSION":       "scheduling-proven",     # n=12/12 single-type arm, +14/14 inside fullon
    "CUBLAS":       "scheduling-proven",     # n=14/14, fullon arm ONLY -- no isolated arm
    "CUDNN":        "math-pending-bisect",   # never measured; this engine does not ship it
    "COLLECTIVES":  "math-pending-bisect",   # never measured
    "CONDITIONALS": "math-pending-bisect",   # never measured
    "CUSTOM_CALL":  "scheduling-proven",     # n=14/14, fullon arm ONLY -- no isolated arm
    "CUBLASLT":     "scheduling-proven",     # n=2/2
}
_CB_VERDICT_VALUES = ("math-pending-bisect", "math-proven", "scheduling-proven")

# The premise the admissions above are conditional on.  Kept as named constants so the
# check reads from ONE source and a future edit cannot leave the code and the prose
# disagreeing about what was proven under what.
_AUTOTUNE_FLAG = "xla_gpu_autotune_level"
_AUTOTUNE_PREMISE = 0

BOOL, INT, STR, ENUM_LIST = "bool", "int", "str", "enum_list"
MATH, SCHED, UNKNOWN = "math", "scheduling", "unknown"

# (flag, wire_field, kind, class, pinned_value, basis)
# pinned_value is the value the CERTIFIED runs were produced under -- not an aspiration.
# For every row below, `grep -rn` over the tree found NO file that sets the flag, so the
# certified value IS the measured runtime default (probe/FLAGSET_RESULT.txt), except
# xla_gpu_enable_command_buffer and xla_gpu_autotune_level, which the engine pins
# deliberately in configure() above.
NUMERICS_DECLARATION = [
    ("xla_gpu_enable_command_buffer", 258, ENUM_LIST, SCHED, [1, 2, 6],
     "RECLASSED math -> scheduling on 2026-08-05 by bisection on a bit-exact substrate. "
     "The original math verdict rested on actor max|diff| 5.937e-03 at the first 16 "
     "gradient updates against a 5.960e-08 (1 ULP) float-order signature; that comparison "
     "had NO A-vs-A control arm, and all-off against itself yields 4.852e-03 to 5.821e-03 "
     "at the same rung, so the convicting number lies inside its own null band (0.13 sd "
     "from the same-flag mean). The real source is the autotuner's per-compile algorithm "
     "lottery (Fisher p=0.0096 across autotune levels; command-buffer settings are NOT "
     "separable, p=0.2329). Pinned at autotune level 0 this exact set is bit-identical to "
     "all-off, 52/52 runs (the FUSION,CUBLAS,CUSTOM_CALL arm itself 14/14). Note XLA's own "
     "default is {FUSION,CUBLAS,CUSTOM_CALL,CUDNN}: the engine ships THREE of those four, "
     "so this row is an ACTIVE assertion in both directions -- a path that fails to apply "
     "it gets CUDNN as well. Checked by the per-type subset rule, not by equality, and "
     "ONLY while the autotune premise below holds."),
    ("xla_gpu_autotune_level", 123, INT, MATH, 0,
     "RE-PINNED 4 -> 0 on 2026-08-05. Autotuning picks kernels by measured timing, so the "
     "algorithm and hence the reduction order is drawn at runtime, per compile: at level 4 "
     "the all-off arm lands off-reference 3/31 runs and the command-buffer arms 11/52, "
     "mutually inseparable; at level 0, 0/34. The classification stays math -- the bisect "
     "PROMOTED this row from 'in principle it could' to 'measured, it is the one'. The "
     "former basis for pinning 4 was that every certified number was produced at 4, and "
     "that re-pinning would itself be a numerics change against the whole measurement "
     "history. That concern was DISSOLVED BY MEASUREMENT rather than waived: a [CROSS] arm "
     "compared level 0 against level 4 directly and the result difference is 0 at all four "
     "rungs, i.e. pinning does not move the answer, it only closes the lottery. This row is "
     "also the PREMISE of the command-buffer admissions above."),
    ("xla_cpu_enable_fast_math", 99, BOOL, MATH, False,
     "enables reassociation and drops IEEE special-case handling by definition."),
    ("xla_cpu_fast_math_honor_nans", 120, BOOL, MATH, True,
     "definitional: false means NaN semantics are not honoured."),
    ("xla_cpu_fast_math_honor_infs", 121, BOOL, MATH, True,
     "definitional: false means Inf semantics are not honoured."),
    ("xla_cpu_fast_math_honor_division", 126, BOOL, MATH, True,
     "definitional: false permits reciprocal-multiply for division."),
    ("xla_cpu_fast_math_honor_functions", 129, BOOL, MATH, True,
     "definitional: false permits lower-accuracy transcendental approximations."),
    ("xla_allow_excess_precision", 122, BOOL, MATH, True,
     "controls whether wider intermediate precision may be kept; flipping it changes "
     "results. Pinned at the measured default (True) = the certified profile."),
    ("xla_gpu_triton_gemm_any", 190, BOOL, MATH, False,
     "OPTIMIZATION_PROGRAM 0.1 names this exact flag: set unconditionally at "
     "mujoco_playground/learning/train_jax_ppo.py:55-57 with no comment and no "
     "measurement; it changes GEMM accumulation order. The canonical 'looks free because "
     "it is an env var, is actually gated' case."),
    ("xla_gpu_enable_cublaslt", 166, BOOL, MATH, False,
     "[COMMON, HIGH] swapping the GEMM library swaps the accumulation order."),
    ("xla_gpu_enable_cudnn_fmha", 218, BOOL, MATH, False,
     "[COMMON, HIGH] replaces attention with a fused kernel = a different computation."),
    ("xla_gpu_enable_cudnn_layer_norm", 262, BOOL, MATH, False,
     "[COMMON, HIGH] replaces layer-norm with a fused kernel."),
    ("xla_gpu_use_runtime_fusion", 181, BOOL, MATH, False,
     "[COMMON, HIGH] admits runtime-selected fusions, i.e. moves fusion boundaries."),
    ("xla_gpu_enable_reduction_epilogue_fusion", 243, BOOL, MATH, True,
     "[COMMON, HIGH] fusing the epilogue into the reduction changes the reduction's "
     "shape. Pinned at the measured default (True) = the certified profile."),
    ("xla_gpu_enable_dot_strength_reduction", 270, BOOL, MATH, True,
     "[COMMON, HIGH] rewrites dots into other ops. Pinned at the measured default."),
    ("xla_gpu_enable_split_k_autotuning", 241, BOOL, MATH, True,
     "[COMMON, HIGH] split-K splits the contraction, which splits the accumulation. "
     "Pinned at the measured default."),
    ("xla_gpu_enable_approx_costly_collectives", 305, BOOL, MATH, False,
     "'approx' is in the name; inert on a no-collective single-GPU lane but still a "
     "declared math knob."),
    ("xla_gpu_deterministic_ops", 148, BOOL, MATH, False,
     "turning it ON substitutes deterministic kernels, which is itself a kernel change "
     "against every certified number. Determinism is a property to be PROVEN by the ULP "
     "gate, not switched on mid-campaign; flip this row deliberately, with a re-baseline."),
    ("xla_gpu_exclude_nondeterministic_ops", 297, BOOL, MATH, False,
     "same as xla_gpu_deterministic_ops: an op-set change, not a free safety net."),
    ("xla_disable_hlo_passes", 30, STR, MATH, "",
     "can disable algebraic simplification and friends wholesale. NOTE: jax itself writes "
     "'rematerialization' here when config.enable_remat_opt_pass is off "
     "(jax/_src/compiler.py:204), which an os.environ reader could never see."),
    ("xla_enable_hlo_passes_only", 124, STR, MATH, "",
     "the inverse switch: restricts the pipeline to a named subset."),
    ("xla_backend_optimization_level", 31, INT, UNKNOWN, 3,
     "TO BISECT. Gates whole pass pipelines, some of which reassociate, but which ones at "
     "which level is not established here. jax drops it to 0 under "
     "--jax_disable_most_optimizations (jax/_src/compiler.py:199). Pinned at the measured "
     "default 3; classification deliberately left unknown rather than guessed."),
    ("xla_gpu_enable_while_loop_double_buffering", 248, BOOL, UNKNOWN, False,
     "TO BISECT. Presented as a pipelining transform, but it rewrites loop bodies, so "
     "'pure scheduling' is an assumption, not a finding."),
    ("xla_gpu_enable_pipelined_all_reduce", 217, BOOL, UNKNOWN, False,
     "TO BISECT. Splitting an all-reduce splits its accumulation; inert with no "
     "collectives, which is why it is unknown rather than math on this lane."),
    ("xla_gpu_all_reduce_combine_threshold_bytes", 157, INT, UNKNOWN, 31457280,
     "TO BISECT. Combining all-reduces regroups their reduction; inert on a "
     "single-GPU no-collective lane."),
    ("xla_gpu_strict_conv_algorithm_picker", 156, BOOL, UNKNOWN, True,
     "TO BISECT. Relaxing the picker admits other conv algorithms, hence other "
     "accumulation orders. Pinned at the measured default."),
    ("xla_gpu_enable_cudnn_int8x32_convolution_reordering", 189, BOOL, UNKNOWN, True,
     "TO BISECT. int8 path, unused by this workload; declared so a change is still seen."),
    ("xla_gpu_enable_latency_hiding_scheduler", 186, BOOL, SCHED, False,
     "a scheduler, no computation change. Pinned False for a HARD reason rather than a "
     "numeric one: boot.py reproduced 4/4 that it aborts this jaxlib at compile time "
     "(external/xla/xla/service/gpu/gpu_hlo_schedule.cc:475)."),
    ("xla_gpu_graph_min_graph_size", 208, INT, SCHED, 5,
     "a size threshold gating cuda-graph capture; it selects WHETHER to capture, not what "
     "is computed. It bites only when command buffers are on, which since 2026-08-05 they "
     "are -- so this row went from inert to live and is pinned at the measured default."),
    ("xla_gpu_redzone_scratch_max_megabytes", 167, INT, SCHED, 4096,
     "scratch-buffer redzone size for autotuning checks: allocation, not arithmetic."),
    ("xla_gpu_shape_checks", 170, INT, SCHED, 1,
     "when shape assertions run. Enum, pinned at the measured default 1."),
]

# JAX-level knobs, read from jax.config (also runtime state, also not os.environ).
# (config_name, class, pinned_value, basis)
JAX_DECLARATION = [
    ("jax_enable_x64", MATH, False,
     "changes default dtype width, i.e. every number."),
    ("jax_default_matmul_precision", MATH, None,
     "sets the precision of every dot; None = the backend default the tree was "
     "certified under (no tree file sets it)."),
    ("jax_default_prng_impl", MATH, "threefry2x32",
     "the PRNG implementation IS the random numbers; a different impl gives different "
     "draws from the same seed, so every trained curve changes."),
    ("jax_threefry_partitionable", MATH, False,
     "changes the generated values for the same key. A silent flip re-rolls every "
     "seeded run in the campaign."),
    ("jax_numpy_dtype_promotion", MATH, "standard",
     "promotion rules decide result dtypes, hence result values."),
    ("jax_disable_jit", UNKNOWN, False,
     "TO BISECT. Removes fusion entirely, which moves float order; also destroys "
     "throughput, so it should never be on in a measured run."),
    ("jax_debug_nans", SCHED, False,
     "a check, not a computation: it aborts on NaN, it does not change arithmetic."),
    ("jax_debug_infs", SCHED, False,
     "a check, not a computation."),
]

# Per-jaxlib default overrides for NUMERICS_DECLARATION rows whose XLA runtime default moved
# in newer jaxlib releases (measured via pin_numerics readback on both CPU and A100 80G GPU,
# 2026-12-08, jax/jaxlib 0.12.1):
#   xla_gpu_triton_gemm_any: False (0.4.34) -> True (0.12.1)
#   xla_gpu_enable_cublaslt: False (0.4.34) -> True (0.12.1)
#   xla_gpu_all_reduce_combine_threshold_bytes: 31457280 (0.4.34) -> 31457287 (0.12.1)
# Any explicit override away from this jaxlib's certified baseline is still caught as a
# violation, and jaxlib 0.4.34 keeps its original table unchanged.
NUMERICS_PIN_BY_JAXLIB = {
    "0.12.1": {
        "xla_gpu_triton_gemm_any": True,
        "xla_gpu_enable_cublaslt": True,
        "xla_gpu_all_reduce_combine_threshold_bytes": 31457287,
    },
}


def _pinned_value_for(flag, default_pinned, jaxlib_version):
    overrides = NUMERICS_PIN_BY_JAXLIB.get(jaxlib_version)
    if overrides and flag in overrides:
        return overrides[flag]
    return default_pinned


# Floors, asserted at call time.  A declaration table can be emptied one row at a time by
# an editing accident, and every row removed is a flag that silently stops being checked --
# an audit removed two rows and the suite stayed 26/26 green, which is the exact failure
# mode this file exists to prevent.  The count is therefore itself a checked quantity.
_MIN_XLA_ROWS = 31
_MIN_JAX_ROWS = 8

OVERRIDE_ENV = "VMAXRL_NUMERICS_OVERRIDE"


class NumericsProbeError(RuntimeError):
    """The readback itself is untrustworthy (decoder self-check failed, jax absent...).

    NEVER overridable: this is a broken instrument, not a policy exemption."""


class NumericsViolation(RuntimeError):
    """The effective profile differs from NUMERICS_DECLARATION."""


def _varint(buf, i):
    shift, val = 0, 0
    while True:
        if i >= len(buf):
            raise NumericsProbeError("truncated varint at %d" % i)
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7
        if shift > 70:
            raise NumericsProbeError("varint too long at %d" % i)


def _fields(buf):
    """Decode ONE proto message level into {field_number: (wire_type, raw)}.

    Deterministic: no recursion, no 'does this look like a sub-message' heuristic.  The
    caller descends by explicit field number, so a byte field whose content happens to
    parse as a message can never be mistaken for one."""
    out, i, n = {}, 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
            out[fno] = (wt, v)
        elif wt == 1:
            out[fno] = (wt, buf[i:i + 8]); i += 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            out[fno] = (wt, buf[i:i + ln]); i += ln
        elif wt == 5:
            out[fno] = (wt, buf[i:i + 4]); i += 4
        else:
            raise NumericsProbeError("unsupported wire type %d for field %d" % (wt, fno))
    if i != n:
        raise NumericsProbeError("trailing bytes: consumed %d of %d" % (i, n))
    return out


def _packed_varints(raw):
    out, i = [], 0
    while i < len(raw):
        v, i = _varint(raw, i)
        out.append(v)
    return out


def _read_effective(field_no, kind, fields):
    """Read one declared field.  An ABSENT field is the proto3 default for its kind,
    which is exactly how XLA serialized it -- absence is a value, not a missing read."""
    got = fields.get(field_no)
    if kind == ENUM_LIST:
        return [] if got is None else _packed_varints(got[1])
    if got is None:
        return {BOOL: False, INT: 0, STR: ""}[kind]
    wt, raw = got
    if kind == BOOL:
        return bool(raw)
    if kind == INT:
        return raw
    if kind == STR:
        return raw.decode("utf-8", "replace")
    raise NumericsProbeError("unknown kind %r" % kind)


def _debug_option_fields():
    """CompileOptions -> executable_build_options(3) -> debug_options(3), decoded.

    Returns (fields, exposed) where `exposed` holds the pybind-visible DebugOptions values
    of the _SELF_CHECK fields, copied while the options object is alive."""
    try:
        from jax._src import compiler as _jc
    except Exception as e:                       # noqa: BLE001 -- report, never swallow
        raise NumericsProbeError(
            "cannot import jax._src.compiler; pin_numerics() must run AFTER jax is "
            "initialised: %r" % (e,))
    co = _jc.get_compile_options(1, 1)
    blob = co.SerializeAsString()
    top = _fields(blob)
    if 3 not in top:
        raise NumericsProbeError("CompileOptions has no field 3 "
                                 "(executable_build_options); jaxlib layout changed")
    ebo = _fields(top[3][1])
    if 3 not in ebo:
        raise NumericsProbeError("ExecutableBuildOptions has no field 3 (debug_options); "
                                 "jaxlib layout changed")
    # The pybind DebugOptions is a view into `co`, which is freed when this function returns;
    # read later, it is freed memory (relay CPU, jaxlib 0.12.1: a segmentation fault in
    # _self_check once other work ran in between).  So the self-check values are copied now.
    import types
    do = co.executable_build_options.debug_options
    exposed = types.SimpleNamespace(**{a: getattr(do, a) for _, _, a in _SELF_CHECK
                                       if hasattr(do, a)})
    return _fields(ebo[3][1]), exposed


# (field, kind, attribute on the pybind DebugOptions) -- one per wire kind, so a
# renumbering that moves varints, strings or both is caught.
_SELF_CHECK = ((99, BOOL, "xla_cpu_enable_fast_math"),
               (31, INT, "xla_backend_optimization_level"),
               (30, STR, "xla_disable_hlo_passes"))


def _hand_field_no(flag, hand):
    return hand


def _self_check(fields, exposed, field_no=_hand_field_no):
    """Cross-validate the wire decode against the pybind-exposed fields.

    This is the instrument's own falsification test: if jaxlib ever renumbers, the
    decoder would silently read the WRONG flag and could report a green profile that was
    never measured.  Refusing to certify is the only safe outcome.  field_no(flag, hand
    number) gives the number decoded by (pin_numerics passes the running jaxlib's)."""
    bad = []
    for hand, kind, attr in _SELF_CHECK:
        if not hasattr(exposed, attr):
            bad.append("%s: not exposed by this jaxlib" % attr)
            continue
        fno = field_no(attr, hand)
        if fno is None:
            bad.append("%s: no such field in this jaxlib's DebugOptions" % attr)
            continue
        wire, pybind = _read_effective(fno, kind, fields), getattr(exposed, attr)
        if wire != pybind:
            bad.append("%s: wire field %d gave %r, pybind gave %r" % (attr, fno, wire,
                                                                      pybind))
    if bad:
        raise NumericsProbeError(
            "WIRE DECODE SELF-CHECK FAILED -- refusing to certify a numerics profile "
            "against field numbers this jaxlib does not use. Re-derive them with "
            "exwave/pinnum/probe/probe_flagset.sh. Failures: " + "; ".join(bad))
    return [("selfcheck:%s" % attr) for _, _, attr in _SELF_CHECK]


# READ BACK, NEVER ASSERTED (work order ER1, 2026-10-08).  Flags that orders pass through
# XLA_FLAGS and that are not in NUMERICS_DECLARATION: the triton GEMM switch, the autotune
# result file (written / read / must-be-complete), the per-fusion autotune cache directory
# and the HLO dump target.  pin_numerics() reports their EFFECTIVE values under
# "readback_only" so a receipt can quote them from XLA instead of from os.environ (work
# order XF1: the environment lies once a library rewrote it).  They enter no check, no
# violation and no fingerprint.  Field numbers: xla/xla.proto at the XLA commits of both
# tables above (jaxlib 0.4.34: lines 359-362, 677, 699, 706, 842, 904; jaxlib 0.10.2:
# lines 634, 747, 1044, 1098, 1134, 1373-1377); the same number in both.
READBACK_ONLY = (
    ("xla_gpu_enable_triton_gemm", 188, BOOL),
    ("xla_gpu_dump_autotune_results_to", 222, STR),
    ("xla_gpu_load_autotune_results_from", 223, STR),
    ("xla_gpu_require_complete_aot_autotune_results", 284, BOOL),
    ("xla_gpu_per_fusion_autotune_cache_dir", 310, STR),
    ("xla_dump_to", 109, STR),
    ("xla_dump_hlo_module_re", 110, STR),
)
_WIRE_TYPE = {BOOL: 0, INT: 0, STR: 2}


def _readback_only(fields, field_no=_hand_field_no):
    """{flag: effective value, or "unreadable: <why>"} for READBACK_ONLY.  Never raises."""
    out = {}
    for flag, hand, kind in READBACK_ONLY:
        try:
            fno = field_no(flag, hand)
            if fno is None:
                out[flag] = "absent: no such field in this jaxlib's DebugOptions"
                continue
            got = fields.get(fno)
            if got is not None and got[0] != _WIRE_TYPE[kind]:
                out[flag] = "unreadable: field %d has wire type %d, expected %d" % (
                    fno, got[0], _WIRE_TYPE[kind])
                continue
            out[flag] = _read_effective(fno, kind, fields)
        except Exception as e:                   # noqa: BLE001 -- reported, not raised
            out[flag] = "unreadable: %r" % (e,)
    return out


def _jax_config_value(name):
    import jax
    if not hasattr(jax.config, name):
        raise NumericsProbeError("jax.config has no %r in this jax version" % name)
    return getattr(jax.config, name)


def _fmt(v):
    if isinstance(v, list):
        return "{" + ",".join(cb_type_name(x) for x in v) + "}" if v else "{}"
    return repr(v)


def _autotune_premise(fields, field_no=_hand_field_no):
    """Read back the autotune level and say whether the command-buffer admissions hold.

    Kept separate and sourced from NUMERICS_DECLARATION so there is exactly ONE place that
    knows the field number.  Returns (effective_level, premise_holds)."""
    row = [r for r in NUMERICS_DECLARATION if r[0] == _AUTOTUNE_FLAG]
    if not row:
        raise NumericsProbeError(
            "%s is not in NUMERICS_DECLARATION, so the premise of every "
            "'scheduling-proven' command-buffer verdict cannot be checked. Refusing to "
            "certify." % _AUTOTUNE_FLAG)
    _, hand, kind, _, _, _ = row[0]
    fno = field_no(_AUTOTUNE_FLAG, hand)
    if fno is None:
        raise NumericsProbeError(
            "%s is not a field of this jaxlib's DebugOptions, so the premise of every "
            "'scheduling-proven' command-buffer verdict cannot be checked. Refusing to "
            "certify." % _AUTOTUNE_FLAG)
    level = _read_effective(fno, kind, fields)
    return level, level == _AUTOTUNE_PREMISE


def pin_numerics(strict=True, quiet=False):
    """Assert the EFFECTIVE numerics profile against NUMERICS_DECLARATION.

    Reads the XLA/JAX runtime, never os.environ.  Raises NumericsViolation on any
    deviation unless VMAXRL_NUMERICS_OVERRIDE=1, in which case the violations are
    printed loudly and recorded in the returned manifest instead.

    Returns a manifest dict: profile fingerprint, the full effective profile, the list
    of checks ACTUALLY evaluated, violations, and the override record, plus
    "readback_only": the effective values of READBACK_ONLY, reported and never asserted.
    Per program rule
    7 (an empty checklist is a FAIL), an empty check list raises regardless of override:
    a gate that evaluated nothing must never be able to report green."""
    if len(NUMERICS_DECLARATION) < _MIN_XLA_ROWS or len(JAX_DECLARATION) < _MIN_JAX_ROWS:
        raise NumericsProbeError(
            "DECLARATION TABLE SHRANK: %d XLA rows (floor %d) and %d JAX rows (floor %d). "
            "Every removed row is a flag that silently stops being asserted, so a short "
            "table is a broken instrument, not a smaller job."
            % (len(NUMERICS_DECLARATION), _MIN_XLA_ROWS,
               len(JAX_DECLARATION), _MIN_JAX_ROWS))

    fields, exposed = _debug_option_fields()
    jaxlib_version = _jaxlib_version()
    numbers, numbers_basis = _debug_fields_from_jaxlib()
    number_mismatch = {}
    if numbers is not None and jaxlib_version == DECLARATION_FIELD_NUMBERS_JAXLIB:
        hands = ([(r[0], r[1]) for r in NUMERICS_DECLARATION]
                 + [(a, f) for f, _, a in _SELF_CHECK] + [(r[0], r[1]) for r in READBACK_ONLY])
        number_mismatch = {flag: {"read_from_jaxlib": numbers.get(flag), "hand": hand}
                           for flag, hand in hands if numbers.get(flag) != hand}

    def field_no(flag, hand):
        # The running jaxlib's own number for the flag (None: the flag is not in it); the
        # hand number only when the descriptor cannot be read.  The hand numbers were
        # derived on one jaxlib (DECLARATION_FIELD_NUMBERS_JAXLIB) and compared there.
        return hand if numbers is None else numbers.get(flag)

    checks = _self_check(fields, exposed, field_no)

    effective, violations = {}, []

    for name, verdict in CB_TYPE_VERDICT.items():
        if verdict not in _CB_VERDICT_VALUES:
            raise NumericsProbeError(
                "CB_TYPE_VERDICT[%r] = %r is not one of %r" % (name, verdict,
                                                               _CB_VERDICT_VALUES))
    cb_force = cb_types_in_force()
    cb_table = cb_force["table"]
    withheld = CB_WITHHELD_BY_JAXLIB.get(jaxlib_version, {})
    allowed_cb = sorted(v for v, name in (cb_table or {}).items()
                        if CB_TYPE_VERDICT.get(name) == "scheduling-proven"
                        and name not in withheld)
    if number_mismatch:
        import warnings
        msg = ("DebugOptions field numbers read from jaxlib %s differ from the hand numbers "
               "of the declaration tables; decoding by the numbers read: %s"
               % (jaxlib_version, number_mismatch))
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if not quiet:
            print("[pin_numerics] WARNING: %s" % msg)
    if cb_force["mismatch"] is not None:
        import warnings
        msg = ("command-buffer type table read from jaxlib %s differs from the hand table "
               "CB_TYPES_BY_JAXLIB[%r]; admitting by the names read from jaxlib. read: %s; "
               "hand: %s" % (jaxlib_version, jaxlib_version,
                             cb_force["mismatch"]["read_from_jaxlib"],
                             cb_force["mismatch"]["hand_table"]))
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if not quiet:
            print("[pin_numerics] WARNING: %s" % msg)

    def _cb_name(n):
        name = cb_table.get(n) if cb_table is not None else None
        return name if name is not None else "未知编号 %d" % n

    # THE PREMISE, ENFORCED.  Every scheduling-proven verdict was established at autotune
    # level 0 and demonstrably does NOT hold at level 4.  Admitting those types while the
    # autotuner is unpinned would be asserting a result outside the conditions that
    # produced it, which is the failure this whole file exists to prevent -- so when the
    # premise fails, the admission set collapses to empty and every live type is reported.
    at_level, premise_ok = _autotune_premise(fields, field_no)
    if not premise_ok:
        allowed_cb = []
    checks.append("premise:%s==%d" % (_AUTOTUNE_FLAG, _AUTOTUNE_PREMISE))

    absent = {}
    for flag, hand, kind, cls, pinned, basis in NUMERICS_DECLARATION:
        fno = field_no(flag, hand)
        if fno is None:
            # Not a flag of this XLA: nothing can set it, so nothing can move it.
            effective[flag] = "absent"
            absent[flag] = "not a field of DebugOptions in jaxlib %s" % jaxlib_version
            checks.append("xla-absent:%s" % flag)
            continue
        got = _read_effective(fno, kind, fields)
        effective[flag] = got
        checks.append("xla:%s" % flag)
        if flag == "xla_gpu_enable_command_buffer":
            offenders = [_cb_name(v) for v in got if v not in allowed_cb]
            if offenders:
                v = {"flag": flag, "class": cls,
                     "expected": "subset of %s" % (
                         [_cb_name(t) for t in allowed_cb]
                         or "{} (no type is admissible)"),
                     "effective": _fmt(got), "offending_types": offenders, "basis": basis}
                if cb_table is None:
                    v["no_table"] = cb_force["basis"]
                if not premise_ok:
                    v["premise_failed"] = (
                        "%s is %r, not %d: the scheduling-proven verdicts were established "
                        "ONLY at level %d, so NO command-buffer type is admissible here. "
                        "Pin the autotuner before reading this as a command-buffer fault."
                        % (_AUTOTUNE_FLAG, at_level, _AUTOTUNE_PREMISE, _AUTOTUNE_PREMISE))
                violations.append(v)
            continue
        want = _pinned_value_for(flag, pinned, jaxlib_version)
        if got != want:
            violations.append({"flag": flag, "class": cls, "expected": _fmt(want),
                               "effective": _fmt(got), "basis": basis})

    for name, cls, pinned, basis in JAX_DECLARATION:
        got = _jax_config_value(name)
        effective[name] = got
        checks.append("jax:%s" % name)
        if got != pinned:
            violations.append({"flag": name, "class": cls, "expected": _fmt(pinned),
                               "effective": _fmt(got), "basis": basis})

    if not checks:
        raise NumericsProbeError(
            "pin_numerics evaluated ZERO checks -- an empty checklist is a FAIL "
            "(program rule 7), not a pass.")

    import hashlib
    import json as _json
    payload = _json.dumps({k: (list(v) if isinstance(v, list) else v)
                           for k, v in sorted(effective.items())},
                          sort_keys=True, default=str)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    override_raw = os.environ.get(OVERRIDE_ENV)
    override_on = _truthy(override_raw, False) if override_raw is not None else False
    manifest = {
        "numerics_profile_fingerprint": fingerprint,
        "checks_evaluated": checks,
        "n_checks": len(checks),
        "effective": effective,
        "violations": violations,
        "override_env": OVERRIDE_ENV,
        "override_active": bool(override_on and violations),
        "override_value": override_raw,
        "cb_type_verdict": dict(CB_TYPE_VERDICT),
        "cb_types_admitted": [_cb_name(v) for v in allowed_cb],
        "cb_types_table": cb_force["basis"],
        "cb_types_table_mismatch": cb_force["mismatch"],
        "cb_types_withheld": dict(withheld),
        "cb_premise_autotune_level": at_level,
        "cb_premise_holds": bool(premise_ok),
        "readback_only": _readback_only(fields, field_no),
        "debug_field_numbers": numbers_basis if numbers is not None else (
            "hand numbers of jaxlib %s (not read from jaxlib: %s)"
            % (DECLARATION_FIELD_NUMBERS_JAXLIB, numbers_basis)),
        "debug_field_number_mismatch": number_mismatch or None,
        "absent_flags": absent,
        "declaration_rows": {"xla": len(NUMERICS_DECLARATION), "jax": len(JAX_DECLARATION)},
        "readback": "xla runtime (CompileOptions proto) + jax.config; os.environ NOT read",
    }
    if not quiet:
        print("[pin_numerics] profile=%s  checks=%d  violations=%d"
              % (fingerprint[:16], len(checks), len(violations)))
    if violations:
        lines = ["", "=" * 86,
                 "NUMERICS DECLARATION VIOLATED -- %d flag(s) are NOT at the value this "
                 "campaign's" % len(violations),
                 "numbers were certified under.  Read back from the XLA runtime, not from "
                 "os.environ:", "=" * 86]
        for v in violations:
            lines.append("  %s  [%s]" % (v["flag"], v["class"]))
            lines.append("      expected : %s" % v["expected"])
            lines.append("      EFFECTIVE: %s" % v["effective"])
            if v.get("offending_types"):
                lines.append("      offending types: %s  (verdicts: %s)"
                             % (", ".join(v["offending_types"]),
                                ", ".join("%s=%s" % (t, CB_TYPE_VERDICT.get(t))
                                          for t in v["offending_types"])))
            if v.get("premise_failed"):
                lines.append("      PREMISE FAILED: %s" % v["premise_failed"])
            lines.append("      why declared : %s" % v["basis"])
        lines.append("-" * 86)
        lines.append("profile fingerprint: %s" % fingerprint)
        lines.append("A green gate produced under this profile does not certify the "
                     "profile it claims to.")
        lines.append("Deliberate? re-run with %s=1; the exemption is recorded in the "
                     "manifest." % OVERRIDE_ENV)
        lines.append("=" * 86)
        msg = "\n".join(lines)
        if override_on:
            print(msg)
            print("[pin_numerics] %s=%r -- proceeding UNDER EXPLICIT EXEMPTION; %d "
                  "violation(s) recorded in the manifest."
                  % (OVERRIDE_ENV, override_raw, len(violations)))
        elif strict:
            raise NumericsViolation(msg)
        else:
            print(msg)
            print("[pin_numerics] strict=False -- reported, not raised.")
    return manifest
