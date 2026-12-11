"""vmaxrl.sac_cuda.build -- find, build, cache and register the SAC CUDA shared libraries.

Each CUDA source under ``cuda/`` is built into one shared library per (source, defines, card
architecture), named ``<stem>_sm<XY>_<hash16>.so``.  The hash covers the source bytes (and the
local header it includes), the defines, the architecture, the compiler flags and the XLA FFI API
version of the installed jaxlib, so a changed source or an incompatible jaxlib never reuses a stale
library.  It does not cover the nvcc version: a library built by another CUDA 12 / 13 toolkit is
the same code for the same card.

Where a library comes from, in order:
  1. a prebuilt directory: ``$VMAXRL_SAC_CUDA_PREBUILT_DIR``, else ``<package>/sac_cuda/_prebuilt/``;
  2. the build cache ``$VMAXRL_SAC_CUDA_CACHE_DIR`` (default ``~/.cache/vmaxrl/sac_cuda``);
  3. a build now with nvcc (``find_nvcc``) and the host C++ compiler (``find_cxx``), written to the
     cache atomically (temporary file, then ``os.replace``) under a cross-process lock.

Prebuilt libraries for a card are made with
    python -m vmaxrl.sac_cuda.build --arch 80 --out DIR [--mode bfloat16|float32|all]
which needs nvcc and jax but no GPU.

Registration uses ``jax.ffi.register_ffi_target(..., platform="CUDA", api_version=1, traits=1)``: the
command-buffer-compatible trait, so XLA captures the calls into its CUDA graphs.
``VMAXRL_SAC_CUDA_CB=0`` registers without it.

Nothing here runs at import.
"""
import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
CUDA_DIR = os.path.join(HERE, "cuda")
PREBUILT_SUBDIR = "_prebuilt"
SOURCES = ("sac_gg", "sac_opt", "sac_samp", "sac_lsr")
HEADERS = {"sac_gg": ("sac_mma.cuh",)}   # local headers a source includes (they enter its hash)
MIN_ARCH = 80

# Compiler flags (paths are added per machine and are not part of the hash).
FLAGS = ("-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-lineinfo", "-Xptxas", "-v",
         "-Xlinker", "-Bsymbolic")
# Bump when the naming or the build recipe changes in a way the hash inputs do not show.
RECIPE = "vmaxrl-sac-cuda-1"

_LOCK = threading.Lock()
_REGISTERED = {}   # target name -> library path


# ---------------------------------------------------------------------------------------------
# finding tools and directories
# ---------------------------------------------------------------------------------------------
def _is_exe(p):
    return bool(p) and os.path.isfile(p) and os.access(p, os.X_OK)


def _site_dirs():
    """site-packages directories of the running interpreter (for the pip-installed nvcc)."""
    out = []
    try:
        import site
        out += list(site.getsitepackages())
        u = site.getusersitepackages()
        if u:
            out.append(u)
    except Exception:
        pass
    for p in sys.path:
        if p and p.rstrip("/").endswith("site-packages") and p not in out:
            out.append(p)
    return out


def nvcc_candidates():
    """The places find_nvcc looks, in order: $VMAXRL_NVCC, $NVCC, the interpreter's own bin directory
    (a venv's nvcc), the pip wheels nvidia/cu13 and nvidia/cuda_nvcc, /usr/local/cuda, then PATH."""
    c = [os.environ.get("VMAXRL_NVCC"), os.environ.get("NVCC"),
         os.path.join(os.path.dirname(sys.executable), "nvcc")]
    for sp in _site_dirs():
        c.append(os.path.join(sp, "nvidia", "cu13", "bin", "nvcc"))
    for sp in _site_dirs():
        c.append(os.path.join(sp, "nvidia", "cuda_nvcc", "bin", "nvcc"))
    c.append("/usr/local/cuda/bin/nvcc")
    c.append(shutil.which("nvcc"))
    out = []
    for p in c:
        if p and p not in out:
            out.append(p)
    return out


def find_nvcc():
    """The first executable of nvcc_candidates(), or None."""
    for p in nvcc_candidates():
        if _is_exe(p):
            return p
    return None


def find_cxx():
    """The host C++ compiler nvcc will use: $CXX, else g++, else c++ on PATH; None when there is none."""
    env = os.environ.get("CXX")
    if env:
        p = env if os.path.isabs(env) else shutil.which(env)
        if _is_exe(p):
            return p
    for name in ("g++", "c++"):
        p = shutil.which(name)
        if p:
            return p
    return None


def find_prebuilt_dir():
    """$VMAXRL_SAC_CUDA_PREBUILT_DIR when it names a directory, else the package's _prebuilt/ when it
    exists, else None."""
    env = os.environ.get("VMAXRL_SAC_CUDA_PREBUILT_DIR")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    p = os.path.join(HERE, PREBUILT_SUBDIR)
    if os.path.isdir(p):
        return p
    return None


def cache_dir():
    """$VMAXRL_SAC_CUDA_CACHE_DIR, else ~/.cache/vmaxrl/sac_cuda (not created here)."""
    env = os.environ.get("VMAXRL_SAC_CUDA_CACHE_DIR")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.join(os.path.expanduser("~"), ".cache", "vmaxrl", "sac_cuda")


def ffi_include_dir():
    """jax's XLA FFI header directory (jax.ffi, else jax.extend.ffi), or None."""
    try:
        from . import _jaxffi
        d = _jaxffi.ffi().include_dir()
        return d if os.path.isfile(os.path.join(d, "xla", "ffi", "api", "ffi.h")) else None
    except Exception:
        return None


def ffi_api_version(include_dir=None):
    """'<major>.<minor>' of the XLA FFI C API in jaxlib's headers ('unknown' when unreadable)."""
    d = include_dir or ffi_include_dir()
    try:
        with open(os.path.join(d, "xla", "ffi", "api", "c_api.h"), "r", errors="replace") as f:
            txt = f.read()
        ma = re.search(r"#define\s+XLA_FFI_API_MAJOR\s+(\d+)", txt)
        mi = re.search(r"#define\s+XLA_FFI_API_MINOR\s+(\d+)", txt)
        return "%s.%s" % (ma.group(1), mi.group(1))
    except Exception:
        return "unknown"


def prebuilt_has_arch(d, arch):
    """True when directory d holds at least one library of every source for sm_<arch>."""
    if not d or not os.path.isdir(d):
        return False
    names = os.listdir(d)
    return all(any(n.startswith("%s_sm%s_" % (s, arch)) and n.endswith(".so") for n in names) for s in SOURCES)


# ---------------------------------------------------------------------------------------------
# library names and builds
# ---------------------------------------------------------------------------------------------
def _src_path(stem):
    return os.path.join(CUDA_DIR, stem + ".cu")


def lib_name(stem, defines, arch, api=None):
    """<stem>_sm<arch>_<hash16>.so for a source, its -D defines and the card architecture."""
    h = hashlib.sha256()
    h.update(RECIPE.encode())
    for f in (stem + ".cu",) + HEADERS.get(stem, ()):
        with open(os.path.join(CUDA_DIR, f), "rb") as fh:
            h.update(f.encode() + b"\0" + fh.read() + b"\0")
    h.update(("|".join(sorted(defines))).encode())
    h.update(("|".join(FLAGS) + "|sm_%s" % arch).encode())
    h.update(("ffi-api-%s" % (api or ffi_api_version())).encode())
    return "%s_sm%s_%s.so" % (stem, arch, h.hexdigest()[:16])


class _FileLock:
    """filelock.FileLock when installed, else fcntl.flock on POSIX, else no lock (the build still
    writes atomically, so a race costs a second build, never a torn library)."""

    def __init__(self, path):
        self.path, self.lk, self.fh = path, None, None

    def __enter__(self):
        try:
            import filelock
            self.lk = filelock.FileLock(self.path, timeout=1800)
            self.lk.acquire()
            return self
        except ImportError:
            pass
        try:
            import fcntl
            self.fh = open(self.path, "a")
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            self.fh = None
        return self

    def __exit__(self, *exc):
        if self.lk is not None:
            self.lk.release()
        if self.fh is not None:
            try:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()
        return False


def _nvcc_version(nvcc):
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=60).stdout
        line = [ln for ln in out.splitlines() if "release" in ln]
        return line[0].strip() if line else "unknown"
    except Exception:
        return "unknown"


def compile_lib(stem, defines, arch, out_path, nvcc=None, cxx=None, include_dir=None):
    """Build one library into out_path (atomically).  Returns {"so", "log", "seconds", "nvcc", "cmd"}.
    Raises RuntimeError with nvcc's message on failure."""
    import time
    nvcc = nvcc or find_nvcc()
    if not nvcc:
        raise RuntimeError("no nvcc found (looked at: %s)" % ", ".join(nvcc_candidates()))
    cxx = cxx or find_cxx()
    if not cxx:
        raise RuntimeError("no host C++ compiler found ($CXX, g++, c++)")
    inc = include_dir or ffi_include_dir()
    if not inc:
        raise RuntimeError("jax's XLA FFI headers (jax.ffi.include_dir()) not found")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = "%s.tmp%d.%d" % (out_path, os.getpid(), threading.get_ident())
    cmd = ([nvcc, "-ccbin", cxx] + list(FLAGS) +
           ["-gencode", "arch=compute_%s,code=sm_%s" % (arch, arch), "-I", inc, "-I", CUDA_DIR] +
           ["-D%s" % d for d in defines] + ["-o", tmp, _src_path(stem)])
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("nvcc failed on %s (%s):\n%s" % (stem, " ".join(defines), (r.stderr or r.stdout)[-4000:]))
    log = "# %s\n# %s\n%s" % (_nvcc_version(nvcc), " ".join(cmd[:-3] + [out_path, cmd[-1]]), r.stderr)
    with open(tmp + ".log", "w") as f:  # the ptxas report (registers, spills, smem per kernel)
        f.write(log)
    os.replace(tmp + ".log", out_path + ".log")
    os.replace(tmp, out_path)
    return dict(so=out_path, log=log, seconds=dt, nvcc=nvcc, cmd=cmd)


def ensure_lib(stem, defines, arch):
    """The path of the library for (stem, defines, arch): prebuilt, cached, or built now into the cache.
    Returns {"so", "origin": "prebuilt" | "cache" | "built", "seconds"}."""
    name = lib_name(stem, defines, arch)
    pre = find_prebuilt_dir()
    if pre and os.path.isfile(os.path.join(pre, name)):
        return dict(so=os.path.join(pre, name), origin="prebuilt", seconds=0.0)
    cd = cache_dir()
    so = os.path.join(cd, name)
    if os.path.isfile(so):
        return dict(so=so, origin="cache", seconds=0.0)
    os.makedirs(cd, exist_ok=True)
    with _FileLock(so + ".lock"):
        if os.path.isfile(so):   # another process built it while this one waited
            return dict(so=so, origin="cache", seconds=0.0)
        info = compile_lib(stem, defines, arch, so)
    return dict(so=so, origin="built", seconds=info["seconds"])


def cb_traits():
    """1 (command-buffer compatible) unless VMAXRL_SAC_CUDA_CB=0."""
    return 0 if os.environ.get("VMAXRL_SAC_CUDA_CB", "1").strip() in ("0", "off", "false", "no") else 1


def register(so, symbols):
    """Load library so and register {target name: exported handler symbol} for platform CUDA.  A target
    already registered from the same library is skipped; one registered from another library is an
    error (XLA keeps the first registration of a name)."""
    from . import _jaxffi
    jffi = _jaxffi.ffi()
    lib = ctypes.cdll.LoadLibrary(so)
    with _LOCK:
        for name, sym in symbols.items():
            prev = _REGISTERED.get(name)
            if prev is not None:
                if prev != so:
                    raise RuntimeError("FFI target %s is already registered from %s" % (name, prev))
                continue
            cap = jffi.pycapsule(getattr(lib, sym))
            t = cb_traits()
            if t:
                try:
                    jffi.register_ffi_target(name, cap, platform="CUDA", api_version=1, traits=t)
                except TypeError:   # a jax whose registration takes no traits
                    jffi.register_ffi_target(name, cap, platform="CUDA", api_version=1)
            else:
                jffi.register_ffi_target(name, cap, platform="CUDA", api_version=1)
            _REGISTERED[name] = so
    return lib


def ptxas_summary(log):
    """[(kernel mangled name, registers, spill stores, spill loads)] from a -Xptxas -v report."""
    out, name, spill = [], None, (0, 0)
    for ln in log.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", ln)
        if m:
            name = m.group(1)
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", ln)
        if m:
            spill = (int(m.group(1)), int(m.group(2)))
        m = re.search(r"Used (\d+) registers", ln)
        if m and name:
            out.append((name, int(m.group(1)), spill[0], spill[1]))
            name, spill = None, (0, 0)
    return out


# ---------------------------------------------------------------------------------------------
# every library one SAC update needs, for prebuilt directories and compile checks
# ---------------------------------------------------------------------------------------------
def all_builds(mode="all"):
    """[(stem, defines)] of every library the SAC update can load: mode "bfloat16", "float32" or "all"."""
    from . import gg_ops, opt_ops, samp_ops, lsr_ops
    modes = ("bfloat16", "float32") if mode == "all" else (mode,)
    out = []
    for m in modes:
        mask = gg_ops.precs_for(m)
        for c in gg_ops.site_cfgs(mask):
            out.append(("sac_gg", gg_ops.defines(c, mask)))
    out += [("sac_opt", opt_ops.DEFINES), ("sac_samp", samp_ops.DEFINES), ("sac_lsr", lsr_ops.DEFINES)]
    seen, uniq = set(), []
    for s, d in out:
        k = (s, tuple(d))
        if k not in seen:
            seen.add(k)
            uniq.append((s, tuple(d)))
    return uniq


def prebuild(arch, out_dir, mode="all", jobs=None):
    """Build every library of all_builds(mode) for sm_<arch> into out_dir (no GPU needed).
    Returns [{"stem", "defines", "so", "seconds", "registers": [...]}]."""
    import concurrent.futures as cf
    arch = str(arch)
    if int(arch) < MIN_ARCH:
        raise ValueError("sm_%s: the SAC CUDA kernels need sm_80 or newer" % arch)
    os.makedirs(out_dir, exist_ok=True)
    todo = all_builds(mode)
    jobs = jobs or min(len(todo), os.cpu_count() or 4)
    inc = ffi_include_dir()

    def one(sd):
        stem, defs = sd
        so = os.path.join(out_dir, lib_name(stem, defs, arch))
        info = compile_lib(stem, defs, arch, so, include_dir=inc)
        return dict(stem=stem, defines=list(defs), so=so, seconds=round(info["seconds"], 2),
                    ptxas=ptxas_summary(info["log"]))

    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(one, todo))


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Build the SAC CUDA libraries for one card architecture.")
    ap.add_argument("--arch", required=True, help="compute capability without the dot, e.g. 80, 86, 89, 90")
    ap.add_argument("--out", required=True, help="output directory (a prebuilt directory)")
    ap.add_argument("--mode", default="all", choices=("all", "bfloat16", "float32"))
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--report", default=None, help="write a JSON report of the builds here")
    a = ap.parse_args(argv)
    res = prebuild(a.arch, a.out, a.mode, a.jobs)
    rep = dict(arch=a.arch, mode=a.mode, nvcc=find_nvcc(), nvcc_version=_nvcc_version(find_nvcc() or "nvcc"),
               cxx=find_cxx(), ffi_api=ffi_api_version(), builds=res)
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    worst = max((r[1] for b in res for r in b["ptxas"]), default=0)
    spills = sum(r[2] + r[3] for b in res for r in b["ptxas"])
    print("built %d libraries for sm_%s into %s (max registers %d, spill bytes %d)"
          % (len(res), a.arch, a.out, worst, spills))
    return 0


if __name__ == "__main__":
    sys.exit(main())
