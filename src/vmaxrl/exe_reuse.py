"""exe_reuse -- on a second start of the SAME program, skip lowering and compiling it.

ON BY DEFAULT (core-v1.3.0, work order RU1).  engine.run(exe_reuse=True) is the default; the CLI
--no-reuse-executables, or engine.run(exe_reuse=False), compiles every program the ordinary way.
Adopted on the first GPU window (work order W4: ant, L=8, 200k steps, wall clock -5.80% over 5
rounds, steady state -0.09%) with bit identity judged where it can be judged: end to end on CPU
(tests/test_exe_reuse_end_to_end.py) and, on GPU, the stored executable against one compiled
fresh in a new process.

WHERE, AND HOW MUCH.  The store is one directory: by default next to the persistent compilation
cache (<cache>_executables); GRID_EXE_REUSE_DIR=<path> moves it; a directory given explicitly
(Store(root), engine.run(exe_reuse=<dir>), --reuse-executables-dir) wins over both.  Its total
size is capped: GRID_EXE_REUSE_MAX_BYTES=<bytes> (default MAX_BYTES below; -1 = no cap).  After
each store the least recently used files are removed until the total fits; a hit marks its file
used (its modification time).  The file just stored is never removed by its own store, so the
directory exceeds the cap only when that one file alone is larger than the cap.

THE FIRST START OF A NEW PROGRAM COSTS MORE THAN WITH REUSE OFF.  A store miss compiles fresh,
bypassing jax's persistent cache (see _fresh_compile), and loads the stored file back once to
check it; a start whose jax cache is warm but whose store is cold therefore pays a full compile
that reuse-off would have read from the cache.  Paid once per program and per store directory.

WHAT IT SAVES.  jax's persistent compilation cache is keyed on the LOWERED program, so every
process start still pays tracing and lowering to HLO before the cache can even be asked; at the
8-lane production shape those two were measured at 5.48 s and 6.61 s of a ~23 s fixed startup.
This module keeps the compiled executable itself, keyed by the TRACED program, so a hit skips
lowering and compilation (and the cache lookup) and pays tracing only.

LOADING IN THE BACKGROUND (work order SU1, (b)).  Each run leaves a hint, <dir>/hints/<id>.json:
the keys it used, in order, under a name made from its configuration (engine.run: algorithm,
environment, lanes, RunCfg, hyperparameters).  The next run of the same configuration starts
loading those executables in a background thread as soon as engine.run is entered (Store.
prefetch), so loading overlaps building the algorithm, initialising the lanes and tracing.  The
hint decides nothing: every program is still traced and keyed, and a prefetched executable is
taken only for the key that names it, after the same checks as a load in the main thread.  Off
with GRID_EXE_REUSE_PREFETCH=0.

THE KEY WITHOUT TRACING (work order SU1, (d)), ON BY DEFAULT since work order SU2
(GRID_EXE_REUSE_FAST_KEY=0 turns it off).  It keys a program by what it is built from instead of
by its trace, and loads a stored executable without tracing at all; =check traces anyway and
compares.  Only for the library's own families
and environments; see the block above fast_context_parts for exactly what goes into it.  Since
work order SU2 an untraced load also needs the program's manifest to hold: every module file
loaded when it was traced is unchanged and nothing else is loaded (Store._manifest_check).

THE KEY IS THE PROGRAM, NOT A LIST OF SOURCE FILES.  After tracing, the key hashes:
  * the jaxpr, structurally (see _walk): every variable, every equation, every parameter,
    recursively through every nested jaxpr, including parameters that a primitive's
    pretty-printer leaves out;
  * the VALUES of the jaxpr's constants (bytes, dtype, shape);
  * argument avals, weak types, shardings, donation, the jit lowering parameters
    (keep_unused, shardings, layouts, inline, name), the input and output tree structure;
  * the node types of the input and output tree structures by module and qualified name
    (work order ER1).  str() of a tree structure names a flax struct class or a namedtuple by
    its bare name, so two same-named, same-shaped classes in two modules gave one key, and the
    stored executable of one was loaded for the other (jax 0.4.35 then refused the call with a
    TypeError; jax 0.10.2 compares the two structures as equal, so there nothing refuses the
    call).  Added only for trees that hold a non-builtin node, so a program whose trees are
    tuples, lists, dicts and None keeps its earlier key; programs with such a node get a new
    key once (one compile on the first start after the change).  The stored input structure is
    compared with the same measure (printed form and node types) before a file is used;
  * the effective compile options (CompileOptions as serialised by jax, which carries the
    XLA_FLAGS the boot module set), the XLA_FLAGS string itself and the XLA/JAX/TF/NVIDIA
    environment variables, and every jax.config value except cache locations;
  * jax, jaxlib and Python versions, platform, platform version, device kind and count;
  * with GRID_AUTOTUNE=once (an autotune store named in XLA_FLAGS), the digest of the store's
    contents (boot.autotune_key_fact), so a program compiled with other tuning choices is not
    loaded; without a store, nothing is added and keys are as before.
So a change to a hyperparameter, a lane count, an environment or a line of code that changes
the program changes the key; a change that does not change the program does not.

WHAT IS NOT REUSED.  A program whose key cannot be made exact is compiled the ordinary way and
the reason is recorded: a host callback (its Python function is not part of the jaxpr), a
parameter that prints as a live object address, a profile-guided lowering, keyword arguments,
or a callable that is not a jax.jit function (it has no .trace, e.g. a recorder wrapped around
jax.jit), which is called as given.
The derivative rules of custom_jvp / custom_vjp print as function addresses but are not part
of the lowered forward program (lowering emits call_jaxpr / fun_jaxpr only), so only those
named parameters are masked.  A parameter object whose repr lists functions but whose str is a
stable registered name (the PRNG implementation on the random_* primitives, str 'fry') is keyed
by that name, which is also what the jaxpr printer shows.  The batching rule of a custom_vmap
function (custom_vmap_call's `rule`, ppo_cat's _barrier) is not lowered either and is keyed by
the module and qualified name of the function it wraps (work order SU1).  Any other address
makes the program ineligible.

STORED FILES ARE CHECKED BEFORE USE.  Each file carries a header with the key, a SHA-256 of
the payload and the version facts.  A wrong magic, key, version or checksum, or a payload
that does not deserialise, is refused and the program is compiled the ordinary way.  The
checksum guards against damage and accidental edits; it is not a defence against someone who
can write the cache directory, who could equally write the jax cache next to it.

ON A MISS THE PROGRAM IS COMPILED FRESH, NOT TAKEN FROM JAX'S PERSISTENT CACHE, and the stored
file is loaded back once before it is kept (see _fresh_compile for the measured reason).

Every decision is recorded (records()) for the run report and the lane manifests.
"""
import hashlib
import json
import os
import pickle
import re
import sys
import threading
import time

MAGIC = b"VMAXRL-EXE\x00v1\n"
SUFFIX = ".vxe"
HINTS = "hints"
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_FN = re.compile(r"<function [^>]*>|<bound method [^>]*>|<built-in [^>]*>")
# Derivative rules of custom_jvp / custom_vjp.  Callables, printed with an address, and not
# part of the lowered forward program.  Masked by NAME; nothing else is masked.
_INERT_CALLABLE_PARAMS = ("jvp_jaxpr_thunk", "jvp_jaxpr_fun", "fwd_jaxpr_thunk", "bwd",
                          "out_trees")
_ENV_PREFIXES = ("XLA_", "JAX_", "TF_", "NVIDIA_", "CUDA_", "LIBTPU")
# Location-only settings: where caches live does not change what is compiled, and including
# them would make every cache directory its own universe.  CUDA_VISIBLE_DEVICES picks WHICH
# card, not what kind (device kind and count are in the key), so cards of one model share.
_ENV_EXCLUDE = ("JAX_COMPILATION_CACHE_DIR", "CUDA_VISIBLE_DEVICES", "JAX_COMPILATION_CACHE_MAX_SIZE")
_CONFIG_EXCLUDE = ("jax_compilation_cache_dir", "jax_compilation_cache_max_size")

ENV_DIR = "GRID_EXE_REUSE_DIR"
ENV_MAX_BYTES = "GRID_EXE_REUSE_MAX_BYTES"
ENV_PREFETCH = "GRID_EXE_REUSE_PREFETCH"
# PROVISIONAL (work order RU1, 2026-10-05): 512 MiB.  Measured on the relay RTX 4090 (jax 0.4.35),
# stored files of one start: ant SAC L=1 11.8 MB, L=8 13.2 MB, L=16 13.7 MB; work order K2's 24
# maze grid shapes 87.4 MB together.  One public benchmark (5 environments x L=1 and L=8) taken
# as five times ant's L=1 + L=8 = 125 MB; 2 x (125 + 87) MB = 424 MB, rounded up to a power of
# two.  Recalibrate from the store size read back after the first full public benchmark on GPU
# with reuse on (README, "Reusing compiled programs across starts").
MAX_BYTES = 512 * 1024 ** 2


def default_dir():
    """GRID_EXE_REUSE_DIR when set; otherwise next to the persistent compilation cache the boot
    module configured (or, before configure() has run, next to boot's per-user default)."""
    d = os.environ.get(ENV_DIR)
    if d:
        return d
    from .boot import default_local_cache
    c = os.environ.get("JAX_COMPILATION_CACHE_DIR") or default_local_cache()
    return c.rstrip("/\\") + "_executables"


def max_bytes_setting():
    """(cap in bytes or None for no cap, where it came from).  A value that is not an integer
    is refused rather than ignored: a cap that silently falls back is not a cap."""
    v = os.environ.get(ENV_MAX_BYTES)
    if v is None or not v.strip():
        return MAX_BYTES, "default"
    try:
        n = int(v.strip())
    except ValueError:
        raise ValueError("%s=%r is not an integer number of bytes (-1 = no cap)"
                         % (ENV_MAX_BYTES, v))
    return (None if n < 0 else n), ENV_MAX_BYTES


def prefetch_setting():
    """Whether stored executables named by the last run's hint are loaded in a background
    thread (work order SU1, (b)).  On unless GRID_EXE_REUSE_PREFETCH is 0/false/no/off."""
    v = os.environ.get(ENV_PREFETCH)
    if v is None or not v.strip():
        return True
    return v.strip().lower() not in ("0", "false", "no", "off")


def hint_id(*parts):
    """A name for the set of programs one configuration uses, for the prefetch hint.  Only a
    hint: a wrong one costs loads in the background that nothing claims, never a wrong program,
    because a prefetched executable is used only when the traced key asks for it."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=repr).encode()).hexdigest()


def hint_path(root, hint):
    """Where the hint named `hint` lives in the store directory `root`."""
    return os.path.join(root, HINTS, "%s.json" % hint)


# ======================================================================================
# (d) THE KEY WITHOUT TRACING (work order SU1).  ON BY DEFAULT since work order SU2 (whose
# pre-registered gate it passed): GRID_EXE_REUSE_FAST_KEY=0 turns it off,
# =check traces anyway and compares.  A traced key is a function of the program; this key is
# a function of what the program is BUILT FROM, so it is only as right as the list below is
# complete, and a missing item would load an old program and compute the wrong numbers without
# a word.  Hence: only the library's own families and environments (whose inputs the library
# knows), every input listed, any input that is not plain data makes the run ineligible, and a
# check mode that traces anyway and compares.  The safety argument and the tests are in work
# order SU1's report and tests/test_exe_reuse_fast_key.py.
#
# The key of one program = sha256 of
#   * the run's context (fast_context_parts): the same environment facts as the traced key
#     (jax, jaxlib, Python, platform and its version, device kind and count, XLA/JAX/TF/NVIDIA/
#     CUDA environment variables, the compile options jax would use, every jax.config value);
#     the environment variables (since work order SU2 ALL of them, see below; before, only the
#     library's GRID_* / VMAXRL_* settings, never the cache and store locations or the reuse
#     switches); sys.path; the sources: every .py file of this package (engine, families,
#     environments, this module), every file of brax (code and model assets), the .py files of
#     mujoco (mjx), flax, optax and chex, and the versions of these and of numpy and ml_dtypes;
#     the family (class, its state before build(), all plain data, and the module its
#     mathematics comes from); the environment (class, constructor values, the simulator
#     object's settings and every array and setting of its model); the lanes (seeds and
#     per-lane hyperparameters), every RunCfg field, and every hyperparameter given;
#   * the program's name in engine.run, the structure of its arguments, and every argument's
#     shape, dtype, weak type and sharding (Python scalars by value).  Donation, keep_unused and
#     static arguments are in engine.py's source.
# A fast key names a traced key through an alias file, <dir>/fast/<fast key>.json; the
# executable stays stored under its traced key.
#
# Work order SU2 made the two lists that a person had to keep complete mechanical:
#   * CODE: when an alias is written (the program was traced, so every module the trace
#     imported, lazily or not, is loaded), the alias also names a MANIFEST of every loaded
#     module's file (path and SHA-256; the standard library as the Python version and build
#     string; compiled extension modules included) and the file every loaded module name came
#     from, <dir>/fast/manifests/<sha>.json.  A program is loaded without tracing only if every
#     file of its manifest is unchanged on disk, every non-standard-library module loaded at
#     that moment is in it, and every module name it lists is found where it was: a loaded one
#     at its recorded file, one not loaded yet where the import system would find it now on the
#     current sys.path (so a same-named file put earlier on sys.path is seen before the trace
#     would import it; _manifest_check).  A module the import system does not find by name at
#     its own file (it was put in sys.modules by the code that loaded it, such as the Cython
#     3.1 shared utility module scipy loads as `_cyutility`) is compared with what the import
#     system found for that name when the manifest was written (on the jax 0.12 stack, comparing
#     with its file instead made every later check fail, so every program was traced).
#     File digests are cached by (path, size, mtime_ns,
#     ctime_ns, inode) in <dir>/fast/digests.json: a tool can put back a file's size and
#     mtime_ns, not its ctime.  The package list above stays as a cheap first filter.
#   * ENVIRONMENT VARIABLES: every variable is in the context except the short list
#     _FAST_ENV_SESSION (each with the reason it cannot change a trace) and the location and
#     switch settings of _FAST_ENV_EXCLUDE and _ENV_EXCLUDE.  sys.path is in it too (the current
#     directory written as <cwd>).
# A key that has too much in it only misses (the program is traced, a little slower); one that
# has too little loads the wrong program.  So: everything in, minus a list that is justified.
# ======================================================================================
ENV_FAST_KEY = "GRID_EXE_REUSE_FAST_KEY"
FAST = "fast"
_PKG = os.path.dirname(os.path.abspath(__file__))
_LIB_ALGOS = (("vmaxrl.algos", "SACAdapter"), ("vmaxrl.algos_ppo", "PPOAdapter"),
              ("vmaxrl.algos_ppo_cat", "PPOCatAdapter"), ("vmaxrl.algos_td3", "TD3Adapter"),
              ("vmaxrl.algos_dqn", "DQNAdapter"))
_LIB_ENVS = (("vmaxrl.envs", "BraxEnv"),)
# Where things are kept, and whether a mechanism is used: never what a program computes.
_FAST_ENV_EXCLUDE = ("GRID_CACHE_DIR", "GRID_CACHE_SEED", "GRID_CACHE_SEED_FROM", ENV_DIR,
                     ENV_MAX_BYTES, ENV_PREFETCH, ENV_FAST_KEY, "GRID_FPS_METRICS",
                     "GRID_BOOT_QUIET")
# Work order SU2: every other environment variable is in the fast key except these, which
# describe the login session or the shell that started the process.  None of them is read by
# the library, by jax while tracing, or by the import system, so none can change a program.
# Measured on the relay (2026-10-06): two login shells differed only in SSH_CLIENT,
# SSH_CONNECTION and XDG_SESSION_ID; a job started with `job start` adds PYTHONUNBUFFERED and
# changes SHLVL and _.  Anything not listed here (PATH included) is keyed: a variable that
# differs makes the program traced again, never a wrong program.
_FAST_ENV_SESSION = {
    "SSH_CLIENT": "the address and port the ssh login came from",
    "SSH_CONNECTION": "the addresses and ports of the ssh connection",
    "SSH_TTY": "the terminal device ssh allocated",
    "SSH_AUTH_SOCK": "the path of the ssh agent's socket",
    "XDG_SESSION_ID": "the login session's number",
    "TERM": "the terminal type, for programs that draw on a terminal",
    "TMUX": "the tmux server's socket and session, set inside tmux",
    "TMUX_PANE": "the tmux pane's number",
    "STY": "the screen session's name, set inside screen",
    "WINDOW": "the screen window's number",
    "SHLVL": "how deeply shells are nested",
    "_": "the path of the command the shell ran last",
    "PWD": "the shell's record of the current directory (Python asks the system; the current "
           "directory's effect on imports is in sys.path and in the manifest)",
    "OLDPWD": "the shell's previous directory",
    "PYTHONUNBUFFERED": "whether standard output and error are buffered",
    "PYTHONHASHSEED": "string hashing; tests/test_exe_reuse_fast_key.py traces under seeds 0, 1 "
                      "and random and finds every program's traced key the same",
}
_SOURCES = (("flax", "flax", (".py",)), ("optax", "optax", (".py",)),
            ("chex", "chex", (".py",)))
_VERSIONS = ("numpy", "ml_dtypes")
_DIGESTS = {}


def fast_key_setting():
    """on (default, work order SU2) | off | check, from GRID_EXE_REUSE_FAST_KEY.  Anything else is
    refused."""
    v = (os.environ.get(ENV_FAST_KEY) or "").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    if v in ("", "1", "on", "true", "yes"):
        return "on"
    if v == "check":
        return "check"
    raise ValueError("%s=%r: use 1 (on, the default), 0 (off) or check" % (ENV_FAST_KEY, v))


class _Ineligible(Exception):
    pass


def _tree_digest(root, suffixes):
    """sha256 over every file under root (relative path and bytes, in sorted order) whose name
    ends with one of suffixes (None: every file), skipping __pycache__ and .pyc.  Cached."""
    ck = (root, suffixes)
    if ck in _DIGESTS:
        return _DIGESTS[ck]
    h = hashlib.sha256()
    n = 0
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(files):
            if f.endswith(".pyc") or (suffixes is not None and not f.endswith(suffixes)):
                continue
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                b = fh.read()
            h.update(os.path.relpath(p, root).replace(os.sep, "/").encode("utf-8") + b"\x00")
            h.update(hashlib.sha256(b).digest())
            n += 1
    _DIGESTS[ck] = "%s:%d" % (h.hexdigest(), n)
    return _DIGESTS[ck]


def _dist_version(name):
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return "absent"


def _module_dir(name):
    import importlib
    try:
        m = importlib.import_module(name)
    except Exception:
        return None
    f = getattr(m, "__file__", None)
    return os.path.dirname(os.path.abspath(f)) if f else None


def _in_package(module_name):
    m = sys.modules.get(module_name)
    f = getattr(m, "__file__", None)
    return bool(f) and os.path.abspath(f).startswith(_PKG + os.sep)


def _sys_path():
    """sys.path as the import system will search it, the current directory written as <cwd>
    (python -m and -c put it first; a run's directory differs from run to run, and what is
    imported from it is in the manifest)."""
    cwd = os.getcwd()
    return ["<cwd>" if isinstance(p, str) and os.path.abspath(p or ".") == cwd else str(p)
            for p in sys.path]


# ---- (SU2) the manifest of loaded module files -----------------------------------------------
MANIFESTS = "manifests"
DIGEST_CACHE = "digests.json"
_FILE_DIGESTS = {}       # path -> [size, mtime_ns, ctime_ns, inode, sha256 hex]: this process's
#                          digest cache
DIGESTS_FORMAT = "vmaxrl-digests-v2"
MANIFEST_FORMAT = "vmaxrl-fast-manifest-v3"
_IS_STDLIB = {}
_STDLIB_ROOTS = None


def _python_id():
    """What stands for every standard-library file: the interpreter's version and build string,
    its bytecode tag, the platform and where its standard library is."""
    import sysconfig
    return "%s|%s|%s|%s" % (sys.version, sys.implementation.cache_tag, sys.platform,
                            os.path.realpath(sysconfig.get_paths().get("stdlib", "")))


def _is_stdlib(path):
    global _STDLIB_ROOTS
    v = _IS_STDLIB.get(path)
    if v is not None:
        return v
    if _STDLIB_ROOTS is None:
        import sysconfig
        p = sysconfig.get_paths()
        _STDLIB_ROOTS = tuple(sorted({os.path.realpath(p[k]) + os.sep
                                      for k in ("stdlib", "platstdlib") if p.get(k)}))
    real = os.path.realpath(path)
    v = False
    for r in _STDLIB_ROOTS:
        if real.startswith(r):
            parts = real[len(r):].split(os.sep)
            v = "site-packages" not in parts and "dist-packages" not in parts
            break
    _IS_STDLIB[path] = v
    return v


def _loaded_files():
    """{file: module name} for every loaded module that has a file outside the standard
    library (compiled extension modules included).  Read from each module's __dict__, so a
    module-level __getattr__ is never called."""
    out = {}
    for name, m in list(sys.modules.items()):
        try:
            f = vars(m).get("__file__") if m is not None else None
        except TypeError:
            continue
        if not isinstance(f, str) or not f:
            continue
        p = os.path.abspath(f)
        if p not in out and not _is_stdlib(p):
            out[p] = name
    return out


def _loaded_modules():
    """{module name: file} for every loaded module that has a file, the standard library
    included: the names the manifest re-finds before a load without tracing."""
    out = {}
    for name, m in list(sys.modules.items()):
        try:
            f = vars(m).get("__file__") if m is not None else None
        except TypeError:
            continue
        if isinstance(f, str) and f:
            out[name] = os.path.abspath(f)
    return out


def _find_now(name, memo):
    """(file the module `name` comes from now or None, its package search path or None), or
    None when the import system finds nothing.  A loaded module answers from itself; one not
    loaded is looked up the way an import would look it up (each finder of sys.meta_path, in
    its parent package's search path), without importing it or its parents.  A module found
    as built in or frozen has no file to be shadowed: it answers with the file "<no location>"."""
    if name in memo:
        return memo[name]
    memo[name] = None
    m = sys.modules.get(name)
    if m is not None:
        try:
            d = vars(m)
        except TypeError:
            return None
        f = d.get("__file__")
        sp = d.get("__path__")
        r = (os.path.abspath(f) if isinstance(f, str) and f else None,
             list(sp) if sp is not None else None)
        memo[name] = r
        return r
    r = _look_up(name, memo)
    memo[name] = r
    return r


def _path_finder():
    import importlib.machinery
    return importlib.machinery.PathFinder


def _look_up(name, memo):
    """What the import system finds for `name` by its name, whether or not it is loaded: the
    finders of sys.meta_path, in its parent package's search path (the parent as _find_now sees
    it).  (file or "<no location>", search path or None), or None; nothing is imported."""
    parent = name.rpartition(".")[0]
    path = None
    if parent:
        pr = _find_now(parent, memo)
        if pr is None or pr[1] is None:
            return None
        path = pr[1]
    for finder in list(sys.meta_path):
        get_spec = getattr(finder, "_get_spec", None) if finder is _path_finder() else None
        if get_spec is not None:
            # PathFinder.find_spec wraps a namespace package's portions in a _NamespacePath,
            # which reads the parent package from sys.modules (Python 3.12: KeyError when the
            # parent is not loaded, as for scipy._external before scipy is imported); its
            # _get_spec is the same search and gives the portions as a list.
            spec = get_spec(name, sys.path if path is None else path)
            if spec is not None and spec.loader is None:
                if spec.submodule_search_locations:
                    return ("<no location>", list(spec.submodule_search_locations))
                spec = None
            if spec is None:
                continue
        else:
            fs = getattr(finder, "find_spec", None)
            if fs is None:
                continue
            spec = fs(name, path)
            if spec is None:
                continue
        sub = spec.submodule_search_locations
        if spec.has_location and isinstance(spec.origin, str):
            f = os.path.abspath(spec.origin)
        else:
            f = "<no location>"
        return (f, list(sub) if sub is not None else None)
    return None


def _found_elsewhere(modules):
    """{module name: what the import system finds for it by name (a file, "<no location>",
    None for nothing, "<lookup failed: ...>")} for each loaded module of `modules` ({name:
    file}) whose name does not lead the import system to the file it was loaded from.  Such a
    module was put in sys.modules by the code that loaded it, not imported by its name: a
    Cython 3.1 shared utility module (scipy's `_cyutility`, loaded from scipy's directory under
    a top-level name), or an alias a package registers for one of its modules.  Written into
    the manifest, so a later check compares a module that is not loaded yet with what the
    import system found then, not with a file the import system never gave."""
    out = {}
    memo = {}
    for name in sorted(modules):
        try:
            r = _look_up(name, memo)
        except Exception as e:      # a finder that fails: no claim where it is
            out[name] = "<lookup failed: %s>" % type(e).__name__
            continue
        f = None if r is None else r[0]
        if f != modules[name]:
            out[name] = f
    return out


def _file_digest(path):
    """(sha256 hex of the file's bytes, bytes read): from the cache when the file's size,
    mtime_ns, ctime_ns and inode are those the cached digest was computed for (work order SU2;
    a rewrite that puts back the size and mtime_ns still moves the ctime), else read.  A
    module inside a zip archive stands for the archive's digest; a __file__ that names nothing
    on disk (\"<stdin>\", a frozen module) is recorded as \"no file\", and stays so."""
    target = path
    while not os.path.isfile(target):
        parent = os.path.dirname(target)
        if parent == target or os.path.isdir(parent):
            return "no file", 0
        target = parent
    st = os.stat(target)
    c = _FILE_DIGESTS.get(target)
    stamp = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    if c is not None and c[:4] == stamp:
        return c[4], 0
    h = hashlib.sha256()
    n = 0
    with open(target, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
    _FILE_DIGESTS[target] = stamp + [h.hexdigest()]
    return h.hexdigest(), n


def _plain(x, where):
    """x as JSON data, exactly (floats by repr), or _Ineligible."""
    import numpy as np
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return "float:" + repr(x)
    if isinstance(x, np.generic):
        return "%s:%r" % (x.dtype, x.item())
    if isinstance(x, (list, tuple)):
        return [type(x).__name__] + [_plain(v, where) for v in x]
    if isinstance(x, dict):
        return [["%r" % (k,), _plain(v, where)] for k, v in sorted(x.items(), key=lambda kv: repr(kv[0]))]
    import types
    if isinstance(x, types.ModuleType):
        return "module:" + x.__name__
    raise _Ineligible("%s holds a %s.%s, which is not plain data"
                      % (where, type(x).__module__, type(x).__qualname__))


def _model_digest(x, h, where, depth=0):
    """Every array (by value) and every setting of a simulator model, recursively.  A MuJoCo
    MjModel inside it is not read: it is what brax compiled from the model file (whose bytes are
    in the key) with the MuJoCo of the keyed version, and what the programs read of it is copied
    into the model's arrays, which are read here."""
    import dataclasses
    import enum
    import numpy as np
    if depth > 30:
        raise _Ineligible("%s is nested deeper than 30" % where)
    if hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, np.generic):
        a = np.ascontiguousarray(np.asarray(x))
        h.update(("a%s%s|" % (a.dtype, a.shape)).encode())
        h.update(hashlib.sha256(a.tobytes()).digest())
    elif isinstance(x, enum.Enum):
        h.update(("e%s.%s|" % (type(x).__qualname__, x.name)).encode())
    elif (type(x).__module__.startswith("mujoco") and isinstance(getattr(x, "name", None), str)
          and hasattr(x, "__int__")):
        # MuJoCo's own enumerations (mjtSolver and the like, set by brax's environments)
        h.update(("e%s.%s=%d|" % (type(x).__qualname__, x.name, int(x))).encode())
    elif x is None or isinstance(x, (bool, int, float, str, np.generic)):
        h.update(("v%r|" % (x,)).encode())
    elif isinstance(x, (bytes, bytearray)):
        h.update(("b%d|" % len(x)).encode())
        h.update(hashlib.sha256(bytes(x)).digest())
    elif isinstance(x, (list, tuple)):
        h.update(("l%s%d|" % (type(x).__name__, len(x))).encode())
        for i, v in enumerate(x):
            _model_digest(v, h, "%s[%d]" % (where, i), depth + 1)
    elif isinstance(x, dict):
        h.update(("d%d|" % len(x)).encode())
        for k in sorted(x, key=repr):
            h.update(("k%r|" % (k,)).encode())
            _model_digest(x[k], h, "%s[%r]" % (where, k), depth + 1)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        h.update(("c%s.%s|" % (type(x).__module__, type(x).__qualname__)).encode())
        for fld in dataclasses.fields(x):
            h.update(("f%s|" % fld.name).encode())
            _model_digest(getattr(x, fld.name), h, "%s.%s" % (where, fld.name), depth + 1)
    elif type(x).__name__ == "MjModel" and type(x).__module__.startswith("mujoco"):
        h.update(b"MjModel|")
    else:
        raise _Ineligible("%s is a %s.%s, which the key does not know how to read"
                          % (where, type(x).__module__, type(x).__qualname__))


def fast_context_parts(algo, env, lanes, cfg, hp, env_facts):
    """Everything a program of engine.run(algo, env, lanes, cfg, hp=hp) is built from, as JSON
    data, or _Ineligible.  Called before algo.build()."""
    a_id = (type(algo).__module__, type(algo).__qualname__)
    if a_id not in _LIB_ALGOS or not _in_package(a_id[0]):
        raise _Ineligible("the algorithm %s.%s is not one of the library's families" % a_id)
    e_id = (type(env).__module__, type(env).__qualname__)
    if e_id not in _LIB_ENVS or not _in_package(e_id[0]):
        raise _Ineligible("the environment %s.%s is not one of the library's environments" % e_id)
    algo_part = {"class": "%s.%s" % a_id, "state": _plain(vars(algo), "the algorithm object")}
    math = getattr(algo, "_math", None)
    if callable(math):
        m = math()
        if not _in_package(getattr(m, "__name__", "")):
            raise _Ineligible("the algorithm's mathematics comes from %r, outside the library"
                              % getattr(m, "__name__", m))
        algo_part["math"] = m.__name__
    inner = getattr(env, "_env", None)
    if inner is None or not type(inner).__module__.startswith("brax."):
        raise _Ineligible("the brax environment object is missing or not brax's")
    mh = hashlib.sha256()
    _model_digest(getattr(inner, "sys", None), mh, "the brax model")
    env_part = {"class": "%s.%s" % e_id,
                "state": _plain({k: v for k, v in vars(env).items() if k != "_env"},
                                "the environment adapter"),
                "simulator": "%s.%s" % (type(inner).__module__, type(inner).__qualname__),
                "simulator_state": _plain({k: v for k, v in vars(inner).items() if k != "sys"},
                                          "the brax environment"),
                "model": mh.hexdigest()}
    sources = {"vmaxrl": _tree_digest(_PKG, (".py",))}
    brax_dir, mj_dir = _module_dir("brax"), _module_dir("mujoco")
    sources["brax"] = [_dist_version("brax"), _tree_digest(brax_dir, None) if brax_dir else "absent"]
    import mujoco
    sources["mujoco"] = [_dist_version("mujoco"), _dist_version("mujoco-mjx"),
                         str(getattr(mujoco, "mj_versionString", lambda: "?")()),
                         _tree_digest(mj_dir, (".py",)) if mj_dir else "absent"]
    for name, mod, suffixes in _SOURCES:
        d = _module_dir(mod)
        sources[name] = [_dist_version(name), _tree_digest(d, suffixes) if d else "absent"]
    for name in _VERSIONS:
        sources[name] = _dist_version(name)
    excluded = set(_FAST_ENV_EXCLUDE) | set(_ENV_EXCLUDE) | set(_FAST_ENV_SESSION)
    settings = {k: v for k, v in sorted(os.environ.items()) if k not in excluded}
    facts, envv, co_hash, jcfg = env_facts
    return {"format": "vmaxrl-fast-context-v2",
            "environment_facts": [facts, envv, co_hash, jcfg], "settings": settings,
            "sys_path": _sys_path(), "sources": sources, "algo": algo_part, "env": env_part,
            "lanes": _plain(lanes.lanes(), "the lanes"),
            "cfg": _plain(dict(vars(cfg)), "the RunCfg"),
            "hp": _plain(dict(hp or {}), "the hyperparameters")}


def _h(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def _scrub(text, why, where):
    """Mask the derivative-rule callables, then refuse on any remaining live address."""
    for name in _INERT_CALLABLE_PARAMS:
        text = re.sub(r"(\b%s=)<[^\n]*? at 0x[0-9a-fA-F]+>" % name, r"\1<derivative rule>", text)
    if _ADDR.search(text) or _FN.search(text):
        m = _ADDR.search(text) or _FN.search(text)
        lo = max(0, m.start() - 80)
        why.append("live object in %s: ...%s..." % (where, text[lo:m.end()].replace("\n", " ")))
    return text


def _node_types(treedef):
    """Module-qualified names of the node types of a tree structure, in pre-order, leaving out
    the builtin containers (tuple, list, dict, None), whose printed form already names them
    exactly.  str(treedef) names a flax struct class or a namedtuple by its bare name only, so
    two classes of one name and one shape in two modules print the same structure (work order
    ER1); this list tells them apart.  Raises if the tree structure has no node_data/children."""
    out = []
    stack = [treedef]
    while stack:
        t = stack.pop()
        nd = t.node_data()
        if nd is not None and getattr(nd[0], "__module__", None) != "builtins":
            out.append("%s.%s" % (nd[0].__module__, getattr(nd[0], "__qualname__", nd[0].__name__)))
        stack.extend(reversed(t.children()))
    return out


def _same_tree(a, b):
    """The measure the key uses for a tree structure: the printed form and _node_types."""
    try:
        return str(a) == str(b) and _node_types(a) == _node_types(b)
    except Exception:
        return False


def _is_jaxpr(v):
    from jax.extend import core
    return isinstance(v, (core.Jaxpr, core.ClosedJaxpr))


def _walk(jaxpr, h, why, depth=0):
    """The whole program, structurally: for every (nested) jaxpr its constants by value, its
    inputs, and for every equation the primitive, which numbered variables or literal values it
    reads, the type of every variable it writes, its effects and EVERY parameter; then the
    outputs.  Variables are numbered in order of first appearance, so the result is the same
    in every process.  This carries what the pretty-printed jaxpr carries, including
    parameters a primitive's printer leaves out, without formatting it (printing the large
    environment programs cost seconds)."""
    from jax.extend import core
    # A closed jaxpr carries its constants by value.  Up to jax 0.4.x that is a ClosedJaxpr
    # whose .jaxpr is the open Jaxpr; from jax 0.10 ClosedJaxpr is Jaxpr itself, with
    # .consts and .jaxpr returning itself.  Either way: constants once, then the program.
    if isinstance(jaxpr, core.ClosedJaxpr) or hasattr(jaxpr, "consts"):
        _consts(jaxpr.consts, h, why)
        jaxpr = jaxpr.jaxpr
    ids = {}

    def vid(v):
        if isinstance(v, core.Literal):
            return "L%r:%r" % (v.val, v.aval)
        if isinstance(v, core.DropVar):
            return "_"
        n = ids.get(v)
        if n is None:
            n = ids[v] = len(ids)
        return "%d" % n

    def typed(v):
        return "%s:%r" % (vid(v), getattr(v, "aval", None))

    h.update(("J%d<%s;%s>|" % (depth, ",".join(typed(v) for v in jaxpr.constvars),
                              ",".join(typed(v) for v in jaxpr.invars))).encode())
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        h.update(("%s(%s)->(%s)|" % (name, ",".join(vid(v) for v in eqn.invars),
                                     ",".join(typed(v) for v in eqn.outvars))).encode())
        if eqn.effects:
            h.update(("eff=%s|" % sorted(repr(e) for e in eqn.effects)).encode())
        if "callback" in name:
            why.append("host callback primitive %r" % name)
        for k in sorted(eqn.params):
            v = eqn.params[k]
            subs = [v] if _is_jaxpr(v) else (
                [x for x in v if _is_jaxpr(x)] if isinstance(v, (tuple, list)) else [])
            if subs:
                for s in subs:
                    _walk(s, h, why, depth + 1)
                h.update(("%s=<jaxpr x%d>|" % (k, len(subs))).encode())
                continue
            if k in _INERT_CALLABLE_PARAMS:
                h.update(("%s=<derivative rule>|" % k).encode())
                continue
            if name == "custom_vmap_call" and k == "rule" and type(v).__name__ == "ClosedRule":
                # Work order SU1 (c): the batching rule of a custom_vmap function (ppo_cat's
                # _barrier) prints as a function address.  It is not part of the lowered
                # program: jax 0.4.35 lowers custom_vmap_call through custom_vmap_impl, which
                # deletes `rule` and runs `call` (module jax._src.custom_batching), and the
                # rule would act only under a vmap of this jaxpr, which lowering never applies.
                # So it is keyed by the stable name of the function it wraps, as the PRNG
                # implementation is keyed by its registered name; `call` is walked like any
                # nested jaxpr.
                f = getattr(v, "rule", None)
                h.update(("rule=ClosedRule:%s.%s|" % (getattr(f, "__module__", "?"),
                                                      getattr(f, "__qualname__", "?"))).encode())
                continue
            r = "%s=%r" % (k, v)
            if _ADDR.search(r) or _FN.search(r):
                # An object whose repr shows live functions but whose str is a stable name (the
                # PRNG implementation on random_wrap / random_seed is the case met here: its
                # repr lists its functions, its str is its registered tag, e.g. 'fry').  The
                # name is what the pretty-printer shows and what identifies it; any object
                # whose str is not address-free stays ineligible below.
                s = str(v)
                if not (_ADDR.search(s) or _FN.search(s)):
                    r = "%s=%s:%s" % (k, type(v).__name__, s)
            r = _scrub(r, why, "%s.%s" % (name, k))
            h.update((r + "|").encode())
    h.update(("out(%s)eff=%s|" % (",".join(vid(v) for v in jaxpr.outvars),
                                  sorted(repr(e) for e in jaxpr.effects))).encode())


def _consts(consts, h, why):
    import numpy as np
    for c in consts:
        try:
            a = np.ascontiguousarray(np.asarray(c))
            h.update(("const:%s:%s|" % (a.dtype, a.shape)).encode())
            h.update(hashlib.sha256(a.tobytes()).digest())
        except Exception as e:
            why.append("constant not readable as an array: %s (%r)" % (type(c).__name__, e))


def _jit_params(traced, jitted, args, why):
    """The jit lowering parameters of `traced` (shardings, layouts, donation, keep_unused,
    inline, compiler options, name, mesh), read through public jax: jax.make_jaxpr of the
    jitted function on the same arguments is one equation, the jit call, and its parameters
    are these, with the traced program itself under "jaxpr".  jax caches the trace, so this
    costs no second trace (relay CPU, jax 0.12.1: 0.4 ms after jitted.trace).  The returned
    dict has "jaxpr" removed; anything that cannot be read is a reason in `why`, so the
    program is compiled as usual and never keyed on a guess."""
    if jitted is None or args is None:
        why.append("jit lowering parameters not read: key_for was not given the jitted "
                   "function and its arguments")
        return {}
    import jax
    try:
        outer = jax.make_jaxpr(jitted)(*args)
    except Exception as e:
        why.append("jit lowering parameters not read: make_jaxpr failed: %s: %s"
                   % (type(e).__name__, e))
        return {}
    eqns = outer.jaxpr.eqns
    if len(eqns) != 1 or "jaxpr" not in eqns[0].params:
        why.append("jit lowering parameters not read: make_jaxpr gave %d equations (%s), "
                   "not one jit call" % (len(eqns), ",".join(e.primitive.name for e in eqns)))
        return {}
    kw = dict(eqns[0].params)
    inner = kw.pop("jaxpr")
    # The same call, so the same program; checked on its input and output types, since jax
    # may hand back an equal program that is not the same object (seen with custom_vmap).
    if (inner is not traced.jaxpr
            and (repr(getattr(inner, "in_avals", None))
                 != repr(getattr(traced.jaxpr, "in_avals", None))
                 or repr(getattr(inner, "out_avals", None))
                 != repr(getattr(traced.jaxpr, "out_avals", None)))):
        why.append("jit lowering parameters not read: make_jaxpr traced a program with other "
                   "input or output types than jitted.trace")
        return {}
    return kw


def _auto_layout():
    """jax's AutoLayout sentinel (unpickling target, see _pickle_jax_sentinels)."""
    from jax._src import layout
    return layout.AutoLayout


_PICKLE_FIXED = []


def _pickle_jax_sentinels():
    """Make the executables this store writes unpickle jax's AutoLayout as the one sentinel.

    jax (0.12.1) keeps the default array layout as one instance, AutoLayout, and compares
    avals by it with `is`.  It has no pickle reducer, so a serialized executable unpickles a
    new instance, and every array a loaded executable returns has an aval that is not equal
    to the same aval made in this process.  A later program that carries such an array
    through a scan then fails to lower ("carry input and carry output must have equal
    types ... the layouts do not match"; relay CPU: ppo then ppo_cat in one process with
    reuse on).  Registering a reducer that names the sentinel fixes both directions for
    files written from now on; files are keyed by the jax version, so no older file is read.
    A jax without the sentinel needs nothing."""
    if _PICKLE_FIXED:
        return
    import copyreg
    try:
        from jax._src import layout
        sentinel = layout.AutoLayout
    except Exception:
        _PICKLE_FIXED.append(False)
        return
    if not isinstance(sentinel, type):
        copyreg.pickle(type(sentinel), lambda obj: (_auto_layout, ()))
    _PICKLE_FIXED.append(True)


def _pgle_on():
    """Is profile-guided lowering on?  Its feedback changes the compiled program from run to
    run, so such a program is never keyed."""
    import jax
    return bool(jax.config.values.get("jax_enable_pgle", False))


def _environment_facts():
    import jax
    import jaxlib
    from jax._src import compiler
    d0 = jax.devices()[0]
    facts = {
        "format": MAGIC.decode("latin-1").strip(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "python": "%d.%d" % sys.version_info[:2],
        "platform": d0.platform,
        "platform_version": str(getattr(d0.client, "platform_version", "")),
        "device_kind": str(getattr(d0, "device_kind", "")),
        "device_count": jax.device_count(),
    }
    from .boot import autotune_key_fact
    at = autotune_key_fact()
    if at is not None:
        facts["autotune_store_digest"] = at
    env = {k: v for k, v in sorted(os.environ.items())
           if k.startswith(_ENV_PREFIXES) and k not in _ENV_EXCLUDE}
    try:
        co = compiler.get_compile_options(num_replicas=1, num_partitions=1)
        co_hash = hashlib.sha256(co.SerializeAsString()).hexdigest()
    except Exception as e:
        co_hash = "unavailable:%r" % (e,)
    cfg = {k: repr(v) for k, v in sorted(jax.config.values.items()) if k not in _CONFIG_EXCLUDE}
    return facts, env, co_hash, cfg


class Store(object):
    """One per run.  wrap() returns a callable that behaves like the jitted function it wraps.

    max_bytes: the cap on the directory's total size; None reads GRID_EXE_REUSE_MAX_BYTES
    (default MAX_BYTES), a negative number means no cap."""

    def __init__(self, root=None, max_bytes=None):
        self.root = os.path.abspath(root or default_dir())
        os.makedirs(self.root, exist_ok=True)
        if max_bytes is None:
            self.max_bytes, self.max_bytes_source = max_bytes_setting()
        else:
            self.max_bytes = None if int(max_bytes) < 0 else int(max_bytes)
            self.max_bytes_source = "argument"
        self._records = []
        self._facts = None
        # (b) loading in a background thread: key -> slot (threading.Event "done", and once
        # done: compiled, itree, status, reason, load_s), filled by _prefetch_run.
        self._pre = {}
        self._prefetch = {"enabled": prefetch_setting(), "hint": None, "keys": 0}
        self._hint_path = None
        self._used = []
        # (d) the key without tracing: on unless GRID_EXE_REUSE_FAST_KEY says off (or check), and
        # used only once engine.run has found the run eligible (set_fast_context).
        self._fast_mode = fast_key_setting()
        self._fast_static = None
        self._fast = {"mode": self._fast_mode, "eligible": False,
                      "reason": "engine.run has not set a context"}
        # (SU2) manifests: the last one written (its set of files, its name), the manifests
        # read, and each file's digest as found on disk by this run (checked once per run).
        self._man_last = None
        self._man_docs = {}
        self._man_now = {}
        self._digests_read = False
        self._digests_new = False

    def config(self):
        return {"enabled": True, "dir": self.root, "max_bytes": self.max_bytes,
                "max_bytes_source": self.max_bytes_source,
                "prefetch": dict(self._prefetch), "fast_key": dict(self._fast)}

    def records(self):
        # the GEMM autotune store (boot.py, GRID_AUTOTUNE=once) is counted here, at the end of
        # the run, so a run's own report says how many entries the store gained (work order AT1)
        from .boot import autotune_store_status
        return {"enabled": True, "dir": self.root, "max_bytes": self.max_bytes,
                "max_bytes_source": self.max_bytes_source,
                "prefetch": dict(self._prefetch), "fast_key": dict(self._fast),
                "programs": list(self._records), "autotune_store": autotune_store_status()}

    def _env(self):
        if self._facts is None:
            self._facts = _environment_facts()
        return self._facts

    def wrap(self, jitted, name):
        return _Reusing(self, jitted, name)

    # ---- (b) loading in a background thread -------------------------------------------------
    def prefetch(self, hint):
        """Start loading, in a background thread, the stored executables the last run of the
        same configuration used (its hint file), so that loading overlaps the rest of the
        startup (building the algorithm, initialising lanes, tracing) instead of following
        each program's tracing and keying (work order SU1, (b)).

        Nothing is decided by the hint: obtain() still traces and keys every program, and
        takes a prefetched executable only when the traced key names it and the stored input
        structure matches the traced one, which are the checks a load in the main thread
        makes; anything else is loaded again in the main thread or compiled.  The thread only
        reads files, checks them and deserialises (the version facts it compares against, and
        the runtime preparation of _prepare_runtime, are done here, in the calling thread,
        before it starts).  Off with GRID_EXE_REUSE_PREFETCH=0."""
        if not self._prefetch["enabled"]:
            return
        if hint is None:
            self._prefetch["hint"] = "unavailable"
            return
        self._hint_path = hint_path(self.root, hint)
        self._prefetch["hint"] = hint
        try:
            with open(self._hint_path, "rb") as f:
                keys = [k for k in json.loads(f.read().decode("utf-8")).get("keys", [])
                        if isinstance(k, str) and re.fullmatch(r"[0-9a-f]{64}", k)]
        except (OSError, ValueError):
            keys = []
        keys = [k for k in keys if os.path.exists(self._path(k))]
        self._prefetch["keys"] = len(keys)
        if not keys:
            return
        _prepare_runtime(self._env()[0].get("platform"))
        slots = [(k, {"done": threading.Event()}) for k in keys]
        self._pre.update(slots)
        threading.Thread(target=self._prefetch_run, args=(slots,), daemon=True,
                         name="exe_reuse_prefetch").start()

    def _prefetch_run(self, slots):
        for k, slot in slots:
            t0 = time.time()
            try:
                compiled, itree, status, reason = self._read(k)
            except BaseException as e:      # the thread must never take the run down
                compiled, itree, status, reason = None, None, "refused", "prefetch: %s: %s" % (
                    type(e).__name__, e)
            slot.update(compiled=compiled, itree=itree, status=status, reason=reason,
                        load_s=round(time.time() - t0, 4))
            slot["done"].set()

    def _claim(self, key, in_tree, rec):
        """A prefetched executable for this key, or None.  Waits for the thread if it has not
        reached this key yet; the wait is recorded."""
        slot = self._pre.pop(key, None)
        if slot is None:
            return None
        t0 = time.time()
        slot["done"].wait()
        rec["prefetch_wait_s"] = round(time.time() - t0, 4)
        if slot.get("compiled") is None:
            rec["prefetch_status"] = "%s: %s" % (slot.get("status"), slot.get("reason"))
            return None
        if not _same_tree(slot["itree"], in_tree):
            rec["prefetch_status"] = "refused: stored input structure differs"
            return None
        rec["prefetch_status"] = "used"
        rec["load_s"] = slot["load_s"]
        return slot["compiled"]

    def _note_used(self, key):
        """Keep the hint: the keys this run used, in order of first use, written after each new
        one (atomic replace), so that a run that stops early still leaves a useful hint."""
        if self._hint_path is None or key in self._used:
            return
        self._used.append(key)
        try:
            os.makedirs(os.path.dirname(self._hint_path), exist_ok=True)
            tmp = "%s.tmp.%d" % (self._hint_path, os.getpid())
            with open(tmp, "wb") as f:
                f.write(json.dumps({"keys": self._used}).encode("utf-8"))
            os.replace(tmp, self._hint_path)
        except OSError:
            pass

    # ---- (d) the key without tracing ------------------------------------------------------
    def set_fast_context(self, algo, env, lanes, cfg, hp):
        """Called by engine.run on entry, before the algorithm is built.  Decides whether this
        run may key its programs without tracing them, and if so computes the part of every
        fast key that is the same for all of its programs (fast_context_parts).  Ineligible
        runs (any family or environment that is not the library's own, or state that is not
        plain data) are keyed by tracing as always; the reason is recorded."""
        if self._fast_mode == "off":
            self._fast.update(reason="off (%s)" % ENV_FAST_KEY)
            return
        t0 = time.time()
        try:
            parts = fast_context_parts(algo, env, lanes, cfg, hp, self._env())
        except _Ineligible as e:
            self._fast.update(eligible=False, reason=str(e))
            return
        except Exception as e:          # never the reason a run fails: key by tracing instead
            self._fast.update(eligible=False, reason="error: %s: %s" % (type(e).__name__, e))
            return
        self._fast_static = hashlib.sha256(
            json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()
        self._fast.update(eligible=True, reason="", context=self._fast_static,
                          context_s=round(time.time() - t0, 4),
                          sources={k: v for k, v in parts["sources"].items()})

    def _fast_key(self, name, sig):
        if self._fast_static is None or sig is None:
            return None
        return _h("vmaxrl-fast-key-v1", self._fast_static, name, repr(sig))

    def _alias_path(self, fk):
        return os.path.join(self.root, FAST, fk + ".json")

    def _read_alias(self, fk):
        """(traced key, manifest name or None), or (None, None) when there is no usable alias."""
        try:
            with open(self._alias_path(fk), "rb") as f:
                doc = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            return None, None
        k, m = doc.get("key"), doc.get("manifest")
        if not (isinstance(k, str) and re.fullmatch(r"[0-9a-f]{64}", k)):
            return None, None
        return k, (m if isinstance(m, str) and re.fullmatch(r"[0-9a-f]{64}", m) else None)

    def _write_alias(self, fk, key, name, rec):
        man, why = self._manifest_write(rec)
        doc = {"key": key, "name": name, "manifest": man}
        if man is None:
            doc["manifest_reason"] = why
        try:
            os.makedirs(os.path.join(self.root, FAST), exist_ok=True)
            p = self._alias_path(fk)
            tmp = "%s.tmp.%d" % (p, os.getpid())
            with open(tmp, "wb") as f:
                f.write(json.dumps(doc).encode("utf-8"))
            os.replace(tmp, p)
        except OSError:
            pass

    # ---- (SU2) the manifest -----------------------------------------------------------------
    def _fast_add(self, k, v):
        self._fast[k] = round(self._fast.get(k, 0) + v, 4)

    def _digests_path(self):
        return os.path.join(self.root, FAST, DIGEST_CACHE)

    def _read_digests(self):
        """Merge the store's digest cache into this process's, once per run."""
        if self._digests_read:
            return
        self._digests_read = True
        try:
            with open(self._digests_path(), "rb") as f:
                doc = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(doc, dict) or doc.get("format") != DIGESTS_FORMAT:
            return                  # an older cache (no ctime, no inode): every file is read
        for p, c in (doc.get("files") or {}).items():
            if (p not in _FILE_DIGESTS and isinstance(c, list) and len(c) == 5
                    and isinstance(c[4], str)):
                _FILE_DIGESTS[p] = c

    def _save_digests(self):
        """Write the digest cache back (atomic replace; what another process wrote meanwhile is
        merged first, and a lost update only costs reading a file again)."""
        if not self._digests_new:
            return
        self._digests_new = False
        self._digests_read = False
        self._read_digests()
        try:
            os.makedirs(os.path.join(self.root, FAST), exist_ok=True)
            p = self._digests_path()
            tmp = "%s.tmp.%d" % (p, os.getpid())
            with open(tmp, "wb") as f:
                f.write(json.dumps({"format": DIGESTS_FORMAT, "files": _FILE_DIGESTS},
                                   sort_keys=True).encode("utf-8"))
            os.replace(tmp, p)
        except OSError:
            pass

    def _digest_now(self, path):
        """The file's digest as it is on disk now; read once per run."""
        d = self._man_now.get(path)
        if d is None:
            d, n = _file_digest(path)
            if n:
                self._digests_new = True
                self._fast_add("manifest_bytes_read", n)
            self._man_now[path] = d
        return d

    def _manifest_write(self, rec):
        """(manifest name, "") or (None, reason): the files of every module loaded now, the
        file each loaded module name came from, and what the import system finds by name for
        each one it does not find at that file (_found_elsewhere), written to
        <dir>/fast/manifests/<sha256 of the manifest>.json unless already there."""
        t0 = time.time()
        self._read_digests()
        files = _loaded_files()
        modules = _loaded_modules()
        sig = (frozenset(files), frozenset(modules.items()))
        if self._man_last is not None and self._man_last[0] == sig:
            rec["manifest"] = "written (%d files, as the last one)" % len(files)
            return self._man_last[1], ""
        entries = {}
        try:
            for p in sorted(files):
                entries[p] = self._digest_now(p)
        except OSError as e:
            why = "the module %s's file %s cannot be read (%s)" % (files.get(p), p, e)
            rec["manifest"] = "none: " + why
            return None, why
        t1 = time.time()
        elsewhere = _found_elsewhere(modules)
        self._fast_add("manifest_lookup_s", time.time() - t1)
        raw = json.dumps({"format": MANIFEST_FORMAT, "python": _python_id(),
                          "files": entries, "modules": modules, "elsewhere": elsewhere},
                         sort_keys=True).encode("utf-8")
        name = hashlib.sha256(raw).hexdigest()
        try:
            d = os.path.join(self.root, FAST, MANIFESTS)
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, name + ".json")
            if not os.path.exists(p):
                tmp = "%s.tmp.%d" % (p, os.getpid())
                with open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, p)
        except OSError as e:
            why = "the manifest could not be written (%s)" % (e,)
            rec["manifest"] = "none: " + why
            return None, why
        self._save_digests()
        self._man_last = (sig, name)
        self._man_docs[name] = (entries, modules, elsewhere)
        dt = time.time() - t0
        rec["manifest"] = "written (%d files)" % len(entries)
        rec["manifest_s"] = round(dt, 4)
        self._fast_add("manifest_write_s", dt)
        self._fast["manifest_files"] = len(entries)
        return name, ""

    def _manifest_check(self, name, rec):
        """"" when the program may be loaded without tracing, else the reason it may not:
        every file of the manifest must be unchanged on disk (its digest, from the cache when
        its size, mtime_ns, ctime_ns and inode are unchanged), every non-standard-library
        module loaded now must be in it (a module found somewhere else, a new sitecustomize or
        .pth import), and every module name it lists must come from the same file now: a loaded
        one from its __file__, one not loaded yet from where the import system finds it on the
        current sys.path (a same-named file put earlier on sys.path, which the trace would have
        imported instead).  A module the import system did not find by name at its file when
        the manifest was written (_found_elsewhere: put in sys.modules by the code that loaded
        it) must be found by name where it was found then; its file is checked like the others."""
        t0 = time.time()
        try:
            if name is None:
                return "the alias names no manifest"
            doc_now = self._man_docs.get(name)
            if doc_now is None:
                self._read_digests()
                try:
                    with open(os.path.join(self.root, FAST, MANIFESTS, name + ".json"), "rb") as f:
                        raw = f.read()
                except OSError:
                    return "manifest %s is missing" % name
                if hashlib.sha256(raw).hexdigest() != name:
                    return "manifest %s does not match its name" % name
                doc = json.loads(raw.decode("utf-8"))
                if doc.get("format") != MANIFEST_FORMAT:
                    return "manifest %s is of an older format" % name
                if doc.get("python") != _python_id():
                    return "the Python (version, build, standard library) differs"
                doc_now = (doc.get("files") or {}, doc.get("modules") or {},
                           doc.get("elsewhere") or {})
                self._man_docs[name] = doc_now
            entries, modules, elsewhere = doc_now
            for p in sorted(entries):
                try:
                    now = self._digest_now(p)
                except OSError:
                    return "file %s is gone or unreadable" % p
                if now != entries[p]:
                    return "file %s changed" % p
            for p, mod in sorted(_loaded_files().items()):
                if p not in entries:
                    return "the loaded module %s (%s) is not in it" % (mod, p)
            t1 = time.time()
            memo = {}
            try:
                for mod in sorted(modules):
                    try:
                        r = _find_now(mod, memo)
                    except Exception as e:      # a finder that fails: no claim where it is
                        return "module %s cannot be looked up (%s: %s)" % (
                            mod, type(e).__name__, e)
                    f = None if r is None else r[0]
                    if f == "<no location>" and mod not in sys.modules:
                        continue
                    want = modules[mod]
                    if mod in elsewhere and mod not in sys.modules:
                        want = elsewhere[mod]
                    if f != want:
                        return "module %s would come from %s, not %s" % (
                            mod, f or "nowhere", want or "nowhere")
            finally:
                dr = time.time() - t1
                rec["manifest_refind_s"] = round(dr, 4)
                self._fast_add("manifest_refind_s", dr)
                self._fast["manifest_modules"] = len(modules)
            return ""
        except ValueError as e:
            return "manifest %s unreadable (%s)" % (name, e)
        finally:
            dt = time.time() - t0
            rec["manifest_check_s"] = round(dt, 4)
            self._fast_add("manifest_check_s", dt)
            self._save_digests()

    def _load_untraced(self, key, args, rec):
        """The executable an alias names, loaded with no trace.  Its stored input structure
        must equal this call's ((args), {}), the structure jax.jit traces with; the compiled
        executable then checks every argument's shape and type itself when it is called."""
        import jax
        in_tree = jax.tree_util.tree_structure((tuple(args), {}))
        t1 = time.time()
        compiled = self._claim(key, in_tree, rec)
        if compiled is None:
            compiled, status, reason = self._load(key, in_tree)
            if compiled is None:
                rec["fast"] = "alias unusable (%s: %s); traced instead" % (status, reason)
                return None
            rec["load_s"] = round(time.time() - t1, 4)
        rec.update(status="hit", key=key, fast="hit_without_trace")
        self._mark_used(key)
        self._note_used(key)
        return compiled

    def _fast_note(self, fk, alias, key, name, rec, stale=""):
        """After a traced program was obtained: write its alias, or compare it with the one
        found.  A difference means the fast key missed something that changes the program;
        the traced key wins and replaces the alias, and the run's records say so.  A
        difference whose manifest no longer held (a module's file changed, a module came from
        elsewhere) was caught by the manifest and is counted apart (work order SU2): the
        program was traced, not loaded, so that difference never reached a run."""
        if fk is None:
            return

        def add(s):
            rec["fast"] = rec.get("fast", "") + ("; " if rec.get("fast") else "") + s
        if alias is None:
            self._write_alias(fk, key, name, rec)
            add("alias_written")
        elif alias == key:
            if stale:
                self._write_alias(fk, key, name, rec)
                add("agrees; manifest renewed")
            else:
                add("agrees")
        elif stale:
            add("alias replaced: alias %s, traced %s (caught by the manifest: %s)"
                % (alias, key, stale))
            self._fast["caught_by_manifest"] = self._fast.get("caught_by_manifest", 0) + 1
            self._write_alias(fk, key, name, rec)
        else:
            rec["fast"] = "MISMATCH: alias %s, traced %s" % (alias, key)
            self._fast["mismatches"] = self._fast.get("mismatches", 0) + 1
            self._write_alias(fk, key, name, rec)

    # ---- the key --------------------------------------------------------------------------
    def key_for(self, traced, args_flat, jitted=None, args=None):
        """(key hex, list of reasons it cannot be exact).  Pure function of the traced program
        and the environment; nothing in it varies between two processes of the same run.

        jitted, args: the jax.jit function and the call's arguments that `traced` came from
        (traced = jitted.trace(*args)).  They are what the jit lowering parameters are read
        from (_jit_params); without them those parameters are unread and the program is not
        reused."""
        why = []
        h = hashlib.sha256()
        facts, env, co_hash, cfg = self._env()
        h.update(json.dumps(facts, sort_keys=True).encode())
        h.update(json.dumps(env, sort_keys=True).encode())
        h.update(co_hash.encode())
        h.update(json.dumps(cfg, sort_keys=True).encode())
        cj = traced.jaxpr
        _walk(cj, h, why)
        kw = _jit_params(traced, jitted, args, why)
        if _pgle_on():
            why.append("profile-guided lowering is on")
        h.update(_scrub(repr(sorted(kw.items())), why, "jit lowering parameters").encode())
        h.update(repr(traced.in_avals).encode())
        h.update(str(traced.in_tree).encode())
        # Work order ER1: the node types by module, for the input and the output structure.
        # Added only when a tree has a non-builtin node, so a key whose trees are builtin
        # containers only is the same as before.
        try:
            out_tree = getattr(traced, "out_tree", None) or getattr(traced, "_out_tree", None)
            for side, t in (("in", traced.in_tree), ("out", out_tree)):
                types = _node_types(t)
                if types:
                    h.update(json.dumps([side + " tree node types", types]).encode())
        except Exception as e:
            why.append("tree node types unreadable: %s: %s" % (type(e).__name__, e))
        h.update(repr(traced.out_info).encode())
        h.update(repr([getattr(x, "weak_type", None) for x in args_flat]).encode())
        h.update(repr([str(getattr(x, "sharding", None)) for x in args_flat]).encode())
        h.update(repr(traced.donate_argnums).encode())
        return h.hexdigest(), why

    # ---- files ----------------------------------------------------------------------------
    def _path(self, key):
        return os.path.join(self.root, key + SUFFIX)

    def _load(self, key, in_tree):
        """(compiled or None, status, reason)."""
        compiled, _itree, status, reason = self._read(key, in_tree)
        return compiled, status, reason

    def _read(self, key, in_tree=None):
        """(compiled or None, stored input structure, status, reason).  With in_tree, a stored
        input structure that differs (_same_tree: printed form and node types by module) is
        refused before deserialising; without it (the prefetch thread, which has not traced
        anything) the caller compares it the same way."""
        p = self._path(key)
        if not os.path.exists(p):
            return None, None, "miss", "no stored executable"
        from jax.experimental import serialize_executable as se
        try:
            with open(p, "rb") as f:
                raw = f.read()
            if not raw.startswith(MAGIC):
                return None, None, "refused", "bad magic"
            nl = raw.index(b"\n", len(MAGIC))
            head = json.loads(raw[len(MAGIC):nl].decode("utf-8"))
            payload = raw[nl + 1:]
            facts = self._env()[0]
            if head.get("key") != key:
                return None, None, "refused", "key in file does not match its name"
            for k in ("jax", "jaxlib", "platform", "platform_version", "device_kind"):
                if head.get("facts", {}).get(k) != facts.get(k):
                    return None, None, "refused", "%s differs: stored %r, running %r" % (
                        k, head.get("facts", {}).get(k), facts.get(k))
            if hashlib.sha256(payload).hexdigest() != head.get("sha256"):
                return None, None, "refused", "checksum mismatch (file damaged or altered)"
            _pickle_jax_sentinels()
            ser, itree, otree = pickle.loads(payload)
            if in_tree is not None and not _same_tree(itree, in_tree):
                return None, None, "refused", "stored input structure differs"
            _prepare_runtime(facts.get("platform"))
            return se.deserialize_and_load(ser, itree, otree), itree, "hit", ""
        except Exception as e:
            return None, None, "refused", "unreadable: %s: %s" % (type(e).__name__, e)

    def _save(self, key, compiled, name):
        from jax.experimental import serialize_executable as se
        _pickle_jax_sentinels()
        ser, itree, otree = se.serialize(compiled)
        payload = pickle.dumps((ser, itree, otree), protocol=4)
        head = {"key": key, "name": name, "sha256": hashlib.sha256(payload).hexdigest(),
                "facts": self._env()[0], "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        p = self._path(key)
        tmp = "%s.tmp.%d" % (p, os.getpid())
        with open(tmp, "wb") as f:
            f.write(MAGIC + json.dumps(head, sort_keys=True).encode("utf-8") + b"\n" + payload)
        os.replace(tmp, p)
        return len(payload)

    def _mark_used(self, key):
        """A hit makes its file the most recently used (its modification time); best effort."""
        try:
            os.utime(self._path(key), None)
        except OSError:
            pass

    def _enforce_cap(self, keep):
        """Remove the least recently used files until the directory fits under max_bytes.
        Counted: stored files and temporary files of stores in progress (a crashed store leaves
        one behind).  Never removed: `keep`, the file the caller has just stored.  A file
        another process removed first, or one Windows will not delete while it is open, is
        skipped.  Returns what was removed."""
        if self.max_bytes is None:
            return []
        entries = []
        for name in os.listdir(self.root):
            if not (name.endswith(SUFFIX) or (SUFFIX + ".tmp.") in name):
                continue
            p = os.path.join(self.root, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            entries.append((st.st_mtime, name, st.st_size, p))
        total = sum(e[2] for e in entries)
        removed = []
        for _mtime, name, size, p in sorted(entries):
            if total <= self.max_bytes:
                break
            if os.path.normcase(p) == os.path.normcase(keep):
                continue
            try:
                os.remove(p)
            except OSError:
                continue
            total -= size
            removed.append({"file": name, "bytes": size})
        return removed

    # ---- one program ----------------------------------------------------------------------
    def obtain(self, jitted, args, args_flat, name, sig=None):
        """Trace, key, then load or compile-and-store.  Returns a callable for these args.

        With the key without tracing on (work order SU1 (d); the default since work order SU2,
        GRID_EXE_REUSE_FAST_KEY=0 turns it off) and engine.run found the run eligible, see set_fast_context): if an alias for this
        program's fast key exists and its manifest still holds (work order SU2, see
        _manifest_check), the executable it names is loaded WITHOUT tracing; else the program
        is traced and keyed as always and the alias (and its manifest) is written.  With
        =check, the program is always traced, and the alias is compared with the traced key."""
        rec = {"name": name}
        if not callable(getattr(jitted, "trace", None)):
            # Not a jax.jit function (a wrapper someone put around jax.jit, for instance): it
            # cannot be traced here, so it runs as given.  Reuse on by default must never be
            # the reason a run fails.
            rec.update(status="not_reused",
                       reason="not a jax.jit function (no .trace): %s" % type(jitted).__name__)
            self._records.append(rec)
            return jitted
        fk = self._fast_key(name, sig)
        alias = None
        stale = ""
        if fk is not None:
            rec["fast_key"] = fk
            alias, man = self._read_alias(fk)
            if alias is not None:
                stale = self._manifest_check(man, rec)
                rec["manifest_check"] = ("stale: " + stale) if stale else "holds"
            if self._fast_mode == "on" and alias is not None and not stale:
                compiled = self._load_untraced(alias, args, rec)
                if compiled is not None:
                    self._records.append(rec)
                    return compiled
        t0 = time.time()
        traced = jitted.trace(*args)
        rec["trace_s"] = round(time.time() - t0, 4)
        key, why = self.key_for(traced, args_flat, jitted, args)
        rec["key"] = key
        rec["key_s"] = round(time.time() - t0 - rec["trace_s"], 4)
        if why:
            rec.update(status="not_reused", reason="; ".join(why)[:2000])
            self._records.append(rec)
            return jitted
        t1 = time.time()
        compiled = self._claim(key, traced.in_tree, rec)
        if compiled is not None:
            rec["status"] = "hit"
            self._mark_used(key)
            self._note_used(key)
            self._fast_note(fk, alias, key, name, rec, stale)
            self._records.append(rec)
            return compiled
        compiled, status, reason = self._load(key, traced.in_tree)
        if compiled is not None:
            rec.update(status="hit", load_s=round(time.time() - t1, 4))
            self._mark_used(key)
            self._note_used(key)
            self._fast_note(fk, alias, key, name, rec, stale)
            self._records.append(rec)
            return compiled
        rec["load_status"] = status
        if reason:
            rec["load_reason"] = reason
        t2 = time.time()
        lowered = traced.lower()
        rec["lower_s"] = round(time.time() - t2, 4)
        t3 = time.time()
        compiled, rec["compile_path"] = _fresh_compile(lowered)
        rec["compile_s"] = round(time.time() - t3, 4)
        try:
            rec["stored_bytes"] = self._save(key, compiled, name)
            back, st, why_bad = self._load(key, traced.in_tree)
            if back is None:
                # Never leave a file that the next start would have to refuse.  ("miss": another
                # process removed it in between, nothing to remove.)
                if st != "miss":
                    os.remove(self._path(key))
                rec["status"] = "compiled_store_unusable"
                rec["store_reason"] = "%s: %s" % (st, why_bad)
            else:
                rec["status"] = "compiled_and_stored"
                rec["evicted"] = self._enforce_cap(keep=self._path(key))
                self._note_used(key)
                self._fast_note(fk, alias, key, name, rec, stale)
        except Exception as e:
            rec["status"] = "compiled_store_failed"
            rec["store_reason"] = "%s: %s" % (type(e).__name__, e)
        self._records.append(rec)
        return compiled


def _prepare_runtime(platform):
    """What lowering would have set up before a program runs, done for a program that is loaded
    instead of lowered (work order SU1).

    jaxlib 0.4.34 on CPU registers the LAPACK custom-call targets when jaxlib.lapack is imported,
    but fills their function pointers only in _lapack.initialize(), which jax calls while
    LOWERING a LAPACK operation (jaxlib.lapack.prepare_lapack_call and the *_hlo builders).  An
    executable loaded from the store that calls LAPACK (mjx's solver: Cholesky, triangular
    solves), in a process that has lowered no LAPACK operation, calls through null pointers.
    Measured on the relay CPU (ant, mjx, store hot): a segmentation fault (exit 139) every time,
    and a normal run once initialize() had been called first.  It stayed hidden on main because
    brax's observation_size ran a reset op by op, which lowered LAPACK operations, before any
    program was loaded; (a) removed that reset.  initialize() is idempotent.  Other platforms:
    nothing (their solver libraries are set up by the kernels themselves)."""
    if platform != "cpu":
        return
    from jaxlib import lapack
    lapack._lapack.initialize()


def _fresh_compile(lowered):
    """Compile with jax's persistent compilation cache bypassed, for this one compile.

    Measured on jaxlib 0.4.34 (CPU): an executable that jax took out of its persistent cache
    serialises into bytes that cannot be loaded again ("Failed to find compiled symbol for
    kernel ..."), even in the same process, while a freshly compiled one round-trips.  A store
    miss is therefore compiled for real.  The program and the compiler are the same, so the
    executable is the one the cache would have returned; the cost is one full compile of
    this program, once per key.  jax decides "cache in use" once per process and keeps it in
    a module global; it is switched off around this call and restored.  If that global is
    not where jax 0.4.35 keeps it, the ordinary compile is used and the round-trip check
    after storing decides whether the file is kept."""
    try:
        from jax._src import compilation_cache as cc
        import jax
        cc.is_cache_used(jax.devices()[0].client)
        if not hasattr(cc, "_cache_used"):
            raise AttributeError("_cache_used")
    except Exception:
        return lowered.compile(), "ordinary"
    saved = cc._cache_used
    cc._cache_used = False
    try:
        return lowered.compile(), "persistent_cache_bypassed"
    finally:
        cc._cache_used = saved


class _Reusing(object):
    """Stands in for a jitted function at a TOP-LEVEL call site (never inside a trace)."""

    def __init__(self, store, jitted, name):
        self._store = store
        self._j = jitted
        self._name = name
        self._by_sig = {}

    def __call__(self, *args, **kwargs):
        import jax
        from jax import core
        if kwargs:
            return self._j(*args, **kwargs)
        leaves, tree = jax.tree_util.tree_flatten(args)
        if any(isinstance(x, core.Tracer) for x in leaves):
            return self._j(*args)
        sig = (tree, tuple((getattr(x, "shape", None), getattr(x, "dtype", None),
                            getattr(x, "weak_type", None), getattr(x, "sharding", None))
                           if hasattr(x, "shape") else ("py", repr(x)) for x in leaves))
        fn = self._by_sig.get(sig)
        if fn is None:
            fn = self._by_sig[sig] = self._store.obtain(self._j, args, leaves, self._name, sig)
        return fn(*args)


def from_option(opt):
    """None/False -> None (off).  True -> a Store in the default directory (default_dir()).
    A string -> a Store in that directory.  engine.run passes True unless told otherwise."""
    if not opt:
        return None
    return Store(None if opt is True else str(opt))
