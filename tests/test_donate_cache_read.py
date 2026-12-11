"""Donated programs READ BACK from a store give the same bits as compiled ones (work order DC1).

THE CASE.  On CPU (jax 0.4.35 / jaxlib 0.4.34) an executable that jax loaded from its persistent
compilation cache, or with serialize_executable, puts a donated input that is a view of numpy
memory into its output; numpy frees that memory and the next allocation overwrites the values
(work order DC1's record holds the reproduction with jax alone).
A freshly compiled executable copies such an input instead, so a test that only ever compiles
fresh cannot see it.  session.Grid with donate=True hit it (its slots, made with jnp.asarray
from numpy): the second segment read from the cache returned time_limit 0 instead of 250; and
after Grid.load(), whose leaves were all made that way, the process crashed.

WHAT THIS TEST DOES.  It makes the read-back condition on purpose and compares, bit for bit,
everything the donating programs produce with a run that compiles everything fresh and has no
cache at all.  Every child process starts the way the product does: boot.configure() before jax
is imported, which turns jax's persistent cache on with a minimum compile time of 0 (this file
sets that minimum, and the minimum entry size, to 0 explicitly, so a value in the caller's
environment cannot keep a program out of the cache).  Modes, one new process each, sharing one
new temporary cache directory or store:

    ref     no persistent cache (JAX_ENABLE_COMPILATION_CACHE=0), executable reuse off
    write   the empty cache directory: every program compiled here and written there (a
            program met again later in the same process, such as the fork scenario's segment
            after the segments scenario, is already read back from disk)
    read    the same directory: every program read from it
    single  a second, empty cache directory, in ONE process: every scenario twice; the second
            builds new objects (new engine closures, a second Grid) that miss jax's in-memory
            cache and read from disk what the first just wrote.  The second run is compared.
    store   cache off; engine.run's executable reuse on, in an empty store (stores everything)
    load    cache off; the same store: every engine.run program loaded from it

Scenarios: engine.run for every family this package ships (ppo, ppo_cat, sac, td3, dqn), the
analytic environments of test_engine_drives_every_family, 2 lanes, 8 environments (sac's replay
pool cut from 500,000 to 4,096 rows, a size change made in every mode alike, so that hashing
the pool after each of its ~1,260 inserts stays cheap): every
output of every top-level program at every call (the donating ones are called on every
iteration or every update, so at least three times each); session.Grid with ppo_cat on the
5x5 maze pool, donate=True, 4 lanes: every leaf of the state after each of 3 segments; the
same with per_update_metrics=4 (the other donated program), and fork + 2 donated segments of
the children + one of the source; and (grid:restore) one donated segment, save(), load() into
the same grid, then 3 donated segments of the restored state.  grid:restore runs in a child
process of its own in each mode: before the fix, load() made every leaf a view of numpy memory
and the read-back segments ended the process with a segmentation fault (exit 139, -11 to
Python) or a glibc abort on the corrupted heap (-6, "corrupted double-linked list"); any
non-zero exit of that child is a finding of this scenario, and the others still run.  Grid has
no executable reuse, so store/load run engine.run only.

Also required, so that the comparison is not vacuous: at least one program donates in every
scenario; in `write` each donating program left an entry in the cache directory; in `read`
and in the second half of `single` jax logged a persistent-cache hit for every donating
program; in `load` the store reports a hit for every donating engine.run program it stored
(a program the store declines, exe_reuse.py WHAT IS NOT REUSED, is compiled the ordinary way
in both runs, and at least one donating program per family must be loaded).

After every call, before the outputs are hashed, the child allocates and fills numpy arrays of
each output leaf's size (churn()): memory freed while an output still points at it is then
handed out again, so the fault shows whatever else the process happens to allocate.  Without
that step the first version of this test passed the segments of the code before the fix in
`read` (0 differ) and caught only the fork, where fork's own numpy copies reused the memory.

    python tests/test_donate_cache_read.py [--lanes L] [--segments S]   the same check at
                                                                        another Grid size
EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = ("ppo", "ppo_cat", "sac", "td3", "dqn")

CHILD = r"""
import hashlib, json, logging, os, sys
tests, mode, out_path, cache, store, lanes, segments, parts = sys.argv[1:9]
lanes, segments, parts = int(lanes), int(segments), parts.split(",")
os.environ["GRID_CACHE_DIR"] = cache
os.environ["GRID_CACHE_SEED"] = "0"
os.environ["GRID_BOOT_QUIET"] = "1"
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
if mode in ("ref", "store", "load"):
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "0"
else:
    os.environ.pop("JAX_ENABLE_COMPILATION_CACHE", None)
from vmaxrl import boot
boot.configure()
import numpy as np
import jax
sys.path.insert(0, tests)
from vmaxrl import algos_sac
algos_sac.BUFFER_SIZE = 4096        # size only, the same in every mode (see the docstring)

hits = []


class _Hits(logging.Handler):
    def emit(self, rec):
        m = rec.getMessage()
        if "cache hit for '" in m:
            hits.append(m.split("'")[1])


for _n in ("jax._src.compiler", "jax._src.compilation_cache"):
    logging.getLogger(_n).setLevel(logging.DEBUG)
    logging.getLogger(_n).addHandler(_Hits())
    logging.getLogger(_n).propagate = False


def digest(x):
    if hasattr(x, "dtype") and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = jax.random.key_data(x)
    a = np.ascontiguousarray(np.asarray(x))
    return hashlib.sha256(("%s%s|" % (a.dtype, a.shape)).encode() + a.tobytes()).hexdigest()[:16]


def leaves(tree):
    return {jax.tree_util.keystr(p): digest(x)
            for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def churn(tree):
    # Allocate and fill numpy arrays of every leaf's size, kept alive until the caller drops
    # them: memory released while an array still points at it is handed out again here, which
    # is what makes the fault show whatever else the process happens to allocate.
    keep = []
    for x in jax.tree.leaves(tree):
        if hasattr(x, "dtype") and not jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            keep += [np.full(x.shape, 7, np.dtype(x.dtype)) for _ in range(2)]
    return keep


def donated_leaves(f, args):
    # Traced.donate_argnums is a flat index over the input leaves (jax 0.4.35, jax.stages.Traced)
    return list(f.trace(*args).donate_argnums)


# ---- engine.run, every family --------------------------------------------------------
def engine_family(fam):
    import test_engine_drives_every_family as G
    from vmaxrl import engine, exe_reuse
    from vmaxrl.api import LaneSpec, RunCfg
    from vmaxrl.sinks import LocalDirSink
    import tempfile
    calls, donating, names, statuses, count = {}, {}, {}, [], {}

    class Recorder(object):
        def __init__(self, inner):
            self.inner = inner

        def wrap(self, f, name):
            g = f if self.inner is None else self.inner.wrap(f, name)

            def call(*a):
                if name not in donating:
                    donating[name] = donated_leaves(f, a)
                    names[name] = "jit_" + f.__name__
                out = g(*a)
                junk = churn(out)
                k = "%s#%d" % (name, count.get(name, 0))
                count[name] = count.get(name, 0) + 1
                calls[k] = leaves(out)
                del junk
                return out
            return call

        def config(self):
            return self.inner.config() if self.inner is not None else {"enabled": False}

        def records(self):
            return self.inner.records() if self.inner is not None else {"enabled": False}

    real = exe_reuse.from_option
    made = []
    exe_reuse.from_option = lambda opt: made.append(Recorder(real(opt))) or made[-1]
    try:
        algo = G._make(fam)
        hp = G._hp_for(algo)
        env = G._ToyDiscreteEnv() if getattr(algo, "action_kind", "continuous") == "discrete" else G._ToyEnv()
        obs_spec, act_spec, _, _ = env.specs()
        algo.build(obs_spec, act_spec, hp)
        total = max(G.MIN_STEPS, int(algo.learning_starts(hp)) + G.UPDATE_ITERS * G.ENVS)
        cfg = RunCfg(total_steps=total, n_envs_per_lane=G.ENVS, utd=0.25, eval_every=0,
                     eval_episodes=2, ckpt_policy="none", log_every_iters=10 ** 9, allow_cpu=True)
        engine.run(algo, env, LaneSpec(seeds=list(range(G.LANES))), cfg,
                   LocalDirSink(tempfile.mkdtemp(prefix="dc1_engine_", dir=os.path.dirname(out_path)),
                                engine_ver="dc1"), hp=hp,
                   exe_reuse=(store if mode in ("store", "load") else False))
        recs = made[-1].records()
        statuses = {p["name"]: p["status"] for p in recs.get("programs", [])} if recs.get("enabled") else {}
    finally:
        exe_reuse.from_option = real
    don = sorted(n for n, d in donating.items() if d)
    return {"calls": calls, "donating": don, "jit_names": {n: names[n] for n in don},
            "donated_leaves": {n: len(donating[n]) for n in don},
            "calls_per_donating": {n: count.get(n, 0) for n in don},
            "store_status": {n: statuses.get(n) for n in don}}


# ---- session.Grid -----------------------------------------------------------------------
def grid_scenario(kind):
    import test_session as TS
    from vmaxrl.algos_ppo_cat import PPOCatAdapter
    from vmaxrl.session import Child, Grid, Keep
    T = TS.T
    seeds = [i // 2 for i in range(lanes)]
    g = Grid(PPOCatAdapter(), TS.env(), n_lanes=lanes, n_envs=4, hp=dict(TS.HP), donate=True,
             per_update_metrics=4 if kind == "metrics" else 0)
    snaps = {}
    gs = g.init(seeds)
    if kind in ("segments", "metrics"):
        for s in range(segments):
            gs, snap = g.run_segment(gs, 2 * T)
            junk = churn(gs.core)
            snaps["seg%d" % (s + 1)] = leaves(gs.core)
            del junk
            if snap.metrics_per_update is not None:
                snaps["seg%d|per_update" % (s + 1)] = leaves(snap.metrics_per_update)
    else:
        gs, _ = g.run_segment(gs, 2 * T)
        plan = [Keep() if i % 2 == 0 else Child(src=i - 1, stream=1, slots=(
            dict(time_limit=7) if i % 4 == 3 else None)) for i in range(lanes)]
        kids, _ = g.fork(gs, plan)
        for s in range(max(2, segments - 1)):
            kids, _ = g.run_segment(kids, 2 * T)
            junk = churn(kids.core)
            snaps["kids_seg%d" % (s + 1)] = leaves(kids.core)
            del junk
        src, _ = g.run_segment(gs, 2 * T)
        junk = churn(src.core)
        snaps["source"] = leaves(src.core)
        del junk
    name = "jit_" + g._seg.__name__
    return {"snaps": snaps, "donating": [name], "jit_names": {"segment": name},
            "calls_per_donating": {name: len([k for k in snaps if "|" not in k])}}


def restore_scenario():
    # one donated segment, save, load into the same grid, then `segments` donated segments
    import test_session as TS
    from vmaxrl.algos_ppo_cat import PPOCatAdapter
    from vmaxrl.session import Grid
    T = TS.T
    g = Grid(PPOCatAdapter(), TS.env(), n_lanes=lanes, n_envs=4, hp=dict(TS.HP), donate=True)
    gs, _ = g.run_segment(g.init([i // 2 for i in range(lanes)]), 2 * T)
    gs = g.load(g.save(gs), gs)
    snaps = {"loaded": leaves(gs.core)}
    for s in range(segments):
        gs, _ = g.run_segment(gs, 2 * T)
        junk = churn(gs.core)
        snaps["after_load_seg%d" % (s + 1)] = leaves(gs.core)
        del junk
    name = "jit_" + g._seg.__name__
    return {"snaps": snaps, "donating": [name], "jit_names": {"segment": name},
            "calls_per_donating": {name: 1 + segments}}


out = {"receipts": {"backend": jax.default_backend(), "jax": jax.__version__,
                    "cache_dir": str(jax.config.jax_compilation_cache_dir),
                    "cache_enabled": bool(jax.config.jax_enable_compilation_cache),
                    "min_compile_s": float(jax.config.jax_persistent_cache_min_compile_time_secs),
                    "min_entry_bytes": int(jax.config.jax_persistent_cache_min_entry_size_bytes)},
       "scenarios": {}}
todo = ([("engine:" + f, lambda f=f: engine_family(f)) for f in parts
         if f not in ("grid", "restore")]
        + ([("grid:" + k, lambda k=k: grid_scenario(k)) for k in ("segments", "metrics", "fork")]
           if "grid" in parts and mode not in ("store", "load") else [])
        + ([("grid:restore", restore_scenario)]
           if "restore" in parts and mode not in ("store", "load") else []))
for key, fn in todo:
    rounds = 2 if mode == "single" else 1
    for r in range(rounds):
        h0 = len(hits)
        res = fn()
        res["hits"] = sorted(set(hits[h0:]))
    out["scenarios"][key] = res
out["cache_files"] = sorted(os.listdir(cache)) if os.path.isdir(cache) else []
with open(out_path, "w") as fh:
    json.dump(out, fh, sort_keys=True)
print("DC1 child %s done: %d scenarios" % (mode, len(out["scenarios"])))
"""


def _child(work, mode, cache, store, lanes, segments, parts, tag="", crash_ok=False):
    """One child process.  -> its JSON.  With crash_ok, a child that exits non-zero returns
    {"crash": "<exit code and stderr tail>"} instead of failing here, so the other modes still
    run and the crash becomes a finding (a segmentation fault exits -11 to Python, 139 in a
    shell; a glibc abort on a corrupted heap -6)."""
    out = os.path.join(work, "%s%s.json" % (mode, tag))
    p = subprocess.run([sys.executable, "-c", CHILD, HERE, mode, out, cache, store, str(lanes),
                        str(segments), ",".join(parts)],
                       capture_output=True, text=True, timeout=3600)
    if p.returncode != 0:
        msg = "child %s%s exited %d: %s" % (mode, tag, p.returncode, p.stderr[-1500:])
        if crash_ok:
            return {"crash": msg}
        raise AssertionError(msg)
    with open(out) as fh:
        return json.load(fh)


def _differ(a, b):
    """Keys whose digests differ, as 'outer|leaf', first 12."""
    bad = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            bad += ["%s|%s" % (k, j) for j in sorted(set(x) | set(y)) if x.get(j) != y.get(j)]
        elif x != y:
            bad.append(k)
    return bad


def run_matrix(lanes=4, segments=3, families=FAMILIES):
    """Every mode in its own process; returns (runs, findings).  findings is a list of strings,
    empty when every read-back run equals the no-cache run and every receipt is present."""
    work = tempfile.mkdtemp(prefix="dc1_donate_cache_")
    try:
        cache, cache1, store = (os.path.join(work, d) for d in ("cache", "cache_single", "store"))
        for d in (cache, cache1, store):
            os.makedirs(d)
        parts = list(families) + ["grid"]
        modes = (("ref", os.path.join(work, "cache_ref")), ("write", cache), ("read", cache),
                 ("single", cache1), ("store", os.path.join(work, "cache_off")),
                 ("load", os.path.join(work, "cache_off")))
        runs = {}
        for mode, c in modes:
            runs[mode] = _child(work, mode, c, store, lanes, segments, parts)
            runs[mode]["crashes"] = []
            if mode in ("store", "load"):
                continue
            # Grid.load() in a process of its own: before the fix it crashed (segmentation fault
            # or heap-corruption abort), which must cost this scenario only
            r = _child(work, mode, c, store, lanes, segments, ["restore"], "_restore", True)
            if "crash" in r:
                runs[mode]["crashes"].append("grid:restore %s: %s" % (mode, r["crash"]))
            else:
                runs[mode]["scenarios"].update(r["scenarios"])
                runs[mode]["cache_files"] = r["cache_files"]
        return runs, judge(runs)
    finally:
        shutil.rmtree(work, True)


def judge(runs):
    find = []
    for mode in runs:
        find += runs[mode].get("crashes", [])
    ref = runs["ref"]
    if "grid:restore" not in ref["scenarios"] and not ref.get("crashes"):
        find.append("grid:restore: missing from the no-cache run")
    if ref["receipts"]["cache_enabled"]:
        find.append("ref: the persistent cache was on")
    for mode in ("write", "read", "single"):
        r = runs[mode]["receipts"]
        if not r["cache_enabled"] or r["min_compile_s"] != 0.0 or r["min_entry_bytes"] != 0:
            find.append("%s: cache receipts %r" % (mode, r))
    for key, want in sorted(ref["scenarios"].items()):
        if not want["donating"]:
            find.append("%s: no program donates; the comparison would be vacuous" % key)
        for n, c in want.get("calls_per_donating", {}).items():
            if c < 3:
                find.append("%s: %s ran %d times, fewer than 3" % (key, n, c))
        for mode in ("write", "read", "single", "store", "load"):
            got = runs[mode]["scenarios"].get(key)
            if got is None:
                if not (key.startswith("grid:") and mode in ("store", "load")):
                    find.append("%s %s: scenario missing" % (key, mode))
                continue
            bad = _differ(want.get("calls", want.get("snaps")), got.get("calls", got.get("snaps")))
            if bad:
                find.append("%s %s vs ref: %d outputs differ, first: %s" % (key, mode, len(bad), bad[:12]))
            jit = sorted(got["jit_names"].values())
            if mode in ("read", "single"):
                missing = [n for n in jit if n not in got["hits"]]
                if missing:
                    find.append("%s %s: no persistent-cache hit for %s" % (key, mode, missing))
            if mode == "write":
                files = runs["write"]["cache_files"]
                missing = [n for n in jit if not any(f.startswith(n + "-") for f in files)]
                if missing:
                    find.append("%s write: no cache entry for %s" % (key, missing))
            if mode == "load":
                # a program the store itself declines (exe_reuse.py, WHAT IS NOT REUSED) is
                # compiled the ordinary way in both runs; every other one must be loaded
                kept = runs["store"]["scenarios"][key].get("store_status", {})
                miss = {n: s for n, s in got.get("store_status", {}).items()
                        if s != "hit" and kept.get(n) != "not_reused"}
                if miss:
                    find.append("%s load: not loaded from the store: %s" % (key, miss))
                if not any(s == "hit" for s in got.get("store_status", {}).values()):
                    find.append("%s load: no donating program was loaded from the store" % key)
    return find


def summary(runs):
    lines = []
    for key, s in sorted(runs["ref"]["scenarios"].items()):
        n = len(s.get("calls", s.get("snaps")))
        load = runs["load"]["scenarios"].get(key, {}).get("store_status")
        lines.append("[DC1 %s] donating %s, %d compared outputs; differ vs ref: %s%s"
                     % (key, s["donating"], n, ", ".join(
                         "%s %d" % (m, len(_differ(s.get("calls", s.get("snaps")),
                                                   runs[m]["scenarios"][key].get("calls", runs[m]["scenarios"][key].get("snaps")))))
                         for m in ("write", "read", "single", "store", "load")
                         if key in runs[m]["scenarios"]),
                        "; store at load: %s" % load if load else ""))
    for mode in runs:
        for c in runs[mode].get("crashes", []):
            lines.append("[DC1 CRASH] %s" % c.splitlines()[0][:300])
    return lines


class TestDonatedProgramsReadBack(unittest.TestCase):

    def test_read_back_equals_compiled_fresh(self):
        runs, find = run_matrix()
        r = runs["read"]["receipts"]
        print("\n[DC1] backend %s jax %s, read-back cache min compile %.1f s, min entry %d bytes"
              % (r["backend"], r["jax"], r["min_compile_s"], r["min_entry_bytes"]))
        for ln in summary(runs):
            print(ln)
        self.assertEqual(find, [], "\n".join(find))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--segments", type=int, default=3)
    a = ap.parse_args()
    runs, find = run_matrix(a.lanes, a.segments)
    r = runs["read"]["receipts"]
    print("[DC1] backend %s jax %s, lanes %d, segments %d" % (r["backend"], r["jax"], a.lanes, a.segments))
    for ln in summary(runs):
        print(ln)
    print("FINDINGS (%d):" % len(find))
    for f in find:
        print("  " + f)
    print("VERDICT: %s" % ("PASS" if not find else "FAIL"))
    sys.exit(0 if not find else 1)
