"""SAC: the library's own copy of the mathematics is the reference's, to the bit.

WHAT THIS PINS.  On 2026-10-05 SAC's mathematics moved into the package (algos_sac.py): the
SAC path of the private reference implementation bench_algos.py, with its operation order
unchanged.  The published SAC numbers were measured on the reference's program, so they
carry over only if the library's copy is the SAME program.  Three checks say so:

  (1) BIT IDENTITY (needs GRID_BENCH_DIR).  The two sides are computed in two independent
      child processes, the library side with GRID_BENCH_DIR removed from its environment
      (i.e. exactly a public install), and compared in this process: init_state at seeds 0
      and 7, every leaf; 32 consecutive updates on one fixed replay pool, every returned
      metric and the full state after them; the five action modes; the traced
      explore_scale lane axis; a static hyperparameter override.  Maximum difference must
      be EXACTLY 0.0.
  (2) PUBLIC INSTALL (always runs).  With no GRID_BENCH_DIR, sac registers, builds and runs
      a few engine iterations on an analytic environment, and the process never even
      ATTEMPTS to import bench_algos.
  (3) SAME PROGRAM (needs GRID_BENCH_DIR).  The pre-compilation program text (StableHLO,
      debug info off) of update and of every action function, and of every jitted function
      one whole engine run builds (L=2, analytic environment), is compared character for
      character; the outputs of every one of those jitted calls are compared bit for bit.
      On the reference side the adapter's math module (vmaxrl.algos._SAC) is rebound to
      bench_algos, so the adapter and engine code are literally the same on both sides.
  (4) GATE S-a (needs GRID_BENCH_DIR).  The library's first update against the reference's
      first update through the adapter, same input, threshold 1e-6: the gate as defined on
      2026-10-05 (CONTRACT.md section 9).  (1) already holds sac to exactly 0.0, which is
      the stricter special case.

FLOAT32, AT "highest" (work order BD1, 2026-10-10).  sac's default compute_dtype is "bfloat16"
since BD1; the reference is float32.  Every library-side make_algo, adapter build and engine run
above therefore sets compute_dtype "float32" explicitly (FP32 in the child code; the reference
side sets nothing, its make_algo has no such argument), and off CPU both sides run at
matrix-product precision "highest" (CONTRACT.md section 9.0).  The public-install check (2)
still runs sac's default.

Set VMAXRL_SAC_EVIDENCE_DIR to keep the two sides' result files, the program texts and any
diff; otherwise they live in a temporary directory that is removed.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py, which prints what it actually ran.
"""
import difflib
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

BENCH_DIR = os.environ.get("GRID_BENCH_DIR") or ""
HAVE_REF = bool(BENCH_DIR) and os.path.isfile(os.path.join(BENCH_DIR, "bench_algos.py"))
# The tag [NEEDS private-ref] marks a skip that the private repository's verification battery
# fails on when it runs with the slow layer and the private reference installed.
WHY_NO_REF = ("[NEEDS private-ref] GRID_BENCH_DIR is not set or holds no bench_algos.py: the "
              "private reference is not reachable on this box, so there is nothing to compare "
              "against")

# ======================================================================================
# Child-process code.  Kept as source text so each side runs in a FRESH interpreter: no
# module, config or cache state can leak from one side into the other.
# ======================================================================================
_COMMON = r'''
import hashlib, os, pickle, sys
side, outdir = sys.argv[1], sys.argv[2]
PRIVATE = ("bench_algos", "train_bench")
tried = []
class _Spy:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in PRIVATE:
            tried.append(name)
        return None
sys.meta_path.insert(0, _Spy())
import numpy as np
import jax, jax.numpy as jnp
# Gate S off CPU compares at matrix-product precision "highest" (CONTRACT.md section 9.0);
# on a CPU nothing changes.
if jax.default_backend() != "cpu":
    jax.config.update("jax_default_matmul_precision", "highest")
from vmaxrl import algos
# Work order BD1: sac's default compute_dtype is "bfloat16"; the comparison with the
# reference is made in float32, set explicitly on the library side.  The reference's
# make_algo has no such argument, and its adapter passes the hp only when it is set.
FP32 = {} if side == "ref" else {"compute_dtype": "float32"}
if side == "ref":
    sys.path.insert(0, os.environ["GRID_BENCH_DIR"])
    import bench_algos as M
    algos._SAC = M
else:
    assert "GRID_BENCH_DIR" not in os.environ
    M = algos._sac_math()
res = {}
def put(prefix, tree):
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        res[prefix + jax.tree_util.keystr(path)] = np.asarray(leaf)
'''

_VALUES = _COMMON + r'''
from vmaxrl.api import (Spec, MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET, MODE_EVAL_MEAN,
                        MODE_EVAL_STOCH)
OBS, ACT = 3, 2
spec = M.make_algo("sac", OBS, ACT, **FP32)
for seed in (0, 7):
    put("init_state(%d)" % seed, spec["init_state"](seed))

# one fixed replay pool, inserted through the module's own insert_buffer
r = np.random.RandomState(1234)
N = 4096
buf = M.make_buffer(OBS, ACT)
buf = M.insert_buffer(buf,
                      jnp.asarray(r.uniform(-1, 1, (N, OBS)), jnp.float32),
                      jnp.asarray(r.uniform(-1, 1, (N, ACT)), jnp.float32),
                      jnp.asarray(r.normal(0, 1, (N,)), jnp.float32),
                      jnp.asarray(r.uniform(-1, 1, (N, OBS)), jnp.float32),
                      jnp.asarray((r.rand(N) < 0.05).astype(np.float32)))
put("pool", buf)

st = spec["init_state"](0)._replace(buffer=buf)
upd = jax.jit(spec["update"])
for k in range(32):
    st, info = upd(st)
    put("update[%02d].info" % k, info)
put("after32", st._replace(buffer=None))

# a static hyperparameter override goes through the same factory
spec2 = M.make_algo("sac", OBS, ACT, target_entropy=-0.5, **FP32)
st2 = spec2["init_state"](3)._replace(buffer=buf)
upd2 = jax.jit(spec2["update"])
for k in range(4):
    st2, info2 = upd2(st2)
    put("target_entropy=-0.5.update[%d].info" % k, info2)
put("target_entropy=-0.5.after4", st2._replace(buffer=None))
put("header", np.asarray([ord(c) for c in "|".join(spec["header"]())]))

# the five action modes, through the ADAPTER, before and after training
a0 = algos.SACAdapter()
a0.build(Spec((OBS,)), Spec((ACT,)), dict(FP32))
s0 = a0.init(jax.random.PRNGKey(0), Spec((OBS,)), Spec((ACT,)), {})
put("adapter.init(PRNGKey(0))", s0)
trained = s0._replace(actor_params=st.actor_params)
obs = jnp.asarray(r.uniform(-1, 1, (16, OBS)), jnp.float32)
for name, state in (("init", s0), ("trained", trained)):
    for mode in (MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH):
        put("act[%s][%s]" % (name, mode), a0.act(state, obs, jax.random.PRNGKey(5), mode, {}))
# the adapter's update path (pool split out of the state)
pool1 = buf
s_upd, m_upd = jax.jit(a0.update)(trained._replace(critic_params=st.critic_params,
                                                   target_critic_params=st.target_critic_params),
                                  pool1, {})
put("adapter.update", (s_upd, m_upd))

# the traced explore_scale lane axis (3 lanes, vmapped, traced per-lane values)
a1 = algos.SACAdapter()
a1.build(Spec((OBS,)), Spec((ACT,)), dict(FP32, _axes=("explore_scale",)))
lanes = [a1.init(jax.random.PRNGKey(s), Spec((OBS,)), Spec((ACT,)), {}) for s in (0, 1, 2)]
stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *lanes)
scales = jnp.asarray([0.5, 1.0, 1.7], jnp.float32)
keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(3))
fn = jax.jit(jax.vmap(lambda s, sc, k: a1.act(s, obs, k, MODE_EXPLORE, {"explore_scale": sc})))
put("act_traced_explore_scale", fn(stacked, scales, keys))

res["__meta__.tried_private_imports"] = np.asarray(len(tried))
loaded = sorted(n for n in sys.modules if n.split(".")[0] in PRIVATE)
res["__meta__.private_modules_loaded"] = np.asarray(len(loaded))
with open(os.path.join(outdir, side + "_values.pkl"), "wb") as f:
    pickle.dump(res, f)
print("OK", side, len(res), "tried=%s loaded=%s" % (tried, loaded))
'''

_PROGRAMS = _COMMON + r'''
# Every jax.jit created from here on is wrapped: on the first call per input signature it
# records the pre-compilation program text (StableHLO, debug info OFF), and on every call it
# records a sha256 of all outputs.  Calls made while tracing (tracer arguments) are passed
# straight through: they are part of an enclosing program, whose text already contains them.
_real_jit = jax.jit
records = []          # [name, {signature: text}, [output sha256 per call]]

def _sig(args, kwargs):
    leaves = jax.tree_util.tree_leaves((args, kwargs))
    return repr([(getattr(x, "shape", None), str(getattr(x, "dtype", type(x).__name__)))
                 if hasattr(x, "shape") else repr(x) for x in leaves])

def _digest(tree):
    h = hashlib.sha256()
    for x in jax.tree_util.tree_leaves(tree):
        a = np.asarray(x)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

def _asm(lowered):
    return lowered.compiler_ir("stablehlo").operation.get_asm(enable_debug_info=False)

class _Rec:
    def __init__(self, fun, kw):
        self._f = _real_jit(fun, **kw)
        self._rec = [getattr(fun, "__name__", repr(fun)), {}, []]
        records.append(self._rec)
    def __call__(self, *args, **kwargs):
        leaves = jax.tree_util.tree_leaves((args, kwargs))
        if any(isinstance(x, jax.core.Tracer) for x in leaves):
            return self._f(*args, **kwargs)
        s = _sig(args, kwargs)
        if s not in self._rec[1]:
            self._rec[1][s] = _asm(self._f.lower(*args, **kwargs))
        out = self._f(*args, **kwargs)
        self._rec[2].append(_digest(out))
        return out
    def lower(self, *a, **k):
        return self._f.lower(*a, **k)

def _jit(fun=None, **kw):
    if fun is None:
        return lambda f: _Rec(f, kw)
    return _Rec(fun, kw)
jax.jit = _jit

from vmaxrl import engine
from vmaxrl.api import (Spec, LaneSpec, RunCfg, MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET,
                        MODE_EVAL_MEAN, MODE_EVAL_STOCH)
from vmaxrl.sinks import LocalDirSink

# ---- (a) the algorithm's own programs, lowered directly -----------------------------
OBS, ACT = 3, 2
spec = M.make_algo("sac", OBS, ACT, **FP32)
st = spec["init_state"](0)
direct = {}
direct["update"] = _asm(_real_jit(spec["update"]).lower(st))
obs = jnp.zeros((16, OBS), jnp.float32)
k = jax.random.PRNGKey(1)
direct["sample_action"] = _asm(spec["sample_action"].lower(st.actor_params, obs, k))
direct["sample_action_noise"] = _asm(spec["sample_action_noise"].lower(
    st.actor_params, obs, jnp.ones((16, ACT), jnp.float32)))
direct["det_action"] = _asm(spec["det_action"].lower(st.actor_params, obs))
direct["mean_action"] = _asm(spec["mean_action"].lower(st.actor_params, obs, k))
a0 = algos.SACAdapter()
a0.build(Spec((OBS,)), Spec((ACT,)), dict(FP32))
s0 = a0.init(jax.random.PRNGKey(0), Spec((OBS,)), Spec((ACT,)), {})
for mode in (MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH):
    direct["adapter.act[%s]" % mode] = _asm(
        _real_jit(lambda s, o, kk: a0.act(s, o, kk, mode, {})).lower(s0, obs, k))
pool = jax.tree.map(lambda x: x[0], a0.make_pool(Spec((OBS,)), Spec((ACT,)), {}, 1))
direct["adapter.update"] = _asm(_real_jit(a0.update).lower(s0, pool, {}))
a1 = algos.SACAdapter()
a1.build(Spec((OBS,)), Spec((ACT,)), dict(FP32, _axes=("explore_scale",)))
direct["adapter.act[explore, traced explore_scale]"] = _asm(_real_jit(
    lambda s, o, kk, sc: a1.act(s, o, kk, MODE_EXPLORE, {"explore_scale": sc})).lower(
        s0, obs, k, jnp.float32(1.3)))

# ---- (b) one whole engine run, L=2, analytic environment ----------------------------
class _ToyEnv:
    name = "toy_analytic"
    backing = "device"
    truncation_semantics = "termination_only"
    def specs(self):
        return (Spec((OBS,)), Spec((ACT,), low=-1.0, high=1.0), 16, (-1.0, 1.0))
    def reset(self, rng):
        s = jax.random.uniform(rng, (OBS,), minval=-1.0, maxval=1.0)
        return s, s
    def step(self, state, action):
        a = jnp.zeros((OBS,)).at[:ACT].set(jnp.asarray(action, jnp.float32)[:ACT])
        nxt = jnp.tanh(0.9 * state + 0.1 * a)
        return nxt, nxt, -jnp.sum(nxt * nxt), jnp.zeros((), jnp.float32), {}
    def describe(self):
        return "toy_analytic"
    def per_env_rss_bytes(self):
        return None

class _Sink(LocalDirSink):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.out = []
    def lane_log(self, lane, step, metrics):
        keep = {k: v for k, v in metrics.items() if k not in ("fps_perlane", "wall_s", "_line")}
        self.out.append(("log", int(lane), int(step), keep))
        super().lane_log(lane, step, metrics)
    def lane_ckpt(self, lane, tag, state):
        self.out.append(("ckpt", int(lane), tag, _digest({k: v for k, v in state.items()
                                                         if not isinstance(v, str)})))
        super().lane_ckpt(lane, tag, state)

ENVS = 128
algo = algos.SACAdapter()
import tempfile, shutil
root = tempfile.mkdtemp(prefix="sac_programs_")
sink = _Sink(os.path.join(root, "run"), engine_ver="sac-bit-identity")
cfg = RunCfg(total_steps=80 * ENVS + 3 * ENVS, n_envs_per_lane=ENVS, utd=0.25,
             eval_every=81 * ENVS, eval_episodes=2, ckpt_policy="final",
             log_every_iters=1, allow_cpu=True)
# L = 2: one seed x two values of the traced explore_scale axis
lanes = LaneSpec(seeds=[0], traced_hp_grid={"explore_scale": [1.0, 1.3]})
try:
    engine.run(algo, _ToyEnv(), lanes, cfg, sink, hp=dict(FP32), log_name="engine.log")
finally:
    shutil.rmtree(root, ignore_errors=True)
with open(os.path.join(outdir, side + "_programs.pkl"), "wb") as f:
    pickle.dump(dict(direct=direct, engine=records, sink=sink.out,
                     tried=tried,
                     loaded=sorted(n for n in sys.modules if n.split(".")[0] in PRIVATE)), f)
print("OK", side, "direct=%d engine_jits=%d sink_rows=%d" % (len(direct), len(records),
                                                              len(sink.out)))
'''

_PUBLIC = _COMMON.replace('side, outdir = sys.argv[1], sys.argv[2]', 'side, outdir = "lib", None') + r'''
from vmaxrl import engine, registry
from vmaxrl.api import Spec, LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink
reg = registry.load_builtins()
assert "sac" in reg["algos"], ("sac not registered", reg.get("unavailable"))
algo = registry.get_algo("sac")
OBS, ACT, ENVS = 3, 2, 128
class _ToyEnv:
    name = "toy_analytic"
    backing = "device"
    truncation_semantics = "termination_only"
    def specs(self):
        return (Spec((OBS,)), Spec((ACT,), low=-1.0, high=1.0), 16, (-1.0, 1.0))
    def reset(self, rng):
        s = jax.random.uniform(rng, (OBS,), minval=-1.0, maxval=1.0)
        return s, s
    def step(self, state, action):
        a = jnp.zeros((OBS,)).at[:ACT].set(jnp.asarray(action, jnp.float32)[:ACT])
        nxt = jnp.tanh(0.9 * state + 0.1 * a)
        return nxt, nxt, -jnp.sum(nxt * nxt), jnp.zeros((), jnp.float32), {}
    def describe(self):
        return "toy_analytic"
    def per_env_rss_bytes(self):
        return None
class _Sink(LocalDirSink):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.updates = 0
    def lane_log(self, lane, step, metrics):
        if "c_loss" in metrics:
            self.updates += 1
        super().lane_log(lane, step, metrics)
import tempfile, shutil
root = tempfile.mkdtemp(prefix="sac_public_")
try:
    sink = _Sink(os.path.join(root, "run"), engine_ver="sac-public")
    cfg = RunCfg(total_steps=80 * ENVS + 3 * ENVS, n_envs_per_lane=ENVS, utd=0.25,
                 eval_every=0, ckpt_policy="final", log_every_iters=1, allow_cpu=True)
    engine.run(algo, _ToyEnv(), LaneSpec(seeds=[0, 1]), cfg, sink, hp={},
               log_name="engine.log")
finally:
    shutil.rmtree(root, ignore_errors=True)
loaded = sorted(n for n in sys.modules if n.split(".")[0] in PRIVATE)
print("RESULT registered=%s updates_logged=%d; bench_algos: tried=%s loaded=%s; "
      "other private modules tried=%s"
      % ("sac" in reg["algos"], sink.updates,
         [t for t in tried if t.split(".")[0] == "bench_algos"],
         [n for n in loaded if n.split(".")[0] == "bench_algos"],
         [t for t in tried if t.split(".")[0] != "bench_algos"]))
'''

# GATE S-a (driver's ruling, 2026-10-05): the library's FIRST update against the reference's
# first update, given the same input.  The input is built once per side from fixed numbers
# (init_state at seed 0 and one fixed replay pool), so both sides start from the same bits;
# the update goes through the ADAPTER, the path the engine actually calls.
_FIRST_UPDATE = _COMMON + r'''
from vmaxrl.api import Spec
OBS, ACT = 3, 2
spec = M.make_algo("sac", OBS, ACT, **FP32)
r = np.random.RandomState(4321)
N = 4096
buf = M.make_buffer(OBS, ACT)
buf = M.insert_buffer(buf,
                      jnp.asarray(r.uniform(-1, 1, (N, OBS)), jnp.float32),
                      jnp.asarray(r.uniform(-1, 1, (N, ACT)), jnp.float32),
                      jnp.asarray(r.normal(0, 1, (N,)), jnp.float32),
                      jnp.asarray(r.uniform(-1, 1, (N, OBS)), jnp.float32),
                      jnp.asarray((r.rand(N) < 0.05).astype(np.float32)))
a = algos.SACAdapter()
a.build(Spec((OBS,)), Spec((ACT,)), dict(FP32))
s0 = a.init(jax.random.PRNGKey(0), Spec((OBS,)), Spec((ACT,)), {})
put("before", s0)
s1, m1 = jax.jit(a.update)(s0, buf, {})
put("after_first_update", (s1, m1))
res["__meta__.tried_private_imports"] = np.asarray(len(tried))
with open(os.path.join(outdir, side + "_first_update.pkl"), "wb") as f:
    pickle.dump(res, f)
print("OK", side, len(res))
'''


def _env(with_ref):
    env = dict(os.environ)
    env.pop("GRID_BENCH_DIR", None)
    env.pop("BENCH_ALGOS_PATH", None)
    if with_ref:
        env["GRID_BENCH_DIR"] = BENCH_DIR
    return env


def _run_child(code, side, outdir, timeout=3600):
    p = subprocess.run([sys.executable, "-c", code, side, outdir], env=_env(side == "ref"),
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise AssertionError("%s child failed (exit %d):\n%s\n%s"
                             % (side, p.returncode, p.stdout[-3000:], p.stderr[-6000:]))
    return p.stdout


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _maxdiff(x, y):
    import numpy as np
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or x.dtype != y.dtype:
        return float("inf")
    if x.size == 0:
        return 0.0
    if x.dtype.kind in "biu":
        return float(np.max(np.abs(x.astype(np.int64) - y.astype(np.int64))))
    return float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))


class _EvidenceDir:
    def setUp(self):
        keep = os.environ.get("VMAXRL_SAC_EVIDENCE_DIR")
        if keep:
            self.outdir = os.path.join(keep, type(self).__name__)
            os.makedirs(self.outdir, exist_ok=True)
        else:
            self.outdir = tempfile.mkdtemp(prefix="sac_bit_identity_")
            self.addCleanup(shutil.rmtree, self.outdir, True)

    def _write(self, name, text):
        with open(os.path.join(self.outdir, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


# ======================================================================================
@unittest.skipUnless(HAVE_REF, WHY_NO_REF)
class TestSacValuesAreTheReferences(_EvidenceDir, unittest.TestCase):
    """(1) every number, both sides in independent processes, max difference exactly 0."""

    def test_reference_file_is_the_pinned_one(self):
        from vmaxrl.version import REFERENCE_CODE_MD5
        with open(os.path.join(BENCH_DIR, "bench_algos.py"), "rb") as f:
            got = hashlib.md5(f.read()).hexdigest()
        self.assertEqual(got, REFERENCE_CODE_MD5["bench_algos.py"],
                         "GRID_BENCH_DIR holds a different bench_algos.py than the one the "
                         "published numbers were measured on")

    def test_all_values_bit_identical(self):
        for side in ("lib", "ref"):
            _run_child(_VALUES, side, self.outdir)
        with open(os.path.join(self.outdir, "lib_values.pkl"), "rb") as f:
            lib = pickle.load(f)
        with open(os.path.join(self.outdir, "ref_values.pkl"), "rb") as f:
            ref = pickle.load(f)
        self.assertEqual(sorted(lib), sorted(ref), "the two sides produced different leaves")
        meta = {k for k in lib if k.startswith("__meta__")}
        rows, worst = [], 0.0
        for k in sorted(set(lib) - meta):
            d = _maxdiff(lib[k], ref[k])
            worst = max(worst, d)
            rows.append("%-90s shape=%-14s max|diff|=%r" % (k, tuple(lib[k].shape), d))
        groups = {}
        for k in sorted(set(lib) - meta):
            g = k.split("[")[0].split("'")[0].rstrip(".")
            groups[g] = groups.get(g, 0) + 1
        summary = dict(n_leaves=len(rows), worst_max_abs_diff=worst, groups=groups,
                       lib_tried_private_imports=int(lib["__meta__.tried_private_imports"]),
                       lib_private_modules_loaded=int(lib["__meta__.private_modules_loaded"]),
                       sha256={s: _sha256(os.path.join(self.outdir, s + "_values.pkl"))
                               for s in ("lib", "ref")})
        self._write("values_compare.txt", "\n".join(rows) + "\n")
        self._write("values_summary.json", json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print("\n  SAC values, library vs reference: %d leaves, worst max|diff| = %r"
              % (len(rows), worst))
        # control: the same comparison between two DIFFERENT seeds must see a difference,
        # or 'max|diff| == 0' could come from a comparison that compares nothing
        a = [k for k in lib if k.startswith("init_state(0)") and "actor_params" in k]
        ctrl = max(_maxdiff(lib[x], lib[x.replace("init_state(0)", "init_state(7)")])
                   for x in a)
        self.assertGreater(ctrl, 0.0, "seed 0 and seed 7 gave identical actors: vacuous")
        self.assertEqual(int(lib["__meta__.tried_private_imports"]), 0,
                         "the library side tried to import a private module")
        self.assertEqual(worst, 0.0, "library SAC differs from the reference: worst %r" % worst)


# ======================================================================================
@unittest.skipUnless(HAVE_REF, WHY_NO_REF)
class TestSacGateSa(_EvidenceDir, unittest.TestCase):
    """Gate S-a: the library's first update vs the reference's first update, same input,
    threshold 1e-6 (CONTRACT.md section 9, the 2026-10-05 definition).

    Only the FIRST update is judged: rounding differences are amplified by training, so a
    long-horizon comparison is recorded elsewhere and never judged; the first update comes
    before that amplification and still catches a wrong formula.  For sac the reference's
    update and the library's are the same source moved verbatim, so this reads exactly 0.0
    today and the stricter test (1) above holds it to that; this test is the gate as defined,
    and it is the one that would keep running if the two were ever allowed to differ in
    rounding."""

    S_A_TOL = 1e-6

    def test_first_update_matches_the_reference(self):
        for side in ("lib", "ref"):
            _run_child(_FIRST_UPDATE, side, self.outdir)
        with open(os.path.join(self.outdir, "lib_first_update.pkl"), "rb") as f:
            lib = pickle.load(f)
        with open(os.path.join(self.outdir, "ref_first_update.pkl"), "rb") as f:
            ref = pickle.load(f)
        self.assertEqual(sorted(lib), sorted(ref), "the two sides produced different leaves")
        keys = [k for k in lib if not k.startswith("__meta__")]
        before = [k for k in keys if k.startswith("before")]
        after = [k for k in keys if k.startswith("after_first_update")]
        d_in = max(_maxdiff(lib[k], ref[k]) for k in before)
        d = max(_maxdiff(lib[k], ref[k]) for k in after)
        # control: the update really moved the actor, or the comparison would be of two
        # untouched copies of the same input
        moved = max(_maxdiff(lib[k], lib["before" + k[len("after_first_update[0]"):]])
                    for k in after
                    if k.startswith("after_first_update[0].actor_params"))
        print("\n  S-a SAC first update, library vs reference: input max|diff|=%r, "
              "after max|diff|=%r (tol %g); update moved the actor by %r"
              % (d_in, d, self.S_A_TOL, moved))
        self._write("first_update_summary.json",
                    json.dumps(dict(input_max_abs_diff=d_in, after_max_abs_diff=d,
                                    tol=self.S_A_TOL, actor_moved_by=moved,
                                    n_leaves_after=len(after)), indent=1) + "\n")
        self.assertEqual(int(lib["__meta__.tried_private_imports"]), 0,
                         "the library side tried to import a private module")
        self.assertEqual(d_in, 0.0, "the two sides did not start from the same input")
        self.assertGreater(moved, 0.0, "the first update did not move the actor: vacuous")
        self.assertLessEqual(d, self.S_A_TOL,
                             "library's first update differs from the reference's by more "
                             "than %g: %r" % (self.S_A_TOL, d))


# ======================================================================================
class TestSacInAPublicInstall(unittest.TestCase):
    """(2) no private tree: sac registers, builds, and runs engine iterations."""

    def setUp(self):
        try:
            import flax  # noqa: F401
            import optax  # noqa: F401
        except ImportError:
            self.skipTest("flax/optax not installed (SAC's declared dependencies)")

    def test_sac_runs_with_no_private_tree(self):
        """The criterion is bench_algos: SAC must not touch it.  The env registry's probe of
        the playground family (`import train_bench`, which fails here, so that family is
        reported unavailable) is a different family's availability check and is printed,
        not asserted."""
        out = _run_child(_PUBLIC, "lib", "-", timeout=3600)
        line = [ln for ln in out.splitlines() if ln.startswith("RESULT")][-1]
        print("\n  " + line)
        self.assertIn("registered=True", line)
        self.assertIn("bench_algos: tried=[] loaded=[]", line,
                      "a public install attempted or loaded bench_algos")
        n = int(line.split("updates_logged=")[1].split(";")[0])
        self.assertGreater(n, 0, "no update ran: the run never got past learning_starts")


# ======================================================================================
@unittest.skipUnless(HAVE_REF, WHY_NO_REF)
class TestSacCompilesToTheReferencesProgram(_EvidenceDir, unittest.TestCase):
    """(3) same program text, and bit-identical outputs of every jitted call of a run."""

    def test_program_text_and_engine_outputs_identical(self):
        for side in ("lib", "ref"):
            _run_child(_PROGRAMS, side, self.outdir)
        with open(os.path.join(self.outdir, "lib_programs.pkl"), "rb") as f:
            lib = pickle.load(f)
        with open(os.path.join(self.outdir, "ref_programs.pkl"), "rb") as f:
            ref = pickle.load(f)
        problems, rows = [], []

        def cmp_text(name, x, y):
            hx = hashlib.sha256(x.encode()).hexdigest()
            hy = hashlib.sha256(y.encode()).hexdigest()
            rows.append("%-60s lib=%s ref=%s %s" % (name, hx[:16], hy[:16],
                                                    "IDENTICAL" if x == y else "DIFFERENT"))
            if x != y:
                fn = "diff_%d.txt" % len(problems)
                self._write(fn, "".join(difflib.unified_diff(
                    y.splitlines(True), x.splitlines(True), "reference", "library")))
                problems.append("program text differs: %s (see %s)" % (name, fn))

        self.assertEqual(sorted(lib["direct"]), sorted(ref["direct"]))
        for name in sorted(lib["direct"]):
            cmp_text("direct:" + name, lib["direct"][name], ref["direct"][name])
        le, re_ = lib["engine"], ref["engine"]
        if [r[0] for r in le] != [r[0] for r in re_]:
            problems.append("the two runs built different jitted functions: %s vs %s"
                            % ([r[0] for r in le], [r[0] for r in re_]))
        n_calls = 0
        for i, (a, b) in enumerate(zip(le, re_)):
            if sorted(a[1]) != sorted(b[1]):
                problems.append("engine jit #%d %s: different input signatures" % (i, a[0]))
            for j, s in enumerate(sorted(a[1])):
                if s in b[1]:
                    cmp_text("engine#%d:%s[sig %d]" % (i, a[0], j), a[1][s], b[1][s])
            n_calls += len(a[2])
            if a[2] != b[2]:
                first = next((c for c, (x, y) in enumerate(zip(a[2], b[2])) if x != y),
                             min(len(a[2]), len(b[2])))
                problems.append("engine jit #%d %s: outputs differ from call %d (calls: lib %d"
                                ", ref %d)" % (i, a[0], first, len(a[2]), len(b[2])))
        if lib["sink"] != ref["sink"]:
            problems.append("the sink received different logs / checkpoints")
        if lib["tried"] or lib["loaded"]:
            problems.append("library side touched a private module: %s %s"
                            % (lib["tried"], lib["loaded"]))
        summary = dict(direct_programs=len(lib["direct"]), engine_jitted_functions=len(le),
                       engine_jitted_calls_compared=n_calls,
                       engine_program_texts=sum(len(a[1]) for a in le),
                       sink_rows=len(lib["sink"]), problems=problems,
                       sha256={s: _sha256(os.path.join(self.outdir, s + "_programs.pkl"))
                               for s in ("lib", "ref")})
        self._write("programs_compare.txt", "\n".join(rows) + "\n")
        self._write("programs_summary.json", json.dumps(summary, indent=1, sort_keys=True)
                    + "\n")
        print("\n  SAC programs: %d direct + %d engine texts compared, %d engine jitted calls "
              "compared bit for bit, %d sink rows; problems: %d"
              % (len(lib["direct"]), summary["engine_program_texts"], n_calls,
                 len(lib["sink"]), len(problems)))
        self.assertGreater(n_calls, 0)
        self.assertTrue(any(r[0] == "_mu" and r[2] for r in le),
                        "the engine run never reached an update: nothing compared there")
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main(verbosity=2)
