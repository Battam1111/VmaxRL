"""exe_reuse: a stored executable is used only for the exact program it was compiled from.

Small synthetic programs, CPU, seconds.  The production-shape checks (the SAC grid, reuse on
against reuse off bit for bit, keys across processes) are run by the work-order harness on a
real configuration; these tests pin the mechanism itself:

  * a hit gives bit-identical results to an ordinary jit, and records that it was a hit;
  * the key is the same in two separate processes (nothing per-process leaks into it);
  * the key moves when a constant, a shape, an operation, donation or keep_unused moves;
  * a damaged file and a file claiming another jax version are refused, and the program is
    compiled the ordinary way instead;
  * a store written while jax's persistent cache is warm still loads in the next process;
  * a program with a host callback is never reused;
  * inside another trace the wrapper is transparent;
  * (work order RU1) two processes storing one key at the same moment leave one loadable file;
    over the size cap the least recently used file goes first, and the program it held is
    compiled again with the same bits; the file just stored is kept; the directory and the cap
    follow GRID_EXE_REUSE_DIR and GRID_EXE_REUSE_MAX_BYTES; a callable that is not a jax.jit
    function (no .trace) runs as given;
  * (work order SU1) (b) executables named by the last run's hint are loaded in a background
    thread, give the same bits, and are taken only for the key that names them; loading in
    several threads next to tracing gives the same bits as loading alone; (c) a program with
    custom_vmap_call (ppo_cat's barrier) is keyed by the rule's name, the same in two processes;
    a stored program that calls LAPACK on CPU runs in a fresh process that lowered none.
The end-to-end check (engine.run, reuse off against reuse on in five new processes, every
family) is tests/test_exe_reuse_end_to_end.py.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

KEY_SCRIPT = r"""
import sys
import jax, jax.numpy as jnp
from vmaxrl import exe_reuse
s = exe_reuse.Store(sys.argv[1])
f = jax.jit(lambda x, y: jnp.tanh(x @ y).sum(axis=0) * 0.5, donate_argnums=(0,))
x, y = jnp.ones((8, 8)), jnp.ones((8, 8))
print(s.key_for(f.trace(x, y), jax.tree_util.tree_leaves((x, y)), f, (x, y))[0])
"""

# Work order SU1 (c): a vmapped custom_vmap function, ppo_cat's optimization barrier.  Its jaxpr
# carries custom_vmap_call with a `rule` parameter that prints as a function address.
VMAP_RULE_SCRIPT = r"""
import json, sys
import numpy as np
import jax, jax.numpy as jnp
from vmaxrl import exe_reuse

@jax.custom_batching.custom_vmap
def barrier(x):
    return jax.lax.optimization_barrier(x)

@barrier.def_vmap
def barrier_vmap(axis_size, in_batched, x):
    return barrier(x), in_batched[0]

f = jax.jit(jax.vmap(lambda x: barrier(jnp.sin(x) * 2.0) + 1.0))
x = jnp.linspace(-1.0, 1.0, 12).reshape(3, 4)
s = exe_reuse.Store(sys.argv[1], max_bytes=-1)
k, why = s.key_for(f.trace(x), jax.tree_util.tree_leaves((x,)), f, (x,))
y = s.wrap(f, "barrier")(x)
r = s.records()["programs"][0]
print(json.dumps({"key": k, "why": why, "status": r["status"], "y": np.asarray(y).tobytes().hex(),
                  "plain": np.asarray(f(x)).tobytes().hex(),
                  "has_rule": "custom_vmap_call" in str(f.trace(x).jaxpr)}))
"""


class TestExeReuse(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_test_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        import jax  # noqa: F401  (import here: the suite's other modules decide boot order)

    def _key(self, store, f, *args):
        import jax
        return store.key_for(f.trace(*args), jax.tree_util.tree_leaves(args), f, args)

    def test_hit_is_bit_identical_and_recorded(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse

        def fn(x, w):
            return jnp.tanh(x @ w) + jnp.sin(x).mean()
        x = jax.random.normal(jax.random.PRNGKey(0), (16, 16))
        w = jax.random.normal(jax.random.PRNGKey(1), (16, 16))
        plain = np.asarray(jax.jit(fn)(x, w))
        s1 = exe_reuse.Store(self.dir)
        y1 = np.asarray(s1.wrap(jax.jit(fn), "fn")(x, w))
        self.assertEqual(s1.records()["programs"][0]["status"], "compiled_and_stored")
        s2 = exe_reuse.Store(self.dir)
        y2 = np.asarray(s2.wrap(jax.jit(fn), "fn")(x, w))
        rec = s2.records()["programs"][0]
        self.assertEqual(rec["status"], "hit", rec)
        self.assertEqual(rec["key"], s1.records()["programs"][0]["key"])
        self.assertEqual(plain.tobytes(), y1.tobytes())
        self.assertEqual(plain.tobytes(), y2.tobytes())

    def test_key_is_identical_in_two_processes(self):
        env = dict(os.environ)
        keys = []
        for _ in range(2):
            out = subprocess.run([sys.executable, "-c", KEY_SCRIPT, self.dir], env=env,
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            keys.append(out.stdout.strip().splitlines()[-1])
        self.assertEqual(len(keys[0]), 64)
        self.assertEqual(keys[0], keys[1])

    def test_key_moves_with_the_program(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        s = exe_reuse.Store(self.dir)
        x = jnp.ones((4,))
        c = jnp.arange(4.0)
        variants = {
            "base": (jax.jit(lambda x: x * 2.0 + c), (x,)),
            "literal": (jax.jit(lambda x: x * 3.0 + c), (x,)),
            "const_value": (jax.jit(lambda x: x * 2.0 + c * 1.0 + jnp.asarray(np.ones(4))),
                            (x,)),
            "shape": (jax.jit(lambda x: x * 2.0 + jnp.arange(5.0)), (jnp.ones((5,)),)),
            "op": (jax.jit(lambda x: jnp.sin(x) * 2.0 + c), (x,)),
            "donate": (jax.jit(lambda x: x * 2.0 + c, donate_argnums=(0,)), (x,)),
            "keep_unused": (jax.jit(lambda x, u: x * 2.0 + c, keep_unused=True),
                            (x, jnp.ones(2))),
            "drop_unused": (jax.jit(lambda x, u: x * 2.0 + c, keep_unused=False),
                            (x, jnp.ones(2))),
            "sub_xc": (jax.jit(lambda x: x * 2.0 - c), (x,)),
            "sub_cx": (jax.jit(lambda x: c - x * 2.0), (x,)),
            "two_args_xy": (jax.jit(lambda x, y: x - y), (x, jnp.ones(4))),
            "two_args_yx": (jax.jit(lambda x, y: y - x), (x, jnp.ones(4))),
        }
        keys = {}
        for name, (f, args) in variants.items():
            k, why = self._key(s, f, *args)
            self.assertEqual(why, [], (name, why))
            keys[name] = k
        self.assertEqual(len(set(keys.values())), len(keys), keys)
        # and the same program built twice keys the same
        k2, _ = self._key(s, jax.jit(lambda x: x * 2.0 + c), x)
        self.assertEqual(k2, keys["base"])

    def test_constant_values_are_in_the_key(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        s = exe_reuse.Store(self.dir)
        x = jnp.ones((3,))
        k1, _ = self._key(s, jax.jit(lambda x: x + np.array([1.0, 2.0, 3.0], np.float32)), x)
        k2, _ = self._key(s, jax.jit(lambda x: x + np.array([1.0, 2.0, 4.0], np.float32)), x)
        self.assertNotEqual(k1, k2)

    def _stored_file(self):
        files = [f for f in os.listdir(self.dir) if f.endswith(".vxe")]
        self.assertEqual(len(files), 1, files)
        return os.path.join(self.dir, files[0])

    def _store_once(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        f = jax.jit(lambda x: jnp.cos(x) * 2.0)
        exe_reuse.Store(self.dir).wrap(f, "f")(jnp.ones((5,)))
        return f

    def test_damaged_file_is_refused_and_recompiled(self):
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        f = self._store_once()
        p = self._stored_file()
        with open(p, "rb") as fh:
            raw = bytearray(fh.read())
        raw[-10] ^= 0xFF
        with open(p, "wb") as fh:
            fh.write(bytes(raw))
        s = exe_reuse.Store(self.dir)
        y = s.wrap(f, "f")(jnp.ones((5,)))
        rec = s.records()["programs"][0]
        self.assertEqual(rec["load_status"], "refused", rec)
        self.assertIn("checksum", rec["load_reason"])
        self.assertEqual(rec["status"], "compiled_and_stored")
        self.assertEqual(np.asarray(y).tobytes(), np.asarray(jnp.cos(jnp.ones((5,))) * 2.0).tobytes())

    def test_other_jax_version_is_refused(self):
        import json
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        f = self._store_once()
        p = self._stored_file()
        with open(p, "rb") as fh:
            raw = fh.read()
        nl = raw.index(b"\n", len(exe_reuse.MAGIC))
        head = json.loads(raw[len(exe_reuse.MAGIC):nl].decode())
        head["facts"]["jax"] = "0.0.0"
        with open(p, "wb") as fh:
            fh.write(exe_reuse.MAGIC + json.dumps(head, sort_keys=True).encode()
                     + b"\n" + raw[nl + 1:])
        s = exe_reuse.Store(self.dir)
        s.wrap(f, "f")(jnp.ones((5,)))
        rec = s.records()["programs"][0]
        self.assertEqual(rec["load_status"], "refused", rec)
        self.assertIn("jax differs", rec["load_reason"])

    def test_host_callback_is_never_reused(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse

        def fn(x):
            y = jax.pure_callback(lambda a: np.asarray(a) * 2, jax.ShapeDtypeStruct(x.shape, x.dtype), x)
            return y + 1.0
        s = exe_reuse.Store(self.dir)
        y = s.wrap(jax.jit(fn), "cb")(jnp.ones((3,)))
        rec = s.records()["programs"][0]
        self.assertEqual(rec["status"], "not_reused", rec)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(np.asarray(y).tolist(), [3.0, 3.0, 3.0])

    def test_transparent_inside_a_trace(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        s = exe_reuse.Store(self.dir)
        inner = s.wrap(jax.jit(lambda x: x * 2.0), "inner")
        outer = jax.jit(lambda x: inner(x) + 1.0)
        self.assertEqual(np.asarray(outer(jnp.ones(2))).tolist(), [3.0, 3.0])
        self.assertEqual(s.records()["programs"], [])

    def test_store_written_under_a_warm_persistent_cache_loads_in_a_new_process(self):
        """Regression (found on the CPU walk-through): an executable taken out of jax's
        persistent cache did not re-serialise, so a store written by a run whose cache was
        warm was refused by the next run.  Three processes share one persistent cache: plain
        jit (warms it), reuse miss (stores), reuse again (must be a hit)."""
        cache = os.path.join(self.dir, "jaxcache")
        store = os.path.join(self.dir, "store")
        env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=cache, JAX_ENABLE_COMPILATION_CACHE="1",
                   JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
        env.pop("JAX_COMPILATION_CACHE_MAX_SIZE", None)
        script = (
            "import sys, json\n"
            "import jax, jax.numpy as jnp\n"
            "from vmaxrl import exe_reuse\n"
            "f = jax.jit(lambda x: jnp.tanh(x * 3.0 + 1.0).sum())\n"
            "x = jnp.ones((64,))\n"
            "if sys.argv[1] == 'plain':\n"
            "    print(json.dumps({'y': float(f(x))}))\n"
            "else:\n"
            "    s = exe_reuse.Store(sys.argv[2])\n"
            "    y = s.wrap(f, 'f')(x)\n"
            "    r = s.records()['programs'][0]\n"
            "    print(json.dumps({'y': float(y), 'status': r['status'],\n"
            "                      'load_status': r.get('load_status')}))\n")
        outs = []
        for mode in ("plain", "reuse", "reuse"):
            p = subprocess.run([sys.executable, "-c", script, mode, store], env=env,
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            import json
            outs.append(json.loads(p.stdout.strip().splitlines()[-1]))
        self.assertEqual(outs[1]["status"], "compiled_and_stored", outs)
        self.assertEqual(outs[2]["status"], "hit", outs)
        self.assertEqual(len({o["y"] for o in outs}), 1, outs)

    def test_custom_vmap_rule_is_keyed_by_name_and_reused(self):
        """Work order SU1 (c): a program with custom_vmap_call (ppo_cat's barrier under vmap)
        is keyed exactly; its key is the same in two processes (where the rule's address
        differs); the second process loads what the first stored, with the same bits."""
        import json
        outs = []
        for _ in range(2):
            p = subprocess.run([sys.executable, "-c", VMAP_RULE_SCRIPT, self.dir],
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            outs.append(json.loads(p.stdout.strip().splitlines()[-1]))
        self.assertTrue(outs[0]["has_rule"], "the program carries no custom_vmap_call: not live")
        self.assertEqual([o["why"] for o in outs], [[], []], outs)
        self.assertEqual(outs[0]["key"], outs[1]["key"])
        self.assertEqual([o["status"] for o in outs], ["compiled_and_stored", "hit"], outs)
        self.assertEqual(len({o["y"] for o in outs} | {o["plain"] for o in outs}), 1, outs)

    def test_rng_and_custom_derivative_programs_are_reused(self):
        """The engine's programs split PRNG keys and use custom_jvp activations; both put
        objects into equation parameters (the PRNG implementation, the derivative rule).
        Such programs must still be keyed exactly and reused, and a gradient of a
        custom_jvp function must key differently from the function itself."""
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse

        def fwd(k, w):
            k1, k2 = jax.random.split(k)
            x = jax.random.normal(k1, (4, 4))
            return jax.nn.relu(x @ w).sum() + jax.random.uniform(k2)
        k = jax.random.PRNGKey(3)
        w = jnp.ones((4, 4))
        s1 = exe_reuse.Store(self.dir)
        y1 = s1.wrap(jax.jit(fwd), "fwd")(k, w)
        self.assertEqual(s1.records()["programs"][0]["status"], "compiled_and_stored",
                         s1.records())
        s2 = exe_reuse.Store(self.dir)
        y2 = s2.wrap(jax.jit(fwd), "fwd")(k, w)
        self.assertEqual(s2.records()["programs"][0]["status"], "hit", s2.records())
        self.assertEqual(np.asarray(y1).tobytes(), np.asarray(y2).tobytes())
        g = jax.jit(jax.grad(fwd, argnums=1))
        kg, why = self._key(s2, g, k, w)
        self.assertEqual(why, [])
        self.assertNotEqual(kg, s2.records()["programs"][0]["key"])


# Two processes store the SAME key at the same moment: each compiles, then waits at a barrier
# placed immediately before its write, so both writes (temporary file, then os.replace) overlap.
CONCURRENT_SCRIPT = r"""
import json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from vmaxrl import exe_reuse
store_dir, gate_dir, me, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
if mode == "gated":
    real_save = exe_reuse.Store._save
    def gated_save(self, key, compiled, name):
        open(os.path.join(gate_dir, "ready." + me), "w").close()
        t0 = time.time()
        while len([f for f in os.listdir(gate_dir) if f.startswith("ready.")]) < 2:
            if time.time() - t0 > 240:
                raise RuntimeError("the other process never reached the barrier")
            time.sleep(0.005)
        return real_save(self, key, compiled, name)
    exe_reuse.Store._save = gated_save
f = jax.jit(lambda x, w: jnp.tanh(x @ w).sum(axis=0) + jnp.cos(x).mean())
x = jnp.arange(256.0, dtype=jnp.float32).reshape(16, 16) / 256.0
w = jnp.full((16, 16), 0.5, jnp.float32)
s = exe_reuse.Store(store_dir, max_bytes=-1)
y = s.wrap(f, "f")(x, w)
r = s.records()["programs"][0]
print(json.dumps({"status": r["status"], "load_status": r.get("load_status"),
                  "y": np.asarray(y).tobytes().hex(), "plain": np.asarray(f(x, w)).tobytes().hex()}))
"""


class TestStoreCapAndConcurrency(unittest.TestCase):
    """Work order RU1: two processes storing one key; the size cap (least recently used goes
    first, and what it removed is compiled again with the same bits); the environment
    settings for the directory and the cap."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_cap_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        import jax  # noqa: F401

    def test_two_processes_storing_one_key_leave_a_loadable_file(self):
        import json
        store = os.path.join(self.dir, "store")
        gate = os.path.join(self.dir, "gate")
        os.makedirs(gate)
        procs = [subprocess.Popen([sys.executable, "-c", CONCURRENT_SCRIPT, store, gate,
                                   str(i), "gated"], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for i in range(2)]
        outs = []
        for p in procs:
            o, e = p.communicate(timeout=600)
            self.assertEqual(p.returncode, 0, e[-2000:])
            outs.append(json.loads(o.strip().splitlines()[-1]))
        self.assertEqual(sorted(os.listdir(gate)), ["ready.0", "ready.1"])
        self.assertEqual([o["status"] for o in outs], ["compiled_and_stored"] * 2, outs)
        left = sorted(os.listdir(store))
        self.assertEqual(len(left), 1, left)
        self.assertTrue(left[0].endswith(".vxe"), left)
        p = subprocess.run([sys.executable, "-c", CONCURRENT_SCRIPT, store, gate, "2", "plain"],
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        third = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(third["status"], "hit", third)
        self.assertEqual(len({o["y"] for o in outs + [third]} | {third["plain"]}), 1)

    def _fns(self):
        import jax
        import jax.numpy as jnp
        return {n: jax.jit(lambda x, k=k: jnp.sin(x * k) + jnp.cos(x) * k)
                for n, k in (("a", 1.5), ("b", 2.5), ("c", 3.5))}

    def test_cap_removes_least_recently_used_and_it_recompiles_bit_identical(self):
        import time
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        x = jnp.linspace(-1.0, 1.0, 64)
        fns = self._fns()
        plain = {n: np.asarray(f(x)).tobytes() for n, f in fns.items()}
        # c's file size, learned in a scratch store (same program, same size)
        scratch = os.path.join(self.dir, "scratch")
        exe_reuse.Store(scratch, max_bytes=-1).wrap(fns["c"], "c")(x)
        size_c = sum(os.path.getsize(os.path.join(scratch, f)) for f in os.listdir(scratch))
        store = os.path.join(self.dir, "store")
        s0 = exe_reuse.Store(store, max_bytes=-1)
        for n in ("a", "b"):
            s0.wrap(fns[n], n)(x)
        files = {r["name"]: os.path.join(store, r["key"] + exe_reuse.SUFFIX)
                 for r in s0.records()["programs"]}
        now = time.time()
        os.utime(files["a"], (now - 300, now - 300))
        os.utime(files["b"], (now - 200, now - 200))
        s1 = exe_reuse.Store(store, max_bytes=-1)
        s1.wrap(fns["a"], "a")(x)                     # a hit: a becomes the most recently used
        self.assertEqual(s1.records()["programs"][0]["status"], "hit")
        self.assertGreater(os.path.getmtime(files["a"]), os.path.getmtime(files["b"]))
        size = {n: os.path.getsize(p) for n, p in files.items()}
        cap = size["a"] + size_c + size["b"] // 2     # a + c fit; a + b + c do not
        s2 = exe_reuse.Store(store, max_bytes=cap)
        self.assertEqual(s2.config()["max_bytes"], cap)
        y = s2.wrap(fns["c"], "c")(x)
        rec = s2.records()["programs"][0]
        self.assertEqual(rec["status"], "compiled_and_stored", rec)
        self.assertEqual(rec["evicted"], [{"file": os.path.basename(files["b"]),
                                           "bytes": size["b"]}], rec)
        self.assertTrue(os.path.exists(files["a"]))
        self.assertFalse(os.path.exists(files["b"]))
        self.assertLessEqual(sum(os.path.getsize(os.path.join(store, f))
                                 for f in os.listdir(store)), cap)
        self.assertEqual(np.asarray(y).tobytes(), plain["c"])
        # the removed program is compiled again, with the same bits; the others still hit
        s3 = exe_reuse.Store(store, max_bytes=-1)
        out = {n: np.asarray(s3.wrap(fns[n], n)(x)).tobytes() for n in ("a", "b", "c")}
        st = {r["name"]: (r["status"], r.get("load_status")) for r in s3.records()["programs"]}
        self.assertEqual(st, {"a": ("hit", None), "b": ("compiled_and_stored", "miss"),
                              "c": ("hit", None)}, st)
        self.assertEqual(out, plain)

    def test_the_file_just_stored_is_kept_even_over_the_cap(self):
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        x = jnp.linspace(-1.0, 1.0, 64)
        fns = self._fns()
        s = exe_reuse.Store(self.dir, max_bytes=1)
        s.wrap(fns["a"], "a")(x)
        first = os.path.join(self.dir, s.records()["programs"][0]["key"] + ".vxe")
        os.utime(first, (os.path.getmtime(first) - 100,) * 2)
        s.wrap(fns["b"], "b")(x)
        recs = s.records()["programs"]
        self.assertEqual([r["status"] for r in recs], ["compiled_and_stored"] * 2)
        self.assertEqual(recs[0]["evicted"], [])
        self.assertEqual([e["file"] for e in recs[1]["evicted"]], [recs[0]["key"] + ".vxe"])
        self.assertEqual(os.listdir(self.dir), [recs[1]["key"] + ".vxe"])

    def test_a_wrapper_without_trace_runs_as_given(self):
        """Found by the full suite with GRID_BENCH_DIR set (test_sac_bit_identity wraps jax.jit in
        a recorder that has no .trace): once reuse is the default, such a callable must run as
        given and be recorded as not reused, never fail the run."""
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse

        class Recorder(object):
            def __init__(self, f):
                self._f, self.calls = jax.jit(f), 0

            def __call__(self, *a):
                self.calls += 1
                return self._f(*a)
        r = Recorder(lambda x: jnp.sin(x) * 2.0)
        s = exe_reuse.Store(self.dir)
        w = s.wrap(r, "recorded")
        x = jnp.linspace(0.0, 1.0, 8)
        y = [np.asarray(w(x)).tobytes() for _ in range(2)]
        rec = s.records()["programs"]
        self.assertEqual(len(rec), 1, rec)
        self.assertEqual(rec[0]["status"], "not_reused")
        self.assertIn("no .trace", rec[0]["reason"])
        self.assertEqual(r.calls, 2)
        self.assertEqual(y, [np.asarray(jnp.sin(x) * 2.0).tobytes()] * 2)
        self.assertEqual(os.listdir(self.dir), [])

    def test_directory_and_cap_from_the_environment(self):
        from unittest import mock
        from vmaxrl import exe_reuse
        d = os.path.join(self.dir, "from_env")
        with mock.patch.dict(os.environ, {exe_reuse.ENV_DIR: d,
                                          exe_reuse.ENV_MAX_BYTES: "123456789"}):
            self.assertEqual(exe_reuse.default_dir(), d)
            s = exe_reuse.Store()
            self.assertEqual(s.root, os.path.abspath(d))
            self.assertEqual(s.config()["max_bytes"], 123456789)
            self.assertEqual(s.config()["max_bytes_source"], exe_reuse.ENV_MAX_BYTES)
            explicit = os.path.join(self.dir, "explicit")
            self.assertEqual(exe_reuse.from_option(explicit).root, os.path.abspath(explicit))
        with mock.patch.dict(os.environ, {exe_reuse.ENV_MAX_BYTES: "-1"}):
            self.assertIsNone(exe_reuse.Store(self.dir).max_bytes)
        with mock.patch.dict(os.environ, {exe_reuse.ENV_MAX_BYTES: "lots"}):
            with self.assertRaises(ValueError):
                exe_reuse.Store(self.dir)
        env = {k: v for k, v in os.environ.items()
               if k not in (exe_reuse.ENV_DIR, exe_reuse.ENV_MAX_BYTES)}
        with mock.patch.dict(os.environ, env, clear=True):
            s = exe_reuse.Store(self.dir)
            self.assertEqual((s.max_bytes, s.max_bytes_source), (exe_reuse.MAX_BYTES, "default"))
            self.assertIsNotNone(exe_reuse.MAX_BYTES)
            self.assertTrue(exe_reuse.default_dir().endswith("_executables"))
        self.assertFalse(os.path.exists(d) and os.listdir(d))


class TestPrefetch(unittest.TestCase):
    """Work order SU1 (b): executables named by the last run's hint are loaded in a background
    thread while the main thread traces and runs other programs.  The hint decides nothing; the
    loaded executable gives the same bits as an ordinary jit; loading in several threads at once,
    next to tracing and running in the main thread, gives the same bits as loading one at a time
    (jax's loading used this way is thread-safe, measured here on CPU and, by the work order's
    probe, on the relay GPU)."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_pre_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        import jax  # noqa: F401

    def _programs(self):
        import jax
        import jax.numpy as jnp
        fns = {}
        for i in range(6):
            def f(x, w, i=i):
                h = jnp.tanh(x @ w + i)
                for _ in range(i + 2):
                    h = jnp.sin(h @ w) * (1.0 + 0.1 * i)
                return h.sum(axis=0), jnp.cumsum(h, axis=1)
            fns["p%d" % i] = jax.jit(f)
        x = jax.random.normal(jax.random.PRNGKey(0), (32, 32))
        w = jax.random.normal(jax.random.PRNGKey(1), (32, 32)) * 0.1
        return fns, x, w

    @staticmethod
    def _bits(out):
        import jax
        return b"".join(np.asarray(a).tobytes() for a in jax.tree.leaves(out))

    def _busy_main_thread(self, n):
        """Trace, compile and run n fresh programs in the main thread."""
        import jax
        import jax.numpy as jnp
        z = jnp.arange(64.0)
        acc = 0.0
        for k in range(n):
            acc += float(jax.jit(lambda v, k=k: jnp.cos(v * (k + 1)).sum() + k)(z))
        return acc

    def test_prefetched_hit_is_bit_identical_and_recorded(self):
        from vmaxrl import exe_reuse
        fns, x, w = self._programs()
        plain = {n: self._bits(f(x, w)) for n, f in fns.items()}
        s1 = exe_reuse.Store(self.dir, max_bytes=-1)
        s1.prefetch("h")
        first = {n: self._bits(s1.wrap(f, n)(x, w)) for n, f in fns.items()}
        self.assertEqual({r["status"] for r in s1.records()["programs"]}, {"compiled_and_stored"})
        with open(exe_reuse.hint_path(self.dir, "h")) as fh:
            import json
            hint = json.load(fh)["keys"]
        self.assertEqual(hint, [r["key"] for r in s1.records()["programs"]])
        s2 = exe_reuse.Store(self.dir, max_bytes=-1)
        s2.prefetch("h")
        self.assertEqual(s2.records()["prefetch"]["keys"], len(fns))
        busy = self._busy_main_thread(8)
        second = {n: self._bits(s2.wrap(f, n)(x, w)) for n, f in fns.items()}
        recs = s2.records()["programs"]
        self.assertEqual([(r["status"], r["prefetch_status"]) for r in recs],
                         [("hit", "used")] * len(fns), recs)
        self.assertTrue(all("prefetch_wait_s" in r and "load_s" in r for r in recs), recs)
        self.assertEqual(first, plain)
        self.assertEqual(second, plain)
        self.assertEqual(busy, self._busy_main_thread(8))

    def test_a_wrong_hint_decides_nothing(self):
        """A hint naming other programs: they are loaded in the background and never used;
        every program asked for is keyed by its own trace and found or compiled as without a
        hint, with the same bits."""
        import json
        from vmaxrl import exe_reuse
        fns, x, w = self._programs()
        names = sorted(fns)
        plain = {n: self._bits(fns[n](x, w)) for n in names}
        s1 = exe_reuse.Store(self.dir, max_bytes=-1)
        for n in names[:3]:
            s1.wrap(fns[n], n)(x, w)
        os.makedirs(os.path.join(self.dir, "hints"))
        with open(exe_reuse.hint_path(self.dir, "wrong"), "w") as fh:
            json.dump({"keys": [r["key"] for r in s1.records()["programs"]] + ["0" * 64]}, fh)
        s2 = exe_reuse.Store(self.dir, max_bytes=-1)
        s2.prefetch("wrong")
        self.assertEqual(s2.records()["prefetch"]["keys"], 3)     # the missing file is dropped
        got = {n: self._bits(s2.wrap(fns[n], n)(x, w)) for n in names[3:]}
        recs = s2.records()["programs"]
        self.assertEqual([r["status"] for r in recs], ["compiled_and_stored"] * 3, recs)
        self.assertTrue(all("prefetch_status" not in r for r in recs), recs)
        self.assertEqual(got, {n: plain[n] for n in names[3:]})

    def test_a_refused_prefetch_falls_back_to_the_main_thread(self):
        """The file is replaced by a damaged one between the hint and the claim: the background
        load is refused, the main thread tries again (refused again) and compiles."""
        from vmaxrl import exe_reuse
        fns, x, w = self._programs()
        s1 = exe_reuse.Store(self.dir, max_bytes=-1)
        s1.prefetch("h")
        s1.wrap(fns["p0"], "p0")(x, w)
        p = os.path.join(self.dir, s1.records()["programs"][0]["key"] + exe_reuse.SUFFIX)
        with open(p, "rb") as fh:
            raw = bytearray(fh.read())
        raw[-10] ^= 0xFF
        with open(p, "wb") as fh:
            fh.write(bytes(raw))
        s2 = exe_reuse.Store(self.dir, max_bytes=-1)
        s2.prefetch("h")
        y = s2.wrap(fns["p0"], "p0")(x, w)
        rec = s2.records()["programs"][0]
        self.assertIn("checksum", rec["prefetch_status"])
        self.assertEqual(rec["status"], "compiled_and_stored", rec)
        self.assertEqual(self._bits(y), self._bits(fns["p0"](x, w)))

    def test_loading_in_threads_next_to_tracing_is_bit_identical(self):
        """The thread-safety check of (b): four threads load all six executables at the same
        time, three times over, while the main thread traces, compiles and runs fresh programs;
        every loaded executable gives the bits of the one loaded alone."""
        import threading
        from vmaxrl import exe_reuse
        fns, x, w = self._programs()
        s1 = exe_reuse.Store(self.dir, max_bytes=-1)
        for n, f in fns.items():
            s1.wrap(f, n)(x, w)
        keys = {r["name"]: r["key"] for r in s1.records()["programs"]}
        alone = {}
        s = exe_reuse.Store(self.dir, max_bytes=-1)
        for n, k in keys.items():
            c, _itree, st, why = s._read(k)
            self.assertEqual(st, "hit", why)
            alone[n] = self._bits(c(x, w))
        for _round in range(3):
            got, errors = {}, []

            def load_all(t):
                try:
                    for n, k in keys.items():
                        c, _itree, st, why = s._read(k)
                        got[(t, n)] = (st, c)
                except BaseException as e:   # reported below, never swallowed
                    errors.append(repr(e))
            threads = [threading.Thread(target=load_all, args=(t,)) for t in range(4)]
            for t in threads:
                t.start()
            busy = self._busy_main_thread(6)
            for t in threads:
                t.join(600)
            self.assertEqual(errors, [])
            self.assertEqual(len(got), 4 * len(keys))
            for (t, n), (st, c) in got.items():
                self.assertEqual(st, "hit", (t, n))
                self.assertEqual(self._bits(c(x, w)), alone[n], (t, n))
            self.assertEqual(busy, self._busy_main_thread(6))

    def test_off_switch(self):
        from unittest import mock
        from vmaxrl import exe_reuse
        fns, x, w = self._programs()
        with mock.patch.dict(os.environ, {exe_reuse.ENV_PREFETCH: "0"}):
            s = exe_reuse.Store(self.dir, max_bytes=-1)
            s.prefetch("h")
            s.wrap(fns["p0"], "p0")(x, w)
            self.assertEqual(s.config()["prefetch"]["enabled"], False)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "hints")))


# A program that calls LAPACK on CPU (Cholesky), stored by one process and loaded by another
# that has lowered no LAPACK operation.  "unprepared" skips exe_reuse._prepare_runtime.
LAPACK_SCRIPT = r"""
import json, sys
import numpy as np
import jax, jax.numpy as jnp
from vmaxrl import exe_reuse
store, mode = sys.argv[1], sys.argv[2]
if mode == "unprepared":
    exe_reuse._prepare_runtime = lambda platform: None
f = jax.jit(lambda a: jnp.linalg.cholesky(a @ a.T + 4.0 * jnp.eye(a.shape[0], dtype=a.dtype)))
a = jnp.asarray(np.arange(16.0, dtype=np.float32).reshape(4, 4) / 16.0)
s = exe_reuse.Store(store, max_bytes=-1)
y = s.wrap(f, "chol")(a)
r = s.records()["programs"][0]
print(json.dumps({"status": r["status"], "y": np.asarray(y).tobytes().hex()}), flush=True)
"""


class TestLoadedProgramRuntime(unittest.TestCase):
    """Work order SU1: a stored executable that calls LAPACK on CPU must run in a fresh process
    that has lowered no LAPACK operation (jaxlib fills LAPACK's function pointers only while
    lowering one; exe_reuse._prepare_runtime does it for a loaded program).  Measured before
    the fix: brax ant on mjx, store hot, exit 139 on every load."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_rt_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _run(self, mode):
        import json
        p = subprocess.run([sys.executable, "-c", LAPACK_SCRIPT, self.dir, mode],
                           capture_output=True, text=True, timeout=600)
        out = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        return p.returncode, (json.loads(out[-1]) if out else None), p.stderr[-2000:]

    def test_a_loaded_lapack_program_runs_in_a_fresh_process(self):
        import jax
        if jax.default_backend() != "cpu":
            self.skipTest("the LAPACK custom calls are the CPU backend's")
        rc1, first, err1 = self._run("store")
        self.assertEqual(rc1, 0, err1)
        self.assertEqual(first["status"], "compiled_and_stored")
        rc2, second, err2 = self._run("load")
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(second["status"], "hit")
        self.assertEqual(second["y"], first["y"])
        # liveness: the same load without the preparation does not give that result
        rc3, third, _err3 = self._run("unprepared")
        print("\n[loaded LAPACK program] prepared: rc 0, same bits; unprepared: rc %d" % rc3)
        self.assertTrue(rc3 != 0 or third is None or third["y"] != first["y"],
                        "the unprepared load ran correctly: the test does not reach the fault")


if __name__ == "__main__":
    unittest.main()
