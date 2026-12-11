"""exe_reuse (work order ER1): two same-named, same-shaped classes in two modules are two programs.

str() of a tree structure names a flax struct class (or a namedtuple) by its bare name, so before
ER1 two modules that each define `State` with the same fields printed one input structure, got
one key, and the executable stored for one module's class was loaded for the other's (jax
0.4.35 then refused the call: TypeError, function compiled for one structure, called with the
other).  The key now carries the node types by module and qualified name, and the stored input
structure is compared with the same measure.  CPU, small programs:

  * the two classes print the same structure (the premise) and get different keys, for the input
    structure and for the output structure;
  * in fresh processes sharing one store, neither class's program loads the other's executable;
    each one, run again, hits its own, with the same bits and its own class on the way out;
  * a stored file is refused for the other class's input structure (the load-time comparison and
    the prefetch claim), not only kept apart by the key;
  * trees made of builtin containers only add nothing to the key (their keys are as before).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

MODULE_SRC = '''
import flax.struct
import jax.numpy as jnp


@flax.struct.dataclass
class State:
    x: jnp.ndarray
    y: jnp.ndarray
    k: int = flax.struct.field(pytree_node=False, default=3)
'''

MOD_A, MOD_B = "er1_tree_types_mod_a", "er1_tree_types_mod_b"

RUN_SCRIPT = r"""
import importlib, json, sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[2])
m = importlib.import_module(sys.argv[3])
from vmaxrl import exe_reuse


def step(st):
    return st.replace(x=jnp.tanh(st.x) * 2.0 + st.y.sum())


st = m.State(jnp.linspace(-1.0, 1.0, 4), jnp.arange(3.0))
s = exe_reuse.Store(sys.argv[1], max_bytes=-1)
out = s.wrap(jax.jit(step), "step")(st)
r = s.records()["programs"][0]
print(json.dumps({"status": r["status"], "key": r.get("key"),
                  "load_status": r.get("load_status"),
                  "out_type": "%s.%s" % (type(out).__module__, type(out).__qualname__),
                  "x": np.asarray(out.x).tobytes().hex(),
                  "plain": np.asarray(jax.jit(step)(st).x).tobytes().hex()}))
"""


def _flax_or_skip(test):
    try:
        import flax.struct  # noqa: F401
    except Exception as e:      # flax is a package dependency; say so if it is missing
        test.skipTest("flax not importable: %s" % e)


class TestTreeTypesInKey(unittest.TestCase):
    def setUp(self):
        _flax_or_skip(self)
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_tree_types_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.mods = os.path.join(self.dir, "mods")
        self.store = os.path.join(self.dir, "store")
        os.makedirs(self.mods)
        for name in (MOD_A, MOD_B):
            with open(os.path.join(self.mods, name + ".py"), "wb") as f:
                f.write(MODULE_SRC.encode("utf-8"))

    def _import(self):
        import importlib
        sys.path.insert(0, self.mods)

        def undo():
            if self.mods in sys.path:
                sys.path.remove(self.mods)
            for n in (MOD_A, MOD_B):
                sys.modules.pop(n, None)
        self.addCleanup(undo)
        return importlib.import_module(MOD_A), importlib.import_module(MOD_B)

    def _run(self, mod):
        out = subprocess.run([sys.executable, "-c", RUN_SCRIPT, self.store, self.mods, mod],
                             env=dict(os.environ), capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        return json.loads(out.stdout.strip().splitlines()[-1])

    def test_same_name_same_shape_classes_get_different_keys(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        a, b = self._import()
        s = exe_reuse.Store(self.store, max_bytes=-1)
        sa = a.State(jnp.ones(4), jnp.zeros(3))
        sb = b.State(jnp.ones(4), jnp.zeros(3))
        step = jax.jit(lambda st: st.replace(x=st.x + 1.0))
        ta, tb = step.trace(sa), step.trace(sb)
        # the premise: the printed structures are identical
        self.assertEqual(str(ta.in_tree), str(tb.in_tree))
        ka, why_a = s.key_for(ta, jax.tree_util.tree_leaves((sa,)), step, (sa,))
        kb, why_b = s.key_for(tb, jax.tree_util.tree_leaves((sb,)), step, (sb,))
        self.assertEqual((why_a, why_b), ([], []))
        self.assertNotEqual(ka, kb)
        self.assertEqual(exe_reuse._node_types(ta.in_tree), ["%s.State" % MOD_A])
        self.assertEqual(exe_reuse._node_types(tb.in_tree), ["%s.State" % MOD_B])
        self.assertFalse(exe_reuse._same_tree(ta.in_tree, tb.in_tree))
        self.assertTrue(exe_reuse._same_tree(ta.in_tree, step.trace(sa).in_tree))

    def test_output_structure_types_are_in_the_key(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        a, b = self._import()
        s = exe_reuse.Store(self.store, max_bytes=-1)
        x = jnp.ones(4)
        fa = jax.jit(lambda x: a.State(x * 2.0, x[:3]))
        fb = jax.jit(lambda x: b.State(x * 2.0, x[:3]))
        ka, _ = s.key_for(fa.trace(x), [x], fa, (x,))
        kb, _ = s.key_for(fb.trace(x), [x], fb, (x,))
        self.assertNotEqual(ka, kb)

    def test_never_cross_loads_and_each_class_hits_its_own(self):
        first_a = self._run(MOD_A)
        self.assertEqual(first_a["status"], "compiled_and_stored", first_a)
        first_b = self._run(MOD_B)
        # with one store and the old key, this start loaded MOD_A's executable
        self.assertEqual(first_b["status"], "compiled_and_stored", first_b)
        self.assertNotEqual(first_a["key"], first_b["key"])
        again_a, again_b = self._run(MOD_A), self._run(MOD_B)
        for first, again, mod in ((first_a, again_a, MOD_A), (first_b, again_b, MOD_B)):
            self.assertEqual(again["status"], "hit", again)
            self.assertEqual(again["key"], first["key"])
            self.assertEqual(again["out_type"], "%s.State" % mod)
            self.assertEqual(again["x"], again["plain"])
            self.assertEqual(again["x"], first["x"])

    def test_stored_file_is_refused_for_the_other_class(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        key_a = self._run(MOD_A)["key"]
        a, b = self._import()
        step = jax.jit(lambda st: st.replace(x=jnp.tanh(st.x) * 2.0 + st.y.sum()))
        tb = step.trace(b.State(jnp.linspace(-1.0, 1.0, 4), jnp.arange(3.0)))
        ta = step.trace(a.State(jnp.linspace(-1.0, 1.0, 4), jnp.arange(3.0)))
        s = exe_reuse.Store(self.store, max_bytes=-1)
        compiled, status, reason = s._load(key_a, tb.in_tree)
        self.assertIsNone(compiled)
        self.assertEqual((status, reason), ("refused", "stored input structure differs"))
        compiled, status, _ = s._load(key_a, ta.in_tree)
        self.assertIsNotNone(compiled)
        self.assertEqual(status, "hit")
        # the prefetch path: the thread reads without a structure, the claim compares
        import threading
        compiled, itree, status, _ = s._read(key_a)
        self.assertEqual(status, "hit")
        done = threading.Event()
        done.set()
        s._pre[key_a] = {"done": done, "compiled": compiled, "itree": itree, "load_s": 0.0}
        rec = {}
        self.assertIsNone(s._claim(key_a, tb.in_tree, rec))
        self.assertEqual(rec["prefetch_status"], "refused: stored input structure differs")
        s._pre[key_a] = {"done": done, "compiled": compiled, "itree": itree, "load_s": 0.0}
        rec = {}
        self.assertIsNotNone(s._claim(key_a, ta.in_tree, rec))
        self.assertEqual(rec["prefetch_status"], "used")

    def test_builtin_containers_add_nothing(self):
        import jax
        from vmaxrl import exe_reuse
        t = jax.tree_util.tree_structure(((1, [2, None]), {"a": 3, "b": (4,)}))
        self.assertEqual(exe_reuse._node_types(t), [])


if __name__ == "__main__":
    unittest.main()
