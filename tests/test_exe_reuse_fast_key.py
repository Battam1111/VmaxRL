"""Work order SU1 (d): keying a program without tracing it (GRID_EXE_REUSE_FAST_KEY), on by default
since work order SU2 (0 turns it off).

The traced key (exe_reuse.Store.key_for) is a function of the program.  The key without tracing
is a function of what the program is BUILT FROM (exe_reuse.fast_context_parts), so a missing
input would load an old program and compute wrong numbers silently.  These tests are the
evidence the work order asks for:

  TestFastKeyContext   every kind of input moves the key: each RunCfg field, the
                       hyperparameters, the lanes, the environment's constructor values, its
                       simulator settings and model arrays, the family and its state, the
                       environment variables and facts the traced key reads, the library's and
                       the dependencies' sources (a changed source file), their versions; per
                       program, its name and every argument's structure, shape, dtype, weak type
                       and sharding.  Settings that only say WHERE things are kept do not move
                       it.  Only the library's own families and environments are eligible, and
                       state that is not plain data makes a run ineligible.
  TestFastKeyEndToEnd  engine.run on brax halfcheetah (positional backend) with sac, each run a
                       new process: reuse off; key without tracing on with an empty store (every
                       program traced, its alias written); on again (every program loaded
                       WITHOUT tracing); check mode (every program traced, every alias agrees).
                       Every program output at every call and everything the run writes are the
                       same bits in all four.
  TestCheckMode        the check mode catches a missing input: two different programs given the
                       same fast key; on, the second would get the first's executable (shown);
                       check reports the mismatch and the traced key replaces the alias.

Work order SU2 made the code and environment parts of the key mechanical:

  TestFastKeyEnvironment  every environment variable of this process moves the key, and so does
                       a new one; only the listed session, location and switch variables do not;
                       sys.path moves it, the current directory as such does not; no value is
                       written anywhere.
  TestManifest         an alias names a manifest of every loaded module file; an untraced load
                       needs it to hold.  A one-byte change of a module's file, a module that is
                       not in it, another Python, an alias without a manifest: each is traced
                       instead.  And for EVERY file of a real manifest, a change of that file
                       alone stops the untraced load and names the file.
  TestHashSeedAndOrder  engine.run in new processes under PYTHONHASHSEED 0, 1 and random, the
                       writer and the readers in two orders: every check agrees, every untraced
                       load hits, and every program output and everything written are the same
                       bits.
  TestUntracedLoadThenScan  on the jax 0.12 stack: alias written, a new process loads without
                       tracing, and a program traced right after carries the loaded outputs
                       through a scan; same bits as plain jax.
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _have_brax():
    try:
        import brax  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestFastKeyContext(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from vmaxrl import envs
        cls.env = envs.BraxEnv("halfcheetah", backend="positional", ep_len=1000)

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_fast_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    @staticmethod
    def _sac():
        from vmaxrl import algos
        return algos.SACAdapter()

    def _base(self):
        from vmaxrl.api import LaneSpec, RunCfg
        return dict(algo=self._sac(), env=self.env, lanes=LaneSpec(seeds=[0, 1]),
                    cfg=RunCfg(total_steps=10496, n_envs_per_lane=256, eval_every=10496,
                               eval_episodes=2, allow_cpu=True),
                    hp=dict(target_ent_offset=1.0))

    def _ctx(self, environ=None, **kw):
        """(context hex or None, the store's fast_key record) for _base() updated by kw."""
        from vmaxrl import exe_reuse
        a = self._base()
        a.update(kw)
        env = dict(os.environ, **{exe_reuse.ENV_FAST_KEY: "1"})
        env.update(environ or {})
        with mock.patch.dict(os.environ, env, clear=True):
            s = exe_reuse.Store(self.dir)
            s.set_fast_context(a["algo"], a["env"], a["lanes"], a["cfg"], a["hp"])
        return s._fast_static, s.config()["fast_key"]

    def test_on_by_default(self):
        # work order SU2: on by default (its pre-registered gate passed); 0 turns it off
        from vmaxrl import exe_reuse
        env = {k: v for k, v in os.environ.items() if k != exe_reuse.ENV_FAST_KEY}
        with mock.patch.dict(os.environ, env, clear=True):
            s = exe_reuse.Store(self.dir)
            a = self._base()
            s.set_fast_context(a["algo"], a["env"], a["lanes"], a["cfg"], a["hp"])
        self.assertEqual(s.config()["fast_key"]["mode"], "on")
        self.assertIsNotNone(s._fast_static)
        for off in ("0", "off"):
            with mock.patch.dict(os.environ, dict(env, **{exe_reuse.ENV_FAST_KEY: off}), clear=True):
                s = exe_reuse.Store(self.dir)
                a = self._base()
                s.set_fast_context(a["algo"], a["env"], a["lanes"], a["cfg"], a["hp"])
            self.assertEqual(s.config()["fast_key"]["mode"], "off")
            self.assertIsNone(s._fast_static)
        with mock.patch.dict(os.environ, {exe_reuse.ENV_FAST_KEY: "maybe"}):
            with self.assertRaises(ValueError):
                exe_reuse.Store(self.dir)

    def test_eligible_and_stable(self):
        k1, rec = self._ctx()
        self.assertTrue(rec["eligible"], rec)
        self.assertEqual(len(k1), 64)
        k2, _ = self._ctx()
        self.assertEqual(k1, k2)
        # where things are kept, and the other reuse switches, do not move it
        k3, _ = self._ctx(environ={"GRID_EXE_REUSE_DIR": "/elsewhere", "GRID_CACHE_DIR": "/x",
                                   "GRID_EXE_REUSE_PREFETCH": "0",
                                   "JAX_COMPILATION_CACHE_DIR": "/y"})
        self.assertEqual(k1, k3)

    def test_every_configuration_input_moves_the_key(self):
        import dataclasses
        from vmaxrl import algos_ppo, envs
        from vmaxrl.api import LaneSpec, RunCfg
        base, _ = self._ctx()
        keys = {"base": base}
        cfg0 = self._base()["cfg"]
        fields = [f.name for f in dataclasses.fields(RunCfg)] if dataclasses.is_dataclass(RunCfg) \
            else sorted(vars(cfg0))
        for name in fields:
            v = getattr(cfg0, name)
            if isinstance(v, bool):
                nv = not v
            elif isinstance(v, int):
                nv = v + 1
            elif isinstance(v, float):
                nv = v * 2 + 1
            elif isinstance(v, str):
                nv = v + "_x"
            elif isinstance(v, tuple):
                nv = v + (7,)
            elif v is None:
                nv = 3
            else:
                self.fail("RunCfg.%s is a %s; extend this test" % (name, type(v)))
            c = copy.copy(cfg0)
            setattr(c, name, nv)
            keys["cfg." + name] = self._ctx(cfg=c)[0]
        keys["hp value"] = self._ctx(hp=dict(target_ent_offset=2.0))[0]
        keys["hp added"] = self._ctx(hp=dict(target_ent_offset=1.0, target_entropy=-3.0))[0]
        keys["seeds"] = self._ctx(lanes=LaneSpec(seeds=[0, 2]))[0]
        keys["lane hp"] = self._ctx(lanes=LaneSpec(seeds=[0, 1],
                                                   traced_hp_grid={"explore_scale": [1.0, 1.3]}))[0]
        keys["ep_len"] = self._ctx(env=envs.BraxEnv("halfcheetah", backend="positional",
                                                    ep_len=500))[0]
        keys["env id"] = self._ctx(env=envs.BraxEnv("hopper", backend="positional",
                                                    ep_len=1000))[0]
        e = copy.copy(self.env)
        e._env = copy.copy(self.env._env)
        e._env._n_frames = self.env._env._n_frames + 1
        keys["simulator setting"] = self._ctx(env=e)[0]
        e = copy.copy(self.env)
        e._env = copy.copy(self.env._env)
        e._env.sys = self.env._env.sys.replace(gravity=self.env._env.sys.gravity * 1.01)
        keys["model array"] = self._ctx(env=e)[0]
        keys["family"] = self._ctx(algo=algos_ppo.PPOAdapter(),
                                   hp=dict(target_ent_offset=1.0))[0]
        a = self._sac()
        a._explore_axis = True
        keys["family state"] = self._ctx(algo=a)[0]
        keys["XLA_FLAGS"] = self._ctx(environ={"XLA_FLAGS": os.environ.get("XLA_FLAGS", "")
                                               + " --xla_cpu_enable_fast_math=false"})[0]
        keys["GRID setting"] = self._ctx(environ={"GRID_COMMAND_BUFFERS": "0"})[0]
        for name, k in keys.items():
            self.assertIsNotNone(k, name)
        dup = {}
        for name, k in keys.items():
            dup.setdefault(k, []).append(name)
        self.assertEqual([v for v in dup.values() if len(v) > 1], [], "inputs that did not move the key")
        print("\n[fast key] %d inputs varied one at a time, %d distinct keys" % (len(keys), len(dup)))

    def test_facts_versions_and_sources_move_the_key(self):
        from vmaxrl import exe_reuse
        base, _ = self._ctx()
        real_facts = exe_reuse._environment_facts
        moved = {}

        def facts_with(i, k, v):
            def f():
                out = list(real_facts())
                out[i] = dict(out[i], **{k: v}) if isinstance(out[i], dict) else v
                return tuple(out)
            return f
        for label, i, k, v in (("device kind", 0, "device_kind", "another card"),
                               ("jax version", 0, "jax", "0.0.1"),
                               ("jaxlib version", 0, "jaxlib", "0.0.1"),
                               ("platform", 0, "platform", "tpu"),
                               ("device count", 0, "device_count", 9),
                               ("compile options", 2, None, "other"),
                               ("jax config", 3, "jax_enable_x64", "True")):
            with mock.patch.object(exe_reuse, "_environment_facts", facts_with(i, k, v)):
                moved[label] = self._ctx()[0]
        real_digest, real_version = exe_reuse._tree_digest, exe_reuse._dist_version
        roots = {"vmaxrl": exe_reuse._PKG}
        for name in ("brax", "mujoco", "flax", "optax", "chex"):
            roots[name] = exe_reuse._module_dir(name)
        # chex is no dependency of the jax 0.12 stack (flax 0.12.12 and optax 0.2.9 do not
        # pull it in): a library that is not installed is keyed as "absent" and its source
        # cannot be varied.  The others are required here.
        for name in ("vmaxrl", "brax", "mujoco", "flax", "optax"):
            self.assertIsNotNone(roots[name], name)
        for name, root in roots.items():
            if root is None:
                print("\n[fast key] source of %s: not installed, not varied" % name)
                continue

            def digest(r, s, root=root):
                return "changed" if r == root else real_digest(r, s)
            with mock.patch.object(exe_reuse, "_tree_digest", digest):
                moved["source of " + name] = self._ctx()[0]
        for name in ("brax", "mujoco", "flax", "optax", "chex", "numpy", "ml_dtypes"):
            def version(n, name=name):
                return "9.9.9" if n == name else real_version(n)
            with mock.patch.object(exe_reuse, "_dist_version", version):
                moved["version of " + name] = self._ctx()[0]
        for label, k in moved.items():
            self.assertNotEqual(k, base, label)
            self.assertIsNotNone(k, label)
        self.assertEqual(len(set(moved.values())), len(moved), moved)

    def test_a_changed_source_file_changes_the_digest(self):
        """The digest the key uses for the library: a copy of the package, then one comment line
        appended to engine.py (where donation and every program are written), then one new file."""
        from vmaxrl import exe_reuse
        root = os.path.join(self.dir, "pkg")
        shutil.copytree(exe_reuse._PKG, root, ignore=shutil.ignore_patterns("__pycache__"))
        d0 = exe_reuse._tree_digest(root, (".py",))
        exe_reuse._DIGESTS.clear()
        self.assertEqual(exe_reuse._tree_digest(root, (".py",)), d0)
        with open(os.path.join(root, "engine.py"), "ab") as f:
            f.write(b"# one more line\n")
        exe_reuse._DIGESTS.clear()
        d1 = exe_reuse._tree_digest(root, (".py",))
        fd, _new = tempfile.mkstemp(suffix=".py", dir=root)
        with os.fdopen(fd, "wb") as f:
            f.write(b"X = 1\n")
        exe_reuse._DIGESTS.clear()
        d2 = exe_reuse._tree_digest(root, (".py",))
        exe_reuse._DIGESTS.clear()
        self.assertEqual(len({d0, d1, d2}), 3)

    def test_the_call_signature_moves_the_program_key(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl import exe_reuse
        s = exe_reuse.Store(self.dir)
        s._fast_static = "0" * 64

        def sig(*args):
            # what exe_reuse._Reusing.__call__ computes
            leaves, tree = jax.tree_util.tree_flatten(args)
            return (tree, tuple((x.shape, x.dtype, getattr(x, "weak_type", None),
                                 getattr(x, "sharding", None)) if hasattr(x, "shape")
                                else ("py", repr(x)) for x in leaves))
        x = jnp.ones((4, 3), jnp.float32)
        weak, strong = jnp.asarray(2.0), jnp.asarray(2.0, jnp.float32)
        self.assertNotEqual(weak.weak_type, strong.weak_type)
        base_sig = sig(x, x)
        other_sharding = (base_sig[0], tuple((a[0], a[1], a[2], "another sharding")
                                             for a in base_sig[1]))
        keys = {
            "base": s._fast_key("p", base_sig),
            "name": s._fast_key("q", base_sig),
            "shape": s._fast_key("p", sig(x, jnp.ones((4, 4), jnp.float32))),
            "dtype": s._fast_key("p", sig(x, jnp.ones((4, 3), jnp.int32))),
            "structure": s._fast_key("p", sig((x, x))),
            "weak scalar": s._fast_key("p", sig(x, weak)),
            "strong scalar": s._fast_key("p", sig(x, strong)),
            "python value 3": s._fast_key("p", sig(x, 3)),
            "python value 4": s._fast_key("p", sig(x, 4)),
            "sharding": s._fast_key("p", other_sharding),
        }
        self.assertEqual(s._fast_key("p", sig(x, x)), keys["base"])
        self.assertEqual(len(set(keys.values())), len(keys), keys)
        other = exe_reuse.Store(self.dir)
        other._fast_static = "1" * 64
        self.assertNotEqual(other._fast_key("p", base_sig), keys["base"])

    def test_ineligible_runs_are_traced(self):
        from vmaxrl import algos
        sys.path.insert(0, HERE)
        try:
            import test_engine_drives_every_family as G
        finally:
            sys.path.remove(HERE)
        k, rec = self._ctx(env=G._ToyEnv())
        self.assertIsNone(k)
        self.assertIn("not one of the library's environments", rec["reason"])

        class MySAC(algos.SACAdapter):
            pass
        k, rec = self._ctx(algo=MySAC())
        self.assertIsNone(k)
        self.assertIn("not one of the library's families", rec["reason"])
        a = self._sac()
        a.hook = lambda x: x
        k, rec = self._ctx(algo=a)
        self.assertIsNone(k)
        self.assertIn("not plain data", rec["reason"])
        e = copy.copy(self.env)
        e.extra = object()
        k, rec = self._ctx(env=e)
        self.assertIsNone(k)
        self.assertIn("not plain data", rec["reason"])
        with mock.patch.object(algos, "_SAC", json):
            k, rec = self._ctx()
        self.assertIsNone(k)
        self.assertIn("outside the library", rec["reason"])


CHILD = r"""
import hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
mode, store, work = sys.argv[2], sys.argv[3], sys.argv[4]
import numpy as np
import jax
from vmaxrl import ENGINE_VERSION, engine, exe_reuse, registry
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink


def feed(h, tree):
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    h.update(str(treedef).encode())
    for x in leaves:
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            a = np.asarray(x)
            h.update(("%s%s|" % (a.dtype, a.shape)).encode())
            h.update(a.tobytes())
        else:
            h.update(("%r|" % (x,)).encode())


class Recorder(object):
    def __init__(self, inner):
        self.inner, self.h, self.calls = inner, hashlib.sha256(), 0

    def prefetch(self, hint):
        if self.inner is not None:
            self.inner.prefetch(hint)

    def set_fast_context(self, *a):
        if self.inner is not None:
            self.inner.set_fast_context(*a)

    def wrap(self, f, name):
        g = f if self.inner is None else self.inner.wrap(f, name)

        def call(*a, **k):
            out = g(*a, **k)
            self.calls += 1
            self.h.update(name.encode())
            feed(self.h, out)
            return out
        return call

    def config(self):
        return self.inner.config() if self.inner is not None else {"enabled": False}

    def records(self):
        return self.inner.records() if self.inner is not None else {"enabled": False}


class Sink(LocalDirSink):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.h = hashlib.sha256()

    def lane_log(self, lane, step, metrics):
        keep = {k: v for k, v in metrics.items() if k not in ("fps_perlane", "wall_s", "_line")}
        self.h.update(("log %d %d %s|" % (lane, step, json.dumps(keep, sort_keys=True, default=str))).encode())
        super().lane_log(lane, step, metrics)

    def lane_ckpt(self, lane, tag, payload):
        self.h.update(("ckpt %d %s|" % (lane, tag)).encode())
        feed(self.h, payload)
        super().lane_ckpt(lane, tag, payload)

    def lane_final(self, lane, rec):
        keep = {k: v for k, v in rec.items() if k not in ("wall_s", "throughput")}
        self.h.update(("final %d %s|" % (lane, json.dumps(keep, sort_keys=True, default=str))).encode())
        super().lane_final(lane, rec)


real = exe_reuse.from_option
made = []
exe_reuse.from_option = lambda opt: made.append(Recorder(real(opt))) or made[-1]
registry.load_builtins(overwrite=True)
env = registry.get_env("brax", env_id="halfcheetah", backend="positional", ep_len=1000)
algo = registry.get_algo("sac")
sink = Sink(work, engine_ver=ENGINE_VERSION)
engine.run(algo, env, LaneSpec(seeds=[0, 1]),
           RunCfg(total_steps=10496, n_envs_per_lane=256, eval_every=10496, eval_episodes=2,
                  ckpt_policy="final", log_every_iters=100000, allow_cpu=True),
           sink, hp=dict(target_ent_offset=1.0), exe_reuse=(False if mode == "off" else store))
r = made[-1]
recs = r.records()
print("FK " + json.dumps({
    "programs": r.h.hexdigest(), "sink": sink.h.hexdigest(), "calls": r.calls,
    "fast": recs.get("fast_key"),
    "records": [{"name": p["name"], "status": p["status"], "fast": p.get("fast"),
                 "traced": "trace_s" in p, "fast_key": p.get("fast_key"), "key": p.get("key"),
                 "manifest_check": p.get("manifest_check")}
                for p in recs.get("programs", [])]}, sort_keys=True))
"""


@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestFastKeyEndToEnd(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_fast_e2e_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _run(self, mode, k, extra=None, store="store"):
        from vmaxrl import exe_reuse
        env = dict(os.environ)
        env[exe_reuse.ENV_FAST_KEY] = {"off": "0", "traced": "0", "on": "1", "check": "check"}[mode]
        env.update(extra or {})
        p = subprocess.run([sys.executable, "-c", CHILD, HERE, mode, os.path.join(self.dir, store),
                            os.path.join(self.dir, "run%d" % k)], env=env, capture_output=True,
                           text=True, timeout=3600)
        self.assertEqual(p.returncode, 0, "run %d (%s): %s" % (k, mode, p.stderr[-3000:]))
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("FK ")]
        self.assertEqual(len(line), 1, p.stdout[-2000:])
        return json.loads(line[0][3:])

    def test_without_tracing_gives_the_same_bits(self):
        runs = [self._run(m, k) for k, m in enumerate(("off", "on", "on", "check"))]
        ref = runs[0]
        for k, r in enumerate(runs[1:], 1):
            self.assertEqual(r["calls"], ref["calls"], k)
            self.assertEqual(r["programs"], ref["programs"], "run %d: a program output differs" % k)
            self.assertEqual(r["sink"], ref["sink"], "run %d: what the run wrote differs" % k)
            self.assertTrue(r["fast"]["eligible"], r["fast"])
        first, second, check = runs[1]["records"], runs[2]["records"], runs[3]["records"]
        self.assertGreaterEqual(len(first), 8, first)
        self.assertEqual({p["status"] for p in first}, {"compiled_and_stored"}, first)
        self.assertTrue(all(p["fast"] == "alias_written" and p["traced"] for p in first), first)
        self.assertEqual([(p["name"], p["status"], p["fast"], p["traced"]) for p in second],
                         [(p["name"], "hit", "hit_without_trace", False) for p in first], second)
        self.assertEqual([(p["name"], p["fast"], p["traced"]) for p in check],
                         [(p["name"], "agrees", True) for p in first], check)
        # one traced key per fast key, the same in every process
        self.assertEqual([(p["fast_key"], p["key"]) for p in check],
                         [(p["fast_key"], p["key"]) for p in first])
        self.assertEqual([p["fast_key"] for p in second], [p["fast_key"] for p in first])
        mapping = {}
        for p in first + check:
            mapping.setdefault(p["fast_key"], set()).add(p["key"])
        self.assertEqual([k for k, v in mapping.items() if len(v) != 1], [], mapping)
        print("\n[fast key e2e] %d programs: traced and stored, then loaded without tracing, "
              "then checked (all agree); bits: off == on x2 == check" % len(first))
        fk = runs[2]["fast"]
        print("[fast key e2e] manifest: %s files; written in %.3f s (first run), checked in "
              "%.3f s (second run, %s bytes read)"
              % (runs[1]["fast"].get("manifest_files"), runs[1]["fast"].get("manifest_write_s", 0),
                 fk.get("manifest_check_s", 0), fk.get("manifest_bytes_read", 0)))


@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestHashSeedAndOrder(unittest.TestCase):
    """Work order SU2, item 3: the traced program does not depend on PYTHONHASHSEED (which is
    why it is not in the fast key), whichever process writes the alias and in whichever order
    the others come."""

    setUp = TestFastKeyEndToEnd.__dict__["setUp"]
    _run = TestFastKeyEndToEnd.__dict__["_run"]

    def _same(self, runs, ref):
        for k, r in enumerate(runs):
            self.assertEqual(r["calls"], ref["calls"], k)
            self.assertEqual(r["programs"], ref["programs"], "run %d: a program output differs" % k)
            self.assertEqual(r["sink"], ref["sink"], "run %d: what the run wrote differs" % k)
            self.assertTrue(r["fast"]["eligible"], r["fast"])

    def test_hash_seed_and_order(self):
        seq = {"A": [("on", "0"), ("on", "1"), ("check", "random")],
               "B": [("on", "random"), ("check", "1"), ("check", "0"), ("on", "0")]}
        k = 0
        out = {}
        for order, steps in sorted(seq.items()):
            runs = []
            for mode, seed in steps:
                runs.append(self._run(mode, k, {"PYTHONHASHSEED": seed}, store="store_" + order))
                k += 1
            out[order] = runs
            first = runs[0]["records"]
            self.assertGreaterEqual(len(first), 8, first)
            self.assertTrue(all(p["fast"] == "alias_written" for p in first), first)
            for (mode, seed), r in list(zip(steps, runs))[1:]:
                want = "hit_without_trace" if mode == "on" else "agrees"
                self.assertEqual([(p["name"], p["fast"]) for p in r["records"]],
                                 [(p["name"], want) for p in first],
                                 "order %s, %s under PYTHONHASHSEED=%s" % (order, mode, seed))
                if mode == "check":
                    self.assertEqual([p["key"] for p in r["records"]], [p["key"] for p in first])
        self._same(out["A"] + out["B"], out["A"][0])
        print("\n[SU2 item 3] orders A (writer seed 0) and B (writer seed random): %d processes, "
              "every check agrees, every untraced load hits, same bits"
              % (len(out["A"]) + len(out["B"])))


class TestCheckMode(unittest.TestCase):
    """The danger the check mode exists for, made on purpose: two different programs under one
    fast key (as if an input that tells them apart were missing from the key)."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_fast_chk_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _store(self, mode):
        from vmaxrl import exe_reuse
        with mock.patch.dict(os.environ, {exe_reuse.ENV_FAST_KEY: mode}):
            s = exe_reuse.Store(self.dir, max_bytes=-1)
        s._fast_static = "f" * 64          # the same context for both programs: the omission
        return s

    def test_check_mode_catches_a_missing_input(self):
        import jax
        import jax.numpy as jnp
        f1 = jax.jit(lambda x: jnp.sin(x) * 2.0)
        f2 = jax.jit(lambda x: jnp.sin(x) * 3.0)
        x = jnp.linspace(0.0, 1.0, 8)
        want1, want2 = np.asarray(f1(x)).tobytes(), np.asarray(f2(x)).tobytes()
        s1 = self._store("on")
        self.assertEqual(np.asarray(s1.wrap(f1, "p")(x)).tobytes(), want1)
        self.assertEqual(s1.records()["programs"][0]["fast"], "alias_written")
        s2 = self._store("on")
        wrong = np.asarray(s2.wrap(f2, "p")(x)).tobytes()
        self.assertEqual(s2.records()["programs"][0]["fast"], "hit_without_trace")
        self.assertEqual(wrong, want1, "on: f2 got f1's executable, the silent error")
        s3 = self._store("check")
        self.assertEqual(np.asarray(s3.wrap(f2, "p")(x)).tobytes(), want2)
        rec = s3.records()["programs"][0]
        self.assertTrue(rec["fast"].startswith("MISMATCH"), rec)
        self.assertEqual(s3.records()["fast_key"].get("mismatches"), 1)
        s4 = self._store("on")
        self.assertEqual(np.asarray(s4.wrap(f2, "p")(x)).tobytes(), want2,
                         "the traced key replaced the alias")


@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestFastKeyEnvironment(unittest.TestCase):
    """Work order SU2, item 2: every environment variable is in the key but a justified few."""

    setUpClass = TestFastKeyContext.__dict__["setUpClass"]
    setUp = TestFastKeyContext.__dict__["setUp"]
    _sac = TestFastKeyContext.__dict__["_sac"]
    _base = TestFastKeyContext.__dict__["_base"]
    _ctx = TestFastKeyContext.__dict__["_ctx"]

    def _excluded(self):
        from vmaxrl import exe_reuse
        return (set(exe_reuse._FAST_ENV_EXCLUDE) | set(exe_reuse._ENV_EXCLUDE)
                | set(exe_reuse._FAST_ENV_SESSION))

    def test_every_variable_moves_the_key(self):
        base, rec = self._ctx()
        self.assertTrue(rec["eligible"], rec)
        names = sorted(n for n in os.environ if n not in self._excluded())
        self.assertGreater(len(names), 3, names)
        same = [n for n in names
                if self._ctx(environ={n: os.environ[n] + "_su2"})[0] in (base, None)]
        self.assertEqual(same, [], "variables that do not move the key")
        self.assertNotEqual(self._ctx(environ={"SU2_A_NEW_VARIABLE": "1"})[0], base)
        self.assertNotEqual(self._ctx(environ={"PATH": "/su2:" + os.environ.get("PATH", "")})[0],
                            base)
        print("\n[SU2 item 2] %d environment variables of this process each move the key; "
              "%d names excluded" % (len(names), len(self._excluded())))

    def test_only_the_listed_variables_do_not(self):
        from vmaxrl import exe_reuse
        base, _ = self._ctx()
        values = {exe_reuse.ENV_FAST_KEY: "check", exe_reuse.ENV_MAX_BYTES: "123456789",
                  exe_reuse.ENV_PREFETCH: "0", "JAX_COMPILATION_CACHE_MAX_SIZE": "123"}
        moved = []
        for n in sorted(self._excluded()):
            for v in ([values[n]] if n in values else ["su2_a", "su2_b"]):
                if self._ctx(environ={n: v})[0] != base:
                    moved.append(n)
        self.assertEqual(moved, [])
        gone = {n: v for n, v in os.environ.items() if n in exe_reuse._FAST_ENV_SESSION}
        if gone:
            env = {n: v for n, v in os.environ.items() if n not in gone}
            env[exe_reuse.ENV_FAST_KEY] = "1"
            with mock.patch.dict(os.environ, env, clear=True):
                s = exe_reuse.Store(self.dir)
                a = self._base()
                s.set_fast_context(a["algo"], a["env"], a["lanes"], a["cfg"], a["hp"])
            self.assertEqual(s._fast_static, base, "removing the session variables")
        for n, why in exe_reuse._FAST_ENV_SESSION.items():
            self.assertTrue(isinstance(why, str) and len(why) > 10, n)

    def test_sys_path_moves_the_key_the_current_directory_does_not(self):
        base, _ = self._ctx()
        with mock.patch.object(sys, "path", list(sys.path) + ["/su2/elsewhere"]):
            self.assertNotEqual(self._ctx()[0], base)
        here = os.getcwd()
        keys = []
        for d in (self.dir, tempfile.gettempdir()):
            os.chdir(d)
            try:
                with mock.patch.object(sys, "path", [""] + list(sys.path)):
                    keys.append(self._ctx()[0])
                with mock.patch.object(sys, "path", [os.getcwd()] + list(sys.path)):
                    keys.append(self._ctx()[0])
            finally:
                os.chdir(here)
        self.assertEqual(len(set(keys)), 1, keys)

    def test_no_value_is_written(self):
        from vmaxrl import exe_reuse
        secret = "su2-value-that-must-not-be-written-0123456789"
        with mock.patch.dict(os.environ, {exe_reuse.ENV_FAST_KEY: "1", "SU2_SECRET": secret}):
            s = exe_reuse.Store(self.dir)
            a = self._base()
            s.set_fast_context(a["algo"], a["env"], a["lanes"], a["cfg"], a["hp"])
        self.assertTrue(s._fast_static)
        self.assertNotIn(secret, json.dumps(s.config(), default=str))
        self.assertNotIn(secret, json.dumps(s.records(), default=str))
        for root, _d, files in os.walk(self.dir):
            for f in files:
                with open(os.path.join(root, f), "rb") as fh:
                    self.assertNotIn(secret.encode(), fh.read(), f)


class TestManifest(unittest.TestCase):
    """Work order SU2, item 1: the code part of the key, mechanically.  An alias names a
    manifest of every loaded module file; a program is loaded without tracing only if it holds."""

    def setUp(self):
        import uuid
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_fast_man_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.mods = os.path.join(self.dir, "mods")
        os.makedirs(self.mods)
        self.name = "su2_tmp_mod_" + uuid.uuid4().hex[:8]
        self.mod_path = os.path.join(self.mods, self.name + ".py")
        with open(self.mod_path, "w") as f:
            f.write("SCALE = 2.0\n")
        sys.path.insert(0, self.mods)
        self.addCleanup(sys.path.remove, self.mods)
        self.added = [self.name]
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in self.added])
        import importlib
        self.mod = importlib.import_module(self.name)
        self.store_dir = os.path.join(self.dir, "store")

    def _store(self, mode="on"):
        from vmaxrl import exe_reuse
        with mock.patch.dict(os.environ, {exe_reuse.ENV_FAST_KEY: mode}):
            s = exe_reuse.Store(self.store_dir, max_bytes=-1)
        s._fast_static = "e" * 64
        return s

    def _f(self):
        import jax
        import jax.numpy as jnp
        mod = self.mod
        return jax.jit(lambda x: jnp.sin(x) * mod.SCALE), jnp.linspace(0.0, 1.0, 8)

    def _call(self, mode="on"):
        f, x = self._f()
        s = self._store(mode)
        out = np.asarray(s.wrap(f, "p")(x)).tobytes()
        return s, s.records()["programs"][0], out

    def _manifest(self, s):
        from vmaxrl import exe_reuse
        d = os.path.join(self.store_dir, exe_reuse.FAST, exe_reuse.MANIFESTS)
        names = sorted(os.listdir(d))
        self.assertTrue(names)
        docs = {}
        for n in names:
            with open(os.path.join(d, n), "rb") as fh:
                docs[n[:-5]] = json.loads(fh.read().decode("utf-8"))
        return docs

    def _alias_manifest(self, rec):
        from vmaxrl import exe_reuse
        with open(os.path.join(self.store_dir, exe_reuse.FAST, rec["fast_key"] + ".json")) as fh:
            return json.load(fh).get("manifest")

    def test_written_and_holds(self):
        import jax
        from vmaxrl import exe_reuse
        s1, r1, want = self._call()
        self.assertEqual(r1["fast"], "alias_written")
        man = self._alias_manifest(r1)
        files = self._manifest(s1)[man]["files"]
        self.assertIn(os.path.abspath(self.mod_path), files)
        self.assertIn(os.path.abspath(exe_reuse.__file__), files)
        self.assertIn(os.path.abspath(jax.__file__), files)
        self.assertTrue(any(p.endswith((".so", ".pyd", ".dylib")) for p in files),
                        "compiled extension modules are in it")
        self.assertFalse(any(exe_reuse._is_stdlib(p) for p in files))
        modules = self._manifest(s1)[man]["modules"]
        self.assertEqual(modules[self.name], os.path.abspath(self.mod_path))
        self.assertEqual(modules["vmaxrl.exe_reuse"], os.path.abspath(exe_reuse.__file__))
        s2, r2, got = self._call()
        self.assertEqual((r2["fast"], r2["manifest_check"]), ("hit_without_trace", "holds"), r2)
        self.assertEqual(got, want)
        self.assertIn("manifest_check_s", s2.records()["fast_key"])

    def test_a_one_byte_change_is_traced(self):
        self._call()
        st = os.stat(self.mod_path)
        with open(self.mod_path, "w") as f:
            f.write("SCALE = 3.0\n")                 # the same size
        os.utime(self.mod_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        self.assertEqual(os.stat(self.mod_path).st_size, st.st_size)
        _s, r, _ = self._call()
        self.assertNotIn("hit_without_trace", r["fast"])
        self.assertIn("trace_s", r)
        self.assertEqual(r["manifest_check"],
                         "stale: file %s changed" % os.path.abspath(self.mod_path))
        self.assertEqual(r["fast"], "agrees; manifest renewed")
        _s, r, _ = self._call()
        self.assertEqual(r["fast"], "hit_without_trace", "the renewed manifest holds")

    def test_a_module_not_in_it_is_traced(self):
        import importlib
        self._call()
        self.assertEqual(self._call()[1]["fast"], "hit_without_trace")
        other = self.name + "_b"
        with open(os.path.join(self.mods, other + ".py"), "w") as f:
            f.write("X = 1\n")
        self.added.append(other)
        importlib.import_module(other)
        _s, r, _ = self._call()
        self.assertIn("trace_s", r)
        self.assertTrue(r["manifest_check"].startswith("stale: the loaded module %s (" % other), r)

    def test_another_python_and_an_old_alias_are_traced(self):
        from vmaxrl import exe_reuse
        _s, r1, _ = self._call()
        with mock.patch.object(exe_reuse, "_python_id", lambda: "another python"):
            _s, r, _ = self._call()
        self.assertIn("trace_s", r)
        self.assertIn("Python", r["manifest_check"])
        p = os.path.join(self.store_dir, exe_reuse.FAST, r1["fast_key"] + ".json")
        with open(p) as fh:
            doc = json.load(fh)
        with open(p, "w") as fh:
            json.dump({"key": doc["key"], "name": doc["name"]}, fh)     # as SU1 wrote it
        _s, r, _ = self._call()
        self.assertIn("trace_s", r)
        self.assertEqual(r["manifest_check"], "stale: the alias names no manifest")
        self.assertEqual(r["fast"], "agrees; manifest renewed")
        _s, r, _ = self._call()
        self.assertEqual(r["fast"], "hit_without_trace")

    def test_a_restored_size_and_mtime_is_seen(self):
        """Merge ruling 1 (work order SU2): a rewrite that puts the file's size and mtime_ns back
        (`touch -r`, `rsync -t`) still moves its ctime, so the cached digest is not used."""
        self._call()
        self.assertEqual(self._call()[1]["fast"], "hit_without_trace")
        st = os.stat(self.mod_path)
        with open(self.mod_path, "w") as f:
            f.write("SCALE = 3.0\n")                 # the same size
        os.utime(self.mod_path, ns=(st.st_atime_ns, st.st_mtime_ns))
        st2 = os.stat(self.mod_path)
        self.assertEqual((st2.st_size, st2.st_mtime_ns, st2.st_ino),
                         (st.st_size, st.st_mtime_ns, st.st_ino))
        self.assertNotEqual(st2.st_ctime_ns, st.st_ctime_ns)
        _s, r, _ = self._call()
        self.assertNotIn("hit_without_trace", r["fast"])
        self.assertIn("trace_s", r)
        self.assertEqual(r["manifest_check"],
                         "stale: file %s changed" % os.path.abspath(self.mod_path))

    def test_an_older_digest_cache_is_not_trusted(self):
        """A digest cache of an older format is read as empty, even an entry whose stamp would
        match: here a wrong digest that, if used, would make the manifest fail."""
        from vmaxrl import exe_reuse
        self._call()
        p = os.path.abspath(self.mod_path)
        st = os.stat(p)
        with open(os.path.join(self.store_dir, exe_reuse.FAST, exe_reuse.DIGEST_CACHE), "w") as f:
            json.dump({"format": "vmaxrl-digests-v1",
                       "files": {p: [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino,
                                     "0" * 64]}}, f)
        exe_reuse._FILE_DIGESTS.pop(p, None)
        _s, r, _ = self._call()
        self.assertEqual((r["fast"], r["manifest_check"]), ("hit_without_trace", "holds"), r)
        self.assertNotEqual(exe_reuse._FILE_DIGESTS[p][4], "0" * 64)

    def test_a_same_named_module_earlier_on_sys_path_is_seen(self):
        """Merge ruling 2 (work order SU2): a module the trace imports lazily is not loaded when
        the manifest is checked; a same-named file put earlier on sys.path would be imported
        instead, so the manifest looks each listed module up where an import would find it."""
        self._call()
        sys.modules.pop(self.name)        # as in a new process, before the trace imports it
        _s, r, _ = self._call()
        self.assertEqual((r["fast"], r["manifest_check"]), ("hit_without_trace", "holds"), r)
        self.assertIn("manifest_refind_s", r)
        front = os.path.join(self.dir, "front")
        os.makedirs(front)
        shadow = os.path.join(front, self.name + ".py")
        with open(shadow, "w") as f:
            f.write("SCALE = 5.0\n")
        sys.path.insert(0, front)
        try:
            _s, r, _ = self._call()
        finally:
            sys.path.remove(front)
        self.assertNotIn(self.name, sys.modules, "the lookup imported nothing")
        self.assertIn("trace_s", r)
        self.assertEqual(r["manifest_check"], "stale: module %s would come from %s, not %s"
                         % (self.name, os.path.abspath(shadow), os.path.abspath(self.mod_path)))
        self.assertEqual(r["fast"], "agrees; manifest renewed")

    def test_a_module_under_a_name_the_import_system_does_not_find(self):
        """A module put in sys.modules by the code that loads it, under a name the import
        system does not lead to its file (scipy's Cython utility module `_cyutility` on the
        jax 0.12 stack), loaded lazily by the trace: a new process checks the manifest before
        it is loaded.  The check compares it with what the import system found for the name
        when the manifest was written (nothing), so the program is loaded without tracing; a
        same-named file the import system would now find is still seen."""
        import importlib
        import importlib.util
        from vmaxrl import exe_reuse
        hidden = os.path.join(self.dir, "hidden")
        os.makedirs(hidden)
        hname = self.name + "_hidden"
        hpath = os.path.join(hidden, hname + ".py")
        with open(hpath, "w") as f:
            f.write("Y = 1\n")
        spec = importlib.util.spec_from_file_location(hname, hpath)
        m = importlib.util.module_from_spec(spec)
        sys.modules[hname] = m
        self.added.append(hname)
        spec.loader.exec_module(m)
        s1, r1, want = self._call()
        self.assertEqual(r1["fast"], "alias_written")
        doc = self._manifest(s1)[self._alias_manifest(r1)]
        self.assertEqual(doc["modules"][hname], os.path.abspath(hpath))
        self.assertIn(os.path.abspath(hpath), doc["files"])
        self.assertIn(hname, doc["elsewhere"])
        self.assertIsNone(doc["elsewhere"][hname])
        self.assertNotIn(self.name, doc["elsewhere"], "a module imported by name is not listed")
        sys.modules.pop(hname)
        _s, r, got = self._call()
        self.assertEqual((r["fast"], r["manifest_check"]), ("hit_without_trace", "holds"), r)
        self.assertEqual(got, want)
        shadow = os.path.join(self.mods, hname + ".py")
        with open(shadow, "w") as f:
            f.write("Y = 2\n")
        importlib.invalidate_caches()
        _s, r, _ = self._call()
        self.assertNotIn(hname, sys.modules, "the lookup imported nothing")
        self.assertIn("trace_s", r)
        self.assertEqual(r["manifest_check"], "stale: module %s would come from %s, not nowhere"
                         % (hname, os.path.abspath(shadow)))
        self.assertEqual(exe_reuse.MANIFEST_FORMAT, doc["format"])

    def test_a_module_of_a_namespace_package_not_loaded_yet(self):
        """A module inside a namespace package (a directory without __init__.py, such as
        scipy._external on the jax 0.12 stack) that the trace imports lazily.  Python 3.12's
        PathFinder.find_spec reads the parent package from sys.modules to build a namespace
        path, so looking it up before the parent is loaded must not go through it."""
        import importlib
        from vmaxrl import exe_reuse
        pkg = self.name + "_ns"
        os.makedirs(os.path.join(self.mods, pkg, "inner"))
        leaf = os.path.join(self.mods, pkg, "inner", "leaf" + ".py")
        with open(leaf, "w") as f:
            f.write("Z = 1\n")
        importlib.invalidate_caches()
        self.added += [pkg, pkg + ".inner", pkg + ".inner.leaf"]
        importlib.import_module(pkg + ".inner.leaf")
        s1, r1, _ = self._call()
        self.assertEqual(r1["fast"], "alias_written")
        modules = self._manifest(s1)[self._alias_manifest(r1)]["modules"]
        self.assertEqual(modules[pkg + ".inner.leaf"], os.path.abspath(leaf))
        for n in (pkg + ".inner.leaf", pkg + ".inner", pkg):
            sys.modules.pop(n)
        r = exe_reuse._find_now(pkg + ".inner.leaf", {})
        self.assertEqual(r[0], os.path.abspath(leaf))
        self.assertEqual(exe_reuse._find_now(pkg + ".inner", {}),
                         ("<no location>", [os.path.join(self.mods, pkg, "inner")]))
        _s, r, _ = self._call()
        self.assertEqual((r["fast"], r["manifest_check"]), ("hit_without_trace", "holds"), r)
        for n in (pkg, pkg + ".inner", pkg + ".inner.leaf"):
            self.assertNotIn(n, sys.modules, "the lookup imported nothing")

    def test_a_module_not_loaded_is_found_without_importing_it(self):
        import importlib
        from vmaxrl import exe_reuse
        pkg = self.name + "_pkg"
        leaf = "leaf" + ".py"
        d = os.path.join(self.mods, pkg)
        os.makedirs(os.path.join(d, "inner"))
        for rel, text in (("__init__.py", "raise RuntimeError('imported')\n"),
                          (os.path.join("inner", "__init__.py"), "raise RuntimeError('imported')\n"),
                          (os.path.join("inner", leaf), "X = 1\n")):
            with open(os.path.join(d, rel), "w") as f:
                f.write(text)
        importlib.invalidate_caches()
        self.added += [pkg, pkg + ".inner", pkg + ".inner.leaf"]
        r = exe_reuse._find_now(pkg + ".inner.leaf", {})
        self.assertEqual(r[0], os.path.abspath(os.path.join(d, "inner", leaf)))
        self.assertIsNone(r[1])
        self.assertEqual(exe_reuse._find_now(pkg, {})[0], os.path.abspath(os.path.join(d, "__init__.py")))
        self.assertIsNone(exe_reuse._find_now(pkg + ".inner.nothing", {}))
        self.assertIsNone(exe_reuse._find_now(self.name + ".not_a_package", {}))
        for n in (pkg, pkg + ".inner", pkg + ".inner.leaf"):
            self.assertNotIn(n, sys.modules)
        self.assertEqual(exe_reuse._find_now(self.name, {})[0], os.path.abspath(self.mod_path))

    def test_every_file_of_the_manifest_is_checked(self):
        from vmaxrl import exe_reuse
        s1, r1, _ = self._call()
        man = self._alias_manifest(r1)
        files = sorted(self._manifest(s1)[man]["files"])
        self.assertGreater(len(files), 50, files)
        real = exe_reuse._file_digest
        missed = []
        for p in files:
            def changed(q, p=p):
                return ("0" * 64, 0) if q == p else real(q)
            s = self._store("on")
            with mock.patch.object(exe_reuse, "_file_digest", changed):
                why = s._manifest_check(man, {})
            if why != "file %s changed" % p:
                missed.append((p, why))
        self.assertEqual(missed, [])
        s = self._store("on")
        self.assertEqual(s._manifest_check(man, {}), "")
        with mock.patch.object(exe_reuse, "_file_digest",
                               lambda q: ("0" * 64, 0) if q == files[0] else real(q)):
            _s, r, _ = self._call()
        self.assertIn("trace_s", r)
        print("\n[SU2 item 1] each of the %d files of a manifest, changed alone, stops the untraced "
              "load and is named" % len(files))


CHAIN_CHILD = r"""
import hashlib, json, os, sys
mode, store = sys.argv[1], sys.argv[2]
os.environ["GRID_EXE_REUSE_FAST_KEY"] = {"on": "1", "check": "check", "off": "0"}.get(mode, "0")
import numpy as np
import jax
import jax.numpy as jnp
from vmaxrl import exe_reuse


def f(x):
    return jnp.sin(x) * 2.0 + 1.0, jnp.cumsum(x)


def g(c):
    def body(carry, _):
        return carry * 0.5 + jnp.cos(carry), carry.sum()
    return jax.lax.scan(body, c, None, length=6)


x = jnp.linspace(0.0, 3.0, 16, dtype=jnp.float32)
if mode == "plain":
    a, b = jax.jit(f)(x)
    recs = []
else:
    s = exe_reuse.Store(store, max_bytes=-1)
    s._fast_static = "c" * 64
    a, b = s.wrap(jax.jit(f), "f")(x)
    recs = [{"name": p["name"], "status": p["status"], "fast": p.get("fast"),
             "traced": "trace_s" in p} for p in s.records()["programs"]]
# A program traced in this process that carries the loaded executable's outputs through a scan.
c, ys = jax.jit(g)(a)
d, zs = jax.jit(g)(b)
h = hashlib.sha256()
for v in (a, b, c, ys, d, zs):
    h.update(np.asarray(v).tobytes())
print("CHAIN " + json.dumps({"bits": h.hexdigest(), "records": recs}, sort_keys=True))
"""


class TestUntracedLoadThenScan(unittest.TestCase):
    """The chain the modern stack (jax 0.12) needs: a process writes the alias, a NEW process
    loads the executable without tracing, and a program traced right after it carries the
    loaded outputs through a scan.  jax compares avals by its AutoLayout sentinel; a loaded
    executable whose sentinel was unpickled as another instance gives arrays whose scan carry
    does not lower (exe_reuse._pickle_jax_sentinels).  Every process must succeed with the same
    bits as plain jax."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_fast_chain_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _run(self, mode, store):
        env = dict(os.environ)
        src = os.path.join(os.path.dirname(HERE), "src")
        env["PYTHONPATH"] = os.pathsep.join([src] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        p = subprocess.run([sys.executable, "-c", CHAIN_CHILD, mode, store], env=env,
                           capture_output=True, text=True, timeout=1200)
        self.assertEqual(p.returncode, 0, "%s: %s" % (mode, p.stderr[-3000:]))
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("CHAIN ")]
        self.assertEqual(len(line), 1, p.stdout[-2000:])
        return json.loads(line[0][6:])

    def test_alias_then_untraced_load_then_scan(self):
        store = os.path.join(self.dir, "store")
        ref = self._run("plain", store)
        first = self._run("on", store)
        self.assertEqual([(r["status"], r["fast"]) for r in first["records"]],
                         [("compiled_and_stored", "alias_written")], first)
        second = self._run("on", store)
        self.assertEqual([(r["status"], r["fast"], r["traced"]) for r in second["records"]],
                         [("hit", "hit_without_trace", False)], second)
        check = self._run("check", store)
        self.assertEqual([r["fast"] for r in check["records"]], ["agrees"], check)
        off = self._run("off", store)
        self.assertEqual([r["status"] for r in off["records"]], ["hit"], off)
        for name, r in (("first", first), ("second", second), ("check", check), ("off", off)):
            self.assertEqual(r["bits"], ref["bits"], "%s: bits differ from plain jax" % name)
        print("\n[fast key chain] alias written, loaded without tracing in a new process, its "
              "outputs carried through a scan traced after it: same bits as plain jax")


if __name__ == "__main__":
    unittest.main()
