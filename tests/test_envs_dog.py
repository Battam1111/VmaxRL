"""The dm_control dog in the playground family (work order DG1): registration, the asset
path, the three tasks, and the programs of every existing configuration unchanged.

  TestDogTable / TestSuiteDir / TestAssets (need numpy only; always run):
      the three library ids and their dm_control names; the asset directory is found as the
      module says, and a missing or different model is refused with a message that names
      GRID_DMC_SUITE_DIR; importing the module imports neither jax, mujoco nor
      mujoco_playground (importing mujoco_playground downloads mujoco_menagerie).
  TestAdaptedModel (needs the dog model files):
      the MJX adaptations are in the generated XML and its paths are absolute.
  TestDogSmoke (needs mujoco_playground, the model files and GRID_BENCH_DIR):
      DogStand, DogWalk and DogRun each build through registry.get_env("playground", ...),
      report observation 223, action 38 and episode length 1000, reset and take a few steps
      under jit with finite outputs.
  TestNeighboursUnchanged (needs brax; the playground half also needs mujoco_playground
      and GRID_BENCH_DIR; without them that half is reported as a skipped subtest):
      with the dog tasks installed into playground's suite, every continuous-action family
      compiles the same programs on playground CartpoleBalance and on brax halfcheetah as on
      main at d2a91208 (tests/data/dog_neighbours_programs_sha256.json, recorded on the relay
      CPU from that tree); digests by test_existing_programs_unchanged.canonical.  Work order
      BD1 (2026-10-10) made "bfloat16" sac's default compute_dtype on purpose: sac's entries
      recorded at d2a91208 are kept, unchanged, under "sac_float32" (sac with float32 set
      explicitly), and "sac" was re-recorded at BD1 with the hp unset.
  TestSharedCanonical (strings only; always runs):
      the shared canonical() drops the counter in a quoted helper name and keeps everything
      else (the dog's neighbour digests rely on it).

Skip tags: a test that cannot run because mujoco_playground or the dog model is missing says
so with [NEEDS playground] or [NEEDS dmc-suite] at the start of its reason; a missing
GRID_BENCH_DIR says [NEEDS private-ref].  All three are guard tags
(verify_battery.GUARD_TAG_RE): the battery's own environment carries playground and the
dm_control checkout, and the battery sets GRID_DMC_SUITE_DIR in both passes,
so these tests run there (work order BP1).  The transitional OPTIONAL tags of DG1 are
retired: the battery fails a run that records a skip reason starting with any other bracketed
tag (verify_battery's closed tag vocabulary).

Record (from a tree whose programs are the reference; GRID_BENCH_DIR set to its bench):
    PYTHONPATH=<tree>/01_product/src python tests/test_envs_dog.py --record OUTFILE
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
NEIGHBOURS_DATA = os.path.join(HERE, "data", "dog_neighbours_programs_sha256.json")

DOG_IDS = ("DogStand", "DogWalk", "DogRun")


def _run_py(code):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [SRC] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=env)


def _have(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def _bench_dir():
    d = os.environ.get("GRID_BENCH_DIR") or ""
    return d if os.path.isfile(os.path.join(d, "train_bench.py")) else ""


def _suite_or_none():
    from vmaxrl import envs_dog
    try:
        return envs_dog.suite_dir()
    except FileNotFoundError:
        return None


def _uninstall_dog():
    """Take the dog entries back out of playground's suite (test isolation)."""
    if "mujoco_playground" not in sys.modules:
        return
    from mujoco_playground._src import dm_control_suite as suite
    for n in DOG_IDS:
        suite._envs.pop(n, None)
        suite._cfgs.pop(n, None)


class TestDogTable(unittest.TestCase):

    def test_three_tasks_and_their_dm_control_names(self):
        from vmaxrl import envs_dog
        self.assertEqual(tuple(envs_dog.TASKS), DOG_IDS)
        self.assertEqual({k: v[0] for k, v in envs_dog.TASKS.items()},
                         {"DogStand": "dog-stand", "DogWalk": "dog-walk", "DogRun": "dog-run"})
        # dm_control suite/dog.py: _WALK_SPEED = 1, _RUN_SPEED = 9, Stand has no speed term
        self.assertEqual([v[1] for v in envs_dog.TASKS.values()], [0.0, 1.0, 9.0])

    def test_the_playground_family_names_them(self):
        """The family's own table is the library's declaration of the dog ids."""
        code = ("import vmaxrl.envs as E, vmaxrl.envs_dog as D;"
                "print(E.PlaygroundEnv.DOG_TASKS == tuple(D.TASKS))")
        out = _run_py(code)
        if out.returncode and "No module named 'jax'" in out.stderr:
            self.skipTest("jax not installed")
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), "True")

    def test_import_has_no_simulator_side_effect(self):
        """`import vmaxrl.envs_dog` must not import jax, mujoco or mujoco_playground: the last
        downloads mujoco_menagerie into its package directory on first import."""
        code = ("import sys, vmaxrl.envs_dog;"
                "print(sorted(m for m in ('jax', 'mujoco', 'mujoco_playground')"
                " if m in sys.modules))")
        out = _run_py(code)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), "[]")


class TestSuiteDir(unittest.TestCase):

    def test_env_var_wins_and_is_checked(self):
        from vmaxrl import envs_dog
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {envs_dog.SUITE_DIR_ENV: d}):
                with self.assertRaises(FileNotFoundError) as cm:
                    envs_dog.suite_dir()
                self.assertIn(envs_dog.SUITE_DIR_ENV, str(cm.exception))
                self.assertIn(envs_dog.UPSTREAM_COMMIT[:12], str(cm.exception))
                open(os.path.join(d, "dog.xml"), "w").close()
                self.assertEqual(envs_dog.suite_dir(), os.path.abspath(d))

    def test_nothing_found_is_a_clear_error(self):
        from vmaxrl import envs_dog
        env = {k: v for k, v in os.environ.items() if k != envs_dog.SUITE_DIR_ENV}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(envs_dog.importlib.util, "find_spec", return_value=None):
            with self.assertRaises(FileNotFoundError) as cm:
                envs_dog.suite_dir()
        msg = str(cm.exception)
        self.assertIn(envs_dog.SUITE_DIR_ENV, msg)
        self.assertIn("dog.xml", msg)
        self.assertIn(envs_dog.UPSTREAM_REPO, msg)

    def test_installed_dm_control_is_used_when_the_variable_is_unset(self):
        from vmaxrl import envs_dog
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "suite"))
            open(os.path.join(root, "suite", "dog.xml"), "w").close()
            spec = mock.Mock(submodule_search_locations=[root])
            env = {k: v for k, v in os.environ.items() if k != envs_dog.SUITE_DIR_ENV}
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(envs_dog.importlib.util, "find_spec", return_value=spec):
                self.assertEqual(envs_dog.suite_dir(), os.path.join(os.path.abspath(root),
                                                                    "suite"))


_FAKE_XML = """<mujoco model="fake">
  <compiler meshdir="m/" texturedir="t/"/>
  <include file="./common/a.xml"/>
  <asset>
    <mesh name="x" file="x.stl"/>
    <texture name="s" type="2d" file="s.png"/>
    <skin name="k" file="k.skn"/>
  </asset>
</mujoco>
"""


class TestAssets(unittest.TestCase):

    def _fake_suite(self, d):
        for rel, body in (("dog.xml", _FAKE_XML), ("common/a.xml", "<mujoco/>"),
                          ("m/x.stl", "x"), ("t/s.png", "s"), ("m/k.skn", "k")):
            os.makedirs(os.path.dirname(os.path.join(d, rel)) or d, exist_ok=True)
            with open(os.path.join(d, rel), "w") as f:
                f.write(body)

    def test_asset_files_are_every_file_the_model_reads(self):
        from vmaxrl import envs_dog
        with tempfile.TemporaryDirectory() as d:
            self._fake_suite(d)
            self.assertEqual(envs_dog.asset_files(d),
                             ["common/a.xml", "dog.xml", "m/k.skn", "m/x.stl", "t/s.png"])

    def test_a_different_model_is_refused(self):
        from vmaxrl import envs_dog
        with tempfile.TemporaryDirectory() as d:
            self._fake_suite(d)
            got = envs_dog.asset_digest(d)
            self.assertNotEqual(got, envs_dog.ASSET_DIGEST)
            with self.assertRaises(ValueError) as cm:
                envs_dog.check_assets(d)
            self.assertIn(got, str(cm.exception))
            self.assertIn(envs_dog.SUITE_DIR_ENV, str(cm.exception))
            with open(os.path.join(d, "m", "x.stl"), "a") as f:   # one byte moves the digest
                f.write("!")
            self.assertNotEqual(envs_dog.asset_digest(d), got)

    def test_digest_is_md5_of_path_and_file_md5_lines(self):
        from vmaxrl import envs_dog
        with tempfile.TemporaryDirectory() as d:
            self._fake_suite(d)
            h = hashlib.md5()
            for rel in envs_dog.asset_files(d):
                h.update(("%s\0%s\n" % (rel, hashlib.md5(open(os.path.join(d, rel), "rb")
                                                          .read()).hexdigest())).encode())
            self.assertEqual(envs_dog.asset_digest(d), h.hexdigest())


@unittest.skipUnless(os.environ.get("GRID_DMC_SUITE_DIR") or _have("dm_control"),
                     "[NEEDS dmc-suite] dog model (GRID_DMC_SUITE_DIR unset, no dm_control "
                     "installed)")
class TestAdaptedModel(unittest.TestCase):

    def test_adaptations_and_absolute_paths(self):
        import xml.etree.ElementTree as ET
        from vmaxrl import envs_dog
        suite = _suite_or_none()
        if suite is None:
            self.skipTest("[NEEDS dmc-suite] dog model (dog.xml not found)")
        envs_dog.check_assets(suite)
        root = ET.fromstring(envs_dog.adapted_xml(suite))
        names = {(e.tag, e.get("name")) for e in root.iter()}
        for gone in [("body", "ball"), ("geom", "target"), ("camera", "ball"),
                     ("camera", "head"), ("geom", "wall_px"), ("geom", "wall_nx"),
                     ("geom", "wall_py"), ("geom", "wall_ny")]:
            self.assertNotIn(gone, names)
        geoms = list(root.iter("geom"))
        orig = list(ET.parse(os.path.join(suite, "dog.xml")).getroot().iter("geom"))
        n_box = len([g for g in orig if g.get("type") == "box"])
        self.assertEqual(n_box, 15)     # the module docstring's count
        self.assertEqual(len([g for g in orig if g.get("type") == "box"
                              and g.get("contype") != "0"]), 11)
        self.assertFalse([g for g in geoms if g.get("type") == "box"])
        self.assertEqual(len([g for g in geoms if g.get("type") == "ellipsoid"]),
                         len([g for g in orig if g.get("type") == "ellipsoid"]) + n_box)
        teeth = [g for g in geoms if g.get("class") == "tooth_primitive"]
        self.assertTrue(teeth and all(g.get("contype") == "0" == g.get("conaffinity")
                                      for g in teeth))
        self.assertEqual([g.get("size") for g in geoms if g.get("name") == "floor"],
                         ["150 150 .1"])
        comp = root.find("compiler")
        self.assertTrue(os.path.isabs(comp.get("meshdir")))
        self.assertTrue(os.path.isabs(comp.get("texturedir")))
        for inc in root.iter("include"):
            self.assertTrue(os.path.isfile(inc.get("file")), inc.get("file"))


def _restore_registry(test):
    from vmaxrl import registry
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)

    def restore():
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)
    test.addCleanup(restore)


@unittest.skipUnless(_have("mujoco_playground"),
                     "[NEEDS playground] mujoco_playground not installed")
@unittest.skipUnless(_bench_dir(), "[NEEDS private-ref] GRID_BENCH_DIR is not set or holds no "
                     "train_bench.py: the playground family builds through the bench's "
                     "make_env")
class TestDogSmoke(unittest.TestCase):
    """Each task through the library path: registry -> playground family -> envs_dog.install
    -> the bench's make_env -> playground's registry.load."""

    STEPS = 3

    def _smoke(self, env_id):
        import jax
        import numpy as np
        from vmaxrl import registry
        if _suite_or_none() is None:
            self.skipTest("[NEEDS dmc-suite] dog model (dog.xml not found)")
        _restore_registry(self)
        self.addCleanup(_uninstall_dog)
        registry.load_builtins(overwrite=True)
        env = registry.get_env("playground", env_id=env_id)
        obs_spec, act_spec, ep_len, act_range = env.specs()
        self.assertEqual(obs_spec.shape, (223,))
        self.assertEqual(act_spec.shape, (38,))
        self.assertEqual((act_spec.low, act_spec.high), (-1.0, 1.0))
        self.assertEqual(ep_len, 1000)
        self.assertEqual(env.truncation_semantics, "termination_only")
        self.assertIn("playground:%s (obs=223 act=38 ep_len=1000)" % env_id, env.describe())
        reset, step = jax.jit(env.reset), jax.jit(env.step)
        st, obs = reset(jax.random.PRNGKey(0))
        self.assertEqual(obs.shape, (223,))
        self.assertTrue(bool(np.isfinite(np.asarray(obs)).all()))
        for t in range(self.STEPS):
            a = jax.random.uniform(jax.random.PRNGKey(10 + t), (38,), minval=-1.0, maxval=1.0)
            st, obs, rew, done, info = step(st, a)
            self.assertEqual(obs.shape, (223,))
            self.assertEqual(np.shape(rew), ())
            self.assertTrue(bool(np.isfinite(np.asarray(obs)).all()), "step %d obs" % t)
            self.assertTrue(bool(np.isfinite(np.asarray(rew))), "step %d reward" % t)
            self.assertEqual(float(done), 0.0, "step %d: the dog never terminates" % t)

    def test_dog_stand(self):
        self._smoke("DogStand")

    def test_dog_walk(self):
        self._smoke("DogWalk")

    def test_dog_run(self):
        self._smoke("DogRun")


# ======================================================================================
# Every existing configuration's programs, with the dog installed.
# ======================================================================================
NEIGHBOUR_ENVS = {
    "playground:CartpoleBalance": ("playground", dict(env_id="CartpoleBalance")),
    "brax:halfcheetah": ("brax", dict(env_id="halfcheetah", backend="positional",
                                      ep_len=1000)),
}
NEIGHBOUR_CONFIGS = {
    "ppo": dict(seeds=[0, 1], n_envs=8, total_steps=512, eval_every=256,
                hp=dict(n_envs=8, rollout_len=16, n_minibatches=4, n_epochs=4)),
    "sac": dict(seeds=[0, 1], n_envs=256, total_steps=10496, eval_every=10496,
                hp=dict(target_ent_offset=1.0)),
    "td3": dict(seeds=[0, 1], n_envs=8, total_steps=256, eval_every=128,
                hp=dict(hidden=(16, 16), batch_size=32, buffer_size=1024)),
}
# Work order BD1: sac's default compute_dtype is "bfloat16"; the programs sac compiled before
# BD1 are pinned under this name, with float32 set explicitly.
NEIGHBOUR_CONFIGS["sac_float32"] = dict(NEIGHBOUR_CONFIGS["sac"], algo="sac",
                                        hp=dict(NEIGHBOUR_CONFIGS["sac"]["hp"],
                                                compute_dtype="float32"))


def neighbour_program_hashes(family, env_key):
    """{program name: sha256 of canonical(lowered text)} for one engine.run of `family` on
    NEIGHBOUR_ENVS[env_key]; the capture and canonical() are test_existing_programs_unchanged's."""
    import jax
    from test_existing_programs_unchanged import canonical
    from vmaxrl import ENGINE_VERSION, engine, exe_reuse, registry
    from vmaxrl.api import LaneSpec, RunCfg
    from vmaxrl.sinks import LocalDirSink

    cfg = NEIGHBOUR_CONFIGS[family]
    env_family, env_kw = NEIGHBOUR_ENVS[env_key]
    seen = {}

    def abstract(x):
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            return jax.ShapeDtypeStruct(x.shape, x.dtype, weak_type=getattr(x, "weak_type", False))
        return x

    class Capture:
        def wrap(self, f, name):
            def g(*a, **k):
                if name not in seen:
                    seen[name] = (f, jax.tree.map(abstract, a), jax.tree.map(abstract, k))
                return f(*a, **k)
            return g

        def config(self):
            return {"enabled": False, "capture": True}

        def records(self):
            return {}

    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    real = exe_reuse.from_option
    exe_reuse.from_option = lambda opt: Capture()
    try:
        registry.load_builtins(overwrite=True)
        env = registry.get_env(env_family, **env_kw)
        algo = registry.get_algo(cfg.get("algo", family))
        engine.run(algo, env, LaneSpec(seeds=cfg["seeds"]),
                   RunCfg(total_steps=cfg["total_steps"], n_envs_per_lane=cfg["n_envs"],
                          eval_every=cfg["eval_every"], eval_episodes=8, ckpt_policy="none",
                          log_every_iters=100000, allow_cpu=True),
                   LocalDirSink(tempfile.mkdtemp(prefix="vmaxrl_dogprog_"),
                                engine_ver=ENGINE_VERSION),
                   hp=dict(cfg["hp"]), exe_reuse=True)
    finally:
        exe_reuse.from_option = real
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)
    return {name: hashlib.sha256(
                canonical(f.lower(*a, **k).as_text()).encode()).hexdigest()
            for name, (f, a, k) in sorted(seen.items())}


def _available_env_keys():
    keys = []
    if _have("mujoco_playground") and _bench_dir():
        keys.append("playground:CartpoleBalance")
    if _have("brax"):
        keys.append("brax:halfcheetah")
    return keys


def _missing_env_keys():
    """{env key: tagged skip reason} for the neighbour envs _available_env_keys() leaves out
    (brax's absence skips the whole test class instead)."""
    if not _have("mujoco_playground"):
        return {"playground:CartpoleBalance":
                "[NEEDS playground] mujoco_playground not installed"}
    if not _bench_dir():
        return {"playground:CartpoleBalance":
                "[NEEDS private-ref] GRID_BENCH_DIR is not set or holds no train_bench.py: "
                "the playground family builds through the bench's make_env"}
    return {}


def _neighbour_record_key():
    from test_existing_programs_unchanged import record_key
    return record_key()


_CANON_SAMPLE = """module @jit_f attributes {mhlo.num_partitions = 1 : i32} {
  func.func public @main(%arg0: tensor<2xf32>) -> (tensor<2xf32> {jax.result_info = ""}) {
    %0 = call @"<lambda>_27"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    %1 = call @"<lambda>_30"(%0) : (tensor<2xf32>) -> tensor<2xf32>
    return %1 : tensor<2xf32>
  }
  func.func private @"<lambda>_27"(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.tanh %arg0 : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
  func.func private @"<lambda>_30"(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.exponential %arg0 : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
}"""


class TestSharedCanonical(unittest.TestCase):
    """The shared canonical() must drop the numbering of quoted helper names and nothing else.
    jax numbers a helper by what was lowered earlier in the process: measured on the relay CPU
    (DG1, jax 0.4.35, venv_pg005), playground CartpoleBalance ppo eval_merged reads
    @"<lambda>_27" in a fresh process and @"<lambda>_28" after TestDogSmoke ran."""

    def test_renumbered_quoted_helpers_read_the_same(self):
        from test_existing_programs_unchanged import canonical
        renumbered = _CANON_SAMPLE.replace("_27", "_28").replace("_30", "_31")
        self.assertNotEqual(_CANON_SAMPLE, renumbered)
        self.assertEqual(canonical(_CANON_SAMPLE), canonical(renumbered))

    def test_a_changed_helper_body_or_call_order_changes_the_digest(self):
        from test_existing_programs_unchanged import canonical
        changed = _CANON_SAMPLE.replace("stablehlo.tanh", "stablehlo.sine")
        swapped = (_CANON_SAMPLE.replace('call @"<lambda>_27"(%arg0)', "CALL_A")
                   .replace('call @"<lambda>_30"(%0)', 'call @"<lambda>_27"(%0)')
                   .replace("CALL_A", 'call @"<lambda>_30"(%arg0)'))
        base = canonical(_CANON_SAMPLE)
        self.assertNotEqual(base, canonical(changed))
        self.assertNotEqual(base, canonical(swapped))


@unittest.skipUnless(_have("brax"), "brax not installed (pip install 'vmaxrl[brax]')")
class TestNeighboursUnchanged(unittest.TestCase):
    """DG1 touches the playground family (envs.py) and adds envs_dog.py.  With the dog tasks
    installed into playground's suite (when playground is here), every continuous-action
    family must compile the programs recorded from main at d2a91208, on both env families.
    The discrete families (dqn, ppo_cat) run on neither and use no code DG1 changed."""

    def test_programs_with_dog_installed(self):
        rec = json.load(open(NEIGHBOURS_DATA, encoding="utf-8")) \
            if os.path.exists(NEIGHBOURS_DATA) else {}
        keys = _available_env_keys()
        key = _neighbour_record_key()
        if key not in rec:
            self.skipTest("[PIN no-record] no recorded programs for %s" % key)
        for env_key, why in sorted(_missing_env_keys().items()):
            with self.subTest(env=env_key):
                self.skipTest(why)
        if "playground:CartpoleBalance" in keys:
            from vmaxrl import envs_dog
            self.addCleanup(_uninstall_dog)
            if _suite_or_none() is not None:
                self.assertEqual(envs_dog.install(), list(DOG_IDS))
                from mujoco_playground._src import dm_control_suite as suite
                self.assertTrue(set(DOG_IDS) <= set(suite.ALL_ENVS))
        checked = 0
        for env_key in keys:
            for family in sorted(rec[key][env_key]):
                got = neighbour_program_hashes(family, env_key)
                want = rec[key][env_key][family]
                self.assertEqual(sorted(got), sorted(want), "%s %s: compiled entries differ"
                                 % (env_key, family))
                diff = [n for n in want if got[n] != want[n]]
                print("\n[dog-neighbour programs %s %s %s] %d entries, %d differ"
                      % (key, env_key, family, len(want), len(diff)))
                self.assertEqual(diff, [], "%s %s: program text changed for %s"
                                 % (env_key, family, diff))
                checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--record":
        sys.path.insert(0, HERE)
        keys = _available_env_keys()
        out = {}
        for env_key in keys:
            out[env_key] = {f: neighbour_program_hashes(f, env_key)
                            for f in sorted(NEIGHBOUR_CONFIGS)}
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump({_neighbour_record_key(): out}, fh, indent=1, sort_keys=True)
    else:
        unittest.main()
