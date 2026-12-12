"""MuJoCo Warp physics backend (vmaxrl.envs_warp) and the `physics` option of both families.

  TestSelect              select_physics_backend: every physics value x device kind, the nv
                          threshold from both sides, unknown ids, missing warp-lang, families
                          without a Warp path.  No simulator needed.
  TestPool                resolve_pool: total given, per-world x worlds (table, default,
                          override), refusal without a world count.
  TestOverflowWords       the ignored mask and the advice in the error text.
  TestWrapperOnRealWarp   [NEEDS mujoco-warp] a small MJCF scene (three boxes falling on a
                          plane, one motor) stepped by mjx impl="warp" on whatever device jax
                          has (the relay runs it on CPU):
                            - which leaves are shared, read with eval_shape, all in DATA_NON_VMAP;
                            - the engine's leaf-wise autoreset fails on the raw state (positive
                              control) and works on the wrapped one;
                            - stripped-and-reinjected steps equal full-state steps bit for bit;
                            - map_dof2idof / map_idof2dof come back zero from reset even when the
                              base wrote garbage there, and are left alone when SLEEP is on;
                            - a real undersized contact pool (naconmax=1) and constraint pool
                              (njmax=2) are caught: NaN observation in the compiled step,
                              WarpOverflowError from raise_on_overflow and from strict mode, with
                              the pool to raise named; a sized pool raises nothing;
                            - bits inside OVERFLOW_IGNORE are not reported, a bit outside is.
  TestBraxWarp            [NEEDS brax, mujoco-warp] BraxEnv("ant", physics="warp"): brax's
                          solver edits carried over, same reset observation as MJX, the engine's
                          autoreset loop runs, auto on CPU stays MJX, refusals.
  TestRealEngine          [NEEDS brax, mujoco-warp] engine.run trains SAC on brax ant with Warp.
  TestDefaultUnchanged    [NEEDS brax] physics="mjx" (the brax default): same describe(), brax's
                          own mjx pipeline, and the lowered step/reset programs equal to those of
                          the bare brax environment the adapter wrapped before this option.
  TestPlayground          [NEEDS playground, GRID_BENCH_DIR] mujoco_playground 0.2.0 natives:
                          the default (physics=None) safely selects "mjx" so the engine's
                          autoreset works out of the box without altering the registry's own
                          impl="warp" config; physics="warp" runs HumanoidWalk and a humanoid
                          ViaMakeEnv id through the autoreset loop without overflow; bench-only
                          ids refuse Warp.
"""
import os
import unittest

from vmaxrl import envs_warp as W


def _have(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def _have_warp():
    try:
        return W.warp_installed()[0]
    except Exception:
        return False


def _bench_dir():
    d = os.environ.get("GRID_BENCH_DIR") or ""
    return d if d and os.path.isfile(os.path.join(d, "train_bench.py")) else ""


NEEDS_WARP = "[NEEDS mujoco-warp] mujoco.mjx with warp-lang is not importable here"
NEEDS_BRAX = "[NEEDS brax] brax is not installed"
NEEDS_PG = "[NEEDS playground] mujoco_playground is not installed"
NEEDS_REF = "[NEEDS private-ref] GRID_BENCH_DIR is not set or holds no train_bench.py"


# ======================================================================================
class TestSelect(unittest.TestCase):
    def setUp(self):
        self._orig = W.warp_installed
        W.warp_installed = lambda: (True, "")

    def tearDown(self):
        W.warp_installed = self._orig

    def test_forced_mjx_on_every_device(self):
        for kind in ("cpu", "gpu", "tpu"):
            for env_id in ("ant", "h1-walk", "no-such-env"):
                self.assertEqual(W.select_physics_backend(env_id, "mjx", kind), "mjx")

    def test_forced_warp(self):
        for kind in ("cpu", "gpu"):
            self.assertEqual(W.select_physics_backend("ant", "warp", kind), "warp")

    def test_forced_warp_without_warp_lang_says_how_to_install(self):
        W.warp_installed = lambda: (False, "warp-lang is not installed")
        with self.assertRaises(ImportError) as cm:
            W.select_physics_backend("ant", "warp", "gpu")
        self.assertIn("pip install", str(cm.exception))
        self.assertIn("warp-lang", str(cm.exception))

    def test_forced_warp_where_the_family_has_no_warp_path(self):
        with self.assertRaises(ValueError):
            W.select_physics_backend("h1-walk", "warp", "gpu", warp_capable=False)

    def test_auto_cpu_is_mjx_even_for_the_largest_model(self):
        self.assertEqual(W.select_physics_backend("h1-walk", "auto", "cpu"), "mjx")
        self.assertEqual(W.select_physics_backend("x", "auto", "cpu", nv=500), "mjx")

    def test_auto_gpu_by_nv(self):
        cases = {"ant": "mjx", "halfcheetah": "mjx", "humanoid": "mjx",
                 "H1JoystickGaitTracking": "mjx", "Op3Joystick": "mjx",
                 "HumanoidWalk": "warp", "T1JoystickFlatTerrain": "warp",
                 "G1JoystickFlatTerrain": "warp", "ApolloJoystickFlatTerrain": "warp",
                 "h1-walk": "warp"}
        for env_id, want in cases.items():
            self.assertEqual(W.select_physics_backend(env_id, "auto", "gpu"), want, env_id)
            self.assertEqual(want == "warp", W.NV[env_id] >= W.AUTO_WARP_MIN_NV, env_id)

    def test_auto_threshold_from_both_sides(self):
        t = W.AUTO_WARP_MIN_NV
        self.assertEqual(W.select_physics_backend("x", "auto", "gpu", nv=t - 1), "mjx")
        self.assertEqual(W.select_physics_backend("x", "auto", "gpu", nv=t), "warp")
        # a given nv wins over the table
        self.assertEqual(W.select_physics_backend("ant", "auto", "gpu", nv=t), "warp")

    def test_threshold_lies_between_measured_crossover_brackets(self):
        # A100 80G calibration (2026-12-08 / 12-09): brax humanoid (nv=23) is faster on MJX
        # (0.725x), while HumanoidWalk (nv=27) is faster on Warp (1.123x).
        self.assertGreater(W.AUTO_WARP_MIN_NV, W.NV["humanoid"])
        self.assertLessEqual(W.AUTO_WARP_MIN_NV, W.NV["HumanoidWalk"])
        self.assertEqual(W.AUTO_WARP_MIN_NV, 27)

    def test_auto_unknown_nv_is_mjx_and_says_why(self):
        choice, why = W.explain_physics_backend("no-such-env", "auto", "gpu")
        self.assertEqual(choice, "mjx")
        self.assertIn("unknown", why)

    def test_auto_other_devices(self):
        self.assertEqual(W.select_physics_backend("h1-walk", "auto", "tpu"), "mjx")
        self.assertEqual(W.select_physics_backend("h1-walk", "auto", "cuda"), "warp")

    def test_auto_gpu_without_warp_lang_falls_back(self):
        W.warp_installed = lambda: (False, "warp-lang is not installed")
        choice, why = W.explain_physics_backend("h1-walk", "auto", "gpu")
        self.assertEqual(choice, "mjx")
        self.assertIn("warp-lang", why)

    def test_auto_where_the_family_has_no_warp_path(self):
        self.assertEqual(W.select_physics_backend("h1-walk", "auto", "gpu",
                                                  warp_capable=False), "mjx")

    def test_bad_value(self):
        with self.assertRaises(ValueError):
            W.select_physics_backend("ant", "jax", "gpu")


# ======================================================================================
class TestPool(unittest.TestCase):
    def test_total_given(self):
        p = W.resolve_pool("ant", naconmax=1000, njmax=77)
        self.assertEqual((p.naconmax, p.njmax, p.n_worlds), (1000, 77, None))

    def test_table_row_times_worlds(self):
        p = W.resolve_pool("ant", n_worlds=1024)
        self.assertEqual((p.naconmax, p.njmax), (W.POOL["ant"][0] * 1024, W.POOL["ant"][1]))

    def test_default_row(self):
        p = W.resolve_pool("no-such-env", n_worlds=10)
        self.assertEqual((p.naconmax, p.njmax), (W.POOL_DEFAULT[0] * 10, W.POOL_DEFAULT[1]))
        self.assertIn("POOL_DEFAULT", p.source)

    def test_per_world_override(self):
        p = W.resolve_pool("ant", n_worlds=8, nacon_per_world=5, njmax=9)
        self.assertEqual((p.naconmax, p.njmax), (40, 9))

    def test_refused_without_a_world_count(self):
        with self.assertRaises(ValueError) as cm:
            W.resolve_pool("ant")
        self.assertIn("warp_n_worlds", str(cm.exception))

    def test_refused_when_empty(self):
        with self.assertRaises(ValueError):
            W.resolve_pool("ant", naconmax=0)

    def test_warp_size_ladder(self):
        self.assertEqual(W.warp_size_ladder(1), 16)
        self.assertEqual(W.warp_size_ladder(16), 16)
        self.assertEqual(W.warp_size_ladder(100), 128)
        self.assertEqual(W.warp_size_ladder(132), 192)
        self.assertEqual(W.warp_size_ladder(160), 192)
        self.assertEqual(W.warp_size_ladder(200), 256)
        self.assertEqual(W.warp_size_ladder(250), 256)
        self.assertEqual(W.warp_size_ladder(256), 256)
        with self.assertRaises(ValueError):
            W.warp_size_ladder(0)

    def test_upstream_njmax_floor_never_undercuts(self):
        orig = W.upstream_playground_njmax
        try:
            # Simulates an unlisted playground task with upstream njmax=250: raised above POOL_DEFAULT (128) -> 256.
            W.upstream_playground_njmax = lambda eid: 250 if eid == "FakeHardTask" else None
            p = W.resolve_pool("FakeHardTask", n_worlds=64)
            self.assertEqual(p.njmax, 256)
            self.assertIn("upstream njmax=250 -> 256", p.source)
            # Explicit caller njmax still wins (e.g. overflow-detection tests passing njmax=2).
            p2 = W.resolve_pool("FakeHardTask", n_worlds=64, njmax=12)
            self.assertEqual(p2.njmax, 12)
            # When upstream is smaller than POOL, POOL stays as the higher floor.
            W.upstream_playground_njmax = lambda eid: 90 if eid == "G1JoystickFlatTerrain" else None
            p3 = W.resolve_pool("G1JoystickFlatTerrain", n_worlds=64)
            self.assertEqual(p3.njmax, 256)
        finally:
            W.upstream_playground_njmax = orig

    @unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
    def test_all_playground_tasks_never_undercut_upstream_njmax(self):
        from mujoco_playground import registry
        for eid in sorted(registry.ALL_ENVS):
            cfg = registry.get_default_config(eid)
            up_nj = getattr(cfg, "njmax", None)
            if up_nj is None or int(up_nj) <= 0:
                continue
            p = W.resolve_pool(eid, n_worlds=4)
            self.assertGreaterEqual(
                p.njmax, int(up_nj),
                "resolve_pool(%r) gave njmax=%d < upstream %d" % (eid, p.njmax, int(up_nj)))


class TestOverflowWords(unittest.TestCase):
    def test_ignored_mask(self):
        self.assertEqual(W.OVERFLOW_IGNORE, 512 | 1024)
        self.assertEqual(W.bad_bits(512 | 1024), 0)
        self.assertEqual(W.bad_bits(512 | 8), 8)
        self.assertEqual(W.bit_names(8 | 1), ["NEFC", "NARROWPHASE"])

    def test_advice_names_the_pool_to_raise(self):
        pool = W.resolve_pool("ant", naconmax=64, njmax=32)
        m = W.overflow_message(8, pool, "x", 3)
        self.assertIn("warp_naconmax", m)
        self.assertIn("64", m)
        self.assertIn("3 world", m)
        self.assertNotIn("warp_njmax", m)
        self.assertIn("warp_njmax", W.overflow_message(1, pool))


# ======================================================================================
TINY_XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body name="arm" pos="0 0 1"><joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/></body>
    <body name="b0" pos="0 0 0.12"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
    <body name="b1" pos="0.03 0 0.33"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
    <body name="b2" pos="-0.03 0.02 0.54"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
  </worldbody>
  <actuator><motor joint="hinge" gear="1" ctrlrange="-1 1"/></actuator>
</mujoco>
"""


class Tiny(object):
    """A bare adapter over mjx impl="warp": three boxes falling on a plane, one motor."""

    def __init__(self, naconmax, njmax=None, or_bits=0, garbage_maps=False, sleep=False):
        import mujoco
        from mujoco import mjx
        mjm = mujoco.MjModel.from_xml_string(TINY_XML)
        if sleep:
            mjm.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        self.mjm = mjm
        self.model = W.quiet_model(mjx.put_model(mjm, impl="warp"))
        self.d0 = mjx.make_data(mjm, impl="warp", naconmax=naconmax, njmax=njmax)
        self.or_bits, self.garbage_maps = int(or_bits), garbage_maps

    def _obs(self, d):
        import jax.numpy as jnp
        return jnp.concatenate([d.qpos, d.qvel])

    def reset(self, rng):
        import jax
        import jax.numpy as jnp
        from mujoco import mjx
        q = self.d0.qpos + 0.01 * jax.random.normal(rng, self.d0.qpos.shape)
        d = mjx.forward(self.model, self.d0.replace(qpos=q))
        if self.garbage_maps:
            imp = d._impl
            d = d.replace(_impl=imp.replace(
                map_dof2idof=jnp.full_like(imp.map_dof2idof, 123456789),
                map_idof2dof=jnp.full_like(imp.map_idof2dof, -987654321)))
        return d, self._obs(d)

    def step(self, d, a):
        import jax.numpy as jnp
        from mujoco import mjx
        d = mjx.step(self.model, d.replace(ctrl=a))
        if self.or_bits:
            d = d.replace(_impl=d._impl.replace(
                overflow=jnp.bitwise_or(d._impl.overflow, jnp.int32(self.or_bits))))
        obs = self._obs(d)
        return d, obs, jnp.sum(d.qvel ** 2), jnp.float32(0.0), {}

    def specs(self):
        from vmaxrl.api import Spec
        n = self.mjm.nq + self.mjm.nv
        return Spec((n,)), Spec((1,), low=-1.0, high=1.0), 100, (-1.0, 1.0)

    def describe(self):
        return "tiny"


def autoreset_loop(env, n, steps, reset_every=3, seed=0):
    """The engine's shape of loop: jit(vmap(reset)), jit(vmap(step)) and the leaf-wise
    where(done, fresh, cur) autoreset, with world 0 reset every `reset_every` steps.
    -> (final state, list of obs per step)."""
    import jax
    import jax.numpy as jnp
    act_dim = env.specs()[1].shape[0]
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(lambda s, a: env.step(s, a)[:4]))

    @jax.jit
    def merge(done, fresh, cur):
        return jax.tree.map(
            lambda f, c: jnp.where(done.reshape((-1,) + (1,) * (f.ndim - 1)), f, c), fresh, cur)

    key = jax.random.PRNGKey(seed)
    st, _ = reset(jax.random.split(key, n))
    out = []
    for t in range(steps):
        key, ka, kr = jax.random.split(key, 3)
        act = jax.random.uniform(ka, (n, act_dim), minval=-1.0, maxval=1.0)
        st, obs, _, _ = step(st, act)
        out.append(obs)
        done = jnp.zeros((n,), bool).at[0].set((t + 1) % reset_every == 0)
        fresh, _ = reset(jax.random.split(kr, n))
        st = merge(done, fresh, st)
    return st, out


@unittest.skipUnless(_have_warp(), NEEDS_WARP)
class TestWrapperOnRealWarp(unittest.TestCase):
    N = 4

    def _wrap(self, base, check=True, sleep=False, naconmax=None, njmax=None):
        pool = W.resolve_pool("tiny", naconmax=naconmax or 4096, njmax=njmax or 128)
        return W.WarpEnvWrapper(base, pool, check_overflow=check, sleep=sleep)

    def test_shared_leaves_are_warp_shared_fields(self):
        from mujoco.mjx.warp import types as T
        env = self._wrap(Tiny(4096))
        shared = [r[0] for r in env.leaf_table if r[1] == "shared"]
        self.assertTrue(shared)
        for name in shared:
            self.assertIn(name.rsplit(".", 1)[-1], T.DATA_NON_VMAP)
        for f in ("._impl.contact__dist", "._impl.nacon", "._impl.ncollision"):
            self.assertIn(f, shared)
        self.assertIn("._impl.overflow", [r[0] for r in env.leaf_table if r[1] == "batched"])

    def test_engine_autoreset_fails_raw_and_runs_wrapped(self):
        with self.assertRaises(Exception) as cm:
            autoreset_loop(Tiny(4096), self.N, 1, reset_every=1)
        self.assertIn("broadcast", str(cm.exception).lower())
        import numpy as np
        _, obs = autoreset_loop(self._wrap(Tiny(4096)), self.N, 7)
        self.assertTrue(all(np.isfinite(np.asarray(o)).all() for o in obs))

    def test_stripped_steps_equal_full_state_steps(self):
        import jax
        import numpy as np
        base = Tiny(4096)
        env = self._wrap(base)
        keys = jax.random.split(jax.random.PRNGKey(3), self.N)
        acts = jax.random.uniform(jax.random.PRNGKey(4), (6, self.N, 1), minval=-1, maxval=1)
        fr = jax.jit(jax.vmap(base.reset))
        fs = jax.jit(jax.vmap(lambda s, a: base.step(s, a)[:2]))
        wr = jax.jit(jax.vmap(env.reset))
        ws = jax.jit(jax.vmap(lambda s, a: env.step(s, a)[:2]))
        sf, of = fr(keys)
        sw, ow = wr(keys)
        np.testing.assert_array_equal(np.asarray(of), np.asarray(ow))
        for a in acts:
            sf, of = fs(sf, a)
            sw, ow = ws(sw, a)
            np.testing.assert_array_equal(np.asarray(of), np.asarray(ow))
        for x, y in zip(env.strip(sf), sw):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_island_maps_zeroed_at_reset(self):
        import jax
        import numpy as np
        keys = jax.random.split(jax.random.PRNGKey(0), self.N)
        raw_st, _ = jax.jit(jax.vmap(Tiny(4096, garbage_maps=True).reset))(keys)
        self.assertTrue((np.asarray(raw_st._impl.map_dof2idof) == 123456789).all())
        env = self._wrap(Tiny(4096, garbage_maps=True))
        st, _ = jax.jit(jax.vmap(env.reset))(keys)
        full = env.reinject(st)
        self.assertTrue(env._maps)
        self.assertEqual(int(np.abs(np.asarray(full._impl.map_dof2idof)).max()), 0)
        self.assertEqual(int(np.abs(np.asarray(full._impl.map_idof2dof)).max()), 0)
        # With the island pass on, mujoco_warp writes the tables itself: left alone.
        env_s = self._wrap(Tiny(4096, garbage_maps=True, sleep=True), sleep=True)
        st, _ = jax.jit(jax.vmap(env_s.reset))(keys)
        self.assertTrue((np.asarray(env_s.reinject(st)._impl.map_dof2idof) == 123456789).all())
        self.assertTrue(W.sleep_enabled(Tiny(4096, sleep=True).mjm))
        self.assertFalse(W.sleep_enabled(Tiny(4096).mjm))

    def _run(self, env, steps=12):
        import numpy as np
        st, obs = autoreset_loop(env, self.N, steps, reset_every=1000)
        nan_rows = int(np.isnan(np.asarray(obs[-1])).any(axis=-1).sum())
        return st, nan_rows

    def test_sized_pool_reports_nothing(self):
        env = self._wrap(Tiny(4096))
        st, nan_rows = self._run(env)
        self.assertEqual(nan_rows, 0)
        self.assertEqual(W.bad_bits(env.raise_on_overflow(st)), 0)

    def test_tiny_contact_pool_is_caught(self):
        env = self._wrap(Tiny(1), naconmax=1)
        st, nan_rows = self._run(env)
        self.assertGreater(nan_rows, 0)
        self.assertTrue(env.overflow_bits(st) & (4 | 8))
        with self.assertRaises(W.WarpOverflowError) as cm:
            env.raise_on_overflow(st)
        self.assertIn("warp_naconmax", str(cm.exception))
        self.assertIn("naconmax=1 ", str(cm.exception))

    def test_tiny_constraint_pool_is_caught(self):
        env = self._wrap(Tiny(4096, njmax=2), njmax=2)
        st, nan_rows = self._run(env)
        self.assertGreater(nan_rows, 0)
        with self.assertRaises(W.WarpOverflowError) as cm:
            env.raise_on_overflow(st)
        self.assertIn("NEFC", str(cm.exception))
        self.assertIn("warp_njmax", str(cm.exception))

    def test_strict_mode_raises_at_the_step(self):
        env = self._wrap(Tiny(1), check="strict", naconmax=1)
        with self.assertRaises(Exception) as cm:
            self._run(env)
        self.assertIn("MuJoCo Warp overflow", str(cm.exception))
        self.assertIn("warp_naconmax", str(cm.exception))

    def test_strict_mode_quiet_on_a_sized_pool(self):
        st, nan_rows = self._run(self._wrap(Tiny(4096), check="strict"), steps=4)
        self.assertEqual(nan_rows, 0)

    def test_ignored_bits_are_not_reported_and_others_are(self):
        env = self._wrap(Tiny(4096, or_bits=512 | 1024))
        st, nan_rows = self._run(env, steps=3)
        self.assertEqual(nan_rows, 0)
        self.assertEqual(env.raise_on_overflow(st), 512 | 1024)
        env = self._wrap(Tiny(4096, or_bits=512 | 64))
        st, nan_rows = self._run(env, steps=3)
        self.assertEqual(nan_rows, self.N)
        with self.assertRaises(W.WarpOverflowError):
            env.raise_on_overflow(st)

    def test_check_off_keeps_the_bits_and_the_numbers(self):
        env = self._wrap(Tiny(1), check=False, naconmax=1)
        st, nan_rows = self._run(env)
        self.assertEqual(nan_rows, 0)
        self.assertTrue(W.bad_bits(env.overflow_bits(st)))
        with self.assertRaises(ValueError):
            W.WarpEnvWrapper(Tiny(64), W.resolve_pool("t", naconmax=64), check_overflow="x")

    def test_slots_passthrough_reset_s_and_step_s(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from vmaxrl.slots import SlotSpec

        class SlottedTiny(Tiny):
            truncation_semantics = "reports_truncated"

            def slot_schema(self):
                return {"rew_scale": SlotSpec("rew_scale", "float32", (), 1.0)}

            def prepare_slots(self, slots):
                return dict(slots, rew_twice=2.0 * slots["rew_scale"])

            def reset_s(self, rng, slots):
                d, obs = super().reset(rng)
                return (d, jnp.asarray(slots["rew_scale"], jnp.float32)), obs

            def step_s(self, state, action, slots):
                d, sc = state
                d2, obs, rew, done, _ = super().step(d, action)
                info = {"terminated": jnp.bool_(False), "truncated": jnp.bool_(False)}
                return (d2, sc), obs, rew * slots["rew_twice"], done, info

        base = SlottedTiny(4096)
        env = self._wrap(base)
        self.assertEqual(env.truncation_semantics, "reports_truncated")
        self.assertEqual(sorted(env.slot_schema()), ["rew_scale"])
        sl = env.prepare_slots({"rew_scale": jnp.float32(3.0)})
        self.assertAlmostEqual(float(sl["rew_twice"]), 6.0)
        keys = jax.random.split(jax.random.PRNGKey(11), self.N)
        acts = jax.random.uniform(jax.random.PRNGKey(12), (self.N, 1), minval=-1.0, maxval=1.0)
        st, obs = jax.jit(jax.vmap(env.reset_s, in_axes=(0, None)))(keys, sl)
        st2, obs2, rew, done, info = jax.jit(jax.vmap(env.step_s, in_axes=(0, 0, None)))(st, acts, sl)
        self.assertTrue(np.isfinite(np.asarray(obs2)).all())
        self.assertIn("terminated", info)
        self.assertIn("truncated", info)
        # Control: scaling slot by 0 gives exact 0 reward with no recompile of different values
        sl0 = env.prepare_slots({"rew_scale": jnp.float32(0.0)})
        _, _, rew0, _, _ = jax.jit(jax.vmap(env.step_s, in_axes=(0, 0, None)))(st, acts, sl0)
        np.testing.assert_array_equal(np.asarray(rew0), np.zeros((self.N,), np.float32))
        self.assertGreater(float(np.max(np.abs(np.asarray(rew)))), 0.0)


# ======================================================================================
@unittest.skipUnless(_have("brax"), NEEDS_BRAX)
@unittest.skipUnless(_have_warp(), NEEDS_WARP)
class TestBraxWarp(unittest.TestCase):
    N = 4

    @classmethod
    def setUpClass(cls):
        from vmaxrl import envs
        cls.warp = envs.BraxEnv("ant", physics="warp", warp_n_worlds=cls.N)
        cls.mjx = envs.BraxEnv("ant")

    def test_describe_and_receipt(self):
        self.assertEqual(self.warp.physics, "warp")
        self.assertEqual(self.warp.describe(),
                         self.mjx.describe() + " physics=warp naconmax=%d njmax=%d"
                         % (W.POOL["ant"][0] * self.N, W.POOL["ant"][1]))
        # brax's mjx settings for ant (1 Newton iteration, 4 line-search) reach the Warp model
        self.assertIn("opt.iterations", self.warp.warp_receipt["copied"])
        self.assertIn("opt.ls_iterations", self.warp.warp_receipt["copied"])
        m = self.warp._env._pipeline.mjm
        self.assertEqual((int(m.opt.iterations), int(m.opt.ls_iterations)), (1, 4))
        self.assertEqual(self.warp.specs()[:3], self.mjx.specs()[:3])

    def test_same_reset_observation_as_mjx(self):
        """ant's observation is (q[2:], qd).  brax's reset adds noise to q, so the root
        quaternion q[3:7] (observation 1..4) is not unit length; MJX's forward writes it back
        normalised, Warp's keeps it as given.  Everything else is the same state."""
        import jax
        import numpy as np
        keys = jax.random.split(jax.random.PRNGKey(5), self.N)
        _, ow = jax.jit(jax.vmap(self.warp.reset))(keys)
        _, om = jax.jit(jax.vmap(self.mjx.reset))(keys)
        ow, om = np.asarray(ow).copy(), np.asarray(om)
        quat = ow[:, 1:5]
        self.assertTrue((np.abs(np.linalg.norm(quat, axis=1) - 1) > 1e-3).any())
        np.testing.assert_allclose(np.linalg.norm(om[:, 1:5], axis=1), 1.0, atol=1e-5)
        ow[:, 1:5] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        np.testing.assert_allclose(ow, om, rtol=0, atol=1e-5)

    def test_engine_loop_runs_without_overflow(self):
        import numpy as np
        st, obs = autoreset_loop(self.warp, self.N, 8)
        self.assertTrue(all(np.isfinite(np.asarray(o)).all() for o in obs))
        self.assertEqual(W.bad_bits(self.warp._warp.raise_on_overflow(st)), 0)

    def test_auto_on_cpu_is_the_default_object(self):
        import jax
        from vmaxrl import envs
        if W.device_kind() != "cpu":
            self.skipTest("auto chooses by device; this checks the CPU rule (on %s)"
                          % jax.devices()[0].platform)
        e = envs.BraxEnv("ant", physics="auto")
        self.assertEqual((e.physics, e._warp), ("mjx", None))
        self.assertEqual(e.describe(), self.mjx.describe())

    def test_refusals(self):
        from vmaxrl import envs
        with self.assertRaises(ValueError):
            envs.BraxEnv("halfcheetah", backend="positional", physics="warp", warp_n_worlds=2)
        with self.assertRaises(ValueError) as cm:
            envs.BraxEnv("ant", physics="warp")
        self.assertIn("warp_n_worlds", str(cm.exception))

    def test_nv_table_matches_the_models(self):
        from brax import envs as be
        for name in ("ant", "halfcheetah", "humanoid"):
            self.assertEqual(int(be.get_environment(name, backend="mjx").sys.mj_model.nv),
                             W.NV[name], name)


@unittest.skipUnless(_have("brax"), NEEDS_BRAX)
@unittest.skipUnless(_have_warp(), NEEDS_WARP)
class TestRealEngine(unittest.TestCase):
    def test_engine_run_steps_a_warp_env(self):
        """engine.run itself (warm-up, updates, autoreset in post_step) on brax ant with Warp,
        through the root gate's own minimal run; the pool is sized for its lanes x envs."""
        import test_engine_drives_every_family as G
        from vmaxrl import envs
        env = envs.BraxEnv("ant", physics="warp", warp_n_worlds=G.LANES * G.ENVS)
        r = G.drive_minimal_run(G._make("sac"), env=env)
        self.assertEqual(r["report"].n_lanes, G.LANES)
        self.assertGreater(r["updates_logged"], 0)


@unittest.skipUnless(_have("brax"), NEEDS_BRAX)
class TestDefaultUnchanged(unittest.TestCase):
    CASES = (("ant", "mjx"), ("halfcheetah", "positional"))

    def test_default_is_the_bare_brax_environment(self):
        import jax
        import jax.numpy as jnp
        from brax.mjx import pipeline as brax_mjx_pipeline
        from vmaxrl import envs
        for env_id, backend in self.CASES:
            e = envs.BraxEnv(env_id, backend=backend)
            self.assertEqual((e.physics, e._warp), ("mjx", None))
            self.assertEqual(e.describe(), "brax:%s backend=%s (obs=%d act=%d ep_len=%d)" % (
                env_id, backend, e._obs_dim, e._act_dim, 1000))
            if backend == "mjx":
                self.assertIs(e._env._pipeline, brax_mjx_pipeline)
            bare = e._env
            k = jax.random.PRNGKey(0)
            a = jnp.zeros((e._act_dim,))

            # The adapter's reset and step before the physics option, verbatim (named as the
            # adapter's methods, since jit puts the function name into the module name).
            def reset(rng):
                st = bare.reset(rng)
                return st, st.obs

            def step(state, action):
                nxt = bare.step(state, action)
                return nxt, nxt.obs, nxt.reward, nxt.done, {}
            st, _ = reset(k)
            self.assertEqual(jax.jit(e.reset).lower(k).as_text(),
                             jax.jit(reset).lower(k).as_text())
            self.assertEqual(jax.jit(e.step).lower(st, a).as_text(),
                             jax.jit(step).lower(st, a).as_text())


# ======================================================================================
@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
@unittest.skipUnless(_bench_dir(), NEEDS_REF)
@unittest.skipUnless(_have_warp(), NEEDS_WARP)
class TestPlayground(unittest.TestCase):
    N = 4

    def _impl(self, e):
        return str(e._find_holder("_mjx_model")._mjx_model.impl)

    def test_default_is_safe_mjx_and_preserves_registry_config(self):
        import numpy as np
        from mujoco_playground import registry
        from vmaxrl import envs
        self.assertEqual(registry.get_default_config("HumanoidWalk").impl, "warp")
        # default (physics=None): safely selects "mjx" for native playground tasks so the
        # engine's autoreset works out of the box, without mutating playground's own registry
        d = envs.PlaygroundEnv("HumanoidWalk")
        self.assertEqual(d.physics, "mjx")
        self.assertIn("JAX", self._impl(d))
        self.assertIsNone(d._warp)
        self.assertNotIn("physics=", d.describe())
        self.assertEqual(registry.get_default_config("HumanoidWalk").impl, "warp")
        _, obs_d = autoreset_loop(d, self.N, 2, reset_every=1)
        self.assertTrue(np.isfinite(np.asarray(obs_d[-1])).all())
        # explicit physics="mjx" gives the same backend and describe()
        e = envs.PlaygroundEnv("HumanoidWalk", physics="mjx")
        self.assertEqual(e.physics, "mjx")
        self.assertIn("JAX", self._impl(e))
        self.assertEqual(e.describe(), d.describe())
        self.assertEqual(registry.get_default_config("HumanoidWalk").impl, "warp")
        _, obs = autoreset_loop(e, self.N, 3)
        self.assertTrue(np.isfinite(np.asarray(obs[-1])).all())

    def _warp_run(self, env_id):
        import numpy as np
        from vmaxrl import envs
        e = envs.PlaygroundEnv(env_id, physics="warp", warp_n_worlds=self.N)
        self.assertEqual(e.physics, "warp")
        self.assertIn("WARP", self._impl(e))
        self.assertIn(" physics=warp naconmax=", e.describe())
        st, obs = autoreset_loop(e, self.N, 4)
        self.assertTrue(all(np.isfinite(np.asarray(o)).all() for o in obs))
        self.assertEqual(W.bad_bits(e._warp.raise_on_overflow(st)), 0)
        return e

    def test_warp_humanoid_walk(self):
        self._warp_run("HumanoidWalk")

    def test_warp_humanoid_via_make_env(self):
        e = self._warp_run("BerkeleyHumanoidJoystickFlatTerrainViaMakeEnv")
        self.assertEqual(e.specs()[0].shape, (52,))

    def test_bench_ids_refuse_warp(self):
        from vmaxrl import envs
        with self.assertRaises(ValueError):
            envs.PlaygroundEnv("h1-walk", physics="warp", warp_n_worlds=2)

    def test_unregistered_name_is_left_alone_unless_warp_is_asked(self):
        with W.playground_config("_s3_nowhere", "jax") as changed:
            self.assertFalse(changed)
        with self.assertRaises(ValueError):
            with W.playground_config("_s3_nowhere", "warp", W.resolve_pool("x", naconmax=8)):
                pass

    def test_config_without_impl_is_left_alone(self):
        from ml_collections import config_dict
        from mujoco_playground._src import dm_control_suite as S
        S._cfgs["_s3_noimpl"] = lambda: config_dict.create(episode_length=5)
        try:
            with W.playground_config("_s3_noimpl", "jax") as has_impl:
                self.assertFalse(has_impl)
                self.assertNotIn("impl", S._cfgs["_s3_noimpl"]())
        finally:
            del S._cfgs["_s3_noimpl"]


@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
@unittest.skipUnless(_have_warp(), NEEDS_WARP)
class TestPlaygroundPublicInstall(unittest.TestCase):
    """Playground family works in a clean install WITHOUT GRID_BENCH_DIR / train_bench."""

    def test_register_and_native_load_without_train_bench(self):
        import subprocess
        import sys
        import json
        here = os.path.dirname(os.path.abspath(__file__))
        src = os.path.join(os.path.dirname(here), "src")
        env = {k: v for k, v in os.environ.items() if k != "GRID_BENCH_DIR"}
        env["PYTHONPATH"] = src
        env.update(PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu",
                   CUDA_VISIBLE_DEVICES="", GRID_BOOT_QUIET="1", GRID_CACHE_SEED="0")
        code = (
            "import json, jax\n"
            "from vmaxrl import registry, envs\n"
            "reg = registry.load_builtins(overwrite=True)\n"
            "assert 'playground' in reg['envs'], reg\n"
            "e = registry.get_env('playground', env_id='CartpoleBalance')\n"
            "st, obs = jax.jit(e.reset)(jax.random.PRNGKey(0))\n"
            "st, obs, rew, done, _ = jax.jit(e.step)(st, jax.numpy.zeros(e.specs()[1].shape))\n"
            "bench_err = None\n"
            "try:\n"
            "    envs.PlaygroundEnv('h1-walk')\n"
            "except ModuleNotFoundError as ex:\n"
            "    bench_err = ex.name\n"
            "print(json.dumps({'obs': list(obs.shape), 'ep_len': e.specs()[2], "
            "'physics': e.physics, 'bench_err': bench_err}))\n"
        )
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        res = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(res["obs"], [5])
        self.assertEqual(res["ep_len"], 1000)
        self.assertEqual(res["physics"], "mjx")
        self.assertEqual(res["bench_err"], "train_bench")


if __name__ == "__main__":
    unittest.main()
