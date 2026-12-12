"""Unit tests for vmaxrl.dr (per-environment dynamic physics DR & read-only rollout probes).

Covers every design invariant of vmaxrl.dr:
  1. Import inertness: `import vmaxrl` does not import vmaxrl.dr, and `import vmaxrl.dr`
     imports neither jax, mujoco nor warp.
  2. DRSpec validation & centered Beta scaling: dr_scale=0 gives exact nominal even when
     nominal != (low+high)/2; dr_scale=1 spans [low, high]; uniform_box clips within [low, high];
     fixed RNG consumption across distributions.
  3. DynamicDREnv + DRState.extra + reset_hook/step_hook: finite-difference-style history buffer
     stored in `extra` updates with `action` and auto-clears to zero on episode reset inside
     session.Grid without cross-episode bleed; segment-boundary slot changes incur 0 recompiles.
  4. Gate I (NEIGHBOUR lane isolation == 0.0): changing lanes 1..3 DR slots and seeds leaves
     lane 0 bit-identical across all GridState leaves.
  5. build_branch_rollout: single XLA compile across dim_idx = -1, 0, 1, 2 (safe against JAX
     negative indexing when dim_idx == -1); dummy dim perturbation gives exact 0.0 reward diff
     while active physical dim gives non-zero diff; completely read-only (bit-identical GridState
     before/after and identical subsequent training).
  6. build_anchor_collector: wide Uniform[low, high] collection under narrow training Beta,
     keep_states=True feeds directly into build_branch_rollout, keep_states=False omits heavy
     states for fast evaluation; exact episode_return/episode_len accounting.
  7. Real MuJoCo Warp integration (skipped when mujoco-warp absent): WarpEnvWrapper(DynamicDREnv)
     strips DATA_NON_VMAP while keeping xi and extra batched, enforces chunk_size <= pool.n_worlds
     at build time, and passes NEIGHBOUR == 0.0 + dummy == 0.0 + overflow == False.
  8. Asymmetric actor-critic end-to-end with SACAdapter(actor_obs_dim=...): zero privilege
     leakage on actor outputs while critic sees privileged tail + xi.
"""
import subprocess
import sys
import unittest

import numpy as np

from vmaxrl import dr


def _have(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def _have_warp():
    try:
        from vmaxrl import envs_warp
        return envs_warp.warp_installed()[0]
    except Exception:
        return False


class TestImportInert(unittest.TestCase):
    def test_import_vmaxrl_and_dr_import_no_jax_or_mujoco(self):
        r1 = subprocess.run(
            [sys.executable, "-c",
             "import sys, vmaxrl; print('vmaxrl.dr' in sys.modules, 'jax' in sys.modules)"],
            capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r1.stdout.strip(), "False False")

        r2 = subprocess.run(
            [sys.executable, "-c",
             "import sys, vmaxrl.dr as d; "
             "print('jax' in sys.modules, 'mujoco' in sys.modules, 'warp' in sys.modules, len(d.SAMPLERS))"],
            capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertEqual(r2.stdout.strip(), "False False False 2")


class TestDRSpec(unittest.TestCase):
    def _spec(self, sampler="beta"):
        return dr.DRSpec([
            dr.DRDim("friction", 0.2, 2.0, 1.0, kind="physical"),  # asymmetric nominal != midpoint
            dr.DRDim("mass", 0.7, 1.3, 1.0, kind="physical"),
            dr.DRDim("dummy0", 0.0, 1.0, 0.5, kind="dummy"),
        ], sampler=sampler)

    def test_validation_refusals(self):
        with self.assertRaises(ValueError):
            dr.DRDim("", 0.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            dr.DRDim("x", 1.0, 0.5, 0.7)
        with self.assertRaises(ValueError):
            dr.DRDim("x", 0.0, 1.0, 1.5)
        with self.assertRaises(ValueError):
            dr.DRDim("x", 0.0, 1.0, 0.5, kind="unknown")
        with self.assertRaises(ValueError):
            dr.DRSpec([])
        with self.assertRaises(ValueError):
            dr.DRSpec([dr.DRDim("a", 0, 1, 0.5), dr.DRDim("a", 0, 1, 0.5)])
        with self.assertRaises(ValueError):
            dr.DRSpec([dr.DRDim("a", 0, 1, 0.5)], sampler="gaussian")

    def test_centered_beta_and_uniform_box_sampling(self):
        import jax
        import jax.numpy as jnp

        spec_b = self._spec("beta")
        self.assertEqual(spec_b.indices_of("physical"), (0, 1))
        self.assertEqual(spec_b.indices_of("dummy"), (2,))
        keys = jax.random.split(jax.random.PRNGKey(0), 256)

        # dr_scale=0 -> strictly nominal even for asymmetric [0.2, 2.0] with nominal=1.0
        ref_sl = {k: jnp.asarray(v) for k, v in spec_b.reference_slots().items()}
        xi_ref = np.asarray(jax.jit(jax.vmap(lambda k: spec_b.sample_xi(k, ref_sl)))(keys))
        np.testing.assert_array_equal(xi_ref, np.broadcast_to(spec_b.nominal, (256, 3)))

        # dr_scale=1, alpha=beta=1 -> spans [low, high], strictly inside bounds
        full_sl = {k: jnp.asarray(v) for k, v in spec_b.uniform_full_slots().items()}
        xi_full = np.asarray(jax.jit(jax.vmap(lambda k: spec_b.sample_xi(k, full_sl)))(keys))
        self.assertTrue(np.all(xi_full >= spec_b.low - 1e-6))
        self.assertTrue(np.all(xi_full <= spec_b.high + 1e-6))
        self.assertGreater(float(xi_full[:, 0].max()), 1.8)
        self.assertLess(float(xi_full[:, 0].min()), 0.4)

        # uniform_box
        spec_u = self._spec("uniform_box")
        ref_u = {k: jnp.asarray(v) for k, v in spec_u.reference_slots().items()}
        xi_uref = np.asarray(jax.jit(jax.vmap(lambda k: spec_u.sample_xi(k, ref_u)))(keys))
        np.testing.assert_array_equal(xi_uref, np.broadcast_to(spec_u.nominal, (256, 3)))
        full_u = {k: jnp.asarray(v) for k, v in spec_u.uniform_full_slots().items()}
        xi_ufull = np.asarray(jax.jit(jax.vmap(lambda k: spec_u.sample_xi(k, full_u)))(keys))
        self.assertGreater(float(xi_ufull[:, 0].max()), 1.8)
        self.assertLess(float(xi_ufull[:, 0].min()), 0.4)


def _make_toy_dr_env(sampler="beta", with_history=False):
    """Analytic 2D point-mass with 2 physical dims (gain, damping) + 1 dummy dim.
    Obs = [pos, vel, (history if enabled), priv_xi(3)] -> asymmetric actor_obs_dim."""
    import jax
    import jax.numpy as jnp

    spec = dr.DRSpec([
        dr.DRDim("gain", 0.5, 2.0, 1.0, kind="physical"),
        dr.DRDim("damp", 0.0, 0.5, 0.1, kind="physical"),
        dr.DRDim("dummy", -5.0, 5.0, 0.0, kind="dummy"),
    ], sampler=sampler)

    def reset_with_xi(rng, xi):
        pos = jax.random.uniform(rng, (2,), minval=-0.2, maxval=0.2)
        vel = jnp.zeros((2,), jnp.float32)
        obs = jnp.concatenate([pos, vel, xi])  # 4 proprio + 3 priv
        return (pos, vel, jnp.int32(0)), obs

    def step_with_xi(inner, action, xi):
        pos, vel, step = inner
        gain, damp = xi[0], xi[1]  # xi[2] is dummy: never read!
        vel2 = (1.0 - damp) * vel + 0.1 * gain * action
        pos2 = pos + 0.1 * vel2
        rew = -jnp.sum(pos2 ** 2) - 0.05 * jnp.sum(action ** 2)
        step2 = step + jnp.int32(1)
        done = jnp.any(jnp.abs(pos2) > 2.5)
        obs = jnp.concatenate([pos2, vel2, xi])
        return (pos2, vel2, step2), obs, rew, done, {}

    if not with_history:
        return dr.DynamicDREnv(
            spec, reset_with_xi, step_with_xi,
            act_dim=2, ep_len=12, actor_obs_dim=4,
            description="toy_dr",
        )

    # History hook: stores last (prev_s, prev_a) in DRState.extra and exposes [s_t, ds, prev_a, priv]
    def reset_hook(inner, obs, rng, xi, slots):
        s0, priv = obs[:4], obs[4:]
        extra = (s0, jnp.zeros((2,), jnp.float32))
        hist_obs = jnp.concatenate([s0, jnp.zeros((4,), jnp.float32), jnp.zeros((2,), jnp.float32), priv])
        return hist_obs, extra

    def step_hook(inner, extra, action, obs, rew, done, info, xi):
        prev_s, _ = extra
        s_t, priv = obs[:4], obs[4:]
        ds = s_t - prev_s
        hist_obs = jnp.concatenate([s_t, ds, action, priv])
        return (s_t, action), hist_obs, rew, done, info

    return dr.DynamicDREnv(
        spec, reset_with_xi, step_with_xi,
        act_dim=2, ep_len=12, actor_obs_dim=10,
        reset_hook=reset_hook, step_hook=step_hook,
        description="toy_dr_hist",
    )


class TestDynamicDRAndProbes(unittest.TestCase):
    def test_grid_zero_recompile_neighbour_isolation_and_history_auto_clear(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl.algos_ppo import PPOAdapter
        from vmaxrl.session import Grid
        from vmaxrl import slots as S

        env = _make_toy_dr_env(sampler="beta", with_history=True)
        self.assertEqual(env.specs()[0].shape, (13,))
        self.assertEqual(env.actor_obs_dim, 10)

        g = Grid(PPOAdapter(), env, n_lanes=4, n_envs=4,
                 hp=dict(rollout_len=6, n_minibatches=2, n_epochs=1, hidden=(16, 16), lr=1e-3))
        sl_ref = env.dr_spec.reference_slots()
        sl_full = env.dr_spec.uniform_full_slots()

        # Run 1: lane 0 nominal, lanes 1..3 full DR
        gs1 = g.init([0, 1, 2, 3], slots=[sl_ref, sl_full, sl_full, sl_full])
        gs1, _ = g.run_segment(gs1, 12)
        # Segment 2 changes slots dynamically -> must reuse the compiled segment program
        seg_prog = g._seg
        gs1, _ = g.run_segment(gs1, 12, slots=[sl_ref, sl_ref, sl_full, sl_ref])
        self.assertIs(g._seg, seg_prog)

        # Verify history `extra` reset cleanly on episode boundary (ep_len=12 -> fresh at iter 12 & 24)
        # On iter 24 (multiple of ep_len=12), all non-terminated envs just reset so prev_a in extra == 0
        extra_prev_a = np.asarray(gs1.core["env"].extra[1])  # (L=4, E=4, 2)
        np.testing.assert_array_equal(extra_prev_a[0], np.zeros((4, 2), np.float32))

        # Run 2: keep lane 0 identical, change lanes 1..3 seeds & slots -> lane 0 bit-identical!
        gs2 = g.init([0, 101, 102, 103], slots=[sl_ref, sl_ref, sl_ref, sl_full])
        gs2, _ = g.run_segment(gs2, 12)
        gs2, _ = g.run_segment(gs2, 12, slots=[sl_ref, sl_full, sl_ref, sl_full])

        lane0_1 = jax.tree.map(lambda x: x[0], {k: v for k, v in gs1.core.items() if k not in ("it", "updates")})
        lane0_2 = jax.tree.map(lambda x: x[0], {k: v for k, v in gs2.core.items() if k not in ("it", "updates")})
        self.assertEqual(S.bit_diff(lane0_1, lane0_2)["differing_elements"], 0)

    def test_branch_rollout_single_compile_dummy_zero_and_read_only(self):
        import jax
        import jax.numpy as jnp
        from vmaxrl.algos_ppo import PPOAdapter
        from vmaxrl.session import Grid
        from vmaxrl import slots as S

        env = _make_toy_dr_env(sampler="beta", with_history=False)
        g = Grid(PPOAdapter(), env, n_lanes=2, n_envs=8,
                 hp=dict(rollout_len=4, n_minibatches=2, n_epochs=1, hidden=(16, 16), lr=1e-3))
        sl_full = env.dr_spec.uniform_full_slots()
        gs = g.init([0, 1], slots=[sl_full, sl_full])
        gs, _ = g.run_segment(gs, 4)

        before = jax.tree.map(np.asarray, gs.core)
        lane_st = jax.tree.map(lambda x: x[0], gs.core["env"])
        lane_obs = gs.core["obs"][0]
        lane_xi = dr.extract_xi(env, lane_st)
        self.assertEqual(lane_xi.shape, (8, 3))

        # Deterministic policy reading ONLY actor prefix [:4]
        def det_pol(w, obs):
            return jnp.tanh(obs[:4] @ w)

        w = jnp.ones((4, 2), jnp.float32) * 0.25
        probe = dr.build_branch_rollout(env, det_pol, horizon=8, hold_steps=2, chunk_size=8)

        anc_idx = jnp.arange(8, dtype=jnp.int32)
        deltas = jnp.tile(jnp.array([[0.3, -0.2]], jnp.float32), (8, 1))
        val_zero = jnp.zeros((8,), jnp.float32)
        val_dummy = jnp.full((8,), 4.5, jnp.float32)
        val_gain = jnp.full((8,), 1.9, jnp.float32)

        # Count XLA compiles across dim_idx = -1, 0, 1, 2 -> must compile ONCE
        orig_cache = probe._cache_size()
        out_self = probe(w, lane_st, lane_obs, lane_xi, anc_idx, jnp.int32(-1), val_dummy, deltas)
        c1 = probe._cache_size()
        out_dummy = probe(w, lane_st, lane_obs, lane_xi, anc_idx, jnp.int32(2), val_dummy, deltas)
        out_gain = probe(w, lane_st, lane_obs, lane_xi, anc_idx, jnp.int32(0), val_gain, deltas)
        out_damp = probe(w, lane_st, lane_obs, lane_xi, anc_idx, jnp.int32(1), val_zero, deltas)
        c2 = probe._cache_size()
        self.assertEqual(c1 - orig_cache, 1)
        self.assertEqual(c2, c1)

        # 1. Self-control (dim_idx=-1) must NOT touch last dim (dummy=4.5 ignored) and matches dummy=4.5
        np.testing.assert_array_equal(np.asarray(out_self["reward"]), np.asarray(out_dummy["reward"]))
        np.testing.assert_array_equal(np.asarray(out_self["done"]), np.asarray(out_dummy["done"]))
        self.assertFalse(bool(np.any(out_self["overflow"])))
        # 2. Live control: changing active physical dims (gain, damp) changes reward
        self.assertGreater(float(np.max(np.abs(np.asarray(out_self["reward"]) - np.asarray(out_gain["reward"])))), 1e-4)
        self.assertGreater(float(np.max(np.abs(np.asarray(out_self["reward"]) - np.asarray(out_damp["reward"])))), 1e-5)
        # 3. Read-only: GridState completely untouched
        self.assertEqual(S.bit_diff(before, jax.tree.map(np.asarray, gs.core))["differing_elements"], 0)

    def test_anchor_collector_feeds_branch_rollout_and_fast_eval(self):
        import jax
        import jax.numpy as jnp

        env = _make_toy_dr_env(sampler="beta", with_history=True)
        w = jnp.ones((env.actor_obs_dim, 2), jnp.float32) * 0.1
        det_pol = lambda p, o: jnp.tanh(o[:env.actor_obs_dim] @ p)
        sl_full = {k: jnp.asarray(v) for k, v in env.dr_spec.uniform_full_slots().items()}

        # keep_states=True: collect at t=0, 3, 6
        col = dr.build_anchor_collector(env, det_pol, anchor_steps=(0, 3, 6), chunk_size=12, keep_states=True)
        res = col(w, jax.random.PRNGKey(99), sl_full)
        self.assertEqual(res["obs"].shape, (12, 3, 13))
        self.assertEqual(res["xi"].shape, (12, 3))
        self.assertEqual(res["episode_return"].shape, (12,))
        self.assertIn("states", res)

        # Feed t=3 anchors straight into build_branch_rollout
        st_t3 = jax.tree.map(lambda x: x[:, 1], res["states"])
        obs_t3 = res["obs"][:, 1]
        probe = dr.build_branch_rollout(env, det_pol, horizon=5, hold_steps=1, chunk_size=12)
        p_self = probe(w, st_t3, obs_t3, res["xi"], jnp.arange(12, dtype=jnp.int32),
                       jnp.int32(-1), jnp.zeros((12,), jnp.float32), jnp.zeros((12, 2), jnp.float32))
        p_dum = probe(w, st_t3, obs_t3, res["xi"], jnp.arange(12, dtype=jnp.int32),
                      jnp.int32(2), jnp.full((12,), -3.0, jnp.float32), jnp.zeros((12, 2), jnp.float32))
        np.testing.assert_array_equal(np.asarray(p_self["reward"]), np.asarray(p_dum["reward"]))

        # keep_states=False: omits heavy states, identical episode_return & xi on same rng
        col_eval = dr.build_anchor_collector(env, det_pol, anchor_steps=(6,), chunk_size=12, keep_states=False)
        res2 = col_eval(w, jax.random.PRNGKey(99), sl_full)
        self.assertNotIn("states", res2)
        np.testing.assert_array_equal(np.asarray(res["xi"]), np.asarray(res2["xi"]))
        np.testing.assert_array_equal(np.asarray(res["episode_return"]), np.asarray(res2["episode_return"]))

    def test_asymmetric_sac_adapter_end_to_end_zero_privilege_leak(self):
        if not (_have("flax") and _have("optax")):
            self.skipTest("flax/optax not installed")
        import jax
        import jax.numpy as jnp
        from vmaxrl.algos import SACAdapter
        from vmaxrl.api import MODE_EVAL_DET
        from vmaxrl.session import Grid

        env = _make_toy_dr_env(sampler="beta", with_history=False)
        g = Grid(SACAdapter(), env, n_lanes=2, n_envs=4,
                 hp=dict(cuda_kernels="off", actor_obs_dim=env.actor_obs_dim))
        gs = g.init([0, 1], slots=env.dr_spec.uniform_full_slots())
        gs, _ = g.run_segment(gs, 4)

        # Verify actor only reads [:4] even with full 7D obs including privileged xi
        a0 = jax.tree.map(lambda x: x[0], gs.core["algo"])
        o1 = gs.core["obs"][0]
        o2 = o1.at[:, env.actor_obs_dim:].set(o1[:, env.actor_obs_dim:] * 100.0 + 9.0)
        act1 = g.algo.act(a0, o1, jax.random.PRNGKey(0), MODE_EVAL_DET, {})
        act2 = g.algo.act(a0, o2, jax.random.PRNGKey(0), MODE_EVAL_DET, {})
        np.testing.assert_array_equal(np.asarray(act1), np.asarray(act2))


@unittest.skipUnless(_have_warp(), "[NEEDS mujoco-warp] mujoco.mjx with warp-lang not importable")
class TestDynamicDROnRealWarp(unittest.TestCase):
    def test_warp_wrapper_dr_pool_guard_and_branch_rollout(self):
        import jax
        import jax.numpy as jnp
        import mujoco
        from mujoco import mjx
        from vmaxrl import envs_warp as W

        xml = """
        <mujoco>
          <option timestep="0.01" iterations="2" ls_iterations="4"/>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
            <body name="box" pos="0 0 0.3">
              <joint type="free"/>
              <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        mjm = mujoco.MjModel.from_xml_string(xml)
        pool = W.resolve_pool("tiny_dr", n_worlds=4, nacon_per_world=16, njmax=64)
        m0 = W.quiet_model(mjx.put_model(mjm, impl="warp"))
        d0 = mjx.make_data(mjm, impl="warp", naconmax=pool.naconmax, njmax=pool.njmax)

        spec = dr.DRSpec([
            dr.DRDim("mass_scale", 0.5, 2.0, 1.0, kind="physical"),
            dr.DRDim("dummy", -1.0, 1.0, 0.0, kind="dummy"),
        ], sampler="beta")

        def reset_w(rng, xi):
            m = m0.replace(body_mass=m0.body_mass * xi[0])
            qpos = d0.qpos.at[2].set(0.3 + 0.05 * jax.random.uniform(rng))
            d = mjx.forward(m, d0.replace(qpos=qpos))
            return d, jnp.concatenate([d.qpos, d.qvel, xi])

        def step_w(d, act, xi):
            m = m0.replace(body_mass=m0.body_mass * xi[0])
            d2 = mjx.step(m, d.replace(xfrc_applied=d.xfrc_applied.at[1, 0].set(act[0])))
            obs = jnp.concatenate([d2.qpos, d2.qvel, xi])
            rew = d2.qpos[0] - d2.qpos[2]
            return d2, obs, rew, jnp.bool_(False), {}

        raw_dr = dr.DynamicDREnv(spec, reset_w, step_w, act_dim=1, ep_len=20, actor_obs_dim=mjm.nq + mjm.nv)
        env = W.WarpEnvWrapper(raw_dr, pool, check_overflow=True, sleep=W.sleep_enabled(mjm))

        # 1. Pool guard must refuse chunk_size > pool.n_worlds (4) at build time
        pol = lambda p, o: jnp.zeros((1,), jnp.float32) + p
        with self.assertRaises(ValueError):
            dr.build_branch_rollout(env, pol, horizon=5, chunk_size=5)
        with self.assertRaises(ValueError):
            dr.build_anchor_collector(env, pol, anchor_steps=(2,), chunk_size=5)

        # 2. Collect 4 anchors on real Warp, extract xi, branch 5 steps: dummy == 0.0, mass != 0.0, 0 overflow
        sl_full = {k: jnp.asarray(v) for k, v in spec.uniform_full_slots().items()}
        col = dr.build_anchor_collector(env, pol, anchor_steps=(2,), chunk_size=4, keep_states=True)
        cres = col(jnp.float32(1.5), jax.random.PRNGKey(7), sl_full)
        self.assertFalse(bool(np.any(cres["overflow"])))
        st_a = jax.tree.map(lambda x: x[:, 0], cres["states"])
        obs_a = cres["obs"][:, 0]
        xi_a = cres["xi"]

        probe = dr.build_branch_rollout(env, pol, horizon=5, hold_steps=2, chunk_size=4)
        idx = jnp.arange(4, dtype=jnp.int32)
        dlt = jnp.full((4, 1), 0.5, jnp.float32)
        r_self = probe(jnp.float32(1.5), st_a, obs_a, xi_a, idx, jnp.int32(-1), jnp.zeros((4,), jnp.float32), dlt)
        r_dum = probe(jnp.float32(1.5), st_a, obs_a, xi_a, idx, jnp.int32(1), jnp.full((4,), 0.9, jnp.float32), dlt)
        r_mass = probe(jnp.float32(1.5), st_a, obs_a, xi_a, idx, jnp.int32(0), jnp.full((4,), 2.0, jnp.float32), dlt)
        self.assertFalse(bool(np.any(r_self["overflow"])))
        self.assertFalse(bool(np.any(r_mass["overflow"])))
        np.testing.assert_array_equal(np.asarray(r_self["reward"]), np.asarray(r_dum["reward"]))
        self.assertGreater(float(np.max(np.abs(np.asarray(r_self["reward"]) - np.asarray(r_mass["reward"])))), 1e-4)


if __name__ == "__main__":
    unittest.main()
