"""vmaxrl.offline: dataset exactness, flow matching, IQL, one-step distillation, lane isolation.

On CPU.  Every check that is a promise of the package is judged at its stated threshold;
readings that are recorded rather than judged are printed with a READING prefix.

  DATASET    gather_sequence against an independent numpy loop, every start index of a
             dataset with trajectory ends, a length-1 trajectory and zero masks: maxdiff
             exactly 0.0 on every field.  Discounted reward windows against a float64 loop
             cast once: exactly 0.0.  Inside a trajectory the windows equal the action-chunking
             reference sampler's formulas.  OGBench raw-file processing on the layout of
             OGBench's own docstring.
  FLOW       a linear-Gaussian and a two-mode toy: the flow-matching loss closes at least 90%
             of the gap between v = 0 and the Bayes-optimal floor (pi sigma / 2 for a
             Gaussian, exact-posterior Monte Carlo for two modes), and Euler samples recover
             the conditional mean / spread / both modes.  Guidance weight 0
             (Python 0.0, q_fn=None, and a traced 0.0) gives the unguided samples bit for
             bit; a positive weight raises Q.
  IQL        expectile loss: kappa = 0.5 is half the squared error, kappa = 0.9 weighs
             over- and under-estimates 9 : 1.  The target is target_update(new Q, old Qbar,
             tau) exactly, and within 2.5 float32 ulps (derived bound) of numpy's three-rounding
             tau * Q + (1 - tau) * Qbar (tau 0 and 1 exact).  V and Q reach analytic values: a terminal
             bandit (V = expectile of U[-1, 1]: 0.5 at kappa 0.9, 0 at kappa 0.5; Q(s, a) = a)
             and a bootstrapped constant reward (V = Q = 1 / (1 - gamma), for H = 1 and an
             H = 2 chunk).
  DISTILL    a one-step student fitted to a frozen 10-step Euler teacher on fixed (s, z):
             the held-out MSE falls; the q_weight term raises Q.
  ISOLATION  NEIGHBOUR for each learner (L = 3, the middle lane fixed, the other two lanes'
             seeds, hyperparameters and aux replaced): every state leaf and metric of the
             fixed lane maxdiff == 0.0, with a liveness control (the replaced lane moved).
             TWIN and SINGLE (run_single against the vmapped lane) recorded and held to
             1e-5.  A deliberately broken update that mixes lanes through lax.pmean is
             caught by NEIGHBOUR.
  CHECKPOINT save / restore / continue equals an uninterrupted run, exactly.
  IMPORT     `import vmaxrl` imports neither vmaxrl.offline nor jax.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py, which prints what it actually ran.
"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    import jax
    import jax.numpy as jnp
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

if HAVE_DEPS:
    from vmaxrl.offline import (DistillConfig, FlowConfig, IQLConfig, LANE_AXIS, LaneTrainer,
                                bc_flow_learner, distill_learner, euler_sample,
                                expectile_loss, gather_sequence, iql_learner,
                                load_ogbench_npz, make_device_data, prepare, q_fn,
                                reward_windows, run_single, sample_batch, student_fn,
                                student_sample, target_update, tree_maxdiff, value_fn,
                                velocity_fn)
    from vmaxrl.offline.distill import distill_init, teacher_targets
    from vmaxrl.offline.flow import flow_init
    from vmaxrl.offline.iql import iql_init, iql_update


NPZ = ".npz"


def reading(name, value):
    print("READING %-58s %r" % (name, value))
    sys.stdout.flush()


# ------------------------------------------------------------------------------------------
# toy data
# ------------------------------------------------------------------------------------------
def episodic(n, obs_dim, act_dim, ends, seed=0, masks=None):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, obs_dim)).astype(np.float32)
    term = np.zeros(n, np.float32)
    term[list(ends)] = 1.0
    return {"observations": obs,
            "next_observations": rng.normal(size=(n, obs_dim)).astype(np.float32),
            "actions": rng.uniform(-1, 1, size=(n, act_dim)).astype(np.float32),
            "rewards": rng.normal(size=n).astype(np.float32),
            "masks": (np.ones(n, np.float32) if masks is None else masks),
            "terminals": term}


def ref_sequence(ds, idxs, horizon, discount, eps=1e-5):
    """Independent per-element loop of the dataset.py docstring (float64 sums)."""
    obs = np.asarray(ds["observations"], np.float32)
    nobs = np.asarray(ds["next_observations"], np.float32)
    act = np.clip(np.asarray(ds["actions"], np.float32), -1 + eps, 1 - eps).astype(np.float32)
    r = [float(x) for x in ds["rewards"]]
    m = [float(x) for x in ds["masks"]]
    term = [float(x) for x in ds["terminals"]]
    b = len(idxs)
    out = {"observations": np.zeros((b, obs.shape[1]), np.float32),
           "full_observations": np.zeros((b, horizon, obs.shape[1]), np.float32),
           "actions": np.zeros((b, horizon, act.shape[1]), np.float32),
           "next_observations": np.zeros((b, horizon, obs.shape[1]), np.float32),
           "rewards": np.zeros((b, horizon), np.float32),
           "masks": np.zeros((b, horizon), np.float32),
           "terminals": np.zeros((b, horizon), np.float32),
           "valid": np.zeros((b, horizon), np.float32)}
    for row, t in enumerate(int(x) for x in idxs):
        out["observations"][row] = obs[t]
        ended, total, mk, tm, j = False, 0.0, None, 0.0, t
        for i in range(horizon):
            c = t + i
            if i > 0 and term[c - 1] > 0:
                ended = True
            if not ended:
                j = c
                total = r[c] if i == 0 else total + r[c] * (discount ** i)
                mk = m[c] if i == 0 else min(mk, m[c])
            tm = max(tm, term[c])
            out["full_observations"][row, i] = obs[c]
            out["actions"][row, i] = act[c]
            out["next_observations"][row, i] = nobs[j]
            out["rewards"][row, i] = np.float32(total)
            out["masks"][row, i] = mk
            out["terminals"][row, i] = tm
            out["valid"][row, i] = 0.0 if ended else 1.0
    return out


def max_metric_diff(ma, mb, k):
    return max(float(np.max(np.abs(np.asarray(ma[n][k], np.float64)
                                   - np.asarray(mb[n][k], np.float64)))) for n in ma)


@unittest.skipUnless(HAVE_DEPS, "jax / flax / optax not installed")
class TestDataset(unittest.TestCase):

    ENDS = (6, 13, 14, 25, 39)          # 14: a trajectory of one transition

    def make(self):
        masks = np.ones(40, np.float32)
        masks[[3, 20, 21]] = 0.0
        return episodic(40, 3, 2, self.ENDS, seed=1, masks=masks)

    def test_gather_matches_numpy_loop_every_start(self):
        ds = self.make()
        for horizon, discount in ((1, 0.99), (4, 0.9), (5, 0.999)):
            data = make_device_data(ds, horizon=horizon, discount=discount)
            idxs = np.arange(40 - horizon + 1, dtype=np.int32)
            got = jax.device_get(jax.jit(gather_sequence, static_argnums=2)(
                data, jnp.asarray(idxs), horizon))
            ref = ref_sequence(ds, idxs, horizon, discount)
            for k in ref:
                d = float(np.max(np.abs(np.asarray(got[k], np.float64) - ref[k])))
                reading("gather H=%d %s maxdiff" % (horizon, k), d)
                self.assertEqual(d, 0.0, k)

    def test_window_semantics_across_a_trajectory_end(self):
        ds = self.make()
        h = 4
        data = make_device_data(ds, horizon=h, discount=0.9)
        got = jax.device_get(gather_sequence(data, jnp.asarray([12, 5], jnp.int32), h))
        # start 12: rows 12, 13 (end), 14 (one-step trajectory), 15
        np.testing.assert_array_equal(got["valid"][0], [1, 1, 0, 0])
        np.testing.assert_array_equal(got["terminals"][0], [0, 1, 1, 1])
        for i in (1, 2, 3):
            np.testing.assert_array_equal(got["next_observations"][0, i],
                                          ds["next_observations"][13])
        r = ds["rewards"]
        frozen = np.float32(float(r[12]) + float(r[13]) * 0.9)
        np.testing.assert_array_equal(got["rewards"][0, 1:], [frozen] * 3)
        # start 5: rows 5..8, row 6 ends the trajectory, no zero mask in rows 5..6
        np.testing.assert_array_equal(got["masks"][1], [1, 1, 1, 1])
        got2 = jax.device_get(gather_sequence(data, jnp.asarray([2, 18], jnp.int32), h))
        np.testing.assert_array_equal(got2["masks"][0], [1, 0, 0, 0])     # row 3 mask 0
        np.testing.assert_array_equal(got2["masks"][1], [1, 1, 0, 0])     # row 20 mask 0

    def test_reward_windows_are_float64_exact(self):
        rng = np.random.default_rng(3)
        n, h, g = 3000, 5, 0.999
        r = rng.normal(size=n).astype(np.float32) * 10
        term = (rng.uniform(size=n) < 0.05).astype(np.float32)
        got = reward_windows(r, term, h, g)
        worst, f32_mismatch = 0.0, 0
        for t in range(n - h + 1):
            acc, acc32, alive = 0.0, np.float32(0), True
            for i in range(h):
                if i > 0 and term[t + i - 1] > 0:
                    alive = False
                if alive:
                    acc = float(r[t]) if i == 0 else acc + float(r[t + i]) * (g ** i)
                    acc32 = (np.float32(r[t]) if i == 0
                             else np.float32(acc32 + np.float32(r[t + i]) * np.float32(g ** i)))
                worst = max(worst, abs(float(got[t, i]) - float(np.float32(acc))))
                f32_mismatch += int(np.float32(acc) != acc32)
        reading("reward_windows vs float64 loop maxdiff", worst)
        reading("float32 running sums that differ from the float64-exact cast", f32_mismatch)
        self.assertEqual(worst, 0.0)

    def test_inside_a_trajectory_equals_the_chunking_reference(self):
        """The action-chunking reference's vectorised sequence formulas, copied: running sum of
        r * discount ** arange(H) in float64, running min of masks, running max of
        terminals, valid = 1 - terminals shifted.  Compared on starts whose window has no
        terminal before its last row."""
        ds = self.make()
        h, g = 5, 0.999
        host = prepare(ds, h, g)
        idxs = np.arange(40 - h + 1)
        all_idxs = (idxs[:, None] + np.arange(h)[None, :]).reshape(-1)
        br = ds["rewards"][all_idxs].reshape(-1, h)
        bm = ds["masks"][all_idxs].reshape(-1, h)
        bt = ds["terminals"][all_idxs].reshape(-1, h)
        rew = np.zeros((len(idxs), h))
        msk = np.ones((len(idxs), h))
        trm = np.zeros((len(idxs), h))
        val = np.ones((len(idxs), h))
        rew[:, 0], msk[:, 0], trm[:, 0] = br[:, 0], bm[:, 0], bt[:, 0]
        powers = g ** np.arange(h)
        for i in range(1, h):
            rew[:, i] = rew[:, i - 1] + br[:, i] * powers[i]
            msk[:, i] = np.minimum(msk[:, i - 1], bm[:, i])
            trm[:, i] = np.maximum(trm[:, i - 1], bt[:, i])
            val[:, i] = 1.0 - trm[:, i - 1]
        inside = bt[:, :-1].max(axis=1) == 0
        self.assertGreater(inside.sum(), 10)
        for mine, theirs in (("rew_win", rew), ("mask_win", msk), ("term_win", trm),
                             ("valid_win", val)):
            d = float(np.max(np.abs(host[mine][inside] - theirs[inside].astype(np.float32))))
            reading("inside-trajectory %s vs chunking reference" % mine, d)
            self.assertEqual(d, 0.0, mine)

    def test_batch_stream_depends_on_seed_and_step_only(self):
        data = make_device_data(self.make(), horizon=2, discount=0.9)
        a = jax.device_get(sample_batch(data, 5, 17, 64, 2))
        b = jax.device_get(sample_batch(data, 5, 17, 64, 2))
        c = jax.device_get(sample_batch(data, 5, 18, 64, 2))
        self.assertEqual(tree_maxdiff(a, b), 0.0)
        self.assertGreater(tree_maxdiff(a, c), 0.0)

    def test_ogbench_raw_file_layout(self):
        """OGBench's load_dataset docstring example: trajectories of 4 transitions stored as
        5 rows with terminals 1 on the stored final state."""
        obs = np.arange(10, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32)
        act = np.arange(10, dtype=np.float32)[:, None] / 10.0
        term = np.array([0, 0, 0, 0, 1] * 2, np.float32)
        rew = np.arange(10, dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "toy-v0" + NPZ)
            np.savez(p, observations=obs, actions=act, terminals=term, rewards=rew)
            ds = load_ogbench_npz(p)
            np.testing.assert_array_equal(ds["observations"][:, 0], [0, 1, 2, 3, 5, 6, 7, 8])
            np.testing.assert_array_equal(ds["next_observations"][:, 0],
                                          [1, 2, 3, 4, 6, 7, 8, 9])
            np.testing.assert_array_equal(ds["actions"][:, 0], act[[0, 1, 2, 3, 5, 6, 7, 8], 0])
            np.testing.assert_array_equal(ds["terminals"], [0, 0, 0, 1, 0, 0, 0, 1])
            np.testing.assert_array_equal(ds["rewards"], [0, 1, 2, 3, 5, 6, 7, 8])
            self.assertNotIn("masks", ds)
            p2 = os.path.join(d, "toy-processed" + NPZ)
            np.savez(p2, **ds)
            ds2 = load_ogbench_npz(p2)
            for k in ds:
                np.testing.assert_array_equal(ds2[k], ds[k])
            host = prepare(ds, horizon=2, discount=0.5)
            np.testing.assert_array_equal(host["mask_win"], np.ones((7, 2), np.float32))


# ------------------------------------------------------------------------------------------
# flow matching
# ------------------------------------------------------------------------------------------
@unittest.skipUnless(HAVE_DEPS, "jax / flax / optax not installed")
class TestFlow(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        n = 8192
        s = rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
        lin = (0.5 * s + 0.1 * rng.normal(size=(n, 1))).astype(np.float32)
        mode = np.where(rng.uniform(size=(n, 1)) < 0.5, -0.6, 0.6)
        bim = (mode + 0.05 * rng.normal(size=(n, 1))).astype(np.float32)
        # obs = [s, flag]: flag 0 -> linear-Gaussian action, flag 1 (s = 0) -> two modes
        flag = (np.arange(n) % 2).astype(np.float32)[:, None]
        obs = np.concatenate([np.where(flag > 0, 0.0, s), flag], axis=1).astype(np.float32)
        act = np.where(flag > 0, bim, lin).astype(np.float32)
        term = np.zeros(n, np.float32)
        term[-1] = 1
        cls.ds = {"observations": obs, "next_observations": obs, "actions": act,
                  "terminals": term}
        cls.cfg = FlowConfig(2, 1, 1, hidden_dims=(64, 64), flow_steps=10)
        cls.data = make_device_data(cls.ds, horizon=1, discount=0.99)
        cls.tr = LaneTrainer(bc_flow_learner(cls.cfg), cls.data, [0, 1],
                             {"lr": [1e-3, 1e-3]}, batch_size=256, steps_per_call=500)
        cls.tr.init()
        cls.metrics = cls.tr.run(3000)

    @staticmethod
    def bayes_flow_loss():
        """The smallest flow-matching loss any v can reach on this data, and the loss of
        v = 0.  Gaussian component a1 ~ N(m, s^2): E[(u - E[u | a_t])^2] = s^2 / ((1-t)^2 +
        t^2 s^2), whose mean over t ~ U[0, 1] is pi s / 2 exactly.  Two-mode half: the same
        residual with the exact two-component posterior, by Monte Carlo (seeded)."""
        lin = np.pi * 0.1 / 2
        rng = np.random.default_rng(123)
        n, means, sig = 400_000, np.array([-0.6, 0.6]), 0.05
        t = rng.uniform(size=n)
        a0 = rng.normal(size=n)
        a1 = means[rng.integers(0, 2, n)] + sig * rng.normal(size=n)
        at = (1 - t) * a0 + t * a1
        var = t[:, None] ** 2 * sig ** 2 + (1 - t[:, None]) ** 2
        logw = -0.5 * (at[:, None] - t[:, None] * means) ** 2 / var - 0.5 * np.log(var)
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        ea1 = np.sum(w * (means + t[:, None] * sig ** 2 / var * (at[:, None] - t[:, None] * means)),
                     axis=1)
        bim = float(np.mean((a1 - a0 - (ea1 - at) / (1 - t)) ** 2))
        l_star = 0.5 * (lin + bim)
        l_zero = 1.0 + 0.5 * (0.25 / 3 + 0.01) + 0.5 * (0.36 + 0.05 ** 2)    # E[u^2]
        return l_star, l_zero

    def test_loss_falls_to_the_bayes_optimum(self):
        """Judged against the analytic floor, not against the first steps: the trained loss
        must close at least 90% of the gap between v = 0 and the Bayes-optimal v, and must
        not go below the floor (a loss under it would mean the loss is computed wrongly)."""
        l_star, l_zero = self.bayes_flow_loss()
        m = self.metrics["bc_flow_loss"]
        first, last = m[:, :100].mean(axis=1), m[:, -300:].mean(axis=1)
        reading("flow loss: v=0 loss, Bayes-optimal floor", (round(l_zero, 4), round(l_star, 4)))
        reading("flow loss first-100 mean per lane", first.tolist())
        reading("flow loss last-300 mean per lane", last.tolist())
        reading("fraction of the (v=0 -> floor) gap closed per lane",
                ((l_zero - last) / (l_zero - l_star)).tolist())
        self.assertTrue(np.all(last <= l_star + 0.1 * (l_zero - l_star)), last)
        self.assertTrue(np.all(last >= l_star - 0.03), last)

    def _samples(self, lane, s, flag, n=4000, seed=0):
        params = self.tr.lane(lane).params
        obs = jnp.tile(jnp.asarray([[s, flag]], jnp.float32), (n, 1))
        z = jax.random.normal(jax.random.PRNGKey(seed), (n, 1))
        return np.asarray(euler_sample(velocity_fn(self.cfg, params), obs, z, 10))[:, 0]

    def test_linear_gaussian_mean_and_spread(self):
        for lane in (0, 1):
            for s in (-0.8, 0.0, 0.8):
                a = self._samples(lane, s, 0.0)
                reading("lane %d s=%+.1f sample mean / std" % (lane, s),
                        (round(float(a.mean()), 4), round(float(a.std()), 4)))
                self.assertLess(abs(a.mean() - 0.5 * s), 0.05)
                self.assertLess(abs(a.std() - 0.1), 0.05)

    def test_two_modes_recovered(self):
        for lane in (0, 1):
            a = self._samples(lane, 0.0, 1.0)
            lo, hi = np.mean(np.abs(a + 0.6) < 0.2), np.mean(np.abs(a - 0.6) < 0.2)
            mid = np.mean(np.abs(a) < 0.3)
            reading("lane %d two-mode fractions (near -0.6, near +0.6, |a|<0.3)" % lane,
                    (float(lo), float(hi), float(mid)))
            self.assertGreater(lo, 0.35)
            self.assertGreater(hi, 0.35)
            self.assertLess(mid, 0.1)

    def test_zero_guidance_is_the_unguided_sampler_bit_for_bit(self):
        params = self.tr.lane(0).params
        v = velocity_fn(self.cfg, params)
        q = lambda s, a: -jnp.sum((a - 0.9) ** 2, axis=-1)  # noqa: E731
        obs = jnp.asarray(np.random.default_rng(1).uniform(-1, 1, (256, 2)), jnp.float32)
        z = jax.random.normal(jax.random.PRNGKey(2), (256, 1))
        plain = jax.jit(lambda o, n: euler_sample(v, o, n, 10))(obs, z)
        static0 = jax.jit(lambda o, n: euler_sample(v, o, n, 10, q, 0.0))(obs, z)
        none_q = jax.jit(lambda o, n: euler_sample(v, o, n, 10, None, 3.0))(obs, z)
        traced0 = jax.jit(lambda o, n, w: euler_sample(v, o, n, 10, q, w))(
            obs, z, jnp.float32(0.0))
        for name, x in (("python 0.0", static0), ("q_fn None", none_q), ("traced 0.0", traced0)):
            d = tree_maxdiff(plain, x)
            reading("guidance %s vs unguided maxdiff" % name, d)
            self.assertEqual(d, 0.0, name)
        guided = euler_sample(v, obs, z, 10, q, 1.0)
        qa, qg = float(jnp.mean(q(obs, plain))), float(jnp.mean(q(obs, guided)))
        reading("mean Q unguided / guided w=1", (qa, qg))
        self.assertGreater(qg, qa)

    def test_time_embedding_and_bfloat16_compute(self):
        cfg = FlowConfig(2, 1, 1, hidden_dims=(32, 32), time_embed_dim=8,
                         compute_dtype="bfloat16")
        tr = LaneTrainer(bc_flow_learner(cfg), self.data, [0], {"lr": [1e-3]},
                         batch_size=128, steps_per_call=200)
        tr.init()
        m = tr.run(400)["bc_flow_loss"]
        dtypes = {str(x.dtype) for x in jax.tree_util.tree_leaves(tr.state)}
        reading("bfloat16 compute: state dtypes", sorted(dtypes))
        reading("bfloat16 compute: loss first-50 / last-50 mean",
                (float(m[0, :50].mean()), float(m[0, -50:].mean())))
        self.assertTrue(np.all(np.isfinite(m)))
        self.assertEqual(dtypes - {"float32", "int32"}, set())
        self.assertLess(m[0, -50:].mean(), m[0, :50].mean())


# ------------------------------------------------------------------------------------------
# IQL
# ------------------------------------------------------------------------------------------
@unittest.skipUnless(HAVE_DEPS, "jax / flax / optax not installed")
class TestIQL(unittest.TestCase):

    def test_expectile_loss_properties(self):
        u = jnp.linspace(-2.0, 2.0, 41)
        self.assertEqual(tree_maxdiff(expectile_loss(u, 0.5), 0.5 * u ** 2), 0.0)
        l9 = expectile_loss(jnp.asarray([1.0, -1.0, 0.0]), 0.9)
        np.testing.assert_allclose(np.asarray(l9), [0.9, 0.1, 0.0], rtol=1e-6)
        ratio = float(expectile_loss(jnp.float32(0.7), 0.9) / expectile_loss(jnp.float32(-0.7), 0.9))
        reading("expectile 0.9: L(+0.7) / L(-0.7)", ratio)
        self.assertAlmostEqual(ratio, 9.0, places=4)

    def test_target_tracks_tau_exactly(self):
        cfg = IQLConfig(3, 2, 1, discount=0.9, hidden_dims=(16, 16))
        data = make_device_data(episodic(200, 3, 2, (99, 199)), horizon=1, discount=0.9)
        st = iql_init(cfg, jax.random.PRNGKey(0))
        upd = jax.jit(lambda s, b, hp: iql_update(cfg, s, b, None, hp))
        for _ in range(3):        # move the target away from the critic first
            st, _ = upd(st, sample_batch(data, 0, int(st.step), 64, 1),
                        {"lr": 1e-2, "expectile": 0.9, "tau": 0.5})
        self.assertGreater(tree_maxdiff(st.params["critic"], st.target_critic), 0.0)
        batch = sample_batch(data, 0, 99, 64, 1)
        jit_target = jax.jit(target_update)
        for tau in (0.0, 0.005, 0.3, 1.0):
            new, _ = upd(st, batch, {"lr": 1e-2, "expectile": 0.9, "tau": tau})
            # exact: the update applies target_update to the NEW critic and the OLD target
            d_jit = tree_maxdiff(new.target_critic,
                                 jit_target(new.params["critic"], st.target_critic,
                                            jnp.float32(tau)))
            # numpy rounds p*tau, tp*(1-tau) and their sum; a fused multiply-add skips one
            # product's rounding.  The two results differ by at most 0.5 ulp(product) +
            # 0.5 ulp(sum) + 0.5 ulp(sum), and ulp(sum) <= 2 ulp(larger term), so the bound is
            # 0.5 + 1 + 1 = 2.5 ulps of the larger term
            t32 = np.float32(tau)
            worst_ulps = 0.0
            for p, tp, got in zip(jax.tree_util.tree_leaves(jax.device_get(new.params["critic"])),
                                  jax.tree_util.tree_leaves(jax.device_get(st.target_critic)),
                                  jax.tree_util.tree_leaves(jax.device_get(new.target_critic))):
                a, b = np.asarray(p) * t32, np.asarray(tp) * (np.float32(1) - t32)
                ulp = np.spacing(np.maximum(np.abs(a), np.abs(b)).astype(np.float32))
                err = np.abs(np.asarray(got, np.float64) - (a + b).astype(np.float64))
                worst_ulps = max(worst_ulps, float(np.max(err / np.maximum(ulp, 1e-45))))
            reading("target, tau=%g: vs jitted target_update(new Q, old Qbar)" % tau, d_jit)
            reading("target, tau=%g: vs numpy p*tau+tp*(1-tau), in ulps" % tau, worst_ulps)
            self.assertEqual(d_jit, 0.0)
            self.assertLessEqual(worst_ulps, 2.5)
        new0, _ = upd(st, batch, {"lr": 1e-2, "expectile": 0.9, "tau": 0.0})
        self.assertEqual(tree_maxdiff(new0.target_critic, st.target_critic), 0.0)
        new1, _ = upd(st, batch, {"lr": 1e-2, "expectile": 0.9, "tau": 1.0})
        self.assertEqual(tree_maxdiff(new1.target_critic, new1.params["critic"]), 0.0)
        tu = target_update(st.params["critic"], st.target_critic, 0.25)
        self.assertGreater(tree_maxdiff(tu, st.target_critic), 0.0)

    def test_terminal_bandit_expectiles(self):
        """r = a, a ~ U[-1, 1], every transition terminal (mask 0): Q(s, a) = a and V is the
        kappa-expectile of U[-1, 1], m = (sqrt k - sqrt(1-k)) / (sqrt k + sqrt(1-k)):
        0.5 at kappa 0.9, 0 at kappa 0.5.  Two lanes, kappa traced per lane."""
        rng = np.random.default_rng(4)
        n = 8192
        a = rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
        ds = {"observations": rng.normal(size=(n, 2)).astype(np.float32),
              "next_observations": rng.normal(size=(n, 2)).astype(np.float32),
              "actions": a, "rewards": a[:, 0].copy(), "masks": np.zeros(n, np.float32),
              "terminals": np.ones(n, np.float32)}
        data = make_device_data(ds, horizon=1, discount=0.99)
        cfg = IQLConfig(2, 1, 1, discount=0.99, hidden_dims=(64, 64))
        tr = LaneTrainer(iql_learner(cfg), data, [0, 1],
                         {"lr": [1e-3, 1e-3], "expectile": [0.9, 0.5], "tau": [0.05, 0.05]},
                         batch_size=256, steps_per_call=1000)
        tr.init()
        tr.run(4000)
        obs = jnp.asarray(rng.normal(size=(2048, 2)), jnp.float32)
        for lane, want in ((0, 0.5), (1, 0.0)):
            p = tr.lane(lane).params
            v = float(jnp.mean(value_fn(cfg, p["value"])(obs)))
            qs = [float(jnp.mean(q_fn(cfg, p["critic"])(obs, jnp.full((2048, 1), x))))
                  for x in (-0.5, 0.0, 0.5)]
            reading("bandit lane %d V (want %.1f), Q(a=-.5,0,.5)" % (lane, want),
                    (round(v, 4), [round(x, 4) for x in qs]))
            self.assertLess(abs(v - want), 0.06)
            for x, qv in zip((-0.5, 0.0, 0.5), qs):
                self.assertLess(abs(qv - x), 0.08)

    def test_bootstrapped_constant_reward(self):
        """r = 1, mask 1, gamma 0.5: V = Q = 2, with one-step (H = 1) and chunk (H = 2:
        R = 1 + 0.5, bootstrap 0.25) targets."""
        rng = np.random.default_rng(5)
        n = 4096
        ends = np.arange(63, n, 64)
        for h in (1, 2):
            ds = episodic(n, 2, 1, ends, seed=h)
            ds["rewards"] = np.ones(n, np.float32)
            data = make_device_data(ds, horizon=h, discount=0.5)
            cfg = IQLConfig(2, 1, h, discount=0.5, hidden_dims=(64, 64))
            tr = LaneTrainer(iql_learner(cfg), data, [0],
                             {"lr": [1e-3], "expectile": [0.9], "tau": [0.05]},
                             batch_size=256, steps_per_call=1000)
            tr.init()
            tr.run(3000)
            p = tr.lane(0).params
            obs = jnp.asarray(rng.normal(size=(1024, 2)), jnp.float32)
            act = jnp.asarray(rng.uniform(-1, 1, size=(1024, h)), jnp.float32)
            v = float(jnp.mean(value_fn(cfg, p["value"])(obs)))
            q = float(jnp.mean(q_fn(cfg, p["critic"])(obs, act)))
            reading("constant reward H=%d: V, Q (want 2, 2)" % h, (round(v, 4), round(q, 4)))
            self.assertLess(abs(v - 2.0), 0.1)
            self.assertLess(abs(q - 2.0), 0.1)


# ------------------------------------------------------------------------------------------
# one-step distillation
# ------------------------------------------------------------------------------------------
@unittest.skipUnless(HAVE_DEPS, "jax / flax / optax not installed")
class TestDistill(unittest.TestCase):

    def test_student_fits_the_ten_step_teacher(self):
        h = 2
        tcfg = FlowConfig(3, 2, h, hidden_dims=(32, 32), flow_steps=10)
        scfg = DistillConfig(3, 2, h, hidden_dims=(64, 64))
        teacher = flow_init(tcfg, jax.random.PRNGKey(42)).params
        data = make_device_data(episodic(2048, 3, 2, np.arange(127, 2048, 128)),
                                horizon=h, discount=0.99)
        obs = jnp.asarray(np.random.default_rng(6).normal(size=(1024, 3)), jnp.float32)
        z = jax.random.normal(jax.random.PRNGKey(7), (1024, 4))
        target = teacher_targets(tcfg, teacher, obs, z)
        stacked = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), teacher)
        tr = LaneTrainer(distill_learner(scfg, tcfg), data, [0, 1], {"lr": [1e-3, 1e-3]},
                         aux={"teacher": stacked}, batch_size=256, steps_per_call=500)
        tr.init()
        before = [float(jnp.mean((student_fn(scfg, tr.lane(k).params)(obs, z) - target) ** 2))
                  for k in (0, 1)]
        m = tr.run(2000)
        after = [float(jnp.mean((student_fn(scfg, tr.lane(k).params)(obs, z) - target) ** 2))
                 for k in (0, 1)]
        reading("held-out MSE to the 10-step teacher, before", before)
        reading("held-out MSE to the 10-step teacher, after 2000 steps", after)
        reading("train distill loss first / last per lane",
                [(float(x[0]), float(x[-1])) for x in m["distill_loss"]])
        for b, a in zip(before, after):
            self.assertLess(a, 0.1 * b)
        mu = student_fn(scfg, tr.lane(0).params)
        plain = jax.jit(lambda o, n: student_sample(mu, o, n))(obs, z)
        qq = lambda s, a: -jnp.sum((a - 0.5) ** 2, axis=-1)  # noqa: E731
        static0 = jax.jit(lambda o, n: student_sample(mu, o, n, qq, 0.0))(obs, z)
        self.assertEqual(tree_maxdiff(plain, static0), 0.0)
        traced = jax.jit(lambda o, n, w: student_sample(mu, o, n, qq, w))(obs, z,
                                                                          jnp.float32(0.0))
        reading("student_sample traced w=0 vs unguided maxdiff", tree_maxdiff(plain, traced))
        self.assertEqual(tree_maxdiff(plain, traced), 0.0)
        g = student_sample(mu, obs, z, qq, 0.2)
        self.assertGreater(float(jnp.mean(qq(obs, g))), float(jnp.mean(qq(obs, plain))))

    def test_q_weight_raises_q(self):
        tcfg = FlowConfig(3, 2, 1, hidden_dims=(32, 32))
        ccfg = IQLConfig(3, 2, 1, hidden_dims=(32, 32))
        scfg = DistillConfig(3, 2, 1, hidden_dims=(64, 64))
        teacher = flow_init(tcfg, jax.random.PRNGKey(1)).params
        critic = iql_init(ccfg, jax.random.PRNGKey(2)).params["critic"]
        two = lambda t: jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), t)  # noqa: E731
        data = make_device_data(episodic(1024, 3, 2, (1023,)), horizon=1, discount=0.99)
        tr = LaneTrainer(distill_learner(scfg, tcfg, ccfg), data, [0, 0],
                         {"lr": [1e-3, 1e-3], "q_weight": [0.0, 1.0]},
                         aux={"teacher": two(teacher), "critic": two(critic)},
                         batch_size=256, steps_per_call=500)
        tr.init()
        m = tr.run(1000)
        q_last = m["q_loss"][:, -100:].mean(axis=1)
        reading("q_loss (= -Q) last-100 mean, q_weight 0 / 1", q_last.tolist())
        self.assertLess(q_last[1], q_last[0])


# ------------------------------------------------------------------------------------------
# lane isolation
# ------------------------------------------------------------------------------------------
@unittest.skipUnless(HAVE_DEPS, "jax / flax / optax not installed")
class TestLaneIsolation(unittest.TestCase):
    """NEIGHBOUR exactly 0.0 for every learner; TWIN and SINGLE recorded; a lane-mixing
    fault is caught."""

    H = 3
    N_UPDATES, CHUNK = 30, 10
    K = 1                               # the lane under test

    @classmethod
    def setUpClass(cls):
        cls.data = make_device_data(episodic(600, 4, 2, np.arange(49, 600, 50), seed=9),
                                    horizon=cls.H, discount=0.99)
        cls.fcfg = FlowConfig(4, 2, cls.H, hidden_dims=(32, 32), flow_steps=4)
        cls.icfg = IQLConfig(4, 2, cls.H, discount=0.99, hidden_dims=(32, 32))
        cls.dcfg = DistillConfig(4, 2, cls.H, hidden_dims=(32, 32))

    def _run(self, learner, seeds, hp, aux=None):
        tr = LaneTrainer(learner, self.data, seeds, hp, aux=aux, batch_size=32,
                         steps_per_call=self.CHUNK)
        tr.init()
        return tr, tr.run(self.N_UPDATES)

    def _aux(self, teacher_seeds, critic_seeds):
        t = [flow_init(self.fcfg, jax.random.PRNGKey(s)).params for s in teacher_seeds]
        c = [iql_init(self.icfg, jax.random.PRNGKey(s)).params["critic"] for s in critic_seeds]
        stack = lambda xs: jax.tree_util.tree_map(lambda *a: jnp.stack(a), *xs)  # noqa: E731
        return {"teacher": stack(t), "critic": stack(c)}

    def _neighbour(self, name, learner, hp_a, hp_b, aux_a=None, aux_b=None):
        ta, ma = self._run(learner, [101, 7, 202], hp_a, aux_a)
        tb, mb = self._run(learner, [303, 7, 404], hp_b, aux_b)
        d_state = tree_maxdiff(ta.lane(self.K), tb.lane(self.K))
        d_metric = max_metric_diff(ma, mb, self.K)
        live = tree_maxdiff(ta.lane(0), tb.lane(0))
        reading("%s NEIGHBOUR lane %d state maxdiff" % (name, self.K), d_state)
        reading("%s NEIGHBOUR lane %d metrics maxdiff" % (name, self.K), d_metric)
        reading("%s liveness: replaced lane 0 moved by" % name, live)
        self.assertEqual(d_state, 0.0)
        self.assertEqual(d_metric, 0.0)
        self.assertGreater(live, 0.0)
        return ta, ma

    def _twin_single(self, name, learner, hp_lanes, hp_single, aux=None, aux_single=None):
        tt, mt = self._run(learner, [7, 7, 9], hp_lanes, aux)
        twin = tree_maxdiff(tt.lane(0), tt.lane(1))
        reading("%s TWIN lanes 0,1 state maxdiff" % name, twin)
        st, ms = run_single(learner, self.data, 7, hp_single, aux_single, batch_size=32,
                            n_steps=self.N_UPDATES)
        single = tree_maxdiff(st, tt.lane(1))
        single_m = max(float(np.max(np.abs(np.asarray(ms[n]) - mt[n][1]))) for n in ms)
        reading("%s SINGLE run_single vs lane 1 state maxdiff" % name, single)
        reading("%s SINGLE run_single vs lane 1 metrics maxdiff" % name, single_m)
        self.assertLessEqual(twin, 1e-5)
        self.assertLessEqual(single, 1e-5)
        self.assertLessEqual(single_m, 1e-5)

    def test_bc_flow(self):
        lr = lambda *v: {"lr": list(v)}  # noqa: E731
        learner = bc_flow_learner(self.fcfg)
        self._neighbour("bc_flow", learner, lr(1e-3, 3e-4, 2e-3), lr(5e-4, 3e-4, 1e-4))
        self._twin_single("bc_flow", learner, lr(3e-4, 3e-4, 1e-3), {"lr": 3e-4})

    def test_bc_flow_bfloat16(self):
        cfg = self.fcfg._replace(compute_dtype="bfloat16")
        self._neighbour("bc_flow bf16", bc_flow_learner(cfg),
                        {"lr": [1e-3, 3e-4, 2e-3]}, {"lr": [5e-4, 3e-4, 1e-4]})

    def test_iql(self):
        hp = lambda lr, e, t: {"lr": lr, "expectile": e, "tau": t}  # noqa: E731
        learner = iql_learner(self.icfg)
        self._neighbour("iql", learner,
                        hp([1e-3, 3e-4, 2e-3], [0.7, 0.9, 0.8], [0.01, 0.005, 0.1]),
                        hp([5e-4, 3e-4, 1e-4], [0.6, 0.9, 0.95], [0.2, 0.005, 0.02]))
        self._twin_single("iql", learner,
                          hp([3e-4, 3e-4, 1e-3], [0.9, 0.9, 0.7], [0.005, 0.005, 0.05]),
                          {"lr": 3e-4, "expectile": 0.9, "tau": 0.005})

    def test_distill(self):
        learner = distill_learner(self.dcfg, self.fcfg, self.icfg)
        hp = lambda lr, w: {"lr": lr, "q_weight": w}  # noqa: E731
        aux_a = self._aux([1, 2, 3], [11, 12, 13])
        aux_b = self._aux([4, 2, 5], [14, 12, 15])
        self._neighbour("distill", learner, hp([1e-3, 3e-4, 2e-3], [0.0, 0.5, 1.0]),
                        hp([5e-4, 3e-4, 1e-4], [2.0, 0.5, 0.1]), aux_a, aux_b)
        aux_t = self._aux([2, 2, 3], [12, 12, 13])
        aux_1 = jax.tree_util.tree_map(lambda x: x[1], aux_t)
        self._twin_single("distill", learner, hp([3e-4, 3e-4, 1e-3], [0.5, 0.5, 0.0]),
                          {"lr": 3e-4, "q_weight": 0.5}, aux_t, aux_1)

    def test_lane_mixing_fault_is_caught(self):
        """FAULT INJECTION: after every update, pull each parameter 0.1% toward the mean over
        lanes (lax.pmean over LANE_AXIS), the shape of a 'synchronise the lanes' bug.  The
        same NEIGHBOUR comparison must now see lane 1 move."""
        base = bc_flow_learner(self.fcfg)

        def mixed(st, b, k, hp, aux=None):
            st, m = base.update(st, b, k, hp, aux)
            p = jax.tree_util.tree_map(
                lambda x: x + 1e-3 * (jax.lax.pmean(x, LANE_AXIS) - x), st.params)
            return st._replace(params=p), m

        faulty = base._replace(update=mixed)
        ta, _ = self._run(faulty, [101, 7, 202], {"lr": [1e-3, 3e-4, 2e-3]})
        tb, _ = self._run(faulty, [303, 7, 404], {"lr": [5e-4, 3e-4, 1e-4]})
        d = tree_maxdiff(ta.lane(self.K), tb.lane(self.K))
        reading("FAULT lane-mixing update: NEIGHBOUR lane 1 maxdiff (must be > 0)", d)
        self.assertGreater(d, 0.0)

    def test_chunking_and_checkpoint_resume(self):
        learner = iql_learner(self.icfg)
        hp = {"lr": [1e-3, 3e-4, 2e-3], "expectile": [0.7, 0.9, 0.8], "tau": [0.01] * 3}
        one = LaneTrainer(learner, self.data, [1, 2, 3], hp, batch_size=32, steps_per_call=30)
        one.init()
        one.run(30)
        a = LaneTrainer(learner, self.data, [1, 2, 3], hp, batch_size=32, steps_per_call=7)
        a.init()
        a.run(15)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "iql" + NPZ)
            a.save(path)
            b = LaneTrainer(learner, self.data, [1, 2, 3], hp, batch_size=32,
                            steps_per_call=7)
            meta = b.restore(path)
            self.assertEqual(meta["step"], [15, 15, 15])
            self.assertEqual(tree_maxdiff(a.state, b.state), 0.0)
            b.run(15)
            wrong = LaneTrainer(bc_flow_learner(self.fcfg), self.data, [1, 2, 3],
                                {"lr": [1e-3] * 3}, batch_size=32)
            with self.assertRaises(ValueError):
                wrong.restore(path)
        a.run(15)
        d_resume = tree_maxdiff(a.state, b.state)
        d_chunk = tree_maxdiff(one.state, a.state)
        reading("checkpoint save/restore/continue vs uninterrupted maxdiff", d_resume)
        reading("30 steps as one call vs calls of 7 maxdiff", d_chunk)
        self.assertEqual(d_resume, 0.0)
        self.assertLessEqual(d_chunk, 1e-5)
        reading("throughput (lane-updates/s, CPU, tiny MLP; not a benchmark)",
                round(a.throughput(), 1))


class TestImportIsInert(unittest.TestCase):

    def test_import_vmaxrl_does_not_load_offline_or_jax(self):
        r = subprocess.run(
            [sys.executable, "-c",
             "import sys, vmaxrl; print('vmaxrl.offline' in sys.modules, 'jax' in sys.modules)"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False False", r.stdout)

    @unittest.skipUnless(HAVE_DEPS, "jax / flax / optax not installed")
    def test_offline_imports_explicitly(self):
        r = subprocess.run(
            [sys.executable, "-c",
             "import sys, vmaxrl.offline as o; print(len(o.__all__) > 20, "
             "'ogbench' in sys.modules)"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "True False", r.stdout)


if __name__ == "__main__":
    unittest.main()
