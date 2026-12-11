"""ppo_cat (algos_ppo_cat.py): components, bit-level self-consistency, and alignment with
purejaxrl's ppo_minigrid.py.

What is checked:
  * the categorical's log-probability is EXACTLY log_softmax(logits)[a], stays finite where
    log(softmax) underflows (falsifier: the naive form fails that property), and its entropy
    is log(n) on uniform logits and ~0 on a near-one-hot (falsifier: a sign flip fails it);
  * gae_next is the same computation as algos_ppo._gae when the successor values are the next
    row's values (bit for bit), truncates exactly at done, and is the TD residual at lambda=0;
  * same seed twice, TWIN lanes and a changed neighbour: bit for bit;
  * uint8 storage of observations gives the same update as float32 storage, bit for bit;
  * clip_coef and ent_coef passed per lane versus folded as constants: within 1e-6 after one
    update (driver's rule of 2026-10-05: the compiler may simplify around a constant);
  * the learning rate is constant unless total_updates is given, then purejaxrl's schedule;
  * against purejaxrl (only where purejaxrl, flax, optax, distrax, gymnax and navix are
    installed and VMAXRL_PUREJAXRL_DIR names purejaxrl's `purejaxrl/` directory): the
    behaviour statistics, the advantages and the parameters after one whole update;
  * the convolutional torso and the one-hot input (work order K4): parameter counts and
    shapes against counts made by hand, the settings and their refusals, the pool's
    observation leaves unchanged, the convolution against flax.linen.Conv (where flax is
    installed), the one-hot value table against what the maze shows, where the value loss's
    gradient goes with and without a shared torso, and TWIN / neighbour of one update; the
    one-hot table as the setting onehot_values (maze_pool's only for its inferred layout) and
    the rest of the observation on the one-hot path (direction as stored, remaining steps
    divided by 255, obs_scale not applied).

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import importlib.util
import os
import sys
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl import algos_ppo_cat as C
from vmaxrl.algos_ppo import _gae
from vmaxrl.api import MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EXPLORE, Spec, TRACED, STATIC
from vmaxrl.slots import bit_diff

from _gpu_precision import highest_off_cpu

OD, NA = 12, 5
SMALL = dict(n_envs=4, rollout_len=8, hidden=(16, 16), n_epochs=2, n_minibatches=2,
             lr=2.5e-4, n_actions=NA)


def make(**over):
    hp = dict(SMALL)
    hp.update(over)
    a = C.PPOCatAdapter()
    a.build(Spec((OD,), "uint8", 0, 255), Spec((1,), "int32", 0, NA - 1), hp)
    return a


def fake_pool(a, seed, store=None):
    """A full rollout of random bytes, actions, rewards and dones, inserted row by row."""
    T, E = SMALL["rollout_len"], SMALL["n_envs"]
    r = np.random.default_rng(seed)
    pool = jax.tree.map(lambda x: x[0], a.make_pool(Spec((OD,), "uint8"), None, {}, 1))
    obs = r.integers(0, 11, (T + 1, E, OD)).astype(np.uint8)
    for t in range(T):
        done = (r.random(E) < 0.2).astype(np.float32)
        pool = a.pool_insert(pool, obs[t], r.integers(0, NA, E).astype(np.int32),
                             r.normal(size=E).astype(np.float32), obs[t + 1], done)
    return pool


def update_once(a, seed, pool_seed=0, hp_traced=None):
    st = a.init(jax.random.PRNGKey(seed), Spec((OD,), "uint8"), None, {})
    pool = fake_pool(a, pool_seed)
    return jax.jit(a.update)(st, pool, hp_traced or {})


class TestCategorical(unittest.TestCase):

    def test_logp_is_log_softmax_at_the_action(self):
        logits = jax.random.normal(jax.random.PRNGKey(0), (64, NA)) * 3.0
        acts = jax.random.randint(jax.random.PRNGKey(1), (64,), 0, NA)
        got = C.cat_logp(logits, acts)
        want = jnp.take_along_axis(jax.nn.log_softmax(logits), acts[:, None], axis=-1)[:, 0]
        self.assertEqual(bit_diff(got, want)["differing_elements"], 0)

    def _finite_at_extremes(self, logp_fn):
        logits = jnp.array([[0.0, -200.0, 50.0]], jnp.float32)
        return bool(jnp.all(jnp.isfinite(logp_fn(logits, jnp.array([1])))))

    def test_logp_finite_where_naive_form_underflows(self):
        self.assertTrue(self._finite_at_extremes(C.cat_logp))
        naive = lambda lg, a: jnp.log(jnp.take_along_axis(jax.nn.softmax(lg), a[:, None], -1))[:, 0]
        self.assertFalse(self._finite_at_extremes(naive), "falsifier did not fire")

    def _entropy_ok(self, ent_fn):
        u = float(ent_fn(jnp.zeros((NA,), jnp.float32)))
        oh = float(ent_fn(jnp.array([60.0] + [0.0] * (NA - 1), jnp.float32)))
        return abs(u - np.log(NA)) < 1e-6 and 0.0 <= oh < 1e-6

    def test_entropy_limits(self):
        self.assertTrue(self._entropy_ok(C.cat_entropy))
        self.assertFalse(self._entropy_ok(lambda lg: -C.cat_entropy(lg)), "falsifier did not fire")

    def test_eval_det_equals_eval_mean(self):
        a = make()
        st = a.init(jax.random.PRNGKey(0), Spec((OD,), "uint8"), None, {})
        obs = jnp.asarray(np.random.default_rng(0).integers(0, 11, (6, OD)), jnp.uint8)
        d = a.act(st, obs, jax.random.PRNGKey(1), MODE_EVAL_DET, {})
        m = a.act(st, obs, jax.random.PRNGKey(2), MODE_EVAL_MEAN, {})
        e = a.act(st, obs, jax.random.PRNGKey(3), MODE_EXPLORE, {})
        self.assertTrue(np.array_equal(np.asarray(d), np.asarray(m)))
        self.assertEqual(e.dtype, jnp.int32)
        self.assertTrue(np.all((np.asarray(e) >= 0) & (np.asarray(e) < NA)))


class TestGaeNext(unittest.TestCase):

    def setUp(self):
        r = np.random.default_rng(0)
        self.rew = jnp.asarray(r.normal(size=(6, 3)), jnp.float32)
        self.v = jnp.asarray(r.normal(size=(6, 3)), jnp.float32)
        self.vlast = jnp.asarray(r.normal(size=(3,)), jnp.float32)
        self.done = jnp.asarray((r.random((6, 3)) < 0.3), jnp.float32)

    def test_same_as_gae_on_shifted_values(self):
        vn = jnp.concatenate([self.v[1:], self.vlast[None]], 0)
        for g, l in ((0.99, 0.95), (1.0, 1.0)):
            a = C.gae_next(self.rew, self.done, self.v, vn, g, l)
            b = _gae(self.rew, self.done, self.v, self.vlast, g, l)
            self.assertEqual(bit_diff(a, b)["differing_elements"], 0, (g, l))

    def test_done_truncates_exactly(self):
        vn = jnp.asarray(np.random.default_rng(1).normal(size=(6, 3)), jnp.float32)
        d = jnp.zeros((6, 3)).at[2].set(1.0)
        a = C.gae_next(self.rew, d, self.v, vn, 0.9, 0.95)
        self.assertEqual(bit_diff(a[2], self.rew[2] - self.v[2])["differing_elements"], 0)

    def test_lambda_zero_is_td_residual(self):
        vn = jnp.asarray(np.random.default_rng(1).normal(size=(6, 3)), jnp.float32)
        a = C.gae_next(self.rew, self.done, self.v, vn, 0.9, 0.0)
        delta = self.rew + 0.9 * vn * (1.0 - self.done) - self.v
        self.assertEqual(bit_diff(a, delta)["differing_elements"], 0)


class TestBitLevel(unittest.TestCase):

    def test_same_seed_twice(self):
        a = make()
        self.assertEqual(bit_diff(update_once(a, 3), update_once(a, 3))["differing_elements"], 0)
        self.assertGreater(bit_diff(update_once(a, 3), update_once(a, 4))["differing_elements"], 0)

    def _lanes(self, a, seeds, pool_seeds, ent=None):
        sts = [a.init(jax.random.PRNGKey(s), Spec((OD,), "uint8"), None, {}) for s in seeds]
        pools = [fake_pool(a, p) for p in pool_seeds]
        st = jax.tree.map(lambda *x: jnp.stack(x), *sts)
        pl = jax.tree.map(lambda *x: jnp.stack(x), *pools)
        hpt = {} if ent is None else {"ent_coef": jnp.asarray(ent, jnp.float32)}
        return jax.jit(jax.vmap(a.update, in_axes=(0, 0, 0 if hpt else None)))(st, pl, hpt)

    def test_twin_and_neighbour(self):
        a = make()
        out = self._lanes(a, [5, 5, 9], [0, 0, 2], ent=[0.01, 0.01, 0.3])
        lane = lambda o, k: jax.tree.map(lambda x: x[k], o)
        self.assertEqual(bit_diff(lane(out, 0), lane(out, 1))["differing_elements"], 0)
        other = self._lanes(a, [5, 7, 1], [0, 3, 4], ent=[0.01, 0.2, 0.05])
        self.assertEqual(bit_diff(lane(out, 0), lane(other, 0))["differing_elements"], 0)
        self.assertGreater(bit_diff(lane(out, 0), lane(out, 2))["differing_elements"], 0)

    def test_uint8_storage_same_as_float32(self):
        a8, af = make(), make(obs_store="float32")
        p8, pf = fake_pool(a8, 0), fake_pool(af, 0)
        self.assertEqual(pf.obs.dtype, jnp.float32)
        self.assertEqual(p8.obs.dtype, jnp.uint8)
        st = a8.init(jax.random.PRNGKey(2), Spec((OD,), "uint8"), None, {})
        r8 = jax.jit(a8.update)(st, p8, {})
        rf = jax.jit(af.update)(st, pf, {})
        self.assertEqual(bit_diff(r8, rf)["differing_elements"], 0)

    def test_traced_vs_folded_within_1e6(self):
        a = make()
        st = a.init(jax.random.PRNGKey(2), Spec((OD,), "uint8"), None, {})
        pool = fake_pool(a, 0)
        folded = jax.jit(a.update)(st, pool, {})
        for name, other in (("ent_coef", 0.5), ("clip_coef", 1e-4)):
            traced = jax.jit(a.update)(st, pool, {name: jnp.float32(a._hp[name])})
            d = bit_diff(folded[0].params, traced[0].params)
            self.assertLessEqual(d["max_abs"], 1e-6, (name, d))
            # live control; a tiny clip is needed for the clip to bind within one update
            moved = jax.jit(a.update)(st, pool, {name: jnp.float32(other)})
            self.assertGreater(bit_diff(folded[0].params, moved[0].params)["max_abs"], 0.0,
                               "live control: %s must reach the update" % name)


class TestScheduleAndContract(unittest.TestCase):

    def test_constant_unless_total_updates(self):
        a = make()
        b = make(total_updates=10)
        st = a.init(jax.random.PRNGKey(0), Spec((OD,), "uint8"), None, {})
        stb = b.init(jax.random.PRNGKey(0), Spec((OD,), "uint8"), None, {})
        pool = fake_pool(a, 0)
        s1a, _ = jax.jit(a.update)(st, pool, {})
        s1b, _ = jax.jit(b.update)(stb, pool, {})
        # first update: frac = 1 - 0/10 = 1 for every minibatch, so identical
        self.assertEqual(bit_diff(s1a.params, s1b.params)["differing_elements"], 0)
        s2a, _ = jax.jit(a.update)(s1a, pool, {})
        s2b, _ = jax.jit(b.update)(s1b, pool, {})
        self.assertGreater(bit_diff(s2a.params, s2b.params)["differing_elements"], 0)

    def test_schema_and_cadence(self):
        a = make()
        s = a.hp_schema()
        self.assertEqual(s["clip_coef"], TRACED)
        self.assertEqual(s["ent_coef"], TRACED)
        self.assertEqual(s["gamma"], STATIC)
        self.assertEqual(a.update_every_iters(), SMALL["rollout_len"])
        st, _ = update_once(a, 0)
        self.assertEqual(int(st.n_updates), 1)

    def test_registration_and_manifest(self):
        from vmaxrl import registry, shipped
        saved = dict(registry._ALGOS)
        self.addCleanup(lambda: (registry._ALGOS.clear(), registry._ALGOS.update(saved)))
        C.register()
        self.assertIsInstance(registry.get_algo("ppo_cat"), C.PPOCatAdapter)
        fam = shipped.SHIPPED_FAMILIES["ppo_cat"]
        self.assertEqual(fam.provenance, shipped.PORTED)
        self.assertEqual(fam.tier, shipped.SELF_CONSISTENCY)
        self.assertEqual(fam.module, ".algos_ppo_cat")


def _epoch_inputs(a, seed=0, offset=5.0, N=16):
    """Initial parameters and one batch for ppo_epoch; v_old = V + offset, so a value clip of
    0.2 binds on every row."""
    r = np.random.default_rng(seed)
    params = C.init_params(jax.random.PRNGKey(seed), OD, NA, SMALL["hidden"])
    obs = jnp.asarray(r.integers(0, 11, (N, OD)), jnp.uint8)
    act = jnp.asarray(r.integers(0, NA, N), jnp.int32)
    lsm, v = C.policy_value(params, a._prep(obs), 2)
    logp_old = C.logp_from_lsm(lsm, act) + jnp.asarray(r.normal(size=N) * 0.1, jnp.float32)
    batch = (obs, act, logp_old, v + offset, jnp.asarray(r.normal(size=N), jnp.float32),
             jnp.asarray(r.normal(size=N), jnp.float32))
    return params, batch, v


def _one_epoch(a, params, batch, tx, clip_vloss):
    """One epoch, ONE minibatch (the whole batch): aux row 0 is computed at `params`."""
    f = lambda p, o: C.ppo_epoch(p, o, jax.random.PRNGKey(1), batch, tx=tx, n_minibatches=1,
                                 clip=0.2, ent_coef=0.01, vf_coef=0.5, clip_vloss=clip_vloss,
                                 prep=a._prep, n_hidden=2)
    p, o, _, aux = jax.jit(f)(params, tx.init(params))
    return p, [np.asarray(x)[0] for x in aux]


class TestKelvinSettings(unittest.TestCase):
    """The settings of Kelvin's runs: gamma = 1, value clipping off, and the per-update
    metrics (pre-clip global gradient norm, value loss, policy loss, entropy)."""

    def test_gamma_one_is_accepted(self):
        a1, a99 = make(gamma=1.0), make(gamma=0.99)
        self.assertEqual(a1._hp["gamma"], 1.0)
        self.assertIn("gamma=1 ", a1.header({})[0])
        s1, m1 = update_once(a1, 3)
        s99, _ = update_once(a99, 3)
        for leaf in jax.tree.leaves((s1, m1)):
            if jnp.issubdtype(leaf.dtype, jnp.floating):
                self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
        self.assertGreater(bit_diff(s1.params, s99.params)["differing_elements"], 0,
                           "live control: gamma must reach the update")

    def test_value_clipping_can_be_turned_off(self):
        # the expected losses are computed in another program; on GPU, float32 products at
        # jax's default precision run as TF32 and may round differently there, so both sides
        # use precision "highest" (tests/_gpu_precision.py; on CPU nothing is changed)
        with highest_off_cpu():
            self._value_clipping_can_be_turned_off()

    def _value_clipping_can_be_turned_off(self):
        a = make()
        params, batch, v = _epoch_inputs(a)
        targets, v_old = batch[5], batch[3]
        want_off = 0.5 * float(jnp.mean(jnp.square(v - targets)))
        vclip = v_old + jnp.clip(v - v_old, -0.2, 0.2)
        want_on = 0.5 * float(jnp.mean(jnp.maximum(jnp.square(v - targets),
                                                   jnp.square(vclip - targets))))
        self.assertGreater(abs(want_on - want_off), 1.0, "the clip does not bind in this batch")
        _, aux_off = _one_epoch(a, params, batch, a._tx, clip_vloss=False)
        _, aux_on = _one_epoch(a, params, batch, a._tx, clip_vloss=True)
        print("\n[value clip] off: v_loss %.6f (want %.6f); on: %.6f (want %.6f)"
              % (aux_off[1], want_off, aux_on[1], want_on))
        self.assertAlmostEqual(float(aux_off[1]) / want_off, 1.0, delta=1e-6)
        self.assertAlmostEqual(float(aux_on[1]) / want_on, 1.0, delta=1e-6)
        b = make(clip_vloss=False)
        self.assertFalse(b._hp["clip_vloss"])
        # live control through update(): the value clip width is clip_coef, and the values must
        # move past it within one update for the clip to bind, hence a tiny clip_coef here
        tiny = {"clip_coef": jnp.float32(1e-6)}
        self.assertGreater(bit_diff(update_once(a, 2, hp_traced=tiny)[0].params,
                                    update_once(b, 2, hp_traced=tiny)[0].params)["differing_elements"], 0,
                           "live control: clip_vloss must reach update()")

    def test_grad_norm_is_taken_before_clipping(self):
        import optax
        a = make()
        params, batch, _ = _epoch_inputs(a, offset=0.0)
        tiny = C.make_optimizer(2.5e-4, 1e-3, 1e-5, 1, 1)      # clips at a global norm of 1e-3
        _, aux_clip = _one_epoch(a, params, batch, tiny, clip_vloss=False)
        p_sgd, aux_sgd = _one_epoch(a, params, batch, optax.sgd(1.0), clip_vloss=False)
        step = jax.tree.map(lambda x, y: x - y, params, p_sgd)  # = the raw gradient
        g = float(optax.global_norm(step))
        print("\n[grad norm] reported %.6f with a clip at 1e-3, %.6f without; norm of the "
              "raw step %.6f" % (aux_clip[6], aux_sgd[6], g))
        self.assertGreater(float(aux_clip[6]), 100 * 1e-3, "the norm reported is after the clip")
        self.assertAlmostEqual(float(aux_clip[6]) / float(aux_sgd[6]), 1.0, delta=1e-6)
        self.assertAlmostEqual(float(aux_sgd[6]) / g, 1.0, delta=1e-4)

    def test_update_reports_every_declared_metric(self):
        a = make(gamma=1.0, clip_vloss=False)
        _, m = update_once(a, 0)
        self.assertEqual(set(m), set(a.metrics_schema()))
        for k in ("grad_norm", "v_loss", "pg_loss", "entropy"):
            self.assertIn(k, m)
            self.assertTrue(bool(jnp.isfinite(m[k])), k)
        self.assertGreater(float(m["grad_norm"]), 0.0)
        self.assertGreater(float(m["entropy"]), 0.0)


# ======================================================================================
# The convolutional torso and the one-hot input (work order K4).
# ======================================================================================
MAZE_OD = 13 * 13 * 3 + 4          # maze_pool, full observation, no time byte: 511
MAZE_NA = 7


def make_maze(od=None, **over):
    hp = dict(SMALL, n_actions=MAZE_NA)
    hp.update(over)
    a = C.PPOCatAdapter()
    a.build(Spec((od or MAZE_OD,), "uint8", 0, 255), Spec((1,), "int32", 0, MAZE_NA - 1), hp)
    return a


def n_params(tree):
    return int(sum(np.prod(x.shape) for x in jax.tree.leaves(tree)))


def _have_flax():
    return importlib.util.find_spec("flax") is not None


class TestCnnTorso(unittest.TestCase):
    """torso="cnn", onehot_obs and share_torso: shapes, parameter counts, the convolution
    against flax's, the one-hot value table against what the maze shows, and what sharing
    the torso means for the gradients."""

    # (settings, total parameters) for maze_pool's 13x13 full observation and 7 actions,
    # counted by hand: conv 3*3*11*16 + 16 = 1600; features 11*11*16 + 4 = 1940; dense
    # 1940*32 + 32 = 62112; outputs 32*7 + 7 = 231 and 32 + 1 = 33.  MLP: 511 (or 169*11 + 4
    # = 1863 one-hot) inputs, 64-64 or 256-256 tanh, the same outputs.
    COUNTS = ((dict(torso="cnn"), 2 * 1600 + 2 * 62112 + 231 + 33),
              (dict(torso="cnn", share_torso=True), 1600 + 2 * 62112 + 231 + 33),
              (dict(hidden=(64, 64)), 2 * (511 * 64 + 64 + 64 * 64 + 64) + 455 + 65),
              (dict(hidden=(256, 256)), 2 * (511 * 256 + 256 + 256 * 256 + 256) + 1799 + 257),
              (dict(hidden=(64, 64), onehot_obs=True),
               2 * (1863 * 64 + 64 + 64 * 64 + 64) + 455 + 65))

    def test_parameter_counts_and_shapes(self):
        rows = []
        for over, want in self.COUNTS:
            a = make_maze(**over)
            st = a.init(jax.random.PRNGKey(0), Spec((MAZE_OD,), "uint8"), None, {})
            got = n_params(st.params)
            rows.append((over, got))
            self.assertEqual(got, want, over)
        print("\n[K4 parameter counts, 13x13 full observation, 7 actions] %s" % rows)
        a = make_maze(torso="cnn")
        p = a.init(jax.random.PRNGKey(0), Spec((MAZE_OD,), "uint8"), None, {}).params["params"]
        self.assertEqual(sorted(p), ["actor", "critic"])
        self.assertEqual(p["actor"]["Conv_0"]["kernel"].shape, (3, 3, 11, 16))
        self.assertEqual(p["actor"]["Dense_0"]["kernel"].shape, (1940, 32))
        self.assertEqual(p["actor"]["Dense_1"]["kernel"].shape, (32, MAZE_NA))
        self.assertEqual(p["critic"]["Dense_1"]["kernel"].shape, (32, 1))
        b = make_maze(torso="cnn", share_torso=True, cnn_layers=2, cnn_channels=8, cnn_fc=24,
                      onehot_obs=False)
        q = b.init(jax.random.PRNGKey(0), Spec((MAZE_OD,), "uint8"), None, {}).params["params"]
        self.assertEqual(sorted(q), ["actor", "critic", "torso"])
        self.assertEqual(q["torso"]["Conv_0"]["kernel"].shape, (3, 3, 3, 8))
        self.assertEqual(q["torso"]["Conv_1"]["kernel"].shape, (3, 3, 8, 8))
        self.assertEqual(q["actor"]["Dense_0"]["kernel"].shape, (9 * 9 * 8 + 4, 24))
        obs = jnp.asarray(np.random.default_rng(0).integers(0, 11, (3, 5, MAZE_OD)), jnp.uint8)
        for x in (a, b):
            st = x.init(jax.random.PRNGKey(1), Spec((MAZE_OD,), "uint8"), None, {})
            self.assertEqual(x.logits(st.params, obs).shape, (3, 5, MAZE_NA))
            lsm, v = x._policy_value(st.params, obs)
            self.assertEqual((lsm.shape, v.shape), ((3, 5, MAZE_NA), (3, 5)))

    def test_settings(self):
        self.assertFalse(make_maze()._onehot)
        self.assertTrue(make_maze(torso="cnn")._onehot)
        self.assertFalse(make_maze(torso="cnn", onehot_obs=False)._onehot)
        self.assertTrue(make_maze(onehot_obs=True)._onehot)
        self.assertEqual(make_maze(torso="cnn")._image, (13, 13, 3))
        self.assertEqual(C.maze_image_shape(13 * 13 * 3 + 5), (13, 13, 3))
        self.assertEqual(C.maze_image_shape(5 * 5 * 3 + 4), (5, 5, 3))
        self.assertIsNone(C.maze_image_shape(OD))
        for bad in (dict(torso="lstm"), dict(share_torso=True), dict(torso="cnn", cnn_layers=7),
                    dict(torso="cnn", image_shape=(13, 13, 4)), dict(onehot_obs="yes")):
            with self.assertRaises(ValueError, msg=str(bad)):
                make_maze(**bad)
        with self.assertRaises(ValueError):
            make(torso="cnn")                       # obs_dim 12 is no maze image
        self.assertNotIn("torso", make_maze().header({})[0])
        self.assertIn("torso=cnn", make_maze(torso="cnn").header({})[0])

    def test_onehot_values(self):
        """K4 resume b, ruling 4: the table is the static setting onehot_values; maze_pool's
        table is the default only when image_shape is inferred from maze_pool's layout."""
        spec = Spec((MAZE_OD,), "uint8")
        self.assertEqual(make_maze(torso="cnn")._onehot_values, C.MAZE_CHANNEL_VALUES)
        for over in (dict(torso="cnn", image_shape=(13, 13, 3)),
                     dict(onehot_obs=True, image_shape=(13, 13, 3))):
            with self.assertRaises(ValueError) as cm:
                make_maze(**over)
            self.assertIn("onehot_values", str(cm.exception))
        make_maze(torso="cnn", onehot_obs=False, image_shape=(13, 13, 3))   # no one-hot: fine
        for bad in (((1, 2), (0,)), ((1, 1), (0,), (0,)), ((), (0,), (0,)), ((300,), (0,), (0,))):
            with self.assertRaises(ValueError, msg=str(bad)):
                make_maze(torso="cnn", onehot_values=bad)
        given = make_maze(torso="cnn", image_shape=(13, 13, 3), onehot_values=C.MAZE_CHANNEL_VALUES)
        inferred = make_maze(torso="cnn")
        obs = jnp.asarray(np.random.default_rng(0).choice([0, 1, 2, 5, 8, 10], (5, MAZE_OD)),
                          jnp.uint8)
        st = inferred.init(jax.random.PRNGKey(0), spec, None, {})
        self.assertEqual(bit_diff(given.logits(st.params, obs),
                                  inferred.logits(st.params, obs))["differing_elements"], 0)
        own = make_maze(torso="cnn", image_shape=(13, 13, 3), onehot_values=((2, 8), (5,), (0,)))
        p = own.init(jax.random.PRNGKey(0), spec, None, {}).params["params"]
        self.assertEqual(p["actor"]["Conv_0"]["kernel"].shape, (3, 3, 4, 16))
        mlp = make_maze(onehot_obs=True, image_shape=(13, 13, 3), onehot_values=((2, 8), (5,), (0,)))
        p = mlp.init(jax.random.PRNGKey(0), spec, None, {}).params["params"]
        self.assertEqual(p["Dense_0"]["kernel"].shape, (169 * 4 + 4, SMALL["hidden"][0]))

    def test_rest_of_the_observation_with_onehot(self):
        """K4 resume b, ruling 7: with onehot_obs (either torso) the direction one-hot enters as
        stored and the remaining-steps byte divided by 255; obs_scale does not touch them.
        Without one-hot, image and rest are the raw codes times obs_scale, as before."""
        od = MAZE_OD + 1                                   # time_in_obs: 512 bytes
        r = np.random.default_rng(1)
        obs = r.choice([1, 2, 8, 10], (6, od)).astype(np.uint8)
        obs[:, 507:511] = np.eye(4, dtype=np.uint8)[r.integers(0, 4, 6)]
        obs[:, 511] = [0, 1, 37, 128, 250, 255]
        want = np.concatenate([obs[:, 507:511].astype(np.float32),
                               obs[:, 511:].astype(np.float32) / np.float32(255)], axis=1)
        obs = jnp.asarray(obs)
        cnn = make_maze(od, torso="cnn", obs_scale=0.5)
        _, rest = cnn._cnn_inputs(obs)
        mlp = make_maze(od, onehot_obs=True, obs_scale=0.5)
        x = mlp._input()(obs)
        self.assertEqual(x.shape, (6, 169 * 11 + 5))
        for got in (np.asarray(rest), np.asarray(x)[:, -5:]):
            self.assertEqual(got[:, :4].tolist(), want[:, :4].tolist(), "direction scaled")
            self.assertLessEqual(float(np.max(np.abs(got[:, 4] - want[:, 4]))), 1e-7)
        # On GPU, XLA may compile the division by 255 into a multiply by an (approximate)
        # reciprocal, giving 0.99999994 for 255/255; so not exactly 1.0. A wrong divisor
        # (e.g. 256) is still off by about 4e-3.
        self.assertLessEqual(abs(float(np.asarray(rest)[5, 4]) - 1.0), 1e-7)
        raw = make_maze(od, torso="cnn", onehot_obs=False, obs_scale=0.5)
        img, rest_raw = raw._cnn_inputs(obs)
        self.assertEqual(np.asarray(rest_raw).tolist(),
                         (np.asarray(obs)[:, 507:].astype(np.float32) * 0.5).tolist())
        self.assertEqual(float(np.max(np.asarray(img))), 5.0)          # 10 * 0.5
        with self.assertRaises(ValueError):                # 6 bytes after the image
            make_maze(od + 1, torso="cnn", image_shape=(13, 13, 3),
                      onehot_values=C.MAZE_CHANNEL_VALUES)
        print("\n[K4 rest with one-hot] remaining steps %s -> %s"
              % (np.asarray(obs)[:, 511].tolist(), np.round(np.asarray(rest)[:, 4], 6).tolist()))

    def test_pool_leaves_unchanged(self):
        """The pool keeps the stored observations whatever the network: obs and next_obs have
        the same names, shapes and dtype as with the MLP."""
        spec = Spec((MAZE_OD,), "uint8")
        base = make_maze().make_pool(spec, None, {}, 3)
        for over in (dict(torso="cnn"), dict(torso="cnn", share_torso=True),
                     dict(onehot_obs=True)):
            pool = make_maze(**over).make_pool(spec, None, {}, 3)
            self.assertEqual(pool._fields, base._fields)
            for name in ("obs", "next_obs"):
                x, y = getattr(pool, name), getattr(base, name)
                self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype), (over, name))
        self.assertEqual(base.obs.dtype, jnp.uint8)
        self.assertEqual(base.obs.shape, (3, SMALL["rollout_len"], SMALL["n_envs"], MAZE_OD))

    @unittest.skipUnless(_have_flax(), "flax not installed")
    def test_conv_same_as_flax(self):
        """The convolution against flax.linen.Conv(16, (3, 3), strides (1, 1), "VALID") with
        the same kernel and bias (NHWC input, HWIO kernel), at matmul precision "highest" off
        CPU (tests/_gpu_precision.py, worker rule 36b)."""
        import flax.linen as nn
        r = np.random.default_rng(0)
        x = jnp.asarray(r.normal(size=(6, 13, 13, 11)), jnp.float32)
        layer = {"kernel": jnp.asarray(r.normal(size=(3, 3, 11, 16)) * 0.3, jnp.float32),
                 "bias": jnp.asarray(r.normal(size=(16,)), jnp.float32)}
        conv = nn.Conv(16, kernel_size=(3, 3), strides=(1, 1), padding="VALID")
        with highest_off_cpu():
            ours = jax.jit(C._conv)(layer, x)
            theirs = jax.jit(lambda p, v: conv.apply({"params": p}, v))(layer, x)
            # live control: the kernel's two spatial axes swapped
            swapped = jax.jit(C._conv)(dict(layer, kernel=jnp.swapaxes(layer["kernel"], 0, 1)), x)
        d = float(jnp.max(jnp.abs(ours - theirs)))
        live = float(jnp.max(jnp.abs(swapped - theirs)))
        print("\n[K4 conv vs flax.linen.Conv] shape %s, max abs diff %.3e; live control "
              "(kernel axes swapped) %.3e" % (ours.shape, d, live))
        self.assertEqual(ours.shape, (6, 11, 11, 16))
        self.assertLessEqual(d, 1e-6)
        self.assertGreater(live, 1e-3)

    def test_value_table_is_what_the_maze_shows(self):
        """MAZE_CHANNEL_VALUES against the observations: random rollouts on 32 levels of a
        13x13 pool, full and partial views.  Full view: every listed value occurs and no other;
        partial view: nothing outside the table."""
        from vmaxrl import envs_taskpool as E
        levels = E.make_pool(3, 32)
        seen = {}
        for mode in ("full", "partial"):
            env = E.MazePoolEnv(levels, obs_mode=mode)
            sl = {k: jnp.asarray(v) for k, v in env.reference_slots().items()}
            acts = jnp.asarray(np.random.default_rng(1).choice([0, 1, 2, 2], (32, 200)), jnp.int32)

            def roll(i, a):
                st, o = env.reset_task(jax.random.PRNGKey(0), i, sl)

                def body(s, x):
                    s2, o2, _, _, _ = env.step_s(s, x, sl)
                    return s2, o2
                return jnp.concatenate([o[None], jax.lax.scan(body, st, a)[1]])
            obs = np.asarray(jax.jit(jax.vmap(roll))(jnp.arange(32), acts))
            v = env.view_size
            H, W = (13, 13) if mode == "full" else (v, v)
            img = obs[..., :H * W * 3].reshape(-1, H, W, 3)
            seen[mode] = [sorted(set(np.unique(img[..., c]).tolist())) for c in range(3)]
        table = [sorted(v) for v in C.MAZE_CHANNEL_VALUES]
        print("\n[K4 value table] table %s; full view shows %s; partial view shows %s"
              % (table, seen["full"], seen["partial"]))
        self.assertEqual(seen["full"], table)
        for c in range(3):
            self.assertTrue(set(seen["partial"][c]) <= set(table[c]), c)
        oh = np.asarray(C.onehot_codes(jnp.asarray(img)))
        self.assertTrue(np.all(oh.sum(axis=-1) == 3), "a code fell outside the table")

    def test_sharing_decides_where_the_value_gradient_goes(self):
        """share_torso=False: the value loss reaches no parameter of the policy's torso;
        share_torso=True: it reaches the shared torso."""
        obs = jnp.asarray(np.random.default_rng(0).integers(0, 11, (16, MAZE_OD)), jnp.uint8)
        out = {}
        for share in (False, True):
            a = make_maze(torso="cnn", share_torso=share)
            st = a.init(jax.random.PRNGKey(2), Spec((MAZE_OD,), "uint8"), None, {})
            g = jax.grad(lambda p: jnp.sum(jnp.square(a._policy_value(p, obs)[1])))(st.params)
            conv = g["params"]["torso" if share else "actor"]["Conv_0"]["kernel"]
            out[share] = float(jnp.max(jnp.abs(conv)))
            self.assertEqual(float(jnp.max(jnp.abs(g["params"]["actor"]["Dense_1"]["kernel"]))),
                             0.0)
        print("\n[K4 value-loss gradient on the policy's convolution] separate %.3e, shared %.3e"
              % (out[False], out[True]))
        self.assertEqual(out[False], 0.0)
        self.assertGreater(out[True], 0.0)

    def test_cnn_update_twin_and_neighbour(self):
        """One update of the convolutional network, vmapped over lanes: TWIN and a changed
        neighbour bit for bit, separate and shared torso."""
        lane = lambda o, k: jax.tree.map(lambda x: x[k], o)
        for share in (False, True):
            a = make_maze(torso="cnn", share_torso=share)
            spec = Spec((MAZE_OD,), "uint8")

            def lanes(seeds, pool_seeds, ent):
                sts = [a.init(jax.random.PRNGKey(s), spec, None, {}) for s in seeds]
                pools = [_maze_pool(a, p) for p in pool_seeds]
                st = jax.tree.map(lambda *x: jnp.stack(x), *sts)
                pl = jax.tree.map(lambda *x: jnp.stack(x), *pools)
                hpt = {"ent_coef": jnp.asarray(ent, jnp.float32)}
                return jax.jit(jax.vmap(a.update))(st, pl, hpt)
            out = lanes([5, 5, 9], [0, 0, 2], [0.01, 0.01, 0.3])
            other = lanes([5, 7, 1], [0, 3, 4], [0.01, 0.2, 0.05])
            self.assertEqual(bit_diff(lane(out, 0), lane(out, 1))["differing_elements"], 0, share)
            self.assertEqual(bit_diff(lane(out, 0), lane(other, 0))["differing_elements"], 0, share)
            self.assertGreater(bit_diff(lane(out, 0), lane(out, 2))["differing_elements"], 0)


def _lax_conv(layer, x):
    """The convolution as written up to bc0492b (K4): one lax.conv_general_dilated, NHWC input,
    HWIO kernel, VALID, stride 1, then the bias.  The reference for TestConvRewrite."""
    y = jax.lax.conv_general_dilated(x, layer["kernel"], window_strides=(1, 1), padding="VALID",
                                     dimension_numbers=("NHWC", "HWIO", "NHWC"))
    return y + jnp.reshape(layer["bias"], (1,) * (y.ndim - 1) + (-1,))


class TestConvRewrite(unittest.TestCase):
    """Work order CV1: the convolution is written another way for speed; the parameter tree,
    the forward pass and the gradients stay those of K4 (bc0492b)."""

    # The parameter tree at bc0492b for maze_pool's 13x13 full observation and 7 actions:
    # path -> shape, every leaf float32 (recorded on the old tree by work order CV1's
    # parameter-tree script).
    TREES = (
        (dict(torso="cnn"),
         {"actor/Conv_0/bias": (16,), "actor/Conv_0/kernel": (3, 3, 11, 16),
          "actor/Dense_0/bias": (32,), "actor/Dense_0/kernel": (1940, 32),
          "actor/Dense_1/bias": (7,), "actor/Dense_1/kernel": (32, 7),
          "critic/Conv_0/bias": (16,), "critic/Conv_0/kernel": (3, 3, 11, 16),
          "critic/Dense_0/bias": (32,), "critic/Dense_0/kernel": (1940, 32),
          "critic/Dense_1/bias": (1,), "critic/Dense_1/kernel": (32, 1)}),
        (dict(torso="cnn", share_torso=True),
         {"actor/Dense_0/bias": (32,), "actor/Dense_0/kernel": (1940, 32),
          "actor/Dense_1/bias": (7,), "actor/Dense_1/kernel": (32, 7),
          "critic/Dense_0/bias": (32,), "critic/Dense_0/kernel": (1940, 32),
          "critic/Dense_1/bias": (1,), "critic/Dense_1/kernel": (32, 1),
          "torso/Conv_0/bias": (16,), "torso/Conv_0/kernel": (3, 3, 11, 16)}),
        (dict(torso="cnn", cnn_fc=256, n_epochs=4),
         {"actor/Conv_0/bias": (16,), "actor/Conv_0/kernel": (3, 3, 11, 16),
          "actor/Dense_0/bias": (256,), "actor/Dense_0/kernel": (1940, 256),
          "actor/Dense_1/bias": (7,), "actor/Dense_1/kernel": (256, 7),
          "critic/Conv_0/bias": (16,), "critic/Conv_0/kernel": (3, 3, 11, 16),
          "critic/Dense_0/bias": (256,), "critic/Dense_0/kernel": (1940, 256),
          "critic/Dense_1/bias": (1,), "critic/Dense_1/kernel": (256, 1)}))

    def test_parameter_tree_unchanged(self):
        for over, want in self.TREES:
            a = make_maze(**over)
            st = a.init(jax.random.PRNGKey(0), Spec((MAZE_OD,), "uint8"), None, {})
            self.assertEqual(sorted(st.params), ["params"], over)
            leaves = jax.tree_util.tree_flatten_with_path(st.params["params"])[0]
            got = {"/".join(k.key for k in path): leaf for path, leaf in leaves}
            self.assertEqual({k: tuple(v.shape) for k, v in got.items()}, want, over)
            self.assertEqual({str(v.dtype) for v in got.values()}, {"float32"}, over)
        print("\n[CV1 parameter tree] separate, shared and Kelvin (fc 256): paths, shapes and "
              "dtypes as at bc0492b")

    def _layers(self, seed, cin, cout):
        r = np.random.default_rng(seed)
        return {"kernel": jnp.asarray(r.normal(size=(3, 3, cin, cout)) * 0.3, jnp.float32),
                "bias": jnp.asarray(r.normal(size=(cout,)), jnp.float32)}

    def test_forward_and_gradients_same_as_lax_conv(self):
        """C._conv against _lax_conv: the output, and the gradients of a fixed loss with
        respect to the input, the kernel and the bias, at matmul precision "highest" off CPU;
        largest difference relative to the largest value <= 1e-5.  Shapes: the maze torso
        (13x13, 11 one-hot channels, 16 out), batch 1, and a second layer (8 -> 8 channels)."""
        r = np.random.default_rng(1)
        cases = (((6, 13, 13, 11), 16), ((1, 13, 13, 11), 16), ((5, 9, 7, 8), 8))
        rows = []
        for i, (shape, cout) in enumerate(cases):
            x = jnp.asarray(r.normal(size=shape), jnp.float32)
            layer = self._layers(i, shape[-1], cout)
            w = jnp.asarray(r.normal(size=(shape[0], shape[1] - 2, shape[2] - 2, cout)),
                            jnp.float32)

            def loss(conv, p, v, w=w):
                return jnp.sum(jax.nn.relu(conv(p, v)) * w)
            def grads(conv):
                return jax.jit(jax.grad(lambda p, v: loss(conv, p, v), argnums=(0, 1)))(layer, x)
            swapped_layer = dict(layer, kernel=jnp.swapaxes(layer["kernel"], 0, 1))
            with highest_off_cpu():
                ours = jax.jit(C._conv)(layer, x)
                ref = jax.jit(_lax_conv)(layer, x)
                g_ours, g_ref = grads(C._conv), grads(_lax_conv)
                swapped = jax.jit(C._conv)(swapped_layer, x)
            self.assertEqual(ours.shape, ref.shape)
            pairs = [("forward", ours, ref),
                     ("d kernel", g_ours[0]["kernel"], g_ref[0]["kernel"]),
                     ("d bias", g_ours[0]["bias"], g_ref[0]["bias"]),
                     ("d input", g_ours[1], g_ref[1])]
            for name, a, b in pairs:
                rel = float(jnp.max(jnp.abs(a - b))) / max(float(jnp.max(jnp.abs(b))), 1e-30)
                rows.append("%s %s %.2e" % (shape, name, rel))
                self.assertLessEqual(rel, 1e-5, (shape, name))
            live = float(jnp.max(jnp.abs(swapped - ref)))
            self.assertGreater(live, 1e-3, "live control: the kernel's spatial axes swapped")
        print("\n[CV1 conv vs lax conv, relative max abs diff] " + "; ".join(rows))


def _maze_pool(a, seed):
    """A full rollout of maze-like bytes (codes 0..10, direction one-hot), row by row."""
    T, E = SMALL["rollout_len"], SMALL["n_envs"]
    r = np.random.default_rng(seed)
    pool = jax.tree.map(lambda x: x[0], a.make_pool(Spec((MAZE_OD,), "uint8"), None, {}, 1))
    obs = r.choice([1, 2, 8, 10, 0, 5, 3], (T + 1, E, MAZE_OD)).astype(np.uint8)
    for t in range(T):
        done = (r.random(E) < 0.2).astype(np.float32)
        pool = a.pool_insert(pool, obs[t], r.integers(0, MAZE_NA, E).astype(np.int32),
                             r.normal(size=E).astype(np.float32), obs[t + 1], done)
    return pool


# ======================================================================================
# Alignment with purejaxrl ppo_minigrid.py (commit 31756b1).
# ======================================================================================
def _purejaxrl():
    d = os.environ.get("VMAXRL_PUREJAXRL_DIR", "")
    if not d or not os.path.isfile(os.path.join(d, "ppo_minigrid.py")):
        return None, "VMAXRL_PUREJAXRL_DIR does not name purejaxrl's purejaxrl/ directory"
    for m in ("flax", "optax", "distrax", "gymnax", "navix"):
        if importlib.util.find_spec(m) is None:
            return None, "%s not installed" % m
    src = open(os.path.join(d, "ppo_minigrid.py"), encoding="utf-8").read()
    # The file at that commit stops in the debugger (line 88); that one line is removed.
    src = src.replace("import pdb; pdb.set_trace()", "pass")
    if d not in sys.path:
        sys.path.insert(0, d)
    mod = types.ModuleType("ppo_minigrid_ref")
    mod.__file__ = os.path.join(d, "ppo_minigrid.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod, ""


_PJR, _PJR_WHY = (None, "not probed")
try:
    _PJR, _PJR_WHY = _purejaxrl()
except Exception as e:                       # an import error inside the reference
    _PJR, _PJR_WHY = None, "purejaxrl import failed: %r" % (e,)


@unittest.skipIf(_PJR is None, "purejaxrl alignment: %s" % _PJR_WHY)
class TestAlignPurejaxrl(unittest.TestCase):
    """Capture one rollout and the update's inputs from purejaxrl's own train(), then compare."""

    CFG = dict(LR=2.5e-4, NUM_ENVS=4, NUM_STEPS=16, UPDATE_EPOCHS=2, NUM_MINIBATCHES=4,
               GAMMA=0.99, GAE_LAMBDA=0.95, CLIP_EPS=0.2, ENT_COEF=0.01, VF_COEF=0.5,
               MAX_GRAD_NORM=0.5, ACTIVATION="tanh", ENV_NAME="Navix-Empty-5x5-v0",
               DEBUG=False)

    def capture(self, anneal):
        cfg = dict(self.CFG, ANNEAL_LR=anneal)
        cfg["TOTAL_TIMESTEPS"] = cfg["NUM_ENVS"] * cfg["NUM_STEPS"] * 3
        rec = {}
        real_scan = jax.lax.scan

        def spy(f, init, xs=None, length=None, **kw):
            out = real_scan(f, init, xs, length, **kw)
            name = getattr(f, "__name__", "")
            if name in ("_env_step", "_update_epoch", "_get_advantages") and name not in rec:
                rec[name] = dict(f=f, init=init, xs=xs, length=length, kw=kw, out=out)
            return out
        jax.lax.scan = spy
        try:
            with jax.disable_jit():
                _PJR.make_train(cfg)(jax.random.PRNGKey(30))
        finally:
            jax.lax.scan = real_scan
        return cfg, rec

    def run_case(self, anneal, stats_exact=True):
        """Four comparisons, each fed IDENTICAL inputs on both sides:
          update     the update proper: purejaxrl's own _update_epoch (scanned over epochs,
                     under jit) against ppo_epoch, on the batch purejaxrl's update consumed;
          gae        purejaxrl's _get_advantages against gae_next on the same values;
          stats      the behaviour log-probabilities and values recomputed row by row,
                     against purejaxrl's network applied row by row;
          end_to_end ppo_cat's whole update() (which recomputes the statistics, A1) against
                     purejaxrl's update fed the statistics its own network computes.
        The first three must be bit for bit.  The bootstrap value and end_to_end are held
        to 1e-6: purejaxrl evaluates the last value outside the row loop, and the compiled
        loop and the straight-line program may round one ULP apart."""
        cfg, rec = self.capture(anneal)
        T, E = cfg["NUM_STEPS"], cfg["NUM_ENVS"]
        ts, traj, adv0, tgt0, rng = rec["_update_epoch"]["init"]
        last_obs = rec["_env_step"]["out"][0][2]
        last_val = rec["_get_advantages"]["init"][1]
        obs = np.asarray(traj.obs)
        nobs = np.concatenate([obs[1:], np.asarray(last_obs)[None]], 0)
        n_act = int(_PJR.NavixGymnaxWrapper(cfg["ENV_NAME"]).action_space(None).n)
        network = _PJR.ActorCritic(n_act, activation=cfg["ACTIVATION"])
        u, g = rec["_update_epoch"], rec["_get_advantages"]
        ref_update = jax.jit(lambda s: jax.lax.scan(u["f"], s, None, cfg["UPDATE_EPOCHS"])[0][0])

        a = C.PPOCatAdapter()
        a.build(Spec((obs.shape[-1],), str(obs.dtype)), Spec((1,), "int32", 0, n_act - 1),
                dict(n_envs=E, rollout_len=T, n_epochs=cfg["UPDATE_EPOCHS"],
                     n_minibatches=cfg["NUM_MINIBATCHES"], lr=cfg["LR"],
                     gamma=cfg["GAMMA"], gae_lambda=cfg["GAE_LAMBDA"],
                     clip_coef=cfg["CLIP_EPS"], ent_coef=cfg["ENT_COEF"],
                     vf_coef=cfg["VF_COEF"], max_grad_norm=cfg["MAX_GRAD_NORM"],
                     total_updates=(cfg["TOTAL_TIMESTEPS"] // T // E) if anneal else None))
        flat = lambda x: jnp.reshape(jnp.asarray(x), (T * E,) + jnp.shape(x)[2:])
        out = {}

        # ---- update ----------------------------------------------------------------------
        ref_ts = ref_update((ts, traj, adv0, tgt0, rng))
        batch = (flat(traj.obs), flat(traj.action), flat(traj.log_prob), flat(traj.value),
                 flat(adv0), flat(tgt0))

        def ours(p, o, r):
            def ep(c, _):
                p, o, r = c
                p, o, r, _ = C.ppo_epoch(p, o, r, batch, tx=a._tx,
                                         n_minibatches=cfg["NUM_MINIBATCHES"],
                                         clip=cfg["CLIP_EPS"], ent_coef=cfg["ENT_COEF"],
                                         vf_coef=cfg["VF_COEF"], clip_vloss=True,
                                         prep=a._prep, n_hidden=2)
                return (p, o, r), None
            return jax.lax.scan(ep, (p, o, r), None, cfg["UPDATE_EPOCHS"])[0]
        p1, o1, _ = jax.jit(ours)(ts.params, ts.opt_state, rng)
        out["update.params"] = bit_diff(p1, ref_ts.params)
        out["update.opt_state"] = bit_diff(o1, ref_ts.opt_state)

        # ---- gae ---------------------------------------------------------------------------
        ref_adv = jax.jit(lambda tb, lv: jax.lax.scan(
            g["f"], (jnp.zeros_like(lv), lv), tb, reverse=True, unroll=16)[1])(traj, last_val)
        vn = jnp.concatenate([traj.value[1:], last_val[None]], 0)
        adv = jax.jit(lambda r, d, vv, vnn: C.gae_next(r, d, vv, vnn, cfg["GAMMA"],
                                                         cfg["GAE_LAMBDA"]))(
            traj.reward, jnp.asarray(traj.done, jnp.float32), traj.value, vn)
        out["gae"] = bit_diff(adv, ref_adv)

        # ---- stats -------------------------------------------------------------------------
        def ref_row(p, o, act):
            pi, v = network.apply(p, o)
            return pi.log_prob(act), v
        ref_logp, ref_v = jax.jit(lambda p, o, act: jax.lax.map(
            lambda xs: ref_row(p, *xs), (o, act)))(ts.params, traj.obs, traj.action)
        _, ref_last = jax.jit(network.apply)(ts.params, last_obs)
        logp, v, vnext = jax.jit(a.rollout_stats)(ts.params, traj.obs, jnp.asarray(nobs),
                                                  traj.action)
        out["stats.logp"] = bit_diff(logp, ref_logp)
        out["stats.value"] = bit_diff(v, ref_v)
        out["stats.bootstrap"] = bit_diff(vnext[-1], ref_last)

        # ---- end_to_end ----------------------------------------------------------------------
        ref_adv2 = jax.jit(lambda tb, lv: jax.lax.scan(
            g["f"], (jnp.zeros_like(lv), lv), tb, reverse=True, unroll=16)[1])(
                traj._replace(value=ref_v), ref_last)
        ref_ts2 = ref_update((ts, traj._replace(value=ref_v, log_prob=ref_logp), ref_adv2,
                              ref_adv2 + ref_v, rng))
        pool = C.Rollout(obs=traj.obs, action=jnp.asarray(traj.action, jnp.int32),
                         reward=traj.reward, next_obs=jnp.asarray(nobs),
                         done=jnp.asarray(traj.done, jnp.float32), pos=jnp.int32(0),
                         size=jnp.int32(T))
        st = C.PPOCatState(params=ts.params, opt_state=ts.opt_state, n_updates=jnp.int32(0),
                           rng=rng)
        new, _ = jax.jit(a.update)(st, pool, {})
        out["end_to_end.params"] = bit_diff(new.params, ref_ts2.params)

        print("\n[purejaxrl alignment, anneal=%s, matmul precision=%s] %s" % (
            anneal, jax.config.jax_default_matmul_precision,
            {k: (d["differing_elements"], d["max_abs"]) for k, d in out.items()}))
        exact = ["update.params", "update.opt_state", "gae"]
        if stats_exact:
            exact += ["stats.logp", "stats.value"]
        for k in exact:
            self.assertEqual(out[k]["differing_elements"], 0, "%s: %s" % (k, out[k]))
        if stats_exact:
            for k in ("stats.bootstrap", "end_to_end.params"):
                self.assertLessEqual(out[k]["max_abs"], 1e-6, "%s: %s" % (k, out[k]))

    def both(self, anneal):
        """On CPU: one run, every check.  On GPU: float32 matrix products at jax's DEFAULT
        precision run as TF32, and which kernel a product gets depends on the program around
        it, so purejaxrl's network and this family's row loop (two different programs) round
        the statistics differently (measured on the relay 4090: up to 5.1e-4).  The update
        proper and the advantages, fed identical inputs, are still bit for bit there, and that
        is asserted at the default precision; the statistics and the whole update are asserted
        at precision "highest" (tests/_gpu_precision.py), where they are bit for bit."""
        if jax.default_backend() == "cpu":
            self.run_case(anneal)
            return
        self.run_case(anneal, stats_exact=False)
        with highest_off_cpu():
            self.run_case(anneal)

    def test_one_update_constant_lr(self):
        self.both(False)

    def test_one_update_annealed_lr(self):
        self.both(True)


if __name__ == "__main__":
    unittest.main()
