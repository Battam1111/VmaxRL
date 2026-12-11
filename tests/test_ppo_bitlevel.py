"""PPO acceptance: BIT-LEVEL self-consistency, lane isolation, and contract conformance.

ZERO TIMING.  Nothing here measures wall clock, throughput, or memory: those are the timing
machine's business and this suite must be runnable on any CPU box, in parallel with anything
else, without perturbing or being perturbed (the load-immunity that makes bit-level gates
parallel-safe).

WHAT "BIT-LEVEL" MEANS HERE, AND WHAT IT DOES NOT
  It means EXACT float equality (maxdiff == 0.0, not "close"), on a CPU backend where that
  is a defined question.  It is a claim about SELF-consistency: the same program, same
  substrate, same seed, twice.  It is NOT a claim of cross-version or cross-backend
  bit-equality -- jax/jaxlib version and backend are recorded by the suite's own stamp
  (test_zz_substrate_stamp) so a reader knows which substrate a green run was green on.
  GPU bit-level is out of scope by house rule (R4: MJX contact-class GPU has no bit-level
  reproducibility structure).

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py, which prints what it actually ran.
"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl.algos_ppo import PPOAdapter, Rollout, register
from vmaxrl.api import (MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EXPLORE, MODE_WARMUP,
                        STATIC, TRACED, Spec)

OBS_DIM, ACT_DIM = 3, 2
SMALL = dict(n_envs=4, rollout_len=8, hidden=(16, 16), n_epochs=2, n_minibatches=2,
             lr=3e-4, gamma=0.99, gae_lambda=0.95, vf_coef=0.5, max_grad_norm=0.5,
             init_log_std=0.0, clip_coef=0.2, ent_coef=0.0)


def make_adapter(**over):
    hp = dict(SMALL)
    hp.update(over)
    a = PPOAdapter()
    a.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
    return a, hp


def maxdiff(a, b):
    """Worst absolute difference over two pytrees, as a python float.  EXACT-ZERO is the
    test; no tolerance is used anywhere in this file."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb), "pytree structure differs: %d vs %d leaves" % (len(la), len(lb))
    worst = 0.0
    for x, y in zip(la, lb):
        worst = max(worst, float(jnp.max(jnp.abs(jnp.asarray(x, jnp.float64)
                                                 - jnp.asarray(y, jnp.float64)))))
    return worst


# ======================================================================================
# A deliberately trivial, fully analytic environment.  It exists so the convergence smoke
# has a substrate with a KNOWN optimum and no simulator dependency: a contextual bandit
# with reward -(a - c)^2, whose optimal policy is the identity a = c.  A contextual bandit
# is the degenerate (horizon-1) case of policy gradient, so "PPO improves on it" is a
# literature-anchored floor, not a novel claim.
# ======================================================================================
def bandit_rollout(adapter, state, pool, rng, T, E):
    """Collect T time rows of E envs, inserting through the CONTRACT's pool_insert."""
    for _ in range(T):
        rng, k_obs, k_act = jax.random.split(rng, 3)
        obs = jax.random.uniform(k_obs, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
        act = adapter.act(state, obs, k_act, MODE_EXPLORE, {})
        ctx = obs[:, :ACT_DIM]
        rew = -jnp.sum((act - ctx) ** 2, axis=-1)
        done = jnp.ones((E,), jnp.float32)          # horizon-1: every step terminates
        pool = adapter.pool_insert(pool, obs, act, rew, obs, done)
    return pool, rng


def one_lane_run(seed, n_updates=2, **over):
    """A complete, self-contained lane: build -> init -> (collect, update) x n."""
    adapter, hp = make_adapter(**over)
    T, E = hp["rollout_len"], hp["n_envs"]
    state = adapter.init(jax.random.PRNGKey(seed), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
    pool = jax.tree.map(lambda x: x[0],
                        adapter.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp, 1))
    rng = jax.random.PRNGKey(seed + 10_000)
    hpt = {"clip_coef": jnp.float32(hp["clip_coef"]),
           "ent_coef": jnp.float32(hp["ent_coef"])}
    mets = None
    for _ in range(n_updates):
        pool, rng = bandit_rollout(adapter, state, pool, rng, T, E)
        state, mets = jax.jit(adapter.update)(state, pool, hpt)
    return state, mets


# ======================================================================================
class TestDeterminism(unittest.TestCase):
    """Gate (i) of the contract's three: the same seed twice, bit for bit."""

    def test_same_seed_twice_is_bit_identical(self):
        a, _ = one_lane_run(0)
        b, _ = one_lane_run(0)
        d = maxdiff(a, b)
        self.assertEqual(d, 0.0, "same-seed reruns diverged: maxdiff=%.3e" % d)

    def test_different_seed_actually_differs(self):
        """The control for the test above: if EVERY pair were identical, the determinism
        test would be vacuous (it would pass on a constant function)."""
        a, _ = one_lane_run(0)
        b, _ = one_lane_run(1)
        self.assertGreater(maxdiff(a, b), 0.0,
                           "seeds 0 and 1 produced identical states; the determinism test "
                           "above would be measuring nothing")


class TestLaneIsolation(unittest.TestCase):
    """Gate (ii): TWIN zero-crosstalk, in both of its forms."""

    def _vmapped_two_lane(self, seeds, clips):
        adapter, hp = make_adapter()
        T, E = hp["rollout_len"], hp["n_envs"]
        states = [adapter.init(jax.random.PRNGKey(s), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
                  for s in seeds]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
        pool = adapter.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp, len(seeds))
        # collect INDEPENDENTLY per lane, then stack: the rollout data is the engine's job,
        # what this test isolates is update()'s behaviour under vmap.
        pools, rngs = [], [jax.random.PRNGKey(s + 10_000) for s in seeds]
        for i, s in enumerate(seeds):
            p = jax.tree.map(lambda x: x[i], pool)
            p, _ = bandit_rollout(adapter, states[i], p, rngs[i], T, E)
            pools.append(p)
        pstack = jax.tree.map(lambda *xs: jnp.stack(xs), *pools)
        hpt = {"clip_coef": jnp.asarray(clips, jnp.float32),
               "ent_coef": jnp.zeros((len(seeds),), jnp.float32)}
        out, mets = jax.jit(jax.vmap(adapter.update))(stacked, pstack, hpt)
        return out, mets

    def test_twin_lanes_are_bit_identical(self):
        """Two lanes with the SAME (seed, hp) must come out bit-identical: any difference is
        crosstalk or nondeterminism, since nothing else distinguishes them."""
        out, _ = self._vmapped_two_lane([7, 7], [0.2, 0.2])
        l0 = jax.tree.map(lambda x: x[0], out)
        l1 = jax.tree.map(lambda x: x[1], out)
        d = maxdiff(l0, l1)
        self.assertEqual(d, 0.0, "TWIN lanes differ: maxdiff=%.3e" % d)

    def test_neighbour_hp_does_not_leak_into_lane_zero(self):
        """The real crosstalk test (gate I, NEIGHBOUR).  Lane 0 is held fixed while lane 1's
        seed AND traced hp are changed; lane 0 must be bit-identical across the two runs.  A
        TWIN-only test cannot see a leak that is symmetric in the lanes.  (Lane 1's seed is
        changed too since 2026-10-05, when gate I was defined as "every other lane gets a
        different seed and different hyperparameters".)"""
        out_a, _ = self._vmapped_two_lane([7, 9], [0.2, 0.2])
        out_b, _ = self._vmapped_two_lane([7, 11], [0.2, 0.4])
        a0 = jax.tree.map(lambda x: x[0], out_a)
        b0 = jax.tree.map(lambda x: x[0], out_b)
        d = maxdiff(a0, b0)
        self.assertEqual(d, 0.0,
                         "lane 0 moved when only lane 1's seed and clip_coef changed: "
                         "maxdiff=%.3e" % d)

    # The vmap-vs-solo ceiling.  NOT a tolerance chosen to make a test pass: batched and
    # unbatched XLA programs are allowed to differ in reduction/matmul ORDER, so lane k
    # inside a vmap and the same lane run alone agree to ULP, not to the bit.  The house
    # ladder already says exactly this -- SAC's accepted tier-1 table reads
    # "A~B 5.960e-08 first rung, TWIN/TRACED 0.000e+00 all eight rungs" -- i.e. cross-arm
    # comparisons live at ~6e-08 while twin/traced comparisons are exactly zero.  This bound
    # is two orders ABOVE the observed one ULP and still far below anything behavioural;
    # the measured value is printed so a drift shows up as a number, not as a silent pass.
    # [2026-10-05 correction: that table is tac_kappa's, not SAC's.  SAC's own A~B is 1 ULP
    # at 16 and 32 updates and above 1e-6 from 64 updates; at the FIRST update it reads
    # 1.490e-08 (n_envs=4).  This test compares one update, so its 1e-6 bound is the gate S
    # threshold at the first update and stands.]
    VMAP_SOLO_ULP_CEILING = 1e-6

    def _solo(self, seed, clip=0.2):
        adapter, hp = make_adapter()
        T, E = hp["rollout_len"], hp["n_envs"]
        st = adapter.init(jax.random.PRNGKey(seed), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        p = jax.tree.map(lambda x: x[0],
                         adapter.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp, 1))
        p, _ = bandit_rollout(adapter, st, p, jax.random.PRNGKey(seed + 10_000), T, E)
        return jax.jit(adapter.update)(
            st, p, {"clip_coef": jnp.float32(clip), "ent_coef": jnp.float32(0.0)})

    def test_lane_k_rng_chain_equals_a_single_run_at_seed_k(self):
        """The contract's isomorphism promise is about the RNG CHAIN, and that part IS
        exactly checkable: lane k's post-update key must be bit-identical to the solo run's.
        Arithmetic is checked separately below at ULP caliber."""
        out, _ = self._vmapped_two_lane([7, 9], [0.2, 0.2])
        solo, _ = self._solo(9)
        self.assertEqual(float(jnp.max(jnp.abs(out.rng[1] - solo.rng))), 0.0,
                         "lane 1's rng chain diverged from the solo run at seed 9")

    def test_lane_k_arithmetic_matches_a_single_run_to_ulp(self):
        """Companion to the rng test: the PARAMETERS agree to ULP, not to the bit, and that
        is expected rather than tolerated -- see VMAP_SOLO_ULP_CEILING."""
        out, _ = self._vmapped_two_lane([7, 9], [0.2, 0.2])
        lane1 = jax.tree.map(lambda x: x[1], out)
        solo, _ = self._solo(9)
        d = maxdiff(lane1, solo)
        print("\n  vmap lane-1 vs solo seed-9: maxdiff=%.3e (ceiling %.0e)"
              % (d, self.VMAP_SOLO_ULP_CEILING))
        self.assertLess(d, self.VMAP_SOLO_ULP_CEILING,
                        "lane 1 vs solo exceeded the ULP ceiling: maxdiff=%.3e" % d)


class TestRngOrder(unittest.TestCase):
    """The contract's hard constraint: rng consumption order is fixed and INDEPENDENT of
    hyperparameter VALUES.  This is the entire source of tier-1 alignability.

    THE REGIME IS PART OF THE TEST, AND THE FIRST VERSION OF THIS TEST WAS VACUOUS.
    With lr=3e-4 over 2 epochs, clip_coef 0.2 vs 0.4 changed the resulting parameters by
    EXACTLY 0.0 -- and the vacuity control in this class is what caught it.  The reason is
    mechanical: at update entry theta == theta_old, so every ratio is exactly 1, and
    clip(1, 1-eps, 1+eps) == 1 for ANY eps.  Unless the policy moves far enough for some
    ratio to leave the band, clip_coef is a NO-OP and a lane grid over it produces identical
    lanes -- which would read as "zero crosstalk" while measuring nothing at all (the
    "vacuous pass" the standing military rule exists against).
    So this test now runs in a regime where the clip demonstrably BINDS, and asserts
    clip_frac > 0 as the mechanical evidence that it does.  A pre-registration that puts
    clip_coef on a lane axis must carry the same evidence or it is measuring nothing."""

    BINDING = dict(lr=3e-2, n_epochs=8, n_minibatches=2, rollout_len=16, n_envs=8)

    def test_the_clip_axis_actually_binds_in_this_regime(self):
        """The vacuity control, promoted to its own named check so its failure is legible."""
        _, mets = one_lane_run(3, n_updates=3, clip_coef=0.2, **self.BINDING)
        cf = float(mets["clip_frac"])
        print("\n  clip_frac in the binding regime: %.4f" % cf)
        self.assertGreater(cf, 0.0,
                           "no sample left the clip band, so clip_coef is a no-op axis here "
                           "and every test keyed on it is vacuous")

    def test_traced_hp_value_does_not_move_the_rng_chain(self):
        a, _ = one_lane_run(3, n_updates=3, clip_coef=0.2, **self.BINDING)
        b, _ = one_lane_run(3, n_updates=3, clip_coef=0.4, **self.BINDING)
        self.assertEqual(float(jnp.max(jnp.abs(a.rng - b.rng))), 0.0,
                         "the rng chain moved when a traced hp value changed")
        self.assertGreater(maxdiff(a.actor, b.actor), 0.0,
                           "clip_coef 0.2 vs 0.4 changed nothing at all -- the traced hp is "
                           "not reaching the loss, so the test above is vacuous")


class TestContractConformance(unittest.TestCase):

    def test_hp_schema_partitions_static_and_traced(self):
        a, _ = make_adapter()
        sch = a.hp_schema()
        self.assertEqual(sch["clip_coef"], TRACED)
        self.assertEqual(sch["ent_coef"], TRACED)
        self.assertEqual(sch["rollout_len"], STATIC)
        self.assertEqual(sch["n_envs"], STATIC)
        self.assertNotIn("explore_scale", sch)      # deliberately absent, see the docstring

    def test_state_carries_no_pool(self):
        a, hp = make_adapter()
        st = a.init(jax.random.PRNGKey(0), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        self.assertNotIn("buffer", st._fields)
        self.assertNotIn("pool", st._fields)

    def test_learning_starts_is_zero_for_on_policy(self):
        a, hp = make_adapter()
        self.assertEqual(a.learning_starts(hp), 0)

    def test_eval_det_equals_eval_mean_by_construction(self):
        a, hp = make_adapter()
        st = a.init(jax.random.PRNGKey(0), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        obs = jnp.ones((5, OBS_DIM), jnp.float32) * 0.3
        k = jax.random.PRNGKey(1)
        d = a.act(st, obs, k, MODE_EVAL_DET, {})
        m = a.act(st, obs, k, MODE_EVAL_MEAN, {})
        self.assertEqual(float(jnp.max(jnp.abs(d - m))), 0.0)

    def test_warmup_is_the_policy_not_uniform_noise(self):
        """On-policy correctness: warmup samples must come from the SAME Gaussian the ratio
        divides by.  Equality with an explore sample at the same key is the mechanical form
        of that statement."""
        a, hp = make_adapter()
        st = a.init(jax.random.PRNGKey(0), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        obs = jnp.zeros((4, OBS_DIM), jnp.float32)
        k = jax.random.PRNGKey(2)
        w = a.act(st, obs, k, MODE_WARMUP, {})
        e = a.act(st, obs, k, MODE_EXPLORE, {})
        self.assertEqual(float(jnp.max(jnp.abs(w - e))), 0.0)

    def test_ragged_minibatch_is_refused_at_build(self):
        with self.assertRaises(ValueError):
            make_adapter(rollout_len=8, n_envs=4, n_minibatches=5)   # 32 % 5 != 0

    def test_register_is_explicit_and_idempotent_with_overwrite(self):
        """RESTORES THE GLOBAL TABLE, and that is not politeness (2026-08-10).  The registry
        is module-global and this test used to leave 'ppo' in it.  unittest discovers
        test_ppo_bitlevel BEFORE test_registry, so the registry-policy test downstream
        snapshotted an already-polluted table and read the leak back as though
        load_builtins() had registered ppo -- which it never did.  That mis-reading was
        committed as a policy violation and adjudicated as one.  A test that mutates shared
        global state and does not put it back does not fail itself; it fails somebody else,
        with a diagnosis pointing at the wrong file."""
        from vmaxrl import registry
        snapshot = dict(registry._ALGOS)
        self.addCleanup(lambda: (registry._ALGOS.clear(), registry._ALGOS.update(snapshot)))
        register(overwrite=True)
        self.assertIn("ppo", registry.algos())
        self.assertIsInstance(registry.get_algo("ppo"), PPOAdapter)


class TestPoolLayout(unittest.TestCase):

    def test_pool_is_time_major_and_wraps(self):
        a, hp = make_adapter()
        T, E = hp["rollout_len"], hp["n_envs"]
        p = jax.tree.map(lambda x: x[0],
                         a.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp, 1))
        self.assertEqual(p.obs.shape, (T, E, OBS_DIM))
        for i in range(T + 2):
            p = a.pool_insert(p, jnp.full((E, OBS_DIM), float(i), jnp.float32),
                              jnp.zeros((E, ACT_DIM), jnp.float32),
                              jnp.zeros((E,), jnp.float32),
                              jnp.zeros((E, OBS_DIM), jnp.float32),
                              jnp.zeros((E,), jnp.float32))
        self.assertEqual(int(p.size), T, "size must saturate at the rollout length")
        self.assertEqual(int(p.pos), (T + 2) % T, "time cursor must wrap")

    def test_min_pool_size_states_the_cadence(self):
        a, hp = make_adapter()
        self.assertEqual(a.min_pool_size(), hp["rollout_len"])


class TestConvergenceSmoke(unittest.TestCase):
    """Literature-anchored floor, NOT a performance claim.  On a contextual bandit with
    reward -(a-c)^2 the optimal policy is a=c, so mean return must rise.  No timing, no
    comparison against any other implementation, no number quoted as a result."""

    def test_return_improves_on_the_analytic_bandit(self):
        adapter, hp = make_adapter(n_epochs=4, lr=3e-3, rollout_len=16, n_envs=16)
        T, E = hp["rollout_len"], hp["n_envs"]
        st = adapter.init(jax.random.PRNGKey(0), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        pool = jax.tree.map(lambda x: x[0],
                            adapter.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp, 1))
        rng = jax.random.PRNGKey(999)
        hpt = {"clip_coef": jnp.float32(0.2), "ent_coef": jnp.float32(0.0)}
        upd = jax.jit(adapter.update)

        def mean_return(state, key):
            obs = jax.random.uniform(key, (256, OBS_DIM), jnp.float32, -1.0, 1.0)
            a = adapter.act(state, obs, key, MODE_EVAL_DET, {})
            return float(jnp.mean(-jnp.sum((a - obs[:, :ACT_DIM]) ** 2, axis=-1)))

        probe = jax.random.PRNGKey(4242)
        before = mean_return(st, probe)
        for _ in range(60):
            pool, rng = bandit_rollout(adapter, st, pool, rng, T, E)
            st, _ = upd(st, pool, hpt)
        after = mean_return(st, probe)
        self.assertGreater(after, before,
                           "PPO did not improve on an analytic bandit "
                           "(before=%.4f after=%.4f)" % (before, after))


class TestZZSubstrateStamp(unittest.TestCase):
    """Not an assertion -- a RECEIPT.  A bit-level verdict without its substrate recorded is
    a number with no domain stamp, and the house rule is that a verdict carries one."""

    def test_zz_substrate_stamp(self):
        import jaxlib
        print("\n  SUBSTRATE: jax=%s jaxlib=%s backend=%s devices=%s numpy=%s"
              % (jax.__version__, jaxlib.__version__,
                 jax.default_backend(), jax.devices(), np.__version__))
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
