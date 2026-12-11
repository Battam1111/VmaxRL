"""TD3 + DQN acceptance: the same bit-level battery PPO passes, plus the two mechanics that
can silently become no-ops (TD3's delayed actor update, DQN's target refresh).

ZERO TIMING, exact-zero comparisons, substrate stamped by the PPO suite.  Nothing here claims
a score, a throughput, or agreement with any published TD3/DQN result -- the convergence
smokes below are ANALYTIC FLOORS, exactly as PPO's is, and are not benchmark numbers.

WHAT THE H6 WAVE ADDED, AND WHY (2026-08-12)
============================================
These two families were declared SKELETON, a tier whose text is "mechanism-level checks only".
The tier ABOVE it, SELF_CONSISTENCY, is defined in vmaxrl/shipped.py as a closed list:

    same-seed exact, TWIN lanes exact, neighbour-hyperparameter isolation exact,
    vmap-vs-single within 1 ULP, plus a literature-anchored convergence smoke.

Of those, the skeleton battery held only the first.  The four missing ones are added here, so
the tier claim is a lookup against evidence rather than an adjective.  Every one of them is
run on a WHOLE LANE (collect -> update, under vmap) rather than on update() alone, and that
is load-bearing rather than stylistic:

    DQN's update() reads NO traced hyperparameter at all.  Its only traced axis, `epsilon`,
    is consumed in act().  So an isolation test that vmaps update() alone would hold
    `epsilon` constant-by-irrelevance and pass on a program that ignores it -- the vacuous
    pass this house has a standing rule against, and the exact trap the PPO suite documents
    having fallen into with clip_coef.  Driving whole lanes puts the axis back in the path it
    actually travels.  Each axis therefore also carries an explicit BINDING control below.

2026-10-05: the tiers were redefined (vmaxrl/shipped.py, CONTRACT.md section 9.0).
SELF_CONSISTENCY now means gate I (TWIN and NEIGHBOUR, bit-level) plus gate S-b (traced
hyperparameter against the same value as a constant, first update, 1e-6), with gate III
(statistical consistency with running alone) still missing.  The battery here is gate I's
continuous test; the S-b readings are in the internal record of that date.  The convergence
smokes remain as evidence, not as a gate.
"""
import unittest

import jax
import jax.numpy as jnp

from vmaxrl.algos_dqn import DQNAdapter
from vmaxrl.algos_td3 import TD3Adapter
from vmaxrl.api import (MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EXPLORE, MODE_WARMUP,
                        STATIC, TRACED, Spec)
# Both invocation styles must work: tests/run_tests.py discovers with top_level_dir=tests
# (so the module is top-level `test_ppo_bitlevel`), while `python -m unittest
# tests.test_td3_dqn_bitlevel` from the repo root makes it a package member.  Importing only
# one way makes the suite pass under one runner and ERROR under the other -- which is how
# this file first landed, and the house runner is the one that caught it.
try:
    from test_ppo_bitlevel import maxdiff
except ImportError:                                  # pragma: no cover
    from tests.test_ppo_bitlevel import maxdiff

OBS_DIM, ACT_DIM, N_ACT = 3, 2, 4
E = 8


def td3_run(seed, n_updates=4, **over):
    hp = dict(buffer_size=256, batch_size=32, hidden=(16, 16), policy_delay=2, **over)
    a = TD3Adapter()
    a.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
    st = a.init(jax.random.PRNGKey(seed), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
    pool = jax.tree.map(lambda x: x[0],
                        a.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp, 1))
    rng = jax.random.PRNGKey(seed + 555)
    hpt = {"policy_noise": jnp.float32(hp.get("policy_noise", 0.2)),
           "explore_noise": jnp.float32(hp.get("explore_noise", 0.1))}
    upd = jax.jit(a.update)
    mets = None
    for _ in range(n_updates):
        for _ in range(4):
            rng, ko, ka = jax.random.split(rng, 3)
            o = jax.random.uniform(ko, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
            act = a.act(st, o, ka, MODE_EXPLORE, hpt)
            r = -jnp.sum((act - o[:, :ACT_DIM]) ** 2, axis=-1)
            pool = a.pool_insert(pool, o, act, r, o, jnp.zeros((E,), jnp.float32))
        st, mets = upd(st, pool, hpt)
    return a, st, mets


def dqn_run(seed, n_updates=4, **over):
    hp = dict(n_actions=N_ACT, buffer_size=256, batch_size=32, hidden=(16, 16),
              target_every=2, **over)
    a = DQNAdapter()
    a.build(Spec((OBS_DIM,)), Spec((1,), dtype="int32"), hp)
    st = a.init(jax.random.PRNGKey(seed), Spec((OBS_DIM,)), Spec((1,), dtype="int32"), hp)
    pool = jax.tree.map(lambda x: x[0],
                        a.make_pool(Spec((OBS_DIM,)), Spec((1,), dtype="int32"), hp, 1))
    rng = jax.random.PRNGKey(seed + 777)
    hpt = {"epsilon": jnp.float32(hp.get("epsilon", 0.1))}
    upd = jax.jit(a.update)
    mets = None
    for _ in range(n_updates):
        for _ in range(4):
            rng, ko, ka = jax.random.split(rng, 3)
            o = jax.random.uniform(ko, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
            act = a.act(st, o, ka, MODE_EXPLORE, hpt)
            r = jnp.where(act == 0, 1.0, 0.0).astype(jnp.float32)
            pool = a.pool_insert(pool, o, act, r, o, jnp.zeros((E,), jnp.float32))
        st, mets = upd(st, pool, hpt)
    return a, st, mets


# ======================================================================================
# WHOLE-LANE drivers.  Pure functions of (init key, rollout key, traced hp) so the SAME code
# runs solo and under vmap -- which is the only way "lane k equals a single run at seed k"
# is a statement about one program rather than about two similar ones.
# ======================================================================================
TD3_HP = dict(buffer_size=256, batch_size=32, hidden=(16, 16), policy_delay=2)
DQN_HP = dict(n_actions=N_ACT, buffer_size=256, batch_size=32, hidden=(16, 16),
              target_every=2)

ULP_CEILING = 1e-6      # same constant, same reasoning, as the PPO suite's: batched and
                        # unbatched XLA programs may reorder reductions, so vmap-vs-solo
                        # agrees to ULP, not to the bit.  Two orders above the observed ULP.


def _td3_adapter(**over):
    hp = dict(TD3_HP)
    hp.update(over)
    a = TD3Adapter()
    a.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
    return a


def _td3_lane(a, k_init, k_roll, hpt, n_updates=4, n_steps=4):
    """One complete TD3 lane: init -> (collect, update) x n.  vmappable."""
    os_, as_ = Spec((OBS_DIM,)), Spec((ACT_DIM,))
    st = a.init(k_init, os_, as_, a._hp)
    pool = jax.tree.map(lambda x: x[0], a.make_pool(os_, as_, a._hp, 1))
    rng = k_roll
    for _ in range(n_updates):
        for _ in range(n_steps):
            rng, ko, ka = jax.random.split(rng, 3)
            o = jax.random.uniform(ko, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
            act = a.act(st, o, ka, MODE_EXPLORE, hpt)
            r = -jnp.sum((act - o[:, :ACT_DIM]) ** 2, axis=-1)
            pool = a.pool_insert(pool, o, act, r, o, jnp.zeros((E,), jnp.float32))
        st, _ = a.update(st, pool, hpt)
    return st


def _dqn_adapter(**over):
    hp = dict(DQN_HP)
    hp.update(over)
    a = DQNAdapter()
    a.build(Spec((OBS_DIM,)), Spec((1,), dtype="int32"), hp)
    return a


def _dqn_lane(a, k_init, k_roll, hpt, n_updates=4, n_steps=4):
    """One complete DQN lane.  The rollout is where `epsilon` lives, which is why the lane --
    not update() -- is the unit under test here (see the module docstring)."""
    os_, as_ = Spec((OBS_DIM,)), Spec((1,), dtype="int32")
    st = a.init(k_init, os_, as_, a._hp)
    pool = jax.tree.map(lambda x: x[0], a.make_pool(os_, as_, a._hp, 1))
    rng = k_roll
    for _ in range(n_updates):
        for _ in range(n_steps):
            rng, ko, ka = jax.random.split(rng, 3)
            o = jax.random.uniform(ko, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
            act = a.act(st, o, ka, MODE_EXPLORE, hpt)
            r = jnp.where(act == 0, 1.0, 0.0).astype(jnp.float32)
            pool = a.pool_insert(pool, o, act, r, o, jnp.zeros((E,), jnp.float32))
        st, _ = a.update(st, pool, hpt)
    return st


def _keys(seeds, offset=0):
    return jnp.stack([jax.random.PRNGKey(s + offset) for s in seeds])


class _LaneBattery:
    """The four SELF_CONSISTENCY checks that are identical in shape for both families.
    Subclasses supply `_lanes` / `_solo` / `_axis` and inherit the battery, so the two
    families are held to the SAME text rather than to two hand-written variants of it."""

    def test_twin_lanes_are_bit_identical(self):
        """Two lanes with the same (seed, hp) are distinguished by NOTHING, so any difference
        is crosstalk or nondeterminism."""
        out = self._lanes([7, 7], [self._axis_lo, self._axis_lo])
        d = maxdiff(jax.tree.map(lambda x: x[0], out), jax.tree.map(lambda x: x[1], out))
        self.assertEqual(d, 0.0, "TWIN lanes differ: maxdiff=%.3e" % d)

    def test_neighbour_hp_does_not_leak_into_lane_zero(self):
        """The real crosstalk test (gate I, NEIGHBOUR): lane 0 is held fixed while lane 1's
        seed AND traced hp CHANGE.  A TWIN-only test cannot see a leak that is symmetric
        across lanes.  (Lane 1's seed is changed too since 2026-10-05, when gate I was
        defined as "every other lane gets a different seed and different hyperparameters";
        the binding control below keeps the seeds fixed, so it still isolates the axis.)"""
        a = self._lanes([7, 9], [self._axis_lo, self._axis_lo])
        b = self._lanes([7, 11], [self._axis_lo, self._axis_hi])
        d = maxdiff(jax.tree.map(lambda x: x[0], a), jax.tree.map(lambda x: x[0], b))
        self.assertEqual(d, 0.0,
                         "lane 0 moved when only lane 1's seed and %s changed: maxdiff=%.3e"
                         % (self._axis, d))

    def test_the_axis_actually_binds(self):
        """VACUITY CONTROL for the test above, and not a formality: if the axis were a no-op
        the isolation test would pass on a program that ignores it entirely.  DQN's update()
        genuinely does ignore its traced hp -- this is what proves the LANE does not."""
        a = self._lanes([7, 9], [self._axis_lo, self._axis_lo])
        b = self._lanes([7, 9], [self._axis_lo, self._axis_hi])
        d = maxdiff(jax.tree.map(lambda x: x[1], a), jax.tree.map(lambda x: x[1], b))
        self.assertGreater(d, 0.0,
                           "%s %r vs %r changed nothing at all, so every test keyed on this "
                           "axis is vacuous" % (self._axis, self._axis_lo, self._axis_hi))

    def test_lane_k_rng_chain_equals_a_single_run_at_seed_k(self):
        """The contract's isomorphism promise is about the RNG CHAIN, and that part is
        EXACTLY checkable -- no ULP allowance applies to a key."""
        out = self._lanes([7, 9], [self._axis_lo, self._axis_lo])
        solo = self._solo(9)
        self.assertTrue(bool(jnp.all(out.rng[1] == solo.rng)),
                        "lane 1's rng chain diverged from the solo run at seed 9")

    def test_lane_k_arithmetic_matches_a_single_run_to_ulp(self):
        out = self._lanes([7, 9], [self._axis_lo, self._axis_lo])
        d = maxdiff(jax.tree.map(lambda x: x[1], out), self._solo(9))
        print("\n  %s vmap lane-1 vs solo seed-9: maxdiff=%.3e (ceiling %.0e)"
              % (self._family, d, ULP_CEILING))
        self.assertLess(d, ULP_CEILING,
                        "lane 1 vs solo exceeded the ULP ceiling: maxdiff=%.3e" % d)

    # ==================================================================================
    # NULL-EFFECT CONTROL (L2, 2026-08-12).  The battery above already carries a BINDING
    # control (`test_the_axis_actually_binds`), which rules out FALSE NEGATIVES: it proves
    # the axis moves the result, so an isolation test keyed on it is not passing on a
    # program that ignores it.  That is one error direction.  The other one is untested:
    # a detector that reports a difference where none is possible.
    #
    # WHY THAT DIRECTION NEEDS ITS OWN CONTROL.  Every isolation claim in this battery is
    # of the form "maxdiff == 0.0".  Such a claim is only worth its exactness if a NONZERO
    # reading is reachable through the same path -- and the binding control gets its
    # nonzero from a REAL effect, so it cannot tell a working detector apart from one that
    # is contaminated (a leaked lane index, an axis smuggled through a closure, rng reuse
    # keyed on the traced value).  The control below drives an axis through its ENTIRE
    # path in a configuration where its effect is annihilated at a named point, and
    # requires exact zero.  Nonzero here means the reading is coming from somewhere other
    # than the mathematics -- which is precisely the failure the exact-zero tests would
    # otherwise report as a leak, or hide as one.
    #
    # This is the bit-level analogue of the tree's A-vs-A rule: a difference instrument is
    # not trusted until it has been shown what it reads when the difference is zero BY
    # CONSTRUCTION.  The two controls together bound the detector on both sides.
    # ==================================================================================
    def test_an_inert_axis_reads_exactly_zero(self):
        """Twin seeds, DIFFERENT axis values, annihilating configuration -> exact 0.0."""
        out = self._null_lanes([7, 7], [self._null_lo, self._null_hi])
        d = maxdiff(jax.tree.map(lambda x: x[0], out), jax.tree.map(lambda x: x[1], out))
        print("\n  %s NULL-EFFECT (%s %r vs %r, inert): maxdiff=%.3e   [%s]"
              % (self._family, self._axis, self._null_lo, self._null_hi, d, self._null_why))
        self.assertEqual(d, 0.0,
                         "%s %r vs %r moved the lane by %.3e in a configuration where it "
                         "provably cannot: the exact-zero readings elsewhere in this battery "
                         "are then measuring something other than the mathematics. %s"
                         % (self._axis, self._null_lo, self._null_hi, d, self._null_why))

    def test_the_null_harness_is_not_dead(self):
        """VACUITY CONTROL for the control above -- it is exactly the trap the null control
        exists to catch, so it does not get to skip having one.  A harness that returned a
        constant (or that never fed the lanes anything) would satisfy the null control
        perfectly.  Same annihilating configuration, same driver, axis held FIXED and the
        SEEDS varied: the result must move, which it can only do if the lanes are really
        being computed."""
        out = self._null_lanes([7, 9], [self._null_lo, self._null_lo])
        d = maxdiff(jax.tree.map(lambda x: x[0], out), jax.tree.map(lambda x: x[1], out))
        self.assertGreater(d, 0.0,
                           "the null-effect harness produced identical lanes for DIFFERENT "
                           "seeds, so it is not computing anything and its exact zero above "
                           "is worthless")


class TestTD3SelfConsistency(_LaneBattery, unittest.TestCase):
    _family, _axis, _axis_lo, _axis_hi = "TD3", "policy_noise", 0.2, 0.4

    def _lanes(self, seeds, pnoise):
        a = _td3_adapter()
        hpt = {"policy_noise": jnp.asarray(pnoise, jnp.float32),
               "explore_noise": jnp.full((len(seeds),), 0.1, jnp.float32)}
        f = jax.jit(jax.vmap(lambda i, r, h: _td3_lane(a, i, r, h)))
        return f(_keys(seeds), _keys(seeds, 555), hpt)

    def _solo(self, seed, pnoise=0.2):
        a = _td3_adapter()
        hpt = {"policy_noise": jnp.float32(pnoise), "explore_noise": jnp.float32(0.1)}
        return jax.jit(lambda i, r, h: _td3_lane(a, i, r, h))(
            jax.random.PRNGKey(seed), jax.random.PRNGKey(seed + 555), hpt)

    # ---- null-effect configuration: STATIC knob annihilates a live TRACED axis --------
    # `noise_clip=0.0` makes update()'s target smoothing `clip(normal*policy_noise, -0.0,
    # 0.0)`, which is +/-0.0 for every finite policy_noise -- and the SIGN is sign(normal),
    # identical across lanes because both policy_noise values are positive, so the two
    # lanes see bit-identical noise rather than merely equal-magnitude noise.
    # policy_noise reaches nothing else in this family (it is read once, at that clip), and
    # the rng draw itself is unconditional, so the rng chain is untouched.  A 20x change in
    # the axis therefore has to read exactly zero.
    _null_lo, _null_hi = 0.2, 4.0
    _null_why = "noise_clip=0.0 clips the smoothing noise to +/-0.0 for any policy_noise"

    def _null_lanes(self, seeds, pnoise):
        a = _td3_adapter(noise_clip=0.0)
        hpt = {"policy_noise": jnp.asarray(pnoise, jnp.float32),
               "explore_noise": jnp.full((len(seeds),), 0.1, jnp.float32)}
        f = jax.jit(jax.vmap(lambda i, r, h: _td3_lane(a, i, r, h)))
        return f(_keys(seeds), _keys(seeds, 555), hpt)

    # ---- the H6 correctness fix, pinned by an ANALYTIC signature --------------------
    # Adam's first step from zero moments has magnitude exactly lr, whatever the gradient:
    #   m/bc1 = (1-b1)g/(1-b1) = g,   v/bc2 = (1-b2)g^2/(1-b2) = g^2
    #   => delta = -lr * g / (|g| + eps) ~= -lr * sign(g)
    # At t=2 the same algebra gives 0.7441*lr -- the same ratio an internal probe measured
    # empirically, which is why this test does not need it.  The number below comes from the
    # closed form above, so this check is self-contained: it is not a regression value copied
    # from a run, and a reader can re-derive it from the two lines of algebra.
    # So "which clock is the delayed actor on" is not a matter of taste here: the
    # two answers are 1.000*lr and 0.744*lr and the test can only pass on one of them.
    def test_actor_adam_rides_the_actor_clock_not_the_update_clock(self):
        lr = 3e-4
        a = _td3_adapter(lr=lr, policy_delay=2)
        os_, as_ = Spec((OBS_DIM,)), Spec((ACT_DIM,))
        init = a.init(jax.random.PRNGKey(0), os_, as_, a._hp)
        hpt = {"policy_noise": jnp.float32(0.2), "explore_noise": jnp.float32(0.1)}
        # exactly 2 updates at policy_delay=2 => exactly ONE actor update
        st = jax.jit(lambda i, r, h: _td3_lane(a, i, r, h, n_updates=2))(
            jax.random.PRNGKey(0), jax.random.PRNGKey(555), hpt)
        step = maxdiff(st.actor, init.actor) / lr
        print("\n  TD3 first actor step / lr = %.4f  (actor clock 1.000 | update clock 0.744)"
              % step)
        # THE BAND IS 2%, AND THE FIRST VERSION OF THIS TEST GOT IT WRONG (recorded because
        # it is the reason the number is not exactly 1).  `delta = lr*g/(|g|+eps)` is strictly
        # BELOW lr in exact arithmetic, so the first cut asserted `<= 1.0 + 1e-6` and FAILED at
        # 1.0006.  The cause is float32, not the fix: `_adam` forms the moments with the
        # Python double `1.0 - b1` rounded to f32 (0.100000001), while `bc1 = 1.0 - b1**count`
        # is evaluated in f32 throughout (0.100000024).  Those are different constants, so
        # m/bc1 is not exactly g and the ratio may land either side of 1 by a few parts in
        # 1e4.  A 2% band keeps the discrimination intact -- the competing hypothesis is
        # 0.744, which is 25 bands away -- without asserting an identity float32 does not hold.
        self.assertGreater(step, 0.95,
                           "the delayed actor's first Adam step was %.4f*lr; the reference "
                           "value is 1.000*lr and the shared-update-clock bug gives 0.744*lr"
                           % step)
        self.assertLess(step, 1.02,
                        "the first Adam step from zero moments should be lr to within f32 "
                        "rounding; got %.4f*lr, which is too far above to be rounding" % step)


class TestDQNSelfConsistency(_LaneBattery, unittest.TestCase):
    _family, _axis, _axis_lo, _axis_hi = "DQN", "epsilon", 0.1, 0.9

    def _lanes(self, seeds, eps):
        a = _dqn_adapter()
        hpt = {"epsilon": jnp.asarray(eps, jnp.float32)}
        f = jax.jit(jax.vmap(lambda i, r, h: _dqn_lane(a, i, r, h)))
        return f(_keys(seeds), _keys(seeds, 777), hpt)

    def _solo(self, seed, eps=0.1):
        a = _dqn_adapter()
        hpt = {"epsilon": jnp.float32(eps)}
        return jax.jit(lambda i, r, h: _dqn_lane(a, i, r, h))(
            jax.random.PRNGKey(seed), jax.random.PRNGKey(seed + 777), hpt)

    # ---- null-effect configuration: the axis is annihilated by SATURATION -------------
    # DQN has no static knob that switches epsilon off, so the annihilation is in the
    # values themselves.  act() selects the random action where `uniform(k_u) < epsilon`,
    # and `jax.random.uniform` draws from the HALF-OPEN [0, 1) -- so at epsilon >= 1 that
    # comparison is True for every sample, at both values, and act() returns `rand`, which
    # is drawn from a different key and does not depend on epsilon at all.  update() reads
    # no traced hyperparameter in this family, so the axis reaches nothing downstream
    # either.  The half-openness of the sampling range is the load-bearing fact and it is
    # documented API, not an empirical observation about this run.
    _null_lo, _null_hi = 1.0, 4.0
    _null_why = "epsilon >= 1 saturates `uniform([0,1)) < epsilon` to all-True"

    def _null_lanes(self, seeds, eps):
        a = _dqn_adapter()
        hpt = {"epsilon": jnp.asarray(eps, jnp.float32)}
        f = jax.jit(jax.vmap(lambda i, r, h: _dqn_lane(a, i, r, h)))
        return f(_keys(seeds), _keys(seeds, 777), hpt)


class TestConvergenceSmoke(unittest.TestCase):
    """ANALYTIC FLOORS, not performance claims -- the same instrument the PPO suite uses, so
    the three families are held to comparable evidence rather than to three different bars.

    Both substrates are CONTEXTUAL BANDITS (done=1 every step, so the Bellman target reduces
    to the immediate reward and no bootstrap is involved).  A bandit is the horizon-1 case of
    the control problem each family solves, so "it improves here" is a floor anchored in the
    textbook statement of the algorithm, not a reproduction of any published score.  No
    number produced here is quoted anywhere as a result.
    """

    # ⚑ TD3's smoke USED TO LIVE HERE.  RETIRED 2026-08-12, replaced by
    # tests/test_td3_convergence_gate.py, and retired in the SAME commit that landed the
    # replacement so the tree was never without a convergence check for this family.
    #
    # What it asserted: `after > before` at ONE hard-coded seed after 200 updates.  Measured
    # at 32 seeds that criterion is 16/32 -- a coin flip to four digits.  It had never had
    # any discriminating power, and the reason turned out to matter more than the fact: at
    # 200 updates TD3 has not learned this bandit yet, so the test was measuring
    # INITIALISATION NOISE.  The two available diagnoses prescribe opposite repairs
    # ("unpowered" -> add seeds; "run before the signal exists" -> raise the budget), and
    # adding seeds alone would have produced a confidently powered measurement of nothing:
    # a median gate failing every run and being read as "TD3 is defective", which would have
    # been wrong, expensive, and statistically well supported.
    #
    # The replacement is two layers -- deterministic mechanism identities every CI run, and a
    # median-of-5 at budget 3000 against a DERIVED threshold on tier upgrades -- with a fault
    # injection per assertion.  It is NOT removed-and-forgotten: this comment is here so that
    # the next reader finds the replacement rather than concluding the family lost a check.

    def test_dqn_greedy_accuracy_improves_on_the_analytic_bandit(self):
        """Four actions, and the correct one is read off two sign bits of the observation, so
        the optimal policy is exactly representable and chance is 25%.  Data is collected at
        epsilon=1 (uniform) -- valid for an off-policy family and it guarantees every action
        is seen, so a failure here is learning, not coverage."""
        a = _dqn_adapter(hidden=(64, 64), buffer_size=1024, batch_size=64, lr=3e-3,
                         target_every=10)
        os_, as_ = Spec((OBS_DIM,)), Spec((1,), dtype="int32")
        st = a.init(jax.random.PRNGKey(0), os_, as_, a._hp)
        pool = jax.tree.map(lambda x: x[0], a.make_pool(os_, as_, a._hp, 1))
        hpt = {"epsilon": jnp.float32(1.0)}
        upd = jax.jit(a.update)
        correct = lambda o: ((o[:, 0] > 0).astype(jnp.int32)
                             + 2 * (o[:, 1] > 0).astype(jnp.int32))

        def accuracy(state, key):
            o = jax.random.uniform(key, (512, OBS_DIM), jnp.float32, -1.0, 1.0)
            return float(jnp.mean((a.act(state, o, key, MODE_EVAL_DET, hpt)
                                   == correct(o)).astype(jnp.float32)))

        probe = jax.random.PRNGKey(4242)
        before = accuracy(st, probe)
        rng = jax.random.PRNGKey(777)
        for _ in range(200):
            for _ in range(4):
                rng, ko, ka = jax.random.split(rng, 3)
                o = jax.random.uniform(ko, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
                act = a.act(st, o, ka, MODE_EXPLORE, hpt)
                r = (act == correct(o)).astype(jnp.float32)
                pool = a.pool_insert(pool, o, act, r, o, jnp.ones((E,), jnp.float32))
            st, _ = upd(st, pool, hpt)
        after = accuracy(st, probe)
        print("  DQN bandit greedy accuracy: before=%.3f after=%.3f (chance 0.250)"
              % (before, after))
        self.assertGreater(after, 0.5,
                           "DQN greedy accuracy %.3f is not clearly above the 0.25 chance "
                           "level on a bandit whose optimum it can represent exactly" % after)


class TestTD3(unittest.TestCase):

    def test_same_seed_twice_is_bit_identical(self):
        _, a, _ = td3_run(0)
        _, b, _ = td3_run(0)
        self.assertEqual(maxdiff(a, b), 0.0)

    def test_different_seed_differs(self):
        _, a, _ = td3_run(0)
        _, b, _ = td3_run(1)
        self.assertGreater(maxdiff(a, b), 0.0)

    def test_delayed_actor_update_actually_delays(self):
        """The mechanic most likely to rot into a no-op.  With policy_delay=2 the actor must
        be UNCHANGED after one update and CHANGED after two.  A python `if` on the counter
        would bake one arm in and this test is what catches that."""
        _, s1, _ = td3_run(0, n_updates=1)
        _, s2, _ = td3_run(0, n_updates=2)
        a0 = TD3Adapter()
        hp = dict(buffer_size=256, batch_size=32, hidden=(16, 16), policy_delay=2)
        a0.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        init = a0.init(jax.random.PRNGKey(0), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        self.assertEqual(maxdiff(s1.actor, init.actor), 0.0,
                         "actor moved on update 1 despite policy_delay=2")
        self.assertGreater(maxdiff(s2.actor, init.actor), 0.0,
                           "actor never moved by update 2; the delay skips forever")

    def test_critics_move_every_update(self):
        """Control for the test above: if NOTHING moved, the delay test would pass vacuously."""
        _, s1, _ = td3_run(0, n_updates=1)
        a0 = TD3Adapter()
        hp = dict(buffer_size=256, batch_size=32, hidden=(16, 16), policy_delay=2)
        a0.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        init = a0.init(jax.random.PRNGKey(0), Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
        self.assertGreater(maxdiff(s1.q1, init.q1), 0.0)

    def test_eval_det_equals_eval_mean(self):
        a, st, _ = td3_run(0, n_updates=1)
        o = jnp.ones((4, OBS_DIM), jnp.float32) * 0.2
        k = jax.random.PRNGKey(3)
        self.assertEqual(float(jnp.max(jnp.abs(a.act(st, o, k, MODE_EVAL_DET, {})
                                               - a.act(st, o, k, MODE_EVAL_MEAN, {})))), 0.0)

    def test_traced_axis_is_declared(self):
        a = TD3Adapter()
        a.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), {})
        self.assertEqual(a.hp_schema()["policy_noise"], TRACED)
        self.assertEqual(a.hp_schema()["policy_delay"], STATIC)

    def test_warmup_is_uniform_not_the_policy(self):
        """The OPPOSITE of PPO's convention, and deliberately so: TD3 is off-policy, so
        uniform warmup data is valid.  Asserted rather than assumed."""
        a, st, _ = td3_run(0, n_updates=1)
        o = jnp.zeros((64, OBS_DIM), jnp.float32)
        k = jax.random.PRNGKey(9)
        w = a.act(st, o, k, MODE_WARMUP, {})
        d = a.act(st, o, k, MODE_EVAL_DET, {})
        self.assertGreater(float(jnp.max(jnp.abs(w - d))), 0.0)


class TestDQN(unittest.TestCase):

    def test_same_seed_twice_is_bit_identical(self):
        _, a, _ = dqn_run(0)
        _, b, _ = dqn_run(0)
        self.assertEqual(maxdiff(a, b), 0.0)

    def test_different_seed_differs(self):
        _, a, _ = dqn_run(0)
        _, b, _ = dqn_run(1)
        self.assertGreater(maxdiff(a, b), 0.0)

    def test_target_refresh_fires_on_schedule(self):
        """target_every=2: the target must equal the ONLINE net after update 2 and differ
        from it after an odd update."""
        _, s1, _ = dqn_run(0, n_updates=1)
        _, s2, _ = dqn_run(0, n_updates=2)
        self.assertGreater(maxdiff(s1.t_q, s1.q), 0.0,
                           "target already equals online after 1 update; refresh is firing "
                           "every time and target_every is a no-op")
        self.assertEqual(maxdiff(s2.t_q, s2.q), 0.0,
                         "target did not refresh on the scheduled update")

    def test_actions_are_integer_indices_in_range(self):
        a, st, _ = dqn_run(0, n_updates=1)
        o = jax.random.uniform(jax.random.PRNGKey(5), (32, OBS_DIM), jnp.float32, -1, 1)
        act = a.act(st, o, jax.random.PRNGKey(6), MODE_EXPLORE, {"epsilon": jnp.float32(0.5)})
        self.assertEqual(act.dtype, jnp.int32)
        self.assertEqual(act.shape, (32,))
        self.assertTrue(bool(jnp.all((act >= 0) & (act < N_ACT))))

    def test_epsilon_is_a_live_traced_axis(self):
        """eps=0 must be pure greedy and eps=1 must be pure random; if the two agree the
        axis is dead."""
        a, st, _ = dqn_run(0, n_updates=1)
        o = jax.random.uniform(jax.random.PRNGKey(5), (256, OBS_DIM), jnp.float32, -1, 1)
        k = jax.random.PRNGKey(7)
        greedy = a.act(st, o, k, MODE_EVAL_DET, {})
        e0 = a.act(st, o, k, MODE_EXPLORE, {"epsilon": jnp.float32(0.0)})
        e1 = a.act(st, o, k, MODE_EXPLORE, {"epsilon": jnp.float32(1.0)})
        self.assertTrue(bool(jnp.all(e0 == greedy)), "epsilon=0 was not greedy")
        self.assertGreater(float(jnp.mean((e1 != greedy).astype(jnp.float32))), 0.0,
                           "epsilon=1 still returned the greedy action; the axis is dead")

    def test_action_encoding_is_declared(self):
        """A7: the discrete encoding is a convention this family DECLARES, because the
        contract's Spec cannot express it."""
        self.assertEqual(DQNAdapter.action_encoding, "index")

    def test_pool_action_column_is_integer(self):
        a = DQNAdapter()
        hp = dict(n_actions=N_ACT, buffer_size=64, batch_size=8, hidden=(8, 8))
        a.build(Spec((OBS_DIM,)), Spec((1,), dtype="int32"), hp)
        p = a.make_pool(Spec((OBS_DIM,)), Spec((1,), dtype="int32"), hp, 1)
        self.assertEqual(p.action.dtype, jnp.int32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
