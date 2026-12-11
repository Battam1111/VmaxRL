"""TD3 CONVERGENCE GATE -- the two-layer replacement pre-registered as PREREG_TD3SMOKE (an
internal protocol record; its readings are restated here with their caliber), implemented.

WHAT IT REPLACES.  `test_td3_actor_improves_on_the_analytic_bandit` asked whether one
hard-coded seed's mean return improved after 200 updates.  Measured at 32 seeds that
criterion is 16/32 -- a coin flip to four digits, i.e. ZERO discriminating power.  The
deeper cause, which changes the repair, is that 200 updates is BEFORE this family has
learned anything: at 3000 updates TD3 reaches the analytic optimum.  So the old test was
measuring initialisation noise, and adding seeds alone would have produced a confidently
powered measurement of nothing.

THE TWO LAYERS, AND WHY THE SPLIT.

  FAST (every CI run) -- deterministic mechanism identities, decidable without seeds.
      F1  the target network tracks by exactly (1 - tau)
      F2  Q does not diverge on a bandit whose Bellman target collapses to r
      F3  gradients are non-zero where they must be and exactly zero where they must not
  SLOW (tier upgrades only) -- median over k seeds at budget 3000 against a DERIVED
      threshold.  Minutes x k, so it is deliberately NOT in the CI path: a gate too slow to
      run is a gate that gets disabled, and disabling it would be invisible.

Welding the two questions into one test is exactly how the retiring smoke ended up being
neither: too slow and noisy for a mechanism check, too short and single-seeded for a
convergence check.

THE THRESHOLD IS DERIVED, NOT CHOSEN.  It is the TRIVIAL CONSTANT POLICY's return,
`-ACT_DIM * Var(c) = -ACT_DIM/3`, computed from the environment's own constants at test
time.  That value is the EXACT MIDPOINT between the uniform-random policy (`-2*ACT_DIM/3`)
and the optimum (`0`), and that is a theorem (`Var(a) = Var(c) = 1/3`), not a taste.  Plain
reading: the learned policy must beat the policy that ignores the observation and outputs
zero.  This gate CANNOT promote a family above SELF_CONSISTENCY -- it repairs the smoke that
tier already requires and claims nothing else.

⚑ TWO PRE-REGISTRATION CORRECTIONS, MEASURED BEFORE ANY TOLERANCE HERE WAS WRITTEN DOWN.
The tree's rule is that a pre-registered anchor is re-run as a unit test before it is used.
Doing that caught two things in the prereg's own section 1, both recorded rather than
smoothed (internal record; the readings are quoted with their caliber below):

  1. "all three anchors agree with their closed form to 5e-4" is FALSE for the uniform-random
     anchor, which deviates by 9.28e-4.
  2. "5e-4 ... is the probe's own sampling error at 512 points" is FALSE by about 96x: the
     probe's actual standard errors are 1.93e-2 (trivial policy) and 4.80e-2 (random).  The
     sub-1e-3 agreement observed at probe seed 4242 was a LUCKY DRAW (0.02 SE), not a
     property of 512 points.

Neither correction moves the gate: the threshold is ANALYTIC (computed from constants, never
from the probe), and the calibration that set `k` is 20/20 above the threshold under BOTH
calibers with the worst seed clear by 0.656.  What the corrections do change is this file:
had 5e-4 been written in as the anchor tolerance, as the prereg literally states, the gate
would fail TODAY on the random anchor and would fire on any innocent probe reseed.  So the
anchor tolerance below is derived from the probe's OWN standard error instead.

ZERO TIMING, no throughput, no score.  Returns on an analytic bandit are algorithm-behaviour
readings, i.e. machine-internal properties.  No number produced here is quoted as a result.
"""
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl.algos_ppo import _mlp
from vmaxrl.algos_td3 import _q
from vmaxrl.api import MODE_EVAL_DET, MODE_EXPLORE, Spec

# Both invocation styles must work -- the same reason, and the same idiom, as the sibling
# bit-level suite: tests/run_tests.py discovers with top_level_dir=tests, while
# `python -m unittest tests.test_td3_convergence_gate` makes this a package member.
try:
    import test_td3_dqn_bitlevel as T
except ImportError:                                  # pragma: no cover
    import tests.test_td3_dqn_bitlevel as T

OBS_DIM, ACT_DIM, E = T.OBS_DIM, T.ACT_DIM, T.E

# The slow layer is opt-in.  It is NOT a hidden skip: run_tests.py prints every skip with its
# reason, and "0/0 checks" is a FAIL in this tree, so a skipped layer is visible in the
# checklist rather than absent from it.
SLOW_ENV = "VMAXRL_SLOW_GATES"
SLOW_ON = os.environ.get(SLOW_ENV, "") not in ("", "0", "no", "false")
SLOW_WHY = ("slow layer: minutes x k seeds, tier-upgrade only per the TD3 smoke pre-registration "
            "section 2 -- set %s=1 to run" % SLOW_ENV)

# ---- the pre-registered slow-layer constants, both SET by the n=20 calibration ------------
K_SEEDS = 5                 # false alarm 0.22%, power >= 97.8% distribution-free
BUDGET = 3000               # part of the CRITERION, not a parameter (section 5, Q-iii)
N_PROBE = 512
PROBE_KEY = 4242
ROLL_KEY0 = 555

# ---- fast-layer tolerances, each with its measured basis (internal probe records) ---------
# F1: the (1-tau) identity is algebraically exact but is read through the difference
# (t - p) of two nearly-equal float32 trees, so cancellation sets the floor.  MEASURED
# relative residual 1.3e-4 .. 2.3e-4 across the three target trees; the SWAPPED rule (which
# contracts by tau) sits at 9.90e-1.  1e-2 is ~43x above the observed residual and ~99x
# below the fault, i.e. it separates the two by construction rather than by luck.
F1_RTOL = 1e-2
# F2: see TestTD3FastLayerF2 -- the band is the theorem's own content and needs no slack
# constant; the FALSIFIER's budget is what had to be measured.
F2_BUDGET = 40
F2_FAULT_BUDGET = 1280


def threshold():
    """THE DERIVED THRESHOLD, computed from the environment's constants at call time.

    `c ~ U(-1,1)` per component, so `Var(c) = 1/3` and the constant-zero policy pays
    `-ACT_DIM * Var(c)`.  Never hard-coded: a hard-coded copy would silently survive a
    change to ACT_DIM or to the observation distribution, which is precisely the class of
    drift this gate exists to be immune to."""
    return -ACT_DIM / 3.0


def probe_points():
    return jax.random.uniform(jax.random.PRNGKey(PROBE_KEY), (N_PROBE, OBS_DIM),
                              jnp.float32, -1.0, 1.0)


def _flat(tree):
    return np.concatenate([np.asarray(x, np.float64).ravel()
                           for x in jax.tree.leaves(tree)])


def _adapter_and_state(seed=0, **over):
    a = T._td3_adapter(**over)
    os_, as_ = Spec((OBS_DIM,)), Spec((ACT_DIM,))
    st = a.init(jax.random.PRNGKey(seed), os_, as_, a._hp)
    pool = jax.tree.map(lambda x: x[0], a.make_pool(os_, as_, a._hp, 1))
    return a, st, pool


HPT = {"policy_noise": jnp.float32(0.2), "explore_noise": jnp.float32(0.3)}


def _drive(a, st, pool, rng, n_updates, done_value, upd=None):
    """n updates of the shipped adapter on the analytic bandit.

    `done_value` is a DATA-level knob, not a code edit: with done=1 the Bellman target
    collapses to the immediate reward (the bandit), with done=0 the same shipped code
    bootstraps on a self-loop.  That is what makes F2's fault injection possible without
    touching the module under test."""
    upd = upd or jax.jit(a.update)
    for _ in range(n_updates):
        for _ in range(4):
            rng, ko, ka = jax.random.split(rng, 3)
            o = jax.random.uniform(ko, (E, OBS_DIM), jnp.float32, -1.0, 1.0)
            act = a.act(st, o, ka, MODE_EXPLORE, HPT)
            r = -jnp.sum((act - o[:, :ACT_DIM]) ** 2, axis=-1)
            pool = a.pool_insert(pool, o, act, r, o,
                                 jnp.full((E,), done_value, jnp.float32))
        st, _ = upd(st, pool, HPT)
    return st, pool, rng


def _q_and_reward_extremes(st, pool):
    n = max(int(np.asarray(pool.size).max()), 1)
    o, act, r = pool.obs[:n], pool.action[:n], pool.reward[:n]
    q1 = np.asarray(_q(st.q1, o, act), np.float64)
    q2 = np.asarray(_q(st.q2, o, act), np.float64)
    return (float(max(np.abs(q1).max(), np.abs(q2).max())),
            float(np.abs(np.asarray(r, np.float64)).max()),
            bool(np.isfinite(q1).all() and np.isfinite(q2).all()))


# ======================================================================================
class TestSlowLayerAnchors(unittest.TestCase):
    """THE INSTRUMENT, CALIBRATED BEFORE IT IS USED.

    The threshold is one of three closed-form anchors on this bandit.  Checking all three
    against their derivations is what makes the threshold a derivation rather than a number
    someone liked -- and it is the unit test the tree required after a near-miss in which a
    pre-registered spread definition was quietly swapped for a different one."""

    def setUp(self):
        self.o = probe_points()
        self.c = self.o[:, :ACT_DIM]

    def _per_point(self, act):
        return np.asarray(-jnp.sum((act - self.c) ** 2, axis=-1), np.float64)

    def _anchor(self, act):
        x = self._per_point(act)
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))

    def test_the_optimal_policy_scores_exactly_zero(self):
        """a = c makes every squared error identically zero, so this anchor carries NO
        sampling error at all and the assertion is exact rather than statistical."""
        mean, se = self._anchor(self.c)
        self.assertEqual(mean, 0.0, "optimal anchor is not exactly 0: %r" % mean)
        self.assertEqual(se, 0.0)

    def test_the_trivial_policy_is_minus_act_dim_over_three(self):
        mean, se = self._anchor(jnp.zeros_like(self.c))
        self.assertAlmostEqual(threshold(), -ACT_DIM / 3.0, places=12)
        self.assertLess(abs(mean - threshold()), 4.0 * se,
                        "trivial-policy anchor %.6f is more than 4 probe SE (%.3e) from "
                        "its closed form %.6f" % (mean, se, threshold()))

    def test_the_random_policy_is_twice_the_trivial_policy(self):
        """Var(a) = Var(c) = 1/3, so the random policy pays 2/3 per dimension and the
        constant-zero policy pays 1/3.  THIS is why the threshold sits exactly midway
        between random and optimal, and why 'midway' has a meaning instead of being a
        split-the-difference choice."""
        ru = jax.random.uniform(jax.random.PRNGKey(99), self.c.shape, jnp.float32, -1.0, 1.0)
        mean, se = self._anchor(ru)
        analytic = -2.0 * ACT_DIM / 3.0
        self.assertLess(abs(mean - analytic), 4.0 * se,
                        "random-policy anchor %.6f is more than 4 probe SE (%.3e) from its "
                        "closed form %.6f" % (mean, se, analytic))
        self.assertAlmostEqual(analytic, 2.0 * threshold(), places=12,
                               msg="the midpoint theorem no longer holds")

    def test_the_anchor_tolerance_is_not_the_pregistered_5e_4(self):
        """⚑ A CORRECTION, PINNED SO IT CANNOT SILENTLY REVERT.  The prereg calls 5e-4 'the
        probe's own sampling error at 512 points'.  It is not: the real SE is ~2e-2 to
        ~5e-2.  This test asserts the FACT that makes the prereg's sentence wrong, so that
        anyone re-tightening the tolerance to 5e-4 is told why it was not."""
        _, se_trivial = self._anchor(jnp.zeros_like(self.c))
        ru = jax.random.uniform(jax.random.PRNGKey(99), self.c.shape, jnp.float32, -1.0, 1.0)
        _, se_random = self._anchor(ru)
        self.assertGreater(se_trivial, 5e-3,
                           "probe SE for the trivial anchor came out %.3e; if this is now "
                           "genuinely 5e-4 the prereg's claim would be right and this "
                           "correction needs revisiting" % se_trivial)
        self.assertGreater(se_random, se_trivial,
                           "the random policy must be the noisier anchor (it adds Var(a))")


# ======================================================================================
class TestTD3FastLayerF1(unittest.TestCase):
    """F1 -- THE TARGET NETWORK TRACKS BY EXACTLY (1 - tau).

    The shipped Polyak step is `target' = tau*p + (1-tau)*target` (algos_td3.py, inside
    do_actor), and it is applied to the NEW online parameters in the same call.  So, with
    p_new the online tree that call produced,

        target' - p_new = tau*p_new + (1-tau)*target - p_new = (1-tau) * (target - p_new)

    EXACTLY, as algebra, with nothing held fixed and nothing re-implemented.  The quantity
    asserted is therefore a ratio between two states the shipped update actually produced.
    The swapped form `tau*target + (1-tau)*p` -- the single most plausible way to write this
    line wrong -- contracts by `tau` instead, which is what the falsifier below pins."""

    @classmethod
    def setUpClass(cls):
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        cls.tau = float(a._hp["tau"])
        delay = int(a._hp["policy_delay"])
        rng = jax.random.PRNGKey(ROLL_KEY0)
        # stop one update short of the actor beat, then take exactly that beat: the Polyak
        # step lives inside do_actor, so this isolates one refresh.
        s1, pool, rng = _drive(a, st, pool, rng, delay - 1, 1.0)
        s2, pool, rng = _drive(a, s1, pool, rng, 1, 1.0)
        cls.pairs = (("t_actor", s1.t_actor, s2.t_actor, s2.actor),
                     ("t_q1", s1.t_q1, s2.t_q1, s2.q1),
                     ("t_q2", s1.t_q2, s2.t_q2, s2.q2))

    def test_the_tracking_error_contracts_by_exactly_one_minus_tau(self):
        for label, old_t, new_t, new_p in self.pairs:
            e_old = _flat(old_t) - _flat(new_p)
            e_new = _flat(new_t) - _flat(new_p)
            scale = np.max(np.abs(e_old))
            self.assertGreater(scale, 0.0,
                               "%s: the tracking error is identically zero, so this test "
                               "would pass vacuously" % label)
            resid = np.max(np.abs(e_new - (1.0 - self.tau) * e_old)) / scale
            self.assertLess(resid, F1_RTOL,
                            "%s: relative residual against the (1-tau) identity is %.3e"
                            % (label, resid))

    def test_the_tracking_is_a_contraction_not_merely_a_change(self):
        """`ratio < 1` is a separate claim from `ratio == 1-tau` and is the one that would
        catch a sign error or a tau read as (1-tau) at the call site."""
        for label, old_t, new_t, new_p in self.pairs:
            e_old = _flat(old_t) - _flat(new_p)
            e_new = _flat(new_t) - _flat(new_p)
            ratio = float(np.linalg.norm(e_new) / np.linalg.norm(e_old))
            self.assertLess(ratio, 1.0, "%s: target is not contracting (%.6f)"
                            % (label, ratio))
            self.assertLess(abs(ratio - (1.0 - self.tau)), F1_RTOL,
                            "%s: contraction ratio %.6f is not 1-tau=%.6f"
                            % (label, ratio, 1.0 - self.tau))


class TestTD3FastLayerF2(unittest.TestCase):
    """F2 -- Q DOES NOT DIVERGE.

    On this bandit `done = 1` every step, so the Bellman target
    `y = r + gamma*(1-d)*min(tq1,tq2)` collapses to the immediate reward `r`.  The critic is
    therefore regressing on `r` alone and `|Q|` must stay inside the observed reward range;
    it cannot bootstrap itself upward, because there is no bootstrap term left.  The band is
    the theorem's own content, so no slack constant has to be chosen.

    ⚑ ITS FALSIFIER IS NOT CHEAP, AND THAT IS A FINDING ABOUT THE PRE-REGISTRATION, NOT A
    WAIVER.  The pre-registered fault ("disable the done mask; |Q| then grows without bound")
    does fire -- but MEASURED, it first leaves the band at 1280 updates, and does not fire at
    all at 40/80/160/320/640.  TD3's own twin-critic minimum and its slow target (tau=0.005)
    damp the divergence the fault is supposed to produce.  So F2 cannot be both falsifiable
    and a "handful of updates" as the prereg's own layer table specifies.  The assertion is
    kept here where it is cheap and true; the FALSIFIER is carried in the slow layer at the
    budget that was measured to fire it.  Both facts are reported rather than reconciled by
    quietly loosening one of them."""

    def test_q_stays_inside_the_reward_band_when_the_target_collapses_to_r(self):
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        st, pool, _ = _drive(a, st, pool, jax.random.PRNGKey(ROLL_KEY0), F2_BUDGET, 1.0)
        max_q, max_r, finite = _q_and_reward_extremes(st, pool)
        self.assertTrue(finite, "critic produced a non-finite value")
        self.assertLessEqual(max_q, max_r,
                             "|Q|max=%.4f exceeded max|r|=%.4f although done=1 leaves no "
                             "bootstrap term in the target" % (max_q, max_r))


class TestTD3FastLayerF3(unittest.TestCase):
    """F3 -- GRADIENTS ARE NON-ZERO WHERE THEY MUST BE AND ZERO WHERE THEY MUST NOT.

    The critic takes a gradient on every update; the actor takes one ONLY on its own beat
    (`policy_delay`).  This is the 'silent no-op' class the SKELETON tier exists to pin: a
    delayed update that is baked into the compiled graph as always-or-never still trains,
    still looks healthy, and is wrong."""

    def test_the_actor_gradient_is_non_zero_on_its_own_beat(self):
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        delay = int(a._hp["policy_delay"])
        st, pool, _ = _drive(a, st, pool, jax.random.PRNGKey(ROLL_KEY0), delay, 1.0)
        lim = float(a._hp["act_limit"])
        obs = pool.obs[:64]

        def actor_loss(pa):
            return -jnp.mean(_q(st.q1, obs, jnp.tanh(_mlp(pa, obs)) * lim))

        g = _flat(jax.grad(actor_loss)(st.actor))
        self.assertGreater(float(np.abs(g).max()), 0.0,
                           "the actor loss has an identically zero gradient, so the actor "
                           "could never move and the delay test would pass vacuously")

    def test_the_critics_move_on_every_update_and_the_actor_only_on_its_beat(self):
        a0, init, _ = _adapter_and_state(hidden=(16, 16))
        delay = int(a0._hp["policy_delay"])
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        s1, pool, rng = _drive(a, st, pool, jax.random.PRNGKey(ROLL_KEY0), delay - 1, 1.0)
        s2, pool, rng = _drive(a, s1, pool, rng, 1, 1.0)
        self.assertGreater(float(np.abs(_flat(s1.q1) - _flat(init.q1)).max()), 0.0,
                           "critic did not move on the very first update")
        self.assertEqual(float(np.abs(_flat(s1.actor) - _flat(init.actor)).max()), 0.0,
                         "actor moved on an off beat despite policy_delay=%d" % delay)
        self.assertGreater(float(np.abs(_flat(s2.actor) - _flat(init.actor)).max()), 0.0,
                           "actor never moved on its own beat; the delay skips forever")


# ======================================================================================
# FAULT INJECTION.  Each case breaks ONE mechanism in the specific way the corresponding
# property exists to catch, and asserts THAT NAMED property flips.  The assertion is never
# "something went red": this tree has already convicted that shape, because a falsifier
# whose baseline is failing anyway proves nothing.
def _polyak_swapped(p_new, t_old, tau):
    """FAULT: the operands are swapped -- `tau*target + (1-tau)*p` instead of
    `tau*p + (1-tau)*target`.  Still a convex combination, still 'a soft update', still
    trains; it just tracks with the wrong time constant (by tau, i.e. 200x too fast at the
    shipped default), which no convergence smoke would ever notice."""
    return tau * t_old + (1.0 - tau) * p_new


class TestTD3FastLayerFalsifier(unittest.TestCase):
    """Can each fast-layer property above actually fail?  If not, it is not evidence."""

    def test_fault_swapped_polyak_breaks_the_one_minus_tau_identity(self):
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        tau = float(a._hp["tau"])
        delay = int(a._hp["policy_delay"])
        rng = jax.random.PRNGKey(ROLL_KEY0)
        s1, pool, rng = _drive(a, st, pool, rng, delay - 1, 1.0)
        s2, pool, rng = _drive(a, s1, pool, rng, 1, 1.0)

        # the SAME tensors the real check reads, with only the target-update rule replaced
        p_new, t_old = _flat(s2.q1), _flat(s1.t_q1)
        t_bad = _polyak_swapped(p_new, t_old, tau)
        e_old = t_old - p_new
        e_bad = t_bad - p_new
        resid = np.max(np.abs(e_bad - (1.0 - tau) * e_old)) / np.max(np.abs(e_old))
        self.assertGreater(resid, F1_RTOL,
                           "the swapped-Polyak fault still satisfied the (1-tau) identity "
                           "to %.3e, so F1 proves nothing" % resid)

    def test_fault_detached_actor_loss_gives_exactly_zero_gradient(self):
        """FAULT: the action is detached before it reaches the critic, so no gradient can
        reach the actor.  This is the silent no-op F3 exists to catch, and it reads EXACTLY
        zero rather than merely small -- which is why F3's assertion is `> 0` and not
        `> some epsilon`."""
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        st, pool, _ = _drive(a, st, pool, jax.random.PRNGKey(ROLL_KEY0),
                             int(a._hp["policy_delay"]), 1.0)
        lim = float(a._hp["act_limit"])
        obs = pool.obs[:64]

        def actor_loss_detached(pa):
            return -jnp.mean(_q(st.q1, obs,
                                jax.lax.stop_gradient(jnp.tanh(_mlp(pa, obs)) * lim)))

        g = _flat(jax.grad(actor_loss_detached)(st.actor))
        self.assertEqual(float(np.abs(g).max()), 0.0,
                         "the detached-loss fault did NOT produce an exactly zero actor "
                         "gradient (%.3e), so F3's non-zero assertion proves nothing"
                         % float(np.abs(g).max()))

    def test_the_gate_is_wired_to_the_shipped_code(self):
        """Guard against the worst failure mode of a mechanism gate: testing a private copy
        while the product runs a different body.  These are the SAME objects the adapter's
        update() calls -- asserted by identity, not by hope."""
        import vmaxrl.algos_td3 as m
        import vmaxrl.algos_ppo as p
        self.assertIs(_q, m._q)
        self.assertIs(_mlp, p._mlp)
        src = __import__("inspect").getsource(m.TD3Adapter.update)
        for frag in ("tau * x + (1.0 - tau) * y", "jax.lax.cond", "(1.0 - d)"):
            self.assertIn(frag, src,
                          "update() no longer contains %r -- the fast layer would be "
                          "pinning a mechanism the product no longer has" % frag)


# ======================================================================================
class TestTD3SlowLayer(unittest.TestCase):
    """SLOW LAYER -- median over k seeds at budget 3000 against the derived threshold.

    `k = 5` and `budget = 3000` are both SET by a pre-registered n=20 calibration, not
    probed: false alarm 0.22% under the measured null, power >= 97.8% with NO distributional
    assumption (a distribution-free bound from 20/20 successes).  For contrast, the criterion
    this replaces has a discriminating power of 0.500.

    THE BUDGET IS PART OF THE CRITERION, NOT A PARAMETER.  The returns' spread changes by two
    orders of magnitude with it (sd 0.39 at 200 updates, 0.0023 at 3000) while the threshold
    is fixed, so running this at any other budget produces a number that is not this gate's
    number.  Stated explicitly because that is exactly the mistake the retiring smoke made."""

    @staticmethod
    def run_seed(seed, n_updates=BUDGET):
        """The calibration harness, reproduced exactly: changing it would make this gate's
        readings incomparable with the calibration that set k."""
        a, st, pool = _adapter_and_state(seed, hidden=(64, 64), buffer_size=1024,
                                         batch_size=64, lr=1e-3, policy_delay=2)
        st, pool, _ = _drive(a, st, pool, jax.random.PRNGKey(ROLL_KEY0 + seed),
                             n_updates, 1.0)
        o = probe_points()
        act = a.act(st, o, jax.random.PRNGKey(PROBE_KEY), MODE_EVAL_DET, HPT)
        return float(jnp.mean(-jnp.sum((act - o[:, :ACT_DIM]) ** 2, axis=-1)))

    @unittest.skipUnless(SLOW_ON, SLOW_WHY)
    def test_median_of_k_seeds_beats_the_trivial_policy(self):
        finals = [self.run_seed(s) for s in range(K_SEEDS)]
        med = float(np.median(finals))
        thr = threshold()
        print("\n  TD3 slow layer: k=%d budget=%d median=%+.6f threshold=%+.6f seeds=%s"
              % (K_SEEDS, BUDGET, med, thr, ["%+.6f" % x for x in finals]))
        for x in finals:
            self.assertFalse(np.isnan(x), "a calibration seed diverged to nan")
        self.assertGreater(med, thr,
                           "median-of-%d final return %+.6f does not beat the trivial "
                           "constant policy %+.6f at budget %d"
                           % (K_SEEDS, med, thr, BUDGET))

    @unittest.skipUnless(SLOW_ON, SLOW_WHY)
    def test_fault_bootstrapping_without_the_done_mask_inflates_q(self):
        """F2'S FALSIFIER, carried here because it is NOT cheap (see TestTD3FastLayerF2).

        FAULT: the transitions are stored with `done = 0`, so the same shipped code
        bootstraps on a self-loop and the Bellman fixed point becomes `r/(1-gamma) = 100r`
        instead of `r`.  MEASURED: the fault first leaves the band at 1280 updates and the
        control arm never leaves it at any budget out to 2560.  This is the budget that was
        measured to fire it, and it is quoted as the criterion rather than rounded."""
        a, st, pool = _adapter_and_state(hidden=(16, 16))
        st, pool, _ = _drive(a, st, pool, jax.random.PRNGKey(ROLL_KEY0),
                             F2_FAULT_BUDGET, 0.0)
        max_q, max_r, finite = _q_and_reward_extremes(st, pool)
        print("\n  F2 falsifier at %d updates: |Q|max=%.4f max|r|=%.4f"
              % (F2_FAULT_BUDGET, max_q, max_r))
        self.assertGreater(max_q, max_r,
                           "the bootstrapping fault did NOT leave the reward band at %d "
                           "updates (|Q|max=%.4f vs max|r|=%.4f), so F2 proves nothing"
                           % (F2_FAULT_BUDGET, max_q, max_r))


if __name__ == "__main__":
    unittest.main()
