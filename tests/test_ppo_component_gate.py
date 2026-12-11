"""PPO COMPONENT GATE -- the analytic self-proof half of a NATIVE family's acceptance.

WHY THIS FILE EXISTS.  The contract's gate (i) is "same seed, single lane, ULP-identical to
an independent REFERENCE implementation".  `sac` has such a reference (the private
bench_algos tree).  `ppo` was written here, from Schulman et al., and has none -- so gate (i)
is not unrun for it, it is UNDEFINED, and no amount of machine time defines it.

The driver ruled on 2026-08-12 that this is NOT waived.  It is replaced, for natively
written families, by a set of equal strength: a literature-anchored convergence gate
(GATE_ANCHOR) plus this one (GATE_COMPONENT).  Where a ported family is checked against
somebody else's numbers, a native family is checked against the CLOSED-FORM LIMITS its own
equations must satisfy.  A theorem is not a weaker oracle than a reference implementation;
it is a different one, and it has the advantage of not being able to drift.

2026-10-05: no longer a gate.  The gates were redefined to the narrowed outward promise
(vmaxrl/shipped.py, CONTRACT.md section 9.0): a native family now owes I (isolation), S-b
(traced against constant at the first update) and III (statistical consistency with running
alone), and nothing replaces gate (i).  These tests stay as evidence about ppo's mathematics,
with the same standing and the same falsifiers.

WHAT MAKES A PROPERTY ELIGIBLE.  Each test below asserts something that is TRUE BY
DERIVATION about the component, not something observed to hold.  "The advantages look
reasonable" is not eligible.  "GAE at lambda=0 IS the TD(0) residual" is, because it follows
from the recursion by setting one symbol to zero.

WHY EACH COMPONENT WAS CHOSEN.  Each is a place where PPO can be subtly wrong while still
training and still looking healthy -- a GAE whose done-mask is missing from the recursive
term, a surrogate taking max instead of min, a normalisation dividing by variance instead of
standard deviation.  None of those is caught by a convergence smoke; every one is caught by
an identity.  That gap is exactly why the smoke does not, and may not, substitute for this.

EMPTY CHECKLIST IS FAIL, AND SO IS AN UNFALSIFIABLE ONE.  Every property here carries a
fault injection in TestComponentGateFalsifier proving that THAT NAMED property flips when
the component is broken in the specific way the property exists to catch.  A component test
that cannot fail is a vacuous pass -- the same species this tree already convicted as
"0/0 checks is a FAIL, not an empty pass".  Run via tests/run_tests.py.

ZERO TIMING.  Pure arithmetic on tiny arrays; load-immune, parallel-safe.
"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl.algos_ppo import _clip_surrogate, _gae, _normalize_adv


def _f32(x):
    return jnp.asarray(x, jnp.float32)


# A fixed, hand-checkable episode.  Deliberately tiny and deliberately NOT round numbers,
# so an implementation that happens to be right only on symmetric input is still caught.
T, E = 4, 2
REW = _f32([[1.0, -2.0], [0.5, 3.0], [-1.5, 0.25], [2.0, -0.75]])
V_OLD = _f32([[0.25, 1.0], [-0.5, 0.75], [1.25, -0.25], [0.0, 2.0]])
V_LAST = _f32([0.5, -1.0])
NO_DONE = jnp.zeros((T, E), jnp.float32)
GAMMA, LAM = jnp.float32(0.9), jnp.float32(0.95)


# ======================================================================================
class TestGaeRecursion(unittest.TestCase):
    """GAE(lambda): A_t = delta_t + gamma*lambda*(1-d_t)*A_{t+1},
                    delta_t = r_t + gamma*V(s_{t+1})*(1-d_t) - V(s_t)."""

    def test_lambda_zero_is_exactly_the_td_residual(self):
        """lambda = 0 kills the recursive term, leaving A_t == delta_t.

        EXACT, not approximate: the dropped term is `gamma * 0.0 * nonterm * adv_next`,
        which is exactly +0.0 for finite inputs, and `delta + 0.0 == delta` in IEEE754."""
        adv = _gae(REW, NO_DONE, V_OLD, V_LAST, GAMMA, jnp.float32(0.0))
        v_next = jnp.concatenate([V_OLD[1:], V_LAST[None, :]], axis=0)
        delta = REW + GAMMA * v_next - V_OLD
        d = float(jnp.max(jnp.abs(adv - delta)))
        self.assertEqual(d, 0.0, "GAE at lambda=0 is not the TD residual: maxdiff=%.3e" % d)

    def test_a_done_flag_truncates_the_recursion_exactly(self):
        """d_t = 1 zeroes BOTH the bootstrap and the recursive term, so A_t == r_t - V(s_t)
        regardless of everything after t.  This is the property that a missing done-mask
        breaks, and it is exact for the same IEEE754 reason as above."""
        done = jnp.zeros((T, E), jnp.float32).at[1, :].set(1.0)
        adv = _gae(REW, done, V_OLD, V_LAST, GAMMA, LAM)
        expect_row1 = REW[1] - V_OLD[1]
        d = float(jnp.max(jnp.abs(adv[1] - expect_row1)))
        self.assertEqual(d, 0.0, "done did not truncate GAE exactly: maxdiff=%.3e" % d)

    def test_a_done_flag_makes_the_future_irrelevant(self):
        """The other half of truncation, and the one a done-mask bug actually survives:
        changing rewards STRICTLY AFTER the terminal step must not move A at that step."""
        done = jnp.zeros((T, E), jnp.float32).at[1, :].set(1.0)
        a = _gae(REW, done, V_OLD, V_LAST, GAMMA, LAM)
        rew2 = REW.at[2:].add(100.0)                      # perturb only the future
        b = _gae(rew2, done, V_OLD, V_LAST, GAMMA, LAM)
        d = float(jnp.max(jnp.abs(a[1] - b[1])))
        self.assertEqual(d, 0.0, "post-terminal reward leaked across done: %.3e" % d)

    def test_lambda_one_is_discounted_return_to_go_minus_baseline(self):
        """lambda = 1 telescopes to Monte-Carlo minus the baseline:

            A_t = sum_{k>=t} gamma^(k-t) r_k  +  gamma^(T-t) V_last  -  V(s_t)

        A TOLERANCE IS USED HERE AND THE REASON IS STATED: the identity is exact in the
        reals, but the scan accumulates in a different ORDER than the closed form, so
        float32 reassociation makes exact equality a claim about summation order rather
        than about the recursion.  1e-5 is ~40 ULP at this magnitude; a real recursion bug
        moves these numbers by whole units, not by ULPs."""
        adv = _gae(REW, NO_DONE, V_OLD, V_LAST, GAMMA, jnp.float32(1.0))
        g = float(GAMMA)
        rew = np.asarray(REW, np.float64)
        expect = np.zeros((T, E), np.float64)
        for t in range(T):
            acc = np.zeros((E,), np.float64)
            for k in range(t, T):
                acc += (g ** (k - t)) * rew[k]
            acc += (g ** (T - t)) * np.asarray(V_LAST, np.float64)
            expect[t] = acc - np.asarray(V_OLD, np.float64)[t]
        d = float(np.max(np.abs(np.asarray(adv, np.float64) - expect)))
        self.assertLess(d, 1e-5, "GAE at lambda=1 is not return-to-go minus V: %.3e" % d)

    def test_gae_is_not_trivially_constant(self):
        """Liveness guard for this whole class.  Every test above is an equality, and a
        component returning a constant (or zeros) could satisfy some of them vacuously.
        Require the output to actually depend on the rewards."""
        a = _gae(REW, NO_DONE, V_OLD, V_LAST, GAMMA, LAM)
        b = _gae(REW * 2.0, NO_DONE, V_OLD, V_LAST, GAMMA, LAM)
        self.assertGreater(float(jnp.max(jnp.abs(a - b))), 1e-3,
                           "GAE output does not respond to its rewards")


# ======================================================================================
class TestClipSurrogate(unittest.TestCase):
    """The clipped surrogate: -mean(min(r*A, clip(r, 1-e, 1+e)*A))."""

    def setUp(self):
        self.ratio = _f32([0.5, 0.9, 1.0, 1.1, 1.9])
        self.adv = _f32([1.0, -2.0, 0.5, 3.0, -1.0])       # both signs, on purpose
        self.clip = jnp.float32(0.2)

    def test_pessimism_the_surrogate_never_exceeds_the_unclipped_objective(self):
        """min(r*A, clip(r)*A) <= r*A elementwise, hence the LOSS is an upper bound on the
        unclipped loss.  Holds for either sign of A -- this is the whole purpose of the
        clip, and `max` instead of `min` inverts it."""
        loss = float(_clip_surrogate(self.ratio, self.adv, self.clip))
        unclipped_loss = float(-jnp.mean(self.ratio * self.adv))
        self.assertGreaterEqual(
            loss, unclipped_loss - 1e-7,
            "clipped loss %.6f is below the unclipped %.6f: the bound is inverted"
            % (loss, unclipped_loss))

    def test_inside_the_trust_region_the_clip_is_exactly_inert(self):
        """If |r - 1| <= clip for every element then clip(r) == r and the surrogate equals
        the unclipped objective EXACTLY -- no tolerance, because no arithmetic differs."""
        ratio = _f32([0.85, 0.95, 1.0, 1.05, 1.15])        # all within +-0.2
        got = float(_clip_surrogate(ratio, self.adv, self.clip))
        want = float(-jnp.mean(ratio * self.adv))
        self.assertEqual(got, want,
                         "clip fired inside the trust region: %.9f vs %.9f" % (got, want))

    def test_at_theta_old_the_ratio_is_one_and_the_clip_is_inert(self):
        """The special case the optimiser actually starts every epoch from: at
        theta == theta_old the ratio is exactly 1, which is the centre of the trust
        region, so the surrogate reduces to plain -mean(A)."""
        ones = jnp.ones_like(self.adv)
        got = float(_clip_surrogate(ones, self.adv, self.clip))
        want = float(-jnp.mean(self.adv))
        self.assertEqual(got, want, "ratio==1 did not reduce to -mean(A)")

    def test_a_wider_clip_is_never_more_pessimistic(self):
        """Monotonicity in the clip width: widening the trust region can only move the
        surrogate toward the unclipped objective, never away from it."""
        narrow = float(_clip_surrogate(self.ratio, self.adv, jnp.float32(0.05)))
        wide = float(_clip_surrogate(self.ratio, self.adv, jnp.float32(0.5)))
        self.assertGreaterEqual(narrow, wide - 1e-7,
                                "widening the clip increased the loss: %.6f -> %.6f"
                                % (narrow, wide))


# ======================================================================================
class TestAdvantageNormalisation(unittest.TestCase):
    """(a - mean(a)) / (std(a) + 1e-8)."""

    def test_positive_affine_invariance(self):
        """normalise(c*a + b) == normalise(a) for c > 0.  Tolerance stated: the epsilon in
        the denominator makes this exact only in the limit, and rescaling changes the
        rounding, so this is a 1e-5 claim about the identity, not about the bits."""
        a = _f32([1.0, -2.0, 3.5, 0.25, -0.5])
        base = _normalize_adv(a)
        for c, b in ((3.0, 0.0), (0.5, 10.0), (7.25, -4.0)):
            got = _normalize_adv(a * c + b)
            d = float(jnp.max(jnp.abs(got - base)))
            self.assertLess(d, 1e-5,
                            "normalisation is not affine-invariant at c=%g b=%g: %.3e"
                            % (c, b, d))

    def test_a_constant_input_normalises_to_exactly_zero(self):
        """The degenerate case the 1e-8 exists for.  a - mean(a) is exactly 0, and
        0 / (0 + 1e-8) is exactly 0 -- whereas a bare `/ std(a)` would produce nan here.
        EXACT zero, so a change that reintroduces the nan is caught immediately."""
        got = _normalize_adv(jnp.full((6,), 2.5, jnp.float32))
        self.assertEqual(float(jnp.max(jnp.abs(got))), 0.0,
                         "constant advantages did not normalise to exact zero")
        self.assertFalse(bool(jnp.any(jnp.isnan(got))), "normalisation produced nan")

    def test_output_is_centred_and_unit_scale(self):
        """The property the component is named for.  Tolerance is the 1e-8 floor's
        footprint, stated rather than tuned."""
        a = _f32([1.0, -2.0, 3.5, 0.25, -0.5, 8.0])
        got = _normalize_adv(a)
        self.assertLess(abs(float(jnp.mean(got))), 1e-6, "not centred")
        self.assertLess(abs(float(jnp.std(got)) - 1.0), 1e-5, "not unit scale")


# ======================================================================================
# FAULT INJECTION.  Each case breaks ONE component in the specific way the corresponding
# property exists to catch, and asserts THAT property flips.  The assertion is never
# "something went red" -- this tree already convicted that shape (a falsifier whose
# baseline is already failing proves nothing).
def _gae_no_done_in_recursive_term(rew, done, v_old, v_last, gamma, lam):
    """FAULT: the done mask is applied to the bootstrap but forgotten in the recursive
    term.  Trains fine, looks fine, leaks value across episode boundaries."""
    def step(carry, xs):
        adv_next, v_next = carry
        r_t, d_t, v_t = xs
        nonterm = 1.0 - d_t
        delta = r_t + gamma * v_next * nonterm - v_t
        adv = delta + gamma * lam * adv_next          # <-- nonterm dropped
        return (adv, v_t), adv
    (_, _), adv = jax.lax.scan(
        step, (jnp.zeros_like(v_last), v_last), (rew, done, v_old), reverse=True)
    return adv


def _gae_lambda_not_applied(rew, done, v_old, v_last, gamma, lam):
    """FAULT: lambda is dropped from the decay, so every lambda behaves like lambda=1."""
    def step(carry, xs):
        adv_next, v_next = carry
        r_t, d_t, v_t = xs
        nonterm = 1.0 - d_t
        delta = r_t + gamma * v_next * nonterm - v_t
        adv = delta + gamma * nonterm * adv_next      # <-- lam dropped
        return (adv, v_t), adv
    (_, _), adv = jax.lax.scan(
        step, (jnp.zeros_like(v_last), v_last), (rew, done, v_old), reverse=True)
    return adv


def _clip_surrogate_max(ratio, adv_norm, clip):
    """FAULT: max instead of min -- the optimistic bound, i.e. no trust region at all."""
    unclipped = ratio * adv_norm
    clipped = jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv_norm
    return -jnp.mean(jnp.maximum(unclipped, clipped))


def _normalize_by_variance(a):
    """FAULT: divide by variance instead of standard deviation.  Still centres, still
    looks like a normalisation, and is not scale-invariant."""
    return (a - jnp.mean(a)) / (jnp.var(a) + 1e-8)


class TestComponentGateFalsifier(unittest.TestCase):
    """Can each property above actually fail?  If not, it is not evidence."""

    def test_fault_missing_done_mask_breaks_truncation(self):
        done = jnp.zeros((T, E), jnp.float32).at[1, :].set(1.0)
        a = _gae_no_done_in_recursive_term(REW, done, V_OLD, V_LAST, GAMMA, LAM)
        b = _gae_no_done_in_recursive_term(REW.at[2:].add(100.0), done, V_OLD, V_LAST,
                                           GAMMA, LAM)
        leak = float(jnp.max(jnp.abs(a[1] - b[1])))
        self.assertGreater(leak, 1.0,
                           "the missing-done fault did NOT leak: %.3e -- the truncation "
                           "property would not have caught it" % leak)

    def test_fault_missing_lambda_breaks_the_lambda_zero_identity(self):
        adv = _gae_lambda_not_applied(REW, NO_DONE, V_OLD, V_LAST, GAMMA, jnp.float32(0.0))
        v_next = jnp.concatenate([V_OLD[1:], V_LAST[None, :]], axis=0)
        delta = REW + GAMMA * v_next - V_OLD
        d = float(jnp.max(jnp.abs(adv - delta)))
        self.assertGreater(d, 1e-3,
                           "the dropped-lambda fault still satisfied the lambda=0 "
                           "identity: %.3e" % d)

    def test_fault_max_instead_of_min_breaks_pessimism(self):
        ratio = _f32([0.5, 0.9, 1.0, 1.1, 1.9])
        adv = _f32([1.0, -2.0, 0.5, 3.0, -1.0])
        loss = float(_clip_surrogate_max(ratio, adv, jnp.float32(0.2)))
        unclipped_loss = float(-jnp.mean(ratio * adv))
        self.assertLess(loss, unclipped_loss - 1e-7,
                        "the max-instead-of-min fault did not violate the pessimism "
                        "bound (%.6f vs %.6f), so that test proves nothing"
                        % (loss, unclipped_loss))

    def test_fault_variance_denominator_breaks_affine_invariance(self):
        a = _f32([1.0, -2.0, 3.5, 0.25, -0.5])
        base = _normalize_by_variance(a)
        got = _normalize_by_variance(a * 3.0)
        d = float(jnp.max(jnp.abs(got - base)))
        self.assertGreater(d, 1e-3,
                           "the variance-denominator fault stayed affine-invariant "
                           "(%.3e), so that test proves nothing" % d)

    def test_the_component_gate_is_wired_to_the_shipped_code(self):
        """Guard against the worst failure mode of a component gate: testing a private
        copy while the product uses a different body.  These are the SAME objects the
        adapter's update() calls -- assert that by identity, not by hope."""
        import vmaxrl.algos_ppo as m
        self.assertIs(_gae, m._gae)
        self.assertIs(_clip_surrogate, m._clip_surrogate)
        self.assertIs(_normalize_adv, m._normalize_adv)
        src = __import__("inspect").getsource(m.PPOAdapter.update)
        for name in ("_gae(", "_normalize_adv(", "_clip_surrogate("):
            self.assertIn(name, src,
                          "update() no longer calls %s -- the component gate would be "
                          "testing dead code" % name)


if __name__ == "__main__":
    unittest.main()
