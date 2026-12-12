"""SAC's update_presampled (work order SP2's presample switch) against update(), for every
combination of make_algo's options (ruling ANSWER_2 of SP2, 2026-10-08).

Since that ruling update() and update_presampled() run one shared step body
(algos_sac._update_with_draws), so an option that changes the step reaches both.  This test
holds them to it: for each combination of make_algo's keyword options, each at its default
or at one other value (OPTION_VALUES below), N_UPDATES consecutive update() calls and the
same number of update_presampled() calls on presample(state, N_UPDATES, "chain") start from
the same state (a small replay buffer filled with random rows) and must agree bit for bit:
every leaf of the final state (dtype and shape included) and every leaf of every update's
info.  Threshold exactly 0.

Coverage is mechanical: the keyword parameters of make_algo after (algo, obs_dim, act_dim),
and the static hp names SACAdapter forwards to it (_make_algo_keys), must both equal the
keys of OPTION_VALUES.  An option added to make_algo or to the adapter without a value here
turns this test red until it is added, and then it enters every combination.

Layers: the fast layer runs the combinations with at most two options off their default
(the all-default one, each option alone, each pair) and the all-off-default one; the slow
layer (VMAXRL_SLOW_GATES=1) runs the whole product.  CPU only (bits are compared).
"""
import inspect
import itertools
import os
import unittest

import numpy as np

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

import jax
import jax.numpy as jnp

if HAVE_DEPS:
    from vmaxrl import algos, algos_sac

SLOW_ON = os.environ.get("VMAXRL_SLOW_GATES", "") not in ("", "0", "no", "false")

OBS_DIM, ACT_DIM = 5, 3
POOL_ROWS = 600          # rows filled in the replay buffer (> BATCH_SIZE, < BUFFER_SIZE)
N_UPDATES = 3

# One non-default value per option: each changes what update() computes or starts from.
OPTION_VALUES = {
    "target_ent_offset": 0.5,
    "target_entropy": -1.25,
    "compute_dtype": "float32",     # the default is "bfloat16" since work order BD1
    "init_alpha": 0.2,
    "log_std_max": 0.5,
    "freeze_alpha": True,
    "cuda_kernels": "off",          # the default "auto" keeps the jax update on CPU, as "off" does
    "actor_obs_dim": 3,             # asymmetric actor slice (< OBS_DIM=5); default is None (symmetric)
}


def _make_algo_options():
    params = list(inspect.signature(algos_sac.make_algo).parameters.values())
    assert [p.name for p in params[:3]] == ["algo", "obs_dim", "act_dim"], params[:3]
    return {p.name: p.default for p in params[3:]}


def _combos(full):
    names = sorted(OPTION_VALUES)
    out = []
    for mask in itertools.product((False, True), repeat=len(names)):
        k = sum(mask)
        if full or k <= 2 or k == len(names):
            out.append(tuple(n for n, on in zip(names, mask) if on))
    return out


def _small_pool(seed):
    """A ReplayBuffer of POOL_ROWS random rows (size == position == POOL_ROWS)."""
    r = np.random.default_rng(seed)
    f32 = lambda *s: jnp.asarray(r.standard_normal(s), dtype=jnp.float32)
    return algos_sac.ReplayBuffer(
        obs=f32(POOL_ROWS, OBS_DIM),
        action=jnp.asarray(np.tanh(r.standard_normal((POOL_ROWS, ACT_DIM))), jnp.float32),
        reward=f32(POOL_ROWS),
        next_obs=f32(POOL_ROWS, OBS_DIM),
        done=jnp.asarray(r.random(POOL_ROWS) < 0.1, jnp.float32),
        position=jnp.array(POOL_ROWS, jnp.int32),
        size=jnp.array(POOL_ROWS, jnp.int32))


def _bits_differ(a, b):
    """Names of the leaves of two pytrees that are not bit identical."""
    la, ta = jax.tree_util.tree_flatten_with_path(a)
    lb, tb = jax.tree_util.tree_flatten_with_path(b)
    if ta != tb:
        return ["<tree structure>"]
    bad = []
    for (path, x), (_, y) in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            bad.append(jax.tree_util.keystr(path))
    return bad


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed (sac's dependencies)")
class TestPresampledEqualsUpdate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "cpu":
            raise unittest.SkipTest("CPU only: bits are compared")

    def test_every_option_is_covered(self):
        sig = _make_algo_options()
        self.assertEqual(sorted(sig), sorted(OPTION_VALUES),
                         "make_algo's options and this test's OPTION_VALUES differ: give every "
                         "option a non-default value here so it enters the combinations")
        self.assertEqual(sorted(algos.SACAdapter._make_algo_keys), sorted(OPTION_VALUES),
                         "SACAdapter._make_algo_keys and this test's OPTION_VALUES differ")
        for name, v in OPTION_VALUES.items():
            self.assertNotEqual(v, sig[name], "%s: the test value is the default" % name)

    def _check(self, on):
        kw = {n: OPTION_VALUES[n] for n in on}
        core = algos_sac.make_algo("sac", OBS_DIM, ACT_DIM, **kw)
        state = core["init_state"](3)._replace(buffer=_small_pool(11))

        @jax.jit
        def by_update(s):
            return jax.lax.scan(lambda c, _: core["update"](c), s, None, length=N_UPDATES)

        @jax.jit
        def by_presampled(s):
            x = core["presample"](s, N_UPDATES, "chain")
            return jax.lax.scan(core["update_presampled"], s, x)

        s_u, info_u = by_update(state)
        s_p, info_p = by_presampled(state)
        bad = _bits_differ((s_u, info_u), (s_p, info_p))
        self.assertEqual(bad, [], "options %r: update_presampled differs from update at %s"
                         % (kw, bad))
        moved = _bits_differ(state.actor_params, s_u.actor_params)
        self.assertTrue(moved, "options %r: the actor did not move: vacuous" % (kw,))
        return s_u

    def test_chain_equals_update_for_every_combination(self):
        combos = _combos(SLOW_ON)
        print("\n  [update_presampled vs update] %d option combinations (%s layer), %d updates each"
              % (len(combos), "slow, full product" if SLOW_ON else "fast", N_UPDATES))
        for on in combos:
            with self.subTest(options=on):
                s = self._check(on)
                if "freeze_alpha" in on:
                    start = np.float32(np.log(np.float64(OPTION_VALUES["init_alpha"]
                                                         if "init_alpha" in on else 1.0)))
                    self.assertEqual(np.asarray(s.aux_param).tobytes(), start.tobytes(),
                                     "freeze_alpha: the temperature moved (%r)" % (on,))

    def test_fast_layer_reaches_every_option_and_pair(self):
        fast = _combos(False)
        names = sorted(OPTION_VALUES)
        self.assertIn((), fast)
        self.assertIn(tuple(names), fast)
        for pair in itertools.combinations(names, 2):
            self.assertIn(pair, fast)
        self.assertEqual(len(_combos(True)), 2 ** len(names))


if __name__ == "__main__":
    unittest.main()
