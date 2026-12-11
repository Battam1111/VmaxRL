"""SAC: lanes do not interfere with each other (gate I, BIT-LEVEL, threshold exactly 0), and
a hyperparameter passed per lane computes the same mathematics as the same value written in
as a constant (gate S-b, FIRST UPDATE ONLY, threshold 1e-6).  On CPU.

Gate I is the public form of the engine's first promise -- what lane k computes does not
depend on what the other lanes are doing.  Same style as test_ppo_bitlevel.py: the adapter's
own act / pool_insert / update, vmapped over a lane axis, run for a few iterations on an
analytic environment.  No timing anywhere.

  TWIN      (gate I) two lanes with the same seed and the same hyperparameters come out
            identical.
  NEIGHBOUR (gate I) the number of lanes is fixed and lane k keeps its seed and
            hyperparameter; every OTHER lane gets a different seed and a different
            hyperparameter value.  Lane k must not move.  This is the direct form of "no
            interference"; TWIN is a special case of it.
  TRACED    (gate S-b) a hyperparameter passed as a per-lane TRACED value against the same
            value compiled into the program as a constant, compared after the FIRST update,
            threshold 1e-6.  Not bit-level, and not meant to be: the compiler simplifies
            arithmetic on a constant that it cannot simplify on a variable, so the two
            programs round differently (1.79e-07 at explore_scale 1.3, from the first action
            on; exactly 0.0 at explore_scale 1.0).  Comparing only the first update is the
            point of the gate: rounding differences are amplified by training, which is
            chaotic, so a long-horizon comparison cannot be bit-level and should not be
            judged; the first update comes before that amplification, so it still catches a
            wrong formula or a hyperparameter read from the wrong lane.  The 4-iteration
            difference is printed for the record and not judged.

Gate S-b runs in float32, set explicitly, at matrix-product precision "highest" off CPU (work
order BD1: sac's default compute_dtype is "bfloat16"); TWIN and NEIGHBOUR run sac's default.

SAC's only traced hyperparameter is the adapter-level explore_scale (its update() takes no
traced scalar; see vmaxrl/algos.py), so that is the axis every check here varies.  Each
check carries a control proving the comparison can see a difference.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py, which prints what it actually ran.
"""
import unittest

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

import jax
import jax.numpy as jnp

from vmaxrl.api import MODE_EXPLORE, Spec

OBS_DIM, ACT_DIM = 3, 2
ENVS = 8          # vector envs per lane
PREFILL = 512     # transitions per lane in the pool before the first update
ITERS = 4         # iterations: act -> env step -> insert -> update


def maxdiff(a, b):
    """Worst absolute difference over two pytrees.  EXACT-ZERO is the test.  Integer leaves
    (rng keys, counters) are compared as integers, so no key difference can round away."""
    import numpy as np
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb), "pytree structure differs: %d vs %d leaves" % (len(la), len(lb))
    worst = 0.0
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
        if x.size == 0:
            continue
        if x.dtype.kind in "biu":
            d = np.max(np.abs(x.astype(np.int64) - y.astype(np.int64)))
        else:
            d = np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))
        worst = max(worst, float(d))
    return worst


def lane(tree, k):
    return jax.tree.map(lambda x: x[k], tree)


def _adapter(compute_dtype=None):
    """compute_dtype None: the hp is not set (sac's default, "bfloat16" since work order BD1)."""
    from vmaxrl.algos import SACAdapter
    a = SACAdapter()
    hp = {"_axes": ("explore_scale",)}
    if compute_dtype is not None:
        hp["compute_dtype"] = compute_dtype
    a.build(Spec((OBS_DIM,)), Spec((ACT_DIM,)), hp)
    return a


def _env_step(obs, act):
    a = jnp.zeros(obs.shape).at[..., :ACT_DIM].set(act)
    nxt = jnp.tanh(0.9 * obs + 0.1 * a)
    return nxt, -jnp.sum(nxt * nxt, axis=-1)


def run_grid(seeds, scales=None, constant_scale=None, iters=ITERS, compute_dtype=None):
    """Run len(seeds) lanes for `iters` iterations in ONE vmapped jit.

    scales: per-lane explore_scale values, passed as a TRACED lane axis.
    constant_scale: instead, one python float closed over -- compiled into the program.
    iters=1 is "after the first update": one act -> env step -> insert -> update.
    compute_dtype: None leaves the hp unset (sac's default); gate S-b passes "float32".
    Returns (final lane-stacked state, per-iteration actions, per-iteration metrics)."""
    a = _adapter(compute_dtype)
    L = len(seeds)
    states = [a.init(jax.random.PRNGKey(s), Spec((OBS_DIM,)), Spec((ACT_DIM,)), {})
              for s in seeds]
    state = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    pool = a.make_pool(Spec((OBS_DIM,)), Spec((ACT_DIM,)), {}, L)
    # a per-lane, seed-determined prefill, so every lane's data is its own
    keys = jnp.stack([jax.random.PRNGKey(10_000 + s) for s in seeds])

    def prefill(p, k):
        k1, k2, k3 = jax.random.split(k, 3)
        o = jax.random.uniform(k1, (PREFILL, OBS_DIM), jnp.float32, -1.0, 1.0)
        act = jax.random.uniform(k2, (PREFILL, ACT_DIM), jnp.float32, -1.0, 1.0)
        nxt, rew = _env_step(o, act)
        return a.pool_insert(p, o, act, rew, nxt, jnp.zeros((PREFILL,), jnp.float32)), k3

    pool, keys = jax.vmap(prefill)(pool, keys)
    obs0 = jax.vmap(lambda k: jax.random.uniform(k, (ENVS, OBS_DIM), jnp.float32,
                                                 -1.0, 1.0))(keys)

    def lane_run(st, p, obs, key, sc):
        hp = {"explore_scale": sc if constant_scale is None else jnp.float32(constant_scale)}

        def body(carry, _):
            st, p, obs, key = carry
            key, k_act = jax.random.split(key)
            act = a.act(st, obs, k_act, MODE_EXPLORE, hp)
            nxt, rew = _env_step(obs, act)
            p = a.pool_insert(p, obs, act, rew, nxt, jnp.zeros((ENVS,), jnp.float32))
            st, info = a.update(st, p, hp)
            return (st, p, nxt, key), (act, info)

        (st, p, obs, key), (acts, infos) = jax.lax.scan(body, (st, p, obs, key), None,
                                                        length=iters)
        return st, acts, infos

    sc = jnp.asarray(scales if scales is not None else [0.0] * L, jnp.float32)
    st, acts, infos = jax.jit(jax.vmap(lane_run))(state, pool, obs0, keys, sc)
    return st, acts, infos


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed (SAC's declared dependencies)")
class TestSacLaneIsolation(unittest.TestCase):

    def test_twin_lanes_are_bit_identical(self):
        st, acts, infos = run_grid([7, 7], scales=[1.3, 1.3])
        d = max(maxdiff(lane(st, 0), lane(st, 1)), maxdiff(lane(acts, 0), lane(acts, 1)),
                maxdiff(lane(infos, 0), lane(infos, 1)))
        print("\n  TWIN (seed 7, scale 1.3 twice): maxdiff=%r" % d)
        self.assertEqual(d, 0.0, "TWIN lanes differ: maxdiff=%r" % d)

    def test_twin_control_different_seeds_differ(self):
        st, _, _ = run_grid([7, 9], scales=[1.3, 1.3])
        self.assertGreater(maxdiff(lane(st, 0), lane(st, 1)), 0.0,
                           "seeds 7 and 9 gave identical lanes; the TWIN test is vacuous")

    # GATE S-b (driver's ruling, 2026-10-05).  Until that date this test demanded exact zero
    # over 4 iterations and was a strict expected failure (1.79e-07 at explore_scale 1.3,
    # measured when SAC moved into the library).  The gate is now "first update only,
    # threshold 1e-6"; the reason is in the module docstring.  The threshold is the gate's,
    # not one read off this measurement.
    # Work order BD1 (2026-10-10): sac's default compute_dtype is "bfloat16"; gate S-b is
    # compared in float32, set explicitly, at matrix-product precision "highest" off CPU
    # (CONTRACT.md section 9.0).  Gate I above and below runs sac's default.
    S_B_TOL = 1e-6

    def test_traced_value_equals_compiled_constant(self):
        from _gpu_precision import highest_off_cpu
        f32 = "float32"
        with highest_off_cpu():
            traced = run_grid([7, 9], scales=[1.3, 1.3], iters=1, compute_dtype=f32)
            const = run_grid([7, 9], constant_scale=1.3, iters=1, compute_dtype=f32)
            d = maxdiff(traced, const)
            long_t = run_grid([7, 9], scales=[1.3, 1.3], compute_dtype=f32)
            long_c = run_grid([7, 9], constant_scale=1.3, compute_dtype=f32)
            d_long = maxdiff(long_t, long_c)
        print("\n  S-b TRACED (explore_scale 1.3 traced per lane vs compiled constant): "
              "first update maxdiff=%r (tol %g); after %d iterations maxdiff=%r (recorded, "
              "not judged)" % (d, self.S_B_TOL, ITERS, d_long))
        self.assertLessEqual(d, self.S_B_TOL,
                             "traced and constant explore_scale differ after the first "
                             "update by more than %g: maxdiff=%r" % (self.S_B_TOL, d))

    def test_traced_control_the_axis_reaches_the_computation(self):
        # the control of gate S-b, so in S-b's float32
        a = run_grid([7, 9], scales=[1.3, 1.3], compute_dtype="float32")
        b = run_grid([7, 9], scales=[0.6, 0.6], compute_dtype="float32")
        self.assertGreater(maxdiff(a[1], b[1]), 0.0,
                           "explore_scale 1.3 vs 0.6 changed no action: the axis is not "
                           "reaching the computation and the TRACED test is vacuous")

    def test_swapping_the_neighbours_does_not_move_lane_k(self):
        k = 1
        a = run_grid([3, 7, 11], scales=[0.5, 1.3, 1.9])
        b = run_grid([5, 7, 13], scales=[1.0, 1.3, 0.7])
        d = max(maxdiff(lane(a[0], k), lane(b[0], k)), maxdiff(lane(a[1], k), lane(b[1], k)),
                maxdiff(lane(a[2], k), lane(b[2], k)))
        ctrl = maxdiff(lane(a[0], 0), lane(b[0], 0))
        print("\n  NEIGHBOUR (lane 1 fixed at seed 7 / scale 1.3, lanes 0 and 2 replaced): "
              "lane-1 maxdiff=%r, lane-0 control maxdiff=%r" % (d, ctrl))
        self.assertGreater(ctrl, 0.0, "the replaced neighbours did not change: vacuous")
        self.assertEqual(d, 0.0, "lane %d moved when only its neighbours changed: "
                                 "maxdiff=%r" % (k, d))


if __name__ == "__main__":
    unittest.main(verbosity=2)
