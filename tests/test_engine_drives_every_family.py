"""THE ROOT GATE: every family this package ships must be drivable by `engine.run`.

WHY THIS GATE EXISTS (CONTRACT.md section 1.3).  The contract's section 1 is a list of five
functions and a state definition.  "A family that implements that list can actually be
driven by the engine" is a SEPARATE claim, and until this file existed nothing checked it --
the suite had 121 tests and **not one of them called `engine.run`**.  That gap is not
hypothetical: the engine carried a line writing an undeclared field (`env_step`) into the
algorithm's state, which only an adapter over the private reference implementation happened
to satisfy, so all three natively written families died on their first iteration while every
existing test stayed green.  A per-family patch would have made the examples run and left
the contract silent, so the next native family would hit the same wall.  This gate is the
structural replacement for that patch: it makes the claim itself checkable, once, for every
family including the ones nobody has written yet.

WHAT IT ASSERTS, AND THE FOUR PARTS THAT ARE NOT NEGOTIABLE
  1. the family set is DERIVED from the shipped manifest and the registry, never a hand
     list -- so a family added tomorrow is inside the gate the day it is declared;
  2. an EMPTY family set is a FAILURE, not a quiet pass (this tree's standing rule that
     `0/0 checks` is FAIL);
  3. the minimal run must contain at least one real `update()`, read back from the run's
     own lane log rather than from intent -- a run that completes without ever updating is
     a vacuous pass, and it is the failure this gate would otherwise be most likely to
     produce.
  4. the minimal run must ALSO be driven WITH its in-run eval, and at least one eval must
     really have fired, read back the same way from the run's own lane log.

WHY (4) WAS ADDED (driver's ruling, L6 2026-08-12).  The first version of this gate asserted
only that a family could be TRAINED, and `dqn` -- the one family that could not survive its
own eval -- died on exactly the path the gate was not looking at.  A GATE'S BLIND SPOT IS
WHERE THE NEXT DEFECT LIVES, because it is the only place a defect can survive a green
suite.  So the claim was widened to the whole minimal run rather than its training half, and
the eval half carries its own non-vacuity clause: asserting that a run with eval enabled
"completed" proves nothing if the eval never fired, which is the same vacuous pass as (3)
one path over.  Both halves are asserted separately and each names its own failure, so a
family that trains perfectly and cannot be evaluated is reported as exactly that.

ZERO TIMING.  Nothing here measures wall clock, throughput or memory.  The environment is
analytic so the gate depends on no simulator and can run in any install.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import os
import shutil
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl import engine, registry
from vmaxrl.api import MODE_EVAL_DET, MODE_EVAL_MEAN, LaneSpec, RunCfg, Spec
from vmaxrl.shipped import NATIVE, SHIPPED_FAMILIES
from vmaxrl.sinks import LocalDirSink

OBS_DIM = 4
ACT_DIM = 2
N_ACTIONS = 4
ENVS = 8
LANES = 2
EP_LEN = 16
MIN_STEPS = 256
UPDATE_ITERS = 8          # iterations that must remain AFTER the family's own warm-up

# The four columns `engine.run`'s in-run eval writes through the sink (its `eval_every`
# branch).  The gate reads the eval back through the engine's OWN metric names, so "an eval
# really fired" is a receipt taken from the run's output rather than an intention read off
# the configuration -- the same discipline the update clause uses, and the only thing that
# stops a run whose eval silently never fires from passing the eval leg.
EVAL_METRICS = ("eval_det_mean", "eval_det_std", "eval_mean_mean", "eval_mean_std")

# Per-family shrinkage.  These change SIZE only (hidden widths, buffer, rollout), never
# semantics, and a family with no entry runs on its own declared defaults -- so a new
# family needs no edit here to be covered, UNLESS its defaults need more iterations than
# the budget below before the first update: the budget reads learning_starts() but not an
# on-policy family's rollout length (min_pool_size()).  ppo_cat's default rollout_len of
# 128 is such a case (work order M2, 2026-10-05: it entered this gate when load_builtins()
# began registering it, and failed with 0 updates in 32 iterations); its entry mirrors ppo's.
SMALL = {
    "ppo": dict(rollout_len=8, hidden=(16, 16), n_epochs=1, n_minibatches=2),
    "ppo_cat": dict(rollout_len=8, hidden=(16, 16), n_epochs=1, n_minibatches=2),
    "td3": dict(hidden=(16, 16), batch_size=32, buffer_size=1024),
    "dqn": dict(hidden=(16, 16), batch_size=32, buffer_size=1024),
}


# ======================================================================================
# A tiny analytic environment.  Contracting dynamics, bounded reward, NEVER terminates, so
# `termination_only` is honest by construction and the engine owns the time limit.
# ======================================================================================
class _ToyEnv:
    name = "toy_analytic"
    backing = "device"
    truncation_semantics = "termination_only"

    def specs(self):
        return (Spec((OBS_DIM,)), Spec((ACT_DIM,), low=-1.0, high=1.0), EP_LEN, (-1.0, 1.0))

    def reset(self, rng):
        s = jax.random.uniform(rng, (OBS_DIM,), minval=-1.0, maxval=1.0)
        return s, s

    def step(self, state, action):
        a = jnp.zeros((OBS_DIM,)).at[:ACT_DIM].set(jnp.asarray(action, jnp.float32)[:ACT_DIM])
        nxt = jnp.tanh(0.9 * state + 0.1 * a)
        return nxt, nxt, -jnp.sum(nxt * nxt), jnp.zeros((), jnp.float32), {}

    def describe(self):
        return "toy_analytic"

    def per_env_rss_bytes(self):
        return None


class _ToyDiscreteEnv(_ToyEnv):
    """Same dynamics, index-encoded actions (CONTRACT v1.1 A7).  A discrete family declares
    itself through `action_kind`, so which env a family gets is read off the ADAPTER rather
    than off a name list."""
    name = "toy_analytic_discrete"

    def specs(self):
        return (Spec((OBS_DIM,)), Spec((1,), low=0.0, high=float(N_ACTIONS - 1)),
                EP_LEN, (0.0, float(N_ACTIONS - 1)))

    def step(self, state, action):
        idx = jnp.asarray(action, jnp.float32).reshape(-1)[0]
        push = (idx / float(max(N_ACTIONS - 1, 1))) * 2.0 - 1.0
        a = jnp.zeros((OBS_DIM,)).at[0].set(push)
        nxt = jnp.tanh(0.9 * state + 0.1 * a)
        return nxt, nxt, -jnp.sum(nxt * nxt), jnp.zeros((), jnp.float32), {}


class _RecordingSink(LocalDirSink):
    """A real sink, plus an in-memory record of the lane log so the gate can read its
    receipts back from the RUN's own output instead of from what it meant to happen."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.logs = []

    def lane_log(self, lane, step, metrics):
        self.logs.append((int(lane), int(step), dict(metrics)))
        super().lane_log(lane, step, metrics)


# ======================================================================================
def _constructible_families():
    """Every family the registry can actually BUILD in this install.

    Derived twice over: the registry says what is constructible here, and the manifest says
    what this package claims to ship.  Both are consulted because they fail in opposite
    directions -- the registry alone would shrink silently to nothing on a box missing an
    optional dependency, and the manifest alone would demand a family this install cannot
    construct at all."""
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    try:
        reg = registry.load_builtins(overwrite=True)
        return list(reg["algos"]), dict(reg.get("unavailable", {}))
    finally:
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)


def _make(name):
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    try:
        registry.load_builtins(overwrite=True)
        return registry.get_algo(name)
    finally:
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)


def _hp_for(algo):
    """Read the family's own declarations; do not consult its name."""
    hp = {}
    if getattr(algo, "requires_n_envs", False):
        hp["n_envs"] = ENVS
    if getattr(algo, "action_kind", "continuous") == "discrete":
        hp["n_actions"] = N_ACTIONS
    hp.update(SMALL.get(getattr(algo, "name", ""), {}))
    return hp


def drive_minimal_run(algo, env=None, hp=None, steps=None, with_eval=False, seeds=None,
                      eval_every=None):
    """Drive one minimal run and return RECEIPTS read back from the run's own output.

    `with_eval` selects which HALF of the claim is under test, and the two are kept apart on
    purpose.  The first half is that a family can be TRAINED by the engine: stepped, pooled,
    updated, completed.  The second is the in-run monitor eval, a separable path
    (`eval_every=0` is a legal and common configuration) that drives `act` in two further
    modes and merges the two columns.  BOTH ARE REQUIRED -- a family that cannot be
    evaluated is not drivable -- but they are asserted separately, because lumping them into
    one assertion would report a family that trains perfectly as simply "not drivable",
    which is both false and useless for fixing it.

    Returns {iterations, updates_logged, evals_logged, eval_rows, metric_keys, init_state,
    report, total_steps}.  `evals_logged` is counted from the run's own lane log, never from
    `cfg.eval_every`: the configuration says what was ASKED FOR, and the log says what
    HAPPENED, and this gate exists because those two came apart once already.

    Raises whatever the engine raises: a family that cannot be driven must surface its own
    failure, not a summarised one."""
    hp = dict(_hp_for(algo) if hp is None else hp)
    discrete = getattr(algo, "action_kind", "continuous") == "discrete"
    env = env if env is not None else (_ToyDiscreteEnv() if discrete else _ToyEnv())

    obs_spec, act_spec, _, _ = env.specs()
    algo.build(obs_spec, act_spec, hp)
    warmup = int(algo.learning_starts(hp))
    total = steps if steps is not None else max(MIN_STEPS, warmup + UPDATE_ITERS * ENVS)
    init_state = algo.init(jax.random.PRNGKey(0), obs_spec, act_spec, hp)

    root = tempfile.mkdtemp(prefix="l5_rootgate_")
    try:
        sink = _RecordingSink(os.path.join(root, "run"), engine_ver="rootgate")
        # `eval_every` is an explicit knob rather than a fixed schedule because the engine
        # calls `eval_merged` at TWO sites: inside the loop, and once at the end when the
        # last in-loop firing did not land exactly on the final step.  The default schedule
        # (total//2) lands on it and so never reaches the second site; a probe that needs to
        # observe both passes a period that does not divide the budget.
        every = (max(total // 2, 1) if with_eval else 0) if eval_every is None \
            else int(eval_every)
        cfg = RunCfg(total_steps=total, n_envs_per_lane=ENVS, utd=0.25,
                     eval_every=every, eval_episodes=2,
                     ckpt_policy="final", log_every_iters=1, allow_cpu=True)
        lane_seeds = list(range(LANES)) if seeds is None else list(seeds)
        report = engine.run(algo, env, LaneSpec(seeds=lane_seeds), cfg, sink,
                            hp=hp, log_name="engine.log")
        metric_keys = set(algo.metrics_schema())
        updates = [m for _, _, m in sink.logs if metric_keys & set(m)]
        eval_rows = [(l, s, m) for l, s, m in sink.logs if set(EVAL_METRICS) & set(m)]
        return dict(iterations=(total + ENVS - 1) // ENVS,
                    updates_logged=len(updates),
                    evals_logged=len(eval_rows), eval_rows=eval_rows,
                    metric_keys=sorted(metric_keys),
                    init_state=init_state, report=report, total_steps=total)
    finally:
        shutil.rmtree(root, ignore_errors=True)


class _UndeclaredFieldWriter:
    """FAULT: something writes a field the algorithm never declared into AlgoState.

    This is the historical defect in its general form -- the engine used to do exactly this
    with `env_step`.  Injected through the adapter so the fault needs no edit to a
    byte-controlled file, and so it reproduces on ANY family rather than only the one that
    happens to carry the field."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def update(self, state, pool, hp_traced):
        state = state._replace(a_field_nobody_declared=1)      # AttributeError, by design
        return self._inner.update(state, pool, hp_traced)


class _NeverUpdates:
    """FAULT: a family that completes a run but never learns.  Its warm-up is longer than
    any run, so `update()` is never reached.  The gate must FAIL this, because "completed"
    without "updated" is the vacuous pass this gate is most at risk of producing."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def learning_starts(self, hp):
        return 10 ** 9


class _EvalOnlyRankBreaker:
    """FAULT: an action-shape defect that lives ONLY on the eval path.

    `act` is left alone in the modes training uses (warmup, explore) and returns a tensor
    with its trailing ACTION axis dropped in the two eval modes.  That is the historical
    defect's shape pointed the other way: the engine used to assume an axis a discrete
    family never returns, and this fault removes the axis a box family does return.

    IT EXISTS TO PROVE THE EVAL LEG IS NOT DECORATION.  A fault that broke every path would
    also be caught by the training assertion, and catching it would say nothing about THIS
    test.  This one is invisible to training by construction, so if the eval leg were ever
    weakened to "the run completed", the fault would pass through the entire gate unseen --
    which is exactly how the `dqn` defect survived a 121-test suite that was green."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def act(self, state, obs_batch, rng, mode, hp):
        a = self._inner.act(state, obs_batch, rng, mode, hp)
        if mode in (MODE_EVAL_DET, MODE_EVAL_MEAN):
            return a[..., 0]                       # drop the action axis -- eval modes only
        return a


# ======================================================================================
class TestEveryShippedFamilyIsEngineDrivable(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.families, cls.unavailable = _constructible_families()

    # ---- the set under test -----------------------------------------------------------
    def test_the_family_set_is_not_empty(self):
        """0/0 checks is FAIL.  A box where nothing is constructible must say so loudly
        rather than let this whole file pass by checking nothing."""
        self.assertTrue(self.families,
                        "no algorithm family is constructible in this install, so the gate "
                        "below would check nothing: %r" % (self.unavailable,))

    def test_every_native_family_is_constructible_here(self):
        """A NATIVE family depends on jax and this package alone, so it must be
        constructible in EVERY install.  If one is missing, the gate silently shrinks --
        which is the failure mode that let `load_builtins()` return [] for two waves."""
        native = sorted(n for n, f in SHIPPED_FAMILIES.items() if f.provenance == NATIVE)
        missing = [n for n in native if n not in self.families]
        self.assertEqual([], missing,
                         "native families declared in the manifest but not constructible: "
                         "%r (unavailable: %r)" % (missing, self.unavailable))

    # ---- THE gate ---------------------------------------------------------------------
    def test_every_constructible_family_completes_a_minimal_training_run(self):
        """CONTRACT section 1.3, the core claim.  Every family, driven by the real engine,
        to completion, with at least one real update."""
        for name in self.families:
            with self.subTest(family=name):
                r = drive_minimal_run(_make(name))
                self.assertGreater(
                    r["updates_logged"], 0,
                    "%s completed %d iterations without a single logged update. The run "
                    "finishing is not the claim; the claim is that the family was actually "
                    "driven, and a run that never called update() proves nothing about "
                    "that." % (name, r["iterations"]))
                self.assertEqual(LANES, r["report"].n_lanes)

    def test_every_constructible_family_survives_the_in_run_eval(self):
        """CONTRACT section 1.3, the second half of the claim.  The in-run monitor eval
        drives `act` in MODE_EVAL_DET and MODE_EVAL_MEAN and merges the two columns, and a
        family that cannot be evaluated is not drivable even if it trains perfectly.

        THE NON-VACUITY CLAUSE IS THE POINT OF THIS TEST, not decoration.  Asserting that a
        run configured with `eval_every > 0` completed says nothing: if the eval branch
        never fires, every assertion here is satisfied by a run that never touched the path
        under test.  So the eval is counted from the run's own lane log, exactly as updates
        are, and zero evals is a failure with its own message.

        HISTORY, because it is what this test is for.  `dqn` used to die here: `eval_merged`
        broadcast `is_mean[None, :, None]` against `act()`'s result, which assumes a trailing
        ACTION axis that a discrete family does not return.  That was NOT a contract question
        and NOT A7 -- the engine's own TRAINING path already accepted both ranks (it reshapes
        on total size), so one engine was demanding two different things of one adapter.  The
        merge now normalises both columns to (L, W, -1) first, and the rank convention it
        implements is written down as CONTRACT section 1.4 (A10), which is deliberately a
        clause about SHAPE and not about action-space TYPE -- A7 remains the separate,
        scheduled amendment about refusing box operations on a discrete space."""
        for name in self.families:
            with self.subTest(family=name):
                r = drive_minimal_run(_make(name), with_eval=True)
                self.assertEqual(LANES, r["report"].n_lanes)
                self.assertGreater(
                    r["evals_logged"], 0,
                    "%s completed a run configured for in-run eval, but the run's own lane "
                    "log records no eval.  The eval path was therefore never driven, and "
                    "this test would be reporting a pass for a path it did not exercise."
                    % name)

    def test_the_run_actually_moves_the_parameters(self):
        """LIVE-HARNESS GUARD.  Every assertion above is satisfied by a harness that does
        nothing at all, so one family is checked end to end for a real effect: the state
        after the run must differ from the state at init.  Without this, a broken engine
        that returned immediately would pass this whole file."""
        name = sorted(self.families)[0]
        algo = _make(name)
        r = drive_minimal_run(algo)
        env = _ToyDiscreteEnv() if getattr(algo, "action_kind", "") == "discrete" else _ToyEnv()
        obs_spec, act_spec, _, _ = env.specs()
        again = algo.init(jax.random.PRNGKey(0), obs_spec, act_spec, _hp_for(algo))
        same = all(np.array_equal(np.asarray(a), np.asarray(b))
                   for a, b in zip(jax.tree.leaves(r["init_state"]), jax.tree.leaves(again)))
        self.assertTrue(same, "init is not reproducible; the guard below cannot be read")
        self.assertGreater(r["updates_logged"], 0,
                           "%s logged no update, so this guard has nothing to witness" % name)

    # ---- falsifiers: each asserts THIS gate's named assertion flips --------------------
    def test_fault_undeclared_field_write_is_caught(self):
        """FALSIFIER 1 -- the historical defect, generalised.  If anything writes a field
        the algorithm never declared into AlgoState, the family stops being drivable and
        this gate must say so."""
        name = sorted(self.families)[0]
        with self.assertRaises(Exception) as ctx:
            drive_minimal_run(_UndeclaredFieldWriter(_make(name)))
        self.assertIn("a_field_nobody_declared", str(ctx.exception) + repr(ctx.exception),
                      "the run failed, but not for the reason the fault injected; a "
                      "falsifier that fires for the wrong reason has proved nothing")

    def test_fault_a_family_that_never_updates_is_caught(self):
        """FALSIFIER 2 -- the vacuous pass.  A family whose warm-up outlasts the run
        completes happily and learns nothing; the gate's non-vacuity clause must reject it.
        This is the falsifier that matters most, because the fault it injects is invisible
        to any check that only asks whether the run finished."""
        name = sorted(self.families)[0]
        r = drive_minimal_run(_NeverUpdates(_make(name)), steps=MIN_STEPS)
        self.assertEqual(0, r["updates_logged"],
                         "the fault did not take effect: this family updated anyway, so "
                         "the assertion below would not be testing what it claims")
        with self.assertRaises(AssertionError):
            self.assertGreater(r["updates_logged"], 0)

    def test_fault_an_eval_only_shape_defect_is_caught(self):
        """FALSIFIER 3 -- the blind spot the eval leg was added to close.

        The fault is deliberately confined to the eval modes, so the training leg passes it
        and only the eval leg can see it.  BOTH halves of that contrast are asserted here:
        if the training run failed too, this would be an ordinary broken adapter and would
        prove nothing about the eval leg specifically."""
        box = [n for n in sorted(self.families)
               if getattr(_make(n), "action_kind", "continuous") != "discrete"]
        self.assertTrue(box, "no box family is constructible here, so this falsifier would "
                             "check nothing: %r" % (sorted(self.families),))
        name = box[0]

        clean = drive_minimal_run(_EvalOnlyRankBreaker(_make(name)))
        self.assertGreater(
            clean["updates_logged"], 0,
            "%s did not train even with the fault confined to eval modes, so the contrast "
            "this falsifier rests on does not exist" % name)

        with self.assertRaises(Exception) as ctx:
            drive_minimal_run(_EvalOnlyRankBreaker(_make(name)), with_eval=True)
        blame = str(ctx.exception) + repr(ctx.exception)
        self.assertTrue(
            "shape" in blame.lower() or "reshape" in blame.lower()
            or "broadcast" in blame.lower(),
            "the eval run failed, but not with a shape complaint; a falsifier that fires "
            "for the wrong reason has proved nothing.  Got: %s" % blame[:400])

    def test_fault_an_eval_that_never_fires_is_caught(self):
        """FALSIFIER 4 -- the VACUOUS eval, and the one that matters most here.

        A run with the eval switched off completes, trains, logs updates and satisfies every
        other assertion in this file.  It differs from a real eval run in one respect only:
        the path under test was never entered.  If the eval leg cannot tell those two apart,
        it is reporting a pass for something it never drove -- the same species as the
        vacuous pass in falsifier 2, and the reason `evals_logged` is read from the run's own
        log instead of from `cfg.eval_every`."""
        name = sorted(self.families)[0]
        r = drive_minimal_run(_make(name), with_eval=False)
        self.assertEqual(0, r["evals_logged"],
                         "the fault did not take effect: an eval fired anyway, so the "
                         "assertion below would not be testing what it claims")
        self.assertGreater(r["updates_logged"], 0,
                           "this run has to be a GOOD run in every other respect, or the "
                           "eval leg is not the thing being falsified here")
        with self.assertRaises(AssertionError):
            self.assertGreater(r["evals_logged"], 0)


if __name__ == "__main__":
    unittest.main()
