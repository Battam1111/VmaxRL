"""session.Grid: segments, forks, evaluation, the first promise (lane isolation: TWIN and
NEIGHBOUR, gate I) and the traced-setting checks (gate S-b) on the task-pool maze with ppo_cat.

Every comparison is BIT FOR BIT over every leaf of the grid state (float32 read as uint32, so
+0.0 and -0.0 differ), except the traced-hyperparameter check, which is held to 1e-6 after the
first update (driver's rule of 2026-10-05).  Every equality has a live control that must come
out DIFFERENT, so a comparison that could not fail does not pass.

  TestSlotsTraced        each slot, each value: passed per lane vs compiled in (fold_slots)
  TestTracedHp           ent_coef / clip_coef passed per lane vs constant: <= 1e-6, 1 update
  TestRngIndependent     lanes with one seed and different settings keep one key stream
  TestTwinNeighbour      TWIN lanes; a lane does not move when its neighbours change
  TestSegments           48 at once == 16+16+16 == 5+17+26 == save/load midway; one program
  TestFork               64 lanes in 8 blocks: control, other-index twin, placebo, streams,
                         a real setting change (live), refusals; the Keep source and its
                         stream-0 unchanged child identical over the segment (Kelvin 12.2)
  TestKelvinForkStreams  stream=1 children of one fork share fold_in(source key, 1); the
                         next segment's stream=1 is a new stream (Kelvin 3.1, 12.1)
  TestEvalDoesNotTouch   evaluating (or not) never changes training; reference slots apply
  TestCadence            ppo_cat updates once per rollout_len iterations
  TestShapingTracedGammaOne  shaping_weight passed vs compiled in, gamma = 1, no value clip
  TestMetricsDoNotTouchTraining  the per-lane metrics and the per-update history of a segment
                         (Grid(per_update_metrics=n)) leave the training state bit for bit
  TestFailEndDistance    evaluation's per-lane, per-task end distance of failed episodes
                         against a rollout written by hand
  TestForkSharesNoBuffer fork's output shares no device buffer with its input; fork, run the
                         children with donate=True, run the source: as without the fork
  TestBinarySearchSameTraining  task drawn by binary search over cumulative weights computed
                         once per segment == the old per-reset count, whole state
  TestBookkeeping        bookkeep() and engine.post_step count the same episodes, lengths,
                         terminations, boundaries and NaN steps on one stream of done/reward
  TestShapingGammaFollowsLearner  (K4 7) shaping_gamma filled per lane from the learner's
                         gamma (static and traced, at init, run_segment and fork); a conflicting
                         value set by hand refused, naming the lanes; gamma = 1 trains as K3's
                         form bit for bit; the slot is not foldable (reason measured)
  TestCnnGuarantees      (K4 2) torso="cnn": TWIN, neighbour, rerun, fork (control, child,
                         streams, no shared buffer, donated children then source), save/load,
                         evaluation keys from each lane's seed, traced hp after the first update

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl import envs_taskpool as E
from vmaxrl import slots as S
from vmaxrl.algos_ppo_cat import PPOCatAdapter
from vmaxrl.api import MODE_EVAL_DET, MODE_EVAL_STOCH
from vmaxrl.session import Child, Grid, Keep, Pad, bookkeep

from _gpu_precision import highest_off_cpu

T = 8
HP = dict(rollout_len=T, n_minibatches=2, n_epochs=1, hidden=(16, 16), lr=1e-3)
_POOL = {}


SMALL = dict(height=5, width=5, n_walls=3)     # small mazes: random walks reach the goal
BIG = dict(height=13, width=13, n_walls=25)


def pool_levels(seed=0, P=8, size=SMALL):
    key = (seed, P, size["height"])
    if key not in _POOL:
        _POOL[key] = E.make_pool(seed, P, **size)
    return _POOL[key]


def env(P=8, size=SMALL, **kw):
    return E.MazePoolEnv(pool_levels(0, P, size), max_height=size["height"],
                         max_width=size["width"], **kw)


def ref_env(R=8, size=SMALL):
    return E.MazePoolEnv(E.make_reference_set(1, R, exclude=pool_levels(0, 8, size), **size),
                         max_height=size["height"], max_width=size["width"])


def grid(L, n_envs=4, traced_hp=(), fold_slots=(), P=8, size=SMALL, **hp):
    h = dict(HP)
    h.update(hp)
    return Grid(PPOCatAdapter(), env(P, size), n_lanes=L, n_envs=n_envs, hp=h,
                traced_hp=traced_hp, fold_slots=fold_slots)


def core_of(gs):
    return {k: v for k, v in gs.core.items()}


def lane(gs, i):
    return {k: jax.tree.map(lambda x: x[i], v) for k, v in gs.core.items()
            if k not in ("it", "updates")}


def ndiff(a, b):
    return S.bit_diff(a, b)["differing_elements"]


SKEWED = S.quantize_weights([8, 1, 1, 1, 1, 1, 1, 6])


class TestSlotsTraced(unittest.TestCase):
    """Constraint 1/2: passing a slot as a program input == compiling it in, bit for bit."""

    CASES = [("time_limit", 250), ("time_limit", 37), ("time_limit", 7),
             ("success_reward", 1.0), ("success_reward", 0.5),
             ("shaping_weight", 0.0), ("shaping_weight", 0.1), ("shaping_weight", -0.0),
             ("task_weights", S.uniform_weights(8)), ("task_weights", SKEWED),
             ("placebo", 0.0), ("placebo", 3.7)]
    ITERS = 48
    results = {}

    @classmethod
    def run_pair(cls, name, value):
        key = (name, repr(np.asarray(value).tolist()), str(np.signbit(np.asarray(value)).any()))
        if key not in cls.results:
            g_in = grid(2, n_envs=16)
            g_fold = grid(2, n_envs=16, fold_slots={name: value})
            sl = {name: value}
            a, _ = g_in.run_segment(g_in.init([3, 4], slots=sl), cls.ITERS)
            b, _ = g_fold.run_segment(g_fold.init([3, 4], slots=sl), cls.ITERS)
            cls.results[key] = (a, b)
        return cls.results[key]

    def test_each_slot_each_value(self):
        report = []
        for name, value in self.CASES:
            a, b = self.run_pair(name, value)
            d = S.bit_diff(core_of(a), core_of(b))
            report.append((name, np.asarray(value).tolist() if name != "task_weights"
                           else "weights", d["differing_elements"], d["max_abs"]))
        print("\n[slots traced vs folded] %s" % report)
        for name, value, n, m in report:
            self.assertEqual(n, 0, "slot %s=%s: %d elements differ (max %.3e)"
                             % (name, value, n, m))

    def test_live_controls(self):
        for name, v1, v2, must_differ in (("time_limit", 250, 7, True),
                                          ("success_reward", 1.0, 0.5, True),
                                          ("shaping_weight", 0.0, 0.1, True),
                                          ("task_weights", S.uniform_weights(8), SKEWED, True),
                                          ("placebo", 0.0, 3.7, False)):
            a, _ = self.run_pair(name, v1)
            b, _ = self.run_pair(name, v2)
            n = ndiff(core_of(a)["algo"], core_of(b)["algo"])
            if must_differ:
                self.assertGreater(n, 0, "%s %r vs %r did not reach training" % (name, v1, v2))
            else:
                self.assertEqual(n, 0, "the placebo changed training")

    def test_non_foldable_refused(self):
        e = env()
        sch = e.slot_schema()
        import dataclasses
        sch["placebo"] = dataclasses.replace(sch["placebo"], foldable=False)
        e.slot_schema = lambda: sch
        with self.assertRaises(ValueError):
            Grid(PPOCatAdapter(), e, n_lanes=1, n_envs=2, hp=dict(HP), fold_slots=("placebo",))


class TestTracedHp(unittest.TestCase):

    def test_within_1e6_after_first_update(self):
        g_t = grid(2, traced_hp=("ent_coef", "clip_coef"))
        g_c = grid(2)
        a, sa = g_t.run_segment(g_t.init([1, 2]), T)
        b, sb = g_c.run_segment(g_c.init([1, 2]), T)
        self.assertEqual(sa.updates, 1)
        d = S.bit_diff(a.core["algo"].params, b.core["algo"].params)
        print("\n[traced hp vs constant, 1 update] differing=%d max=%.3e"
              % (d["differing_elements"], d["max_abs"]))
        self.assertLessEqual(d["max_abs"], 1e-6, d)
        c, _ = g_t.run_segment(g_t.init([1, 2], hp={"ent_coef": 0.5}), T)
        self.assertGreater(S.bit_diff(a.core["algo"].params, c.core["algo"].params)["max_abs"], 0)


class TestRngIndependent(unittest.TestCase):

    def test_one_stream_whatever_the_settings(self):
        g = grid(4)
        slots = [dict(time_limit=20, success_reward=1.0, shaping_weight=0.0),
                 dict(time_limit=60, task_weights=SKEWED, success_reward=2.0),
                 dict(time_limit=250, shaping_weight=0.5),
                 dict(time_limit=250, placebo=3.7)]
        gs = g.init([7, 7, 7, 7], slots=slots)
        for _ in range(3 * T):
            gs, _ = g.run_segment(gs, 1)
            rng = np.asarray(gs.core["algo"].rng)
            self.assertTrue((rng == rng[0]).all(), "key streams diverged at it=%d" % gs.it)
        p = gs.core["algo"].params
        for i in range(1, 4):
            self.assertGreater(ndiff(jax.tree.map(lambda x: x[0], p),
                                     jax.tree.map(lambda x: x[i], p)), 0,
                               "lane %d's settings did not reach training" % i)


class TestTwinNeighbour(unittest.TestCase):

    def test_twin_and_neighbour(self):
        g = grid(4)
        a, _ = g.run_segment(g.init([1, 1, 2, 3]), 3 * T)
        self.assertEqual(ndiff(lane(a, 0), lane(a, 1)), 0, "TWIN lanes differ")
        self.assertGreater(ndiff(lane(a, 0), lane(a, 2)), 0)
        b, _ = g.run_segment(g.init([1, 9, 9, 9], slots=[None, dict(time_limit=9),
                                                         dict(shaping_weight=0.3),
                                                         dict(task_weights=SKEWED)]), 3 * T)
        self.assertEqual(ndiff(lane(a, 0), lane(b, 0)), 0, "lane 0 moved with its neighbours")


class TestSegments(unittest.TestCase):

    def test_segments_compose_exactly(self):
        g = grid(4)
        ref = g.reference_slots()
        g0 = g.init([0, 1, 2, 3])
        a, _ = g.run_segment(g0, 48)
        b = g0
        for n in (16, 16, 16):
            b, _ = g.run_segment(b, n)
        c = g0
        for n in (5, 17, 26):
            c, _ = g.run_segment(c, n)
        d = g0
        for n in (16, 16):
            d, _ = g.run_segment(d, n)
        d = g.load(g.save(d), like=g0)
        d, _ = g.run_segment(d, 16)
        for name, x in (("16+16+16", b), ("5+17+26", c), ("save/load", d)):
            self.assertEqual(ndiff(core_of(a), core_of(x)), 0, name)
        self.assertEqual(g.segment_cache_size(), 1, "segment lengths recompiled")
        refset = ref_env()
        ea = g.evaluate(a, refset)
        eb = g.evaluate(c, refset)
        self.assertEqual(ndiff(tuple(ea), tuple(eb)), 0)
        self.assertGreater(ndiff(core_of(a), core_of(g.run_segment(g0, 40)[0])), 0)


class TestFork(unittest.TestCase):
    """L = 64 in 8 blocks; block b's source at 8b, its children at 8b+1 .. 8b+7."""

    @classmethod
    def setUpClass(cls):
        cls.g = g = grid(64, n_envs=2)
        seeds = [100 + b for b in range(8) for _ in range(8)]
        gs, _ = g.run_segment(g.init(seeds), 2 * T)
        plan = []
        for b in range(8):
            s = 8 * b
            plan += [Keep(),
                     Child(src=s),                                   # +1 control twin
                     Child(src=s, slots=dict(placebo=3.7)),          # +2 placebo only
                     Child(src=s, stream=5),                         # +3
                     Child(src=s, stream=5),                         # +4 same stream as +3
                     Child(src=s, stream=6),                         # +5
                     Child(src=s, slots=dict(time_limit=7)),         # +6 a real change
                     Pad(src=s)]                                     # +7
        cls.forked, cls.layout = g.fork(gs, plan)
        cls.cont, _ = g.run_segment(gs, 2 * T)
        cls.after, _ = g.run_segment(cls.forked, 2 * T)

    def test_control_at_its_own_index(self):
        for b in range(8):
            self.assertEqual(ndiff(lane(self.cont, 8 * b), lane(self.after, 8 * b)), 0, b)

    def test_unchanged_child_at_another_index(self):
        for b in range(8):
            self.assertEqual(ndiff(lane(self.cont, 8 * b), lane(self.after, 8 * b + 1)), 0, b)

    def test_placebo_child_equals_control(self):
        for b in range(8):
            x, y = lane(self.after, 8 * b), lane(self.after, 8 * b + 2)
            x.pop("slots"), y.pop("slots")
            self.assertEqual(ndiff(x, y), 0, b)

    def test_streams(self):
        for b in range(8):
            s = 8 * b
            self.assertEqual(ndiff(lane(self.after, s + 3), lane(self.after, s + 4)), 0)
            self.assertGreater(ndiff(lane(self.after, s + 3)["algo"],
                                     lane(self.after, s + 5)["algo"]), 0)
            self.assertGreater(ndiff(lane(self.after, s + 3)["algo"],
                                     lane(self.after, s)["algo"]), 0)

    def test_real_change_is_live(self):
        for b in range(8):
            self.assertGreater(ndiff(lane(self.after, 8 * b)["algo"],
                                     lane(self.after, 8 * b + 6)["algo"]), 0, b)

    def test_blocks_differ_and_layout(self):
        self.assertGreater(ndiff(lane(self.after, 0)["algo"], lane(self.after, 8)["algo"]), 0)
        self.assertEqual(self.layout[7]["role"], "pad")
        self.assertEqual(self.forked.lanes[3].streams, (5,))
        self.assertEqual(self.forked.lanes[1].seed, 100)

    def test_keep_source_and_unchanged_stream0_child_identical_this_segment(self):
        """Kelvin's spec 12 item 2 (work order M2, section 3 item 3): at a fixed grid shape,
        the Keep source and a child with unchanged settings and stream 0 are bit-identical
        over the whole segment after the fork, every leaf of the lane state."""
        worst = 0.0
        for b in range(8):
            d = S.bit_diff(lane(self.after, 8 * b), lane(self.after, 8 * b + 1))
            self.assertEqual(d["differing_elements"], 0, b)
            worst = max(worst, float(d["max_abs"]))
        live = ndiff(lane(self.after, 0)["algo"], lane(self.after, 6)["algo"])
        print("\n[M2 3.3] Keep source vs stream-0 unchanged child, 8 blocks: max diff %.1e; "
              "live control (time limit 7) differing elements %d" % (worst, live))
        self.assertGreater(live, 0)

    def test_refusals(self):
        g = self.g
        bad = [Keep()] * 64
        bad[1] = Child(src=2)
        bad[2] = Child(src=0)
        with self.assertRaises(ValueError):
            g.fork(self.cont, bad)                       # a source that is not Keep()
        mid, _ = g.run_segment(self.cont, 3)
        with self.assertRaises(ValueError):
            g.fork(mid, [Keep()] * 64)                   # not an update boundary
        g.fork(mid, [Keep()] * 64, allow_mid_rollout=True)


class TestKelvinForkStreams(unittest.TestCase):
    """Kelvin's spec 3.1 / 12 item 1 (work order M2, section 3 items 1 and 2).  One source
    (lane 0) and its children in the 8-lane layout of the spec: stream 0 children with and
    without a setting change, and stream 1 children with and without one.

      item 1  children of ONE fork from ONE source with stream=1 share one stream: each one's
              key is bit for bit fold_in(the source's key at the fork, 1), the keys stay equal
              whatever their settings, and children with equal settings are identical in
              every leaf of the state after the segment;
      item 2  the source forked again at the next segment end gives its stream=1 children a
              DIFFERENT key (fold_in of the source's later key) and a different trajectory."""

    @classmethod
    def setUpClass(cls):
        cls.g = g = grid(8, n_envs=2)
        gs, _ = g.run_segment(g.init([100 + i for i in range(8)]), 2 * T)
        cls.plan = [Keep(),
                    Child(src=0, slots=dict(time_limit=7)),           # x + d_a, stream s1
                    Child(src=0, slots=dict(placebo=3.7)),            # x + d_b, stream s1
                    Child(src=0),                                     # x, stream s1
                    Child(src=0, stream=1),                           # x, stream s2
                    Child(src=0, stream=1),                           # x, stream s2
                    Child(src=0, stream=1, slots=dict(time_limit=7)),  # x + d_a, stream s2
                    Child(src=0, stream=1)]                           # x, stream s2
        cls.src_key1 = np.asarray(gs.core["algo"].rng[0])
        cls.f1, _ = g.fork(gs, cls.plan)
        cls.a1, _ = g.run_segment(cls.f1, 2 * T)                      # segment k+1
        cls.src_key2 = np.asarray(cls.a1.core["algo"].rng[0])
        cls.f2, _ = g.fork(cls.a1, cls.plan)                          # next segment end
        cls.a2, _ = g.run_segment(cls.f2, 2 * T)                      # segment k+2

    def test_stream1_children_share_one_stream(self):
        want = np.asarray(jax.random.fold_in(jnp.asarray(self.src_key1), 1))
        keys = np.asarray(self.f1.core["algo"].rng)
        for i in (4, 5, 6, 7):
            self.assertTrue(np.array_equal(keys[i], want),
                            "lane %d's key is not fold_in(source key, 1)" % i)
        self.assertTrue(np.array_equal(keys[3], self.src_key1), "stream 0 changed the key")
        self.assertFalse(np.array_equal(want, self.src_key1))
        after = np.asarray(self.a1.core["algo"].rng)
        for i in (5, 6, 7):
            self.assertTrue(np.array_equal(after[i], after[4]),
                            "lane %d left the shared stream during the segment" % i)
        worst = 0.0
        for i in (5, 7):
            d = S.bit_diff(lane(self.a1, 4), lane(self.a1, i))
            self.assertEqual(d["differing_elements"], 0, "stream-1 twin %d differs" % i)
            worst = max(worst, float(d["max_abs"]))
        live_stream = ndiff(lane(self.a1, 4)["algo"], lane(self.a1, 3)["algo"])
        live_setting = ndiff(lane(self.a1, 4)["algo"], lane(self.a1, 6)["algo"])
        print("\n[M2 3.1] keys == fold_in(source key at fork, 1): True for lanes 4-7; "
              "stream-1 twins (4, 5, 7) max diff over all state %.1e; live controls: "
              "stream 1 vs stream 0 %d, time limit 7 vs base on stream 1 %d differing elements"
              % (worst, live_stream, live_setting))
        self.assertGreater(live_stream, 0)
        self.assertGreater(live_setting, 0)

    def test_next_segment_stream1_is_a_new_stream(self):
        k1 = np.asarray(self.f1.core["algo"].rng[4])
        k2 = np.asarray(self.f2.core["algo"].rng[4])
        self.assertTrue(np.array_equal(
            k2, np.asarray(jax.random.fold_in(jnp.asarray(self.src_key2), 1))))
        self.assertFalse(np.array_equal(self.src_key1, self.src_key2),
                         "the source's key did not advance over a segment")
        self.assertFalse(np.array_equal(k1, k2),
                         "stream 1 at the next fork reuses the previous segment's key")
        n = ndiff(lane(self.a1, 4), lane(self.a2, 4))
        print("\n[M2 3.2] stream-1 child key at fork k+1 != at fork k+2: True; their "
              "segments' end states differ in %d elements" % n)
        self.assertGreater(n, 0, "the two segments' stream-1 children ran the same trajectory")


class TestEvalDoesNotTouch(unittest.TestCase):

    def test_eval_never_changes_training(self):
        g = grid(2, size=BIG)
        refset = ref_env(size=BIG)
        g0 = g.init([5, 6], slots=dict(time_limit=5))
        runs = {}
        for name, when in (("none", ()), ("every", (0, 1, 2)), ("first", (0,))):
            gs = g0
            for k in range(3):
                gs, _ = g.run_segment(gs, T)
                if k in when:
                    g.evaluate(gs, refset, mode="greedy", counter=k)
                    g.evaluate(gs, refset, mode="sample", counter=k)
            runs[name] = gs
        self.assertEqual(ndiff(core_of(runs["none"]), core_of(runs["every"])), 0)
        self.assertEqual(ndiff(core_of(runs["none"]), core_of(runs["first"])), 0)
        e1 = g.evaluate(runs["none"], refset, mode="sample", counter=3)
        e2 = g.evaluate(runs["none"], refset, mode="sample", counter=3)
        self.assertEqual(ndiff(tuple(e1), tuple(e2)), 0)
        # trained under time_limit=5, evaluated under the reference 250: failed episodes run
        # to 250 steps, so the mean is far above 5
        self.assertTrue(np.all(e1.mean_steps > 10), e1.mean_steps)


class TestForkSharesNoBuffer(unittest.TestCase):
    """K3 8: fork does not consume its input.  (a) No leaf of fork's output shares a device
    buffer with any leaf of its input (checked by buffer pointer, so it fails on CPU too,
    whether or not a backend actually reuses a donated buffer).  (b) Fork, run the children
    with donate=True, then run the source: it runs, and its result is bit for bit the result
    without the fork."""

    SEEDS = [0, 0, 1, 1]
    PLAN = [Keep(), Child(src=0, stream=1), Keep(), Child(src=2, slots=dict(time_limit=7))]

    def test_output_shares_no_buffer_with_input(self):
        def _buffer_ids(tree):                      # independent of session.py's own helper
            return {s.data.unsafe_buffer_pointer() for x in jax.tree.leaves(tree)
                    for s in x.addressable_shards}
        g = grid(4)
        gs, _ = g.run_segment(g.init(self.SEEDS), 2 * T)
        for plan in (self.PLAN, [Keep()] * 4):
            out, _ = g.fork(gs, plan)
            ins = jax.tree.leaves(gs.core)
            outs = jax.tree.leaves(out.core)
            self.assertEqual(len(ins), len(outs))
            pin = _buffer_ids(gs.core)
            shared = [jax.tree_util.keystr(p) for p, x in
                      jax.tree_util.tree_flatten_with_path(out.core)[0]
                      if _buffer_ids(x) & pin or any(x is y for y in ins)]
            self.assertEqual(shared, [], "fork output shares buffers with its input")
            self.assertEqual(len(_buffer_ids(out.core)), len(outs), "output leaves share")
        print("\n[K3 fork buffers] %d leaves in, %d out, 0 shared (two plans)" % (len(ins), len(outs)))
        # the check itself: a state that hands a leaf through is caught
        bad = dict(out.core, it=gs.core["it"])
        self.assertTrue(_buffer_ids(bad) & _buffer_ids(gs.core), "the check cannot fail")

    def test_run_children_with_donate_then_source(self):
        g = Grid(PPOCatAdapter(), env(), n_lanes=4, n_envs=4, hp=dict(HP), donate=True)
        base = lambda: g.run_segment(g.init(self.SEEDS), 2 * T)[0]
        ref, _ = g.run_segment(base(), 2 * T)              # no fork
        ref = jax.tree.map(np.asarray, ref.core)
        gs = base()
        kids, _ = g.fork(gs, self.PLAN)
        kids, _ = g.run_segment(kids, 2 * T)                 # consumes kids, not gs
        src, _ = g.run_segment(gs, 2 * T)
        d = ndiff(ref, jax.tree.map(np.asarray, src.core))
        live = ndiff(ref["algo"], jax.tree.map(np.asarray, kids.core["algo"]))
        print("\n[K3 fork, donated children, then source] source vs no fork: %d elements differ; "
              "live control (children vs source grid): %d" % (d, live))
        self.assertEqual(d, 0, "the source after fork + donated children differs from no fork")
        self.assertGreater(live, 0, "live control: the children must differ from the source grid")


class TestCadence(unittest.TestCase):

    def test_once_per_rollout(self):
        g = grid(2, rollout_len=16)
        gs, snap = g.run_segment(g.init([0, 1]), 64)
        self.assertEqual(snap.updates, 4)
        self.assertEqual(np.asarray(gs.core["algo"].n_updates).tolist(), [4, 4])
        gs, snap = g.run_segment(gs, 15)
        self.assertEqual(snap.updates, 4)
        gs, snap = g.run_segment(gs, 1)
        self.assertEqual(snap.updates, 5)


KELVIN = dict(gamma=1.0, clip_vloss=False)      # Kelvin's ppo_cat settings (their spec 2)


class TestShapingTracedGammaOne(unittest.TestCase):
    """K3 1(b): the shaping weight passed per lane vs compiled in, under gamma = 1 and value
    clipping off, bit for bit over the whole grid state; a live control must differ."""

    VALUES = (0.0, 0.02, 0.1, 0.2, -0.0)

    def test_shaping_weight_traced_vs_folded(self):
        out, report = {}, []
        for w in self.VALUES:
            g_in = grid(2, n_envs=16, **KELVIN)
            g_fold = grid(2, n_envs=16, fold_slots={"shaping_weight": w}, **KELVIN)
            sl = {"shaping_weight": w}
            a, sa = g_in.run_segment(g_in.init([3, 4], slots=sl), 48)
            b, _ = g_fold.run_segment(g_fold.init([3, 4], slots=sl), 48)
            self.assertEqual(sa.updates, 6)
            d = S.bit_diff(core_of(a), core_of(b))
            report.append((w, d["differing_elements"]))
            out[repr(w) + str(np.signbit(w))] = a
        print("\n[K3 shaping traced vs folded, gamma=1, no value clip] %s" % report)
        for w, n in report:
            self.assertEqual(n, 0, "shaping_weight=%r: %d elements differ" % (w, n))
        n = ndiff(core_of(out["0.0False"])["algo"], core_of(out["0.1False"])["algo"])
        self.assertGreater(n, 0, "live control: shaping 0 vs 0.1 did not reach training")
        print("[K3 shaping live control] 0.0 vs 0.1: %d algorithm-state elements differ" % n)


class _NoMetrics(PPOCatAdapter):
    """ppo_cat whose update returns no metrics at all (the compiler drops their arithmetic)."""

    def update(self, state, pool, hp_traced=None):
        return super().update(state, pool, hp_traced)[0], {}

    def metrics_schema(self):
        return {}


class TestMetricsDoNotTouchTraining(unittest.TestCase):
    """K3 3 and 7(a): the per-lane metrics (pre-clip global gradient norm, value loss, policy
    loss, entropy, ...) and the per-update history of one segment, with or without: every
    leaf of the training state bit for bit the same."""

    SEGS = (5, 27, 16)           # 0, 4 and 2 updates at rollout_len 8

    @classmethod
    def setUpClass(cls):
        def mk(algo, n):
            h = dict(HP, **KELVIN)
            return Grid(algo, env(), n_lanes=4, n_envs=4, hp=h, per_update_metrics=n)
        cls.g_hist, cls.g_last, cls.g_none = mk(PPOCatAdapter(), 4), mk(PPOCatAdapter(), 0), \
            mk(_NoMetrics(), 0)
        seeds = [0, 1, 1, 2]
        cls.runs = {}
        for name, g in (("hist", cls.g_hist), ("last", cls.g_last), ("none", cls.g_none)):
            gs, snaps = g.init(seeds), []
            for n in cls.SEGS:
                gs, s = g.run_segment(gs, n)
                snaps.append(s)
            cls.runs[name] = (gs, snaps)

    @staticmethod
    def training(gs):
        return {k: v for k, v in gs.core.items() if k != "metrics"}

    def test_training_state_identical(self):
        h, l, n = (self.runs[k][0] for k in ("hist", "last", "none"))
        self.assertEqual(ndiff(core_of(h), core_of(l)), 0, "history buffer changed the state")
        self.assertEqual(ndiff(self.training(h), self.training(n)), 0,
                         "recording the metrics changed training")
        self.assertEqual(set(n.core["metrics"]), set())
        self.assertEqual(int(h.core["updates"]), 6)
        live = self.g_last.run_segment(self.g_last.init([0, 1, 1, 3]), 48)[0]
        self.assertGreater(ndiff(self.training(live), self.training(l)), 0, "live control")

    def test_metrics_present_per_lane(self):
        gs, snaps = self.runs["last"]
        m = snaps[-1].metrics
        for k in ("grad_norm", "v_loss", "pg_loss", "entropy"):
            self.assertIn(k, m)
            self.assertEqual(m[k].shape, (4,), k)
            self.assertTrue(np.all(np.isfinite(m[k])), k)
        self.assertTrue(np.all(m["grad_norm"] > 0))
        self.assertEqual(S.bit_diff(m["grad_norm"][1], m["grad_norm"][2])["differing_elements"], 0)
        self.assertGreater(S.bit_diff(m["grad_norm"][0], m["grad_norm"][3])["differing_elements"], 0)
        self.assertIsNone(snaps[-1].metrics_per_update)

    def test_history_shape_and_values(self):
        _, snaps = self.runs["hist"]
        self.assertEqual([s.metrics_per_update["grad_norm"].shape for s in snaps],
                         [(0, 4), (4, 4), (2, 4)])
        for s in snaps:
            self.assertEqual(set(s.metrics_per_update), set(PPOCatAdapter().metrics_schema()))
            if len(s.metrics_per_update["grad_norm"]):
                last = {k: v[-1] for k, v in s.metrics_per_update.items()}
                self.assertEqual(S.bit_diff(last, s.metrics)["differing_elements"], 0)
        hist = {k: np.concatenate([s.metrics_per_update[k] for s in snaps]) for k in snaps[0].metrics}
        # one update per segment on the grid without history: its last-update metrics, in order
        g = self.g_last
        gs, rows = g.init([0, 1, 1, 2]), []
        for _ in range(6):
            gs, s = g.run_segment(gs, T)
            rows.append(s.metrics)
        one_by_one = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        self.assertEqual(S.bit_diff(hist, one_by_one)["differing_elements"], 0)
        self.assertGreater(S.bit_diff(hist["v_loss"][0], hist["v_loss"][5])["differing_elements"], 0)
        print("\n[K3 per-update metrics] shapes %s; grad_norm lane 0 by update %s"
              % ([s.metrics_per_update["grad_norm"].shape for s in snaps],
                 np.round(hist["grad_norm"][:, 0], 4).tolist()))

    def test_too_many_updates_refused(self):
        g = self.g_hist
        gs = g.init([0, 1, 1, 2])
        self.assertEqual(g.updates_in(0, 40), 5)
        self.assertEqual(g.updates_in(3, 5), 1)
        self.assertEqual(g.updates_in(8, 7), 0)
        with self.assertRaises(ValueError):
            g.run_segment(gs, 40)
        gs, s = g.run_segment(gs, 32)
        self.assertEqual(s.metrics_per_update["entropy"].shape, (4, 4))


class _BytePolicy(PPOCatAdapter):
    """ppo_cat whose EVALUATION action is (sum of the observation bytes + lane offset) % 3, an
    integer rule, so a rollout written by hand reproduces it exactly whatever the batch shape.
    The offset is the lane's n_updates (set per lane by the test)."""

    def act(self, state, obs_batch, rng, mode, hp_traced=None):
        if mode in (MODE_EVAL_DET, MODE_EVAL_STOCH):
            s = jnp.sum(obs_batch.astype(jnp.int32), axis=-1) + state.n_updates
            return (s % 3).astype(jnp.int32)
        return super().act(state, obs_batch, rng, mode, hp_traced)


class _CountSampling(E.MazePoolEnv):
    """maze_pool sampling its task as before K3: no prepare_slots, and on every reset the
    count sum(cumsum(weights) <= r) over all P tasks."""

    prepare_slots = None

    def reset_s(self, rng, slots):
        k_task, _ = jax.random.split(rng)
        r = S.draw24(k_task)
        cdf = jnp.cumsum(jnp.asarray(slots["task_weights"]).astype(jnp.int32))
        idx = jnp.sum((cdf <= r.astype(jnp.int32)).astype(jnp.int32))
        return self._start(idx, r, slots)


class TestBinarySearchSameTraining(unittest.TestCase):
    """K3 9: training with the binary-search draw (task_cdf once per segment) is bit for bit
    training with the old per-reset count, whole grid state, under weights with zero-weight
    tasks, and with the weights passed per lane or compiled in."""

    def test_same_state(self):
        P = 8
        w_zero = S.quantize_weights([0, 3, 0, 0, 1, 1, 0, 5])
        out = {}
        for name, cls in (("search", E.MazePoolEnv), ("count", _CountSampling)):
            for fold in (False, True):
                e = cls(pool_levels(0, P), max_height=5, max_width=5)
                g = Grid(PPOCatAdapter(), e, n_lanes=4, n_envs=8, hp=dict(HP, **KELVIN),
                         fold_slots={"task_weights": w_zero} if fold else ())
                sl = [dict(task_weights=w_zero)] * 4 if fold else \
                    [dict(task_weights=w_zero), dict(task_weights=SKEWED), None,
                     dict(task_weights=w_zero, time_limit=9)]
                gs = g.init([0, 1, 2, 3], slots=sl)
                for n in (5, 19, 24):
                    gs, snap = g.run_segment(gs, n)
                out[(name, fold)] = (core_of(gs), snap.acc)
        for fold in (False, True):
            d = ndiff(out[("search", fold)][0], out[("count", fold)][0])
            self.assertEqual(d, 0, "fold=%s: %d elements differ" % (fold, d))
        te = out[("search", False)][1]["task_episodes"]
        self.assertEqual(int(te[3][[0, 2, 3, 6]].sum()), 0, "a zero-weight task was drawn")
        self.assertGreater(int(te[3].sum()), 0)
        live = ndiff(out[("search", False)][0]["algo"], out[("search", True)][0]["algo"])
        self.assertGreater(live, 0, "live control: other weights must change training")
        print("\n[K3 binary search vs count, 48 iterations, 4 lanes] 0 elements differ (weights "
              "passed and folded); task episodes lane 3 %s; live control %d" % (te[3].tolist(), live))


class TestFailEndDistance(unittest.TestCase):
    """K3 4: evaluation reports, per lane and task, the distance from where a FAILED episode
    ended to the goal cell; NaN where the task was solved."""

    @classmethod
    def setUpClass(cls):
        cls.ref = ref_env()
        g = Grid(_BytePolicy(), env(), n_lanes=3, n_envs=4, hp=dict(HP, **KELVIN))
        gs = g.init([0, 1, 2])
        algo = gs.core["algo"]
        gs.core = dict(gs.core, algo=algo._replace(n_updates=jnp.asarray([0, 1, 2], jnp.int32)))
        cls.g, cls.gs = g, gs

    def by_hand(self, offset):
        """Every task, the byte rule, the reference slots: -> per task the distance where the
        episode ended, or None when it succeeded."""
        ref = self.ref
        sl = {k: jnp.asarray(v) for k, v in ref.reference_slots().items()}
        TL = int(sl["time_limit"])

        def one(t):
            st, obs = ref.reset_task(jax.random.PRNGKey(0), t, sl)

            def body(c, _):
                st, obs, seen, endpos, succ = c
                a = (jnp.sum(obs.astype(jnp.int32)) + offset) % 3
                st, obs, r, d, info = ref.step_s(st, a, sl)
                new = jnp.logical_and(~seen, d > 0.5)
                endpos = jnp.where(new, st.maze.agent_pos, endpos)
                succ = jnp.where(new, info["success"], succ)
                return (st, obs, jnp.logical_or(seen, new), endpos, succ), None
            init = (st, obs, jnp.bool_(False), st.maze.agent_pos, jnp.bool_(False))
            (_, _, seen, endpos, succ), _ = jax.lax.scan(body, init, None, length=TL)
            return seen, endpos, succ
        seen, endpos, succ = (np.asarray(x) for x in
                              jax.jit(jax.vmap(one))(jnp.arange(ref.n_tasks, dtype=jnp.int32)))
        self.assertTrue(seen.all())
        goal = E._level_arrays(ref.levels)["goal_pos"].astype(int)
        d = np.abs(endpos.astype(int) - goal).sum(axis=1)
        return [None if s else int(x) for s, x in zip(succ, d)]

    def test_greedy_matches_a_hand_rollout(self):
        ev = self.g.evaluate(self.gs, self.ref)
        f = ev.fail_end_distance
        self.assertEqual(f.shape, (3, self.ref.n_tasks))
        self.assertTrue(np.array_equal(np.isnan(f), ev.per_task_success == 1.0))
        for lane in range(3):
            got = [None if np.isnan(x) else int(x) for x in f[lane]]
            self.assertEqual(got, self.by_hand(lane), "lane %d" % lane)
        self.assertTrue(np.any(~np.isnan(f)), "no failed episode to measure")
        self.assertTrue(np.any(np.isnan(f)), "no solved task: NaN case untested")
        print("\n[K3 fail end distance, byte rule] %s"
              % np.where(np.isnan(f), -1, f).astype(int).tolist())

    def test_sampled_episodes_and_no_hook(self):
        g = grid(3, **KELVIN)
        gs, _ = g.run_segment(g.init([0, 1, 2]), 2 * T)
        ev = g.evaluate(gs, self.ref, episodes_per_task=3, mode="sample", counter=1)
        f = ev.fail_end_distance
        self.assertEqual(f.shape, (3, self.ref.n_tasks))
        self.assertTrue(np.array_equal(np.isnan(f), ev.per_task_success == 1.0))
        self.assertTrue(np.all(f[~np.isnan(f)] >= 1.0))     # the agent never stands on the goal
        plain = ref_env()
        plain.goal_distance = None
        self.assertIsNone(g.evaluate(gs, plain).fail_end_distance)


class _K3Shaping(E.MazePoolEnv):
    """maze_pool's step as K3 wrote it (work order K3, commit c62e48e): the undiscounted
    integer form d(s) - d(s') * (1 - done); it ignores shaping_gamma."""

    def step_s(self, state, action, slots):
        M = self._M
        a = jnp.reshape(action, ()).astype(jnp.int32)
        old = state.maze
        new, goal = M.step_agent(old, a, self.max_height, self.max_width)
        new = new.replace(time=old.time + 1)
        timeout = new.time >= slots["time_limit"]
        done = jnp.logical_or(goal, timeout)
        new = new.replace(terminal=done)
        d_old = self._dist(old.agent_pos, old.goal_pos)
        d_new = self._dist(new.agent_pos, new.goal_pos)
        d_phi = d_old - d_new * (1 - done.astype(jnp.int32))
        reward = (jnp.where(goal, slots["success_reward"], jnp.float32(0.0))
                  + slots["shaping_weight"] * d_phi.astype(jnp.float32))
        info = {"success": goal, "timeout": jnp.logical_and(timeout, jnp.logical_not(goal)),
                "task_index": state.task}
        return (E.MazePoolState(maze=new, task=state.task, draw=state.draw),
                self._obs(new, slots["time_limit"]), reward.astype(jnp.float32),
                done.astype(jnp.float32), info)


class _TracedGamma(PPOCatAdapter):
    """ppo_cat declaring gamma TRACED, only to drive the runner's per-lane filling of a slot
    that follows a traced hyperparameter (its update still uses the static gamma)."""

    def hp_schema(self):
        from vmaxrl.api import TRACED
        d = super().hp_schema()
        d["gamma"] = TRACED
        return d


class TestShapingGammaFollowsLearner(unittest.TestCase):
    """K4 7: maze_pool's shaping_gamma has one source, the learner's gamma.  Grid fills it per
    lane (static gamma, and a traced gamma at init, run_segment and fork); a value set by hand
    that differs from the learner's is refused before running on every lane, naming the
    lanes; with gamma = 1 training is K3's, every leaf bit for bit."""

    W = [0.1, 0.25, -0.0, 0.0]

    def test_gamma_one_same_training_as_k3(self):
        out = {}
        for name, cls in (("K4", E.MazePoolEnv), ("K3", _K3Shaping)):
            for gamma in (1.0, 0.99):
                e = cls(pool_levels(0, 8), max_height=5, max_width=5)
                g = Grid(PPOCatAdapter(), e, n_lanes=4, n_envs=8,
                         hp=dict(HP, gamma=gamma, clip_vloss=False))
                gs = g.init([0, 1, 2, 3], slots=[dict(shaping_weight=w) for w in self.W])
                for n in (5, 19, 24):
                    gs, _ = g.run_segment(gs, n)
                out[(name, gamma)] = core_of(gs)
        d = ndiff(out[("K4", 1.0)], out[("K3", 1.0)])
        live = ndiff(out[("K4", 0.99)]["algo"], out[("K3", 0.99)]["algo"])
        print("\n[K4 shaping gamma 1 vs K3's form, 4 lanes x 8 envs, 48 iterations, w %s] %d "
              "elements differ; live control (learner gamma 0.99, K4 vs K3 form) %d"
              % (self.W, d, live))
        self.assertEqual(d, 0, "gamma = 1 must be K3's training bit for bit")
        self.assertGreater(live, 0, "live control: the discount must reach training")
        sg = np.asarray(out[("K4", 0.99)]["slots"]["shaping_gamma"])
        self.assertTrue(np.all(sg == np.float32(0.99)), sg)

    def test_filled_from_a_static_gamma(self):
        for gamma in (0.99, 1.0, 0.9):
            g = grid(3, gamma=gamma)
            gs = g.init([0, 1, 2], slots=[None, dict(shaping_weight=0.2),
                                          dict(shaping_gamma=gamma)])  # set by hand, equal: kept
            got = np.asarray(gs.core["slots"]["shaping_gamma"])
            self.assertTrue(np.all(got == np.float32(gamma)), (gamma, got))
        gs, _ = g.run_segment(gs, 2, slots=[dict(shaping_weight=0.1), None, None])
        self.assertTrue(np.all(np.asarray(gs.core["slots"]["shaping_gamma"]) == np.float32(0.9)))
        kids, _ = g.fork(gs, [Keep(), Child(src=0, slots=dict(shaping_gamma=0.9)), Keep()],
                         allow_mid_rollout=True)
        self.assertTrue(np.all(np.asarray(kids.core["slots"]["shaping_gamma"]) == np.float32(0.9)))

    def test_filled_from_a_traced_gamma(self):
        g = Grid(_TracedGamma(), env(), n_lanes=4, n_envs=4, hp=dict(HP), traced_hp=("gamma",))
        gs = g.init([0, 1, 2, 3], hp=[dict(gamma=x) for x in (0.9, 0.95, 0.99, 1.0)],
                    slots=dict(shaping_weight=0.1))
        sg = lambda s: np.asarray(s.core["slots"]["shaping_gamma"]).tolist()
        self.assertEqual(sg(gs), np.float32([0.9, 0.95, 0.99, 1.0]).tolist())
        gs, _ = g.run_segment(gs, T, hp=[None, dict(gamma=0.5), None, None])
        self.assertEqual(sg(gs), np.float32([0.9, 0.5, 0.99, 1.0]).tolist())
        kids, _ = g.fork(gs, [Keep(), Keep(), Child(src=0, hp=dict(gamma=0.8)), Keep()])
        self.assertEqual(sg(kids), np.float32([0.9, 0.5, 0.8, 1.0]).tolist())
        ok = g.init([0, 1, 2, 3], hp=dict(gamma=0.7), slots=dict(shaping_gamma=0.7,
                                                                 shaping_weight=0.1))
        self.assertEqual(sg(ok), np.float32([0.7] * 4).tolist())

    def test_a_conflicting_value_is_refused(self):
        """K4 resume b, ruling 2: a hand-set value that differs from the learner's is refused
        on EVERY lane, whether or not that lane's shaping_weight is 0."""
        g = grid(4)                                   # ppo_cat's default gamma, 0.99
        bad = [None, dict(shaping_gamma=0.9, shaping_weight=0.1), dict(shaping_gamma=0.5),
               dict(shaping_gamma=1.0, shaping_weight=0.3)]
        with self.assertRaises(ValueError) as cm:
            g.init([0, 1, 2, 3], slots=bad)
        msg = str(cm.exception)
        self.assertIn("[1, 2, 3]", msg)
        self.assertIn("shaping_gamma", msg)
        print("\n[K4 refusal] %s" % msg)
        with self.assertRaises(ValueError) as cm:      # shaping_weight 0 everywhere: refused too
            g.init([0, 1, 2, 3], slots=dict(shaping_gamma=0.5))
        self.assertIn("[0, 1, 2, 3]", str(cm.exception))
        g.init([0, 1, 2, 3], slots=dict(shaping_gamma=0.99, shaping_weight=0.1))   # equal: fine
        gs = g.init([0, 1, 2, 3])
        before = jax.tree.map(np.asarray, gs.core)
        with self.assertRaises(ValueError) as cm:
            g.run_segment(gs, T, slots=[None, None, dict(shaping_gamma=0.5, shaping_weight=0.2),
                                        None])
        self.assertIn("[2]", str(cm.exception))
        self.assertEqual(ndiff(before, jax.tree.map(np.asarray, gs.core)), 0)
        with self.assertRaises(ValueError) as cm:      # w = 0 on that lane
            g.run_segment(gs, T, slots=[dict(shaping_gamma=0.5), None, None, None])
        self.assertIn("[0]", str(cm.exception))
        self.assertEqual(ndiff(before, jax.tree.map(np.asarray, gs.core)), 0)
        with self.assertRaises(ValueError) as cm:      # w = 0 on the source
            g.fork(gs, [Keep(), Child(src=0, slots=dict(shaping_gamma=0.5)), Keep(), Keep()])
        self.assertIn("[1]", str(cm.exception))

    def test_not_foldable(self):
        """shaping_gamma is declared foldable=False and Grid refuses to compile it in.  The
        reason, measured on the relay CPU (jax 0.4.35): one environment step's reward with
        gamma 0.99 passed as a program input and the same value compiled in differ in the last
        bit on some steps (the compiler fuses gamma * d' and the subtraction into one
        multiply-add in one program and not in the other); the count is printed, not judged,
        since it depends on the backend."""
        with self.assertRaises(ValueError):
            grid(2, fold_slots=("shaping_gamma",))
        e = env()
        ref = {k: jnp.asarray(v) for k, v in e.reference_slots().items()}
        ref["shaping_weight"] = jnp.float32(0.1)
        acts = jnp.asarray(np.random.default_rng(0).choice([0, 1, 2, 2], (64, 40)), jnp.int32)

        def roll(sl, i, a):
            st, _ = e.reset_task(jax.random.PRNGKey(0), i, sl)

            def body(s, x):
                s2, _, r, _, _ = e.step_s(s, x, sl)
                return s2, r
            return jax.lax.scan(body, st, a)[1]
        tasks = jnp.arange(64) % 8
        passed = jax.jit(jax.vmap(lambda g, i, a: roll(dict(ref, shaping_gamma=g), i, a),
                                  in_axes=(None, 0, 0)))(jnp.float32(0.99), tasks, acts)
        folded = jax.jit(jax.vmap(lambda i, a: roll(dict(ref, shaping_gamma=jnp.float32(0.99)),
                                                    i, a)))(tasks, acts)
        d = S.bit_diff(passed, folded)
        print("\n[K4 shaping_gamma 0.99 passed vs compiled in, %s] %d of %d step rewards differ, "
              "max %.3e (the reason it is declared foldable=False)"
              % (jax.default_backend(), d["differing_elements"], passed.size, d["max_abs"]))
        self.assertLessEqual(d["max_abs"], 1e-6)


# ======================================================================================
# The convolutional torso (work order K4): the runner's guarantees, as K2 checked the MLP.
# ======================================================================================
CNN = dict(torso="cnn")


def cnn_grid(L, n_envs=4, traced_hp=(), donate=False, **hp):
    h = dict(HP, **CNN)
    h.update(hp)
    return Grid(PPOCatAdapter(), env(), n_lanes=L, n_envs=n_envs, hp=h, traced_hp=traced_hp,
                donate=donate)


class TestCnnGuarantees(unittest.TestCase):
    """K4 2: on torso="cnn" (separate torsos, the default; shared where noted), every leaf bit
    for bit: TWIN and a changed neighbour (gate I), the same configuration run twice, fork
    (control, unchanged child, streams, no buffer shared with the input, donated children then
    the source), save/load, evaluation keys taken from each lane's seed; and the traced
    hyperparameters passed vs folded after the first update (gate S-b, bound 1e-6, matmul
    precision "highest" on GPU).  Each equality has a live control."""

    def test_twin_neighbour_and_rerun(self):
        for share in (False, True):
            g = cnn_grid(4, share_torso=share)
            a, _ = g.run_segment(g.init([1, 1, 2, 3]), 3 * T)
            self.assertEqual(ndiff(lane(a, 0), lane(a, 1)), 0, "TWIN lanes differ (%s)" % share)
            self.assertGreater(ndiff(lane(a, 0), lane(a, 2)), 0)
            b, _ = g.run_segment(g.init([1, 9, 9, 9], slots=[None, dict(time_limit=9),
                                                             dict(shaping_weight=0.3),
                                                             dict(task_weights=SKEWED)]), 3 * T)
            self.assertEqual(ndiff(lane(a, 0), lane(b, 0)), 0, "lane 0 moved with its neighbours")
            g2 = cnn_grid(4, share_torso=share)
            c, _ = g2.run_segment(g2.init([1, 1, 2, 3]), 3 * T)
            self.assertEqual(ndiff(core_of(a), core_of(c)), 0, "rerun differs (%s)" % share)
            print("\n[K4 cnn share=%s] TWIN 0, neighbour 0, rerun 0 elements differ; live "
                  "(seed 1 vs 2) %d" % (share, ndiff(lane(a, 0), lane(a, 2))))
        o = Grid(PPOCatAdapter(), env(), n_lanes=4, n_envs=4, hp=dict(HP, onehot_obs=True))
        x, _ = o.run_segment(o.init([1, 1, 2, 3]), 3 * T)
        self.assertEqual(ndiff(lane(x, 0), lane(x, 1)), 0, "TWIN, MLP with one-hot input")

    def test_fork(self):
        g = cnn_grid(4)
        gs, _ = g.run_segment(g.init([5, 5, 6, 6]), 2 * T)
        plan = [Keep(), Child(src=0), Keep(), Child(src=2, stream=1)]
        forked, _ = g.fork(gs, plan)
        cont, _ = g.run_segment(gs, 2 * T)
        after, _ = g.run_segment(forked, 2 * T)
        self.assertEqual(ndiff(lane(cont, 0), lane(after, 0)), 0, "control at its own index")
        self.assertEqual(ndiff(lane(cont, 0), lane(after, 1)), 0, "unchanged child elsewhere")
        self.assertEqual(ndiff(lane(cont, 2), lane(after, 2)), 0)
        live = ndiff(lane(after, 2)["algo"], lane(after, 3)["algo"])
        self.assertGreater(live, 0, "live control: stream 1 must differ")
        pin = S_buffers(gs.core)
        shared = [jax.tree_util.keystr(p) for p, x in
                  jax.tree_util.tree_flatten_with_path(forked.core)[0] if S_buffers(x) & pin]
        self.assertEqual(shared, [], "fork output shares buffers with its input")
        print("\n[K4 cnn fork] control 0, unchanged child 0; stream-1 child vs source %d; "
              "buffers shared with the input: %d" % (live, len(shared)))

    def test_fork_donated_children_then_source(self):
        g = cnn_grid(4, donate=True)
        seeds = [0, 0, 1, 1]
        plan = [Keep(), Child(src=0, stream=1), Keep(), Child(src=2, slots=dict(time_limit=7))]
        base = lambda: g.run_segment(g.init(seeds), 2 * T)[0]
        ref, _ = g.run_segment(base(), 2 * T)
        ref = jax.tree.map(np.asarray, ref.core)
        gs = base()
        kids, _ = g.fork(gs, plan)
        kids, _ = g.run_segment(kids, 2 * T)
        src, _ = g.run_segment(gs, 2 * T)
        d = ndiff(ref, jax.tree.map(np.asarray, src.core))
        live = ndiff(ref["algo"], jax.tree.map(np.asarray, kids.core["algo"]))
        print("\n[K4 cnn fork, donated children, then source] vs no fork %d; live %d" % (d, live))
        self.assertEqual(d, 0)
        self.assertGreater(live, 0)

    def test_save_load_and_segments(self):
        g = cnn_grid(2)
        g0 = g.init([0, 1])
        a, _ = g.run_segment(g0, 3 * T)
        b, _ = g.run_segment(g0, T)
        blob = g.save(b)
        b2 = g.load(blob, like=g0)
        self.assertEqual(ndiff(core_of(b), core_of(b2)), 0, "save/load round trip")
        b2, _ = g.run_segment(b2, 2 * T)
        self.assertEqual(ndiff(core_of(a), core_of(b2)), 0, "run, save, load, run")
        self.assertGreater(ndiff(core_of(a), core_of(g.run_segment(g0, 2 * T)[0])), 0)
        print("\n[K4 cnn save/load] %d bytes; round trip 0, continued 0 elements differ"
              % len(blob))

    def test_evaluation_keys_follow_each_lane_seed(self):
        """Sampled evaluation, 3 episodes per task (K4 resume b, ruling 13: a wider margin for
        the live control): TWIN lanes agree; one lane evaluated under another seed moves, the
        other lanes do not."""
        from vmaxrl.session import GridState, LaneInfo
        EP = 3
        g = cnn_grid(4)
        gs, _ = g.run_segment(g.init([3, 3, 4, 5]), 2 * T)
        refset = ref_env()
        lane_of = lambda ev, i: tuple(None if x is None else np.asarray(x)[i] for x in ev)
        e = g.evaluate(gs, refset, episodes_per_task=EP, mode="sample", counter=2)
        self.assertEqual(ndiff(lane_of(e, 0), lane_of(e, 1)), 0, "TWIN eval")
        # lane 1's algorithm state (lane 0's twin) evaluated under seed 4 instead of 3: its
        # readings move, and no other lane's do
        swapped = GridState(gs.core, [gs.lanes[0], LaneInfo(seed=4), gs.lanes[2], gs.lanes[3]])
        e2 = g.evaluate(swapped, refset, episodes_per_task=EP, mode="sample", counter=2)
        for i in (0, 2, 3):
            self.assertEqual(ndiff(lane_of(e2, i), lane_of(e, i)), 0, i)
        moved = ndiff(lane_of(e2, 1), lane_of(e, 1))
        e3 = g.evaluate(gs, refset, episodes_per_task=EP, mode="sample", counter=3)
        live = ndiff(tuple(e3), tuple(e))
        n_read = sum(np.asarray(x)[1].size for x in e if x is not None)
        print("\n[K4 cnn evaluation keys, %d episodes per task] twin lanes 0 apart; seed changed "
              "on one lane: %d of that lane's %d readings moved, other lanes 0; another counter "
              "moves %d" % (EP, moved, n_read, live))
        self.assertGreater(moved, 0, "the evaluation key does not follow the lane's seed")
        self.assertGreater(live, 0)

    def test_traced_hp_after_first_update(self):
        with highest_off_cpu():
            for share in (False, True):
                g_t = cnn_grid(2, traced_hp=("ent_coef", "clip_coef"), share_torso=share)
                g_c = cnn_grid(2, share_torso=share)
                self.assertEqual(g_c.first_update_it, T)
                a, sa = g_t.run_segment(g_t.init([1, 2]), T)
                b, sb = g_c.run_segment(g_c.init([1, 2]), T)
                self.assertEqual((sa.updates, sb.updates), (1, 1))
                d = S.bit_diff(a.core["algo"], b.core["algo"])
                live, _ = g_t.run_segment(g_t.init([1, 2], hp={"ent_coef": 0.5}), T)
                lv = S.bit_diff(a.core["algo"].params, live.core["algo"].params)["max_abs"]
                print("\n[K4 cnn S-b share=%s, after iteration %d (the first update)] differing "
                      "%d, max %.3e; live (ent_coef 0.5) %.3e"
                      % (share, T, d["differing_elements"], d["max_abs"], lv))
                self.assertLessEqual(d["max_abs"], 1e-6, d)
                self.assertGreater(lv, 0)


def S_buffers(tree):
    """Device buffers of a pytree (pointer per shard); independent of session.py's helper."""
    return {s.data.unsafe_buffer_pointer() for x in jax.tree.leaves(tree)
            for s in x.addressable_shards}


class TestBookkeeping(unittest.TestCase):
    """The session's episode accounting against the engine's own post_step, captured from a
    real engine.run (through the executable-reuse hook) and driven with the same stream."""

    def capture_post_step(self):
        import tempfile
        from vmaxrl import engine, exe_reuse
        from vmaxrl.algos_ppo import PPOAdapter
        from vmaxrl.api import LaneSpec, RunCfg, Spec
        from vmaxrl.sinks import LocalDirSink

        class Toy:
            name = "toy"
            backing = "device"
            truncation_semantics = "termination_only"

            def specs(self):
                return Spec((3,)), Spec((1,), low=-1.0, high=1.0), 6, (-1.0, 1.0)

            def reset(self, rng):
                s = jax.random.uniform(rng, (3,))
                return s, s

            def step(self, st, a):
                return st, st, jnp.float32(0.0), jnp.float32(0.0), {}

            def describe(self):
                return "toy"

            def per_env_rss_bytes(self):
                return None

        got = {}

        class Cap:
            def wrap(self, f, name):
                got.setdefault(name, f)
                return f

            def config(self):
                return {"enabled": False}

            def records(self):
                return {}
        real = exe_reuse.from_option
        exe_reuse.from_option = lambda opt: Cap()
        try:
            d = tempfile.mkdtemp(prefix="vmaxrl_bk_")
            engine.run(PPOAdapter(), Toy(), LaneSpec(seeds=[0, 1]),
                       RunCfg(total_steps=16, n_envs_per_lane=4, eval_every=0,
                              log_every_iters=1000, allow_cpu=True, ckpt_policy="none"),
                       LocalDirSink(d, engine_ver="test"),
                       hp=dict(n_envs=4, rollout_len=2, n_minibatches=1, n_epochs=1,
                               hidden=(4,)), exe_reuse=True)
        finally:
            exe_reuse.from_option = real
        return got["post_step"]

    def test_same_counts_as_engine(self):
        post = self.capture_post_step()
        L, Ev, ep_len, steps = 2, 4, 6, 60
        r = np.random.default_rng(0)
        done = (r.random((steps, L * Ev)) < 0.15).astype(np.float32)
        rew = r.normal(size=(steps, L * Ev)).astype(np.float32)
        rew[r.random((steps, L * Ev)) < 0.03] = np.nan
        sie_e = jnp.zeros(L * Ev, jnp.int32)
        ep_e = jnp.zeros(L * Ev)
        ring, rpos = jnp.zeros((L, 101)), jnp.zeros((L,), jnp.int32)
        racc, sem = jnp.zeros((L,)), jnp.zeros((5,), jnp.int32)
        len_e = 0
        sie_s = jnp.zeros(L * Ev, jnp.int32)
        ep_s = jnp.zeros(L * Ev)
        acc = {k: jnp.int32(0) for k in ("episodes", "successes", "len_sum", "terminations",
                                         "boundaries", "runner_cuts", "timeouts",
                                         "nan_events")}
        acc["ret_sum"] = jnp.float32(0.0)
        bk = jax.jit(bookkeep, static_argnums=(7,))
        keys = jnp.stack([jax.random.PRNGKey(0)] * L)
        for t in range(steps):
            before = np.asarray(sie_e)
            out = post(jnp.zeros((L * Ev, 3)), jnp.zeros((L * Ev, 3)), jnp.asarray(rew[t]),
                       jnp.asarray(done[t]), sie_e, ep_e,
                       ring, rpos, racc, keys, sem)
            _, _, _, _, _, sie_e, ep_e, ring, rpos, racc, sem = out
            after = np.asarray(sie_e)
            len_e += int(((before + 1) * (after == 0)).sum())
            z = jnp.zeros(L * Ev, jnp.bool_)
            _, _, _, sie_s, ep_s, acc = bk(jnp.asarray(rew[t]), jnp.asarray(done[t]), z, z,
                                           sie_s, ep_s, acc, ep_len)
        sem = np.asarray(sem)
        mine = {k: int(v) for k, v in acc.items() if k != "ret_sum"}
        engine_counts = dict(episodes=int(np.asarray(rpos).sum()), len_sum=len_e,
                             terminations=int(sem[2]), boundaries=int(sem[0]),
                             nan_events=int(sem[3]))
        print("\n[bookkeeping] engine %s session %s" % (engine_counts, mine))
        for k, v in engine_counts.items():
            self.assertEqual(mine[k], v, k)
        self.assertTrue(np.array_equal(np.asarray(sie_s), np.asarray(sie_e)))
        self.assertGreater(engine_counts["boundaries"], 0)
        self.assertGreater(engine_counts["nan_events"], 0)


class TestReportsTruncatedAndResetDone(unittest.TestCase):
    """v0.2: Grid honours truncation_semantics='reports_truncated' (reads info['terminated']
    into the buffer and info['truncated'] into resets) and optionally passes reset_done to
    algo.pool_insert when algo.accepts_reset_done is True."""

    def test_reports_truncated_and_dual_mask(self):
        from vmaxrl.api import AlgoAdapter, EnvAdapter, Spec
        from vmaxrl.slots import SlotSpec

        class TruncEnv(EnvAdapter):
            backing = "device"
            truncation_semantics = "reports_truncated"

            def specs(self):
                return Spec((2,)), Spec((1,), low=-1.0, high=1.0), 10, (-1.0, 1.0)

            def describe(self):
                return "trunc_test"

            def slot_schema(self):
                return {"early_trunc": SlotSpec("early_trunc", "int32", (), 3)}

            def reset_s(self, rng, slots):
                return jnp.int32(0), jnp.zeros((2,), jnp.float32)

            def step_s(self, state, action, slots):
                nxt = state + jnp.int32(1)
                # Terminate on step 2 if action[0] > 0.5; otherwise early-truncate at slot step
                term = (nxt == 2) & (action[0] > 0.5)
                trunc = (nxt >= slots["early_trunc"]) & (~term)
                # Deliberately fold done = term | trunc to prove Grid reads info["terminated"]
                # verbatim rather than `done`.
                done = term | trunc
                obs = jnp.array([nxt.astype(jnp.float32), action[0]], jnp.float32)
                return nxt, obs, jnp.float32(1.0), done, {"terminated": term, "truncated": trunc}

        from typing import NamedTuple

        class _RecSt(NamedTuple):
            rng: jnp.ndarray

        class RecordAlgo(AlgoAdapter):
            name = "rec_trunc"
            accepts_reset_done = True

            def hp_schema(self):
                return {}

            def build(self, obs_spec, act_spec, hp):
                self._hp = dict(hp)
                self._ad = int(act_spec.shape[-1])

            def init(self, rng, obs_spec, act_spec, hp):
                return _RecSt(rng=rng)

            def make_pool(self, obs_spec, act_spec, hp, n_lanes):
                T = 6
                return dict(term=jnp.zeros((n_lanes, T, 2), jnp.float32),
                            r_done=jnp.zeros((n_lanes, T, 2), jnp.float32),
                            pos=jnp.zeros((n_lanes,), jnp.int32))

            def pool_insert(self, pool, obs, action, reward, next_obs, done, reset_done=None):
                p = pool["pos"]
                return dict(
                    term=pool["term"].at[p].set(done),
                    r_done=pool["r_done"].at[p].set(reset_done),
                    pos=(p + 1) % 6,
                )

            def min_pool_size(self):
                return 6

            def pool_size_after(self, total_env_steps):
                return int(total_env_steps)

            def learning_starts(self, hp):
                return 0

            def update_every_iters(self):
                return 6

            def act(self, state, obs_batch, rng, mode, hp_traced):
                # env 0 triggers termination (act=1.0), env 1 triggers truncation (act=0.0)
                return jnp.array([[1.0], [0.0]], jnp.float32)

            def update(self, state, pool, hp_traced):
                return state, {"n": jnp.sum(pool["r_done"])}

        g = Grid(RecordAlgo(), TruncEnv(), n_lanes=2, n_envs=2)
        gs = g.init([0, 1], slots=[{"early_trunc": 3}, {"early_trunc": 4}])
        gs, snap = g.run_segment(gs, 6)
        term = np.asarray(gs.core["pool"]["term"])      # (L=2, T=6, E=2)
        rdone = np.asarray(gs.core["pool"]["r_done"])   # (L=2, T=6, E=2)
        # Env 0 terminates every 2 steps (t=1, 3, 5): both term and reset_done are 1
        np.testing.assert_array_equal(term[0, :, 0], [0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(rdone[0, :, 0], [0, 1, 0, 1, 0, 1])
        # Env 1 never terminates (term all 0), but resets on truncation (lane 0: t=2,5; lane 1: t=3)
        np.testing.assert_array_equal(term[0, :, 1], [0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(rdone[0, :, 1], [0, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(term[1, :, 1], [0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(rdone[1, :, 1], [0, 0, 0, 1, 0, 0])

    def test_reports_truncated_missing_keys_refused(self):
        from vmaxrl.api import EnvAdapter, Spec

        class BadTruncEnv(EnvAdapter):
            backing = "device"
            truncation_semantics = "reports_truncated"
            def specs(self):
                return Spec((4,)), Spec((2,), low=-1.0, high=1.0), 10, (-1.0, 1.0)
            def describe(self):
                return "bad_trunc"
            def reset(self, rng):
                return jnp.int32(0), jnp.zeros((4,), jnp.float32)
            def step(self, state, action):
                return state + 1, jnp.zeros((4,), jnp.float32), jnp.float32(0.0), jnp.bool_(False), {}

        from vmaxrl.algos_ppo import PPOAdapter
        g = Grid(PPOAdapter(), BadTruncEnv(), n_lanes=1, n_envs=2,
                 hp=dict(rollout_len=4, n_minibatches=2, n_epochs=1, hidden=(8, 8)))
        gs = g.init([0])
        with self.assertRaises(KeyError) as cm:
            g.run_segment(gs, 4)
        self.assertIn("terminated", str(cm.exception))
        self.assertIn("truncated", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
