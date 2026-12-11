"""maze_pool (envs_taskpool.py): the task-pool maze and its six slots.

What is checked:
  * success: one step forward onto the goal gives reward == success_reward, done == 1,
    success == 1; moving around without reaching it gives reward 0.
  * the time limit is a failure: time_limit = 3 ends the episode at step 3 with success 0 and
    timeout 1; it is a slot, so another value moves the step it ends at.
  * shaping: a step that brings the agent one cell closer adds exactly shaping_weight.
  * shaping is potential-based with a zero potential at every end of an episode: on every
    level of a 13x13 pool, the shaping terms of one episode sum to w * d0 (d0 the start's
    Manhattan distance to the goal), for successful episodes (a shortest plan found by
    breadth-first search) and for episodes that run out of time (the plan cut one step short,
    and random actions); each step's term is f32(w) * f32(an integer) bit for bit.  Falsifier:
    the old difference-only form sums to w * (d0 - d_last) on the same episodes and fails.
  * discounted shaping (work order K4): with shaping_gamma = 0.99 (the learner's gamma), one
    episode's discounted shaping sum_t gamma^t w F_t is w * d0 within 1e-5 (float64 sum), on
    success and on timeout; K3's undiscounted terms with the same discount miss it
    (falsifier); shaping_gamma = 1 gives K3's expression bit for bit; the slot-free surface
    (reset/step) does not shape.
  * no time penalty: the success reward is the same on whichever step it is reached.
  * the placebo slot is read by nothing: any value gives bit-identical outputs.
  * pool sampling through reset_s follows the integer weights.
  * the reference set is generated apart from the training pool and an overlap is refused.
  * levels_from_arrays (the public way to build a level set from four arrays) gives the same
    level hashes as make_pool and as stack_levels(Level.from_str(...)), the same environment
    states, and refuses malformed levels.
  * observations: uint8, the declared size, full by default, partial on request, the
    remaining-steps byte only when asked for.
  * the carried maze behaves like jaxued==0.0.1 (positions, directions, goal, time, both
    observation images, and the unpenalised reward), step by step, where jaxued is installed;
    maze_pool's own reward (shaping 0) equals jaxued's with penalize_time=False on late
    successes, and jaxued's default (penalize_time=True) gives a different reward there.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import collections
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl import envs_taskpool as E
from vmaxrl import slots as S
from vmaxrl._vendor import jaxued_maze as M

FACING_GOAL = """
>G.
...
...
"""
FAR_FROM_GOAL = """
>..
...
..G
"""


def tiny_env(*strs, **kw):
    levels = E.stack_levels([M.Level.from_str(s) for s in strs])
    return E.MazePoolEnv(levels, max_height=3, max_width=3, **kw)


def slots_of(env, **over):
    s = env.reference_slots()
    for k, v in over.items():
        s[k] = env.slot_schema()[k].check(v)
    return {k: jnp.asarray(v) for k, v in s.items()}


class TestRewardAndTime(unittest.TestCase):

    def test_success(self):
        env = tiny_env(FACING_GOAL)
        sl = slots_of(env, success_reward=0.5)
        st, _ = env.reset_s(jax.random.PRNGKey(0), sl)
        st, obs, r, d, info = env.step_s(st, jnp.int32(M.Actions.forward), sl)
        self.assertEqual(float(r), 0.5)
        self.assertEqual(float(d), 1.0)
        self.assertTrue(bool(info["success"]))
        self.assertFalse(bool(info["timeout"]))

    def test_no_reward_without_goal(self):
        env = tiny_env(FAR_FROM_GOAL)
        sl = slots_of(env)
        st, _ = env.reset_s(jax.random.PRNGKey(0), sl)
        for a in (M.Actions.left, M.Actions.right, M.Actions.pickup):
            st, obs, r, d, info = env.step_s(st, jnp.int32(a), sl)
            self.assertEqual(float(r), 0.0)
            self.assertEqual(float(d), 0.0)

    def test_time_limit_is_a_failure(self):
        env = tiny_env(FAR_FROM_GOAL)
        for tl in (3, 5):
            sl = slots_of(env, time_limit=tl)
            st, _ = env.reset_s(jax.random.PRNGKey(0), sl)
            for t in range(1, tl + 1):
                st, obs, r, d, info = env.step_s(st, jnp.int32(M.Actions.left), sl)
                self.assertEqual(float(d), 1.0 if t == tl else 0.0, "tl=%d t=%d" % (tl, t))
            self.assertFalse(bool(info["success"]))
            self.assertTrue(bool(info["timeout"]))
            self.assertEqual(float(r), 0.0)

    def test_time_limit_bounds(self):
        env = tiny_env(FAR_FROM_GOAL, max_time_limit=40)
        with self.assertRaises(ValueError):
            env.slot_schema()["time_limit"].check(41)
        self.assertEqual(env.specs()[2], 41)          # the runner's cap is never reached

    def test_shaping(self):
        env = tiny_env(FAR_FROM_GOAL)
        sl = slots_of(env, shaping_weight=0.25)
        st, _ = env.reset_s(jax.random.PRNGKey(0), sl)
        st, obs, r, d, info = env.step_s(st, jnp.int32(M.Actions.forward), sl)  # (0,0)->(1,0)
        self.assertEqual(float(r), np.float32(0.25) * np.float32(1.0))
        st, obs, r, d, info = env.step_s(st, jnp.int32(M.Actions.left), sl)     # turn: no move
        self.assertEqual(float(r), 0.0)

    def test_no_time_penalty(self):
        """jaxued's penalize_time is not carried: the success reward does not shrink with the
        step it is reached on, whatever the time limit."""
        env = tiny_env(FACING_GOAL)
        for tl, turns in ((3, 0), (5, 2), (250, 2), (250, 20)):
            sl = slots_of(env, time_limit=tl, success_reward=0.75)
            st, _ = env.reset_s(jax.random.PRNGKey(0), sl)
            for k in range(turns):          # left/right pairs: back to facing the goal
                a = M.Actions.left if k % 2 == 0 else M.Actions.right
                st, obs, r, d, info = env.step_s(st, jnp.int32(a), sl)
                self.assertEqual(float(d), 0.0)
            st, obs, r, d, info = env.step_s(st, jnp.int32(M.Actions.forward), sl)
            self.assertTrue(bool(info["success"]), (tl, turns))
            self.assertEqual(float(r), 0.75, "success reward at step %d, time limit %d"
                             % (turns + 1, tl))


VEC = ((1, 0), (0, 1), (-1, 0), (0, -1))     # jaxued's DIR_TO_VEC: right, down, left, up


def shortest_plan(a, i):
    """Breadth-first search over (x, y, direction) with left/right/forward: the shortest
    action list that ends with the forward step into the goal (success), or None."""
    wm = a["wall_map"][i]
    H, W = wm.shape
    gx, gy = (int(v) for v in a["goal_pos"][i])
    start = (int(a["agent_pos"][i][0]), int(a["agent_pos"][i][1]), int(a["agent_dir"][i]))
    prev = {start: None}
    q = collections.deque([start])
    while q:
        s = q.popleft()
        x, y, d = s
        fx, fy = x + VEC[d][0], y + VEC[d][1]
        if (fx, fy) == (gx, gy):
            acts, cur = [int(M.Actions.forward)], s
            while prev[cur] is not None:
                cur, act = prev[cur]
                acts.append(act)
            return acts[::-1]
        nxt = [((x, y, (d - 1) % 4), int(M.Actions.left)), ((x, y, (d + 1) % 4), int(M.Actions.right))]
        if 0 <= fx < W and 0 <= fy < H and not wm[fy, fx]:
            nxt.append(((fx, fy, d), int(M.Actions.forward)))
        for n, act in nxt:
            if n not in prev:
                prev[n] = (s, act)
                q.append(n)
    return None


class TestShapingPotential(unittest.TestCase):
    """F = w * (phi(s') * (1 - done) - phi(s)), phi = -d: one episode's shaping sums to w*d0."""

    N = 250                  # actions per episode array (the reference time limit)
    NOOP = int(M.Actions.done)

    @classmethod
    def setUpClass(cls):
        cls.levels = E.make_pool(3, 32)
        cls.a = E._level_arrays(cls.levels)
        cls.env = E.MazePoolEnv(cls.levels)
        cls.plans = [shortest_plan(cls.a, i) for i in range(32)]

        env = cls.env

        def rollout(idx, acts, sl):
            st, _ = env.reset_task(jax.random.PRNGKey(0), idx, sl)

            def body(st, act):
                st2, o, r, d, info = env.step_s(st, act, sl)
                return st2, (r, d, info["success"], info["timeout"], st2.maze.agent_pos)
            return jax.lax.scan(body, st, acts)[1]
        cls.roll = staticmethod(jax.jit(jax.vmap(rollout)))

    def d0(self, i):
        a = self.a
        return int(abs(int(a["agent_pos"][i][0]) - int(a["goal_pos"][i][0]))
                   + abs(int(a["agent_pos"][i][1]) - int(a["goal_pos"][i][1])))

    def episodes(self, idx, acts, time_limits, w):
        """Run one episode per row; -> list of (level, outcome, rewards, k, d_trace)."""
        n = len(idx)
        sl = slots_of(self.env, success_reward=0.0, shaping_weight=w)
        sl = {k: jnp.broadcast_to(v, (n,) + v.shape) for k, v in sl.items()}
        sl["time_limit"] = jnp.asarray(time_limits, jnp.int32)
        r, d, s, t, pos = (np.asarray(x) for x in self.roll(jnp.asarray(idx, jnp.int32),
                                                           jnp.asarray(acts, jnp.int32), sl))
        out = []
        for row, i in enumerate(idx):
            end = int(np.argmax(d[row] > 0.5))
            self.assertGreater(d[row, end], 0.5, "level %d: the episode did not end" % i)
            g = self.a["goal_pos"][i].astype(np.int64)
            dist = [self.d0(i)] + [int(abs(int(p[0]) - g[0]) + abs(int(p[1]) - g[1]))
                                   for p in pos[row, :end + 1]]
            k = [dist[j] - dist[j + 1] for j in range(end)] + [dist[end]]
            outcome = "success" if s[row, end] else ("timeout" if t[row, end] else "?")
            out.append((i, outcome, r[row, :end + 1], k, dist))
        return out

    def check(self, eps, w, want_outcome):
        old_form_failed = 0
        for i, outcome, rew, k, dist in eps:
            self.assertEqual(outcome, want_outcome, "level %d" % i)
            want = np.float32(w) * np.asarray(k, np.float32)
            self.assertTrue(np.array_equal(rew.view(np.uint32), want.view(np.uint32)),
                            "level %d: a step's term is not f32(w) * f32(integer)" % i)
            self.assertEqual(sum(k), self.d0(i), "level %d" % i)
            if float(w) in (1.0, 0.25):            # sums of these are exact in float
                self.assertEqual(float(np.sum(rew.astype(np.float64))), float(w) * self.d0(i),
                                 "level %d (%s): shaping sum != w*d0" % (i, outcome))
            # falsifier: the difference-only form w * (d - d') sums to w * (d0 - d_last)
            old = float(w) * (dist[0] - dist[-1])
            if old != float(w) * self.d0(i):
                old_form_failed += 1
        return old_form_failed

    def test_success_sums_to_w_d0(self):
        idx = [i for i, p in enumerate(self.plans) if p is not None]
        self.assertGreaterEqual(len(idx), 16, "too few solvable levels to test")
        acts = [self.plans[i] + [self.NOOP] * (self.N - len(self.plans[i])) for i in idx]
        for w in (1.0, 0.25, 0.1):
            eps = self.episodes(idx, acts, [250] * len(idx), w)
            for (i, _, rew, _, _) in eps:
                self.assertEqual(len(rew), len(self.plans[i]), "level %d: not the plan's length" % i)
            failed = self.check(eps, w, "success")
            self.assertEqual(failed, len(idx), "falsifier: the old form must fail every success")
        print("\n[shaping, success] %d levels, plan lengths %d..%d, every sum == w*d0"
              % (len(idx), min(len(self.plans[i]) for i in idx),
                 max(len(self.plans[i]) for i in idx)))

    def test_timeout_sums_to_w_d0(self):
        # the shortest plan cut one step short: the episode times out one cell from the goal
        idx = [i for i, p in enumerate(self.plans) if p is not None and len(p) >= 2]
        acts = [self.plans[i] + [self.NOOP] * (self.N - len(self.plans[i])) for i in idx]
        tls = [len(self.plans[i]) - 1 for i in idx]
        for w in (1.0, 0.25, 0.1):
            failed = self.check(self.episodes(idx, acts, tls, w), w, "timeout")
            self.assertEqual(failed, len(idx), "falsifier: the old form must fail here")
        # random actions on every level (unsolvable ones included), time limit 40
        rng = np.random.default_rng(7)
        idx = list(range(32))
        acts = rng.choice([0, 1, 2, 2, 2], size=(32, self.N)).tolist()
        eps = self.episodes(idx, acts, [40] * 32, 0.25)
        eps = [e for e in eps if e[1] == "timeout"]
        self.assertGreaterEqual(len(eps), 24, "too few random episodes timed out")
        failed = self.check(eps, 0.25, "timeout")
        self.assertGreater(failed, 0, "falsifier: the old form must fail some random episode")
        print("\n[shaping, timeout] cut plans and %d random episodes, every sum == w*d0; "
              "the old form fails %d of the random ones" % (len(eps), failed))

    def test_placebo_is_read_by_nothing(self):
        env = tiny_env(FAR_FROM_GOAL, FACING_GOAL)
        acts = jnp.asarray(np.random.default_rng(0).integers(0, 7, 40), jnp.int32)

        def roll(placebo):
            sl = slots_of(env, placebo=placebo)
            st, o0 = env.reset_s(jax.random.PRNGKey(1), sl)

            def body(st, a):
                st, o, r, d, i = env.step_s(st, a, sl)
                return st, (o, r, d)
            return jax.lax.scan(body, st, acts)

        a, b = jax.jit(lambda: roll(0.0))(), jax.jit(lambda: roll(3.7))()
        self.assertEqual(S.bit_diff(a, b)["differing_elements"], 0)


class TestShapingDiscounted(unittest.TestCase):
    """K4 7: with the learner's gamma, F = gamma * phi(s') * (1 - done) - phi(s), and one
    episode's DISCOUNTED shaping sum_t gamma^t * w * F_t equals w * d0 (summed in float64,
    relative difference <= 1e-5), on success and on timeout.  Falsifier: K3's undiscounted
    terms summed with the same discount miss w * d0.  gamma = 1 is K3's form bit for bit
    (TestShapingPotential checks every step against f32(w) * f32(integer) at the reference
    shaping_gamma 1)."""

    N = 250
    NOOP = int(M.Actions.done)
    GAMMA = np.float32(0.99)

    @classmethod
    def setUpClass(cls):
        cls.levels = E.make_pool(3, 32)
        cls.a = E._level_arrays(cls.levels)
        cls.env = E.MazePoolEnv(cls.levels)
        cls.plans = [shortest_plan(cls.a, i) for i in range(32)]
        env = cls.env

        def rollout(idx, acts, sl):
            st, _ = env.reset_task(jax.random.PRNGKey(0), idx, sl)

            def body(st, act):
                st2, o, r, d, info = env.step_s(st, act, sl)
                return st2, (r, d, info["success"], info["timeout"], st2.maze.agent_pos)
            return jax.lax.scan(body, st, acts)[1]
        cls.roll = staticmethod(jax.jit(jax.vmap(rollout)))

    def d0(self, i):
        a = self.a
        return int(abs(int(a["agent_pos"][i][0]) - int(a["goal_pos"][i][0]))
                   + abs(int(a["agent_pos"][i][1]) - int(a["goal_pos"][i][1])))

    def episodes(self, idx, acts, time_limits, w, gamma):
        n = len(idx)
        sl = slots_of(self.env, success_reward=0.0, shaping_weight=w, shaping_gamma=gamma)
        sl = {k: jnp.broadcast_to(v, (n,) + v.shape) for k, v in sl.items()}
        sl["time_limit"] = jnp.asarray(time_limits, jnp.int32)
        r, d, s, t, pos = (np.asarray(x) for x in self.roll(jnp.asarray(idx, jnp.int32),
                                                           jnp.asarray(acts, jnp.int32), sl))
        out = []
        for row, i in enumerate(idx):
            end = int(np.argmax(d[row] > 0.5))
            self.assertGreater(d[row, end], 0.5, "level %d: the episode did not end" % i)
            g = self.a["goal_pos"][i].astype(np.int64)
            dist = [self.d0(i)] + [int(abs(int(p[0]) - g[0]) + abs(int(p[1]) - g[1]))
                                   for p in pos[row, :end + 1]]
            outcome = "success" if s[row, end] else ("timeout" if t[row, end] else "?")
            out.append((i, outcome, r[row, :end + 1], dist))
        return out

    def check(self, eps, w, want_outcome):
        """-> (worst relative difference, how many episodes the falsifier misses)."""
        g = float(self.GAMMA)
        wf = float(np.float32(w))
        worst, k3_missed = 0.0, 0
        for i, outcome, rew, dist in eps:
            self.assertEqual(outcome, want_outcome, "level %d" % i)
            disc = np.power(g, np.arange(len(rew), dtype=np.float64))
            total = float(np.sum(disc * rew.astype(np.float64)))
            want = wf * self.d0(i)
            rel = abs(total - want) / abs(want)
            worst = max(worst, rel)
            self.assertLessEqual(rel, 1e-5, "level %d (%s): sum %.9g, w*d0 %.9g"
                                 % (i, outcome, total, want))
            # K3's undiscounted terms d - d' (1 - done), with the same discount
            k3 = np.asarray([dist[j] - dist[j + 1] for j in range(len(rew) - 1)]
                            + [dist[len(rew) - 1]], np.float64)
            if abs(float(np.sum(disc * wf * k3)) - want) / abs(want) > 1e-5:
                k3_missed += 1
        return worst, k3_missed

    def test_discounted_sum_is_w_d0(self):
        solved = [i for i, p in enumerate(self.plans) if p is not None]
        cut = [i for i in solved if len(self.plans[i]) >= 2]
        self.assertGreaterEqual(len(solved), 16, "too few solvable levels to test")
        pad = lambda p: p + [self.NOOP] * (self.N - len(p))
        rng = np.random.default_rng(7)
        rand = rng.choice([0, 1, 2, 2, 2], size=(32, self.N)).tolist()
        report = []
        for w in (1.0, 0.25, 0.1):
            eps_s = self.episodes(solved, [pad(self.plans[i]) for i in solved],
                                  [250] * len(solved), w, self.GAMMA)
            eps_c = self.episodes(cut, [pad(self.plans[i]) for i in cut],
                                  [len(self.plans[i]) - 1 for i in cut], w, self.GAMMA)
            eps_r = [e for e in self.episodes(list(range(32)), rand, [40] * 32, w, self.GAMMA)
                     if e[1] == "timeout"]
            self.assertGreaterEqual(len(eps_r), 24, "too few random episodes timed out")
            for name, eps, outcome in (("success", eps_s, "success"),
                                       ("cut plan", eps_c, "timeout"),
                                       ("random", eps_r, "timeout")):
                worst, missed = self.check(eps, w, outcome)
                report.append((w, name, len(eps), "%.2e" % worst, missed))
                self.assertGreater(missed, 0, "falsifier: K3's terms must miss w*d0 (%s)" % name)
        print("\n[K4 shaping, gamma 0.99] (w, episodes, count, worst relative diff, falsifier "
              "misses) %s" % report)

    def test_gamma_one_is_k3_bit_for_bit(self):
        """shaping_gamma = 1: every step's reward is f32(w) * f32(d - d' (1 - done)), K3's
        expression, bit for bit, w including -0.0; shaping_gamma 0.99 moves it (live)."""
        rng = np.random.default_rng(3)
        acts = rng.choice([0, 1, 2, 2, 2], size=(32, 60)).tolist()
        for w in (0.1, 0.37, -0.0, 1.0):
            eps = self.episodes(list(range(32)), acts, [40] * 32, w, 1.0)
            for i, _, rew, dist in eps:
                k = [dist[j] - dist[j + 1] for j in range(len(rew) - 1)] + [dist[len(rew) - 1]]
                want = np.float32(0.0) + np.float32(w) * np.asarray(k, np.float32)
                self.assertTrue(np.array_equal(rew.view(np.uint32), want.view(np.uint32)),
                                "w=%r level %d" % (w, i))
        moved = self.episodes(list(range(32)), acts, [40] * 32, 0.1, self.GAMMA)
        base = self.episodes(list(range(32)), acts, [40] * 32, 0.1, 1.0)
        self.assertTrue(any(not np.array_equal(x[2], y[2]) for x, y in zip(moved, base)),
                        "live control: shaping_gamma must reach the reward")

    def test_slot_free_surface_does_not_shape(self):
        """reset/step (the surface engine.run uses) run at the reference slots: shaping_weight
        0, so no shaping whatever the discount; the slot follows the learner's gamma."""
        sch = self.env.slot_schema()
        self.assertEqual(float(sch["shaping_weight"].reference), 0.0)
        self.assertEqual(float(sch["shaping_gamma"].reference), 1.0)
        self.assertEqual(sch["shaping_gamma"].follows, "gamma")
        self.assertFalse(sch["shaping_gamma"].foldable)
        st, _ = self.env.reset(jax.random.PRNGKey(0))
        sl = slots_of(self.env)
        st2, _ = self.env.reset_s(jax.random.PRNGKey(0), sl)
        acts = np.random.default_rng(0).choice([0, 1, 2], 30)
        for a in acts:
            st, o, r, d, _ = self.env.step(st, jnp.int32(a))
            st2, o2, r2, d2, _ = self.env.step_s(st2, jnp.int32(a), sl)
            self.assertEqual(np.asarray(r).view(np.uint32), np.asarray(r2).view(np.uint32))
            self.assertTrue(float(r) in (0.0, 1.0), "the slot-free step shaped: %r" % float(r))


class TestSampling(unittest.TestCase):

    def test_reset_follows_weights(self):
        levels = E.make_pool(0, 8)
        env = E.MazePoolEnv(levels)
        w = np.zeros(8, np.int32)
        w[2] = w[6] = S.WEIGHT_TOTAL // 2
        sl = slots_of(env, task_weights=w)
        keys = jax.random.split(jax.random.PRNGKey(5), 20000)
        st, _ = jax.jit(jax.vmap(env.reset_s, in_axes=(0, None)))(keys, sl)
        t = np.asarray(st.task)
        self.assertEqual(set(np.unique(t).tolist()), {2, 6})
        k = int((t == 2).sum())
        self.assertLess(abs(k - 10000) / np.sqrt(5000), 3.29)

    def test_reset_task(self):
        env = E.MazePoolEnv(E.make_pool(0, 4))
        sl = slots_of(env)
        st, _ = env.reset_task(jax.random.PRNGKey(0), 3, sl)
        self.assertEqual(int(st.task), 3)
        self.assertTrue(np.array_equal(np.asarray(st.maze.goal_pos),
                                       np.asarray(env.levels.goal_pos)[3]))


class TestReferenceSet(unittest.TestCase):

    def test_disjoint_and_overlap_refused(self):
        pool = E.make_pool(0, 64)
        ref = E.make_reference_set(1, 64, exclude=pool)
        self.assertEqual(len(set(E.level_hashes(ref)) & set(E.level_hashes(pool))), 0)
        # inject one pool level into the reference set: must be refused
        a = E._level_arrays(ref)
        b = E._level_arrays(pool)
        for k in a:
            a[k][7] = b[k][13]
        bad = M.Level(a["wall_map"], a["goal_pos"], a["agent_pos"], a["agent_dir"], 13, 13)
        with self.assertRaises(ValueError):
            E.assert_disjoint(bad, pool)

    def test_generation_is_deterministic(self):
        self.assertEqual(E.level_hashes(E.make_pool(4, 16)), E.level_hashes(E.make_pool(4, 16)))


class TestLevelsFromArrays(unittest.TestCase):
    """The public entry builds the same levels as the internal ways, hash for hash."""

    def test_same_hashes_as_the_internal_ways(self):
        pool = E.make_pool(5, 64)
        a = E._level_arrays(pool)
        # plain arrays of ordinary dtypes, as a caller would hold them
        built = E.levels_from_arrays(a["wall_map"].astype(np.int8), a["goal_pos"].astype(np.int64),
                                     a["agent_pos"].astype(np.int32), a["agent_dir"].astype(np.int64))
        self.assertEqual(E.level_hashes(built), E.level_hashes(pool))
        strs = [FACING_GOAL, FAR_FROM_GOAL]
        internal = E.stack_levels([M.Level.from_str(s) for s in strs])
        b = E._level_arrays(internal)
        built2 = E.levels_from_arrays(b["wall_map"].tolist(), b["goal_pos"].tolist(),
                                      b["agent_pos"].tolist(), b["agent_dir"].tolist())
        self.assertEqual(E.level_hashes(built2), E.level_hashes(internal))
        # it is what the environment takes: the same rollouts as from the generated pool
        e1, e2 = E.MazePoolEnv(pool), E.MazePoolEnv(built)
        for e in (e1, e2):
            self.assertEqual(e.n_tasks, 64)
        s1, o1 = e1.reset_task(jax.random.PRNGKey(0), 17, slots_of(e1))
        s2, o2 = e2.reset_task(jax.random.PRNGKey(0), 17, slots_of(e2))
        self.assertEqual(S.bit_diff((s1, o1), (s2, o2))["differing_elements"], 0)
        # live control: one changed wall changes the hash
        wm = a["wall_map"].copy()
        free = np.argwhere(~wm[3])
        gx, gy = (int(v) for v in a["goal_pos"][3])
        x, y = (int(v) for v in a["agent_pos"][3])
        cell = next(c for c in free if (int(c[1]), int(c[0])) not in ((gx, gy), (x, y)))
        wm[3, cell[0], cell[1]] = True
        h = E.level_hashes(E.levels_from_arrays(wm, a["goal_pos"], a["agent_pos"], a["agent_dir"]))
        self.assertEqual([i for i in range(64) if h[i] != E.level_hashes(pool)[i]], [3])

    def test_malformed_refused(self):
        a = E._level_arrays(E.make_pool(5, 4))
        args = [a["wall_map"], a["goal_pos"], a["agent_pos"], a["agent_dir"]]
        with self.assertRaises(ValueError):             # not stacked
            E.levels_from_arrays(a["wall_map"][0], a["goal_pos"][0], a["agent_pos"][0],
                                 a["agent_dir"][0])
        bad = [x.copy() for x in args]
        bad[2][1] = bad[1][1]                           # start on the goal
        with self.assertRaises(ValueError):
            E.levels_from_arrays(*bad)
        bad = [x.copy() for x in args]
        gx, gy = (int(v) for v in bad[1][2])
        bad[0][2, gy, gx] = True                         # goal on a wall
        with self.assertRaises(ValueError):
            E.levels_from_arrays(*bad)
        bad = [x.copy() for x in args]
        bad[3] = bad[3].astype(np.int64)
        bad[3][0] = 4                                    # no such direction
        with self.assertRaises(ValueError):
            E.levels_from_arrays(*bad)
        with self.assertRaises(ValueError):             # floats are not positions
            E.levels_from_arrays(args[0], args[1].astype(np.float32), args[2], args[3])


class TestObservations(unittest.TestCase):

    def test_shapes_and_modes(self):
        levels = E.make_pool(0, 4)
        for mode, tio, want in (("full", False, 13 * 13 * 3 + 4),
                                ("partial", False, 5 * 5 * 3 + 4),
                                ("full", True, 13 * 13 * 3 + 5)):
            env = E.MazePoolEnv(levels, obs_mode=mode, time_in_obs=tio)
            sl = slots_of(env, time_limit=100)
            st, o = env.reset_s(jax.random.PRNGKey(0), sl)
            self.assertEqual(o.dtype, jnp.uint8)
            self.assertEqual(o.shape, (want,))
            self.assertEqual(env.specs()[0].shape, (want,))
            if tio:
                self.assertEqual(int(o[-1]), 100)
                st, o, *_ = env.step_s(st, jnp.int32(0), sl)
                self.assertEqual(int(o[-1]), 99)
        self.assertEqual(E.MazePoolEnv(levels).obs_mode, "full")

    def test_full_obs_shows_agent_and_goal(self):
        env = E.MazePoolEnv(E.make_pool(0, 1))
        st, o = env.reset_s(jax.random.PRNGKey(0), slots_of(env))
        img = np.asarray(o[:13 * 13 * 3]).reshape(13, 13, 3)
        self.assertEqual(int((img[..., 0] == M.OBJECT_TO_INDEX["agent"]).sum()), 1)
        self.assertEqual(int((img[..., 0] == M.OBJECT_TO_INDEX["goal"]).sum()), 1)
        self.assertEqual(int(np.asarray(o[-4:]).sum()), 1)


def _jaxued():
    try:
        from jaxued.environments.maze import Maze, Level as JLevel   # noqa: F401
        return Maze, JLevel
    except Exception:
        return None


@unittest.skipIf(_jaxued() is None, "jaxued not installed (pip install jaxued==0.0.1)")
class TestSameAsJaxued(unittest.TestCase):
    """The carried maze against the original package, step by step."""

    def test_step_by_step(self):
        Maze, JLevel = _jaxued()
        levels = E.make_pool(21, 6)
        a = E._level_arrays(levels)
        env = E.MazePoolEnv(levels, max_time_limit=250)
        ref_part = Maze(max_height=13, max_width=13, agent_view_size=5, penalize_time=False)
        ref_full = Maze(max_height=13, max_width=13, agent_view_size=5, penalize_time=False,
                        fully_obs=True)
        params = ref_part.default_params
        rng = np.random.default_rng(0)
        for i in range(6):
            jl = JLevel(wall_map=jnp.asarray(a["wall_map"][i]),
                        goal_pos=jnp.asarray(a["goal_pos"][i]),
                        agent_pos=jnp.asarray(a["agent_pos"][i]),
                        agent_dir=jnp.asarray(a["agent_dir"][i]), width=13, height=13)
            k = jax.random.PRNGKey(i)
            ob_p, js = ref_part.reset_to_level(k, jl, params)
            ob_f, _ = ref_full.reset_to_level(k, jl, params)
            st = M.init_state_from_level(env._level(i), 5)
            for t in range(120):
                self.assertTrue(np.array_equal(np.asarray(ob_p.image),
                                               np.asarray(M.get_partial_obs_image(st, 5))),
                                "partial obs level %d t %d" % (i, t))
                self.assertTrue(np.array_equal(np.asarray(ob_f.image),
                                               np.asarray(M.get_full_obs_image(st))),
                                "full obs level %d t %d" % (i, t))
                act = int(rng.integers(0, 7)) if rng.random() < 0.7 else int(M.Actions.forward)
                ob_p, js, jr, jd, _ = ref_part.step(k, js, act, params)
                ob_f = ref_full.get_obs(js)
                st, goal = M.step_agent(st, jnp.int32(act))
                st = st.replace(time=st.time + 1)
                for f in ("agent_pos", "agent_dir", "goal_pos", "time"):
                    self.assertTrue(np.array_equal(np.asarray(getattr(js, f)),
                                                   np.asarray(getattr(st, f))),
                                    "%s level %d t %d" % (f, i, t))
                self.assertEqual(bool(js.terminal), bool(goal))
                self.assertEqual(float(jr), 1.0 if bool(goal) else 0.0)
                if bool(jd):
                    break

    def test_reward_is_jaxued_without_time_penalty(self):
        """maze_pool's reward (reference slots: success 1.0, shaping 0) equals jaxued's with
        penalize_time=False at every step of an episode that reaches the goal late; jaxued's
        default (penalize_time=True) gives a different reward on that success."""
        Maze, JLevel = _jaxued()
        levels = E.make_pool(3, 32)
        a = E._level_arrays(levels)
        env = E.MazePoolEnv(levels)
        sl = slots_of(env)
        plain = Maze(max_height=13, max_width=13, agent_view_size=5, penalize_time=False)
        default = Maze(max_height=13, max_width=13, agent_view_size=5)
        self.assertTrue(default.penalize_time, "jaxued's default changed")
        params = plain.default_params
        step = jax.jit(env.step_s)
        checked = []
        for i in range(32):
            plan = shortest_plan(a, i)
            if plan is None:
                continue
            acts = [int(M.Actions.left), int(M.Actions.right)] * 10 + plan
            jl = JLevel(wall_map=jnp.asarray(a["wall_map"][i]),
                        goal_pos=jnp.asarray(a["goal_pos"][i]),
                        agent_pos=jnp.asarray(a["agent_pos"][i]),
                        agent_dir=jnp.asarray(a["agent_dir"][i]), width=13, height=13)
            k = jax.random.PRNGKey(i)
            _, js_p = plain.reset_to_level(k, jl, params)
            _, js_d = default.reset_to_level(k, jl, params)
            st, _ = env.reset_task(k, i, sl)
            for t, act in enumerate(acts):
                _, js_p, rp, _, _ = plain.step(k, js_p, act, params)
                _, js_d, rd, _, _ = default.step(k, js_d, act, params)
                st, _, r, d, info = step(st, jnp.int32(act), sl)
                self.assertEqual(float(r), float(rp), "level %d step %d" % (i, t))
            self.assertTrue(bool(info["success"]), "level %d: the plan did not succeed" % i)
            self.assertEqual(float(r), 1.0)
            self.assertNotEqual(float(rd), float(r), "live control: penalize_time=True must "
                                "change the reward of a success at step %d" % len(acts))
            checked.append((i, len(acts), float(rd)))
            if len(checked) == 4:
                break
        self.assertEqual(len(checked), 4)
        print("\n[penalize_time] maze_pool == jaxued(penalize_time=False) on 4 late successes; "
              "jaxued's default gives %s" % [round(x[2], 4) for x in checked])


if __name__ == "__main__":
    unittest.main()
