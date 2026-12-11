"""vmaxrl.envs_taskpool -- task-pool environments: a fixed pool of tasks, each judged only by
success or failure.  First (and so far only) family: `maze_pool`, jaxued's maze.

WHAT A TASK-POOL ENVIRONMENT IS.  A pool of P levels is fixed when the environment is built.
Every episode starts by drawing ONE level from the pool with the lane's integer weights
(slots.sample_index), and the episode ends when the agent reaches the goal (success) or when
the time limit is reached (failure).  The reward is the success reward on success and 0
otherwise, plus an optional shaping term; it carries NO time penalty (jaxued's Maze has
penalize_time=True by default, which scales the success reward down with the step it is
reached on; the carried maze leaves that term out, _vendor/jaxued_maze.py header change 3,
so the time limit never changes the reward scale).  Every setting a lane may vary is a SLOT
(CONTRACT.md section 10, A11), passed in at run time:

    slot            type            reference   how it is used
    time_limit      int32 ()        250         timeout = t >= time_limit   (integer compare)
    success_reward  float32 ()      1.0         r = where(success, success_reward, 0.0)
    shaping_weight  float32 ()      0.0         r += shaping_weight * F (below)
    shaping_gamma   float32 ()      1.0         the discount in F; FOLLOWS THE LEARNER'S gamma:
                                                session.Grid fills it in per lane (below);
                                                foldable=False (below)
    task_weights    int32 (P,)      uniform     reset draws a level (slots.sample_index, a
                                                binary search over the cumulative weights,
                                                which prepare_slots computes once per setting)
    placebo         float32 ()      0.0         read by NOTHING; measures false alarms

SHAPING IS POTENTIAL-BASED, WITH A ZERO POTENTIAL AT EVERY END OF AN EPISODE, DISCOUNTED WITH
THE LEARNER'S gamma (work order K4; Ng, Harada and Russell 1999).  With d(s) the Manhattan
distance from the agent's cell to the goal cell (an integer) and phi(s) = -d(s), every step
adds w * F with
    F = gamma * phi(s') * (1 - done) - phi(s) = f32(d(s)) - gamma * f32(d(s') * (1 - done))
(done = 1 on success AND on timeout; the two distances are turned into floats first, then
multiplied by gamma, subtracted, multiplied by w, the shaping_weight slot).  Summed over one
episode with the learner's discount, sum_t gamma^t F_t telescopes to d(s_0), whether the
episode succeeds or runs out of time (tests/test_envs_taskpool.py, TestShapingPotential and
TestShapingDiscounted): the shaping does not reward ending a failed episode close to the goal
and does not change which policy is optimal for the gamma-discounted return.  With gamma = 1
this is K3's undiscounted form d(s) - d(s') * (1 - done), bit for bit.  gamma must be the
learner's: with any other discount, every step would carry an extra -w * (1 - gamma) * phi(s'),
a reward for being near the goal.  So the slot has ONE source, the learner: session.Grid fills
it per lane from the algorithm's gamma (also when gamma is a traced, per-lane value), and
refuses, before running, a value set by hand that differs from the learner's, on every lane
(SlotSpec.follows).  The slot is declared
foldable=False: on the relay CPU (jax 0.4.35) a gamma of 0.99 compiled in and the same value
passed as a program input give step rewards one rounding apart on some steps (the compiler
fuses gamma * d' and the subtraction into one multiply-add in one program and not in the
other; an optimization barrier on the product did not stop it).  The slot-free surface
(reset/step, which engine.run uses) runs at the reference values, shaping_weight 0, so it
never shapes.
Note that the agent never enters the goal cell (jaxued: moving into the goal leaves the agent
where it is and reports success), so the last step of a successful episode adds w * 1 here,
where the difference d(s) - d(s') would add 0.

THE TIME LIMIT IS A FAILURE, NOT A TRUNCATION.  Reaching time_limit sets done=1 with no
bootstrap: the task is "reach the goal within time_limit steps", so running out of time is a
terminal outcome of that task (as a too-long generation scores zero in language-model RL;
purejaxrl and jaxued also count the limit as done).  The adapter therefore declares
truncation_semantics = "termination_only", and specs() reports ep_len = max_time_limit + 1:
every time_limit is checked on the host to be <= max_time_limit, so the environment always
ends an episode before a runner's own cap could, and the runner never truncates.

OBSERVATIONS ARE uint8.  Full observation (the default): the whole grid, H x W x 3 codes
(object, colour, state; the agent drawn in with its direction), then the direction as a
one-hot of 4.  Partial observation: jaxued's view x view x 3 window ahead of the agent, then
the one-hot.  With time_in_obs=True one more byte is appended: the steps remaining before the
time limit, clipped to [0, 255].  The algorithm converts to float when it uses them, so the
experience buffer holds bytes (four times smaller than float32).

LEVEL SETS.  make_pool / make_reference_set generate them; levels_from_arrays builds one from
four plain arrays (wall_map, goal_pos, agent_pos, agent_dir), so a caller with its own levels
never touches the carried maze module.  level_hashes identifies levels across all three.
"""
import hashlib
from typing import Any, Dict, NamedTuple, Optional

import numpy as np

from .api import EnvAdapter, Spec
from .slots import SlotSpec, sample_index, task_cdf, uniform_weights

TIME_LIMIT_REFERENCE = 250       # jaxued's EnvParams.max_steps_in_episode


class MazePoolState(NamedTuple):
    maze: Any          # _vendor.jaxued_maze.EnvState
    task: Any          # int32: which pool level this episode runs
    draw: Any          # uint32: the 24-bit integer the reset drew (slots.draw24); for tests


def _level_arrays(levels) -> Dict[str, np.ndarray]:
    """A stacked Level (leading axis P) -> plain numpy arrays."""
    wm = np.asarray(levels.wall_map).astype(bool)
    if wm.ndim != 3:
        raise ValueError("levels must be STACKED (leading pool axis); wall_map has shape %s"
                         % (wm.shape,))
    return dict(wall_map=wm,
                goal_pos=np.asarray(levels.goal_pos).astype(np.uint32).reshape(-1, 2),
                agent_pos=np.asarray(levels.agent_pos).astype(np.uint32).reshape(-1, 2),
                agent_dir=np.asarray(levels.agent_dir).astype(np.uint8).reshape(-1))


def level_hashes(levels):
    """One sha256 per level over (wall_map, goal_pos, agent_pos, agent_dir)."""
    a = _level_arrays(levels)
    out = []
    for i in range(a["wall_map"].shape[0]):
        h = hashlib.sha256()
        for k in ("wall_map", "goal_pos", "agent_pos", "agent_dir"):
            h.update(np.ascontiguousarray(a[k][i]).tobytes())
        out.append(h.hexdigest())
    return out


def assert_disjoint(levels_a, levels_b, what="reference set", other="training pool"):
    """Raise ValueError if any level of `levels_a` also occurs in `levels_b`."""
    hb = set(level_hashes(levels_b))
    clash = [i for i, h in enumerate(level_hashes(levels_a)) if h in hb]
    if clash:
        raise ValueError("%d level(s) of the %s also occur in the %s (indices %s); the two must "
                         "not overlap" % (len(clash), what, other, clash[:10]))


def stack_levels(levels):
    """A list of single Levels of equal size -> one stacked Level (numpy leaves)."""
    from ._vendor import jaxued_maze as M
    if not levels:
        raise ValueError("no levels")
    w, h = int(levels[0].width), int(levels[0].height)
    return M.Level(np.stack([np.asarray(l.wall_map).astype(bool) for l in levels]),
                   np.stack([np.asarray(l.goal_pos).astype(np.uint32) for l in levels]),
                   np.stack([np.asarray(l.agent_pos).astype(np.uint32) for l in levels]),
                   np.stack([np.asarray(l.agent_dir).astype(np.uint8) for l in levels]), w, h)


def levels_from_arrays(wall_map, goal_pos, agent_pos, agent_dir):
    """A level set (what MazePoolEnv, make_reference_set's `exclude` and level_hashes take) from
    four plain arrays, P levels each:
        wall_map   (P, H, W)  bool or 0/1     True = wall; row y, column x
        goal_pos   (P, 2)     integers        (x, y) of the goal cell
        agent_pos  (P, 2)     integers        (x, y) of the agent's start cell
        agent_dir  (P,)       integers 0..3   0 right, 1 down, 2 left, 3 up
    Every level is checked: binary wall map, start and goal inside the grid, on free cells and
    distinct; a malformed level raises ValueError naming it."""
    wm = np.asarray(wall_map)
    if wm.ndim != 3:
        raise ValueError("wall_map must be (P, H, W); got shape %s" % (wm.shape,))
    if not np.all((wm == 0) | (wm == 1)):
        raise ValueError("wall_map must hold only 0/1 (or bool)")
    P, H, W = wm.shape
    gp, ap, ad = np.asarray(goal_pos), np.asarray(agent_pos), np.asarray(agent_dir)
    for name, a, shape in (("goal_pos", gp, (P, 2)), ("agent_pos", ap, (P, 2)),
                           ("agent_dir", ad, (P,))):
        if a.shape != shape:
            raise ValueError("%s must have shape %s; got %s" % (name, shape, a.shape))
        if a.dtype.kind not in "iu":
            raise ValueError("%s must hold integers; got %s" % (name, a.dtype))
    wm = wm.astype(bool)
    bad = []
    for i in range(P):
        (gx, gy), (x, y), d = (int(v) for v in gp[i]), (int(v) for v in ap[i]), int(ad[i])
        if not (0 <= gx < W and 0 <= gy < H and 0 <= x < W and 0 <= y < H and 0 <= d <= 3
                and (gx, gy) != (x, y) and not wm[i, gy, gx] and not wm[i, y, x]):
            bad.append(i)
    if bad:
        raise ValueError("%d malformed level(s) (indices %s): start and goal must be distinct "
                         "free cells inside the grid and agent_dir in 0..3" % (len(bad), bad[:10]))
    from ._vendor import jaxued_maze as M
    return M.Level(wm, gp.astype(np.uint32), ap.astype(np.uint32), ad.astype(np.uint8), W, H)


def generate_levels(seed: int, n: int, height: int = 13, width: int = 13, n_walls: int = 25):
    """n random levels from jaxued's generator, keys split from PRNGKey(seed); returned as a
    stacked Level with numpy leaves.  Every level is checked well formatted."""
    import jax
    from ._vendor import jaxued_maze as M
    gen = M.make_level_generator(height, width, n_walls)
    keys = jax.random.split(jax.random.PRNGKey(int(seed)), int(n))
    lv = jax.jit(jax.vmap(gen))(keys)
    ok = np.asarray(jax.vmap(M.Level.is_well_formatted)(lv))
    if not ok.all():
        raise RuntimeError("generator produced %d malformed level(s)" % int((~ok).sum()))
    return M.Level(np.asarray(lv.wall_map), np.asarray(lv.goal_pos), np.asarray(lv.agent_pos),
                   np.asarray(lv.agent_dir), width, height)


def make_pool(seed: int, P: int, height: int = 13, width: int = 13, n_walls: int = 25):
    """The training pool: P levels generated from `seed`."""
    return generate_levels(seed, P, height, width, n_walls)


def make_reference_set(seed: int, R: int, exclude=None, height: int = 13, width: int = 13,
                       n_walls: int = 25):
    """A frozen reference set of R levels generated from its OWN seed, refused if any level
    also occurs in `exclude` (normally the training pool)."""
    ref = generate_levels(seed, R, height, width, n_walls)
    if exclude is not None:
        assert_disjoint(ref, exclude)
    return ref


class MazePoolEnv(EnvAdapter):
    """jaxued's maze over a fixed pool of levels, with six slots (module docstring)."""

    name = "maze_pool"
    backing = "device"
    truncation_semantics = "termination_only"
    action_kind = "discrete"
    action_encoding = "index"

    def __init__(self, levels, max_time_limit: int = TIME_LIMIT_REFERENCE,
                 obs_mode: str = "full", view_size: int = 5, time_in_obs: bool = False,
                 max_height: int = 13, max_width: int = 13):
        from ._vendor import jaxued_maze as M
        self._M = M
        if obs_mode not in ("full", "partial"):
            raise ValueError("obs_mode must be 'full' or 'partial', got %r" % (obs_mode,))
        self.levels = levels
        self._arr = _level_arrays(levels)
        P, H, W = self._arr["wall_map"].shape
        if (H, W) != (int(max_height), int(max_width)):
            raise ValueError("levels are %dx%d but max_height x max_width is %dx%d"
                             % (H, W, max_height, max_width))
        self.n_tasks = int(P)
        self.max_time_limit = int(max_time_limit)
        if self.max_time_limit < 1:
            raise ValueError("max_time_limit must be >= 1")
        if time_in_obs and self.max_time_limit > 255:
            raise ValueError("time_in_obs stores the remaining steps in one byte, so "
                             "max_time_limit must be <= 255 (got %d)" % self.max_time_limit)
        self.obs_mode = obs_mode
        self.view_size = int(view_size)
        self.time_in_obs = bool(time_in_obs)
        self.max_height, self.max_width = int(max_height), int(max_width)
        self.n_actions = M.N_ACTIONS
        img = (H * W * 3) if obs_mode == "full" else (self.view_size * self.view_size * 3)
        self.obs_dim = img + 4 + (1 if self.time_in_obs else 0)

    # ---- description ------------------------------------------------------------------
    def describe(self) -> str:
        return ("maze_pool(P=%d, %dx%d, obs=%s%s, max_time_limit=%d)"
                % (self.n_tasks, self.max_height, self.max_width, self.obs_mode,
                   "+time" if self.time_in_obs else "", self.max_time_limit))

    def specs(self):
        return (Spec((self.obs_dim,), "uint8", 0, 255),
                Spec((1,), "int32", 0, self.n_actions - 1),
                self.max_time_limit + 1,
                (0.0, float(self.n_actions - 1)))

    # ---- A11: slots -------------------------------------------------------------------
    def slot_schema(self) -> Dict[str, SlotSpec]:
        P = self.n_tasks
        return {
            "time_limit": SlotSpec("time_limit", "int32", (), min(TIME_LIMIT_REFERENCE,
                                                                 self.max_time_limit),
                                   "episode fails when t reaches it", low=1,
                                   high=self.max_time_limit),
            "success_reward": SlotSpec("success_reward", "float32", (), 1.0,
                                       "reward on reaching the goal"),
            "shaping_weight": SlotSpec("shaping_weight", "float32", (), 0.0,
                                       "weight of the distance-to-goal shaping term"),
            "shaping_gamma": SlotSpec("shaping_gamma", "float32", (), 1.0,
                                      "discount of the shaping term; the learner's gamma, "
                                      "filled in by the runner", low=0.0, high=1.0,
                                      follows="gamma", foldable=False),
            "task_weights": SlotSpec("task_weights", "int32", (P,), uniform_weights(P),
                                     "pool sampling weights, int32 summing to 2**24",
                                     kind="weights"),
            "placebo": SlotSpec("placebo", "float32", (), 0.0, "read by nothing"),
        }

    def reference_slots(self) -> Dict[str, np.ndarray]:
        return {k: s.check(s.reference) for k, s in self.slot_schema().items()}

    # ---- device-side helpers ----------------------------------------------------------
    def _level(self, idx):
        import jax.numpy as jnp
        d = {k: jnp.asarray(v) for k, v in self._arr.items()}
        return self._M.Level(d["wall_map"][idx], d["goal_pos"][idx], d["agent_pos"][idx],
                             d["agent_dir"][idx], self.max_width, self.max_height)

    def _obs(self, st, time_limit):
        import jax.numpy as jnp
        M = self._M
        if self.obs_mode == "full":
            img = M.get_full_obs_image(st, self.max_height, self.max_width, self.view_size)
        else:
            img = M.get_partial_obs_image(st, self.view_size)
        onehot = (jnp.arange(4, dtype=jnp.uint8) == st.agent_dir).astype(jnp.uint8)
        parts = [img.reshape(-1), onehot]
        if self.time_in_obs:
            rem = jnp.clip(time_limit.astype(jnp.int32) - st.time, 0, 255).astype(jnp.uint8)
            parts.append(rem.reshape(1))
        return jnp.concatenate(parts)

    @staticmethod
    def _dist(pos, goal):
        import jax.numpy as jnp
        p, g = pos.astype(jnp.int32), goal.astype(jnp.int32)
        return jnp.abs(p[0] - g[0]) + jnp.abs(p[1] - g[1])

    def goal_distance(self, state):
        """int32 Manhattan distance from the agent's cell to the goal cell (session.Grid's
        evaluation reports it where failed episodes end)."""
        return self._dist(state.maze.agent_pos, state.maze.goal_pos)

    def _start(self, idx, draw, slots):
        import jax.numpy as jnp
        st = self._M.init_state_from_level(self._level(idx), self.view_size)
        s = MazePoolState(maze=st, task=jnp.asarray(idx, jnp.int32), draw=draw)
        return s, self._obs(st, slots["time_limit"])

    # ---- A11 reset/step ---------------------------------------------------------------
    def prepare_slots(self, slots):
        """Values derived from one lane's slots, computed ONCE per setting (session.Grid: once
        per segment, outside the step loop) instead of on every reset: "_task_cdf", the int32
        cumulative task weights.  A reset then finds its task by binary search, O(log P)."""
        return dict(slots, _task_cdf=task_cdf(slots["task_weights"]))

    def reset_s(self, rng, slots):
        import jax
        k_task, _k_lvl = jax.random.split(rng)
        cdf = slots["_task_cdf"] if "_task_cdf" in slots else task_cdf(slots["task_weights"])
        idx, r = sample_index(k_task, cdf=cdf)
        return self._start(idx, r, slots)

    def step_s(self, state, action, slots):
        import jax.numpy as jnp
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
        # potential phi = -d, phi(s') = 0 when the step ends the episode (either way), and the
        # learner's discount: F = f32(d) - gamma * f32(d' * (1 - done))
        d_next = d_new * (1 - done.astype(jnp.int32))
        f = d_old.astype(jnp.float32) - slots["shaping_gamma"] * d_next.astype(jnp.float32)
        reward = (jnp.where(goal, slots["success_reward"], jnp.float32(0.0))
                  + slots["shaping_weight"] * f)
        info = {"success": goal, "timeout": jnp.logical_and(timeout, jnp.logical_not(goal)),
                "task_index": state.task}
        return (MazePoolState(maze=new, task=state.task, draw=state.draw),
                self._obs(new, slots["time_limit"]), reward.astype(jnp.float32),
                done.astype(jnp.float32), info)

    # ---- A13 reset to a given task ----------------------------------------------------
    def reset_task(self, rng, task_index, slots):
        import jax.numpy as jnp
        return self._start(jnp.asarray(task_index, jnp.int32), jnp.uint32(0), slots)

    # ---- the slot-free contract surface (reference slot values) -----------------------
    def _ref_dev(self):
        import jax.numpy as jnp
        d = {k: jnp.asarray(v) for k, v in self.reference_slots().items()}
        d["_task_cdf"] = jnp.asarray(np.cumsum(self.reference_slots()["task_weights"],
                                               dtype=np.int64).astype(np.int32))
        return d

    def reset(self, rng):
        return self.reset_s(rng, self._ref_dev())

    def step(self, state, action):
        return self.step_s(state, action, self._ref_dev())
