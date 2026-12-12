"""vmaxrl.session -- a lane grid that runs on the device in SEGMENTS, FORKS lanes at segment
boundaries, and EVALUATES lanes on a frozen reference set.

WHAT IT IS FOR.  A credit experiment: several lanes start from the same training state, share
the same random-number stream, and differ in one environment setting; after a segment their
difference in a fixed evaluation is that setting's credit for that segment.  What makes the
difference mean what it says is the engine's first promise, lane isolation (gate I, CONTRACT.md
section 9.0), which this module keeps at a fixed grid shape, bit for bit on CPU and on GPU for
environments with deterministic code:
  TWIN: lanes of one grid with the same seed, settings and stream are bit-identical;
  NEIGHBOUR: a lane does not change when its NEIGHBOURS change (settings, seeds, streams).
A setting passed as a program input against the same value compiled in as a constant (TRACED)
is gate S-b, not a promise: bit for bit for environment slots; within 1e-6 after one update for
traced algorithm hyperparameters, see algos_ppo_cat.

HOW IT RUNS.  One compiled program runs `n_iters` iterations with lax.fori_loop and a RUNTIME
trip count, so every segment length uses the same program and segments compose exactly:
running 48 iterations at once, 16+16+16, or 5+17+26 gives the same bits.  One iteration, for
every lane (vmap over lanes, then over that lane's environments):
    rng, k_act   = split(rng)               action key
    action       = act(state, obs, k_act)   (MODE_EXPLORE; MODE_WARMUP before learning_starts)
    step_s       every environment, under the lane's slot values
    rng, k_reset = split(rng); keys = split(k_reset, n_envs)
    reset_s      EVERY environment, every step; where(reset_done, fresh, stepped)
    bookkeep     integer episode accounting (module-level, tested against engine.py's)
    pool_insert
and then, once for the whole grid, lax.cond(update due, vmap(update), keep).  "Update due" is
decided by the iteration counter only (A12: every update_every_iters() iterations, once the
pool has filled), never by a setting.  The random-number consumption is therefore fixed by
static shapes and independent of every slot and hyperparameter value: the stream does not
depend on the settings (the property engine.py calls I2/I3).  Snapshot.metrics holds the
last update's metrics per lane; with Grid(per_update_metrics=n) a segment also returns every
update's metrics, (updates in the segment, L), from a buffer that lives only inside the
segment program.  Keeping them or not leaves the training state bit for bit the same
(tests/test_session.py, TestMetricsDoNotTouchTraining).

FORK.  fork(gs, plan) builds a grid of the SAME width L (a different width is a different
program, and lanes of differently shaped programs are not bit-comparable).  plan[i] is
Keep() (lane i continues), Child(src=j, slots=..., hp=..., stream=...) (lane i becomes a copy
of lane j with the given changes) or Pad(src=j) (a copy of j that reports nothing).  Every lane
used as a source must itself be Keep(), so a source keeps its index and its own stream, and a
child with unchanged settings and stream 0 is that source's TWIN at another index.  A child with
stream s > 0 has its key replaced by fold_in(key, s): its actions, resets and minibatch
shuffles all change, so children with distinct streams sample the null distribution of the
credit.  Forking is allowed only on an update boundary unless allow_mid_rollout=True (a child
would otherwise update on a rollout half collected under the source's settings).  fork does
not consume its input: no leaf of the new state shares a buffer with the old one, so the
children may run with donate=True and the source still runs afterwards.

SLOTS THAT FOLLOW THE LEARNER (work order K4).  A slot declared SlotSpec(follows=<hp name>)
(maze_pool's shaping_gamma follows gamma) has one source, the algorithm: init, run_segment
and fork fill it in per lane from the algorithm's value of that hyperparameter (its traced
per-lane value when it is traced).  A value set by hand that differs from the learner's is
refused before anything runs, on every lane, naming the lanes (whatever the lane's other
slots: a value the user wrote is never replaced silently).

EVALUATION.  evaluate(gs, ref_env) is a separate compiled program that reads only the lanes'
algorithm states: it neither reads nor writes anything else and never touches a lane's key.
Every lane is evaluated with the reference environment's REFERENCE slot values (time limit,
rewards), on every task of the reference set, so lanes trained under different settings are
compared in one and the same world.  Keys: fold_in(PRNGKey(seed + 2000), counter), the rule
engine.py uses for its evaluation keys.  When the reference environment declares
goal_distance(state) (maze_pool does), EvalResult.fail_end_distance gives, per lane and task,
the distance from the agent's last cell to the goal over that task's failed episodes.
"""
import io
import os
import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import jax
import jax.numpy as jnp

from .api import (TRACED, MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET, MODE_EVAL_STOCH)
from .version import ENGINE_VERSION


# ======================================================================================
# Fork plan items
# ======================================================================================
@dataclass(frozen=True)
class Keep:
    """Lane continues unchanged at its own index."""


@dataclass(frozen=True)
class Child:
    """Lane becomes a copy of lane `src` (which must be Keep() in the same plan).
    slots: slot values to change (others as in src); hp: traced hyperparameters to change;
    stream: 0 = the source's random-number stream; s > 0 = fold_in(key, s)."""
    src: int
    slots: Optional[Mapping[str, Any]] = None
    hp: Optional[Mapping[str, float]] = None
    stream: int = 0


@dataclass(frozen=True)
class Pad:
    """Lane becomes a copy of lane `src` that is excluded from every report."""
    src: int


@dataclass(frozen=True)
class LaneInfo:
    seed: int                       # the seed the lane descends from; evaluation keys use it
    streams: Tuple[int, ...] = ()   # stream numbers folded into its key, in order
    role: str = "lane"              # "lane" | "child" | "pad"
    parent: Optional[int] = None    # index copied from at the last fork that changed it
    forks: int = 0                  # how many forks have touched this lane's line


class GridState:
    """A grid's full state: `core` (a pytree of device arrays, everything the compiled
    programs read) and `lanes` (host-side description of each lane)."""

    def __init__(self, core, lanes):
        self.core = core
        self.lanes = tuple(lanes)

    @property
    def it(self) -> int:
        return int(self.core["it"])


class Snapshot(NamedTuple):
    it: int                      # iterations completed so far (all lanes)
    acc: Dict[str, np.ndarray]   # cumulative accounting at the end of the segment (L, ...)
    metrics: Dict[str, np.ndarray]   # the last update's metrics per lane (zeros before any)
    updates: int                 # updates applied so far
    # Grid(per_update_metrics=n > 0) only: every update of THIS segment, in order,
    # {name: (updates in the segment, L, ...)}; None when the grid does not keep them.
    metrics_per_update: Optional[Dict[str, np.ndarray]] = None


class EvalResult(NamedTuple):
    success_rate: np.ndarray       # (L,)
    mean_steps: np.ndarray         # (L,) steps used per episode (time limit when failed)
    mean_return: np.ndarray        # (L,) under the reference reward
    per_task_success: np.ndarray   # (L, R)
    # (L, R) float64: Manhattan distance from the agent's last cell to the goal cell, averaged
    # over the FAILED episodes of that lane and task; NaN where every episode succeeded.  None
    # when the reference environment declares no goal_distance(state).
    fail_end_distance: Optional[np.ndarray] = None


ACC_INT = ("episodes", "successes", "len_sum", "terminations", "boundaries", "runner_cuts",
           "timeouts", "nan_events")

# The parts of the grid state the segment program only READS.  With donate=True they are passed
# as a separate input that is not donated, and the program does not return them: the new state
# holds the same arrays (work order DC1).  Measured on CPU, jax 0.4.35 / jaxlib 0.4.34: an
# executable that jax LOADED (from its persistent compilation cache, or serialised) puts a
# donated input that is a view of numpy memory (jnp.asarray(numpy) gives one; slots and hp are
# made that way) into its output, numpy then frees that memory, and the values change under
# the next allocation; a freshly compiled executable copies such an input instead.  Work order
# DC1's record holds the reproduction with jax alone.  The general rule: no buffer that enters a
# donating program may be a view of numpy memory, so every state built on the host (init, the
# settings changed by run_segment and fork, load) goes through _runtime_owned, READ_ONLY too.
READ_ONLY = ("slots", "hp")


# ======================================================================================
# Bookkeeping, at module level so it can be checked against engine.post_step.
# ======================================================================================
def bookkeep(rew, done, success, timeout, steps_in_ep, ep_ret, acc, ep_len, task=None,
             nan_obs=None, truncated=None):
    """One step of episode accounting for a batch of environments (leading axis E).

    The same rules as engine.post_step (I3/I5): a NaN reward or observation counts as a
    termination and is zeroed; steps_in_ep counts up and the runner's own cap `ep_len` resets
    an episode without terminating it; an episode ends on termination or the cap (or
    `truncated`, when the adapter declares truncation_semantics='reports_truncated' and passes
    info['terminated'] as `done` plus info['truncated'] as `truncated`).
    -> (reset_done, term_done (float32, the buffer flag), rew_c, steps_in_ep, ep_ret, acc).

    acc (int32 unless noted), all cumulative:
      episodes      episodes ended                 (engine: ring_pos)
      len_sum       sum of their lengths
      terminations  steps with done from the env   (engine: sem[2])
      boundaries    steps reaching the runner cap  (engine: sem[0])
      runner_cuts   episodes ended by the cap alone
      successes     ended episodes the env marked successful
      timeouts      steps the env marked as a time-limit failure
      nan_events    NaN steps                      (engine: sem[3])
      ret_sum       float32 sum of ended episodes' returns (display only)
      task_episodes / task_successes  (P,) per task index of the ended episode
    """
    nan_mask = jnp.isnan(rew)
    if nan_obs is not None:
        nan_mask = nan_mask | nan_obs
    rew_c = jnp.nan_to_num(rew, nan=0.0)
    d = (done > 0.5) if done.dtype != jnp.bool_ else done
    term = d | nan_mask
    steps_in_ep = steps_in_ep + 1
    at_limit = steps_in_ep >= ep_len
    if truncated is not None:
        tr = (truncated > 0.5) if truncated.dtype != jnp.bool_ else truncated
        reset_done = term | tr | at_limit
    else:
        reset_done = term | at_limit
    ep_ret = ep_ret + rew_c
    i32 = lambda x: jnp.sum(x.astype(jnp.int32))
    succ = jnp.logical_and(success, reset_done)
    new = dict(acc)
    new["episodes"] = acc["episodes"] + i32(reset_done)
    new["len_sum"] = acc["len_sum"] + jnp.sum(jnp.where(reset_done, steps_in_ep, 0))
    new["terminations"] = acc["terminations"] + i32(d)
    new["boundaries"] = acc["boundaries"] + i32(at_limit)
    new["runner_cuts"] = acc["runner_cuts"] + i32(at_limit & ~term)
    new["successes"] = acc["successes"] + i32(succ)
    new["timeouts"] = acc["timeouts"] + i32(timeout)
    new["nan_events"] = acc["nan_events"] + i32(nan_mask)
    new["ret_sum"] = acc["ret_sum"] + jnp.sum(jnp.where(reset_done, ep_ret, 0.0))
    if task is not None and "task_episodes" in acc:
        new["task_episodes"] = acc["task_episodes"].at[task].add(reset_done.astype(jnp.int32))
        new["task_successes"] = acc["task_successes"].at[task].add(succ.astype(jnp.int32))
    steps_in_ep = jnp.where(reset_done, 0, steps_in_ep)
    ep_ret = jnp.where(reset_done, 0.0, ep_ret)
    return reset_done, term.astype(jnp.float32), rew_c, steps_in_ep, ep_ret, new


def _zeros_acc(L, P):
    acc = {k: jnp.zeros((L,), jnp.int32) for k in ACC_INT}
    acc["ret_sum"] = jnp.zeros((L,), jnp.float32)
    if P:
        acc["task_episodes"] = jnp.zeros((L, P), jnp.int32)
        acc["task_successes"] = jnp.zeros((L, P), jnp.int32)
    return acc


def _where_tree(mask, a, b):
    return jax.tree.map(
        lambda x, y: jnp.where(mask.reshape(mask.shape + (1,) * (x.ndim - mask.ndim)), x, y),
        a, b)


def _buffer_ids(tree):
    """The device buffers a pytree of arrays holds (pointer per addressable shard)."""
    out = set()
    for x in jax.tree.leaves(tree):
        for s in getattr(x, "addressable_shards", ()):
            out.add(s.data.unsafe_buffer_pointer())
    return out


def _unshared(new, old):
    """`new` with every leaf that shares a device buffer with `old` (or with another leaf of
    `new`) replaced by a copy, so donating `new` can never invalidate `old`."""
    taken = _buffer_ids(old)

    def fresh(x):
        ids = _buffer_ids(x)
        if ids & taken or isinstance(x, np.ndarray):
            x = jnp.array(x, copy=True)
            ids = _buffer_ids(x)
        taken.update(ids)
        return x
    return jax.tree.map(fresh, new)


def _runtime_owned(tree):
    """Every leaf of `tree` as an array in a buffer the jax runtime allocated itself (work order
    DC1).  jnp.asarray(numpy) on CPU gives an array that is a VIEW of numpy's memory; such a
    buffer must never enter a program that donates it (see READ_ONLY).  jnp.asarray first, then
    a copy made on the device (jnp.array of a jax array with copy=True), one leaf at a time so
    at most one leaf is held twice.  Values are unchanged, bit for bit."""
    return jax.tree.map(lambda x: jnp.array(jnp.asarray(x), copy=True), tree)


# ======================================================================================
class Grid:
    """L lanes x n_envs environments, run in segments on the device.

    algo        an AlgoAdapter (not yet built; Grid calls build())
    env         an EnvAdapter; slots are used when it declares slot_schema() (A11)
    hp          static hyperparameters for algo.build (n_envs is filled in)
    traced_hp   names of TRACED hyperparameters passed PER LANE (others are constants)
    fold_slots  slots compiled in as constants: a sequence of names (folded at their reference
                value) or a mapping {name: value}.  Product use folds nothing.
    donate      let each segment reuse the input state's memory (the input GridState is
                then consumed).  Off by default so a state can be run twice.  Only the parts
                a segment rewrites are donated: slots and traced hyperparameters (READ_ONLY)
                are not, and the new state holds the same arrays.  fork() never
                consumes its input: its output shares no buffer with it, so with donate=True
                one may fork, run the children, and still run the source.
    per_update_metrics
                0 (default): a segment reports only the LAST update's metrics (Snapshot.metrics).
                n > 0: it also reports EVERY update of the segment, in order
                (Snapshot.metrics_per_update, {name: (updates, L, ...)}), from a buffer of n
                updates that lives only inside the segment program (not in the GridState, so
                save/load/fork are unchanged); a segment that would apply more than n updates
                is refused before it runs.  The size is fixed at construction because a buffer
                sized per call would compile one program per segment length.
    """

    def __init__(self, algo, env, *, n_lanes: int, n_envs: int, hp: Optional[dict] = None,
                 traced_hp: Sequence[str] = (), fold_slots=(), donate: bool = False,
                 per_update_metrics: int = 0):
        self.algo, self.env = algo, env
        self.L, self.E = int(n_lanes), int(n_envs)
        if self.L < 1 or self.E < 1:
            raise ValueError("n_lanes and n_envs must be >= 1")
        self.obs_spec, self.act_spec, self.ep_len, _ = env.specs()
        hp = dict(hp or {})
        if getattr(algo, "requires_n_envs", False):
            if "n_envs" in hp and int(hp["n_envs"]) != self.E:
                raise ValueError("hp n_envs=%r but the grid has n_envs=%d" % (hp["n_envs"], self.E))
            hp["n_envs"] = self.E
        self.traced_hp = tuple(traced_hp)
        schema = algo.hp_schema()
        for k in self.traced_hp:
            if schema.get(k) != TRACED:
                raise ValueError("traced_hp %r is not TRACED in %s.hp_schema()" % (k, algo.name))
        hp["_axes"] = self.traced_hp
        hp["_obs_dim"] = self.obs_spec.shape[-1]
        hp["_act_dim"] = self.act_spec.shape[-1]
        algo.build(self.obs_spec, self.act_spec, hp)
        self.hp = hp
        self.hp_defaults = {k: float(getattr(algo, "_hp", {}).get(k, hp.get(k, 0.0)))
                            for k in self.traced_hp}

        self.slot_schema = dict(getattr(env, "slot_schema", lambda: {})() or {})
        self.truncation_semantics = getattr(env, "truncation_semantics", "termination_only")
        if self.truncation_semantics not in ("termination_only", "reports_truncated",
                                             "done_includes_truncation"):
            raise ValueError(
                "%s declares truncation_semantics=%r, which is not one of "
                "{'termination_only','reports_truncated','done_includes_truncation'}"
                % (env.describe(), self.truncation_semantics))
        # slots that follow a learner hyperparameter (SlotSpec.follows; maze_pool's
        # shaping_gamma follows gamma): filled in per lane by _bind_learner
        self._follow = {k: s for k, s in self.slot_schema.items()
                        if getattr(s, "follows", None)}
        if isinstance(fold_slots, Mapping):
            fold = dict(fold_slots)
        else:
            fold = {k: self.slot_schema[k].reference if k in self.slot_schema else None
                    for k in fold_slots}
        for k, v in fold.items():
            if k not in self.slot_schema:
                raise ValueError("fold_slots: %r is not a slot of %s" % (k, env.describe()))
            if not self.slot_schema[k].foldable:
                raise ValueError("fold_slots: slot %r is declared foldable=False (its folded "
                                 "and passed programs differ on some backend)" % k)
        self.fold_slots = {k: self.slot_schema[k].check(v) for k, v in fold.items()}
        self.n_tasks = int(getattr(env, "n_tasks", 0) or 0)

        self.U = int(getattr(algo, "update_every_iters", lambda: 1)())
        ls = int(algo.learning_starts(hp))
        self.learning_starts = ls
        k = 1
        while (k * self.E < ls or algo.pool_size_after(k * self.E) < algo.min_pool_size()):
            k += 1
            if k > 10_000_000:
                raise ValueError("the pool never reaches min_pool_size")
        self.first_update_it = k          # updates happen at it+1 >= k with (it+1) % U == 0
        self.donate = bool(donate)
        self.per_update_metrics = int(per_update_metrics)
        if self.per_update_metrics < 0:
            raise ValueError("per_update_metrics must be >= 0")
        self._seg = None
        self._eval_cache = {}
        self._gather = jax.jit(lambda c, idx: jax.tree.map(lambda x: x[idx], c))

    # ---- environment calls (with or without slots) ---------------------------------
    def _reset_s(self, key, slots):
        if self.slot_schema:
            return self.env.reset_s(key, slots)
        return self.env.reset(key)

    def _step_s(self, st, a, slots):
        if self.slot_schema:
            return self.env.step_s(st, a, slots)
        return self.env.step(st, a)

    # ---- host-side validation ------------------------------------------------------
    def _check_slots(self, values: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        out = {}
        for k, v in values.items():
            if k not in self.slot_schema:
                raise ValueError("unknown slot %r (slots: %s)" % (k, sorted(self.slot_schema)))
            out[k] = self.slot_schema[k].check(v)
        return out

    def _per_lane(self, spec, L, what):
        if spec is None:
            return [None] * L
        if isinstance(spec, Mapping):
            return [spec] * L
        spec = list(spec)
        if len(spec) != L:
            raise ValueError("%s: give one entry per lane (%d), got %d" % (what, L, len(spec)))
        return spec

    def reference_slots(self):
        return {k: s.check(s.reference) for k, s in self.slot_schema.items()}

    # ---- slots that follow the learner (SlotSpec.follows, work order K4) -------------
    def _learner_static(self, name):
        """The algorithm's static value of hyperparameter `name`, or None if it has none."""
        v = getattr(self.algo, "_hp", {}).get(name, self.hp.get(name))
        return None if v is None else float(v)

    def _bind_learner(self, slots, hp, explicit):
        """Fill every slot that follows a learner hyperparameter with the learner's value, lane
        by lane, in place.  slots / hp: {name: numpy array with a leading lane axis}; explicit:
        {slot name: lanes on which the caller set that slot by hand}.  A hand-set value that
        differs from the learner's is refused on every lane, naming the lanes; slots the caller
        did not set are filled with the learner's value."""
        for k, spec in self._follow.items():
            if k not in slots:
                continue
            name = spec.follows
            if name in hp:
                lv = [float(x) for x in np.asarray(hp[name]).reshape(-1)]
            else:
                v = self._learner_static(name)
                if v is None:
                    continue
                lv = [v] * self.L
            want = np.stack([spec.check(v) for v in lv])
            bad = [i for i in sorted(explicit.get(k, ()))
                   if not np.array_equal(slots[k][i], want[i])]
            if bad:
                raise ValueError(
                    "slot %r follows the learner's %s and is filled in by the runner, but lane(s) "
                    "%s set it to %s where the learner's %s is %s; leave %r unset"
                    % (k, name, bad, [slots[k][i].tolist() for i in bad], name,
                       [want[i].tolist() for i in bad], k))
            slots[k][...] = want
        return slots

    @staticmethod
    def _explicit(per_lane):
        """{slot name: lanes whose mapping names it} for a per-lane list of mappings."""
        out = {}
        for i, v in enumerate(per_lane):
            for k in (v or {}):
                out.setdefault(k, set()).add(i)
        return out

    # ---- init ----------------------------------------------------------------------
    def init(self, seeds: Sequence[int], slots=None, hp=None) -> GridState:
        """seeds: one per lane (lanes with equal seeds and settings are TWINs).  slots / hp:
        None, one mapping for every lane, or a list with one mapping (or None) per lane."""
        seeds = [int(s) for s in seeds]
        if len(seeds) != self.L:
            raise ValueError("init: %d seeds for %d lanes" % (len(seeds), self.L))
        ref = self.reference_slots()
        lane_slots = []
        per_lane_slots = self._per_lane(slots, self.L, "slots")
        for v in per_lane_slots:
            d = dict(ref)
            d.update(self._check_slots(v or {}))
            lane_slots.append(d)
        lane_hp = []
        for v in self._per_lane(hp, self.L, "hp"):
            v = dict(v or {})
            bad = set(v) - set(self.traced_hp)
            if bad:
                raise ValueError("hp %s are not traced in this grid (traced_hp=%s)"
                                 % (sorted(bad), self.traced_hp))
            d = dict(self.hp_defaults)
            d.update({k: float(x) for k, x in v.items()})
            lane_hp.append(d)
        slots_np = {k: np.stack([s[k] for s in lane_slots]) for k in ref}
        hp_np = {k: np.asarray([h[k] for h in lane_hp], np.float32) for k in self.traced_hp}
        if self._follow:
            self._bind_learner(slots_np, hp_np, self._explicit(per_lane_slots))
        # through _runtime_owned: these are built on the host (DC1; slots and hp are READ_ONLY and
        # not donated today, it and updates are donated)
        slots_arr = _runtime_owned(slots_np)
        hp_arr = _runtime_owned(hp_np)

        parts = [self.algo.init(jax.random.PRNGKey(s), self.obs_spec, self.act_spec, self.hp)
                 for s in seeds]
        algo_st = jax.tree.map(lambda *x: jnp.stack(x), *parts)
        pool = self.algo.make_pool(self.obs_spec, self.act_spec, self.hp, self.L)
        keys = jnp.stack([jax.random.split(jax.random.PRNGKey(s + 1000), self.E) for s in seeds])
        env_st, obs = jax.jit(jax.vmap(jax.vmap(self._reset_s, in_axes=(0, None))))(keys, slots_arr)
        core = dict(algo=algo_st, pool=pool, env=env_st, obs=obs,
                    steps_in_ep=jnp.zeros((self.L, self.E), jnp.int32),
                    ep_ret=jnp.zeros((self.L, self.E), jnp.float32),
                    slots=slots_arr, hp=hp_arr, acc=_zeros_acc(self.L, self.n_tasks),
                    metrics=self._zero_metrics(algo_st, pool, hp_arr),
                    updates=_runtime_owned(np.int32(0)), it=_runtime_owned(np.int32(0)))
        return GridState(core, [LaneInfo(seed=s) for s in seeds])

    def _zero_metrics(self, algo_st, pool, hp_arr):
        lane = lambda t: jax.tree.map(lambda x: x[0], t)
        shp = jax.eval_shape(lambda s, p, h: self.algo.update(s, p, h)[1],
                             lane(algo_st), lane(pool), lane(hp_arr))
        return jax.tree.map(lambda s: jnp.zeros((self.L,) + s.shape, s.dtype), shp)

    # ---- the segment program -------------------------------------------------------
    def _build_segment(self):
        algo, E, U, k_min = self.algo, self.E, self.U, self.first_update_it
        ep_len, LS = int(self.ep_len), self.learning_starts
        fold = {k: jnp.asarray(v) for k, v in self.fold_slots.items()}
        float_obs = jnp.issubdtype(jnp.dtype(self.obs_spec.dtype), jnp.floating)
        P = self.n_tasks
        reports_trunc = (self.truncation_semantics == "reports_truncated")
        want_reset_done = bool(getattr(algo, "accepts_reset_done", False))

        def lane_slots(sl):
            return {k: (fold[k] if k in fold else v) for k, v in sl.items()}

        prep = getattr(self.env, "prepare_slots", None) if self.slot_schema else None

        def lane_derived(sl):
            """The values the environment DERIVES from a lane's slots (prepare_slots, e.g.
            maze_pool's cumulative task weights), computed ONCE per segment outside the loop.
            Only the derived entries: the slots themselves still enter lane_iter as before
            (folded ones as compiled-in constants there)."""
            if prep is None:
                return {}
            full = lane_slots(sl)
            return {k: v for k, v in prep(full).items() if k not in full}

        def lane_iter(it, algo_st, pool, env_st, obs, sie, ep_ret, acc, sl, dsl, hpt):
            sl = dict(lane_slots(sl), **dsl)
            rng, k_act = jax.random.split(algo_st.rng)
            if LS > 0:
                a_w = algo.act(algo_st, obs, k_act, MODE_WARMUP, hpt)
                a_e = algo.act(algo_st, obs, k_act, MODE_EXPLORE, hpt)
                action = jnp.where(it * E < LS, a_w, a_e)
            else:
                action = algo.act(algo_st, obs, k_act, MODE_EXPLORE, hpt)
            nst, nobs, rew, done, info = jax.vmap(self._step_s, in_axes=(0, 0, None))(
                env_st, action, sl)
            rng, k_reset = jax.random.split(rng)
            keys = jax.random.split(k_reset, E)
            fst, fobs = jax.vmap(self._reset_s, in_axes=(0, None))(keys, sl)
            zeros_b = jnp.zeros((E,), jnp.bool_)
            nan_obs = jnp.any(jnp.isnan(nobs), axis=-1) if float_obs else None
            if reports_trunc:
                missing = [k for k in ("terminated", "truncated") if k not in info]
                if missing:
                    raise KeyError(
                        "%s declares truncation_semantics='reports_truncated' but step_s() "
                        "returned info without %s (got %r). A5.1: the runner reads "
                        "info['terminated'] verbatim and uses info['truncated'] for resets."
                        % (self.env.describe(), " and ".join(repr(m) for m in missing),
                           sorted(info)))
                reset_done, term_f, rew_c, sie, ep_ret, acc = bookkeep(
                    rew, info["terminated"], info.get("success", zeros_b),
                    info.get("timeout", zeros_b), sie, ep_ret, acc, ep_len,
                    info.get("task_index") if P else None, nan_obs,
                    truncated=info["truncated"])
            else:
                reset_done, term_f, rew_c, sie, ep_ret, acc = bookkeep(
                    rew, done, info.get("success", zeros_b), info.get("timeout", zeros_b),
                    sie, ep_ret, acc, ep_len, info.get("task_index") if P else None, nan_obs)
            nobs_c = jnp.nan_to_num(nobs, nan=0.0) if float_obs else nobs
            env_new = _where_tree(reset_done, fst, nst)
            obs_new = jnp.where(reset_done[:, None], fobs, nobs_c)
            if want_reset_done:
                pool = algo.pool_insert(pool, obs, action, rew_c, nobs_c, term_f,
                                        reset_done=reset_done.astype(jnp.float32))
            else:
                pool = algo.pool_insert(pool, obs, action, rew_c, nobs_c, term_f)
            return algo_st._replace(rng=rng), pool, env_new, obs_new, sie, ep_ret, acc

        v_iter = jax.vmap(lane_iter, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        v_update = jax.vmap(algo.update)
        K = self.per_update_metrics

        def body(_, carry, dsl, ro=None):
            # ro: the read-only inputs (slots, hp) of the donated program, which keeps them out
            # of the loop carry; None in the program without donation, which carries them as
            # it always has (that program is unchanged).
            if K:
                c, hist, nh = carry
            else:
                c = carry
            src = c if ro is None else ro
            it = c["it"]
            algo_st, pool, env_st, obs, sie, ep_ret, acc = v_iter(
                it, c["algo"], c["pool"], c["env"], c["obs"], c["steps_in_ep"], c["ep_ret"],
                c["acc"], src["slots"], dsl, src["hp"])
            nxt = it + 1
            due = jnp.logical_and(nxt % U == 0, nxt >= k_min)

            if K:
                def do(args):
                    s, m, n, h, k = args
                    s2, m2 = v_update(s, pool, src["hp"])
                    h = jax.tree.map(lambda buf, x: buf.at[k].set(x), h, m2)
                    return s2, m2, n + 1, h, k + 1
                algo_st, metrics, updates, hist, nh = jax.lax.cond(
                    due, do, lambda a: a, (algo_st, c["metrics"], c["updates"], hist, nh))
            else:
                def do(args):
                    s, m, n = args
                    s2, m2 = v_update(s, pool, src["hp"])
                    return s2, m2, n + 1
                algo_st, metrics, updates = jax.lax.cond(due, do, lambda a: a,
                                                         (algo_st, c["metrics"], c["updates"]))
            c = dict(c, algo=algo_st, pool=pool, env=env_st, obs=obs, steps_in_ep=sie,
                     ep_ret=ep_ret, acc=acc, metrics=metrics, updates=updates, it=nxt)
            return (c, hist, nh) if K else c

        def seg(core, n_iters):
            dsl = jax.vmap(lane_derived)(core["slots"]) if prep is not None else {}      # once per segment, per lane
            loop = lambda i, carry: body(i, carry, dsl)
            if not K:
                return jax.lax.fori_loop(0, n_iters, loop, core)
            hist = jax.tree.map(lambda z: jnp.zeros((K,) + z.shape, z.dtype), core["metrics"])
            return jax.lax.fori_loop(0, n_iters, loop, (core, hist, jnp.int32(0)))

        if not self.donate:
            return jax.jit(seg, donate_argnums=())

        def seg_donated(rw, ro, n_iters):
            """The segment with donation (work order DC1): `rw` is the state without READ_ONLY,
            donated, and every leaf of it is rewritten; `ro` holds READ_ONLY, is not donated and
            is not returned (the caller puts the same arrays back into the new state)."""
            dsl = jax.vmap(lane_derived)(ro["slots"]) if prep is not None else {}
            loop = lambda i, carry: body(i, carry, dsl, ro)
            if not K:
                return jax.lax.fori_loop(0, n_iters, loop, rw)
            hist = jax.tree.map(lambda z: jnp.zeros((K,) + z.shape, z.dtype), rw["metrics"])
            return jax.lax.fori_loop(0, n_iters, loop, (rw, hist, jnp.int32(0)))

        return jax.jit(seg_donated, donate_argnums=(0,))

    def updates_in(self, it0: int, n_iters: int) -> int:
        """How many updates iterations it0 .. it0+n_iters-1 apply (the rule of the segment
        program: after iteration it when (it+1) % U == 0 and it+1 >= first_update_it)."""
        lo = max(int(it0) + 1, self.first_update_it)
        hi = int(it0) + int(n_iters)
        if hi < lo:
            return 0
        return hi // self.U - (lo - 1) // self.U

    # ---- public API ----------------------------------------------------------------
    def run_segment(self, gs: GridState, n_iters: int, *, slots=None, hp=None
                    ) -> Tuple[GridState, Snapshot]:
        """Run n_iters iterations.  slots / hp (None, one mapping for all lanes, or one per
        lane) change the given lanes' settings before the segment starts."""
        core = dict(gs.core)
        per_lane_slots = None
        if slots is not None:
            per_lane_slots = self._per_lane(slots, self.L, "slots")
            new = {k: np.array(v) for k, v in core["slots"].items()}
            for i, v in enumerate(per_lane_slots):
                for k, x in self._check_slots(v or {}).items():
                    new[k][i] = x
            core["slots"] = _runtime_owned(new)
        if hp is not None:
            new = {k: np.array(v) for k, v in core["hp"].items()}
            for i, v in enumerate(self._per_lane(hp, self.L, "hp")):
                for k, x in (v or {}).items():
                    if k not in new:
                        raise ValueError("hp %r is not traced in this grid" % k)
                    new[k][i] = float(x)
            core["hp"] = _runtime_owned({k: np.asarray(v, np.float32) for k, v in new.items()})
        if self._follow and (slots is not None or hp is not None):
            new = {k: np.array(v) for k, v in core["slots"].items()}
            self._bind_learner(new, {k: np.asarray(v) for k, v in core["hp"].items()},
                               self._explicit(per_lane_slots or []))
            core["slots"] = _runtime_owned(new)
        for k, v in self.fold_slots.items():
            got = np.asarray(core["slots"][k])
            if not np.all(got == v[None]):
                raise ValueError("slot %r is folded at %r but a lane holds another value" % (k, v))
        if self._seg is None:
            self._seg = self._build_segment()
        K = self.per_update_metrics
        if K:
            it0 = int(core["it"])
            want = self.updates_in(it0, n_iters)
            if want > K:
                raise ValueError("this segment (iterations %d .. %d) applies %d updates but the "
                                 "grid keeps at most per_update_metrics=%d per segment; run "
                                 "shorter segments or build the Grid with a larger "
                                 "per_update_metrics" % (it0, it0 + int(n_iters) - 1, want, K))
        n = jnp.int32(int(n_iters))
        if self.donate:
            # READ_ONLY is passed as its own, not donated, input and comes back as the same
            # arrays (work order DC1, see READ_ONLY)
            ro = {k: core[k] for k in READ_ONLY}
            res = self._seg({k: v for k, v in core.items() if k not in READ_ONLY}, ro, n)
            res = (dict(res[0], **ro),) + tuple(res[1:]) if K else dict(res, **ro)
        else:
            res = self._seg(core, n)
        if not K:
            gs2 = GridState(res, gs.lanes)
            return gs2, self.snapshot(gs2)
        out, hist, nh = res
        nh = int(nh)
        if nh != want:
            raise RuntimeError("the segment applied %d updates, the host rule says %d" % (nh, want))
        gs2 = GridState(out, gs.lanes)
        per = {k: np.asarray(v)[:nh] for k, v in hist.items()}
        return gs2, self.snapshot(gs2)._replace(metrics_per_update=per)

    def snapshot(self, gs: GridState) -> Snapshot:
        c = gs.core
        return Snapshot(it=int(c["it"]), acc={k: np.asarray(v) for k, v in c["acc"].items()},
                        metrics={k: np.asarray(v) for k, v in c["metrics"].items()},
                        updates=int(c["updates"]))

    def segment_cache_size(self) -> int:
        return 0 if self._seg is None else int(self._seg._cache_size())

    def fork(self, gs: GridState, plan: Sequence[Union[Keep, Child, Pad]], *,
             allow_mid_rollout: bool = False) -> Tuple[GridState, List[dict]]:
        """A new grid of the same width.  -> (GridState, layout) with layout[i] describing
        lane i: {"role", "src", "stream", "slots_changed", "hp_changed"}.

        fork does not consume `gs`: every leaf of the new state is a buffer of its own, none
        shared with `gs`, so running the new state with donate=True leaves `gs` runnable (fork,
        run the children, then run the source)."""
        plan = list(plan)
        if len(plan) != self.L:
            raise ValueError("fork plan has %d entries for %d lanes" % (len(plan), self.L))
        for i, p in enumerate(plan):
            if not isinstance(p, (Keep, Child, Pad)):
                raise TypeError("plan[%d] is %r; use Keep(), Child(...) or Pad(...)" % (i, p))
            if isinstance(p, (Child, Pad)):
                if not 0 <= p.src < self.L:
                    raise ValueError("plan[%d].src=%d out of range" % (i, p.src))
                if not isinstance(plan[p.src], Keep):
                    raise ValueError("plan[%d] copies lane %d, but plan[%d] is not Keep(): a "
                                     "source lane must stay where it is" % (i, p.src, p.src))
            if isinstance(p, Child) and int(p.stream) < 0:
                raise ValueError("plan[%d].stream must be >= 0" % i)
        it = gs.it
        if self.U > 1 and it % self.U != 0 and not allow_mid_rollout:
            raise ValueError("fork at iteration %d is not on an update boundary (every %d "
                             "iterations); pass allow_mid_rollout=True to fork anyway" % (it, self.U))
        idx = np.array([i if isinstance(p, Keep) else p.src for i, p in enumerate(plan)],
                       np.int32)
        lane_part = {k: v for k, v in gs.core.items() if k not in ("it", "updates")}
        core = dict(self._gather(lane_part, jnp.asarray(idx)))
        # fresh copies: the input state is not consumed by fork (see _unshared)
        core["it"] = jnp.array(gs.core["it"], copy=True)
        core["updates"] = jnp.array(gs.core["updates"], copy=True)
        slots = {k: np.array(v) for k, v in core["slots"].items()}
        hp = {k: np.array(v) for k, v in core["hp"].items()}
        rng = core["algo"].rng
        lanes, layout = list(gs.lanes), []
        for i, p in enumerate(plan):
            if isinstance(p, Keep):
                layout.append(dict(role=gs.lanes[i].role, src=i, stream=0,
                                   slots_changed={}, hp_changed={}))
                continue
            src = gs.lanes[p.src]
            if isinstance(p, Pad):
                lanes[i] = LaneInfo(seed=src.seed, streams=src.streams, role="pad",
                                    parent=p.src, forks=src.forks + 1)
                layout.append(dict(role="pad", src=p.src, stream=0, slots_changed={},
                                   hp_changed={}))
                continue
            sc = self._check_slots(p.slots or {})
            for k, v in sc.items():
                slots[k][i] = v
            hc = dict(p.hp or {})
            for k, v in hc.items():
                if k not in hp:
                    raise ValueError("Child hp %r is not traced in this grid" % k)
                hp[k][i] = float(v)
            s = int(p.stream)
            if s:
                rng = rng.at[i].set(jax.random.fold_in(rng[i], s))
            lanes[i] = LaneInfo(seed=src.seed, streams=src.streams + ((s,) if s else ()),
                                role="child", parent=p.src, forks=src.forks + 1)
            layout.append(dict(role="child", src=p.src, stream=s,
                               slots_changed={k: v.tolist() for k, v in sc.items()},
                               hp_changed=hc))
        if self._follow:
            self._bind_learner(slots, hp, self._explicit(
                [p.slots if isinstance(p, Child) else None for p in plan]))
        for k, v in self.fold_slots.items():
            if not np.all(slots[k] == v[None]):
                raise ValueError("fork changes folded slot %r" % k)
        core["slots"] = _runtime_owned(slots)
        core["hp"] = _runtime_owned({k: np.asarray(v, np.float32) for k, v in hp.items()})
        core["algo"] = core["algo"]._replace(rng=rng)
        return GridState(_unshared(core, gs.core), lanes), layout

    def lanes(self, gs: GridState) -> List[dict]:
        """Per-lane description: seed, streams, role, parent, current slot and hp values."""
        sl = {k: np.asarray(v) for k, v in gs.core["slots"].items()}
        hp = {k: np.asarray(v) for k, v in gs.core["hp"].items()}
        return [dict(index=i, seed=li.seed, streams=li.streams, role=li.role,
                     parent=li.parent, forks=li.forks,
                     slots={k: v[i].tolist() for k, v in sl.items()},
                     hp={k: float(v[i]) for k, v in hp.items()})
                for i, li in enumerate(gs.lanes)]

    # ---- evaluation ----------------------------------------------------------------
    def _build_eval(self, ref_env, episodes_per_task, mode):
        algo = self.algo
        ref = {k: jnp.asarray(s.check(s.reference)) for k, s in ref_env.slot_schema().items()}
        T = int(ref["time_limit"]) if "time_limit" in ref else int(ref_env.specs()[2])
        R = int(ref_env.n_tasks)
        W = R * int(episodes_per_task)
        tasks = jnp.tile(jnp.arange(R, dtype=jnp.int32), int(episodes_per_task))
        amode = MODE_EVAL_DET if mode == "greedy" else MODE_EVAL_STOCH
        dist_fn = getattr(ref_env, "goal_distance", None)

        def lane_eval(algo_st, key):
            st, obs = jax.vmap(lambda t: ref_env.reset_task(key, t, ref))(tasks)
            keys = jax.random.split(key, T)

            def step(carry, k):
                st, obs, alive, succ, steps, ret, endd = carry
                a = algo.act(algo_st, obs, k, amode, {})
                nst, nobs, r, d, info = jax.vmap(ref_env.step_s, in_axes=(0, 0, None))(st, a, ref)
                ok = info["success"] if "success" in info else jnp.zeros((W,), jnp.bool_)
                live = alive > 0
                ret = ret + jnp.where(live, r, 0.0)
                steps = steps + live.astype(jnp.int32)
                succ = jnp.logical_or(succ, jnp.logical_and(live, ok))
                ended = (d > 0.5) if d.dtype != jnp.bool_ else d
                if dist_fn is not None:     # the distance where the episode ended
                    endd = jnp.where(jnp.logical_and(live, ended), jax.vmap(dist_fn)(nst), endd)
                alive = jnp.where(jnp.logical_and(live, ended), 0, alive)
                return (nst, nobs, alive, succ, steps, ret, endd), None

            init = (st, obs, jnp.ones((W,), jnp.int32), jnp.zeros((W,), jnp.bool_),
                    jnp.zeros((W,), jnp.int32), jnp.zeros((W,), jnp.float32),
                    jnp.full((W,), -1, jnp.int32))
            (_, _, _, succ, steps, ret, endd), _ = jax.lax.scan(step, init, keys)
            return succ, steps, ret, endd

        return jax.jit(jax.vmap(lane_eval))

    def evaluate(self, gs: GridState, ref_env, *, episodes_per_task: int = 1,
                 mode: str = "greedy", counter: int = 0) -> EvalResult:
        """Every lane, on every task of `ref_env`, under ref_env's REFERENCE slot values.
        mode "greedy" (the policy's mode) or "sample" (keys fold_in(PRNGKey(seed+2000),
        counter)).  Reads only the lanes' algorithm states."""
        if mode not in ("greedy", "sample"):
            raise ValueError("mode must be 'greedy' or 'sample'")
        ck = (id(ref_env), int(episodes_per_task), mode)
        if ck not in self._eval_cache:
            self._eval_cache[ck] = (ref_env, self._build_eval(ref_env, episodes_per_task, mode))
        fn = self._eval_cache[ck][1]
        keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(li.seed + 2000), int(counter))
                          for li in gs.lanes])
        succ, steps, ret, endd = fn(gs.core["algo"], keys)
        succ, steps, ret, endd = np.asarray(succ), np.asarray(steps), np.asarray(ret), np.asarray(endd)
        R = int(ref_env.n_tasks)
        per_task = succ.reshape(self.L, int(episodes_per_task), R).mean(axis=1)
        fail_d = None
        if getattr(ref_env, "goal_distance", None) is not None:
            f = np.where(~succ & (endd >= 0), endd.astype(np.float64), np.nan)
            f = f.reshape(self.L, int(episodes_per_task), R)
            n = np.sum(~np.isnan(f), axis=1)
            fail_d = np.where(n > 0, np.nansum(f, axis=1) / np.maximum(n, 1), np.nan)
        return EvalResult(success_rate=succ.mean(axis=1), mean_steps=steps.mean(axis=1),
                          mean_return=ret.mean(axis=1), per_task_success=per_task,
                          fail_end_distance=fail_d)

    # ---- save / load / describe ----------------------------------------------------
    def save(self, gs: GridState) -> bytes:
        leaves, treedef = jax.tree_util.tree_flatten(gs.core)
        buf = io.BytesIO()
        pickle.dump(dict(leaves=[np.asarray(x) for x in leaves], treedef=str(treedef),
                         lanes=[li.__dict__ for li in gs.lanes]), buf, protocol=4)
        return buf.getvalue()

    def load(self, blob: bytes, like: GridState) -> GridState:
        """Restore a state saved by save().  `like` is any state of this grid (it supplies
        the tree structure, which is checked against the saved one).  Every leaf of the result
        is a buffer the runtime allocated (_runtime_owned), so it may be run with donate=True."""
        d = pickle.loads(blob)
        _, treedef = jax.tree_util.tree_flatten(like.core)
        if str(treedef) != d["treedef"]:
            raise ValueError("saved state does not belong to this grid's structure")
        # _runtime_owned, not jnp.asarray: every restored leaf gets a buffer of its own, so a
        # Grid with donate=True may run the restored state (work order DC1, READ_ONLY)
        core = jax.tree_util.tree_unflatten(treedef, list(_runtime_owned(d["leaves"])))
        return GridState(core, [LaneInfo(**x) for x in d["lanes"]])

    def manifest(self) -> dict:
        """What this grid is, for a run record: versions, sizes, settings and the GPU memory
        policy actually in force."""
        dev = jax.devices()[0]
        try:
            stats = dev.memory_stats() or {}
        except Exception:
            stats = {}
        return dict(engine_version=ENGINE_VERSION, jax_version=jax.__version__,
                    backend=dev.platform, device=str(dev), algo=self.algo.name,
                    env=self.env.describe(), n_lanes=self.L, n_envs=self.E,
                    hp={k: v for k, v in self.hp.items() if not k.startswith("_")},
                    traced_hp=list(self.traced_hp),
                    fold_slots={k: v.tolist() for k, v in self.fold_slots.items()},
                    update_every_iters=self.U, first_update_iteration=self.first_update_it,
                    per_update_metrics=self.per_update_metrics,
                    bytes_limit=stats.get("bytes_limit"),
                    XLA_PYTHON_CLIENT_MEM_FRACTION=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
                    XLA_PYTHON_CLIENT_PREALLOCATE=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"))
