"""core.api -- the CORE_API contract surface, as executable Python.

This module is DOCUMENTATION THAT RUNS.  It defines the specs, the mode vocabulary, the
config records, and the two adapter base classes whose method signatures ARE the contract.
Nothing here imports jax; an adapter author reads this file and nothing else.

--------------------------------------------------------------------------------------
DIVERGENCES FROM CORE_API.md v0 -- three amendments, each argued.  These are RAISED, not
taken silently (the contract asked for that).  Everything else follows the doc verbatim.

A1. update(state, POOL, hp_traced) instead of update(state, BATCH, hp_traced).
    The doc has the engine sample the batch.  That cannot be done without breaking the
    thing acceptance item 1 requires: the reference implementation draws its replay indices
    from its OWN rng chain, as the 2nd of a 4-way split of state.rng.  For the engine to
    sample, it would have to reproduce each algorithm's split arity and slot ordering --
    i.e. the engine would have to know the algorithm's rng layout, which is exactly the
    coupling the adapter exists to remove.
    Handing the pool in is also strictly MORE general, not less: prioritized replay, n-step
    windows, recurrent sequence slices and HER all choose their own sampling, and a fixed
    `batch` argument silently hard-codes "uniform iid transitions" -- an assumption that is
    itself algorithm-specific.  The engine keeps what it should own (allocation, lane
    stacking, donation, lifetime); the algorithm keeps what it should own (layout and
    sampling policy).  The pool is READ-ONLY inside update by contract.

A2. The algorithm supplies make_pool / pool_insert / min_pool_size.
    Corollary of A1: if the algorithm samples, it must also define the layout.  The engine
    still owns storage and placement, and treats the pool as an opaque pytree.

A3. The mode vocabulary is {warmup, explore, eval_det, eval_mean, eval_stoch}, not
    {explore, eval_det, eval_stoch}.
      warmup     -- the pre-learning-starts action distribution.  The reference draws
                    uniform[-1,1], NOT the untrained policy; without this mode the engine
                    would have to hard-code that convention, which is an algorithm's choice.
      eval_mean  -- the closed-form/quadrature mean action.  It is one of the two columns
                    the evaluation protocol records for BOTH algorithm families, so it is
                    not a deployment-specific detail.
    eval_stoch is kept for adapters that want it; the engine does not require it.

A4 (not a divergence, a gap the doc leaves open): learning_starts is algorithm-owned and
    is exposed as a method.  The doc's RunCfg does not carry it and should not -- it is a
    property of the algorithm, not of the run.

A5. EnvAdapter.truncation_semantics -- the adapter DECLARES how its `done` treats the
    time limit (EX-05, 2026-08-05).  The v0 contract already said "done is TERMINATION only",
    but nothing checked it and two shipped env ids violate it: h1-* and hb14_* route to
    MJXMultiTaskEnv / MJXHumanoidBench14Env, whose step returns done = terminated | truncated
    (mjx_env_multitask.py:596) and whose separate terminated/truncated flags (:605, already
    computed!) are dropped by the wrapper.  A dropped flag that silently changes the Bellman
    target is exactly the class of defect a contract exists to prevent, so the declaration is
    now part of the contract and the engine refuses to guess.  See
    exwave/truncfix/DERIVATION.md for what the two conventions each converge to.

    A5.1 (D-1, same campaign).  "reports_truncated" requires BOTH info["terminated"] and
    info["truncated"], and the engine reads `terminated` DIRECTLY.  The first cut of A5 had
    the engine reconstruct it as `done & ~truncated`, which is wrong on exactly one row: the
    step where a real termination lands ON the time limit (the humanoid falls at step H).
    There `done & ~truncated` is False, so the real terminal is ERASED and the critic
    bootstraps through an absorbing state.  envs_trunc.py's own header already said it
    refuses to reconstruct for this reason while the engine went and reconstructed anyway --
    the two disagreed, and the header was the one that was right.  Both flags are already
    computed by every env that can declare this, so consuming them costs nothing and the
    engine stops deriving a fact it was handed.
    `truncated` is not decoration under A5.1: the engine counts the rows where it disagrees
    with the engine's own at_limit, so an adapter whose episode limit has drifted from
    specs()[2] shows up as a number instead of as silence.

RESERVED hp KEYS.  The engine injects three underscore-prefixed keys into `hp` before
calling build(); adapters may read them and must not treat them as their own:
    _axes      tuple of hp names that are ACTUAL lane axes in this run.  An adapter uses
               it to keep the non-axis call shape identical to its reference implementation
               (a traced scalar that is constant across lanes is better folded than threaded).
    _obs_dim   int, convenience mirror of obs_spec.shape[-1]
    _act_dim   int, convenience mirror of act_spec.shape[-1]
--------------------------------------------------------------------------------------
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---- action/observation modes (amendment A3) ----------------------------------------
MODE_WARMUP = "warmup"
MODE_EXPLORE = "explore"
MODE_EVAL_DET = "eval_det"
MODE_EVAL_MEAN = "eval_mean"
MODE_EVAL_STOCH = "eval_stoch"
MODES = (MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH)

# ---- hp kinds ------------------------------------------------------------------------
STATIC = "static"      # baked at build time; a distinct value means a distinct compilation
TRACED = "traced"      # a jit argument; MAY be a lane axis


@dataclass(frozen=True)
class Spec:
    """Shape/dtype/bounds of one observation or action vector (per env, no batch axis)."""
    shape: Tuple[int, ...]
    dtype: str = "float32"
    low: Optional[float] = None
    high: Optional[float] = None

    @property
    def size(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class LaneSpec:
    """CORE_API section 3.  Lane set = seeds x cartesian product of the traced-hp grid,
    or an explicit list of (seed, hp) pairs when `explicit` is given.

    Lane ordering is SEED-MAJOR and is part of the contract: lane index
    k = i_seed * prod(len(v) for v in traced_hp_grid.values()) + (index in that product,
    in traced_hp_grid key order).  Downstream artifacts key on it, so it is not free to
    change."""
    seeds: List[int] = field(default_factory=lambda: [0])
    traced_hp_grid: Dict[str, List[Any]] = field(default_factory=dict)
    explicit: Optional[List[Tuple[int, Dict[str, Any]]]] = None

    def lanes(self) -> List[Tuple[int, Dict[str, Any]]]:
        if self.explicit is not None:
            return list(self.explicit)
        keys = list(self.traced_hp_grid.keys())
        combos: List[Dict[str, Any]] = [{}]
        for k in keys:
            combos = [dict(c, **{k: v}) for c in combos for v in self.traced_hp_grid[k]]
        return [(s, dict(c)) for s in self.seeds for c in combos]


@dataclass
class RunCfg:
    """CORE_API section 3."""
    total_steps: int = 2_000_000          # env steps PER LANE
    n_envs_per_lane: int = 1024
    utd: float = 0.25
    eval_every: int = 50_000              # 0 disables the in-run monitor eval
    eval_episodes: int = 8                # per lane, per column, for the in-run monitor
    ckpt_policy: str = "mid_final"        # mid_final | final | none
    log_every_iters: int = 10
    heartbeat_s: float = 60.0             # contract section 4 requires <= 120 s
    allow_cpu: bool = False               # waive the CUDA-device assertion (gates/smokes)
    dump_iters: Tuple[int, ...] = ()      # extra ckpts at these ITERATION indices; the
                                          # tier-1 gate's ladder rides on this


@dataclass
class RunReport:
    """CORE_API section 3: returned by GridTrainer.run.  Throughput uses the three
    canonical metrics of infra/common/fps_metrics.py -- never a bare 'fps'.

    memory: pool_bytes_per_lane, n_lanes, live_bytes (device bytes in use when the run ends),
    peak_bytes_in_use and bytes_limit (the device allocator's high-water mark and limit, bytes;
    None on a device that reports no memory statistics, e.g. CPU), host_mem_precheck.  The
    peak is per PROCESS on the pinned jaxlib 0.4.34, measured (engine._device_memory)."""
    engine_version: str = ""
    algo: str = ""
    env: str = ""
    n_lanes: int = 0
    lanes: List[Dict[str, Any]] = field(default_factory=list)
    cfg: Dict[str, Any] = field(default_factory=dict)
    throughput: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    timing: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dict(engine_version=self.engine_version, algo=self.algo, env=self.env,
                    n_lanes=self.n_lanes, lanes=self.lanes, cfg=self.cfg,
                    throughput=self.throughput, memory=self.memory, timing=self.timing,
                    notes=self.notes)


# --------------------------------------------------------------------------------------
# Adapters.  These are BASE CLASSES so the contract is greppable and NotImplementedError
# names the missing piece; the engine only duck-types, so a plain object with the same
# methods is equally acceptable.
# --------------------------------------------------------------------------------------
class AlgoAdapter:
    """CORE_API section 1.  Every method must be a pure function of its arguments.

    HARD CONSTRAINTS (these are what the three gates check):
      * update must be vmappable: no host callback, no python branch on traced data.
        lax.cond is allowed.
      * the rng consumption ORDER must be fixed and independent of hp values -- this is
        the entire source of tier-1 alignability.  Two lanes differing only in a traced hp
        must consume identical key sequences.
      * traced hyperparameters arrive as ARGUMENTS, never through a closure.
    """
    name = "unnamed"

    # ---- construction -----------------------------------------------------------------
    def hp_schema(self) -> Dict[str, str]:
        """{hp_name: STATIC | TRACED}.  Only TRACED names may appear in a lane grid."""
        raise NotImplementedError

    def metrics_schema(self) -> Dict[str, str]:
        """{metric_name: unit}.  The engine writes exactly these keys to the lane log."""
        raise NotImplementedError

    def build(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]) -> None:
        """Bake the STATIC hyperparameters.  Called once, before init.  An adapter that
        needs no build step may leave this as a no-op."""
        return None

    def init(self, rng, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]):
        """-> AlgoState (a pytree; MUST NOT contain the replay pool)."""
        raise NotImplementedError

    # ---- rollout ----------------------------------------------------------------------
    def act(self, state, obs_batch, rng, mode: str, hp_traced):
        """-> act_batch.  mode is a PYTHON string (static); hp_traced is a pytree of
        per-lane traced scalars.

        RANK (amendment A10, CONTRACT section 1.4).  The contract fixes only the
        LEADING axes of `act_batch`: those of `obs_batch` minus its feature axis.  The
        trailing ACTION axis is OPTIONAL.  A box family returns (..., act_dim); a
        DISCRETE family returns action INDICES of shape `obs_batch.shape[:-1]`, which
        has no such axis.  EVERY engine path that consumes this value must accept both
        ranks, judging on total element count rather than on rank -- an engine that
        accepts one rank on one path and refuses it on another is not making a demand
        of the adapter, it is contradicting itself.

        THIS CLAUSE IS ABOUT SHAPE, NOT ABOUT ACTION-SPACE TYPE.  A7 -- the engine must
        REFUSE box-only operations (`action_bounds` clipping) on a discrete space --
        is a separate, still-scheduled amendment, and nothing here does its job or
        excuses it.  Declared 2026-08-12, after the engine's merged eval was found to
        require the trailing axis while the engine's own training path never did.
        """
        raise NotImplementedError

    # ---- learning ---------------------------------------------------------------------
    def update(self, state, pool, hp_traced):
        """-> (AlgoState, metrics).  `pool` is READ-ONLY (amendment A1)."""
        raise NotImplementedError

    def learning_starts(self, hp: Dict[str, Any]) -> int:
        """Env steps before the first update (amendment A4)."""
        raise NotImplementedError

    # ---- replay pool (amendment A2) ---------------------------------------------------
    def make_pool(self, obs_spec: Spec, act_spec: Spec, hp: Dict[str, Any]):
        raise NotImplementedError

    def pool_insert(self, pool, obs, action, reward, next_obs, done):
        raise NotImplementedError

    def min_pool_size(self) -> int:
        """Engine holds off on update() until the pool holds at least this many rows."""
        raise NotImplementedError

    def pool_size_after(self, total_env_steps: int) -> int:
        """Rows the pool holds after `total_env_steps` env steps -- EXACT HOST ARITHMETIC.

        REQUIRED, and it has no default on purpose.  The engine gates the first update on
        this number (invariant I4: pool occupancy is host arithmetic, never a
        device->host sync), and pool LAYOUT belongs to the algorithm (amendment A2), so
        the engine has no basis on which to guess it.  An off-policy family typically
        returns min(total, buffer_size); an on-policy one returns its rollout occupancy.

        Declared 2026-08-12 (amendment A9).  The engine has always called it and every
        shipped family has always implemented it; what was missing was anyone SAYING so,
        which is the difference between a contract and a habit."""
        raise NotImplementedError

    # ---- checkpoint payload -----------------------------------------------------------
    def ckpt_payload(self, state) -> Dict[str, Any]:
        """What lane_ckpt persists.  Kept small: params, not the pool."""
        raise NotImplementedError

    # ---- optional ---------------------------------------------------------------------
    def header(self, hp: Dict[str, Any]) -> List[str]:
        return []

    def self_check(self, hp: Dict[str, Any]) -> List[str]:
        """Numeric self-checks run once at build.  Raise to abort the run."""
        return []

    def log_fragment(self, metrics_lane: Dict[str, Any]) -> str:
        """This family's contribution to one lane log line.  OPTIONAL -- the default below
        formats whatever `metrics_schema()` declared, so a family that does not care about
        presentation inherits a working line instead of an AttributeError.

        Declared 2026-08-12 (amendment A9).  The engine calls this at every log point that
        carries metrics; before the declaration `td3` and `dqn` did not implement it and
        could not complete a run with logging enabled, while `sac` and `ppo` could -- an
        asymmetry that existed only because two adapters were written against the engine's
        behaviour and two against the written contract."""
        return "  ".join("%s=%.4g" % (k, float(v))
                         for k, v in sorted(metrics_lane.items()))

    # ---- optional: update cadence (amendment A12, CONTRACT section 10) -----------------
    def update_every_iters(self) -> int:
        """Iterations between two update() calls under a runner that honours A12
        (vmaxrl.session, and engine.run since work order P).  1 means every iteration.  An
        on-policy family returns its rollout length, so each update sees exactly the
        experience collected since the last one.  A family that does not override it keeps
        the default, counts as not declaring A12, and is driven exactly as before."""
        return 1


class EnvAdapter:
    """CORE_API section 2.  reset/step must be vmappable with static shapes.

    AUTORESET IS NOT THE ADAPTER'S JOB.  The engine applies it unconditionally, every step,
    with a select against a freshly reset state; that form is proven bit-identical to the
    reference's conditional form (the rng chain advances either way and
    where(all_false, fresh, cur) == cur).  An adapter that autoresets internally will
    double-reset and fail the tier-1 gate.

    BACKING (CORE_API section 2 amendment, 2026-08-04).  Every adapter must declare where
    its parallelism physically lives:
      "device"   the batch axis is a jax/vmap axis on the accelerator.  Host cost does not
                 scale with lanes x n_envs.  Both shipped families are this.
      "process"  the batch is backed by OS processes / forked simulator workers.  Host RSS
                 scales with lanes x n_envs, and that is the axis that kills a pod.
    A "process" adapter MUST also implement per_env_rss_bytes(); the engine then refuses to
    launch when lanes * n_envs * per_env_rss exceeds 60% of the CGROUP memory ceiling.
    This exists because an instance was lost exactly that way: a process-backed env fanned
    out ~2300 mujoco workers against a `free`-advertised 377 GiB that was a host
    hallucination (the real cgroup ceiling was 160 GiB), and the kernel OOM-killed the pod's
    pause process.  The pre-check is free and always-pass for device adapters, and it runs
    for them anyway so the path cannot rot unnoticed.
    """
    name = "unnamed"
    backing = "device"          # "device" | "process"

    # ---- truncation semantics (amendment A5, EX-05 2026-08-05) ------------------------
    # THREE-VALUED AND EXPLICIT.  The engine never infers this; an adapter that lies is
    # caught at run time by the boundary-done telemetry in engine.post_step.
    #   "termination_only"          done is TERMINATION only.  The engine owns the time
    #                               limit and bootstraps through it.  This is the v0
    #                               contract and stays the default, so every adapter that
    #                               already honours it needs no edit and compiles to the
    #                               same program.
    #   "reports_truncated"         done may include the time limit AND step() returns BOTH
    #                               info["terminated"] and info["truncated"] (bool arrays,
    #                               same batch shape as done).  The engine takes the buffer
    #                               flag from info["terminated"] DIRECTLY -- it does not
    #                               reconstruct it as done & ~truncated, which erases a real
    #                               termination that lands on the limit (amendment A5.1).
    #                               info["truncated"] is cross-checked against the engine's
    #                               own at_limit and the disagreement count is reported.
    #   "done_includes_truncation"  done includes the time limit and the adapter does NOT
    #                               separate it.  LEGAL but STAMPED: the engine records it
    #                               in the lane manifest, and what the critic then learns is
    #                               NOT Q_infty but the marginal-collapse fixed point
    #                               r/(1-g+g/H) of DERIVATION.md eq. (9) -- a systematic
    #                               underestimate of g/(H(1-g)) relative.  It exists so that
    #                               historical h1-* / hb14_* numbers stay reproducible and
    #                               LABELLED rather than silently re-defined.
    truncation_semantics = "termination_only"

    def per_env_rss_bytes(self):
        """Host resident bytes per environment.  Required when backing == "process";
        ignored for "device"."""
        return None

    def specs(self) -> Tuple[Spec, Spec, int, Tuple[float, float]]:
        """-> (obs_spec, act_spec, ep_len, action_bounds)."""
        raise NotImplementedError

    def reset(self, rng):
        """-> (EnvState, obs)."""
        raise NotImplementedError

    def step(self, state, action):
        """-> (EnvState, obs, reward, done, info).  `done` is TERMINATION only; the engine
        owns time-limit truncation (it knows ep_len from specs()).

        If the underlying simulator cannot give a termination-only done (it folds the time
        limit in), the adapter MUST say so through truncation_semantics above, and, when it
        says "reports_truncated", MUST put BOTH flags in info: info["terminated"] (the real
        terminal, which the engine writes to the buffer verbatim) and info["truncated"] (the
        time limit).  Silence is not an option the engine accepts: a `done` that carries the
        time limit changes the learned objective (DERIVATION.md Prop. 1/3), it does not
        merely change bookkeeping."""
        raise NotImplementedError

    def describe(self) -> str:
        return self.name

    # ---- optional: environment slots (amendment A11, CONTRACT section 10) --------------
    # The defaults below ARE "not declared": no slots, and reset_s/step_s fall through to
    # reset/step.  An adapter that does not override them is driven exactly as before.
    def slot_schema(self) -> Dict[str, Any]:
        """{name: vmaxrl.slots.SlotSpec}: settings a runner may pass PER LANE, at run time,
        into reset_s/step_s.  Empty = the adapter declares no slots."""
        return {}

    def reset_s(self, rng, slots):
        """reset(rng) under the given slot values ({name: array of SlotSpec.shape}).  The
        rng consumption must not depend on the slot values."""
        return self.reset(rng)

    def step_s(self, state, action, slots):
        """step(state, action) under the given slot values."""
        return self.step(state, action)

    # ---- optional: reset to a given task (amendment A13, CONTRACT section 10) ----------
    def reset_task(self, rng, task_index, slots):
        """-> (EnvState, obs) starting task `task_index` of a task-pool environment; used to
        evaluate on a frozen reference set.  Not declared by default."""
        raise NotImplementedError("%s does not declare reset_task (amendment A13)"
                                  % self.describe())


# ======================================================================================
# The A5 run-time detector's RULE.  It lives here, in the contract module, because it IS
# the contract: it is the predicate that decides whether an adapter's declaration matches
# its behaviour.  The engine imports it; so does diag_trunc.py.  There is exactly one copy
# (D-1/D-2, 2026-08-05): the campaign found the diagnostic carrying its OWN copy of both
# the threshold and the predicate, which is a rule that can drift from the rule actually
# enforced -- and a detector that disagrees with the engine is worse than no detector.
# Nothing in this module imports jax, so a numpy-only diagnostic can import it for free.
# ======================================================================================

MIN_BOUNDARIES = 8      # below this the detector reports insufficient evidence, never a
                        # verdict.  1 boundary cannot distinguish a convention from luck.


def truncation_verdict(sem, declared):
    """sem = [boundaries_reached, done_at_boundary, done_total, nan_events, trunc_mismatch]
    (int32 sums; a 4-element sem from before the mismatch counter is also accepted).

    The discriminator is done_at_boundary / boundaries_reached == 1, NOT "all dones are at
    the boundary": a real env ALSO terminates on its own (a fall), so off-boundary dones
    exist and a rule keyed on them waves the violation through.  (v1 of this check did
    exactly that and its own unit test convicted it -- diag_trunc.py C4.)"""
    boundaries, at_boundary = sem[0], sem[1]
    if boundaries < MIN_BOUNDARIES:
        return "insufficient_evidence"
    if at_boundary == boundaries:
        return "LIAR" if declared == "termination_only" else "declared_and_confirmed"
    return "consistent_with_termination_only"


class ArtifactSink:
    """CORE_API section 4.  `lane_final` landing IS the definition of lane completion;
    write resilience (local staging, atomic move, ENOSPC retry) is the sink's obligation,
    not the contract's."""

    def lane_manifest(self, lane: int, cfg_hash: str, host: str, engine_ver: str,
                      extra: Optional[Dict[str, Any]] = None) -> None:
        raise NotImplementedError

    def lane_log(self, lane: int, step: int, metrics: Dict[str, Any]) -> None:
        raise NotImplementedError

    def lane_ckpt(self, lane: int, tag: str, state: Dict[str, Any]) -> None:
        raise NotImplementedError

    def lane_final(self, lane: int, eval_report: Dict[str, Any]) -> None:
        raise NotImplementedError

    def heartbeat(self, progress: Dict[str, Any]) -> None:
        raise NotImplementedError

    def run_log_path(self, name: str) -> str:
        """Where the engine writes its own run log.  It has to be a real file on disk
        because the throughput numbers in RunReport are produced by parsing it with
        fps_metrics.py -- the same parser, not a reimplementation of the same definition."""
        raise NotImplementedError

    def close(self) -> None:
        return None
