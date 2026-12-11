"""Offline datasets on the device: sequence windows, index draws, exact gathers, OGBench files.

A DATASET is a dict of numpy arrays with one row per transition:

    observations       (N, obs_dim)
    next_observations  (N, obs_dim)
    actions            (N, act_dim)
    rewards            (N,)
    masks              (N,)    0 where the value of the next state must not be bootstrapped
    terminals          (N,)    1 on the LAST transition of every trajectory (OGBench meaning:
                               trajectory end, which is usually a time limit, not a task end)

`load_ogbench_npz` produces exactly this from an OGBench `.npz` file.

SEQUENCES.  A batch row starting at transition t covers t, t+1, ..., t+H-1 (H = horizon;
H = 1 is the ordinary one-step batch, OGBench's action-chunking agents use H = 5).  The
start indices are 0 .. N-H, so a window never reads past the end; it may cross the end of a
trajectory, and then every per-step quantity after the trajectory's last transition is
FROZEN at that last transition, offset i in the window (k = offset of the first
terminal in the window, j(i) = min(i, k)):

    valid[i]              = 1 - max(terminals[t .. t+i-1])        (valid[0] = 1)
    rewards[i]            = sum_{m <= j(i)} discount^m rewards[t+m]
    masks[i]              = min(masks[t .. t+j(i)])
    terminals[i]          = max(terminals[t .. t+i])
    next_observations[i]  = next_observations[t + j(i)]
    actions[i], observations[i] = the raw rows t+i (rows past the end belong to the next
                                  trajectory; `valid` is what tells a loss to ignore them)

Inside one trajectory (no terminal before offset H-1) this is exactly the sequence sampler
of the action-chunking reference (Q-chunking, `sample_sequence`): the same cumulative
discounted reward, the same running minimum of masks, the same running maximum of
terminals, the same `valid`.  Across a trajectory end the reference keeps adding the next
trajectory's rewards and reads its next observations; those rows carry valid = 0 in both,
and every loss here weights by `valid`, so the frozen values only remove meaningless
numbers from rows that are masked anyway.

WHY THE WINDOWS ARE BUILT ON THE HOST, ONCE.  Every windowed quantity depends only on the
start index, so it is computed for all N-H+1 starts in numpy before training and put on the
device as an (N-H+1, H) table.  The discounted reward sum is accumulated in float64 and cast
to float32 once, so a device batch carries the correctly rounded float32 of the exact sum,
the same number a float64 reference casts to, instead of a float32 running sum whose last
bits depend on the order of additions.  On the device a batch is then a pure gather, which
is what lets `gather_sequence` match a numpy gather bit for bit.

RANDOM STREAMS.  The batch drawn at update `step` of a run with seed `seed` is

    k0  = fold_in(PRNGKey(seed), BATCH_TAG)
    key = fold_in(k0, step)
    idx = draw_indices(key, n_starts, batch_size)

so it depends on (seed, step) only: lane k of a vmapped run draws exactly the batches a
single run with the same seed draws, whatever the other lanes hold.
"""
import os

import numpy as np

import jax
import jax.numpy as jnp

DEFAULT_HORIZON = 5
DEFAULT_DISCOUNT = 0.999
ACTION_CLIP_EPS = 1e-5
BATCH_TAG = 1

FIELDS = ("observations", "next_observations", "actions", "rewards", "masks", "terminals")
WINDOW_FIELDS = ("rew_win", "mask_win", "term_win", "valid_win", "next_idx")


# ------------------------------------------------------------------------------------------
# host side
# ------------------------------------------------------------------------------------------
def _n_starts(n, horizon):
    if horizon < 1:
        raise ValueError("horizon must be >= 1, got %d" % horizon)
    s = n - horizon + 1
    if s < 1:
        raise ValueError("dataset of %d transitions is shorter than horizon %d" % (n, horizon))
    return s


def reward_windows(rewards, terminals, horizon, discount):
    """(N-H+1, H) float32: rewards[i] of the module docstring for every start index.

    Accumulated in float64 with the reference's discount powers (discount ** arange(H) in
    float64) and its order of operations (running sum plus reward times power), then cast to
    float32 once.  A reward after the first terminal in the window is multiplied by 0.0, so
    the sum stays frozen."""
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    term = np.asarray(terminals, dtype=np.float64).reshape(-1)
    s = _n_starts(len(r), horizon)
    powers = discount ** np.arange(horizon)
    out = np.empty((s, horizon), dtype=np.float64)
    acc = r[:s].copy()
    alive = np.ones(s, dtype=np.float64)
    out[:, 0] = acc
    for i in range(1, horizon):
        alive = alive * (1.0 - term[i - 1:i - 1 + s])
        acc = acc + r[i:i + s] * powers[i] * alive
        out[:, i] = acc
    return out.astype(np.float32)


def sequence_windows(rewards, masks, terminals, horizon, discount):
    """All windowed per-start tables of the module docstring, as numpy arrays.

    Returns {rew_win, mask_win, term_win, valid_win: float32 (S, H); next_idx: int32 (S, H)},
    S = N - H + 1.  next_idx[t, i] = t + j(i), the row whose next observation step i uses."""
    term = np.asarray(terminals).reshape(-1) > 0
    m = np.asarray(masks, dtype=np.float32).reshape(-1)
    s = _n_starts(len(term), horizon)
    starts = np.arange(s, dtype=np.int64)
    mask_win = np.empty((s, horizon), np.float32)
    term_win = np.empty((s, horizon), np.float32)
    valid_win = np.empty((s, horizon), np.float32)
    next_idx = np.empty((s, horizon), np.int32)
    ended = np.zeros(s, dtype=bool)
    j = starts.copy()
    run_mask = m[starts].copy()
    run_term = term[starts].copy()
    for i in range(horizon):
        cur = starts + i
        if i > 0:
            ended = ended | term[cur - 1]
            live = ~ended
            j = np.where(live, cur, j)
            run_mask = np.where(live, np.minimum(run_mask, m[cur]), run_mask)
            run_term = run_term | term[cur]
        mask_win[:, i] = run_mask
        term_win[:, i] = run_term
        valid_win[:, i] = (~ended).astype(np.float32)
        next_idx[:, i] = j
    return {"rew_win": reward_windows(rewards, terminals, horizon, discount),
            "mask_win": mask_win, "term_win": term_win, "valid_win": valid_win,
            "next_idx": next_idx}


def complete_fields(dataset):
    """A copy with rewards (zeros) and masks (ones) filled in where absent.  The fill is a
    reward-free dataset: right for behaviour cloning, meaningless for a critic."""
    out = dict(dataset)
    n = len(out["observations"])
    if "rewards" not in out:
        out["rewards"] = np.zeros(n, np.float32)
    if "masks" not in out:
        out["masks"] = np.ones(n, np.float32)
    missing = [k for k in FIELDS if k not in out]
    if missing:
        raise KeyError("dataset is missing %s" % missing)
    return out


def prepare(dataset, horizon=DEFAULT_HORIZON, discount=DEFAULT_DISCOUNT,
            action_clip_eps=ACTION_CLIP_EPS):
    """Host dataset -> host dict of float32/int32 arrays ready for `to_device`.

    Actions are clipped to [-1 + eps, 1 - eps] (OGBench agents' convention; eps = 0 or None
    disables it).  Rewards and masks default as in `complete_fields`."""
    d = complete_fields(dataset)
    n = len(d["observations"])
    for k in FIELDS:
        if len(d[k]) != n:
            raise ValueError("field %s has %d rows, observations has %d" % (k, len(d[k]), n))
    act = np.asarray(d["actions"], np.float32)
    if action_clip_eps:
        act = np.clip(act, -1.0 + action_clip_eps, 1.0 - action_clip_eps).astype(np.float32)
    out = {"observations": np.asarray(d["observations"], np.float32),
           "next_observations": np.asarray(d["next_observations"], np.float32),
           "actions": act}
    out.update(sequence_windows(d["rewards"], d["masks"], d["terminals"], horizon, discount))
    return out


def to_device(host):
    return {k: jnp.asarray(v) for k, v in host.items()}


def make_device_data(dataset, horizon=DEFAULT_HORIZON, discount=DEFAULT_DISCOUNT,
                     action_clip_eps=ACTION_CLIP_EPS):
    """prepare + to_device: the dict every trainer in this package takes as `data`."""
    return to_device(prepare(dataset, horizon, discount, action_clip_eps))


def n_starts_of(data):
    return int(data["rew_win"].shape[0])


def horizon_of(data):
    return int(data["rew_win"].shape[1])


# ------------------------------------------------------------------------------------------
# device side
# ------------------------------------------------------------------------------------------
def batch_stream_key(seed):
    """k0 of the module docstring: the root of a run's batch draws."""
    return jax.random.fold_in(jax.random.PRNGKey(seed), BATCH_TAG)


def draw_indices(key, n_starts, batch_size):
    """batch_size start indices, uniform over 0 .. n_starts-1, int32."""
    return jax.random.randint(key, (batch_size,), 0, n_starts, dtype=jnp.int32)


def gather_sequence(data, idxs, horizon):
    """One batch of sequences starting at `idxs`, by gathers only.

    Returns observations (B, obs_dim), full_observations (B, H, obs_dim), actions
    (B, H, act_dim), next_observations (B, H, obs_dim), rewards / masks / terminals / valid
    (B, H).  `horizon` must equal the one `data` was prepared with."""
    if horizon_of(data) != horizon:
        raise ValueError("data was prepared with horizon %d, asked for %d"
                         % (horizon_of(data), horizon))
    seq = idxs[:, None] + jnp.arange(horizon, dtype=idxs.dtype)[None, :]
    nidx = data["next_idx"][idxs]
    return {"observations": data["observations"][idxs],
            "full_observations": data["observations"][seq],
            "actions": data["actions"][seq],
            "next_observations": data["next_observations"][nidx],
            "rewards": data["rew_win"][idxs],
            "masks": data["mask_win"][idxs],
            "terminals": data["term_win"][idxs],
            "valid": data["valid_win"][idxs]}


def sample_batch(data, seed, step, batch_size, horizon):
    """The batch a run with this seed draws at this update step (outside any trainer)."""
    key = jax.random.fold_in(batch_stream_key(seed), step)
    return gather_sequence(data, draw_indices(key, n_starts_of(data), batch_size), horizon)


# ------------------------------------------------------------------------------------------
# OGBench files
# ------------------------------------------------------------------------------------------
_PER_STEP_EXTRAS = ("rewards", "masks", "qpos", "qvel", "button_states")


def load_ogbench_npz(path, ob_dtype=np.float32, action_dtype=np.float32):
    """Read an OGBench dataset file with numpy alone (no download, no `ogbench` import).

    Two layouts are accepted.

    RAW (the files OGBench distributes, one per dataset name such as cube-double-play-v0):
    observations, actions and terminals with the final state of every trajectory stored as
    its own row.
    Processed exactly as OGBench's `load_dataset(..., compact_dataset=False)`: that row is
    dropped, next_observations is the shifted observations, and terminals becomes 1 on the
    last transition of each trajectory.  Per-step extras present in the file (rewards, masks,
    qpos, qvel, button_states) get the same row selection.

    PROCESSED (a file that already has next_observations, e.g. one written after OGBench's
    single-task reward relabelling): every array is read as stored.

    The raw files carry no reward: OGBench computes single-task rewards and masks from the
    simulator state and the task's goal (its `relabel_dataset`).  A file without `rewards`
    comes back without them; `prepare` then fills zeros and ones, which is right for
    behaviour cloning only.
    """
    path = os.fspath(path)
    with np.load(path) as f:
        keys = set(f.files)
        for k in ("observations", "actions", "terminals"):
            if k not in keys:
                raise KeyError("%s has no %r array (has %s)" % (path, k, sorted(keys)))
        obs = f["observations"][...].astype(ob_dtype, copy=False)
        act = f["actions"][...].astype(action_dtype, copy=False)
        term = f["terminals"][...].astype(np.float32, copy=False)
        extras = {k: f[k][...] for k in _PER_STEP_EXTRAS if k in keys}
        nxt = (f["next_observations"][...].astype(ob_dtype, copy=False)
               if "next_observations" in keys else None)
    if nxt is not None:
        ds = {"observations": obs, "next_observations": nxt, "actions": act,
              "terminals": term}
        ds.update(extras)
    else:
        ob_mask = (1.0 - term).astype(bool)
        next_ob_mask = np.concatenate([[False], ob_mask[:-1]])
        new_term = np.concatenate([term[1:], [1.0]])
        ds = {"observations": obs[ob_mask], "next_observations": obs[next_ob_mask],
              "actions": act[ob_mask], "terminals": new_term[ob_mask].astype(np.float32)}
        for k, v in extras.items():
            ds[k] = v[ob_mask]
    for k in ("rewards", "masks"):
        if k in ds:
            ds[k] = np.asarray(ds[k], np.float32).reshape(-1)
    return ds
