"""Lane-parallel offline training: L independent (seed, hyperparameter) lanes in one jit.

A LEARNER (flow.Learner) supplies init(key, hp) -> state and update(state, batch, key, hp,
aux) -> (state, metrics).  The trainer stacks L lanes on a leading axis and compiles

    jit( vmap( lane ) )      lane = lax.scan over n_steps of
                                      idx   = draw_indices(fold_in(k0, step), ...)
                                      batch = gather_sequence(data, idx, H)
                                      state = update(state, batch, fold_in(ku, step), hp, aux)

so a call runs n_steps updates of every lane with no Python in between.  `step` is the
state's own counter, so splitting a run into calls of any length draws the same batches and
keys as one long call.  Per lane, with seed s and the learner's tag:

    k0       = fold_in(PRNGKey(s), BATCH_TAG)            dataset.py: batch draws
    root     = fold_in(PRNGKey(s), learner.tag)
    init key = fold_in(root, 0),  ku = fold_in(root, 1)  parameter init, update noise

Nothing in a lane reads another lane: `data` is shared and read-only, everything else
(state, seed, traced hyperparameters, `aux` such as a frozen teacher or critic) has the
lane axis.  That is the promise the tests hold bit for bit on CPU:

    NEIGHBOUR  fixed lane count; lane k keeps its seed and hyperparameters, every other lane
               gets new ones; every leaf of lane k's state and every metric of lane k is
               unchanged, maxdiff exactly 0.0.
    TWIN       two lanes with the same seed and hyperparameters agree (recorded; a CPU
               batched matrix product may round two lanes of one program differently in
               the last bits, which is reported as measured, never hidden).
    SINGLE     run_single (no vmap) against the same seed's lane (recorded the same way).

The vmap carries axis_name LANE_AXIS so that a deliberately broken update (one that mixes
lanes with lax.pmean) can be written in a test and shown to be caught by NEIGHBOUR.

Checkpoints are plain numpy .npz files: the flattened state leaves plus a JSON header with
the tree structure, so a restore refuses a file written for a different learner or shape.
"""
import json
import os
import time

import numpy as np

import jax
import jax.numpy as jnp

from .dataset import batch_stream_key, draw_indices, gather_sequence, horizon_of, n_starts_of

LANE_AXIS = "lanes"
_INIT, _UPDATE = 0, 1


def _root(seed, tag):
    return jax.random.fold_in(jax.random.PRNGKey(seed), tag)


def init_key(seed, tag):
    return jax.random.fold_in(_root(seed, tag), _INIT)


def update_stream_key(seed, tag):
    return jax.random.fold_in(_root(seed, tag), _UPDATE)


def lane_program(learner, horizon, batch_size, n_steps, n_starts):
    """The per-lane function: (state, data, seed, hp, aux) -> (state, metrics[n_steps])."""
    def lane(state, data, seed, hp, aux):
        kb = batch_stream_key(seed)
        ku = update_stream_key(seed, learner.tag)

        def body(st, _):
            idx = draw_indices(jax.random.fold_in(kb, st.step), n_starts, batch_size)
            batch = gather_sequence(data, idx, horizon)
            return learner.update(st, batch, jax.random.fold_in(ku, st.step), hp, aux)
        return jax.lax.scan(body, state, None, length=n_steps)
    return lane


def _hp_arrays(hp, n_lanes):
    out = {}
    for k, v in hp.items():
        a = jnp.asarray(v, jnp.float32)
        if a.shape != (n_lanes,):
            raise ValueError("hp %r has shape %s, expected (%d,) (one value per lane)"
                             % (k, a.shape, n_lanes))
        out[k] = a
    return out


class LaneTrainer:
    """L lanes of one learner over one shared device dataset.

        tr = LaneTrainer(bc_flow_learner(cfg), data, seeds=[0, 1, 2],
                         hp={"lr": [3e-4, 3e-4, 1e-4]}, batch_size=256)
        tr.init()
        metrics = tr.run(10_000)          # {name: numpy (L, 10_000)}
        tr.save(path)

    aux: None or a pytree with the lane axis first (e.g. stacked teacher parameters).
    steps_per_call: updates per compiled call (static scan length); a run of n steps is
    floor(n / steps_per_call) calls of that program plus one call of the remainder.
    """

    def __init__(self, learner, data, seeds, hp, aux=None, batch_size=256,
                 steps_per_call=1000):
        self.learner = learner
        self.data = data
        self.n_lanes = len(seeds)
        self.seeds = jnp.asarray(np.asarray(seeds, np.int64), jnp.int32)
        self.hp = _hp_arrays(hp, self.n_lanes)
        self.aux = aux
        self.batch_size = int(batch_size)
        self.steps_per_call = int(steps_per_call)
        self.horizon = horizon_of(data)
        self.n_starts = n_starts_of(data)
        self.state = None
        self._compiled = {}
        self.stats = {"compile_s": 0.0, "run_s": 0.0, "lane_steps": 0, "calls": 0}

    def init(self):
        tag = self.learner.tag
        f = jax.jit(jax.vmap(lambda s, hp: self.learner.init(init_key(s, tag), hp)))
        self.state = f(self.seeds, self.hp)
        return self.state

    def _program(self, n):
        if n not in self._compiled:
            lane = lane_program(self.learner, self.horizon, self.batch_size, n, self.n_starts)
            prog = jax.jit(jax.vmap(lane, in_axes=(0, None, 0, 0, 0), axis_name=LANE_AXIS))
            t0 = time.perf_counter()
            self._compiled[n] = prog.lower(self.state, self.data, self.seeds, self.hp,
                                           self.aux).compile()
            self.stats["compile_s"] += time.perf_counter() - t0
        return self._compiled[n]

    def run(self, n_steps):
        if self.state is None:
            self.init()
        chunks = [self.steps_per_call] * (n_steps // self.steps_per_call)
        if n_steps % self.steps_per_call:
            chunks.append(n_steps % self.steps_per_call)
        out = []
        for n in chunks:
            prog = self._program(n)
            t0 = time.perf_counter()
            self.state, m = prog(self.state, self.data, self.seeds, self.hp, self.aux)
            m = jax.device_get(m)
            self.stats["run_s"] += time.perf_counter() - t0
            self.stats["lane_steps"] += n * self.n_lanes
            self.stats["calls"] += 1
            out.append(m)
        if not out:
            return {}
        return {k: np.concatenate([np.asarray(m[k]) for m in out], axis=1) for k in out[0]}

    def lane(self, k, tree=None):
        """Lane k's slice of the state (or of any lane-stacked tree)."""
        tree = self.state if tree is None else tree
        return jax.tree_util.tree_map(lambda x: x[k], tree)

    def throughput(self):
        """Lane-updates per second of the compiled calls (compilation excluded)."""
        s = self.stats
        return s["lane_steps"] / s["run_s"] if s["run_s"] > 0 else float("nan")

    def save(self, path, meta=None):
        m = {"learner": self.learner.name, "n_lanes": self.n_lanes,
             "seeds": [int(x) for x in np.asarray(self.seeds)],
             "hp": {k: [float(x) for x in np.asarray(v)] for k, v in self.hp.items()},
             "step": [int(x) for x in np.asarray(self.state.step)]}
        m.update(meta or {})
        save_checkpoint(path, self.state, m)

    def restore(self, path):
        """Replace the state with a checkpoint written by save() for the same learner,
        lane count and shapes.  Returns the header."""
        if self.state is None:
            self.init()
        self.state, meta = load_checkpoint(path, self.state)
        if meta.get("learner") != self.learner.name:
            raise ValueError("checkpoint is for learner %r, not %r"
                             % (meta.get("learner"), self.learner.name))
        return meta


def run_single(learner, data, seed, hp, aux=None, batch_size=256, n_steps=1, state=None):
    """One lane without vmap: the SINGLE reference.  hp: {name: python float}."""
    hp = {k: jnp.asarray(v, jnp.float32) for k, v in hp.items()}
    seed = jnp.asarray(seed, jnp.int32)
    if state is None:
        state = jax.jit(lambda s, h: learner.init(init_key(s, learner.tag), h))(seed, hp)
    lane = lane_program(learner, horizon_of(data), batch_size, n_steps, n_starts_of(data))
    state, m = jax.jit(lane)(state, data, seed, hp, aux)
    return state, jax.device_get(m)


# ------------------------------------------------------------------------------------------
# checkpoints
# ------------------------------------------------------------------------------------------
def save_checkpoint(path, tree, meta=None):
    """Write `tree` (any pytree of arrays) to `path` as .npz, atomically."""
    path = os.fspath(path)
    leaves, treedef = jax.tree_util.tree_flatten(jax.device_get(tree))
    arrays = {"leaf_%05d" % i: np.asarray(x) for i, x in enumerate(leaves)}
    header = dict(meta or {})
    header["treedef"] = str(treedef)
    header["n_leaves"] = len(leaves)
    arrays["__meta__"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def load_checkpoint(path, template):
    """Read a checkpoint into the structure of `template`; refuses any mismatch of tree
    structure, leaf shape or leaf dtype.  Returns (tree, header)."""
    with np.load(os.fspath(path)) as f:
        header = json.loads(bytes(f["__meta__"]).decode("utf-8"))
        leaves = [f["leaf_%05d" % i] for i in range(header["n_leaves"])]
    t_leaves, treedef = jax.tree_util.tree_flatten(template)
    if str(treedef) != header["treedef"] or len(t_leaves) != len(leaves):
        raise ValueError("checkpoint tree structure does not match the template")
    for i, (a, b) in enumerate(zip(leaves, t_leaves)):
        if a.shape != tuple(b.shape) or a.dtype != np.dtype(b.dtype):
            raise ValueError("leaf %d: checkpoint %s %s, template %s %s"
                             % (i, a.shape, a.dtype, tuple(b.shape), b.dtype))
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in leaves]), header


def tree_maxdiff(a, b):
    """Largest absolute difference over two pytrees of the same structure (float64)."""
    la = jax.tree_util.tree_leaves(jax.device_get(a))
    lb = jax.tree_util.tree_leaves(jax.device_get(b))
    if len(la) != len(lb):
        raise ValueError("trees differ in leaf count")
    worst = 0.0
    for x, y in zip(la, lb):
        x = np.asarray(x)
        y = np.asarray(y)
        if x.shape != y.shape:
            raise ValueError("leaf shapes differ: %s vs %s" % (x.shape, y.shape))
        if x.size:
            d = np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))
            worst = max(worst, float(d))
    return worst
