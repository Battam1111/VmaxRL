"""Reuse of compiled executables, end to end: engine.run gives the same bits with it off and on.

The bit-identity condition under which reuse became the default (work order RU1, item 1(a)),
judged on CPU where a program run twice on the same input is bit-identical.  For every family
this package ships (ppo, ppo_cat, sac, td3, dqn), one small grid on the analytic environments of
test_engine_drives_every_family (2 lanes, 8 environments, in-run evaluation on, final
checkpoint), run six times, EACH IN A NEW PROCESS:

    run 0   exe_reuse=False                       (compiled the ordinary way)
    run 1   exe_reuse=<empty store>               every program compiled and stored
    run 2-5 exe_reuse=<the same store>            every program loaded from the store

Compared, bit for bit, against run 0: every output of every top-level program at every call
(this carries every state the engine holds: algorithm state, replay pool or rollout, environment
states, keys, accumulators), and everything the run writes through its sink (lane logs without
wall-clock fields, the final checkpoints, the final lane records without wall time).  Also
required, so that the comparison is not vacuous: run 1 stored every program it could key
exactly (or loaded it, when an earlier family of the same run had stored the identical program),
runs 2 to 5 loaded every one of them, each family loaded at least one, and run 0 left the store
empty.  A program that cannot be keyed exactly (exe_reuse.py, WHAT IS NOT REUSED) must be the
same in every run, and its reason is printed.

Work order SU1: (b) from run 2 on, every loaded program must have been loaded in the background
thread from the hint run 1 left (Store.prefetch); (c) no family has a program that is never
reused (ppo_cat's three programs with custom_vmap_call are keyed by the rule's name).

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = ("ppo", "ppo_cat", "sac", "td3", "dqn")
LOAD_RUNS = 4

CHILD = r"""
import hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
mode, store, families = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
import numpy as np
import jax
import test_engine_drives_every_family as G
from vmaxrl import engine, exe_reuse
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink


def feed(h, tree):
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    h.update(str(treedef).encode())
    for x in leaves:
        if hasattr(x, "dtype") and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x = jax.random.key_data(x)
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            a = np.asarray(x)
            h.update(("%s%s|" % (a.dtype, a.shape)).encode())
            h.update(a.tobytes())
        else:
            h.update(("%r|" % (x,)).encode())


class Recorder(object):
    # Stands where the engine expects the store; passes every call through the real store
    # (or straight to the jitted function when reuse is off) and hashes what comes out.
    def __init__(self, inner):
        self.inner, self.h, self.calls = inner, hashlib.sha256(), 0

    def prefetch(self, hint):
        if self.inner is not None:
            self.inner.prefetch(hint)

    def wrap(self, f, name):
        g = f if self.inner is None else self.inner.wrap(f, name)

        def call(*a, **k):
            out = g(*a, **k)
            self.calls += 1
            self.h.update(name.encode())
            feed(self.h, out)
            return out
        return call

    def config(self):
        return self.inner.config() if self.inner is not None else {"enabled": False}

    def records(self):
        return self.inner.records() if self.inner is not None else {"enabled": False}


class Sink(LocalDirSink):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.h = hashlib.sha256()

    def lane_log(self, lane, step, metrics):
        keep = {k: v for k, v in metrics.items() if k not in ("fps_perlane", "wall_s", "_line")}
        self.h.update(("log %d %d %s|" % (lane, step, json.dumps(keep, sort_keys=True, default=str))).encode())
        super().lane_log(lane, step, metrics)

    def lane_ckpt(self, lane, tag, payload):
        self.h.update(("ckpt %d %s|" % (lane, tag)).encode())
        feed(self.h, payload)
        super().lane_ckpt(lane, tag, payload)

    def lane_final(self, lane, rec):
        keep = {k: v for k, v in rec.items() if k not in ("wall_s", "throughput")}
        self.h.update(("final %d %s|" % (lane, json.dumps(keep, sort_keys=True, default=str))).encode())
        super().lane_final(lane, rec)


real = exe_reuse.from_option
made = []


def recording(opt):
    made.append(Recorder(real(opt)))
    return made[-1]


exe_reuse.from_option = recording
out = {}
for fam in families:
    algo = G._make(fam)
    hp = G._hp_for(algo)
    env = G._ToyDiscreteEnv() if getattr(algo, "action_kind", "continuous") == "discrete" else G._ToyEnv()
    obs_spec, act_spec, _, _ = env.specs()
    algo.build(obs_spec, act_spec, hp)
    total = max(G.MIN_STEPS, int(algo.learning_starts(hp)) + G.UPDATE_ITERS * G.ENVS)
    root = os.path.join(sys.argv[5], fam)
    sink = Sink(root, engine_ver="e2e")
    cfg = RunCfg(total_steps=total, n_envs_per_lane=G.ENVS, utd=0.25, eval_every=max(total // 2, 1),
                 eval_episodes=2, ckpt_policy="final", log_every_iters=1, allow_cpu=True)
    engine.run(algo, env, LaneSpec(seeds=list(range(G.LANES))), cfg, sink, hp=hp,
               log_name="engine.log", exe_reuse=(False if mode == "off" else store))
    r = made[-1]
    recs = r.records()
    out[fam] = {"programs": r.h.hexdigest(), "calls": r.calls, "sink": sink.h.hexdigest(),
                "statuses": [[p["name"], p["status"]] for p in recs.get("programs", [])],
                "prefetch": [[p["name"], p.get("prefetch_status")]
                             for p in recs.get("programs", []) if p["status"] == "hit"],
                "not_reused": {p["name"]: p.get("reason", "")[:300]
                               for p in recs.get("programs", []) if p["status"] == "not_reused"},
                "enabled": recs.get("enabled")}
print("E2E " + json.dumps(out, sort_keys=True))
"""


class TestReuseEndToEnd(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="exe_reuse_e2e_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _run(self, mode, store, k):
        work = os.path.join(self.dir, "run%d" % k)
        p = subprocess.run([sys.executable, "-c", CHILD, HERE, mode, store, ",".join(FAMILIES),
                            work], capture_output=True, text=True, timeout=3600)
        self.assertEqual(p.returncode, 0, "run %d (%s): %s" % (k, mode, p.stderr[-3000:]))
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("E2E ")]
        self.assertEqual(len(line), 1, p.stdout[-2000:])
        return json.loads(line[0][4:])

    def test_reuse_off_and_on_give_the_same_bits_for_every_family(self):
        store = os.path.join(self.dir, "store")
        os.makedirs(store)
        runs = [self._run("off", store, 0)]
        self.assertEqual(os.listdir(store), [], "reuse off wrote into the store")
        for k in range(1, 2 + LOAD_RUNS):
            runs.append(self._run("on", store, k))
        ref = runs[0]
        for fam in FAMILIES:
            self.assertEqual(ref[fam]["enabled"], False)
            self.assertEqual(ref[fam]["statuses"], [])
            self.assertGreater(ref[fam]["calls"], 0, fam)
            for k in range(1, 2 + LOAD_RUNS):
                got = runs[k][fam]
                self.assertEqual(got["enabled"], True, (fam, k))
                self.assertEqual(got["calls"], ref[fam]["calls"], (fam, k))
                self.assertEqual(got["programs"], ref[fam]["programs"],
                                 "%s run %d: a program output differs from reuse off" % (fam, k))
                self.assertEqual(got["sink"], ref[fam]["sink"],
                                 "%s run %d: what the run wrote differs from reuse off" % (fam, k))
        # Run 1 stores each program the first time it meets it; a later family of the same run
        # whose program is identical (same environment, same shapes) already finds it, so
        # "hit" is legal in run 1.  A program that cannot be keyed exactly (exe_reuse.py, WHAT
        # IS NOT REUSED) is compiled the ordinary way in every run, and the same ones each time.
        for fam in FAMILIES:
            first = runs[1][fam]["statuses"]
            self.assertGreaterEqual(len(first), 5, (fam, first))
            self.assertLessEqual({s for _, s in first}, {"compiled_and_stored", "hit", "not_reused"},
                                 (fam, first))
            # Work order SU1 (c): ppo_cat's three programs with custom_vmap_call (act_explore,
            # mu, eval_merged) are keyed by the rule's name now, so no family has a program
            # that is never reused.
            self.assertEqual(runs[1][fam]["not_reused"], {}, fam)
            want = [[n, "not_reused" if s == "not_reused" else "hit"] for n, s in first]
            self.assertGreater(sum(1 for _, s in want if s == "hit"), 0, (fam, first))
            for k in range(2, 2 + LOAD_RUNS):
                self.assertEqual(runs[k][fam]["statuses"], want, (fam, k))
                self.assertEqual(sorted(runs[k][fam]["not_reused"]),
                                 sorted(runs[1][fam]["not_reused"]), (fam, k))
            n_hit = sum(1 for _, s in want if s == "hit")
            # Work order SU1 (b): from run 2 on, the hint run 1 left names every program, so
            # every one of them is loaded in the background thread and taken from it.
            for k in range(2, 2 + LOAD_RUNS):
                pre = runs[k][fam]["prefetch"]
                self.assertEqual(len(pre), n_hit, (fam, k, pre))
                self.assertEqual({s for _, s in pre}, {"used"}, (fam, k, pre))
            print("\n[e2e %s] %d programs (%d loaded in runs 2-%d, all from the background "
                  "thread, %d never reused%s), %d calls; bits: off == store == load x%d"
                  % (fam, len(first), n_hit, 1 + LOAD_RUNS, len(first) - n_hit,
                     (": " + "; ".join("%s: %s" % kv for kv in sorted(runs[1][fam]["not_reused"].items())))
                     if runs[1][fam]["not_reused"] else "", ref[fam]["calls"], LOAD_RUNS))
        stored = set(os.listdir(store)) - {"hints"}
        self.assertTrue(stored and all(f.endswith(".vxe") for f in stored), stored)
        hints = os.listdir(os.path.join(store, "hints"))
        self.assertEqual(len(hints), len(FAMILIES), hints)


if __name__ == "__main__":
    unittest.main()
