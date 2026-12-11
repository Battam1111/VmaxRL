"""The run manifest's resolved precision fields (work order BD1, ruling r1 items 2 and 3).

Since BD1 sac trains in bfloat16 when compute_dtype is unset, so the manifest says which
precision a run trained and evaluated with, as values, never "unset":

  compute_dtype_train   the hp's own value, else the family's default; for sac that default
                        is read off make_algo's signature (algos_sac.DEFAULT_COMPUTE_DTYPE).
  compute_dtype_eval    {"eval_bench": ..., "engine_eval": ...}: eval_bench.py, the protocol
                        eval after training, rebuilds the reference's float32 actor, so it
                        reads "float32" whenever the CLI runs it; the engine's in-run eval
                        acts through the trained family, so it reads the training precision
                        whenever --eval-every > 0.  An evaluator not run reads "not_run".

The CLI runs with the training and eval_bench.py stubbed out (the driver of
test_sac_init_alpha_log_std_max.TestEvalAfterTraining), and the manifests it writes are read.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_FLAX = True
except ImportError:
    HAVE_FLAX = False

DRIVER = r"""
import json, sys
import vmaxrl.cli as cli
from vmaxrl import engine, registry
from vmaxrl.api import RunReport


class _Env:
    def describe(self):
        return "stub-env"


def _run(algo, env, lanes, cfg, sink, hp=None, extra_manifest=None, **_kw):
    n = len(lanes.lanes())
    for k in range(n):
        sink.lane_manifest(k, "stub", "stub", "stub", extra=dict(hp=dict(hp),
                                                                 **(extra_manifest or {})))
        sink.lane_ckpt(k, "final", {"lane": k})
    return RunReport(n_lanes=n, lanes=[{} for _ in range(n)])


calls = []
registry.get_env = lambda family, **kw: _Env()
engine.run = _run
cli.subprocess.call = lambda cmd, cwd=None: calls.append(list(cmd)) or 0
sys.argv = ["vmaxrl.cli", "--env", "StubEnv", "--seeds", "1,2",
            "--allow-cpu", "--results-root", sys.argv[1]] + sys.argv[2:]
cli.main()
print("BD1_EVAL_CALLS " + json.dumps(calls))
"""


@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestManifestPrecision(unittest.TestCase):

    def _run_cli(self, *flags):
        env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PYTHONDONTWRITEBYTECODE="1")
        root = tempfile.mkdtemp(prefix="bd1_manifest_")
        try:
            res = os.path.join(root, "results")
            p = subprocess.run([sys.executable, "-c", DRIVER, res] + list(flags),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                               timeout=600)
            out = p.stdout.decode("utf-8", "replace")
            self.assertEqual(p.returncode, 0, out[-3000:])
            line = [x for x in out.splitlines() if x.startswith("BD1_EVAL_CALLS ")]
            self.assertEqual(len(line), 1, out[-3000:])
            calls = json.loads(line[0][len("BD1_EVAL_CALLS "):])
            mans = []
            for path in sorted(glob.glob(os.path.join(res, "*.manifest.json"))):
                with open(path, encoding="utf-8") as fh:
                    mans.append(json.load(fh))
            self.assertEqual(len(mans), 2, out[-3000:])
            return calls, mans
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _fields(self, mans):
        got = {(m["compute_dtype_train"], json.dumps(m["compute_dtype_eval"], sort_keys=True))
               for m in mans}
        self.assertEqual(len(got), 1, got)
        for m in mans:
            self.assertNotIn("compute_dtype", m["hp"], m["hp"])
        train, ev = got.pop()
        return train, json.loads(ev)

    def test_sac_default(self):
        from vmaxrl import algos_sac
        calls, mans = self._run_cli("--algo", "sac")
        train, ev = self._fields(mans)
        self.assertEqual(train, algos_sac.DEFAULT_COMPUTE_DTYPE)
        self.assertEqual(ev, {"eval_bench": "float32",
                              "engine_eval": algos_sac.DEFAULT_COMPUTE_DTYPE})
        self.assertEqual(len(calls), 4, calls)
        print("\n  [READ] sac, CLI defaults: compute_dtype_train=%r compute_dtype_eval=%s"
              % (train, json.dumps(ev, sort_keys=True)))

    def test_evaluators_not_run(self):
        from vmaxrl import algos_sac
        calls, mans = self._run_cli("--algo", "sac", "--no-eval-bench", "--eval-every", "0")
        train, ev = self._fields(mans)
        self.assertEqual(calls, [])
        self.assertEqual(train, algos_sac.DEFAULT_COMPUTE_DTYPE)
        self.assertEqual(ev, {"eval_bench": "not_run", "engine_eval": "not_run"})

    def test_brax_has_no_eval_bench(self):
        from vmaxrl import algos_sac
        calls, mans = self._run_cli("--algo", "sac", "--env-family", "brax")
        train, ev = self._fields(mans)
        self.assertEqual(calls, [])
        self.assertEqual(ev, {"eval_bench": "not_run",
                              "engine_eval": algos_sac.DEFAULT_COMPUTE_DTYPE})

    def test_ppo_default_is_float32(self):
        _, mans = self._run_cli("--algo", "ppo")
        train, ev = self._fields(mans)
        self.assertEqual(train, "float32")
        self.assertEqual(ev["engine_eval"], "float32")


@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestResolvedComputeDtype(unittest.TestCase):
    """The resolver alone, for the values the CLI cannot set (it has no compute_dtype flag;
    a Python caller passes it through hp).

    THE REGISTRY IS MODULE-GLOBAL and test_values populates it, so every test here puts it
    back (test_registry.TestBuiltins does the same).  Its first version did not: in the
    battery's one-process shard the families it registered stayed behind, and
    test_ppo_cat's registration test, later in the same process, failed with
    "algo 'ppo_cat' already registered" (battery on 70beb3c4, 2026-10-11)."""

    def setUp(self):
        from vmaxrl import registry
        self._algos = dict(registry._ALGOS)
        self._envs = dict(registry._ENVS)
        self.addCleanup(self._restore)

    def _restore(self):
        from vmaxrl import registry
        registry._ALGOS.clear()
        registry._ALGOS.update(self._algos)
        registry._ENVS.clear()
        registry._ENVS.update(self._envs)

    def test_values(self):
        from vmaxrl import algos_sac, registry
        from vmaxrl.cli import compute_dtype_record, resolved_compute_dtype
        registry.load_builtins(overwrite=True)
        sac = registry.get_algo("sac")
        self.assertEqual(resolved_compute_dtype(sac, {}), algos_sac.DEFAULT_COMPUTE_DTYPE)
        self.assertEqual(resolved_compute_dtype(sac, {"compute_dtype": None}),
                         algos_sac.DEFAULT_COMPUTE_DTYPE)
        for v in ("float32", "bfloat16"):
            self.assertEqual(resolved_compute_dtype(sac, {"compute_dtype": v}), v)
            self.assertEqual(compute_dtype_record(sac, {"compute_dtype": v}, True, 1),
                             {"compute_dtype_train": v,
                              "compute_dtype_eval": {"eval_bench": "float32",
                                                     "engine_eval": v}})
        for name in ("ppo", "ppo_cat", "td3", "dqn"):
            a = registry.get_algo(name)
            self.assertEqual(resolved_compute_dtype(a, {}), "float32", name)
            self.assertEqual(resolved_compute_dtype(a, {"compute_dtype": "bfloat16"}),
                             "bfloat16", name)

    def test_undeclared(self):
        from vmaxrl.cli import resolved_compute_dtype

        class _NoKnob:
            def hp_schema(self):
                return {"lr": "static"}
        self.assertEqual(resolved_compute_dtype(_NoKnob(), {}), "undeclared")


if __name__ == "__main__":
    unittest.main(verbosity=2)
