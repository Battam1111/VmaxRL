"""RunReport.memory carries the device's peak and limit (UPDATE_1 of work order SP2).

  live_bytes         bytes in use on the device when the run ends (unchanged)
  peak_bytes_in_use  the allocator's high-water mark, bytes (see engine._device_memory)
  bytes_limit        the allocator's limit, bytes (the memory share in force)
On a CPU the device reports no memory statistics: the two new keys are present and None.  On a
GPU both are positive integers and peak_bytes_in_use >= live_bytes (live_bytes is read first,
and the high-water mark never goes down).  One minimal engine.run (ppo, small networks, the
analytic environment of test_engine_drives_every_family) per backend.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import os
import shutil
import tempfile
import unittest

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

import jax

from vmaxrl import engine, registry
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink


def _memory():
    from test_engine_drives_every_family import _ToyEnv, ENVS
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    try:
        registry.load_builtins(overwrite=True)
        algo = registry.get_algo("ppo")
    finally:
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)
    root = tempfile.mkdtemp(prefix="vmaxrl_mem_")
    try:
        rep = engine.run(algo, _ToyEnv(), LaneSpec(seeds=[0, 1]),
                         RunCfg(total_steps=16 * ENVS, n_envs_per_lane=ENVS, eval_every=0,
                                ckpt_policy="none", log_every_iters=4, allow_cpu=True),
                         LocalDirSink(os.path.join(root, "run"), engine_ver="mem"),
                         hp=dict(n_envs=ENVS, rollout_len=8, hidden=(16, 16), n_epochs=1,
                                 n_minibatches=2), exe_reuse=False)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return rep.memory


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed (ppo's dependencies)")
class TestRunReportMemory(unittest.TestCase):

    def test_peak_and_limit(self):
        m = _memory()
        print("\n  [%s] live_bytes=%r peak_bytes_in_use=%r bytes_limit=%r"
              % (jax.default_backend(), m.get("live_bytes"), m.get("peak_bytes_in_use"),
                 m.get("bytes_limit")))
        self.assertIn("peak_bytes_in_use", m)
        self.assertIn("bytes_limit", m)
        if jax.default_backend() == "cpu":
            self.assertIsNone(m["peak_bytes_in_use"])
            self.assertIsNone(m["bytes_limit"])
        else:
            for k in ("peak_bytes_in_use", "bytes_limit"):
                self.assertIsInstance(m[k], int, k)
                self.assertGreater(m[k], 0, k)
            self.assertGreaterEqual(m["peak_bytes_in_use"], m["live_bytes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
