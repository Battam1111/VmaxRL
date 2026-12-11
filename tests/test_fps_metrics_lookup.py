"""The engine finds fps_metrics.py in this package's own layout, without GRID_FPS_METRICS.

The engine's throughput numbers in the RunReport all come from one definition,
tools/common/fps_metrics.py.  Its lookup used to try only `<src>/../common/`, which is the
engine tree's layout (core/ beside common/); in this package the file sits at
`<src>/../tools/common/`, so a run from a checkout of the package wrote no throughput unless
GRID_FPS_METRICS was set.  Fixed 2026-10-05; GRID_FPS_METRICS still comes first.
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGED = os.path.join(os.path.dirname(HERE), "tools", "common", "fps_metrics.py")


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class TestFpsMetricsLookup(unittest.TestCase):

    def setUp(self):
        from vmaxrl import engine
        self.engine = engine
        if not _same(os.path.dirname(os.path.dirname(engine.__file__)),
                     os.path.join(os.path.dirname(HERE), "src")):
            self.skipTest("vmaxrl is not imported from this checkout's src/ (installed "
                          "copy); the packaged-layout lookup has nothing to find")

    def test_found_in_the_packaged_layout_without_the_env_var(self):
        self.assertTrue(os.path.exists(PACKAGED), PACKAGED)
        env = {k: v for k, v in os.environ.items() if k != "GRID_FPS_METRICS"}
        with mock.patch.dict(os.environ, env, clear=True):
            m, path = self.engine._fps_metrics_module()
        self.assertIsNotNone(m, "fps_metrics.py not found without GRID_FPS_METRICS")
        self.assertTrue(_same(path, PACKAGED), path)
        for fn in ("parse_log", "check_consistency"):     # what engine.run calls
            self.assertTrue(callable(getattr(m, fn, None)), fn)

    def test_grid_fps_metrics_still_wins(self):
        d = tempfile.mkdtemp(prefix="vmaxrl_fpsm_")
        self.addCleanup(shutil.rmtree, d, True)
        mine = os.path.join(d, "fps_metrics.py")
        with open(mine, "w", newline="\n") as fh:
            fh.write("MARK = 'override'\n")
        with mock.patch.dict(os.environ, {"GRID_FPS_METRICS": mine}):
            m, path = self.engine._fps_metrics_module()
        self.assertTrue(_same(path, mine), path)
        self.assertEqual(getattr(m, "MARK", None), "override")


    def test_bundled_fallback_when_checkout_files_absent(self):
        """An installed wheel has no ../tools/common/ beside site-packages/vmaxrl; the
        engine falls back to the bundled vmaxrl.fps_metrics module instead of reporting
        UNMEASURED."""
        env = {k: v for k, v in os.environ.items() if k != "GRID_FPS_METRICS"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("os.path.exists", return_value=False):
                m, path = self.engine._fps_metrics_module()
        self.assertIsNotNone(m, "bundled vmaxrl.fps_metrics fallback failed")
        self.assertTrue(path.endswith("fps_metrics.py"), path)
        for fn in ("parse_log", "check_consistency"):
            self.assertTrue(callable(getattr(m, fn, None)), fn)


if __name__ == "__main__":
    unittest.main()
