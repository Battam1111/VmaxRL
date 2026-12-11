"""The brax family reads the observation width without running a reset (work order SU1, (a)).

brax's PipelineEnv.observation_size RUNS a whole reset, one operation at a time, to read one
number.  On the relay RTX 4090 (ant, mjx backend, persistent cache hot) that was about 1,000
single-operation compiles in the "environment built" segment of every start.  BraxEnv now
reads it with envs._brax_observation_dim, which traces the same reset (jax.eval_shape) and
executes nothing.  For every environment of the public benchmark (ant, halfcheetah, hopper,
humanoid, walker2d on brax's mjx backend) and for halfcheetah on the positional backend (the
configuration the other tests use), two things are checked:

  1. the width equals brax's own observation_size, i.e. the old path: every program the
     engine builds from it is therefore the program it built before (the programs themselves
     are pinned by test_existing_programs_unchanged, which goes through BraxEnv);
  2. reading it lowers and compiles nothing (jax's own monitoring events), the saving the
     change exists for; the old path, read the same way, lowers and compiles (liveness).
"""
import unittest

CASES = (("ant", "mjx"), ("halfcheetah", "mjx"), ("hopper", "mjx"), ("humanoid", "mjx"),
         ("walker2d", "mjx"), ("halfcheetah", "positional"))


def _have_brax():
    try:
        import brax  # noqa: F401
        return True
    except Exception:
        return False


class _Count(object):
    """Counts jax's lowering and compile events while armed."""
    LOWER = "jaxpr_to_mlir_module_duration"
    COMPILE = "backend_compile_duration"

    def __init__(self):
        import jax.monitoring as mon
        self.armed = False
        self.n = {"lower": 0, "compile": 0}
        mon.register_event_duration_secs_listener(self._on)

    def _on(self, event, duration, *a, **kw):
        if not self.armed:
            return
        if self.LOWER in event:
            self.n["lower"] += 1
        elif self.COMPILE in event:
            self.n["compile"] += 1

    def during(self, f):
        # Each measurement starts from empty in-memory caches.  On jax 0.12.1 the operations an
        # eager reset runs are compiled once per process and shared by every later reset with
        # the same shapes, so without this the old path of a case met earlier in the process
        # (relay CPU: halfcheetah/positional after the mjx cases and the suite's other
        # modules) compiles nothing and the liveness check fails (149 compiles when cold).
        import jax
        jax.clear_caches()
        self.n = {"lower": 0, "compile": 0}
        self.armed = True
        try:
            return f(), dict(self.n)
        finally:
            self.armed = False


@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestBraxObservationDim(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.count = _Count()

    def test_same_width_as_brax_and_nothing_compiled(self):
        from brax import envs as brax_envs
        from vmaxrl import envs
        for env_id, backend in CASES:
            with self.subTest(env=env_id, backend=backend):
                raw = brax_envs.get_environment(env_id, backend=backend)
                new, n_new = self.count.during(lambda: envs._brax_observation_dim(raw))
                old, n_old = self.count.during(lambda: int(raw.observation_size))
                print("\n[obs dim %s/%s] %d == brax %d; lowered/compiled: new %d/%d, old %d/%d"
                      % (env_id, backend, new, old, n_new["lower"], n_new["compile"],
                         n_old["lower"], n_old["compile"]))
                self.assertEqual(new, old)
                self.assertIsInstance(new, int)
                self.assertEqual(n_new, {"lower": 0, "compile": 0})
                self.assertGreater(n_old["lower"] + n_old["compile"], 0,
                                   "the old path compiled nothing: the counter is not live")

    def test_brax_env_adapter_uses_it(self):
        from vmaxrl import envs
        e = envs.BraxEnv("halfcheetah", backend="positional", ep_len=1000)
        self.assertEqual(e.specs()[0].shape, (int(e._env.observation_size),))


if __name__ == "__main__":
    unittest.main()
