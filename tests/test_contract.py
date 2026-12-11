"""Contract surface (api.py): lane ordering, config ceilings, the mode vocabulary.

These need no jax and no accelerator.  They pin the parts of CORE_API that downstream
artifacts key on -- lane index above all, because a lane index is baked into every filename
an experiment produces and is therefore not free to change.
"""
import unittest

from vmaxrl.api import (MODE_EVAL_DET, MODE_EVAL_MEAN, MODE_EVAL_STOCH, MODE_EXPLORE,
                          MODE_WARMUP, MODES, STATIC, TRACED, LaneSpec, RunCfg, RunReport,
                          Spec)


class TestLaneSpec(unittest.TestCase):

    def test_seeds_only(self):
        self.assertEqual(LaneSpec(seeds=[3, 4]).lanes(), [(3, {}), (4, {})])

    def test_seed_major_ordering_is_the_contract(self):
        """lane k = i_seed * prod(len(axis)) + index within the product, in key order."""
        ls = LaneSpec(seeds=[10, 20], traced_hp_grid={"a": [0.1, 0.2], "b": [1.0]})
        lanes = ls.lanes()
        self.assertEqual(len(lanes), 4)
        self.assertEqual([s for s, _ in lanes], [10, 10, 20, 20])
        self.assertEqual([h["a"] for _, h in lanes], [0.1, 0.2, 0.1, 0.2])
        n_hp = 2 * 1
        for i_seed in range(2):
            for j in range(n_hp):
                k = i_seed * n_hp + j
                self.assertEqual(lanes[k][0], [10, 20][i_seed])

    def test_two_axes_are_a_cartesian_product_in_key_order(self):
        ls = LaneSpec(seeds=[0], traced_hp_grid={"a": [1, 2], "b": [7, 8]})
        self.assertEqual([(h["a"], h["b"]) for _, h in ls.lanes()],
                         [(1, 7), (1, 8), (2, 7), (2, 8)])

    def test_explicit_lane_list_wins(self):
        ls = LaneSpec(seeds=[0, 1], traced_hp_grid={"a": [1, 2]},
                      explicit=[(5, {"a": 9})])
        self.assertEqual(ls.lanes(), [(5, {"a": 9})])

    def test_duplicate_lane_is_legal(self):
        """The identical-twin control: two lanes with the same (seed, hp) is what separates
        float-order noise from a systematic effect, so it must not be de-duplicated."""
        ls = LaneSpec(explicit=[(1, {}), (1, {})])
        self.assertEqual(len(ls.lanes()), 2)

    def test_lanes_are_copies_not_shared_dicts(self):
        ls = LaneSpec(seeds=[0, 1], traced_hp_grid={"a": [1]})
        lanes = ls.lanes()
        lanes[0][1]["a"] = 999
        self.assertEqual(lanes[1][1]["a"], 1)


class TestRunCfg(unittest.TestCase):

    def test_heartbeat_default_is_inside_the_contract_ceiling(self):
        self.assertLessEqual(RunCfg().heartbeat_s, 120.0)

    def test_cpu_is_not_the_default(self):
        """allow_cpu waives the CUDA self-check.  Defaulting it on would let a CPU run
        masquerade as campaign data."""
        self.assertFalse(RunCfg().allow_cpu)

    def test_report_roundtrips_to_a_dict(self):
        d = RunReport(engine_version="core-v1.0.0", n_lanes=3).to_dict()
        self.assertEqual(d["engine_version"], "core-v1.0.0")
        self.assertEqual(d["n_lanes"], 3)
        for k in ("throughput", "memory", "timing", "lanes", "cfg", "notes"):
            self.assertIn(k, d)


class TestVocabulary(unittest.TestCase):

    def test_five_modes(self):
        """Amendment A3: warmup and eval_mean are modes, not engine hard-codes."""
        self.assertEqual(MODES, (MODE_WARMUP, MODE_EXPLORE, MODE_EVAL_DET,
                                 MODE_EVAL_MEAN, MODE_EVAL_STOCH))
        self.assertEqual(len(set(MODES)), 5)

    def test_hp_kinds_are_distinct(self):
        self.assertNotEqual(STATIC, TRACED)

    def test_spec_size(self):
        self.assertEqual(Spec((3, 4)).size, 12)
        self.assertEqual(Spec((17,)).shape[-1], 17)


class TestAdapterBaseClasses(unittest.TestCase):
    """The base classes exist so a missing method is named, not duck-typed into a crash
    ten minutes into a run."""

    def test_unimplemented_methods_raise_by_name(self):
        from vmaxrl.api import AlgoAdapter, ArtifactSink, EnvAdapter
        a = AlgoAdapter()
        for meth, args in (("hp_schema", ()), ("metrics_schema", ()),
                           ("min_pool_size", ()), ("learning_starts", ({},))):
            with self.assertRaises(NotImplementedError, msg=meth):
                getattr(a, meth)(*args)
        with self.assertRaises(NotImplementedError):
            EnvAdapter().specs()
        with self.assertRaises(NotImplementedError):
            ArtifactSink().heartbeat({})

    def test_env_backing_defaults_to_device(self):
        from vmaxrl.api import EnvAdapter
        self.assertEqual(EnvAdapter().backing, "device")
        self.assertIsNone(EnvAdapter().per_env_rss_bytes())


if __name__ == "__main__":
    unittest.main()
