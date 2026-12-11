"""boot.pin_numerics(): the READBACK_ONLY flags are reported, never asserted (work order ER1).

Seven XLA flags that a run can set through XLA_FLAGS but that NUMERICS_DECLARATION does not
pin (triton GEMM switch, autotune result file written / read / required complete, per-fusion
autotune cache directory, HLO dump target and module filter) are read back from XLA under
the manifest key "readback_only", so a receipt can quote them from XLA rather than from
os.environ.  Cases, each in a fresh CPU process:

  * set to non-default values, they read back as set;
  * for four flag profiles (clean, bare, autotune-only, clean + x64) the check list, the
    number of checks, the violations, the effective profile, the fingerprint and the admitted
    command-buffer types are the same with and without these seven flags: they move nothing;
  * they never appear in "effective";
  * _readback_only() reports a field of the wrong wire type, or one it cannot decode, as
    "unreadable: ..." instead of raising.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from vmaxrl import boot  # noqa: E402  (importing boot does not import jax)

CLEAN = ("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL "
         "--xla_gpu_autotune_level=0")
PROFILES = {"clean": (CLEAN, {}),
            "bare": ("", {}),
            "autotune_only": ("--xla_gpu_autotune_level=0", {}),
            "clean_x64": (CLEAN, {"JAX_ENABLE_X64": "1"})}

CHILD = r'''
import json
from vmaxrl import boot
m = boot.pin_numerics(strict=False, quiet=True)
print(json.dumps({k: m[k] for k in ("numerics_profile_fingerprint", "checks_evaluated",
                                    "n_checks", "effective", "violations",
                                    "cb_types_admitted", "readback_only")}, default=str))
'''


def run(xla_flags, extra_env):
    env = {k: v for k, v in os.environ.items()
           if k not in ("XLA_FLAGS", "VMAXRL_NUMERICS_OVERRIDE", "JAX_ENABLE_X64")}
    env["PYTHONPATH"] = os.pathsep.join([SRC] + ([env["PYTHONPATH"]]
                                                 if env.get("PYTHONPATH") else []))
    env.update(PYTHONDONTWRITEBYTECODE="1", GRID_BOOT_QUIET="1", GRID_CACHE_SEED="0",
               JAX_PLATFORMS="cpu", XLA_FLAGS=xla_flags)
    env.update(extra_env)
    p = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True)
    if p.returncode != 0:
        raise AssertionError(p.stdout + p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])


class TestReadbackOnly(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.tmp.name
        cls.expected = {
            "xla_gpu_enable_triton_gemm": False,
            "xla_gpu_dump_autotune_results_to": os.path.join(t, "at_out.pb"),
            "xla_gpu_load_autotune_results_from": os.path.join(t, "at_in.pb"),
            "xla_gpu_require_complete_aot_autotune_results": True,
            "xla_gpu_per_fusion_autotune_cache_dir": os.path.join(t, "fusion_cache"),
            "xla_dump_to": os.path.join(t, "dump"),
            "xla_dump_hlo_module_re": "er1_no_such_module",
        }
        cls.extra = " ".join("--%s=%s" % (k, str(v).lower() if isinstance(v, bool) else v)
                             for k, v in cls.expected.items())
        cls.runs = {}
        for name, (flags, env) in PROFILES.items():
            cls.runs[name] = (run(flags, env), run((flags + " " + cls.extra).strip(), env))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_seven_flags(self):
        self.assertEqual([r[0] for r in boot.READBACK_ONLY], list(self.expected))

    def test_read_back_as_set(self):
        for name, (_, flagged) in self.runs.items():
            with self.subTest(profile=name):
                self.assertEqual(flagged["readback_only"], self.expected)

    def test_readable_without_them(self):
        for name, (plain, _) in self.runs.items():
            with self.subTest(profile=name):
                self.assertEqual(sorted(plain["readback_only"]), sorted(self.expected))
                for flag, v in plain["readback_only"].items():
                    self.assertFalse(isinstance(v, str) and v.startswith("unreadable"),
                                     (flag, v))
                self.assertEqual(plain["readback_only"]["xla_dump_to"], "")
                self.assertIs(
                    plain["readback_only"]["xla_gpu_require_complete_aot_autotune_results"],
                    False)

    def test_they_move_nothing(self):
        for name, (plain, flagged) in self.runs.items():
            for key in ("numerics_profile_fingerprint", "checks_evaluated", "n_checks",
                        "effective", "violations", "cb_types_admitted"):
                with self.subTest(profile=name, key=key):
                    self.assertEqual(flagged[key], plain[key])

    def test_check_count_unchanged(self):
        for name, (plain, _) in self.runs.items():
            with self.subTest(profile=name):
                self.assertEqual(plain["n_checks"], 43)
                self.assertEqual(plain["n_checks"], len(plain["checks_evaluated"]))

    def test_not_in_effective(self):
        for name, (_, flagged) in self.runs.items():
            with self.subTest(profile=name):
                self.assertFalse(set(self.expected) & set(flagged["effective"]))
                self.assertFalse(any(c.split(":", 1)[-1] in self.expected
                                     for c in flagged["checks_evaluated"]))


    def test_clean_profile_zero_violations_on_jaxlib_0_12_1(self):
        """With boot.configure()'s profile (which sets JAX_THREEFRY_PARTITIONABLE=0 as well as
        CLEAN XLA_FLAGS), jaxlib 0.12.1 reports zero violations."""
        if boot._jaxlib_version() == "0.12.1":
            r = run(CLEAN, {"JAX_THREEFRY_PARTITIONABLE": "0"})
            self.assertEqual(r["violations"], [],
                             "clean profile on jaxlib 0.12.1 should have 0 violations")


class TestUnreadable(unittest.TestCase):

    def test_wrong_wire_type(self):
        out = boot._readback_only({188: (2, b"x"), 222: (0, 1)})
        self.assertTrue(out["xla_gpu_enable_triton_gemm"].startswith("unreadable: field 188"))
        self.assertTrue(
            out["xla_gpu_dump_autotune_results_to"].startswith("unreadable: field 222"))
        self.assertEqual(out["xla_dump_to"], "")              # absent: the proto3 default

    def test_undecodable_value_does_not_raise(self):
        out = boot._readback_only({109: (2, None)})
        self.assertTrue(out["xla_dump_to"].startswith("unreadable: "))
        self.assertEqual(len(out), len(boot.READBACK_ONLY))


if __name__ == "__main__":
    unittest.main()
