"""The RUNNER's own guards, tested by making them FIRE.

WHY THIS FILE EXISTS.  run_tests.py carries two standing-order guards -- "an empty checklist
is a FAIL, not a pass" and (since 2026-08-10) "the global registry must be as empty after
the run as it was at import".  Both were written after a real incident, and both had the
same problem the day they were written: **they had never been observed to fire.**  A guard
that has only ever been seen green is indistinguishable from a guard that is broken, and
this tree has already paid for that lesson twice -- the H wave's own board records a guard
that was "green before and after the fix", and the whole reason the registry guard exists is
that a test which SKIPPED on every public box hid a falsified policy assertion behind it.

So each guard is exercised against a SYNTHETIC suite in a temp directory, in both
directions:

    fires   -- the fault is injected and the runner must FAIL, naming the leak
    quiet   -- the same shape WITHOUT the fault must PASS

The second half is not padding.  A check that fires on everything is as useless as one that
fires on nothing, and only the pair distinguishes "detects the fault" from "always red".
That is the same A-vs-A discipline the measurement side of this project runs under, applied
to a boolean instead of a rate.

MECHANISM.  run_tests.py discovers the directory it LIVES in, so a copy of it beside a
synthetic test module is a complete, isolated suite.  Nothing here touches the real suite's
registry: the fault runs in a subprocess and dies with it.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
RUNNER = os.path.join(HERE, "run_tests.py")

# The fault, in its minimal form: register into the module-global table and walk away.
# This is exactly what test_ppo_bitlevel.py:283 did before 2026-08-10 -- and note that the
# test itself PASSES.  It has to: the whole point is that the damage lands on somebody else.
LEAKY = '''import unittest
from vmaxrl import registry


class Leaky(unittest.TestCase):
    def test_registers_and_never_puts_the_table_back(self):
        registry.register_algo("leaked_family", object, overwrite=True)
        self.assertIn("leaked_family", registry.algos())
'''

# The same shape, restored.  Must come back clean, or the guard is just "always red".
TIDY = '''import unittest
from vmaxrl import registry


class Tidy(unittest.TestCase):
    def test_registers_and_restores(self):
        snap = dict(registry._ALGOS)
        self.addCleanup(lambda: (registry._ALGOS.clear(), registry._ALGOS.update(snap)))
        registry.register_algo("tidy_family", object, overwrite=True)
        self.assertIn("tidy_family", registry.algos())
'''


def run_synthetic_suite(module_source, module_name="test_synthetic.py", extra_args=()):
    """Copy the REAL runner into a temp dir beside `module_source` and run it there.

    The runner under test is the shipped one, byte for byte -- not a re-implementation of
    its logic, which would only ever test the copy.
    """
    d = tempfile.mkdtemp(prefix="vmaxrl_runner_guard_")
    try:
        shutil.copy(RUNNER, os.path.join(d, "run_tests.py"))
        if module_source is not None:
            # newline="\n" is not cosmetic: this repo forbids line-ending translation, and
            # Windows text mode would otherwise write CRLF (handbook section 2).
            with open(os.path.join(d, module_name), "w", newline="\n") as fh:
                fh.write(module_source)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [SRC] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        return subprocess.run([sys.executable, "run_tests.py", *extra_args], cwd=d, env=env,
                              capture_output=True, text=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)


class TestRegistryHygieneGuard(unittest.TestCase):

    def test_it_FIRES_on_a_leaked_registration(self):
        r = run_synthetic_suite(LEAKY)
        out = r.stdout + r.stderr
        self.assertIn("REGISTRY HYGIENE: FAIL", out, out[-2000:])
        self.assertIn("leaked_family", out, "the guard fired but did not NAME the leak, "
                                            "which is what makes it actionable")
        self.assertNotEqual(r.returncode, 0,
                            "the guard printed FAIL but the runner still exited 0 -- a "
                            "verdict nobody's CI would ever see")
        # And the point of the whole exercise: the injected test itself passed.
        self.assertIn("TOTALS: ran=1 pass=1 fail=0", out,
                      "the leaking test is supposed to PASS; if it failed on its own the "
                      "guard is not what caught the leak and this test proves nothing")

    def test_it_STAYS_QUIET_when_the_same_test_restores(self):
        r = run_synthetic_suite(TIDY)
        out = r.stdout + r.stderr
        self.assertIn("REGISTRY HYGIENE: clean", out, out[-2000:])
        self.assertEqual(r.returncode, 0, out[-2000:])


class TestEmptyChecklistGuard(unittest.TestCase):

    def test_zero_tests_is_a_FAIL_not_a_vacuous_pass(self):
        """`unittest discover` on an empty suite prints 'Ran 0 tests ... OK'.  The runner
        exists to refuse that, and this is the only place that claim is measured."""
        r = run_synthetic_suite(None)
        out = r.stdout + r.stderr
        self.assertIn("empty checklist", out, out[-2000:])
        self.assertEqual(r.returncode, 2, out[-2000:])


# A known-false claim recorded as such, failing as recorded: the runner must PASS and NAME it.
XFAIL_HOLDS = '''import unittest


class Known(unittest.TestCase):
    @unittest.expectedFailure
    def test_known_false_claim(self):
        self.assertEqual(1, 2)
'''

# The same marker on a claim that now HOLDS: strict means the run must FAIL.
XFAIL_PASSES = '''import unittest


class Known(unittest.TestCase):
    @unittest.expectedFailure
    def test_known_false_claim(self):
        self.assertEqual(1, 1)
'''


class TestExpectedFailureIsStrict(unittest.TestCase):
    """Since 2026-10-05 the runner lists expected failures and fails on an unexpected
    success (pytest's xfail(strict=True)); plain unittest would only note the latter."""

    def test_an_expected_failure_that_fails_PASSES_and_is_named(self):
        r = run_synthetic_suite(XFAIL_HOLDS)
        out = r.stdout + r.stderr
        self.assertIn("EXPECTED FAILURES (1)", out, out[-2000:])
        self.assertIn("test_known_false_claim", out, out[-2000:])
        self.assertIn("TOTALS: ran=1 pass=0 fail=0 error=0 skip=0 xfail=1 xpass=0", out,
                      out[-2000:])
        self.assertEqual(r.returncode, 0, out[-2000:])

    def test_an_expected_failure_that_passes_FAILS_the_run(self):
        r = run_synthetic_suite(XFAIL_PASSES)
        out = r.stdout + r.stderr
        self.assertIn("UNEXPECTED SUCCESSES (1)", out, out[-2000:])
        self.assertIn("xpass=1", out, out[-2000:])
        self.assertNotEqual(r.returncode, 0, out[-2000:])


MULTI_CLASS = '''import unittest


class A(unittest.TestCase):
    def test_a1(self): self.assertTrue(True)
    def test_a2(self): self.assertTrue(True)


class B(unittest.TestCase):
    def test_b1(self): self.assertTrue(True)


class C(unittest.TestCase):
    def test_c1(self): self.assertTrue(True)


class D(unittest.TestCase):
    def test_d1(self): self.assertTrue(True)
'''


class TestShardingPartition(unittest.TestCase):
    """Sharding must form an exact disjoint union of the full suite and refuse bad/empty shards."""

    def test_shards_partition_suite_without_overlap_or_omission(self):
        seen = []
        for idx in (1, 2, 3, 4):
            r = run_synthetic_suite(MULTI_CLASS, extra_args=("--shard", f"{idx}/4"))
            out = r.stdout + r.stderr
            self.assertEqual(r.returncode, 0, out[-2000:])
            self.assertIn(f"SHARD {idx}/4", out)
            for line in out.splitlines():
                if ". test_synthetic." in line:
                    seen.append(line.strip().split(". ", 1)[1])
        expected = [
            "test_synthetic.A.test_a1",
            "test_synthetic.A.test_a2",
            "test_synthetic.B.test_b1",
            "test_synthetic.C.test_c1",
            "test_synthetic.D.test_d1",
        ]
        self.assertEqual(sorted(seen), expected)
        self.assertEqual(len(seen), len(set(seen)))

    def test_bad_or_empty_shard_fails(self):
        r_bad = run_synthetic_suite(MULTI_CLASS, extra_args=("--shard", "5/4"))
        self.assertEqual(r_bad.returncode, 2)
        r_empty = run_synthetic_suite(TIDY, extra_args=("--shard", "2/2"))
        self.assertEqual(r_empty.returncode, 2)
        self.assertIn("empty checklist", r_empty.stdout + r_empty.stderr)


if __name__ == "__main__":
    unittest.main()
