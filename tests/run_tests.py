#!/usr/bin/env python
"""Zero-dependency test runner.  `pytest tests/` works too -- this is for boxes without it
(the campaign venv has no pytest, and the shared venv is not ours to install into).

IT EXISTS FOR ONE RULE.  `python -m unittest discover` on an empty or unimportable suite
prints "Ran 0 tests ... OK" -- a green verdict for zero evidence, which is the exact failure
mode every gate in this project is written against.  So this runner prints the CHECKLIST of
tests it ACTUALLY ran, counts skips separately from passes, and FAILS on an empty checklist.

    python tests/run_tests.py               # from the repo root, with src/ on PYTHONPATH
    python tests/run_tests.py --shard 1/4   # deterministic 1-of-N shard (CI parallelisation)
    PYTHONPATH=src python tests/run_tests.py
"""
import argparse
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if os.path.isdir(SRC) and SRC not in sys.path:
    sys.path.insert(0, SRC)                    # importable without an install
    # ...and for the SUBPROCESS tests, which ask "does a FRESH interpreter see this?" and
    # therefore inherit the environment rather than this process's sys.path
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [SRC] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))


class Checklist(unittest.TextTestResult):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ran = []

    def startTest(self, test):
        self.ran.append(test.id())
        super().startTest(test)


def _iter_cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_cases(item)
        else:
            yield item


def _parse_shard(spec):
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard expects i/N (1-based), got {spec!r}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"--shard expects 1 <= i <= N with N >= 1, got {spec!r}")
    return idx, total


def _select_shard(suite, shard_idx, shard_total):
    """Partition discovered tests by test class in deterministic round-robin order.

    Grouping by (module, class) keeps setUpClass/tearDownClass intact and prevents
    running the same class fixture N times across shards, while sorting and dealing
    round-robin spreads heavy modules evenly and guarantees that shards 1..N form an
    exact disjoint partition of the full discovered suite.
    """
    cases = list(_iter_cases(suite))
    groups = {}
    for case in cases:
        parts = case.id().split(".")
        key = ".".join(parts[:-1]) if len(parts) > 1 else case.id()
        groups.setdefault(key, []).append(case)
    selected = unittest.TestSuite()
    for pos, key in enumerate(sorted(groups)):
        if pos % shard_total == (shard_idx - 1):
            for case in sorted(groups[key], key=lambda c: c.id()):
                selected.addTest(case)
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description="Zero-dependency checklist-enforced test runner")
    parser.add_argument(
        "--shard",
        default=None,
        help="Run 1-based shard i/N (e.g. 1/4). Shards partition discovered test classes cleanly.",
    )
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    suite = unittest.defaultTestLoader.discover(here, top_level_dir=here)
    if args.shard is not None:
        try:
            shard_idx, shard_total = _parse_shard(args.shard)
        except ValueError as exc:
            print(f"VERDICT: FAIL -- {exc}", file=sys.stderr)
            return 2
        suite = _select_shard(suite, shard_idx, shard_total)
        print(f"SHARD {shard_idx}/{shard_total}")

    runner = unittest.TextTestRunner(verbosity=2, resultclass=Checklist)
    res = runner.run(suite)

    print("=" * 78)
    print("CHECKLIST -- tests actually executed this run (%d):" % len(res.ran))
    for i, t in enumerate(res.ran):
        print("  %2d. %s" % (i + 1, t))
    if res.skipped:
        print("SKIPPED (%d) -- these checked NOTHING:" % len(res.skipped))
        for t, why in res.skipped:
            print("   -  %s :: %s" % (t.id(), why))
    passed = (len(res.ran) - len(res.failures) - len(res.errors) - len(res.skipped)
              - len(res.expectedFailures) - len(res.unexpectedSuccesses))
    # EXPECTED FAILURES ARE NOT PASSES, AND THEY ARE STRICT (2026-10-05).  A test marked
    # @unittest.expectedFailure records a known-false claim; it is listed by name so the
    # known-false claim stays visible, and it is never counted as a pass.  If it PASSES,
    # the record is wrong in the other direction, and that fails the run (pytest's
    # xfail(strict=True) semantics; unittest itself only notes it).
    if res.expectedFailures:
        print("EXPECTED FAILURES (%d) -- known-false claims, failing as recorded:"
              % len(res.expectedFailures))
        for t, _ in res.expectedFailures:
            print("   -  %s" % t.id())
    if res.unexpectedSuccesses:
        print("UNEXPECTED SUCCESSES (%d) -- marked expected-to-fail but PASSED:"
              % len(res.unexpectedSuccesses))
        for t in res.unexpectedSuccesses:
            print("   !! %s" % t.id())
    print("TOTALS: ran=%d pass=%d fail=%d error=%d skip=%d xfail=%d xpass=%d"
          % (len(res.ran), passed, len(res.failures), len(res.errors), len(res.skipped),
             len(res.expectedFailures), len(res.unexpectedSuccesses)))

    # ---- THE REGISTRY MUST BE AS EMPTY AS IT WAS AT IMPORT (2026-08-10) ----------------
    # The registry is module-global, so a test that registers a family and does not put the
    # table back does not fail ITSELF -- it fails whichever test runs later and reads the
    # table, and the traceback then points at the innocent file.  That is not hypothetical:
    # test_ppo_bitlevel leaked `ppo`, test_registry read the leak as a policy violation, and
    # the mis-diagnosis was committed and adjudicated before anyone looked at the mechanism.
    # Import registers NOTHING (registry.py's founding rule), so "empty at the end" is the
    # exact invariant, and checking it once here dissolves the whole class instead of
    # patching each site as it is discovered.
    leaked = {}
    try:
        from vmaxrl import registry as _reg
        leaked = {"algos": sorted(_reg._ALGOS), "envs": sorted(_reg._ENVS)}
        leaked = {k: v for k, v in leaked.items() if v}
    except Exception as e:                        # a suite that cannot import the package
        print("REGISTRY HYGIENE: not checked (%r)" % (e,))
    if leaked:
        print("REGISTRY HYGIENE: FAIL -- the global registry is dirty after the run: %s"
              % leaked)
        print("  A test registered these and did not restore. Snapshot _ALGOS/_ENVS in "
              "setUp and restore in addCleanup, the way TestBuiltins does.")
    else:
        print("REGISTRY HYGIENE: clean -- global registry empty, as at import")

    if not res.ran:
        print("VERDICT: FAIL -- empty checklist. Zero tests is not a pass.")
        return 2
    if res.failures or res.errors or res.unexpectedSuccesses or leaked:
        print("VERDICT: FAIL")
        return 1
    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
