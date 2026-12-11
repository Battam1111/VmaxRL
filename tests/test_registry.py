"""Registry contract: registration is EXPLICIT, failure is LOUD.

The rule under test is the one written against a real incident: a sitecustomize-style
implicit import registered environments as a side effect of the interpreter starting, so
which env names existed depended on the working directory and the same id resolved
differently on two machines.  Hence: importing the registry registers NOTHING, and a lookup
miss must name what IS registered.
"""
import subprocess
import sys
import unittest

from vmaxrl import registry, shipped


class FakeAlgo:
    name = "fake"


class FakeEnv:
    name = "fake_env"

    def __init__(self, **kw):
        self.kw = kw


class TestExplicitRegistration(unittest.TestCase):

    def setUp(self):
        # the registry is module-global; each test cleans up after itself
        self._algos = dict(registry._ALGOS)
        self._envs = dict(registry._ENVS)

    def tearDown(self):
        registry._ALGOS.clear()
        registry._ALGOS.update(self._algos)
        registry._ENVS.clear()
        registry._ENVS.update(self._envs)

    def test_import_registers_nothing(self):
        """Fresh interpreter: importing the package and the registry leaves both tables
        empty until load_builtins() (or a module's own register()) is CALLED."""
        r = subprocess.run(
            [sys.executable, "-c",
             "from vmaxrl import registry as r; print(r.algos(), r.envs(), r.loaded())"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "[] [] False", r.stdout)

    def test_register_and_get_roundtrip(self):
        registry.register_algo("fake", FakeAlgo)
        registry.register_env("fake_env", FakeEnv)
        self.assertIn("fake", registry.algos())
        self.assertIn("fake_env", registry.envs())
        self.assertIsInstance(registry.get_algo("fake"), FakeAlgo)
        e = registry.get_env("fake_env", env_id="x", ep_len=7)
        self.assertEqual(e.kw, {"env_id": "x", "ep_len": 7})

    def test_duplicate_registration_is_refused(self):
        registry.register_algo("fake", FakeAlgo)
        with self.assertRaises(ValueError):
            registry.register_algo("fake", FakeAlgo)
        registry.register_algo("fake", FakeAlgo, overwrite=True)   # explicit is allowed

    def test_missing_lookup_names_what_is_registered(self):
        registry.register_algo("fake", FakeAlgo)
        with self.assertRaises(registry.NotRegistered) as cm:
            registry.get_algo("nope")
        msg = str(cm.exception)
        self.assertIn("fake", msg)
        self.assertIn("load_builtins", msg)
        with self.assertRaises(registry.NotRegistered) as cm:
            registry.get_env("nope")
        self.assertIn("load_builtins", str(cm.exception))


class TestBuiltins(unittest.TestCase):
    """Runs only where the dependencies are actually installed.  It is SKIPPED, never
    silently passed, so 'ran 0 builtin checks' is visible in the output."""

    def setUp(self):
        # the registry is module-global and these tests populate it; each one puts it back
        self._algos = dict(registry._ALGOS)
        self._envs = dict(registry._ENVS)
        self.addCleanup(self._restore)
        try:
            import jax  # noqa: F401
        except ImportError:
            self.skipTest("jax not installed")

    def _restore(self):
        registry._ALGOS.clear()
        registry._ALGOS.update(self._algos)
        registry._ENVS.clear()
        registry._ENVS.update(self._envs)

    def _require_private_reference(self):
        """Skip unless `sac` is actually constructible on this box.

        (Named for its first job.  Until 2026-10-05 sac needed the PRIVATE reference; its
        mathematics is now in the library (algos_sac.py), so the only thing this can still
        skip on is a box without sac's declared dependencies, flax and optax.)

        NOT `import vmaxrl.algos`, which is what this used to test.  That proxy was valid
        only while algos.py did `import bench_algos` at module level -- the big rock.  Since
        the big rock landed (2026-08-10) the import succeeds on a box with no private tree
        BY DESIGN, so the proxy silently stopped meaning what it says and the test stopped
        skipping where it must.  Probe the thing itself.

        THE PROBE PUTS THE TABLE BACK, and that is not tidiness.  Its first version did not,
        and register_shipped() registers all four families -- so a probe whose only job was
        to decide whether to SKIP silently became the thing that made the next assertion
        false.  It was invisible on a box without the private reference, because there the
        probe reached skipTest and the assertion never ran; it fired only where the family
        is available.  That is the same shape as the fault this whole change set was
        written to fix, committed into its own fix, and hidden behind its own skip."""
        saved_a, saved_e = dict(registry._ALGOS), dict(registry._ENVS)
        try:
            problems = shipped.register_shipped(overwrite=True)["unavailable"]
        finally:
            registry._ALGOS.clear()
            registry._ALGOS.update(saved_a)
            registry._ENVS.clear()
            registry._ENVS.update(saved_e)
        if "sac" in problems:
            self.skipTest("sac not constructible on this box (%s) -- see README "
                          "'Publication gate'" % problems["sac"])

    def test_shipped_roster_equals_the_manifest(self):
        """THE POLICY ASSERTION, and it reads the policy from the manifest rather than
        restating it as a literal here.

        What it pins: everything vmaxrl.shipped DECLARES is either registered or reported
        unavailable by the one shipping call -- no silent third state -- and nothing else
        gets in.  A research family creeping back in fails the equality; so does a declared
        family that quietly stopped shipping.

        IN A SUBPROCESS on purpose.  The predecessor of this test asserted against the
        module-global registry in-process, and a sibling test module that registered `ppo`
        and never put the table back made it read a leak as a policy violation.  A policy
        assertion that can be moved by the test that ran before it is not an assertion about
        the package."""
        r = subprocess.run(
            [sys.executable, "-c",
             "from vmaxrl import shipped, registry\n"
             "res = shipped.register_shipped(overwrite=True)\n"
             "print(sorted(set(res['algos']) | set(res['unavailable'])))\n"
             "print(sorted(registry.algos()))\n"
             "print(sorted(shipped.SHIPPED_FAMILIES))"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        seen, registered, manifest = [eval(x) for x in r.stdout.strip().splitlines()[-3:]]
        self.assertEqual(seen, manifest, "shipped roster != manifest")
        self.assertTrue(set(registered) <= set(manifest),
                        "registered a family the manifest does not declare: %s"
                        % sorted(set(registered) - set(manifest)))

    def test_every_declared_tier_is_in_the_closed_vocabulary(self):
        """A tier is a lookup, not an adjective.  Free prose in this field is how a skeleton
        acquires a reassuring label on the day someone is writing a claim."""
        for name, fam in shipped.SHIPPED_FAMILIES.items():
            self.assertIn(fam.tier, shipped.TIERS, "%s declares tier %r" % (name, fam.tier))
            self.assertIn(fam.tier, shipped.TIER_MEANING, "tier %r has no stated meaning"
                          % fam.tier)

    def test_only_full_gate_families_are_publicly_claimable(self):
        """The gate between "we ship it" and "we may cite it".  claimable() is the only
        sanctioned answer, and it must never widen to the whole roster by accident."""
        claim = shipped.claimable()
        self.assertTrue(claim, "no family is claimable: an outward claim would have no subject")
        self.assertTrue(set(claim) < set(shipped.SHIPPED_FAMILIES),
                        "claimable() has widened to the entire roster (%s) -- a skeleton is "
                        "now citable as evidence" % claim)
        for n in claim:
            self.assertEqual(shipped.SHIPPED_FAMILIES[n].tier, shipped.FULL_GATE)

    def test_load_builtins_reports_the_roster_this_package_actually_has(self):
        """load_builtins() must answer for the PACKAGE, not just for the engine.

        ⚑ THIS TEST WAS A TRIPWIRE AND IT FIRED, WHICH IS WHY IT NOW SAYS SOMETHING ELSE.
        Until 2026-08-12 it asserted `algos == ["sac"]` and its docstring said: "if this ever
        returns the manifest, the upstream change landed and shipped.py's honest-boundary
        section is stale."  That is exactly what happened -- by a declared DERIVED rule on the
        packaged copy rather than by an upstream edit, because the fact to register (that THIS
        PACKAGE ships ppo/td3/dqn) cannot live upstream: those modules have no upstream by
        design.  So the old assertion is not weakened here, it is REPLACED by the invariant
        that superseded it, and the tripwire's own instruction is being followed rather than
        edited away.

        WHAT IT NOW PINS.  Every NATIVE family is reachable through the entry point README's
        library section documents.  That was the defect: a public install could construct
        nothing through the one call a reader is told to make, and `get_algo` answered
        `Registered: []` with a hint ("Did you call load_builtins()?") that was misleading.

        IT NO LONGER SKIPS ON A PUBLIC BOX, and that is a real gain: the old form could say
        nothing at all without the private reference, so on the box where the defect actually
        bit, it was silent.

        IN A CLEAN INTERPRETER, for the same reason its sibling is: `reg["algos"]` is
        registry.algos(), i.e. the whole module-global table, so ANY prior registration in
        this process is indistinguishable from something load_builtins() did."""
        r = subprocess.run(
            [sys.executable, "-c",
             "from vmaxrl import registry, shipped\n"
             "reg = registry.load_builtins()\n"
             "print(sorted(reg['algos']))\n"
             "print(sorted(reg['envs']))\n"
             "print('sac' in reg['unavailable'])\n"
             "print(sorted(shipped.native_families()))"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        algos, envs, sac_absent, native = r.stdout.strip().splitlines()[-4:]
        got, native = set(eval(algos)), set(eval(native))

        self.assertTrue(native, "the manifest declares no native family; this test would "
                                "then pass vacuously")
        self.assertTrue(native <= got,
                        "load_builtins() did not register every native family: missing %s. "
                        "These have no upstream, so if this path does not add them nothing "
                        "does, and the package's own README documents a dead call."
                        % sorted(native - got))
        # Containment only, deliberately.  The old form of this test also asserted that at
        # least one env family registered -- an assertion it never actually reached, because
        # it skipped out first whenever the private reference was missing.  Un-skipping this
        # test exposed it: on a bare production-pinned venv NO simulator is installed, no env
        # family registers, and that is correct behaviour (they are optional extras, reported
        # and never raised).  Requiring one here would make an ALGORITHM-roster test fail for
        # want of an unrelated optional dependency.
        self.assertTrue(set(eval(envs)) <= {"brax", "playground"},
                        "an unexpected env family registered: %s" % envs)

        if sac_absent == "True":
            self.fail("sac reported unavailable: %s.  Its mathematics has been in the library "
                      "(algos_sac.py) since 2026-10-05, so a public install with the declared "
                      "dependencies must register it; unavailability is a defect now, not a "
                      "deployment fact" % sorted(got))
        self.assertIn("sac", got, "sac is absent from load_builtins() on this box")

    def test_load_builtins_registers_exactly_the_publicly_constructible_set(self):
        """Driver's ruling, 2026-10-05 (work order M2): registration follows what a public
        install can CONSTRUCT, not provenance.  The set is shipped.publicly_constructible(),
        the one the release check V10 reads; the entry point README documents must reach
        every family in it (ppo_cat included: PORTED, but its reference is public and it is
        not in algos.py), and nothing more.  In a clean interpreter, as its siblings are."""
        r = subprocess.run(
            [sys.executable, "-c",
             "from vmaxrl import registry, shipped\n"
             "reg = registry.load_builtins()\n"
             "print(sorted(reg['algos']))\n"
             "print(sorted(reg['unavailable'].items()))\n"
             "print(sorted(shipped.publicly_constructible()))"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        algos, unavailable, constructible = r.stdout.strip().splitlines()[-3:]
        self.assertTrue(eval(constructible), "the manifest declares nothing constructible")
        self.assertEqual(set(eval(algos)), set(eval(constructible)),
                         "load_builtins() registered %s; the publicly constructible set is %s "
                         "(unavailable: %s)" % (algos, constructible, unavailable))

    def test_the_out_of_tree_module_surface_survives_the_lazy_import(self):
        """`algos.BA` MUST NOT raise AttributeError.  This is a regression test with a
        production outage behind it, and it is the check that was missing on 2026-08-10.

        The big rock replaced module-level `import bench_algos as BA` with the lazy
        `_bench()`.  Its own docstring cleared the one out-of-tree consumer --
        "tac_kappa_adapter subclasses _BenchAlgoAdapter and touches BA only through
        inherited methods" -- and that sentence was written without opening the file.  The
        adapter also does `BA = core.algos.BA` at ITS import.  So:

            AttributeError: module 'core.algos' has no attribute 'BA'
              -> grid_train.py's --adapter loader dies
              -> grid L1 rc=1
              -> ci_gate reports 0/0 checks    (an ERROR, not a vacuous pass)

        and the R1 bit-level gate was down for a day while the package's own suite stayed
        green, because nothing here exercised the surface an out-of-tree adapter binds.
        Restored as a PEP 562 module __getattr__.

        THE ASSERTION IS THE DISCRIMINATION, not the success.  Two outcomes are both
        correct -- `BA` resolves where the protected tree exists, and raises the ordinary
        ImportError where it does not -- and exactly one is the bug.  So this test runs on
        a public box too, where it is the ImportError branch that carries the meaning; a
        skip here would put the check back behind the same curtain that hid the last one.
        """
        r = subprocess.run(
            [sys.executable, "-c",
             "from vmaxrl import algos\n"
             "print('LAZY_AT_IMPORT', algos._BA is None)\n"
             "try:\n"
             "    algos.BA\n"
             "    print('BA', 'RESOLVED')\n"
             "except ImportError:\n"
             "    print('BA', 'IMPORTERROR')\n"
             "except AttributeError:\n"
             "    print('BA', 'ATTRIBUTEERROR')\n"
             "try:\n"
             "    algos.definitely_not_a_real_attribute\n"
             "    print('UNKNOWN', 'NO_RAISE')\n"
             "except AttributeError:\n"
             "    print('UNKNOWN', 'ATTRIBUTEERROR')\n"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        lazy, ba, unknown = r.stdout.strip().splitlines()[-3:]

        # The big rock's invariant: importing the module must not drag in the private tree.
        self.assertEqual(lazy, "LAZY_AT_IMPORT True",
                         "importing vmaxrl.algos resolved bench_algos eagerly -- the big "
                         "rock has been repealed, not merely shimmed")
        self.assertNotEqual(ba, "BA ATTRIBUTEERROR",
                            "core.algos.BA is gone again; every out-of-tree adapter that "
                            "binds it dies at import, and the bit-level gate goes to 0/0")
        self.assertIn(ba, ("BA RESOLVED", "BA IMPORTERROR"), ba)
        # ...and the shim must not have turned the module into a yes-man that answers to
        # any name, which would hide the NEXT genuine typo instead of reporting it.
        self.assertEqual(unknown, "UNKNOWN ATTRIBUTEERROR",
                         "an unknown attribute no longer raises AttributeError: the "
                         "compatibility shim is swallowing real mistakes")

    def test_shipped_algo_adapter_declares_its_schema(self):
        self._require_private_reference()
        registry.load_builtins(overwrite=True)
        from vmaxrl.api import STATIC, TRACED
        a = registry.get_algo("sac")
        sch = a.hp_schema()
        self.assertIn("explore_scale", sch)
        self.assertEqual(sch["explore_scale"], TRACED)
        self.assertTrue(set(sch.values()) <= {STATIC, TRACED})

    def test_out_of_tree_family_can_register_through_the_public_surface(self):
        """The contract's generality claim, as a test rather than a sentence: a family
        defined OUTSIDE the package subclasses the shipped base adapter, registers itself
        with register_algo, and is then indistinguishable to get_algo.  This is the path
        the project's own tac_kappa takes (private_adapters/tac_kappa_adapter.py); if it
        ever stopped working, the core would have quietly become family-shaped."""
        from vmaxrl.algos import _BenchAlgoAdapter
        from vmaxrl.api import TRACED

        class OutOfTree(_BenchAlgoAdapter):
            name = "out_of_tree_demo"
            _make_algo_keys = ("target_ent_offset",)
            _traced_hp = ("some_dose",)

        registry.load_builtins(overwrite=True)
        self.assertNotIn("out_of_tree_demo", registry.algos())
        registry.register_algo("out_of_tree_demo", OutOfTree)
        self.assertIn("out_of_tree_demo", registry.algos())
        got = registry.get_algo("out_of_tree_demo")
        self.assertIsInstance(got, OutOfTree)
        self.assertEqual(got.hp_schema()["some_dose"], TRACED)


if __name__ == "__main__":
    unittest.main()
