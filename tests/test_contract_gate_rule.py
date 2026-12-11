"""THE PROVENANCE GATE RULE, tested as a RULE rather than as its current output.

WHY THIS FILE EXISTS.  CONTRACT.md section 9 defines the acceptance gate set by a family's
PROVENANCE: a PORTED family faces the contract's three gates as written, a NATIVE one faces
anchor + component + twin.  The first version of that ruling named gate (i) only, and gate
(iii) -- which is reference-dependent in exactly the same way -- went unclassified for a
wave.  It was not missed through carelessness.  It was missed because the rule was stored as
TWO HAND-WRITTEN TUPLES, and a hand-written enumeration has to be revisited by a human every
time the contract grows, with nothing to make that happen.

So the driver's second ruling was to state it as a GENERAL RULE over the gate vocabulary:
any gate whose DEFINITION contains "compared against a reference implementation" is undefined
for a native family, and the whole class is replaced -- once -- by the anchor + component
pair.  `shipped.py` now derives REQUIRED_GATES from that predicate.

WHAT IS ACTUALLY ASSERTED HERE.  Testing that `REQUIRED_GATES[NATIVE] == (anchor, component,
twin)` would test the OUTPUT and would have passed just as happily under the old hand-written
tuples -- it cannot tell a rule from a coincidence.  These tests instead GROW THE CONTRACT at
runtime and assert the derived set responds correctly, which is the property the ruling is
actually about and the one the old shape did not have.

ZERO TIMING, pure data.  No jax import: shipped.py is package-LOCAL manifest data.

2026-10-05 (driver's ruling; CONTRACT.md section 9.0).  The gates were redefined to match the
narrowed outward promise: I (isolation, bit-level), S (same mathematics at the first update:
S-a against the reference, ported only; S-b traced against constant), III (statistical
consistency with running alone).  The general rule survives unchanged; under the new gates
the reference-dependent class is S-a alone and its replacement is empty.  The rule tests below
are therefore unchanged in substance; only today's outputs and the hand-written strawman
moved.  TestTheTierFollowsTheGates is new: it holds the tier labels to the recorded gates.
"""
import unittest

from vmaxrl import shipped as S


class TestTheGateSetIsDerivedFromTheRule(unittest.TestCase):

    def setUp(self):
        self._saved = tuple(S.CONTRACT_GATES), tuple(S.REFERENCE_DEPENDENT)

    def tearDown(self):
        S.CONTRACT_GATES, S.REFERENCE_DEPENDENT = self._saved

    def test_todays_sets_are_what_the_contract_says(self):
        """The output check.  Necessary but NOT sufficient -- see the module docstring."""
        self.assertEqual(S.REQUIRED_GATES[S.PORTED],
                         (S.GATE_I, S.GATE_S_A, S.GATE_S_B, S.GATE_III))
        self.assertEqual(S.REQUIRED_GATES[S.NATIVE],
                         (S.GATE_I, S.GATE_S_B, S.GATE_III))

    def test_no_reference_dependent_gate_survives_into_the_native_set(self):
        """The invariant the whole ruling exists to produce, stated over the CLASS rather
        than over the two gates that happen to be in it today."""
        for g in S.REQUIRED_GATES[S.NATIVE]:
            self.assertFalse(S.is_reference_dependent(g),
                             "%r is reference-dependent and must not be required of a "
                             "family that has no reference implementation" % g)

    def test_a_NEW_reference_dependent_gate_does_not_grow_the_native_set(self):
        """THE RULE, exercised.  This is the test gate (iii) would have failed.

        A future contract gate defined by comparison against the reference must be absorbed
        by the SAME substitution, adding nothing new to what a native family owes -- because
        the substitutes are not per-gate translations."""
        before = S._gate_set_for(S.NATIVE)
        S.CONTRACT_GATES = S.CONTRACT_GATES + ("ulp-ref-v2",)
        S.REFERENCE_DEPENDENT = S.REFERENCE_DEPENDENT + ("ulp-ref-v2",)
        after = S._gate_set_for(S.NATIVE)
        self.assertEqual(before, after,
                         "adding a reference-dependent gate changed what a NATIVE family "
                         "owes (%r -> %r); the substitution is supposed to cover the whole "
                         "class at once" % (before, after))
        self.assertIn("ulp-ref-v2", S._gate_set_for(S.PORTED),
                      "a PORTED family must still owe the new gate")

    def test_a_NEW_provenance_independent_gate_DOES_grow_the_native_set(self):
        """The other side, and the reason the test above is not vacuous.

        If the derivation simply ignored additions, the previous test would pass for the
        wrong reason.  A gate that is NOT reference-dependent -- TWIN's kind, a property of
        the engine rather than of whose algorithm it is -- must reach both sets."""
        S.CONTRACT_GATES = S.CONTRACT_GATES + ("lane-determinism",)
        native = S._gate_set_for(S.NATIVE)
        self.assertIn("lane-determinism", native,
                      "a gate that does not depend on a reference implementation is defined "
                      "for a native family and must be required of it")
        self.assertIn("lane-determinism", S._gate_set_for(S.PORTED))

    def test_the_old_hand_written_shape_would_have_failed_that(self):
        """FALSIFIER FOR THE RULE ITSELF.

        The two tests above only mean something if the shape they reject is a shape someone
        would plausibly write -- and it is, because it is what this tree actually had.  A
        hard-coded tuple does not respond to the contract growing, which is exactly the
        defect, and asserting that here is what keeps the derivation from being quietly
        replaced by a literal again."""
        hand_written = (S.GATE_I, S.GATE_S_B, S.GATE_III)
        S.CONTRACT_GATES = S.CONTRACT_GATES + ("lane-determinism",)
        derived = S._gate_set_for(S.NATIVE)
        self.assertNotEqual(hand_written, derived,
                            "the derived set did not respond to the contract growing, so it "
                            "is behaving like the hand-written enumeration this ruling "
                            "replaced")


class TestTheTierFollowsTheGates(unittest.TestCase):
    """2026-10-05: a tier is what the RECORDED gates support, and claimable() refuses a label
    above that.  Each refusal is driven once, so the check is shown able to fail."""

    def setUp(self):
        self._saved = dict(S.SHIPPED_FAMILIES)

    def tearDown(self):
        S.SHIPPED_FAMILIES.clear()
        S.SHIPPED_FAMILIES.update(self._saved)

    def test_the_shipped_manifest_is_consistent(self):
        self.assertEqual(S.manifest_problems(), [])
        for name in S.SHIPPED_FAMILIES:
            self.assertEqual(S.SHIPPED_FAMILIES[name].tier, S.earned_tier(name),
                             "%s is labelled below what its gates support; if that is "
                             "deliberate, say so here" % name)

    def test_tiers_are_what_is_missing(self):
        self.assertEqual(S.TIER_MAY_MISS[S.FULL_GATE], ())
        self.assertEqual(S.TIER_MAY_MISS[S.SELF_CONSISTENCY], (S.GATE_III,))
        for name in S.SHIPPED_FAMILIES:
            if S.SHIPPED_FAMILIES[name].tier == S.SELF_CONSISTENCY:
                self.assertEqual(S.missing_gates(name), (S.GATE_III,))

    def test_a_full_gate_label_without_III_is_refused(self):
        f = S.SHIPPED_FAMILIES["sac"]
        S.SHIPPED_FAMILIES["sac"] = f._replace(
            gates_met=tuple(g for g in f.gates_met if g != S.GATE_III))
        self.assertEqual(S.earned_tier("sac"), S.SELF_CONSISTENCY)
        with self.assertRaises(ValueError):
            S.claimable()

    def test_a_self_consistency_label_without_S_is_refused(self):
        f = S.SHIPPED_FAMILIES["ppo"]
        S.SHIPPED_FAMILIES["ppo"] = f._replace(gates_met=(S.GATE_I,))
        self.assertEqual(S.earned_tier("ppo"), S.SKELETON)
        with self.assertRaises(ValueError):
            S.claimable()

    def test_a_gate_id_from_before_2026_10_05_is_refused(self):
        f = S.SHIPPED_FAMILIES["dqn"]
        S.SHIPPED_FAMILIES["dqn"] = f._replace(gates_met=(S.GATE_TWIN,))
        self.assertTrue(any("not in the current gate set" in p
                            for p in S.manifest_problems()))
        with self.assertRaises(ValueError):
            S.claimable()

    def test_ppo_cat_is_filed_by_the_same_rule(self):
        """ppo_cat (driver's ruling, 2026-10-05, work order M2): PORTED from a public
        reference, gates I + S-a + S-b recorded, III not run.  So: self-consistency, promise
        (1) only, not claimable; labelled full-gate it is refused, and without S-a it would
        only be a skeleton.  Work order PW1: on a GPU gate S is compared at matmul precision
        'highest', and S-a and S-b were read there, so every recorded gate is measured on GPU
        too."""
        self.assertEqual(S.required_gates("ppo_cat"),
                         (S.GATE_I, S.GATE_S_A, S.GATE_S_B, S.GATE_III))
        self.assertEqual(S.MEASURED_ON["ppo_cat"],
                         {S.GATE_I: (S.CPU, S.GPU), S.GATE_S_A: (S.CPU, S.GPU),
                          S.GATE_S_B: (S.CPU, S.GPU)})
        self.assertEqual(S.gpu_unmeasured("ppo_cat"), [])
        self.assertEqual(S.missing_gates("ppo_cat"), (S.GATE_III,))
        self.assertEqual(S.earned_tier("ppo_cat"), S.SELF_CONSISTENCY)
        self.assertEqual(S.SHIPPED_FAMILIES["ppo_cat"].tier, S.SELF_CONSISTENCY)
        self.assertNotIn("ppo_cat", S.claimable())
        self.assertEqual(S.promises_backed("ppo_cat"),
                         [p for p, g in S.PROMISES.items() if g == S.GATE_I])
        self.assertIs(S.REFERENCE_IMPL["ppo_cat"]["public"], True)
        f = S.SHIPPED_FAMILIES["ppo_cat"]
        S.SHIPPED_FAMILIES["ppo_cat"] = f._replace(tier=S.FULL_GATE)
        with self.assertRaises(ValueError):
            S.claimable()
        S.SHIPPED_FAMILIES["ppo_cat"] = f._replace(gates_met=(S.GATE_I, S.GATE_S_B))
        self.assertEqual(S.earned_tier("ppo_cat"), S.SKELETON)

    def test_every_recorded_gate_says_where_it_was_measured(self):
        for name, fam in S.SHIPPED_FAMILIES.items():
            for g in fam.gates_met:
                self.assertTrue(S.MEASURED_ON.get(name, {}).get(g),
                                "%s records %s with no substrate" % (name, g))

    def test_every_ported_family_names_its_reference_and_whether_it_is_public(self):
        for name, fam in S.SHIPPED_FAMILIES.items():
            if fam.provenance == S.PORTED:
                self.assertIsInstance(S.REFERENCE_IMPL.get(name, {}).get("public"), bool)

    def test_public_constructibility_is_stated_apart_from_provenance(self):
        """The release check V10 reads NEEDS_PRIVATE_TREE (2026-10-05).  A NATIVE family
        depends on nothing private by definition, so it can never be in it; sac is out of it
        because tests/test_sac_bit_identity.py builds and runs sac with no private tree."""
        self.assertTrue(set(S.NEEDS_PRIVATE_TREE) <= set(S.SHIPPED_FAMILIES))
        self.assertEqual(set(S.NEEDS_PRIVATE_TREE) & set(S.native_families()), set())
        self.assertNotIn("sac", S.NEEDS_PRIVATE_TREE)


class TestTheRegistrationPartition(unittest.TestCase):
    """Registration is split by what a PUBLIC install can construct, not by provenance
    (driver's ruling, 2026-10-05, work order M2).  `load_builtins()` must register exactly
    publicly_constructible(); algos.py's own register() takes the families whose module is
    algos.py, and `register_package()` takes the rest.  The two parts must not overlap --
    that disjointness is what lets the packaged registry call both without either having to
    check for the other -- and together they must cover the whole set."""

    def test_every_family_has_exactly_one_provenance(self):
        native = set(S.native_families())
        ported = {n for n, f in S.SHIPPED_FAMILIES.items() if f.provenance == S.PORTED}
        self.assertEqual(native & ported, set(), "a family cannot be both")
        self.assertEqual(native | ported, set(S.SHIPPED_FAMILIES),
                         "every shipped family must have a provenance; a third value would "
                         "have no gate set in REQUIRED_GATES")

    def test_the_two_registration_paths_partition_the_constructible_set(self):
        constructible = set(S.publicly_constructible())
        self.assertEqual(constructible,
                         set(S.SHIPPED_FAMILIES) - set(S.NEEDS_PRIVATE_TREE),
                         "publicly_constructible() is not the set the release check V10 reads")
        by_algos_py = {n for n in constructible
                       if S.SHIPPED_FAMILIES[n].module == S.ENGINE_ALGOS_MODULE}
        by_package = set(S.package_families())
        self.assertEqual(by_algos_py & by_package, set(), "a family on both paths")
        self.assertEqual(by_algos_py | by_package, constructible,
                         "a publicly constructible family is on neither registration path")

    def test_provenance_does_not_decide_registration(self):
        """The fault the 2026-10-05 ruling closes, driven: a PORTED family that is not in
        algos.py.  Under the old split (algos.py for PORTED, the manifest for NATIVE) it fell
        out of BOTH paths; under this one it is on the manifest's path."""
        saved = dict(S.SHIPPED_FAMILIES)
        self.addCleanup(lambda: (S.SHIPPED_FAMILIES.clear(), S.SHIPPED_FAMILIES.update(saved)))
        S.SHIPPED_FAMILIES["_ported_elsewhere"] = S.Family(
            tier=S.SKELETON, module=".algos_ported_elsewhere", provenance=S.PORTED,
            gates_met=(), note="test only")
        self.assertIn("_ported_elsewhere", S.publicly_constructible())
        self.assertIn("_ported_elsewhere", S.package_families())
        old_split = set(S.native_families()) | {
            n for n, f in S.SHIPPED_FAMILIES.items() if f.module == S.ENGINE_ALGOS_MODULE}
        self.assertNotIn("_ported_elsewhere", old_split,
                         "the falsifier no longer describes the old split")

    def test_every_native_family_is_publicly_constructible_in_principle(self):
        """NATIVE means 'written here, depends on jax and this package alone', so a NATIVE
        family can never need a private tree."""
        for name in S.native_families():
            fam = S.SHIPPED_FAMILIES[name]
            self.assertTrue(fam.module.startswith(".algos_"),
                            "%s is declared NATIVE but its module %r is not one of this "
                            "package's own algorithm modules" % (name, fam.module))
            self.assertIn(name, S.publicly_constructible())


if __name__ == "__main__":
    unittest.main()
