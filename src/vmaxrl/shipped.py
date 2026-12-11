"""vmaxrl.shipped -- WHICH algorithm families this package ships, and what evidence each
one has actually earned.  ONE file, read by both the shipping path and the gate.

WHY THIS FILE EXISTS.  The policy used to live as a string literal inside a test:

    self.assertEqual(reg["algos"], ["sac"])        # test_registry.py, before 2026-08-10

and its docstring explained that the equality was deliberate, because "a research family
that crept back into load_builtins() would make the package a vehicle for one lab's
algorithm again".  That reading of the policy was too strong by exactly one word.  The
rule Captain gave on 2026-08-04 is that an independent product ships the STANDARD
algorithm -- not that it ships ONE algorithm.  `sac`, `ppo`, `td3` and `dqn` are all
standard, textbook, third-party-reproducible families; `tac_kappa`, this project's own
research family, is the thing that must stay out of tree, and it does (it registers itself
from private_adapters/ through the same public surface any third party uses).

So the literal was not merely stale, it encoded the wrong invariant, and a test literal is
the worst possible home for a policy: it is invisible until it fails, it cannot be read by
the code it governs, and updating it looks identical to bumping a stale expectation.  The
manifest below is that policy, in one place, in a form the shipping path itself executes.

WHAT A TIER MEANS.  A family being importable says nothing about what may be claimed for
it.  Each entry therefore carries the evidence tier it has actually earned, and the tiers
are a closed vocabulary rather than free prose so that "may I cite this publicly?" is a
lookup and not a judgement call made afresh by whoever is writing the README that day.
`claimable()` is the only sanctioned answer to that question.  The tiers and the gates they
stand on were redefined on 2026-10-05, when the outward promise narrowed to two things (lanes
do not interfere, bit-level; a lane agrees statistically with running alone); see "THE GATES
AND THE TIERS" below and CONTRACT.md section 9.0.

THE ASYMMETRY THAT USED TO LIVE HERE IS CLOSED (driver's ruling, 2026-08-12).  Until this
wave, `registry.load_builtins()` answered for the ENGINE's roster and this manifest answered
for the PACKAGE's, so the two documented entry points disagreed:

    python -m vmaxrl --algo ppo      ->  worked  (this manifest is shipped first)
    import vmaxrl; load_builtins()   ->  algos: []  on a public install

The second line is what a public reader actually types, because it is the one README's
library section documents.  Every family this package ships was unreachable through it, and
`get_algo` answered with `Registered: []` plus a hint ("Did you call load_builtins()?") that
was MISLEADING -- the user had.  That is the exact fault CORE_API section 2 exists against:
which names exist depended on how you got here.

WHY IT WAS NOT SIMPLY FIXED UPSTREAM, which is what this docstring used to propose.  Until
2026-10-05 `load_builtins()` was a sync_from_engine VERBATIM mirror of the private engine's
core/registry.py, and the honest-looking route -- "change the core file upstream and sync it
down" -- did not exist: the fact to be registered is that THIS PACKAGE ships ppo/td3/dqn,
and those modules have no upstream BY DESIGN.  An upstream registry that named them would be
a byte-locked core file naming package-local files absent from its own tree, i.e. an inverted
dependency, which is worse than the asymmetry it removes.  So the difference was treated as a
genuine PACKAGE-SHAPE difference, the tree's DERIVED category -- "upstream, plus an
explicitly listed rule set the sync tool can re-apply and re-check".  The packaged
`load_builtins()` therefore carries one added call.  Since 2026-10-05 (driver's ruling) the
library is the only canonical copy of the engine: registry.py is edited here and pinned by
md5 in this package's engine-sync tool, and the engine mirror kept in the private repository
is frozen as evidence; the
added call stays because the reason for it did not change: the engine's algos.py registers
only its own families, and this manifest knows the rest.

REGISTRATION IS SPLIT BY WHAT A PUBLIC INSTALL CAN CONSTRUCT, NOT BY PROVENANCE (driver's
ruling, 2026-10-05, work order M2).  The set `load_builtins()` must register is
publicly_constructible(): every shipped family except those in NEEDS_PRIVATE_TREE, the same
set the release check V10 reads.  It is covered in two parts, disjoint by construction
because each family has exactly one module: algos.py's own register() takes the families
whose module is ENGINE_ALGOS_MODULE, and register_package() below takes every other one.
Provenance (PORTED or NATIVE) decides only which gates a family owes.  Until that ruling the
split was by provenance (algos.py for PORTED, a register_native() for NATIVE), which left a
PORTED family that is not in algos.py -- ppo_cat, ported from a public reference --
unreachable through `load_builtins()`.  Tests assert both the partition and that
`load_builtins()` registers exactly publicly_constructible().
"""
from typing import Dict, List, NamedTuple

# ======================================================================================
# THE TIER VOCABULARY.  Closed on purpose: a new tier is a deliberate edit here, not an
# adjective someone reaches for while writing a claim.
FULL_GATE = "full-gate"
SELF_CONSISTENCY = "self-consistency"
SKELETON = "skeleton"

TIERS = (FULL_GATE, SELF_CONSISTENCY, SKELETON)

# ======================================================================================
# THE GATES AND THE TIERS, 2026-10-05 DEFINITION (driver's ruling; CONTRACT.md section 9.0).
#
# WHY THEY CHANGED.  On 2026-10-04 Captain narrowed what this package promises in public to
# the two things that were measured to hold: (1) lanes do not interfere with each other, bit
# for bit; (2) a lane agrees STATISTICALLY with the same configuration run alone.  It no longer
# promises agreement with any reference implementation to the bit or within 1e-6.  Work order
# F then measured, on 2026-10-05, that sac had never passed the old gate (i) as written: its
# engine-vs-reference difference (A~B) is 1 ULP at 16 and 32 updates, above 1e-6 from 64
# updates and 6.211e-03 at 128 (04_records/2026-10-05_sac_moved_into_library/).  The gates
# below are the ones that match the promise.  The 2026-08-12 definitions are kept further
# down, marked, as the record of what this file said before.
#
#   I    ISOLATION, bit-level, threshold exactly 0.  TWIN (two lanes of one grid with the same
#        seed and hyperparameters are identical) and NEIGHBOUR (lane count fixed, every OTHER
#        lane given a different seed and different hyperparameters, the lane under test does
#        not move).  Continuous test on CPU, both judged for every family.  Measurement
#        window on GPU: judged only where the same run repeated the way the rows are run is
#        bit-identical; there NEIGHBOUR is judged, and TWIN only when the environment's code
#        is deterministic (the environment twin test, CONTRACT.md section 9.0).  Where the
#        repeat is not bit-identical, gate I is not judged on GPU.  Promise (1).
#   S    SAME MATHEMATICS, judged on the FIRST update only, threshold 1e-6.
#        S-a  ported families only: the library's update and the reference implementation's
#             update, given the same input.
#        S-b  every traced hyperparameter: passed per lane as a variable against the same
#             value written into the program as a constant.
#        WHY ONLY THE FIRST UPDATE.  Training is chaotic: a rounding difference in the last
#        bit is amplified update after update, so a long-horizon comparison cannot be
#        bit-level and should not be judged.  The first update comes before that
#        amplification, and it still catches the real faults: a formula written wrong, a
#        hyperparameter read from the wrong lane.  The window follows from that reason; it
#        was not chosen so that any family would pass.
#   III  STATISTICAL CONSISTENCY with running alone, criterion unchanged (STAT_PROTOCOL
#        section 4.5).  The "alone" side is the reference's own single-run script where one
#        exists, otherwise the engine at L=1.  Promise (2).
#
#   A~B over a long horizon (16, 32, 64, 128 updates) is still RECORDED and never judged.
#
# THE TIERS keep their names and change their content to "which gate is still missing":
#   full-gate         I + S + III
#   self-consistency  I + S; III not yet passed
#   skeleton          I or S not yet passed
GATE_I = "I"
GATE_S_A = "S-a"
GATE_S_B = "S-b"
GATE_III = "III"

GATE_MEANING = {
    GATE_I: "Isolation, bit-level, threshold exactly 0: TWIN lanes identical, and a lane "
            "does not move when every other lane gets a different seed and different "
            "hyperparameters (lane count fixed).  Judged on CPU for every family; on GPU "
            "only where the same run repeated is bit-identical, and TWIN there only when "
            "the environment's code is deterministic (CONTRACT.md section 9.0).  A property "
            "of the ENGINE's lane axis, so it applies to every family whatever its "
            "provenance.  Backs promise (1).",
    GATE_S_A: "Same mathematics as the reference: the library's first update against the "
              "reference implementation's first update, same input, threshold 1e-6.  "
              "Ported families only.",
    GATE_S_B: "Same mathematics across the lane axis: every traced hyperparameter, passed "
              "per lane as a variable against the same value written in as a constant, "
              "compared after the first update, threshold 1e-6.",
    GATE_III: "Statistically consistent with running alone (STAT_PROTOCOL section 4.5, "
              "criterion unchanged); the alone side is the reference's single-run script "
              "where one exists, otherwise the engine at L=1.  Backs promise (2).",
}

# The two outward promises and the gate that backs each.  What may be SAID about a family is
# read from here and from its gates, not from its tier name.
PROMISES = {
    "lanes do not interfere with each other (bit-level)": GATE_I,
    "each lane agrees statistically with the same configuration run alone": GATE_III,
}

# ======================================================================================
# PROVENANCE, 2026-10-05 DEFINITION.  PORTED now means: an independently written reference
# implementation exists, WE can run it, and the family passes S-a against it.  The reference
# need not be runnable by a public user; whether it is public is recorded in REFERENCE_IMPL
# below, so the public list can say so.  NATIVE: everything else (written in this tree from
# the published algorithm, nothing to compare against).
PORTED = "ported"
NATIVE = "native"
PROVENANCES = (PORTED, NATIVE)

PROVENANCE_MEANING = {
    PORTED: (
        "An independently written REFERENCE implementation of this family exists and we can "
        "run it (it need not be public; see REFERENCE_IMPL), and the family passes gate S-a "
        "against it."),
    NATIVE: (
        "Written in this tree from the published algorithm, with no reference implementation "
        "to compare against.  S-a is UNDEFINED here -- not unrun -- and nothing replaces it: "
        "S-b and III do not need a reference, so they apply unchanged."),
}

# Which reference each PORTED family is held to, and whether a public user can run it.
REFERENCE_IMPL = {
    "sac": dict(
        public=False,
        what="the project's own bench_algos.py (SAC path) driven by its single-run training "
             "loop train_fc2.py, both written before this library existed and kept in the "
             "private repository; the SAC path of bench_algos is now also the library's "
             "algos_sac.py, moved in verbatim on 2026-10-05"),
    "ppo_cat": dict(
        public=True,
        what="purejaxrl's ppo_minigrid.py at commit 31756b1 (Apache-2.0, third-party notice "
             "in NOTICE); tests/test_ppo_cat.py captures one update's inputs from its own "
             "train() and runs where VMAXRL_PUREJAXRL_DIR names its purejaxrl/ directory"),
}

# Families a PUBLIC install cannot construct because they still need a private tree.  Empty
# since 2026-10-05: sac's mathematics moved into the library that day, and
# tests/test_sac_bit_identity.py (TestSacInAPublicInstall) builds and runs it with no private
# tree.  Until then the release check V10 read "NATIVE" as "publicly constructible", which
# was true only while every PORTED family depended on a private reference; provenance and
# public constructibility are separate facts now, so this one is stated on its own.
NEEDS_PRIVATE_TREE = ()

# ======================================================================================
# THE CONTRACT'S GATE SET, and the CLASSIFICATION that decides what survives for a family
# with no reference implementation.  The general rule of 2026-08-12 is kept: any gate whose
# DEFINITION is "compared against a reference implementation" is undefined for a native
# family.  Under the 2026-10-05 gates that class is S-a alone, and its replacement is empty,
# because the two promises do not mention a reference at all.
CONTRACT_GATES = (GATE_I, GATE_S_A, GATE_S_B, GATE_III)      # CONTRACT.md section 9.0
REFERENCE_DEPENDENT = (GATE_S_A,)
NATIVE_SUBSTITUTE = ()


def is_reference_dependent(gate: str) -> bool:
    """Is this gate DEFINED BY comparison against someone else's implementation?

    The one question the provenance rule turns on, asked of the gate rather than of the
    family.  A new gate added to the contract answers it once, at the point of declaration."""
    return gate in REFERENCE_DEPENDENT


def _gate_set_for(provenance: str) -> tuple:
    """The general rule, executed.

    PORTED: the contract's gates as written -- the reference exists, so they are all defined.
    NATIVE: every reference-dependent gate is UNDEFINED and the class is replaced by
    NATIVE_SUBSTITUTE (empty since 2026-10-05); every gate that is NOT reference-dependent
    survives untouched."""
    if provenance == PORTED:
        return CONTRACT_GATES
    survives = tuple(g for g in CONTRACT_GATES if not is_reference_dependent(g))
    return NATIVE_SUBSTITUTE + survives


# THE GATE SET, BY PROVENANCE.  DERIVED, not typed out.
REQUIRED_GATES = {p: _gate_set_for(p) for p in PROVENANCES}

# What each tier still lets a family be MISSING.  full-gate: nothing.  self-consistency:
# only III.  skeleton: anything.  A tier is then "the strongest one whose allowance covers
# what is missing", which is earned_tier() below.
TIER_MAY_MISS = {
    FULL_GATE: (),
    SELF_CONSISTENCY: (GATE_III,),
    SKELETON: None,                     # None = no requirement at all
}

TIER_MEANING = {
    FULL_GATE: (
        "Passed every gate its provenance requires: I + S-a + S-b + III for a PORTED family, "
        "I + S-b + III for a NATIVE one.  Both outward promises are backed, and the "
        "mathematics is checked at the first update.  Only this tier may appear in an "
        "outward-facing claim about the family as a whole."),
    SELF_CONSISTENCY: (
        "Passed I and S (S-a as well if it is ported); III, statistical consistency with "
        "running alone, is not yet passed.  Promise (1) is backed for this family; promise "
        "(2) is not yet, and must not be said of it."),
    SKELETON: (
        "I or S not yet passed.  Mechanism-level checks only, and nothing outward is "
        "claimed: no score, no throughput, no reproduction of any published result."),
}

# Where each recorded gate was MEASURED.  A gate measured only on CPU is written so, next to
# the tier, until a GPU measurement window has run it; audit() lists what GPU still owes.
CPU, GPU = "cpu", "gpu"

# ======================================================================================
# BEFORE 2026-10-05 -- the definitions this file carried from 2026-08-12 until the gates
# above replaced them.  Kept as the record, verbatim in substance; nothing below is read by
# required_gates(), claimable() or audit().
#
# THE 2026-08-12 RULING, as it was written: the contract's acceptance was "the three gates"
# (CONTRACT.md section 1): (i) a deterministic same-seed single-lane comparison against an
# independent REFERENCE implementation, ULP level, (ii) TWIN zero-crosstalk, (iii) a paired
# DISTRIBUTION gate against that same reference.  Gates (i) and (iii) are both defined by
# reference to an implementation somebody else wrote, so for a natively-written family they
# were UNDEFINED, and the class was replaced by (a) LITERATURE-ANCHORED CONVERGENCE (the
# family reaches the performance interval published in the literature on a standard
# environment, interval and source named) and (b) COMPONENT ANALYTIC SELF-PROOF (each
# load-bearing component pinned by a theorem about it, one test per property, each shown able
# to fail).  (a) alone was refused as tier inflation; the strength came from (b).
#
# WHY IT WAS REPLACED.  Gate (i) promised what the engine does not deliver on any family: sac
# never met it (A~B above 1e-6 from 64 updates, measured 2026-10-05), and the 1-ULP reading
# it was believed to have was tac_kappa's.  The component tests (b) remain in the tree as
# evidence about ppo's mathematics; they are no longer a gate.
GATE_ALIGN = "align"          # (i)   deterministic same-seed vs reference, ULP level
GATE_TWIN = "twin"            # (ii)  TWIN zero crosstalk -- now part of GATE_I
GATE_DIST_REF = "dist-ref"    # (iii) paired distribution criterion vs reference -- now III
GATE_ANCHOR = "anchor"        # (a)   literature-anchored convergence, interval + source named
GATE_COMPONENT = "component"  # (b)   per-component analytic self-proof, one test per theorem

MEANING_BEFORE_2026_10_05 = dict(
    gates={
        GATE_ALIGN: "Same seed, single lane, short horizon, ULP-level identical to the "
                    "reference.",
        GATE_TWIN: "TWIN lanes exact, neighbour-hyperparameter isolation exact.",
        GATE_DIST_REF: "Paired distributional criterion against the reference "
                       "(STAT_PROTOCOL 4.5).",
        GATE_ANCHOR: "Reaches the performance interval PUBLISHED in the literature on a "
                     "standard environment, interval and citation in the evidence.",
        GATE_COMPONENT: "Every load-bearing component carries a property that is a THEOREM "
                        "about it, one unit test each, each shown able to FAIL.",
    },
    required={PORTED: (GATE_ALIGN, GATE_TWIN, GATE_DIST_REF),
              NATIVE: (GATE_ANCHOR, GATE_COMPONENT, GATE_TWIN)},
    tiers={
        FULL_GATE: "Passed the gate set required for its provenance: (align, twin, dist-ref) "
                   "for PORTED, (anchor, component, twin) for NATIVE.",
        SELF_CONSISTENCY: "Bit-level self-consistency measured and green (same-seed exact, "
                          "TWIN exact, neighbour-hyperparameter isolation exact, "
                          "vmap-vs-single within 1 ULP), plus a convergence smoke; the "
                          "production gate not passed.",
        SKELETON: "Declared skeleton: mechanism-level checks only.",
    },
)


class Family(NamedTuple):
    """One shipped family.  `module` is the package-relative module whose own register()
    is the sanctioned entry point (registry.py's rule: a caller either calls
    load_builtins(), or imports an adapter module and calls its own register()).

    `provenance` and `gates_met` carry NO DEFAULTS on purpose.  Adding a family without
    declaring where it came from and which gates it has actually passed is then a
    TypeError at import, not a silent entry that inherits a flattering default -- the same
    'unclassified is a hard failure' shape the publish disposition table uses."""
    tier: str
    module: str
    provenance: str
    gates_met: tuple
    note: str


# ======================================================================================
# THE MANIFEST.  Adding a line here ships a family; changing its tier changes what may be
# said about it in public.  Both are reviewable one-line diffs, which is the whole point.
SHIPPED_FAMILIES: Dict[str, Family] = {
    "sac": Family(
        tier=FULL_GATE,
        module=".algos",
        provenance=PORTED,
        gates_met=(GATE_I, GATE_S_A, GATE_S_B, GATE_III),
        note="The standard off-policy family and the product's subject.  Its mathematics is "
             "in the library (algos_sac.py): the SAC path of the private bench_algos "
             "reference, moved in with its operation order unchanged and bit-identical to it "
             "(evidence: 04_records/2026-10-05_sac_moved_into_library/), so a public install "
             "constructs it.  PORTED: the reference is the project's own bench_algos driven by "
             "its single-run loop train_fc2, both older than this library and private "
             "(REFERENCE_IMPL).  PRECISION: since work order BD1 (2026-10-10) an unset "
             "compute_dtype compiles the bfloat16 mode (algos_sac.DEFAULT_COMPUTE_DTYPE); "
             "compute_dtype 'float32' set explicitly compiles the program sac had before, which "
             "is the reference's.  GATES, 2026-10-05 definition, CPU unless said.  I: TWIN 0.0, "
             "NEIGHBOUR 0.0 (tests/test_sac_lane_isolation.py, run on the default program, so "
             "on the bfloat16 mode since BD1).  S-a, compared in float32 set explicitly: first "
             "update against the reference with the same input 0.0 "
             "(tests/test_sac_bit_identity.py); engine at L=1 against the reference's own "
             "single-run loop, first update, 1.490e-08 (the tier-1 driver at n_envs=4, measured "
             "before BD1 on the float32 program).  S-b, in float32 set explicitly: "
             "explore_scale traced against the same value as a constant, first update, "
             "1.79e-07 at 1.3 and 0.0 at 1.0.  III, float32 program: the paired distribution "
             "gate against the reference's single runs, 2026-08-04, GPU, h1-walk, n=3 "
             "(CONTRACT.md section 6).  III, bfloat16 mode (the default since BD1): bfloat16 "
             "against float32, GPU, |mean difference| in units of float32's seed-to-seed "
             "standard deviation, threshold 1.0: brax ant 16 seed pairs 0.31 (work order B1); "
             "h1-walk 48 pairs 0.0301 and halfcheetah 16 pairs 0.0895, both PASS (work order "
             "B2); each scored by evaluating the trained actor in float32, as the command line's "
             "evaluation does.  Recorded, not judged: A~B over a long horizon is 1 ULP at 16 "
             "and 32 updates, above 1e-6 from 64 and 6.211e-03 at 128 (float32 program).  Until "
             "2026-10-05 this note said the tier 'was earned on that same program'; under the "
             "old gate (i) it was not, because sac never met that gate's A~B bound (the 1-ULP "
             "table it was believed to have was tac_kappa's)."),
    "ppo": Family(
        tier=SELF_CONSISTENCY,
        module=".algos_ppo",
        provenance=NATIVE,
        gates_met=(GATE_I, GATE_S_B),
        note="Native, pure jax, no private dependency and no flax/optax.  The first family a "
             "public install could construct.  Since work order P (2026-10-05) it declares the "
             "update cadence A12 (one update per fresh rollout, n_epochs passes; engine.run "
             "reads it) and bootstraps every row from its stored successor, so a time-limit "
             "row no longer takes the next episode's first value; its numbers changed then.  "
             "GATES, 2026-10-05 definition, CPU, read through engine.run after work order P.  "
             "I: TWIN 0.0, NEIGHBOUR 0.0, whole "
             "lane states after updates 1 to 3.  S-b: clip_coef and ent_coef traced against the "
             "same values as constants, end of iteration F+1, 0.0 at (0.2, 0.0), (0.2, 0.01) "
             "and (0.3, 0.02); recorded, not judged: 1.86e-09 and 3.73e-09 after updates 2 and "
             "3 at (0.2, 0.0).  The adapter-level readings (tests/test_ppo_bitlevel.py) are "
             "unchanged: I 0.0 / 0.0, S-b at most 1.86e-09.  III NOT measured: no statistical "
             "comparison with the engine at L=1 has been run, so promise (2) is not made for "
             "ppo, and that is the whole distance to FULL_GATE.  Kept as evidence about its "
             "mathematics, no longer a gate: the component tests of 2026-08-12 (GAE's "
             "closed-form limits and exact truncation at done, the clip surrogate's pessimism "
             "bound and its identity inside the trust region, advantage normalisation's affine "
             "invariance), each with a falsifier (tests/test_ppo_component_gate.py)."),
    "td3": Family(
        tier=SELF_CONSISTENCY,
        module=".algos_td3",
        provenance=NATIVE,
        gates_met=(GATE_I, GATE_S_B),
        note="Native.  GATES, 2026-10-05 definition, CPU.  I: TWIN 0.0, NEIGHBOUR 0.0 "
             "(tests/test_td3_dqn_bitlevel.py).  S-b: policy_noise and explore_noise traced "
             "against the same values as constants, first update, 0.0.  III NOT measured, so "
             "promise (2) is not made for td3.  Kept as evidence, not a gate: the two-layer "
             "convergence check of 2026-08-12 (tests/test_td3_convergence_gate.py): three "
             "mechanism identities each with a fault injection (the target tracks by exactly "
             "(1-tau); Q stays inside the reward band on a bandit; the actor takes gradient only "
             "on its own beat) and a median-of-5 at budget 3000 of -0.006342 against a derived "
             "threshold of -0.666667, with k=5 and the budget set by a pre-registered n=20 "
             "calibration.  It is an ANALYTIC floor, not a published-benchmark result.  "
             "policy_delay is a lax.cond, not a python branch.  The H6 wave's fix stands: the "
             "delayed actor's Adam bias correction rides the actor's own clock (pinned by "
             "tests/test_td3_dqn_bitlevel.py).  The fuller history of this entry before "
             "2026-10-05 is in version control."),
    "dqn": Family(
        tier=SELF_CONSISTENCY,
        module=".algos_dqn",
        provenance=NATIVE,
        gates_met=(GATE_I, GATE_S_B),
        note="Native, discrete actions via an index encoding the contract's box Spec cannot "
             "express (CONTRACT.md A7, an open item declared rather than hidden).  GATES, "
             "2026-10-05 definition, CPU.  I: TWIN 0.0, NEIGHBOUR 0.0, checked on WHOLE LANES "
             "because this family's update() reads no traced hp at all -- epsilon lives in "
             "act(), so an update-only isolation test would pass vacuously "
             "(tests/test_td3_dqn_bitlevel.py).  S-b: epsilon traced against the same value as "
             "a constant, first update, 0.0.  III NOT measured, so promise (2) is not made for "
             "dqn.  Kept as evidence, not a gate: analytic-bandit smoke 0.287 -> 0.955 against "
             "0.250 chance."),
    "ppo_cat": Family(
        tier=SELF_CONSISTENCY,
        module=".algos_ppo_cat",
        provenance=PORTED,
        gates_met=(GATE_I, GATE_S_A, GATE_S_B),
        note="Added 2026-10-05 (work order K2).  PPO with a categorical policy for discrete "
             "actions, ported from purejaxrl's ppo_minigrid.py (commit 31756b1): the same "
             "network layout, distribution expressions, advantage and loss expressions, optax "
             "chain and epoch key chain.  PORTED: the reference is public (REFERENCE_IMPL).  "
             "GATES, 2026-10-05 definition.  I: TWIN 0.0, NEIGHBOUR 0.0 on CPU and on an RTX "
             "4090 (tests/test_session.py TestTwinNeighbour and TestRngIndependent, "
             "tests/test_ppo_cat.py TestBitLevel).  S-a, CPU: one update against purejaxrl's "
             "own update with the same input 0.0; ppo_cat's whole update(), which also "
             "recomputes the behaviour statistics, 7.1e-08 (tests/test_ppo_cat.py "
             "TestAlignPurejaxrl, run where purejaxrl is installed).  S-a, GPU (RTX 4090), at "
             "matmul precision 'highest', where gate S is compared on a GPU (CONTRACT.md "
             "section 9.0): the update, the recomputed statistics and the whole update() all "
             "0.0.  At the default float32 matmul precision (not full FP32 on the RTX 4090) "
             "the update itself is still 0.0, but the recomputed statistics differ from "
             "purejaxrl's by up to 5.1e-04 (whole update() 1.4e-04), because two DIFFERENT "
             "programs may be given different kernels for the same product, whatever their "
             "mathematics; a comparison inside one program (gate I) is not affected.  S-b: "
             "ent_coef and clip_coef traced against the same values as constants, first "
             "update: 0.0 on CPU, and 0.0 on the RTX 4090 at matmul precision 'highest' "
             "(tests/test_session.py TestTracedHp).  III NOT measured, so promise (2) "
             "is not made for ppo_cat."),
}

# Where each recorded gate was measured (2026-10-05).  Every gate in a family's gates_met
# must appear here; audit() reports the GPU gaps next to the tier.
MEASURED_ON = {
    # sac (work order BD1): S-a and S-b are read in float32 set explicitly, gate I on the
    # default program; III's GPU entry holds for both programs, the float32 one (2026-08-04)
    # and the bfloat16 default (work orders B1 and B2).  See sac's note.
    "sac": {GATE_I: (CPU,), GATE_S_A: (CPU,), GATE_S_B: (CPU,), GATE_III: (GPU,)},
    "ppo": {GATE_I: (CPU,), GATE_S_B: (CPU,)},
    "td3": {GATE_I: (CPU,), GATE_S_B: (CPU,)},
    "dqn": {GATE_I: (CPU,), GATE_S_B: (CPU,)},
    # On a GPU, gate S (S-a and S-b) is compared at matmul precision 'highest' (CONTRACT.md
    # section 9.0); a GPU entry below for S-a or S-b is a reading taken at that precision.
    "ppo_cat": {GATE_I: (CPU, GPU), GATE_S_A: (CPU, GPU), GATE_S_B: (CPU, GPU)},
}


# ======================================================================================
def required_gates(name: str) -> tuple:
    """The gate set this family must pass to reach FULL_GATE, decided by its PROVENANCE.

    This is the function the 2026-08-12 ruling exists to make possible: before it, "what
    would it take to promote ppo?" had no answer, because gate (i) named a reference that
    does not exist.  Now it is a lookup."""
    return REQUIRED_GATES[SHIPPED_FAMILIES[name].provenance]


def missing_gates(name: str) -> tuple:
    """Exactly what stands between this family and FULL_GATE.  Empty = nothing does.

    Kept separate from the tier so that "how far is it" is answerable WITHOUT anyone
    having to re-derive the gate set from prose."""
    met = set(SHIPPED_FAMILIES[name].gates_met)
    return tuple(g for g in required_gates(name) if g not in met)


def earned_tier(name: str) -> str:
    """The strongest tier the RECORDED gates support (2026-10-05 tiers): the first tier, in
    order full-gate, self-consistency, skeleton, whose allowance covers what is missing."""
    missing = set(missing_gates(name))
    for tier in TIERS:
        allow = TIER_MAY_MISS[tier]
        if allow is None or missing <= set(allow):
            return tier
    return SKELETON


def promises_backed(name: str) -> List[str]:
    """Which of the two outward promises this family's recorded gates back."""
    met = set(SHIPPED_FAMILIES[name].gates_met)
    return [p for p, g in PROMISES.items() if g in met]


def gpu_unmeasured(name: str) -> List[str]:
    """Recorded gates that have NOT been measured on a GPU yet (written next to the tier)."""
    on = MEASURED_ON.get(name, {})
    return [g for g in SHIPPED_FAMILIES[name].gates_met if GPU not in on.get(g, ())]


def manifest_problems() -> List[str]:
    """Every way the manifest can contradict itself.  Empty on a well-formed manifest.

    A label stronger than the recorded gates; a recorded gate that is not in the current
    vocabulary (a pre-2026-10-05 gate id, say); a recorded gate with no statement of where it
    was measured; a PORTED family with no named reference."""
    order = {t: i for i, t in enumerate(TIERS)}
    out = []
    for n, f in sorted(SHIPPED_FAMILIES.items()):
        unknown = [g for g in f.gates_met if g not in CONTRACT_GATES]
        if unknown:
            out.append("%s records gates %r that are not in the current gate set %r"
                       % (n, unknown, CONTRACT_GATES))
            continue
        if order[f.tier] < order[earned_tier(n)]:
            out.append("%s is labelled %s but its recorded gates only support %s (missing %r)"
                       % (n, f.tier, earned_tier(n), missing_gates(n)))
        unplaced = [g for g in f.gates_met if not MEASURED_ON.get(n, {}).get(g)]
        if unplaced:
            out.append("%s records %r without saying where they were measured" % (n, unplaced))
        if f.provenance == PORTED and not isinstance(
                REFERENCE_IMPL.get(n, {}).get("public"), bool):
            out.append("%s is PORTED but REFERENCE_IMPL does not name its reference and "
                       "whether it is public" % n)
    return out


def claimable() -> List[str]:
    """The families an outward-facing document may cite AS A WHOLE (full-gate: both promises
    backed and the mathematics checked).  README, PRIORART, any arena protocol and any
    abstract ask THIS, and never the registry: a family being importable is a packaging
    fact, and citing it as evidence is how a skeleton becomes a claim.  For a single promise
    about a family below full-gate, ask promises_backed().

    RAISES if the manifest contradicts itself (manifest_problems()), most importantly if a
    family is labelled above what its recorded gates support.  Deliberately loud, and
    deliberately HERE: this is the exact moment someone is about to make a public claim, so
    it is the one place where an unbacked label must not be allowed to pass quietly.  It
    cannot misfire on a well-formed manifest -- every operand is static data in this file --
    so a raise here means the manifest contradicts itself and the right response is to fix
    the manifest, never to soften this check."""
    problems = manifest_problems()
    if problems:
        raise ValueError(
            "manifest contradicts itself: %s.  Fix the tier or record the gate; do not relax "
            "this check." % "; ".join(problems))
    return sorted(n for n, f in SHIPPED_FAMILIES.items() if f.tier == FULL_GATE)


def _register_each(names, overwrite: bool):
    """Register the named families through each module's own register().  Shared by the two
    public entry points below so there is ONE registration body, not two that drift.

    A family whose dependency is absent is REPORTED, never raised -- the idiom envs.py has
    used since the beginning, and the one the big rock was landed to give algos.py."""
    problems: Dict[str, str] = {}
    registered: List[str] = []
    for name in names:
        fam = SHIPPED_FAMILIES[name]
        try:
            mod = __import__(fam.module.lstrip("."), globals(), locals(), ["register"], 1)
            reported = mod.register(overwrite=overwrite) or {}
            # algos.register() probes SAC's dependencies and reports per family; a native
            # module has nothing to probe and reports nothing.
            if name in reported:
                problems[name] = reported[name]
            else:
                registered.append(name)
            problems.update({k: v for k, v in reported.items() if k != name})
        except Exception as e:                     # ImportError on a public box, and any
            problems[name] = repr(e)[:200]         # adapter that fails to import at all
    return sorted(registered), problems


def native_families() -> List[str]:
    """The NATIVE families.  Provenance decides which gates a family owes (required_gates());
    since 2026-10-05 (work order M2) it no longer decides how a family is registered, see
    publicly_constructible() and register_package()."""
    return sorted(n for n, f in SHIPPED_FAMILIES.items() if f.provenance == NATIVE)


# The module whose own register() the packaged load_builtins() calls before it asks this
# manifest for the rest (algos.py: sac).
ENGINE_ALGOS_MODULE = ".algos"


def publicly_constructible() -> List[str]:
    """The families a PUBLIC install can construct: every shipped family except those in
    NEEDS_PRIVATE_TREE.  One definition for two readers: the release check V10 and the
    packaged load_builtins(), which must register exactly this set (driver's ruling,
    2026-10-05, work order M2)."""
    return sorted(set(SHIPPED_FAMILIES) - set(NEEDS_PRIVATE_TREE))


def package_families() -> List[str]:
    """The publicly constructible families that algos.py's own register() does not take:
    every one whose module is not ENGINE_ALGOS_MODULE.  With algos.py's families these make
    up publicly_constructible() exactly, and the two parts cannot overlap, because a family
    has one module."""
    return [n for n in publicly_constructible()
            if SHIPPED_FAMILIES[n].module != ENGINE_ALGOS_MODULE]


def register_package(overwrite: bool = False) -> Dict[str, str]:
    """Register package_families() and return {name: reason} for any that are unavailable.

    THIS IS THE FUNCTION THE PACKAGED `load_builtins()` CALLS, right after algos.py's own
    register() (see the module docstring, and the DERIVED rule in this package's engine-sync
    tool).  It is deliberately narrower than register_shipped(): load_builtins() has already
    registered algos.py's families, and the split by module is what makes "already
    registered" impossible to collide with rather than something this function has to check
    for and skip.  Until 2026-10-05 (work order M2) this was register_native(), which took the
    NATIVE families: a split by provenance that left ppo_cat out.

    Returns the bare problems dict, not the fuller shape, because its caller is merging into
    an `unavailable` map that already exists."""
    _, problems = _register_each(package_families(), overwrite)
    return problems


def register_shipped(overwrite: bool = False) -> Dict[str, object]:
    """Register EVERY family the manifest declares, through each module's own register().

    Returns {"algos": [...registered...], "unavailable": {name: reason}} in the same shape
    load_builtins() uses, because the two are answering the same question about different
    trees and a caller should not have to remember which shape it got.

    Still the entry point `python -m vmaxrl` uses, and still meaningful now that
    load_builtins() covers the same ground: this one states the PACKAGE's whole roster in one
    call without depending on the engine's, which is what the CLI wants before it looks at
    --algo."""
    registered, problems = _register_each(sorted(SHIPPED_FAMILIES), overwrite)
    return {"algos": registered, "unavailable": problems}


def audit() -> Dict[str, object]:
    """Mechanical self-description, for a gate or a report that wants the whole picture in
    one call rather than reaching into the dict and re-deriving the tier split."""
    by_tier: Dict[str, List[str]] = {t: [] for t in TIERS}
    for name, fam in SHIPPED_FAMILIES.items():
        by_tier[fam.tier].append(name)
    return {"families": sorted(SHIPPED_FAMILIES),
            "by_tier": {t: sorted(v) for t, v in by_tier.items()},
            "by_provenance": {p: sorted(n for n, f in SHIPPED_FAMILIES.items()
                                        if f.provenance == p) for p in PROVENANCES},
            # What each family still owes before it could be claimed, so a reader gets the
            # DISTANCE and not just the label.  An empty list next to a non-FULL_GATE tier
            # means the gates are in but the tier has not been signed -- a real state, and
            # one worth being able to see.
            "missing_gates": {n: list(missing_gates(n)) for n in sorted(SHIPPED_FAMILIES)},
            "earned_tier": {n: earned_tier(n) for n in sorted(SHIPPED_FAMILIES)},
            "promises_backed": {n: promises_backed(n) for n in sorted(SHIPPED_FAMILIES)},
            "measured_on": {n: {g: list(v) for g, v in MEASURED_ON.get(n, {}).items()}
                            for n in sorted(SHIPPED_FAMILIES)},
            "gpu_unmeasured": {n: gpu_unmeasured(n) for n in sorted(SHIPPED_FAMILIES)},
            "reference": {n: dict(REFERENCE_IMPL[n]) for n in sorted(REFERENCE_IMPL)},
            "claimable": claimable()}
