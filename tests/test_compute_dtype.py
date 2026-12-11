"""The static hp `compute_dtype` (work order B1, 2026-10-06): a bfloat16 mode for the matrix
products of every family whose networks are MLPs (sac, ppo, td3, dqn, ppo_cat).  Opt-in for
ppo, td3, dqn and ppo_cat; sac's DEFAULT since work order BD1 (2026-10-10, Captain's decision
of 10-07), where "float32" set explicitly gives the program sac ran before.

Each family is driven the same way: L lanes, vmapped in one jit, of act -> an analytic
environment step -> pool_insert -> update (one update per step for the off-policy families on
a prefilled pool, one per full rollout for the on-policy ones).  No timing anywhere.

  DEFAULT    ppo, td3, dqn, ppo_cat: hp unset, and hp "float32", lower to the SAME lane
             program as main (recorded from main bc0492b after B1 was merged with it; first
             recorded from d8bfbf3).  sac (work order BD1): hp "float32" lowers to the program
             recorded for sac before BD1 (key "sac|float32", the old "sac" entry moved there
             unchanged); hp unset lowers to the program of hp "bfloat16", character for
             character, and its hash is the new "sac" entry.  sha256 of Lowered.as_text()
             reduced by test_existing_programs_unchanged's canonical(), recorded in
             tests/data/compute_dtype_default_programs_sha256.json per backend and jax
             version; a pair with no record is skipped, not passed.
  GATE I     in the bfloat16 mode: TWIN (two lanes, same seed and hyperparameters), NEIGHBOUR
             (lane 1 kept, every other lane gets a different seed and a different traced
             value) and a same-configuration rerun are bit identical, threshold exactly 0.
             Each has a control that can see a difference.
  PRECISION  one update from the same state on the same pool, bfloat16 against float32: per
             parameter group (a network, its target copy, a temperature), max|a-b| over the
             group / max|b| over the group must be <= 1e-2 (work order B1 item 4: of the order
             of bfloat16's precision) and > 0 (the mode reaches the computation); the worst
             single leaf is printed, not judged (see test_one_update_parameters).  The
             networks' outputs and parameter gradients are compared per leaf and printed for
             the record, not judged.  Off CPU both sides run at matmul precision "highest"
             (worker rule 36b), which leaves bfloat16 operands bfloat16.
  BACKWARD   the bfloat16 product's custom backward pass against float64 arithmetic on the
             same bfloat16-rounded operands: forward, d/dx and d/dw (summed over two leading
             axes) agree to float32 accumulation error (<= 1e-5 relative).
  PROGRAM    in the bfloat16 mode every dot_general of the lowered lane program (forward and
             backward) takes two bfloat16 operands and returns float32; in float32 (set
             explicitly) every one takes and returns float32; with the hp unset, sac's are the
             bfloat16 mode's and every other family's are float32's.
  HP         every MLP family declares compute_dtype STATIC and refuses a value it does not know;
             ppo_cat's convolutional torso (torso='cnn') refuses 'bfloat16' at build; sac's
             make_algo defaults to "bfloat16" (algos_sac.DEFAULT_COMPUTE_DTYPE).

Record (from a tree whose programs are the reference, with src/ on PYTHONPATH):
    python tests/test_compute_dtype.py --record OUTFILE
records every family with the hp unset, plus "sac|float32" (sac with hp "float32").
"""
import hashlib
import json
import os
import re
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "compute_dtype_default_programs_sha256.json")

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_FLAX = True
except ImportError:
    HAVE_FLAX = False

OBS, ACT, E, NA = 3, 2, 4, 4      # obs dim, continuous action dim, envs per lane, actions
PREFILL = 512                     # off-policy: transitions per lane before the first update
N_UPDATES = 2
DISCRETE = ("dqn", "ppo_cat")
SAC_F32 = "sac|float32"           # the record key of sac's explicit-float32 program (BD1)
FAMILIES = {
    "sac": dict(hp={}, axis="explore_scale", vals=(1.3, 0.6, 1.9), every=1,
                params=("actor_params", "critic_params", "target_critic_params", "aux_param")),
    "ppo": dict(hp=dict(n_envs=E, rollout_len=8, hidden=(16, 16), n_epochs=2, n_minibatches=2),
                axis="clip_coef", vals=(0.2, 0.1, 0.3), every=8,
                params=("actor", "log_std", "critic")),
    "td3": dict(hp=dict(buffer_size=1024, batch_size=64, hidden=(32, 32)),
                axis="policy_noise", vals=(0.2, 0.1, 0.3), every=1,
                params=("actor", "q1", "q2", "t_actor", "t_q1", "t_q2")),
    "dqn": dict(hp=dict(n_actions=NA, buffer_size=1024, batch_size=64, hidden=(32, 32)),
                axis="epsilon", vals=(0.1, 0.5, 0.9), every=1, params=("q", "t_q")),
    "ppo_cat": dict(hp=dict(n_envs=E, rollout_len=8, n_actions=NA, hidden=(16, 16),
                            n_epochs=1, n_minibatches=2),
                    axis="clip_coef", vals=(0.2, 0.1, 0.3), every=8, params=("params",)),
}


def families():
    return [f for f in FAMILIES if f != "sac" or HAVE_FLAX]


def _cls(family):
    if family == "sac":
        from vmaxrl.algos import SACAdapter
        return SACAdapter
    if family == "ppo":
        from vmaxrl.algos_ppo import PPOAdapter
        return PPOAdapter
    if family == "td3":
        from vmaxrl.algos_td3 import TD3Adapter
        return TD3Adapter
    if family == "dqn":
        from vmaxrl.algos_dqn import DQNAdapter
        return DQNAdapter
    from vmaxrl.algos_ppo_cat import PPOCatAdapter
    return PPOCatAdapter


def build(family, compute_dtype=None):
    """compute_dtype None: the hp is not set at all (the default)."""
    from vmaxrl.api import Spec
    hp = dict(FAMILIES[family]["hp"])
    if family == "sac":
        hp["_axes"] = ("explore_scale",)
    if compute_dtype is not None:
        hp["compute_dtype"] = compute_dtype
    os_ = Spec((OBS,))
    as_ = Spec((1,), "int32", 0, NA - 1) if family in DISCRETE else Spec((ACT,))
    a = _cls(family)()
    a.build(os_, as_, hp)
    return a, os_, as_, hp


def env_step(obs, act, discrete):
    if discrete:
        a = jax.nn.one_hot(act, NA, dtype=jnp.float32)[..., :OBS]
    else:
        a = jnp.zeros(obs.shape).at[..., :ACT].set(act)
    nxt = jnp.tanh(0.9 * obs + 0.1 * a)
    return nxt, -jnp.sum(nxt * nxt, axis=-1)


def setup(family, a, os_, as_, hp, seeds):
    """Lane-stacked state, pool (prefilled for the off-policy families), first observations
    and keys, all determined by the seeds."""
    disc = family in DISCRETE
    states = [a.init(jax.random.PRNGKey(s), os_, as_, hp) for s in seeds]
    state = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    pool = a.make_pool(os_, as_, hp, len(seeds))
    keys = jnp.stack([jax.random.PRNGKey(10_000 + s) for s in seeds])
    if FAMILIES[family]["every"] == 1:
        def prefill(p, k):
            k1, k2, k3 = jax.random.split(k, 3)
            o = jax.random.uniform(k1, (PREFILL, OBS), jnp.float32, -1.0, 1.0)
            if disc:
                act = jax.random.randint(k2, (PREFILL,), 0, NA, jnp.int32)
            else:
                act = jax.random.uniform(k2, (PREFILL, ACT), jnp.float32, -1.0, 1.0)
            nxt, rew = env_step(o, act, disc)
            return a.pool_insert(p, o, act, rew, nxt, jnp.zeros((PREFILL,), jnp.float32)), k3
        pool, keys = jax.vmap(prefill)(pool, keys)
    obs0 = jax.vmap(lambda k: jax.random.uniform(k, (E, OBS), jnp.float32, -1.0, 1.0))(keys)
    return state, pool, obs0, keys


def collect(family, a, st, p, obs, key, hpt, length):
    """`length` iterations of act -> env step -> pool_insert, one lane (no update)."""
    disc = family in DISCRETE
    from vmaxrl.api import MODE_EXPLORE

    def step(carry, _):
        p, obs, key = carry
        key, k = jax.random.split(key)
        act = a.act(st, obs, k, MODE_EXPLORE, hpt)
        nxt, rew = env_step(obs, act, disc)
        p = a.pool_insert(p, obs, act, rew, nxt, jnp.zeros((E,), jnp.float32))
        return (p, nxt, key), act

    (p, obs, key), acts = jax.lax.scan(step, (p, obs, key), None, length=length)
    return p, obs, key, acts


def lane_program(family, a, n_updates=N_UPDATES):
    f = FAMILIES[family]

    def lane_run(st, p, obs, key, tv):
        hpt = {f["axis"]: tv}

        def outer(carry, _):
            st, p, obs, key = carry
            p, obs, key, acts = collect(family, a, st, p, obs, key, hpt, f["every"])
            st, info = a.update(st, p, hpt)
            return (st, p, obs, key), (acts, info)

        (st, p, obs, key), (acts, infos) = jax.lax.scan(outer, (st, p, obs, key), None,
                                                        length=n_updates)
        return st, acts, infos

    return jax.jit(jax.vmap(lane_run))


def lane_inputs(family, a, os_, as_, hp, seeds, vals):
    state, pool, obs0, keys = setup(family, a, os_, as_, hp, seeds)
    return state, pool, obs0, keys, jnp.asarray(vals, jnp.float32)


def run(family, seeds, vals, compute_dtype=None):
    a, os_, as_, hp = build(family, compute_dtype)
    return lane_program(family, a)(*lane_inputs(family, a, os_, as_, hp, seeds, vals))


def lowered_text(family, compute_dtype=None):
    a, os_, as_, hp = build(family, compute_dtype)
    f = FAMILIES[family]
    args = lane_inputs(family, a, os_, as_, hp, [7, 9], f["vals"][:2])
    return lane_program(family, a).lower(*args).as_text()


def program_hash(family, compute_dtype=None):
    from test_existing_programs_unchanged import canonical
    return hashlib.sha256(canonical(lowered_text(family, compute_dtype)).encode()).hexdigest()


def record_key():
    return "%s|jax-%s" % (jax.default_backend(), jax.__version__)


def maxdiff(a, b):
    """Worst absolute difference over two pytrees; integer leaves compared as integers."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb), "pytree structure differs: %d vs %d leaves" % (len(la), len(lb))
    worst = 0.0
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
        if x.size == 0:
            continue
        if x.dtype.kind in "biu":
            d = np.max(np.abs(x.astype(np.int64) - y.astype(np.int64)))
        else:
            d = np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))
        worst = max(worst, float(d))
    return worst


def reldiff(a, b):
    """(worst leaf's max|a-b| / max|b|, that leaf's path); a leaf whose max|b| is 0 counts
    its absolute difference."""
    worst, where = 0.0, None
    for (path, x), y in zip(jax.tree_util.tree_leaves_with_path(a), jax.tree.leaves(b)):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if x.size == 0:
            continue
        scale, d = float(np.max(np.abs(y))), float(np.max(np.abs(x - y)))
        r = d / scale if scale > 0 else d
        if r > worst or where is None:
            worst, where = max(worst, r), jax.tree_util.keystr(path)
    return worst, where


def reldiff_group(a, b):
    """max|a-b| over every leaf of the tree / max|b| over every leaf of the tree: the
    difference relative to the scale of the network as a whole."""
    la = [np.asarray(x, np.float64).ravel() for x in jax.tree.leaves(a)]
    lb = [np.asarray(y, np.float64).ravel() for y in jax.tree.leaves(b)]
    d = max(float(np.max(np.abs(x - y))) for x, y in zip(la, lb) if x.size)
    s = max(float(np.max(np.abs(y))) for y in lb if y.size)
    return d / s if s > 0 else d


def lane(tree, k):
    return jax.tree.map(lambda x: x[k], tree)


_DOT = re.compile(r"stablehlo\.dot_general[^\n]*?:\s*\((tensor<[^>]*>),\s*(tensor<[^>]*>)\)"
                  r"\s*->\s*(tensor<[^>]*>)")


def dot_types(text):
    """[(lhs element type, rhs element type, result element type)] of every dot_general."""
    et = lambda t: t[len("tensor<"):-1].split("x")[-1]
    return [(et(a), et(b), et(c)) for a, b, c in _DOT.findall(text)]


# ======================================================================================
class TestHyperparameter(unittest.TestCase):

    def test_values(self):
        from vmaxrl.algos_ppo import COMPUTE_DTYPES, compute_dtype_of
        self.assertEqual(COMPUTE_DTYPES, ("float32", "bfloat16"))
        self.assertIsNone(compute_dtype_of(None))
        self.assertIsNone(compute_dtype_of("float32"))
        self.assertEqual(compute_dtype_of("bfloat16"), jnp.bfloat16)
        for bad in ("float16", "bf16", "fp32", 16):
            with self.assertRaises(ValueError):
                compute_dtype_of(bad)

    def test_sac_default_is_bfloat16(self):
        """Work order BD1: sac's make_algo defaults to "bfloat16"; every other family's default
        stays float32 (checked by the program tests below)."""
        if not HAVE_FLAX:
            self.skipTest("flax/optax not installed (SAC's declared dependencies)")
        import inspect
        from vmaxrl import algos_sac
        self.assertEqual(algos_sac.DEFAULT_COMPUTE_DTYPE, "bfloat16")
        self.assertEqual(
            inspect.signature(algos_sac.make_algo).parameters["compute_dtype"].default,
            "bfloat16")

    def test_every_mlp_family_declares_it_static_and_refuses_unknown_values(self):
        from vmaxrl.api import STATIC
        for fam in families():
            a, _, _, _ = build(fam)
            self.assertEqual(a.hp_schema().get("compute_dtype"), STATIC, fam)
            with self.assertRaises(ValueError, msg=fam):
                build(fam, "float16")

    def test_ppo_cat_convolutional_torso_refuses_bfloat16(self):
        """Controller's ruling (2026-10-06 17:21): the convolutional torso has no bfloat16 path
        yet, so torso='cnn' with compute_dtype 'bfloat16' must fail at build, before any run,
        instead of silently running in float32.  Control: the same settings build without the
        hp and with 'float32'."""
        from vmaxrl.algos_ppo_cat import PPOCatAdapter
        from vmaxrl.api import Spec
        hp = dict(n_envs=E, rollout_len=8, n_actions=NA, n_minibatches=2, torso="cnn",
                  image_shape=(3, 3, 3), onehot_obs=False)
        obs, act = Spec((31,)), Spec((1,), "int32", 0, NA - 1)
        for extra in ({}, {"compute_dtype": "float32"}):
            PPOCatAdapter().build(obs, act, dict(hp, **extra))
        with self.assertRaisesRegex(ValueError, "torso='cnn'"):
            PPOCatAdapter().build(obs, act, dict(hp, compute_dtype="bfloat16"))
        PPOCatAdapter().build(obs, act, dict(hp, torso="mlp", image_shape=None,
                                             compute_dtype="bfloat16"))


class TestDefaultProgramUnchanged(unittest.TestCase):

    def test_unset_and_float32_are_mains_program(self):
        """ppo, td3, dqn, ppo_cat: unset and "float32" are main's program.  sac (BD1): "float32"
        is the program sac ran before BD1 ("sac|float32"), unset is the recorded "sac"."""
        rec = json.load(open(DATA, encoding="utf-8")) if os.path.exists(DATA) else {}
        key = record_key()
        if key not in rec:
            self.skipTest("[PIN no-record] no recorded programs for %s" % key)
        checked = []
        for fam in families():
            if fam not in rec[key]:
                continue
            if fam == "sac":
                self.assertIn(SAC_F32, rec[key], "no %r record for %s" % (SAC_F32, key))
                pairs = ((None, rec[key]["sac"]), ("float32", rec[key][SAC_F32]))
            else:
                pairs = ((None, rec[key][fam]), ("float32", rec[key][fam]))
            for cd, want in pairs:
                got = program_hash(fam, cd)
                self.assertEqual(got, want,
                                 "%s compute_dtype=%r: lane program differs from the record"
                                 % (fam, cd))
            checked.append(fam)
        print("\n  [default programs %s] equal to the record for %s (unset and 'float32'; "
              "sac's 'float32' against %r)" % (key, checked, SAC_F32))
        self.assertEqual(sorted(checked), sorted(families()),
                         "families without a record: %s"
                         % sorted(set(families()) - set(checked)))

    def test_sac_unset_is_the_bfloat16_program(self):
        """Work order BD1: sac with the hp unset lowers to the same text, character for
        character, as sac with hp "bfloat16"; control: "float32" lowers to a different text."""
        if not HAVE_FLAX:
            self.skipTest("flax/optax not installed (SAC's declared dependencies)")
        unset, bf16 = lowered_text("sac"), lowered_text("sac", "bfloat16")
        f32 = lowered_text("sac", "float32")
        print("\n  [sac unset vs 'bfloat16'] identical text: %s (%d chars); 'float32' "
              "differs: %s" % (unset == bf16, len(unset), unset != f32))
        self.assertEqual(unset, bf16, "sac with compute_dtype unset is not the bfloat16 program")
        self.assertNotEqual(unset, f32, "sac unset equals float32: the default did not move")


class TestGateIBfloat16(unittest.TestCase):
    """Gate I (TWIN, NEIGHBOUR, same-configuration rerun) in the bfloat16 mode, exactly 0."""

    def test_twin(self):
        for fam in families():
            v = FAMILIES[fam]["vals"][0]
            st, acts, infos = run(fam, [7, 7], [v, v], "bfloat16")
            d = max(maxdiff(lane(st, 0), lane(st, 1)), maxdiff(lane(acts, 0), lane(acts, 1)),
                    maxdiff(lane(infos, 0), lane(infos, 1)))
            print("\n  TWIN bfloat16 %s: maxdiff=%r" % (fam, d))
            self.assertEqual(d, 0.0, "%s: TWIN lanes differ in the bfloat16 mode" % fam)
            ctrl = run(fam, [7, 9], [v, v], "bfloat16")[0]
            self.assertGreater(maxdiff(lane(ctrl, 0), lane(ctrl, 1)), 0.0,
                               "%s: seeds 7 and 9 gave identical lanes; TWIN is vacuous" % fam)

    def test_neighbour(self):
        for fam in families():
            v0, v1, v2 = FAMILIES[fam]["vals"]
            a = run(fam, [3, 7, 11], [v1, v0, v2], "bfloat16")
            b = run(fam, [5, 7, 13], [v2, v0, v1], "bfloat16")
            d = max(maxdiff(lane(x, 1), lane(y, 1)) for x, y in zip(a, b))
            ctrl = maxdiff(lane(a[0], 0), lane(b[0], 0))
            print("\n  NEIGHBOUR bfloat16 %s: lane-1 maxdiff=%r, lane-0 control maxdiff=%r"
                  % (fam, d, ctrl))
            self.assertGreater(ctrl, 0.0, "%s: the replaced neighbours did not change" % fam)
            self.assertEqual(d, 0.0, "%s: lane 1 moved when only its neighbours changed" % fam)

    def test_same_configuration_rerun(self):
        for fam in families():
            v = FAMILIES[fam]["vals"]
            x = run(fam, [7, 9], v[:2], "bfloat16")
            y = run(fam, [7, 9], v[:2], "bfloat16")
            d = maxdiff(x, y)
            print("\n  RERUN bfloat16 %s: maxdiff=%r" % (fam, d))
            self.assertEqual(d, 0.0, "%s: a rerun of the same configuration differs" % fam)


class TestPrecision(unittest.TestCase):
    """bfloat16 against float32 from the same state, on the same data."""

    TOL_PARAMS_ONE_UPDATE = 1e-2      # work order B1 item 4

    def _one_update(self, fam, compute_dtype):
        from _gpu_precision import highest_off_cpu
        f = FAMILIES[fam]
        with highest_off_cpu():
            a32, os_, as_, hp = build(fam, "float32")
            state, pool, obs0, keys = setup(fam, a32, os_, as_, hp, [0])
            st0, p0 = lane(state, 0), lane(pool, 0)
            hpt = {f["axis"]: jnp.float32(f["vals"][0])}
            if f["every"] > 1:   # on-policy: one full rollout collected by the float32 policy
                p0 = jax.jit(lambda s, p, o, k: collect(fam, a32, s, p, o, k, hpt,
                                                        f["every"])[0])(
                    st0, p0, obs0[0], keys[0])
            a, _, _, _ = build(fam, compute_dtype)
            new, _ = jax.jit(a.update)(st0, p0, hpt)
        return {k: getattr(new, k) for k in f["params"]}

    def test_one_update_parameters(self):
        """Judged per parameter group (a network, its target copy, a temperature):
        max|bf16 - f32| over the group / max|f32| over the group.  The per-leaf ratio is
        printed too but not judged: a leaf that starts at 0 (every bias, ppo's log_std) is
        +-lr after Adam's first step, which is lr * g / (|g| + eps) ~ lr * sign(g) element by
        element, so one gradient element of opposite sign gives that leaf a ratio of 2 however
        small the gradient was; that is a statement about the leaf's scale, not about
        bfloat16."""
        rows = []
        for fam in families():
            new16, new32 = self._one_update(fam, "bfloat16"), self._one_update(fam, "float32")
            groups = {k: reldiff_group(new16[k], new32[k]) for k in new32}
            g_worst = max(groups, key=groups.get)
            leaf, where = reldiff(new16, new32)
            rows.append((fam, groups[g_worst], g_worst))
            print("\n  ONE UPDATE bfloat16 vs float32 %s: parameters max rel diff by group %s; "
                  "worst group %s %.3e; worst single leaf %.3e (%s, recorded, not judged)"
                  % (fam, {k: "%.3e" % v for k, v in groups.items()}, g_worst,
                     groups[g_worst], leaf, where))
        for fam, r, where in rows:
            self.assertGreater(r, 0.0, "%s: bfloat16 changed nothing; the mode is not "
                                       "reaching the computation" % fam)
            self.assertLessEqual(r, self.TOL_PARAMS_ONE_UPDATE,
                                 "%s: one update moved the parameters %.3e (%s) relative to "
                                 "float32; a conversion point is probably misplaced"
                                 % (fam, r, where))

    def test_network_outputs_and_gradients_recorded(self):
        """Forward outputs and parameter gradients of each network form, bfloat16 against
        float32 on the same parameters and inputs: printed, not judged (beyond finite and
        nonzero)."""
        from _gpu_precision import highest_off_cpu
        from vmaxrl import algos_ppo, algos_ppo_cat
        bf = jnp.bfloat16
        x = jax.random.normal(jax.random.PRNGKey(1), (256, 35), jnp.float32)
        forms = {}
        p_mlp = algos_ppo._mlp_init(jax.random.PRNGKey(2), (35, 64, 64, 8))
        forms["algos_ppo._mlp (ppo, td3, dqn)"] = (
            lambda p, lp: algos_ppo._mlp(p, x, lp), p_mlp)
        p_cat = algos_ppo_cat.init_params(jax.random.PRNGKey(3), 35, 6, (64, 64))
        forms["algos_ppo_cat.policy_value (ppo_cat)"] = (
            lambda p, lp: algos_ppo_cat.policy_value(p, x, 2, lp), p_cat)
        if HAVE_FLAX:
            from vmaxrl.algos_sac import DoubleCritic, SACActor
            act = SACActor(8)
            p_act = act.init(jax.random.PRNGKey(4), x)
            forms["algos_sac.SACActor (sac)"] = (
                lambda p, lp: SACActor(8, compute_dtype=lp).apply(p, x), p_act)
            crit = DoubleCritic()
            p_crit = crit.init(jax.random.PRNGKey(5), x[:, :27], x[:, 27:])
            forms["algos_sac.DoubleCritic (sac)"] = (
                lambda p, lp: DoubleCritic(compute_dtype=lp).apply(p, x[:, :27], x[:, 27:]),
                p_crit)
        for name, (fn, p) in forms.items():
            loss = lambda p, lp: sum(jnp.sum(jnp.square(o)) for o in jax.tree.leaves(fn(p, lp)))
            with highest_off_cpu():
                out32, out16 = jax.jit(lambda p: fn(p, None))(p), jax.jit(lambda p: fn(p, bf))(p)
                g32 = jax.jit(jax.grad(lambda p: loss(p, None)))(p)
                g16 = jax.jit(jax.grad(lambda p: loss(p, bf)))(p)
            r_out, w_out = reldiff(out16, out32)
            r_g, w_g = reldiff(g16, g32)
            print("\n  FORWARD/GRADIENT bfloat16 vs float32 %s: outputs %.3e (%s), "
                  "gradients %.3e (%s)" % (name, r_out, w_out, r_g, w_g))
            for t in jax.tree.leaves(out16) + jax.tree.leaves(g16):
                self.assertEqual(t.dtype, jnp.float32, name)
                self.assertTrue(bool(jnp.all(jnp.isfinite(t))), name)
            self.assertGreater(r_out, 0.0, name)
            self.assertGreater(r_g, 0.0, name)


class TestLowpProduct(unittest.TestCase):

    TOL = 1e-5

    def test_forward_and_backward_against_float64(self):
        from _gpu_precision import highest_off_cpu
        from vmaxrl.algos_ppo import lowp_matmul
        k = jax.random.split(jax.random.PRNGKey(11), 3)
        x = jax.random.normal(k[0], (3, 64, 40), jnp.float32)
        w = jax.random.normal(k[1], (40, 24), jnp.float32) * 0.2
        g = jax.random.normal(k[2], (3, 64, 24), jnp.float32)
        with highest_off_cpu():
            y, vjp = jax.vjp(lowp_matmul, x, w)
            dx, dw = vjp(g)
        r64 = lambda t: np.asarray(jnp.asarray(t, jnp.bfloat16).astype(jnp.float32), np.float64)
        xb, wb, gb = r64(x), r64(w), r64(g)
        want = {"y": xb @ wb, "dx": gb @ wb.T, "dw": np.einsum("abi,abj->ij", xb, gb)}
        got = {"y": y, "dx": dx, "dw": dw}
        # dx comes back float32 here (x is float32; its bfloat16 rounding is outside the
        # custom product) but carries the bfloat16 rounding of the product's own d/dx
        self.assertEqual((y.dtype, dx.dtype, dw.dtype),
                         (jnp.float32, jnp.float32, jnp.float32))
        for name in want:
            g_ = np.asarray(jnp.asarray(got[name], jnp.float32), np.float64)
            if name == "dx":      # rounded to bfloat16 at the product's boundary
                ref = r64(want[name].astype(np.float32))
            else:
                ref = want[name]
            r = float(np.max(np.abs(g_ - ref)) / np.max(np.abs(ref)))
            print("\n  LOWP PRODUCT %s vs float64 on the rounded operands: rel %.3e" % (name, r))
            self.assertLessEqual(r, self.TOL if name != "dx" else 2 ** -8, name)


class TestProgramTypes(unittest.TestCase):

    def test_bfloat16_products_and_float32_accumulation(self):
        for fam in families():
            t16 = dot_types(lowered_text(fam, "bfloat16"))
            t32 = dot_types(lowered_text(fam, "float32"))
            tun = dot_types(lowered_text(fam))
            print("\n  DOTS %s: bfloat16 mode %d dot_general, types %s; float32 %d, types %s; "
                  "unset %d, types %s" % (fam, len(t16), sorted(set(t16)), len(t32),
                                          sorted(set(t32)), len(tun), sorted(set(tun))))
            self.assertGreater(len(t16), 0, fam)
            self.assertGreater(len(t32), 0, fam)
            self.assertEqual(set(t16), {("bf16", "bf16", "f32")}, fam)
            self.assertEqual(set(t32), {("f32", "f32", "f32")}, fam)
            # sac's default is bfloat16 (work order BD1); every other family's is float32
            self.assertEqual(tun, t16 if fam == "sac" else t32, fam)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--record":
        progs = {f: program_hash(f) for f in families()}
        if "sac" in progs:
            progs[SAC_F32] = program_hash("sac", "float32")
        rec = {record_key(): progs}
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True)
        print(json.dumps(rec, indent=1, sort_keys=True))
    else:
        unittest.main(verbosity=2)
