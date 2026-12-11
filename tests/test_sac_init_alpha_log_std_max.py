"""The SAC options `init_alpha`, `log_std_max` and `freeze_alpha` (work order IA1, 2026-10-07).

`init_alpha` (static hp, CLI --init-alpha, default 1.0) is the temperature's starting value: the
learned log-temperature `aux_param` starts at float32(log(init_alpha)).  `log_std_max` (static
hp, CLI --log-std-max, default 2.0) is the upper end of the actor's log_std clip; the lower end
stays -20.  `freeze_alpha` (static hp, CLI --freeze-alpha, default False) True leaves the
temperature step out of update, so the temperature stays init_alpha.  All three act on SAC only
(algos_sac.make_algo, through SACAdapter's _make_algo_keys).

The lane program is test_compute_dtype's (L lanes vmapped in one jit, act -> analytic env step
-> pool_insert -> update on a prefilled pool), seeds (7, 9), explore_scale (1.3, 0.6).

  DEFAULT   unset, and set to exactly the defaults (each alone and all three), with
            compute_dtype "float32" set explicitly, the lowered lane program is the one pinned
            before this work order: sha256 of its canonical text
            (test_existing_programs_unchanged.canonical) equals the "sac|float32" entry of
            tests/data/compute_dtype_default_programs_sha256.json, recorded from main before
            IA1 existed (the "sac" entry until work order BD1 made "bfloat16" sac's default
            and moved it there unchanged); with compute_dtype unset (sac's default since BD1)
            it equals the "sac" entry.  The initial state and the state, actions and metrics
            after N_UPDATES updates, in explicit float32, are bit identical to the values
            pinned in tests/data/sac_init_alpha_log_std_max_sha256.json, which were recorded
            by `--record` below from main fa83deb9, the tree this work order branched from
            (the library unchanged; float32 was then the default, `--record` sets it
            explicitly since BD1).  A pin with no record for this backend, jax version and
            processor is skipped, not passed: tagged [PIN no-record] on a processor that has
            records (the --slow battery fails on that tag), [OTHER-CPU] on a processor that has
            none (XLA:CPU's numbers are pinned per processor model; the battery does not fail on
            this tag, see value_skip_reason).  Explicit defaults against unset are also
            compared directly, threshold exactly 0, every time.
  INIT      init_alpha=0.001: aux_param starts at float32(log 0.001), every other leaf of the
            initial state is the default's; the update program is the default's (the value
            only enters through the state); one update from that state is bit identical to
            one update from the default state with aux_param overwritten by log(0.001) and
            differs from the default's (the temperature reaches the update); the reported
            temperature after update 1 is within Adam's first step (lr) of 0.001 in log
            space, and keeps moving afterwards (the automatic tuning still runs).
  FREEZE    freeze_alpha=True with init_alpha=0.001 (and unset, 1.0): after N_FROZEN updates
            aux_param is bit identical to float32(log init_alpha), aux_opt_state to its
            initial value and every reported temperature to exp of the stored start.  Every
            other leaf, the actions and the metrics equal, bit for bit, a REFERENCE built
            without the option: the default update (temperature step included) from the same
            starting state, with aux_param and aux_opt_state put back to their starting values
            after every update, so the temperature step's result is thrown away each time and
            nothing downstream ever sees it.  Its program differs from the default's (control).
  CLIP      the actor's log_std output, with the log_std head driven far above and below the
            clip, reads back 2.0 / -20 by default and the set value / -20 when log_std_max is
            set, in float32, in the bfloat16 mode and with compute_dtype unset; a set value
            moves the lowered program.  The
            adapter's eval mean action (MODE_EVAL_MEAN, the call the engine's in-run eval
            makes) with log_std_max=0 differs from the default's where log_std > 0, agrees
            where log_std is below both ceilings, and equals a Gauss-Hermite integral computed
            here in float64 with log_std clipped at 0.
  INRUN     three engine.run calls with log_std_max=-1 (the shipped mean_action, a hand-written
            one clipping at -1, a hand-written one clipping at 2.0): eval_det_mean agrees in
            all three, eval_mean_mean read back from the lane's jsonl log equals the clip -1 hand
            run's and differs from the clip-2.0 one's, so the in-run eval scores the run's
            own mean_action, not the reference's.
  INVALID   init_alpha <= 0, nan or inf, log_std_max <= -20, nan or inf, and a freeze_alpha
            that is not a bool are refused at build (ValueError); the CLI refuses the bad
            numbers, and any of the three flags for a family without the key (td3), before
            anything is allocated.
  MANIFEST  an engine.run with the three options and target_entropy set writes all four into
            every lane manifest's `hp` and none of them into its `traced_hp` (they are static:
            one value for every lane; ruling r1 of IA1), and hp_schema lists the three as
            static; a run without them has none of them in `hp` or `traced_hp`.  A plugin
            family whose kl_alpha is a TRACED lane axis (as kappaac, kappaac_a0 and sac_kl
            declare it), run with the three options set, still writes each lane's kl_alpha in
            its traced_hp.
  EVAL      the CLI's protected eval_bench.py step after training (run in a child process with
            the training and eval_bench.py stubbed out): unset and an explicit
            log_std_max=2.0 run the deterministic and the mean_action eval for every lane, as
            before, and the lane manifests carry no skip record; any other log_std_max runs the
            deterministic eval only, prints why, and every lane manifest records it under
            `eval_mean_action_skipped` (eval_bench.py rebuilds the actor with the 2.0 clip).
            An --adapter plugin's adapters[] manifest entry keeps its shape
            {spec, module, origin, md5}, with and without that record.

Record (from a tree whose library is the reference, with src/ on PYTHONPATH):
    python tests/test_sac_init_alpha_log_std_max.py --record OUTFILE
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, HERE)
PROGRAMS = os.path.join(HERE, "data", "compute_dtype_default_programs_sha256.json")
VALUES = os.path.join(HERE, "data", "sac_init_alpha_log_std_max_sha256.json")

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_FLAX = True
except ImportError:
    HAVE_FLAX = False

SEEDS, VALS = [7, 9], (1.3, 0.6)
N_UPDATES = 4
N_FROZEN = 8
LR = 3e-4                          # algos_sac.LR, the temperature's Adam step size
DEFAULTS = dict(init_alpha=1.0, log_std_max=2.0, freeze_alpha=False)
DEFAULT_VARIANTS = ({}, {"init_alpha": 1.0}, {"log_std_max": 2.0}, {"freeze_alpha": False},
                    dict(DEFAULTS))
OPTIONS = ("init_alpha", "log_std_max", "freeze_alpha")
# Work order BD1: sac's default compute_dtype is "bfloat16".  The pins recorded before BD1 are
# float32's, so the pin tests set float32 explicitly.
F32 = {"compute_dtype": "float32"}


def T():
    import test_compute_dtype
    return test_compute_dtype


def build(extra=None):
    from vmaxrl.algos import SACAdapter
    from vmaxrl.api import Spec
    t = T()
    hp = {"_axes": ("explore_scale",)}
    hp.update(extra or {})
    os_, as_ = Spec((t.OBS,)), Spec((t.ACT,))
    a = SACAdapter()
    a.build(os_, as_, hp)
    return a, os_, as_, hp


def inputs(a, os_, as_, hp):
    return T().lane_inputs("sac", a, os_, as_, hp, SEEDS, VALS)


def program_hash(a, args):
    from test_existing_programs_unchanged import canonical
    text = T().lane_program("sac", a, N_UPDATES).lower(*args).as_text()
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def default_program_hash(a, args):
    """The lowering test_compute_dtype pins (N_UPDATES=2 there)."""
    from test_existing_programs_unchanged import canonical
    text = T().lane_program("sac", a).lower(*args).as_text()
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def tree_sha(tree):
    """sha256 over every leaf's path, dtype, shape and bytes."""
    h = hashlib.sha256()
    for path, x in jax.tree_util.tree_leaves_with_path(tree):
        x = np.ascontiguousarray(np.asarray(x))
        h.update(("%s|%s|%s|" % (jax.tree_util.keystr(path), x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def run_values(extra=None):
    """(initial lane-stacked state, (state, actions, metrics) after N_UPDATES updates)."""
    a, os_, as_, hp = build(extra)
    args = inputs(a, os_, as_, hp)
    out = T().lane_program("sac", a, N_UPDATES)(*args)
    return args[0], out


def processor():
    """The processor's model name: XLA:CPU numbers are only pinned per machine type."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def value_key():
    key = T().record_key()
    return key + "|" + processor() if jax.default_backend() == "cpu" else key


def value_skip_reason(rec, key):
    """Why the value pin is skipped for `key` (not in `rec`).  On the CPU backend the key ends
    in the processor's model name: XLA:CPU compiles for the host processor's vector units, so
    float results after a few updates are only pinned on the processor model they were recorded
    on (they were recorded on the relay's).  A processor with no record at all is another
    machine type, tagged [OTHER-CPU], which the --slow battery does not fail on
    (verify_battery.GUARD_TAG_RE reads only [NEEDS ...] and [PIN ...]); the explicit-defaults
    test below still runs there.  A missing record anywhere else (a processor that has records
    but not for this backend or jax version, or a GPU) is [PIN no-record]."""
    if jax.default_backend() == "cpu":
        here = processor()
        if not any(k.split("|")[0] == "cpu" and k.rsplit("|", 1)[-1] == here for k in rec):
            return ("[OTHER-CPU] values are pinned per processor model; none pinned for %r "
                    "(pinned for: %s)" % (here, sorted(rec)))
    return "[PIN no-record] no recorded values for %s" % key


def record():
    init, out = run_values(dict(F32))
    return {value_key(): {"init_state": tree_sha(init), "after_updates": tree_sha(out),
                          "n_updates": N_UPDATES}}


def read_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def bits_equal(test, x, y, what):
    test.assertEqual(T().maxdiff(x, y), 0.0, what)
    test.assertEqual(tree_sha(x), tree_sha(y), what)


# ======================================================================================
@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestDefaultsUnchanged(unittest.TestCase):

    def test_program_is_the_one_pinned_before_IA1(self):
        rec = read_json(PROGRAMS)
        key = T().record_key()
        f32 = T().SAC_F32
        if key not in rec or "sac" not in rec[key] or f32 not in rec[key]:
            self.skipTest("[PIN no-record] no recorded sac programs for %s" % key)
        for extra in DEFAULT_VARIANTS:
            a, os_, as_, hp = build(dict(extra, **F32))
            self.assertEqual(default_program_hash(a, inputs(a, os_, as_, hp)), rec[key][f32],
                             "the float32 lane program moved with hp %r" % (extra,))
            a, os_, as_, hp = build(extra)
            self.assertEqual(default_program_hash(a, inputs(a, os_, as_, hp)), rec[key]["sac"],
                             "the default lane program moved with hp %r" % (extra,))
        print("\n  [PIN] sac lane program float32 %s..., default %s... for unset and explicit "
              "defaults (%s)" % (rec[key][f32][:12], rec[key]["sac"][:12], key))

    def test_values_are_the_ones_pinned_before_IA1(self):
        rec = read_json(VALUES)
        key = value_key()
        if key not in rec:
            self.skipTest(value_skip_reason(rec, key))
        self.assertEqual(rec[key]["n_updates"], N_UPDATES)
        for extra in DEFAULT_VARIANTS:
            init, out = run_values(dict(extra, **F32))
            self.assertEqual(tree_sha(init), rec[key]["init_state"],
                             "initial state moved with hp %r" % (extra,))
            self.assertEqual(tree_sha(out), rec[key]["after_updates"],
                             "values after %d updates moved with hp %r" % (N_UPDATES, extra))
        print("\n  [PIN] float32: init %s... after %d updates %s... (%s)"
              % (rec[key]["init_state"][:12], N_UPDATES, rec[key]["after_updates"][:12], key))

    def test_value_skip_tags(self):
        """[OTHER-CPU] only for a processor with no record; [PIN no-record] otherwise."""
        here = processor()
        other = {"cpu|jax-0.0.0|Some Other Processor": {}}
        mine = {"cpu|jax-0.0.0|" + here: {}}
        cpu = jax.default_backend() == "cpu"
        self.assertTrue(value_skip_reason(other, value_key()).startswith(
            "[OTHER-CPU] " if cpu else "[PIN no-record] "))
        self.assertTrue(value_skip_reason(mine, value_key()).startswith("[PIN no-record] "))
        self.assertTrue(value_skip_reason({}, value_key()).startswith(
            "[OTHER-CPU] " if cpu else "[PIN no-record] "))

    def test_explicit_defaults_equal_unset(self):
        """Runs everywhere (no record needed): explicit defaults against unset, exactly."""
        init0, out0 = run_values()
        a0, os_, as_, hp0 = build()
        h0 = program_hash(a0, inputs(a0, os_, as_, hp0))
        for extra in DEFAULT_VARIANTS[1:]:
            init, out = run_values(extra)
            bits_equal(self, init, init0, "initial state, hp %r" % (extra,))
            bits_equal(self, out, out0, "after %d updates, hp %r" % (N_UPDATES, extra))
            a, os_, as_, hp = build(extra)
            self.assertEqual(program_hash(a, inputs(a, os_, as_, hp)), h0, extra)

    def test_default_starting_temperature_is_the_reference_zero(self):
        a, os_, as_, hp = build()
        st = a.init(jax.random.PRNGKey(0), os_, as_, hp)
        ref = jnp.zeros(())
        self.assertEqual(st.aux_param.dtype, ref.dtype)
        self.assertEqual(st.aux_param.shape, ref.shape)
        self.assertEqual(np.asarray(st.aux_param).tobytes(), np.asarray(ref).tobytes())


# ======================================================================================
@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestInitAlpha(unittest.TestCase):
    A0 = 0.001

    def test_starting_state(self):
        a, os_, as_, hp = build({"init_alpha": self.A0})
        d, _, _, hpd = build()
        for seed in (0, 7):
            st = a.init(jax.random.PRNGKey(seed), os_, as_, hp)
            ref = d.init(jax.random.PRNGKey(seed), os_, as_, hpd)
            want = np.float32(np.log(np.float64(self.A0)))
            self.assertEqual(st.aux_param.dtype, jnp.float32)
            self.assertEqual(st.aux_param.shape, ())
            self.assertEqual(np.asarray(st.aux_param).tobytes(), want.tobytes())
            self.assertAlmostEqual(float(jnp.exp(st.aux_param)), self.A0, delta=self.A0 * 1e-6)
            bits_equal(self, st._replace(aux_param=ref.aux_param), ref,
                       "every leaf but aux_param is the default's")
            # the build-time template (what the adapter's init copies) agrees
            ref_init = a.spec["init_state"](seed)
            self.assertEqual(np.asarray(ref_init.aux_param).tobytes(), want.tobytes())
        print("\n  [READ] init_alpha=%g: aux_param=%r exp=%.9g"
              % (self.A0, float(st.aux_param), float(jnp.exp(st.aux_param))))

    def test_update_reads_the_set_temperature(self):
        a, os_, as_, hp = build({"init_alpha": self.A0})
        d, _, _, hpd = build()
        args = inputs(a, os_, as_, hp)
        dargs = inputs(d, os_, as_, hpd)
        self.assertEqual(program_hash(a, args), program_hash(d, dargs),
                         "init_alpha must only change a starting value, not the program")
        prog = T().lane_program("sac", a, 1)
        one = prog(*args)
        swapped = (dargs[0]._replace(aux_param=args[0].aux_param),) + tuple(dargs[1:])
        bits_equal(self, one, T().lane_program("sac", d, 1)(*swapped),
                   "one update from init_alpha's state == one update from the default "
                   "state carrying log(init_alpha)")
        base = T().lane_program("sac", d, 1)(*dargs)
        self.assertGreater(T().maxdiff(one[0].critic_params, base[0].critic_params), 0.0,
                           "the temperature does not reach the update")

    def test_temperature_starts_at_the_value_and_then_tunes(self):
        a, os_, as_, hp = build({"init_alpha": self.A0})
        args = inputs(a, os_, as_, hp)
        st, _, infos = T().lane_program("sac", a, N_UPDATES)(*args)
        alpha = np.asarray(infos["alpha"], np.float64)          # (lanes, N_UPDATES)
        self.assertEqual(alpha.shape, (len(SEEDS), N_UPDATES))
        log0 = np.float64(np.float32(np.log(self.A0)))          # the stored start
        steps = np.diff(np.concatenate([np.full((len(SEEDS), 1), log0), np.log(alpha)],
                                       axis=1), axis=1)
        # Adam moves a scalar by at most lr per step (|m_hat/(sqrt(v_hat)+eps)| <= 1 on the
        # first step); 1e-6 covers float32 rounding of log(alpha) near -6.9
        self.assertTrue(np.all(np.abs(steps) <= LR + 1e-6), steps)
        self.assertTrue(np.all(np.abs(steps[:, 0]) > 0.0), "the first update did not tune")
        self.assertTrue(np.all(np.abs(steps[:, 1:]) > 0.0), "tuning stopped after update 1")
        np.testing.assert_array_equal(np.asarray(jnp.exp(st.aux_param)),
                                      np.asarray(infos["alpha"])[:, -1])
        print("\n  [READ] init_alpha=%g: alpha after updates 1..%d, lane 0: %s"
              % (self.A0, N_UPDATES, ", ".join("%.9g" % v for v in alpha[0])))


# ======================================================================================
@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestLogStdMax(unittest.TestCase):

    def _log_std(self, extra, bias):
        """The actor's log_std with the log_std head (the fourth Dense) set to output `bias`
        on every action dimension for any input."""
        a, os_, as_, hp = build(extra)
        st = a.init(jax.random.PRNGKey(0), os_, as_, hp)
        params = jax.tree.map(lambda x: x, st.actor_params)
        head = params["params"]["Dense_3"]
        head = dict(head, kernel=jnp.zeros_like(head["kernel"]),
                    bias=jnp.full_like(head["bias"], bias))
        params = {"params": dict(params["params"], Dense_3=head)}
        obs = jnp.linspace(-1.0, 1.0, 3 * T().OBS).reshape(3, T().OBS)
        mu, log_std = a.spec["actor"].apply(params, obs)
        return np.asarray(log_std)

    def test_clip_reads_back(self):
        cases = [({}, 2.0), ({"log_std_max": 2.0}, 2.0), ({"log_std_max": 0.0}, 0.0),
                 ({"log_std_max": 1.0}, 1.0), ({"log_std_max": -3.5}, -3.5)]
        for cd in (None, "float32", "bfloat16"):
            for extra, top in cases:
                e = dict(extra, **({"compute_dtype": cd} if cd else {}))
                hi, lo = self._log_std(e, 50.0), self._log_std(e, -50.0)
                np.testing.assert_array_equal(hi, np.full_like(hi, np.float32(top)), str(e))
                np.testing.assert_array_equal(lo, np.full_like(lo, np.float32(-20.0)), str(e))
                # inside the clip the head passes through untouched
                mid = self._log_std(e, -4.0)
                np.testing.assert_array_equal(mid, np.full_like(mid, np.float32(-4.0)), str(e))
        a, _, _, _ = build({"log_std_max": 0.0})
        self.assertEqual(a.spec["actor"].log_std_max, 0.0)
        print("\n  [READ] log_std clip ceiling: unset 2.0; set 0.0 -> %s"
              % self._log_std({"log_std_max": 0.0}, 50.0)[0])

    def test_a_set_value_changes_the_program(self):
        """Control for the DEFAULT tests: the digest can see the option."""
        a0, os_, as_, hp0 = build()
        a, _, _, hp = build({"log_std_max": 0.0})
        self.assertNotEqual(program_hash(a, inputs(a, os_, as_, hp)),
                            program_hash(a0, inputs(a0, os_, as_, hp0)))

    def test_eval_mean_action_uses_the_runs_own_clip(self):
        """The adapter's MODE_EVAL_MEAN (the call the engine's in-run eval makes) integrates
        with the run's own ceiling: log_std_max=0 and the default 2.0, same parameters and
        observations, differ where log_std > 0, agree where it is below both ceilings, and
        the log_std_max=0 result is the Gauss-Hermite integral computed here by hand in
        float64 with log_std clipped at 0."""
        from vmaxrl.api import MODE_EVAL_DET, MODE_EVAL_MEAN
        from _gpu_precision import highest_off_cpu
        with highest_off_cpu():
            self._eval_mean_action_uses_the_runs_own_clip()

    def _eval_mean_action_uses_the_runs_own_clip(self):
        from vmaxrl.api import MODE_EVAL_DET, MODE_EVAL_MEAN
        a0, os_, as_, hp0 = build()
        a, _, _, hp = build({"log_std_max": 0.0})
        st0 = a0.init(jax.random.PRNGKey(0), os_, as_, hp0)
        st = a.init(jax.random.PRNGKey(0), os_, as_, hp)
        bits_equal(self, st.actor_params, st0.actor_params, "same parameters")
        # log_std head: kernel 0, bias +1 on even action dims and -1 on odd ones
        params = jax.tree.map(lambda x: x, st.actor_params)
        head = params["params"]["Dense_3"]
        sign = jnp.where(jnp.arange(head["bias"].shape[0]) % 2 == 0, 1.0, -1.0)
        head = dict(head, kernel=jnp.zeros_like(head["kernel"]),
                    bias=sign.astype(head["bias"].dtype))
        params = {"params": dict(params["params"], Dense_3=head)}
        obs = jax.random.normal(jax.random.PRNGKey(5), (16, T().OBS))
        rng = jax.random.PRNGKey(3)
        m = np.asarray(a.act(st._replace(actor_params=params), obs, rng, MODE_EVAL_MEAN, {}))
        m0 = np.asarray(a0.act(st0._replace(actor_params=params), obs, rng, MODE_EVAL_MEAN,
                               {}))
        d = np.asarray(a.act(st._replace(actor_params=params), obs, rng, MODE_EVAL_DET, {}))
        d0 = np.asarray(a0.act(st0._replace(actor_params=params), obs, rng, MODE_EVAL_DET,
                               {}))
        np.testing.assert_array_equal(d, d0)       # tanh(mu) does not see the clip
        mu, raw = a0.spec["actor"].apply(params, obs)   # ceiling 2.0 does not bind at +-1
        mu = np.asarray(mu, np.float64)
        raw = np.asarray(raw, np.float64)
        np.testing.assert_array_equal(raw, np.broadcast_to(np.asarray(sign), raw.shape))
        x, w = np.polynomial.hermite.hermgauss(32)
        std = np.exp(np.clip(raw, -20.0, 0.0))
        hand = np.sum(w / np.sqrt(np.pi)
                      * np.tanh(mu[..., None] + std[..., None] * np.sqrt(2.0) * x), axis=-1)
        np.testing.assert_allclose(m, hand, rtol=0, atol=1e-5)
        above, below = (slice(None), slice(0, None, 2)), (slice(None), slice(1, None, 2))
        gap = np.abs(m[above] - m0[above])
        self.assertTrue(np.all(gap > 1e-3), gap)
        np.testing.assert_allclose(m[below], m0[below], rtol=0, atol=1e-6)
        print("\n  [READ] eval mean action, log_std=+1 dims: max|clip0 - hand|=%.2e, "
              "min|clip0 - clip2|=%.3f; log_std=-1 dims: max|clip0 - clip2|=%.2e"
              % (np.max(np.abs(m - hand)), gap.min(),
                 np.max(np.abs(m[below] - m0[below]))))


# ======================================================================================
def no_temperature_step_program(a, n_updates):
    """The REFERENCE for freeze_alpha, built from the default update: test_compute_dtype's lane
    program, except that after every update aux_param and aux_opt_state are put back to the
    lane's starting values (and the reported temperature is exp of that start), so the
    temperature step runs but its result never reaches anything."""
    t = T()
    f = t.FAMILIES["sac"]

    def lane_run(st, p, obs, key, tv):
        hpt = {f["axis"]: tv}
        aux0, aux_opt0 = st.aux_param, st.aux_opt_state

        def outer(carry, _):
            st, p, obs, key = carry
            p, obs, key, acts = t.collect("sac", a, st, p, obs, key, hpt, f["every"])
            st, info = a.update(st, p, hpt)
            st = st._replace(aux_param=aux0, aux_opt_state=aux_opt0)
            info = dict(info, alpha=jnp.exp(aux0))
            return (st, p, obs, key), (acts, info)

        (st, p, obs, key), (acts, infos) = jax.lax.scan(outer, (st, p, obs, key), None,
                                                        length=n_updates)
        return st, acts, infos

    return jax.jit(jax.vmap(lane_run))


@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestFreezeAlpha(unittest.TestCase):
    A0 = 0.001

    def _frozen(self, init_alpha):
        extra = {"freeze_alpha": True}
        if init_alpha is not None:
            extra["init_alpha"] = init_alpha
        a, os_, as_, hp = build(extra)
        args = inputs(a, os_, as_, hp)
        return a, os_, as_, args, T().lane_program("sac", a, N_FROZEN)(*args)

    def test_temperature_never_moves(self):
        for init_alpha in (self.A0, None):
            a, _, _, args, (st, _, infos) = self._frozen(init_alpha)
            want = np.float32(np.log(np.float64(1.0 if init_alpha is None else init_alpha)))
            got = np.asarray(st.aux_param)
            self.assertEqual(got.dtype, np.float32)
            self.assertEqual(got.tobytes(), np.full(len(SEEDS), want).tobytes(),
                             "aux_param moved, init_alpha=%r" % (init_alpha,))
            bits_equal(self, st.aux_opt_state, args[0].aux_opt_state,
                       "aux_opt_state moved, init_alpha=%r" % (init_alpha,))
            alpha = np.asarray(infos["alpha"])
            self.assertEqual(alpha.shape, (len(SEEDS), N_FROZEN))
            start = np.asarray(jnp.exp(args[0].aux_param))      # exp of the stored start
            self.assertEqual(alpha.tobytes(),
                             np.repeat(start[:, None], N_FROZEN, axis=1).tobytes(),
                             "reported temperature moved, init_alpha=%r" % (init_alpha,))
            if init_alpha is not None:
                print("\n  [READ] freeze_alpha, init_alpha=%g: aux_param after %d updates %r, "
                      "alpha reported %.9g at every update"
                      % (init_alpha, N_FROZEN, float(got[0]), float(alpha[0, 0])))

    def test_rest_equals_the_run_without_a_temperature_step(self):
        for init_alpha in (self.A0, None):
            a, os_, as_, args, out = self._frozen(init_alpha)
            extra = {} if init_alpha is None else {"init_alpha": init_alpha}
            d, _, _, hpd = build(extra)
            dargs = inputs(d, os_, as_, hpd)
            bits_equal(self, dargs, args, "the two starting points differ")
            ref = no_temperature_step_program(d, N_FROZEN)(*dargs)
            bits_equal(self, out, ref, "freeze_alpha against the reference, init_alpha=%r"
                       % (init_alpha,))
            # control: the default run (temperature tuned) does differ
            tuned = T().lane_program("sac", d, N_FROZEN)(*dargs)
            self.assertGreater(T().maxdiff(tuned[0].aux_param, out[0].aux_param), 0.0)
            self.assertGreater(T().maxdiff(tuned[0].critic_params, out[0].critic_params), 0.0)

    def test_a_set_value_changes_the_program(self):
        a0, os_, as_, hp0 = build()
        a, _, _, hp = build({"freeze_alpha": True})
        self.assertNotEqual(program_hash(a, inputs(a, os_, as_, hp)),
                            program_hash(a0, inputs(a0, os_, as_, hp0)))


# ======================================================================================
@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestInvalid(unittest.TestCase):
    BAD = {"init_alpha": (0.0, -1.0, -0.0, float("nan"), float("inf"), "x"),
           "log_std_max": (-20.0, -25.0, float("nan"), float("inf"), float("-inf")),
           "freeze_alpha": (None, 0, 1, 1.0, "True", "false")}

    def test_build_refuses(self):
        for key, vals in self.BAD.items():
            for v in vals:
                with self.assertRaises(ValueError, msg="%s=%r" % (key, v)):
                    build({key: v})
        # the boundary's legal side builds
        build({"init_alpha": 1e-30, "log_std_max": -19.999})

    def test_schema_declares_the_three_static(self):
        from vmaxrl.api import STATIC
        a, _, _, _ = build()
        for k in OPTIONS:
            self.assertEqual(a.hp_schema().get(k), STATIC, k)

    def _cli(self, *flags):
        env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PYTHONDONTWRITEBYTECODE="1")
        root = tempfile.mkdtemp(prefix="ia1_cli_")
        p = subprocess.run([sys.executable, "-m", "vmaxrl.cli", "--env", "nonexistent_env",
                            "--results-root", root, "--allow-cpu"] + list(flags),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                           timeout=600)
        self.assertEqual(os.listdir(root), [], "the CLI wrote something before refusing")
        os.rmdir(root)
        return p.returncode, p.stdout.decode("utf-8", "replace")

    def test_cli_refuses_before_allocating(self):
        for flags, msg in ((("--algo", "sac", "--init-alpha", "0"), "--init-alpha must be"),
                           (("--algo", "sac", "--init-alpha", "-1"), "--init-alpha must be"),
                           (("--algo", "sac", "--log-std-max", "-20"), "--log-std-max must be"),
                           (("--algo", "sac", "--log-std-max", "nan"), "--log-std-max must be"),
                           (("--algo", "td3", "--init-alpha", "0.5"), "does not take init_alpha"),
                           (("--algo", "td3", "--log-std-max", "0"), "does not take log_std_max"),
                           (("--algo", "td3", "--freeze-alpha"), "does not take freeze_alpha")):
            rc, out = self._cli(*flags)
            self.assertEqual(rc, 2, (flags, out[-2000:]))
            self.assertIn(msg, out, (flags, out[-2000:]))


# ======================================================================================
@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestManifest(unittest.TestCase):

    def test_set_values_read_back_from_the_lane_manifest(self):
        from vmaxrl import engine
        from vmaxrl.algos import SACAdapter
        from vmaxrl.api import STATIC, LaneSpec, RunCfg
        from vmaxrl.sinks import LocalDirSink
        from test_engine_drives_every_family import _ToyEnv, ENVS
        set_hp = {"target_entropy": 0.0, "log_std_max": 0.0, "init_alpha": 0.001,
                  "freeze_alpha": True}
        root = tempfile.mkdtemp(prefix="ia1_manifest_")

        def manifests(name, hp):
            sink = LocalDirSink(os.path.join(root, name), engine_ver="ia1")
            cfg = RunCfg(total_steps=4 * ENVS, n_envs_per_lane=ENVS, utd=0.25, eval_every=0,
                         eval_episodes=2, ckpt_policy="none", log_every_iters=1,
                         allow_cpu=True)
            engine.run(SACAdapter(), _ToyEnv(), LaneSpec(seeds=[0, 1]), cfg, sink,
                       hp=dict(hp), log_name="engine.log")
            out = []
            for k in (0, 1):
                with open(sink._p(k, ".manifest.json"), encoding="utf-8") as fh:
                    out.append(json.load(fh))
            return out

        try:
            for k, m in enumerate(manifests("set", set_hp)):
                for name, v in set_hp.items():
                    self.assertEqual(m["hp"][name], v, (k, name, m["hp"]))
                    self.assertIs(type(m["hp"][name]), type(v), (k, name))
                for name in OPTIONS:
                    self.assertNotIn(name, m["traced_hp"], (k, name, m["traced_hp"]))
                for name in OPTIONS:
                    self.assertEqual(m["hp_schema"][name], STATIC, name)
            print("\n  [READ] lane manifest hp: %s; traced_hp: %s"
                  % ({n: m["hp"][n] for n in set_hp}, m["traced_hp"]))
            for k, m in enumerate(manifests("unset", {})):
                for name in OPTIONS:
                    self.assertNotIn(name, m["hp"], (k, name))
                    self.assertNotIn(name, m["traced_hp"], (k, name))
                    self.assertEqual(m["hp_schema"][name], STATIC, name)
        finally:
            import shutil
            shutil.rmtree(root, ignore_errors=True)

    def test_traced_kl_alpha_is_still_written_per_lane(self):
        """A plugin family whose kl_alpha is a TRACED lane axis (as kappaac, kappaac_a0 and
        sac_kl declare it) keeps it in every lane manifest's traced_hp, with that lane's
        value, when the three static options are set; the options go to `hp` only."""
        from vmaxrl import engine
        from vmaxrl.algos import SACAdapter
        from vmaxrl.api import TRACED, LaneSpec, RunCfg
        from vmaxrl.sinks import LocalDirSink
        from test_engine_drives_every_family import _ToyEnv, ENVS

        class KlAlphaPlugin(SACAdapter):     # the shipped SAC math; kl_alpha only a lane axis
            _traced_hp = ("kl_alpha",)

        doses = [0.01, 0.1]
        hp = {"kl_alpha": doses[0], "init_alpha": 0.5, "log_std_max": 1.0,
              "freeze_alpha": True}
        root = tempfile.mkdtemp(prefix="ia1_klalpha_")
        try:
            algo = KlAlphaPlugin()
            self.assertEqual(algo.hp_schema()["kl_alpha"], TRACED)
            sink = LocalDirSink(os.path.join(root, "run"), engine_ver="ia1")
            cfg = RunCfg(total_steps=2 * ENVS, n_envs_per_lane=ENVS, utd=0.25, eval_every=0,
                         eval_episodes=2, ckpt_policy="none", log_every_iters=1,
                         allow_cpu=True)
            engine.run(algo, _ToyEnv(), LaneSpec(seeds=[0], traced_hp_grid={"kl_alpha": doses}),
                       cfg, sink, hp=dict(hp), log_name="engine.log", exe_reuse=False)
            for k, dose in enumerate(doses):
                with open(sink._p(k, ".manifest.json"), encoding="utf-8") as fh:
                    m = json.load(fh)
                self.assertEqual(m["traced_hp"], {"kl_alpha": dose}, (k, m["traced_hp"]))
                self.assertIn("kl_alpha", m["traced_axes"], m["traced_axes"])
                for name in OPTIONS:
                    self.assertEqual(m["hp"][name], hp[name], (k, name))
            print("\n  [READ] lane manifests traced_hp: %s"
                  % [json.load(open(sink._p(k, ".manifest.json"), encoding="utf-8"))
                     ["traced_hp"] for k in range(len(doses))])
        finally:
            import shutil
            shutil.rmtree(root, ignore_errors=True)


# ======================================================================================
def _hand_mean_action(clip):
    """A mean_action written here, not taken from algos_sac: the actor with no upper clip (in
    the run's own compute_dtype), log_std clipped by hand at `clip`, and 32-point
    Gauss-Hermite nodes from numpy."""
    from vmaxrl.algos_sac import SACActor
    x, w = np.polynomial.hermite.hermgauss(32)
    X = jnp.asarray(np.sqrt(2.0) * x, jnp.float32)
    W = jnp.asarray(w / np.sqrt(np.pi), jnp.float32)

    def factory(adapter):
        # the run's own network precision (sac's default is bfloat16 since work order BD1)
        free = SACActor(adapter._act_dim, log_std_max=1e30,
                        compute_dtype=adapter.spec["actor"].compute_dtype)

        def mean_action(actor_params, obs, rng):
            mu, log_std = free.apply(actor_params, obs)
            std = jnp.exp(jnp.clip(log_std, -20.0, clip))
            return jnp.sum(W * jnp.tanh(mu[..., None] + std[..., None] * X), axis=-1)
        return jax.jit(mean_action)
    return factory


@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestInRunEval(unittest.TestCase):
    """engine.run's in-run eval (eval_merged, the eval_mean_mean column of the lane
    jsonl log) scores the run's own mean_action.  Three runs, log_std_max=-1, same seeds
    (-1, not 0: at initialisation log_std sits near 0, so a ceiling of 0 binds on about
    half the outputs and moves the toy return by little; -1 binds on nearly all of them):
      STOCK  the adapter as shipped;
      HAND   the same, with spec["mean_action"] replaced by _hand_mean_action(-1.0);
      CLIP2  the same, with it replaced by _hand_mean_action(2.0) (the reference ceiling).
    Training only reads sample_action, so the three runs train identically; eval_det_mean
    agrees in all three, eval_mean_mean of STOCK equals HAND's and differs from CLIP2's."""

    def _eval_rows(self, root, name, swap=None):
        from vmaxrl import engine
        from vmaxrl.algos import SACAdapter
        from vmaxrl.api import LaneSpec, RunCfg
        from vmaxrl.sinks import LocalDirSink
        from test_engine_drives_every_family import _ToyEnv, ENVS

        class Swapped(SACAdapter):
            def build(self, obs_spec, act_spec, hp):
                super().build(obs_spec, act_spec, hp)
                if swap is not None:
                    self.spec = dict(self.spec, mean_action=swap(self))

        sink = LocalDirSink(os.path.join(root, name), engine_ver="ia1")
        cfg = RunCfg(total_steps=4 * ENVS, n_envs_per_lane=ENVS, utd=0.25,
                     eval_every=2 * ENVS, eval_episodes=2, ckpt_policy="none",
                     log_every_iters=1, allow_cpu=True)
        engine.run(Swapped(), _ToyEnv(), LaneSpec(seeds=[0, 1]), cfg, sink,
                   hp={"log_std_max": -1.0}, log_name="engine.log", exe_reuse=False)
        sink.close()
        rows = {}
        for k in (0, 1):
            with open(sink._p(k, ".log.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if "eval_mean_mean" in r:
                        rows[(k, r["step"])] = (r["eval_det_mean"], r["eval_mean_mean"])
        return rows

    def test_eval_mean_mean_is_the_runs_mean_action(self):
        import shutil
        from _gpu_precision import highest_off_cpu
        root = tempfile.mkdtemp(prefix="ia1_inrun_")
        try:
            with highest_off_cpu():
                stock = self._eval_rows(root, "stock")
                hand = self._eval_rows(root, "hand", _hand_mean_action(-1.0))
                clip2 = self._eval_rows(root, "clip2", _hand_mean_action(2.0))
        finally:
            shutil.rmtree(root, ignore_errors=True)
        self.assertEqual(len(stock), 4, stock)          # 2 lanes x 2 evals
        self.assertEqual(sorted(stock), sorted(hand))
        self.assertEqual(sorted(stock), sorted(clip2))
        worst_hand, least_clip2 = 0.0, float("inf")
        for key in sorted(stock):
            (d, m), (dh, mh), (d2, m2) = stock[key], hand[key], clip2[key]
            tol = 1e-5 * max(1.0, abs(m))
            self.assertLessEqual(abs(d - dh), tol, key)
            self.assertLessEqual(abs(d - d2), tol, key)
            self.assertLessEqual(abs(m - mh), tol, (key, m, mh))
            self.assertGreater(abs(m - m2), 100 * tol, (key, m, m2))
            worst_hand = max(worst_hand, abs(m - mh))
            least_clip2 = min(least_clip2, abs(m - m2))
        print("\n  [READ] in-run eval, log_std_max=-1, %d rows: max|stock - hand clip -1|=%.2e, "
              "min|stock - hand clip 2|=%.3e" % (len(stock), worst_hand, least_clip2))


# The CLI's run with the training and the protected eval_bench.py stubbed out: engine.run
# writes the manifests (with the CLI's extra_manifest) and a final checkpoint per lane, and
# subprocess.call records the eval_bench.py command lines.  argv: results root, extra flags.
EVAL_DRIVER = r"""
import json, sys
import vmaxrl.cli as cli
from vmaxrl import engine, registry
from vmaxrl.api import RunReport


class _Env:
    def describe(self):
        return "stub-env"


def _run(algo, env, lanes, cfg, sink, hp=None, extra_manifest=None, **_kw):
    n = len(lanes.lanes())
    for k in range(n):
        sink.lane_manifest(k, "stub", "stub", "stub", extra=dict(hp=dict(hp),
                                                                 **(extra_manifest or {})))
        sink.lane_ckpt(k, "final", {"lane": k})
    return RunReport(n_lanes=n, lanes=[{} for _ in range(n)])


calls = []
registry.get_env = lambda family, **kw: _Env()
engine.run = _run
cli.subprocess.call = lambda cmd, cwd=None: calls.append(list(cmd)) or 0
sys.argv = ["vmaxrl.cli", "--env", "StubEnv", "--algo", "sac", "--seeds", "1,2",
            "--allow-cpu", "--results-root", sys.argv[1]] + sys.argv[2:]
cli.main()
print("IA1_EVAL_CALLS " + json.dumps(calls))
"""


@unittest.skipUnless(HAVE_FLAX, "flax/optax not installed")
class TestEvalAfterTraining(unittest.TestCase):

    def _run_cli(self, *flags):
        import glob
        import shutil
        env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PYTHONDONTWRITEBYTECODE="1")
        root = tempfile.mkdtemp(prefix="ia1_eval_")
        try:
            res = os.path.join(root, "results")
            p = subprocess.run([sys.executable, "-c", EVAL_DRIVER, res] + list(flags),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                               timeout=600)
            out = p.stdout.decode("utf-8", "replace")
            self.assertEqual(p.returncode, 0, out[-3000:])
            line = [x for x in out.splitlines() if x.startswith("IA1_EVAL_CALLS ")]
            self.assertEqual(len(line), 1, out[-3000:])
            calls = json.loads(line[0][len("IA1_EVAL_CALLS "):])
            mans = []
            for path in sorted(glob.glob(os.path.join(res, "*.manifest.json"))):
                with open(path, encoding="utf-8") as fh:
                    mans.append(json.load(fh))
            self.assertEqual(len(mans), 2, out[-3000:])
            return calls, mans, out
        finally:
            shutil.rmtree(root, ignore_errors=True)

    @staticmethod
    def _modes(calls):
        return sorted(c[c.index("--mode") + 1] for c in calls)

    def test_default_still_evaluates_both_modes(self):
        for flags in ((), ("--log-std-max", "2.0")):
            calls, mans, out = self._run_cli(*flags)
            self.assertEqual(self._modes(calls), ["deterministic"] * 2 + ["mean_action"] * 2,
                             (flags, calls))
            for c in calls:
                self.assertEqual(os.path.basename(c[1]), "eval_bench.py", c)
            for m in mans:
                self.assertNotIn("eval_mean_action_skipped", m, flags)
            self.assertNotIn("mean_action skipped", out, flags)

    def test_non_default_log_std_max_skips_mean_action_and_records_it(self):
        for v in ("0.5", "-1.0"):
            calls, mans, out = self._run_cli("--log-std-max", v)
            self.assertEqual(self._modes(calls), ["deterministic"] * 2, (v, calls))
            for m in mans:
                self.assertEqual(m["hp"]["log_std_max"], float(v), m["hp"])
                rec = m["eval_mean_action_skipped"]
                self.assertTrue(rec.startswith("mean_action eval skipped: log_std_max="), rec)
                self.assertIn("eval_bench.py", rec)
            self.assertEqual(out.count("mean_action skipped: log_std_max="), 2, out[-3000:])
            print("\n  [READ] log_std_max=%s: eval modes %s; manifest: %s"
                  % (v, self._modes(calls), mans[0]["eval_mean_action_skipped"]))

    def test_adapter_entries_keep_their_shape(self):
        """The manifest's adapters[] entry of an --adapter plugin is still exactly
        {spec, module, origin, md5} with md5 the file's, with and without the skip record."""
        import shutil
        d = tempfile.mkdtemp(prefix="ia1_plugin_")
        try:
            fd, path = tempfile.mkstemp(prefix="ia1_probe_plugin_", suffix=".py", dir=d)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("def register():\n    pass\n")
            with open(path, "rb") as fh:
                md5 = hashlib.md5(fh.read()).hexdigest()
            module = os.path.splitext(os.path.basename(path))[0]
            want = [{"spec": path, "module": module, "origin": path, "md5": md5}]
            for flags in ((), ("--log-std-max", "0.5")):
                _, mans, _ = self._run_cli("--adapter", path, *flags)
                for m in mans:
                    self.assertEqual(m["adapters"], want, (flags, m["adapters"]))
            print("\n  [READ] adapters[] entry keys: %s" % sorted(want[0]))
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--record":
        rec = record()
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(json.dumps(rec, indent=1, sort_keys=True))
    else:
        unittest.main(verbosity=2)
