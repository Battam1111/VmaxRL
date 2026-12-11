"""Seven mujoco_playground humanoid tasks behind make_env (work order P3W): the wrapper of
vmaxrl.envs_humanoid against the native task, task by task, bit for bit where it can be.

Notation: W is the new id's environment as the playground family builds it (the wrapper make_env
returns), R the native playground task, scale the function make_env returns for the new id.

  TestHumanoidTable / TestImport (numpy only; always run):
      the seven ids, their native names and the table of the work order (obs key, ctrl formula,
      observation and action widths of survey HW1 section 2.1); the family's own table names
      them; no id starts with a prefix make_env dispatches on; importing the module imports
      neither jax, mujoco nor mujoco_playground.
  TestWrapperUnit (needs mujoco_playground; no simulator):
      the inverse with a fake ctrlrange (inside the bound of item 3.3), hi <= lo refused, a
      dictionary observation with other keys refused, a [-1, 1] ctrlrange passed through.
  TestRegistration (needs mujoco_playground):
      install() adds the seven ids, keeps every native entry as it was (the same objects), is
      idempotent, and each new id's default config equals the native one (item 3.6).
  TestGate (needs mujoco_playground and GRID_BENCH_DIR; fast layer):
      items 3.1 to 3.7 on BerkeleyHumanoidJoystickFlatTerrain (ctrlrange not [-1, 1], dict
      observation): the named gate of item 3.8.  Plus the refusal of action_cost > 0.
  TestAllTasks (slow layer, VMAXRL_SLOW_GATES=1): items 3.1 to 3.7 on all seven tasks.
  TestWiring (needs mujoco_playground and GRID_BENCH_DIR; fast layer):
      item 3.8: with the seven ids installed, the playground family's reset and step programs
      for HumanoidWalk and HumanoidStand (P3B, run as they are) have the digests recorded from
      main 265d8c31, and a few steps of observation and reward the bits recorded there (those
      bits are pinned per processor model, as in test_sac_init_alpha_log_std_max: XLA:CPU
      compiles for the host's vector units).
  TestNewPrograms (slow layer): item 3.9: the playground family's reset and step programs for
      the seven new ids have the digests recorded on the relay CPU (the new machine's GPU digests
      are recorded by its step zero).

Items 3.1 to 3.7, per task (check_task): reset with one key, W's and R's data, info and metrics
bit for bit and W's observation equal to R's "state" entry (or R's flat observation); then ten
steps with a in {-1, 0, +1, three random vectors, +-1e-9, +-3e-8}: the production step program
(the family's step, scale and wrapper inside one jit) on W, a' read from info["last_act"], R's
step on a', every field bit for bit; |a' - a| <= delta_j = (8 + 2 M_j / d_j) 2^-24 per joint; the
ctrl after each step against the task's formula with the original a, within
action_scale * delta_j + one unit in the last place (the maximum absolute error is printed
beside Reflex's 1e-5); for H1JoystickGaitTracking (incremental) also the whole ctrl sequence
against the recursion from the reset ctrl, within k times that bound after k steps; reset and
step state trees of the same structure, shapes and dtypes; widths and episode length.

Off a CPU (spec item 4, and the new machine's step zero, item 5: one environment per task on
the GPU, judged by tolerance because a GPU fuses multiply-adds): every field comparison above
keeps its structure, dtype, shape and integer-leaf checks, and its largest float difference is
printed (offcpu_max_abs_diff); judged are the action bound, the ctrl against the formula, W's
ctrl against R's ctrl within the same tolerance after each step (t + 1 times it for the
incremental task) and after reset (item 3.1 judged with item 3.2's delta_j tolerance, P3W
acceptance ruling item 13), and the trees.  Both programs are compiled at matrix-product precision "highest" off a
CPU (rule 36b; tests/_gpu_precision.py); on a CPU nothing changes.

Skip tags: [NEEDS playground], [NEEDS private-ref] (GRID_BENCH_DIR), [PIN no-record] (no
digests recorded for this backend and jax), [OTHER-CPU] (bits pinned on another processor
model).

Record (CPU; GRID_BENCH_DIR set; the tree whose programs are the reference first on PYTHONPATH):
    python tests/test_envs_humanoid.py --record wiring OUTFILE   (from main 265d8c31's src)
    python tests/test_envs_humanoid.py --record new OUTFILE      (from this tree's src)
and merge both into tests/data/humanoid_programs_sha256.json (key record_key(); the wiring
bits under record_key() + "|" + processor()).
"""
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
DATA = os.path.join(HERE, "data", "humanoid_programs_sha256.json")

SUFFIX = "ViaMakeEnv"
# new id -> (native id, obs key, ctrl formula, obs width, act width, action_scale): the work
# order's Z2 and survey HW1 section 2.1, written out here again on purpose (not read from the
# module under test).
EXPECTED = {
    "G1JoystickFlatTerrainViaMakeEnv": ("G1JoystickFlatTerrain", "state", "pose", 103, 29, 0.5),
    "T1JoystickFlatTerrainViaMakeEnv": ("T1JoystickFlatTerrain", "state", "pose", 85, 23, 1.0),
    "BerkeleyHumanoidJoystickFlatTerrainViaMakeEnv": (
        "BerkeleyHumanoidJoystickFlatTerrain", "state", "pose", 52, 12, 0.5),
    "ApolloJoystickFlatTerrainViaMakeEnv": (
        "ApolloJoystickFlatTerrain", "state", "ctrl0", 112, 32, 0.5),
    "H1JoystickGaitTrackingViaMakeEnv": (
        "H1JoystickGaitTracking", None, "prev_clip", 113, 19, 0.3),
    "H1InplaceGaitTrackingViaMakeEnv": ("H1InplaceGaitTracking", None, "pose_clip", 186, 19, 0.6),
    "Op3JoystickViaMakeEnv": ("Op3Joystick", None, "pose_clip", 147, 20, 0.3),
}
IDS = tuple(EXPECTED)
GATE = "BerkeleyHumanoidJoystickFlatTerrainViaMakeEnv"
WIRING_IDS = ("HumanoidWalk", "HumanoidStand")
WIRING_STEPS = 3
DISPATCH_PREFIXES = ("gym_", "h1-", "hb14_", "pg_")
REFLEX_CTRL_TOL = 1e-5

SLOW_ENV = "VMAXRL_SLOW_GATES"
SLOW_ON = os.environ.get(SLOW_ENV, "") not in ("", "0", "no", "false")


def _run_py(code):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [SRC] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=env)


def _have(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def _bench_dir():
    d = os.environ.get("GRID_BENCH_DIR") or ""
    return d if os.path.isfile(os.path.join(d, "train_bench.py")) else ""


NEEDS_PG = "[NEEDS playground] mujoco_playground not installed"
NEEDS_REF = ("[NEEDS private-ref] GRID_BENCH_DIR is not set or holds no train_bench.py: the "
             "playground family builds through the bench's make_env")


def processor():
    """The CPU model name (the value pins are per processor model)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def record_key():
    sys.path.insert(0, HERE)
    from test_existing_programs_unchanged import record_key as rk
    return rk()


def value_key():
    import jax
    key = record_key()
    return key + "|" + processor() if jax.default_backend() == "cpu" else key


def read_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _uninstall():
    """Take the seven ids back out of playground's locomotion suite (test isolation)."""
    if "mujoco_playground" not in sys.modules:
        return
    from mujoco_playground._src import locomotion
    for n in IDS:
        locomotion._envs.pop(n, None)
        locomotion._cfgs.pop(n, None)


def _restore_registry(test):
    from vmaxrl import registry
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)

    def restore():
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)
    test.addCleanup(restore)


def _family_env(env_id, **kw):
    from vmaxrl import registry
    registry.load_builtins(overwrite=True)
    return registry.get_env("playground", env_id=env_id, **kw)


# ======================================================================================
# bits
# ======================================================================================
def _bits(x):
    import numpy as np
    a = np.asarray(x)
    return (str(a.dtype), a.shape, a.tobytes())


def tree_diffs(x, y):
    """Paths where two trees differ in structure, dtype, shape or any bit (NaN equals NaN)."""
    import jax
    fx, tx = jax.tree_util.tree_flatten_with_path(x)
    fy, ty = jax.tree_util.tree_flatten_with_path(y)
    if tx != ty:
        return ["<structure> %s != %s" % (tx, ty)]
    return [jax.tree_util.keystr(p) for (p, a), (_, b) in zip(fx, fy) if _bits(a) != _bits(b)]


def tree_maxdiff(x, y):
    """Largest |x - y| over the floating leaves of two trees of the same structure, dtypes and
    shapes (other leaves must be equal bit for bit; inf if they are not)."""
    import jax
    import numpy as np
    fx, tx = jax.tree_util.tree_flatten_with_path(x)
    fy, ty = jax.tree_util.tree_flatten_with_path(y)
    if tx != ty:
        return float("inf")
    worst = 0.0
    for (_, a), (_, b) in zip(fx, fy):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape:
            return float("inf")
        if np.issubdtype(a.dtype, np.floating):
            if a.size:
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                d = np.where(np.isnan(a) & np.isnan(b), 0.0, d)
                worst = max(worst, float(np.max(np.where(np.isnan(d), np.inf, d))))
        elif _bits(a) != _bits(b):
            return float("inf")
    return worst


def same(test, exact, x, y, what, offcpu):
    """On a CPU: x and y equal bit for bit.  Off a CPU (spec item 4 / item 5 step zero: a GPU
    fuses multiply-adds, so two programs may round apart in the last bits) the structure,
    dtypes, shapes and non-float leaves must still match, and the largest float difference is
    recorded in offcpu[what] (reported; the judged quantities there are the action bound, the
    ctrl tolerance after reset and after each step, and the trees)."""
    if exact:
        test.assertEqual(tree_diffs(x, y), [], what)
        return
    d = tree_maxdiff(x, y)
    test.assertNotEqual(d, float("inf"), "%s: structure, dtype, shape or an integer leaf differs" % what)
    key = re.sub(r"step \d+ ", "step ", what)
    offcpu[key] = max(offcpu.get(key, 0.0), d)


def tree_sha(x):
    import jax
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(x):
        dt, shape, raw = _bits(leaf)
        h.update(("%s%s" % (dt, shape)).encode())
        h.update(raw)
    return h.hexdigest()


def shapes(x):
    """(path, shape, dtype) of every leaf.  A list, not a mapped tree: mjx's Contact carries
    numpy arrays as static fields, and comparing two treedefs with those raises."""
    import jax
    leaves, _ = jax.tree_util.tree_flatten_with_path(x)
    return [(jax.tree_util.keystr(p), tuple(a.shape), str(a.dtype)) for p, a in leaves]


# ======================================================================================
# the per-task check (items 3.1 to 3.7)
# ======================================================================================
def delta(lo, hi):
    """delta_j = (8 + 2 M_j / d_j) 2^-24 with lo, hi the float32 ctrlrange make_env uses."""
    import numpy as np
    lo = np.float32(lo).astype(np.float64)
    hi = np.float32(hi).astype(np.float64)
    d = np.asarray(np.float32(hi) - np.float32(lo), np.float64)
    m = np.maximum(np.abs(lo), np.abs(hi))
    return (8.0 + 2.0 * m / d) * 2.0 ** -24


def ctrl_tol(s, dj, lo, hi, base):
    """Item 3.4's tolerance per joint: action_scale * delta_j plus one unit in the last place of
    the largest magnitude the ctrl sum base + a * s can take (float32)."""
    import numpy as np
    ulp = np.spacing(np.float32(np.maximum(np.abs(base) + s, np.maximum(
        np.abs(np.float32(lo)), np.abs(np.float32(hi)))))).astype(np.float64)
    return s * dj + ulp


def judge_ctrl(test, got, ref, tol, what):
    """|got - ref| <= tol per joint (asserted); returns the largest |got - ref|."""
    import numpy as np
    e = np.abs(np.asarray(got, np.float64) - np.asarray(ref, np.float64))
    test.assertTrue(bool(np.all(e <= tol)), "%s %r > tol %r" % (what, e.tolist(), np.asarray(tol).tolist()))
    return float(e.max())


def step_actions(n):
    import numpy as np
    rng = np.random.default_rng(20261010)
    pts = [-1.0, 0.0, 1.0]
    acts = [np.full(n, v, np.float32) for v in pts]
    acts += [rng.uniform(-1.0, 1.0, n).astype(np.float32) for _ in range(3)]
    acts += [np.full(n, v, np.float32) for v in (1e-9, -1e-9, 3e-8, -3e-8)]
    return acts


def expected_ctrl(R, kind, a, prev):
    """The task's ctrl target (playground 0.0.5) for policy output a, in float64 over the
    float32 constants the task's program holds; and the base the product is added to."""
    import numpy as np
    s = float(R._config.action_scale)
    f = lambda v: np.asarray(np.asarray(v, np.float32), np.float64)  # noqa: E731
    a = np.asarray(a, np.float64)
    if kind == "pose":
        base = f(R._default_pose)
        return base + a * s, base
    if kind == "ctrl0":
        base = f(R._default_ctrl)
        return base + a * s, base
    lo, hi = f(R._lowers), f(R._uppers)
    base = f(R._default_pose) if kind == "pose_clip" else f(prev)
    return np.clip(base + a * s, lo, hi), base


def check_task(test, env_id, steps_print=True):
    """Items 3.1 to 3.7 for one task; returns a dict of readings."""
    import jax
    import numpy as np
    from mujoco_playground import registry as pg_registry
    from _gpu_precision import highest_off_cpu
    nat, key_name, kind, odim, adim, s_expected = EXPECTED[env_id]
    # rule 36b: the wrapper and the native env are two programs; off a CPU compare them at
    # matrix-product precision "highest" (on a CPU this changes nothing)
    prec = highest_off_cpu()
    prec.__enter__()
    test.addCleanup(prec.__exit__, None, None, None)
    exact = jax.default_backend() == "cpu"
    offcpu = {}
    _restore_registry(test)
    test.addCleanup(_uninstall)
    A = _family_env(env_id)
    W, scale = A._env, A._scale_action
    R = pg_registry.load(nat)
    test.assertEqual(type(W).__name__, "HumanoidViaMakeEnv")
    test.assertIs(type(W._env), type(R))
    test.assertEqual(float(R._config.action_scale), s_expected)
    lo = np.asarray(R.mj_model.actuator_ctrlrange[:, 0])
    hi = np.asarray(R.mj_model.actuator_ctrlrange[:, 1])
    test.assertFalse(np.allclose(lo, -1.0) and np.allclose(hi, 1.0), "expected non [-1, 1]")
    test.assertTrue(bool(np.all(hi > lo)))
    dj = delta(lo, hi)
    s = float(R._config.action_scale)

    # 3.7 widths, episode length, keys
    obs_spec, act_spec, ep_len, _ = A.specs()
    test.assertEqual(obs_spec.shape, (odim,))
    test.assertEqual(act_spec.shape, (adim,))
    test.assertEqual(ep_len, 1000)
    test.assertEqual(int(W.observation_size), odim)
    test.assertEqual(int(W.action_size), adim)
    test.assertEqual(A.truncation_semantics, "termination_only")

    key = jax.random.PRNGKey(0)
    a_reset, a_step = jax.jit(A.reset), jax.jit(A.step)
    r_reset, r_step = jax.jit(R.reset), jax.jit(R.step)
    w_st, w_obs = a_reset(key)
    r_st = r_reset(key)
    if key_name is None:
        test.assertFalse(hasattr(r_st.obs, "keys"))
        r_obs = r_st.obs
    else:
        test.assertEqual(sorted(r_st.obs.keys()), ["privileged_state", "state"])
        r_obs = r_st.obs[key_name]
    # 3.1 reset
    same(test, exact, w_st.data, r_st.data, "reset data", offcpu)
    same(test, exact, w_st.info, r_st.info, "reset info", offcpu)
    same(test, exact, w_st.metrics, r_st.metrics, "reset metrics", offcpu)
    same(test, exact, w_st.obs, r_obs, "reset obs", offcpu)
    same(test, exact, w_obs, r_obs, "reset obs (family)", offcpu)
    if not exact:
        # item 3.1 off a CPU (P3W acceptance ruling item 13): judged, not only recorded, with the
        # delta_j tolerance item 3.2 uses off a CPU: W's reset ctrl against R's reset ctrl
        r_ctrl0 = np.asarray(r_st.data.ctrl, np.float64)
        offcpu["reset ctrl W vs R (judged)"] = judge_ctrl(
            test, w_st.data.ctrl, r_ctrl0, ctrl_tol(s, dj, lo, hi, r_ctrl0), "reset ctrl W vs R")
    test.assertEqual(w_obs.shape, (odim,))
    reset_tree = shapes(w_st)

    acts = step_actions(adim)
    max_err, max_da, worst_ratio = 0.0, 0.0, 0.0
    ideal = np.asarray(w_st.data.ctrl, np.float64)
    seq_err = 0.0
    for t, a in enumerate(acts):
        prev_ctrl = np.asarray(w_st.data.ctrl)
        w_nxt, obs, rew, done, _ = a_step(w_st, a)
        a1 = w_nxt.info["last_act"]
        r_nxt = r_step(r_st, a1)
        # 3.2 every field bit for bit
        for fld in ("data", "info", "metrics", "reward", "done"):
            same(test, exact, getattr(w_nxt, fld), getattr(r_nxt, fld), "step %d %s" % (t, fld), offcpu)
        r_o = r_nxt.obs if key_name is None else r_nxt.obs[key_name]
        same(test, exact, w_nxt.obs, r_o, "step %d obs" % t, offcpu)
        same(test, exact, obs, r_o, "step %d obs (family)" % t, offcpu)
        same(test, exact, rew, r_nxt.reward, "step %d reward (family)" % t, offcpu)
        same(test, exact, done, r_nxt.done, "step %d done (family)" % t, offcpu)
        # 3.3 precision of the inverse
        da = np.abs(np.asarray(a1, np.float64) - np.asarray(a, np.float64))
        test.assertTrue(bool(np.all(da <= dj)), "step %d |a'-a| %r > delta %r"
                        % (t, da.tolist(), dj.tolist()))
        max_da = max(max_da, float(da.max()))
        worst_ratio = max(worst_ratio, float((da / dj).max()))
        # 3.4 known answer
        want, base = expected_ctrl(R, kind, a, prev_ctrl)
        tol = ctrl_tol(s, dj, lo, hi, base)
        got = np.asarray(w_nxt.data.ctrl, np.float64)
        err = np.abs(got - want)
        test.assertTrue(bool(np.all(err <= tol)), "step %d ctrl err %r > tol %r"
                        % (t, err.tolist(), tol.tolist()))
        max_err = max(max_err, float(err.max()))
        if not exact:
            # item 3.2 off a CPU: the native step fed a' gives the wrapper's ctrl within the
            # item 3.4 tolerance (t + 1 times it for the incremental task, whose ctrl carries
            # the previous step's rounding)
            k = (t + 1) if kind == "prev_clip" else 1
            e = judge_ctrl(test, got, r_nxt.data.ctrl, k * tol, "step %d ctrl W vs R" % t)
            offcpu["ctrl W vs R (judged)"] = max(offcpu.get("ctrl W vs R (judged)", 0.0), e)
        if kind == "prev_clip":
            ideal = np.clip(ideal + np.asarray(a, np.float64) * s,
                            np.float32(R._lowers).astype(np.float64),
                            np.float32(R._uppers).astype(np.float64))
            e = np.abs(got - ideal)
            test.assertTrue(bool(np.all(e <= (t + 1) * tol)),
                            "ctrl sequence step %d err %r" % (t, e.tolist()))
            seq_err = max(seq_err, float(e.max()))
        # 3.5 tree structure
        test.assertEqual(shapes(w_nxt), reset_tree, "step %d state tree" % t)
        w_st, r_st = w_nxt, r_nxt
    reading = dict(task=env_id, steps=len(acts), max_abs_da=max_da, max_da_over_delta=worst_ratio,
                   max_abs_ctrl_err=max_err, reflex_tol=REFLEX_CTRL_TOL,
                   within_reflex=max_err <= REFLEX_CTRL_TOL)
    if kind == "prev_clip":
        reading["max_abs_ctrl_seq_err"] = seq_err
    if not exact:
        reading["backend"] = jax.default_backend()
        reading["offcpu_max_abs_diff"] = offcpu
    if steps_print:
        print("\n  [humanoid parity] %s" % json.dumps(reading, sort_keys=True))
    return reading


# ======================================================================================
class TestHumanoidTable(unittest.TestCase):

    def test_the_seven_ids_and_their_table(self):
        from vmaxrl import envs_humanoid as H
        self.assertEqual(tuple(H.TASKS), IDS)
        self.assertEqual(H.SUFFIX, SUFFIX)
        for k, v in H.TASKS.items():
            self.assertEqual(v, EXPECTED[k][:5], k)
            self.assertEqual(H.native_id(k), EXPECTED[k][0])
            self.assertTrue(k.endswith(SUFFIX) and k[:-len(SUFFIX)] == EXPECTED[k][0])
            self.assertFalse(k.startswith(DISPATCH_PREFIXES), k)

    def test_the_playground_family_names_them(self):
        code = ("import vmaxrl.envs as E, vmaxrl.envs_humanoid as H;"
                "print(E.PlaygroundEnv.HUMANOID_TASKS == tuple(H.TASKS))")
        out = _run_py(code)
        if out.returncode and "No module named 'jax'" in out.stderr:
            self.skipTest("jax not installed")
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), "True")

    def test_import_has_no_simulator_side_effect(self):
        code = ("import sys, vmaxrl.envs_humanoid;"
                "print(sorted(m for m in ('jax', 'mujoco', 'mujoco_playground')"
                " if m in sys.modules))")
        out = _run_py(code)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), "[]")

    def test_offcpu_ctrl_judgement(self):
        """The off-CPU judgement of a ctrl (after reset, ruling item 13, and after a step): within
        action_scale * delta_j + ulp passes, beyond it fails; on synthetic numbers."""
        import numpy as np
        lo, hi, s = np.array([-np.pi, 0.0]), np.array([np.pi, 2.0]), 0.5
        ref = np.array([0.25, 1.0])
        tol = ctrl_tol(s, delta(lo, hi), lo, hi, ref)
        ulp = np.spacing(np.float32([np.pi, 2.0])).astype(np.float64)
        self.assertTrue(np.allclose(tol, s * delta(lo, hi) + ulp, rtol=0, atol=0))

        class T(unittest.TestCase):
            def runTest(self):
                pass
        t = T()
        self.assertEqual(judge_ctrl(t, ref + 0.5 * tol, ref, tol, "x"), float((0.5 * tol).max()))
        with self.assertRaises(AssertionError):
            judge_ctrl(t, ref + np.array([0.0, 2.0]) * tol, ref, tol, "x")

    def test_delta_bound(self):
        import numpy as np
        d = delta(np.array([-np.pi, 0.0]), np.array([np.pi, 2.0]))
        # M/d = pi / (2 pi) = 1/2 and 2/2 = 1
        self.assertTrue(np.allclose(d * 2.0 ** 24, [8.0 + 1.0, 8.0 + 2.0], rtol=1e-6))


@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
class TestWrapperUnit(unittest.TestCase):
    """The wrapper on a fake environment: no simulator is built."""

    class _Fake:
        def __init__(self, lo, hi, obs):
            import numpy as np

            class M:
                actuator_ctrlrange = np.stack([np.asarray(lo, np.float64),
                                               np.asarray(hi, np.float64)], 1)
            self.mj_model = M()
            self._obs = obs

        def reset(self, rng):
            from mujoco_playground._src import mjx_env
            import jax.numpy as jnp
            return mjx_env.State(data=None, obs=self._obs, reward=jnp.zeros(()),
                                 done=jnp.zeros(()), metrics={}, info={})

        def step(self, state, action):
            from mujoco_playground._src import mjx_env
            import jax.numpy as jnp
            return mjx_env.State(data=None, obs=self._obs, reward=jnp.zeros(()),
                                 done=jnp.zeros(()), metrics={}, info={"last_act": action})

    def _wrap(self, lo, hi, obs=None, obs_key=None, env_id=GATE):
        import jax.numpy as jnp
        from vmaxrl import envs_humanoid as H
        obs = jnp.zeros(3) if obs is None else obs
        return H._impl()(self._Fake(lo, hi, obs), env_id, obs_key)

    def test_inverse_within_the_bound_and_not_clipped(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        lo = np.array([-3.0892, -0.5236, -np.pi, 0.0, -2.0944])
        hi = np.array([2.6704, 0.5236, np.pi, 2.0, 0.0])
        W = self._wrap(lo, hi)
        self.assertFalse(W.native_pm1)
        lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)
        scale = lambda a: lo_j + (a + 1.0) * 0.5 * (hi_j - lo_j)  # noqa: E731 make_env's
        f = jax.jit(lambda a: W.native_action(scale(a)))
        dj = delta(lo, hi)
        rng = np.random.default_rng(0)
        for a in [np.full(5, v, np.float32) for v in (-1.0, 0.0, 1.0, 1e-9, -3e-8)] + [
                rng.uniform(-1, 1, 5).astype(np.float32) for _ in range(50)]:
            a1 = np.asarray(f(a), np.float64)
            self.assertTrue(bool(np.all(np.abs(a1 - a) <= dj)), (a, a1))
        # no clipping: an action outside [-1, 1] comes back outside
        self.assertGreater(float(np.asarray(f(np.full(5, 1.5, np.float32))).min()), 1.4)

    def test_pm1_ctrlrange_passes_through(self):
        import numpy as np
        W = self._wrap(np.full(3, -1.0), np.full(3, 1.0))
        self.assertTrue(W.native_pm1)
        u = np.array([0.3, -0.7, 1.0], np.float32)
        self.assertIs(W.native_action(u), u)

    def test_hi_not_above_lo_is_refused(self):
        import numpy as np
        with self.assertRaises(ValueError):
            self._wrap(np.array([-1.0, 0.5]), np.array([2.0, 0.5]))

    def test_dict_observation_keys_are_asserted(self):
        import jax
        import jax.numpy as jnp
        good = {"state": jnp.ones(4), "privileged_state": jnp.zeros(7)}
        W = self._wrap([-2.0], [3.0], obs=good, obs_key="state")
        st = W.reset(jax.random.PRNGKey(0))
        self.assertEqual(st.obs.shape, (4,))
        self.assertEqual(W.observation_size, 4)
        st2 = W.step(st, jnp.zeros(1))
        self.assertEqual(st2.obs.shape, (4,))
        bad = {"state": jnp.ones(4), "extra": jnp.zeros(2)}
        with self.assertRaises(ValueError):
            self._wrap([-2.0], [3.0], obs=bad, obs_key="state").reset(jax.random.PRNGKey(0))

    def test_flat_observation_is_left_alone(self):
        import jax
        import jax.numpy as jnp
        W = self._wrap([-2.0], [3.0], obs=jnp.ones(6), obs_key=None)
        self.assertEqual(W.reset(jax.random.PRNGKey(0)).obs.shape, (6,))
        self.assertEqual(W.observation_size, 6)
        self.assertIs(W._env, W.env)


@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
class TestRegistration(unittest.TestCase):
    """Item 3.6 (the native class half for every task is in check_task)."""

    def test_install_adds_new_ids_and_keeps_the_native_ones(self):
        from mujoco_playground._src import locomotion
        from vmaxrl import envs_humanoid as H
        self.addCleanup(_uninstall)
        _uninstall()
        natives = {EXPECTED[k][0]: (locomotion._envs[EXPECTED[k][0]],
                                    locomotion._cfgs[EXPECTED[k][0]]) for k in IDS}
        self.assertEqual(H.install(), list(IDS))
        self.assertEqual(H.install(), list(IDS))  # idempotent
        for nat, (ctor, cfg) in natives.items():
            self.assertIs(locomotion._envs[nat], ctor, nat)
            self.assertIs(locomotion._cfgs[nat], cfg, nat)
        self.assertTrue(set(IDS) <= set(locomotion.ALL_ENVS))
        for k in IDS:
            nat = EXPECTED[k][0]
            self.assertEqual(locomotion.get_default_config(k).to_dict(),
                             locomotion.get_default_config(nat).to_dict(), k)
            self.assertEqual(locomotion.get_default_config(k).episode_length, 1000)
            self.assertEqual(locomotion._envs[k].func, H._make)
            self.assertIs(locomotion._envs[k].args[1], locomotion._envs[nat])

    def test_registry_load_of_a_native_id_is_the_native_class(self):
        from mujoco_playground import registry as pg_registry
        from mujoco_playground._src import locomotion
        from vmaxrl import envs_humanoid as H
        self.addCleanup(_uninstall)
        H.install()
        R = pg_registry.load(EXPECTED[GATE][0])
        ctor = locomotion._envs[EXPECTED[GATE][0]]
        self.assertIs(type(R), getattr(ctor, "func", ctor))  # a functools.partial in 0.0.5
        W = pg_registry.load(GATE)
        self.assertEqual(type(W).__name__, "HumanoidViaMakeEnv")
        self.assertIs(type(W._env), type(R))


@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
@unittest.skipUnless(_bench_dir(), NEEDS_REF)
class TestGate(unittest.TestCase):
    """Item 3.8's named gate: items 3.1 to 3.7 on a task whose ctrlrange is not [-1, 1]."""

    def test_gate_task(self):
        r = check_task(self, GATE)
        self.assertEqual(r["steps"], 10)

    def test_action_cost_is_refused(self):
        _restore_registry(self)
        self.addCleanup(_uninstall)
        with self.assertRaises(ValueError):
            _family_env(GATE, action_cost=0.1)


@unittest.skipUnless(SLOW_ON, "slow layer: items 3.1 to 3.7 on all seven humanoid tasks; set "
                              "%s=1 to run" % SLOW_ENV)
@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
@unittest.skipUnless(_bench_dir(), NEEDS_REF)
class TestAllTasks(unittest.TestCase):

    def test_every_task(self):
        for env_id in IDS:
            with self.subTest(task=env_id):
                check_task(self, env_id)


# ======================================================================================
# programs and values (items 3.8 and 3.9)
# ======================================================================================
def family_programs(env_id):
    """{"reset", "step"}: sha256 of canonical() of the lowered text of the playground family's
    reset and step for env_id (the step holds make_env's scale and, for a new id, the wrapper)."""
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, HERE)
    from test_existing_programs_unchanged import canonical
    A = _family_env(env_id)
    key = jax.random.PRNGKey(0)
    st, _ = jax.eval_shape(A.reset, key)
    act = jax.ShapeDtypeStruct((A.specs()[1].shape[0],), jnp.float32)
    sha = lambda t: hashlib.sha256(canonical(t).encode()).hexdigest()  # noqa: E731
    return {"reset": sha(jax.jit(A.reset).lower(key).as_text()),
            "step": sha(jax.jit(A.step).lower(st, act).as_text())}


def wiring_values(env_id):
    """sha256 over the observation and reward bits of reset plus WIRING_STEPS steps."""
    import jax
    A = _family_env(env_id)
    reset, step = jax.jit(A.reset), jax.jit(A.step)
    st, obs = reset(jax.random.PRNGKey(0))
    seq = [obs]
    n = A.specs()[1].shape[0]
    for t in range(WIRING_STEPS):
        a = jax.random.uniform(jax.random.PRNGKey(10 + t), (n,), minval=-1.0, maxval=1.0)
        st, obs, rew, done, _ = step(st, a)
        seq += [obs, rew]
    return tree_sha(seq)


def _install_if_present():
    """install() when the tree under test has the module (the reference tree has not)."""
    try:
        from vmaxrl import envs_humanoid
    except ImportError:
        return False
    envs_humanoid.install()
    return True


def value_skip_reason(rec, key):
    import jax
    if jax.default_backend() == "cpu":
        here = processor()
        if not any(k.split("|")[0] == "cpu" and k.rsplit("|", 1)[-1] == here for k in rec):
            return ("[OTHER-CPU] values are pinned per processor model; none pinned for %r "
                    "(pinned for: %s)" % (here, sorted(rec)))
    return "[PIN no-record] no recorded values for %s" % key


@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
@unittest.skipUnless(_bench_dir(), NEEDS_REF)
class TestWiring(unittest.TestCase):
    """Item 3.8: the P3B tasks, run as they are, unchanged with the seven ids installed."""

    def setUp(self):
        _restore_registry(self)
        self.addCleanup(_uninstall)
        self.assertTrue(_install_if_present())

    def test_programs(self):
        rec = read_json(DATA).get("programs", {})
        key = record_key()
        if key not in rec or "wiring" not in rec[key]:
            self.skipTest("[PIN no-record] no recorded HumanoidWalk/Stand programs for %s" % key)
        for env_id in WIRING_IDS:
            got = family_programs(env_id)
            self.assertEqual(got, rec[key]["wiring"][env_id], env_id)
            print("\n  [humanoid wiring programs %s] reset %s... step %s..."
                  % (env_id, got["reset"][:12], got["step"][:12]))

    def test_values(self):
        rec = read_json(DATA).get("values", {})
        key = value_key()
        if key not in rec:
            self.skipTest(value_skip_reason(rec, key))
        for env_id in WIRING_IDS:
            got = wiring_values(env_id)
            self.assertEqual(got, rec[key][env_id], env_id)
            print("\n  [humanoid wiring values %s] %s... (%s)" % (env_id, got[:12], key))


@unittest.skipUnless(SLOW_ON, "slow layer: the seven new ids' programs; set %s=1 to run"
                     % SLOW_ENV)
@unittest.skipUnless(_have("mujoco_playground"), NEEDS_PG)
@unittest.skipUnless(_bench_dir(), NEEDS_REF)
class TestNewPrograms(unittest.TestCase):
    """Item 3.9: the seven new ids' reset and step programs, as recorded."""

    def test_programs(self):
        _restore_registry(self)
        self.addCleanup(_uninstall)
        rec = read_json(DATA).get("programs", {})
        key = record_key()
        if key not in rec or "new" not in rec[key]:
            self.skipTest("[PIN no-record] no recorded humanoid programs for %s" % key)
        for env_id in IDS:
            with self.subTest(task=env_id):
                self.assertEqual(family_programs(env_id), rec[key]["new"][env_id], env_id)


def record(part):
    """{"programs": {record_key: {part: ...}}} and, for wiring on CPU, the values pins."""
    import jax
    _install_if_present()
    if part == "wiring":
        out = {"programs": {record_key(): {"wiring": {e: family_programs(e)
                                                      for e in WIRING_IDS}}}}
        out["values"] = {value_key(): {e: wiring_values(e) for e in WIRING_IDS}}
    elif part == "new":
        out = {"programs": {record_key(): {"new": {e: family_programs(e) for e in IDS}}}}
    else:
        raise SystemExit("part must be wiring or new")
    out["recorded_with"] = {part: {"jax": jax.__version__, "backend": jax.default_backend(),
                                   "processor": processor(),
                                   "vmaxrl": os.path.dirname(
                                       sys.modules["vmaxrl"].__file__)}}
    return out


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--record":
        sys.path.insert(0, HERE)
        with open(sys.argv[3], "w", encoding="utf-8") as fh:
            json.dump(record(sys.argv[2]), fh, indent=1, sort_keys=True)
    else:
        unittest.main()
