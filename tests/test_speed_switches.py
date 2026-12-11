"""Work order SP2: the four speed switches, every one OFF by default, checked on CPU through
engine.run itself.

  GRID_RESET_GATE=1          (a) skip the batch reset when no environment of the grid ended
  GRID_PRESAMPLE=chain|fold  (b) draw the update loop's replay indices and keys before it
  GRID_UPDATE_UNROLL=U       (c) unroll the update loop by U
  GRID_WHILE_DOUBLE_BUFFERING=1  (c) an XLA flag (boot.configure; GPU only, nothing to run here)
  GRID_H1_DENSE_JACOBIAN=1   (d) h1-* environments step a DENSE-jacobian MJX model

What is checked, all on CPU, all bit for bit (threshold exactly 0):
  * which compiled programs a switch changes, and that it changes them (liveness): the
    lowered text of every top-level program, reduced by test_existing_programs_unchanged's
    canonical(), with the switch against without it;
  * the items that keep the numbers, (a) and (b) chain: switch on against switch off, every
    leaf of the final state (algorithm state, replay pool, environment states, observations,
    episode counters, return ring, telemetry, last metrics) over a run that has terminations,
    time-limit resets, iterations in which nothing ended, and several update calls;
  * the items that move the numbers, (b) fold and (c) unroll 2, 4, 8 (and (d) where the h1
    environment is installed): gate I with the switch on.  TWIN: two lanes with one seed are
    identical; NEIGHBOUR: lanes 0 and 1 do not move when lane 2 gets another seed; RERUN: the
    same configuration run twice is identical.  Each has a control showing it can see a
    difference.
The off state of every switch is test_existing_programs_unchanged.py's job.
Slow layer (VMAXRL_SLOW_GATES=1, where the h1 environment is installed): the reset gate on the real
h1-walk, 2 lanes x 4 environments, 160 iterations, sac and ppo, switch on against off bit for bit
(merge ruling 2026-10-06 18:49, section 1 item 2).

The environment is analytic and ends episodes rarely (state[0] > 0.6), with a 16-step limit,
so a grid has whole iterations in which nothing ends.  sac runs with a 256-step warm-up
instead of 10,000 (a wrapper; the update program is the adapter's own).  No timing.

EMPTY CHECKLIST IS FAIL: run via tests/run_tests.py.
"""
import contextlib
import hashlib
import importlib.util
import os
import shutil
import tempfile
import unittest

import numpy as np

try:
    import flax  # noqa: F401
    import optax  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

import jax
import jax.numpy as jnp

from vmaxrl import engine, exe_reuse, registry
from vmaxrl.api import LaneSpec, RunCfg, Spec
from vmaxrl.sinks import LocalDirSink

HERE = os.path.dirname(os.path.abspath(__file__))
OBS_DIM, ACT_DIM = 4, 2
ENVS = 32
EP_LEN = 16
ITERS = 24
WARMUP = 256
SWITCH_VARS = ("GRID_RESET_GATE", "GRID_PRESAMPLE", "GRID_UPDATE_UNROLL",
               "GRID_WHILE_DOUBLE_BUFFERING", "GRID_H1_DENSE_JACOBIAN")
PPO_HP = dict(n_envs=ENVS, rollout_len=8, hidden=(16, 16), n_epochs=1, n_minibatches=2)
# Work order SP2 makes its bit-level claims on CPU (spec section 1 item 3).  Off CPU two
# compiles of one program can already differ (the GEMM autotuner, boot.py), and a switch
# against no switch is two programs (worker rule 36b), so these classes do not run there.
CPU_ONLY = "bit-level claims of work order SP2 are made on CPU"


class _CpuOnly:
    """Skips the class off CPU; asks for the backend at run time, not at import."""

    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "cpu":
            raise unittest.SkipTest(CPU_ONLY)
        super().setUpClass()


def _canonical():
    spec = importlib.util.spec_from_file_location(
        "_sp2_programs", os.path.join(HERE, "test_existing_programs_unchanged.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.canonical


class _RareEndEnv:
    """Contracting dynamics; an episode ends when state[0] exceeds 0.6 (mostly on the first
    step after a reset, so after each time-limit boundary the ends die out within a few
    iterations and the grid then runs whole iterations with nothing ending)."""
    name = "toy_rare_end"
    backing = "device"
    truncation_semantics = "termination_only"

    def specs(self):
        return (Spec((OBS_DIM,)), Spec((ACT_DIM,), low=-1.0, high=1.0), EP_LEN, (-1.0, 1.0))

    def reset(self, rng):
        s = jax.random.uniform(rng, (OBS_DIM,), minval=-1.0, maxval=1.0)
        return s, s

    def step(self, state, action):
        a = jnp.zeros((OBS_DIM,)).at[:ACT_DIM].set(jnp.asarray(action, jnp.float32)[:ACT_DIM])
        nxt = jnp.tanh(0.9 * state + 0.1 * a)
        return nxt, nxt, -jnp.sum(nxt * nxt), (nxt[0] > 0.6).astype(jnp.float32), {}

    def describe(self):
        return "toy_rare_end"

    def per_env_rss_bytes(self):
        return None


class _ShortWarmup:
    """sac with a 256-step warm-up; every other attribute is the adapter's own."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def learning_starts(self, hp):
        return WARMUP


class _Capture:
    """Stands in for exe_reuse's store (engine.run wraps every top-level program with it):
    hashes each program's lowered text once, keeps each program's last outputs, and reads
    per iteration how many environments post_step reset."""

    def __init__(self, canonical):
        self.canonical = canonical
        self.programs, self.last, self.calls, self.resets = {}, {}, {}, []
        self.pool = None

    def wrap(self, f, name):
        def g(*a, **k):
            if name not in self.programs:
                self.programs[name] = hashlib.sha256(
                    self.canonical(f.lower(*a, **k).as_text()).encode()).hexdigest()
            out = f(*a, **k)
            self.calls[name] = self.calls.get(name, 0) + 1
            self.last[name] = out
            if name == "insert_grid":      # the update only reads the pool (work order DC1),
                self.pool = out            # so the live pool is the last insert's output
            if name == "post_step":
                self.resets.append(int(np.sum(np.asarray(out[5]) == 0)))
            return out
        return g

    def config(self):
        return {"enabled": False, "capture": True}

    def records(self):
        return {}


@contextlib.contextmanager
def _switches(**env):
    saved = {k: os.environ.get(k) for k in SWITCH_VARS}
    for k in SWITCH_VARS:
        os.environ.pop(k, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _algo(family):
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    try:
        registry.load_builtins(overwrite=True)
        return registry.get_algo(family)
    finally:
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)


def run(family, seeds, env=None, n_envs=ENVS, iters=ITERS, hp=None, **switches):
    """One engine.run; returns the final state split per lane, the grid-wide leaves, the
    program hashes and the receipts (update calls, resets per iteration, telemetry)."""
    algo = _ShortWarmup(_algo("sac")) if family == "sac" else _algo(family)
    if hp is None:
        hp = dict(target_ent_offset=1.0) if family == "sac" else dict(PPO_HP, n_envs=n_envs)
    env = env if env is not None else _RareEndEnv()
    cap = _Capture(_canonical())
    real = exe_reuse.from_option
    exe_reuse.from_option = lambda opt: cap
    root = tempfile.mkdtemp(prefix="vmaxrl_sp2_")
    try:
        with _switches(**switches):
            engine.run(algo, env, LaneSpec(seeds=list(seeds)),
                       RunCfg(total_steps=iters * n_envs, n_envs_per_lane=n_envs,
                              utd=4.0 / n_envs, eval_every=0, ckpt_policy="none",
                              log_every_iters=10 ** 6, allow_cpu=True),
                       LocalDirSink(os.path.join(root, "run"), engine_ver="sp2"),
                       hp=dict(hp), exe_reuse=True)
    finally:
        exe_reuse.from_option = real
        shutil.rmtree(root, ignore_errors=True)
    L = len(seeds)
    st, info = cap.last["mu"]
    pool = cap.pool
    (env_states, obs, _nobs, _rew, _term, steps_in_ep, ep_ret, ring, ring_pos, rew_acc,
     sem_acc) = cap.last["post_step"]
    host = lambda t: jax.tree.map(np.asarray, t)
    per_lane = host(dict(state=st, pool=pool, info=info, ring=ring, ring_pos=ring_pos,
                         rew_acc=rew_acc))
    flat = host(dict(env=env_states, obs=obs, steps_in_ep=steps_in_ep, ep_ret=ep_ret))
    per_lane.update(jax.tree.map(lambda x: x.reshape((L, x.shape[0] // L) + x.shape[1:]), flat))
    return dict(lanes=per_lane, grid=dict(sem_acc=np.asarray(sem_acc)),
                programs=dict(cap.programs), mu_calls=cap.calls.get("mu", 0),
                resets=list(cap.resets))


def maxdiff(a, b):
    """Worst absolute difference over two pytrees; integers compared as integers."""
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
        elif x.dtype.kind == "b":
            d = float(np.any(x != y))
        else:
            d = np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))
        worst = max(worst, float(d))
    return worst


def lane(r, k):
    return jax.tree.map(lambda x: x[k], r["lanes"])


def changed_programs(a, b):
    return sorted(n for n in a["programs"] if a["programs"][n] != b["programs"].get(n))


_MEMO = {}


def memo(key, fn):
    if key not in _MEMO:
        _MEMO[key] = fn()
    return _MEMO[key]


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed (sac's and ppo's dependencies)")
class TestSameBitsItems(_CpuOnly, unittest.TestCase):
    """(a) reset gate (sac and ppo) and (b) presample 'chain': switch on == switch off."""

    def _receipts(self, r, family):
        sem = [int(x) for x in r["grid"]["sem_acc"]]
        quiet = sum(1 for n in r["resets"] if n == 0)
        print("\n  [%s] iterations=%d  with resets=%d  with none=%d  update calls=%d  "
              "telemetry[boundaries, done@boundary, done, nan, mismatch]=%s"
              % (family, len(r["resets"]), len(r["resets"]) - quiet, quiet, r["mu_calls"], sem))
        self.assertGreater(sem[0], 0, "no time-limit boundary was reached: vacuous")
        self.assertGreater(sem[2], 0, "no environment terminated: vacuous")
        self.assertGreater(quiet, 0, "every iteration reset something: the gate never skips")
        self.assertGreater(len(r["resets"]) - quiet, 0, "nothing was ever reset: vacuous")
        self.assertGreaterEqual(r["mu_calls"], 2, "fewer than two update calls")

    def _same(self, family, **sw):
        off = memo((family, "off", (0, 1)), lambda: run(family, [0, 1]))
        on = run(family, [0, 1], **sw)
        self._receipts(on, family)
        ch = changed_programs(off, on)
        d = max(maxdiff(off["lanes"], on["lanes"]), maxdiff(off["grid"], on["grid"]))
        print("  [%s %s] programs changed: %s; on vs off over every state leaf: maxdiff=%r"
              % (family, sw, ch, d))
        self.assertEqual(off["resets"], on["resets"])
        return ch, d

    def test_a_reset_gate_sac(self):
        ch, d = self._same("sac", GRID_RESET_GATE=1)
        self.assertEqual(ch, ["post_step"])
        self.assertEqual(d, 0.0)

    def test_a_reset_gate_ppo(self):
        ch, d = self._same("ppo", GRID_RESET_GATE=1)
        self.assertEqual(ch, ["post_step"])
        self.assertEqual(d, 0.0)

    def test_b_presample_chain_sac(self):
        ch, d = self._same("sac", GRID_PRESAMPLE="chain")
        self.assertEqual(ch, ["mu"])
        self.assertEqual(d, 0.0)

    def test_b_presample_chain_sac_frozen_alpha(self):
        """IA1's freeze_alpha through engine.run: chain still keeps every bit (ruling
        ANSWER_2; before it, update_presampled tuned the temperature regardless)."""
        hp = dict(target_ent_offset=1.0, freeze_alpha=True, init_alpha=0.2)
        off = run("sac", [0, 1], hp=hp)
        on = run("sac", [0, 1], hp=hp, GRID_PRESAMPLE="chain")
        self._receipts(on, "sac")
        self.assertEqual(changed_programs(off, on), ["mu"])
        self.assertEqual(maxdiff(off["lanes"], on["lanes"]), 0.0)
        self.assertEqual(maxdiff(off["grid"], on["grid"]), 0.0)
        aux = np.asarray(on["lanes"]["state"].aux_param)
        self.assertTrue(np.all(aux == np.float32(np.log(0.2))), aux)

    def test_b_presample_is_not_applied_to_ppo(self):
        off = memo(("ppo", "off", (0, 1)), lambda: run("ppo", [0, 1]))
        on = run("ppo", [0, 1], GRID_PRESAMPLE="chain")
        self.assertEqual(changed_programs(off, on), [])
        self.assertEqual(maxdiff(off["lanes"], on["lanes"]), 0.0)


class _GateI(_CpuOnly):
    """Gate I with a switch on: TWIN, NEIGHBOUR and RERUN, each with its control."""
    family = "sac"
    switches = {}
    expect_changed = ()

    def _runs(self):
        key = (self.family, tuple(sorted(self.switches.items())))
        return memo(key + ("A",), lambda: run(self.family, [7, 7, 3], **self.switches)), \
            memo(key + ("B",), lambda: run(self.family, [7, 7, 5], **self.switches)), \
            memo(key + ("A2",), lambda: run(self.family, [7, 7, 3], **self.switches))

    def test_switch_changes_the_expected_programs(self):
        off = memo((self.family, "off", (7, 7, 3)), lambda: run(self.family, [7, 7, 3]))
        a = self._runs()[0]
        ch = changed_programs(off, a)
        d = maxdiff(off["lanes"], a["lanes"])
        print("\n  [%s %s] programs changed: %s; on vs off, every state leaf: maxdiff=%r "
              "(recorded, not judged)" % (self.family, self.switches, ch, d))
        self.assertEqual(ch, sorted(self.expect_changed))

    def test_twin(self):
        a = self._runs()[0]
        d = maxdiff(lane(a, 0), lane(a, 1))
        ctrl = maxdiff(lane(a, 0), lane(a, 2))
        print("\n  [%s %s] TWIN lanes 0/1: maxdiff=%r; control lane 0 vs 2 (other seed): %r"
              % (self.family, self.switches, d, ctrl))
        self.assertGreater(ctrl, 0.0, "seeds 7 and 3 gave identical lanes: vacuous")
        self.assertEqual(d, 0.0)

    def test_neighbour(self):
        a, b, _ = self._runs()
        d = max(maxdiff(lane(a, 0), lane(b, 0)), maxdiff(lane(a, 1), lane(b, 1)))
        ctrl = maxdiff(lane(a, 2), lane(b, 2))
        print("\n  [%s %s] NEIGHBOUR lanes 0,1 with lane 2 at seed 3 vs 5: maxdiff=%r; "
              "control lane 2: %r" % (self.family, self.switches, d, ctrl))
        self.assertGreater(ctrl, 0.0, "the replaced neighbour did not change: vacuous")
        self.assertEqual(d, 0.0)

    def test_rerun(self):
        a, b, a2 = self._runs()
        d = max(maxdiff(a["lanes"], a2["lanes"]), maxdiff(a["grid"], a2["grid"]))
        ctrl = maxdiff(a["grid"], b["grid"]) + maxdiff(lane(a, 2), lane(b, 2))
        print("\n  [%s %s] RERUN same configuration twice: maxdiff=%r; control (other "
              "configuration): %r" % (self.family, self.switches, d, ctrl))
        self.assertGreater(ctrl, 0.0)
        self.assertEqual(d, 0.0)


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestGateIPresampleFold(_GateI, unittest.TestCase):
    switches = dict(GRID_PRESAMPLE="fold")
    expect_changed = ("mu",)


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestGateIUnroll2(_GateI, unittest.TestCase):
    switches = dict(GRID_UPDATE_UNROLL=2)
    expect_changed = ("mu",)


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestGateIUnroll4(_GateI, unittest.TestCase):
    switches = dict(GRID_UPDATE_UNROLL=4)
    expect_changed = ("mu",)


@unittest.skipUnless(HAVE_DEPS, "flax/optax not installed")
class TestGateIUnroll8(_GateI, unittest.TestCase):
    switches = dict(GRID_UPDATE_UNROLL=8)
    expect_changed = ("mu",)


def _have_h1():
    """train_bench, the h1 mainline it loads (MAINLINE_DIR next to GRID_BENCH_DIR) and mjx."""
    try:
        from vmaxrl import envs as _envs  # noqa: F401  (puts GRID_BENCH_DIR on sys.path)
        import train_bench
        from mujoco import mjx  # noqa: F401
        return os.path.isfile(os.path.join(train_bench.MAINLINE_DIR, "mjx_env_multitask.py"))
    except Exception:
        return False


SLOW_ON = os.environ.get("VMAXRL_SLOW_GATES", "") not in ("", "0", "no", "false")


@unittest.skipUnless(HAVE_DEPS and _have_h1(), "[NEEDS h1-tree] the h1 environment "
                     "(GRID_BENCH_DIR's train_bench and mujoco.mjx) is not installed here")
class TestGateIDenseJacobianH1(_GateI, unittest.TestCase):
    """(d) on h1-walk with ppo (small networks, 4 environments per lane): gate I with the
    MJX model's jacobian DENSE.  Only the environment's programs may change."""
    family = "ppo"
    switches = dict(GRID_H1_DENSE_JACOBIAN=1)

    def _runs(self):
        key = ("h1", tuple(sorted(self.switches.items())))
        return memo(key + ("A",), lambda: self._run([7, 7, 3], **self.switches)), \
            memo(key + ("B",), lambda: self._run([7, 7, 5], **self.switches)), \
            memo(key + ("A2",), lambda: self._run([7, 7, 3], **self.switches))

    def _run(self, seeds, **sw):
        with _switches(**sw):
            env = _env_h1()
        return run("ppo", seeds, env=env, n_envs=4, iters=8,
                   hp=dict(PPO_HP, n_envs=4, rollout_len=4), **sw)

    def test_switch_changes_the_expected_programs(self):
        off = memo(("h1", "off", (7, 7, 3)), lambda: self._run([7, 7, 3]))
        a = self._runs()[0]
        ch = changed_programs(off, a)
        # the MJX state itself has another shape (dense mass matrix nv x nv against the sparse
        # one), so on against off is read on the algorithm's leaves and the observations
        keys = ("state", "pool", "info", "obs", "ring", "ep_ret", "steps_in_ep")
        d = maxdiff({k: off["lanes"][k] for k in keys}, {k: a["lanes"][k] for k in keys})
        print("\n  [h1-walk %s] programs changed: %s; on vs off, algorithm state, pool, metrics, "
              "observations and episode counters: maxdiff=%r (recorded, not judged)"
              % (self.switches, ch, d))
        self.assertIn("batch_step", ch)
        self.assertIn("batch_reset", ch)
        self.assertNotIn("mu", ch)


@unittest.skipUnless(HAVE_DEPS and SLOW_ON and _have_h1(), "[NEEDS h1-tree] slow layer "
                     "(VMAXRL_SLOW_GATES=1) with the h1 environment installed")
class TestResetGateH1Slow(_CpuOnly, unittest.TestCase):
    """(a) on the real h1-walk (ruling 2026-10-06 18:49, section 1 item 2; the reader's spot
    check 2): CPU, 2 lanes x 4 environments, 160 iterations, GRID_RESET_GATE=1 against off,
    every state leaf bit for bit; sac (256-step warm-up, 4 updates per call) and ppo (small)."""

    def _same(self, family, hp):
        off = run(family, [0, 1], env=_env_h1(), n_envs=4, iters=160, hp=hp)
        on = run(family, [0, 1], env=_env_h1(), n_envs=4, iters=160, hp=hp, GRID_RESET_GATE=1)
        sem = [int(x) for x in on["grid"]["sem_acc"]]
        quiet = sum(1 for n in on["resets"] if n == 0)
        ch = changed_programs(off, on)
        d = max(maxdiff(off["lanes"], on["lanes"]), maxdiff(off["grid"], on["grid"]))
        print("\n  [h1-walk %s] iterations=%d  with resets=%d  with none=%d  update calls=%d  "
              "telemetry=%s; programs changed: %s; on vs off over every state leaf: maxdiff=%r"
              % (family, len(on["resets"]), len(on["resets"]) - quiet, quiet, on["mu_calls"],
                 sem, ch, d))
        self.assertGreater(sem[2], 0, "no environment ended: vacuous")
        self.assertGreater(quiet, 0, "every iteration reset something: the gate never skips")
        self.assertGreater(len(on["resets"]) - quiet, 0, "nothing was ever reset: vacuous")
        self.assertGreaterEqual(on["mu_calls"], 2, "fewer than two update calls")
        self.assertEqual(off["resets"], on["resets"])
        self.assertEqual(ch, ["post_step"])
        self.assertEqual(d, 0.0)

    def test_sac(self):
        self._same("sac", dict(target_ent_offset=1.0))

    def test_ppo(self):
        self._same("ppo", dict(PPO_HP, n_envs=4, rollout_len=8))


def _env_h1():
    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    try:
        registry.load_builtins(overwrite=True)
        return registry.get_env("playground", env_id="h1-walk")
    finally:
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)


class TestSwitchParsing(unittest.TestCase):
    """The switches read their environment variables strictly, and unset means off."""

    def test_default_is_off(self):
        with _switches():
            self.assertEqual(engine.speed_switches(),
                             dict(reset_gate=False, presample=None, update_unroll=1))

    def test_values(self):
        with _switches(GRID_RESET_GATE=1, GRID_PRESAMPLE="fold", GRID_UPDATE_UNROLL=4):
            self.assertEqual(engine.speed_switches(),
                             dict(reset_gate=True, presample="fold", update_unroll=4))
        with _switches(GRID_RESET_GATE=0, GRID_PRESAMPLE="0"):
            self.assertEqual(engine.speed_switches(),
                             dict(reset_gate=False, presample=None, update_unroll=1))

    def test_bad_values_refuse(self):
        for bad in (dict(GRID_PRESAMPLE="yes"), dict(GRID_UPDATE_UNROLL=0),
                    dict(GRID_UPDATE_UNROLL="two")):
            with _switches(**bad):
                with self.assertRaises(ValueError):
                    engine.speed_switches()

    def test_double_buffering_flag_only_when_asked(self):
        """In a fresh interpreter (configure() writes os.environ), as test_boot_gpu_memory."""
        import subprocess
        import sys
        code = ("from vmaxrl import boot\n"
                "print(int(boot.WHILE_DOUBLE_BUFFERING in boot.configure()['xla_flags'].split()))")
        src = os.path.join(os.path.dirname(HERE), "src")
        for ask, want in ((None, "0"), ("1", "1"), ("0", "0")):
            env = {k: v for k, v in os.environ.items()
                   if k not in SWITCH_VARS and k != "XLA_FLAGS"}
            env.update(PYTHONPATH=os.pathsep.join([src] + ([env["PYTHONPATH"]]
                                                           if env.get("PYTHONPATH") else [])),
                       PYTHONDONTWRITEBYTECODE="1", GRID_BOOT_QUIET="1", GRID_CACHE_SEED="0",
                       GRID_CACHE_DIR=tempfile.mkdtemp(prefix="vmaxrl_sp2_cache_"))
            if ask is not None:
                env["GRID_WHILE_DOUBLE_BUFFERING"] = ask
            try:
                p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                   text=True)
            finally:
                shutil.rmtree(env["GRID_CACHE_DIR"], ignore_errors=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertEqual(p.stdout.strip().splitlines()[-1], want, (ask, p.stdout))


if __name__ == "__main__":
    unittest.main(verbosity=2)
