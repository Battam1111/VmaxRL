"""envs: importing the reference bench does not change the process environment (ER1).

The bench's train_bench.py writes three variables when imported: XLA_FLAGS (overwritten,
line 26), XLA_PYTHON_CLIENT_PREALLOCATE (set, line 27), JAX_COMPILATION_CACHE_DIR
(setdefault, line 33), and the same import creates the jax backend (bench_algos.py line 42),
so XLA reads XLA_FLAGS before the import is over.  envs._import_train_bench() therefore
ignores writes and deletions of these three keys through os.environ while it imports the bench
(ruling RULING_1 of work order ER1, option A).  Every case runs in a fresh process.

With a stand-in train_bench.py on GRID_BENCH_DIR (no private tree needed):

  TestStandInBench
  * test c of the work order: os.environ is the same before and after, through the three
    entry points (_import_train_bench, PlaygroundEnv, register) and for three presets (all
    three set, all absent, mixed); the C environment XLA reads (getenv) agrees; the bench saw
    the caller's values, not its own.  PlaygroundEnv calls boot.configure() first (RULING_2
    item 1), so for it "the caller's values" are the ones boot.configure() leaves, and the
    case runs it in the CLI's order, configure() and then the construction; a second
    configure() changes nothing;
  * control: the same stand-in imported WITHOUT the package does change the environment, so
    the cases above cannot pass because the stand-in wrote nothing;
  * setdefault, update, del, pop, popitem and clear of the three keys are ignored, reads are
    not, and other keys are written and deleted as usual (ruling item 1);
  * an import that raises half way: os.environ is the same object of the same class
    afterwards, every variable as before, in os.environ and in getenv (ruling item 1).

  TestDirectConstruction (RULING_2 item 1; needs jax for the readbacks from XLA)
  * constructing PlaygroundEnv with no configure() first leaves the same environment as the
    CLI's import (vmaxrl.cli), preallocation "false" in os.environ and in getenv, and XLA
    reads back the same command-buffer set and autotune level, with and without user flags;
  * configure() a second time returns what the first decided and writes nothing;
  * when jax created its backend before the construction, the construction says so: a
    RuntimeWarning carrying 设置来不及生效, and "settings_too_late" in what configure() decided.

With the real bench (GRID_BENCH_DIR the private h1 tree; skipped with [NEEDS h1-tree]
otherwise), the readbacks come from XLA (boot.pin_numerics(strict=False) and the raw
DebugOptions fields), never from os.environ:

  TestRealBench
  * test a: after constructing PlaygroundEnv directly, the flags the user put in XLA_FLAGS
    are in force, with and without boot.configure() first; the jax backend did not exist yet
    when the construction started, so the bench's import is where it was created;
  * test b: registering the environments before the algorithms gives the same flags in
    force, field by field, as load_builtins()'s order;
  * the bench's import changes no variable except the three (ruling item 2), and with the
    package's import it changes none.

Everything here runs on CPU: the DebugOptions fields read back are the same on every
platform (the command-buffer field 258 and the autotune level 123 included).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")

KEYS = ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_COMPILATION_CACHE_DIR")

_GBD = os.environ.get("GRID_BENCH_DIR") or ""
HAVE_H1 = bool(_GBD) and all(os.path.isfile(p) for p in (
    os.path.join(_GBD, "train_bench.py"),
    os.path.join(_GBD, "bench_algos.py"),
    os.path.join(os.path.dirname(os.path.abspath(_GBD)), "jax_training", "mjx_env_multitask.py")))
WHY_NO_H1 = ("[NEEDS h1-tree] GRID_BENCH_DIR is not set or is not the private h1 tree "
             "(train_bench.py, bench_algos.py, ../jax_training/mjx_env_multitask.py): the real "
             "bench cannot be imported")

# The three writes of the real train_bench.py, lines 26, 27 and 33.
_WRITES = r'''
import os
os.environ['XLA_FLAGS'] = '--xla_gpu_enable_command_buffer='
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', '/er1/bench_cache')
KEYS = ('XLA_FLAGS', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'JAX_COMPILATION_CACHE_DIR')
SEEN = {k: os.environ.get(k) for k in KEYS}
'''

_MAKE_ENV = r'''

class _Env:
    pass


def make_env(env_id, gym_backend="mjx", action_cost=0.0):
    return _Env(), {}, 10, None, 3, 1
'''

STAND_INS = {
    "faithful": _WRITES + _MAKE_ENV,
    "raise": _WRITES + "\nraise RuntimeError('er1 stand-in: import failed half way')\n",
    "ops": _WRITES + r'''
OPS = {}
OPS["get_flags"] = os.environ.get('XLA_FLAGS')
OPS["in_prealloc"] = 'XLA_PYTHON_CLIENT_PREALLOCATE' in os.environ
OPS["setdefault"] = os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.update({'XLA_FLAGS': 'x', 'JAX_COMPILATION_CACHE_DIR': 'y', 'ER1_OTHER_A': 'a'})
os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE='z')
OPS["other_a_after_update"] = os.environ.get('ER1_OTHER_A')
for k in KEYS:
    try:
        del os.environ[k]
        OPS["del_" + k] = "no error"
    except KeyError:
        OPS["del_" + k] = "KeyError"
OPS["pop_flags"] = os.environ.pop('XLA_FLAGS', '<absent>')
OPS["pop_cache"] = os.environ.pop('JAX_COMPILATION_CACHE_DIR', '<absent>')
os.environ['ER1_OTHER_B'] = 'b'
OPS["other_b_set"] = os.environ.get('ER1_OTHER_B')
del os.environ['ER1_OTHER_B']
OPS["other_b_deleted"] = 'ER1_OTHER_B' not in os.environ
OPS["pop_other_a"] = os.environ.pop('ER1_OTHER_A')
OPS["after"] = {k: os.environ.get(k) for k in KEYS}
''' + _MAKE_ENV,
    "clear": _WRITES + r'''
os.environ.clear()
LEFT = sorted(os.environ)
''' + _MAKE_ENV,
}

CHILD = r'''
import ctypes, json, os, sys
KEYS = ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_COMPILATION_CACHE_DIR")
def c_env():
    try:
        g = ctypes.CDLL(None).getenv
    except Exception:
        return None
    g.restype = ctypes.c_char_p
    out = {}
    for k in KEYS:
        v = g(k.encode())
        out[k] = None if v is None else v.decode()
    return out
entry = sys.argv[1]
if entry == "plain":
    sys.path.insert(0, os.environ["GRID_BENCH_DIR"])
else:
    from vmaxrl import envs
configured = None
if entry == "construct":
    # the CLI's order: configure() first (cli.py, at import), then the construction, whose
    # own configure() call must then change nothing
    from vmaxrl import boot
    boot.configure()
    configured = {k: os.environ.get(k) for k in KEYS}
env_obj, env_cls = os.environ, type(os.environ)
before = dict(os.environ)
error = None
try:
    if entry in ("import", "plain"):
        if entry == "import":
            envs._import_train_bench()
        else:
            import train_bench
    elif entry == "construct":
        envs.PlaygroundEnv("er1-fake")
    elif entry == "construct_bare":
        envs.PlaygroundEnv("er1-fake")
    else:
        problems = envs.register(overwrite=True)
        if "playground" in problems:
            error = "register: " + problems["playground"]
except Exception as e:
    error = repr(e)
tb = sys.modules.get("train_bench")
print(json.dumps({"before": before, "after": dict(os.environ), "c_after": c_env(),
                  "same_object": os.environ is env_obj,
                  "same_class": type(os.environ) is env_cls,
                  "class_name": type(os.environ).__name__, "error": error,
                  "bench_saw": getattr(tb, "SEEN", None), "ops": getattr(tb, "OPS", None),
                  "left": getattr(tb, "LEFT", None), "configured": configured}))
'''


def _base_env(preset, bench_dir):
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env["PYTHONPATH"] = os.pathsep.join([SRC] + ([env["PYTHONPATH"]]
                                                 if env.get("PYTHONPATH") else []))
    env.update(PYTHONDONTWRITEBYTECODE="1", GRID_BOOT_QUIET="1", GRID_CACHE_SEED="0",
               JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    if bench_dir is not None:
        env["GRID_BENCH_DIR"] = bench_dir
    env.update(preset)
    return env


def _run(code, args, env):
    p = subprocess.run([sys.executable, "-c", code] + list(args), env=env,
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError("child failed (rc %d):\n%s%s" % (p.returncode, p.stdout[-3000:],
                                                              p.stderr[-3000:]))
    return json.loads(p.stdout.strip().splitlines()[-1])


ALL_SET = {"XLA_FLAGS": "--xla_gpu_enable_command_buffer=FUSION,CUBLAS "
                        "--xla_gpu_autotune_level=0",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
           "JAX_COMPILATION_CACHE_DIR": "/er1/user_cache"}
MIXED = {"XLA_FLAGS": "--xla_gpu_autotune_level=0",
         "JAX_COMPILATION_CACHE_DIR": "/er1/user_cache"}


class TestStandInBench(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dirs = {}
        for mode, text in STAND_INS.items():
            d = os.path.join(cls.tmp.name, mode)
            os.mkdir(d)
            with open(os.path.join(d, "train_bench.py"), "wb") as f:
                f.write(text.encode("utf-8"))
            cls.dirs[mode] = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def child(self, entry, preset, mode="faithful"):
        return _run(CHILD, [entry], _base_env(preset, self.dirs[mode]))

    def check_unchanged(self, r, preset):
        expect = r["configured"] if r["configured"] is not None else preset
        self.assertTrue(r["same_object"])
        self.assertTrue(r["same_class"], r["class_name"])
        self.assertEqual(r["after"], r["before"])
        for k in KEYS:
            self.assertEqual(r["after"].get(k), expect.get(k), k)
            if r["c_after"] is not None:
                self.assertEqual(r["c_after"][k], expect.get(k), k)

    def check(self, preset):
        for entry in ("import", "construct", "register"):
            with self.subTest(entry=entry, preset=sorted(preset)):
                r = self.child(entry, preset)
                self.assertIsNone(r["error"])
                self.check_unchanged(r, preset)
                expect = r["configured"] if r["configured"] is not None else preset
                # the bench read the caller's values right after its own writes
                self.assertEqual(r["bench_saw"], {k: expect.get(k) for k in KEYS})
                if entry == "construct":
                    # configure() did write (preallocation at least), so "unchanged" above
                    # is the construction's second configure() changing nothing
                    self.assertEqual(r["configured"]["XLA_PYTHON_CLIENT_PREALLOCATE"],
                                     preset.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false"))

    def test_all_set(self):
        self.check(ALL_SET)

    def test_all_absent(self):
        self.check({})

    def test_mixed(self):
        self.check(MIXED)

    def test_control_the_stand_in_does_write_without_the_package(self):
        r = self.child("plain", MIXED)
        self.assertIsNone(r["error"])
        self.assertEqual(r["after"]["XLA_FLAGS"], "--xla_gpu_enable_command_buffer=")
        self.assertEqual(r["after"]["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
        self.assertEqual(r["after"]["JAX_COMPILATION_CACHE_DIR"], "/er1/user_cache")
        r = self.child("plain", {})
        self.assertEqual(r["after"]["JAX_COMPILATION_CACHE_DIR"], "/er1/bench_cache")
        self.assertEqual(r["bench_saw"]["JAX_COMPILATION_CACHE_DIR"], "/er1/bench_cache")

    def test_every_write_and_deletion_of_the_three_keys_is_ignored(self):
        for preset in (ALL_SET, {}, MIXED):
            with self.subTest(preset=sorted(preset)):
                r = self.child("import", preset, mode="ops")
                self.assertIsNone(r["error"])
                self.check_unchanged(r, preset)
                ops = r["ops"]
                self.assertEqual(ops["get_flags"], preset.get("XLA_FLAGS"))
                self.assertEqual(ops["in_prealloc"], "XLA_PYTHON_CLIENT_PREALLOCATE" in preset)
                self.assertEqual(ops["setdefault"],
                                 preset.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false"))
                self.assertEqual(ops["other_a_after_update"], "a")
                for k in KEYS:
                    self.assertEqual(ops["del_" + k], "no error", k)
                self.assertEqual(ops["pop_flags"], preset.get("XLA_FLAGS", "<absent>"))
                self.assertEqual(ops["pop_cache"],
                                 preset.get("JAX_COMPILATION_CACHE_DIR", "<absent>"))
                self.assertEqual(ops["other_b_set"], "b")
                self.assertTrue(ops["other_b_deleted"])
                self.assertEqual(ops["pop_other_a"], "a")
                self.assertEqual(ops["after"], {k: preset.get(k) for k in KEYS})

    def test_clear_ends_and_keeps_only_the_three_keys(self):
        r = self.child("import", ALL_SET, mode="clear")
        self.assertIsNone(r["error"])
        self.assertEqual(r["left"], sorted(KEYS))
        self.assertTrue(r["same_object"])
        self.assertTrue(r["same_class"], r["class_name"])

    def test_an_import_that_raises_restores_os_environ(self):
        for entry in ("import", "construct", "register"):
            for preset in (ALL_SET, {}):
                with self.subTest(entry=entry, preset=sorted(preset)):
                    r = self.child(entry, preset, mode="raise")
                    self.assertIn("import failed half way", r["error"] or "")
                    self.check_unchanged(r, preset)


def _have_jax():
    import importlib.util
    return importlib.util.find_spec("jax") is not None


CHILD_DIRECT = r"""
import ctypes, json, os, sys, warnings
KEYS = ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_COMPILATION_CACHE_DIR")
def c_get(k):
    g = ctypes.CDLL(None).getenv
    g.restype = ctypes.c_char_p
    v = g(k.encode())
    return None if v is None else v.decode()
how = sys.argv[1]
from vmaxrl import boot
second = None
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    if how == "cli":
        import vmaxrl.cli
    elif how == "twice":
        first = boot.configure()
        env1 = dict(os.environ)
        second = boot.configure(bench_dir="/er1/another_bench")
        second = {"equal": second == first, "env_equal": dict(os.environ) == env1}
    else:
        from vmaxrl import envs
        if how == "backend_first":
            import jax
            jax.devices()
        envs.PlaygroundEnv("er1-fake")
import jax, jax.numpy as jnp
jax.block_until_ready(jax.jit(lambda x: (x * 2).sum())(jnp.ones((4,))))
fields, _ = boot._debug_option_fields()
print(json.dumps({
    "env": {k: os.environ.get(k) for k in KEYS},
    "c_env": {k: c_get(k) for k in KEYS},
    "cb": boot._read_effective(258, boot.ENUM_LIST, fields),
    "autotune": boot._read_effective(123, boot.INT, fields),
    "decided_too_late": (boot._DECIDED or {}).get("settings_too_late"),
    "decided_reason": (boot._DECIDED or {}).get("settings_too_late_reason"),
    "warnings": [[w.category.__name__, str(w.message)] for w in caught],
    "second": second}))
"""


@unittest.skipUnless(_have_jax(), "jax not installed")
class TestDirectConstruction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bench = os.path.join(cls.tmp.name, "faithful")
        os.mkdir(cls.bench)
        with open(os.path.join(cls.bench, "train_bench.py"), "wb") as f:
            f.write(STAND_INS["faithful"].encode("utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def child(self, how, preset):
        return _run(CHILD_DIRECT, [how], _base_env(preset, self.bench))

    def test_bare_construction_gets_the_cli_defaults(self):
        for preset in ({}, MIXED):
            with self.subTest(preset=sorted(preset)):
                bare = self.child("bare", preset)
                cli = self.child("cli", preset)
                self.assertEqual(bare["env"], cli["env"])
                self.assertEqual(bare["c_env"], bare["env"])
                self.assertEqual(bare["env"]["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
                self.assertEqual(bare["cb"], cli["cb"])
                self.assertEqual(bare["autotune"], cli["autotune"])
                self.assertFalse(bare["decided_too_late"])
                self.assertFalse(any("设置来不及生效" in m for _, m in bare["warnings"]))
                if preset:
                    self.assertEqual(bare["autotune"], 0)        # the user's MIXED flag
                else:
                    self.assertEqual(bare["autotune"], 0)        # boot's own pin
                    self.assertNotEqual(bare["cb"], [])          # boot's own set is on

    def test_configure_twice_changes_nothing(self):
        r = self.child("twice", {})
        self.assertEqual(r["second"], {"equal": True, "env_equal": True})

    def test_backend_first_is_reported(self):
        r = self.child("backend_first", {})
        self.assertTrue(r["decided_too_late"])
        self.assertIn("设置来不及生效", r["decided_reason"] or "")
        self.assertIn(["RuntimeWarning", r["decided_reason"]], r["warnings"])


READBACK = r'''
def readback():
    import jax, jax.numpy as jnp
    from vmaxrl import boot
    jax.block_until_ready(jax.jit(lambda x: jnp.tanh(x @ x.T).sum())(jnp.ones((8, 8))))
    m = boot.pin_numerics(strict=False, quiet=True)
    fields, exposed = boot._debug_option_fields()
    del exposed
    raw = {}
    for fno, (wt, v) in sorted(fields.items()):
        raw[str(fno)] = [wt, v.hex() if isinstance(v, bytes) else v]
    return {"cb": boot._read_effective(258, boot.ENUM_LIST, fields),
            "autotune": boot._read_effective(123, boot.INT, fields),
            "effective": m.get("effective"), "violations": m.get("violations"),
            "raw": raw, "bench_imported": "train_bench" in sys.modules}
'''

CHILD_A = r'''
import json, os, sys
''' + READBACK + r'''
configure = sys.argv[1] == "configure"
from vmaxrl import boot
if configure:
    boot.configure()
import jax
from vmaxrl import envs
before = boot._backends_initialized()
envs.PlaygroundEnv("h1-walk", gym_backend="mjx")
out = readback()
out["backend_before_construct"] = before
print(json.dumps(out))
'''

CHILD_B = r'''
import json, os, sys
''' + READBACK + r'''
order = sys.argv[1]
from vmaxrl import boot
boot.configure()
import jax
from vmaxrl import registry
before = boot._backends_initialized()
if order == "normal":
    registry.load_builtins()
else:
    from vmaxrl import algos, envs, shipped
    p = envs.register()
    assert "playground" not in p, p
    algos.register()
    shipped.register_package()
out = readback()
out["backend_before_register"] = before
print(json.dumps(out))
'''

CHILD_PLAIN = r'''
import json, os, sys
mode = sys.argv[1]
# jax's own __init__ setdefaults TF_CPP_MIN_LOG_LEVEL (jax 0.4.35, jax/__init__.py line 17);
# that is jax's write, not the bench's, and the package imports jax before the bench anyway.
import jax
before = dict(os.environ)
if mode == "plain":
    sys.path.insert(0, os.environ["GRID_BENCH_DIR"])
    import train_bench
else:
    from vmaxrl import envs
    before = dict(os.environ)
    envs._import_train_bench()
print(json.dumps({"before": before, "after": dict(os.environ)}))
'''

# Flags a user might export; neither is boot.configure()'s own default.
USER_FLAGS = "--xla_gpu_enable_command_buffer=FUSION,CUBLAS --xla_gpu_autotune_level=2"


@unittest.skipUnless(HAVE_H1, WHY_NO_H1)
class TestRealBench(unittest.TestCase):

    def test_a_user_flags_in_force_after_direct_construction(self):
        for how in ("configure", "bare"):
            with self.subTest(how=how):
                r = _run(CHILD_A, [how], _base_env({"XLA_FLAGS": USER_FLAGS}, _GBD))
                self.assertFalse(r["backend_before_construct"],
                                 "the backend existed before the bench was imported: this "
                                 "case would not test the bench's import")
                self.assertTrue(r["bench_imported"])
                self.assertEqual(r["cb"], [1, 2])          # FUSION, CUBLAS
                self.assertEqual(r["autotune"], 2)

    def test_b_registration_order_does_not_change_the_flags_in_force(self):
        for preset in ({"XLA_FLAGS": USER_FLAGS}, {}):
            with self.subTest(preset=sorted(preset)):
                env = _base_env(preset, _GBD)
                normal = _run(CHILD_B, ["normal"], env)
                reverse = _run(CHILD_B, ["reverse"], env)
                self.assertFalse(reverse["backend_before_register"],
                                 "the backend existed before the environments were "
                                 "registered: this case would not test the bench's import")
                self.assertTrue(normal["bench_imported"] and reverse["bench_imported"])
                self.assertEqual(reverse["cb"], normal["cb"])
                self.assertEqual(reverse["autotune"], normal["autotune"])
                self.assertEqual(reverse["effective"], normal["effective"])
                self.assertEqual(reverse["raw"], normal["raw"])
                if preset:
                    self.assertEqual(normal["cb"], [1, 2])
                    self.assertEqual(normal["autotune"], 2)

    def test_the_bench_writes_no_other_variable(self):
        for preset in (ALL_SET, {}):
            with self.subTest(preset=sorted(preset)):
                env = _base_env(preset, _GBD)
                r = _run(CHILD_PLAIN, ["plain"], env)
                changed = sorted(k for k in set(r["before"]) | set(r["after"])
                                 if r["before"].get(k) != r["after"].get(k))
                self.assertIn("XLA_FLAGS", changed)        # the bench did write
                self.assertEqual(sorted(set(changed) - set(KEYS)), [])
                r = _run(CHILD_PLAIN, ["package"], env)
                self.assertEqual(r["after"], r["before"])


if __name__ == "__main__":
    unittest.main()
