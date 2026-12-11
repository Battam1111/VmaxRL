"""Existing configurations compile to the SAME programs as before work order K2.

K2 added optional declarations to api.py (A11-A13), GPU memory arguments to boot.configure(),
and new modules; it did not touch engine.py or any existing family.  This test makes that a
measurement: for `ppo` and `sac` on brax (the configurations of the two brax examples,
CPU-smoke sized, with the in-run evaluation on), every top-level program engine.run compiles
is lowered and its text hashed (sha256 of Lowered.as_text() reduced by canonical(), which
ignores only the symbol names of helper functions and whether a same-content helper is
emitted once or several times, and keeps every operation, attribute, constant, type and the
call structure; on jax 0.4.35 as_text() takes no
debug_info
argument and its default output carries no source locations).  The hashes must equal the ones
recorded from main at a7a90d4 on the same backend and jax version
(tests/data/existing_programs_sha256.json).  A backend/jax pair with no record is skipped,
not passed.

Work order P (2026-10-05) changed ppo ON PURPOSE (it declares the update cadence A12, which
engine.run now reads, and bootstraps every row from its stored successor), and only ppo's
`mu` entry moved; it was re-recorded from commit 265858c on the relay CPU and RTX 4090.  sac's
entries are still the a7a90d4 ones, except `mu`: work order DC1 (2026-10-06) changed every
family's `mu` on purpose (it no longer donates or returns the replay pool), and ppo's and sac's
`mu` were re-recorded; every other entry is unchanged.

Work order BD1 (2026-10-10) changed sac's default compute_dtype to "bfloat16" ON PURPOSE
(Captain's decision of 10-07).  sac's and sac_h1walk's entries recorded before BD1 are kept,
unchanged, under "sac_float32" and "sac_h1walk_float32": the same configurations with
compute_dtype "float32" set explicitly, which must still compile to them.  "sac" and
"sac_h1walk" were re-recorded at BD1 with the hp unset (the new default).

Work order K4 (2026-10-06) added network settings to ppo_cat; TestPpoCatProgramsUnchanged
checks that at their defaults ppo_cat's own programs (init, act, pool_insert, update) are
the ones recorded from main at 86b8cdd (tests/data/ppo_cat_programs_sha256.json).

Record (from a tree whose programs are the reference):
    python tests/test_existing_programs_unchanged.py OUTFILE
    python tests/test_existing_programs_unchanged.py --ppo-cat OUTFILE
    python tests/test_existing_programs_unchanged.py --h1 OUTFILE      (ppo and sac on h1-walk, SP2)
The first records ppo, sac and sac_float32; --h1 records ppo_h1walk, sac_h1walk and
sac_h1walk_float32 (BD1).
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "existing_programs_sha256.json")

CONFIGS = {
    "ppo": dict(seeds=[0, 1], n_envs=8, total_steps=512, eval_every=256,
                hp=dict(n_envs=8, rollout_len=16, n_minibatches=4, n_epochs=4)),
    "sac": dict(seeds=[0, 1], n_envs=256, total_steps=10496, eval_every=10496,
                hp=dict(target_ent_offset=1.0)),
    # Work order SP2 (ruling 2026-10-06 18:49, section 1 item 1): its h1 switch lives in the
    # playground adapter's constructor, so the default programs on h1-walk are pinned too.
    # Recorded with --h1 from main 4f5cb9c and from the SP2 merge (identical); checked in the
    # slow layer (VMAXRL_SLOW_GATES=1) where the h1 environment is installed.
    "ppo_h1walk": dict(seeds=[0, 1], n_envs=8, total_steps=512, eval_every=256, eval_episodes=1,
                       hp=dict(n_envs=8, rollout_len=16, n_minibatches=4, n_epochs=4),
                       env=("playground", dict(env_id="h1-walk", gym_backend="mjx"))),
    "sac_h1walk": dict(seeds=[0, 1], n_envs=256, total_steps=10496, eval_every=10496,
                       eval_episodes=1, hp=dict(target_ent_offset=1.0),
                       env=("playground", dict(env_id="h1-walk", gym_backend="mjx"))),
}
# Work order BD1: sac's default compute_dtype is "bfloat16"; the programs sac compiled before
# BD1 are pinned under these names, with float32 set explicitly.
for _f in ("sac", "sac_h1walk"):
    CONFIGS[_f + "_float32"] = dict(CONFIGS[_f], hp=dict(CONFIGS[_f]["hp"],
                                                         compute_dtype="float32"))
del _f
BRAX_FAMILIES = ("ppo", "sac", "sac_float32")
H1_FAMILIES = ("ppo_h1walk", "sac_h1walk", "sac_h1walk_float32")


def _have_h1():
    """train_bench and the h1 mainline it loads (MAINLINE_DIR next to GRID_BENCH_DIR)."""
    try:
        from vmaxrl import envs as _envs  # noqa: F401  (puts GRID_BENCH_DIR on sys.path)
        import train_bench
        return os.path.isfile(os.path.join(train_bench.MAINLINE_DIR, "mjx_env_multitask.py"))
    except Exception:
        return False


def _have_brax():
    try:
        import brax  # noqa: F401
        return True
    except Exception:
        return False


def program_hashes(family):
    """{program name: sha256 of its lowered text} for one engine.run of `family`."""
    cfg = CONFIGS[family]
    env_family, env_kw = cfg.get("env", ("brax", dict(env_id="halfcheetah", backend="positional",
                                                      ep_len=1000)))
    texts = lowered_texts(family.split("_")[0], cfg, env_family, env_kw,
                          cfg.get("eval_episodes", 8))
    return {name: hashlib.sha256(canonical(t).encode()).hexdigest()
            for name, t in sorted(texts.items())}


def lowered_texts(family, cfg, env_family, env_kw, eval_episodes):
    """{program name: Lowered.as_text()} of every top-level program one engine.run of
    `family` on (env_family, env_kw) compiles, with the run sized by `cfg`."""
    import jax
    from vmaxrl import ENGINE_VERSION, engine, exe_reuse, registry
    from vmaxrl.api import LaneSpec, RunCfg
    from vmaxrl.sinks import LocalDirSink

    seen = {}

    def abstract(x):
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            return jax.ShapeDtypeStruct(x.shape, x.dtype, weak_type=getattr(x, "weak_type", False))
        return x

    class Capture:
        def wrap(self, f, name):
            def g(*a, **k):
                if name not in seen:
                    seen[name] = (f, jax.tree.map(abstract, a), jax.tree.map(abstract, k))
                return f(*a, **k)
            return g

        def config(self):
            return {"enabled": False, "capture": True}

        def records(self):
            return {}

    before_a, before_e = dict(registry._ALGOS), dict(registry._ENVS)
    real = exe_reuse.from_option
    exe_reuse.from_option = lambda opt: Capture()
    try:
        registry.load_builtins(overwrite=True)
        env = registry.get_env(env_family, **env_kw)
        algo = registry.get_algo(family)
        engine.run(algo, env, LaneSpec(seeds=cfg["seeds"]),
                   RunCfg(total_steps=cfg["total_steps"], n_envs_per_lane=cfg["n_envs"],
                          eval_every=cfg["eval_every"], eval_episodes=eval_episodes,
                          ckpt_policy="none",
                          log_every_iters=100000, allow_cpu=True),
                   LocalDirSink(tempfile.mkdtemp(prefix="vmaxrl_prog_"),
                                engine_ver=ENGINE_VERSION),
                   hp=dict(cfg["hp"]), exe_reuse=True)
    finally:
        exe_reuse.from_option = real
        registry._ALGOS.clear()
        registry._ALGOS.update(before_a)
        registry._ENVS.clear()
        registry._ENVS.update(before_e)
    return {name: f.lower(*a, **k).as_text() for name, (f, a, k) in sorted(seen.items())}


# A symbol is a bare name (@cross_43) or a quoted one (@"<lambda>_123", printed quoted because
# of the < >); group 1 is the quoted name's text, group 2 the bare name (work order CN1).
_SYMBOL = re.compile(r'@(?:"((?:[^"\\]|\\.)+)"|([A-Za-z_][\w.$]*))')
_FUNC_HEAD = re.compile(r'^  func\.func (?:public |private )?'
                        r'@(?:"((?:[^"\\]|\\.)+)"|([A-Za-z_][\w.$]*))')


def _name(m):
    return m.group(1) if m.group(1) is not None else m.group(2)


def canonical(text):
    """The lowered module reduced to what it computes: every function is replaced by a digest
    of its own body, in which each call target is in turn replaced by the callee's digest; the
    result is the module's header line plus each public function's name and digest.

    This is the definition of "the program of an existing configuration is unchanged"
    (driver's ruling, 2026-10-05, work order M2).

    WHAT IT IGNORES, and nothing else: the SYMBOL NAMES of helper (private) functions, and
    whether a helper with the same content is emitted once or several times (so, as a
    consequence, where in the text helper definitions happen to sit).

    WHAT IT KEEPS: every operation, every attribute, every constant, every type and shape,
    and the call structure (who calls what, in what order, with which operands), helper
    bodies included, because a callee's digest is substituted into its caller; also the
    module header and the public functions' names and order.  A changed constant inside a
    helper therefore changes the digest (TestCanonical, the liveness test).

    WHY.  jax names and shares helper functions through a cache whose state depends on what
    was lowered earlier IN THE SAME PROCESS.  Measured on jax 0.4.35: the same program reads
    `@cross_43` standalone and `@cross_44` after another test module ran, and in one process a
    helper is called through an existing identical function while in another it is emitted a
    second time under a new name.  Neither changes an operation, a shape, a constant or what
    calls what; both change the raw text.

    A helper's symbol name is either bare (@cross_43) or quoted (@"<lambda>_123", which the
    printer quotes because of the < >); both kinds are helper names and both are dropped.
    Before work order CN1 (2026-10-07) only bare names were recognised, so a quoted helper
    stayed in the header with its number, which moves with what the process lowered earlier
    (SP2's merged battery: ppo on h1-walk, eval_merged, after test_brax_observation_dim)."""
    lines = text.splitlines()
    funcs, order, header, cur = {}, [], [], None
    for ln in lines:
        m = _FUNC_HEAD.match(ln)
        if m:
            cur = _name(m)
            funcs[cur] = [ln]
            order.append(cur)
            continue
        if cur is not None:
            funcs[cur].append(ln)
            if ln == "  }":
                cur = None
        else:
            header.append(ln)
    memo = {}

    def digest(name, stack=()):
        if name in memo:
            return memo[name]
        if name in stack or name not in funcs:
            return name
        body = "\n".join(funcs[name])
        body = _FUNC_HEAD.sub("  func.func @_", body, count=1)
        body = _SYMBOL.sub(lambda m: ("@" + digest(_name(m), stack + (name,))
                                      if _name(m) in funcs else m.group(0)), body)
        memo[name] = hashlib.sha256(body.encode()).hexdigest()[:32]
        return memo[name]
    public = [n for n in order if " private " not in funcs[n][0]]
    head = [h for h in header if h.strip() not in ("}", "")]
    return "\n".join(head + ["%s %s" % (n, digest(n)) for n in public])


def record_key():
    import jax
    return "%s|jax-%s" % (jax.default_backend(), jax.__version__)


class TestCanonical(unittest.TestCase):
    """canonical() must drop helper names, order and duplication, and nothing else."""

    def test_names_and_duplicates_drop_out_operations_do_not(self):
        import jax
        import jax.numpy as jnp
        f = lambda x: jnp.take(x, jnp.arange(3) % 2) + jnp.take(x * 2, jnp.arange(3) % 2)
        g = lambda x: jnp.take(x, jnp.arange(3) % 2) - jnp.take(x * 2, jnp.arange(3) % 2)
        x = jax.ShapeDtypeStruct((4,), "float32")
        tf = jax.jit(f).lower(x).as_text()
        renamed = re.sub(r"@(_take|remainder)\b", r"@\1_77", tf)
        self.assertNotEqual(tf, renamed)
        self.assertEqual(canonical(tf), canonical(renamed))
        self.assertNotEqual(canonical(tf), canonical(jax.jit(g).lower(x).as_text()))

    def test_a_changed_constant_changes_the_digest(self):
        """Liveness (driver's ruling, 2026-10-05, work order M2): change one numeric constant,
        0.99 to 0.98, and the digest must change.  The constant sits inside a HELPER function,
        the case where it reaches the digest only through its caller."""
        import jax
        x = jax.ShapeDtypeStruct((4,), "float32")

        def scale(v):
            return v * 0.99
        text = jax.jit(lambda v: jax.jit(scale)(v) + 1.0).lower(x).as_text()
        self.assertRegex(text, r"func\.func private @", "no helper function was emitted")
        consts = re.findall(r"dense<9\.90*e-01>", text)
        self.assertEqual(len(consts), 1, "the constant 0.99 is not in the text once: %r" % consts)
        mutated = text.replace(consts[0], consts[0].replace("9.9", "9.8", 1))
        self.assertNotEqual(text, mutated)
        self.assertNotEqual(canonical(text), canonical(mutated),
                            "a changed constant inside a helper left the digest unchanged")

        def scale2(v):
            return v * 0.98
        other = jax.jit(lambda v: jax.jit(scale2)(v) + 1.0).lower(x).as_text()
        self.assertNotEqual(canonical(text), canonical(other))
        self.assertEqual(canonical(mutated), canonical(other),
                         "the edited text and the program compiled with 0.98 should reduce "
                         "to the same digest")

    @staticmethod
    def _quoted(k=0.99, op="mul"):
        """A program whose helpers include quoted names: jax prints the inner jitted lambdas
        as @"<lambda>" and @"<lambda>_N" (work order CN1)."""
        import jax
        import jax.numpy as jnp
        x = jax.ShapeDtypeStruct((4,), "float32")
        inner = (lambda u: u * k) if op == "mul" else (lambda u: u + k)

        def f(v):
            a = jax.jit(inner)(v)
            b = jax.jit(lambda u: jnp.take(u, jnp.arange(3) % 2))(a)
            return jnp.sum(b) + jnp.take(v, jnp.arange(3) % 2).sum()
        return jax.jit(f).lower(x).as_text()

    def test_quoted_helper_names_drop_out(self):
        """CN1: a quoted helper name is a helper name.  Renumbering every quoted name (head and
        call sites) leaves the digest; before CN1 the quoted names stayed in the text."""
        text = self._quoted()
        quoted = sorted(set(re.findall(r'@"<lambda>(?:_\d+)?"', text)))
        self.assertGreaterEqual(len(quoted), 2, "no quoted helper names were emitted: %r" % quoted)
        renamed = re.sub(r'@"<lambda>(?:_(\d+))?"',  # one to one: @"<lambda>" -> _40, _N -> _N+41
                         lambda m: '@"<lambda>_%d"' % (40 if m.group(1) is None
                                                       else int(m.group(1)) + 41), text)
        self.assertNotEqual(text, renamed)
        self.assertEqual(canonical(text), canonical(renamed))

    def test_a_changed_operation_or_constant_in_a_quoted_helper_changes_the_digest(self):
        """CN1 (b): the counter-example.  Inside the quoted helper @"<lambda>", change the
        constant 0.99 to 0.98, or the multiply to an add, and the digest must change."""
        base = self._quoted()
        self.assertRegex(base, r'func\.func private @"<lambda>(_\d+)?"\(')
        for other in (self._quoted(k=0.98), self._quoted(op="add")):
            self.assertNotEqual(base, other)
            self.assertNotEqual(canonical(base), canonical(other),
                                "a change inside a quoted helper left the digest unchanged")


# ======================================================================================
# CN1 (a): what the process lowered before moves the quoted numbers, not the digest.
# ======================================================================================
SLOW_ENV = "VMAXRL_SLOW_GATES"
SLOW_ON = os.environ.get(SLOW_ENV, "") not in ("", "0", "no", "false")
_GBD = os.environ.get("GRID_BENCH_DIR") or ""
HAVE_H1 = bool(_GBD) and all(os.path.isfile(p) for p in (
    os.path.join(_GBD, "train_bench.py"),
    os.path.join(os.path.dirname(os.path.abspath(_GBD)), "jax_training", "mjx_env_multitask.py")))
# SP2's configuration of ppo on h1-walk (its tree 731c597, this file, lines 53-58).
H1_PPO = dict(seeds=[0, 1], n_envs=8, total_steps=512, eval_every=256,
              hp=dict(n_envs=8, rollout_len=16, n_minibatches=4, n_epochs=4))
# The prelude: brax's reset traced (jax.eval_shape, nothing executed) for these environments,
# the part of test_brax_observation_dim that moves the numbers (CN1 probe records).  Smaller
# sets measured did not move them: humanoid, ant or halfcheetah (mjx) alone, hopper+walker2d.
PRELUDE_ENVS = (("ant", "mjx"), ("halfcheetah", "mjx"), ("hopper", "mjx"), ("humanoid", "mjx"),
                ("walker2d", "mjx"), ("halfcheetah", "positional"))
_CHILD_MARK = "CN1-CHILD "


def _h1_eval_merged_child(prelude):
    """Run in a fresh process: optionally the prelude, then ppo on h1-walk; print one line
    with eval_merged's quoted helper names (raw text) and its canonical() digest."""
    if prelude:
        from brax import envs as brax_envs
        from vmaxrl import envs
        for env_id, backend in PRELUDE_ENVS:
            envs._brax_observation_dim(brax_envs.get_environment(env_id, backend=backend))
    text = lowered_texts("ppo", H1_PPO, "playground", dict(env_id="h1-walk", gym_backend="mjx"),
                         1)["eval_merged"]
    print(_CHILD_MARK + json.dumps({
        "quoted": sorted(set(re.findall(r'@"[^"]*"', text))),
        "functions": len(re.findall(r"func\.func ", text)),
        "raw": hashlib.sha256(text.encode()).hexdigest(),
        "digest": hashlib.sha256(canonical(text).encode()).hexdigest()}))


@unittest.skipUnless(SLOW_ON, "slow layer: two fresh processes that each build and lower ppo on "
                              "the humanoid walking task; set %s=1 to run" % SLOW_ENV)
@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestCanonicalAfterAnotherProgram(unittest.TestCase):
    """CN1 (a): lowering another program first in the same process, the trigger SP2 found
    (its merged battery ran test_brax_observation_dim before this file), renumbers the quoted
    helpers of ppo's eval_merged on h1-walk; the digest must be the one the program has when
    lowered alone.  The test reads back that the numbers really moved (the raw quoted names
    differ), or it measured nothing.  Each side is its own fresh process, since the trigger is
    what the process lowered before, and runs on CPU whatever the parent uses (the
    platform measured).  Measured on jax 0.4.35 (relay CPU): alone @"<lambda>_123",
    after the prelude @"<lambda>_125"; the public brax configurations of this file did not
    move under the same prelude, which is why the test needs the private h1 tree."""

    def _child(self, prelude):
        import subprocess
        import vmaxrl
        src = os.path.dirname(os.path.dirname(os.path.abspath(vmaxrl.__file__)))
        code = ("import sys; sys.path[:0] = [%r, %r]; import test_existing_programs_unchanged"
                " as T; T._h1_eval_merged_child(%r)" % (HERE, src, prelude))
        env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")  # as measured
        r = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, env=env)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith(_CHILD_MARK)]
        self.assertEqual((r.returncode, len(lines)), (0, 1),
                         "child (prelude=%s) failed:\n%s" % (prelude, r.stdout[-3000:]))
        return json.loads(lines[0][len(_CHILD_MARK):])

    def test_prelude_moves_the_quoted_numbers_not_the_digest(self):
        if not HAVE_H1:
            self.skipTest("[NEEDS h1-tree] GRID_BENCH_DIR is not set or is not the private "
                          "h1 tree (train_bench.py, "
                          "../jax_training/mjx_env_multitask.py): ppo on h1-walk cannot be built")
        alone, after = self._child(False), self._child(True)
        print("\n[CN1 (a)] alone %s n=%d digest %s | after prelude %s n=%d digest %s"
              % (alone["quoted"], alone["functions"], alone["digest"][:12],
                 after["quoted"], after["functions"], after["digest"][:12]))
        self.assertTrue(alone["quoted"], "eval_merged carries no quoted helper names")
        self.assertNotEqual(alone["quoted"], after["quoted"],
                            "the prelude did not move the quoted numbers: nothing was measured")
        self.assertEqual(alone["digest"], after["digest"],
                         "canonical() kept something the prelude moved")


@unittest.skipUnless(_have_brax(), "brax not installed (pip install 'vmaxrl[brax]')")
class TestExistingProgramsUnchanged(unittest.TestCase):

    def test_ppo_and_sac_programs(self):
        rec = json.load(open(DATA, encoding="utf-8")) if os.path.exists(DATA) else {}
        key = record_key()
        if key not in rec:
            self.skipTest("[PIN no-record] no recorded programs for %s" % key)
        for family in BRAX_FAMILIES:
            got = program_hashes(family)
            want = rec[key][family]
            self.assertEqual(sorted(got), sorted(want), "%s: compiled entries differ" % family)
            diff = [n for n in want if got[n] != want[n]]
            print("\n[programs %s %s] %d entries, %d differ" % (key, family, len(want), len(diff)))
            self.assertEqual(diff, [], "%s: program text changed for %s" % (family, diff))


@unittest.skipUnless(SLOW_ON and _have_h1(), "[NEEDS h1-tree] slow layer (VMAXRL_SLOW_GATES=1) "
                     "with the h1 environment installed (GRID_BENCH_DIR's train_bench and its "
                     "mainline)")
class TestExistingProgramsUnchangedH1(unittest.TestCase):
    """Work order SP2: ppo and sac on h1-walk compile to the recorded default programs (and,
    since BD1, sac with float32 set explicitly to the programs sac compiled before BD1)."""

    def test_ppo_and_sac_programs_on_h1walk(self):
        rec = json.load(open(DATA, encoding="utf-8")) if os.path.exists(DATA) else {}
        key = record_key()
        if key not in rec or not all(f in rec[key] for f in H1_FAMILIES):
            self.skipTest("[PIN no-record] no recorded h1-walk programs for %s" % key)
        for family in H1_FAMILIES:
            got = program_hashes(family)
            want = rec[key][family]
            self.assertEqual(sorted(got), sorted(want), "%s: compiled entries differ" % family)
            diff = [n for n in want if got[n] != want[n]]
            print("\n[programs %s %s] %d entries, %d differ" % (key, family, len(want), len(diff)))
            self.assertEqual(diff, [], "%s: program text changed for %s" % (family, diff))


# ======================================================================================
# ppo_cat's own programs at the default network (work order K4).
# ======================================================================================
PPO_CAT_DATA = os.path.join(HERE, "data", "ppo_cat_programs_sha256.json")
PPO_CAT_CONFIGS = {
    "default": {},
    "kelvin": dict(gamma=1.0, clip_vloss=False),      # Kelvin's settings (K3)
}


def ppo_cat_program_hashes(name):
    """{program name: sha256 of canonical(lowered text)} of ppo_cat's OWN programs, which hold
    no environment code: init, act (explore and greedy), pool_insert and update, the last two
    vmapped over 2 lanes, update with the traced hyperparameters folded and passed.  Shapes:
    maze_pool's full 13x13 observation (511 bytes), 7 actions, 8 environments, rollout 16."""
    import jax
    from vmaxrl.algos_ppo_cat import PPOCatAdapter
    from vmaxrl.api import MODE_EVAL_DET, MODE_EXPLORE, Spec

    obs, act = Spec((511,), "uint8", 0, 255), Spec((1,), "int32", 0, 6)
    E, L = 8, 2
    hp = dict(n_envs=E, rollout_len=16, n_minibatches=4, n_actions=7)
    hp.update(PPO_CAT_CONFIGS[name])
    a = PPOCatAdapter()
    a.build(obs, act, hp)
    sds = jax.ShapeDtypeStruct
    key = sds((2,), "uint32")
    st1 = jax.eval_shape(lambda k: a.init(k, obs, act, hp), key)
    stL = jax.tree.map(lambda s: sds((L,) + s.shape, s.dtype), st1)
    pool = jax.tree.map(lambda x: sds(x.shape, x.dtype), a.make_pool(obs, act, hp, L))
    o1, oL = sds((E, 511), "uint8"), sds((L, E, 511), "uint8")
    f32L, i32L = sds((L, E), "float32"), sds((L, E), "int32")
    hpt = {"ent_coef": sds((L,), "float32"), "clip_coef": sds((L,), "float32")}
    progs = {
        "init": (jax.jit(lambda k: a.init(k, obs, act, hp)), (key,)),
        "act_explore": (jax.jit(lambda s, o, k: a.act(s, o, k, MODE_EXPLORE, {})), (st1, o1, key)),
        "act_greedy": (jax.jit(lambda s, o, k: a.act(s, o, k, MODE_EVAL_DET, {})), (st1, o1, key)),
        "pool_insert": (jax.jit(jax.vmap(a.pool_insert)), (pool, oL, i32L, f32L, oL, f32L)),
        "update_folded": (jax.jit(jax.vmap(lambda s, p: a.update(s, p, {}))), (stL, pool)),
        "update_traced": (jax.jit(jax.vmap(a.update)), (stL, pool, hpt)),
    }
    return {n: hashlib.sha256(canonical(f.lower(*args).as_text()).encode()).hexdigest()
            for n, (f, args) in sorted(progs.items())}


class TestPpoCatProgramsUnchanged(unittest.TestCase):
    """K4: with its network settings at their defaults (torso "mlp", onehot_obs off), ppo_cat
    compiles to the same programs as on main before K4 (86b8cdd), recorded per backend and jax
    version in tests/data/ppo_cat_programs_sha256.json; a pair with no record is skipped.
    Live control: torso="cnn" changes every program but pool_insert."""

    def test_default_network_programs(self):
        rec = json.load(open(PPO_CAT_DATA, encoding="utf-8")) if os.path.exists(PPO_CAT_DATA) else {}
        key = record_key()
        if key not in rec:
            self.skipTest("[PIN no-record] no recorded ppo_cat programs for %s" % key)
        for name in sorted(PPO_CAT_CONFIGS):
            got = ppo_cat_program_hashes(name)
            want = rec[key][name]
            self.assertEqual(sorted(got), sorted(want), name)
            diff = [n for n in want if got[n] != want[n]]
            print("\n[ppo_cat programs %s %s] %d entries, %d differ" % (key, name, len(want),
                                                                         len(diff)))
            self.assertEqual(diff, [], "%s: program text changed for %s" % (name, diff))
        PPO_CAT_CONFIGS["_live"] = dict(torso="cnn")
        try:
            live = ppo_cat_program_hashes("_live")
        finally:
            del PPO_CAT_CONFIGS["_live"]
        moved = sorted(n for n in live if live[n] != rec[key]["default"][n])
        self.assertEqual(moved, sorted(set(live) - {"pool_insert"}), "live control")


if __name__ == "__main__":
    if sys.argv[1] == "--ppo-cat":
        rec = {record_key(): {n: ppo_cat_program_hashes(n) for n in sorted(PPO_CAT_CONFIGS)}}
        out = sys.argv[2]
    elif sys.argv[1] == "--h1":
        rec = {record_key(): {f: program_hashes(f) for f in H1_FAMILIES}}
        out = sys.argv[2]
    else:
        rec = {record_key(): {f: program_hashes(f) for f in BRAX_FAMILIES}}
        out = sys.argv[1]
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
