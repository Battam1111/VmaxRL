"""cache_guard_gate.py -- the E-wave gate: the compile cache must never die SILENTLY.

WHAT IT ASSERTS.  boot.configure() applies the compilation-cache ceiling behind a
capability guard.  The contract has three states and this gate pins all three:

    filelock absent, no ceiling pinned   -> mode 'legacy-unbounded', cache ALIVE
    filelock present                     -> mode 'bounded', ceiling applied, cache ALIVE
    ceiling pinned, filelock absent      -> mode 'REFUSED-cache-disabled', ANNOUNCED

The third state is the one the guard cannot prevent (an operator's explicit export beats
setdefault, by design) and therefore the one it must NAME.  jax reports it only as a
warning on the cache path, which is how it stayed invisible in this tree for a long time.

WHY THE LOAD-BEARING ASSERTION IS THE BLOB COUNT.  A cache blob was either written or it
was not.  Nothing here measures seconds, so a slow or busy box cannot make this gate lie.
Compile wall is recorded for corroboration and is never a verdict.

THE CONTROL ARM IS NOT OPTIONAL.  Arm `refused` deliberately reproduces the dead-cache
state and asserts it IS dead.  If that arm showed a live cache, the whole hazard this gate
exists for would be imaginary, and the gate says so rather than passing quietly.  A gate
that cannot fail is decoration.

CAPABILITY IS SIMULATED IN ONE DIRECTION ONLY, AND THAT IS DELIBERATE.  filelock can be
HIDDEN from a venv that has it (a meta_path finder that refuses the name, which is exactly
what a venv without the package looks like to find_spec).  It cannot honestly be
CONJURED into a venv that lacks it: the guard would set the ceiling and jax would still
refuse it, so a simulated-present arm would assert a fiction.  Hence the `present` arms run
only where filelock is genuinely importable, and are reported as SKIPPED, by name, where it
is not.  Run this on both venvs; the union covers the contract.

Run:  <venv>/bin/python cache_guard_gate.py --engine-dir <dir> [--boot-module core.boot]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

CHILD = r'''
import os, sys, json, time
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["GRID_BOOT_QUIET"] = "1"
os.environ["GRID_CACHE_SEED"] = "0"
os.environ["GRID_CACHE_DIR"] = {cache!r}
# jax declines to persist any computation that compiled faster than
# jax_persistent_cache_min_compile_time_secs (default 1.0s).  A probe small enough to run
# fast is a probe small enough to be declined, so this is pinned to 0 for EVERY arm alike:
# it changes what gets STORED, never what gets computed, and being identical across arms it
# cannot manufacture a difference between them.
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
{preset}

HIDE = {hide!r}
if HIDE:
    import importlib.abc
    class _Hide:
        def find_spec(self, name, path=None, target=None):
            if name == "filelock" or name.startswith("filelock."):
                raise ImportError("filelock hidden by cache_guard_gate")
            return None
    sys.meta_path.insert(0, _Hide())

sys.path.insert(0, {engine!r})
import importlib
b = importlib.import_module({bootmod!r})
d = b.configure()
rec = {{"mode": d.get("compilation_cache_mode"),
       "max_size": d.get("compilation_cache_max_size"),
       "filelock": d.get("filelock_available"),
       "reason": d.get("compilation_cache_mode_reason"),
       "jax_version_seen": d.get("jax_version_seen")}}
try:
    import jax, jax.numpy as jnp
    f = jax.jit(lambda x: jnp.tanh(x @ x.T).sum())
    v = jnp.ones((512, 512), dtype=jnp.float32)
    t0 = time.time()
    rec["value"] = float(f(v))
    rec["compile_wall_s"] = round(time.time() - t0, 3)
except Exception as e:
    rec["error"] = repr(e)
print("GATEJSON " + json.dumps(rec, sort_keys=True))
'''


def blobs(cache):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(cache, "*-cache")))


def run(engine, bootmod, cache, hide, preset):
    pre = "" if preset is None else (
        "os.environ['JAX_COMPILATION_CACHE_MAX_SIZE'] = %r" % str(preset))
    src = CHILD.format(cache=cache, engine=engine, bootmod=bootmod, hide=hide, preset=pre)
    p = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    rec = {}
    for line in out.splitlines():
        if line.startswith("GATEJSON "):
            rec = json.loads(line[len("GATEJSON "):])
    return p.returncode, out, rec


def arm(engine, bootmod, root, label, hide, preset):
    cache = os.path.join(root, label)
    shutil.rmtree(cache, ignore_errors=True)
    os.makedirs(cache, exist_ok=True)
    rc1, o1, r1 = run(engine, bootmod, cache, hide, preset)
    b1 = blobs(cache)
    rc2, o2, r2 = run(engine, bootmod, cache, hide, preset)
    b2 = blobs(cache)
    return dict(label=label, rc1=rc1, rc2=rc2, blobs1=len(b1), blobs2=len(b2),
                rec=r1, rec2=r2, out=(o1 + o2))


CHECKS = []
SKIPPED = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print("  [%s] %-46s %s" % ("PASS" if ok else "FAIL", name, detail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--boot-module", default="core.boot")
    ap.add_argument("--root", default="/tmp/cache_guard_gate")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import importlib.util
    real_filelock = importlib.util.find_spec("filelock") is not None
    import jax
    print("=" * 88)
    print("E-WAVE CACHE GUARD GATE   jax %s   filelock genuinely importable: %s"
          % (jax.__version__, real_filelock))
    print("engine: %s" % a.engine_dir)
    print("=" * 88)

    shutil.rmtree(a.root, ignore_errors=True)
    os.makedirs(a.root, exist_ok=True)
    arms = {}

    # ---- ARM 1: filelock ABSENT, nothing pinned.  The production-shaped stack. ----------
    print("ARM no_filelock: filelock hidden, no ceiling pinned")
    A = arm(a.engine_dir, a.boot_module, a.root, "no_filelock", True, None)
    arms["no_filelock"] = A
    check("no_filelock/ran", A["rc1"] == 0 and A["rc2"] == 0,
          "rc %s/%s" % (A["rc1"], A["rc2"]))
    check("no_filelock/cache_alive", A["blobs1"] > 0,
          "%d cache blob(s) after a cold run -- THE regression this gate exists for"
          % A["blobs1"])
    check("no_filelock/second_run_hits", A["blobs1"] == A["blobs2"] and A["blobs1"] > 0,
          "run 2 added %d blob(s); a recompile would mean it MISSED"
          % (A["blobs2"] - A["blobs1"]))
    check("no_filelock/mode_is_legacy_unbounded",
          A["rec"].get("mode") == "legacy-unbounded", "mode=%s" % A["rec"].get("mode"))
    check("no_filelock/ceiling_not_set", not A["rec"].get("max_size"),
          "max_size=%r (a ceiling here would disable the cache)" % A["rec"].get("max_size"))
    check("no_filelock/confession_says_filelock_false",
          A["rec"].get("filelock") is False, "filelock_available=%r" % A["rec"].get("filelock"))

    # ---- ARM 2 (CONTROL): ceiling pinned WITHOUT filelock.  Must be dead AND named. -----
    print("ARM refused (CONTROL): ceiling pinned while filelock is hidden")
    C = arm(a.engine_dir, a.boot_module, a.root, "refused", True, 32 * 1024 ** 3)
    arms["refused"] = C
    check("refused/ran", C["rc1"] == 0 and C["rc2"] == 0,
          "rc %s/%s" % (C["rc1"], C["rc2"]))
    check("refused/cache_actually_dead", C["blobs1"] == 0,
          "%d blob(s); if this were nonzero the hazard would be imaginary and this whole "
          "gate would prove nothing" % C["blobs1"])
    check("refused/mode_announced", C["rec"].get("mode") == "REFUSED-cache-disabled",
          "mode=%s (jax only warns; the engine must NAME it)" % C["rec"].get("mode"))
    check("refused/reason_is_actionable",
          "filelock" in (C["rec"].get("reason") or ""),
          "reason names the missing capability")

    # ---- ARM 3: filelock GENUINELY present.  Skipped, by name, where it is not. ---------
    if real_filelock:
        print("ARM filelock_present: real filelock, nothing pinned")
        P = arm(a.engine_dir, a.boot_module, a.root, "filelock_present", False, None)
        arms["filelock_present"] = P
        check("filelock_present/ran", P["rc1"] == 0 and P["rc2"] == 0,
              "rc %s/%s" % (P["rc1"], P["rc2"]))
        check("filelock_present/cap_honored", P["rec"].get("mode") == "bounded",
              "mode=%s max_size=%s" % (P["rec"].get("mode"), P["rec"].get("max_size")))
        check("filelock_present/ceiling_is_the_derived_value",
              str(P["rec"].get("max_size")) == str(32 * 1024 ** 3),
              "max_size=%s (CACHE_MAX_BYTES)" % P["rec"].get("max_size"))
        check("filelock_present/cache_alive", P["blobs1"] > 0,
              "%d cache blob(s) -- a honoured ceiling must not cost the cache"
              % P["blobs1"])
        check("filelock_present/second_run_hits",
              P["blobs1"] == P["blobs2"] and P["blobs1"] > 0,
              "run 2 added %d blob(s)" % (P["blobs2"] - P["blobs1"]))
    else:
        for n in ("filelock_present/ran", "filelock_present/cap_honored",
                  "filelock_present/ceiling_is_the_derived_value",
                  "filelock_present/cache_alive", "filelock_present/second_run_hits"):
            SKIPPED.append(n)
        print("ARM filelock_present: SKIPPED -- filelock is not installed in this "
              "interpreter, and conjuring it would assert a fiction (jax would still "
              "refuse the ceiling). Run this gate on a filelock-bearing venv to cover it.")
        for n in SKIPPED:
            print("  [SKIP] %s" % n)

    print("-" * 88)
    print("CHECKS ACTUALLY EVALUATED: %d   (skipped by name: %d)" % (len(CHECKS), len(SKIPPED)))
    for n, ok, _ in CHECKS:
        print("   %-5s %s" % ("PASS" if ok else "FAIL", n))
    for n in SKIPPED:
        print("   SKIP  %s" % n)
    # MILITARY RULE: an empty checklist is never a pass.
    if not CHECKS:
        print("VERDICT: FAIL -- empty checklist")
        return 1
    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    ok = n_pass == len(CHECKS)
    print("-" * 88)
    print("VERDICT: %s  (%d/%d evaluated, %d skipped)"
          % ("PASS" if ok else "FAIL", n_pass, len(CHECKS), len(SKIPPED)))

    if a.out:
        with open(a.out, "w") as f:
            json.dump({"jax": jax.__version__, "engine_dir": a.engine_dir,
                       "real_filelock": real_filelock,
                       "checks": [{"name": n, "pass": p, "detail": d} for n, p, d in CHECKS],
                       "skipped": SKIPPED,
                       "arms": {k: {kk: vv for kk, vv in v.items() if kk != "out"}
                                for k, v in arms.items()},
                       "verdict": "PASS" if ok else "FAIL"}, f, indent=2, sort_keys=True)
        print("wrote %s" % a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
