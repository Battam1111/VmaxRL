#!/usr/bin/env python3
"""public_state_gate.py -- can a PUBLIC install actually do anything?

    python tools/public_state_gate.py            # from the repo root

PUBLIC STATE means: the packaged tree, with NO private `bench_algos` reference implementation
importable and no accelerator required.  That is the state a hosted CI runner is in, and the
state every external user will be in on day one.  This gate answers one question mechanically:
how far does a public install get before it hits something private?

WHY THIS FILE EXISTS -- A VACUOUS GUARD FOUND 2026-08-10 (B2 wave).  The CI skeleton's step
labelled "the big rock's regression test" imports the three public algo modules and calls
`module.register()` on each, then asserts the registry lists them.  Both assertions PASS on a
box with no bench_algos -- measured, not argued -- because that path never calls
`registry.load_builtins()`, and `load_builtins()` is the thing the big rock actually poisons.
So the regression test for the big rock did not exercise the big rock: it would have gone
green before the fix and green after it, which is the definition of a check that guards
nothing.  This tree has a standing order against exactly that shape (CORE_API section 5,
"an empty checklist is a FAIL"); a checklist full of checks that cannot fail is the same
disease wearing more items.

THE ROSTER IS THE POINT.  Every check prints its own name and verdict.  A check that could
not run says so and counts as a FAIL, never as a silent skip.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# A public install must not see the private tree even if this box happens to have one.
ENV = dict(os.environ)
ENV["PYTHONPATH"] = str(SRC)
ENV["PYTHONIOENCODING"] = "utf-8"
ENV.pop("BENCH_ALGOS_PATH", None)
ENV.pop("GRID_BENCH_DIR", None)      # the directory algos.py/envs.py put on sys.path

CHECKS = []


def check(name, blocker=None):
    def deco(fn):
        CHECKS.append((name, fn, blocker))
        return fn
    return deco


def _py(code):
    """Run a snippet in a child interpreter that can see only the public surface."""
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, cwd=str(ROOT), env=ENV, timeout=900)


@check("import_is_inert")
def _c1():
    """Importing the package must not drag in the private tree, or touch a device."""
    p = _py("import vmaxrl; print(vmaxrl.ENGINE_VERSION)")
    return p.returncode == 0, (p.stdout.strip().splitlines() or ["<no output>"])[-1]


@check("public_families_register")
def _c2():
    """The three native families must register through the contract-sanctioned path."""
    p = _py("""
        from vmaxrl import algos_ppo, algos_td3, algos_dqn, registry
        for m in (algos_ppo, algos_td3, algos_dqn):
            m.register(overwrite=True)
        print(registry.algos())
    """)
    got = (p.stdout.strip().splitlines() or ["<no output>"])[-1]
    return p.returncode == 0 and "'ppo'" in got, got


@check("cli_help_answers")
def _c3():
    p = subprocess.run([sys.executable, "-m", "vmaxrl", "--help"],
                       capture_output=True, text=True, cwd=str(ROOT), env=ENV, timeout=900)
    return p.returncode == 0, f"exit {p.returncode}, {len(p.stdout)} chars of usage"


@check("load_builtins_survives_public_state",
       blocker="THE BIG ROCK. src/vmaxrl/algos.py has a MODULE-LEVEL `import bench_algos`, "
               "reached from cli.py:253 via registry.load_builtins(). Patch is written and "
               "double-state verified by the upstream migration tool, but algos.py/registry.py were "
               "sync_from_engine VERBATIM files until 2026-10-05, so the fix had to land UPSTREAM "
               "first and then sync down (since then the library is the only canonical copy).")
def _c4():
    """THE REAL big-rock regression test: the one call the public CLI actually makes."""
    p = _py("""
        from vmaxrl import registry
        r = registry.load_builtins()
        print('load_builtins OK', sorted(r.get('unavailable', [])))
    """)
    tail = (p.stderr.strip().splitlines() or p.stdout.strip().splitlines() or ["<no output>"])[-1]
    return p.returncode == 0, tail


@check("cli_can_start_a_public_job",
       blocker="The CLI reaches load_builtins() before it ever looks at --algo, and "
               "load_builtins() was (until 2026-10-05) a VERBATIM mirror of the ENGINE's "
               "registry: it knows only "
               "`sac`, which a public box cannot construct. So the registry came back EMPTY "
               "and NotRegistered fired on a family the package genuinely ships.")
def _c5():
    p = subprocess.run([sys.executable, "-m", "vmaxrl", "--env", "inverted_pendulum",
                        "--env-family", "brax", "--algo", "ppo", "--preview"],
                       capture_output=True, text=True, cwd=str(ROOT), env=ENV, timeout=900)
    blob = (p.stderr or "") + (p.stdout or "")
    # NOT `returncode == 0` (which is what this asserted until 2026-08-10, and which this
    # check could therefore NEVER have satisfied): cli.py:307 stops the dry run with
    # `raise SystemExit("--preview given: ...")`, and SystemExit carrying a STRING exits 1 by
    # definition.  So the pass condition was unreachable on a fully working install -- the
    # exact mirror of the no-op check the B track found, which could never go red.  A gate
    # that cannot go green cannot confirm the fix it is guarding, and would have gone on
    # printing the big rock's name long after the rock was gone.
    #
    # The evidence this check actually wants is that the CLI RESOLVED a public family and got
    # as far as the launch point.  registry.get_algo(--algo) is cli.py:266 and the dry-run
    # stop is cli.py:307, so reaching the sentinel proves the algorithm resolved.
    if "No module named 'bench_algos'" in blob:
        return False, "ModuleNotFoundError: bench_algos (algos.py:56, via cli.py:253)"
    if "NotRegistered" in blob:
        line = [ln for ln in blob.splitlines() if "NotRegistered" in ln]
        return False, line[-1].strip()[:160]
    if "F-35 dry run" in blob:
        roster = [ln for ln in blob.splitlines() if ln.startswith("[registry]")]
        return True, (roster[-1][:160] if roster else "reached the launch point")
    last = [ln for ln in blob.strip().splitlines() if ln.strip()]
    return False, "exit %d :: %s" % (p.returncode, last[-1][:160] if last else "<no output>")


@check("sac_constructs_without_the_private_tree")
def _c6():
    """`sac` registers, builds, initialises, acts and updates in public state, and the whole
    process never even TRIES to import bench_algos (2026-10-05: SAC's mathematics moved into
    the library as algos_sac.py).  An import hook records every attempt, so an import that
    is attempted and fails is caught too, not only one that succeeds."""
    p = _py("""
        import sys
        tried = []
        class _Spy:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "bench_algos":
                    tried.append(name)
                return None
        sys.meta_path.insert(0, _Spy())
        import jax, jax.numpy as jnp
        from vmaxrl import registry
        from vmaxrl.api import Spec, MODE_EVAL_DET
        r = registry.load_builtins()
        assert "sac" in r["algos"], ("sac not registered", r.get("unavailable"))
        a = registry.get_algo("sac")
        a.build(Spec((3,)), Spec((1,)), {})
        st = a.init(jax.random.PRNGKey(0), Spec((3,)), Spec((1,)), {})
        act = a.act(st, jnp.zeros((2, 3)), jax.random.PRNGKey(1), MODE_EVAL_DET, {})
        pool = a.make_pool(Spec((3,)), Spec((1,)), {}, 1)
        pool = jax.tree.map(lambda x: x[0], pool)
        pool = a.pool_insert(pool, jnp.ones((300, 3)), jnp.zeros((300, 1)), jnp.ones((300,)),
                             jnp.ones((300, 3)), jnp.zeros((300,)))
        st, m = a.update(st, pool, {})
        loaded = sorted(n for n in sys.modules if n.split(".")[0] == "bench_algos")
        print("sac OK act%s c_loss=%.4g; bench_algos: tried=%s loaded=%s"
              % (tuple(act.shape), float(m["c_loss"]), tried, loaded))
        sys.exit(0 if not tried and not loaded else 3)
    """)
    tail = (p.stdout.strip().splitlines() or p.stderr.strip().splitlines() or ["<no output>"])[-1]
    return p.returncode == 0, tail


def main():
    print("=" * 78)
    print("PUBLIC STATE GATE  (no private bench_algos, no accelerator)")
    print("=" * 78)
    results = []
    for name, fn, blocker in CHECKS:
        try:
            ok, detail = fn()
        except Exception as e:                      # a check that cannot run is a FAIL
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append((name, ok, detail, blocker))
        print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
        print(f"          {detail}")
        if not ok and blocker:
            for line in textwrap.wrap(blocker, 66):
                print(f"          | {line}")

    n_pass = sum(1 for _, ok, _, _ in results if ok)
    print("-" * 78)
    print(f"gated checks actually evaluated ({len(results)}):")
    for name, ok, _, _ in results:
        print(f"  - {name} [{'PASS' if ok else 'FAIL'}]")
    if not results:
        print("VERDICT: VACUOUS PASS REFUSED -- 0 checks evaluated (CORE_API section 5)")
        return 1
    print("=" * 78)
    print(f"VERDICT: {n_pass}/{len(results)} PASS")
    if n_pass != len(results):
        print("A public install cannot yet run a job. The failing checks name why;")
        print("none of them is a mystery, and none of them is fixable in this tree alone.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
