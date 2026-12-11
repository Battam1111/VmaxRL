"""`python -m vmaxrl ...` -> the CLI in cli.py (same flags as the campaign's grid_train.py).

Kept separate from cli.py because importing cli.py has SIDE EFFECTS by design: it runs
boot.configure() at module level, which must happen before jaxlib is imported.  A user who
only wants the library never imports this module, and `import vmaxrl` stays inert.

IT ALSO SHIPS THE MANIFEST, and the ordering is load-bearing (2026-08-10).  cli.py calls
registry.load_builtins() and then get_algo(--algo), and load_builtins() was then a VERBATIM
mirror of the private engine's core/registry.py: it registers what the ENGINE considers
builtin, which is `sac` alone.  On a public install sac was then unavailable, so the registry
came back EMPTY and every family this package actually ships was unreachable from its own
command line -- `--algo ppo` died on NotRegistered with `Registered: []`.  Shipping
vmaxrl.shipped here is the package stating its own roster through the contract-sanctioned
path (each adapter module's own register(), registry.py's second sentence), before the CLI
looks at --algo.

WHY HERE AND NOT IN load_builtins(): until 2026-10-05 that function was upstream and
VERBATIM, so changing it was a core change with a contract question attached, and both
stopped at the driver.  (Since 2026-10-05 the library is the only canonical copy of the
engine, so registry.py is edited here; this entry point was left as it is.)  The
resulting asymmetry -- this entry point ships four families, load_builtins() reports one --
is deliberate, documented in shipped.py, and the residual is on the board.  Registration
stays EXPLICIT and happens at a named call site either way; nothing here registers as a
side effect of an import, which is the rule CORE_API section 2 actually protects.
"""
from .cli import main                    # module-level boot.configure(), before jaxlib

if __name__ == "__main__":
    from .shipped import register_shipped

    register_shipped(overwrite=True)     # the package's roster, then the engine's builtins
    main()
