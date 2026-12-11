"""core -- the universal grid-vmap RL training core (CORE_API.md v0 contract, v1 impl).

The engine trains L LANES inside one jit.  A lane = one (seed, traced-hp) cell of an
experiment grid on a single env.  Nothing in this package knows about any particular
research project: the algorithm
enters through AlgoAdapter, the environment through EnvAdapter, the artifacts through
ArtifactSink, and all three are looked up in an EXPLICITLY populated registry.

Import order matters and is deliberate: `import core` pulls in NOTHING but the version and
the API surface.  Adapters are registered by an explicit `core.registry.load_builtins()` or
by calling a module's own `register()`.  There is no import-time side effect anywhere in
this package (CORE_API section 2: no sitecustomize-style implicit registration -- the case
that produced cwd-dependent env names and split behaviour across two instances).

CONFORMANCE
===========
Section-by-section against CORE_API.md v0.  "amended" means the divergence is argued in
core/api.py's header and raised for the contract owner, never taken silently.

  1  AlgoAdapter          MET, amended (A1 pool-not-batch, A2 algo-owned pool layout,
                          A3 5 modes not 3, A4 learning_starts is algo-owned).
                          Shipped: sac -- core/algos.py.  The project's own research
                          family (tac_kappa) is deliberately NOT shipped: it lives out of
                          tree in private_adapters/, subclasses core/algos.py's
                          _BenchAlgoAdapter and registers itself, which is the same path a
                          third-party family takes (2026-08-04, Captain's ruling).  That
                          it is expressible from outside is what shows the contract is not
                          tac-shaped -- the gates run it through that path.
                          "update must be vmappable / fixed rng order / traced hp as
                          arguments" all hold; the three gates are the evidence.
  2  EnvAdapter           MET.  playground + brax -- core/envs.py.  Registration is
                          explicit (core/registry.py: load_builtins() or a module's own
                          register()); NOTHING registers at import time.  Autoreset is the
                          engine's, unconditional; brax is taken bare so its own
                          AutoResetWrapper cannot double-reset underneath.
  2b BACKING + host       MET (section 2 amendment of 2026-08-04).  EnvAdapter.backing is
     memory pre-check     declared "device" by both shipped families; the engine runs
                          host_memory_precheck() on EVERY run, reads the ceiling from the
                          CGROUP (never /proc/meminfo -- that host figure is what misled the
                          fan-out that killed an instance), and refuses a process-backed
                          launch above 60% headroom or with an unreadable limit.  Verdict
                          and numbers go into every lane manifest and the RunReport.
                          Device-backed = zero cost, but still executed so it cannot rot.
  3  GridTrainer          MET.  run(algo, env, lanes, cfg, sink) -> RunReport --
                          core/engine.py.  LaneSpec = seeds x traced_hp_grid (seed-major,
                          documented as part of the contract).  Zero crosstalk and rng
                          isomorphism are gate-verified, not asserted.
  4  ArtifactSink         MET.  LocalDirSink (default) + FilingSink (the five-piece,
                          deliberately an adapter, not core) -- core/sinks.py.  Every write
                          is staged + os.replace'd with ENOSPC retry; lane_final lands last
                          and IS lane completion.  Heartbeat cadence is RunCfg.heartbeat_s,
                          default 60 s (contract ceiling 120 s).
  5  Assurance layer      PARTIAL, and deliberately so.  gates/ is the existing
                          equiv_gate_t1.py + judge_t2.py + ci_gate, now family-parameterised
                          rather than rebuilt; benchprotocol is INFRA-1's fps_metrics.py,
                          imported rather than reimplemented; watchdog is the workflow's.
                          avstat/ is NOT built -- it is not on the acceptance list and
                          STAT_PROTOCOL is still a draft pending its calibration study.
  6  Acceptance list      All six met; evidence in the delivery report.
  7  Non-goals            Respected: no on-policy family, no cross-env heterogeneous
                          batching, no multi-host, no batched terminal eval.

KNOWN LIMIT (raised, not worked around): utd and network width CANNOT be traced lane axes
-- utd sets the update-scan length and width sets parameter shapes, both static in any jit.
The traced non-dose axis shipped instead is explore_scale, which is bit-identical to the
reference sampler at 1.0.  See core/algos.py.
"""
from .version import ENGINE_VERSION  # noqa: F401

__all__ = ["ENGINE_VERSION"]
