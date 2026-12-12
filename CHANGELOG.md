# Changelog

All notable changes to the public `vmaxrl` distribution are documented here.
The package distribution version (`pyproject.toml`, PEP 440) tracks releases independently from `vmaxrl.ENGINE_VERSION` (currently `core-v1.25.0`), which tracks the numeric execution path.

## [0.2.1] - 2026-12-12

Upstream-defaults hardening release (`ENGINE_VERSION = "core-v1.25.0"`).

### Fixed
- **Never undercut upstream `mujoco_playground` `njmax` (`vmaxrl.envs_warp`)**:
  - `resolve_pool` now queries `upstream_playground_njmax(env_id)` (rounded up via `warp_size_ladder`) as a hard floor whenever `warp_njmax` is not explicitly specified, eliminating 12 cases where VmaxRL's `POOL` / `POOL_DEFAULT` previously lowered upstream constraint budgets (including `HumanoidWalk` `250 -> 128`, `CheetahRun` `100 -> 64`, `Go1Getup` `250 -> 128`, and `PandaRobotiqPushCube` `256 -> 128`).
  - Updated `POOL` defaults for `HumanoidWalk`, `HumanoidRun`, `HumanoidStand`, and `G1JoystickFlatTerrain` to `njmax=256` (verified at `0` `nefc overflow` rows across 20x8x5M-step A100 runs) and `CheetahRun` to `128`.
- **Safe default `physics="mjx"` for native `PlaygroundEnv` (`vmaxrl.envs`)**:
  - Constructing `PlaygroundEnv(env_id)` with `physics=None` on a native `mujoco_playground 0.2.0` task (whose upstream configs default to `impl="warp"`) now selects `"mjx"` by default (matching `BraxEnv`) instead of building an unwrapped Warp environment that fails the engine's leaf-wise autoreset. Pass `physics="warp"` or `physics="auto"` with `warp_n_worlds=...` to run MuJoCo Warp behind `WarpEnvWrapper`. Bench-only ids (`h1-*`, `hb14_*`, `gym_*`) remain unchanged.

## [0.2.0] - 2026-12-12

Research-integration release (`ENGINE_VERSION = "core-v1.24.0"`). All existing `v0.1.0` default programs and isolation guarantees are preserved bit-for-bit.

### Added
- **Per-environment dynamic physics DR and read-only rollout probes (`vmaxrl.dr`)**:
  - `DRDim` and `DRSpec` declare fixed-width `d`-dimensional parameter vectors (physical, dummy, or custom dims) with zero-recompile `SlotSpec` distributions (`beta` with nominal-centered `dr_scale`, or `uniform_box`) and fixed RNG consumption for common random numbers.
  - `DRState(inner, xi, extra=())`, `DynamicDREnv`, and `make_playground_dr_env` carry per-env physics parameters and optional custom per-env state (e.g., observation history buffers that auto-clear on episode reset) as batched leaves cleanly composable inside `WarpEnvWrapper`. Verified on NVIDIA A100 80GB with `G1JoystickFlatTerrain` (`nv=35`) at 4,096 worlds: **142,800 env-steps/s** with 7-dim per-world `mjx.Model` replacement (**1.012x** vs static model, 1 XLA compile, 0 overflow).
  - `extract_xi`, `build_branch_rollout` (traced `int32 dim_idx` with `< 0` self-control sentinel sharing 1 XLA compile across all dimensions), and `build_anchor_collector` (arbitrary DR slots, `keep_states=False` for fast unbiased evaluation) enforce `chunk_size <= WarpPool.n_worlds` at build time and never touch training RNG.
- **Asymmetric actor-critic SAC with zero-copy CUDA kernels (`actor_obs_dim`)**:
  - `algos_sac.make_algo`, `SACAdapter`, and `vmaxrl.sac_cuda` accept optional static hp `actor_obs_dim` (`1 <= actor_obs_dim <= obs_dim`). When `< obs_dim`, the actor reads only `obs[..., :actor_obs_dim]` (strict zero privilege leakage) while the double critic reads the full `obs_dim`.
  - `vmaxrl.sac_cuda` reuses the existing leading-dimension stride (`ld = obs_dim`) on `aL0` and `awg` so asymmetric actor-critic runs natively on the `bfloat16` Tensor Core and `float32` CUDA kernels with zero buffer copy and zero `.cu` changes. Verified on NVIDIA A100 80GB at `L=8` across three asymmetric shapes (`15/27`, `103/220`, `499/620`): **2.49x to 2.70x** (`bfloat16`: `326.4` / `409.8` / `598.7 us` per update) and **2.60x to 3.13x** (`float32`) faster than XLA, with `0.0` privilege leakage and `0.0` neighbour isolation across all 6 configurations.
- **Slotted `WarpEnvWrapper` passthrough (`vmaxrl.envs_warp`)**:
  - `WarpEnvWrapper` now forwards `slot_schema()`, `prepare_slots()`, `reset_s()`, `step_s()`, `truncation_semantics`, and `backing`, probing the stripped leaf tree against reference slots at construction.
- **`session.Grid` truncation semantics & dual-mask on-policy hook (`vmaxrl.session`)**:
  - `Grid` honours `env.truncation_semantics == "reports_truncated"`, writing `info["terminated"]` verbatim into the buffer while resetting episodes on `info["truncated"] | at_limit`.
  - On-policy algorithms declaring `accepts_reset_done = True` receive `reset_done` in `pool_insert(..., reset_done=...)` for strict dual-mask GAE without packing flags into observations.

### Fixed
- `session.Grid` no longer calls `jax.vmap(lane_derived)` when `prepare_slots` is absent, fixing grids whose environment declares an empty `slot_schema()`.

## [0.1.0] - 2026-12-11

Initial public release (`ENGINE_VERSION = "core-v1.22.0"`).

### Highlights
- **Single-JIT multi-lane engine (`vmaxrl.engine`, `vmaxrl.session.Grid`, `vmaxrl.exe_reuse`)**: Compiles `L` independent `(seed, hyperparameter)` lanes into one fused `jax.jit` program with bit-identical lane isolation (`NEIGHBOUR` `maxdiff == 0.0`), segmented execution, update-boundary forks, and manifest-verified executable reuse (`<store>/fast/digests.json`).
- **Tensor Core CUDA SAC (`vmaxrl.sac_cuda`)**: Hand-written `sm_80+` kernels with compact 2-byte `bfloat16` shared memory and hardware `ldmatrix` MMA exposed through `jax.ffi`, with CUDA-graph capture and automatic XLA fallback (`298.9 us`/update on A100 at `L=8`, `2.28x` to `2.57x` over XLA `bfloat16`).
- **Native MuJoCo Warp + MJX (`vmaxrl.envs_warp`)**: Unified `physics="mjx" | "warp" | "auto"` across Brax and MuJoCo Playground with in-graph contact-overflow masking (`strict` debug mode supported) and calibrated `nv >= 27` GPU auto-routing.
- **Offline flow-matching RL (`vmaxrl.offline`)**: Pure JAX/Flax/Optax OGBench loader, BC flow matching (`euler_sample` with optional Q-gradient guidance), decoupled IQL critic, and one-step distilled student (FQL route) under `LaneTrainer`.
- **Modern JAX stack**: Python `>= 3.12`, `jax 0.12.1`, `flax 0.12.12`, `optax 0.2.9`, `brax 0.14.2`, `mujoco` / `mujoco-mjx` / `mujoco-warp 3.17.0`, `warp-lang 1.20.0`, `playground 0.2.0`.
- **Verification & statistics**: Standing CPU/GPU isolation and contract suite (`tests/run_tests.py`) and standalone anytime-valid sequential statistics package (`avstat/`, 135 tests).
