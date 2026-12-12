# Architecture & Engineering Guide

This guide covers the internals behind VmaxRL's single-JIT multi-lane engine, MuJoCo Warp backend, hand-written CUDA SAC kernels, offline flow-matching learners, and isolation guarantees.

## 1. Physics Backends: MJX and MuJoCo Warp (`vmaxrl.envs_warp`)

Both `BraxEnv` and `PlaygroundEnv` expose a unified `physics="mjx" | "warp" | "auto"` option:
- **Pool sizing**: `warp_naconmax` sets the total contact pool across all vmapped worlds (`lanes * n_envs`), or pass `warp_n_worlds` to multiply the per-world default in `envs_warp.POOL`; `warp_njmax` sets constraint rows per world.
- **Shared leaves & autoreset**: `WarpEnvWrapper` discovers non-vmapped Warp Data leaves via `jax.eval_shape`, strips them for the engine's leaf-wise autoreset, and reinjects them at each step. When the wrapped base environment declares slots (`slot_schema()`, `prepare_slots()`, `reset_s()`, `step_s()`), `WarpEnvWrapper` probes against reference slots at construction and forwards the slotted API, `truncation_semantics`, and `backing` transparently.
- **Island table hygiene**: When `SLEEP` is disabled, `WarpEnvWrapper.reset` explicitly zeroes `_impl.map_dof2idof` and `_impl.map_idof2dof`.
- **Overflow protection**: Default `warp_check_overflow=True` checks Warp overflow bits outside `OVERFLOW_IGNORE` (`ITERATIONS | LS_ITERATIONS`) inside the compiled graph and marks overflowing worlds as `NaN` with zero host-callback overhead; `warp_check_overflow="strict"` raises `WarpOverflowError` immediately for debugging and tests.
- **Auto selection**: `physics="auto"` selects `"mjx"` on CPU and `"warp"` on GPU for high-DOF models (`nv >= 27`, calibrated in [BENCHMARKS.md](BENCHMARKS.md)).

## 2. Per-Environment Dynamic Physics DR & Read-Only Probes (`vmaxrl.dr`)

`vmaxrl.dr` is import-inert (importing it pulls neither `jax`, `mujoco`, nor `warp`) and cleanly separates generic batched physics randomization and probe execution from research-specific schedulers:

- **Zero-recompile distribution slots (`DRDim`, `DRSpec`)**: Declares a fixed-width `d`-dimensional vector `xi` (`kind="physical" | "dummy" | "custom"`) and generates per-lane `SlotSpec` entries for either `sampler="beta"` (`dr_alpha`, `dr_beta`, and nominal-centered `dr_scale` so `0` pins at nominal and `1` spans `[low, high]`) or `sampler="uniform_box"` (`dr_lo`, `dr_hi`). `sample_xi` consumes a fixed number of RNG draws regardless of slot values to preserve common random numbers and lane RNG isomorphism.
- **Composable state (`DRState`, `DynamicDREnv`, `make_playground_dr_env`)**: Carries `(inner, xi, extra=())` as top-level batched PyTree leaves. Wrapping `DynamicDREnv` inside `WarpEnvWrapper` strips Warp's `DATA_NON_VMAP` leaves while keeping `xi` and optional per-env `extra` (for example, an observation history buffer that auto-clears on episode reset) batched for `session.Grid`. On NVIDIA A100 80GB (`G1JoystickFlatTerrain`, `nv=35`, 4,096 worlds), 7-dim per-world `mjx.Model` replacement sustains **142,800 env-steps/s** (**1.012x** vs static model, 1 XLA compile, 0 overflow). Note for MuJoCo Warp models with explicit contact `<pair>` definitions (such as Unitree G1 feet): randomize `pair_friction`, not only `geom_friction`.
- **Read-only probes (`extract_xi`, `build_branch_rollout`, `build_anchor_collector`)**: Once-jitted, side-effect-free kernels that never touch training RNG or replay buffers and verify `chunk_size <= WarpPool.n_worlds` at build time. `build_branch_rollout` takes a traced `int32 dim_idx` (`< 0` skips override for exact self-control, guarded against negative indexing) so all `d` dimensions share a single XLA compilation; `build_anchor_collector` rolls out fresh episodes under arbitrary DR slots (with `keep_states=False` for fast unbiased evaluation).

## 3. Precision, Asymmetric CUDA SAC, Executable Reuse, and Memory Control

- **`bfloat16` GEMMs (`compute_dtype`)**: `sac` defaults to `DEFAULT_COMPUTE_DTYPE = "bfloat16"` (`src/vmaxrl/algos_sac.py`) while keeping parameters, optimizer states, losses, and `float32` evaluation intact. Pass `hp={"compute_dtype": "float32"}` for full `fp32`.
- **Hand-written CUDA SAC & zero-copy asymmetric Actor-Critic (`vmaxrl.sac_cuda`)**: `sm_80+` kernels in `src/vmaxrl/sac_cuda/cuda/` store activations in compact 2-byte `TileBf16` shared memory and issue hardware `ldmatrix.x4(.trans)` Tensor Core MMA instructions, fusing critic, actor, alpha, and Adam/Polyak updates behind `jax.ffi` with CUDA-graph capture and silent XLA fallback when no CUDA compiler or GPU is available. Setting static hp `actor_obs_dim` (`1 <= actor_obs_dim < obs_dim`) makes the actor read only `obs[..., :actor_obs_dim]` (zero privilege leakage) while the double critic reads the full `obs_dim`; `sac_cuda` passes `ld = obs_dim` with `K = actor_obs_dim` (`aL0`) and `M = actor_obs_dim` (`awg`) directly to the existing kernels with zero buffer copies. Verified on A100 80GB (`L=8`) across `15/27`, `103/220`, and `499/620` shapes: **2.49x to 2.70x** (`bfloat16`, `326.4` to `598.7 us`/update) and **2.60x to 3.13x** (`float32`) faster than XLA, with `0.0` privilege leakage and `0.0` neighbor isolation.
- **Executable reuse & untraced fast keys (`vmaxrl.exe_reuse`)**: Enabled by default (`GRID_EXE_REUSE_FAST_KEY=1`; set `0` to always trace or `check` to verify). Keys each compiled program by its inputs, environment variables (excluding session variables in `_FAST_ENV_SESSION`), and a mechanical manifest (`<store>/fast/manifests/`, digest cache `<store>/fast/digests.json`) covering every loaded non-stdlib module including `.so` extensions, Cython utility modules (`_cyutility`), and namespace packages.
- **Shared-GPU memory policy**: Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION` in the shell (which always wins over code arguments) or call `boot.configure(gpu_mem_fraction=..., preallocate=False)` before importing `jax`. `RunReport.memory` reports `live_bytes`, `peak_bytes_in_use`, and `bytes_limit`.
- **Optional one-shot autotuning**: `GRID_AUTOTUNE=once` (off by default; default `GRID_AUTOTUNE=pin` keeps XLA autotune level 0) persists per-fusion GEMM choices per GPU/driver/CUDA key.

## 4. Segmented Sessions, Truncation Semantics, and Additional Environments

- **`vmaxrl.session.Grid`**: Runs fixed-shape lane grids in segments, forks lanes from multiple sources at update boundaries, and evaluates against frozen reference task sets (`examples/maze_credit_segments.py`, `examples/maze_credit_blocks.py`).
- **Strict truncation semantics & dual-mask on-policy hook**: Environments setting `truncation_semantics = "reports_truncated"` supply explicit `info["terminated"]` and `info["truncated"]`; `Grid` stores `terminated` into the buffer and resets on `truncated | at_limit` without conflating time-limit truncation with true termination. On-policy algorithms declaring `accepts_reset_done = True` receive `reset_done` in `pool_insert(..., reset_done=...)` for strict dual-mask GAE.
- **Task-pool maze (`vmaxrl.envs_taskpool`) & `ppo_cat`**: Categorical PPO (ported from purejaxrl) with MLP or fast CNN torso (`torso="cnn"`), `O(log P)` binary-search level sampling, and potential-based shaping.
- **Optional `dm_control` dog & Playground humanoids**: `DogStand` / `DogWalk` / `DogRun` (`envs_dog.py`, reads the `dm_control` dog MJCF assets from `GRID_DMC_SUITE_DIR` or an installed `dm_control` checkout, Apache-2.0) and seven `mujoco_playground` humanoid locomotion tasks (`envs_humanoid.py`, `...ViaMakeEnv`).

## 5. Isolation Contract & Prior Art

VmaxRL's multi-lane isolation contract enforces four properties simultaneously:
1. **Whole-run unit**: Isolation is verified across full training runs with replay buffers and optimizer state, not isolated primitives.
2. **Hyperparameter lanes**: Lanes vary by both seed and traced hyperparameters, not only data-batch elements.
3. **Bit-level isolation (`NEIGHBOUR` gate)**: Verified with exact `0.0` neighbor invariance on CPU and deterministic GPU environments (and `maxdiff == 0.0` across all three `vmaxrl.offline` learners, with lane-mixing fault injection verified to fail).
4. **Standing mechanical gates**: Enforced continuously via `tests/run_tests.py`, `tools/public_state_gate.py`, and GitHub Actions CI.

Prior art credited: JAX's `lax_vmap_test._CheckBatching`, DeepMind's `mctx` (batching invariant tests), `chex`'s ULP testing ideas, Howard/Ramdas/McAuliffe/Sekhon and Waudby-Smith/Ramdas for anytime-valid confidence sequences in `avstat/`, `rliable` for robust aggregates, AdaStop (`rlberry`) for group-sequential testing when the stopping horizon is fixed in advance, and MLPerf Training Rules.
