# Changelog

All notable changes to the public `vmaxrl` distribution are documented here.
The package distribution version (`pyproject.toml`, PEP 440) tracks releases independently from `vmaxrl.ENGINE_VERSION` (currently `core-v1.22.0`), which tracks the numeric execution path.

## [0.1.0] - 2026-12-11

Initial public release (`ENGINE_VERSION = "core-v1.22.0"`).

### Highlights
- **Single-JIT multi-lane engine (`vmaxrl.engine`, `vmaxrl.session.Grid`, `vmaxrl.exe_reuse`)**: Compiles `L` independent `(seed, hyperparameter)` lanes into one fused `jax.jit` program with bit-identical lane isolation (`NEIGHBOUR` `maxdiff == 0.0`), segmented execution, update-boundary forks, and manifest-verified executable reuse (`<store>/fast/digests.json`).
- **Tensor Core CUDA SAC (`vmaxrl.sac_cuda`)**: Hand-written `sm_80+` kernels with compact 2-byte `bfloat16` shared memory and hardware `ldmatrix` MMA exposed through `jax.ffi`, with CUDA-graph capture and automatic XLA fallback (`298.9 us`/update on A100 at `L=8`, `2.28x` to `2.57x` over XLA `bfloat16`).
- **Native MuJoCo Warp + MJX (`vmaxrl.envs_warp`)**: Unified `physics="mjx" | "warp" | "auto"` across Brax and MuJoCo Playground with in-graph contact-overflow masking (`strict` debug mode supported) and calibrated `nv >= 27` GPU auto-routing.
- **Offline flow-matching RL (`vmaxrl.offline`)**: Pure JAX/Flax/Optax OGBench loader, BC flow matching (`euler_sample` with optional Q-gradient guidance), decoupled IQL critic, and one-step distilled student (FQL route) under `LaneTrainer`.
- **Modern JAX stack**: Python `>= 3.12`, `jax 0.12.1`, `flax 0.12.12`, `optax 0.2.9`, `brax 0.14.2`, `mujoco` / `mujoco-mjx` / `mujoco-warp 3.17.0`, `warp-lang 1.20.0`, `playground 0.2.0`.
- **Verification & statistics**: Standing CPU/GPU isolation and contract suite (`tests/run_tests.py`) and standalone anytime-valid sequential statistics package (`avstat/`, 135 tests).
