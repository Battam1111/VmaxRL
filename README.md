<div align="center">

<a href="assets/logo-light.svg#gh-light-mode-only"><img src="assets/logo-light.svg#gh-light-mode-only" width="320" alt="VmaxRL: single-JIT multi-lane RL engine"></a><a href="assets/logo-dark.svg#gh-dark-mode-only"><img src="assets/logo-dark.svg#gh-dark-mode-only" width="320" alt="VmaxRL: single-JIT multi-lane RL engine"></a>

<p><strong>High-throughput JAX engine for RL and robotics: single-JIT multi-lane sweeps, BF16 Tensor Core CUDA SAC, MuJoCo Warp physics, and offline flow-matching policies.</strong></p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square" alt="License Apache-2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-2563EB?style=flat-square" alt="Python 3.12+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/JAX-0.12.1-0F766E?style=flat-square" alt="JAX 0.12.1"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/MuJoCo_Warp-3.17.0-0F766E?style=flat-square" alt="MuJoCo Warp 3.17.0"></a>
  <a href="src/vmaxrl/version.py"><img src="https://img.shields.io/badge/Engine-core--v1.25.0-475569?style=flat-square" alt="Engine core-v1.25.0"></a>
</p>

<p><strong>Languages:</strong> English · <a href="docs/i18n/README_zh.md">中文</a> · <a href="docs/i18n/README_ja.md">日本語</a></p>

</div>

RL experiments train grids of seeds and hyperparameters, not single curves. Separate processes duplicate compilation and fragment GPU memory; ad-hoc `vmap` scripts silently couple runs or stall on off-policy updates and high-DOF contacts.

**VmaxRL** fuses `L` independent `(seed, hyperparameter)` **lanes** into one compiled GPU program on the modern JAX stack (`jax 0.12.1`, `mujoco-warp 3.17.0`, `playground 0.2.0`, `brax 0.14.2`), with enforced bit-identical lane isolation (swapping neighbor lanes gives `NEIGHBOUR` `maxdiff == 0.0`).

```python
from vmaxrl import boot
boot.configure()                                              # XLA flags + cache before jax

from vmaxrl import ENGINE_VERSION, engine, registry
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink

registry.load_builtins()                                      # explicit (inert import)
env = registry.get_env("brax", env_id="ant", physics="auto")  # GPU nv>=27 -> MuJoCo Warp
algo = registry.get_algo("sac")                               # BF16 Tensor Core CUDA kernels
report = engine.run(
    algo, env, LaneSpec(seeds=list(range(8))),
    RunCfg(total_steps=200_000, n_envs_per_lane=1024),
    LocalDirSink("runs/ant_sac8", engine_ver=ENGINE_VERSION),
)
print(report.throughput["steady_grid_fps"])                   # 97583.0 steps/s on A100 80GB
```

## See It Run

Same NVIDIA A100 80GB GPU, same MuJoCo Warp `HumanoidWalk` (`nv=27`) SAC 5M-step budget, same wall clock: VmaxRL finishes **all 8 isolated seeds in one `jax.jit`** in **621.4 s** (**9.34x** faster than 8-process Brax, 0 crashes), faster than Brax completes a single seed (5M-step median **667.4 s** across 4 completed seeds; 2/7 trials crashed on seed 43 after `njmax=128` overflow).

<p align="center">
  <a href="assets/demo-grid-light.gif#gh-light-mode-only"><img src="assets/demo-grid-light.gif#gh-light-mode-only" width="800" alt="Real-time A100 80GB comparison of 8 isolated MuJoCo HumanoidWalk SAC lanes in one jax.jit against Brax"></a><a href="assets/demo-grid-dark.gif#gh-dark-mode-only"><img src="assets/demo-grid-dark.gif#gh-dark-mode-only" width="800" alt="Real-time A100 80GB comparison of 8 isolated MuJoCo HumanoidWalk SAC lanes in one jax.jit against Brax"></a>
</p>

## Benchmarks (NVIDIA A100 80GB)

Measured on one shared modern stack (`Python 3.12`, `jax 0.12.1`, `brax 0.14.2`, `mujoco-warp 3.17.0`, `playground 0.2.0`; 510/510 steady-state cells passed with self-control noise bands).

<p align="center">
  <a href="assets/benchmarks-a100-light.svg#gh-light-mode-only"><img src="assets/benchmarks-a100-light.svg#gh-light-mode-only" width="900" alt="VmaxRL A100 80GB cross-framework throughput and time-to-target wall clock benchmarks"></a><a href="assets/benchmarks-a100-dark.svg#gh-dark-mode-only"><img src="assets/benchmarks-a100-dark.svg#gh-dark-mode-only" width="900" alt="VmaxRL A100 80GB cross-framework throughput and time-to-target wall clock benchmarks"></a>
</p>

Single-seed `L=1` on-policy PPO still favors Brax and bare-loop PureJaxRL; multi-seed `L=8` PPO reaches **1.09x** over 8-process Brax (`672k` vs `619k`) and **4.15x** over `rejax`, while MuJoCo Warp lifts Unitree `G1` PPO by **2.40x** over MJX. Full tables, ablations, and protocol: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Architecture & Key Capabilities

<p align="center">
  <a href="assets/architecture-and-kernels-light.svg#gh-light-mode-only"><img src="assets/architecture-and-kernels-light.svg#gh-light-mode-only" width="900" alt="VmaxRL single-JIT multi-lane architecture, MuJoCo Warp DOF crossover at nv=27, and BF16 CUDA SAC kernel latency"></a><a href="assets/architecture-and-kernels-dark.svg#gh-dark-mode-only"><img src="assets/architecture-and-kernels-dark.svg#gh-dark-mode-only" width="900" alt="VmaxRL single-JIT multi-lane architecture, MuJoCo Warp DOF crossover at nv=27, and BF16 CUDA SAC kernel latency"></a>
</p>

- **Multi-lane grids & fast startup (`engine`, `session.Grid`, `exe_reuse`)**: Fused single-JIT sweeps with segmented runs, update-boundary forks, strict `reports_truncated` / dual-mask on-policy support, and ~3.5 s warm startup via manifest-checked executable reuse (`<store>/fast/digests.json`).
- **Tensor Core CUDA SAC (`vmaxrl.sac_cuda`)**: Hand-written `sm_80+` `bfloat16` `ldmatrix` kernels via `jax.ffi` with CUDA-graph capture, 0 bytes spill, optional zero-copy asymmetric actor-critic (`actor_obs_dim`), and automatic XLA fallback (`cuda_kernels="on"` for strict CUDA): **298.9 us**/update on A100 at `L=8` (**2.28x to 2.57x** faster than XLA).
- **Native MuJoCo Warp + per-env dynamic DR (`vmaxrl.envs_warp`, `vmaxrl.dr`)**: Unified `physics="mjx" | "warp" | "auto"` across Brax and Playground with slotted `WarpEnvWrapper`, in-graph overflow masking, calibrated `nv >= 27` GPU auto-routing (up to **2.16x** physics / **2.40x** PPO speedup on Unitree `G1`), per-world `mjx.Model` dynamic DR (4,096 G1 worlds at **142.8k steps/s**, **1.012x** vs static model, 1 XLA compile), and read-only branch rollout probes.
- **Offline flow-matching RL (`vmaxrl.offline`)**: Pure JAX/Flax/Optax OGBench loader, BC flow matching (`euler_sample`), decoupled IQL critic, and 1-step distillation (FQL route) verified on 1M-transition `cube-double` with `0.0` neighbor isolation.

**Scope & non-goals:** Built for single-GPU multi-lane continuous control, high-DOF robotics, and offline flow-matching RL; intentionally omits heterogeneous cross-env batching, multi-host training, and LLM post-training. Design details: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Quick Start

Requires **Python >= 3.12** (see **[docs/QUICKSTART.md](docs/QUICKSTART.md)** for `cuda12`/`cuda13` driver notes and full online/offline Python APIs):

```bash
git clone https://github.com/Battam1111/VmaxRL.git && cd VmaxRL
pip install '.[brax,playground,cuda13]'   # or '.' (CPU) / '.[brax]' / 'cuda12'
python tests/run_tests.py                 # checklist-enforced test & isolation suite
python examples/brax_sac_8lane.py --cpu --backend positional --lanes 2 --steps 64 --envs 8 --out results/smoke_sac
python examples/offline_flow_ogbench.py --synthetic --cpu
```

| Directory | Contents |
|---|---|
| `src/vmaxrl/` | Engine, `sac`/`ppo`/`td3`/`dqn`/`ppo_cat`, `envs_warp`, `dr`, `sac_cuda`, `offline` |
| `examples/` · `tests/` | Online & offline examples; unit, isolation, and fast-key suite |
| `avstat/` · `tools/` | Standalone anytime-valid sequential statistics (135 tests); public-state & cache gates |
| `docs/` | [QUICKSTART.md](docs/QUICKSTART.md) · [BENCHMARKS.md](docs/BENCHMARKS.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) |

## Citing & License

```bibtex
@software{vmaxrl,
  title   = {VmaxRL: Single-JIT Multi-Lane Reinforcement Learning Engine},
  author  = {Chen, Yanjun},
  year    = {2026},
  version = {0.2.1},
  url     = {https://github.com/Battam1111/VmaxRL},
  note    = {Engine version core-v1.25.0}
}
```

Record `vmaxrl.ENGINE_VERSION` (`core-v1.25.0`) for numeric reproducibility. Licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).

<details>
<summary>Provenance &amp; external reference disclosure (historical private dev tree)</summary>

> **Not carried by the public tree.** Each file named in this paragraph **does not ship with the public tree**: it lives in the private repository that holds the historical reference implementation and internal measurement harness around the engine, and none of them was dropped from this package by accident. Historical reference and benchmark scripts cited in module docstrings and provenance records: `bench_algos.py` (whose SAC path now lives natively in `src/vmaxrl/algos_sac.py`), `train_bench.py`, `grid_train.py`, `eval_bench.py`, `train_fc2.py`, `throughput_bench.sh`, `pack_bench_parse.py`, `mem_truth.sh`, and `RAW.txt`. Internal gates and diagnostics: `equiv_gate_t1.py`, `judge_t2.py`, `mem_table.py`, `diag_trunc.py`, `cb_numeric_check.sh`, `mjx_env_multitask.py`, and `NUMERICS_DECLARATION.md`. Internal documents and records: `CORE_API.md` (this package publishes `docs/CONTRACT.md`), `DERIVATION.md`, `MERGE_MANIFEST.md`, `04_records/2026-08-05_command_buffer_default_change/` (`VERDICT.md`, `CBCHECK2.log`), `04_records/2026-10-05_sac_moved_into_library/`, and `2026-08-04_prior_art_check.md`.

</details>
