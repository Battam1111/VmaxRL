# VmaxRL Benchmarks (`core-v1.22.0`)

All primary readings below were collected on **NVIDIA A100 80GB** on the modern JAX stack (`Python 3.12`, `jax 0.12.1`, `flax 0.12.12`, `optax 0.2.9`, `brax 0.14.2`, `mujoco` / `mujoco-mjx` / `mujoco-warp 3.17.0`, `warp-lang 1.20.0`, `playground 0.2.0`, driver `580.178.04`, `boot.pin_numerics` 43 checks / 0 violations).

Because upstream `brax 0.14.2` calls `jax.device_put_replicated` (removed in `jax 0.12.1`), competitor runs below supply a minimal 6-line `NamedSharding` shim so every framework executes on the identical stack.

## 1. Cross-Framework Head-to-Head (`M1` Throughput & `M2` Time-to-Target)

Measured across four workloads (`brax:ant` SAC, `brax:ant` PPO, Playground `G1JoystickFlatTerrain` PPO, and Playground `HumanoidWalk` & `G1` Warp SAC): **`510 / 510` `M1` steady-state throughput cells (0 failures)** and **`74` `M2` 5-seed learning-curve runs** on an exclusive 4-GPU A100 80GB PCIe node. Throughput is reported as outer process-wall difference `F = (S2 - S1) / (T2 - T1)` paired with in-process post-JIT steady rate and same-round A-vs-A self-control noise bands.

| Workload & Setting | VmaxRL (`core-v1.22.0`) | Competitor (`jax 0.12.1`) | Speedup (`V / X`) | Self-control band | `M2` Wall-Clock & Robustness Notes |
|---|---:|---:|---:|---:|---|
| `HumanoidWalk` (`nv=27`, Warp) SAC, **8 seeds** | **`77,046`** steps/s (`L=8` 1-JIT) | `8,245` steps/s (Brax 8-proc) | **`9.34x`** (`9.17x` post-JIT) | `0.49%` | VmaxRL `M2` **5/5** main + **2/2** rerun + `L=8` 0 failures. Single-seed time-to-target (`R*=768.4`): `426.0s` vs Brax `532.1s` median. Full 5M-step budget wall clock: VmaxRL `L=1` `454.9s` median, **`L=8` all 8 seeds `621.4s`** (median final return `666.8`) vs Brax `L=1` **`667.4s`** median across 4 completed main seeds (`665.6s` to `679.2s`; `seed 42` last eval `670.4s`); Brax crashed on seed 43 (`2/7` runs) after `njmax=128` overflow produced NaNs triggering `assert_is_replicated` |
| `HumanoidWalk` (`nv=27`, Warp) SAC, **1 seed** | **`14,197`** steps/s (`L=1`) | `8,999` steps/s (Brax `L=1`) | **`1.58x`** (`1.57x` post-JIT) | `6.21%` | VmaxRL `utd=0.25, n_envs=1024` + fused `bfloat16` CUDA kernels (`2.23x` over VmaxRL XLA at `L=8`) |
| `G1JoystickFlatTerrain` (`nv=35`, Warp) SAC, **1 seed** | **`12,981`** steps/s (`L=1`) | `5,426` steps/s (Brax `L=1`) | **`2.39x`** (`2.28x` post-JIT) | `1.68%` | VmaxRL `L=8` reaches **`53,648`** outer / **`40,721`** post-JIT steps/s (`9.89x` / `7.48x` total throughput vs Brax `L=1`) |
| `brax:ant` (`nv=14`, MJX) SAC, **8 seeds** | **`97,583`** steps/s (`L=8` 1-JIT) | `22,245` (Brax 8-proc) / `1,763` (`rejax` `vmap8`) | **`4.39x`** vs Brax / **`55.4x`** vs `rejax` | `2.61%` / `1.03%` | `M2` single-seed wall to `R*`: **`90.2s` vs Brax `138.1s`** (`R*=1,585.6`, **`+53.2%` faster**) and **`26.2s` vs `rejax` `83.2s`** (`R*=443.6`, **`3.17x` faster**; full 2M-step wall `172.5s` vs `811.2s`); `L=8` finishes **all 8 seeds in `249.1s`** (median return `2,342.3`); CUDA kernels beat XLA by **`2.36x`** and `f32` CUDA by **`1.15x`** |
| `brax:ant` (`nv=14`, MJX) PPO, **8 seeds** (`n_envs=4096`) | **`672,124`** steps/s (`L=8` 1-JIT) | `618,790` steps/s (Brax 8-proc) | **`1.09x`** (`1.06x` post-JIT) | `1.56%` (post-JIT) | Single-JIT `L=8` edges 8-process Brax and reaches **`4.15x`** over `rejax 0.1.3` `vmap8` (`591,073` vs `142,506` steps/s); single-seed `L=1` on-policy PPO favors Brax (`408k` vs `653k`, `0.63x`) and bare-loop PureJaxRL |
| `G1JoystickFlatTerrain` (`nv=35`, Warp vs MJX) PPO | **`96,240`** (`L=8`) / **`68,637`** (`L=1`) | VmaxRL MJX `40,072` (`L=8`) / `34,663` (`L=1`) | **`2.40x`** (`L=8`) / **`1.98x`** (`L=1`) | `2.43%` / `3.04%` | End-to-end PPO speedup from MuJoCo Warp over MJX inside VmaxRL; Playground's official Brax `n_envs=8192` config with asymmetric critic reaches `139.9k` (4-proc) / `156.6k` (`L=1`) |

## 2. MuJoCo Warp vs. MJX Physics Backend Calibration

Calibrated on NVIDIA A100 80GB PCIe using interleaved ABAB self-control rounds (0 NaN). `physics="auto"` routes GPU models with `nv >= 27` (`AUTO_WARP_MIN_NV`) to MuJoCo Warp and keeps low-DOF models on MJX.

| Environment | DOF (`nv`) | Worlds | MJX (steps/s) | MuJoCo Warp (steps/s) | Warp / MJX | Self-control band | Selected by `physics="auto"` |
|---|---:|---:|---:|---:|---:|---:|---|
| `brax:ant` | 14 | 8,192 | 1,097,604 | 286,659 | `0.261x` | `0.101` | MJX |
| `brax:humanoid` | 23 | 8,192 | 641,554 | 465,344 | `0.725x` | `0.104` | MJX |
| `HumanoidWalk` | 27 | 4,096 | 114,414 | 128,454 | **`1.123x`** | `0.090` | **Warp** |
| `T1JoystickFlatTerrainViaMakeEnv` | 29 | 4,096 | 57,316 | 96,472 | **`1.683x`** | `0.048` | **Warp** |
| `G1JoystickFlatTerrainViaMakeEnv` | 35 | 4,096 | 38,880 | 84,151 | **`2.164x`** | `0.204` | **Warp** |
| `ApolloJoystickFlatTerrainViaMakeEnv` | 38 | 4,096 | 71,854 | 90,372 | **`1.258x`** | `0.146` | **Warp** |

## 3. Hand-Written SAC CUDA Kernels (`vmaxrl.sac_cuda`) vs. XLA

Measured on NVIDIA A100-SXM4-80GB across 10-round `X-C-X'-C'` self-control loops (256 updates/call, 0 NaN). All 33 static `sm_80` shared libraries compile cleanly under `nvidia-cuda-nvcc==13.5.79` (all 12 `bfloat16` libraries report **0 bytes register spill**); GPU test suite `pytest tests/test_sac_cuda.py tests/test_envs_warp.py` passes **70/70** (12 skipped, 0 failed). 8-lane × 32-step neighbor isolation reads `lane0_max_abs_diff == 0.0` for both `bfloat16` and `float32`.

| Shape / Lanes | Precision | XLA (us/update) | `vmaxrl.sac_cuda` (us/update) | Speedup | Self-control band |
|---|---|---:|---:|---:|---:|
| `ant` (`obs=27, act=8`) / `L=8` | **`bfloat16` (`ldmatrix`)** | 732.6 | **298.9** | **2.450x** | 0.0058 |
| `ant` (`obs=27, act=8`) / `L=16` | **`bfloat16` (`ldmatrix`)** | 1,204.3 | **527.6** | **2.282x** | 0.0029 |
| `h1` (`obs=151, act=61`) / `L=8` | **`bfloat16` (`ldmatrix`)** | 1,045.3 | **406.4** | **2.572x** | 0.0038 |
| `h1` (`obs=151, act=61`) / `L=16` | **`bfloat16` (`ldmatrix`)** | 1,791.6 | **728.4** | **2.460x** | 0.0167 |
| `ant` (`obs=27, act=8`) / `L=8` | `float32` (TF32) | 926.4 | 348.7 | **2.657x** | 0.0037 |
| `ant` (`obs=27, act=8`) / `L=16` | `float32` (TF32) | 1,643.3 | 620.7 | **2.647x** | 0.0032 |
| `h1` (`obs=151, act=61`) / `L=8` | `float32` (TF32) | 1,320.0 | 471.2 | **2.802x** | 0.0043 |
| `h1` (`obs=151, act=61`) / `L=16` | `float32` (TF32) | 2,395.6 | 852.9 | **2.807x** | 0.0021 |

## 4. Offline Flow Matching (`vmaxrl.offline`) on Real OGBench

Verified on NVIDIA A100 80GB against real OGBench `cube-double` (1M transitions), 4 parallel seed lanes × 200,000 updates (`H=5` action chunking and `H=1` single-step) across BC flow matching, decoupled IQL critic, and 1-step distilled student: finite throughout, exact `0.0` neighbor isolation across all three learners, and verified lane-mixing fault injection.

## 5. Historical RTX 4090 Reference Readings (`jax 0.4.35`)

Preserved for historical cross-generation comparison:
- Single-card 8-lane grid vs sequential serial: **6.987x** end-to-end (range `[6.850, 7.290]`); vs concurrent single-lane processes on the same card: **2.817x** at 200k steps/lane, approaching **5.483x** at longer runs.
- `ppo_cat` CNN gradient rewrite: **-52.6% to -67.2%** per-update wall time across 16 to 64 lanes.
- `sac` default `bfloat16` GEMMs (pure XLA): **+12.0% to +17.9%** steady-state FPS on Brax `ant` with Gate III passed against `float32`.
