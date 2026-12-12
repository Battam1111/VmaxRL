<div align="center">

<a href="../../assets/logo-light.svg#gh-light-mode-only"><img src="../../assets/logo-light.svg#gh-light-mode-only" width="320" alt="VmaxRL：单次 jax.jit 多通道强化学习引擎"></a><a href="../../assets/logo-dark.svg#gh-dark-mode-only"><img src="../../assets/logo-dark.svg#gh-dark-mode-only" width="320" alt="VmaxRL：单次 jax.jit 多通道强化学习引擎"></a>

<p><strong>面向强化学习与机器人控制的高吞吐 JAX 引擎：单次 jax.jit 多通道零串扰网格、BF16 Tensor Core CUDA SAC、MuJoCo Warp 物理后端与离线 flow-matching 策略。</strong></p>

<p>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square" alt="License Apache-2.0"></a>
  <a href="../../pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-2563EB?style=flat-square" alt="Python 3.12+"></a>
  <a href="../../pyproject.toml"><img src="https://img.shields.io/badge/JAX-0.12.1-0F766E?style=flat-square" alt="JAX 0.12.1"></a>
  <a href="../../pyproject.toml"><img src="https://img.shields.io/badge/MuJoCo_Warp-3.17.0-0F766E?style=flat-square" alt="MuJoCo Warp 3.17.0"></a>
  <a href="../../src/vmaxrl/version.py"><img src="https://img.shields.io/badge/Engine-core--v1.25.0-475569?style=flat-square" alt="Engine core-v1.25.0"></a>
</p>

<p><strong>语言：</strong><a href="../../README.md">English</a> · 中文 · <a href="README_ja.md">日本語</a></p>

</div>

强化学习实验跑的从来不是单条曲线，而是多种子与超参数的网格。起多个进程会重复编译并把显存切碎；手写 `vmap` 脚本又常在不经意间让不同通道互相干扰，或在 off-policy 更新和高自由度接触仿真上卡住。

**VmaxRL** 在现代 JAX 栈（`jax 0.12.1`、`mujoco-warp 3.17.0`、`playground 0.2.0`、`brax 0.14.2`）上把 `L` 条彼此独立的 `(seed, hyperparameter)` **通道**（lane）融进单个编译后的 GPU 程序，并在整次在线与离线训练中强制验证逐位隔离（换掉其他所有邻居通道的种子与超参数，被测通道的 `NEIGHBOUR` `maxdiff == 0.0`）。

```python
from vmaxrl import boot
boot.configure()                                              # 导入 jax 前配置 XLA 开关与本地缓存

from vmaxrl import ENGINE_VERSION, engine, registry
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink

registry.load_builtins()                                      # 显式注册（import vmaxrl 零副作用）
env = registry.get_env("brax", env_id="ant", physics="auto")  # GPU 上 nv>=27 自动切到 MuJoCo Warp
algo = registry.get_algo("sac")                               # 默认 BF16 Tensor Core CUDA 融合核
report = engine.run(
    algo, env, LaneSpec(seeds=list(range(8))),
    RunCfg(total_steps=200_000, n_envs_per_lane=1024),
    LocalDirSink("runs/ant_sac8", engine_ver=ENGINE_VERSION),
)
print(report.throughput["steady_grid_fps"])                   # 单张 A100 80GB 实测 97583.0 steps/s
```

## 实时运行演示

同一张 NVIDIA A100 80GB、同一个 MuJoCo Warp `HumanoidWalk`（`nv=27`）SAC 5M 步预算、同一套墙钟计时：VmaxRL 用单个 `jax.jit` 在 **621.4 s** 内跑完**全部 8 个独立种子**（**9.34x** 快于 8 进程 Brax，全程 0 崩溃），甚至快于 Brax 跑完单个种子的 5M 步全程中位数（**667.4 s**，取自 4 颗完跑主种子；另有 2/7 局因 `njmax=128` 接触溢出在 seed 43 崩溃）。

<p align="center">
  <a href="../../assets/demo-grid-light.gif#gh-light-mode-only"><img src="../../assets/demo-grid-light.gif#gh-light-mode-only" width="800" alt="单张 A100 80GB 上 VmaxRL 8 通道 MuJoCo HumanoidWalk SAC 实时运动与 Brax 学习曲线对比"></a><a href="../../assets/demo-grid-dark.gif#gh-dark-mode-only"><img src="../../assets/demo-grid-dark.gif#gh-dark-mode-only" width="800" alt="单张 A100 80GB 上 VmaxRL 8 通道 MuJoCo HumanoidWalk SAC 实时运动与 Brax 学习曲线对比"></a>
</p>

## A100 80GB 实测基准

全部数据实测于同一套现代栈（`Python 3.12`、`jax 0.12.1`、`brax 0.14.2`、`mujoco-warp 3.17.0`、`playground 0.2.0`；510/510 个稳态吞吐格全部通过，每组均附同轮自对照噪声带）。

<p align="center">
  <a href="../../assets/benchmarks-a100-light.svg#gh-light-mode-only"><img src="../../assets/benchmarks-a100-light.svg#gh-light-mode-only" width="900" alt="VmaxRL 在 NVIDIA A100 80GB 上的跨框架吞吐与达标墙钟对比"></a><a href="../../assets/benchmarks-a100-dark.svg#gh-dark-mode-only"><img src="../../assets/benchmarks-a100-dark.svg#gh-dark-mode-only" width="900" alt="VmaxRL 在 NVIDIA A100 80GB 上的跨框架吞吐与达标墙钟对比"></a>
</p>

诚实边界：单种子 `L=1` 的 on-policy PPO 仍是 Brax 和裸循环 PureJaxRL 更快；多种子 `L=8` PPO 下 VmaxRL 相对 8 进程 Brax 达 **1.09x**（`672k` vs `619k`）、相对 `rejax` 达 **4.15x**，而在 Unitree `G1` PPO 上开启 MuJoCo Warp 相对 MJX 端到端提速 **2.40x**。完整表格、消融与测量协议见 **[docs/BENCHMARKS.md](../BENCHMARKS.md)**（英文）。

## 架构与核心能力

<p align="center">
  <a href="../../assets/architecture-and-kernels-light.svg#gh-light-mode-only"><img src="../../assets/architecture-and-kernels-light.svg#gh-light-mode-only" width="900" alt="VmaxRL 单次 jax.jit 多通道架构、MuJoCo Warp 自由度临界点与 BF16 CUDA SAC 核延迟对比"></a><a href="../../assets/architecture-and-kernels-dark.svg#gh-dark-mode-only"><img src="../../assets/architecture-and-kernels-dark.svg#gh-dark-mode-only" width="900" alt="VmaxRL 单次 jax.jit 多通道架构、MuJoCo Warp 自由度临界点与 BF16 CUDA SAC 核延迟对比"></a>
</p>

- **单次 JIT 多通道网格与快速启动（`engine`、`session.Grid`、`exe_reuse`）**：支持分段执行、更新边界多源 `fork`、严格 `reports_truncated` / 双 mask on-policy 接口，以及带模块清单校验的可执行文件复用（热启动约 3.5 秒）。
- **手写 Tensor Core CUDA SAC（`vmaxrl.sac_cuda`）**：面向 `sm_80+` 的紧凑 2 字节 `bfloat16` 共享内存与硬件 `ldmatrix` 融合核，经 `jax.ffi` 接入并支持 CUDA Graph 捕获（0 字节 register spill，支持零拷贝 `actor_obs_dim` 非对称 Actor-Critic，无 GPU 或编译器时自动回退 XLA，传 `cuda_kernels="on"` 强制严格模式）：A100 `L=8` 整步更新 **298.9 us**（较 XLA `bfloat16` 快 **2.28x 到 2.57x**）。
- **原生 MuJoCo Warp + 逐环境动态物理 DR（`vmaxrl.envs_warp`、`vmaxrl.dr`）**：在 Brax 与 MuJoCo Playground 上统一提供 `physics="mjx" | "warp" | "auto"`，支持带槽位透传的 `WarpEnvWrapper`、图内接触溢出屏蔽、经校准的 `nv >= 27` GPU 自动路由（Unitree `G1` 物理步提速最高 **2.16x**、PPO 端到端提速 **2.40x**）、逐世界 `mjx.Model` 动态物理域随机化（4,096 个 G1 世界在 A100 上达 **142.8k steps/s**，相对静态模型 **1.012x**，仅 1 次 XLA 编译）与只读分支推演探针。
- **离线 flow-matching 强化学习（`vmaxrl.offline`）**：纯 JAX / Flax / Optax 实现，含 OGBench `.npz` 序列加载器、BC flow matching（`euler_sample`，可选 Q-gradient guidance）、解耦 IQL critic 与一步策略蒸馏（FQL 路线），已在真实 100 万样本 OGBench `cube-double` 上验过且换邻居隔离严格为 `0.0`。

**适用范围与非目标**：聚焦单卡多通道连续控制、高自由度机器人仿真与离线 flow-matching RL；刻意不做跨环境异构合批、多机分布式训练与 LLM post-training。完整设计文档见 **[docs/ARCHITECTURE.md](../ARCHITECTURE.md)**（英文）。

## 快速上手

需要 **Python >= 3.12**（`cuda12` / `cuda13` 驱动要求与完整在线/离线 Python API 示例见 **[docs/QUICKSTART.md](../QUICKSTART.md)**）：

```bash
git clone https://github.com/Battam1111/VmaxRL.git && cd VmaxRL
pip install '.[brax,playground,cuda13]'   # 或 '.'（仅 CPU）/ '.[brax]' / 'cuda12'
python tests/run_tests.py                 # 清单强制校验的单元与隔离测试套件
python examples/brax_sac_8lane.py --cpu --backend positional --lanes 2 --steps 64 --envs 8 --out results/smoke_sac
python examples/offline_flow_ogbench.py --synthetic --cpu
```

| 目录 | 内容 |
|---|---|
| `src/vmaxrl/` | 核心引擎、`sac`/`ppo`/`td3`/`dqn`/`ppo_cat`、`envs_warp`、`dr`、`sac_cuda`、`offline` |
| `examples/` · `tests/` | 在线与离线可运行示例；单元测试、通道隔离与快速启动校验套件 |
| `avstat/` · `tools/` | 独立 anytime-valid 序贯统计库（135 项测试）；公开状态与缓存门禁 |
| `docs/` | [QUICKSTART.md](../QUICKSTART.md) · [BENCHMARKS.md](../BENCHMARKS.md) · [ARCHITECTURE.md](../ARCHITECTURE.md) |

## 引用与许可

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

复现实验报告请同时记录 `vmaxrl.ENGINE_VERSION`（`core-v1.25.0`），它与包版本号（`0.2.1`）独立追踪数值路径。本项目采用 **Apache-2.0** 许可（详见 [LICENSE](../../LICENSE) 与 [NOTICE](../../NOTICE)）。
