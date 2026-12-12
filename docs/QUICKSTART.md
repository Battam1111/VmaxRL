# Quickstart & Python API Guide

This guide covers full installation options, runnable CPU/GPU examples, and the online + offline Python APIs.

## 1. Installation Options

Requires **Python >= 3.12**:

```bash
git clone https://github.com/Battam1111/VmaxRL.git
cd VmaxRL

# Core engine + online & offline algorithms (CPU)
pip install .

# With Brax environments (MJX / positional / Warp-ready)
pip install '.[brax]'

# With MuJoCo Playground + MuJoCo Warp
pip install '.[brax,playground]'

# GPU plugins (pick one matching your NVIDIA driver)
pip install '.[brax,playground,cuda13]'   # driver >= 580, sm_75+ (jax + warp-lang native GPU)
pip install '.[brax,playground,cuda12]'   # driver >= 525 (use warp-lang +cu12 wheel on older drivers)
```

- **Version pins**: MuJoCo stays on `3.17.0` (with `playground==0.2.0`) because `brax 0.14.2` reads `MjModel.geom_solmix` (removed in MuJoCo 4.0) and `playground 1.x` is a separate API rewrite.
- **First-run cache**: The first run of a `mujoco_playground` task caches `mujoco_menagerie` (~2 GB, pinned commit).

## 2. Verification & Example Scripts

```bash
# CLI & full test suites
python -m vmaxrl --help
python tests/run_tests.py      # checklist-enforced runner (pytest tests/ also works)
python avstat/tests/run_all.py # standalone anytime-valid statistics suite (135 tests)

# Multi-lane online RL on GPU
python examples/brax_ppo_8lane.py --out results/brax_ppo
python examples/brax_sac_8lane.py --out results/brax_sac

# Fast CPU smokes (no GPU required)
python examples/brax_ppo_8lane.py --cpu --backend positional --lanes 2 --steps 512 --envs 8 --rollout 16 --out results/smoke_ppo
python examples/brax_sac_8lane.py --cpu --backend positional --lanes 2 --steps 64 --envs 8 --out results/smoke_sac

# Offline flow matching, IQL & 1-step distillation (synthetic CPU smoke / real OGBench .npz)
python examples/offline_flow_ogbench.py --synthetic --cpu
python examples/offline_flow_ogbench.py --npz /path/to/cube-double-task2-relabelled.npz --lanes 4 --horizon 5 --out results/ogb_h5
```

## 3. Online Grid + MuJoCo Warp Python API

Call `boot.configure()` **before** importing `jax` so XLA flags and local compilation caches take effect:

```python
from vmaxrl import boot
boot.configure(gpu_mem_fraction=0.50, preallocate=False)

from vmaxrl import ENGINE_VERSION, engine, registry
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink

registry.load_builtins()
env = registry.get_env(
    "brax", env_id="humanoid", backend="mjx",
    physics="auto",                     # CPU -> mjx, GPU nv>=27 -> warp
    warp_n_worlds=8 * 1024,             # required when physics resolves to "warp"
)
algo = registry.get_algo("sac")         # pass hp={"compute_dtype": "float32"} for fp32

report = engine.run(
    algo, env,
    LaneSpec(seeds=list(range(8))),
    RunCfg(total_steps=1_000_000, n_envs_per_lane=1024),
    LocalDirSink("results/run1", engine_ver=ENGINE_VERSION),
)
```

## 4. Offline Flow-Matching RL Python API (`vmaxrl.offline`)

```python
from vmaxrl.offline import (
    DistillConfig, FlowConfig, IQLConfig, LaneTrainer,
    bc_flow_learner, distill_learner, iql_learner,
    load_ogbench_npz, make_device_data,
)

raw = load_ogbench_npz("/path/to/dataset.npz")
data = make_device_data(raw, horizon=5, discount=0.999)
obs_dim, act_dim = raw["observations"].shape[-1], raw["actions"].shape[-1]
seeds = [0, 1, 2, 3]

flow_cfg = FlowConfig(obs_dim=obs_dim, act_dim=act_dim, horizon=5)
flow_tr = LaneTrainer(bc_flow_learner(flow_cfg), data, seeds, hp={"lr": [3e-4] * 4})
flow_tr.init()
flow_tr.run(100_000)

iql_cfg = IQLConfig(obs_dim=obs_dim, act_dim=act_dim, horizon=5, discount=0.999)
iql_tr = LaneTrainer(
    iql_learner(iql_cfg), data, seeds,
    hp={"lr": [3e-4] * 4, "expectile": [0.9] * 4, "tau": [0.005] * 4},
)
iql_tr.init()
iql_tr.run(100_000)

stud_cfg = DistillConfig(obs_dim=obs_dim, act_dim=act_dim, horizon=5)
stud_tr = LaneTrainer(
    distill_learner(stud_cfg, flow_cfg), data, seeds,
    hp={"lr": [3e-4] * 4}, aux={"teacher": flow_tr.state.params},
)
stud_tr.init()
stud_tr.run(100_000)
```

## 5. Per-Environment Dynamic DR, Asymmetric CUDA SAC, and Rollout Probes (`vmaxrl.dr`)

```python
from vmaxrl import boot
boot.configure(gpu_mem_fraction=0.50, preallocate=False)

import jax
from vmaxrl import algos, dr, session

spec = dr.DRSpec([
    dr.DRDim("foot_friction", 0.3, 1.5, nominal=0.7),
    dr.DRDim("torso_mass_scale", 0.7, 1.4, nominal=1.0),
    dr.DRDim("dummy_ctrl", 0.0, 1.0, nominal=0.5, kind="dummy"),
])

def apply_model(model, xi):
    # G1 foot-floor contacts use explicit <pair> entries (pair 0/1);
    # modify pair_friction rather than geom_friction alone.
    pf = model.pair_friction.at[0:2, 0:2].set(xi[0])
    bm = model.body_mass.at[1].set(model.body_mass[1] * xi[1])
    return model.replace(pair_friction=pf, body_mass=bm)

env = dr.make_playground_dr_env(
    "G1JoystickFlatTerrain", spec, apply_model,
    physics="auto", n_worlds=4 * 1024, obs_layout="asymmetric",
)
algo = algos.SACAdapter()
grid = session.Grid(
    algo, env, n_lanes=4, n_envs=1024,
    hp={"actor_obs_dim": env.actor_obs_dim},   # actor reads proprioception; critic sees full obs + xi
    donate=True,                               # recommended for wide obs (L=8, O>500) to avoid 2x ReplayBuffer VRAM
)
st = grid.init(seeds=[0, 1, 2, 3], slots=spec.uniform_full_slots())
st, seg = grid.run(st, updates=10)

# Extract per-env xi on device for read-only diagnostics (see dr.build_branch_rollout / dr.build_anchor_collector)
lane0_env = jax.tree.map(lambda x: x[0], st.core["env"])
lane0_xi = dr.extract_xi(env, lane0_env)
```

