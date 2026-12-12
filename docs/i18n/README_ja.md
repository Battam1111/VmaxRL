<div align="center">

<a href="../../assets/logo-light.svg#gh-light-mode-only"><img src="../../assets/logo-light.svg#gh-light-mode-only" width="320" alt="VmaxRL：単一 jax.jit マルチレーン強化学習エンジン"></a><a href="../../assets/logo-dark.svg#gh-dark-mode-only"><img src="../../assets/logo-dark.svg#gh-dark-mode-only" width="320" alt="VmaxRL：単一 jax.jit マルチレーン強化学習エンジン"></a>

<p><strong>強化学習とロボティクスのための高スループット JAX エンジン：単一 jax.jit のマルチレーン並列探索、BF16 Tensor Core CUDA SAC、MuJoCo Warp 物理、オフライン flow-matching 方策。</strong></p>

<p>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square" alt="License Apache-2.0"></a>
  <a href="../../pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-2563EB?style=flat-square" alt="Python 3.12+"></a>
  <a href="../../pyproject.toml"><img src="https://img.shields.io/badge/JAX-0.12.1-0F766E?style=flat-square" alt="JAX 0.12.1"></a>
  <a href="../../pyproject.toml"><img src="https://img.shields.io/badge/MuJoCo_Warp-3.17.0-0F766E?style=flat-square" alt="MuJoCo Warp 3.17.0"></a>
  <a href="../../src/vmaxrl/version.py"><img src="https://img.shields.io/badge/Engine-core--v1.24.0-475569?style=flat-square" alt="Engine core-v1.24.0"></a>
</p>

<p><strong>言語：</strong><a href="../../README.md">English</a> · <a href="README_zh.md">中文</a> · 日本語</p>

</div>

強化学習の実験では、1 本の学習曲線ではなく複数シードとハイパーパラメータのグリッドを回します。別プロセスで並列実行するとコンパイルが重複し GPU メモリも断片化します。一方、場当たり的な `vmap` スクリプトでは試行間の干渉が静かに混入したり、off-policy 更新や高自由度の接触計算で速度が頭打ちになります。

**VmaxRL** はモダンな JAX スタック（`jax 0.12.1`、`mujoco-warp 3.17.0`、`playground 0.2.0`、`brax 0.14.2`）上で、独立した `L` 本の `(seed, hyperparameter)` **レーン**を 1 つの融合 GPU プログラムにコンパイルします。オンライン・オフライン学習の全体を通じてビット単位のレーン分離（他レーンのシードとハイパーパラメータを差し替えても `NEIGHBOUR` `maxdiff == 0.0`）を検証・保証します。

```python
from vmaxrl import boot
boot.configure()                                              # jax の import 前に XLA フラグとキャッシュを設定

from vmaxrl import ENGINE_VERSION, engine, registry
from vmaxrl.api import LaneSpec, RunCfg
from vmaxrl.sinks import LocalDirSink

registry.load_builtins()                                      # 明示登録（import vmaxrl は副作用なし）
env = registry.get_env("brax", env_id="ant", physics="auto")  # GPU の nv>=27 は自動で MuJoCo Warp を選択
algo = registry.get_algo("sac")                               # BF16 Tensor Core CUDA 融合カーネル
report = engine.run(
    algo, env, LaneSpec(seeds=list(range(8))),
    RunCfg(total_steps=200_000, n_envs_per_lane=1024),
    LocalDirSink("runs/ant_sac8", engine_ver=ENGINE_VERSION),
)
print(report.throughput["steady_grid_fps"])                   # 単一 A100 80GB で 97583.0 steps/s
```

## 動作デモ

同一の NVIDIA A100 80GB、同一の MuJoCo Warp `HumanoidWalk`（`nv=27`）SAC 5M ステップ予算、同一のウォールクロックで比較しています。VmaxRL は **1 つの `jax.jit` で全 8 シードを 621.4 秒**で完走し（8 プロセス Brax 比 **9.34x** 高速、クラッシュ 0 件）、Brax が 1 シードを 5M ステップ完走する中央値（**667.4 秒**、完走 4 シードの中央値；7 試行中 2 試行は seed 43 の `njmax=128` オーバーフローでクラッシュ）より速く全グリッドを走り切ります。

<p align="center">
  <a href="../../assets/demo-grid-light.gif#gh-light-mode-only"><img src="../../assets/demo-grid-light.gif#gh-light-mode-only" width="800" alt="単一 A100 80GB 上での VmaxRL 8 レーン MuJoCo HumanoidWalk SAC 実動作と Brax との学習曲線比較"></a><a href="../../assets/demo-grid-dark.gif#gh-dark-mode-only"><img src="../../assets/demo-grid-dark.gif#gh-dark-mode-only" width="800" alt="単一 A100 80GB 上での VmaxRL 8 レーン MuJoCo HumanoidWalk SAC 実動作と Brax との学習曲線比較"></a>
</p>

## ベンチマーク（NVIDIA A100 80GB）

すべて同一のモダンスタック（`Python 3.12`、`jax 0.12.1`、`brax 0.14.2`、`mujoco-warp 3.17.0`、`playground 0.2.0`）上で実測しています（510/510 の定常スループットセルが通過、同ラウンド自己対照ノイズ帯つき）。

<p align="center">
  <a href="../../assets/benchmarks-a100-light.svg#gh-light-mode-only"><img src="../../assets/benchmarks-a100-light.svg#gh-light-mode-only" width="900" alt="VmaxRL の NVIDIA A100 80GB フレームワーク間スループットと目標到達時間比較"></a><a href="../../assets/benchmarks-a100-dark.svg#gh-dark-mode-only"><img src="../../assets/benchmarks-a100-dark.svg#gh-dark-mode-only" width="900" alt="VmaxRL の NVIDIA A100 80GB フレームワーク間スループットと目標到達時間比較"></a>
</p>

単一シード `L=1` の on-policy PPO では引き続き Brax や最小ループの PureJaxRL が高速です。複数シード `L=8` の PPO では VmaxRL が 8 プロセス Brax に対し **1.09x**（`672k` 対 `619k`）、`rejax` に対し **4.15x** に達し、Unitree `G1` PPO では MuJoCo Warp が MJX に対しエンドツーエンドで **2.40x** 高速化します。詳細な表・アブレーション・計測プロトコルは **[docs/BENCHMARKS.md](../BENCHMARKS.md)**（英語）にあります。

## アーキテクチャと主な機能

<p align="center">
  <a href="../../assets/architecture-and-kernels-light.svg#gh-light-mode-only"><img src="../../assets/architecture-and-kernels-light.svg#gh-light-mode-only" width="900" alt="VmaxRL 単一 jax.jit マルチレーン構成、MuJoCo Warp の DOF 分岐点、BF16 CUDA SAC カーネル遅延"></a><a href="../../assets/architecture-and-kernels-dark.svg#gh-dark-mode-only"><img src="../../assets/architecture-and-kernels-dark.svg#gh-dark-mode-only" width="900" alt="VmaxRL 単一 jax.jit マルチレーン構成、MuJoCo Warp の DOF 分岐点、BF16 CUDA SAC カーネル遅延"></a>
</p>

- **単一 JIT マルチレーンと高速起動（`engine`、`session.Grid`、`exe_reuse`）**：セグメント実行、更新境界での分岐 `fork`、厳密な `reports_truncated` とデュアルマスク on-policy フック、およびマニフェスト検証つき実行ファイル再利用（ウォーム起動約 3.5 秒）を備えます。
- **手書き Tensor Core CUDA SAC（`vmaxrl.sac_cuda`）**：`sm_80+` 向けに 2 バイト `bfloat16` 共有メモリとハードウェア `ldmatrix` 命令を用いた融合カーネルを `jax.ffi` 経由で提供します（CUDA Graph キャプチャ対応、レジスタスピル 0 バイト、ゼロコピーの非対称 actor-critic `actor_obs_dim` 対応、未対応環境では自動で XLA にフォールバック、`cuda_kernels="on"` で厳密モード指定可）。A100 の `L=8` で 1 更新 **298.9 us**（XLA `bfloat16` 比 **2.28x〜2.57x** 高速）。
- **ネイティブ MuJoCo Warp + 環境ごとの動的物理 DR（`vmaxrl.envs_warp`、`vmaxrl.dr`）**：Brax と MuJoCo Playground で共通の `physics="mjx" | "warp" | "auto"` を提供します。スロット透過の `WarpEnvWrapper`、グラフ内の接触オーバーフロー保護、実測較正済みの `nv >= 27` GPU 自動切替（Unitree `G1` で物理ステップ最大 **2.16x**、PPO 全体で **2.40x**）、ワールド単位 `mjx.Model` の動的ドメインランダム化（A100 で 4,096 ワールドの G1 が **142.8k steps/s**、静的モデル比 **1.012x**、XLA コンパイル 1 回）、読み取り専用ロールアウト分岐プローブを備えます。
- **オフライン flow-matching 強化学習（`vmaxrl.offline`）**：純粋な JAX / Flax / Optax 実装で、OGBench `.npz` ローダー、BC flow matching（`euler_sample`、Q-gradient guidance 対応）、分離型 IQL critic、1 ステップ蒸留（FQL 経路）を統合しています。実データ 100 万遷移の OGBench `cube-double` で動作と `0.0` レーン分離を検証済みです。

**対象範囲と非対象**：単一 GPU 上のマルチレーン連続制御、高自由度ロボティクス物理、オフライン flow-matching RL に特化しています。異種環境の混載バッチ、マルチホスト分散学習、LLM のポストトレーニングは意図的に対象外としています。設計詳細は **[docs/ARCHITECTURE.md](../ARCHITECTURE.md)**（英語）を参照してください。

## クイックスタート

**Python >= 3.12** が必要です（`cuda12` / `cuda13` ドライバ要件やオンライン・オフラインの Python API 全体は **[docs/QUICKSTART.md](../QUICKSTART.md)** を参照してください）：

```bash
git clone https://github.com/Battam1111/VmaxRL.git && cd VmaxRL
pip install '.[brax,playground,cuda13]'   # または '.'（CPU のみ）/ '.[brax]' / 'cuda12'
python tests/run_tests.py                 # チェックリスト強制のユニット・分離テストスイート
python examples/brax_sac_8lane.py --cpu --backend positional --lanes 2 --steps 64 --envs 8 --out results/smoke_sac
python examples/offline_flow_ogbench.py --synthetic --cpu
```

| ディレクトリ | 内容 |
|---|---|
| `src/vmaxrl/` | コアエンジン、`sac`/`ppo`/`td3`/`dqn`/`ppo_cat`、`envs_warp`、`dr`、`sac_cuda`、`offline` |
| `examples/` · `tests/` | オンライン・オフラインの実行例；ユニット・分離・高速起動テストスイート |
| `avstat/` · `tools/` | 独立した anytime-valid 逐次統計ライブラリ（135 テスト）；公開状態・キャッシュゲート |
| `docs/` | [QUICKSTART.md](../QUICKSTART.md) · [BENCHMARKS.md](../BENCHMARKS.md) · [ARCHITECTURE.md](../ARCHITECTURE.md) |

## 引用とライセンス

```bibtex
@software{vmaxrl,
  title   = {VmaxRL: Single-JIT Multi-Lane Reinforcement Learning Engine},
  author  = {Chen, Yanjun},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/Battam1111/VmaxRL},
  note    = {Engine version core-v1.24.0}
}
```

数値の再現性記録には、配布バージョン（`0.2.0`）とは独立して数値計算経路を追跡する `vmaxrl.ENGINE_VERSION`（`core-v1.24.0`）を併記してください。ライセンスは **Apache-2.0** です（[LICENSE](../../LICENSE)、[NOTICE](../../NOTICE)）。
