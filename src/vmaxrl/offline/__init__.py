"""vmaxrl.offline: offline RL with flow policies, trained as vmapped lanes.

Pure jax + flax + optax; no other dependency, no OGBench install needed (its .npz files are
read with numpy alone).  `import vmaxrl` does NOT import this subpackage: it, and jax with
it, load only on an explicit `import vmaxrl.offline`.

Parts, each with its mathematics in its own module docstring:

  dataset   sequence windows (horizon H, frozen at trajectory ends, discounted rewards
            summed in float64), index draws keyed by (seed, step), exact device gathers,
            OGBench .npz loading
  flow      behaviour-cloning flow matching v_theta(s, a_t, t), Euler sampler with optional
            one-step-prediction Q guidance
  iql       double Q + Polyak target + expectile value (IQL), H-step targets
  distill   one-step student mu(s, z) distilled from the frozen N-step flow (FQL route),
            optional Q term
  trainer   LaneTrainer: L (seed, hyperparameter) lanes, jit(vmap(lax.scan(update))),
            checkpoints, run_single, tree_maxdiff

Typical pipeline (see examples/offline_flow_ogbench.py):

    data  = make_device_data(load_ogbench_npz(path), horizon=5, discount=0.999)
    flow  = LaneTrainer(bc_flow_learner(FlowConfig(obs_dim, act_dim, 5)), data, seeds, hp)
    iql   = LaneTrainer(iql_learner(IQLConfig(obs_dim, act_dim, 5)), data, seeds, hp)
    stud  = LaneTrainer(distill_learner(DistillConfig(...), flow_cfg), data, seeds, hp,
                        aux={"teacher": flow.state.params})
"""
from .dataset import (ACTION_CLIP_EPS, BATCH_TAG, DEFAULT_DISCOUNT, DEFAULT_HORIZON,
                      batch_stream_key, complete_fields, draw_indices, gather_sequence,
                      load_ogbench_npz, make_device_data, prepare, reward_windows,
                      sample_batch, sequence_windows, to_device)
from .distill import (DistillConfig, DistillState, distill_learner, distill_loss,
                      student_fn, student_sample)
from .flow import (FlowConfig, FlowState, Learner, bc_flow_learner, euler_sample,
                   flow_loss, flow_sample, velocity_fn)
from .iql import (IQLConfig, IQLState, expectile_loss, iql_learner, iql_losses, q_fn,
                  target_update, value_fn)
from .nets import MLP, compute_dtype_of
from .trainer import (LANE_AXIS, LaneTrainer, load_checkpoint, run_single, save_checkpoint,
                      tree_maxdiff)

__all__ = [
    "ACTION_CLIP_EPS", "BATCH_TAG", "DEFAULT_DISCOUNT", "DEFAULT_HORIZON",
    "batch_stream_key", "complete_fields", "draw_indices", "gather_sequence",
    "load_ogbench_npz", "make_device_data", "prepare", "reward_windows", "sample_batch",
    "sequence_windows", "to_device",
    "DistillConfig", "DistillState", "distill_learner", "distill_loss", "student_fn",
    "student_sample",
    "FlowConfig", "FlowState", "Learner", "bc_flow_learner", "euler_sample", "flow_loss",
    "flow_sample", "velocity_fn",
    "IQLConfig", "IQLState", "expectile_loss", "iql_learner", "iql_losses", "q_fn",
    "target_update", "value_fn",
    "MLP", "compute_dtype_of",
    "LANE_AXIS", "LaneTrainer", "load_checkpoint", "run_single", "save_checkpoint",
    "tree_maxdiff",
]
