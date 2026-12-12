"""vmaxrl.envs_humanoid -- seven mujoco_playground humanoid tasks, made loadable by make_env.

THE SEVEN TASKS.  mujoco_playground ships these humanoid locomotion tasks, and the
bench's make_env cannot take any of them as they are: four hand back a dict observation
({"state", "privileged_state"}, which make_env refuses), and all seven read the action as an
offset in [-1, 1] although their actuator ctrlrange is not [-1, 1], so make_env's affine
rescale would hand them a joint-range value instead.  This module registers one new id per
task, next to the native one:

    new id (make_env only)                     native playground id               obs key
    G1JoystickFlatTerrainViaMakeEnv            G1JoystickFlatTerrain              state
    T1JoystickFlatTerrainViaMakeEnv            T1JoystickFlatTerrain              state
    BerkeleyHumanoidJoystickFlatTerrainViaMakeEnv  BerkeleyHumanoidJoystickFlatTerrain  state
    ApolloJoystickFlatTerrainViaMakeEnv        ApolloJoystickFlatTerrain          state
    H1JoystickGaitTrackingViaMakeEnv           H1JoystickGaitTracking             (flat)
    H1InplaceGaitTrackingViaMakeEnv            H1InplaceGaitTracking              (flat)
    Op3JoystickViaMakeEnv                      Op3Joystick                        (flat)

The new ids are for make_env only.  A caller that feeds actions in [-1, 1] straight to the
environment (no make_env rescale) uses the native id; the native ids are never overwritten.

WHAT THE WRAPPER DOES, AND NOTHING ELSE.
  1. Undoes make_env's rescale.  make_env turns the engine's a in [-1, 1] into
     u = lo + (a + 1) * 0.5 * (hi - lo) (lo, hi the actuator ctrlrange, float32); the wrapper
     turns u back into a' = (u - lo) * 2 / d - 1 with d = hi - lo computed exactly as make_env
     computes it, and hands a' to the native step.  No clipping (a' differs from a only by
     float32 rounding, see the tests for the bound).  Whether to undo is decided at
     construction with make_env's own criterion (np.allclose of the ctrlrange to -1 and +1):
     where make_env passes actions through unchanged, so does the wrapper.  hi > lo is
     asserted on every actuator.
  2. For the four dict tasks, replaces the observation by its "state" entry, in reset and in
     step; the keys are asserted to be exactly {"state", "privileged_state"}.  The flat tasks'
     observation is left alone.  The native step receives the wrapper's state, whose obs is
     the flat "state" entry: this is sound only because the four dict tasks' step does not
     read state.obs (checked on mujoco_playground 0.0.5 and 0.2.0; to be checked again whenever
     the library changes).  Op3Joystick does read state.obs, but its observation is flat and
     unchanged.
  3. observation_size is an int (the width of the observation the wrapper returns).
No info key is added, no reward, metric or done is touched, mj_model and mjx_model pass
through, and no domain randomizer is installed (the engine never calls one).  One log line
per construction names the task, the obs key and whether the rescale is undone.

Rows for these tasks run with --no-eval-bench: the separate evaluation process does not call
install(), so it would not find the new ids.  The playground family refuses action_cost > 0
for them (envs.PlaygroundEnv).

HOW THEY ARE REGISTERED.  As for the dog (envs_dog): explicitly, by the library.  The
playground family's table (envs.PlaygroundEnv.HUMANOID_TASKS, which is TASKS below) names the
seven ids; when the adapter is asked for one it calls install(), which adds them to
mujoco_playground's locomotion suite through its public register_environment, with the
native task's default config, and only then hands the id to make_env.  `import
vmaxrl.envs_humanoid` imports neither jax, mujoco nor mujoco_playground.
"""
import functools

import numpy as np

SUFFIX = "ViaMakeEnv"

# new id -> (native id, obs key or None, ctrl formula, observation width, action width).
# ctrl formula (mujoco_playground 0.0.5, motor_targets in each task's step; ctrl is set to it):
#   "pose"       default_pose + a * action_scale                (G1, T1, Berkeley)
#   "ctrl0"      default_ctrl + a * action_scale                (Apollo)
#   "pose_clip"  clip(default_pose + a * action_scale, lo, hi)  (H1 in-place, Op3)
#   "prev_clip"  clip(previous ctrl + a * action_scale, lo, hi) (H1 joystick gait)
# The widths are those of survey HW1 section 2.1 (the "state" entry for the dict tasks).
TASKS = {
    "G1JoystickFlatTerrain" + SUFFIX: ("G1JoystickFlatTerrain", "state", "pose", 103, 29),
    "T1JoystickFlatTerrain" + SUFFIX: ("T1JoystickFlatTerrain", "state", "pose", 85, 23),
    "BerkeleyHumanoidJoystickFlatTerrain" + SUFFIX: (
        "BerkeleyHumanoidJoystickFlatTerrain", "state", "pose", 52, 12),
    "ApolloJoystickFlatTerrain" + SUFFIX: ("ApolloJoystickFlatTerrain", "state", "ctrl0", 112, 32),
    "H1JoystickGaitTracking" + SUFFIX: ("H1JoystickGaitTracking", None, "prev_clip", 113, 19),
    "H1InplaceGaitTracking" + SUFFIX: ("H1InplaceGaitTracking", None, "pose_clip", 186, 19),
    "Op3Joystick" + SUFFIX: ("Op3Joystick", None, "pose_clip", 147, 20),
}
DICT_KEYS = frozenset(("state", "privileged_state"))


def native_id(env_id):
    return TASKS[env_id][0]


@functools.lru_cache(maxsize=None)
def _impl():
    import jax
    import jax.numpy as jnp
    from mujoco_playground._src import wrapper

    class HumanoidViaMakeEnv(wrapper.Wrapper):
        """See the module docstring.  `env` (playground's Wrapper convention) and `_env` (the
        attribute the playground family walks) are the same native environment."""

        def __init__(self, env, env_id, obs_key):
            super().__init__(env)
            self._env = env
            self.env_id = env_id
            self.obs_key = obs_key
            lo = np.asarray(env.mj_model.actuator_ctrlrange[:, 0])
            hi = np.asarray(env.mj_model.actuator_ctrlrange[:, 1])
            self.native_pm1 = bool(np.allclose(lo, -1.0) and np.allclose(hi, 1.0))
            if not self.native_pm1:
                if not np.all(hi > lo):
                    raise ValueError("%s: actuator ctrlrange has hi <= lo at actuators %s"
                                     % (env_id, np.nonzero(~(hi > lo))[0].tolist()))
                self._lo_j = jnp.asarray(lo)
                self._hi_j = jnp.asarray(hi)
            print("[envs_humanoid] task=%s native=%s obs_key=%s undo_rescale=%s"
                  % (env_id, native_id(env_id), obs_key or "-", not self.native_pm1))

        def native_action(self, u):
            """The action the native step receives for make_env's rescaled action u."""
            if self.native_pm1:
                return u
            d = self._hi_j - self._lo_j
            return (u - self._lo_j) * 2.0 / d - 1.0

        def _select(self, state):
            if self.obs_key is None:
                return state
            obs = state.obs
            if not hasattr(obs, "keys") or frozenset(obs.keys()) != DICT_KEYS:
                raise ValueError("%s: expected observation keys %s, got %r"
                                 % (self.env_id, sorted(DICT_KEYS),
                                    sorted(obs.keys()) if hasattr(obs, "keys") else type(obs)))
            return state.replace(obs=obs[self.obs_key])

        def reset(self, rng):
            return self._select(self.env.reset(rng))

        def step(self, state, action):
            return self._select(self.env.step(state, self.native_action(action)))

        @property
        def observation_size(self):
            obs = jax.eval_shape(self.reset, jax.random.PRNGKey(0)).obs
            return int(obs.shape[-1])

    return HumanoidViaMakeEnv


def _make(env_id, native_ctor, config=None, config_overrides=None):
    """The constructor registered under a new id: the native task built with the config the
    registry hands over, wrapped."""
    _, obs_key, _, _, _ = TASKS[env_id]
    env = native_ctor(config=config, config_overrides=config_overrides)
    return _impl()(env, env_id, obs_key)


def make(env_id, config=None, config_overrides=None):
    """Build one wrapped task directly (the playground family goes through install())."""
    from mujoco_playground._src import locomotion
    nat = native_id(env_id)
    if config is None:
        config = locomotion.get_default_config(nat)
    return _make(env_id, locomotion._envs[nat], config, config_overrides)


def install():
    """Add the seven new ids to mujoco_playground's locomotion suite, through its public
    register_environment, each with its native task's default config.  The native ids are
    left as they are.  Idempotent; returns the new ids."""
    from mujoco_playground._src import locomotion
    for env_id, (nat, _, _, _, _) in TASKS.items():
        if env_id in locomotion._envs:
            continue
        locomotion.register_environment(
            env_id, functools.partial(_make, env_id, locomotion._envs[nat]),
            locomotion._cfgs[nat])
    return list(TASKS)
