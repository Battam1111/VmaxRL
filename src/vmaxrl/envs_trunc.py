"""core.envs_trunc -- STAGED, NOT MERGED.  The h1 / hb14 env family with an honest
truncation channel (EX-05, 2026-08-05).

WHY A NEW FILE INSTEAD OF A PATCH TO envs.py
  The flag we need already exists at the source: MJXMultiTaskEnv.step returns
  `{"terminated": ..., "truncated": ...}` (mjx_env_multitask.py:605) and
  MJXHumanoidBench14Env.step does the same (:604).  It is thrown away twice on the way up:
  once by train_bench.H1EnvWrapper.step (:140, which keeps only `done`) and once by
  core.envs.PlaygroundEnv.step (which returns `{}`).  train_bench.py is the PROTECTED
  reference implementation and is not ours to edit, so this adapter constructs the mainline
  env DIRECTLY and keeps the info dict.  Nothing in core/envs.py changes, the "playground"
  family keeps its byte-exact route through train_bench.make_env, and the A/B the gate needs
  is just two env family names in the same campaign.

WHAT IS AND IS NOT RECONSTRUCTED
  `terminated` and `truncated` come from the env's OWN info dict.  They are NOT recomputed
  from a step counter.  That matters: the naive reconstruction terminated := done & ~trunc
  silently mislabels the case terminated AND truncated on the same step (the humanoid falls
  exactly at step H) as a pure truncation, and would then bootstrap through a real terminal
  state.  Rare, but wrong, and free to avoid by not throwing the flag away in the first
  place.

ACTION / OBS CONVENTIONS are copied from train_bench.make_env's h1 branch (:221-241):
  actions are natively [-1,1] so there is no rescale, obs/act sizes come from the env, and
  ep_len = env.max_episode_steps.  Verified against that branch line by line; if it ever
  diverges, self_describe() prints both so the mismatch is visible in the run header.
"""
import os
import sys

import jax.numpy as jnp

from .api import EnvAdapter, Spec

# DEPLOYMENT PATH, NOT A PACKAGE CONSTANT (see the GRID_BENCH_DIR note in algos.py).
_MAINLINE_DIR = os.environ.get("GRID_MAINLINE_DIR")
if _MAINLINE_DIR and _MAINLINE_DIR not in sys.path:
    sys.path.insert(0, _MAINLINE_DIR)


class _MainlineTruncEnv(EnvAdapter):
    """Shared body.  Subclasses pick the concrete mainline env class."""
    backing = "device"                          # MJX batches via vmap; no worker processes
    truncation_semantics = "reports_truncated"  # CORE_API amendment A5

    _ENV_CLS = None                             # set by the subclass

    def __init__(self, env_id, frame_skip=10):
        self.env_id = env_id
        self.task = self._task_of(env_id)
        self._env = self._make(self.task, frame_skip)
        self._ep_len = int(self._env.max_episode_steps)
        self._obs_dim = int(self._env.observation_size)
        self._act_dim = int(self._env.action_size)
        self._frame_skip = frame_skip

    # ---- subclass hooks ---------------------------------------------------------------
    @staticmethod
    def _task_of(env_id):
        raise NotImplementedError

    @staticmethod
    def _make(task, frame_skip):
        raise NotImplementedError

    # ---- EnvAdapter -------------------------------------------------------------------
    def specs(self):
        return (Spec((self._obs_dim,)), Spec((self._act_dim,), low=-1.0, high=1.0),
                self._ep_len, (-1.0, 1.0))

    def reset(self, rng):
        st, obs = self._env.reset(rng)
        return st, obs

    def step(self, state, action):
        # native [-1,1] actuators: no rescale, exactly as train_bench's h1 branch
        st, obs, rew, done, info = self._env.step(state, action)
        return st, obs, rew, done, {"truncated": jnp.asarray(info["truncated"]),
                                    "terminated": jnp.asarray(info["terminated"])}

    def describe(self):
        return "%s:%s (obs=%d act=%d ep_len=%d frame_skip=%d trunc=reports_truncated)" % (
            self.name, self.env_id, self._obs_dim, self._act_dim, self._ep_len,
            self._frame_skip)


class H1TruncEnv(_MainlineTruncEnv):
    """h1-<stand|walk|run|reach|push|cube|powerlift>, MJXMultiTaskEnv, frame_skip=10."""
    name = "h1_trunc"

    @staticmethod
    def _task_of(env_id):
        task = env_id[3:] if env_id.startswith("h1-") else env_id
        if task not in ("stand", "walk", "run", "reach", "push", "cube", "powerlift"):
            raise ValueError("h1 env id must be h1-<stand|walk|run|reach|push|cube|"
                             "powerlift>, got %r" % env_id)
        return task

    @staticmethod
    def _make(task, frame_skip):
        from mjx_env_multitask import MJXMultiTaskEnv
        return MJXMultiTaskEnv(task=task, frame_skip=frame_skip)


class HB14TruncEnv(_MainlineTruncEnv):
    """hb14_<task>, MJXHumanoidBench14Env (de-handed h1, act=19), frame_skip=10."""
    name = "hb14_trunc"

    @staticmethod
    def _task_of(env_id):
        return env_id[5:] if env_id.startswith("hb14_") else env_id

    @staticmethod
    def _make(task, frame_skip):
        from mjx_env_hb14 import MJXHumanoidBench14Env
        return MJXHumanoidBench14Env(task=task, frame_skip=frame_skip)


def register(overwrite=False):
    """Explicit registration, same discipline as core.envs: no plugin scan, no import-time
    side effect.  A box without the mainline tree reports the problem instead of raising."""
    from .registry import register_env
    problems = {}
    for nm, cls, probe in (("h1_trunc", H1TruncEnv, "mjx_env_multitask"),
                           ("hb14_trunc", HB14TruncEnv, "mjx_env_hb14")):
        try:
            __import__(probe)
            register_env(nm, cls, overwrite=overwrite)
        except Exception as e:      # pragma: no cover
            problems[nm] = repr(e)[:200]
    return problems
