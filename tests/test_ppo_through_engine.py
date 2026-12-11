"""ppo DRIVEN BY engine.run: the update cadence and the bootstrap at the time limit.

WHY THIS FILE EXISTS (work order P, 2026-10-05).  Every other ppo test calls the adapter
directly (test_ppo_bitlevel.py, test_ppo_component_gate.py), so two defects that live in the
way the ENGINE drives the adapter were invisible to all of them.  Work order K1 found both
(_scratch/2026-10-05_vmaxrl_K/out/10_current_state.md, sections 1.1 and 1.2):

  1. CADENCE.  Once the rollout buffer was full, engine.run called update() on EVERY
     iteration, each time utd*n_envs times, over a sliding window that was mostly collected
     by older policies.  Textbook PPO updates once per freshly collected rollout and makes
     n_epochs passes over it.
  2. BOOTSTRAP AT THE TIME LIMIT.  Under termination_only semantics the time-limit step has
     done=0, and the adapter took V(s_{t+1}) from the NEXT ROW's observation, which after the
     engine's autoreset is the first observation of the NEW episode.  The value it must use is
     that of the episode's last observation, the pre-reset successor the engine stores as
     next_obs.

Both tests read their receipts from the run's own output (checkpoints and lane log), never
from the configuration.  Both were run against the code before the fix and failed there
(work order P report), which is what shows they can see the defects.
"""
import os
import re
import shutil
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vmaxrl import engine
from vmaxrl.algos_ppo import PPOAdapter, _mlp
from vmaxrl.api import LaneSpec, RunCfg, Spec
from vmaxrl.sinks import LocalDirSink

from _gpu_precision import highest_off_cpu

OBS_DIM = 3
ACT_DIM = 2


def _obs(c):
    """Observation of counter value c.  Every entry is exact in float32 for small integer c,
    so the test can rebuild the observations the engine stored without any rounding doubt."""
    return jnp.stack([0.5 * c, 0.25 * c * c, 1.0 - c])


class _CounterEnv:
    """Deterministic and blind to the action: the counter c starts at 0 and goes up by one per
    step; reward 0.5*c after the step.  Never terminates, so termination_only is honest and
    the ENGINE owns the time limit (ep_len), which is the case defect 2 is about."""
    name = "counter"
    backing = "device"
    truncation_semantics = "termination_only"

    def __init__(self, ep_len):
        self.ep_len = int(ep_len)

    def specs(self):
        return (Spec((OBS_DIM,)), Spec((ACT_DIM,), low=-1.0, high=1.0), self.ep_len,
                (-1.0, 1.0))

    def reset(self, rng):
        c = jnp.zeros((), jnp.float32)
        return c, _obs(c)

    def step(self, c, action):
        c2 = c + 1.0
        return c2, _obs(c2), 0.5 * c2, jnp.zeros((), jnp.float32), {}

    def describe(self):
        return "counter(ep_len=%d)" % self.ep_len

    def per_env_rss_bytes(self):
        return None


class _ProbePPO(PPOAdapter):
    """The real ppo family; only the checkpoint payload is widened, so that the Adam step
    counter (one tick per minibatch gradient step) reaches the sink.  update(), the pool and
    every declaration are the shipped ones."""

    def ckpt_payload(self, state):
        return {"opt_count": int(np.asarray(state.opt_count))}


class _Sink(LocalDirSink):
    """A real sink that also keeps the checkpoints and the lane log in memory."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ckpts = []
        self.logs = []

    def lane_ckpt(self, lane, tag, state):
        self.ckpts.append((int(lane), tag, dict(state)))

    def lane_log(self, lane, step, metrics):
        self.logs.append((int(lane), int(step), dict(metrics)))
        super().lane_log(lane, step, metrics)


def _run(algo, env, cfg, hp, seeds):
    root = tempfile.mkdtemp(prefix="vmaxrl_ppo_engine_")
    try:
        sink = _Sink(os.path.join(root, "run"), engine_ver="test")
        report = engine.run(algo, env, LaneSpec(seeds=list(seeds)), cfg, sink, hp=dict(hp),
                            log_name="engine.log")
        return sink, report
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ======================================================================================
class TestPpoUpdateCadenceThroughEngine(unittest.TestCase):
    """Defect 1.  16 iterations with a rollout of 8: textbook PPO updates twice (after
    iterations 8 and 16), each time making n_epochs passes of n_minibatches gradient steps
    over the rollout it has just collected."""

    T, E, EPOCHS, MB, ITERS = 8, 8, 2, 2, 16

    def test_one_update_per_fresh_rollout_with_n_epochs_passes(self):
        hp = dict(n_envs=self.E, rollout_len=self.T, n_epochs=self.EPOCHS,
                  n_minibatches=self.MB, hidden=(8, 8))
        # utd*n_envs = 2: the engine's per-iteration update count for families that do not
        # declare a cadence, chosen != 1 so that "update() called utd*n_envs times" is
        # distinguishable from "called once".
        cfg = RunCfg(total_steps=self.ITERS * self.E, n_envs_per_lane=self.E, utd=0.25,
                     eval_every=0, eval_episodes=2, ckpt_policy="none",
                     log_every_iters=10 ** 6, allow_cpu=True,
                     dump_iters=tuple(range(1, self.ITERS + 1)))
        sink, _ = _run(_ProbePPO(), _CounterEnv(1000), cfg, hp, seeds=[0])

        counts = {}
        for lane, tag, p in sink.ckpts:
            if lane == 0 and tag.startswith("it"):
                counts[int(tag[2:])] = p["opt_count"]
        self.assertEqual(sorted(counts), list(range(1, self.ITERS + 1)),
                         "the run did not checkpoint every iteration: %r" % sorted(counts))
        events, prev = [], 0
        for it in range(1, self.ITERS + 1):
            if counts[it] != prev:
                events.append((it, counts[it] - prev))
                prev = counts[it]
        self.assertTrue(events, "no update at all in %d iterations; nothing was measured"
                        % self.ITERS)
        steps_per_update = self.EPOCHS * self.MB
        textbook = [(it, steps_per_update)
                    for it in range(self.T, self.ITERS + 1, self.T)]
        passes = sorted({d // self.MB for _, d in events})
        self.assertEqual(
            events, textbook,
            "update events (iteration, Adam steps): %r; textbook PPO: %r.  That is %d "
            "update events where textbook PPO has %d, and %r pass(es) over the rollout per "
            "event where it makes n_epochs=%d."
            % (events, textbook, len(events), len(textbook), passes, self.EPOCHS))


# ======================================================================================
class TestPpoBootstrapAtTheTimeLimitThroughEngine(unittest.TestCase):
    """Defect 2.  Episodes of 3 steps in a rollout of 6, so every environment reaches the time
    limit at rows 2 and 5.  Row 5 is the rollout's last row and was always bootstrapped from
    next_obs; row 2 is the case under test.

    THE RECEIPT.  With lr=0 the parameters never move, and with gae_lambda=0 the advantage is
    the one-step TD residual, so the logged value loss is EXACTLY
        0.5 * mean_t (r_t + gamma * V_boot_t - V(s_t))^2
    (every minibatch's critic equals theta_old, and equal-size minibatches that partition the
    rollout average to the rollout mean).  The environment is deterministic and ignores the
    action, so the test rebuilds every stored observation, evaluates the run's own initial
    critic on them, and computes this number for each candidate V_boot at row 2: the episode's
    last observation (counter 3, correct) or the next row's (counter 0, the new episode)."""

    T, E, H, GAMMA, SEED = 6, 2, 3, 0.9, 5

    def test_the_time_limit_step_bootstraps_from_the_episodes_last_observation(self):
        # the expected value is computed in another program than the run's update; on a GPU
        # both sides are compared at matmul precision "highest" (tests/_gpu_precision.py;
        # measured on an RTX 4090 at the default TF32: 7.09e-5 apart).  On a CPU this is a
        # no-op.
        with highest_off_cpu():
            self._bootstrap_check()

    def _bootstrap_check(self):
        hp = dict(n_envs=self.E, rollout_len=self.T, n_epochs=1, n_minibatches=2,
                  hidden=(8, 8), lr=0.0, gae_lambda=0.0, gamma=self.GAMMA)
        env = _CounterEnv(self.H)
        # utd=0.5: utd*n_envs = 1 is an integer (the engine refuses otherwise).
        cfg = RunCfg(total_steps=self.T * self.E, n_envs_per_lane=self.E, utd=0.5,
                     eval_every=0, eval_episodes=2, ckpt_policy="none",
                     log_every_iters=self.T, allow_cpu=True)
        sink, report = _run(PPOAdapter(), env, cfg, hp, seeds=[self.SEED])
        logged = [m for lane, step, m in sink.logs if lane == 0 and "v_loss" in m]
        self.assertEqual(len(logged), 1, "expected exactly one logged update, got %r"
                         % [(s, sorted(m)) for _, s, m in sink.logs])
        measured = float(logged[0]["v_loss"])
        # the engine's own count of time-limit boundaries reached: 2 per environment
        m = re.search(r"mismatch\]=\[(\d+),", report.notes[0])
        self.assertIsNotNone(m, report.notes[0])
        self.assertEqual(int(m.group(1)), 2 * self.E,
                         "the run did not reach the time limit where the test expects")

        # rebuild the run's initial critic exactly as engine.run does (I2: init from
        # PRNGKey(seed)); lr=0 keeps it unchanged through the update
        a = PPOAdapter()
        obs_spec, act_spec, _, _ = env.specs()
        a.build(obs_spec, act_spec, hp)
        critic = a.init(jax.random.PRNGKey(self.SEED), obs_spec, act_spec, hp).critic

        def V(cs):
            x = jnp.stack([_obs(jnp.float32(c)) for c in cs])
            return np.asarray(jnp.squeeze(_mlp(critic, x), -1), np.float64)

        c_obs = [t % self.H for t in range(self.T)]            # 0 1 2 0 1 2
        c_next = [t % self.H + 1 for t in range(self.T)]       # 1 2 3 1 2 3
        rew = 0.5 * np.asarray(c_next, np.float64)
        v_s = V(c_obs)
        boot_last_obs = V(c_next)                              # the episode's last observation
        boot_next_row = np.concatenate([V(c_obs[1:]), V(c_next[-1:])])   # next row's
        g = self.GAMMA

        def vloss(boot):
            adv = rew + g * boot - v_s
            return 0.5 * float(np.mean(adv * adv))

        want, wrong = vloss(boot_last_obs), vloss(boot_next_row)
        tol = 1e-5 * max(1.0, abs(want))
        self.assertGreater(abs(want - wrong), 100 * tol,
                           "this critic gives the two candidates nearly the same value "
                           "(%.6g vs %.6g); the test could not tell them apart" % (want, wrong))
        self.assertLessEqual(
            abs(measured - want), tol,
            "logged v_loss %.7g.  Bootstrapping the time-limit row from the episode's last "
            "observation gives %.7g; from the next row's observation (the new episode's "
            "first) gives %.7g.  (backend %s, matmul precision %s)"
            % (measured, want, wrong, jax.default_backend(),
               jax.config.jax_default_matmul_precision))


# ======================================================================================
class TestGaeTakesTheStoredSuccessor(unittest.TestCase):
    """_gae with per-row successor values (the form update() uses since the fix) is the old
    recursion with only V(s'_t) moved: given v_next[t] == v_old[t+1], the two forms agree bit
    for bit, and at lambda=0 the result is exactly the TD residual on v_next."""

    def setUp(self):
        r = np.random.default_rng(11)
        T, E = 7, 3
        f = lambda *s: jnp.asarray(r.normal(size=s), jnp.float32)
        self.rew, self.v, self.vlast = f(T, E), f(T, E), f(E)
        self.done = jnp.asarray(r.random((T, E)) < 0.3, jnp.float32)

    def test_same_bits_as_the_next_row_form_when_successors_are_next_rows(self):
        from vmaxrl.algos_ppo import _gae
        vn = jnp.concatenate([self.v[1:], self.vlast[None]], axis=0)
        for g, lam in ((0.99, 0.95), (0.9, 0.0), (0.97, 1.0)):
            a = _gae(self.rew, self.done, self.v, self.vlast, jnp.float32(g), jnp.float32(lam),
                     v_next=vn)
            b = _gae(self.rew, self.done, self.v, self.vlast, jnp.float32(g), jnp.float32(lam))
            self.assertTrue(np.array_equal(np.asarray(a).view(np.uint32),
                                           np.asarray(b).view(np.uint32)), (g, lam))

    def test_lambda_zero_is_the_td_residual_on_the_stored_successor(self):
        from vmaxrl.algos_ppo import _gae
        vn = self.v[::-1] * 2.0                    # anything but the next row's value
        g = jnp.float32(0.9)
        a = _gae(self.rew, self.done, self.v, self.vlast, g, jnp.float32(0.0), v_next=vn)
        want = self.rew + g * vn * (1.0 - self.done) - self.v
        self.assertEqual(float(jnp.max(jnp.abs(a - want))), 0.0)


if __name__ == "__main__":
    unittest.main()
