"""Checks for the precision final phase and variable-length plans in evaluate."""

import numpy as np

from pusht_dp.evaluate import _obs, evaluate, make_env
from pusht_dp.precision import GOAL_POSE, PrecisionPolicy, coverage_from_obs


def _block_at_goal_obs(env):
    """Observation with the block exactly on the goal. (env._set_state sets the
    position before the angle, which shifts the block, so set them directly.)"""
    env.reset(seed=0)
    block = env.unwrapped.block
    block.angle = GOAL_POSE[2]
    block.position = GOAL_POSE[:2]
    assert env.unwrapped._get_coverage() > 0.999
    return _obs(env.unwrapped.get_obs())


def test_coverage_matches_simulator():
    env = make_env()
    rng = np.random.default_rng(0)
    ours, theirs = [], []
    for seed in range(5):
        o = _obs(env.reset(seed=seed)[0])
        for _ in range(60):  # random pushes move and rotate the block
            raw, _, terminated, truncated, info = env.step(rng.uniform(50, 460, 2))
            ours.append(coverage_from_obs(_obs(raw)))
            theirs.append(info["coverage"])
            if terminated or truncated:
                break
    # The block starting at the goal must read as fully covered.
    ours.append(coverage_from_obs(_block_at_goal_obs(env)))
    theirs.append(1.0)
    env.close()
    np.testing.assert_allclose(ours, theirs, atol=1e-6)
    assert max(theirs[:-1]) > 0.05  # the random pushes include some overlap


class _StandStill:
    """Stub ChunkPolicy: plans `action_horizon` copies of the current agent position."""

    obs_horizon = 2

    def __init__(self):
        self.action_horizon, self.sampler, self.sample_steps = 4, "ddim", 16

    def reseed(self, seed):
        return self

    def predict(self, obs_history):
        return np.repeat(obs_history[:, -1, None, :2], self.action_horizon, axis=1)


def test_precision_switches_horizon():
    seeds = [0, 1, 2]
    # Threshold 0: every environment is always in precision mode and replans every step.
    p = PrecisionPolicy(_StandStill(), threshold=0.0, action_horizon=1)
    r = evaluate(p, seeds)
    assert p.calls == {"normal": 0, "precise": int(r["steps"].sum())}
    # Threshold above 1: never in precision mode, replans every 4 steps.
    p = PrecisionPolicy(_StandStill(), threshold=1.1, action_horizon=1)
    r = evaluate(p, seeds)
    assert p.calls == {"normal": int(np.ceil(r["steps"] / 4).sum()), "precise": 0}


def test_mixed_batch_pads_with_nan():
    base = _StandStill()
    p = PrecisionPolicy(base, threshold=0.5, action_horizon=1, sample_steps=100)
    obs = np.zeros((2, 2, 18), dtype=np.float32)
    env = make_env()
    obs[0] = _block_at_goal_obs(env)  # at the goal: precision mode
    obs[1] = _obs(env.reset(seed=0)[0])  # start of an episode: normal mode
    env.close()
    out = p.predict(obs)
    assert out.shape == (2, 4, 2)
    assert not np.isnan(out[0, 0]).any() and np.isnan(out[0, 1:]).all()
    assert not np.isnan(out[1]).any()
    assert (base.action_horizon, base.sample_steps) == (4, 16)  # settings restored
