"""Run a policy in the gym-pusht simulator and measure how well it does.

Metric (same as the Diffusion Policy paper): for each episode, take the MAX
reward reached at any step. Reward = coverage of the goal T / 0.95, clipped to
[0, 1]. An episode is a *success* when coverage exceeds 95% (reward hits 1.0);
gym-pusht then terminates the episode. Episodes last at most 300 steps (30 s).

A policy is anything with a batched `predict` method:

    predict(obs_history: np.ndarray) -> np.ndarray
        obs_history: (B, obs_horizon, 18) raw (un-normalized) observations,
                     oldest first, most recent last, one row per environment.
        returns:     (B, k, 2) raw actions (pixel coordinates) to execute now,
                     in order, k >= 1. After executing them, predict is called
                     again with fresh observations ("receding horizon").
                     Rows may plan different numbers of actions: pad the
                     shorter ones at the end with NaN.

`evaluate` runs all seeds side by side in lockstep so a neural policy gets one
batched forward pass per planning step instead of one per episode. That makes
a 50-episode evaluation of a diffusion policy take ~1 minute instead of ~30.
Each environment keeps its own queue of planned actions and is replanned when
the queue runs out, so the result is the same as evaluating it alone.
"""

from collections import deque
from pathlib import Path
from typing import Protocol

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the gym_pusht/PushT-v0 env)
import numpy as np

from pusht_dp.data import make_obs

MAX_STEPS = 300
TEST_SEEDS = list(range(100_000, 100_100))  # final numbers in the report
DEV_SEEDS = list(range(200_000, 200_200))  # used for every tuning decision (200 episodes)
FRESH_SEEDS = list(range(300_000, 300_200))  # final re-check, never used for anything else
EXTRA_SEEDS = list(range(500_000, 500_500))  # more held-out layouts for the precision comparison (unused elsewhere)


class Policy(Protocol):
    obs_horizon: int

    def predict(self, obs_history: np.ndarray) -> np.ndarray: ...


def make_env(render: bool = False) -> gym.Env:
    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="environment_state_agent_pos",
        render_mode="rgb_array" if render else None,
        max_episode_steps=MAX_STEPS,
    )


def _obs(raw) -> np.ndarray:
    return make_obs(raw["agent_pos"], raw["environment_state"])


def evaluate(policy: Policy, seeds=DEV_SEEDS, record: bool = False, progress: bool = False) -> dict:
    """Evaluate `policy` on every seed in parallel.

    Returns per-episode arrays (max_reward, success, steps, path, coverage) plus the
    means. If record=True, also returns rendered frames for every episode
    (memory heavy: use with a handful of seeds)."""
    seeds = list(seeds)
    n = len(seeds)
    envs = [make_env(render=record) for _ in range(n)]
    hist, paths, frames, coverage = [], [], [[] for _ in range(n)], [[] for _ in range(n)]
    for i, (env, s) in enumerate(zip(envs, seeds)):
        o = _obs(env.reset(seed=s)[0])
        hist.append(deque([o] * policy.obs_horizon, maxlen=policy.obs_horizon))
        paths.append([o[:2]])
        if record:
            frames[i].append(env.render())

    max_reward = np.zeros(n)
    success = np.zeros(n, dtype=bool)
    steps = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    queues = [deque() for _ in range(n)]  # planned actions not yet executed
    pbar = None
    if progress:
        from tqdm import tqdm

        pbar = tqdm(total=MAX_STEPS, desc="eval", leave=False)
    while active.any():
        # Replan, in one batch, every environment that has run out of actions.
        need = [i for i in np.flatnonzero(active) if not queues[i]]
        if need:
            actions = np.asarray(policy.predict(np.stack([np.stack(hist[i]) for i in need])), dtype=np.float32)
            assert actions.ndim == 3 and actions.shape[0] == len(need) and actions.shape[2] == 2, actions.shape
            for row, i in enumerate(need):
                chunk = actions[row][~np.isnan(actions[row]).any(axis=1)]  # drop NaN padding
                assert len(chunk) >= 1, f"policy planned no actions for seed {seeds[i]}"
                queues[i].extend(chunk)
        for i in np.flatnonzero(active):
            # gym-pusht does not clip actions; a far-away target makes the
            # agent fly through walls, so keep targets inside the workspace.
            a = np.clip(queues[i].popleft(), 0.0, 512.0)
            raw, reward, terminated, truncated, info = envs[i].step(a)
            o = _obs(raw)
            hist[i].append(o)
            paths[i].append(o[:2])
            coverage[i].append(float(info["coverage"]))
            max_reward[i] = max(max_reward[i], float(reward))
            success[i] |= bool(info["is_success"])
            steps[i] += 1
            if record:
                frames[i].append(envs[i].render())
            if terminated or truncated:
                active[i] = False
        if pbar:
            pbar.update(1)
    if pbar:
        pbar.close()
    for env in envs:
        env.close()
    out = {
        "seeds": np.array(seeds),
        "max_reward": max_reward,
        "success": success,
        "steps": steps,
        "paths": [np.array(p) for p in paths],
        "coverage": [np.array(c) for c in coverage],  # per-step goal coverage, for failure analysis
        "mean_max_reward": float(max_reward.mean()),
        "success_rate": float(success.mean()),
    }
    if record:
        out["frames"] = frames
    return out


def summarize(result: dict) -> dict:
    """Scalar summary with a standard error, for tables."""
    r, s = result["max_reward"], result["success"]
    n = len(r)
    return {
        "episodes": n,
        "mean_max_reward": float(r.mean()),
        "reward_se": float(r.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "success_rate": float(s.mean()),
        "success_se": float(np.sqrt(s.mean() * (1 - s.mean()) / n)),
        "mean_steps": float(result["steps"].mean()),
    }


def save_video(frames: list[np.ndarray], path: str | Path, fps: int = 10) -> None:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


class RandomPolicy:
    """Sanity-check baseline: uniform random targets. Expect very low reward."""

    obs_horizon = 1

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def predict(self, obs_history: np.ndarray) -> np.ndarray:
        return self.rng.uniform(0, 512, size=(len(obs_history), 1, 2))
