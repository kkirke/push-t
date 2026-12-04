"""Loading the Push-T keypoints dataset and turning it into training windows.

Dataset: https://huggingface.co/datasets/lerobot/pusht_keypoints
  - 206 human demonstrations, 25,650 frames total, recorded at 10 Hz
  - observation.state             (2,)  agent (pusher) xy position, pixels in [0, 512]
  - observation.environment_state (16,) 8 keypoints on the T block, (x, y) each
  - action                        (2,)  target xy the agent is driven toward

We concatenate state + environment_state into one 18-dim observation vector,
which matches what the gym-pusht env returns (agent_pos + environment_state).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

DATASET_ID = "lerobot/pusht_keypoints"
OBS_DIM = 18
ACTION_DIM = 2


@dataclass
class Episodes:
    """All frames from all episodes, stacked, plus where each episode ends."""

    obs: np.ndarray  # (N, 18) float32
    action: np.ndarray  # (N, 2) float32
    episode_ends: np.ndarray  # (num_episodes,) exclusive end index of each episode

    @property
    def episode_starts(self) -> np.ndarray:
        return np.concatenate([[0], self.episode_ends[:-1]])

    @property
    def num_episodes(self) -> int:
        return len(self.episode_ends)

    def episode(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s, e = self.episode_starts[i], self.episode_ends[i]
        return self.obs[s:e], self.action[s:e]


def make_obs(agent_pos: np.ndarray, environment_state: np.ndarray) -> np.ndarray:
    """Build the 18-dim observation the same way for the dataset and the env."""
    return np.concatenate([agent_pos, environment_state], axis=-1).astype(np.float32)


def load_episodes(dataset_id: str = DATASET_ID) -> Episodes:
    """Download (cached after the first time) and load the dataset into numpy."""
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split="train").with_format("numpy")[:]  # dict of arrays
    episode_index = np.asarray(ds["episode_index"])
    assert np.all(np.diff(episode_index) >= 0), "expected frames sorted by episode"

    obs = make_obs(np.asarray(ds["observation.state"]), np.asarray(ds["observation.environment_state"]))
    action = np.asarray(ds["action"], dtype=np.float32)
    # Index where episode_index changes = start of the next episode.
    change = np.flatnonzero(np.diff(episode_index)) + 1
    episode_ends = np.concatenate([change, [len(episode_index)]])
    return Episodes(obs=obs, action=action, episode_ends=episode_ends)


class Normalizer:
    """Per-dimension min/max scaling to [-1, 1].

    Diffusion models add Gaussian noise with std ~1, so the data needs to live
    on a similar scale. Raw Push-T coordinates are in [0, 512].
    Save the stats with your checkpoint: the policy must un-normalize its
    outputs at eval time using the *training* stats.
    """

    def __init__(self, min_: np.ndarray, max_: np.ndarray):
        self.min = np.asarray(min_, dtype=np.float32)
        self.max = np.asarray(max_, dtype=np.float32)
        # Avoid divide-by-zero for any dimension that never changes.
        self.range = np.maximum(self.max - self.min, 1e-6)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normalizer":
        return cls(x.min(axis=0), x.max(axis=0))

    def normalize(self, x):
        if isinstance(x, torch.Tensor):
            mn, rg = (torch.as_tensor(a, device=x.device) for a in (self.min, self.range))
            return (x - mn) / rg * 2 - 1
        return (x - self.min) / self.range * 2 - 1

    def unnormalize(self, x):
        if isinstance(x, torch.Tensor):
            mn, rg = (torch.as_tensor(a, device=x.device) for a in (self.min, self.range))
            return (x + 1) / 2 * rg + mn
        return (x + 1) / 2 * self.range + self.min

    def state_dict(self) -> dict:
        return {"min": self.min, "max": self.max}

    @classmethod
    def from_state_dict(cls, d: dict) -> "Normalizer":
        return cls(d["min"], d["max"])


class PushTWindowDataset(Dataset):
    """Each sample is a short window of observations and a longer window of actions.

    For a frame t, with obs_horizon=To and pred_horizon=Tp:
        obs    = frames [t-To+1, ..., t]           -> (To, 18)
        action = frames [t-To+1, ..., t-To+Tp]     -> (Tp, 2)

    So the action window starts at the same frame as the oldest observation and
    extends into the future. At eval time you execute the actions starting at
    index To-1 (the "current" step), not index 0.

    Windows never cross episode boundaries: indices that fall before the start
    or after the end of an episode are clamped, i.e. the first/last frame is
    repeated. With To=1, Tp=1 this reduces to plain (obs_t, action_t) pairs,
    which is what the MLP baseline needs.

    If relative_actions is True, every action in a window is expressed relative
    to the agent position at the *current* frame t (target - agent_pos_t). The
    policy then adds the live agent position back at execution time. This makes
    the action distribution translation-invariant and much tighter, which helps
    the final, fine-grained alignment of the block.
    """

    def __init__(
        self,
        episodes: Episodes,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        obs_normalizer: Normalizer | None = None,
        action_normalizer: Normalizer | None = None,
        relative_actions: bool = False,
    ):
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.relative_actions = relative_actions

        # Precompute every window's frame indices once.
        obs_idx, act_idx, cur_idx = [], [], []
        for s, e in zip(episodes.episode_starts, episodes.episode_ends):
            t = np.arange(s, e)[:, None]  # (episode_len, 1)
            first = t - obs_horizon + 1
            obs_idx.append(np.clip(first + np.arange(obs_horizon), s, e - 1))
            act_idx.append(np.clip(first + np.arange(pred_horizon), s, e - 1))
            cur_idx.append(t[:, 0])
        self.obs_idx = np.concatenate(obs_idx)
        self.act_idx = np.concatenate(act_idx)
        self.cur_idx = np.concatenate(cur_idx)

        raw_actions = episodes.action[self.act_idx]  # (N, Tp, 2)
        if relative_actions:
            raw_actions = raw_actions - episodes.obs[self.cur_idx, None, :2]
        self.obs_normalizer = obs_normalizer or Normalizer.fit(episodes.obs)
        self.action_normalizer = action_normalizer or Normalizer.fit(raw_actions.reshape(-1, 2))
        self.obs = self.obs_normalizer.normalize(episodes.obs).astype(np.float32)
        self.windows = self.action_normalizer.normalize(raw_actions).astype(np.float32)

    def __len__(self) -> int:
        return len(self.obs_idx)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.from_numpy(self.obs[self.obs_idx[i]]),  # (To, 18)
            "action": torch.from_numpy(self.windows[i]),  # (Tp, 2)
        }

    def tensors(self, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """All windows at once: obs (N, To, 18), action (N, Tp, 2), normalized.
        The whole dataset is ~25k windows, so it fits on the GPU and we can
        skip the DataLoader entirely."""
        obs = torch.from_numpy(self.obs[self.obs_idx]).to(device)
        act = torch.from_numpy(self.windows).to(device)
        return obs, act


def train_val_split(episodes: Episodes, val_frac: float = 0.1, seed: int = 0) -> tuple[Episodes, Episodes]:
    """Split by whole episodes so validation demos are never seen in training."""
    rng = np.random.default_rng(seed)
    n = episodes.num_episodes
    val_ids = set(rng.choice(n, size=int(round(n * val_frac)), replace=False).tolist())

    def subset(ids):
        obs, act, ends = [], [], []
        for i in ids:
            o, a = episodes.episode(i)
            obs.append(o), act.append(a), ends.append(len(o))
        return Episodes(np.concatenate(obs), np.concatenate(act), np.cumsum(ends))

    train = subset([i for i in range(n) if i not in val_ids])
    val = subset(sorted(val_ids))
    return train, val
