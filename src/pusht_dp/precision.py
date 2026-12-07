"""Precision final phase: plan more carefully once the T is nearly in place.

Most of dp_final's failures are near misses (report, Sec. 7): the policy gets
the T to ~90% coverage, then keeps making small corrections without crossing
95%. `PrecisionPolicy` wraps a trained `ChunkPolicy` and, for every environment
whose current coverage is at or above `threshold`, plans with different
settings, for example replanning every step (Ta = 1) or more denoising steps.
Environments below the threshold run exactly as before.

The coverage is computed from the observation itself: the 16 keypoint numbers
are the corners of the T's two rectangles, and the goal pose is fixed, so this
uses no information the policy does not already see.
"""

import numpy as np
import shapely.geometry as sg
from shapely.affinity import rotate, translate
from shapely.ops import unary_union

GOAL_POSE = (256.0, 256.0, np.pi / 4)  # gym-pusht's fixed goal: x, y, angle (radians)
# The T's two rectangles in the block's own frame (gym_pusht PushTEnv.add_tee, scale 30).
_T_LOCAL = [
    [(-60, 30), (60, 30), (60, 0), (-60, 0)],
    [(-15, 30), (-15, 120), (15, 120), (15, 30)],
]


def _goal_geometry():
    x, y, angle = GOAL_POSE
    parts = [translate(rotate(sg.Polygon(r), angle, origin=(0, 0), use_radians=True), x, y) for r in _T_LOCAL]
    return unary_union(parts)


_GOAL = _goal_geometry()


def coverage_from_obs(obs: np.ndarray) -> np.ndarray:
    """Fraction of the goal T covered by the block, as gym-pusht computes it.

    obs: (..., 18) raw observations (agent xy, then 8 keypoints). Returns (...,)."""
    obs = np.asarray(obs, dtype=np.float64)
    kp = obs[..., 2:].reshape(-1, 8, 2)
    cov = np.empty(len(kp))
    for i, k in enumerate(kp):
        # Keypoints 0-3 and 4-7 are the corners of the two rectangles; take the
        # convex hull so the corner order does not matter. The rectangles share
        # an edge, so merge them: same area, and always a valid shape.
        block = unary_union([sg.MultiPoint(k[:4]).convex_hull, sg.MultiPoint(k[4:]).convex_hull])
        cov[i] = _GOAL.intersection(block).area / _GOAL.area
    return cov.reshape(obs.shape[:-1])


class PrecisionPolicy:
    """Switch planning settings per environment once coverage reaches `threshold`.

    The precision settings (`action_horizon`, `sampler`, `sample_steps`) default
    to the base policy's values, so only the ones given change. The switch is a
    function of the current observation only: if a correction knocks the block
    back below the threshold, that environment returns to the normal settings.
    """

    def __init__(self, base, threshold: float = 0.85, action_horizon: int | None = None,
                 sampler: str | None = None, sample_steps: int | None = None):
        self.base = base
        self.obs_horizon = base.obs_horizon
        self.threshold = threshold
        self.normal = dict(action_horizon=base.action_horizon, sampler=base.sampler, sample_steps=base.sample_steps)
        self.precise = dict(
            action_horizon=self.normal["action_horizon"] if action_horizon is None else action_horizon,
            sampler=self.normal["sampler"] if sampler is None else sampler,
            sample_steps=self.normal["sample_steps"] if sample_steps is None else sample_steps,
        )
        self.calls = {"normal": 0, "precise": 0}  # planning calls per mode, one per environment

    def reseed(self, seed: int):
        self.base.reseed(seed)
        self.calls = {"normal": 0, "precise": 0}
        return self

    def _plan(self, obs_history: np.ndarray, settings: dict) -> np.ndarray:
        for k, v in settings.items():
            setattr(self.base, k, v)
        try:
            return self.base.predict(obs_history)
        finally:
            for k, v in self.normal.items():
                setattr(self.base, k, v)

    def predict(self, obs_history: np.ndarray) -> np.ndarray:
        fine = coverage_from_obs(obs_history[:, -1]) >= self.threshold
        plans = {}
        for mode, mask, settings in [("normal", ~fine, self.normal), ("precise", fine, self.precise)]:
            if mask.any():
                plans[mode] = (mask, self._plan(obs_history[mask], settings))
                self.calls[mode] += int(mask.sum())
        k = max(p.shape[1] for _, p in plans.values())
        out = np.full((len(obs_history), k, 2), np.nan, dtype=np.float32)  # NaN = no action (shorter plan)
        for mask, p in plans.values():
            out[mask, :p.shape[1]] = p
        return out
