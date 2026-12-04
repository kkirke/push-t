"""Failure buckets, and the MLP options used by the observation-history ablation."""

import numpy as np
import pandas as pd
import torch

from pusht_dp.failures import episode_stats, summarize
from pusht_dp.models import MLP
from pusht_dp.policy import Config, build_net, mlp_target


def test_buckets_and_stats():
    near = np.concatenate([np.linspace(0, 0.92, 100), np.full(200, 0.80)])
    s = episode_stats(near, success=False)
    assert s["bucket"] == "near miss" and s["peak_step"] == 100
    assert np.isclose(s["lost_after_peak"], 0.12) and not s["improving_at_end"]

    slow = np.linspace(0, 0.7, 300)  # still climbing when time runs out
    s = episode_stats(slow, success=False)
    assert s["bucket"] == "partial" and s["improving_at_end"]

    assert episode_stats(np.full(50, 0.97), success=True)["bucket"] == "success"
    assert episode_stats(np.full(300, 0.2), success=False)["bucket"] == "far"


def test_summary_counts():
    eps = pd.DataFrame([episode_stats(np.full(300, c), ok) for c, ok in
                        [(0.97, True), (0.9, False), (0.9, False), (0.6, False), (0.1, False)]])
    row = summarize(eps)
    assert (row["success"], row["near miss"], row["partial"], row["far"]) == (1, 2, 1, 1)
    assert row["near_miss_share_of_failures"] == 0.5


def test_repeat_current_ignores_older_frames():
    torch.manual_seed(0)
    net = MLP(18, 4, 1, repeat_current=True)
    x = torch.randn(3, 4, 18)
    y = x.clone()
    y[:, :3] = torch.randn(3, 3, 18)  # change everything except the newest frame
    torch.testing.assert_close(net(x), net(y))
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in MLP(18, 4, 1).parameters())


def test_current_only_mlp_predicts_the_current_action():
    cfg = Config(kind="mlp", obs_horizon=4, pred_horizon=4, action_horizon=1, extra={"current_only": True})
    assert build_net(cfg)(torch.randn(2, 4, 18)).shape == (2, 1, 2)
    chunk = torch.arange(8.0).view(1, 4, 2)  # actions for frames t-3 .. t
    torch.testing.assert_close(mlp_target(cfg, chunk), chunk[:, 3:4])
