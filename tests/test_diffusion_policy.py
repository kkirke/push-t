import numpy as np
import torch

from pusht.diffusion_policy import OBS_DIM, TemporalUNet, evaluate_batched, make_windows


def test_windows_stay_inside_episode_and_are_relative():
    X = np.arange(5 * OBS_DIM, dtype=np.float32).reshape(5, OBS_DIM)
    A = np.arange(10, dtype=np.float32).reshape(5, 2) * 100
    episode = np.array([0, 0, 0, 1, 1])
    obs, act, frac = make_windows(X, A, episode, np.ones(5, bool), history=2, horizon=3)
    assert obs.shape == (5, 2 * OBS_DIM) and act.shape == (5, 3, 2)
    # first frame of each episode repeats itself as history
    np.testing.assert_array_equal(obs[3], np.concatenate([X[3], X[3]]))
    # last frame of episode 0 repeats its own action, never episode 1's
    np.testing.assert_array_equal(act[2] + X[2, :2], np.stack([A[2]] * 3))
    np.testing.assert_allclose(frac, [0, 1 / 3, 2 / 3, 0, 0.5])
    # masking out an episode drops it
    obs0, _, _ = make_windows(X, A, episode, episode == 1, history=2, horizon=3)
    assert len(obs0) == 2


def test_batched_eval_matches_single_seed_runs():
    torch.manual_seed(0)
    net = TemporalUNet(16, 3 * OBS_DIM).eval()
    stats = dict(xm=np.full(3 * OBS_DIM, 256, np.float32), xs=np.full(3 * OBS_DIM, 100, np.float32),
                 am=np.zeros(2, np.float32), ast=np.full(2, 20, np.float32))
    cfg = dict(history=3, horizon=16)
    kw = dict(exec_steps=2, ddim_steps=3, device="cpu", max_steps=6)
    both = evaluate_batched(net, stats, cfg, [1, 2], **kw)
    alone = evaluate_batched(net, stats, cfg, [2], **kw)
    np.testing.assert_allclose(both[1]["action"], alone[0]["action"], atol=1e-3)
    assert both[1]["coverage"] == alone[0]["coverage"]
