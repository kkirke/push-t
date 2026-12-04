import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from pusht.history_mlp import history_windows, HistoryPolicy, make_model
from pusht.common import run_episode


def test_windows_preserve_episode_boundaries_and_present_target():
    x = np.arange(6, dtype=np.float32)[:, None]
    ep = np.array([10, 10, 10, 20, 20, 20])
    actual = history_windows(x, ep, 4)
    np.testing.assert_array_equal(actual, [[0,0,0,0], [0,0,0,1], [0,0,1,2],
                                         [3,3,3,3], [3,3,3,4], [3,3,4,5]])
    np.testing.assert_array_equal(history_windows(x, ep, 1), x)
    with pytest.raises(ValueError):
        history_windows(x, np.array([1,1,2,2,1,1]), 2)


def test_online_history_matches_training_and_resets():
    x = np.arange(6*18, dtype=np.float32).reshape(6,18)
    ep = np.array([1,1,1,2,2,2])
    xs = StandardScaler().fit(x[:3])
    ys = StandardScaler().fit(np.array([[0,0],[1,1]]))
    policy = HistoryPolicy(make_model(72), xs, ys, 4)
    expected = history_windows(xs.transform(x), ep, 4)
    for i in range(6):
        if i in (0,3): policy.reset()
        np.testing.assert_allclose(policy.features(x[i]), expected[i], atol=1e-6)


def test_repeat_control_uses_current_frame_only():
    xs = StandardScaler().fit(np.zeros((2,18)))
    ys = StandardScaler().fit(np.zeros((2,2)))
    policy = HistoryPolicy(make_model(72), xs, ys, 4, True)
    policy.features(np.zeros(18))
    np.testing.assert_array_equal(policy.features(np.ones(18)), np.ones(72))


def test_evaluator_resets_state_at_each_episode():
    class CountingPolicy:
        resets = 0
        def reset(self): self.resets += 1
        def __call__(self, x): return np.array([256.,256.])
    policy = CountingPolicy()
    run_episode(policy, 123)
    run_episode(policy, 456)
    assert policy.resets == 2
