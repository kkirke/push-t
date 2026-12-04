"""Shape and sanity checks for the networks and the diffusion sampler."""

import torch

from pusht_dp.diffusion import NoiseSchedule
from pusht_dp.models import MLP, ConditionalUnet1D


def test_unet_shapes():
    net = ConditionalUnet1D(obs_dim=18, obs_horizon=2, down_dims=(32, 64, 128))
    out = net(torch.randn(5, 16, 2), torch.randint(0, 100, (5,)), torch.randn(5, 2, 18))
    assert out.shape == (5, 16, 2)


def test_mlp_depth0_is_linear():
    net = MLP(18, 1, 1, depth=0)
    assert sum(isinstance(m, torch.nn.Linear) for m in net.modules()) == 1


def test_schedule_endpoints():
    s = NoiseSchedule(100)
    assert 0.99 < s.abar[0] <= 1 and s.abar[-1] < 1e-3
    assert torch.all(s.abar[1:] < s.abar[:-1])


def test_samplers_recover_known_point():
    # With an oracle noise predictor for a single data point x*, both samplers
    # must land on x*.
    s = NoiseSchedule(100)
    target = torch.tensor([[0.3, -0.5]])

    def oracle(a, k, obs):
        ab = s.abar[k].view(-1, 1)
        return (a - ab.sqrt() * target) / (1 - ab).sqrt()

    for sampler, steps in [("ddpm", None), ("ddim", 10)]:
        out = s.sample(oracle, torch.zeros(64, 1), (64, 2), steps=steps, sampler=sampler,
                       generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(out, target.expand(64, 2), atol=1e-3, rtol=0)
